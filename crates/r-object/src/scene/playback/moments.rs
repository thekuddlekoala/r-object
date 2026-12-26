	use super::*;

	/// An event long after the moment drawn, a clock's time (seconds since 1970) for one, takes no frames up to it and leaves
	/// what is drawn before it as it is, in a clip across the minutes too. A moment or a prewarm that far off is refused.
	#[test]
	fn a_late_event_takes_no_frames_up_to_it() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		let mut model = ModelBuilder::new("Sim");
		let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
		model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("Sparks").with_property("Rate", 7.0f32));
		let mut document = model.into_document();
		let early = Playback {
			actions: vec![spec::set("Sim.Part.Transparency=0.5@59.995").unwrap(), Action { at: 119.99, target: "Sim.Part.Sparks".into(), emit: Some(Emit::Count(9)), ..Default::default() }, spec::set("Sim.Part.Transparency=0.7@130").unwrap()],
			tweens: vec![spec::tween("Sim.Part.Size=[1,2,3]@58+4").unwrap()],
			..Default::default()
		};
		let far = 1.7e9;
		let mut late = early.clone();
		late.actions.push(Action { at: far, target: "Sim.Part".into(), enabled: Some(false), ..Default::default() });
		late.actions.push(Action { at: far, ..spec::set("Sim.Part.Transparency=1").unwrap() });
		// every frame listed, as recorded ones are
		let listed = Playback { frames: Some(frame_times(None, 250.0, 0.0)), ..early };
		let mut kept = late.resolve_at(&document, 0.0).unwrap();
		let mut resolutions = 0;
		for time in [0.0, 1.0, 58.0, 59.98, 59.99, 59.995, 60.0, 60.01, 61.0, 90.0, 119.98, 119.99, 120.0, 120.5, 130.0, 179.99, 180.0, 200.0] {
			if !kept.at(time) {
				kept = late.resolve_at(&document, time).unwrap();
				resolutions += 1;
			}
			assert!(kept.frames_to_come().len() <= 60 * 60 * 6, "{} frames at {time}", kept.frames_to_come().len());
			let all = listed.resolve_at(&document, time).unwrap();
			let [shown, expected] = [&kept, &all].map(|resolved| {
				let scene = drawn_scene(resolved, &mut document);
				format!("{:?} {:?}", scene.parts, scene.particles)
			});
			assert!(shown == expected, "at {time}");
		}
		assert_eq!(resolutions, 3, "once a minute");
		let error = |playback: Playback, time: f32| format!("{:#}", playback.resolve_at(&document, time).err().unwrap());
		assert_eq!(error(Playback::default(), far), "playback: a time of 1700000000 s is past the ten days a playback can run");
		assert!(Playback { frames: Some(vec![0.0]), ..Default::default() }.resolve_at(&document, far).is_ok(), "recorded frames are listed already");
		assert_eq!(error(Playback { prewarm: far, ..Default::default() }, 1.0), "playback: a prewarm of 1700000000 s is past the ten days a playback can run");
	}

	/// A clip's frames drawn from one resolution moved from moment to moment ([`Resolved::at`]) are
	/// the scenes resolving each moment gave: motion, emits, switches, sets, tweens and parenting,
	/// past the last event's ten seconds too.
	#[test]
	fn moving_a_resolution_matches_resolving_again() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		let mut model = ModelBuilder::new("Sim");
		let streak = model.part(&PartSpec { name: "Streak".into(), transparency: 1.0, ..PartSpec::default() });
		let a0 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A0"));
		let a1 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", cframe(Affine3A::from_translation(Vec3::new(4.0, 0.0, 0.0)))));
		model.child(streak, InstanceBuilder::new("Beam").with_name("Ray").with_property("Enabled", false).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)));
		model.child(a0, InstanceBuilder::new("ParticleEmitter").with_name("Sparks").with_property("Enabled", false).with_property("Rate", 20.0f32));
		let blade = model.part(&PartSpec { name: "Blade".into(), transparency: 0.5, ..PartSpec::default() });
		model.child(blade, InstanceBuilder::new("ParticleEmitter").with_name("Glint").with_property("Rate", 20.0f32));
		model.child(blade, InstanceBuilder::new("Trail").with_name("Wake"));
		let mut document = model.into_document();
		let moved = |x: f32| cframe_json(Affine3A::from_translation(Vec3::new(x, 1.0, 0.0))).as_array().unwrap().iter().map(|value| value.as_f64().unwrap() as f32).collect::<Vec<f32>>();
		let playback = Playback {
			actions: vec![
				spec::parent("Sim.Streak=nil@0").unwrap(),
				spec::parent("Sim.Streak=Sim@0.5").unwrap(),
				Action { at: 0.5, target: "Sim.Streak.Ray".into(), enabled: Some(true), ..Default::default() },
				Action { at: 0.6, target: "Sim.Streak.A0.Sparks".into(), enabled: Some(true), ..Default::default() },
				Action { at: 0.8, target: "Sim.Streak.A0.Sparks".into(), emit: Some(Emit::Count(12)), ..Default::default() },
				spec::set("Sim.Blade.Transparency=0.2@1").unwrap(),
				spec::parent("Sim.Blade=Sim.Streak@1.2").unwrap(),
				Action { at: 1.5, target: "Sim.Streak.A0.Sparks".into(), enabled: Some(false), ..Default::default() },
			],
			tweens: vec![spec::tween("Sim.Streak.Ray.Width0=3@0.5+1").unwrap()],
			motion: vec![Motion { target: "Sim.Streak".into(), keys: vec![MotionKey { at: 0.0, cframe: moved(0.0), easing: None, direction: None }, MotionKey { at: 2.0, cframe: moved(6.0), easing: None, direction: None }], relative: false, tagged: None, physics_from: None }],
			..Default::default()
		};
		let draw = |resolved: &Resolved, document: &mut Document| {
			let mut scene = drawn_scene(resolved, document);
			// in name order: a HashMap's own differs from map to map
			let lineage: std::collections::BTreeMap<_, _> = std::mem::take(&mut scene.lineage).into_iter().collect();
			format!("{scene:?} {lineage:?}")
		};
		let mut kept = playback.resolve_at(&document, 0.0).unwrap();
		let (mut moves, mut fresh_resolves) = (0, 0);
		for step in 0..=150 {
			let time = step as f32 / 12.0;
			let fresh = playback.resolve_at(&document, time).unwrap();
			let expected = draw(&fresh, &mut document);
			if kept.at(time) {
				moves += 1;
				assert_eq!(draw(&kept, &mut document), expected, "at {time}");
			} else {
				fresh_resolves += 1;
				kept = fresh;
			}
		}
		// up to 11.5 s (the last event at 1.5 s and ten seconds) one resolution serves; after, each
		// moment its own
		assert!(moves > 130 && fresh_resolves > 0, "{moves} moves, {fresh_resolves} resolutions");
	}
