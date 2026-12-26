	use super::*;

	#[test]
	fn easing_matches_tweenservice() {
		assert_eq!(ease(0.5, None, None), 0.5);
		assert!((ease(0.5, Some("Quad"), Some("In")) - 0.25).abs() < 1e-6);
		assert!((ease(0.5, Some("Quad"), Some("Out")) - 0.75).abs() < 1e-6);
		assert!((ease(0.25, Some("Cubic"), Some("InOut")) - 0.0625).abs() < 1e-6);
		assert!((ease(1.0, Some("Elastic"), Some("Out")) - 1.0).abs() < 1e-6);
	}

	/// TweenService:GetValue measured in Studio 0.750 (edit mode).
	#[test]
	fn easing_matches_studio_getvalue() {
		const AT: [f32; 21] = [0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975];
		let elastic: [(&str, [f32; 21]); 3] = [
			("In", [0.000567, 0.001178, 0.001740, 0.000217, -0.003160, -0.005104, -0.001222, 0.008401, 0.014860, 0.005158, -0.022097, -0.042973, -0.019314, 0.057404, 0.123461, 0.067650, -0.146946, -0.352464, -0.226995, 0.369462, 0.733679]),
			("Out", [0.266321, 0.630538, 1.226995, 1.352463, 1.146946, 0.932351, 0.876539, 0.942596, 1.019314, 1.042973, 1.022097, 0.994842, 0.985140, 0.991599, 1.001222, 1.005104, 1.00316, 0.999783, 0.998260, 0.998822, 0.999433]),
			("InOut", [0.000589, 0.000870, -0.001580, -0.000611, 0.007430, -0.011049, -0.009657, 0.061731, -0.073473, -0.113498, 0.500000, 1.113498, 1.073473, 0.938269, 1.009657, 1.011049, 0.992570, 1.000611, 1.00158, 0.999130, 0.999411]),
		];
		for (direction, values) in elastic {
			for (t, expected) in AT.into_iter().zip(values) {
				let got = ease(t, Some("Elastic"), Some(direction));
				assert!((got - expected).abs() < 1e-5, "Elastic {direction} at {t}: {got}, Studio {expected}");
			}
		}
		// (style, [In, Out, InOut] at 0.3 and 0.7)
		let others: [(&str, [[f32; 2]; 3]); 8] = [
			("Back", [[-0.0802, 0.092868], [0.907132, 1.0802], [-0.014514, 1.014514]]),
			("Bounce", [[0.069375, 0.319375], [0.680625, 0.930625], [0.045, 0.955]]),
			("Sine", [[0.108993, 0.546009], [0.453991, 0.891007], [0.206107, 0.793893]]),
			("Quad", [[0.09, 0.49], [0.51, 0.91], [0.18, 0.82]]),
			("Quart", [[0.0081, 0.2401], [0.7599, 0.9919], [0.0648, 0.9352]]),
			("Quint", [[0.00243, 0.16807], [0.83193, 0.99757], [0.03888, 0.96112]]),
			("Exponential", [[0.0078125, 0.125], [0.875, 0.9921875], [0.03125, 0.96875]]),
			("Circular", [[0.046061, 0.285857], [0.714143, 0.953939], [0.1, 0.9]]),
		];
		for (style, rows) in others {
			for (direction, values) in ["In", "Out", "InOut"].into_iter().zip(rows) {
				for (t, expected) in [0.3, 0.7].into_iter().zip(values) {
					let got = ease(t, Some(style), Some(direction));
					assert!((got - expected).abs() < 1e-5, "{style} {direction} at {t}: {got}, Studio {expected}");
				}
			}
		}
	}

	#[test]
	fn particle_time_follows_timescale() {
		let timeline = Timeline { time_scale: vec![(0.0, 1.0), (1.0, 0.5), (2.0, 0.0)], ..Default::default() };
		assert!((timeline.particle_time(0.0, 0.5) - 0.5).abs() < 1e-6);
		assert!((timeline.particle_time(0.0, 1.5) - 1.25).abs() < 1e-6);
		assert!((timeline.particle_time(0.0, 5.0) - 1.5).abs() < 1e-6);
	}

	#[test]
	fn sequences_and_ranges_play_back() {
		use rbx_dom_weak::types::{ColorSequence, NumberRange, NumberSequence};
		let existing: Variant = NumberSequence { keypoints: vec![] }.into();
		let Variant::NumberSequence(sequence) = variant(&serde_json::json!([[0, 1, 0], [1, 2, 0.5]]), Some(&existing)).unwrap() else {
			panic!("not a NumberSequence");
		};
		assert_eq!(sequence.keypoints.len(), 2);
		assert_eq!(sequence.keypoints[1].envelope, 0.5);
		let existing: Variant = ColorSequence { keypoints: vec![] }.into();
		let Variant::ColorSequence(colors) = variant(&serde_json::json!([[0, 1, 0, 0], [1, 0, 0, 1]]), Some(&existing)).unwrap() else {
			panic!("not a ColorSequence");
		};
		assert_eq!(colors.keypoints[1].color.b, 1.0);
		let existing: Variant = NumberRange::new(0.0, 0.0).into();
		assert_eq!(variant(&serde_json::json!([2, 3]), Some(&existing)).unwrap(), NumberRange::new(2.0, 3.0).into());
		// sequences of one shape tween key by key
		assert_eq!(lerp_value(&serde_json::json!([[0, 1, 0]]), &serde_json::json!([[0, 3, 0]]), 0.5), serde_json::json!([[0.0, 2.0, 0.0]]));
	}

	#[test]
	fn gui_values_play_back() {
		use rbx_dom_weak::types::{Rect, UDim, UDim2, Vector2};
		let existing: Variant = UDim2::new(UDim::new(0.0, 0), UDim::new(0.0, 0)).into();
		assert_eq!(variant(&serde_json::json!([0.5, 10, 1, -4.6]), Some(&existing)).unwrap(), UDim2::new(UDim::new(0.5, 10), UDim::new(1.0, -5)).into());
		let existing: Variant = UDim::new(0.0, 0).into();
		assert_eq!(variant(&serde_json::json!([1, 0]), Some(&existing)).unwrap(), UDim::new(1.0, 0).into());
		let existing: Variant = Rect::new(Vector2::new(0.0, 0.0), Vector2::new(0.0, 0.0)).into();
		assert_eq!(variant(&serde_json::json!([1, 2, 3, 4]), Some(&existing)).unwrap(), Rect::new(Vector2::new(1.0, 2.0), Vector2::new(3.0, 4.0)).into());
		// a UDim2 tweens component by component from its value in the file
		let dom = rbx_dom_weak::WeakDom::new(rbx_dom_weak::InstanceBuilder::new("ImageLabel").with_property("Size", UDim2::new(UDim::new(0.2, 4), UDim::new(0.2, 4))));
		assert_eq!(authored(dom.root(), "Size"), Some(serde_json::json!([0.2f32, 4, 0.2f32, 4])));
		assert_eq!(lerp_value(&serde_json::json!([0.0, 0, 0.0, 0]), &serde_json::json!([1.0, 10, 1.0, 10]), 0.5), serde_json::json!([0.5, 5.0, 0.5, 5.0]));
	}

	/// A recording says the device its client ran on in its summary.json (a client profile's `device.kind`); the playback is
	/// read with it, for the pieces of Roblox's own GUI a touch screen or a gamepad shows.
	#[test]
	fn a_recordings_device_is_read_from_its_summary() {
		use super::super::chrome::Device;
		let folder = std::env::temp_dir().join(format!("r-object-device-{}", std::process::id()));
		std::fs::create_dir_all(&folder).unwrap();
		std::fs::write(folder.join("playback.json"), br#"{"play": true, "actions": []}"#).unwrap();
		for (summary, device) in [
			(None, Device::Desktop),
			(Some(r#"{"clientProfile": {"profile": {"device": {"kind": "touch"}}}}"#), Device::Touch),
			(Some(r#"{"clientProfile": {"profile": {"device": {"kind": "gamepad"}}}}"#), Device::Gamepad),
			(Some(r#"{"frames": 3}"#), Device::Desktop),
			(Some("not json"), Device::Desktop),
		] {
			match summary {
				Some(text) => std::fs::write(folder.join("summary.json"), text).unwrap(),
				None => {
					let _ = std::fs::remove_file(folder.join("summary.json"));
				}
			}
			let playback = Playback::load_file(&folder.join("playback.json")).unwrap();
			assert_eq!(playback.resolve_at(&crate::scene::build::ModelBuilder::new("Scene").into_document(), 0.0).unwrap().device(), device, "{summary:?}");
		}
		let _ = std::fs::remove_dir_all(&folder);
	}

	#[test]
	fn a_property_keeps_its_type() {
		use rbx_dom_weak::types::{CFrame, EnumItem, UDim, UDim2, Vector3};
		// text, a number, three numbers or a bool is no UDim2: an error naming the forms it takes
		let size: Variant = UDim2::new(UDim::new(0.0, 0), UDim::new(0.0, 0)).into();
		let error = |value: serde_json::Value, existing: &Variant| variant(&value, Some(existing)).err().map(|error| error.to_string()).unwrap_or_default();
		assert_eq!(error(serde_json::json!("[0.3,0,0.3"), &size), "\"[0.3,0,0.3\" is not a UDim2 ([xScale, xOffset, yScale, yOffset])");
		assert_eq!(error(serde_json::json!(0.3), &size), "0.3 is not a UDim2 ([xScale, xOffset, yScale, yOffset])");
		assert_eq!(error(serde_json::json!([0.3, 0, 0.3]), &size), "[0.3,0,0.3] is not a UDim2 ([xScale, xOffset, yScale, yOffset])");
		assert_eq!(error(serde_json::json!(true), &Variant::Float32(0.0)), "true is not a number");
		// a team's colour, as a client's recording writes it (its Color3) or a BrickColor's number
		use rbx_dom_weak::types::BrickColor;
		let brick = Variant::BrickColor(BrickColor::MediumStoneGrey);
		let converted = |value: serde_json::Value| match variant(&value, Some(&brick)).unwrap() {
			Variant::BrickColor(color) => color,
			other => panic!("{other:?}"),
		};
		assert_eq!(converted(serde_json::json!([0.76863, 0.15686, 0.1098])), BrickColor::BrightRed);
		assert_eq!(converted(serde_json::json!([0.05098, 0.41176, 0.67451])), BrickColor::BrightBlue);
		assert_eq!(converted(serde_json::json!(23)), BrickColor::BrightBlue);
		assert!(error(serde_json::json!(99999), &brick).contains("not a BrickColor number"), "{}", error(serde_json::json!(99999), &brick));
		assert_eq!(error(serde_json::json!("Neon"), &rbx_dom_weak::types::Enum::from_u32(256).into()), "\"Neon\" is not an enum (its item's number)");
		assert_eq!(error(serde_json::json!(1), &Vector3::new(0.0, 0.0, 0.0).into()), "1 is not a Vector3 ([x, y, z])");
		assert_eq!(error(serde_json::json!([1, 2, 3, 4]), &Vector3::new(0.0, 0.0, 0.0).into()), "[1,2,3,4] is not a Vector3 ([x, y, z])");
		assert_eq!(error(serde_json::json!([1]), &Variant::String(String::new())), "[1] is not text");
		// what each type takes still converts: a number given to text is its digits, as Luau writes
		// it; an enum item keeps its enum; a model's pivot is an optional CFrame
		assert_eq!(variant(&serde_json::json!(5.0), Some(&Variant::String(String::new()))).unwrap(), Variant::String("5".into()));
		assert_eq!(variant(&serde_json::json!(0.25), Some(&Variant::String(String::new()))).unwrap(), Variant::String("0.25".into()));
		let item: Variant = EnumItem { ty: "Material".into(), value: 256 }.into();
		assert_eq!(variant(&serde_json::json!(288), Some(&item)).unwrap(), EnumItem { ty: "Material".into(), value: 288 }.into());
		let pivot = variant(&cframe_json(Affine3A::from_translation(Vec3::new(1.0, 2.0, 3.0))), Some(&Variant::OptionalCFrame(None))).unwrap();
		assert!(matches!(&pivot, Variant::OptionalCFrame(Some(CFrame { position, .. })) if *position == Vector3::new(1.0, 2.0, 3.0)), "{pivot:?}");
		// with nothing to go by (a property no class gives), as before
		assert_eq!(variant(&serde_json::json!("big"), None).unwrap(), Variant::String("big".into()));
	}

	#[test]
	fn a_font_face_set_is_a_font() {
		use rbx_dom_weak::types::{Font, FontStyle, FontWeight};
		// as r-engine records a FontFace change: the family, the Enum.FontWeight and Enum.FontStyle values
		let existing: Variant = Font::new("rbxasset://fonts/families/SourceSansPro.json", FontWeight::Regular, FontStyle::Normal).into();
		let set = serde_json::json!({"family": "rbxasset://fonts/families/PressStart2P.json", "weight": 700, "style": 1});
		let expected = Font { family: "rbxasset://fonts/families/PressStart2P.json".into(), weight: FontWeight::Bold, style: FontStyle::Italic, cached_face_id: None };
		assert_eq!(variant(&set, Some(&existing)).unwrap(), Variant::Font(expected));
		// a weight or style Roblox has not, or no family, names the form a Font takes
		let error = |value: serde_json::Value| variant(&value, Some(&existing)).err().map(|error| error.to_string()).unwrap_or_default();
		let form = "is not a Font ({\"family\": URI, \"weight\": 100 to 900, \"style\": 0 or 1})";
		assert!(error(serde_json::json!({"family": "a.json", "weight": 450, "style": 0})).ends_with(form));
		assert!(error(serde_json::json!({"family": "a.json", "weight": 400, "style": 2})).ends_with(form));
		assert!(error(serde_json::json!({"weight": 400, "style": 0})).ends_with(form));
	}

	/// An effect as effect bundles carry one: a part with a PointLight and an emitter, and a
	/// ColorCorrection its code parents into Lighting; given r-object's default Lighting.
	fn effect() -> Document {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		let mut model = ModelBuilder::new("Hit");
		let core = model.part(&PartSpec { name: "Core".into(), ..PartSpec::default() });
		model.child(core, InstanceBuilder::new("PointLight").with_property("Brightness", 6.0f32));
		let attachment = model.child(core, InstanceBuilder::new("Attachment"));
		model.child(attachment, InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Rate", 20.0f32));
		let root = model.model;
		model.child(root, InstanceBuilder::new("ColorCorrectionEffect").with_name("Impact").with_property("Contrast", 1.0f32));
		let mut document = model.into_document();
		document.give_lighting(None);
		document
	}

	fn number(document: &Document, path: &str, property: &str) -> f32 {
		let referent = resolve(document, path).unwrap()[0];
		props::f32(document.dom.get_by_ref(referent).unwrap(), property, f32::NAN)
	}

	/// `playback`'s state at `time` applied to `document`.
	fn state_at(playback: &Playback, document: &mut Document, time: f32) -> Undo {
		let playback = Playback { time, ..playback.clone() };
		playback.resolve(document).unwrap().apply_state(document).unwrap()
	}

	#[test]
	fn playback_limits_instance_field_of_view() {
		use crate::scene::build::ModelBuilder;
		use rbx_dom_weak::InstanceBuilder;
		for (class, property) in [("Camera", "FieldOfView"), ("ViewportFrame", "CameraFieldOfView")] {
			let mut model = ModelBuilder::new("Scene");
			model.child(model.model, InstanceBuilder::new(class).with_name("View").with_property(property, 40.0f32));
			let mut document = model.into_document();
			let values = serde_json::json!([130, {"add": -1}, 0.5, 70, "nan", "inf", "-inf"]);
			let actions = values.as_array().unwrap().iter().enumerate().map(|(i, value)| Action {
				at: i as f32,
				target: "Scene.View".into(),
				set: [(property.into(), value.clone())].into(),
				..Default::default()
			}).collect();
			let playback = Playback { actions, ..Default::default() };
			for (i, expected) in [120.0, 119.0, 1.0, 70.0, 70.0, 120.0, 1.0].into_iter().enumerate() {
				let time = i as f32;
				let undo = state_at(&playback, &mut document, time);
				assert_eq!(number(&document, "Scene.View", property), expected);
				undo.restore(&mut document);
			}
		}
	}

	#[test]
	fn zoom_changes_start_at_the_last_written_field_of_view() {
		use crate::scene::build::ModelBuilder;
		use rbx_dom_weak::InstanceBuilder;

		for (class, property) in [("Camera", "FieldOfView"), ("ViewportFrame", "CameraFieldOfView")] {
			let mut model = ModelBuilder::new("Scene");
			model.child(model.model, InstanceBuilder::new(class).with_name("View").with_property(property, 130.0f32));
			let mut document = model.into_document();
			let mut playback: Playback = serde_json::from_value(serde_json::json!({
				"actions": [
					{"target":"Scene.View", "set":{(property):{"add":-20}}},
					{"target":"Scene.View", "at":2, "set":{(property):{"add":-1}}},
					{"target":"Scene.View", "at":4, "set":{(property):{"add":1}}}
				],
				"tweens": [
					{"target":"Scene.View", "property":property, "at":1, "to":130, "easing":"Linear", "duration":0.5},
					{"target":"Scene.View", "property":property, "at":3, "to":-10, "duration":0.5}
				]
			})).unwrap();
			for (time, expected) in [(0.0, 100.0), (1.0 + 14.0 / 60.0, 115.0), (1.4, 120.0), (2.0, 119.0), (3.5, 1.0), (4.0, 2.0)] {
				let undo = state_at(&playback, &mut document, time);
				assert!((number(&document, "Scene.View", property) - expected).abs() < 1e-3, "{property} at {time}");
				undo.restore(&mut document);
			}
			playback.actions.clear();
			playback.tweens = vec![Tween {
				target: "Scene.View".into(), property: property.into(),
				keys: vec![TweenKey { at: 0.0, value: 130.into(), ..Default::default() }, TweenKey { at: 1.0, value: (-10).into(), ..Default::default() }],
				..Default::default()
			}];
			for (time, expected) in [(0.0, 120.0), (0.5, 60.0), (1.0, 1.0)] {
				let undo = state_at(&playback, &mut document, time);
				assert_eq!(number(&document, "Scene.View", property), expected);
				undo.restore(&mut document);
			}
		}
	}

	#[test]
	fn tweens_go_from_where_the_property_is() {
		let mut document = effect();
		// an attack's flash: exposure += 4 at 0.2 s, tweened back to what it was over 0.5 s (Quad, Out)
		let playback = Playback {
			actions: vec![spec::set("Lighting.ExposureCompensation+=4@0.2").unwrap()],
			tweens: vec![spec::tween("Lighting.ExposureCompensation=initial@0.2+0.5").unwrap()],
			..Default::default()
		};
		// (a tween takes its first step, 1/60 s, in the frame it is played in: 0.2 s draws it a step in)
		for (time, expected) in [(0.1, 0.0), (0.2, 4.0 * (1.0 - ease(1.0 / 30.0, Some("Quad"), Some("Out")))), (0.45, 4.0 * (1.0 - ease((0.45 - 11.0 / 60.0) / 0.5, Some("Quad"), Some("Out")))), (1.0, 0.0)] {
			let undo = state_at(&playback, &mut document, time);
			let value = number(&document, "Lighting", "ExposureCompensation");
			assert!((value - expected).abs() < 1e-4, "at {time} s: {value}, not {expected}");
			undo.restore(&mut document);
		}
		assert_eq!(number(&document, "Lighting", "ExposureCompensation"), 0.0, "put back");
		// a later tween takes over from what the one before drew in the frame before; a set while one runs is
		// lost
		let playback = Playback {
			actions: vec![spec::set("Lighting.Brightness=5@0.25").unwrap()],
			tweens: vec![spec::tween("Lighting.Brightness=0@0+1:Linear").unwrap(), spec::tween("Lighting.Brightness=4@0.5+0.5:Linear").unwrap()],
			..Default::default()
		};
		for (time, expected) in [(0.25, 2.0 * (1.0 - 16.0 / 60.0)), (0.5, 1.1), (0.75, 1.0 + 3.0 * (0.75 - 29.0 / 60.0) / 0.5), (2.0, 4.0)] {
			let undo = state_at(&playback, &mut document, time);
			assert!((number(&document, "Lighting", "Brightness") - expected).abs() < 1e-4, "at {time} s");
			undo.restore(&mut document);
		}
		// there and back, twice: the second from the frame the first ended in (59/60 s)
		let playback = Playback { tweens: vec![spec::tween("Lighting.Brightness=4@0+0.5:Linear:reverses:repeat=1").unwrap()], ..Default::default() };
		for (time, expected) in [(0.25, 2.0 + 2.0 * (16.0 / 60.0) / 0.5), (0.5, 2.0 + 2.0 * (2.0 - (31.0 / 60.0) / 0.5)), (0.75, 2.0 + 2.0 * (2.0 - (46.0 / 60.0) / 0.5)), (1.25, 2.0 + 2.0 * (1.25 - 59.0 / 60.0) / 0.5), (2.5, 2.0)] {
			let undo = state_at(&playback, &mut document, time);
			assert!((number(&document, "Lighting", "Brightness") - expected).abs() < 1e-4, "at {time} s");
			undo.restore(&mut document);
		}
	}

	/// TweenService tweens and sets against a Roblox client (a headless client's frames, deltaTime 1/60 s,
	/// each case its own NumberValue, five sessions alike; rendered sessions draw each frame the value after
	/// its step, a set in Heartbeat never): what each frame drew, frames 9 to 71, plays and sets in a
	/// render-step binding at the case's frames (`hb`: in a Heartbeat handler, after the frame's render).
	/// The client's frame 10 is 0.5 s here.
	#[test]
	fn tweens_step_as_a_roblox_client_steps_them() {
		use crate::scene::build::ModelBuilder;
		use rbx_dom_weak::InstanceBuilder;
		const CLIENT: [(&str, [f32; 63]); 17] = [
			("play-rs", [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 5.1667, 5.3333, 5.5, 5.6667, 5.8333, 6.0, 6.1667, 6.3333, 6.5, 6.6667, 6.8333, 7.0, 7.1667, 7.3333, 7.5, 7.6667, 7.8333, 8.0, 8.1667, 8.3333, 8.5, 8.6667, 8.8333, 9.0, 9.1667, 9.3333, 9.5, 9.6667, 9.8333, 10.0, 10.0, 10.0]),
			("play-hb", [0.0, 0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 5.1667, 5.3333, 5.5, 5.6667, 5.8333, 6.0, 6.1667, 6.3333, 6.5, 6.6667, 6.8333, 7.0, 7.1667, 7.3333, 7.5, 7.6667, 7.8333, 8.0, 8.1667, 8.3333, 8.5, 8.6667, 8.8333, 9.0, 9.1667, 9.3333, 9.5, 9.6667, 9.8333, 10.0, 10.0]),
			("takeover", [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 4.75, 4.5, 4.25, 4.0, 3.75, 3.5, 3.25, 3.0, 2.75, 2.5, 2.25, 2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75, -1.0, -1.25, -1.5, -1.75, -2.0, -2.25, -2.5, -2.75, -3.0]),
			("set-during", [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 5.1667, 5.3333, 5.5, 5.6667, 5.8333, 6.0, 6.1667, 6.3333, 6.5, 6.6667, 6.8333, 7.0, 7.1667, 7.3333, 7.5, 7.6667, 7.8333, 8.0, 8.1667, 8.3333, 8.5, 8.6667, 8.8333, 9.0, 9.1667, 9.3333, 9.5, 9.6667, 9.8333, 10.0, 10.0, 10.0]),
			("set-end", [0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0]),
			("delay", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.2333, 3.4667, 3.7, 3.9333, 4.1667, 4.4, 4.6333, 4.8667, 5.1, 5.3333, 5.5667, 5.8, 6.0333, 6.2667, 6.5, 6.7333, 6.9667, 7.2, 7.4333, 7.6667, 7.9, 8.1333, 8.3667, 8.6, 8.8333, 9.0667, 9.3, 9.5333, 9.7667, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("delay-odd", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3333, 0.6667, 1.0, 1.3333, 1.6667, 2.0, 2.3333, 2.6667, 3.0, 3.3333, 3.6667, 4.0, 4.3333, 4.6667, 5.0, 5.3333, 5.6667, 6.0, 6.3333, 6.6667, 7.0, 7.3333, 7.6667, 8.0, 8.3333, 8.6667, 9.0, 9.3333, 9.6667, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("delay-takeover", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.3333, -0.6667, -1.0, -1.3333, -1.6667, -2.0, -2.3333, -2.6667, -3.0, -3.3333, -3.6667, -4.0, -4.3333, -4.6667, -5.0, -5.3333, -5.6667, -6.0, -6.3333, -6.6667, -7.0, -7.3333, -7.6667, -8.0, -8.3333, -8.6667, -9.0, -9.3333, -9.6667, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0]),
			("delay-under", [0.0, -0.1667, -0.3333, -0.5, -0.6667, -0.8333, -1.0, -1.1667, -1.3333, -1.5, -1.6667, -1.8333, -2.0, -2.1667, -2.3333, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.0833, -1.6667, -1.25, -0.8333, -0.4167, -0.0, 0.4167, 0.8333, 1.25, 1.6667, 2.0833, 2.5, 2.9167, 3.3333, 3.75, 4.1667, 4.5833, 5.0, 5.4167, 5.8333, 6.25, 6.6667, 7.0833, 7.5, 7.9167, 8.3333, 8.75, 9.1667, 9.5833, 10.0, 10.0, 10.0]),
			("reverses", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 9.3333, 8.6667, 8.0, 7.3333, 6.6667, 6.0, 5.3333, 4.6667, 4.0, 3.3333, 2.6667, 2.0, 1.3333, 0.6667, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 9.3333, 8.6667, 8.0, 7.3333, 6.6667]),
			("repeat-odd", [0.0, 0.0, 0.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 10.0, 10.0, 10.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 10.0, 10.0, 10.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("rev-odd", [0.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 9.5425, 8.8889, 8.2353, 7.5817, 6.9281, 6.2745, 5.6209, 4.9673, 4.3137, 3.6601, 3.0065, 2.3529, 1.6993, 1.0457, 0.3921, 0.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 9.5425, 8.8889, 8.2353, 7.5817, 6.9281, 6.2745, 5.6209, 4.9673, 4.3137, 3.6601, 3.0065, 2.3529, 1.6993, 1.0457, 0.3921, 0.0]),
			("gap-set", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("takeover-set", [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 29.3333, 28.6667, 28.0, 27.3333, 26.6667, 26.0, 25.3333, 24.6667, 24.0, 23.3333, 22.6667, 22.0, 21.3333, 20.6667, 20.0, 19.3333, 18.6667, 18.0, 17.3333, 16.6667, 16.0, 15.3333, 14.6667, 14.0, 13.3333, 12.6667, 12.0, 11.3333, 10.6667, 10.0, 9.3333, 8.6667]),
			("end-takeover", [0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 9.0111, 8.6889, 8.3667, 8.0444, 7.7222, 7.4, 7.0778, 6.7556, 6.4333, 6.1111, 5.7889, 5.4667, 5.1444, 4.8222, 4.5, 4.1778, 3.8556, 3.5333, 3.2111, 2.8889, 2.5667, 2.2444, 1.9222, 1.6, 1.2778, 0.9556, 0.6333, 0.3111, -0.0111, -0.3333, -0.6556, -0.9778, -1.3, -1.6222, -1.9444, -2.2667, -2.5889, -2.9111, -3.2333, -3.5556, -3.8778, -4.2, -4.5222, -4.8444, -5.1667, -5.4889, -5.8111, -6.1333]),
			("zero", [0.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("play-then-set", [0.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 6.0, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9, 7.0, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9, 8.0, 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9, 9.0, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9, 10.0, 10.0, 10.0]),
		];
		let mut model = ModelBuilder::new("Fx");
		let root = model.model;
		for (name, _) in &CLIENT {
			model.child(root, InstanceBuilder::new("NumberValue").with_name(*name).with_property("Value", 0.0f64));
		}
		let mut document = model.into_document();
		let frame = |f: f32| 0.5 + (f - 10.0) / 60.0;
		// a Heartbeat handler's event: after the frame's render, so in the next frame
		let hb = |f: f32| frame(f) + 0.001;
		let tween = |name: &str, at: f32, to: f32, duration: f32, delay: f32, repeat_count: i32, reverses: bool| Tween {
			target: format!("Fx.{name}"),
			property: "Value".into(),
			to: Some(serde_json::json!(to)),
			at,
			duration,
			easing: Some("Linear".into()),
			direction: Some("Out".into()),
			repeat_count,
			reverses,
			delay,
			..Default::default()
		};
		let set = |name: &str, at: f32, value: f32| Action { at, target: format!("Fx.{name}"), set: [("Value".to_string(), serde_json::json!(value))].into_iter().collect(), ..Default::default() };
		let tweens = vec![
			tween("play-rs", frame(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("play-hb", hb(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("takeover", frame(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("takeover", frame(40.0), -10.0, 1.0, 0.0, 0, false),
			tween("set-during", frame(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("set-end", frame(10.0), 10.0, 0.25, 0.0, 0, false),
			tween("delay", frame(10.0), 10.0, 0.5, 0.25, 0, false),
			tween("delay-odd", frame(10.0), 10.0, 0.5, 0.26, 0, false),
			tween("delay-takeover", frame(10.0), 10.0, 0.5, 0.5, 0, false),
			tween("delay-takeover", frame(25.0), -10.0, 0.5, 0.0, 0, false),
			tween("delay-under", frame(10.0), -10.0, 1.0, 0.0, 0, false),
			tween("delay-under", frame(25.0), 10.0, 0.5, 0.25, 0, false),
			tween("reverses", frame(10.0), 10.0, 0.25, 0.1, 1, true),
			tween("repeat-odd", frame(10.0), 10.0, 0.255, 0.03, 2, false),
			tween("rev-odd", frame(10.0), 10.0, 0.255, 0.0, 1, true),
			tween("gap-set", frame(10.0), 10.0, 0.25, 0.1, 1, false),
			tween("takeover-set", frame(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("takeover-set", frame(40.0), -10.0, 1.0, 0.0, 0, false),
			tween("end-takeover", frame(10.0), 10.0, 0.25, 0.0, 0, false),
			tween("end-takeover", frame(24.0), -10.0, 1.0, 0.0, 0, false),
			tween("zero", frame(10.0), 10.0, 0.0, 0.0, 0, false),
			tween("play-then-set", frame(10.0), 10.0, 1.0, 0.0, 0, false),
		];
		let actions = vec![
			// lost: the tween writes in that frame (in the binding and after the render alike)
			set("set-during", frame(30.0), 50.0),
			set("set-during", hb(40.0), 60.0),
			// the tween's last frame writes its end over a set; the frame after keeps it
			set("set-end", frame(24.0), 50.0),
			set("set-end", frame(25.0), 51.0),
			// a set while the delay counts is the value the tween goes from
			set("delay", frame(15.0), 3.0),
			// between iterations the delay writes nothing; the next iteration goes from the first start
			set("gap-set", frame(33.0), 20.0),
			// a set in the frame a later tween is played in reaches it
			set("takeover-set", frame(40.0), 30.0),
			set("play-then-set", frame(10.0), 4.0),
		];
		let playback = Playback { actions, tweens, ..Default::default() };
		for step in 9..=71 {
			let undo = state_at(&playback, &mut document, frame(step as f32));
			for (name, values) in &CLIENT {
				let value = number(&document, &format!("Fx.{name}"), "Value");
				let client = values[step - 9];
				assert!((value - client).abs() < 2e-3, "{name} at the client's frame {step}: {value}, the client drew {client}");
			}
			undo.restore(&mut document);
		}
	}

	#[test]
	fn post_effects_go_into_the_lighting_and_out() {
		let mut document = effect();
		let lighting = document.lighting.unwrap();
		let children = |document: &Document| document.dom.get_by_ref(document.roots[0]).unwrap().children().to_vec();
		let before = children(&document);
		// an impact frame in the Lighting from 0.3 s, destroyed at 0.5 s; every light fading meanwhile
		let playback = Playback {
			actions: vec![spec::parent("Hit.Impact=Lighting@0.3").unwrap(), spec::parent("Hit.Impact=nil@0.5").unwrap()],
			tweens: vec![spec::tween("Hit.Brightness=0@0+1:Linear:class=Light").unwrap()],
			..Default::default()
		};
		let undo = state_at(&playback, &mut document, 0.4);
		let impact = resolve(&document, "Lighting.Impact").unwrap()[0];
		assert_eq!(document.dom.get_by_ref(impact).unwrap().parent(), lighting);
		let environment = crate::scene::extract::environment(&document).unwrap();
		assert!(environment.effects.iter().any(|effect| matches!(effect, crate::scene::environment::PostEffect::ColorCorrection { contrast, .. } if *contrast == 1.0)));
		// (6 to 0 over 1 s from its first step, in the frame at 0)
		assert!((number(&document, "Hit.Core.PointLight", "Brightness") - 6.0 * (1.0 - (0.4 + 1.0 / 60.0))).abs() < 1e-4);
		undo.restore(&mut document);
		assert_eq!(children(&document), before, "back in its place among its siblings");
		let undo = state_at(&playback, &mut document, 0.6);
		assert!(resolve(&document, "Hit.Impact").is_err() && resolve(&document, "Lighting.Impact").is_err(), "out of the world");
		undo.restore(&mut document);
		assert_eq!(children(&document), before);
		// every child of a Lighting with none is nothing, not a mistake; a name not there is one
		assert!(resolve(&document, "Lighting.*").unwrap().is_empty());
		assert!(resolve(&document, "Lighting.Sky").is_err());
		// only the Lighting and what moves into it changes: a clip reads its Lighting alone each frame
		let resolved = playback.resolve(&document).unwrap();
		assert!(!resolved.changes_only_lighting(&document), "the light fades too");
		let lighting_only = Playback { actions: playback.actions.clone(), tweens: vec![spec::tween("Lighting.Ambient=1,0,0").unwrap()], ..Default::default() };
		assert!(lighting_only.touches_lighting() && lighting_only.resolve(&document).unwrap().changes_only_lighting(&document));
	}

	/// `--disable ""` takes every effect out, not the look they play in: a post effect, Sky or Atmosphere
	/// is switched only when its path or class is named (a cutscene's own Sky drew r-object's default one)
	#[test]
	fn a_broad_disable_leaves_the_lighting_alone() {
		let mut document = effect();
		let corrected = |playback: &Playback, document: &mut Document| {
			let undo = state_at(playback, document, 0.4);
			let environment = crate::scene::extract::environment(document).unwrap();
			undo.restore(document);
			environment.effects.iter().any(|effect| matches!(effect, crate::scene::environment::PostEffect::ColorCorrection { .. }))
		};
		let disabled = |target: &str, class: Option<&str>| Playback {
			actions: vec![spec::parent("Hit.Impact=Lighting@0.3").unwrap(), Action { target: target.into(), enabled: Some(false), force: true, class: class.map(str::to_string), ..Default::default() }],
			..Default::default()
		};
		assert!(corrected(&disabled("", None), &mut document), "everything disabled: the impact frame still grades the frame");
		assert!(corrected(&disabled("Hit", None), &mut document), "its effect disabled: the same");
		assert!(!corrected(&disabled("Hit.Impact", None), &mut document), "named, it is switched off");
		assert!(!corrected(&disabled("Hit", Some("ColorCorrectionEffect")), &mut document), "its class named, the same");
	}

	#[test]
	fn command_line_events() {
		let action = spec::set("Lighting.Grade.TintColor=#ff8000@0.5").unwrap();
		assert_eq!((action.at, action.target.as_str()), (0.5, "Lighting.Grade"));
		assert_eq!(action.set["TintColor"], serde_json::json!([1.0, 128.0 / 255.0, 0.0]));
		assert_eq!(spec::set("Lighting.ExposureCompensation-=2").unwrap().set["ExposureCompensation"], serde_json::json!({"add": -2.0}));
		assert_eq!(spec::set("Effect[\"A.B\"].Enabled=false").unwrap().target, "Effect[\"A.B\"]");
		assert!(spec::set("Brightness=2").is_err(), "an instance and its property");
		// JSON arrays as a playback file writes them: a UDim2, a NumberSequence; bare commas as before,
		// and what is no JSON stays text
		assert_eq!(spec::set("Live.FloorRings.Ring1.Size=[0.3,0,0.3,0]").unwrap().set["Size"], serde_json::json!([0.3, 0, 0.3, 0]));
		assert_eq!(spec::value("[[0, 1, 0], [1, 0, 0]]"), serde_json::json!([[0, 1, 0], [1, 0, 0]]));
		assert_eq!(spec::value("0.3,0,0.3,0"), serde_json::json!([0.3, 0.0, 0.3, 0.0]));
		assert_eq!(spec::value("[0.3,0,0.3"), serde_json::json!("[0.3,0,0.3"));
		assert_eq!(spec::set("Ring.Size+=[0.1,0,0.1,0]").unwrap().set["Size"], serde_json::json!({"add": [0.1, 0.0, 0.1, 0.0]}));
		let tween = spec::tween("Lighting.Ambient=0.2,0,0@1+0.25:Exponential:In:reverses:repeat=2:delay=0.1:class=Light").unwrap();
		assert_eq!((tween.at, tween.duration, tween.delay, tween.repeat_count, tween.reverses), (1.0, 0.25, 0.1, 2, true));
		assert_eq!((tween.easing.as_deref(), tween.direction.as_deref(), tween.class.as_deref()), (Some("Exponential"), Some("In"), Some("Light")));
		assert_eq!(tween.to, Some(serde_json::json!([0.2, 0.0, 0.0])));
		let plain = spec::tween("Lighting.Brightness=0").unwrap();
		assert_eq!((plain.at, plain.duration, plain.easing.as_deref()), (0.0, 1.0, None));
		assert!(spec::tween("Lighting.Brightness=0:Wobbly").is_err());
		let parent = spec::parent("Hit.Impact=Lighting@0.3").unwrap();
		assert_eq!((parent.target.as_str(), parent.parent.as_deref(), parent.at), ("Hit.Impact", Some("Lighting"), 0.3));
	}

	/// The command line's --disable / --enable (forced switches) win over what a recording switches,
	/// sets and parents for everything they reach, what it parents under them included; a later
	/// forced switch takes over
	#[test]
	fn forced_switches_win_over_the_playback() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		let mut model = ModelBuilder::new("Sim");
		let streak = model.part(&PartSpec { name: "Streak".into(), transparency: 1.0, ..PartSpec::default() });
		let a0 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A0"));
		let a1 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(4.0, 0.0, 0.0)))));
		model.child(streak, InstanceBuilder::new("Beam").with_name("Ray").with_property("Enabled", false).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)));
		model.child(a0, InstanceBuilder::new("ParticleEmitter").with_name("Sparks").with_property("Enabled", false).with_property("Rate", 20.0f32));
		let blade = model.part(&PartSpec { name: "Blade".into(), transparency: 1.0, ..PartSpec::default() });
		model.child(blade, InstanceBuilder::new("ParticleEmitter").with_name("Glint").with_property("Rate", 20.0f32));
		let mut document = model.into_document();
		let sparks = resolve(&document, "Sim.Streak.A0.Sparks").unwrap()[0];
		let glint = resolve(&document, "Sim.Blade.Glint").unwrap()[0];
		let switch = |at: f32, target: &str, on: bool, force: bool| Action { at, target: target.into(), enabled: Some(on), force, ..Default::default() };
		// as r-engine records an effect: out of the world at 0, parented in and switched on when it appears
		let recording = Playback {
			actions: vec![
				spec::parent("Sim.Streak=nil@0").unwrap(),
				spec::parent("Sim.Streak=Sim@1").unwrap(),
				switch(1.0, "Sim.Streak.Ray", true, false),
				switch(1.0, "Sim.Streak.A0.Sparks", true, false),
				spec::set("Sim.Streak.Ray.Enabled=true@1.1").unwrap(),
				Action { at: 1.2, target: "Sim.Streak.A0.Sparks".into(), emit: Some(Emit::Count(10)), ..Default::default() },
				spec::parent("Sim.Blade=Sim.Streak@1").unwrap(),
			],
			..Default::default()
		};
		let enabled = |document: &Document, path: &str| props::bool(document.dom.get_by_ref(resolve(document, path).unwrap()[0]).unwrap(), "Enabled", true);
		let at = |playback: &Playback, document: &mut Document, time: f32| -> (bool, bool, bool, usize, usize) {
			let playback = Playback { time, ..playback.clone() };
			let resolved = playback.resolve(document).unwrap();
			let undo = resolved.apply_state(document).unwrap();
			let state = (enabled(document, "Sim.Streak.Ray"), enabled(document, "Sim.Streak.A0.Sparks"), resolved.timelines[&sparks].enabled_at(time) || resolved.timelines[&glint].enabled_at(time), resolved.timelines[&sparks].emits.len(), crate::scene::extract::extract(document).beams.len());
			undo.restore(document);
			state
		};
		assert_eq!(at(&recording, &mut document, 1.5), (true, true, true, 1, 1), "the recording alone");

		let mut disabled = recording.clone();
		disabled.actions.push(switch(0.0, "Sim.Streak", false, true));
		assert_eq!(at(&disabled, &mut document, 1.5), (false, false, false, 0, 0), "disabled from 0: nothing switches it on, sets it or emits");
		assert!(!enabled(&{
			let playback = Playback { time: 1.5, ..disabled.clone() };
			playback.resolve(&document).unwrap().apply_state(&mut document).unwrap();
			document
		}, "Sim.Streak.Blade.Glint"), "what the recording parents under it is disabled too");

		let mut document = {
			let mut model = ModelBuilder::new("Sim");
			let streak = model.part(&PartSpec { name: "Streak".into(), transparency: 1.0, ..PartSpec::default() });
			let a0 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A0"));
			let a1 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(4.0, 0.0, 0.0)))));
			model.child(streak, InstanceBuilder::new("Beam").with_name("Ray").with_property("Enabled", false).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)));
			model.into_document()
		};
		let mut bisected = Playback { actions: vec![switch(1.0, "Sim.Streak.Ray", true, false), switch(0.0, "Sim.Streak", false, true), switch(1.3, "Sim.Streak.Ray", true, true), switch(2.0, "Sim.Streak.Ray", false, false)], ..Default::default() };
		let ray = |playback: &Playback, document: &mut Document, time: f32| {
			let undo = state_at(playback, document, time);
			let on = crate::scene::extract::extract(document).beams.len() == 1;
			undo.restore(document);
			on
		};
		assert!(!ray(&bisected, &mut document, 1.2), "still forced off");
		assert!(ray(&bisected, &mut document, 1.5) && ray(&bisected, &mut document, 2.5), "forced on from 1.3, whatever the playback switches after");
		bisected.actions.iter_mut().for_each(|action| action.force = false);
		assert!(!ray(&bisected, &mut document, 2.5), "unforced, the last switch wins");
	}

	#[test]
	fn a_cframe_turns_on_the_way() {
		let quarter = cframe_json(Affine3A::from_rotation_y(std::f32::consts::FRAC_PI_2) * Affine3A::from_translation(Vec3::ZERO));
		let halfway = lerp_value(&cframe_json(Affine3A::IDENTITY), &quarter, 0.5);
		let numbers: Vec<f32> = halfway.as_array().unwrap().iter().map(|value| value.as_f64().unwrap() as f32).collect();
		let turned = affine(&numbers, Affine3A::IDENTITY).unwrap();
		// an eighth of a turn, still a rotation (lerping its numbers would shrink it)
		assert!((Vec3::from(turned.matrix3.x_axis).length() - 1.0).abs() < 1e-4);
		assert!((turned.matrix3.x_axis.x - std::f32::consts::FRAC_PI_4.cos()).abs() < 1e-4);
	}

	#[test]
	#[allow(clippy::excessive_precision)]
	fn a_held_key_stays_put() {
		// one of the rock clip's recorded keys (its rotation as the recording rounds it), held for a
		// second between equal keys, then a rise of a stud
		let key = [198.40267944335938, -3.4036407470703125, 202.14102172851562, -0.9160308837890625, -0.1452178955078125, 0.373870849609375, -0.0574798583984375, 0.970062255859375, 0.2359619140625, -0.3969573974609375, 0.1946563720703125, -0.8969573974609375];
		let key = affine(&key, Affine3A::IDENTITY).unwrap();
		let risen = Affine3A::from_translation(Vec3::Y) * key;
		let track = Track { referent: Ref::none(), rest: key, keys: vec![(0.0, key, None, None), (1.0, key, None, None), (1.5, risen, None, None)], physics_from: None };
		for frame in 0..=60 {
			assert_eq!(track.pose(frame as f32 / 60.0), key, "frame {frame}");
		}
		let halfway = Vec3::from(track.pose(1.25).translation) - Vec3::from(key.translation);
		assert!((halfway - Vec3::Y * 0.5).length() < 1e-4, "rises from it: {halfway}");
	}

	#[test]
	fn a_moving_part_keeps_its_random_draws() {
		// Studio draws a part's material offsets once per part and load, not again as it moves; r-object
		// draws them from the part's seed, which stays the one of where it was loaded whatever a
		// moment's motion, resizing or rounding makes of it. CrackedLava rocks held still between equal
		// keys changed their cracks from frame to frame: the lerp between the keys lands a bit off them
		// at some moments, and the offsets were drawn from that position.
		use crate::scene::build::{ModelBuilder, PartSpec};
		use crate::scene::extract::extract;
		let held = Vec3::new(198.40268, -3.4036407, 202.14102);
		let mut model = ModelBuilder::new("Rocks");
		model.part(&PartSpec { name: "Rock".into(), cframe: Affine3A::from_translation(held), material: 804, ..PartSpec::default() });
		let mut document = model.into_document();
		let at_rest = extract(&document).parts[0].clone();
		assert_eq!(at_rest.seed, crate::scene::part_seed(held, at_rest.size), "a still part's from where it is");
		// it rises 10 studs, growing, then stays between equal keys
		let key = |at: f32, position: Vec3| MotionKey { at, cframe: position.to_array().to_vec(), easing: None, direction: None };
		let playback = Playback {
			motion: vec![Motion { target: "Rocks.Rock".into(), keys: vec![key(0.0, held - Vec3::Y * 10.0), key(0.5, held), key(2.0, held)], relative: false, tagged: None, physics_from: None }],
			tweens: vec![spec::tween("Rocks.Rock.Size=4,2,2@0+0.5:Linear").unwrap()],
			..Default::default()
		};
		let mut moved = 0;
		for frame in 0..=120 {
			let time = frame as f32 / 60.0;
			let undo = state_at(&playback, &mut document, time);
			let part = extract(&document).parts[0].clone();
			assert_eq!(part.seed, at_rest.seed, "at {time} s");
			moved += (part.cframe != at_rest.cframe || part.size != at_rest.size) as usize;
			undo.restore(&mut document);
		}
		assert!(moved > 30, "it moved ({moved} frames)");
		// and in copies of the document (a clip's threads each change one), made before or while it moves
		let mut before = document.copy();
		let _ = state_at(&playback, &mut before, 0.25);
		assert_eq!(extract(&before).parts[0].seed, at_rest.seed);
		let undo = state_at(&playback, &mut document, 0.25);
		let during = document.copy();
		undo.restore(&mut document);
		assert_eq!(extract(&during).parts[0].seed, at_rest.seed);
	}

	#[test]
	fn a_tagged_motion_moves_only_the_tagged_sibling() {
		// a path names every same-named sibling: a map's "Models.Part" is one CameraFollow
		// mist host and 49 floors, and a clip's follower motion moved the floors to the camera too
		use crate::scene::build::{ModelBuilder, PartSpec};
		let mut model = ModelBuilder::new("Map");
		let host = model.part(&PartSpec { name: "Part".into(), transparency: 1.0, ..PartSpec::default() });
		let floor = model.part(&PartSpec { name: "Part".into(), cframe: Affine3A::from_translation(Vec3::new(50.0, 0.0, 0.0)), ..PartSpec::default() });
		let mut document = model.into_document();
		document.dom.get_by_ref_mut(host).unwrap().properties.insert(rbx_dom_weak::ustr("Tags"), Variant::Tags(rbx_dom_weak::types::Tags::from(vec!["CameraFollow".to_string()])));
		let key = |at: f32| MotionKey { at, cframe: vec![0.0, 100.0, 0.0], easing: None, direction: None };
		let playback = Playback { motion: vec![Motion { target: "Map.Part".into(), keys: vec![key(0.0), key(1.0)], relative: false, tagged: Some(super::super::follow::TAG.to_string()), physics_from: None }], ..Default::default() };
		let undo = state_at(&playback, &mut document, 0.5);
		assert_eq!(rest_cframe(&document, host).unwrap().translation.y, 100.0, "the tagged host moves");
		assert_eq!(Vec3::from(rest_cframe(&document, floor).unwrap().translation), Vec3::new(50.0, 0.0, 0.0), "its untagged sibling stays");
		undo.restore(&mut document);
	}

	/// What every reader of a content value draws (`props::content` over both its names).
	fn drawn(document: &Document, path: &str, property: &str) -> Option<String> {
		let instance = document.dom.get_by_ref(resolve(document, path).unwrap()[0]).unwrap();
		let names = crate::scene::load::content_names(instance.class.as_str(), property).unwrap();
		props::content(instance, &[names.content, names.legacy])
	}

	/// An effect as a file brings it: saved and read back, its images and meshes under their Content
	/// names alone (TextureContent, ImageContent, MeshContent).
	fn saved_effect() -> Document {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Content;
		let uri = |id: u32| Content::from_uri(format!("rbxassetid://{id}"));
		let mut model = ModelBuilder::new("Crater");
		let plane = model.part(&PartSpec { name: "Plane".into(), ..PartSpec::default() });
		model.child(plane, InstanceBuilder::new("Decal").with_name("Veins").with_property("TextureContent", uri(1)));
		model.child(plane, InstanceBuilder::new("Texture").with_name("Cracks").with_property("TextureContent", uri(2)));
		let a0 = model.child(plane, InstanceBuilder::new("Attachment").with_name("A0"));
		let a1 = model.child(plane, InstanceBuilder::new("Attachment").with_name("A1"));
		model.child(a0, InstanceBuilder::new("ParticleEmitter").with_name("Embers").with_property("TextureContent", uri(3)));
		model.child(plane, InstanceBuilder::new("Beam").with_name("Arc").with_property("Attachment0", a0).with_property("Attachment1", a1).with_property("TextureContent", uri(4)));
		model.child(plane, InstanceBuilder::new("Trail").with_name("Streak").with_property("Attachment0", a0).with_property("Attachment1", a1).with_property("TextureContent", uri(5)));
		let rock = model.part(&PartSpec { class: "MeshPart", name: "Rock".into(), ..PartSpec::default() });
		model.set(rock, "MeshContent", uri(6));
		model.set(rock, "TextureContent", uri(7));
		let gui = model.child(plane, InstanceBuilder::new("SurfaceGui").with_name("Sign"));
		model.child(gui, InstanceBuilder::new("ImageLabel").with_name("Icon").with_property("ImageContent", uri(8)));
		crate::scene::load::read_bytes(&model.to_rbxm().unwrap()).unwrap()
	}

	#[test]
	fn a_content_id_sets_the_content_drawn() {
		// a reused crater plane's Decal swapped to ember veins with `set {"Texture": ...}` kept its
		// old image: the set landed on a Texture property beside the TextureContent r-object draws from
		let mut document = saved_effect();
		let swaps = [
			("Crater.Plane.Veins", "Texture", 11),
			("Crater.Plane.Cracks", "Texture", 12),
			("Crater.Plane.A0.Embers", "Texture", 13),
			("Crater.Plane.Arc", "Texture", 14),
			("Crater.Plane.Streak", "Texture", 15),
			("Crater.Rock", "MeshId", 16),
			("Crater.Rock", "TextureID", 17),
			("Crater.Plane.Sign.Icon", "Image", 18),
		];
		let before: Vec<Option<String>> = swaps.iter().map(|(path, property, _)| drawn(&document, path, property)).collect();
		let playback = Playback {
			actions: swaps.iter().map(|(path, property, id)| Action { at: 0.2, target: path.to_string(), set: [(property.to_string(), serde_json::json!(format!("rbxassetid://{id}")))].into(), ..Default::default() }).collect(),
			..Default::default()
		};
		let undo = state_at(&playback, &mut document, 0.3);
		for (path, property, id) in swaps {
			assert_eq!(drawn(&document, path, property), Some(format!("rbxassetid://{id}")), "{path}.{property}");
		}
		// and what the scene takes from them: the emitter's, beam's and trail's textures, the GUI's image, drawn from its own
		let scene = crate::scene::extract::extract(&document);
		assert_eq!(scene.particles.iter().find(|emitter| emitter.path.ends_with("Embers")).unwrap().texture.as_deref(), Some("rbxassetid://13"));
		assert_eq!(scene.beams[0].texture.as_deref(), Some("rbxassetid://14"));
		assert_eq!(scene.trails[0].texture.as_deref(), Some("rbxassetid://15"));
		let crate::scene::guis::ViewportKind::Image(icon) = &scene.guis[0].viewports[0].kind else { panic!("the Sign's image is drawn from its own texture") };
		assert_eq!(icon.image, "rbxassetid://18");
		// the old names stay out of the file's instances, and everything goes back
		let legacy = ["Texture", "TextureID", "MeshId", "Image"].map(rbx_dom_weak::ustr);
		assert!(document.dom.descendants().all(|instance| legacy.iter().all(|name| !instance.properties.contains_key(name))));
		undo.restore(&mut document);
		let after: Vec<Option<String>> = swaps.iter().map(|(path, property, _)| drawn(&document, path, property)).collect();
		assert_eq!(after, before);
	}

	fn character_mesh_rig(ids: bool) -> (Document, Ref) {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{Content, Enum};
		let mut model = ModelBuilder::new("Rig");
		let root = model.model;
		model.child(root, InstanceBuilder::new("Humanoid"));
		let mesh = InstanceBuilder::new("CharacterMesh").with_name("Look").with_property("BodyPart", Enum::from_u32(1));
		let mesh = if ids {
			mesh.with_property("MeshId", 11i64).with_property("BaseTextureId", 12i64).with_property("OverlayTextureId", 13i64)
		} else {
			mesh.with_property("MeshContent", Content::from_uri("rbxassetid://11"))
				.with_property("BaseTextureContent", Content::from_uri("rbxassetid://12"))
				.with_property("OverlayTextureContent", Content::from_uri("rbxassetid://13"))
		};
		let look = model.child(root, mesh);
		model.part(&PartSpec { name: "Torso".into(), size: Vec3::new(2.0, 2.0, 1.0), ..Default::default() });
		(model.into_document(), look)
	}

	fn check_character_mesh(document: &Document, mesh_id: i64, texture_id: Option<i64>) {
		let scene = crate::scene::extract::extract(document);
		let torso = scene.parts.iter().find(|part| part.path.ends_with("Torso")).unwrap();
		let uri = |id| format!("rbxassetid://{id}");
		assert!(matches!(&torso.geometry, crate::scene::Geometry::MeshPart { mesh, .. } if mesh == &uri(mesh_id)));
		assert_eq!(torso.texture, texture_id.map(uri));
	}

	/// CharacterMesh.MeshContent and BaseTextureContent: "the two stay in sync." For OverlayTextureContent,
	/// "Setting either OverlayTextureContent or Class.CharacterMesh.OverlayTextureId updates the other".
	/// Source: docs https://create.roblox.com/docs/reference/engine/classes/CharacterMesh
	#[test]
	fn character_mesh_ids_and_content_share_the_r6_limbs_timeline() {
		use serde_json::json;
		let set = |at: f32, property: &str, value| Action { at, target: "Rig.Look".into(), set: [(property.to_string(), value)].into(), ..Default::default() };
		let large = 9_007_199_254_740_993i64;
		let playback = Playback {
			actions: vec![
				set(0.1, "MeshId", json!(large)),
				set(0.1, "BaseTextureId", json!(22)),
				set(0.1, "OverlayTextureId", json!(0)),
				set(0.2, "MeshContent", json!("rbxassetid://31")),
				set(0.2, "OverlayTextureContent", json!("rbxassetid://33")),
				set(0.3, "OverlayTextureContent", json!("")),
				set(0.4, "BaseTextureContent", json!("")),
				set(0.5, "MeshId", json!({"initial": true})),
				set(0.5, "BaseTextureContent", json!({"initial": true})),
			],
			..Default::default()
		};
		for ids in [false, true] {
			let (mut document, look) = character_mesh_rig(ids);
			for (time, mesh, texture) in [(0.15, large, Some(22)), (0.25, 31, Some(33)), (0.35, 31, Some(22)), (0.45, 31, None), (0.55, 11, Some(12))] {
				let undo = state_at(&playback, &mut document, time);
				check_character_mesh(&document, mesh, texture);
				let props = &document.dom.get_by_ref(look).unwrap().properties;
				let Some(Variant::Content(content)) = props.get(&rbx_dom_weak::ustr("MeshContent")) else { panic!("missing MeshContent") };
				assert_eq!(content.as_uri(), Some(format!("rbxassetid://{mesh}").as_str()));
				if ids {
					assert_eq!(props.get(&rbx_dom_weak::ustr("MeshId")), Some(&Variant::Int64(mesh)));
				}
				undo.restore(&mut document);
				check_character_mesh(&document, 11, Some(13));
			}
		}
	}

	#[test]
	fn character_mesh_ids_and_content_keep_their_types() {
		use serde_json::json;
		let (document, _) = character_mesh_rig(false);
		for (name, value) in [("MeshContent", json!(42)), ("MeshId", json!("rbxassetid://42")), ("BaseTextureId", json!(u64::MAX)), ("OverlayTextureId", json!(1.5))] {
			let action = Action { target: "Rig.Look".into(), set: [(name.to_string(), value)].into(), ..Default::default() };
			let playback = Playback { actions: vec![action], ..Default::default() };
			assert!(playback.resolve(&document).is_err(), "{name}");
		}
	}

	#[test]
	fn character_mesh_numeric_keys_step_like_content_and_keep_the_exact_id() {
		use serde_json::json;
		let large = 9_007_199_254_740_993i64;
		let (mut document, look) = character_mesh_rig(true);
		for property in ["MeshId", "MeshContent"] {
			let key = |at, id: i64| TweenKey {
				at,
				value: if property == "MeshId" { json!(id) } else { json!(format!("rbxassetid://{id}")) },
				..Default::default()
			};
			let tween = Tween { target: "Rig.Look".into(), property: property.into(), keys: vec![key(0.0, 11), key(1.0, large)], ..Default::default() };
			let playback = Playback { tweens: vec![tween], ..Default::default() };
			for (time, mesh) in [(0.5, 11), (1.0, large), (1.1, large)] {
				let undo = state_at(&playback, &mut document, time);
				check_character_mesh(&document, mesh, Some(13));
				let props = &document.dom.get_by_ref(look).unwrap().properties;
				assert_eq!(props.get(&rbx_dom_weak::ustr("MeshId")), Some(&Variant::Int64(mesh)));
				undo.restore(&mut document);
			}
		}
	}

	/// CharacterMesh.OverlayTextureContent: "both reflect the same texture."
	/// Source: docs https://create.roblox.com/docs/reference/engine/classes/CharacterMesh
	#[test]
	fn character_mesh_keys_and_live_changes_update_both_names() {
		use serde_json::json;
		let (mut document, look) = character_mesh_rig(true);
		let keys = Playback {
			tweens: vec![Tween {
				target: "Rig.Look".into(),
				property: "OverlayTextureContent".into(),
				keys: vec![TweenKey { at: 0.0, value: json!(""), ..Default::default() }],
				..Default::default()
			}],
			..Default::default()
		};
		let undo = state_at(&keys, &mut document, 0.0);
		check_character_mesh(&document, 11, Some(12));
		undo.restore(&mut document);

		let mut playback = Playback { frames: Some(vec![0.0]), ..Default::default() };
		let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.0, false, false).unwrap();
		for (at, name, value, id) in [(0.1, "OverlayTextureContent", json!("rbxassetid://23"), 23), (0.2, "OverlayTextureId", json!(0), 0)] {
			playback.frames.as_mut().unwrap().push(at);
			playback.actions.push(Action { at, target: "Rig.Look".into(), set: [(name.to_string(), value)].into(), ..Default::default() });
			overlay.switch_to_file(&mut document);
			let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
			assert_eq!(grown.anew, None);
			overlay.switch_to_applied(&mut document);
			live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
			check_character_mesh(&document, 11, Some(if id == 0 { 12 } else { id }));
			let props = &document.dom.get_by_ref(look).unwrap().properties;
			assert_eq!(props.get(&rbx_dom_weak::ustr("OverlayTextureId")), Some(&Variant::Int64(id)));
		}
		overlay.switch_to_file(&mut document);
		check_character_mesh(&document, 11, Some(13));
	}

	#[test]
	fn material_properties_play_back_under_either_name() {
		use rbx_dom_weak::{InstanceBuilder, WeakDom, ustr};
		use serde_json::json;

		let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
		let root = dom.root_ref();
		let block = InstanceBuilder::new("Part").with_name("Block").with_property("CFrame", crate::scene::build::cframe(glam::Affine3A::IDENTITY));
		let part = dom.insert(root, block.with_property("MaterialVariantSerialized", "Saved"));
		let service = dom.insert(root, InstanceBuilder::new("MaterialService").with_name("MaterialService").with_property("Use2022MaterialsXml", true));
		let mut document = Document::new(dom);
		let set = |at, target: &str, property: &str, value| Action { at, target: target.into(), set: [(property.to_owned(), value)].into(), ..Default::default() };
		let playback = Playback {
			actions: vec![
				set(1.0, "Block", "MaterialVariant", json!("Other")),
				set(1.0, "MaterialService", "Use2022Materials", json!(false)),
				set(2.0, "Block", "MaterialVariantSerialized", json!("Third")),
				set(2.0, "MaterialService", "Use2022MaterialsXml", json!(true)),
				set(3.0, "Block", "MaterialVariant", json!("")),
				set(3.0, "MaterialService", "Use2022Materials", json!(false)),
				set(4.0, "Block", "MaterialVariant", json!({"initial": true})),
				set(4.0, "MaterialService", "Use2022Materials", json!({"initial": true})),
			],
			..Default::default()
		};
		for (time, name, modern) in [(0.0, "Saved", true), (1.0, "Other", false), (2.0, "Third", true), (3.0, "", false), (4.0, "Saved", true)] {
			let undo = state_at(&playback, &mut document, time);
			let scene = crate::scene::extract::extract(&document);
			assert_eq!(scene.parts[0].material_variant, name, "at {time} s");
			assert_eq!(scene.materials.use_2022, modern, "at {time} s");
			undo.restore(&mut document);
			assert!(!document.dom.get_by_ref(part).unwrap().properties.contains_key(&ustr("MaterialVariant")));
			assert!(!document.dom.get_by_ref(service).unwrap().properties.contains_key(&ustr("Use2022Materials")));
		}
	}

	#[test]
	fn either_name_of_a_content_value_plays_back() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::ContentId;
		// the Content name on a file's instance; the old name and the Content name are one timeline
		let mut document = saved_effect();
		let set = |at: f32, property: &str, value: serde_json::Value| Action { at, target: "Crater.Plane.Sign.Icon".into(), set: [(property.to_string(), value)].into(), ..Default::default() };
		let playback = Playback {
			actions: vec![
				set(0.2, "ImageContent", serde_json::json!("rbxassetid://21")),
				set(0.4, "Image", serde_json::json!("rbxassetid://22")),
				set(0.6, "ImageContent", serde_json::json!({"initial": true})),
				set(0.8, "Image", serde_json::json!("")),
			],
			..Default::default()
		};
		for (time, expected) in [(0.1, Some("rbxassetid://8")), (0.3, Some("rbxassetid://21")), (0.5, Some("rbxassetid://22")), (0.7, Some("rbxassetid://8")), (0.9, None)] {
			let undo = state_at(&playback, &mut document, time);
			assert_eq!(drawn(&document, "Crater.Plane.Sign.Icon", "Image").as_deref(), expected, "at {time} s");
			undo.restore(&mut document);
		}
		// a flipbook: keys under the old name switch the image at each key
		let flipbook = Playback {
			tweens: vec![Tween {
				target: "Crater.Plane.Veins".into(),
				property: "Texture".into(),
				keys: (0..3).map(|frame| TweenKey { at: frame as f32 * 0.1, value: serde_json::json!(format!("rbxassetid://{}", 30 + frame)), ..Default::default() }).collect(),
				..Default::default()
			}],
			..Default::default()
		};
		for (time, frame) in [(0.0, 30), (0.15, 31), (0.2, 32), (0.5, 32)] {
			let undo = state_at(&flipbook, &mut document, time);
			assert_eq!(drawn(&document, "Crater.Plane.Veins", "Texture"), Some(format!("rbxassetid://{frame}")), "at {time} s");
			undo.restore(&mut document);
		}
		// a model built in code under the old name alone (Lune's way): the Content name sets it, both
		// names hold the new value, and an empty one draws none
		let mut model = ModelBuilder::new("Built");
		let part = model.part(&PartSpec { name: "Plane".into(), ..PartSpec::default() });
		model.child(part, InstanceBuilder::new("Decal").with_name("Veins").with_property("Texture", ContentId::from("rbxassetid://1")));
		let mut built = model.into_document();
		let playback = Playback {
			actions: vec![
				Action { at: 0.1, target: "Built.Plane.Veins".into(), set: [("TextureContent".to_string(), serde_json::json!("rbxassetid://2"))].into(), ..Default::default() },
				Action { at: 0.3, target: "Built.Plane.Veins".into(), set: [("Texture".to_string(), serde_json::json!(""))].into(), ..Default::default() },
			],
			..Default::default()
		};
		assert_eq!(drawn(&built, "Built.Plane.Veins", "Texture").as_deref(), Some("rbxassetid://1"));
		let undo = state_at(&playback, &mut built, 0.2);
		assert_eq!(drawn(&built, "Built.Plane.Veins", "Texture").as_deref(), Some("rbxassetid://2"));
		let decal = built.dom.get_by_ref(resolve(&built, "Built.Plane.Veins").unwrap()[0]).unwrap();
		assert_eq!(decal.properties.get(&rbx_dom_weak::ustr("Texture")), Some(&Variant::ContentId(ContentId::from("rbxassetid://2"))));
		undo.restore(&mut built);
		let undo = state_at(&playback, &mut built, 0.4);
		assert_eq!(drawn(&built, "Built.Plane.Veins", "Texture"), None);
		undo.restore(&mut built);
		assert_eq!(drawn(&built, "Built.Plane.Veins", "Texture").as_deref(), Some("rbxassetid://1"));
	}

	/// A relative local path, the file's or one a playback sets, is read from the folder the document
	/// names ([`Document::read_relative_to`]: a job's caller's working directory), never the
	/// process's (a service's state dir): `file://` and the absolute path, `%` escaped for its readers,
	/// a `#` fragment kept. Assets and absolute paths stay as they are.
	#[test]
	fn relative_local_paths_are_read_from_the_documents_folder() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{Content, ContentId};
		let folder = std::env::temp_dir().join(format!("r-object-relative-{}-100%", std::process::id()));
		std::fs::create_dir_all(&folder).unwrap();
		std::fs::write(folder.join("Loose.png"), b"").unwrap();
		let absolute = folder.join("Absolute.png").display().to_string();
		let mut model = ModelBuilder::new("Built");
		let plane = model.part(&PartSpec { name: "Plane".into(), ..PartSpec::default() });
		let decals = [("Path", "output/a.png"), ("Uri", "file://output/b.png"), ("Lod", "./c.mesh#lod=2"), ("Loose", "Loose.png"), ("Asset", "rbxassetid://5"), ("Absolute", absolute.as_str()), ("Unknown", "Nothing.png")];
		for (name, uri) in decals {
			model.child(plane, InstanceBuilder::new("Decal").with_name(name).with_property("TextureContent", Content::from_uri(uri)));
		}
		model.child(plane, InstanceBuilder::new("Decal").with_name("Legacy").with_property("Texture", ContentId::from("output/d.png")));
		let mut document = model.into_document();
		assert_eq!(document.read_relative_to(&folder), 5);
		let file = |relative: &str| format!("file://{}", std::path::absolute(folder.join(relative)).unwrap().display().to_string().replace('%', "%25"));
		for (name, expected) in [
			("Path", file("output/a.png")),
			("Uri", file("output/b.png")),
			("Lod", format!("{}#lod=2", file("c.mesh"))),
			("Loose", file("Loose.png")),
			("Asset", "rbxassetid://5".into()),
			("Absolute", absolute.clone()),
			("Unknown", "Nothing.png".into()),
			("Legacy", file("output/d.png")),
		] {
			assert_eq!(drawn(&document, &format!("Built.Plane.{name}"), "Texture"), Some(expected), "{name}");
		}
		// as the renderers read it back: the folder's own path, `%` and all
		let read = drawn(&document, "Built.Plane.Path", "Texture").unwrap();
		assert_eq!(r_object_assets::ContentId::parse(&read).unwrap(), r_object_assets::ContentId::File(std::path::absolute(folder.join("output/a.png")).unwrap()));
		// a playback's set is read from there too
		let playback = Playback { actions: vec![Action { at: 0.1, target: "Built.Plane.Asset".into(), set: [("TextureContent".to_string(), serde_json::json!("output/later.png"))].into(), ..Default::default() }], ..Default::default() };
		let undo = state_at(&playback, &mut document, 0.2);
		assert_eq!(drawn(&document, "Built.Plane.Asset", "Texture"), Some(file("output/later.png")));
		undo.restore(&mut document);
		assert_eq!(drawn(&document, "Built.Plane.Asset", "Texture").as_deref(), Some("rbxassetid://5"));
		let _ = std::fs::remove_dir_all(&folder);
	}

	/// A mirror effect's floor rings as its recording brings them: a SurfaceGui on the top of a
	/// clear plate it is adorned to, its rings hidden and 0 in size in the file, a pool of light shown
	/// from the start; saved and read back, as a recording tool hands r-object a recording's scene.
	fn floor_rings() -> Document {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{Content, Enum, UDim, UDim2, Vector2};
		let square = |scale: f32| UDim2::new(UDim::new(scale, 0), UDim::new(scale, 0));
		let image = |name: &str, visible: bool, size: f32| {
			InstanceBuilder::new("ImageLabel")
				.with_name(name)
				.with_property("Visible", visible)
				.with_property("Size", square(size))
				.with_property("Position", square(0.5))
				.with_property("AnchorPoint", Vector2::new(0.5, 0.5))
				.with_property("BackgroundTransparency", 1.0f32)
				.with_property("ImageContent", Content::from_uri("rbxassetid://123456789"))
		};
		let mut model = ModelBuilder::new("Live");
		let plate = model.part(&PartSpec { name: "HeartFloor".into(), size: Vec3::new(26.0, 0.1, 26.0), transparency: 1.0, ..PartSpec::default() });
		let root = model.model;
		let gui = InstanceBuilder::new("SurfaceGui").with_name("FloorRings").with_property("Adornee", Variant::Ref(plate)).with_property("Face", Enum::from_u32(1)).with_property("SizingMode", Enum::from_u32(1)).with_property("PixelsPerStud", 24.0f32);
		let gui = model.child(root, gui);
		for (name, visible, size) in [("Ring1", false, 0.0), ("Ring2", false, 0.0), ("Pool", true, 0.75)] {
			model.child(gui, image(name, visible, size));
		}
		crate::scene::load::read_bytes(&model.to_rbxm().unwrap()).unwrap()
	}

	#[test]
	fn a_surface_guis_content_follows_the_playback() {
		// the recording's ring: shown and turned at 0.88 s, its Size, ImageTransparency and ImageColor3
		// keyed. Its content is read again at every moment, so r-interface draws a new image whenever the
		// playback changes it
		let mut document = floor_rings();
		let recording: Playback = serde_json::from_value(serde_json::json!({
			"actions": [
				{"at": 0.88333, "target": "Live.FloorRings.Ring1", "set": {"Rotation": 345.0}},
				{"at": 0.88333, "target": "Live.FloorRings.Ring1", "set": {"Visible": true}}
			],
			"tweens": [
				{"target": "Live.FloorRings.Ring1", "property": "Size", "keys": [
					{"at": 0.86667, "value": [0.0, 0, 0.0, 0]}, {"at": 1.16667, "value": [0.17, 0, 0.17, 0]}, {"at": 2.0, "value": [0.33767, 0, 0.33767, 0]}]},
				{"target": "Live.FloorRings.Ring1", "property": "ImageTransparency", "keys": [
					{"at": 0.86667, "value": 0.0}, {"at": 0.88333, "value": 0.15}, {"at": 2.0, "value": 0.56402}]},
				{"target": "Live.FloorRings.Ring1", "property": "ImageColor3", "keys": [
					{"at": 0.86667, "value": [1.0, 1.0, 1.0]}, {"at": 2.0, "value": [1.0, 0.67827, 0.31087]}]}
			]
		}))
		.unwrap();
		// the GUI r-interface draws at a moment (read back as a model of its own), its content hash and the
		// scene's warnings
		let drawn = |playback: &Playback, document: &mut Document, time: f32| -> (Document, u64, Vec<String>) {
			let undo = state_at(playback, document, time);
			let scene = crate::scene::extract::extract(document);
			undo.restore(document);
			assert_eq!(scene.guis.len(), 1, "at {time} s: {:?}", scene.warnings);
			(crate::scene::load::read_bytes(&scene.guis[0].content).unwrap(), scene.guis[0].content_hash, scene.warnings)
		};
		let label = |gui: &Document, name: &str| {
			let instance = gui.dom.get_by_ref(resolve(gui, &format!("FloorRings.{name}")).unwrap()[0]).unwrap();
			(props::bool(instance, "Visible", true), props::udim2(instance, "Size").unwrap(), props::f32(instance, "Rotation", f32::NAN))
		};
		// the colour and the opacity of each image it shows, drawn from their own textures
		let tints = |document: &mut Document, time: f32| -> Vec<[f32; 4]> {
			let undo = state_at(&recording, document, time);
			let scene = crate::scene::extract::extract(document);
			undo.restore(document);
			scene.guis[0].viewports.iter().map(|viewport| viewport.tint).collect()
		};
		let as_authored = crate::scene::extract::extract(&document).guis[0].content_hash;
		let (before, hash_before, _) = drawn(&recording, &mut document, 0.5);
		assert_eq!(label(&before, "Ring1"), (false, [0.0; 4], 0.0), "hidden before 0.88 s");
		assert_eq!(tints(&mut document, 0.5), [[1.0; 4]], "the Pool alone");
		assert!(label(&before, "Pool").0);
		assert_eq!(drawn(&recording, &mut document, 0.2).1, hash_before, "one image while nothing changes");
		let (after, hash_after, warnings) = drawn(&recording, &mut document, 1.2);
		let (visible, size, rotation) = label(&after, "Ring1");
		assert!(visible && rotation == 345.0, "shown and turned at 1.2 s");
		// 0.04 of the way from 0.17 to 0.33767 (4.6 studs of the 26-stud plate)
		assert!((size[0] - 0.176707).abs() < 1e-4 && size[0] == size[2] && size[1] == 0.0 && size[3] == 0.0, "{size:?}");
		// 0.29 of the way from white, 0.28 from 0.15 to 0.56402 see-through, each in 8 bits
		assert_eq!(tints(&mut document, 1.2), [[1.0, 231.0 / 255.0, 204.0 / 255.0, 187.0 / 255.0], [1.0; 4]]);
		assert_ne!(hash_after, hash_before, "a new image for r-interface");
		assert!(warnings.is_empty(), "{warnings:?}");
		assert_eq!(crate::scene::extract::extract(&document).guis[0].content_hash, as_authored, "put back");

		// the command line's JSON arrays, as a playback file writes them
		let mut shown = recording.clone();
		shown.actions.extend([spec::set("Live.FloorRings.Ring2.Visible=true@0.5").unwrap(), spec::set("Live.FloorRings.Ring2.Size=[0.3,0,0.3,0]@0.5").unwrap()]);
		let (gui, _, warnings) = drawn(&shown, &mut document, 1.2);
		let (visible, size, ..) = label(&gui, "Ring2");
		assert!(visible && size == [0.3, 0.0, 0.3, 0.0], "{size:?}");
		assert!(warnings.is_empty(), "{warnings:?}");
		// a value no UDim2 takes is an error naming the property and the forms it takes
		let mut wrong = recording.clone();
		wrong.actions.push(spec::set("Live.FloorRings.Ring2.Size=big@0.5").unwrap());
		let error = Playback { time: 1.2, ..wrong }.resolve(&document).unwrap().apply_state(&mut document).err().map(|error| format!("{error:#}"));
		assert_eq!(error.as_deref(), Some("playback: Live.FloorRings.Ring2.Size: \"big\" is not a UDim2 ([xScale, xOffset, yScale, yOffset])"));
	}

	/// Emitters as effects carry them: EmitCount / EmitDelay / EmitDuration attributes, one
	/// streaming from the file.
	fn attributed_effect() -> Document {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Attributes;
		let mut model = ModelBuilder::new("Hit");
		let core = model.part(&PartSpec { name: "Core".into(), ..PartSpec::default() });
		let emitter = |name: &str, enabled: bool, attributes: &[(&str, f64)]| {
			let attributes = attributes.iter().fold(Attributes::new(), |all, (name, value)| all.with(*name, Variant::Float64(*value)));
			InstanceBuilder::new("ParticleEmitter").with_name(name).with_property("Enabled", enabled).with_property("Rate", 30.0f32).with_property("Attributes", attributes)
		};
		model.child(core, emitter("Both", false, &[("EmitCount", 3.0), ("EmitDelay", 0.2), ("EmitDuration", 0.3)]));
		model.child(core, emitter("Plain", false, &[]));
		model.child(core, emitter("Late", false, &[("EmitDelay", 0.2)]));
		model.child(core, emitter("Held", false, &[("EmitDuration", 0.4)]));
		model.child(core, emitter("Stream", true, &[]));
		model.into_document()
	}

	/// Per emitter, its bursts (time, count) and whether it is enabled at each moment asked.
	type Timing = BTreeMap<String, (Vec<(f32, u32)>, Vec<bool>)>;

	/// Each emitter's [`Timing`] at `moments` for an emit of `mode` at `at`.
	fn emit_timing(document: &Document, mode: &str, at: f32, moments: &[f32]) -> Timing {
		let playback = Playback { time: 1.0, actions: vec![Action { at, target: "Hit".into(), emit: Some(Emit::Mode(mode.into())), ..Default::default() }], ..Default::default() };
		let resolved = playback.resolve(document).unwrap();
		let mut timing = BTreeMap::new();
		for name in ["Both", "Plain", "Late", "Held", "Stream"] {
			let timeline = &resolved.timelines[&resolve(document, &format!("Hit.Core.{name}")).unwrap()[0]];
			let bursts = timeline.emits.iter().map(|burst| ((burst.at * 60.0).round() / 60.0, burst.count)).collect();
			timing.insert(name.to_string(), (bursts, moments.iter().map(|&moment| timeline.enabled_at(moment)).collect()));
		}
		timing
	}

	#[test]
	fn emits_by_attributes_follow_the_games_helpers() {
		let document = attributed_effect();
		let moments = [0.1, 0.25, 0.35, 0.45, 0.6];
		type Row<'a> = (&'a str, Vec<(f32, u32)>, [bool; 5]);
		let expect = |rows: [Row; 5]| -> Timing { rows.into_iter().map(|(name, bursts, enabled)| (name.to_string(), (bursts, enabled.to_vec()))).collect() };
		let (off, on) = (false, true);
		// "attributes": EmitCount after EmitDelay; Enabled from the call
		// until EmitDuration after it, 0 without one, the file's stream too
		assert_eq!(
			emit_timing(&document, "attributes", 0.0, &moments),
			expect([
				("Both", vec![(0.2, 3)], [on, on, off, off, off]),
				("Plain", vec![(0.0, 5)], [off; 5]),
				("Late", vec![(0.2, 5)], [off; 5]),
				("Held", vec![(0.0, 5)], [on, on, on, off, off]),
				("Stream", vec![(0.0, 5)], [off; 5]),
			])
		);
		// "immediate": the same, its EmitDelay not waited for
		assert_eq!(
			emit_timing(&document, "immediate", 0.0, &moments),
			expect([
				("Both", vec![(0.0, 3)], [on, on, off, off, off]),
				("Plain", vec![(0.0, 5)], [off; 5]),
				("Late", vec![(0.0, 5)], [off; 5]),
				("Held", vec![(0.0, 5)], [on, on, on, off, off]),
				("Stream", vec![(0.0, 5)], [off; 5]),
			])
		);
		// the cutscene library: after EmitDelay, enabled for EmitDuration or else emitted (16 without
		// an EmitCount); what streams from the file goes on
		assert_eq!(
			emit_timing(&document, "cutscene", 0.0, &moments),
			expect([
				("Both", vec![], [off, on, on, on, off]),
				("Plain", vec![(0.0, 16)], [off; 5]),
				("Late", vec![(0.2, 16)], [off; 5]),
				("Held", vec![], [on, on, on, off, off]),
				("Stream", vec![(0.0, 16)], [on; 5]),
			])
		);
		// the calibration runs' (r-object's rule before): EmitCount after EmitDelay, enabled from then
		assert_eq!(
			emit_timing(&document, "delayed", 0.0, &moments),
			expect([
				("Both", vec![(0.2, 3)], [off, on, on, on, off]),
				("Plain", vec![(0.0, 5)], [off; 5]),
				("Late", vec![(0.2, 5)], [off; 5]),
				("Held", vec![(0.0, 5)], [on, on, on, off, off]),
				("Stream", vec![(0.0, 5)], [on; 5]),
			])
		);
		// an emit later in the timeline counts from its call
		let later = emit_timing(&document, "attributes", 0.5, &[0.45, 0.55, 0.75, 0.85]);
		assert_eq!(later["Both"], (vec![(0.7, 3)], vec![false, true, true, false]));
		assert!(Playback { actions: vec![Action { target: "Hit".into(), emit: Some(Emit::Mode("sparkle".into())), ..Default::default() }], ..Default::default() }.resolve(&document).is_err());
	}

	/// A burst past what is made of one is cut there, as it is made: in a still, and in a live scene, which goes on from it
	/// with its next frames. What comes after it keeps its place as if all of the burst were there.
	#[test]
	fn a_burst_past_the_most_that_is_made_of_one_is_cut() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;

		assert_eq!([0, 1, 1 << 20, (1 << 20) + 1, u32::MAX].map(|count| made_of_burst(count, None)), [0, 1, 1 << 20, 1 << 20, 1 << 20]);
		assert_eq!([0, 1, 1 << 19, (1 << 19) + 1, u32::MAX].map(|count| made_of_burst(count, Some(2))), [0, 2, 1 << 20, 1 << 20, 1 << 20]);
		assert_eq!((made_of_burst(3, Some(0)), made_of_burst(1 << 31, Some(2)), made_of_burst(u32::MAX, Some(u32::MAX))), (0, 1 << 20, 1 << 20));

		const EMITTED: u32 = 5_000_000;
		let mut model = ModelBuilder::new("Fx");
		let core = model.part(&PartSpec { name: "Core".into(), ..PartSpec::default() });
		model.child(core, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 60.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		let mut document = model.into_document();
		let playback = |last: usize| {
			let frame = |index: usize| index as f32 / 60.0;
			let burst = |(index, count)| Action { at: frame(index), target: "Fx.Core.Dust".into(), emit: Some(Emit::Count(count)), ..Default::default() };
			Playback {
				time: frame(last),
				frames: Some((0..=last).map(frame).collect()),
				actions: [(1, 1), (4, EMITTED), (6, 1)].into_iter().filter(|&(index, _)| index <= last).map(burst).collect(),
				..Default::default()
			}
		};
		// each burst's births: how many, and the first's and the last's place among the emitter's spawns
		let bursts = |scene: &Scene| -> Vec<(u64, u64, u64)> {
			let mut bursts: Vec<(u64, u64, u64)> = Vec::new();
			for birth in scene.particles[0].births.as_ref().unwrap().iter().filter(|birth| birth.stream >= 1 << 40) {
				let (burst, index) = (((birth.stream - (1 << 40)) >> 20) as usize, birth.stream & ((1 << 20) - 1));
				if burst == bursts.len() {
					bursts.push((0, birth.index, 0));
				}
				let of = &mut bursts[burst];
				assert_eq!((index, birth.index), (of.0, of.1 + index));
				*of = (of.0 + 1, of.1, birth.index);
			}
			bursts
		};
		let still = bursts(&drawn_scene(&playback(7).resolve(&document).unwrap(), &mut document));
		assert_eq!(still.iter().map(|burst| burst.0).collect::<Vec<_>>(), [1, 1 << 20, 1]);
		assert!(still[2].1 >= still[1].1 + u64::from(EMITTED), "{still:?}");

		let start = playback(3);
		let (mut live, mut overlay) = LiveState::new_in_place(&start, &mut document, start.time, true, true).unwrap();
		live.resolved().apply_history(&document, &mut crate::scene::extract::extract(&document));
		for last in 4..=7 {
			overlay.switch_to_file(&mut document);
			let grown = live.grow(&playback(last), &document, &[], &[], &[]).unwrap();
			assert_eq!(grown.anew, None);
			overlay.switch_to_applied(&mut document);
			live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
			// (its own frame is not drawn: the next one makes the burst as it goes on)
			if last == 4 {
				continue;
			}
			let mut scene = crate::scene::extract::extract(&document);
			let kept = live.resolved().apply_history_timed(&document, &mut scene).emitters_kept;
			assert_eq!((kept, bursts(&scene).as_slice()), if last == 5 { (1, &still[..2]) } else { (u64::from(last == 7), &still[..]) }, "frame {last}");
		}
	}

	#[test]
	fn emitters_stream_through_their_window() {
		// the particles drawn at 0.6 s: the window's Rate stream and the bursts (Lifetime 5-10 s)
		let mut document = attributed_effect();
		let births = |document: &mut Document, mode: &str| -> BTreeMap<String, usize> {
			let playback = Playback { time: 0.6, actions: vec![Action { target: "Hit".into(), emit: Some(Emit::Mode(mode.into())), ..Default::default() }], ..Default::default() };
			let resolved = playback.resolve(document).unwrap();
			let scene = drawn_scene(&resolved, document);
			scene.particles.iter().map(|emitter| (emitter.path.rsplit('.').next().unwrap().to_string(), emitter.births.as_ref().map_or(0, |births| births.len()))).collect()
		};
		let effect_utils = births(&mut document, "attributes");
		// Both: 0.3 s of Rate 30 from the call (9, a frame either way) and its burst of 3; Held 0.4 s
		// and 5; the file's stream switched off at once: its burst alone
		assert!((11..=13).contains(&effect_utils["Both"]), "{effect_utils:?}");
		assert!((16..=18).contains(&effect_utils["Held"]), "{effect_utils:?}");
		assert_eq!((effect_utils["Plain"], effect_utils["Late"], effect_utils["Stream"]), (5, 5, 5));
		let cutscene = births(&mut document, "cutscene");
		// Both: 0.3 s of Rate 30 from its delay, no burst; the stream runs on for 0.6 s
		assert!((8..=10).contains(&cutscene["Both"]), "{cutscene:?}");
		assert!(cutscene["Stream"] >= 16 + 16, "{cutscene:?}");
	}

	#[test]
	fn emitters_out_of_the_viewers_view_stand_still() {
		// particle-offscreen: a Rate 10 stream and a burst at 0.2 s while the camera looks away, the
		// camera on them from 1 s: at 1.5 s the stream has emitted for 0.5 s and the burst aged 0.5 s
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let anchor = model.part(&PartSpec { name: "Anchor".into(), size: Vec3::splat(0.2), ..PartSpec::default() });
		let attachment = model.child(anchor, InstanceBuilder::new("Attachment").with_name("At"));
		model.child(attachment, InstanceBuilder::new("ParticleEmitter").with_name("Stream").with_property("Rate", 10.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		model.child(attachment, InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Rate", 0.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		let document = model.into_document();
		let away = ViewerKey { at: 0.0, cframe: [0.0, 0.0, -30.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], fov: 30.0, aspect: 1.5 };
		let watching = ViewerKey { at: 1.0, cframe: [0.0, 0.0, -30.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0], fov: 30.0, aspect: 1.5 };
		let drawn = |viewer: Vec<ViewerKey>| -> (usize, f32) {
			let playback = Playback { time: 1.5, actions: vec![Action { at: 0.2, target: "Fx.Anchor.At.Burst".into(), emit: Some(Emit::Count(3)), ..Default::default() }], viewer, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			let emitter = |name: &str| scene.particles.iter().find(|emitter| emitter.path.ends_with(name)).unwrap();
			let births = |name: &str| emitter(name).births.clone().unwrap_or_default();
			(births("Stream").len(), births("Burst").front().map_or(-1.0, |birth| emitter("Burst").age(birth)))
		};
		let (stream, burst) = drawn(Vec::new());
		assert!((14..=16).contains(&stream) && (burst - 1.3).abs() < 0.02, "unwatched: {stream} particles, the burst {burst} s old");
		let (stream, burst) = drawn(vec![away.clone(), watching.clone()]);
		assert!((4..=6).contains(&stream) && (burst - 0.5).abs() < 0.02, "watched from 1 s: {stream} particles, the burst {burst} s old");
		// watched all along, nothing changes
		let (stream, burst) = drawn(vec![ViewerKey { at: 0.0, ..watching }]);
		assert!((14..=16).contains(&stream) && (burst - 1.3).abs() < 0.02, "watched: {stream} particles, the burst {burst} s old");
		// a box reaches into the view by its sides
		assert!(!away.sees((Vec3::splat(-1.0), Vec3::splat(1.0))) && away.sees((Vec3::splat(-31.0), Vec3::splat(31.0))));
	}

	/// Emitters beside the view for three seconds in client 0.751, by how far they stand past its right side.
	#[test]
	fn an_emitter_runs_while_some_of_its_box_is_in_view() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{Enum, NumberRange, Vector2};
		const TOP: u32 = 1;
		const LEFT: u32 = 3;
		let aspect = 1920.0 / 1080.0;
		let side = 35f32.to_radians().tan() * aspect;
		let runs = |beside: f32, direction: u32, speed: f32, drag: f32| {
			let mut model = ModelBuilder::new("Beside");
			let place = Vec3::new(side * 40.0 + beside * side.hypot(1.0), 0.0, -40.0);
			let part = model.part(&PartSpec { cframe: Affine3A::from_translation(place), size: Vec3::splat(0.2), ..Default::default() });
			model.child(
				part,
				InstanceBuilder::new("ParticleEmitter")
					.with_property("Rate", 50.0f32)
					.with_property("Lifetime", NumberRange::new(2.0, 2.0))
					.with_property("Speed", NumberRange::new(speed, speed))
					.with_property("Drag", drag)
					.with_property("SpreadAngle", Vector2::new(0.0, 0.0))
					.with_property("EmissionDirection", Enum::from_u32(direction)),
			);
			let document = model.into_document();
			let viewer = vec![ViewerKey { at: 0.0, cframe: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], fov: 70.0, aspect }];
			let playback = Playback { time: 3.0, viewer, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			scene.particles[0].births.as_ref().is_some_and(|births| !births.is_empty())
		};
		assert!(runs(10.0, LEFT, 20.0, 0.0), "its particles fly into the view");
		assert!(!runs(10.0, TOP, 20.0, 0.0), "they fly 40 studs along its side");
		assert!(!runs(30.0, LEFT, 20.0, 0.0), "they end short of it");
		assert!(runs(70.0, LEFT, 400.0, 12.0), "Drag stops them far short of it, and the box reaches in");
		assert!(!runs(70.0, TOP, 400.0, 12.0), "the same, along its side");
	}

	/// ParticleEmitter.Speed: "Each particle's velocity is chosen upon emission"; Lifetime, Rotation and RotSpeed are for "newly emitted
	/// particles" too. Emitters 10,000 studs off, so out of the view with their clocks standing still, are brought into it at 0.5 s and
	/// emit with what they were given in that frame, as those in view all along do.
	#[test]
	fn an_emitter_brought_into_view_emits_with_what_it_has_then() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let far = Affine3A::from_translation(Vec3::X * 10_000.0);
		let mut actions = Vec::new();
		let mut paths = Vec::new();
		for case in 0..8 {
			let (moved, on_part, rate) = (case & 4 != 0, case & 2 != 0, case & 1 != 0);
			let name = format!("{}{}{}", if moved { "Moved" } else { "Still" }, if on_part { "Part" } else { "Attachment" }, if rate { "Rate" } else { "Emit" });
			let part = model.part(&PartSpec { name: name.clone(), size: Vec3::splat(0.2), cframe: if moved && on_part { far } else { Affine3A::IDENTITY }, ..PartSpec::default() });
			let (parent, mover) = if on_part {
				(part, format!("Fx.{name}"))
			} else {
				let rest = crate::scene::build::cframe(if moved { far } else { Affine3A::IDENTITY });
				(model.child(part, InstanceBuilder::new("Attachment").with_name("At").with_property("CFrame", rest)), format!("Fx.{name}.At"))
			};
			let range = |value: f32| NumberRange::new(value, value);
			model.child(
				parent,
				InstanceBuilder::new("ParticleEmitter")
					.with_name("Jet")
					.with_property("Enabled", false)
					.with_property("Rate", 20.0f32)
					.with_property("Lifetime", range(4.0))
					.with_property("Speed", range(5.0))
					.with_property("Rotation", range(10.0))
					.with_property("RotSpeed", range(5.0)),
			);
			let path = format!("{mover}.Jet");
			if moved {
				actions.push(Action { at: 0.5, target: mover, set: [("CFrame".into(), cframe_json(Affine3A::IDENTITY))].into(), ..Default::default() });
			}
			let change = |property: &str, value: f32| (property.to_string(), serde_json::json!([value, value]));
			actions.push(Action { at: 0.5, target: path.clone(), set: [change("Lifetime", 2.0), change("Speed", 1.0), change("Rotation", 70.0), change("RotSpeed", 50.0)].into(), ..Default::default() });
			actions.push(if rate { Action { at: 0.5, target: path.clone(), enabled: Some(true), ..Default::default() } } else { Action { at: 0.5, target: path.clone(), emit: Some(Emit::Count(1)), ..Default::default() } });
			paths.push((path, rate));
		}
		let mut document = model.into_document();
		let viewer = vec![ViewerKey { at: 0.0, cframe: transform_cframe(&Affine3A::from_translation(Vec3::Z * 30.0)), fov: 70.0, aspect: 1.0 }];
		let playback = Playback { time: 1.1, actions, viewer, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let scene = drawn_scene(&resolved, &mut document);
		let mut wrong = Vec::new();
		for (path, rate) in paths {
			let emitter = scene.particles.iter().find(|emitter| emitter.path == path).unwrap();
			let particles = crate::render::particles::simulate(emitter);
			assert!(if rate { (10..=12).contains(&particles.len()) } else { particles.len() == 1 }, "{path}: {} particles", particles.len());
			for particle in particles {
				// turned by the life it has left, of the 2 s it was given
				let turned = 70.0 + 50.0 * (2.0 - particle.age);
				if (particle.velocity.length() - 1.0).abs() > 1e-3 || (particle.rotation - turned).abs() > 0.1 {
					wrong.push(format!("{path}: moves at {}, not 1; turned {}, not {turned}", particle.velocity.length(), particle.rotation));
				}
			}
		}
		assert!(wrong.is_empty(), "{wrong:#?}");
	}

	/// studio-automation ro-issues-1223/loose aside-frozen and aside-on, Roblox 0.751: particles already out when their emitter's
	/// EmissionDirection, SpreadAngle, Shape, ShapePartial, ShapeInOut or VelocityInheritance changes stay and move on as those of an emitter
	/// left alone (ShapeStyle is taken to go with them: not measured); those emitted after it go by the new value.
	#[test]
	fn particles_out_keep_the_way_they_were_sent_out() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{Enum, NumberRange, Vector2};
		let changes: [(&str, rbx_dom_weak::types::Variant, serde_json::Value); 7] = [
			("EmissionDirection", Enum::from_u32(1).into(), serde_json::json!(0)),
			("SpreadAngle", Vector2::new(0.0, 0.0).into(), serde_json::json!([60.0, 60.0])),
			("Shape", Enum::from_u32(0).into(), serde_json::json!(1)),
			("ShapeStyle", Enum::from_u32(0).into(), serde_json::json!(1)),
			("ShapePartial", 1.0f32.into(), serde_json::json!(0.0)),
			("ShapeInOut", Enum::from_u32(0).into(), serde_json::json!(1)),
			("VelocityInheritance", 1.0f32.into(), serde_json::json!(0.0)),
		];
		for (property, before, after) in changes {
			let drawn = |changed: Option<f32>| {
				let mut model = ModelBuilder::new("Fx");
				let arm = model.part(&PartSpec { name: "Arm".into(), size: Vec3::splat(4.0), ..PartSpec::default() });
				// (ShapePartial shows on a Disc)
				let shape = Enum::from_u32(if property == "ShapePartial" { 3 } else { 0 });
				let jet = InstanceBuilder::new("ParticleEmitter").with_name("Jet").with_property("Enabled", false).with_property("Shape", shape);
				let jet = jet.with_property("Lifetime", NumberRange::new(4.0, 4.0)).with_property("Speed", NumberRange::new(5.0, 5.0)).with_property("SpreadAngle", Vector2::new(0.0, 0.0));
				model.child(arm, jet.with_property(property, before.clone()));
				let mut document = model.into_document();
				let action = |at: f32| Action { at, target: "Fx.Arm.Jet".into(), ..Default::default() };
				let mut actions = vec![Action { emit: Some(Emit::Count(20)), ..action(0.25) }, Action { emit: Some(Emit::Count(20)), ..action(0.75) }];
				actions.extend(changed.map(|at| Action { set: [(property.to_string(), after.clone())].into(), ..action(at) }));
				actions.sort_by(|a, b| a.at.total_cmp(&b.at));
				// physics carries the part along X while it emits: one moved by its CFrame lends its particles no velocity
				let place = |at: f32| MotionKey { at, cframe: transform_cframe(&Affine3A::from_translation(Vec3::X * 12.0 * at)).to_vec(), easing: None, direction: None };
				let motion = vec![Motion { target: "Fx.Arm".into(), keys: vec![place(0.0), place(1.0)], physics_from: Some(0.0), ..Default::default() }];
				let playback = Playback { time: 1.0, actions, motion, ..Default::default() };
				let resolved = playback.resolve(&document).unwrap();
				let scene = drawn_scene(&resolved, &mut document);
				let mut out: Vec<(f32, Vec3, Vec3)> = crate::render::particles::simulate(&scene.particles[0]).iter().map(|particle| (particle.age, particle.position, particle.velocity)).collect();
				out.sort_by(|a, b| b.0.total_cmp(&a.0));
				assert_eq!(out.len(), 40, "{property}");
				(out.split_off(20), out)
			};
			let same = |a: &[(f32, Vec3, Vec3)], b: &[(f32, Vec3, Vec3)]| a.iter().zip(b).all(|(a, b)| (a.1 - b.1).length() < 1e-3 && (a.2 - b.2).length() < 1e-3);
			let (kept_after, kept) = drawn(None);
			let (born_after, _) = drawn(Some(0.0));
			let (after, out) = drawn(Some(0.5));
			assert!(same(&out, &kept), "{property}: those out move on as they were");
			assert!(same(&after, &born_after), "{property}: those emitted after it go by the new value");
			assert!(!same(&kept_after, &born_after), "{property}: the new value shows");
		}
	}

	/// ParticleEmitter.Speed: "changing Speed does not affect active particles and they retain whatever speed they already have", also
	/// where the emitter's clock stands still in between: TimeScale 0 from the frame it emitted in, a new Speed, then TimeScale 1.
	#[test]
	fn a_particle_keeps_its_speed_when_its_frozen_emitter_gets_another() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..PartSpec::default() });
		model.child(
			arm,
			InstanceBuilder::new("ParticleEmitter")
				.with_name("Jet")
				.with_property("Rate", 0.0f32)
				.with_property("Lifetime", NumberRange::new(4.0, 4.0))
				.with_property("Speed", NumberRange::new(5.0, 5.0)),
		);
		let mut document = model.into_document();
		let action = |at: f32| Action { at, target: "Fx.Arm.Jet".into(), ..Default::default() };
		let actions = vec![
			Action { emit: Some(Emit::Count(1)), ..action(0.5) },
			Action { time_scale: Some(0.0), ..action(0.5) },
			Action { set: [("Speed".into(), serde_json::json!([9.0, 9.0]))].into(), ..action(0.8) },
			Action { time_scale: Some(1.0), ..action(1.0) },
			Action { emit: Some(Emit::Count(1)), ..action(1.25) },
		];
		let playback = Playback { time: 1.5, actions, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let scene = drawn_scene(&resolved, &mut document);
		let speeds: Vec<i32> = crate::render::particles::simulate(&scene.particles[0]).iter().map(|particle| (particle.velocity.length() * 100.0).round() as i32).collect();
		assert_eq!(speeds, [500, 900]);
	}

	#[test]
	fn a_long_running_stream_keeps_emitting() {
		// Rate 400 (the most) and Lifetime 1 s drawn at 20 s: 400 particles alive, though 8,000 were born
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Map");
		let ground = model.part(&PartSpec { name: "Ground".into(), ..PartSpec::default() });
		model.child(ground, InstanceBuilder::new("ParticleEmitter").with_name("Mist").with_property("Rate", 400.0f32).with_property("Lifetime", NumberRange::new(1.0, 1.0)));
		let document = model.into_document();
		let playback = Playback { time: 20.0, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		let alive = crate::render::particles::simulate(&scene.particles[0]).len();
		assert!((390..=410).contains(&alive), "{alive}");
	}

	#[test]
	fn bursts_sample_rounded_motion_and_size_keys_on_their_frame() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;

		let mut model = ModelBuilder::new("Fx");
		let plate = model.part(&PartSpec { name: "Plate".into(), ..Default::default() });
		let base = model.part(&PartSpec { name: "Base".into(), ..Default::default() });
		let tip = model.child(base, InstanceBuilder::new("Attachment").with_name("Tip"));
		for parent in [plate, tip] {
			model.child(parent, InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Rate", 0.0f32));
		}
		let mut document = model.into_document();
		// Frames 7, 8 and 9 round up, down and exactly. Large jumps on either side expose even a small blend.
		let times = [0.1, 0.11667, 0.13333, 0.15];
		let positions = [250_000.0, 3.0, 7.0, 125_000.0];
		let mut playback = Playback::default();
		for target in ["Fx.Plate", "Fx.Base.Tip"] {
			let keys = times.into_iter().zip(positions).map(|(at, x)| MotionKey { at, cframe: vec![x, 0.0, 0.0], ..Default::default() }).collect();
			playback.motion.push(Motion { target: target.into(), keys, ..Default::default() });
			for &at in &times[1..] {
				playback.actions.push(Action { at, target: format!("{target}.Burst"), emit: Some(Emit::Count(1)), ..Default::default() });
			}
		}
		let keys = times.into_iter().zip([16, 2, 4, 32]).map(|(at, x)| TweenKey { at, value: serde_json::json!([x, 1, 1]), ..Default::default() }).collect();
		playback.tweens.push(Tween { target: "Fx.Plate".into(), property: "Size".into(), keys, ..Default::default() });
		let mut resolved = playback.resolve(&document).unwrap();
		for count in 1..=3 {
			assert!(resolved.at((6 + count) as f32 / 60.0));
			let scene = drawn_scene(&resolved, &mut document);
			for path in [".Plate.Burst", ".Tip.Burst"] {
				let emitter = scene.particles.iter().find(|e| e.path.ends_with(path)).unwrap();
				let births = emitter.births.as_ref().unwrap();
				assert_eq!(births.iter().map(|b| b.cframe.translation.x).collect::<Vec<_>>(), positions[1..=count], "{}", emitter.path);
				if path == ".Plate.Burst" {
					assert_eq!(births.iter().map(|b| b.size.x).collect::<Vec<_>>(), [2.0, 4.0, 32.0][..count]);
				}
			}
		}
	}

	#[test]
	fn adjacent_fast_frames_keep_their_keys_and_interpolate_between_them() {
		for fps in [120.0_f32, 240.0] {
			let rounded = |frame: f32| (frame / fps * 1e5_f32).round() / 1e5;
			let key = |frame, x: f32| (rounded(frame), Affine3A::from_translation(Vec3::X * x), None, None);
			let track = Track { referent: Ref::none(), rest: Affine3A::IDENTITY, keys: vec![key(1.0, 1.0), key(2.0, 2.0), key(3.0, 3.0)], physics_from: None };
			let mut cursor = 0;
			for frame in [1.0_f32, 1.5, 2.0, 2.5, 3.0] {
				let t = frame / fps;
				let pose = track.pose(t);
				assert_eq!(track.pose_cursor(t, &mut cursor), pose);
				if frame.fract() == 0.0 {
					assert_eq!(pose.translation.x, frame);
				} else {
					assert!((pose.translation.x - frame).abs() < 0.001);
				}
			}
		}
	}

	/// A frame's bursts leave from where their emitter is at the frame's particle step, whatever `cframe`
	/// and `partSize` a recording wrote at each call: an attachment moved to four corners in one frame,
	/// emitting after each move, leaves all four bursts at the last corner, and a part's emitter spawns
	/// over the part as the frame has it (a Roblox client: fixtures/playback-timing.luau "emitmove",
	/// three corners, an attachment, a part and two LockedToPart emitters, four sessions alike).
	#[test]
	fn a_frames_bursts_leave_from_where_the_emitter_is_then() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let plate = model.part(&PartSpec { name: "Plate".into(), size: Vec3::splat(0.2), ..PartSpec::default() });
		let corner = model.child(plate, InstanceBuilder::new("Attachment").with_name("Corner"));
		model.child(corner, InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Rate", 0.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		let field = model.part(&PartSpec { name: "Field".into(), size: Vec3::splat(1.0), ..PartSpec::default() });
		model.child(field, InstanceBuilder::new("ParticleEmitter").with_name("Lift").with_property("Rate", 0.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		let mut document = model.into_document();
		let corners = [Vec3::new(-6.0, 0.0, -4.0), Vec3::new(6.0, 0.0, -4.0), Vec3::new(6.0, 0.0, 4.0), Vec3::new(-6.0, 0.0, 4.0)];
		let at = |position: Vec3| -> Vec<f32> { cframe_json(Affine3A::from_translation(position)).as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect() };
		// the corner's track: still, then at the frame's last corner, then moved on at 0.3 s
		let later = Vec3::new(0.0, 3.0, 0.0);
		let motion = vec![Motion {
			target: "Fx.Plate.Corner".into(),
			keys: vec![
				MotionKey { at: 0.0, cframe: vec![0.0, 0.0, 0.0], ..Default::default() },
				MotionKey { at: 0.1, cframe: corners[3].to_array().to_vec(), ..Default::default() },
				MotionKey { at: 0.3 - 1.0 / 60.0, cframe: corners[3].to_array().to_vec(), ..Default::default() },
				MotionKey { at: 0.3, cframe: later.to_array().to_vec(), ..Default::default() },
			],
			..Default::default()
		}];
		// as a recording writes them: each burst with the place of its call
		let burst = |time: f32, corner: Vec3| Action { at: time, target: "Fx.Plate.Corner.Burst".into(), emit: Some(Emit::Count(8)), cframe: Some(at(corner)), ..Default::default() };
		let lift = |count: u32, position: Vec3, size: [f32; 3]| Action { at: 0.1, target: "Fx.Field.Lift".into(), emit: Some(Emit::Count(count)), cframe: Some(at(position)), part_size: Some(size), ..Default::default() };
		let mut actions: Vec<Action> = corners.iter().map(|&corner| burst(0.1, corner)).collect();
		// an emit at 0.3 s that the recording saw at the corner, before the move of its frame
		actions.push(burst(0.3, corners[3]));
		actions.extend([lift(3, Vec3::new(0.0, 0.2, 0.0), [12.0, 0.1, 8.0]), lift(5, Vec3::new(10.0, 0.2, 0.0), [4.0, 0.1, 4.0])]);
		let playback = Playback { time: 0.5, actions, motion, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let scene = drawn_scene(&resolved, &mut document);
		let of = |name: &str| scene.particles.iter().find(|emitter| emitter.path.ends_with(name)).and_then(|emitter| emitter.births.clone()).unwrap_or_default();
		let (bursts, lifts) = (of("Burst"), of("Lift"));
		assert_eq!(bursts.len(), 40);
		let near = |birth: &Birth, place: Vec3| (Vec3::from(birth.cframe.translation) - place).length() < 1e-4;
		assert_eq!(bursts.iter().filter(|birth| near(birth, corners[3])).count(), 32, "the frame's four bursts at its last corner");
		assert_eq!(bursts.iter().filter(|birth| near(birth, later)).count(), 8, "the later burst where its frame has the attachment");
		// a part's emitter over the part as the frame has it (unmoved, its own size)
		assert_eq!(lifts.len(), 8);
		assert!(lifts.iter().all(|birth| birth.size == Vec3::splat(1.0) && near(birth, Vec3::ZERO)), "{lifts:?}");
		// a cframe goes with a count, and has twelve numbers
		let mode = Action { emit: Some(Emit::Mode("attributes".into())), ..burst(0.1, corners[0]) };
		assert!(Playback { actions: vec![mode], ..Default::default() }.resolve(&document).is_err());
		let short = Action { cframe: Some(vec![1.0, 2.0, 3.0]), ..burst(0.1, corners[0]) };
		assert!(Playback { actions: vec![short], ..Default::default() }.resolve(&document).is_err());
	}

	#[test]
	fn a_folder_track_does_not_replace_the_part_framing_an_attachment() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let pose = |x: f32| Affine3A::from_translation(Vec3::X * x);
		let key = |at, x| MotionKey { at, cframe: transform_cframe(&pose(x)).to_vec(), ..Default::default() };
		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
		let folder = model.child(arm, InstanceBuilder::new("Folder").with_name("Holder"));
		let tip = model.child(folder, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(2.0))));
		model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32));
		let mut document = model.into_document();
		let mut playback = Playback {
			frames: Some(vec![0.0, 0.01, 0.02]),
			actions: [0.01, 0.02].into_iter().map(|at| Action {
				at, target: "Fx.Arm.Holder.Tip.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default()
			}).collect(),
			motion: vec![
				Motion { target: "Fx.Arm".into(), keys: vec![key(0.0, 0.0)], ..Default::default() },
				Motion { target: "Fx.Arm.Holder".into(), keys: vec![key(0.01, 0.0), key(0.02, 100.0)], ..Default::default() },
			],
			..Default::default()
		};
		let read = |r: &Resolved<'_>, document: &Document| {
			let mut scene = crate::scene::extract::extract(document);
			r.apply_history(document, &mut scene);
			scene.particles[0].births.as_ref().unwrap().iter().map(|b| b.cframe.translation.x.round() as i32).collect::<Vec<_>>()
		};
		let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.02, true, true).unwrap();
		assert_eq!(read(live.resolved(), &document), [2, 2]);
		playback.frames.as_mut().unwrap().push(0.03);
		playback.motion[0].keys.push(key(0.03, 30.0));
		overlay.switch_to_file(&mut document);
		let grown = live.grow(&playback, &document, &[], &[], &[0]).unwrap();
		assert_eq!(grown.anew, None);
		let fresh = playback.resolve_at(&document, 0.03).unwrap();
		let undo = fresh.apply_state(&mut document).unwrap();
		assert_eq!(read(&fresh, &document), [12, 22]);
		undo.restore(&mut document);
		overlay.switch_to_applied(&mut document);
		live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
		assert_eq!(read(live.resolved(), &document), [12, 22]);
	}

	#[test]
	fn a_later_parent_keeps_the_tip_offset_at_birth() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;

		let pose = |x: f32, degrees: f32| Affine3A::from_rotation_translation(Quat::from_rotation_z(degrees.to_radians()), Vec3::X * x);
		let far = 134_217_728.0;
		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), cframe: pose(far, 0.0), ..Default::default() });
		model.child(model.model, InstanceBuilder::new("Model").with_name("Rig")
			.with_property("WorldPivotData", Variant::OptionalCFrame(Some(cframe(pose(far + 16.0, 0.0))))));
		let folder = model.child(arm, InstanceBuilder::new("Folder").with_name("Holder"));
		let base = model.child(folder, InstanceBuilder::new("Attachment").with_name("Base").with_property("CFrame", cframe(pose(-far, 0.0))));
		let tip = model.child(base, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(1.0, 0.0))));
		model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32)
			.with_property("Speed", NumberRange::new(0.0, 0.0)).with_property("LockedToPart", false));
		let mut file = model.into_document();
		let dt = 1.0 / 64.0;
		let burst = |at| Action { at, target: "Fx.Arm.Holder.Base.Tip.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default() };
		let parent = |at, path: &str| Action { at, target: "Fx.Arm.Holder".into(), parent: Some(path.into()), ..Default::default() };
		let tween = |at, duration, to| Tween {
			at, duration, target: "Fx.Arm.Holder.Base.Tip".into(), property: "CFrame".into(),
			to: Some(cframe_json(to)), easing: Some("Linear".into()), ..Default::default()
		};
		let mut playback = Playback { frames: Some(vec![0.0, dt]), actions: vec![burst(dt)], ..Default::default() };
		let expected = [(1.0, 0.0), (17.0, 0.0), (18.0, 22.5), (3.0, 67.5), (3.0, 67.5), (4.0, 112.5)];
		let check = |r: &Resolved<'_>, document: &Document, count: usize| {
			let mut scene = crate::scene::extract::extract(document);
			r.apply_history(document, &mut scene);
			let dust = &scene.particles[0];
			let births = dust.births.as_ref().unwrap();
			let particles = crate::render::particles::simulate(dust);
			assert_eq!((births.len(), particles.len()), (count, count));
			for ((birth, particle), &(x, angle)) in births.iter().zip(&particles).zip(&expected) {
				let world = pose(x, angle);
				assert!(particle.position.distance(Vec3::X * x) < 1e-4);
				assert!(birth.cframe.abs_diff_eq(world, 1e-4));
			}
			assert!(dust.cframe.abs_diff_eq(births[count - 1].cframe, 1e-4));
		};

		let mut applied = file.copy();
		let mut live = LiveState::new(&playback, &file, dt, true, true, &mut applied).unwrap();
		check(live.resolved(), &applied, 1);
		playback.frames.as_mut().unwrap().push(2.0 * dt);
		playback.actions.extend([burst(2.0 * dt), parent(2.0 * dt, "Fx.Rig")]);
		let grown = live.grow(&playback, &file, &[], &[], &[]).unwrap();
		assert_eq!(grown.anew, None);
		live.apply(&file, &mut applied, &grown, &mut Changes::default()).unwrap();
		check(live.resolved(), &applied, 2);

		playback.frames.as_mut().unwrap().extend([3.0 * dt, 4.0 * dt, 5.0 * dt]);
		playback.tweens.extend([tween(3.0 * dt, 4.0 * dt, pose(5.0, 90.0)), tween(4.0 * dt, 2.0 * dt, pose(4.0, 112.5))]);
		playback.actions.extend([burst(3.0 * dt), burst(4.0 * dt), parent(4.0 * dt, "Fx.Arm"), burst(4.0 * dt), burst(5.0 * dt)]);
		assert_eq!(live.grow(&playback, &file, &[], &[], &[]).unwrap().anew, Some("tweens"));
		let (live, mut overlay) = LiveState::new_in_place(&playback, &mut file, 5.0 * dt, true, true).unwrap();
		check(live.resolved(), &file, 6);
		overlay.switch_to_file(&mut file);
		let mut archived = playback.resolve(&file).unwrap();
		for (step, count) in [(5, 6), (1, 1), (4, 5), (3, 3), (2, 2)] {
			assert!(archived.at(step as f32 * dt));
			let undo = archived.apply_state(&mut file).unwrap();
			check(&archived, &file, count);
			undo.restore(&mut file);
		}
	}

	#[test]
	fn particle_births_cross_folders_during_a_reversing_tween() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let pose = |x: f32| Affine3A::from_translation(Vec3::X * x);
		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
		let folder = model.child(arm, InstanceBuilder::new("Folder").with_name("Holder"));
		let tip = model.child(folder, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(2.0))));
		model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32));
		let mut document = model.into_document();
		let frames: Vec<_> = (0..=9).map(|i| i as f32 * 0.01).collect();
		let playback = Playback {
			actions: frames[1..].iter().map(|&at| Action {
				at, target: "Fx.Arm.Holder.Tip.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default()
			}).collect(),
			frames: Some(frames),
			tweens: vec![Tween {
				at: 0.01, target: "Fx.Arm".into(), property: "CFrame".into(), to: Some(cframe_json(pose(8.0))),
				duration: 0.02, easing: Some("Linear".into()), repeat_count: 1, reverses: true, ..Default::default()
			}],
			..Default::default()
		};
		let resolved = playback.resolve_at(&document, 0.09).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		let births = scene.particles[0].births.as_ref().unwrap();
		let xs = births.iter().map(|b| b.cframe.translation.x.round() as i32).collect::<Vec<_>>();
		assert_eq!(xs, [6, 10, 6, 2, 6, 10, 6, 2, 2]);
		undo.restore(&mut document);
	}

	#[test]
	fn a_burst_keeps_its_point_or_part_bounds_after_reparenting() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{Enum, NumberRange};

		let mut model = ModelBuilder::new("Fx");
		let plate = model.part(&PartSpec { name: "Plate".into(), size: Vec3::splat(8.0), ..Default::default() });
		let tip = model.child(plate, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(Affine3A::from_translation(Vec3::Y * 10.0))));
		model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust")
			.with_property("Rate", 0.0f32).with_property("Speed", NumberRange::new(0.0, 0.0))
			.with_property("ShapeStyle", Enum::from_u32(1)).with_property("LockedToPart", false));
		let mut document = model.into_document();
		let target = "Fx.Plate.Tip.Dust";
		let burst = |at| Action { at, target: target.into(), emit: Some(Emit::Count(1)), ..Default::default() };
		let parent = |at, path: &str| Action { at, target: target.into(), parent: Some(path.into()), ..Default::default() };
		let mut playback = Playback { frames: Some(vec![0.0, 0.01]), actions: vec![burst(0.01)], ..Default::default() };
		let check = |r: &Resolved<'_>, document: &Document, expected: &[f32]| {
			let mut scene = crate::scene::extract::extract(document);
			r.apply_history(document, &mut scene);
			let particles = crate::render::particles::simulate(&scene.particles[0]);
			let ys = particles.iter().map(|p| p.position.y).collect::<Vec<_>>();
			assert_eq!(ys, expected);
		};
		let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.01, true, true).unwrap();
		check(live.resolved(), &document, &[10.0]);
		for (at, actions, expected) in [
			(0.02, vec![parent(0.02, "Fx.Plate"), burst(0.02)], &[10.0, 4.0][..]),
			(0.03, vec![Action { at: 0.03, target: "Fx.Plate".into(), set: [("Size".into(), serde_json::json!([12, 12, 12]))].into(), ..Default::default() }, burst(0.03)], &[10.0, 4.0, 6.0]),
			(0.04, vec![parent(0.04, "Fx.Plate.Tip"), burst(0.04)], &[10.0, 4.0, 6.0, 10.0]),
		] {
			playback.frames.as_mut().unwrap().push(at);
			playback.actions.extend(actions);
			overlay.switch_to_file(&mut document);
			let fresh = playback.resolve_at(&document, at).unwrap();
			let undo = fresh.apply_state(&mut document).unwrap();
			check(&fresh, &document, expected);
			undo.restore(&mut document);
			let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
			assert_eq!(grown.anew, None);
			overlay.switch_to_applied(&mut document);
			live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
			check(live.resolved(), &document, expected);
		}
	}

	#[test]
	fn particle_births_use_the_parent_and_local_frame_at_each_step() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;

		let pose = |x: f32| Affine3A::from_translation(Vec3::X * x);
		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
		model.part(&PartSpec { name: "Other".into(), cframe: pose(100.0), ..Default::default() });
		let tip = model.child(arm, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(2.0))));
		let end = model.child(tip, InstanceBuilder::new("Attachment").with_name("End").with_property("CFrame", cframe(pose(1.0))));
		model.child(end, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 125.0f32)
			.with_property("Lifetime", NumberRange::new(0.1, 0.1)).with_property("LockedToPart", false));
		let mut document = model.into_document();
		let eye = Affine3A::from_translation(Vec3::Z * 500.0);
		let mut playback = Playback {
			frames: Some(vec![0.0]),
			viewer: vec![ViewerKey { at: 0.0, cframe: transform_cframe(&eye), fov: 90.0, aspect: 1.0 }],
			..Default::default()
		};
		let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.0, true, true).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		live.resolved().apply_history(&document, &mut scene);
		let mut kept = 0;
		let mut forgotten = 0;
		for i in 1..=256 {
			let time = i as f32 / 100.0;
			playback.frames.as_mut().unwrap().push(time);
			let write = |target: &str, x| Action { at: time, target: target.into(), set: [("CFrame".into(), cframe_json(pose(x)))].into(), ..Default::default() };
			if i == 3 {
				playback.actions.push(write("Fx.Arm.Tip", 9.0));
				playback.actions.push(write("Fx.Arm.Tip", 4.0));
			}
			if i == 5 || i == 9 {
				let parent = if i == 5 { "Fx.Other" } else { "Fx.Arm" };
				playback.actions.push(Action { at: time, target: "Fx.Arm.Tip".into(), parent: Some(parent.into()), ..Default::default() });
			}
			if i == 12 {
				// A correction for the previous frame arrives with a return to the
				// same offset. Comparing the two drawn attachment poses misses it.
				playback.actions.push(Action { at: 0.11, ..write("Fx.Arm.Tip", 7.0) });
				playback.actions.push(write("Fx.Arm.Tip", 4.0));
			}
			if i >= 2 {
				playback.actions.push(write("Fx.Arm", i as f32));
			}
			overlay.switch_to_file(&mut document);
			let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
			assert_eq!(grown.anew, None);
			overlay.switch_to_applied(&mut document);
			live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			kept += live.resolved().apply_history_timed(&document, &mut scene).emitters_kept;
			let births = scene.particles[0].births.as_ref().unwrap();
			assert!(!births.is_empty());
			for birth in births.iter() {
				let step = (birth.born * 100.0).round() as i32;
				let base = match step {
					1 => 0.0,
					5..=8 => 100.0,
					_ => step as f32,
				};
				let expected = base + match step {
					1 | 2 => 3.0,
					11 if i >= 12 => 8.0,
					_ => 5.0,
				};
				assert_eq!(birth.cframe.translation.x, expected, "at {i}, born at {step}");
				assert_eq!(birth.velocity, Vec3::ZERO);
			}
			for index in 0..live.channel_count() {
				forgotten += live.forget_channel(&document, index, time, true);
			}
		}
		assert!(kept > 240 && forgotten > 220, "{kept} kept, {forgotten} forgotten");
		assert!(live.held()[1] < 32);
	}

	#[test]
	fn model_births_follow_primary_switches_and_pivot_fallbacks() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let pose = |x: f32| Affine3A::from_translation(Vec3::X * x);
		let mut model = ModelBuilder::new("Fx");
		let a = model.part(&PartSpec { name: "A".into(), cframe: pose(3.0), ..Default::default() });
		let b = model.part(&PartSpec { name: "B".into(), cframe: pose(30.0), ..Default::default() });
		model.set(model.model, "PrimaryPart", Variant::Ref(a));
		model.set(model.model, "WorldPivotData", Variant::OptionalCFrame(Some(cframe(pose(70.0)))));
		model.set(a, "PivotOffset", cframe(pose(2.0)));
		model.set(b, "PivotOffset", cframe(pose(4.0)));
		let folder = model.child(model.model, InstanceBuilder::new("Folder").with_name("Holder"));
		let tip = model.child(folder, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(1.0))));
		model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32));
		let mut document = model.into_document();
		let burst = |at| Action { at, target: "Fx.Holder.Tip.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default() };
		let primary = |at, path: &str| Action {
			at, target: "Fx".into(), set: [("PrimaryPart".into(), serde_json::json!(path))].into(), ..Default::default()
		};
		let playback = Playback {
			frames: Some(vec![0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06]),
			actions: vec![
				burst(0.01),
				primary(0.02, ""), burst(0.02), primary(0.02, "Fx.B"),
				primary(0.03, "nil"), burst(0.03),
				Action { at: 0.04, target: "Fx".into(), set: [("WorldPivotData".into(), cframe_json(pose(80.0)))].into(), ..Default::default() },
				burst(0.04),
				Action { at: 0.05, target: "Fx.A".into(), set: [("CFrame".into(), cframe_json(pose(8.0))), ("PivotOffset".into(), cframe_json(pose(3.0)))].into(), ..Default::default() },
				primary(0.05, "Fx.A"), burst(0.05),
				// A back link to the mounting attachment isn't a part.
				primary(0.06, "Fx.Holder.Tip"), burst(0.06),
			],
			..Default::default()
		};
		for (time, count) in [(0.06, 6), (0.03, 3), (0.05, 5)] {
			let resolved = playback.resolve_at(&document, time).unwrap();
			let undo = resolved.apply_state(&mut document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			let expected = [6.0, 35.0, 71.0, 81.0, 12.0, 81.0];
			let dust = &scene.particles[0];
			assert_eq!(dust.cframe.translation.x, expected[count - 1]);
			let xs = dust.births.as_ref().unwrap().iter().map(|b| b.cframe.translation.x).collect::<Vec<_>>();
			assert_eq!(xs, &expected[..count]);
			undo.restore(&mut document);
		}
	}

	#[test]
	fn clearing_a_primary_uses_the_parts_inside_at_birth() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let pose = |x: f32| Affine3A::from_translation(Vec3::X * x);
		let mut model = ModelBuilder::new("Fx");
		let a = model.part(&PartSpec { name: "A".into(), size: Vec3::splat(2.0), ..Default::default() });
		let b = model.part(&PartSpec { name: "B".into(), cframe: pose(10.0), size: Vec3::splat(2.0), ..Default::default() });
		let group = model.child(model.model, InstanceBuilder::new("Folder").with_name("Group"));
		model.dom.transfer_within(b, group);
		model.set(model.model, "PrimaryPart", Variant::Ref(a));
		let tip = model.child(model.model, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(1.0))));
		model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32));
		let mut document = model.into_document();
		let burst = |at| Action { at, target: "Fx.Tip.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default() };
		let playback = Playback {
			frames: Some(vec![0.0, 0.01, 0.02, 0.03, 0.04]),
			actions: vec![
				burst(0.01),
				Action { at: 0.02, target: "Fx".into(), set: [("PrimaryPart".into(), serde_json::Value::Null)].into(), ..Default::default() },
				burst(0.02),
				Action {
					at: 0.03, target: "Fx.Group.B".into(),
					set: [("Size".into(), serde_json::json!([6.0, 2.0, 2.0])), ("CFrame".into(), cframe_json(pose(20.0)))].into(),
					..Default::default()
				},
				burst(0.03),
				Action { at: 0.04, target: "Fx.Group".into(), parent: Some(String::new()), ..Default::default() },
				burst(0.04),
			],
			..Default::default()
		};
		let resolved = playback.resolve_at(&document, 0.04).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		let xs = scene.particles[0].births.as_ref().unwrap().iter().map(|b| b.cframe.translation.x).collect::<Vec<_>>();
		// Bounds at the two middle steps are [-1, 11] and [-1, 23].
		assert_eq!(xs, [1.0, 6.0, 12.0, 1.0]);
		undo.restore(&mut document);
	}

	#[test]
	fn a_former_primary_follows_late_keys_on_its_ancestor() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let pose = |x: f32| Affine3A::from_translation(Vec3::X * x);
		let key = |at, x| MotionKey { at, cframe: transform_cframe(&pose(x)).to_vec(), ..Default::default() };
		let mut model = ModelBuilder::new("Fx");
		let carrier = model.child(model.model, InstanceBuilder::new("Model").with_name("Carrier")
			.with_property("WorldPivotData", Variant::OptionalCFrame(Some(cframe(pose(0.0))))));
		let a = model.part(&PartSpec { name: "A".into(), cframe: pose(3.0), ..Default::default() });
		model.dom.transfer_within(a, carrier);
		model.part(&PartSpec { name: "B".into(), cframe: pose(50.0), ..Default::default() });
		model.set(model.model, "PrimaryPart", Variant::Ref(a));
		let tip = model.child(model.model, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(1.0))));
		model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32));
		let mut document = model.into_document();
		let burst = |at| Action { at, target: "Fx.Tip.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default() };
		let mut playback = Playback {
			frames: Some(vec![0.0, 0.01, 0.02, 0.03]),
			actions: vec![burst(0.01), burst(0.02), Action {
				at: 0.03, target: "Fx".into(), set: [("PrimaryPart".into(), serde_json::json!("Fx.B"))].into(), ..Default::default()
			}, burst(0.03)],
			motion: vec![Motion { target: "Fx.Carrier".into(), keys: vec![key(0.0, 0.0), key(0.01, 10.0)], ..Default::default() }],
			..Default::default()
		};
		let read = |r: &Resolved<'_>, document: &Document| {
			let mut scene = crate::scene::extract::extract(document);
			let stats = r.apply_history_timed(document, &mut scene);
			let xs = scene.particles[0].births.as_ref().unwrap().iter().map(|b| b.cframe.translation.x.round() as i32).collect::<Vec<_>>();
			(xs, stats.emitters_kept)
		};
		let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.03, true, true).unwrap();
		assert_eq!(read(live.resolved(), &document).0, [14, 14, 51]);
		assert!(live.motion_floor(0, 0.03) < 0.01);
		assert_eq!(live.forget_motion(0, 0, 0.03, true), 0);
		playback.frames.as_mut().unwrap().push(0.04);
		playback.motion[0].keys.push(key(0.04, 40.0));
		overlay.switch_to_file(&mut document);
		let grown = live.grow(&playback, &document, &[], &[], &[0]).unwrap();
		assert_eq!(grown.anew, None);
		let fresh = playback.resolve_at(&document, 0.04).unwrap();
		let undo = fresh.apply_state(&mut document).unwrap();
		assert_eq!(read(&fresh, &document).0, [14, 24, 51]);
		undo.restore(&mut document);
		overlay.switch_to_applied(&mut document);
		live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
		assert_eq!(read(live.resolved(), &document), (vec![14, 24, 51], 1));
	}

	#[test]
	fn a_primary_correction_revises_the_view_even_when_the_pose_returns() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		for fast in [false, true] {
			let mut model = ModelBuilder::new("Fx");
			let a = model.part(&PartSpec { name: "A".into(), ..Default::default() });
			model.part(&PartSpec { name: "B".into(), cframe: Affine3A::from_translation(Vec3::X * 1000.0), ..Default::default() });
			model.set(model.model, "PrimaryPart", Variant::Ref(a));
			let tip = model.child(model.model, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(Affine3A::IDENTITY)));
			model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 125.0f32));
			let mut document = model.into_document();
			let eye = Affine3A::from_translation(Vec3::Z * 10.0);
			let primary = |at, path: &str| Action {
				at, target: "Fx".into(), set: [("PrimaryPart".into(), serde_json::json!(path))].into(), ..Default::default()
			};
			let mut playback = Playback {
				frames: Some(vec![0.0, 0.01, 0.02]),
				viewer: vec![ViewerKey { at: 0.0, cframe: transform_cframe(&eye), fov: 70.0, aspect: 1.0 }],
				actions: vec![primary(0.01, "Fx.A")],
				..Default::default()
			};
			let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.02, true, fast).unwrap();
			let read = |r: &Resolved<'_>, document: &Document| {
				let mut scene = crate::scene::extract::extract(document);
				r.apply_history(document, &mut scene);
				scene.particles[0].births.as_ref().unwrap().iter().map(|b| (b.born * 100.0).round() as i32).collect::<Vec<_>>()
			};
			assert_eq!(read(live.resolved(), &document), [1, 2]);
			playback.frames.as_mut().unwrap().push(0.03);
			playback.actions.extend([primary(0.02, "Fx.B"), primary(0.03, "Fx.A")]);
			overlay.switch_to_file(&mut document);
			let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
			assert_eq!(grown.anew, None);
			overlay.switch_to_applied(&mut document);
			live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
			// Only the first and third steps advanced the particle clock.
			assert_eq!(read(live.resolved(), &document), [1, 2]);
		}
	}

	#[test]
	fn carried_model_births_keep_the_file_pivot_without_primary_swaps() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let pose = |x: f32| Affine3A::from_translation(Vec3::X * x);
		let turn = Affine3A::from_mat3_translation(glam::Mat3::from_cols(Vec3::Y, Vec3::NEG_X, Vec3::Z), Vec3::new(10.0, 0.0, 0.0));
		let key = |at, frame| MotionKey { at, cframe: transform_cframe(&frame).to_vec(), ..Default::default() };
		for primary in [false, true] {
			let mut model = ModelBuilder::new("Fx");
			model.set(model.model, "WorldPivotData", Variant::OptionalCFrame(Some(cframe(Affine3A::IDENTITY))));
			let rig = model.child(model.model, InstanceBuilder::new("Model").with_name("Rig")
				.with_property("WorldPivotData", Variant::OptionalCFrame(Some(cframe(pose(3.0))))));
			let arm = model.part(&PartSpec { name: "Arm".into(), cframe: pose(5.0), ..Default::default() });
			model.dom.transfer_within(arm, rig);
			model.set(arm, "PivotOffset", cframe(pose(2.0)));
			let tip = model.child(rig, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(1.0))));
			model.set(rig, "PrimaryPart", Variant::Ref(if primary { arm } else { tip }));
			model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32));
			let mut document = model.into_document();
			let playback = Playback {
				frames: Some(vec![0.0, 0.01, 0.02]),
				actions: vec![
					Action { at: 0.01, target: "Fx.Rig.Tip.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default() },
				],
				motion: vec![Motion { target: "Fx".into(), keys: vec![key(0.01, turn), key(0.02, pose(9e9))], ..Default::default() }],
				..Default::default()
			};
			let check = |r: &Resolved<'_>, document: &Document| {
				let mut scene = crate::scene::extract::extract(document);
				r.apply_history(document, &mut scene);
				let births = scene.particles[0].births.as_ref().unwrap();
				assert_eq!(births.len(), 1);
				let expected = Vec3::new(10.0, if primary { 8.0 } else { 4.0 }, 0.0);
				assert!(Vec3::from(births[0].cframe.translation).distance(expected) < 1e-4);
			};
			let fresh = playback.resolve_at(&document, 0.02).unwrap();
			let undo = fresh.apply_state(&mut document).unwrap();
			check(&fresh, &document);
			undo.restore(&mut document);
			let (live, _) = LiveState::new_in_place(&playback, &mut document, 0.02, true, true).unwrap();
			check(live.resolved(), &document);
		}
	}

	#[test]
	fn a_non_part_cannot_supply_a_motion_rest_frame() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let mut model = ModelBuilder::new("Fx");
		let root = model.model;
		let tip = model.child(root, InstanceBuilder::new("Attachment").with_property("CFrame", cframe(Affine3A::from_translation(Vec3::Y))));
		model.set(root, "PrimaryPart", Variant::Ref(tip));
		model.part(&PartSpec { name: "Body".into(), cframe: Affine3A::from_translation(Vec3::X), ..Default::default() });
		let document = model.into_document();
		assert_eq!(Vec3::from(rest_cframe(&document, root).unwrap().translation), Vec3::X);
	}

	#[test]
	fn cyclic_mount_parents_are_rejected_before_application() {
		use crate::scene::build::ModelBuilder;
		use rbx_dom_weak::InstanceBuilder;

		let mut model = ModelBuilder::new("Fx");
		let root = model.model;
		let a = model.child(root, InstanceBuilder::new("Folder").with_name("A"));
		let b = model.child(root, InstanceBuilder::new("Folder").with_name("B"));
		let mut document = model.into_document();
		let link = |child: &str, parent: &str| Action { at: 0.01, target: child.into(), parent: Some(parent.into()), ..Default::default() };
		let mut playback = Playback {
			frames: Some(vec![0.0, 0.01]),
			actions: vec![link("Fx.A", "Fx.B"), link("Fx.B", "Fx.A")],
			..Default::default()
		};
		let resolved = playback.resolve_at(&document, 0.01).unwrap();
		assert!(resolved.apply_state(&mut document).is_err());
		assert_eq!(document.dom.get_by_ref(a).unwrap().parent(), root);
		assert_eq!(document.dom.get_by_ref(b).unwrap().parent(), root);
		let start = Playback { frames: Some(vec![0.0]), ..Default::default() };
		let (mut live, mut overlay) = LiveState::new_in_place(&start, &mut document, 0.0, true, true).unwrap();
		overlay.switch_to_file(&mut document);
		let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
		assert_eq!(grown.anew, None);
		overlay.switch_to_applied(&mut document);
		assert!(live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).is_err());
		assert_eq!(document.dom.get_by_ref(a).unwrap().parent(), root);
		assert_eq!(document.dom.get_by_ref(b).unwrap().parent(), root);

		// The last write on the same step breaks the cycle.
		playback.actions.push(link("Fx.B", "Fx"));
		let resolved = playback.resolve_at(&document, 0.01).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		assert_eq!(document.dom.get_by_ref(a).unwrap().parent(), b);
		undo.restore(&mut document);
	}

	#[test]
	fn model_mount_births_use_the_primary_at_the_step() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::{InstanceBuilder, ustr};

		let pose = |x: f32| Affine3A::from_translation(Vec3::X * x);
		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), cframe: pose(3.0), ..Default::default() });
		model.dom.get_by_ref_mut(model.model).unwrap().properties.insert(ustr("PrimaryPart"), Variant::Ref(arm));
		model.dom.get_by_ref_mut(arm).unwrap().properties.insert(ustr("PivotOffset"), Variant::CFrame(cframe(pose(2.0))));
		let tip = model.child(model.model, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(1.0))));
		model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32));
		let mut document = model.into_document();
		let burst = |at| Action { at, target: "Fx.Tip.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default() };
		let playback = Playback {
			frames: Some(vec![0.0, 0.01, 0.02]),
			actions: vec![burst(0.01), Action {
				at: 0.02, target: "Fx.Arm".into(),
				set: [("CFrame".into(), cframe_json(pose(30.0))), ("PivotOffset".into(), cframe_json(pose(4.0)))].into(),
				..Default::default()
			}, burst(0.02)],
			..Default::default()
		};
		let resolved = playback.resolve_at(&document, 0.02).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		let dust = &scene.particles[0];
		assert_eq!(dust.cframe.translation.x, 35.0);
		let xs = dust.births.as_ref().unwrap().iter().map(|b| b.cframe.translation.x).collect::<Vec<_>>();
		assert_eq!(xs, [6.0, 35.0]);
		undo.restore(&mut document);
	}

	#[test]
	fn moving_a_mount_off_camera_does_not_hide_earlier_rate_births() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;

		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
		model.child(arm, InstanceBuilder::new("ParticleEmitter").with_property("Rate", 125.0f32));
		let mut document = model.into_document();
		let eye = Affine3A::from_translation(Vec3::Z * 10.0);
		let away = Affine3A::from_translation(Vec3::X * 1000.0);
		let playback = Playback {
			frames: Some(vec![0.0, 0.01, 0.02, 0.03]),
			viewer: vec![ViewerKey { at: 0.0, cframe: transform_cframe(&eye), fov: 70.0, aspect: 1.0 }],
			actions: vec![Action { at: 0.02, target: "Fx.Arm".into(), set: [("CFrame".into(), cframe_json(away))].into(), ..Default::default() }],
			..Default::default()
		};
		let resolved = playback.resolve_at(&document, 0.03).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		let births = scene.particles[0].births.as_ref().unwrap();
		assert_eq!(births.len(), 1);
		assert_eq!(births[0].cframe.translation.x, 0.0);
		undo.restore(&mut document);
	}

	#[test]
	fn a_late_camera_key_changes_an_already_scanned_interval() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;

		let eye = |at, x: f32| ViewerKey {
			at, cframe: transform_cframe(&Affine3A::from_translation(Vec3::new(x, 0.0, 10.0))), fov: 70.0, aspect: 1.0,
		};
		let read = |r: &Resolved<'_>, document: &Document| {
			let mut scene = crate::scene::extract::extract(document);
			r.apply_history(document, &mut scene);
			let dust = &scene.particles[0];
			(dust.clocks, dust.births.as_ref().unwrap().iter().map(|b| (b.stream, b.born, b.spawned)).collect::<Vec<_>>())
		};
		for fast in [false, true] {
			for first in [false, true] {
				let mut model = ModelBuilder::new("Fx");
				let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
				model.child(arm, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 125.0f32));
				let mut document = model.into_document();
				let mut playback = Playback {
					frames: Some(vec![0.0, 0.01, 0.02]),
					viewer: if first { Vec::new() } else { vec![eye(0.0, 0.0), eye(0.02, 0.0)] },
					actions: vec![Action { at: 0.02, target: "Fx.Arm.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default() }],
					..Default::default()
				};
				let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.02, true, fast).unwrap();
				assert_eq!(read(live.resolved(), &document).1.len(), 3);
				// The camera at 20 ms sees nothing. A first key also covers the preceding frames.
				playback.frames.as_mut().unwrap().push(0.03);
				playback.viewer.extend([eye(0.02, 1000.0), eye(0.03, 0.0)]);
				overlay.switch_to_file(&mut document);
				let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
				assert_eq!(grown.anew, None);
				let fresh = playback.resolve_at(&document, 0.03).unwrap();
				let undo = fresh.apply_state(&mut document).unwrap();
				let expected = read(&fresh, &document);
				undo.restore(&mut document);
				assert_eq!(expected.1.len(), if first { 2 } else { 3 });
				overlay.switch_to_applied(&mut document);
				live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
				assert_eq!(read(live.resolved(), &document), expected, "fast={fast}, first={first}");
			}
		}
	}

	#[test]
	fn a_corrected_mount_revises_particle_clocks_and_rate_births() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;

		for (fast, absent) in [(false, false), (true, false), (false, true), (true, true)] {
			let mut model = ModelBuilder::new("Fx");
			let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
			model.child(arm, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 125.0f32));
			let mut document = model.into_document();
			let eye = Affine3A::from_translation(Vec3::Z * 10.0);
			let write = |at, x| Action {
				at, target: "Fx.Arm".into(),
				set: [("CFrame".into(), cframe_json(Affine3A::from_translation(Vec3::X * x)))].into(),
				..Default::default()
			};
			let mut playback = Playback {
				frames: Some(vec![0.0, 0.01, 0.02]),
				viewer: vec![ViewerKey { at: 0.0, cframe: transform_cframe(&eye), fov: 70.0, aspect: 1.0 }],
				actions: vec![write(0.0, 0.0), Action {
					at: 0.02, target: "Fx.Arm.Dust".into(), emit: Some(Emit::Count(1)), ..Default::default()
				}],
				..Default::default()
			};
			let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.02, true, fast).unwrap();
			let read = |r: &Resolved<'_>, document: &Document| {
				let mut scene = crate::scene::extract::extract(document);
				r.apply_history(document, &mut scene);
				let dust = &scene.particles[0];
				dust.births.as_ref().unwrap().iter().map(|b| (b.stream, b.born, b.spawned, b.cframe.translation.x)).collect::<Vec<_>>()
			};
			assert_eq!(read(live.resolved(), &document).len(), 3);
			// Only the already drawn 20 ms frame was out of view. The current pose did not change.
			playback.frames.as_mut().unwrap().push(0.03);
			playback.actions.extend([write(0.02, 1000.0), write(0.03, 0.0)]);
			overlay.switch_to_file(&mut document);
			let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
			assert_eq!(grown.anew, None);
			let fresh = playback.resolve_at(&document, 0.03).unwrap();
			let undo = fresh.apply_state(&mut document).unwrap();
			let expected = read(&fresh, &document);
			undo.restore(&mut document);
			assert_eq!(expected.len(), 3);
			overlay.switch_to_applied(&mut document);
			live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
			if absent {
				// The emitter misses the take carrying the correction, then returns unchanged.
				let mut scene = crate::scene::extract::extract(&document);
				scene.particles.clear();
				live.resolved().apply_history(&document, &mut scene);
				playback.frames.as_mut().unwrap().push(0.04);
				overlay.switch_to_file(&mut document);
				let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
				assert_eq!(grown.anew, None);
				let fresh = playback.resolve_at(&document, 0.04).unwrap();
				let undo = fresh.apply_state(&mut document).unwrap();
				let expected = read(&fresh, &document);
				undo.restore(&mut document);
				overlay.switch_to_applied(&mut document);
				live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
				assert_eq!(read(live.resolved(), &document), expected, "fast={fast}, after absence");
				continue;
			}
			assert_eq!(read(live.resolved(), &document), expected, "fast={fast}");
			let scans = live.into_scans();
			overlay.switch_to_file(&mut document);
			playback.frames.as_mut().unwrap().push(0.04);
			playback.actions.extend([write(0.03, 1000.0), write(0.04, 0.0)]);
			let mut remade = playback.resolve_at(&document, 0.04).unwrap();
			remade.resume(scans);
			let undo = remade.apply_state(&mut document).unwrap();
			assert_eq!(read(&remade, &document).len(), 3);
			undo.restore(&mut document);
		}
	}

	#[test]
	fn an_emit_or_switch_at_the_last_scanned_frame_precedes_the_next_rate_step() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;

		let read = |r: &Resolved<'_>, document: &Document| {
			let mut scene = crate::scene::extract::extract(document);
			r.apply_history(document, &mut scene);
			scene.particles[0].births.as_ref().unwrap().iter().map(|b| (b.index, b.cframe.translation.x)).collect::<Vec<_>>()
		};
		for fast in [false, true] {
			for emit in [false, true] {
				let mut model = ModelBuilder::new("Fx");
				let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
				model.child(arm, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 125.0f32));
				let mut document = model.into_document();
				let mut playback = Playback { frames: Some(vec![0.0, 0.01, 0.02]), ..Default::default() };
				let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.02, true, fast).unwrap();
				assert_eq!(read(live.resolved(), &document), [(0, 0.0), (1, 0.0)]);
				playback.frames.as_mut().unwrap().push(0.03);
				playback.actions.extend([
					Action {
						at: 0.02, target: "Fx.Arm.Dust".into(),
						emit: emit.then_some(Emit::Count(1)), enabled: (!emit).then_some(false), ..Default::default()
					},
					Action {
						at: 0.02, target: "Fx.Arm".into(),
						set: [("CFrame".into(), cframe_json(Affine3A::from_translation(Vec3::X)))].into(), ..Default::default()
					},
				]);
				overlay.switch_to_file(&mut document);
				let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
				assert_eq!(grown.anew, None);
				let fresh = playback.resolve_at(&document, 0.03).unwrap();
				let undo = fresh.apply_state(&mut document).unwrap();
				let expected = read(&fresh, &document);
				undo.restore(&mut document);
				if emit {
					// The burst precedes the second Rate birth even though it arrived later.
					assert_eq!(expected, [(1, 1.0), (0, 0.0), (2, 1.0), (3, 1.0)]);
				} else {
					assert_eq!(expected, [(0, 0.0), (1, 1.0)]);
				}
				overlay.switch_to_applied(&mut document);
				live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
				assert_eq!(read(live.resolved(), &document), expected, "fast={fast}, emit={emit}");
			}
		}
	}

	#[test]
	fn later_motion_keys_update_old_particle_frames_without_backdating_a_local_write() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let pose = |x: f32| Affine3A::from_translation(Vec3::X * x);
		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
		let tip = model.child(arm, InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", cframe(pose(2.0))));
		model.child(tip, InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32));
		let mut document = model.into_document();
		let key = |at, x| MotionKey { at, cframe: transform_cframe(&pose(x)).to_vec(), ..Default::default() };
		let burst = |at| Action { at, target: "Fx.Arm.Tip.Dust".into(), emit: Some(Emit::Count(1)), cframe: Some(transform_cframe(&pose(999.0)).to_vec()), ..Default::default() };
		let mut playback = Playback {
			frames: Some(vec![0.0, 0.01, 0.02, 0.03]),
			actions: vec![
				burst(0.01),
				burst(0.02),
				Action { at: 0.02, target: "Fx.Arm.Tip".into(), set: [("CFrame".into(), cframe_json(pose(5.0)))].into(), ..Default::default() },
				burst(0.03),
			],
			motion: vec![Motion { target: "Fx.Arm".into(), keys: vec![key(0.0, 0.0), key(0.02, 20.0)], ..Default::default() }],
			..Default::default()
		};
		let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.03, true, true).unwrap();
		let read = |r: &Resolved<'_>, document: &Document| {
			let mut scene = crate::scene::extract::extract(document);
			let stats = r.apply_history_timed(document, &mut scene);
			let xs = scene.particles[0].births.as_ref().unwrap().iter().map(|b| b.cframe.translation.x.round() as i32).collect::<Vec<_>>();
			(xs, stats.emitters_kept)
		};
		assert_eq!(read(live.resolved(), &document).0, [12, 25, 25]);
		playback.frames.as_mut().unwrap().push(0.04);
		playback.motion[0].keys.push(key(0.04, 40.0));
		overlay.switch_to_file(&mut document);
		let grown = live.grow(&playback, &document, &[], &[], &[0]).unwrap();
		assert_eq!(grown.anew, None);
		overlay.switch_to_applied(&mut document);
		live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
		assert_eq!(read(live.resolved(), &document), (vec![12, 25, 35], 1));

		// An attachment's own track is absolute until a local property overrides it.
		overlay.switch_to_file(&mut document);
		playback.motion.push(Motion { target: "Fx.Arm.Tip".into(), keys: vec![key(0.0, 60.0), key(0.04, 100.0)], ..Default::default() });
		let resolved = playback.resolve_at(&document, 0.04).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		assert_eq!(read(&resolved, &document).0, [70, 25, 35]);
		undo.restore(&mut document);

		// Property keys still interpolate between values. They are local even on a tracked part.
		playback.motion.truncate(1);
		playback.actions.retain(|action| action.emit.is_some());
		let local = |at, x| TweenKey { at, value: cframe_json(pose(x)), ..Default::default() };
		playback.tweens.push(Tween { target: "Fx.Arm.Tip".into(), property: "CFrame".into(),
			keys: vec![local(0.0, 0.0), local(0.02, 6.0), local(0.04, 2.0)], ..Default::default() });
		let resolved = playback.resolve_at(&document, 0.04).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		assert_eq!(read(&resolved, &document).0, [13, 26, 34]);
		undo.restore(&mut document);
	}

	/// A moving Attachment stands where its track puts it whatever its parent: under a Model, whose
	/// pivot is not the frame its attachments are read in, and moved out under a Folder in the same
	/// moment. An attack's arm Models do both: each Attachment goes under the effect's Folder, is
	/// tracked there and emits LockedToPart bursts, which the engine draws on the track and which were
	/// drawn by the world's origin, written against the model's pivot and read against the Folder's frame.
	#[test]
	fn a_moving_attachment_stands_on_its_track_whatever_its_parent() {
		use crate::scene::build::{ModelBuilder, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{NumberRange, Vector3};
		let mut model = ModelBuilder::new("Fx");
		let root = model.dom.root_ref();
		let visuals = model.child(root, InstanceBuilder::new("Folder").with_name("Visuals"));
		let pivot = Variant::OptionalCFrame(Some(cframe(Affine3A::from_translation(Vec3::new(0.0, 0.0, 20.0)))));
		let arm = model.child(visuals, InstanceBuilder::new("Model").with_name("LHand").with_property("WorldPivotData", pivot));
		model.child(arm, InstanceBuilder::new("Part").with_name("Hand").with_property("CFrame", cframe(Affine3A::from_translation(Vec3::new(0.0, 50.0, 0.0)))).with_property("Size", Vector3::new(1.0, 1.0, 1.0)));
		let attachment = model.child(arm, InstanceBuilder::new("Attachment").with_name("Attachment"));
		let emitter = InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Rate", 0.0f32).with_property("Speed", NumberRange::new(0.0, 0.0)).with_property("Lifetime", NumberRange::new(5.0, 5.0)).with_property("LockedToPart", true);
		model.child(attachment, emitter);
		let mut document = model.into_document();
		document.roots.push(visuals);
		let target = Vec3::new(10.0, 2.0, -3.0);
		let at = |position: Vec3| -> Vec<f32> { cframe_json(Affine3A::from_translation(position)).as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect() };
		let drawn = |document: &mut Document, moved_out: bool| -> (Vec3, Vec<Vec3>) {
			let mut actions = vec![Action { at: 0.1, target: "Visuals.LHand.Attachment.Burst".into(), class: Some("ParticleEmitter".into()), emit: Some(Emit::Count(4)), cframe: Some(at(target)), ..Default::default() }];
			if moved_out {
				actions.insert(0, Action { at: 0.1, target: "Visuals.LHand.Attachment".into(), parent: Some("Visuals".into()), ..Default::default() });
			}
			let keys = vec![MotionKey { at: 0.05, cframe: at(target - Vec3::X), ..Default::default() }, MotionKey { at: 0.1, cframe: at(target), ..Default::default() }];
			let playback = Playback { time: 0.5, actions, motion: vec![Motion { target: "Visuals.LHand.Attachment".into(), keys, ..Default::default() }], ..Default::default() };
			let resolved = playback.resolve(document).unwrap();
			let undo = resolved.apply_state(document).unwrap();
			let mut scene = crate::scene::extract::extract(document);
			resolved.apply_history(document, &mut scene);
			let world = Vec3::from(super::super::beams::world_cframe(document, attachment).unwrap().translation);
			let burst = scene.particles.iter().find(|emitter| emitter.path.ends_with("Burst")).expect("the burst's emitter is in the scene");
			let positions = crate::render::particles::simulate(burst).iter().map(|particle| particle.position).collect();
			undo.restore(document);
			(world, positions)
		};
		for moved_out in [false, true] {
			let (world, positions) = drawn(&mut document, moved_out);
			assert!((world - target).length() < 1e-3, "moved out {moved_out}: the attachment at {world}, its track at {target}");
			assert_eq!(positions.len(), 4, "moved out {moved_out}");
			assert!(positions.iter().all(|position| (*position - target).length() < 1e-2), "moved out {moved_out}: {positions:?}");
		}
	}

	/// An instance reference set by a playback names the instance by its path, null for none: a beam
	/// parented without attachments and given them later (a recording of a script that does so: r-engine),
	/// drawn from then on, until one of them is taken away.
	#[test]
	fn references_set_by_path_play_back() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use crate::scene::extract::extract;
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{CFrame, Matrix3, Vector3};
		let mut model = ModelBuilder::new("Fx");
		let holder = model.part(&PartSpec { name: "Holder".into(), ..PartSpec::default() });
		let at = |x: f32| CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity());
		model.child(holder, InstanceBuilder::new("Attachment").with_name("A").with_property("CFrame", at(-4.0)));
		model.child(holder, InstanceBuilder::new("Attachment").with_name("B").with_property("CFrame", at(4.0)));
		model.child(holder, InstanceBuilder::new("Beam").with_name("Beam"));
		let mut document = model.into_document();
		let set = |at: f32, property: &str, value: serde_json::Value| Action { at, target: "Fx.Holder.Beam".into(), set: [(property.to_string(), value)].into_iter().collect(), ..Default::default() };
		let playback = Playback {
			actions: vec![
				set(0.1, "Attachment0", serde_json::json!("Fx.Holder.A")),
				set(0.1, "Attachment1", serde_json::json!("Fx.Holder.B")),
				set(0.3, "Attachment1", serde_json::Value::Null),
			],
			..Default::default()
		};
		let beams_at = |document: &mut Document, time: f32| -> Vec<(Vec3, Vec3)> {
			let undo = state_at(&playback, document, time);
			let beams = extract(document).beams.iter().map(|beam| (Vec3::from(beam.attachment0.translation), Vec3::from(beam.attachment1.translation))).collect();
			undo.restore(document);
			beams
		};
		assert!(beams_at(&mut document, 0.05).is_empty(), "no attachments yet");
		assert_eq!(beams_at(&mut document, 0.2), [(Vec3::new(-4.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 0.0))]);
		assert!(beams_at(&mut document, 0.4).is_empty(), "Attachment1 taken away");
		// put back as the file has it
		let beam = resolve(&document, "Fx.Holder.Beam").unwrap()[0];
		assert!(props::reference(document.dom.get_by_ref(beam).unwrap(), "Attachment0").is_none());
		// a reference takes a path or null, and the path names an instance
		assert!(Playback { actions: vec![set(0.1, "Attachment0", serde_json::json!(4))], ..Default::default() }.resolve(&document).is_err());
		assert!(Playback { actions: vec![set(0.1, "Attachment0", serde_json::json!("Fx.Holder.C"))], ..Default::default() }.resolve(&document).is_err());
	}

	/// Trail.Attachment0 and Attachment1 (create.roblox.com/docs/reference/engine/classes/Trail):
	/// changing either removes the segments already drawn, even if the next view sees the original pair.
	#[test]
	fn interrupted_trail_forgets_segments_when_an_attachment_changes_back() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
		let mut end = |name: &str, y: f32| model.child(arm, InstanceBuilder::new("Attachment").with_name(name).with_property("CFrame", cframe(Affine3A::from_translation(Vec3::Y * y))));
		let (a, b) = (end("A", 1.0), end("B", -1.0));
		end("Other", 2.0);
		model.child(arm, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a)).with_property("Attachment1", Variant::Ref(b)).with_property("Enabled", true).with_property("Lifetime", 2.0f32));
		let mut document = model.into_document();
		for (property, original) in [("Attachment0", "Fx.Arm.A"), ("Attachment1", "Fx.Arm.B")] {
			let set = |at, target: &str| Action { at, target: "Fx.Arm.Ribbon".into(), set: [(property.to_string(), serde_json::json!(target))].into(), ..Default::default() };
			let actions = vec![set(0.4, "Fx.Arm.Other"), set(0.6, original), set(0.9, original)];
			let keys = vec![MotionKey { at: 0.0, cframe: vec![0.0; 3], ..Default::default() }, MotionKey { at: 1.0, cframe: vec![20.0, 0.0, 0.0], easing: Some("Linear".into()), ..Default::default() }];
			let playback = Playback { actions, motion: vec![Motion { target: "Fx.Arm".into(), keys, ..Default::default() }], ..Default::default() };
			let mut resolved = playback.resolve_at(&document, 0.25).unwrap();
			for time in [0.25, 1.0] {
				assert!(resolved.at(time));
				let scene = drawn_scene(&resolved, &mut document);
				let points = &scene.trails[0].points;
				assert!(points.len() > 1);
				if time < 0.4 {
					assert!(points[0].time < 0.1);
				} else {
					// The repeated assignment at 0.9 leaves the strip from 0.6 intact.
					assert!((points[0].time - 0.6).abs() < 1e-5, "{property}: {:?}", points[0]);
				}
			}
		}
	}

	#[test]
	fn a_live_trail_switches_tracked_anchors_on_a_reference_change() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;

		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..Default::default() });
		let mut end = |name: &str, y: f32| model.child(arm, InstanceBuilder::new("Attachment").with_name(name).with_property("CFrame", cframe(Affine3A::from_translation(Vec3::Y * y))));
		let (a, b) = (end("A", 1.0), end("B", -1.0));
		end("Other", 2.0);
		model.child(arm, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a)).with_property("Attachment1", Variant::Ref(b)).with_property("Enabled", true));
		let mut document = model.into_document();
		let keys = vec![MotionKey { at: 0.0, cframe: vec![0.0; 3], ..Default::default() }];
		let mut playback = Playback { frames: Some(vec![0.0]), motion: vec![Motion { target: "Fx.Arm".into(), keys, ..Default::default() }], ..Default::default() };
		let (mut live, mut overlay) = LiveState::new_in_place(&playback, &mut document, 0.0, true, true).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		live.resolved().apply_history(&document, &mut scene);
		assert_eq!(scene.trails[0].points[0].position0.y, 1.0);

		playback.frames.as_mut().unwrap().push(0.1);
		playback.actions.push(Action { at: 0.1, target: "Fx.Arm.Ribbon".into(), set: [("Attachment0".into(), serde_json::json!("Fx.Arm.Other"))].into(), ..Default::default() });
		overlay.switch_to_file(&mut document);
		let grown = live.grow(&playback, &document, &[], &[], &[]).unwrap();
		assert_eq!(grown.anew, None);
		overlay.switch_to_applied(&mut document);
		live.apply_single(&mut document, &mut overlay, &grown, &mut Changes::default()).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		live.resolved().apply_history(&document, &mut scene);
		assert_eq!(scene.trails[0].points[0].position0.y, 2.0);
	}

	/// With MinLength over 0 a trail's newest point follows its attachments, keeping the time it was made, until
	/// it is MinLength (over the effects' level of detail at its distance from the camera) from the point
	/// before; the next frame makes a new one, checked at once (trail-minlength, trail-lod, and
	/// `fixtures/draw-order.luau` "minlength" in a Roblox client).
	#[test]
	fn trail_points_follow_the_attachments_until_min_length_from_the_last() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{CFrame, Matrix3, Vector3};
		// a trail sliding a stud a frame along X, drawn at 0.5 s; each point's place less where the
		// attachments were at its time, in frames, and the steps between points (first and head left out)
		let read = |min_length: f32, eye: Option<[f32; 3]>| -> (Vec<f32>, Vec<f32>, TrailPoint) {
			let mut model = ModelBuilder::new("Fx");
			let arm = model.part(&PartSpec { name: "Arm".into(), ..PartSpec::default() });
			let a0 = model.child(arm, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.5, 0.0), Matrix3::identity())));
			let a1 = model.child(arm, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", CFrame::new(Vector3::new(0.0, -0.5, 0.0), Matrix3::identity())));
			model.child(arm, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Enabled", true).with_property("Lifetime", 5.0f32).with_property("MinLength", min_length));
			let mut document = model.into_document();
			let motion = vec![Motion {
				target: "Fx.Arm".into(),
				keys: vec![MotionKey { at: 0.0, cframe: vec![0.0, 0.0, 0.0], ..Default::default() }, MotionKey { at: 1.0, cframe: vec![60.0, 0.0, 0.0], easing: Some("Linear".into()), ..Default::default() }],
				..Default::default()
			}];
			let playback = Playback { time: 0.5, motion, trail_eye: eye, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let scene = drawn_scene(&resolved, &mut document);
			let points = &scene.trails[0].points;
			let inner = &points[1..points.len() - 1];
			let lags = inner.iter().map(|point| point.position0.x - point.time * 60.0).collect();
			let steps = inner.windows(2).map(|pair| pair[1].position0.x - pair[0].position0.x).collect();
			(lags, steps, points[points.len() - 1])
		};
		let near = |values: &[f32], expected: f32| values.iter().all(|value| (value - expected).abs() < 1e-3);
		// none, or under a frame's motion: a point each frame, as old as its place
		for min_length in [0.0, 0.5] {
			let (lags, steps, _) = read(min_length, None);
			assert!(near(&lags, 0.0) && near(&steps, 1.0), "MinLength {min_length}: lags {lags:?}, steps {steps:?}");
		}
		// two frames' motion (a hair under): a point every two frames, a frame older than its place; four: three older
		let (lags, steps, _) = read(1.99, None);
		assert!(near(&lags, 1.0) && near(&steps, 2.0), "MinLength 2: lags {lags:?}, steps {steps:?}");
		let (lags, steps, head) = read(3.99, None);
		assert!(near(&lags, 3.0) && near(&steps, 4.0), "MinLength 4: lags {lags:?}, steps {steps:?}");
		// 560 studs from the camera (level of detail 0.55) MinLength 1.99 spaces them as 3.62: every four frames
		let (lags, steps, _) = read(1.99, Some([0.0, 0.0, -560.0]));
		assert!(near(&lags, 3.0) && near(&steps, 4.0), "MinLength 2 at 560 studs: lags {lags:?}, steps {steps:?}");
		// the head is where the attachments are, as old as the frame after the last point was left (28 studs
		// at 28 frames, the head 30 studs at 29 frames)
		assert!((head.position0.x - 30.0).abs() < 1e-3 && (head.time * 60.0 - 29.0).abs() < 1e-3, "head {head:?}");
	}

	#[test]
	fn a_trail_disabled_and_parked_on_the_next_frame_does_not_streak_to_park() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{CFrame, Matrix3, Vector3};
		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..PartSpec::default() });
		let a0 = model.child(arm, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.5, 0.0), Matrix3::identity())));
		let a1 = model.child(arm, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", CFrame::new(Vector3::new(0.0, -0.5, 0.0), Matrix3::identity())));
		model.child(arm, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Enabled", true).with_property("Lifetime", 0.5f32));
		let mut document = model.into_document();
		let frames = vec![0.0, 1.0 / 60.0, 2.0 / 60.0, 3.0 / 60.0];
		let motion = vec![Motion {
			target: "Fx.Arm".into(),
			keys: vec![
				MotionKey { at: 0.0, cframe: vec![0.0, 20.0, 0.0], ..Default::default() },
				MotionKey { at: 1.0 / 60.0, cframe: vec![2.0, 20.0, 0.0], ..Default::default() },
				MotionKey { at: 2.0 / 60.0, cframe: vec![4.0, 20.0, 0.0], ..Default::default() },
				MotionKey { at: 3.0 / 60.0, cframe: vec![0.0, -100000.0, 0.0], ..Default::default() },
			],
			..Default::default()
		}];
		let actions = vec![
			Action { at: 3.0 / 60.0, target: "Fx.Arm.Ribbon".into(), enabled: Some(false), ..Default::default() },
			Action { at: 3.0 / 60.0, target: "Fx.Arm.Ribbon".into(), clear: true, ..Default::default() },
		];
		// Between frame 2 (2/60) and the disable+park frame 3 (3/60), the trail head must stay near Y = 20
		// rather than interpolating partway down toward Y = -100000.
		let playback = Playback { time: 2.5 / 60.0, frames: Some(frames), actions, motion, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let scene = drawn_scene(&resolved, &mut document);
		assert_eq!(scene.trails.len(), 1);
		assert!(!scene.trails[0].points.is_empty());
		for point in &scene.trails[0].points {
			assert!(point.position0.y > 15.0 && point.position1.y > 15.0, "trail stretched toward park: {point:?}");
		}
	}

	#[test]
	fn births_on_grid_frame_within_tolerance_are_not_dropped() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
		model.child(
			part,
			InstanceBuilder::new("ParticleEmitter")
				.with_name("Stream")
				.with_property("Enabled", true)
				.with_property("Rate", 60.0f32)
				.with_property("Lifetime", NumberRange::new(0.1, 0.1)),
		);
		model.child(
			part,
			InstanceBuilder::new("ParticleEmitter")
				.with_name("Burst")
				.with_property("Enabled", false)
				.with_property("Rate", 0.0f32)
				.with_property("Lifetime", NumberRange::new(0.1, 0.1)),
		);
		let mut document = model.into_document();
		// A 4-decimal rounded clip start (e.g. 5.5833 for 335/60) lands 33 us before the 60 Hz frame,
		// inside self.frames' 1e-4 tolerance; bursts within 1e-6 likewise admit float-rounded times.
		// Neither may be silently dropped by age >= 0.0 after being admitted.
		let tick = 423.0_f32 / 60.0; // 7.05
		let playback = Playback {
			time: tick - 3.3e-5,
			actions: vec![Action { at: tick - 3.25e-5, target: "Fx.Part.Burst".into(), emit: Some(Emit::Count(2)), ..Default::default() }],
			..Default::default()
		};
		let resolved = playback.resolve(&document).unwrap();
		let scene = drawn_scene(&resolved, &mut document);
		let stream = scene.particles.iter().find(|emitter| emitter.path.ends_with(".Stream")).unwrap();
		let stream_births = stream.births.as_ref().unwrap();
		assert!(stream_births.iter().any(|birth| stream.age(birth) == 0.0), "Rate birth on admitted frame was dropped: {stream_births:?}");

		let burst_playback = Playback {
			time: 0.5 - 5e-7,
			actions: vec![Action { at: 0.5, target: "Fx.Part.Burst".into(), emit: Some(Emit::Count(3)), ..Default::default() }],
			..Default::default()
		};
		let resolved = burst_playback.resolve(&document).unwrap();
		let scene = drawn_scene(&resolved, &mut document);
		let burst = scene.particles.iter().find(|emitter| emitter.path.ends_with(".Burst")).unwrap();
		let burst_births = burst.births.as_ref().unwrap();
		assert_eq!(burst_births.len(), 3, "Burst within 1e-6 tolerance was dropped: {burst_births:?}");
		assert!(burst_births.iter().all(|birth| burst.age(birth) == 0.0));
	}

	/// A recording's frames list keeps each frame's time at 5 decimals: frame k of 60 a second at k/60 rounded, 3.3 us
	/// after k/60 where that rounds up (k = 1, 4, 7...). A clip draws its moments at the start and every 1/60 s on
	/// (`r-object video`), so its moment k/60 stands for recorded frame k: an emit and a property set in that frame
	/// show there, as without the frames list, not a frame late beside the next frame's. From the start and from a
	/// start mid-recording, resolved at each moment and moved there from the moment before (a clip's kept resolution).
	#[test]
	fn events_on_recorded_frames_show_on_their_own_clip_frame() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let names = ["A", "B", "C", "D"];
		let mut model = ModelBuilder::new("Fx");
		for name in names {
			let part = model.part(&PartSpec { name: name.into(), ..PartSpec::default() });
			model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Enabled", false).with_property("Rate", 0.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		}
		let mut document = model.into_document();
		// a frame's time as a recording writes it
		let recorded = |frame: u32| ((f64::from(frame) / 60.0 * 1e5).round() / 1e5) as f32;
		// whether each part's burst has emitted and its Transparency is set at the moment `resolved` stands at
		let shown = |resolved: &Resolved<'_>, document: &mut Document| -> Vec<(bool, bool)> {
			let undo = resolved.apply_state(document).unwrap();
			let mut scene = crate::scene::extract::extract(document);
			resolved.apply_history(document, &mut scene);
			let out = names
				.iter()
				.map(|name| {
					let burst = scene.particles.iter().find(|emitter| emitter.path.ends_with(&format!(".{name}.Burst"))).unwrap();
					(burst.births.as_ref().is_some_and(|births| !births.is_empty()), number(document, &format!("Fx.{name}"), "Transparency") == 0.5)
				})
				.collect();
			undo.restore(document);
			out
		};
		let (speed, fps) = (1.0f32, 60.0f32);
		// (the clip's start, and the frame of each part's events: rounded up, down, exact; two of them in frames one after
		// the other)
		for (start, frames) in [(0.0f32, [31u32, 32, 30, 34]), (7.2, [460, 463, 466, 461])] {
			let first = (start * 60.0).round() as u32;
			let mut actions = Vec::new();
			for (name, &frame) in names.iter().zip(&frames) {
				actions.push(Action { at: recorded(frame), target: format!("Fx.{name}.Burst"), emit: Some(Emit::Count(1)), ..Default::default() });
				actions.push(Action { at: recorded(frame), target: format!("Fx.{name}"), set: [("Transparency".into(), serde_json::json!(0.5))].into(), ..Default::default() });
			}
			let with = Playback { frames: Some((0..=first + 60).map(recorded).collect()), actions, ..Default::default() };
			let without = Playback { frames: None, ..with.clone() };
			let mut wrong = Vec::new();
			for (label, playback) in [("frames", &with), ("no frames", &without)] {
				let mut kept: Option<Resolved<'_>> = None;
				for index in 0..40u32 {
					// a clip's moment, as `r-object video` works it out
					let time = start + index as f32 * speed / fps;
					let want: Vec<(bool, bool)> = frames.iter().map(|&frame| (first + index >= frame, first + index >= frame)).collect();
					let fresh = shown(&playback.resolve_at(&document, time).unwrap(), &mut document);
					if fresh != want {
						wrong.push(format!("{label}, moment {time} (frame {}): {fresh:?}, not {want:?}", first + index));
					}
					match kept.as_mut() {
						Some(resolved) => assert!(resolved.at(time), "{label}: moves to {time}"),
						None => kept = Some(playback.resolve_at(&document, time).unwrap()),
					}
					if playback.frames.is_some() {
						// (what the world's GUI is read at)
						assert_eq!(kept.as_ref().unwrap().frame_time(), recorded(first + index), "the frame of moment {time}");
					}
					let moved = shown(kept.as_ref().unwrap(), &mut document);
					if moved != want {
						wrong.push(format!("{label}, moved to moment {time} (frame {}): {moved:?}, not {want:?}", first + index));
					}
				}
			}
			assert!(wrong.is_empty(), "from {start} s, (emitted, set) of parts {names:?} with events in frames {frames:?}:\n{}", wrong.join("\n"));
		}
	}

	/// An emitter at Rate 60 stopped in frame 40, two frames later: what client 0.751 showed of forty of them, each stopped alike.
	#[test]
	fn a_clear_takes_the_last_rate_particle_of_an_emitter_switched_off() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let left = |stop: Vec<Action>| {
			let mut model = ModelBuilder::new("Fx");
			let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
			model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("Spark").with_property("Enabled", false).with_property("Rate", 60f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
			let mut document = model.into_document();
			let at = |frame: f32| frame / 60.0;
			let mut actions = vec![Action { at: at(6.0), target: "Fx.Part.Spark".into(), enabled: Some(true), ..Default::default() }];
			actions.extend(stop.into_iter().map(|action| Action { at: at(40.0), target: "Fx.Part.Spark".into(), ..action }));
			let playback = Playback { time: at(42.0), actions, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let undo = resolved.apply_state(&mut document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			undo.restore(&mut document);
			scene.particles.iter().filter_map(|emitter| emitter.births.as_ref()).map(|births| births.iter().count()).sum::<usize>()
		};
		let (off, clear) = (|| Action { enabled: Some(false), ..Default::default() }, || Action { clear: true, ..Default::default() });
		assert_eq!(left(vec![off(), clear()]), 0, "off, then cleared");
		assert_eq!(left(vec![clear(), off()]), 0, "cleared, then off");
		assert_eq!(left(vec![clear()]), 3, "cleared alone: its own frame's and two more");
		assert_eq!(left(vec![off()]), 33, "off alone: the frame it is switched off in still emits");
	}

	/// Rate emitters switched on in a frame of a 60-frames-a-second grid and frozen (TimeScale 0) 24
	/// frames later: the ages in frames of what each draws, as a Roblox client drew them on the sim's
	/// exact frame clock (fixtures/playback-timing.luau "rate", two sessions alike). A particle comes once
	/// the count is past a whole one, not on reaching it, the freezing frame still spawning. Switched on at
	/// 0.2 s and a minute and a half in, where f32 frame times are microseconds off their grid.
	#[test]
	fn rate_emitters_emit_once_their_count_passes_a_whole_particle() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let client: Vec<(f32, Vec<u32>)> = vec![
			(1.0, vec![]),
			(2.0, vec![]),
			(3.0, vec![2]),
			(4.0, vec![7]),
			(5.0, vec![10]),
			(6.0, vec![2, 12]),
			(7.0, vec![5, 14]),
			(10.0, vec![4, 10, 16]),
			(12.0, vec![2, 7, 12, 17]),
			(13.0, vec![0, 4, 9, 13, 18]),
			(15.0, vec![2, 6, 10, 14, 18]),
			(16.0, vec![0, 4, 7, 11, 15, 19]),
			(20.0, vec![1, 4, 7, 10, 13, 16, 19]),
			(30.0, (0..=20).step_by(2).collect()),
			(60.0, (0..=21).collect()),
		];
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
		for (rate, _) in &client {
			model.child(
				part,
				InstanceBuilder::new("ParticleEmitter")
					.with_name(format!("R{rate}"))
					.with_property("Enabled", false)
					.with_property("Rate", *rate)
					.with_property("Lifetime", NumberRange::new(5.0, 5.0)),
			);
		}
		let mut document = model.into_document();
		for on in [12u32, 5700] {
			let frame = |index: u32| index as f32 / 60.0;
			let mut actions: Vec<Action> = client.iter().map(|(rate, _)| Action { at: frame(on), target: format!("Fx.Part.R{rate}"), enabled: Some(true), ..Default::default() }).collect();
			actions.push(Action { at: frame(on + 24), target: "Fx.Part".into(), time_scale: Some(0.0), class: Some("ParticleEmitter".into()), ..Default::default() });
			let playback = Playback { time: frame(on + 30), actions, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let scene = drawn_scene(&resolved, &mut document);
			for (rate, ages) in &client {
				let emitter = scene.particles.iter().find(|emitter| emitter.path.ends_with(&format!(".R{rate}"))).unwrap();
				let mut drawn: Vec<u32> = emitter.births.as_ref().unwrap().iter().map(|birth| (emitter.age(birth) * 60.0).round() as u32).collect();
				drawn.sort_unstable();
				drawn.dedup();
				assert_eq!(&drawn, ages, "Rate {rate} switched on at frame {on}");
			}
		}
	}

	/// What a Roblox client runs of emitters parented out of the world and back (fixtures/playback-timing.luau
	/// "parentout", on its exact 60-frames-a-second clock, two sessions): Rate 10 emitters switched on at a
	/// frame and frozen 33 frames later draw these ages in frames. Parented out 9 frames in and back 12
	/// frames later (the emitter itself or a Model above it), one keeps only what it spawned back in, as if
	/// switched on then; three emitted while it was out leave when it is back.
	#[test]
	fn emitters_out_of_the_world_run_nothing() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
		let holder = model.child(model.model, InstanceBuilder::new("Model").with_name("Holder"));
		let held = model.part(&PartSpec { name: "HeldPart".into(), ..PartSpec::default() });
		model.dom.transfer_within(held, holder);
		let emitter = |name: &str, rate: f32| InstanceBuilder::new("ParticleEmitter").with_name(name).with_property("Enabled", false).with_property("Rate", rate).with_property("Lifetime", NumberRange::new(5.0, 5.0));
		for (name, rate) in [("Ref", 10.0), ("Back", 10.0), ("Out", 0.0)] {
			model.child(part, emitter(name, rate));
		}
		model.child(held, emitter("Held", 10.0));
		let mut document = model.into_document();
		let on = 120u32;
		let frame = |index: u32| (on + index) as f32 / 60.0;
		let act = |at: u32, target: &str| Action { at: frame(at), target: target.into(), ..Default::default() };
		let actions = vec![
			Action { enabled: Some(true), ..act(0, "Fx.Part.Ref") },
			Action { enabled: Some(true), ..act(0, "Fx.Part.Back") },
			Action { enabled: Some(true), ..act(0, "Fx.Holder.HeldPart.Held") },
			Action { parent: Some(String::new()), ..act(0, "Fx.Part.Out") },
			Action { emit: Some(Emit::Count(3)), ..act(3, "Fx.Part.Out") },
			Action { parent: Some("Fx.Part".into()), ..act(6, "Fx.Part.Out") },
			Action { parent: Some(String::new()), ..act(9, "Fx.Part.Back") },
			Action { parent: Some(String::new()), ..act(9, "Fx.Holder") },
			Action { parent: Some("Fx.Part".into()), ..act(21, "Fx.Part.Back") },
			Action { parent: Some("Fx".into()), ..act(21, "Fx.Holder") },
			Action { time_scale: Some(0.0), class: Some("ParticleEmitter".into()), ..act(33, "Fx") },
		];
		let playback = Playback { time: frame(40), actions, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let scene = drawn_scene(&resolved, &mut document);
		for (name, ages) in [("Ref", vec![1u32, 7, 13, 19, 25]), ("Back", vec![4]), ("Held", vec![4]), ("Out", vec![26, 26, 26])] {
			let emitter = scene.particles.iter().find(|emitter| emitter.path.ends_with(&format!(".{name}"))).unwrap();
			let mut drawn: Vec<u32> = emitter.births.as_ref().unwrap().iter().map(|birth| (emitter.age(birth) * 60.0).round() as u32).collect();
			drawn.sort_unstable();
			assert_eq!(drawn, ages, "{name}");
		}
	}

	/// Trails, Beams and legacy effects parented out of the world and back run as emitters do (a Roblox client on its
	/// exact 60-frames-a-second clock, fixtures/playback-timing.luau "parentout2"): parts moving along -X at 10
	/// studs a second from frame 0 to 90, drawn at frame 100; the Trail parented out from frame 30 to 60 keeps only
	/// what it left from 60 (its twin all of it), the Beam scrolls from 0 again at 60, and the Fire out from 20 to 50
	/// holds only what it spawned since 50.
	#[test]
	fn trails_beams_and_legacy_effects_out_of_the_world_run_nothing() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;
		let mut model = ModelBuilder::new("Fx");
		for (name, y) in [("Ref", 0.0f32), ("Out", 5.0)] {
			let part = model.part(&PartSpec { name: format!("{name}Part"), cframe: Affine3A::from_translation(Vec3::new(0.0, y, 0.0)), ..PartSpec::default() });
			let a0 = model.child(part, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(0.0, 0.5, 0.0)))));
			let a1 = model.child(part, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(0.0, -0.5, 0.0)))));
			model.child(part, InstanceBuilder::new("Trail").with_name(format!("{name}Trail")).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Lifetime", 10.0f32).with_property("Enabled", true));
			model.child(part, InstanceBuilder::new("Beam").with_name(format!("{name}Beam")).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("TextureSpeed", 0.25f32).with_property("Enabled", true));
			model.child(part, InstanceBuilder::new("Fire").with_name(format!("{name}Fire")).with_property("Enabled", true));
		}
		let mut document = model.into_document();
		let frame = |index: u32| index as f32 / 60.0;
		let act = |at: u32, target: &str, parent: &str| Action { at: frame(at), target: target.into(), parent: Some(parent.into()), ..Default::default() };
		let motion = ["Fx.RefPart", "Fx.OutPart"]
			.iter()
			.zip([0.0f32, 5.0])
			.map(|(target, y)| Motion { target: (*target).into(), keys: vec![MotionKey { at: 0.0, cframe: vec![0.0, y, 0.0], ..Default::default() }, MotionKey { at: frame(90), cframe: vec![-15.0, y, 0.0], ..Default::default() }], ..Default::default() })
			.collect();
		let actions = vec![
			act(30, "Fx.OutPart.OutTrail", ""),
			act(60, "Fx.OutPart.OutTrail", "Fx.OutPart"),
			act(30, "Fx.OutPart.OutBeam", ""),
			act(60, "Fx.OutPart.OutBeam", "Fx.OutPart"),
			act(20, "Fx.OutPart.OutFire", ""),
			act(50, "Fx.OutPart.OutFire", "Fx.OutPart"),
		];
		let playback = Playback { time: frame(100), actions, motion, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let scene = drawn_scene(&resolved, &mut document);
		// the trails' extent along X: its twin's from 0 to -15, the one taken out from -10 (frame 60) on
		let extent = |name: &str| {
			let trail = scene.trails.iter().find(|trail| trail.path.ends_with(name)).unwrap();
			trail.points.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), point| (low.min(point.position0.x), high.max(point.position0.x)))
		};
		let (low, high) = extent("RefTrail");
		assert!((low + 15.0).abs() < 0.1 && high.abs() < 0.1, "twin: {low}..{high}");
		let (low, high) = extent("OutTrail");
		assert!((low + 15.0).abs() < 0.1 && (high + 10.0).abs() < 0.2, "taken out: {low}..{high}");
		// the beams' scroll: 0.25 · 100 / 60 and 0.25 · 40 / 60
		let offset = |name: &str| scene.beams.iter().find(|beam| beam.path.ends_with(name)).unwrap().texture_offset;
		assert!((offset("RefBeam") - 0.4167).abs() < 0.01 && (offset("OutBeam") - 0.1667).abs() < 0.01, "{} {}", offset("RefBeam"), offset("OutBeam"));
		// the Fire's oldest particle: its twin's from frame 0, the one taken out's from 50
		let oldest = |name: &str| scene.particles.iter().filter(|emitter| emitter.path.contains(name)).flat_map(|emitter| emitter.births.iter().flat_map(|births| births.iter()).map(move |birth| emitter.age(birth))).fold(0.0f32, f32::max);
		assert!(oldest("RefFire") > frame(60), "twin: {}", oldest("RefFire"));
		assert!(oldest("OutFire") <= frame(50) + 1e-3 && oldest("OutFire") > 0.0, "taken out: {}", oldest("OutFire"));
	}

	/// Beam:SetTextureOffset does nothing without a texture, even when a later frame supplies one.
	#[test]
	fn a_beam_offset_uses_the_texture_at_the_call_across_edits_and_rewinds() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use serde_json::json;

		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec::default());
		let mut end = |name: &str, x: f32| model.child(part, InstanceBuilder::new("Attachment").with_name(name).with_property("CFrame", cframe(Affine3A::from_translation(Vec3::X * x))));
		let (a, b) = (end("A", 0.0), end("B", 8.0));
		end("C", 12.0);
		model.child(part, InstanceBuilder::new("Beam").with_name("Ray").with_property("Attachment0", Variant::Ref(a)).with_property("Attachment1", Variant::Ref(b))
			.with_property("TextureSpeed", 0.0f32).with_property("Segments", 2i32).with_property("FaceCamera", false)
			.with_property("TextureMode", rbx_dom_weak::types::Enum::from_u32(0)).with_property("Width0", 1.0f32));
		let mut document = model.into_document();
		let action = |at| Action { at, target: "Fx.Part.Ray".into(), ..Default::default() };
		let actions = vec![
			Action { texture_offset: Some(0.25), ..action(0.125) },
			Action { set: [("Texture".into(), json!("rbxassetid://1")), ("TextureMode".into(), json!(1)), ("TextureLength".into(), json!(2)), ("Width1".into(), json!(3))].into(), ..action(0.25) },
			Action { set: [("TextureContent".into(), json!(""))].into(), ..action(0.375) },
			Action { texture_offset: Some(0.5), ..action(0.5) },
			Action { set: [("TextureContent".into(), json!("rbxassetid://2")), ("TextureMode".into(), json!(0)), ("TextureLength".into(), json!(3))].into(), ..action(0.625) },
			Action { texture_offset: Some(0.125), ..action(0.75) },
			Action { texture_offset: Some(0.75), ..action(0.75) },
			Action { set: [("Attachment1".into(), json!(null))].into(), ..action(0.875) },
			Action { set: [("Attachment1".into(), json!("Fx.Part.C")), ("TextureMode".into(), json!(2)), ("Width0".into(), json!(2))].into(), ..action(1.0) },
		];
		let playback = Playback { actions, frames: Some((0..=8).map(|i| i as f32 / 8.0).collect()), ..Default::default() };
		let mut kept = playback.resolve_at(&document, 0.0).unwrap();
		for t in [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 0.25, 0.625, 1.0] {
			assert!(kept.at(t));
			let fresh = playback.resolve_at(&document, t).unwrap();
			for resolved in [&kept, &fresh] {
				let scene = drawn_scene(resolved, &mut document);
				if t == 0.875 {
					assert!(scene.beams.is_empty());
					continue;
				}
				let beam = &scene.beams[0];
				let phase = if t < 0.75 { 0.0 } else { 0.25 };
				assert_eq!(beam.texture_offset, phase, "at {t}");
				assert_eq!(beam.texture.is_some(), t == 0.25 || t >= 0.625);
				if beam.texture.is_none() {
					continue;
				}
				let mut vertices = Vec::new();
				crate::render::beams::triangles(beam, Vec3::Z * 10.0, Vec3::Z, &mut vertices);
				assert_eq!(vertices.len(), 12);
				let (length, width, repeats) = if t == 1.0 { (12.0, 2.0, 4.0) } else { (8.0, 1.0, if t == 0.25 { 4.0 } else { 3.0 }) };
				for (i, vertex) in vertices.iter().enumerate() {
					let (end, v) = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (1.0, 0.0)][i % 6];
					let f = ((i / 6) as f32 + end) * 0.5;
					let q = width + (3.0 - width) * f;
					assert_eq!(vertex.position, [length * f, q * (0.5 - v), 0.0]);
					assert_eq!(vertex.uvq, [(repeats * f - phase) * q, v * q, q]);
				}
			}
		}
	}

	/// A beam held at TextureSpeed 0 keeps the scroll it built up (a Roblox client 0.751, the scene board's
	/// animated-textures beams, a case's script setting TextureSpeed to 0 after k RenderSteppeds: the texture stays
	/// moved by the speed times (k - 1) / 60 s at k = 10, 30 and 45, held and slowed to 0.0001 alike).
	#[test]
	fn a_beam_keeps_its_scroll_when_its_speed_drops_to_zero() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Ends".into(), ..PartSpec::default() });
		let a0 = model.child(part, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(-6.0, 0.0, 0.0)))));
		let a1 = model.child(part, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(6.0, 0.0, 0.0)))));
		for (name, speed) in [("Held", 1.0f32), ("Back", -1.7), ("Fast", 3.3)] {
			model.child(part, InstanceBuilder::new("Beam").with_name(name).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("TextureSpeed", speed).with_property("Enabled", true));
		}
		let mut document = model.into_document();
		let hold = |name: &str| Action { at: 30.0 / 60.0, target: format!("Fx.Ends.{name}"), set: [("TextureSpeed".to_string(), serde_json::json!(0.0))].into(), ..Default::default() };
		let playback = Playback { time: 1.5, actions: vec![hold("Held"), hold("Back"), hold("Fast")], ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let scene = drawn_scene(&resolved, &mut document);
		for (name, speed) in [("Held", 1.0f64), ("Back", -1.7), ("Fast", 3.3)] {
			let beam = scene.beams.iter().find(|beam| beam.path.ends_with(name)).unwrap();
			assert_eq!(beam.texture_speed, 0.0, "{name}: held");
			let want = (speed * 29.0 / 60.0).rem_euclid(1.0) as f32;
			assert!((beam.texture_offset - want).abs() < 1e-4, "{name}: offset {} where {want}", beam.texture_offset);
		}
	}

	/// A trail goes on from attachments whose part is out of the world (a Roblox client: as its twin's in the
	/// world, still growing; `fixtures/playback-timing.luau` "parentout3")
	#[test]
	fn trails_go_on_from_attachments_out_of_the_world() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;
		let mut model = ModelBuilder::new("Fx");
		let holder = model.child(model.model, InstanceBuilder::new("Model").with_name("Holder"));
		let mover = model.child(holder, InstanceBuilder::new("Part").with_name("Mover").with_property("CFrame", crate::scene::build::cframe(Affine3A::IDENTITY)).with_property("Anchored", true));
		let a0 = model.child(mover, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(0.0, 0.5, 0.0)))));
		let a1 = model.child(mover, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(0.0, -0.5, 0.0)))));
		let still = model.part(&PartSpec { name: "Still".into(), cframe: Affine3A::from_translation(Vec3::new(4.0, 0.0, 0.0)), ..PartSpec::default() });
		model.child(still, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Lifetime", 10.0f32).with_property("MinLength", 0.0f32).with_property("Enabled", true));
		let mut document = model.into_document();
		let frame = |index: u32| index as f32 / 60.0;
		let motion = vec![Motion { target: "Fx.Holder.Mover".into(), keys: vec![MotionKey { at: 0.0, cframe: vec![0.0, 0.0, 0.0], ..Default::default() }, MotionKey { at: frame(90), cframe: vec![-15.0, 0.0, 0.0], ..Default::default() }], ..Default::default() }];
		let actions = vec![
			Action { at: frame(30), target: "Fx.Holder.Mover".into(), parent: Some("".into()), ..Default::default() },
			Action { at: frame(60), target: "Fx.Holder.Mover".into(), parent: Some("Fx.Holder".into()), ..Default::default() },
		];
		// out of the world (45 frames: 7.5 studs on) and back (75 frames)
		for (at, reach) in [(45, -7.5f32), (75, -12.5)] {
			let playback = Playback { time: frame(at), actions: actions.clone(), motion: motion.clone(), ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let scene = drawn_scene(&resolved, &mut document);
			let trail = scene.trails.iter().find(|trail| trail.path.ends_with("Ribbon")).unwrap_or_else(|| panic!("frame {at}: no trail"));
			let (low, high) = trail.points.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), point| (low.min(point.position0.x), high.max(point.position0.x)));
			assert!((low - reach).abs() < 0.1 && high.abs() < 0.1 && trail.points.windows(2).all(|pair| !pair[1].starts_strip), "frame {at}: {low}..{high}");
		}
	}

	/// A ForceField shown after the start fades in, its opacity by smoothstep over 1.9 s, whether it was parented
	/// in or set Visible; an Explosion goes off each time it enters the world and is gone out of it (a Roblox
	/// client, `fixtures/playback-timing.luau` "parentout3")
	#[test]
	fn forcefields_fade_in_when_shown_and_explosions_go_off_entering_the_world() {
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Vector3;
		let mut model = crate::scene::build::ModelBuilder::new("Fx");
		for (name, x) in [("Ref", 0.0f32), ("Back", 16.0), ("Vis", 32.0)] {
			let rig = model.child(model.model, InstanceBuilder::new("Model").with_name(format!("{name}Rig")));
			model.child(rig, InstanceBuilder::new("Part").with_name("Torso").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(x, 0.0, 0.0)))).with_property("Size", Vector3::new(2.0, 2.0, 1.0)).with_property("Anchored", true));
			model.child(rig, InstanceBuilder::new("Humanoid"));
			model.child(rig, InstanceBuilder::new("ForceField").with_name(format!("{name}Field")));
		}
		for name in ["Once", "Again"] {
			model.child(model.model, InstanceBuilder::new("Explosion").with_name(name).with_property("Position", Vector3::new(0.0, -20.0, 0.0)));
		}
		let mut document = model.into_document();
		let frame = |index: u32| index as f32 / 60.0;
		let parent = |at: u32, target: &str, to: &str| Action { at: frame(at), target: target.into(), parent: Some(to.into()), ..Default::default() };
		let visible = |at: u32, on: bool| Action { at: frame(at), target: "Fx.VisRig.VisField".into(), set: BTreeMap::from([("Visible".to_string(), serde_json::Value::Bool(on))]), ..Default::default() };
		let actions = vec![
			parent(20, "Fx.BackRig.BackField", ""),
			parent(50, "Fx.BackRig.BackField", "Fx.BackRig"),
			visible(20, false),
			visible(50, true),
			parent(0, "Fx.Once", ""),
			parent(0, "Fx.Again", ""),
			parent(120, "Fx.Once", "Fx"),
			parent(120, "Fx.Again", "Fx"),
			parent(126, "Fx.Again", ""),
			parent(140, "Fx.Again", "Fx"),
		];
		let scene_at = |document: &mut Document, at: u32| {
			let playback = Playback { time: frame(at), actions: actions.clone(), ..Default::default() };
			let resolved = playback.resolve(document).unwrap();
			drawn_scene(&resolved, document)
		};
		// each ForceField's shown share: its systems' opacity against the one shown throughout
		let opacity = |scene: &Scene, field: &str| -> Option<f32> {
			let emitters: Vec<_> = scene.particles.iter().filter(|emitter| emitter.path.contains(&format!("{field}#"))).collect();
			(!emitters.is_empty()).then(|| emitters.iter().map(|emitter| emitter.transparency.iter().map(|key| 1.0 - key.1).fold(0.0f32, f32::max)).fold(0.0f32, f32::max))
		};
		let smoothstep = |seconds: f32| {
			let x = ((seconds + 0.055) / 1.895).clamp(0.0, 1.0);
			x * x * (3.0 - 2.0 * x)
		};
		// hidden while out and while not Visible
		let scene = scene_at(&mut document, 30);
		assert!(opacity(&scene, "RefField").is_some() && opacity(&scene, "BackField").is_none() && opacity(&scene, "VisField").is_none());
		for at in [62u32, 80, 110, 150, 200] {
			let scene = scene_at(&mut document, at);
			let whole = opacity(&scene, "RefField").unwrap();
			let shown = smoothstep(frame(at - 50));
			for field in ["BackField", "VisField"] {
				let share = opacity(&scene, field).unwrap_or(0.0) / whole;
				assert!((share - shown).abs() < 1e-3, "{field} {} frames after it was shown: {share}, the client's {shown}", at - 50);
			}
		}
		// the explosions' particles' ages: Once from frame 120, Again from 140 (gone at 130, out)
		let ages = |scene: &Scene, name: &str| -> Vec<f32> { scene.particles.iter().filter(|emitter| emitter.path.contains(&format!("{name}#"))).flat_map(|emitter| emitter.births.iter().flat_map(|births| births.iter()).map(move |birth| emitter.age(birth))).collect() };
		let scene = scene_at(&mut document, 130);
		assert!(ages(&scene, "Once").iter().any(|age| (age - frame(10)).abs() < 1e-3), "{:?}", ages(&scene, "Once"));
		assert!(ages(&scene, "Again").is_empty(), "{:?}", ages(&scene, "Again"));
		let scene = scene_at(&mut document, 150);
		let again = ages(&scene, "Again");
		assert!(!again.is_empty() && again.iter().all(|age| *age <= frame(10) + 1e-3), "{again:?}");
	}

	/// A particle is drawn while its age is under its Lifetime, an age reaching it gone; frozen, a spawning
	/// clock exactly at the Lifetime keeps it (a Roblox client on its exact 60-frames-a-second clock,
	/// fixtures/playback-timing.luau "alive" and "edges": running Rate 60 emitters of 3, 4.002, 6, 2.4, 4.5
	/// and 7.5 frames' Lifetime draw ages 0-2, 0-3, 0-5, 0-2, 0-4 and 0-7; ones emitted and frozen 3 and 6
	/// frames later draw at 2 and 5 frames old, frozen a frame later none)
	#[test]
	fn particles_draw_while_their_age_is_under_their_lifetime() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		// (name, Lifetime, how many ages a client draws: 0 to this less 1)
		let lives: [(&str, f32, u32); 6] = [("3", 0.05, 3), ("4", 0.0667, 4), ("6", 0.1, 6), ("2_4", 0.04, 3), ("4_5", 0.075, 5), ("7_5", 0.125, 8)];
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
		for (name, life, _) in lives {
			model.child(part, InstanceBuilder::new("ParticleEmitter").with_name(format!("Run{name}")).with_property("Rate", 60.0f32).with_property("Lifetime", NumberRange::new(life, life)));
			model.child(part, InstanceBuilder::new("ParticleEmitter").with_name(format!("Burst{name}")).with_property("Rate", 0.0f32).with_property("Lifetime", NumberRange::new(life, life)));
		}
		let mut document = model.into_document();
		let frame = |index: u32| index as f32 / 60.0;
		let drawn = |document: &mut Document, playback: &Playback, name: &str| -> Vec<u32> {
			let resolved = playback.resolve(document).unwrap();
			let scene = drawn_scene(&resolved, document);
			let emitter = scene.particles.iter().find(|emitter| emitter.path.ends_with(&format!(".{name}"))).unwrap();
			let mut ages: Vec<u32> = crate::render::particles::simulate(emitter).iter().map(|particle| (particle.age * 60.0).round() as u32).collect();
			ages.sort_unstable();
			ages
		};
		let running = Playback { time: frame(600), ..Default::default() };
		for (name, life, ages) in lives {
			assert_eq!(drawn(&mut document, &running, &format!("Run{name}")), (0..ages).collect::<Vec<u32>>(), "Rate 60, Lifetime {life}");
		}
		// whole-frame Lifetimes frozen on their last frame and on the one after
		for (name, _, frames) in [lives[0], lives[2]] {
			let target = format!("Fx.Part.Burst{name}");
			for (frozen, ages) in [(frames, vec![frames - 1]), (frames + 1, vec![])] {
				let actions = vec![
					Action { at: frame(120), target: target.clone(), emit: Some(Emit::Count(1)), ..Default::default() },
					Action { at: frame(120 + frozen), target: target.clone(), time_scale: Some(0.0), ..Default::default() },
				];
				let playback = Playback { time: frame(120 + frozen + 10), actions, ..Default::default() };
				assert_eq!(drawn(&mut document, &playback, &format!("Burst{name}")), ages, "{frames} frames' Lifetime frozen {frozen} frames after its emission");
			}
		}
	}

	#[test]
	fn events_wait_for_the_next_frame() {
		let frames = [0.0, 0.016, 0.033, 0.05];
		assert_eq!(quantize(&frames, 0.02), 0.033);
		assert_eq!(quantize(&frames, 0.016), 0.016);
		// a TimeScale set in a frame governs that frame's step, from the frame before
		assert_eq!(quantize_step(&frames, 0.02), 0.016);
		assert_eq!(frame_times(None, 0.05, 0.0).len(), 4);
		assert_eq!(frame_times(None, 0.05, 0.05)[0], -3.0 / 60.0);
	}

	#[test]
	fn a_live_view_mask_taken_on_through_new_turns_is_the_mask_made_anew() {
		let base = Timeline {
			time_scale: vec![(-0.1, 0.5), (0.3, 1.0), (1.2, 0.25), (2.5, 2.0)],
			spawn_scale: vec![(0.35, 0.75), (2.0, 1.5)],
			..Timeline::default()
		};
		let bare = Timeline::default();
		// a view's turns as a live scene scans them: the first from the start of time, then where it changed
		let view: Vec<(f32, f32)> = std::iter::once((f32::NEG_INFINITY, 1.0)).chain((1..40).map(|turn| (2.6 + turn as f32 * 0.137, (turn % 2) as f32))).collect();
		let masked_by = |base: &Timeline, view: &[(f32, f32)], start: f32| {
			Timeline { time_scale: masked(&base.time_scale, view), spawn_scale: masked(&base.spawn_scale, view), ..base.clone() }.with_curves(start)
		};
		for base in [&base, &bare] {
			for start in [0.0f32, -0.05, -1.5] {
				for split in [1, 2, 7, 39] {
					let mut timeline = masked_by(base, &view[..split], start);
					let mut at = split;
					// taken on a few turns at a time, as frames come
					for step in [1, 3, 5, 40] {
						let to = (at + step).min(view.len());
						if at == to {
							break;
						}
						assert!(timeline.masked_extends(base, &view[at..to], start));
						timeline.extend_masked(base, &view[at..to]);
						at = to;
						assert_eq!(format!("{timeline:?}"), format!("{:?}", masked_by(base, &view[..at], start)), "start {start}, split {split}, at {at}");
					}
				}
			}
		}
		// turns not after every time it holds are masked anew
		let timeline = masked_by(&base, &view[..1], 0.0);
		assert!(!timeline.masked_extends(&base, &[(2.0, 0.0)], 0.0));
		assert!(!timeline.masked_extends(&base, &[(3.0, 0.0), (3.0, 1.0)], 0.0));
		assert!(!timeline.masked_extends(&base, &[(3.0, 0.0)], -0.05));
		assert!(!timeline.masked_extends(&base, &[], 0.0));
	}

	#[test]
	fn fast_curve_channel_and_incremental_scans_match_fresh_resolution() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{CFrame, Matrix3, NumberRange, Vector3};

		// 1) ScaleCurve::at is bit-for-bit identical to Timeline::integral across prewarm, knots, and duplicates.
		let scales = vec![(-1.0, 0.5), (0.0, 1.0), (0.5, 0.25), (0.5, 2.0), (1.25, 0.0), (2.0, 1.5), (3.5, 0.75)];
		for start in [0.0f32, -0.5, -1.5] {
			let curve = ScaleCurve::from_scales(&scales, start);
			for step in -40..=260 {
				let t = step as f32 * 0.02;
				assert_eq!(curve.at(t).to_bits(), Timeline::integral(&scales, start, t).to_bits(), "start={start} t={t}");
			}
		}

		// 2) Pre-resolved keyframe and event channels match naive tween_at and fresh resolution.
		let tween = Tween {
			target: "Fx.Part".into(),
			property: "Transparency".into(),
			keys: vec![
				TweenKey { at: 1.0, value: serde_json::json!(0.8), easing: Some("Quad".into()), direction: Some("Out".into()) },
				TweenKey { at: 0.0, value: serde_json::json!(0.0), easing: None, direction: None },
				TweenKey { at: 0.4, value: serde_json::json!(0.3), easing: Some("Linear".into()), direction: None },
			],
			..Default::default()
		};
		let mut key_channel = Channel { referent: Ref::none(), property: "Transparency", alias: None, integer_id: false, initial: Some(serde_json::json!(0.0)), events: Vec::new(), keyframes: Some(std::sync::Arc::new(tween.clone())), sorted_keyframes: Vec::new(), states: Vec::new(), done: 0, tweens: false };
		key_channel.finalize(&[]);
		for step in -2..=24 {
			let t = step as f32 * 0.05;
			assert_eq!(key_channel.at(t), tween_at(&tween, t, Some(&serde_json::json!(0.0))), "keyframe channel at t={t}");
		}

		// 3) Incremental RateScan (including disabled-span skipping), TrailScan, BeamScan, and watched_timeline
		//    stepped across sparse moments match fresh single-moment resolution on every birth, trail point, and beam offset.
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Mover".into(), size: Vec3::splat(2.0), ..PartSpec::default() });
		let a0 = model.child(part, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.5, 0.0), Matrix3::identity())));
		let a1 = model.child(part, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", CFrame::new(Vector3::new(0.0, -0.5, 0.0), Matrix3::identity())));
		model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("Stream").with_property("Enabled", false).with_property("Rate", 30.0f32).with_property("Lifetime", NumberRange::new(0.8, 0.8)));
		model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("Idle").with_property("Enabled", false).with_property("Rate", 40.0f32).with_property("Lifetime", NumberRange::new(1.0, 1.0)));
		model.child(part, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Enabled", true).with_property("Lifetime", 0.6f32).with_property("MinLength", 0.1f32));
		model.child(part, InstanceBuilder::new("Beam").with_name("Arc").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Enabled", true).with_property("TextureSpeed", 1.5f32));
		let mut doc_inc = model.into_document();
		let mut doc_fresh = doc_inc.copy();

		let keys: Vec<MotionKey> = (0..=240).map(|i| {
			let t = i as f32 / 60.0;
			MotionKey { at: t, cframe: vec![(t * 2.0).sin() * 6.0, 2.0, (t * 1.5).cos() * 4.0], ..Default::default() }
		}).collect();
		let playback = Playback {
			actions: vec![
				Action { at: 0.5, target: "Fx.Mover.Stream".into(), enabled: Some(true), ..Default::default() },
				Action { at: 1.5, target: "Fx.Mover.Stream".into(), enabled: Some(false), ..Default::default() },
				Action { at: 2.8, target: "Fx.Mover.Stream".into(), enabled: Some(true), ..Default::default() },
				Action { at: 1.0, target: "Fx.Mover.Stream".into(), time_scale: Some(0.5), ..Default::default() },
				Action { at: 2.0, target: "Fx.Mover.Stream".into(), time_scale: Some(1.0), ..Default::default() },
				Action { at: 1.2, target: "Fx.Mover.Arc".into(), enabled: Some(false), ..Default::default() },
				Action { at: 2.1, target: "Fx.Mover.Arc".into(), enabled: Some(true), ..Default::default() },
				Action { at: 2.2, target: "Fx.Mover.Arc".into(), set: [("TextureSpeed".into(), serde_json::json!(2.75))].into_iter().collect(), ..Default::default() },
				Action { at: 1.8, target: "Fx.Mover.Ribbon".into(), clear: true, ..Default::default() },
			],
			motion: vec![Motion { target: "Fx.Mover".into(), keys, ..Default::default() }],
			viewer: vec![
				ViewerKey { at: 0.0, cframe: [0.0, 4.0, 25.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], fov: 60.0, aspect: 16.0 / 9.0 },
				ViewerKey { at: 1.0, cframe: [0.0, 4.0, 25.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0], fov: 60.0, aspect: 16.0 / 9.0 },
				ViewerKey { at: 2.0, cframe: [0.0, 4.0, 25.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], fov: 60.0, aspect: 16.0 / 9.0 },
			],
			..Default::default()
		};

		let mut resolved = playback.resolve_at(&doc_inc, 0.0).unwrap();
		let mut total_substeps = 0u64;
		for &t in &[0.0f32, 0.4, 1.0, 1.65, 2.5, 3.3, 3.95] {
			assert!(resolved.at(t));
			let undo_inc = resolved.apply_state(&mut doc_inc).unwrap();
			let mut scene_inc = crate::scene::extract::extract(&doc_inc);
			let hstats = resolved.apply_history_timed(&doc_inc, &mut scene_inc);
			total_substeps += hstats.particle_substeps;
			undo_inc.restore(&mut doc_inc);

			let fresh = playback.resolve_at(&doc_fresh, t).unwrap();
			let scene_fresh = drawn_scene(&fresh, &mut doc_fresh);

			assert_eq!(scene_inc.particles.len(), scene_fresh.particles.len(), "t={t}");
			for (a, b) in scene_inc.particles.iter().zip(&scene_fresh.particles) {
				assert_eq!(a.births, b.births, "emitter {} births mismatch at t={t}", a.path);
			}
			assert_eq!(scene_inc.beams.len(), scene_fresh.beams.len());
			for (a, b) in scene_inc.beams.iter().zip(&scene_fresh.beams) {
				assert_eq!(a.texture_offset.to_bits(), b.texture_offset.to_bits(), "beam {} offset mismatch at t={t}", a.path);
			}
			assert_eq!(scene_inc.trails.len(), scene_fresh.trails.len());
			for (a, b) in scene_inc.trails.iter().zip(&scene_fresh.trails) {
				assert_eq!(a.points.len(), b.points.len(), "trail {} point count mismatch at t={t}", a.path);
				assert_eq!(a.dropped_length.to_bits(), b.dropped_length.to_bits(), "trail dropped_length mismatch at t={t}");
				for (pa, pb) in a.points.iter().zip(&b.points) {
					assert_eq!(pa.time.to_bits(), pb.time.to_bits());
					assert_eq!(pa.starts_strip, pb.starts_strip);
					assert_eq!(pa.position0.to_array().map(f32::to_bits), pb.position0.to_array().map(f32::to_bits), "trail point0 mismatch at t={t}: {pa:?} vs {pb:?}");
					assert_eq!(pa.position1.to_array().map(f32::to_bits), pb.position1.to_array().map(f32::to_bits), "trail point1 mismatch at t={t}: {pa:?} vs {pb:?}");
				}
			}
		}
		// Idle emitter is never enabled -> 0 substeps; Stream skips [0, 0.5) and [1.5, 2.8) -> well below 2 * 240.
		assert!(total_substeps > 0 && total_substeps < 200, "disabled spans must be fast-skipped (got {total_substeps} substeps)");
	}

	#[test]
	fn a_window_of_drawn_frames_keeps_the_past_and_defers_to_a_recording() {
		let mut playback = Playback { prewarm: 0.1, ..Default::default() };
		playback.supply_frames(&[0.03333, 0.03333, 0.2]);
		let expected = [0.0f32, 1.0 / 60.0, 0.03333, 0.2];
		assert_eq!(playback.frames.as_deref(), Some(expected.as_slice()));
		let warmed = frame_times(playback.frames.as_deref(), 0.2, playback.prewarm);
		assert_eq!(warmed[0], -0.1);
		assert_eq!(&warmed[6..], &expected);
		assert_eq!(update_before(playback.frames.as_deref(), 0.1), 0.03333);
		assert_eq!(quantize(&warmed, 0.1), 0.2);
		playback.supply_frames(&[0.0, 0.1]);
		assert_eq!(playback.frames.as_deref(), Some(expected.as_slice()));
	}

	/// `frame_times` sorts unsorted user-provided `Playback::frames` and drops non-finite values so
	/// downstream binary searches (`quantize`, `partition_point`) never see unsorted timestamps.
	#[test]
	fn frame_times_sorts_and_filters_non_finite_recorded_frames() {
		let unsorted = vec![0.5f32, f32::NAN, 0.1, f32::INFINITY, 0.0, f32::NEG_INFINITY, 0.25, 2.0];
		let grid = frame_times(Some(&unsorted), 1.0, 0.0);
		assert_eq!(grid, vec![0.0, 0.1, 0.25, 0.5]);
		assert!(grid.windows(2).all(|w| w[0] <= w[1]));

		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;

		let mut model = ModelBuilder::new("UnsortedFrames");
		let part = model.part(&PartSpec { name: "Part".into(), size: Vec3::splat(2.0), ..Default::default() });
		model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("E").with_property("Enabled", false).with_property("Rate", 30.0f32).with_property("Lifetime", NumberRange::new(1.0, 1.0)));
		let mut doc_a = model.into_document();
		let mut doc_b = doc_a.copy();
		let action = Action { at: 0.12, target: "UnsortedFrames.Part.E".into(), enabled: Some(true), ..Default::default() };
		let pb_unsorted = Playback { time: 0.4, frames: Some(vec![0.5, f32::NAN, 0.25, 0.0, 0.1, f32::INFINITY]), actions: vec![action.clone()], ..Default::default() };
		let pb_sorted = Playback { time: 0.4, frames: Some(vec![0.0, 0.1, 0.25, 0.5]), actions: vec![action], ..Default::default() };

		let ra = pb_unsorted.resolve(&doc_a).unwrap();
		let sa = drawn_scene(&ra, &mut doc_a);

		let rb = pb_sorted.resolve(&doc_b).unwrap();
		let sb = drawn_scene(&rb, &mut doc_b);

		assert_eq!(sa, sb);
	}

	/// Moving trails near `MinLength` must render byte-identical PNGs whether the target moment is
	/// stepped densely (60 fps), sparsely (4 fps), alone, or inside a full `video::run_with` clip.
	#[test]
	fn moving_trail_renders_identical_png_bytes_dense_sparse_alone_and_in_clip() {
		use crate::render::camera::CameraSpec;
		use crate::render::{Background, Renderer, ViewRequest};
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;

		let dir = std::env::temp_dir().join(format!("r-object-trail-exact-{}", std::process::id()));
		let _ = std::fs::remove_dir_all(&dir);
		std::fs::create_dir_all(&dir).unwrap();

		let mut model = ModelBuilder::new("TrailExact");
		let mover = model.part(&PartSpec { name: "Mover".into(), size: Vec3::splat(0.5), ..Default::default() });
		let a0 = model.child(mover, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", Variant::CFrame(cframe(Affine3A::from_translation(Vec3::new(0.0, -1.0, 0.0))))));
		let a1 = model.child(mover, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", Variant::CFrame(cframe(Affine3A::from_translation(Vec3::new(0.0, 1.0, 0.0))))));
		// MinLength = 0.5 with a speed of 30 studs/s -> ~0.5000 studs per 60 Hz frame, maximizing
		// sensitivity to any ULP drift from reusing an earlier moment's `pose(T1)^-1 * cframe0(T1)`.
		model.child(
			mover,
			InstanceBuilder::new("Trail")
				.with_name("Ribbon")
				.with_property("Attachment0", Variant::Ref(a0))
				.with_property("Attachment1", Variant::Ref(a1))
				.with_property("Enabled", true)
				.with_property("Lifetime", 0.6f32)
				.with_property("MinLength", 0.5f32),
		);
		let rbxm = dir.join("trail.rbxm");
		std::fs::write(&rbxm, model.to_rbxm().unwrap()).unwrap();
		let doc_base = model.into_document();

		// Motion with translation + rotation across 60 Hz steps hovering right at MinLength = 0.5.
		let mut keys = Vec::new();
		for step in 0..=60 {
			let t = step as f32 / 60.0;
			let angle = t * 2.3;
			let rot = glam::Quat::from_euler(glam::EulerRot::YXZ, angle, angle * 0.4, angle * 0.2);
			let cf = Affine3A::from_rotation_translation(rot, Vec3::new(-10.0 + 30.0 * t, (t * 4.0).sin() * 0.5, (t * 3.0).cos() * 0.5));
			let m = cf.matrix3;
			let tr = cf.translation;
			keys.push(MotionKey {
				at: t,
				cframe: vec![tr.x, tr.y, tr.z, m.x_axis.x, m.y_axis.x, m.z_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y, m.x_axis.z, m.y_axis.z, m.z_axis.z],
				easing: None,
				direction: None,
			});
		}
		let playback = Playback {
			motion: vec![Motion { target: "TrailExact.Mover".into(), keys, ..Default::default() }],
			..Default::default()
		};

		let target_t = 0.75f32;
		let gpu = crate::render::test_gpu();
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&dir) });
		let renderer = Renderer::new(gpu, assets).expect("a renderer");
		let view = ViewRequest {
			width: 96,
			height: 64,
			msaa: 1,
			bloom: false,
			background: Background::Color([0.05, 0.05, 0.08]),
			camera: CameraSpec::LookAt { eye: [4.0, 2.0, 18.0], target: [4.0, 0.0, 0.0], fov: 50.0 },
			..Default::default()
		};

		let encode_scene_png = |scene: &Scene, name: &str| -> Vec<u8> {
			let (images, _) = renderer.render(scene, std::slice::from_ref(&view)).unwrap();
			let file = dir.join(format!("{name}.png"));
			crate::output::write_png(&file, images[0].width, images[0].height, &images[0].rgba, true).unwrap();
			std::fs::read(&file).unwrap()
		};

		// 1. Alone (fresh resolve at t = 0.75)
		let mut doc_alone = doc_base.copy();
		let r_alone = playback.resolve_at(&doc_alone, target_t).unwrap();
		let s_alone = drawn_scene(&r_alone, &mut doc_alone);
		assert!(s_alone.trails[0].points.len() >= 5, "trail should have multiple active points");
		let png_alone = encode_scene_png(&s_alone, "alone");

		// 2. Dense 60 fps sequential stepping via `at()` — must hit the TrailScan cache on every
		//    subsequent frame (1 full scan from 0 on frame 0, O(N) total grid frames scanned, not O(N^2)).
		let mut doc_dense = doc_base.copy();
		let mut r_dense = playback.resolve_at(&doc_dense, 0.0).unwrap();
		let mut s_dense = Scene::default();
		for frame in 0..=45 {
			let t = frame as f32 / 60.0;
			assert!(r_dense.at(t));
			let s = drawn_scene(&r_dense, &mut doc_dense);
			if frame == 45 {
				s_dense = s;
			}
		}
		let full_scans = r_dense.trail_full_scans.load(std::sync::atomic::Ordering::Relaxed);
		let frames_scanned = r_dense.trail_frames_scanned.load(std::sync::atomic::Ordering::Relaxed);
		assert_eq!(full_scans, 1, "moving trail at 60 fps must hit TrailScan cache on every frame after frame 0 (saw {full_scans} full rescans)");
		assert_eq!(frames_scanned, 46, "moving trail over 46 60-Hz frames must scan each grid frame once (O(N), not O(N^2)); scanned {frames_scanned}");
		assert_eq!(s_dense.trails[0].points.len(), s_alone.trails[0].points.len());
		let png_dense = encode_scene_png(&s_dense, "dense");

		// 3. Sparse 4 fps sequential stepping via `at()`
		let mut doc_sparse = doc_base.copy();
		let mut r_sparse = playback.resolve_at(&doc_sparse, 0.0).unwrap();
		let mut s_sparse = Scene::default();
		for &t in &[0.0f32, 0.25, 0.5, target_t] {
			assert!(r_sparse.at(t));
			let u = r_sparse.apply_state(&mut doc_sparse).unwrap();
			let mut s = crate::scene::extract::extract(&doc_sparse);
			r_sparse.apply_history(&doc_sparse, &mut s);
			u.restore(&mut doc_sparse);
			s_sparse = s;
		}
		let png_sparse = encode_scene_png(&s_sparse, "sparse");

		// 4. Full `video::run_with` clip at 20 fps (frame 15 is t = 0.75)
		let scenes = crate::job::SceneCache::default();
		let clip_out = dir.join("clip");
		let clip_job = crate::video::VideoJob {
			input: rbxm.display().to_string(),
			select: None,
			out: Some(clip_out.clone()),
			view: view.clone(),
			name: "front".into(),
			playback: Some(playback.clone()),
			playback_file: None,
			playback_overlay: None,
			start: 0.0,
			duration: 0.8,
			fps: 20.0,
			speed: 1.0,
			times: None,
			orbit: 0.0,
			format: crate::video::VideoFormat::Png,
			sheet: 0,
			materials_from: None,
			lighting_from: None,
			map: None,
			frame: None,
			focus: None,
			ffmpeg: None,
			camera_track: None,
			keep_default_camera: false,
			sheet_first: false,
			copies: Vec::new(),
			relative_to: None,
			nvenc: None,
		};
		crate::video::run_with(&renderer, &scenes, &clip_job, None, None).unwrap();
		let png_clip = std::fs::read(clip_out.join("frames").join("0015.png")).unwrap();

		assert_eq!(png_dense, png_alone, "dense 60 fps trail PNG must match alone byte-for-byte");
		assert_eq!(png_sparse, png_alone, "sparse 4 fps trail PNG must match alone byte-for-byte");
		assert_eq!(png_clip, png_alone, "full video clip trail PNG must match alone byte-for-byte");

		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A trail's kept history lets go of the points that expired, and its frames stay the ones a moment
	/// resolved alone has: the same points and the same dropped length, bit for bit, with MinLength and
	/// without, while Lifetime shrinks, and once it grows past the one the history was cut for (the
	/// history is then made again from the first frame).
	#[test]
	fn a_trail_s_history_keeps_no_expired_points() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;

		for min_length in [0.0f32, 0.1] {
			let mut model = ModelBuilder::new("TrailHistory");
			let mover = model.part(&PartSpec { name: "Mover".into(), size: Vec3::splat(0.5), ..Default::default() });
			let attachment = |model: &mut ModelBuilder, name: &str, y: f32| model.child(mover, InstanceBuilder::new("Attachment").with_name(name).with_property("CFrame", Variant::CFrame(cframe(Affine3A::from_translation(Vec3::new(0.0, y, 0.0))))));
			let (a0, a1) = (attachment(&mut model, "A0", -1.0), attachment(&mut model, "A1", 1.0));
			let trail = model.child(
				mover,
				InstanceBuilder::new("Trail")
					.with_name("Ribbon")
					.with_property("Attachment0", Variant::Ref(a0))
					.with_property("Attachment1", Variant::Ref(a1))
					.with_property("Enabled", true)
					.with_property("Lifetime", 0.2f32)
					.with_property("MinLength", min_length),
			);
			let doc_base = model.into_document();
			// two seconds along a wavy line, 20 studs a second: a point a frame
			let keys = (0..=120)
				.map(|step| {
					let t = step as f32 / 60.0;
					MotionKey { at: t, cframe: vec![-20.0 + 20.0 * t, (t * 4.0).sin(), (t * 3.0).cos(), 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], easing: None, direction: None }
				})
				.collect();
			let playback = Playback { motion: vec![Motion { target: "TrailHistory.Mover".into(), keys, ..Default::default() }], ..Default::default() };
			let with_lifetime = |document: &mut Document, lifetime: f32| {
				document.dom.get_by_ref_mut(trail).unwrap().properties.insert(rbx_dom_weak::ustr("Lifetime"), Variant::Float32(lifetime));
			};
			// the trail at a moment resolved alone
			let alone = |time: f32, lifetime: f32| {
				let mut document = doc_base.copy();
				with_lifetime(&mut document, lifetime);
				let resolved = playback.resolve_at(&document, time).unwrap();
				let undo = resolved.apply_state(&mut document).unwrap();
				let mut scene = crate::scene::extract::extract(&document);
				resolved.apply_history(&document, &mut scene);
				undo.restore(&mut document);
				scene.trails.remove(0)
			};
			let mut document = doc_base.copy();
			let mut resolved = playback.resolve_at(&document, 0.0).unwrap();
			let (mut most_kept, mut most_live, mut made) = (0, 0, 0);
			for frame in 0..=120 {
				let time = frame as f32 / 60.0;
				// Lifetime shrinks, then grows past what the history was cut for
				let lifetime = match frame {
					0..=59 => 0.2,
					60..=89 => 0.1,
					_ => 0.5,
				};
				with_lifetime(&mut document, lifetime);
				assert!(resolved.at(time));
				let undo = resolved.apply_state(&mut document).unwrap();
				let mut scene = crate::scene::extract::extract(&document);
				resolved.apply_history(&document, &mut scene);
				undo.restore(&mut document);
				let (stepped, alone) = (&scene.trails[0], alone(time, lifetime));
				assert_eq!(stepped.points, alone.points, "the trail's points at {time} (Lifetime {lifetime}, MinLength {min_length})");
				assert_eq!(stepped.dropped_length.to_bits(), alone.dropped_length.to_bits(), "the trail's dropped length at {time}: {} and {} alone", stepped.dropped_length, alone.dropped_length);
				let kept = resolved.trails.lock().get(&trail).map_or(0, |scan| scan.points.len());
				assert!(kept <= stepped.points.len() + 1, "{kept} points kept at {time} for a trail of {}", stepped.points.len());
				(most_kept, most_live) = (most_kept.max(kept), most_live.max(stepped.points.len()));
				made = made.max(frame + 1);
			}
			assert!(most_live >= 20 && most_kept <= most_live + 1 && most_kept < made / 2, "MinLength {min_length}: {most_kept} points kept at most, {most_live} drawn at most, {made} frames");
			assert!(resolved.trails.lock().get(&trail).is_some_and(|scan| scan.dropped > 0.0 && scan.cut_for == 0.5), "the history was cut for the Lifetime it ended with");
			assert_eq!(resolved.trail_full_scans.load(std::sync::atomic::Ordering::Relaxed), 2, "the history is made once, and once more when Lifetime grew past the one it was cut for");
		}
	}

	/// Legacy `Fire` expands into two `ParticleEmitter` systems (flame + secondary wisps) sharing one
	/// `Ref` with distinct seeds and boxes. Near the viewer frustum edge, per-system viewer
	/// masking keyed by `(referent, emitter.seed)` must produce identical births regardless of
	/// emitter evaluation order or parallel execution.
	#[test]
	fn legacy_fire_viewer_mask_is_deterministic_near_frustum_edge() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rayon::prelude::*;

		let mut model = ModelBuilder::new("LegacyEdge");
		let part = model.part(&PartSpec { name: "Torch".into(), size: Vec3::splat(1.0), ..Default::default() });
		model.child(
			part,
			InstanceBuilder::new("Fire")
				.with_name("Flame")
				.with_property("Enabled", true)
				.with_property("Size", 10.0f32)
				.with_property("Heat", 20.0f32),
		);
		let doc = model.into_document();
		let base_scene = crate::scene::extract::extract(&doc);
		assert!(base_scene.particles.len() >= 2, "Fire must expand into flame + secondary systems");
		let z = 10.0f32;
		let aspect = 16.0 / 9.0;
		let half_width = (35.0f32.to_radians()).tan() * aspect;
		// Where along x the viewer's left side just touches each system's box, and the viewer between the two:
		// strictly outside the smaller one, strictly inside the larger.
		let boxes: Vec<(Vec3, Vec3)> = base_scene.particles.iter().map(|e| e.way().bounds(&e.cframe, e.size)).collect();
		let touches = |&(low, high): &(Vec3, Vec3)| high.x + half_width * (z - low.z);
		let (least, most) = boxes.iter().map(touches).fold((f32::INFINITY, f32::NEG_INFINITY), |(least, most), at| (least.min(at), most.max(at)));
		assert!(most > least + 0.5, "Fire sub-systems must have distinct boxes: {boxes:?}");
		let cam_x = (least + most) * 0.5;
		let viewer_key = ViewerKey {
			at: 0.0,
			cframe: [cam_x, 0.0, z, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
			fov: 70.0,
			aspect,
		};
		assert!(boxes.iter().any(|&bounds| !viewer_key.sees(bounds)) && boxes.iter().any(|&bounds| viewer_key.sees(bounds)), "one box outside the frustum, one overlapping it");
		let playback = Playback {
			time: 0.8,
			viewer: vec![viewer_key],
			..Default::default()
		};

		// Forward order vs reversed emitter order on separate fresh resolutions must yield the
		// exact same births per emitter seed, AND the two systems' masks must actually differ
		// (the smaller-reach system is culled to 0 births while the larger-reach system emits).
		let eval = |reverse: bool| -> Vec<(u64, Option<super::Births>)> {
			let resolved = playback.resolve(&doc).unwrap();
			let mut scene = crate::scene::extract::extract(&doc);
			if reverse {
				scene.particles.reverse();
			}
			resolved.apply_history(&doc, &mut scene);
			let mut out: Vec<(u64, Option<super::Births>)> = scene.particles.into_iter().map(|e| (e.seed, e.births)).collect();
			out.sort_by_key(|(seed, _)| *seed);
			out
		};
		let forward = eval(false);
		let reversed = eval(true);
		assert_eq!(forward, reversed, "legacy Fire viewer mask must not depend on which sub-system evaluates first");
		let counts: Vec<usize> = forward.iter().map(|(_, b)| b.as_ref().map_or(0, |births| births.len())).collect();
		assert!(counts.contains(&0) && counts.iter().any(|&n| n > 0), "Fire sub-systems must have different frustum masks (one culled, one emitting), got birth counts {counts:?}");

		// Parallel evaluation on a shared Resolved across many runs must also match bit-for-bit.
		let resolved = playback.resolve(&doc).unwrap();
		let parallel: Vec<Vec<(u64, Option<super::Births>)>> = (0..16)
			.into_par_iter()
			.map(|i| {
				let mut scene = base_scene.clone();
				if i % 2 == 1 {
					scene.particles.reverse();
				}
				resolved.apply_history(&doc, &mut scene);
				let mut out: Vec<(u64, Option<super::Births>)> = scene.particles.into_iter().map(|e| (e.seed, e.births)).collect();
				out.sort_by_key(|(seed, _)| *seed);
				out
			})
			.collect();
		for run in &parallel {
			assert_eq!(run, &forward, "parallel legacy Fire viewer mask must match serial deterministically");
		}
	}

	/// A legacy effect's systems keep their own frame on the mount in a playback: Sparkles' stars leave
	/// across the effect's up axis (their system is turned for it), as they do without one, not along
	/// the part's X axis' circle (up and down).
	#[test]
	fn a_legacy_systems_frame_keeps_its_turn_in_a_playback() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;

		let mut model = ModelBuilder::new("LegacyFrame");
		let part = model.part(&PartSpec { name: "Holder".into(), size: Vec3::splat(0.2), ..Default::default() });
		model.child(part, InstanceBuilder::new("Sparkles").with_name("Sparkles").with_property("Enabled", true));
		let doc = model.into_document();
		let playback = Playback { time: 1.0, ..Default::default() };
		let resolved = playback.resolve(&doc).unwrap();
		let mut scene = crate::scene::extract::extract(&doc);
		resolved.apply_history(&doc, &mut scene);
		let stars = scene.particles.iter().find(|emitter| emitter.path.ends_with("#stars")).expect("Sparkles' stars");
		let particles: Vec<_> = crate::render::particles::simulate(stars).into_iter().filter(|particle| particle.age > 0.15 && particle.age < 0.4).collect();
		assert!(particles.len() > 4, "{} young stars", particles.len());
		let spread = |axis: fn(Vec3) -> f32| {
			let values: Vec<f32> = particles.iter().map(|particle| axis(particle.position)).collect();
			let mean = values.iter().sum::<f32>() / values.len() as f32;
			(values.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / values.len() as f32).sqrt()
		};
		let (across, up) = (spread(|p| p.x).max(spread(|p| p.z)), spread(|p| p.y));
		assert!(across > 2.0 * up, "stars spread {across} across the up axis and {up} along it");
	}

	/// Bulk reverse-order detaching and forward-order restoration in `Undo::reparent` / `Undo::restore`
	/// must preserve exact original parents and sibling order across mixed detaches and reparents.
	#[test]
	#[allow(clippy::manual_is_multiple_of)]
	fn undo_reparent_restores_exact_child_order() {
		use crate::scene::build::ModelBuilder;
		use rbx_dom_weak::InstanceBuilder;

		let model = ModelBuilder::new("UndoOrder");
		let mut doc = model.into_document();
		let root = doc.dom.root_ref();
		let parent_a = doc.dom.insert(root, InstanceBuilder::new("Folder").with_name("A"));
		let parent_b = doc.dom.insert(root, InstanceBuilder::new("Folder").with_name("B"));
		let children_a: Vec<Ref> = (0..16).map(|i| doc.dom.insert(parent_a, InstanceBuilder::new("Part").with_name(format!("A{i}")))).collect();
		let children_b: Vec<Ref> = (0..6).map(|i| doc.dom.insert(parent_b, InstanceBuilder::new("Part").with_name(format!("B{i}")))).collect();
		let initial_root_children = doc.dom.root().children().to_vec();

		let mut undo = Undo::default();
		// Detach every even child of A in reverse order, move odd children to B, and detach some of B.
		for &child in children_a.iter().rev() {
			let name = doc.dom.get_by_ref(child).unwrap().name.clone();
			let index: usize = name[1..].parse().unwrap();
			if index % 2 == 0 {
				undo.reparent(&mut doc, child, Ref::none());
			}
		}
		for (i, &child) in children_a.iter().enumerate() {
			if i % 2 == 1 {
				undo.reparent(&mut doc, child, parent_b);
			}
		}
		for child in [children_b[4], children_b[1], children_b[0]] {
			undo.reparent(&mut doc, child, Ref::none());
		}
		// Move an already-moved child a second time to verify first-seen parent order is preserved.
		undo.reparent(&mut doc, children_a[3], parent_a);
		undo.reparent(&mut doc, children_a[3], Ref::none());

		undo.restore(&mut doc);

		assert_eq!(doc.dom.get_by_ref(parent_a).unwrap().children(), children_a.as_slice(), "parent A children order must match exactly");
		assert_eq!(doc.dom.get_by_ref(parent_b).unwrap().children(), children_b.as_slice(), "parent B children order must match exactly");
		assert_eq!(doc.dom.root().children(), initial_root_children.as_slice(), "root must have no leftover staging folder");
	}
