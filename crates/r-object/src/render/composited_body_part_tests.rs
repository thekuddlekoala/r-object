	use super::*;
	use crate::render::fixture_state::offline_renderer;

	/// Under flat Ambient a Part-built R15 torso draws as bright as a Plastic block beside it, as a Roblox client draws it
	/// (no composited texture), while an R6 torso stays COMPOSITED_ALBEDO darker (drawn_composited).
	#[test]
	fn only_composited_body_parts_draw_darker() {
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Enum;

		let (_state, renderer) = offline_renderer("composited");
		let size = 32u32;
		let request = ViewRequest { width: size, height: size, camera: CameraSpec::LookAt { eye: [0.0, 0.0, -12.0], target: [0.0, 0.0, 0.0], fov: 12.0 }, background: Background::Color([0.0; 3]), bloom: false, ..Default::default() };
		// the middle of a white 2 x 2 x 1 face: a Plastic block, or the named limb of a rig of `rig_type`
		let middle = |limb: Option<(&str, u32)>| -> f32 {
			let mut model = crate::scene::build::ModelBuilder::new("Rig");
			let root = model.model;
			let spec = crate::scene::build::PartSpec { name: limb.map_or("Block", |(name, _)| name).into(), size: Vec3::new(2.0, 2.0, 1.0), color: [255, 255, 255], material: 256, cast_shadow: false, ..Default::default() };
			model.part(&spec);
			if let Some((_, rig_type)) = limb {
				model.child(root, InstanceBuilder::new("Humanoid").with_property("RigType", Enum::from_u32(rig_type)));
			}
			let mut scene = crate::scene::extract::extract(&model.into_document());
			scene.environment = crate::scene::Environment { brightness: 0.0, ambient: Vec3::splat(0.7), outdoor_ambient: Vec3::ZERO, environment_diffuse_scale: 0.0, environment_specular_scale: 0.0, global_shadows: false, ..Default::default() };
			let (images, _) = renderer.render(&scene, std::slice::from_ref(&request)).unwrap();
			images[0].rgba[(((size / 2) * size + size / 2) * 4) as usize] as f32
		};
		let block = middle(None);
		let r15 = middle(Some(("UpperTorso", 1)));
		assert!((r15 - block).abs() <= 0.5, "an R15 Part torso {r15} against the block's {block}");
	}

	fn classic_head(rig: Option<u32>, colour: Vec3, face: Option<String>) -> Scene {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Enum;

		let mut model = ModelBuilder::new("Rig");
		let head = model.part(&PartSpec { name: "Head".into(), size: Vec3::ONE, color: [255; 3], material: materials::PLASTIC, ..Default::default() });
		model.child(head, InstanceBuilder::new("SpecialMesh").with_property("MeshType", Enum::from_u32(crate::scene::extract::mesh_type::HEAD)));
		if let Some(rig) = rig {
			model.child(model.model, InstanceBuilder::new("Humanoid").with_property("RigType", Enum::from_u32(rig)));
		}
		let mut scene = crate::scene::extract::extract(&model.into_document());
		let part = Arc::make_mut(&mut scene.parts[0]);
		part.color = colour;
		if let Some(texture) = face {
			part.decals.push(crate::scene::Decal {
				face: 5,
				texture,
				color: Vec3::new(0.0, 0.5, 1.0),
				transparency: 0.25,
				z_index: 1,
				tiling: None,
				uv_offset: [0.0; 2],
				uv_scale: [1.0; 2],
				surface: Default::default(),
			});
		}
		scene
	}

	/// Studio Edit 0.751, avatars R6-face-half and R15-face-half: the eye at half opacity
	/// reads as half the skin colour lit once. The surface reflection stays at full strength.
	#[test]
	fn classic_face_blends_with_skin_before_lighting() {
		use crate::render::fixture_state::file_uri;

		let (state, renderer) = offline_renderer("face-overlay");
		let image = state.path().join("face.png");
		// The image's 2/3 alpha times 3/4 opacity covers half the white skin.
		crate::output::write_png(&image, 8, 8, &[255, 255, 255, 170].repeat(64), false).unwrap();
		let request = ViewRequest { width: 32, height: 32, camera: CameraSpec::LookAt { eye: [0.0, 0.0, -4.0], target: [0.0; 3], fov: 24.0 }, background: Background::Color([0.0; 3]), bloom: false, ..Default::default() };
		let render = |rig: Option<u32>, face: bool| {
			let colour = if face { Vec3::ONE } else { Vec3::new(0.5, 0.75, 1.0) };
			let mut scene = classic_head(rig, colour, face.then(|| file_uri(&image)));
			scene.environment = crate::scene::Environment { brightness: 0.0, ambient: Vec3::splat(0.7), environment_diffuse_scale: 0.0, environment_specular_scale: 1.0, global_shadows: false, ..Default::default() };
			let (images, stats) = renderer.render(&scene, std::slice::from_ref(&request)).unwrap();
			let center = (16usize * 32 + 16) * 4;
			([0, 1, 2].map(|i| images[0].rgba[center + i]), stats.draws)
		};
		for rig in [Some(0), Some(1)] {
			let (solid, _) = render(rig, false);
			let (face, draws) = render(rig, true);
			assert!(solid[0] < solid[1] && solid[1] < solid[2], "expected a lit head, got {solid:?}");
			assert!((0..3).all(|i| face[i].abs_diff(solid[i]) <= 2), "{rig:?}: face {face:?}, solid {solid:?}");
			assert_eq!(draws, 1);
		}
		assert_eq!(render(None, true).1, 2, "outside a character the decal draws separately");
	}

	#[test]
	fn a_composited_neon_head_keeps_the_lit_face() {
		use crate::render::fixture_state::file_uri;

		let (state, renderer) = offline_renderer("face-neon");
		let image = state.path().join("split.png");
		let row: Vec<u8> = (0..32).flat_map(|x| [0, 0, 0, if x < 16 { 255 } else { 0 }]).collect();
		crate::output::write_png(&image, 32, 32, &row.repeat(32), false).unwrap();
		let request = ViewRequest { width: 64, height: 64, camera: CameraSpec::LookAt { eye: [0.0, 0.0, -3.0], target: [0.0; 3], fov: 24.0 }, background: Background::Color([0.0; 3]), bloom: false, ..Default::default() };
		let render = |rig, material, face: bool| {
			let mut scene = classic_head(rig, Vec3::splat(0.7), face.then(|| file_uri(&image)));
			let part = Arc::make_mut(&mut scene.parts[0]);
			part.material = material;
			if face {
				part.decals[0].transparency = 0.0;
			}
			scene.environment = crate::scene::Environment { brightness: 0.0, ambient: Vec3::splat(0.7), environment_diffuse_scale: 0.0, environment_specular_scale: 0.0, global_shadows: false, ..Default::default() };
			let (images, stats) = renderer.render(&scene, std::slice::from_ref(&request)).unwrap();
			([25, 39].map(|x: usize| images[0].rgba[(32 * 64 + x) * 4]), stats.draws)
		};
		for rig in [Some(0), Some(1)] {
			let (lit, _) = render(rig, materials::PLASTIC, true);
			assert!(lit[0].abs_diff(lit[1]) > 20, "expected ink and skin: {lit:?}");
			let (neon, draws) = render(rig, materials::NEON, true);
			assert_eq!(neon, lit, "{rig:?}");
			assert_eq!(draws, 1);
			let (bare, _) = render(rig, materials::NEON, false);
			assert!(bare.iter().all(|v| *v > *lit.iter().max().unwrap()));
		}
		assert_eq!(render(None, materials::NEON, true).1, 2);
	}

	// An R6 face is drawn into its head's 116 x 112 texels first (R6_FACE), which moves an image 160 wide by about one of its texels
	// and softens its edges to those texels; an R15 one is read as it is. Use the same mesh and projection for both rigs so the test
	// also works with the fallback head.
	#[test]
	fn only_the_r6_composited_face_offsets_the_image() {
		use crate::render::fixture_state::file_uri;

		let (state, renderer) = offline_renderer("face-offset");
		let request = ViewRequest { width: 256, height: 128, camera: CameraSpec::LookAt { eye: [0.0, 0.0, -3.0], target: [0.0; 3], fov: 18.0 }, background: Background::Color([0.0; 3]), bloom: false, ..Default::default() };
		let scan = |rig, edge| {
			let path = state.path().join(format!("edge-{rig}-{edge}.png"));
			let row: Vec<u8> = (0..160).flat_map(|x| [0, 0, 0, if x < edge { 255 } else { 0 }]).collect();
			crate::output::write_png(&path, 160, 160, &row.repeat(160), false).unwrap();
			let mut scene = classic_head(Some(rig), Vec3::ONE, Some(file_uri(&path)));
			scene.environment = crate::scene::Environment { brightness: 0.0, ambient: Vec3::splat(0.7), environment_diffuse_scale: 0.0, environment_specular_scale: 0.0, global_shadows: false, ..Default::default() };
			let (images, stats) = renderer.render(&scene, std::slice::from_ref(&request)).unwrap();
			assert_eq!(stats.draws, 1);
			(112..144).map(|x| images[0].rgba[(64 * 256 + x) * 4]).collect::<Vec<_>>()
		};
		let r6 = scan(0, 80);
		let r15 = scan(1, 80);
		let shifted = scan(1, 79);
		assert!(r6.iter().zip(&r15).any(|(a, b)| a.abs_diff(*b) > 20), "the edge did not move");
		// How many pixels of the row the bright side takes, by their light (about the square of the level): where the edge lies.
		let bright = |row: &[u8]| {
			let light = |level: u8| f32::from(level).powi(2);
			let (dark, full) = (light(row[0]), light(row[31]));
			row.iter().map(|level| (light(*level) - dark) / (full - dark)).sum::<f32>()
		};
		let (moved, texel) = (bright(&r6) - bright(&r15), bright(&shifted) - bright(&r15));
		assert!((moved - texel).abs() < 0.25, "R6 moves the edge by {moved} pixels, one texel is {texel}: R6 {r6:?}, shifted R15 {shifted:?}");
		let soft = |row: &[u8]| row.iter().filter(|level| level.abs_diff(row[0]) > 3 && level.abs_diff(row[31]) > 3).count();
		assert!((2..=4).contains(&soft(&r6)) && soft(&shifted) <= 1, "R6 {r6:?}, shifted R15 {shifted:?}");
	}

	#[test]
	fn clear_classic_face_preserves_the_skin_sun_highlight() {
		use crate::render::fixture_state::file_uri;

		let (state, renderer) = offline_renderer("face-sun");
		let image = state.path().join("clear-face.png");
		crate::output::write_png(&image, 8, 8, &[255, 255, 255, 0].repeat(64), false).unwrap();
		let request = ViewRequest { width: 48, height: 48, camera: CameraSpec::LookAt { eye: [0.0, 0.0, -4.0], target: [0.0; 3], fov: 24.0 }, background: Background::Color([0.0; 3]), bloom: false, ..Default::default() };
		// Black Plastic isolates the sun's reflection. The oblique light puts its peak off centre.
		let render = |rig, face| {
			let mut scene = classic_head(Some(rig), Vec3::ZERO, face);
			scene.environment = crate::scene::Environment {
				clock_time: 8.0,
				geographic_latitude: 0.0,
				brightness: 3.0,
				ambient: Vec3::ZERO,
				outdoor_ambient: Vec3::ZERO,
				environment_diffuse_scale: 0.0,
				environment_specular_scale: 0.0,
				global_shadows: false,
				..Default::default()
			};
			let (mut images, stats) = renderer.render(&scene, std::slice::from_ref(&request)).unwrap();
			assert_eq!(stats.draws, 1);
			assert!(!stats.missing.iter().any(|message| message.contains("clear-face.png")), "{:?}", stats.missing);
			images.remove(0).rgba
		};
		for rig in [0, 1] {
			let bare = render(rig, None);
			let clear = render(rig, Some(file_uri(&image)));
			assert!(bare.chunks_exact(4).any(|pixel| pixel[0] > 8), "rig {rig}: no sun highlight");
			let difference = bare.iter().zip(&clear).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
			assert!(difference <= 1, "rig {rig}: clear face changed the sun highlight by {difference} levels");
		}
	}

	// Hold the referent and view fixed. Check the glow around the mesh as well as its shading.
	#[test]
	fn a_live_neon_head_recovers_its_glow_when_the_face_stops_compositing() {
		use crate::render::fixture_state::file_uri;

		let (state, renderer) = offline_renderer("face-live-neon");
		let image = state.path().join("ink.png");
		crate::output::write_png(&image, 8, 8, &[0, 0, 0, 128].repeat(64), false).unwrap();
		let kept = ClipKept::live();
		let mut scene = classic_head(Some(0), Vec3::splat(0.85), Some(file_uri(&image)));
		scene.live = true;
		scene.environment = crate::scene::Environment { brightness: 0.0, ambient: Vec3::splat(0.5), outdoor_ambient: Vec3::ZERO, environment_diffuse_scale: 0.0, environment_specular_scale: 0.0, global_shadows: false, ..Default::default() };
		let mut draw = |rig: Option<u32>, material, transparency, texture, bloom, shading| {
			let head = Arc::make_mut(&mut scene.parts[0]);
			head.in_character = rig.is_some();
			head.body_part = rig;
			head.material = material;
			head.texture = texture;
			head.decals[0].color = Vec3::ONE;
			head.decals[0].transparency = transparency;
			let view = ViewRequest { width: 96, height: 96, camera: CameraSpec::LookAt { eye: [0.0, 0.0, -4.0], target: [0.0; 3], fov: 30.0 }, background: Background::Color([0.0; 3]), bloom, ..Default::default() };
			let (mut images, stats) = renderer.render_kept(&scene, &[view], &kept).unwrap();
			assert!(!stats.missing.iter().any(|message| message.contains("ink.png")), "{:?}", stats.missing);
			let cache = kept.live_cache.lock();
			let prepared = &cache.as_ref().unwrap().geometry.parts[0];
			let skin = &prepared.instances[prepared.main.unwrap().0 as usize];
			assert_eq!(skin.flags[0], shading, "{rig:?}, material {material}, transparency {transparency}");
			images.remove(0).rgba
		};
		use materials::{NEON, PLASTIC, SHADING_NEON, SHADING_STANDARD};
		for rig in [Some(0), Some(1)] {
			let lit = draw(rig, PLASTIC, 0.0, None, true, SHADING_STANDARD);
			let face = draw(rig, NEON, 0.0, None, true, SHADING_STANDARD);
			assert!(lit.iter().zip(&face).all(|(a, b)| a.abs_diff(*b) <= 1));
			let bare = draw(rig, NEON, 1.0, None, true, SHADING_NEON);
			let off = draw(rig, NEON, 1.0, None, false, SHADING_NEON);
			assert!(bare.chunks_exact(4).zip(off.chunks_exact(4)).any(|(on, off)| off[0] == 0 && on[0] > 2), "missing halo on {rig:?}");
			draw(rig, NEON, 0.0, None, true, SHADING_STANDARD);
			draw(rig, NEON, 0.0, Some(file_uri(&image)), true, SHADING_NEON);
			draw(rig, NEON, 0.0, None, true, SHADING_STANDARD);
			draw(None, NEON, 0.0, None, true, SHADING_NEON);
			let restored = draw(rig, NEON, 0.0, None, true, SHADING_STANDARD);
			assert!(lit.iter().zip(&restored).all(|(a, b)| a.abs_diff(*b) <= 1));
		}
	}

	#[test]
	fn a_wide_heads_pose_and_shape_have_separate_cache_inputs() {
		use super::live_gpu::{PartDiff, classify_part_diff};

		for rig in [Some(0), Some(1)] {
			let mut scene = classic_head(rig, Vec3::ONE, None);
			let part = Arc::make_mut(&mut scene.parts[0]);
			part.size = Vec3::new(1.0, 0.8, 1.0);
			let original = scene.parts[0].clone();
			let key = prepared::key(&scene, 0.0, false);
			let part = Arc::make_mut(&mut scene.parts[0]);
			part.cframe = Affine3A::from_translation(Vec3::Y) * Affine3A::from_rotation_x(0.7);
			assert!(matches!(classify_part_diff(&original, part), PartDiff::Fast { cframe: true, .. }));
			assert_eq!(head_mesh(&original, Vec3::ONE), head_mesh(part, Vec3::ONE));
			part.cframe = original.cframe;
			part.size.y = 0.7;
			assert!(matches!(classify_part_diff(&original, part), PartDiff::Full));
			assert_ne!(head_mesh(&original, Vec3::ONE).0, head_mesh(part, Vec3::ONE).0);
			assert_ne!(key.parts[0], prepared::key(&scene, 0.0, false).parts[0]);
			let part = Arc::make_mut(&mut scene.parts[0]);
			part.size = original.size;
			part.path = "Rig.Accessory.Handle".into();
			part.body_part = None;
			assert!(matches!(classify_part_diff(&original, part), PartDiff::Full));
			assert_eq!(head_mesh(part, Vec3::ONE).0.as_ref(), HEAD_MESH);
			assert_ne!(key.parts[0], prepared::key(&scene, 0.0, false).parts[0]);
		}
	}

	#[test]
	fn a_short_head_keeps_the_barrel_between_its_caps() {
		for rig in [Some(0), Some(1)] {
			let scene = classic_head(rig, Vec3::ONE, None);
			let part = &scene.parts[0];
			let (short, scale) = head_mesh(part, Vec3::new(1.0, 0.51, 1.0));
			assert_eq!(short.as_ref(), HEAD_MESH);
			assert_eq!(scale, Vec3::new(1.0, 0.51, 1.0) * HEAD_SCALE);
			let (wide, _) = head_mesh(part, Vec3::new(-1.5, 0.8, -1.0));
			assert!(matches!(MeshVariant::source(&wide), Ok((HEAD_MESH, MeshVariant::HeadInset(_)))));
			assert!(matches!(MeshVariant::source(&format!("{HEAD_MESH}#inset=0.31")), Ok((_, MeshVariant::Original))));
		}
	}

	#[test]
	fn wide_classic_heads_keep_their_rounded_ends() {
		let (_state, renderer) = offline_renderer("wide-head");
		let original = renderer.load_mesh(HEAD_MESH).unwrap();
		let height = |mesh: &GpuMesh| mesh.bounds.1.y - mesh.bounds.0.y;
		for rig in [Some(0), Some(1), None] {
			let mut scene = classic_head(rig, Vec3::ONE, None);
			let part = Arc::make_mut(&mut scene.parts[0]);
			let (plain, _, _) = renderer.part_mesh(part).unwrap();
			assert!(Arc::ptr_eq(&plain, &original));
			let Geometry::Special { scale, offset, .. } = &mut part.geometry else { panic!("expected head mesh") };
			*scale = Vec3::new(1.6, 1.0, 1.25);
			*offset = Vec3::Y;
			let (wide, local, _) = renderer.part_mesh(part).unwrap();
			assert_eq!(local.transform_point3(Vec3::ZERO), Vec3::Y);
			if rig.is_none() {
				assert!(Arc::ptr_eq(&wide, &original));
				assert!((local.matrix3.y_axis.length() - 0.8).abs() < 1e-5);
				continue;
			}
			// Width 1.25, height 1. The end caps each travel 0.125 studs towards
			// the centre. The drawing transform itself stays uniform.
			assert!(!Arc::ptr_eq(&wide, &original));
			assert!((local.matrix3.y_axis.length() - 1.0).abs() < 1e-5);
			assert!((height(&original) - height(&wide) - 0.25).abs() < 1e-5);
			assert_eq!(wide.bounds.0.x, original.bounds.0.x);
			assert_eq!(wide.bounds.1.z, original.bounds.1.z);
			part.size *= 2.0;
			let (larger, _, _) = renderer.part_mesh(part).unwrap();
			assert!(Arc::ptr_eq(&wide, &larger), "same proportions share the mesh");
			part.size.y = 0.0;
			let (flat, _, _) = renderer.part_mesh(part).unwrap();
			assert!(Arc::ptr_eq(&flat, &original));
		}
	}

	/// Which body parts count as composited: an R6 limb, an R15 MeshPart, a head wearing a mesh; not an R15 rig's Part
	/// limb, a plain block head, nor a part outside a rig.
	#[test]
	fn composited_body_parts_are_r6_limbs_r15_meshparts_and_meshed_heads() {
		let part = |name: &str, class: &str, rig: Option<u32>, geometry: Geometry| crate::scene::Part {
			path: format!("Rig.{name}"),
			class: class.into(),
			cframe: Affine3A::IDENTITY,
			size: Vec3::new(2.0, 2.0, 1.0),
			geometry,
			body_part: rig,
			in_character: rig.is_some(),
			ripples: None,
			..lightgrid::tests::block(Vec3::ZERO, Vec3::ONE)
		};
		let mesh = || Geometry::MeshPart { mesh: "rbxasset://avatar/meshes/torso.mesh".into(), initial_size: Vec3::new(2.0, 2.0, 1.0), fidelity: 0 };
		let head_mesh = || Geometry::Special { mesh_type: crate::scene::extract::mesh_type::HEAD, mesh: None, scale: Vec3::ONE, offset: Vec3::ZERO };
		assert!(drawn_composited(&part("Torso", "Part", Some(0), mesh())));
		assert!(drawn_composited(&part("Left Arm", "Part", Some(0), Geometry::Block)));
		assert!(drawn_composited(&part("UpperTorso", "MeshPart", Some(1), mesh())));
		assert!(drawn_composited(&part("Head", "Part", Some(0), head_mesh())));
		assert!(drawn_composited(&part("Head", "Part", Some(1), head_mesh())));
		assert!(!drawn_composited(&part("UpperTorso", "Part", Some(1), Geometry::Block)));
		assert!(!drawn_composited(&part("LeftUpperArm", "Part", Some(1), Geometry::Block)));
		assert!(!drawn_composited(&part("Head", "Part", Some(0), Geometry::Block)));
		assert!(!drawn_composited(&part("Head", "Part", Some(1), Geometry::Block)));
		assert!(!drawn_composited(&part("Torso", "Part", None, Geometry::Block)));
	}
