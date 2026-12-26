	use super::*;

	#[test]
	fn mobile_opaque_resolve_leaves_other_display_transforms_on_the_full_pipeline() {
		use super::super::ResolveUniform;
		let plain = ResolveUniform { params: [0.5, 1.0, 1.0, 0.0], correction: [0.0; 4], tint: [1.0; 4], bloom: [1.0; 4], rays: [0.0, 0.0, 0.0, 0.9] };
		assert_eq!(plain.pipeline(true), Key::ResolveOpaque);
		assert_eq!(plain.pipeline(false), Key::Resolve);
		for (curve, supersample, alpha) in [(0.0, 1.0, 0.0), (2.0, 1.0, 0.0), (1.0, 2.0, 0.0), (1.0, 1.0, 1.0), (1.0, 1.0, 2.0)] {
			assert_eq!(ResolveUniform { params: [0.5, curve, supersample, alpha], ..plain }.pipeline(true), Key::Resolve);
		}
		assert_eq!(ResolveUniform { correction: [0.0, 0.0, 0.0, 1.0], ..plain }.pipeline(true), Key::Resolve);
		for i in 0..3 {
			let mut effects = plain;
			effects.rays[i] = 1.0;
			assert_eq!(effects.pipeline(true), Key::Resolve);
		}
	}

	/// Every key has a place of its own among the pipelines kept, and a sample count the pipelines are
	/// not made for draws with the first's.
	#[test]
	fn every_key_has_its_own_place() {
		let keys = Key::all();
		assert_eq!(keys.len(), Key::COUNT);
		let mut places: Vec<usize> = keys.iter().map(|key| key.index()).collect();
		places.sort_unstable();
		assert_eq!(places, (0..Key::COUNT).collect::<Vec<_>>());
		assert!(keys.iter().all(|key| key.listed() == *key));
		assert_eq!(Key::Opaque(8, true).listed(), Key::Opaque(SAMPLE_COUNTS[0], true));
		assert_eq!(Key::Sky(3).listed().index(), Key::Sky(SAMPLE_COUNTS[0]).index());
	}

	/// A point or spot light's moments (shadow_blur.wgsl, point_shadow_moments.wgsl) and the lookup that
	/// reads them (lights.wgsl) warp the depth by one exponent.
	#[test]
	fn point_shadow_moments_and_lookup_share_their_warp() {
		let warp = |source: &str| source.lines().find_map(|line| line.strip_prefix("const POINT_SHADOW_WARP: f32 = ")).map(|value| value.trim_end_matches(';').to_string());
		let (moments, compute, lookup) = (warp(SHADOW_BLUR), warp(POINT_SHADOW_MOMENTS), warp(LIGHTS));
		assert!(moments.is_some() && moments == lookup && compute == lookup, "shadow_blur.wgsl warps by {moments:?}, point_shadow_moments.wgsl by {compute:?}, lights.wgsl by {lookup:?}");
	}

	/// The compute pass and the two fragment passes blur and store a light's moments by the same functions.
	#[test]
	fn point_shadow_passes_share_their_blur() {
		for name in ["point_shadow_reach", "point_shadow_weight", "stored_moments", "column_pair"] {
			let body = |source: &str| {
				let source = source.replace('\r', "");
				let from = source.find(&format!("fn {name}(")).expect(name);
				source[from..from + source[from..].find("\n}\n").expect(name)].to_string()
			};
			let without_comments = |text: String| text.lines().filter(|line| !line.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
			assert_eq!(without_comments(body(SHADOW_BLUR)), without_comments(body(POINT_SHADOW_MOMENTS)), "{name}");
		}
	}

	/// The terrain's water has entries of its own (`fs_water`, `fs_water_opaque`), and no other entry reaches any of its functions, so no
	/// other surface's shader grows by it: the calls followed from every entry of both modules, as naga reads them.
	#[test]
	fn shared_entries_leave_the_water_out() {
		use std::collections::BTreeSet;
		use wgpu::naga::{Block, Function, Handle, Module, Statement};

		fn calls(block: &Block, found: &mut Vec<Handle<Function>>) {
			for statement in block {
				match statement {
					Statement::Call { function, .. } => found.push(*function),
					Statement::Block(block) => calls(block, found),
					Statement::If { accept, reject, .. } => [accept, reject].into_iter().for_each(|block| calls(block, found)),
					Statement::Switch { cases, .. } => cases.iter().for_each(|case| calls(&case.body, found)),
					Statement::Loop { body, continuing, .. } => [body, continuing].into_iter().for_each(|block| calls(block, found)),
					_ => {}
				}
			}
		}
		let reached = |module: &Module, entry: &Function| {
			let (mut names, mut seen, mut left) = (BTreeSet::new(), BTreeSet::new(), Vec::new());
			calls(&entry.body, &mut left);
			while let Some(function) = left.pop() {
				if seen.insert(function) {
					names.extend(module.functions[function].name.clone());
					calls(&module.functions[function].body, &mut left);
				}
			}
			names
		};
		let of_water = |name: &String| name.starts_with("water_") || name == "shade_water";
		for (name, binding) in [("mesh", include_str!("../../../shaders/mesh_bound.wgsl")), ("mesh bindless", include_str!("../../../shaders/mesh_bindless.wgsl"))] {
			let source = [COMMON, SHADOW, LIGHTS, binding, include_str!("../../../shaders/mesh.wgsl"), VOXEL_READ].join("\n");
			let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
			assert!(module.entry_points.len() > 20, "{name}: {} entries", module.entry_points.len());
			for entry in &module.entry_points {
				let water: Vec<String> = reached(&module, &entry.function).into_iter().filter(of_water).collect();
				if ["fs_water", "fs_water_opaque"].contains(&entry.name.as_str()) {
					assert!(["shade_water", "water_ripple"].iter().all(|function| water.iter().any(|name| name == function)), "{name}, {}: {water:?}", entry.name);
				} else {
					assert!(water.is_empty(), "{name}: {} reaches {water:?}", entry.name);
				}
			}
			for own in ["fs_water", "fs_water_opaque"] {
				assert!(module.entry_points.iter().any(|entry| entry.name == own), "{name} has no {own}");
			}
		}
	}
