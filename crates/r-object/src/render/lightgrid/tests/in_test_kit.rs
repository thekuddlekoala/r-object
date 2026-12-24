//! What the crate `test-kit` has of `render::lightgrid::tests`, which itself is in `tests-parts`

use super::*;
use glam::Affine3A;

	#[doc(hidden)]
	pub fn block(min: Vec3, max: Vec3) -> Part {
		Part {
			path: "Part".into(),
			class: "Part".into(),
			cframe: Affine3A::from_translation((min + max) * 0.5),
			size: max - min,
			geometry: Geometry::Block,
			color: Vec3::ONE,
			material: 256,
			own_material: None,
			material_variant: String::new(),
			transparency: 0.0,
			reflectance: 0.0,
			cast_shadow: true,
			shadow_only: false,
			double_sided: false,
			texture: None,
			vertex_color: Vec3::ONE,
			surface_appearance: None,
			decals: Vec::new(),
			surfaces: [0; 6],
			skeleton: None,
			body_part: None,
			in_character: false,
			ripples: None,
			composite: None,
			seed: 0,
			collision: None,
			adorned: None,
			referent: None,
		}
	}
