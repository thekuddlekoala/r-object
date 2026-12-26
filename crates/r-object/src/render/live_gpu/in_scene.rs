//! What the crate `scene` has of `render::live_gpu`, which itself is in `render`

use super::*;
use glam::Affine3A;
use glam::Vec3A;
use std::sync::Arc;

#[inline]
fn cframe_bits_eq(a: Affine3A, b: Affine3A) -> bool {
	let cols_eq = |u: Vec3A, v: Vec3A| u.x.to_bits() == v.x.to_bits() && u.y.to_bits() == v.y.to_bits() && u.z.to_bits() == v.z.to_bits();
	cols_eq(a.matrix3.x_axis, b.matrix3.x_axis)
		&& cols_eq(a.matrix3.y_axis, b.matrix3.y_axis)
		&& cols_eq(a.matrix3.z_axis, b.matrix3.z_axis)
		&& cols_eq(a.translation, b.translation)
}

#[inline]
fn decals_same_except_tiling(a: &[crate::scene::Decal], b: &[crate::scene::Decal]) -> bool {
	if a.len() != b.len() {
		return false;
	}
	a.iter().zip(b).all(|(x, y)| {
		x.face == y.face
			&& x.texture == y.texture
			&& x.color == y.color
			&& x.transparency.to_bits() == y.transparency.to_bits()
			&& x.z_index == y.z_index
			&& x.tiling.is_some() == y.tiling.is_some()
			&& x.uv_offset[0].to_bits() == y.uv_offset[0].to_bits()
			&& x.uv_offset[1].to_bits() == y.uv_offset[1].to_bits()
			&& x.uv_scale[0].to_bits() == y.uv_scale[0].to_bits()
			&& x.uv_scale[1].to_bits() == y.uv_scale[1].to_bits()
			&& x.surface == y.surface
	})
}

#[inline]
#[doc(hidden)]
pub fn part_lightgrid_same(a: &Part, b: &Part) -> bool {
	a.cast_shadow == b.cast_shadow
		&& a.transparency.to_bits() == b.transparency.to_bits()
		&& a.size == b.size
		&& cframe_bits_eq(a.cframe, b.cframe)
		&& a.geometry == b.geometry
		// (a MeshPart or union fills the grid by its collision shape)
		&& (!matches!(a.geometry, crate::scene::Geometry::MeshPart { .. } | crate::scene::Geometry::Union { .. }) || a.collision == b.collision)
}

#[inline]
#[doc(hidden)]
pub fn part_local_filler_same(a: &Part, b: &Part) -> bool {
	part_lightgrid_same(a, b) && a.collision == b.collision
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum PartDiff {
	Same,
	Fast { cframe: bool, tiling: bool, transparency: bool },
	SkinnedPose { cframe: bool },
	Full,
}

/// Whether two parts' ripples are between the same two maps of their loop, so that only the way between them differs
fn ripple_maps_same(a: Option<f32>, b: Option<f32>) -> bool {
	match (a, b) {
		(Some(a), Some(b)) => a.floor() == b.floor(),
		_ => a == b,
	}
}

/// (water whose ripples moved shares its mesh, which is then not compared vertex by vertex)
fn geometry_same(a: &crate::scene::Geometry, b: &crate::scene::Geometry) -> bool {
	use crate::scene::Geometry::Collision;
	match (a, b) {
		(Collision { mesh, key, initial_size }, Collision { mesh: b_mesh, key: b_key, initial_size: b_size }) if Arc::ptr_eq(mesh, b_mesh) => key == b_key && initial_size == b_size,
		_ => a == b,
	}
}

/// Single-pass exhaustive comparison of every `Part` field (except `collision` and `referent`, which
/// do not enter `prepare_part`), classifying the diff into exact equality, fast in-place patch,
/// skinned-pose-only patch, or full re-prepare without scanning fields multiple times.
#[doc(hidden)]
pub fn classify_part_diff(a: &Part, b: &Part) -> PartDiff {
	let Part {
		path,
		class,
		cframe,
		size,
		geometry,
		color,
		material,
		own_material,
		material_variant,
		transparency,
		reflectance,
		cast_shadow,
		shadow_only,
		double_sided,
		texture,
		vertex_color,
		surface_appearance,
		decals,
		surfaces,
		skeleton,
		body_part,
		composite,
		in_character,
		ripples,
		seed,
		collision: _,
		adorned,
		referent: _,
	} = a;
	let Part {
		path: b_path,
		class: b_class,
		cframe: b_cframe,
		size: b_size,
		geometry: b_geometry,
		color: b_color,
		material: b_material,
		own_material: b_own_material,
		material_variant: b_material_variant,
		transparency: b_transparency,
		reflectance: b_reflectance,
		cast_shadow: b_cast_shadow,
		shadow_only: b_shadow_only,
		double_sided: b_double_sided,
		texture: b_texture,
		vertex_color: b_vertex_color,
		surface_appearance: b_surface_appearance,
		decals: b_decals,
		surfaces: b_surfaces,
		skeleton: b_skeleton,
		body_part: b_body_part,
		composite: b_composite,
		in_character: b_in_character,
		ripples: b_ripples,
		seed: b_seed,
		collision: _,
		adorned: b_adorned,
		referent: _,
	} = b;
	let core_same = *size == *b_size
		&& *material == *b_material
		&& *own_material == *b_own_material
		&& *color == *b_color
		&& reflectance.to_bits() == b_reflectance.to_bits()
		&& *cast_shadow == *b_cast_shadow
		&& *shadow_only == *b_shadow_only
		&& *double_sided == *b_double_sided
		&& *in_character == *b_in_character
		&& ripple_maps_same(*ripples, *b_ripples)
		&& *adorned == *b_adorned
		&& *seed == *b_seed
		&& *surfaces == *b_surfaces
		&& *body_part == *b_body_part
		&& *class == *b_class
		&& *material_variant == *b_material_variant
		&& *vertex_color == *b_vertex_color
		&& *texture == *b_texture
		&& geometry_same(geometry, b_geometry)
		&& *surface_appearance == *b_surface_appearance
		&& *composite == *b_composite
		&& *path == *b_path;
	if !core_same {
		return PartDiff::Full;
	}
	let cframe_changed = !cframe_bits_eq(*cframe, *b_cframe);
	let transparency_changed = transparency.to_bits() != b_transparency.to_bits();
	// (the ripples' way between two maps lies where a Texture's tiling does, in the instance)
	let decals_exact = *decals == *b_decals && *ripples == *b_ripples;
	if skeleton.is_some() || b_skeleton.is_some() {
		if transparency_changed || !decals_exact || skeleton.is_none() || b_skeleton.is_none() {
			return PartDiff::Full;
		}
		let skel_same = match (skeleton, b_skeleton) {
			(Some(sa), Some(sb)) => Arc::ptr_eq(sa, sb) || sa == sb,
			_ => false,
		};
		if !cframe_changed && skel_same {
			return PartDiff::Same;
		}
		return PartDiff::SkinnedPose { cframe: cframe_changed };
	}
	if !cframe_changed && !transparency_changed && decals_exact {
		return PartDiff::Same;
	}
	if decals_exact {
		return PartDiff::Fast { cframe: cframe_changed, tiling: false, transparency: transparency_changed };
	}
	if !transparency_changed && decals_same_except_tiling(decals, b_decals) {
		return PartDiff::Fast { cframe: cframe_changed, tiling: true, transparency: false };
	}
	PartDiff::Full
}
