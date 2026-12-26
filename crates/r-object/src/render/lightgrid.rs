//! Roblox's light grid: OutdoorAmbient and the sky's light occluded by parts in 4-stud voxels
//! (notes/render.md "Light grid"; experiments lightgrid, lg-*).
//!
//! Each voxel holds how much sky light enters it from above: the mean over its eight horizontal
//! neighbours one layer up (not the one straight above) of the light entering them less what fills
//! them ([`pass`]), in whole steps of 1/255 ([`mean_of_eight`]), 1 above everything and outside the grid; it stores
//! 1 - (1 - L)^4. A part fills a voxel by the share of the voxel's horizontal cross-section it covers inside the voxel's layer
//! for blocks (times the share of the block's height inside the layer, a voxel's height of it counting in full:
//! [`Filler::deep`]), balls, cylinders and wedges by how near its middle lies to theirs ([`Filler::shape_share`]), times 1 - Transparency; an
//! upright sheet by the share of the voxel's side it covers (`Filler::sheet_share`), a leaning one by the larger of that and
//! the share of the cross-section it covers seen from above, by area ([`Slant`]); a SpecialMesh as
//! the shape it draws in its mesh's box. Parts side by side add up (their union, kept per stud of the
//! cross-section); beside a sheet the voxel fills by the larger of that union and the sheets' side share
//! ([`Cover`]). A MeshPart or union counts by the shape it collides with, each convex piece of it by how near the voxel lies
//! to the piece's middle ([`Hull`]), and not at all at CollisionFidelity Box. FileMesh SpecialMeshes and parts without CastShadow
//! do not count.
//! Surfaces read it trilinearly between voxel centres 6 studs along their normal (shaders/mesh.wgsl).
//! A second channel carries the sun's light through the voxels from their neighbours towards the sun
//! ([`propagate_sun`]; upright sheets fill it as a whole share where their top edge stands): what shades the sun where
//! a view's shadow maps do not reach (past their reach from the camera at every graphics quality level, and everywhere
//! below the levels that draw them: crate::quality), within the Roblox client's chunks round Camera.Focus
//! (shaders/shadow.wgsl `light_grid_sun`).

use std::sync::Arc;

use glam::{Mat3A, Vec3, Vec3A};
use rayon::prelude::*;

use super::light_box::LightBox;
use crate::scene::collision::{Solid, Triangles};
use crate::scene::extract::mesh_type;
use crate::scene::{Geometry, Part, Scene};

/// The voxel's side in studs.
pub const VOXEL: f32 = 4.0;
/// The grid's largest extent in voxels without a view's box ([`LightBox`]), horizontally and vertically (larger scenes
/// keep the voxels around their middle and the top; surfaces outside read the nearest edge).
const MAX_XZ: usize = 384;
const MAX_Y: usize = 96;
/// A voxel's cross-section in cells of a stud: where parts share a voxel, their coverage combines
/// per cell (lg-occupancy "slats": bars 1 stud wide every 2 studs fill half of each voxel, as one
/// part covering half would).
const CELLS: usize = 4;
/// What an upright sheet across a whole voxel's side fills of every voxel it stands in, for the sky's light
/// ([`Filler::sheet_share`]).
const SHEET: f32 = 0.70;

/// How far past its outermost parts the grid goes on sideways (studs), at least and at most: by as much as the parts reach
/// from the lowest to the highest in between ([`place`]). The sky's light past its sides counts as open, while a wall also
/// takes light from the air voxels before it, and the darkness it leaves there comes a voxel further out with each layer
/// down until the light's whole steps round it away ([`mean_of_eight`]), eight to ten voxels out.
/// With two voxels of them a wall 40 studs high at the edge of a place stood 0.02 to 0.05 more open at its foot than the
/// same wall further in, and a Roblox client (0.751) draws both alike (studio-automation, 2026-12-20: walls 36 x 40 x 1 by
/// z = 0, -4 and -64 under OutdoorAmbient alone, 0.098 closed at the foot in each). A wall 300 studs high
/// is 0.093 rms off the client's with 16 studs of them, 0.032 with 24, 0.007 with 32 and 0.003 with 40 and with 48
/// (sim-84ee404, ro-issues-1224/wall back-900).
const AROUND: [f32; 2] = [16.0, 40.0];
/// From how many voxels on one round or sloped part's layers are filled side by side ([`build_filler`]).
const LAYERS_APART: usize = 4096;

pub struct LightGrid {
	/// World position of the grid's minimum corner (a multiple of 4).
	pub origin: Vec3,
	/// Voxels along X, Y, Z.
	pub dims: [usize; 3],
	/// Visibility 0..255, X fastest, then Y, then Z (a 3D texture's layout).
	pub values: Vec<u8>,
	/// The sun's light through the grid ([`grid_sun`]), as `values`.
	pub sun: Option<Vec<u8>>,
}

/// How a part fills voxels.
#[derive(Clone, Copy)]
enum Fill {
	/// Horizontal coverage of the part's box inside the voxel's layer.
	Box,
	/// A ball, cylinder or wedge by how near a voxel lies to it ([`Filler::shape_share`]).
	Shape(Shape),
	/// A MeshPart's or union's collision shape: each convex piece by its box ([`Hull`]).
	Hulls,
}

#[derive(Clone, Copy)]
enum Shape {
	Ball,
	/// A SpecialMesh sphere: the ellipsoid in the part's box.
	Ellipsoid,
	Cylinder,
	Wedge,
	CornerWedge,
	/// A CylinderMesh or SpecialMesh head: the cylinder standing along Y, round at the smaller of X and Z.
	Upright,
}

pub(crate) fn is_filler(part: &Part) -> bool {
	fill(part).is_some()
}

/// Whether `part` contributes to [`LocalFillers`] (local lights' voxel field).
pub(crate) fn is_local_filler(part: &Part) -> bool {
	part.cast_shadow
		&& part.transparency < 1.0
		&& part.cframe.is_finite()
		&& part.size.is_finite()
		&& !matches!(&part.geometry, Geometry::Special { scale, offset, .. } if !scale.is_finite() || !offset.is_finite())
		&& !(matches!(part.geometry, Geometry::MeshPart { .. }) && part.collision.as_ref().is_some_and(|collision| collision.box_fidelity))
}

fn fill(part: &Part) -> Option<Fill> {
	if !part.cast_shadow || part.transparency >= 1.0 {
		return None;
	}
	// A part whose CFrame or size is not a number (a script's look-at along nothing leaves one) fills nothing: its box
	// would make the grid's bounds NaN.
	// (an adornment's pieces are light, not solid: scene::adornments)
	if !part.cframe.is_finite() || !part.size.is_finite() || crate::scene::adornments::is_piece(part) {
		return None;
	}
	// (a block turned 45 degrees by its horizontal coverage; a head MeshPart 24 x 4 x 24 from a file with neither a collision
	// shape nor a CollisionFidelity not at all, nor do a character's MeshParts darken a character, too small: ao-model)
	match &part.geometry {
		// lg-shapes: a 24 x 4 x 24 block drawn as the head FileMesh leaves the floor open
		Geometry::Special { mesh_type: mesh_type::FILE_MESH, .. } => None,
		// (a type that draws nothing fills nothing)
		geometry if mesh_type::draws_nothing(geometry) => None,
		// (a SpecialMesh fills the mesh's box, the part's size times Scale moved by Offset: those must be numbers too)
		Geometry::Special { scale, offset, .. } if !scale.is_finite() || !offset.is_finite() => None,
		// the light-grid fixture's "shapes" in the engine (0.747): a Wedge, Cylinder and Head SpecialMesh as the shape they
		// draw, a Brick by its mesh's box (Scale 0.5 leaves the floor under a 24-stud part nearly open), Torso and the other
		// types as their box; spheres, cylinders, heads and wedges as the Parts of those shapes (ro-issues-1223/shapes2 mesh-shapes)
		Geometry::Special { mesh_type: mesh_type::SPHERE, .. } => Some(Fill::Shape(Shape::Ellipsoid)),
		Geometry::Special { mesh_type: mesh_type::WEDGE, .. } => Some(Fill::Shape(Shape::Wedge)),
		Geometry::Special { mesh_type: mesh_type::CYLINDER, .. } => Some(Fill::Shape(Shape::Cylinder)),
		// a CylinderMesh stands along Y (board meshes/cylindermesh); as the Part Cylinder, not measured on its own
		Geometry::Special { mesh_type: mesh_type::CYLINDER_MESH | mesh_type::HEAD, .. } => Some(Fill::Shape(Shape::Upright)),
		Geometry::Block | Geometry::Truss { .. } | Geometry::Special { .. } => Some(Fill::Box),
		Geometry::Ball => Some(Fill::Shape(Shape::Ball)),
		Geometry::Cylinder => Some(Fill::Shape(Shape::Cylinder)),
		Geometry::Wedge => Some(Fill::Shape(Shape::Wedge)),
		Geometry::CornerWedge => Some(Fill::Shape(Shape::CornerWedge)),
		// (a NegateOperation cuts, it is not solid)
		Geometry::MeshPart { .. } | Geometry::Union { .. } if part.class != "NegateOperation" => part.collision.as_ref().filter(|collision| collision.is_solid()).map(|_| Fill::Hulls),
		Geometry::MeshPart { .. } | Geometry::Union { .. } | Geometry::Collision { .. } | Geometry::Cone => None,
	}
}

/// The least share of a voxel a hull counts for: under a 32nd alone, but many small ones in a voxel add up (sixteen of 1 stud take 6 of
/// 32: ro-issues-1223/dense3 crowd).
const HULL_LEAST: f32 = 1.0 / 256.0;
/// How far from a hull's middle it fills a voxel by that, in half extents of its box ([`Hull::share`]): 2 - 2 HULL_LEAST^(1/3).
const HULL_REACH: f32 = 1.6851;
/// The steps a voxel's fill by hulls and shapes is kept in: whole 32nds.
const HULL_STEPS: f32 = 32.0;
/// How far short of a whole 32nd a shape's share still counts as it ([`Filler::shape_share`]): 14.93 reads as 15, 13.86 as 13.
const SHAPE_SHORT: f32 = 0.1;
/// How much of each side of a hull's box fills nothing, in studs.
const HULL_SKIN: f32 = 0.05;
/// Half the least thickness a hull fills by: a plate thinner than its two skins, down to 0.001 studs, still closes a voxel whose middle it
/// lies in (studio-automation ro-issues-1223/unions3 thin-standing and thin-lying). How far beside the middle one so thin fills anything
/// is not measured.
const HULL_THIN: f32 = 1e-3;

/// A convex piece of a MeshPart's or union's collision shape as the grid sees it.
#[derive(Clone, Copy)]
struct Hull {
	/// The middle of its box, in the world.
	middle: Vec3A,
	/// Half the size of the world's box round its box (turned as its part is), less [`HULL_SKIN`], [`HULL_THIN`] at least.
	half: Vec3A,
	/// Its longest side over a voxel's, whichever way it is turned: how near full it can fill one.
	most: f32,
}

impl Hull {
	fn new(middle: Vec3A, rotation: Mat3A, half: Vec3A) -> Self {
		Self { middle, half: (rotation.abs() * half - HULL_SKIN).max(Vec3A::splat(HULL_THIN)), most: half.max_element() / (VOXEL * 0.5) }
	}

	/// The share it fills of the voxel whose middle is `at`: (1 - u / 2)^3, u the voxel's distance from the hull's middle in the half
	/// extents of its box, and (its longest side / 4)^3 at most. So a wall 2 studs thick through a voxel's middle fills all of it,
	/// half a stud aside 13 of 32.
	/// Recorded with our own automation tool (studio-automation ro-issues-1223/grid, dense and dense3): a ceiling of blocks open at ten
	/// voxels, each holding MeshParts of the install's own box and ball meshes at Hull fidelity, whose fills the floor below shows in
	/// 32nds. 228 of 255 openings read as this gives them, the others a 32nd off. Over an open floor, which it was not fitted to, a plate
	/// 40 studs wide reads within 6 of 255 levels of it, and balls 24 and 30 across within 9 and 17.
	fn share(&self, at: Vec3A) -> f32 {
		let share = (1.0 - 0.5 * ((at - self.middle) / self.half).length()).min(self.most).clamp(0.0, 1.0).powi(3);
		if share >= HULL_LEAST { share } else { 0.0 }
	}

	/// The box within which it fills voxels.
	fn reach(&self) -> (Vec3A, Vec3A) {
		(self.middle - self.half * HULL_REACH, self.middle + self.half * HULL_REACH)
	}
}

/// What hulls that fill `share` of a voxel together take of its light: whole 32nds.
fn hull_steps(share: f32) -> f32 {
	((share.min(1.0) * HULL_STEPS + 1e-3).floor() / HULL_STEPS).min(1.0)
}

/// Each convex piece `part` collides with that fills any voxel. A union whose data gives no pieces fills nothing: unions are mostly made
/// to be cut into, and one piece the size of its box would close what was cut open.
fn hulls(part: &Part) -> Vec<Hull> {
	let (Geometry::MeshPart { initial_size, .. } | Geometry::Union { initial_size, .. }) = &part.geometry else {
		return Vec::new();
	};
	let rotation = part.cframe.matrix3;
	let hulls: Vec<Hull> = match part.collision.as_ref().map(|collision| collision.solid()) {
		None | Some(Solid::Open) => Vec::new(),
		Some(Solid::Pieces(pieces)) if initial_size.min_element() > 0.0 => {
			let scale = part.size / *initial_size;
			let boxed = |&(low, high): &(Vec3, Vec3)| {
				let (middle, half) = (Vec3A::from((low + high) * 0.5 * scale), Vec3A::from((high - low) * 0.5 * scale));
				Hull::new(part.cframe.translation + rotation * middle, rotation, half)
			};
			pieces.boxes.iter().map(boxed).collect()
		}
		Some(Solid::Whole) if matches!(part.geometry, Geometry::Union { .. }) => Vec::new(),
		Some(Solid::Whole | Solid::Pieces(_)) => vec![Hull::new(part.cframe.translation, rotation, Vec3A::from(part.size * 0.5))],
	};
	hulls.into_iter().filter(|hull| hull.share(hull.middle) > 0.0).collect()
}

/// The middle and half extents of the world's box within which `part` fills voxels.
fn filled_bounds(part: &Part, fill: Fill, hulls: &[Hull]) -> (Vec3A, Vec3A) {
	if !matches!(fill, Fill::Hulls) {
		let (size, center) = filled_box(part);
		return (center, part.cframe.matrix3.abs() * Vec3A::from(size * 0.5));
	}
	let around = hulls.iter().map(Hull::reach).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
	around.map_or((part.cframe.translation, Vec3A::ZERO), |(low, high)| ((low + high) * 0.5, (high - low) * 0.5))
}

/// A part as the grid sees it.
#[derive(Clone)]
struct Filler {
	fill: Fill,
	opacity: f32,
	size: Vec3,
	center: Vec3A,
	half: Vec3A,
	/// World to the part's frame.
	inverse: Mat3A,
	/// Half the world box's extent.
	extent: Vec3A,
	/// A box whose axes lie along the world's: its world box is exact.
	aligned: bool,
	/// A box standing as an upright sheet: thinner than a voxel across one horizontal axis and taller than it is
	/// thick (its height's world span, its middle line's ends in X and Z); or leaning off upright ([`Filler::leaning`]).
	sheet: Option<Sheet>,
	/// A sheet leaning off upright seen from above.
	slant: Option<Slant>,
	/// The pieces of a MeshPart's or union's collision shape ([`hulls`]); none for the others.
	hulls: Vec<Hull>,
}

/// An upright or leaning sheet as the grid sees it ([`Filler::sheet_share`]).
#[derive(Clone, Copy)]
struct Sheet {
	bottom: f32,
	top: f32,
	from: [f32; 2],
	to: [f32; 2],
	/// Precomputed horizontal length `hypot(to.x - from.x, to.z - from.z)`.
	len: f32,
	/// A leaning sheet's middle line moves this far along X and Z per stud of height from `middle` (0 upright).
	lean: [f32; 2],
	middle: f32,
}

/// Per-layer precomputed state for [`Sheet`] so every `(x, z)` voxel in one `y` layer reuses the vertical
/// bounds and shifted slice starts.
#[derive(Clone, Copy)]
struct SheetLayer {
	from: [f32; 2],
	delta: [f32; 2],
	len: f32,
	height: f32,
	fill: f32,
	leaning: bool,
	slice: f32,
	starts: [[f32; 2]; LEAN_SLICES],
	/// Conservative horizontal AABB `[min_x, max_x, min_z, max_z]` of the middle line across this layer.
	bounds: [f32; 4],
	/// Upper bound on its share in this layer (with a tiny safety margin).
	most: f32,
}

impl Sheet {
	fn new(bottom: f32, top: f32, from: [f32; 2], to: [f32; 2], lean: [f32; 2], middle: f32) -> Self {
		let len = (to[0] - from[0]).hypot(to[1] - from[1]);
		Self { bottom, top, from, to, len, lean, middle }
	}

	/// Precomputes the sheet's state in the layer `[corner_y, corner_y + VOXEL]`, `top` of whose side it fills; `None` when the
	/// sheet does not overlap the layer.
	fn layer(self, corner_y: f32, top: f32) -> Option<SheetLayer> {
		let (low, high) = (self.bottom.max(corner_y), self.top.min(corner_y + VOXEL));
		let height = (high - low).clamp(0.0, VOXEL) / VOXEL;
		if height <= 0.0 {
			return None;
		}
		let delta = [self.to[0] - self.from[0], self.to[1] - self.from[1]];
		let leaning = self.lean != [0.0; 2];
		let slice = (high - low) / LEAN_SLICES as f32;
		let mut starts = [[0.0f32; 2]; LEAN_SLICES];
		let bounds = if leaning {
			let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
			let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
			for (k, slot) in starts.iter_mut().enumerate() {
				let shift = low + (k as f32 + 0.5) * slice - self.middle;
				let sx = self.from[0] + shift * self.lean[0];
				let sz = self.from[1] + shift * self.lean[1];
				*slot = [sx, sz];
				let ex = sx + delta[0];
				let ez = sz + delta[1];
				min_x = min_x.min(sx).min(ex);
				max_x = max_x.max(sx).max(ex);
				min_z = min_z.min(sz).min(ez);
				max_z = max_z.max(sz).max(ez);
			}
			let pad = (min_x.abs().max(max_x.abs()).max(min_z.abs()).max(max_z.abs()) * 1e-5).max(1e-3);
			[min_x - pad, max_x + pad, min_z - pad, max_z + pad]
		} else {
			let ex = self.from[0] + delta[0];
			let ez = self.from[1] + delta[1];
			let (min_x, max_x) = (self.from[0].min(ex), self.from[0].max(ex));
			let (min_z, max_z) = (self.from[1].min(ez), self.from[1].max(ez));
			let pad = (min_x.abs().max(max_x.abs()).max(min_z.abs()).max(max_z.abs()) * 1e-5).max(1e-3);
			[min_x - pad, max_x + pad, min_z - pad, max_z + pad]
		};
		let max_side = if leaning { LEAN_SLICES as f32 * slice / VOXEL } else { height };
		Some(SheetLayer { from: self.from, delta, len: self.len, height, fill: top, leaning, slice, starts, bounds, most: top * max_side + 1e-5 })
	}
}

impl SheetLayer {
	#[inline]
	fn clip(&self, start: [f32; 2], corner_x: f32, corner_z: f32) -> f32 {
		let (mut t0, mut t1) = (0.0f32, 1.0f32);
		let dx = self.delta[0];
		let sx = start[0];
		if dx.abs() < 1e-6 {
			if sx < corner_x || sx > corner_x + VOXEL {
				return 0.0;
			}
		} else if dx > 0.0 {
			if sx >= corner_x + VOXEL || corner_x - sx >= dx {
				return 0.0;
			}
			if sx < corner_x {
				t0 = t0.max((corner_x - sx) / dx);
			}
			if corner_x + VOXEL - sx < dx {
				t1 = t1.min((corner_x + VOXEL - sx) / dx);
			}
			if t1 <= t0 {
				return 0.0;
			}
		} else {
			let neg = -dx;
			if sx <= corner_x || sx - (corner_x + VOXEL) >= neg {
				return 0.0;
			}
			if sx > corner_x + VOXEL {
				t0 = t0.max((corner_x + VOXEL - sx) / dx);
			}
			if sx - corner_x < neg {
				t1 = t1.min((corner_x - sx) / dx);
			}
			if t1 <= t0 {
				return 0.0;
			}
		}
		let dz = self.delta[1];
		let sz = start[1];
		if dz.abs() < 1e-6 {
			if sz < corner_z || sz > corner_z + VOXEL {
				return 0.0;
			}
		} else if dz > 0.0 {
			if sz >= corner_z + VOXEL || corner_z - sz >= dz {
				return 0.0;
			}
			if sz < corner_z {
				t0 = t0.max((corner_z - sz) / dz);
			}
			if corner_z + VOXEL - sz < dz {
				t1 = t1.min((corner_z + VOXEL - sz) / dz);
			}
		} else {
			let neg = -dz;
			if sz <= corner_z || sz - (corner_z + VOXEL) >= neg {
				return 0.0;
			}
			if sz > corner_z + VOXEL {
				t0 = t0.max((corner_z + VOXEL - sz) / dz);
			}
			if sz - corner_z < neg {
				t1 = t1.min((corner_z - sz) / dz);
			}
		}
		if t1 <= t0 { 0.0 } else { ((t1 - t0) * self.len / VOXEL).min(1.0) }
	}

	/// Its share of the voxel at `(corner_x, corner_z)` in this layer, bit-identical to [`Filler::sheet_share`].
	#[inline]
	fn share(&self, corner_x: f32, corner_z: f32) -> f32 {
		if corner_x + VOXEL < self.bounds[0] || corner_x > self.bounds[1] || corner_z + VOXEL < self.bounds[2] || corner_z > self.bounds[3] {
			return 0.0;
		}
		if !self.leaning {
			let along = self.clip(self.from, corner_x, corner_z);
			return self.fill * along * self.height;
		}
		let mut sum = 0.0f32;
		for &start in &self.starts {
			sum += self.clip(start, corner_x, corner_z);
		}
		let side = sum * self.slice / VOXEL;
		self.fill * side
	}
}

/// A sheet leaning off upright seen from above ([`Filler::cells`]): its level axis and the level direction it leans along
/// (unit, in X and Z), and its section across the level axis (a rectangle leaning `sin` / `cos` off upright). It covers
/// each stud cell of a voxel by the area its footprint within the voxel's layer covers (any depth counting in full), not
/// by the vertical lines through the cells' middles a turned block takes: the light-grid fixture's "slant"
/// in a Roblox client (0.747, 2026-12-02), rows of sheets 4 x 24 through the layer from 8 to 12, one in the middle of each
/// column of voxels, leaning 45, 60 and 75 degrees leave the floor at 159, 117 and 45 of 255 when 0.05 thick and 142, 81
/// and 0 when 0.5 thick: voxels filled by (4 sin + t cos) / 4 (0.72, 0.87 and 0.97; 0.80, 0.93 and 1), each within 2.5
/// of 255; the cells' middles closed them all or left them open. The sun takes the same fill (its "row" views from far
/// above: the floors under and past the rows).
#[derive(Clone, Copy)]
struct Slant {
	middle: Vec3A,
	along: [f32; 2],
	across: [f32; 2],
	half_along: f32,
	/// Precomputed 4 `(across, y)` corners of the rotated cross-section.
	section: [[f32; 2]; 4],
	/// Precomputed cell projection spread `(near, far)` across the rectangle.
	spread: (f32, f32),
}

/// A [`Slant`]'s cross-section cut to one `y` layer `[corner_y, corner_y + VOXEL]`, reused across all
/// `(x, z)` voxels in that layer.
#[derive(Clone, Copy)]
struct SlantLayer {
	low: f32,
	high: f32,
	centre_x: f32,
	centre_z: f32,
	reach_x: f32,
	reach_z: f32,
}

impl Slant {
	fn new(rotation: Mat3A, size: Vec3, center: Vec3A) -> Option<Self> {
		let along = (0..3).find(|&axis| rotation.col(axis).y.abs() < 1e-4)?;
		let (a, b) = ((along + 1) % 3, (along + 2) % 3);
		let (thick, up) = if size[a] <= size[b] { (a, b) } else { (b, a) };
		let rise = rotation.col(up) * rotation.col(up).y.signum();
		let sin = rise.x.hypot(rise.z);
		let level = rotation.col(along);
		let length = level.x.hypot(level.z);
		(sin > 1e-6 && length > 1e-6).then(|| {
			let across = [rise.x / sin, rise.z / sin];
			let half_up = size[up] * 0.5;
			let half_thick = size[thick] * 0.5;
			let cos = rise.y;
			let corners = [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
			let section = corners.map(|(up_s, thick_s)| {
				let (u, t) = (up_s * half_up, thick_s * half_thick);
				[u * sin + t * cos, center.y + u * cos - t * sin]
			});
			let cell = VOXEL / CELLS as f32;
			let (sa, sb) = ((across[0] * cell).abs(), (across[1] * cell).abs());
			Slant {
				middle: center,
				along: [level.x / length, level.z / length],
				across,
				half_along: size[along] * 0.5,
				section,
				spread: (sa.min(sb), sa.max(sb)),
			}
		})
	}

	/// Cuts the cross-section to `[corner_y, corner_y + VOXEL]` once for an entire `y` layer.
	fn layer(&self, corner_y: f32) -> Option<SlantLayer> {
		let mut section = Polygon::default();
		for point in self.section {
			section.push(point);
		}
		let section = section.cut(|point| point[1] - corner_y).cut(|point| corner_y + VOXEL - point[1]);
		if section.count == 0 {
			return None;
		}
		let (low, high) = section.points().iter().fold((f32::MAX, f32::MIN), |(low, high), point| (low.min(point[0]), high.max(point[0])));
		if high - low <= 1e-6 {
			return None;
		}
		let reach_x = self.along[0].abs() * self.half_along + self.across[0].abs() * (high - low) * 0.5;
		let reach_z = self.along[1].abs() * self.half_along + self.across[1].abs() * (high - low) * 0.5;
		let mid = (low + high) * 0.5;
		let (centre_x, centre_z) = (self.middle.x + self.across[0] * mid, self.middle.z + self.across[1] * mid);
		Some(SlantLayer { low, high, centre_x, centre_z, reach_x, reach_z })
	}

	/// The share of each stud cell of the voxel at `(corner_x, corner_z)` within precomputed `layer`,
	/// paired with their exact mean; `None` when no cell is covered.
	fn cells_in_layer(&self, layer: SlantLayer, corner_x: f32, corner_z: f32) -> Option<([f32; CELLS * CELLS], f32)> {
		if layer.centre_x + layer.reach_x <= corner_x || layer.centre_x - layer.reach_x >= corner_x + VOXEL || layer.centre_z + layer.reach_z <= corner_z || layer.centre_z - layer.reach_z >= corner_z + VOXEL {
			return None;
		}
		let cell = VOXEL / CELLS as f32;
		// For integer coordinates below 2^24 - VOXEL, `(corner + i * cell) + cell == corner + (i + 1) * cell`
		// is exact in IEEE-754, so separable 1D corner projections match per-cell evaluation bit-for-bit.
		let exact_grid = corner_x.fract() == 0.0 && corner_z.fract() == 0.0 && corner_x.abs() < 16_777_210.0 && corner_z.abs() < 16_777_210.0;
		if !exact_grid {
			let cells = self.cells_in_layer_plain(layer, corner_x, corner_z);
			let mean = cells.iter().sum::<f32>() / (CELLS * CELLS) as f32;
			return (mean > 0.0).then_some((cells, mean));
		}
		const SIDE: usize = CELLS + 1;
		// Each axis' contribution to along(x, z) and across(x, z) is separable and produces the exact same
		// float operations `(point[0] - middle.x) * dir[0] + (point[1] - middle.z) * dir[1]` per corner.
		let ax: [f32; SIDE] = std::array::from_fn(|i| (corner_x + i as f32 * cell - self.middle.x) * self.along[0]);
		let az: [f32; SIDE] = std::array::from_fn(|k| (corner_z + k as f32 * cell - self.middle.z) * self.along[1]);
		let (u00, u40, u44, u04) = (ax[0] + az[0], ax[CELLS] + az[0], ax[CELLS] + az[CELLS], ax[0] + az[CELLS]);
		if !(u00.is_finite() && u40.is_finite() && u44.is_finite() && u04.is_finite()) {
			let cells = self.cells_in_layer_plain(layer, corner_x, corner_z);
			let mean = cells.iter().sum::<f32>() / (CELLS * CELLS) as f32;
			return (mean > 0.0).then_some((cells, mean));
		}
		let u_min = u00.min(u40).min(u44).min(u04);
		let u_max = u00.max(u40).max(u44).max(u04);
		if u_max < -self.half_along || u_min > self.half_along {
			return None;
		}
		let cx: [f32; SIDE] = std::array::from_fn(|i| (corner_x + i as f32 * cell - self.middle.x) * self.across[0]);
		let cz: [f32; SIDE] = std::array::from_fn(|k| (corner_z + k as f32 * cell - self.middle.z) * self.across[1]);
		let (v00, v40, v44, v04) = (cx[0] + cz[0], cx[CELLS] + cz[0], cx[CELLS] + cz[CELLS], cx[0] + cz[CELLS]);
		if !(v00.is_finite() && v40.is_finite() && v44.is_finite() && v04.is_finite()) {
			let cells = self.cells_in_layer_plain(layer, corner_x, corner_z);
			let mean = cells.iter().sum::<f32>() / (CELLS * CELLS) as f32;
			return (mean > 0.0).then_some((cells, mean));
		}
		let v_min = v00.min(v40).min(v44).min(v04);
		let v_max = v00.max(v40).max(v44).max(v04);
		if v_max < layer.low || v_min > layer.high {
			return None;
		}
		let all_within_ends = u_min >= -self.half_along && u_max <= self.half_along;
		if all_within_ends && v_min >= layer.low && v_max <= layer.high {
			return Some(([1.0; CELLS * CELLS], 1.0));
		}
		let mut cells = [0.0f32; CELLS * CELLS];
		let mut sum = 0.0f32;
		if all_within_ends {
			for k in 0..CELLS {
				let (cz0, cz1) = (cz[k], cz[k + 1]);
				for i in 0..CELLS {
					let (v0, v1, v2, v3) = (cx[i] + cz0, cx[i + 1] + cz0, cx[i + 1] + cz1, cx[i] + cz1);
					let lo = v0.min(v1).min(v2).min(v3);
					let hi = v0.max(v1).max(v2).max(v3);
					if hi < layer.low || lo > layer.high {
						continue;
					}
					let val = if lo >= layer.low && hi <= layer.high {
						1.0
					} else {
						(between(layer.high - lo, self.spread) - between(layer.low - lo, self.spread)).clamp(0.0, 1.0)
					};
					cells[i + CELLS * k] = val;
					sum += val;
				}
			}
			let mean = sum / (CELLS * CELLS) as f32;
			return (mean > 0.0).then_some((cells, mean));
		}
		let along = |point: [f32; 2]| (point[0] - self.middle.x) * self.along[0] + (point[1] - self.middle.z) * self.along[1];
		let across = |point: [f32; 2]| (point[0] - self.middle.x) * self.across[0] + (point[1] - self.middle.z) * self.across[1];
		let tol = (self.half_along.abs().max(layer.low.abs()).max(layer.high.abs()) * 1e-4).max(1e-4);
		for k in 0..CELLS {
			let (az0, az1) = (az[k], az[k + 1]);
			let (cz0, cz1) = (cz[k], cz[k + 1]);
			for i in 0..CELLS {
				let (u0, u1, u2, u3) = (ax[i] + az0, ax[i + 1] + az0, ax[i + 1] + az1, ax[i] + az1);
				let u_lo = u0.min(u1).min(u2).min(u3);
				let u_hi = u0.max(u1).max(u2).max(u3);
				if u_hi < -self.half_along || u_lo > self.half_along {
					continue;
				}
				let (v0, v1, v2, v3) = (cx[i] + cz0, cx[i + 1] + cz0, cx[i + 1] + cz1, cx[i] + cz1);
				let v_lo = v0.min(v1).min(v2).min(v3);
				let v_hi = v0.max(v1).max(v2).max(v3);
				if v_hi < layer.low || v_lo > layer.high {
					continue;
				}
				let val = if u_lo >= -self.half_along && u_hi <= self.half_along {
					if v_lo >= layer.low && v_hi <= layer.high {
						1.0
					} else {
						(between(layer.high - v_lo, self.spread) - between(layer.low - v_lo, self.spread)).clamp(0.0, 1.0)
					}
				} else {
					let (x, z) = (corner_x + i as f32 * cell, corner_z + k as f32 * cell);
					let mut cut = Polygon { points: [[x, z], [x + cell, z], [x + cell, z + cell], [x, z + cell], [0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]], count: 4 };
					if u_lo < -self.half_along {
						cut = cut.cut(|point| along(point) + self.half_along);
					}
					if u_hi > self.half_along - tol {
						cut = cut.cut(|point| self.half_along - along(point));
					}
					if v_lo < layer.low + tol {
						cut = cut.cut(|point| across(point) - layer.low);
					}
					if v_hi > layer.high - tol {
						cut = cut.cut(|point| layer.high - across(point));
					}
					cut.area() / (cell * cell)
				};
				cells[i + CELLS * k] = val;
				sum += val;
			}
		}
		let mean = sum / (CELLS * CELLS) as f32;
		(mean > 0.0).then_some((cells, mean))
	}

	/// Exact fallback for non-integer or huge (`>= 2^24`) voxel coordinates where `(x + i) + 1` can round
	/// differently from `x + (i + 1)`.
	fn cells_in_layer_plain(&self, layer: SlantLayer, corner_x: f32, corner_z: f32) -> [f32; CELLS * CELLS] {
		let mut cells = [0.0f32; CELLS * CELLS];
		let cell = VOXEL / CELLS as f32;
		let along = |point: [f32; 2]| (point[0] - self.middle.x) * self.along[0] + (point[1] - self.middle.z) * self.along[1];
		let across = |point: [f32; 2]| (point[0] - self.middle.x) * self.across[0] + (point[1] - self.middle.z) * self.across[1];
		for k in 0..CELLS {
			for i in 0..CELLS {
				let (x, z) = (corner_x + i as f32 * cell, corner_z + k as f32 * cell);
				let corners = [[x, z], [x + cell, z], [x + cell, z + cell], [x, z + cell]];
				let (mut u_lo, mut u_hi, mut v_lo, mut v_hi) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
				for point in corners {
					let (u, v) = (along(point), across(point));
					(u_lo, u_hi, v_lo, v_hi) = (u_lo.min(u), u_hi.max(u), v_lo.min(v), v_hi.max(v));
				}
				if u_hi < -self.half_along || u_lo > self.half_along || v_hi < layer.low || v_lo > layer.high {
					continue;
				}
				if u_lo >= -self.half_along && u_hi <= self.half_along {
					cells[i + CELLS * k] = if v_lo >= layer.low && v_hi <= layer.high {
						1.0
					} else {
						(between(layer.high - v_lo, self.spread) - between(layer.low - v_lo, self.spread)).clamp(0.0, 1.0)
					};
					continue;
				}
				let mut square = Polygon::default();
				for point in corners {
					square.push(point);
				}
				let cut = square
					.cut(|point| along(point) + self.half_along)
					.cut(|point| self.half_along - along(point))
					.cut(|point| across(point) - layer.low)
					.cut(|point| layer.high - across(point));
				cells[i + CELLS * k] = cut.area() / (cell * cell);
			}
		}
		cells
	}

	/// The share of each stud cell of the voxel at `corner` its part covers seen from above within the voxel's layer (any
	/// depth counting in full): its section cut to the layer, swept along its level axis, by area.
	fn cells(&self, corner: Vec3A) -> [f32; CELLS * CELLS] {
		self.layer(corner.y).and_then(|layer| self.cells_in_layer(layer, corner.x, corner.z)).map_or([0.0; CELLS * CELLS], |(cells, _)| cells)
	}
}

/// The share of a square lying within `t` of its nearest corner across a direction its sides project onto by `near` and
/// `far` (the square's side times the direction's components, smaller and larger): the width across it rises over `near`,
/// holds to `far` and falls to `near + far`.
fn between(t: f32, (near, far): (f32, f32)) -> f32 {
	let t = t.clamp(0.0, near + far);
	if t <= near {
		if near > 0.0 { t * t / (2.0 * near * far) } else { 0.0 }
	} else if t <= far {
		(near * 0.5 + t - near) / far
	} else {
		1.0 - (near + far - t) * (near + far - t) / (2.0 * near * far)
	}
}

/// A small convex polygon in a plane (at most 8 corners: a square cut by four lines).
#[derive(Clone, Copy, Default)]
struct Polygon {
	points: [[f32; 2]; 8],
	count: usize,
}

impl Polygon {
	#[inline]
	fn push(&mut self, point: [f32; 2]) {
		self.points[self.count] = point;
		self.count += 1;
	}

	fn points(&self) -> &[[f32; 2]] {
		&self.points[..self.count]
	}

	/// What lies where `distance` is not negative (Sutherland-Hodgman).
	#[inline]
	fn cut(&self, distance: impl Fn([f32; 2]) -> f32) -> Polygon {
		let n = self.count;
		if n == 0 {
			return Polygon::default();
		}
		let mut dist = [0.0f32; 8];
		let mut all_in = true;
		let mut any_in = false;
		for (slot, &point) in dist[..n].iter_mut().zip(&self.points[..n]) {
			let d = distance(point);
			*slot = d;
			let inside = d >= 0.0;
			all_in &= inside;
			any_in |= inside;
		}
		if all_in {
			return *self;
		}
		if !any_in {
			return Polygon::default();
		}
		let mut cut = Polygon::default();
		for index in 0..n {
			let next_index = if index + 1 == n { 0 } else { index + 1 };
			let (point, next) = (self.points[index], self.points[next_index]);
			let (a, b) = (dist[index], dist[next_index]);
			let in_a = a >= 0.0;
			if in_a {
				cut.push(point);
			}
			if in_a != (b >= 0.0) {
				let t = a / (a - b);
				cut.push([point[0] + (next[0] - point[0]) * t, point[1] + (next[1] - point[1]) * t]);
			}
		}
		cut
	}

	#[inline]
	fn area(&self) -> f32 {
		let n = self.count;
		if n < 3 {
			return 0.0;
		}
		let mut twice = 0.0f32;
		for index in 0..n {
			let next_index = if index + 1 == n { 0 } else { index + 1 };
			let (p, q) = (self.points[index], self.points[next_index]);
			twice += p[0] * q[1] - q[0] * p[1];
		}
		twice.abs() * 0.5
	}
}

/// The size and the centre of the box a part fills voxels within. A SpecialMesh fills the box of the mesh it draws: the
/// part's size times abs(Scale), moved by Offset (Roblox applies abs(Scale) to primitive SpecialMeshes, matching
/// render::mod); a head the cylinder standing in it on its smaller horizontal extent (in the engine it closes the floor
/// under a 24-stud one's middle, which the drawn mesh, 0.8 of that across, would leave at 0.1).
fn filled_box(part: &Part) -> (Vec3, Vec3A) {
	match &part.geometry {
		Geometry::Special { mesh_type, scale, offset, .. } => {
			let size = part.size * scale.abs();
			let size = if *mesh_type == mesh_type::HEAD {
				let horizontal = size.x.min(size.z);
				Vec3::new(horizontal, size.y, horizontal)
			} else {
				size
			};
			(size, part.cframe.translation + part.cframe.matrix3 * Vec3A::from(*offset))
		}
		_ => (part.size, part.cframe.translation),
	}
}

/// The most boxes a terrain draw is split into ([`terrain_boxes`]).
const TERRAIN_BOXES: usize = 16;

/// The boxes a terrain draw fills for a local light's voxels, as low and high corners in the part's space (its middle at
/// `origin` in the world): one round each connected piece of the surface, so light passes between the pieces. The part's own
/// size is no measure of them: it reaches to a whole tile for the material's UVs, and a slot without a material shares the
/// chunk's vertices with faces other parts draw.
///
/// A flat piece is one face of a solid whose sides lie in other draws. Two over the same ground that face away from each
/// other close the slab between them. Any other reaches into its solid by half a cell, and at least to the first sample
/// inside, which leaves the air on its other side open. A draw in more than [`TERRAIN_BOXES`] pieces keeps one box round
/// them all.
fn terrain_boxes(mesh: &Triangles, origin: Vec3) -> Vec<(Vec3, Vec3)> {
	struct Piece {
		low: Vec3,
		high: Vec3,
		/// The way its triangles face, by their area
		facing: Vec3,
	}
	const FLAT: f32 = 1e-3;
	fn first(joined: &mut [u32], mut at: u32) -> u32 {
		while joined[at as usize] != at {
			joined[at as usize] = joined[joined[at as usize] as usize];
			at = joined[at as usize];
		}
		at
	}
	let triangles = mesh.indices.as_chunks::<3>().0;
	let mut joined: Vec<u32> = (0..mesh.positions.len() as u32).collect();
	for &[a, b, c] in triangles {
		let a = first(&mut joined, a);
		for other in [b, c] {
			let other = first(&mut joined, other);
			joined[other as usize] = a;
		}
	}
	let mut piece_of = vec![usize::MAX; mesh.positions.len()];
	let mut pieces: Vec<Piece> = Vec::new();
	for triangle in triangles {
		let [a, b, c] = triangle.map(|index| Vec3::from(mesh.positions[index as usize]));
		let (low, high, facing) = (a.min(b).min(c), a.max(b).max(c), (b - a).cross(c - a));
		let index = &mut piece_of[first(&mut joined, triangle[0]) as usize];
		if let Some(piece) = pieces.get_mut(*index) {
			(piece.low, piece.high) = (piece.low.min(low), piece.high.max(high));
			piece.facing += facing;
		} else {
			*index = pieces.len();
			pieces.push(Piece { low, high, facing });
		}
	}
	if pieces.len() > TERRAIN_BOXES {
		let all = pieces.iter().map(|piece| (piece.low, piece.high)).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
		return all.into_iter().collect();
	}
	let flat = |piece: &Piece| (0..3).find(|&axis| piece.high[axis] - piece.low[axis] < FLAT && piece.facing[axis] != 0.0);
	let mut boxes = Vec::with_capacity(pieces.len());
	for piece in &pieces {
		let (mut low, mut high) = (piece.low, piece.high);
		let Some(axis) = flat(piece) else {
			boxes.push((low, high));
			continue;
		};
		let inward = -piece.facing[axis].signum();
		let across = |other: &Piece| (other.low[axis] - low[axis]) * inward;
		let opposite = pieces
			.iter()
			.filter(|other| flat(other) == Some(axis) && across(other) > 0.0)
			.filter(|other| [(axis + 1) % 3, (axis + 2) % 3].iter().all(|&side| (other.low[side] - low[side]).abs() < FLAT && (other.high[side] - high[side]).abs() < FLAT))
			.min_by(|a, b| across(a).total_cmp(&across(b)))
			.filter(|other| other.facing[axis] * inward > 0.0);
		if let Some(other) = opposite {
			// (once for the two of them)
			if inward > 0.0 {
				boxes.push((low, high.max(other.high)));
			}
			continue;
		}
		let cell = crate::scene::terrain::CELL;
		// (the samples lie in the cells' middles)
		let at = (low[axis] + origin[axis]) / cell - 0.5;
		let sample = if inward > 0.0 { at.floor() + 1.0 } else { at.ceil() - 1.0 };
		let depth = ((sample - at).abs() * cell).max(cell * 0.5);
		if inward > 0.0 {
			high[axis] += depth;
		} else {
			low[axis] -= depth;
		}
		boxes.push((low, high));
	}
	boxes
}

/// [`terrain_boxes`] of the triangles `key` names, kept from one [`LocalFillers`] to the next: those are gathered again
/// whenever a part moves, while the terrain stands.
fn kept_terrain_boxes(key: u64, mesh: &Triangles, origin: Vec3) -> Arc<[(Vec3, Vec3)]> {
	type Kept = std::collections::HashMap<(u64, [u32; 3]), Arc<[(Vec3, Vec3)]>>;
	static KEPT: std::sync::LazyLock<parking_lot::Mutex<Kept>> = std::sync::LazyLock::new(Default::default);
	let key = (key, origin.to_array().map(f32::to_bits));
	let mut kept = KEPT.lock();
	if let Some(boxes) = kept.get(&key) {
		return boxes.clone();
	}
	// (an edited chunk leaves its old boxes behind)
	if kept.len() >= 1 << 14 {
		kept.clear();
	}
	let boxes: Arc<[(Vec3, Vec3)]> = terrain_boxes(mesh, origin).into();
	kept.insert(key, boxes.clone());
	boxes
}

impl Filler {
	fn new(part: &Part, fill: Fill) -> Self {
		let mut filler = Self::filling(part, fill, filled_box(part));
		if matches!(fill, Fill::Hulls) {
			filler.hulls = hulls(part);
			(filler.center, filler.extent) = filled_bounds(part, fill, &filler.hulls);
		}
		filler
	}

	/// What a ball, cylinder or wedge fills of the voxel at `corner`, in whole 32nds: its footprint times, along each of its own
	/// axes, how much of its length lies in the voxel (up to a voxel's 4 studs of it, the voxel taken as a cube along those axes). A
	/// round side counts that of the voxel's distance from the middle, once for each axis it is round across, so a ball cubed and a
	/// cylinder squared; a slope counts for both axes it lies across, where it leaves less of them. The footprint is the area seen
	/// from above, or [`SHEET`] of the area seen from the side where that is more (each side counting up to 4 studs of it).
	///
	/// Recorded with our own automation tool (studio-automation ro-issues-1223/dense, parts and shapes2, Roblox 0.751): a ceiling of
	/// blocks open at ten voxels, each holding a ball, cylinder, wedge or corner wedge 1 to 8 studs long, moved and turned, or a
	/// SpecialMesh, whose fill the floor below shows in 32nds. 284 of 290 openings read as this gives them, the other six the 32nd
	/// above where it gives half of one more.
	fn shape_share(&self, shape: Shape, corner: Vec3A) -> f32 {
		(self.shape_seen(shape, corner, 1, SHEET) * HULL_STEPS + SHAPE_SHORT).floor() / HULL_STEPS
	}

	/// [`Filler::shape_share`] seen along the world's `axis`, not in steps: the area seen from there, or `beside` of the area seen from
	/// the side where that is more.
	fn shape_seen(&self, shape: Shape, corner: Vec3A, axis: usize, beside: f32) -> f32 {
		let at = self.inverse * (corner + Vec3A::splat(VOXEL * 0.5) - self.center);
		let size = self.size.max(Vec3::splat(1e-3));
		// how much of a length `long` lies in the voxel, whose middle is `under` studs inside its end
		let lies = |under: f32, long: f32| ((VOXEL * 0.5 + under) / long.min(VOXEL)).clamp(0.0, 1.0);
		let along = |axis: usize| lies(size[axis] * 0.5 - at[axis].abs(), size[axis]);
		let round = |away: f32, across: f32| lies(across * 0.5 - away, across);
		// how far each of its axes points along the one it is seen along, and each side up to a voxel's length
		let (up, side) = (self.inverse.col(axis).abs(), size.min(Vec3::splat(VOXEL)));
		let footprint = |top: f32| {
			let standing = if up.x >= up.y && up.x >= up.z { 0 } else if up.y >= up.z { 1 } else { 2 };
			let flank = side[standing] * side[(standing + 1) % 3].max(side[(standing + 2) % 3]) * up[standing];
			(top.max(beside * flank) / (VOXEL * VOXEL)).min(1.0)
		};
		// (round across two of its axes: the same area however it is rolled)
		let cylinder = |standing: usize| {
			let (a, b) = ((standing + 1) % 3, (standing + 2) % 3);
			let across = size[a].min(size[b]);
			let wide = across.min(VOXEL);
			footprint(wide * (wide * up[standing] + side[standing] * up[a].hypot(up[b]))) * along(standing) * round(at[a].hypot(at[b]), across).powi(2)
		};
		match shape {
			Shape::Ball | Shape::Ellipsoid => {
				// (an ellipsoid as the ball that reaches as far as it does towards the voxel's middle)
				let half = if matches!(shape, Shape::Ball) { Vec3A::splat(size.min_element() * 0.5) } else { Vec3A::from(size * 0.5) };
				let away = at.length();
				let across = if away > 1e-3 { 2.0 * away / (at / half).length() } else { 2.0 * half.min_element() };
				let wide = |row: Vec3A| (2.0 * (row * half).length()).min(VOXEL);
				let (a, b) = [(1, 2), (0, 2), (0, 1)][axis];
				wide(self.inverse.col(a)) * wide(self.inverse.col(b)) / (VOXEL * VOXEL) * round(away, across).powi(3)
			}
			Shape::Cylinder => cylinder(0),
			Shape::Upright => cylinder(1),
			Shape::Wedge | Shape::CornerWedge => {
				let mut least = [along(0), along(1), along(2)];
				// full height at one end of `axis`, down to nothing at the other
				let mut slope = |axis: usize, towards: f32| {
					let under = towards * at[axis] * size.y / size[axis] - at.y;
					least[1] = least[1].min(lies(under, size.y));
					least[axis] = least[axis].min(lies(under * size[axis] / size.y, size[axis]));
				};
				if matches!(shape, Shape::Wedge) {
					slope(2, 1.0);
				} else {
					// (the apex above the +X, -Z corner)
					slope(0, 1.0);
					slope(2, -1.0);
				}
				footprint(side.y * side.z * up.x + side.x * side.z * up.y + side.x * side.y * up.z) * least.iter().product::<f32>()
			}
		}
	}

	/// What it fills of the voxel at `corner` where that adds to what others fill of it: the pieces of a collision shape together, or
	/// a shape's share. None for a block, whose cover of the voxel's cross-section overlaps the others'.
	fn added(&self, corner: Vec3A) -> Option<f32> {
		match self.fill {
			Fill::Hulls => Some(self.hull_cover(corner)),
			Fill::Shape(shape) => Some(self.shape_share(shape, corner)),
			Fill::Box => None,
		}
	}

	/// What the pieces of its collision shape fill of the voxel at `corner` together.
	fn hull_cover(&self, corner: Vec3A) -> f32 {
		let at = corner + Vec3A::splat(VOXEL * 0.5);
		self.hulls.iter().fold(0.0, |sum, hull| sum + hull.share(at))
	}

	/// Whether it closes a voxel it covers by `share` by its opacity alone, whatever else is there (hulls and shapes add up instead).
	fn closes(&self, share: f32) -> bool {
		share >= 1.0 - 1e-6 && matches!(self.fill, Fill::Box)
	}

	/// What a voxel it covers by `share` lets through of the `left` that parts covering it whole leave, with nothing else in it.
	fn alone(&self, share: f32, left: f32) -> f32 {
		let taken = (share * self.opacity).min(1.0);
		if matches!(self.fill, Fill::Box) { left * (1.0 - taken) } else { (left - hull_steps(taken)).max(0.0) }
	}

	/// What `part` fills in the box of this size and centre, turned as the part is.
	fn filling(part: &Part, fill: Fill, (size, center): (Vec3, Vec3A)) -> Self {
		let rotation = part.cframe.matrix3;
		let half = Vec3A::from(size * 0.5);
		// a box with one axis upright: the thinner of its two others across, the longer along
		let sheet = matches!(fill, Fill::Box)
			.then(|| (0..3).find(|&axis| rotation.col(axis).y.abs() > 0.9999))
			.flatten()
			.and_then(|up| {
				let (a, b) = ((up + 1) % 3, (up + 2) % 3);
				let (across, along) = if size[a] <= size[b] { (a, b) } else { (b, a) };
				(size[across] < VOXEL && size[up] > size[across]).then(|| {
					let reach = rotation.col(along) * half[along];
					Sheet::new(center.y - half[up], center.y + half[up], [center.x - reach.x, center.z - reach.z], [center.x + reach.x, center.z + reach.z], [0.0; 2], center.y)
				})
			})
			.or_else(|| matches!(fill, Fill::Box).then(|| Self::leaning(rotation, size, center, half)).flatten());
		let slant = sheet.and_then(|sheet| (sheet.lean != [0.0; 2]).then(|| Slant::new(rotation, size, center)).flatten());
		let inverse = rotation.transpose();
		Filler {
			fill,
			sheet,
			slant,
			hulls: Vec::new(),
			opacity: 1.0 - part.transparency.clamp(0.0, 1.0),
			size,
			center,
			half,
			inverse,
			extent: rotation.abs() * half,
			aligned: matches!(fill, Fill::Box) && (0..3).all(|column| rotation.col(column).abs().max_element() > 0.9999),
		}
	}

	/// A box leaning off upright as a sheet: one axis level, the thinner of its others under a voxel (and no longer than
	/// the level one), the third taller than it is thick and not lying flat.
	fn leaning(rotation: Mat3A, size: Vec3, center: Vec3A, half: Vec3A) -> Option<Sheet> {
		let along = (0..3).find(|&axis| rotation.col(axis).y.abs() < 1e-4)?;
		let (a, b) = ((along + 1) % 3, (along + 2) % 3);
		let (across, up) = if size[a] <= size[b] { (a, b) } else { (b, a) };
		if !(size[across] < VOXEL && size[up] > size[across] && size[across] <= size[along]) {
			return None;
		}
		let rise = rotation.col(up) * rotation.col(up).y.signum();
		if rise.y < 1e-3 {
			return None;
		}
		let reach = rotation.col(along) * half[along];
		// (its height counts its thickness too)
		let height = half[up] * rise.y + half[across] * rotation.col(across).y.abs();
		Some(Sheet::new(
			center.y - height,
			center.y + height,
			[center.x - reach.x, center.z - reach.z],
			[center.x + reach.x, center.z + reach.z],
			[rise.x / rise.y, rise.z / rise.y],
			center.y,
		))
	}

	/// The share of each stud cell of the voxel at `corner` (its minimum) the part fills, cell
	/// (i, k) at i + CELLS k; an upright sheet fills `top` of its share.
	#[cfg(test)]
	fn cells(&self, corner: Vec3A, top: f32) -> [f32; CELLS * CELLS] {
		let cells = self.footprint(corner);
		// an upright sheet's share where it is more than its coverage, over the whole cross-section
		let side = self.side(&cells, corner, top);
		if side > 0.0 { [side; CELLS * CELLS] } else { cells }
	}

	/// What an upright sheet covers of the voxel's side ([`Filler::sheet_share`]) where it is more than its `footprint`
	/// seen from above, else 0.
	fn side(&self, footprint: &[f32; CELLS * CELLS], corner: Vec3A, top: f32) -> f32 {
		let sheet = self.sheet_share(corner, top);
		if sheet > footprint.iter().sum::<f32>() / (CELLS * CELLS) as f32 { sheet } else { 0.0 }
	}

	/// The share of each stud of the voxel's cross-section the part covers, seen from above.
	fn footprint(&self, corner: Vec3A) -> [f32; CELLS * CELLS] {
		let mut cells = [0.0f32; CELLS * CELLS];
		let cell = VOXEL / CELLS as f32;
		match self.fill {
			Fill::Box if self.aligned => {
				let (lo, hi) = (self.center - self.extent, self.center + self.extent);
				// the share of the block's height inside the layer, a voxel's height of it in full (lg-layer)
				let inside = hi.y.min(corner.y + VOXEL) - lo.y.max(corner.y);
				if inside <= 1e-3 {
					return cells;
				}
				let deep = self.deep(inside, hi.y - lo.y);
				let overlap = |lo: f32, hi: f32, start: f32| (hi.min(start + cell) - lo.max(start)).clamp(0.0, cell) / cell;
				for k in 0..CELLS {
					let z = overlap(lo.z, hi.z, corner.z + k as f32 * cell);
					if z == 0.0 {
						continue;
					}
					for i in 0..CELLS {
						cells[i + CELLS * k] = overlap(lo.x, hi.x, corner.x + i as f32 * cell) * z * deep;
					}
				}
			}
			Fill::Box if self.slant.is_some() => cells = self.slant.unwrap().cells(corner),
			Fill::Box => {
				// a vertical line through each cell's centre, across the layer, against the turned box
				let up = self.inverse * Vec3A::Y;
				for k in 0..CELLS {
					for i in 0..CELLS {
						let start = self.inverse * (corner + Vec3A::new((i as f32 + 0.5) * cell, 0.0, (k as f32 + 0.5) * cell) - self.center);
						// the vertical line's whole run through the box, then its run within the layer
						let (mut t0, mut t1) = (f32::NEG_INFINITY, f32::INFINITY);
						for axis in 0..3 {
							if up[axis].abs() < 1e-6 {
								if start[axis].abs() > self.half[axis] {
									t1 = f32::NEG_INFINITY;
								}
							} else {
								let a = (-self.half[axis] - start[axis]) / up[axis];
								let b = (self.half[axis] - start[axis]) / up[axis];
								t0 = t0.max(a.min(b));
								t1 = t1.min(a.max(b));
							}
						}
						let inside = t1.min(VOXEL) - t0.max(0.0);
						if inside > 0.0 {
							cells[i + CELLS * k] = self.deep(inside, t1 - t0);
						}
					}
				}
			}
			Fill::Hulls | Fill::Shape(_) => cells = [self.added(corner).unwrap_or(0.0).min(1.0); CELLS * CELLS],
		}
		cells
	}

	/// What a block `inside` studs deep in a voxel's layer covers of the cells it stands over, `through` studs of it along
	/// the same vertical line in all. The sky's and the sun's grid take the share of the block's height inside the layer,
	/// up to a voxel's height of it: a block within one layer closes it whatever its thickness, one across a grid line
	/// fills each layer by its share (lg-layer in Studio 0.750, a floor read straight down under 32-stud roofs: slabs 0.4,
	/// 1, 2 and 4 thick with their top 0.1-1.6 over a grid line, or 2 and 4 thick with their bottom 0.1-2.4 under it, leave
	/// the floor 181 (shares 0.05-0.4; open 181), 177 (0.5), 171 (0.6), 162 (0.7), 153 (0.75), 142 (0.8), 103 (0.9) and 35
	/// (0.975) whatever their thickness, r-object 181, 176, 171, 161, 153, 142, 101 and 37; any slab within the layer, 0.1 thick
	/// on its floor or under its ceiling, 0; a slab 8 thick across two layers closes both; the floor of a gap a voxel wide
	/// between blocks rising 0, 0.4, 1, 2, 3, 3.6 and 4 over a grid line, 154, 150, 143, 128, 107, 91 and 76, r-object 153, 149,
	/// 142, 128, 107, 89 and 75).
	fn deep(&self, inside: f32, through: f32) -> f32 {
		(inside / through.min(VOXEL)).min(1.0)
	}

	/// The share of each stud cell of the voxel at `corner` for a turned box (`Fill::Box`, `!self.aligned`),
	/// using precomputed `up = self.inverse * Vec3A::Y`.
	fn turned_box_cells(&self, corner: Vec3A, up: Vec3A) -> [f32; CELLS * CELLS] {
		let mut cells = [0.0f32; CELLS * CELLS];
		let cell = VOXEL / CELLS as f32;
		let up_tiny = [up.x.abs() < 1e-6, up.y.abs() < 1e-6, up.z.abs() < 1e-6];
		for k in 0..CELLS {
			let z_off = (k as f32 + 0.5) * cell;
			for i in 0..CELLS {
				let start = self.inverse * (corner + Vec3A::new((i as f32 + 0.5) * cell, 0.0, z_off) - self.center);
				// the vertical line's whole run through the box, then its run within the layer
				let (mut t0, mut t1) = (f32::NEG_INFINITY, f32::INFINITY);
				for axis in 0..3 {
					if up_tiny[axis] {
						if start[axis].abs() > self.half[axis] {
							t1 = f32::NEG_INFINITY;
							break;
						}
					} else {
						let a = (-self.half[axis] - start[axis]) / up[axis];
						let b = (self.half[axis] - start[axis]) / up[axis];
						if up[axis] > 0.0 {
							t0 = t0.max(a);
							t1 = t1.min(b);
						} else {
							t0 = t0.max(b);
							t1 = t1.min(a);
						}
						if t1.min(VOXEL) <= t0.max(0.0) {
							break;
						}
					}
				}
				let inside = t1.min(VOXEL) - t0.max(0.0);
				if inside > 0.0 {
					cells[i + CELLS * k] = self.deep(inside, t1 - t0);
				}
			}
		}
		cells
	}

	/// What an upright sheet takes of the voxel at `corner`: the share of the voxel's side its middle line and height cover,
	/// `top` of it ([`SHEET`]; the sun's light takes covers of its own: [`SunCover`]). Of the sky's light that is a fixed
	/// amount of the open sky's, as of any part ([`pass`]): a sheet lets 0.30 of the open sky by, and nothing where
	/// 0.70 of it or less comes in.
	///
	/// Roblox Studio (studio-automation, 2026-12-20, OutdoorAmbient alone, walls of two rooms and lone walls read as openness
	/// against r-object's own pictures): the back wall of a room whose walls, 0.5 and 1 thick, end flush under its roof, 1 / 2.5 / 4 /
	/// 5.5 studs up 0.55 / 0.61 / 0.62 / 0.64 and 0.48 / 0.54 / 0.54 / 0.55 (the fixed amount 0.57 / 0.62 / 0.63 / 0.65 and 0.50 / 0.54 /
	/// 0.55 / 0.56; a share of what enters, whole from 2 studs under the sheet's top, 0.68 / 0.72 / 0.69 / 0.66 and 0.62 / 0.65 / 0.61 /
	/// 0.58). Three rooms and twelve walls in all: 0.020 rms off, where that share was 0.050. (Those pictures hold the ambient
	/// occlusion too, 3 to 5 % at these places; without it: the_walls_of_a_room_let_in_as_little_of_the_sky_as_studios.)
	///
	/// It gives the light-grid fixture's rows of sheets too. Its "shapes" in the engine (0.747): sheets 0.5 thick and 4 tall
	/// through one layer, one in each column of voxels, darken the floor under them as voxels 0.7 full would, alike turned 30 or
	/// 45 degrees and from a voxel's length up; 3 studs long about 0.45 (2 long or 2 tall 0.3: the floor all but open)
	/// (horizontal coverage alone, 0.125, left the floor open; filling the voxels across the sheet's thickness closed it). Its
	/// "lean" (2026-12-01): rows of such sheets from 8 studs up to 9, 10, 11, 12, 13 and 14 leave the floor under them at 181,
	/// 180, 175.3, 160.6, 114.8 and 0 of 255 (open 181): the layer from 8 to 12 takes 0.35, 0.52 and 0.70 as the sheet stands in
	/// 1/2, 3/4 and all of its height, and with the top 1 or 2 studs over it takes its 0.70 off the 0.83 or 0.65 the next layer
	/// leaves. Its "walls" and lg-specular: down the face of an 80 x 40 x 0.5-stud wall (0.5 to 2 thick, 20 or 40 tall)
	/// OutdoorAmbient falls as in front of a wall whose voxels are full. A sheet leaning off upright takes the same share of the
	/// voxel's side, its middle line taken at heights through the layer and its height counting its thickness: the fixture's
	/// "slant" in a Roblox client (0.747, 2026-12-02), rows of sheets 4 x 24 through the layer from 8 to 12 leaning 10, 20 and 30
	/// degrees, leave the floor at 162, 165.1 and 170.3 of 255 when 0.05 thick and 160, 162 and 166.4 when 0.5 thick (upright
	/// 160.8): 0.70 of (4 cos + t sin) / 4, the numbers within 1 of 255; past about 40 degrees the share seen from above is
	/// larger ([`Slant`]).
	fn sheet_share(&self, corner: Vec3A, top: f32) -> f32 {
		let Some(sheet) = self.sheet else {
			return 0.0;
		};
		let (low, high) = (sheet.bottom.max(corner.y), sheet.top.min(corner.y + VOXEL));
		let height = (high - low).clamp(0.0, VOXEL) / VOXEL;
		if height <= 0.0 {
			return 0.0;
		}
		// the middle line clipped to the voxel's square (Liang-Barsky): the share of the voxel's side it covers
		let along = |shift: f32| -> f32 {
			let (mut t0, mut t1) = (0.0f32, 1.0f32);
			for (axis, low) in [(0, corner.x), (1, corner.z)] {
				let start = sheet.from[axis] + shift * sheet.lean[axis];
				let delta = sheet.to[axis] - sheet.from[axis];
				if delta.abs() < 1e-6 {
					if start < low || start > low + VOXEL {
						return 0.0;
					}
					continue;
				}
				let a = (low - start) / delta;
				let b = (low + VOXEL - start) / delta;
				t0 = t0.max(a.min(b));
				t1 = t1.min(a.max(b));
			}
			if t1 <= t0 { 0.0 } else { ((t1 - t0) * sheet.len / VOXEL).min(1.0) }
		};
		if sheet.lean == [0.0; 2] {
			return top * along(0.0) * height;
		}
		// a leaning sheet's middle line at heights through the voxel's layer, each slice's share by its height
		let slice = (high - low) / LEAN_SLICES as f32;
		let side = (0..LEAN_SLICES).map(|k| along(low + (k as f32 + 0.5) * slice - sheet.middle)).sum::<f32>() * slice / VOXEL;
		top * side
	}
}

/// The grid's fitted constants: `R_OBJECT_TUNE_GRID="sheet=0.6,chunk=64,chunkwidth=128"` overrides
/// them (the fits' renders).
struct Tune {
	sheet: f32,
	/// [`CHUNK_HEIGHT`]
	chunk: f32,
	/// [`CHUNK_WIDTH`]
	chunk_width: f32,
}

/// How many heights through a voxel's layer a leaning sheet's share is taken at ([`Filler::sheet_share`]).
const LEAN_SLICES: usize = 8;

fn tune() -> &'static Tune {
	static TUNE: std::sync::OnceLock<Tune> = std::sync::OnceLock::new();
	TUNE.get_or_init(|| {
		let mut tune = Tune { sheet: SHEET, chunk: CHUNK_HEIGHT, chunk_width: CHUNK_WIDTH };
		for pair in std::env::var("R_OBJECT_TUNE_GRID").unwrap_or_default().split(',') {
			let Some((key, value)) = pair.split_once('=') else {
				continue;
			};
			let Ok(value) = value.trim().parse::<f32>() else {
				continue;
			};
			match key.trim() {
				"sheet" => tune.sheet = value,
				"chunk" => tune.chunk = value,
				"chunkwidth" => tune.chunk_width = value,
				_ => {}
			}
		}
		tune
	})
}

/// Everything a filler's voxels read of its part: its fill, frame, size, transparency and a
/// SpecialMesh's type, Scale and Offset.
fn encode(part: &Part, fill: Fill, key: &mut Vec<u8>) {
	let floats = |key: &mut Vec<u8>, values: &[f32]| key.extend_from_slice(bytemuck::cast_slice(values));
	let tag = match fill {
		Fill::Box => 0u8,
		Fill::Shape(shape) => 1 + shape as u8,
		Fill::Hulls => u8::MAX,
	};
	key.push(tag);
	floats(key, &[part.transparency]);
	floats(key, &part.size.to_array());
	floats(key, &part.cframe.to_cols_array());
	if let Geometry::Special { mesh_type, scale, offset, .. } = &part.geometry {
		key.extend_from_slice(&mesh_type.to_le_bytes());
		floats(key, &scale.abs().to_array());
		floats(key, &offset.to_array());
	}
	if let (Fill::Hulls, Geometry::MeshPart { initial_size, .. } | Geometry::Union { initial_size, .. }, Some(collision)) = (fill, &part.geometry, &part.collision) {
		key.push(matches!(part.geometry, Geometry::Union { .. }) as u8);
		floats(key, &initial_size.to_array());
		key.extend_from_slice(&collision.solid_key().to_le_bytes());
	}
}

/// Everything [`build_in`] reads, in order: where the grid lies in a view's box, the sun it carries and the parts that
/// fill it ([`encode`]). Equal keys build equal grids.
pub fn key(scene: &Scene, sun: Option<Vec3>, light_box: Option<LightBox>) -> Vec<u8> {
	let mut key = Vec::new();
	if let Some(place) = light_box.and_then(|_| place_in(scene, light_box, sun.is_some())) {
		key.extend_from_slice(bytemuck::cast_slice(&place.origin.to_array()));
		key.extend_from_slice(bytemuck::cast_slice(&place.dims.map(|voxels| voxels as u32)));
		key.extend_from_slice(&(place.sky_layers as u32).to_le_bytes());
	}
	if let Some(sun) = sun {
		key.extend_from_slice(bytemuck::cast_slice(&sun.to_array()));
	}
	for part in &scene.parts {
		if let Some(fill) = fill(part) {
			encode(part, fill, &mut key);
		}
	}
	key
}

/// How many parts fill the grid.
pub fn filler_count(scene: &Scene) -> usize {
	scene.parts.iter().filter(|part| fill(part).is_some()).count()
}

/// A part as a shadowed local light's voxels see it under LightingStyle Soft (render::voxel_field::visibility): along each axis it
/// covers of a voxel the share of its cross-section the part's box takes up there, whatever its thickness and wherever in the
/// voxel it stands; a box that reaches on into the next voxel along the axis covers each by its share of the box's thickness (of a
/// voxel's, for a thicker one). Parts in one voxel add up, each by 1 - Transparency, to the whole of it at most. Every part that casts
/// shadows counts by its box, MeshParts, unions, balls and cylinders too, but for MeshParts that collide as their box
/// (CollisionFidelity Box), which hold nothing back (fixtures/lighting-style.luau "meshes" in a Roblox client: a sphere's
/// shell round the light, a pyramid beside it and a bevelled block in the voxel next to it leave the light whole at Box
/// fidelity; at Default or Hull the block darkens as a Part of its box does, so the client goes by what the MeshPart
/// collides with: the lobby's foliage, all Box, holds nothing back), and wedges, which cover little where their slope cuts a voxel
/// ([`WEDGE_COVER`]).
///
/// Measured with our own automation tool (studio-automation, Studio 0.751, Technology Voxel, quality 21;
/// 3d-light/lane-voxel-parts): walls 0.6 thick at four places in their voxel, a plate at three heights, a ball, a cylinder and pairs of
/// half blocks 4 studs from a lamp: the light lost on the floor within 0.0024 to 0.0035 of the lamp's, as the cells without a part are.
struct LocalFiller {
	filler: Filler,
	lo: Vec3A,
	hi: Vec3A,
	/// Half-voxel (2 studs) projected onto each local axis of the box, for OBB-vs-voxel-AABB culling
	voxel_proj: Vec3A,
	/// A wedge's shape, which covers less than its box
	slope: Option<Shape>,
	/// Hash of this filler's exact geometry and opacity, for per-light visibility caching
	hash: u64,
}

/// What a voxel cut by a wedge's slope is covered along every axis, of what the wedge's box covers: 0.32, 0.30 and 0.30 along X, Y and Z for a
/// 4-stud WedgePart filling its voxel, 0.28, 0.30 and 0.30 for the same turned by 90 degrees (3d-light/lane-voxel-parts). A voxel
/// wholly under the slope counts as the box's and one wholly over it as empty, and a CornerWedgePart as a wedge: not measured.
const WEDGE_COVER: f32 = 0.3;

/// How many columns a turned box's cover of a voxel is taken at ([`LocalFiller::turned_share`]), and the step between them in the
/// Fibonacci lattice they stand in: an edge along either side of the voxel passes them one by one, so the cover changes by a
/// hundredth at a time as a part turns.
const COLUMNS: usize = 89;
const COLUMN_STEP: usize = 55;

/// Whether `u`, in a part's box (each coordinate in -1..1 spans the part), lies under the slope of a wedge.
fn under_slope(shape: Shape, u: Vec3A) -> bool {
	match shape {
		// full height at +Z, the slope down to the front (-Z) edge
		Shape::Wedge => u.y <= u.z,
		// the apex above the +X, -Z corner
		Shape::CornerWedge => u.y <= u.x && u.y <= -u.z,
		_ => true,
	}
}

impl LocalFiller {
	fn new(filler: Filler, slope: Option<Shape>, hash: u64) -> Self {
		let (lo, hi) = (filler.center - filler.extent, filler.center + filler.extent);
		let turned = filler.inverse.abs();
		let voxel_proj = (turned.x_axis + turned.y_axis + turned.z_axis) * (VOXEL * 0.5);
		LocalFiller { filler, lo, hi, voxel_proj, slope, hash }
	}

	/// Per axis, the share of the voxel from `at` (its least corner) the part covers across it ([`LocalFiller`]), opaque;
	/// None where it does not reach into the voxel.
	fn share(&self, at: Vec3A) -> Option<[f32; 3]> {
		let share = self.box_share(at)?;
		let Some(shape) = self.slope else {
			return Some(share);
		};
		// which of the voxel's corners, brought onto the box, lie under the slope (a little inside the voxel: a slope that only
		// touches it cuts nothing)
		const INSET: f32 = 0.01;
		let under = (0..8u32)
			.filter(|corner| {
				let corner = at + INSET + Vec3A::new((corner & 1) as f32, (corner >> 1 & 1) as f32, (corner >> 2) as f32) * (VOXEL - 2.0 * INSET);
				let local = (self.filler.inverse * (corner - self.filler.center) / self.filler.half).clamp(Vec3A::NEG_ONE, Vec3A::ONE);
				under_slope(shape, local)
			})
			.count();
		match under {
			0 => None,
			8 => Some(share),
			_ => Some(share.map(|share| share * WEDGE_COVER)),
		}
	}

	/// [`LocalFiller::share`] of the part's box.
	fn box_share(&self, at: Vec3A) -> Option<[f32; 3]> {
		let filler = &self.filler;
		if filler.aligned {
			let inside = self.hi.min(at + VOXEL) - self.lo.max(at);
			if inside.min_element() <= 1e-3 {
				return None;
			}
			let deep = inside / (self.hi - self.lo).min(Vec3A::splat(VOXEL));
			let side = (inside / VOXEL).min(Vec3A::ONE);
			return Some([deep.x * side.y * side.z, side.x * deep.y * side.z, side.x * side.y * deep.z]);
		}
		let middle = (filler.inverse * (at + Vec3A::splat(VOXEL * 0.5) - filler.center)).abs();
		let margin = (at.abs().max_element().max(filler.center.abs().max_element()) * 1e-5).max(1e-3);
		if (middle - filler.half - self.voxel_proj).max_element() > margin {
			return None;
		}
		if (middle + self.voxel_proj + Vec3A::splat(margin) - filler.half).max_element() < 0.0 {
			return Some([1.0; 3]);
		}
		let share = self.turned_share(at);
		(share != [0.0; 3]).then_some(share)
	}

	/// [`LocalFiller::box_share`] of a turned box, column by column: how much of each column's run through the box lies in the
	/// voxel.
	fn turned_share(&self, at: Vec3A) -> [f32; 3] {
		let (inverse, half) = (self.filler.inverse, self.filler.half);
		let step = VOXEL / COLUMNS as f32;
		std::array::from_fn(|axis| {
			let along = inverse.col(axis);
			let mut covered = 0.0f32;
			for column in 0..COLUMNS {
				let mut from = at;
				from[(axis + 1) % 3] += (column as f32 + 0.5) * step;
				from[(axis + 2) % 3] += ((column * COLUMN_STEP % COLUMNS) as f32 + 0.5) * step;
				let from = inverse * (from - self.filler.center);
				let (mut enters, mut leaves) = (f32::NEG_INFINITY, f32::INFINITY);
				for side in 0..3 {
					if along[side].abs() < 1e-6 {
						if from[side].abs() > half[side] {
							leaves = f32::NEG_INFINITY;
						}
						continue;
					}
					let (a, b) = ((-half[side] - from[side]) / along[side], (half[side] - from[side]) / along[side]);
					enters = enters.max(a.min(b));
					leaves = leaves.min(a.max(b));
				}
				let inside = leaves.min(VOXEL) - enters.max(0.0);
				if inside > 0.0 {
					covered += inside / (leaves - enters).min(VOXEL);
				}
			}
			covered / COLUMNS as f32
		})
	}
}

/// Coarse 2D X-Z spatial grid indexing [`LocalFiller`]s so each light visits only the fillers whose
/// world AABB can overlap its voxel box.
struct LocalGrid {
	origin: [f32; 2],
	dims: [usize; 2],
	inv_cell: f32,
	starts: Vec<u32>,
	indices: Vec<u32>,
	/// Fillers spanning too many cells or lying outside the clamped grid (and all fillers for small scenes)
	overflow: Vec<u32>,
}

const LOCAL_GRID_CELL: f32 = 32.0;
const LOCAL_GRID_MAX_SIDE: usize = 128;
const LOCAL_GRID_MAX_CELLS_PER_FILLER: usize = 16;

impl LocalGrid {
	fn build(fillers: &[LocalFiller]) -> Self {
		if fillers.len() <= 32 {
			return Self {
				origin: [0.0; 2],
				dims: [0, 0],
				inv_cell: 0.0,
				starts: Vec::new(),
				indices: Vec::new(),
				overflow: (0..fillers.len() as u32).collect(),
			};
		}
		// Compute bounds from compact fillers (ignoring huge baseplates/skyboxes that span > 256 studs)
		// so one giant floor does not blow out the grid resolution for normal parts.
		let (mut lo_x, mut hi_x) = (f32::INFINITY, f32::NEG_INFINITY);
		let (mut lo_z, mut hi_z) = (f32::INFINITY, f32::NEG_INFINITY);
		for lf in fillers {
			let sx = lf.hi.x - lf.lo.x;
			let sz = lf.hi.z - lf.lo.z;
			if sx <= LOCAL_GRID_CELL * 8.0 && sz <= LOCAL_GRID_CELL * 8.0 && lf.lo.x.abs() < 1e6 && lf.lo.z.abs() < 1e6 {
				lo_x = lo_x.min(lf.lo.x);
				hi_x = hi_x.max(lf.hi.x);
				lo_z = lo_z.min(lf.lo.z);
				hi_z = hi_z.max(lf.hi.z);
			}
		}
		if !lo_x.is_finite() || !lo_z.is_finite() {
			return Self {
				origin: [0.0; 2],
				dims: [0, 0],
				inv_cell: 0.0,
				starts: Vec::new(),
				indices: Vec::new(),
				overflow: (0..fillers.len() as u32).collect(),
			};
		}
		let span_x = (hi_x - lo_x).max(LOCAL_GRID_CELL);
		let span_z = (hi_z - lo_z).max(LOCAL_GRID_CELL);
		let cell = LOCAL_GRID_CELL.max(span_x / LOCAL_GRID_MAX_SIDE as f32).max(span_z / LOCAL_GRID_MAX_SIDE as f32);
		let inv_cell = 1.0 / cell;
		let ox = (lo_x * inv_cell).floor() * cell;
		let oz = (lo_z * inv_cell).floor() * cell;
		let nx = (((hi_x - ox) * inv_cell).floor() as usize + 1).clamp(1, LOCAL_GRID_MAX_SIDE);
		let nz = (((hi_z - oz) * inv_cell).floor() as usize + 1).clamp(1, LOCAL_GRID_MAX_SIDE);
		let cell_range = |lf: &LocalFiller| -> Option<(usize, usize, usize, usize)> {
			let x0f = ((lf.lo.x - ox) * inv_cell).floor();
			let x1f = ((lf.hi.x - ox) * inv_cell).floor();
			let z0f = ((lf.lo.z - oz) * inv_cell).floor();
			let z1f = ((lf.hi.z - oz) * inv_cell).floor();
			if x0f < 0.0 || z0f < 0.0 || x1f >= nx as f32 || z1f >= nz as f32 {
				return None;
			}
			let (x0, x1, z0, z1) = (x0f as usize, x1f as usize, z0f as usize, z1f as usize);
			let count = (x1 - x0 + 1).saturating_mul(z1 - z0 + 1);
			(count <= LOCAL_GRID_MAX_CELLS_PER_FILLER).then_some((x0, x1, z0, z1))
		};
		let mut starts = vec![0u32; nx * nz + 1];
		let mut overflow = Vec::new();
		for (idx, lf) in fillers.iter().enumerate() {
			if let Some((x0, x1, z0, z1)) = cell_range(lf) {
				for cz in z0..=z1 {
					let base = cz * nx;
					for cx in x0..=x1 {
						starts[base + cx + 1] += 1;
					}
				}
			} else {
				overflow.push(idx as u32);
			}
		}
		for i in 1..starts.len() {
			starts[i] += starts[i - 1];
		}
		let mut next = starts.clone();
		let mut indices = vec![0u32; *starts.last().unwrap() as usize];
		for (idx, lf) in fillers.iter().enumerate() {
			if let Some((x0, x1, z0, z1)) = cell_range(lf) {
				for cz in z0..=z1 {
					let base = cz * nx;
					for cx in x0..=x1 {
						let cell_idx = base + cx;
						indices[next[cell_idx] as usize] = idx as u32;
						next[cell_idx] += 1;
					}
				}
			}
		}
		Self { origin: [ox, oz], dims: [nx, nz], inv_cell, starts, indices, overflow }
	}
}

pub(super) struct LocalFillers {
	fillers: Vec<LocalFiller>,
	grid: LocalGrid,
}

impl LocalFillers {
	pub(super) fn new(scene: &Scene) -> Self {
		use std::hash::{Hash, Hasher};
		let mut boxes: Vec<(&Part, (Vec3, Vec3A))> = Vec::with_capacity(scene.parts.len());
		// (a MeshPart that collides as its box, CollisionFidelity Box, holds nothing back)
		for part in scene.parts.iter().map(|part| &**part).filter(|part| is_local_filler(part)) {
			match &part.geometry {
				Geometry::Collision { mesh, key, .. } if part.class == "Terrain" => {
					for &(low, high) in kept_terrain_boxes(*key, mesh, part.cframe.translation.into()).iter() {
						let center = part.cframe.transform_point3((low + high) * 0.5);
						boxes.push((part, ((high - low).max(Vec3::splat(0.01)), center.into())));
					}
				}
				_ => boxes.push((part, filled_box(part))),
			}
		}
		let fillers: Vec<LocalFiller> = boxes
			.into_iter()
			.map(|(part, filled)| {
				let filler = Filler::filling(part, Fill::Box, filled);
				let mut hasher = std::collections::hash_map::DefaultHasher::new();
				for value in [filler.center.to_array(), filler.half.to_array(), filler.inverse.x_axis.to_array(), filler.inverse.y_axis.to_array(), filler.inverse.z_axis.to_array()].iter().flatten().chain([&filler.opacity]) {
					value.to_bits().hash(&mut hasher);
				}
				let slope = match part.geometry {
					Geometry::Wedge => Some(Shape::Wedge),
					Geometry::CornerWedge => Some(Shape::CornerWedge),
					_ => None,
				};
				slope.map(|shape| shape as u8).hash(&mut hasher);
				LocalFiller::new(filler, slope, hasher.finish())
			})
			.collect();
		let grid = LocalGrid::build(&fillers);
		LocalFillers { fillers, grid }
	}

	pub(super) fn is_empty(&self) -> bool {
		self.fillers.is_empty()
	}

	/// Indices of fillers whose world AABB can overlap the voxel box `[min, min + dims * VOXEL]`,
	/// sorted in ascending original filler order without duplicates.
	pub(super) fn query(&self, min: Vec3, dims: [usize; 3]) -> Vec<u32> {
		let max = min + Vec3::new(dims[0] as f32, dims[1] as f32, dims[2] as f32) * VOXEL;
		let overlaps = |lf: &LocalFiller| lf.hi.x >= min.x && lf.lo.x <= max.x && lf.hi.y >= min.y && lf.lo.y <= max.y && lf.hi.z >= min.z && lf.lo.z <= max.z;
		let mut out = Vec::new();
		for &idx in &self.grid.overflow {
			if overlaps(&self.fillers[idx as usize]) {
				out.push(idx);
			}
		}
		let [nx, nz] = self.grid.dims;
		if nx > 0 && nz > 0 {
			let [ox, oz] = self.grid.origin;
			let inv = self.grid.inv_cell;
			let x0f = ((min.x - ox) * inv).floor();
			let x1f = ((max.x - ox) * inv).floor();
			let z0f = ((min.z - oz) * inv).floor();
			let z1f = ((max.z - oz) * inv).floor();
			if x1f >= 0.0 && z1f >= 0.0 && x0f < nx as f32 && z0f < nz as f32 {
				let x0 = x0f.max(0.0) as usize;
				let x1 = (x1f as usize).min(nx - 1);
				let z0 = z0f.max(0.0) as usize;
				let z1 = (z1f as usize).min(nz - 1);
				for cz in z0..=z1 {
					let base = cz * nx;
					for cx in x0..=x1 {
						let cell = base + cx;
						let start = self.grid.starts[cell] as usize;
						let end = self.grid.starts[cell + 1] as usize;
						for &idx in &self.grid.indices[start..end] {
							if overlaps(&self.fillers[idx as usize]) {
								out.push(idx);
							}
						}
					}
				}
			}
		}
		out.sort_unstable();
		out.dedup();
		out
	}

	/// Per-light visibility cache key: hashes only the light's position, range and the fillers that
	/// overlap its voxel box, so moving parts elsewhere do not invalidate unaffected lights.
	pub(super) fn light_key(&self, candidates: &[u32], position: Vec3, range: f32) -> u64 {
		use std::hash::{Hash, Hasher};
		let mut hasher = std::collections::hash_map::DefaultHasher::new();
		(position.to_array().map(f32::to_bits), range.to_bits(), candidates.len()).hash(&mut hasher);
		for &idx in candidates {
			self.fillers[idx as usize].hash.hash(&mut hasher);
		}
		hasher.finish()
	}

	/// Per axis (X, Y, Z), the share of its cross-section across that axis the parts cover ([`LocalFiller`]) of each of the
	/// voxels from `min` (a multiple of the voxel), `dims` along X, Y and Z, index x + nx (z + nz y), for those whose
	/// middle lies within `radius` of `centre` (the others 0); None where they cover none of those.
	pub(super) fn cover(&self, candidates: &[u32], min: Vec3, dims: [usize; 3], centre: Vec3, radius: f32) -> Option<[Vec<f32>; 3]> {
		let [nx, ny, nz] = dims;
		let mut cover: Option<[Vec<f32>; 3]> = None;
		let to_middle = Vec3A::from(min) + VOXEL * 0.5 - Vec3A::from(centre);
		for &idx in candidates {
			let local = &self.fillers[idx as usize];
			let Some((first, last)) = reach(&local.filler, min, dims) else {
				continue;
			};
			for y in first[1]..=last[1] {
				for z in first[2]..=last[2] {
					for x in first[0]..=last[0] {
						let from_min = Vec3A::new(x as f32, y as f32, z as f32) * VOXEL;
						if (from_min + to_middle).length_squared() > radius * radius {
							continue;
						}
						let Some(share) = local.share(Vec3A::from(min) + from_min) else {
							continue;
						};
						let cover = cover.get_or_insert_with(|| std::array::from_fn(|_| vec![0.0; nx * ny * nz]));
						for (axis, share) in cover.iter_mut().zip(share) {
							let covered = &mut axis[x + nx * (z + nz * y)];
							*covered = (*covered + share * local.filler.opacity).min(1.0);
						}
					}
				}
			}
		}
		cover
	}
}

/// The scene's grid, carrying the sun while it is up ([`grid_sun`]).
pub fn build(scene: &Scene) -> Option<LightGrid> {
	build_from(scene, None, false, grid_sun(scene)).map(|state| LightGrid { origin: state.origin, dims: state.dims, values: state.values, sun: state.sun })
}

/// The direction the grid's sun light comes from while the sun or moon is up; `None` otherwise and in a
/// ViewportFrame's world. A view reads it where its shadow maps do not reach: past their reach from the camera at
/// every graphics quality level (the client's `voxsun` from 900 studs up is the same at levels 3-21), everywhere at
/// a level without them or under `RObjectNoSunShadowMaps` (crate::quality, render::view_sun_cascades).
pub fn grid_sun(scene: &Scene) -> Option<Vec3> {
	let environment = &scene.environment;
	if environment.viewport.is_some() {
		return None;
	}
	let direct = super::environment::direct_light(environment.clock_time, environment.geographic_latitude, environment.environment_diffuse_scale);
	(direct.direction.y > 0.0 && direct.strength.max_element() > 0.0).then_some(direct.direction)
}

/// What a build keeps for the next one's update: each filler's key and voxels, the voxels'
/// transmissions and the light entering every layer, and what the sun's light was propagated with.
struct Detail {
	keys: Vec<u8>,
	ranges: Vec<std::ops::Range<usize>>,
	filled: Vec<Vec<(u32, f32)>>,
	transmission: Vec<f32>,
	entering: Vec<u8>,
	/// The sun the state's `sun` was propagated from
	sun_from: Option<Vec3>,
	/// What lets the sun's light be propagated again only where it can change ([`propagate_sun_again`])
	sun: Option<SunDetail>,
}

/// What the sun's light was propagated with: each voxel's light (as the transmissions' layout), what each voxel lets through of this
/// sun's, and what covers it.
struct SunDetail {
	light: Vec<f32>,
	transmission: Vec<f32>,
	cover: SunCover,
}

/// Which of a grid's voxels may hold other values than the grid it was updated from ([`GridState::change`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Change {
	/// Built anew, from no grid.
	Anew,
	/// Those within the box from `min` to `max` (voxels along X, Y and Z, `max` excluded): none when it is empty.
	Within { min: [usize; 3], max: [usize; 3] },
}

impl Change {
	const NONE: Change = Change::Within { min: [usize::MAX; 3], max: [0; 3] };

	/// No voxel's values changed.
	pub fn none(&self) -> bool {
		matches!(self, Change::Within { min, max } if (0..3).any(|axis| min[axis] >= max[axis]))
	}

	fn add(&mut self, x: usize, y: usize, z: usize) {
		if let Change::Within { min, max } = self {
			for (axis, at) in [x, y, z].into_iter().enumerate() {
				min[axis] = min[axis].min(at);
				max[axis] = max[axis].max(at + 1);
			}
		}
	}

	fn whole(dims: [usize; 3]) -> Change {
		Change::Within { min: [0; 3], max: dims }
	}
}

/// Live uploads use one tight box per occupied tile. Two distant changes
/// must not force a write of all the unchanged texels between them.
#[derive(Default)]
pub(super) struct Patches {
	pub boxes: std::collections::HashMap<[usize; 3], Change, foldhash::fast::RandomState>,
	pub writes: usize,
}

trait RecordChange {
	fn add(&mut self, x: usize, y: usize, z: usize);
}

impl RecordChange for Change {
	fn add(&mut self, x: usize, y: usize, z: usize) {
		Change::add(self, x, y, z);
	}
}

struct Changes<'a> {
	overall: Change,
	patches: Option<&'a mut Patches>,
}

impl Changes<'_> {
	fn whole(&mut self, dims: [usize; 3]) {
		self.overall = Change::whole(dims);
		if let Some(patches) = &mut self.patches {
			patches.boxes.clear();
		}
	}
}

impl RecordChange for Changes<'_> {
	fn add(&mut self, x: usize, y: usize, z: usize) {
		self.overall.add(x, y, z);
		if let Some(patches) = &mut self.patches {
			const TILE: usize = 32;
			let tile = [x / TILE, y / TILE, z / TILE];
			patches.boxes.entry(tile).or_insert(Change::NONE).add(x, y, z);
			patches.writes += 1;
		}
	}
}

/// A built grid, with what its next update needs when it was asked to keep that.
pub struct GridState {
	pub origin: Vec3,
	pub dims: [usize; 3],
	/// [`Place::sky_layers`] and [`Place::sun_apart`]
	sky_layers: usize,
	sun_apart: bool,
	/// Its visibility per voxel, as [`LightGrid::values`]
	pub values: Vec<u8>,
	/// The sun's light per voxel, as [`LightGrid::sun`]
	pub sun: Option<Vec<u8>>,
	/// Where its values differ from those of the grid it was updated from
	pub change: Change,
	fillers: usize,
	detail: Option<Detail>,
}

impl GridState {
	pub(super) fn check(&self, scene: &Scene, sun: Option<Vec3>, light_box: Option<LightBox>) {
		let fresh = build_in(scene, None, true, sun, light_box).expect("live grid without fillers");
		assert_eq!(self.place(), fresh.place());
		assert_eq!(Some(self.place()), place_in(scene, light_box, sun.is_some()));
		assert!(self.values == fresh.values, "sky bytes differ");
		assert!(self.sun == fresh.sun, "sun bytes differ");
		let detail = self.detail.as_ref().unwrap();
		let expected = fresh.detail.as_ref().unwrap();
		assert!(same_bits(&detail.transmission, &expected.transmission), "transmission differs");
		assert!(detail.entering == expected.entering, "entering light differs");
		assert_eq!(detail.sun_from, expected.sun_from);
		if let Some(reference) = &expected.sun {
			let actual = detail.sun.as_ref().unwrap();
			assert!(same_bits(&actual.light, &reference.light), "sun light differs");
			assert!(same_bits(&actual.transmission, &reference.transmission), "sun transmission differs");
			assert!(actual.cover.sides == reference.cover.sides, "sun cover differs");
		}
	}

	/// Where it lies ([`place_in`] of its scene, box and sun).
	pub fn place(&self) -> Place {
		Place { origin: self.origin, dims: self.dims, sky_layers: self.sky_layers, sun_apart: self.sun_apart }
	}

	pub fn fillers(&self) -> usize {
		self.fillers
	}

	pub fn kept(&self) -> bool {
		self.detail.is_some()
	}

	/// Lets go of what only an update reads.
	pub fn forget(&mut self) {
		self.detail = None;
		self.values = Vec::new();
		self.sun = None;
	}

	/// Lets go of what only propagates the sun's light again where it changed (the next update propagates it anew
	/// where any of its transmissions changed); whether there was any.
	pub fn forget_sun(&mut self) -> bool {
		self.detail.as_mut().and_then(|detail| detail.sun.take()).is_some()
	}

	pub fn bytes(&self) -> u64 {
		let detail = self.detail.as_ref().map_or(0, |detail| {
			let sun = detail.sun.as_ref().map_or(0, |sun| (sun.light.len() + sun.transmission.len()) * 4 + sun.cover.bytes());
			detail.keys.len() + detail.ranges.len() * 16 + detail.filled.iter().map(|voxels| voxels.len() * 8 + 24).sum::<usize>() + detail.transmission.len() * 4 + detail.entering.len() + sun
		});
		(self.values.len() + self.sun.as_ref().map_or(0, Vec::len) + detail) as u64
	}
}

/// The scene's grid, carrying `sun`'s light if given ([`grid_sun`]; only a view that sees past its sun shadow maps
/// reads it, render::grid_sun_for). From `previous` (a state kept from a scene with as many fillers in the same
/// grid) only the voxels the changed fillers filled or fill now are combined again, and the light below them
/// propagated again; otherwise it is built anew. `keep` keeps what the next update needs.
pub fn build_from(scene: &Scene, previous: Option<GridState>, keep: bool, sun: Option<Vec3>) -> Option<GridState> {
	build_in(scene, previous, keep, sun, None)
}

/// [`build_from`], the grid cut to a view's box: none where no filler reaches into it.
pub fn build_in(scene: &Scene, previous: Option<GridState>, keep: bool, sun: Option<Vec3>, light_box: Option<LightBox>) -> Option<GridState> {
	build_grid(scene, previous, keep, sun, light_box, None)
}

pub(super) fn build_live(scene: &Scene, previous: Option<GridState>, sun: Option<Vec3>, light_box: Option<LightBox>, patches: &mut Patches) -> Option<GridState> {
	build_grid(scene, previous, true, sun, light_box, Some(patches))
}

fn build_grid(scene: &Scene, previous: Option<GridState>, keep: bool, sun: Option<Vec3>, light_box: Option<LightBox>, patches: Option<&mut Patches>) -> Option<GridState> {
	let need_keys = keep || previous.as_ref().is_some_and(|p| p.detail.is_some());
	let mut keys = Vec::new();
	let mut ranges = Vec::new();
	let capacity = if patches.is_some() { previous.as_ref().map_or(0, GridState::fillers) } else { scene.parts.len() };
	let mut fillers = Vec::with_capacity(capacity);
	for part in &scene.parts {
		if let Some(fill) = fill(part) {
			if need_keys {
				let start = keys.len();
				encode(part, fill, &mut keys);
				ranges.push(start..keys.len());
			}
			fillers.push(Filler::new(part, fill));
		}
	}
	let Place { origin: min, dims, sky_layers, sun_apart } = place(fillers.iter().map(|filler| (filler.center, filler.extent)), light_box, sun.is_some())?;
	// (a kept grid of the same size moved elsewhere: what it propagated is this one's where its transmissions are)
	let mut same_size = None;
	if let Some(GridState { origin, dims: kept_dims, sky_layers: kept_layers, values, sun: kept_sun, detail: Some(detail), .. }) = previous
		&& kept_dims == dims
		&& kept_layers == sky_layers
	{
		if origin == min && (patches.is_some() || detail.ranges.len() == ranges.len()) {
			if let Some(state) = update(&fillers, (&keys, &ranges), (min, dims, sky_layers), (values, kept_sun), detail, keep, sun, patches) {
				return Some(GridState { sun_apart, ..state });
			}
		} else if patches.is_none() {
			same_size = Some(Propagated { values, sun: kept_sun, detail, floors: chunk_floors(origin, kept_dims, sky_layers) });
		}
	}
	Some(GridState { sun_apart, ..full(&fillers, (keys, ranges), (min, dims, sky_layers), keep, sun, same_size) })
}

/// How far a grid of `dims` voxels reaches, in studs.
pub fn size(dims: [usize; 3]) -> Vec3 {
	Vec3::from(dims.map(|voxels| voxels as f32)) * VOXEL
}

/// Where the scene's grid lies ([`place`]).
pub fn place_in(scene: &Scene, light_box: Option<LightBox>, sun: bool) -> Option<Place> {
	// (gathered once: they are gone over for the box and for the sun's chunks)
	let filled = |part: &Arc<Part>| {
		let fill = fill(part)?;
		let hulls = if matches!(fill, Fill::Hulls) { hulls(part) } else { Vec::new() };
		(!matches!(fill, Fill::Hulls) || !hulls.is_empty()).then(|| filled_bounds(part, fill, &hulls))
	};
	place(scene.parts.iter().filter_map(filled).collect::<Vec<_>>().into_iter(), light_box, sun)
}

/// Where a grid lies ([`place`]).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Place {
	/// Its minimum corner.
	pub origin: Vec3,
	/// Its voxels along X, Y and Z.
	pub dims: [usize; 3],
	/// How many of its layers lie under the top of the view's box, where the sky's light starts: all of them without one.
	pub sky_layers: usize,
	/// The chunks the sun is kept in lie apart from the view's box: the grid holds the box alone.
	pub sun_apart: bool,
}

/// Where the grid of fillers with these boxes (their centres and half extents) lies: around those that reach into the view's
/// box, as far as it goes, and for a grid that carries the sun around those in the chunks the sun is kept in too, where
/// those meet the box; none when none does.
fn place(fillers: impl Iterator<Item = (Vec3A, Vec3A)> + Clone, light_box: Option<LightBox>, sun: bool) -> Option<Place> {
	let around = |low: Vec3, high: Vec3| {
		let corners = fillers.clone().map(|(center, extent)| (Vec3::from(center - extent), Vec3::from(center + extent)));
		let (lo, hi) = corners.filter(|(lo, hi)| lo.cmplt(high).all() && hi.cmpgt(low).all()).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))?;
		// open voxels around ([`AROUND`]), two below and one above (the light entering it is the open sky's)
		let beside = (hi.y - lo.y).clamp(AROUND[0], AROUND[1]);
		let min = ((lo - Vec3::new(beside, 8.0, beside)) / VOXEL).floor() * VOXEL;
		let max = ((hi + Vec3::new(beside, 4.0, beside)) / VOXEL).ceil() * VOXEL;
		Some((min.max(low), max.min(high)))
	};
	if let Some(light_box) = light_box {
		let (low, high) = light_box.corners();
		let top = high.y;
		let sky = around(low, high);
		let (low, high) = light_box.sun_corners();
		let lit = if sun { around(low, high) } else { None };
		let (mut low, mut high) = sky.or(lit)?;
		let mut sun_apart = false;
		if let (Some(_), Some((from, to))) = (sky, lit) {
			if from.cmple(high).all() && to.cmpge(low).all() {
				(low, high) = (low.min(from), high.max(to));
			} else {
				sun_apart = true;
			}
		}
		let layers = |from: f32, to: f32| ((to - from) / VOXEL) as usize;
		// (at least a voxel along each axis: from about 3e8 studs on a float cannot hold the few voxels of a small part)
		let dims = [layers(low.x, high.x), layers(low.y, high.y), layers(low.z, high.z)].map(|voxels| voxels.max(1));
		return Some(Place { origin: low, dims, sky_layers: layers(low.y, top.max(low.y)).min(dims[1]), sun_apart });
	}
	let (mut min, mut max) = around(Vec3::splat(f32::NEG_INFINITY), Vec3::splat(f32::INFINITY))?;
	let limits = Vec3::new(MAX_XZ as f32, MAX_Y as f32, MAX_XZ as f32) * VOXEL;
	for axis in 0..3 {
		if max[axis] - min[axis] > limits[axis] {
			let middle = ((min[axis] + max[axis]) * 0.5 / VOXEL).round() * VOXEL;
			// keep the top (where the light enters) when cutting vertically
			if axis == 1 {
				min[axis] = max[axis] - limits[axis];
			} else {
				min[axis] = middle - limits[axis] * 0.5;
				max[axis] = middle + limits[axis] * 0.5;
			}
		}
	}
	// (at least a voxel along each axis: past about 1e11 studs a float cannot hold the cut's span around the middle, and
	// the cut came out empty)
	let dims = [((max.x - min.x) / VOXEL) as usize, ((max.y - min.y) / VOXEL) as usize, ((max.z - min.z) / VOXEL) as usize].map(|n| n.max(1));
	Some(Place { origin: min, dims, sky_layers: dims[1], sun_apart: false })
}

/// A voxel's minimum corner (voxel x + nx (z + nz y)).
fn corner(voxel: usize, min: Vec3, [nx, _, nz]: [usize; 3]) -> Vec3A {
	let (x, rest) = (voxel % nx, voxel / nx);
	let (z, y) = (rest % nz, rest / nz);
	Vec3A::from(min) + Vec3A::new(x as f32, y as f32, z as f32) * VOXEL
}

/// The voxels a filler's world box reaches within the grid: the first and the last along X, Y and Z; none
/// where it lies outside.
fn reach(filler: &Filler, min: Vec3, [nx, ny, nz]: [usize; 3]) -> Option<([usize; 3], [usize; 3])> {
	let first = ((Vec3::from(filler.center - filler.extent) - min) / VOXEL).floor().max(Vec3::ZERO);
	let last = ((Vec3::from(filler.center + filler.extent) - min) / VOXEL).floor().min(Vec3::new((nx - 1) as f32, (ny - 1) as f32, (nz - 1) as f32));
	if first.x > last.x || first.y > last.y || first.z > last.z {
		return None;
	}
	Some(([first.x as usize, first.y as usize, first.z as usize], [last.x as usize, last.y as usize, last.z as usize]))
}

/// Which fillers can cover a voxel, by blocks of BLOCK voxels a side: those whose world box reaches the
/// block, in their order (a voxel a filler covers is one its box reaches: [`voxels`]). An update asked every
/// filler for each voxel it combined again ([`voxel_transmission`]): on a place of 30,000 parts two reads
/// of each part's list a voxel, for the handful that reach it.
struct Blocks {
	dims: [usize; 3],
	/// Each block's first number in `numbers` (and the end after the last block's)
	starts: Vec<u32>,
	numbers: Vec<u32>,
}

const BLOCK: usize = 4;

impl Blocks {
	fn new<T>(fillers: &[Filler], filled: &[Vec<T>], min: Vec3, dims: [usize; 3]) -> Self {
		let blocks = dims.map(|voxels| voxels.div_ceil(BLOCK));
		let reaches: Vec<Option<([usize; 3], [usize; 3])>> = fillers.iter().zip(filled).map(|(filler, filled)| if filled.is_empty() { None } else { reach(filler, min, dims) }).collect();
		let each = |first: [usize; 3], last: [usize; 3], visit: &mut dyn FnMut(usize)| {
			for y in first[1] / BLOCK..=last[1] / BLOCK {
				for z in first[2] / BLOCK..=last[2] / BLOCK {
					for x in first[0] / BLOCK..=last[0] / BLOCK {
						visit(x + blocks[0] * (z + blocks[2] * y));
					}
				}
			}
		};
		let mut starts = vec![0u32; blocks[0] * blocks[1] * blocks[2] + 1];
		for (first, last) in reaches.iter().flatten() {
			each(*first, *last, &mut |block| starts[block + 1] += 1);
		}
		for block in 1..starts.len() {
			starts[block] += starts[block - 1];
		}
		// (each block's numbers ascend: the fillers are placed in their order)
		let mut next = starts.clone();
		let mut numbers = vec![0u32; *starts.last().unwrap() as usize];
		for (number, reach) in reaches.iter().enumerate() {
			if let Some((first, last)) = reach {
				each(*first, *last, &mut |block| {
					numbers[next[block] as usize] = number as u32;
					next[block] += 1;
				});
			}
		}
		Self { dims, starts, numbers }
	}

	/// The fillers whose box reaches `voxel`'s block, ascending.
	fn near(&self, voxel: u32) -> &[u32] {
		let [nx, _, nz] = self.dims;
		let (x, rest) = (voxel as usize % nx, voxel as usize / nx);
		let (z, y) = (rest % nz, rest / nz);
		let blocks = self.dims.map(|voxels| voxels.div_ceil(BLOCK));
		let block = x / BLOCK + blocks[0] * (z / BLOCK + blocks[2] * (y / BLOCK));
		&self.numbers[self.starts[block] as usize..self.starts[block + 1] as usize]
	}
}

/// Cached per-cell coverage of one partial voxel of a leaning sheet so [`combine_full`]
/// never recomputes [`Slant::cells`] or [`Filler::sheet_share`].
#[derive(Clone, Copy)]
enum CachedCells {
	/// The footprint, and the side share, which is the larger
	Side([f32; CELLS * CELLS], f32),
	Cells([f32; CELLS * CELLS]),
}

/// What the single per-filler pass in [`full`] produces.
struct FillerBuild {
	sky: Vec<(u32, f32)>,
	/// Cached cells for partial sky voxels (`share < 1.0 - 1e-6`) of leaning sheets, in lockstep with
	/// the partial entries of `sky`. Empty for non-leaning fillers.
	sky_cache: Vec<CachedCells>,
}

/// Converts a world-space `[min_x, max_x, min_z, max_z]` box into an inclusive voxel range clamped to
/// `first..=last`, returning `None` when disjoint. Falls back to `first..=last` at extreme coordinates
/// where `f32` subtraction loses sub-voxel precision.
#[inline]
fn layer_xz_range(bounds: [f32; 4], min: Vec3, first: [usize; 3], last: [usize; 3]) -> Option<(usize, usize, usize, usize)> {
	if min.abs().max_element() >= 1e5 || bounds.iter().any(|v| !v.is_finite() || v.abs() >= 1e5) {
		return Some((first[0], last[0], first[2], last[2]));
	}
	let x0f = ((bounds[0] - min.x) / VOXEL - 1e-3).floor();
	let x1f = ((bounds[1] - min.x) / VOXEL + 1e-3).floor();
	let z0f = ((bounds[2] - min.z) / VOXEL - 1e-3).floor();
	let z1f = ((bounds[3] - min.z) / VOXEL + 1e-3).floor();
	if x1f < first[0] as f32 || x0f > last[0] as f32 || z1f < first[2] as f32 || z0f > last[2] as f32 {
		return None;
	}
	let x0 = (x0f.max(first[0] as f32) as usize).max(first[0]);
	let x1 = (x1f.min(last[0] as f32) as usize).min(last[0]);
	let z0 = (z0f.max(first[2] as f32) as usize).max(first[2]);
	let z1 = (z1f.min(last[2] as f32) as usize).min(last[2]);
	(x0 <= x1 && z0 <= z1).then_some((x0, x1, z0, z1))
}

/// The exact mean of a uniform `[value; CELLS * CELLS]` cell array, matching
/// `[value; CELLS * CELLS].iter().sum::<f32>() / (CELLS * CELLS) as f32` bit-for-bit.
#[inline]
fn uniform_share(value: f32) -> f32 {
	[value; CELLS * CELLS].iter().sum::<f32>() / (CELLS * CELLS) as f32
}

/// Computes a filler's sky voxels, and its cached cells for shared-voxel combining, in one pass.
fn build_filler(filler: &Filler, min: Vec3, dims: [usize; 3], sky_top: f32) -> FillerBuild {
	let [nx, _, nz] = dims;
	let is_slant = matches!(filler.fill, Fill::Box) && filler.slant.is_some();
	let mut sky = if is_slant { Vec::with_capacity(16) } else { Vec::new() };
	let mut sky_cache = if is_slant { Vec::with_capacity(16) } else { Vec::new() };
	let Some((first, last)) = reach(filler, min, dims) else {
		return FillerBuild { sky, sky_cache };
	};
	match filler.fill {
		Fill::Box if filler.slant.is_some() => {
			let slant = filler.slant.unwrap();
			let sheet = filler.sheet.unwrap();
			for y in first[1]..=last[1] {
				let corner_y = min.y + y as f32 * VOXEL;
				let slant_layer = slant.layer(corner_y);
				let sheet_layer = sheet.layer(corner_y, sky_top);
				if slant_layer.is_none() && sheet_layer.is_none() {
					continue;
				}
				// Tight XZ voxel bounds covering the union of the slant footprint and sheet middle line in this layer.
				let bounds = match (slant_layer, sheet_layer) {
					(Some(sl), Some(sh)) => [
						(sl.centre_x - sl.reach_x).min(sh.bounds[0]),
						(sl.centre_x + sl.reach_x).max(sh.bounds[1]),
						(sl.centre_z - sl.reach_z).min(sh.bounds[2]),
						(sl.centre_z + sl.reach_z).max(sh.bounds[3]),
					],
					(Some(sl), None) => [sl.centre_x - sl.reach_x, sl.centre_x + sl.reach_x, sl.centre_z - sl.reach_z, sl.centre_z + sl.reach_z],
					(None, Some(sh)) => sh.bounds,
					(None, None) => unreachable!(),
				};
				let Some((x0, x1, z0, z1)) = layer_xz_range(bounds, min, first, last) else {
					continue;
				};
				let sheet_cap = sheet_layer.map_or(0.0, |sh| sh.most);
				let y_off = nz * y;
				for z in z0..=z1 {
					let corner_z = min.z + z as f32 * VOXEL;
					let row_off = nx * (z + y_off);
					for x in x0..=x1 {
						let corner_x = min.x + x as f32 * VOXEL;
						let voxel = (x + row_off) as u32;
						let slant_hit = slant_layer.and_then(|sl| slant.cells_in_layer(sl, corner_x, corner_z));
						let geom_share = slant_hit.map_or(0.0, |(_, share)| share);
						let sky_sheet = match sheet_layer {
							Some(sh) if !(sheet_cap.is_finite() && geom_share >= sheet_cap) => sh.share(corner_x, corner_z),
							_ => 0.0,
						};
						let sky_uniform = sky_sheet > geom_share;
						let sky_share = if sky_uniform { uniform_share(sky_sheet) } else { geom_share };
						if sky_share > 0.0 {
							sky.push((voxel, sky_share));
							if sky_share < 1.0 - 1e-6 {
								sky_cache.push(if sky_uniform { CachedCells::Side(slant_hit.map_or([0.0; CELLS * CELLS], |(cells, _)| cells), sky_sheet) } else { CachedCells::Cells(slant_hit.unwrap().0) });
							}
						}
					}
				}
			}
		}
		Fill::Box if filler.aligned => {
			let (lo, hi) = (filler.center - filler.extent, filler.center + filler.extent);
			let cell = VOXEL / CELLS as f32;
			let overlap = |lo: f32, hi: f32, start: f32| (hi.min(start + cell) - lo.max(start)).clamp(0.0, cell) / cell;
			for y in first[1]..=last[1] {
				let corner_y = min.y + y as f32 * VOXEL;
				let inside = hi.y.min(corner_y + VOXEL) - lo.y.max(corner_y);
				let sheet_layer = filler.sheet.and_then(|s| s.layer(corner_y, sky_top));
				if inside <= 1e-3 && sheet_layer.is_none() {
					continue;
				}
				let sheet_cap = sheet_layer.map_or(0.0, |sh| sh.most);
				let deep = if inside > 1e-3 { filler.deep(inside, hi.y - lo.y) } else { 0.0 };
				let y_off = nz * y;
				for z in first[2]..=last[2] {
					let corner_z = min.z + z as f32 * VOXEL;
					let oz: [f32; CELLS] = if inside > 1e-3 { std::array::from_fn(|k| overlap(lo.z, hi.z, corner_z + k as f32 * cell)) } else { [0.0; CELLS] };
					let oz_any = oz[0] > 0.0 || oz[1] > 0.0 || oz[2] > 0.0 || oz[3] > 0.0;
					if !oz_any && sheet_layer.is_none() {
						continue;
					}
					let oz_full = deep == 1.0 && oz[0] == 1.0 && oz[1] == 1.0 && oz[2] == 1.0 && oz[3] == 1.0;
					let row_off = nx * (z + y_off);
					for x in first[0]..=last[0] {
						let corner_x = min.x + x as f32 * VOXEL;
						let voxel = (x + row_off) as u32;
						let geom_share = if oz_any {
							let ox: [f32; CELLS] = std::array::from_fn(|i| overlap(lo.x, hi.x, corner_x + i as f32 * cell));
							if oz_full && ox[0] == 1.0 && ox[1] == 1.0 && ox[2] == 1.0 && ox[3] == 1.0 {
								1.0
							} else {
								let mut sum = 0.0f32;
								for &zk in &oz {
									if zk == 0.0 {
										continue;
									}
									for &xi in &ox {
										sum += xi * zk * deep;
									}
								}
								sum / (CELLS * CELLS) as f32
							}
						} else {
							0.0
						};
						let sky_sheet = match sheet_layer {
							Some(sh) if !(sheet_cap.is_finite() && geom_share >= sheet_cap) => sh.share(corner_x, corner_z),
							_ => 0.0,
						};
						let sky_uniform = sky_sheet > geom_share;
						let sky_share = if sky_uniform { uniform_share(sky_sheet) } else { geom_share };
						if sky_share > 0.0 {
							sky.push((voxel, sky_share));
						}
					}
				}
			}
		}
		Fill::Box => {
			// Turned non-leaning block (may be a turned upright sheet): hoist `up` and OBB-vs-voxel-AABB reject/accept.
			let up = filler.inverse * Vec3A::Y;
			let abs_inv = filler.inverse.abs();
			let voxel_proj = (abs_inv.x_axis + abs_inv.y_axis + abs_inv.z_axis) * (VOXEL * 0.5);
			let center_max = filler.center.abs().max_element();
			let obb_ok = center_max < 1e5;
			for y in first[1]..=last[1] {
				let corner_y = min.y + y as f32 * VOXEL;
				let sheet_layer = filler.sheet.and_then(|s| s.layer(corner_y, sky_top));
				let sheet_cap = sheet_layer.map_or(0.0, |sh| sh.most);
				let y_off = nz * y;
				for z in first[2]..=last[2] {
					let corner_z = min.z + z as f32 * VOXEL;
					let row_off = nx * (z + y_off);
					for x in first[0]..=last[0] {
						let corner_x = min.x + x as f32 * VOXEL;
						let voxel = (x + row_off) as u32;
						let at = Vec3A::new(corner_x, corner_y, corner_z);
						let (geom_share, box_cells) = if obb_ok && at.abs().max_element() < 1e5 {
							let abs_c = (filler.inverse * (at + Vec3A::splat(VOXEL * 0.5) - filler.center)).abs();
							let margin = (at.abs().max_element().max(center_max) * 1e-4).max(1e-2);
							if (abs_c - filler.half - voxel_proj).max_element() > margin {
								(0.0, None)
							} else if (abs_c + voxel_proj + Vec3A::splat(margin) - filler.half).max_element() < 0.0 {
								(1.0, None)
							} else {
								let c = filler.turned_box_cells(at, up);
								(c.iter().sum::<f32>() / (CELLS * CELLS) as f32, Some(c))
							}
						} else {
							let c = filler.turned_box_cells(at, up);
							(c.iter().sum::<f32>() / (CELLS * CELLS) as f32, Some(c))
						};
						let sky_sheet = match sheet_layer {
							Some(sh) if !(sheet_cap.is_finite() && geom_share >= sheet_cap) => sh.share(corner_x, corner_z),
							_ => 0.0,
						};
						let sky_uniform = sky_sheet > geom_share;
						let sky_share = if sky_uniform { uniform_share(sky_sheet) } else { geom_share };
						if sky_share > 0.0 {
							sky.push((voxel, sky_share));
							if sky_share < 1.0 - 1e-6 {
								sky_cache.push(if sky_uniform { CachedCells::Side(box_cells.unwrap_or([0.0; CELLS * CELLS]), sky_sheet) } else { CachedCells::Cells(box_cells.unwrap()) });
							}
						}
					}
				}
			}
		}
		Fill::Hulls => {
			// (each piece over the voxels it reaches, added up over the box round them all)
			let span: [usize; 3] = std::array::from_fn(|axis| last[axis] + 1 - first[axis]);
			let mut shares = vec![0.0f32; span[0] * span[1] * span[2]];
			for hull in &filler.hulls {
				let (low, high) = hull.reach();
				let (low, high) = ((Vec3::from(low) - min) / VOXEL - 0.5, (Vec3::from(high) - min) / VOXEL - 0.5);
				let from: [usize; 3] = std::array::from_fn(|axis| (low[axis].floor().max(first[axis] as f32) as usize).min(last[axis] + 1));
				let to: [usize; 3] = std::array::from_fn(|axis| if high[axis] < first[axis] as f32 { 0 } else { (high[axis].ceil() as usize).min(last[axis]) + 1 });
				for y in from[1]..to[1] {
					for z in from[2]..to[2] {
						for x in from[0]..to[0] {
							let at = Vec3A::from(min) + Vec3A::new(x as f32, y as f32, z as f32) * VOXEL + Vec3A::splat(VOXEL * 0.5);
							shares[x - first[0] + span[0] * (z - first[2] + span[2] * (y - first[1]))] += hull.share(at);
						}
					}
				}
			}
			for (index, share) in shares.into_iter().enumerate().filter(|&(_, share)| share > 0.0) {
				let (x, rest) = (index % span[0], index / span[0]);
				let (z, y) = (rest % span[2], rest / span[2]);
				sky.push(((x + first[0] + nx * (z + first[2] + nz * (y + first[1]))) as u32, share));
			}
		}
		Fill::Shape(shape) => {
			let layer = |y: usize| {
				let mut layer = Vec::new();
				let y_off = nz * y;
				for z in first[2]..=last[2] {
					let row_off = nx * (z + y_off);
					for x in first[0]..=last[0] {
						let voxel = x + row_off;
						let share = filler.shape_share(shape, corner(voxel, min, dims));
						if share > 0.0 {
							layer.push((voxel as u32, share));
						}
					}
				}
				layer
			};
			// (one part over many voxels is a frame's whole wait: its layers side by side)
			let voxels: usize = (0..3).map(|axis| last[axis] + 1 - first[axis]).product();
			if voxels >= LAYERS_APART {
				sky = (first[1]..last[1] + 1).into_par_iter().map(layer).collect::<Vec<_>>().concat();
			} else {
				for y in first[1]..=last[1] {
					sky.append(&mut layer(y));
				}
			}
		}
	}
	FillerBuild { sky, sky_cache }
}

/// The voxels a filler covers (index x + nx (z + nz y), ascending) and the share of each, an upright sheet `top` of
/// its share in the voxel its top edge stands in ([`Filler::sheet_share`]).
fn voxels(filler: &Filler, min: Vec3, dims: [usize; 3], top: f32) -> Vec<(u32, f32)> {
	build_filler(filler, min, dims, top).sky
}

/// Several parts covering a voxel in part, combined per cell: what it lets through of the `left` that others covering it whole leave.
fn partial_cover(voxel: usize, left: f32, group: impl Iterator<Item = usize>, fillers: &[Filler], min: Vec3, dims: [usize; 3], top: f32) -> f32 {
	let mut cover = Cover::OPEN;
	for number in group {
		cover.part(&fillers[number], corner(voxel, min, dims), top);
	}
	cover.through(left)
}

/// What the parts sharing a voxel let through so far: of each stud of its cross-section seen from above (their union), and past
/// the upright sheets seen from the side, the share each covers of the voxel's side where that is the more. The voxel passes
/// the less of the two, as a sheet alone does. The scene board's two rooms say so (studio-automation sim-53d9d2c,
/// composite/room-* and lighting-style/room-Future-*: walls half a stud thick up to a roof in the same voxel): counted one on
/// top of the other, a wall's 0.35 over the half the roof leaves open, the lower half of the rooms had 0.8 of the daylight
/// Studio has there.
#[derive(Clone, Copy)]
struct Cover {
	cells: [f32; CELLS * CELLS],
	side: f32,
	/// What the pieces of MeshParts and unions, balls, cylinders and wedges fill of it, added up ([`Filler::added`]): on top of what the others cover seen from above, beside what
	/// they cover of its side (studio-automation ro-issues-1223/dense3 with-blocks: half a voxel of block and 13 of 32 of a MeshPart
	/// take 29 of 32, a quarter and 13 the 0.70 of the block's side).
	hulls: f32,
}

impl Cover {
	const OPEN: Cover = Cover { cells: [1.0; CELLS * CELLS], side: 1.0, hulls: 0.0 };

	#[inline]
	fn add(&mut self, footprint: &[f32; CELLS * CELLS], side: f32, opacity: f32) {
		for (cell, share) in self.cells.iter_mut().zip(footprint) {
			*cell *= 1.0 - (share * opacity).min(1.0);
		}
		self.side *= 1.0 - (side * opacity).min(1.0);
	}

	fn part(&mut self, filler: &Filler, corner: Vec3A, top: f32) {
		if let Some(share) = filler.added(corner) {
			self.hulls += share * filler.opacity;
			return;
		}
		let footprint = filler.footprint(corner);
		self.add(&footprint, filler.side(&footprint, corner, top), filler.opacity);
	}

	/// What the voxel lets through of the `left` that parts covering it whole leave (a half-transparent block and a half-transparent
	/// MeshPart in one voxel take 31 of 32 in a Roblox client: ro-issues-1223/dense3 with-blocks).
	#[inline]
	fn through(&self, left: f32) -> f32 {
		let seen = self.cells.iter().sum::<f32>() / (CELLS * CELLS) as f32;
		if self.hulls > 0.0 { (left * seen - hull_steps(self.hulls)).max(0.0).min(left * self.side) } else { left * seen.min(self.side) }
	}
}

/// Combines a shared partial voxel's fillers using cached cell arrays where available (avoiding
/// recomputing [`Slant::cells`] or [`Filler::sheet_share`]).
#[inline]
fn apply_cached(cover: &mut Cover, opacity: f32, cached: &CachedCells) {
	match cached {
		CachedCells::Side(footprint, side) => cover.add(footprint, *side, opacity),
		CachedCells::Cells(footprint) => cover.add(footprint, 0.0, opacity),
	}
}

fn partial_cover_cached(voxel: usize, left: f32, group: &[(u32, u32, f32, u32)], fillers: &[Filler], builds: &[FillerBuild], (min, dims): (Vec3, [usize; 3]), top: f32) -> f32 {
	let mut cover = Cover::OPEN;
	for &(_, number, _, cache_idx) in group {
		apply_partial_entry(&mut cover, voxel, number as usize, cache_idx, fillers, builds, min, dims, top);
	}
	cover.through(left)
}

/// A kept grid's propagated values and what made them, for a grid of its size built anew ([`full`]).
struct Propagated {
	values: Vec<u8>,
	sun: Option<Vec<u8>>,
	detail: Detail,
	/// Its chunk floors and sides ([`chunk_floors`]): its light holds only for a grid with the same
	floors: ChunkFloors,
}

fn full(fillers: &[Filler], (keys, ranges): (Vec<u8>, Vec<std::ops::Range<usize>>), (min, dims, sky_layers): (Vec3, [usize; 3], usize), keep: bool, sun: Option<Vec3>, earlier: Option<Propagated>) -> GridState {
	let [nx, ny, nz] = dims;
	let top = tune().sheet;
	let builds: Vec<FillerBuild> = if fillers.len() >= 128 {
		fillers.par_iter().with_min_len(64).map(|filler| build_filler(filler, min, dims, top)).collect()
	} else {
		fillers.iter().map(|filler| build_filler(filler, min, dims, top)).collect()
	};
	let transmission = combine_full(fillers, &builds, (min, dims), top);
	let cover = sun.map(|_| SunCover::new(fillers, min, dims));
	// the visibility and the sun's light are the propagation of the transmissions alone: a grid of this size whose
	// transmissions are these, bit for bit, propagated them already (a clip's grid moving with its fillers over open voxels)
	if keep
		&& let Some(Propagated { values, sun: kept_sun, detail, floors }) = earlier
		&& floors == chunk_floors(min, dims, sky_layers)
		&& detail.sun_from == sun
		&& cover.as_ref().is_none_or(|cover| kept_sun.is_some() && detail.sun.as_ref().is_some_and(|kept| kept.cover.sides == cover.sides))
		&& same_bits(&detail.transmission, &transmission)
	{
		let filled: Vec<Vec<(u32, f32)>> = builds.into_iter().map(|b| b.sky).collect();
		let sun_detail = detail.sun.zip(cover).map(|(kept, cover)| SunDetail { cover, ..kept });
		let detail = Detail { keys, ranges, filled, transmission, entering: detail.entering, sun_from: sun, sun: sun_detail };
		return GridState { origin: min, dims, sky_layers, sun_apart: false, values, sun: kept_sun, change: Change::NONE, fillers: fillers.len(), detail: Some(detail) };
	}
	let mut entering = keep.then(|| vec![0u8; nx * ny * nz]);
	let values = propagate(&transmission, dims, &chunk_floors(min, dims, sky_layers), entering.as_deref_mut());
	let (sun_values, sun_detail) = sun.zip(cover).map_or((None, None), |(sun, cover)| {
		let (values, detail) = sun_anew(cover, dims, sun, keep);
		(Some(values), detail)
	});
	let filled = keep.then(|| builds.into_iter().map(|build| build.sky).collect());
	let detail = filled.zip(entering).map(|(filled, entering)| Detail { keys, ranges, filled, transmission, entering, sun_from: sun, sun: sun_detail });
	GridState { origin: min, dims, sky_layers, sun_apart: false, values, sun: sun_values, change: Change::Anew, fillers: fillers.len(), detail }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_partial_entry(cover: &mut Cover, voxel: usize, number: usize, cache_idx: u32, fillers: &[Filler], builds: &[FillerBuild], min: Vec3, dims: [usize; 3], top: f32) {
	let filler = &fillers[number];
	if cache_idx != u32::MAX {
		apply_cached(cover, filler.opacity, &builds[number].sky_cache[cache_idx as usize]);
	} else {
		cover.part(filler, corner(voxel, min, dims), top);
	}
}

/// Grids up to this many voxels combine partial voxels directly in O(N) without sorting.
const DIRECT_COMBINE_MAX: usize = 524_288;

/// Combines all fillers into the sky's transmissions.
fn combine_full(fillers: &[Filler], builds: &[FillerBuild], (min, dims): (Vec3, [usize; 3]), sky_top: f32) -> Vec<f32> {
	let [nx, ny, nz] = dims;
	let count = nx * ny * nz;
	let mut transmission = vec![1.0f32; count];
	if count <= DIRECT_COMBINE_MAX {
		// Direct O(N) accumulation in ascending filler order (bit-identical to sorting by `(voxel, number)`).
		const MULTI_BIT: u32 = 0x8000_0000;
		let mut slot = vec![u32::MAX; count];
		let mut singles: Vec<(u32, u32, f32, u32)> = Vec::new();
		let mut multis: Vec<(u32, Cover)> = Vec::new();
		for (number, build) in builds.iter().enumerate() {
			let filler = &fillers[number];
			let has_cache = !build.sky_cache.is_empty();
			let mut cache_cursor = 0u32;
			for &(voxel, share) in &build.sky {
				let is_full = filler.closes(share);
				let cache_idx = if !is_full && has_cache {
					let c = cache_cursor;
					cache_cursor += 1;
					c
				} else {
					u32::MAX
				};
				let v = voxel as usize;
				if is_full {
					transmission[v] *= 1.0 - filler.opacity;
				} else {
					let s = slot[v];
					if s == u32::MAX {
						slot[v] = singles.len() as u32;
						singles.push((voxel, number as u32, share, cache_idx));
					} else if s < MULTI_BIT {
						let (_, n0, _, c0) = singles[s as usize];
						singles[s as usize].0 = u32::MAX;
						let mut cover = Cover::OPEN;
						apply_partial_entry(&mut cover, v, n0 as usize, c0, fillers, builds, min, dims, sky_top);
						apply_partial_entry(&mut cover, v, number, cache_idx, fillers, builds, min, dims, sky_top);
						slot[v] = MULTI_BIT | (multis.len() as u32);
						multis.push((voxel, cover));
					} else {
						apply_partial_entry(&mut multis[(s & !MULTI_BIT) as usize].1, v, number, cache_idx, fillers, builds, min, dims, sky_top);
					}
				}
			}
		}
		for &(voxel, number, share, _) in &singles {
			if voxel != u32::MAX {
				transmission[voxel as usize] = fillers[number as usize].alone(share, transmission[voxel as usize]);
			}
		}
		for (voxel, cover) in &multis {
			transmission[*voxel as usize] = cover.through(transmission[*voxel as usize]);
		}
		return transmission;
	}
	let mut partial: Vec<(u32, u32, f32, u32)> = Vec::new();
	for (number, build) in builds.iter().enumerate() {
		let filler = &fillers[number];
		let has_cache = !build.sky_cache.is_empty();
		let mut cache_cursor = 0u32;
		for &(voxel, share) in &build.sky {
			let is_full = filler.closes(share);
			let cache_idx = if !is_full && has_cache {
				let c = cache_cursor;
				cache_cursor += 1;
				c
			} else {
				u32::MAX
			};
			if is_full {
				transmission[voxel as usize] *= 1.0 - filler.opacity;
			} else {
				partial.push((voxel, number as u32, share, cache_idx));
			}
		}
	}
	if partial.len() >= 4096 {
		partial.par_sort_unstable_by_key(|&(voxel, number, _, _)| (voxel, number));
	} else {
		partial.sort_unstable_by_key(|&(voxel, number, _, _)| (voxel, number));
	}
	// Collect multi-filler partial groups so large batches can run in parallel across cores.
	let mut multi: Vec<(usize, usize)> = Vec::new();
	let mut start = 0usize;
	while start < partial.len() {
		let voxel = partial[start].0;
		let mut end = start + 1;
		while end < partial.len() && partial[end].0 == voxel {
			end += 1;
		}
		if end - start == 1 {
			let (_, number, share, _) = partial[start];
			transmission[voxel as usize] = fillers[number as usize].alone(share, transmission[voxel as usize]);
		} else {
			multi.push((start, end));
		}
		start = end;
	}
	if multi.len() >= 512 {
		let factors: Vec<(usize, f32)> = multi
			.par_iter()
			.with_min_len(128)
			.map(|&(s, e)| {
				let group = &partial[s..e];
				let voxel = group[0].0 as usize;
				(voxel, partial_cover_cached(voxel, transmission[voxel], group, fillers, builds, (min, dims), sky_top))
			})
			.collect();
		for (voxel, through) in factors {
			transmission[voxel] = through;
		}
	} else {
		for (s, e) in multi {
			let group = &partial[s..e];
			let voxel = group[0].0 as usize;
			transmission[voxel] = partial_cover_cached(voxel, transmission[voxel], group, fillers, builds, (min, dims), sky_top);
		}
	}
	transmission
}

/// What a part covers of a voxel for the sun, seen along X, Y and Z: the share of the voxel's side, in whole 255ths.
type Sides = [u8; 3];

/// What covers the grid's voxels for the sun.
///
/// The sky's light falls, and takes what a part covers of a voxel as one number; the sun's takes what it covers **towards the sun**.
/// Along each axis a part counts by the share of the voxel's side it covers, times how much of its depth along that axis lies in the
/// voxel, times 1 - Transparency, in whole 255ths (a box as the older lamps' voxels see it: [`LocalFiller`]); the parts in a voxel add up,
/// each axis to 255 at most. The voxel then takes each axis's cover times the sun's component along it off the light, whichever side
/// that passes on through ([`SunCover::through`]).
///
/// Measured with our own automation tool (studio-automation ro-surf-1223/suncover, Roblox 0.751, LightingStyle Soft without
/// PrioritizeLightingQuality): 45 pieces in a voxel each, 16 studs over a floor, whose light gives each voxel's. Under a sun overhead a wall
/// half a stud thick takes 31 of 255 whether it is 1, 2, 3 or 4 studs tall, half a roof 127, the two together 157, two half roofs one over
/// the other everything, a room's corner 93. Under two slanted suns the roof's edge with a wall under it, crossed walls, walls side by side
/// or across a voxel's border, windows, blocks. The floor under all 45 within 1.6, 2.1 and 3.1 of 255 (rms) under the three suns, where
/// one share per voxel (a sheet's whole side) was 14, 21 and 105 off; without a number fitted. On 72 walls and plates it was not made with
/// (ro-issues-1223/parts, two times of day) 1.9 levels, from 2.6 (rms), and on MeshParts and blocks under a slanted sun
/// (ro-issues-1223/unions3 sun-far) 1.0 to 5.9, from 1.9 to 13.1.
struct SunCover {
	/// Each filler's voxels, ascending ([`sun_voxels`]).
	filled: Vec<Vec<(u32, Sides)>>,
	/// Each voxel's covers by all of them together.
	sides: Vec<Sides>,
}

/// `sides` with one part's more.
#[inline]
fn covered(sides: Sides, more: Sides) -> Sides {
	std::array::from_fn(|axis| sides[axis].saturating_add(more[axis]))
}

impl SunCover {
	fn new(fillers: &[Filler], min: Vec3, dims: [usize; 3]) -> Self {
		let filled: Vec<Vec<(u32, Sides)>> = fillers.par_iter().with_min_len(64).map(|filler| sun_voxels(filler, min, dims)).collect();
		let mut sides = vec![[0u8; 3]; dims.iter().product()];
		for &(voxel, more) in filled.iter().flatten() {
			let sides = &mut sides[voxel as usize];
			*sides = covered(*sides, more);
		}
		SunCover { filled, sides }
	}

	/// What a voxel covered by some [`Sides`] lets through of the light of `sun`: 1 less each axis's cover times the sun's component
	/// along it, each product cut to a whole 255th.
	fn through(sun: Vec3) -> impl Fn(Sides) -> f32 {
		let takes = sun.abs().to_array().map(|part| -> [u16; 256] { std::array::from_fn(|side| (part * side as f32 + 1e-3) as u16) });
		move |sides| {
			let taken: u16 = takes.iter().zip(sides).map(|(takes, side)| takes[usize::from(side)]).sum();
			1.0 - f32::from(taken.min(255)) / 255.0
		}
	}

	/// The covers again after the `changed` fillers changed, `gone` the voxels that fillers no longer there covered: the voxels whose
	/// covers differ.
	fn update(&mut self, fillers: &[Filler], changed: &[usize], gone: Vec<u32>, (min, dims): (Vec3, [usize; 3]), live: bool) -> Vec<u32> {
		let build = |&number: &usize| sun_voxels(&fillers[number], min, dims);
		let fresh: Vec<Vec<(u32, Sides)>> = if live && changed.len() <= SERIAL_EDITS { changed.iter().map(build).collect() } else { changed.par_iter().map(build).collect() };
		let mut voxels = gone;
		for (&number, fresh) in changed.iter().zip(fresh) {
			let old = std::mem::replace(&mut self.filled[number], fresh);
			voxels.extend(old.iter().chain(&self.filled[number]).map(|&(voxel, _)| voxel));
		}
		voxels.sort_unstable();
		voxels.dedup();
		let filled = &self.filled;
		let together = |voxel: u32, near: &[u32]| {
			near.iter().fold([0u8; 3], |sides, &number| {
				let voxels = &filled[number as usize];
				voxels.binary_search_by_key(&voxel, |&(voxel, _)| voxel).map_or(sides, |at| covered(sides, voxels[at].1))
			})
		};
		let fresh: Vec<Sides> = if voxels.len() < 64 {
			let all: Vec<u32> = (0..fillers.len() as u32).collect();
			if live && fillers.len() <= SERIAL_FILLERS {
				voxels.iter().map(|&voxel| together(voxel, &all)).collect()
			} else {
				voxels.par_iter().map(|&voxel| together(voxel, &all)).collect()
			}
		} else {
			let blocks = Blocks::new(fillers, filled, min, dims);
			voxels.par_iter().map(|&voxel| together(voxel, blocks.near(voxel))).collect()
		};
		let mut fresh = fresh.into_iter();
		voxels.retain(|&voxel| {
			let (old, fresh) = (&mut self.sides[voxel as usize], fresh.next().unwrap());
			std::mem::replace(old, fresh) != fresh
		});
		voxels
	}

	fn bytes(&self) -> usize {
		self.sides.len() * 3 + self.filled.iter().map(|voxels| voxels.len() * 8 + 24).sum::<usize>()
	}
}

/// The voxels a filler covers for the sun, ascending, and what it covers of each ([`SunCover`]). A box as the older lamps' voxels see it
/// ([`LocalFiller::box_share`]); a ball, cylinder or wedge by the area it shows along each axis times how deep the voxel lies in it, as the
/// sky's takes that from above ([`Filler::shape_seen`]; not told apart from its sky's share by the one ball recorded under the sun); the
/// pieces of a collision shape by their share of the voxel along every axis.
fn sun_voxels(filler: &Filler, min: Vec3, dims: [usize; 3]) -> Vec<(u32, Sides)> {
	// (a share that is a whole 255th but for its sum's rounding is that one)
	let whole = |share: f32| (share * filler.opacity * 255.0 + 0.01) as u8;
	if matches!(filler.fill, Fill::Hulls) {
		let sides = |(voxel, share): (u32, f32)| (voxel, [(hull_steps(share * filler.opacity) * 255.0 + 0.01) as u8; 3]);
		return voxels(filler, min, dims, SHEET).into_iter().map(sides).filter(|&(_, sides)| sides != [0; 3]).collect();
	}
	let Some((first, last)) = reach(filler, min, dims) else {
		return Vec::new();
	};
	let boxed = matches!(filler.fill, Fill::Box).then(|| LocalFiller::new(filler.clone(), None, 0));
	let [nx, _, nz] = dims;
	let layer = |y: usize| {
		let mut layer = Vec::new();
		for z in first[2]..=last[2] {
			for x in first[0]..=last[0] {
				let voxel = x + nx * (z + nz * y);
				let at = corner(voxel, min, dims);
				let share = match (&boxed, filler.fill) {
					(Some(boxed), _) => boxed.box_share(at).unwrap_or_default(),
					(None, Fill::Shape(shape)) => std::array::from_fn(|axis| filler.shape_seen(shape, at, axis, 0.0)),
					(None, Fill::Box | Fill::Hulls) => unreachable!(),
				};
				let sides = share.map(whole);
				if sides != [0; 3] {
					layer.push((voxel as u32, sides));
				}
			}
		}
		layer
	};
	// (one part over many voxels is a frame's whole wait: its layers side by side)
	let voxels: usize = (0..3).map(|axis| last[axis] + 1 - first[axis]).product();
	if voxels >= LAYERS_APART {
		(first[1]..last[1] + 1).into_par_iter().map(layer).collect::<Vec<_>>().concat()
	} else {
		(first[1]..=last[1]).flat_map(layer).collect()
	}
}

/// The sun's light through the grid built anew ([`propagate_sun`]) and, with `keep`, what propagates it again
/// only where it changes ([`SunDetail`]).
fn sun_anew(cover: SunCover, dims: [usize; 3], sun: Vec3, keep: bool) -> (Vec<u8>, Option<SunDetail>) {
	let through = SunCover::through(sun);
	let transmission: Vec<f32> = cover.sides.iter().map(|&sides| through(sides)).collect();
	let mut light = keep.then(|| vec![0.0f32; transmission.len()]);
	let values = propagate_sun(&transmission, dims, sun, light.as_deref_mut());
	(values, light.map(|light| SunDetail { light, transmission, cover }))
}

/// The transmission [`full`] gives one voxel: the parts covering all of it in their order, then
/// those covering some of it together. `near` names the fillers that can cover it, ascending ([`Blocks::near`]).
fn voxel_transmission(voxel: u32, near: &[u32], fillers: &[Filler], filled: &[Vec<(u32, f32)>], min: Vec3, dims: [usize; 3], top: f32) -> f32 {
	let mut transmission = 1.0f32;
	let mut partial: Vec<(usize, f32)> = Vec::new();
	for number in near.iter().map(|number| *number as usize) {
		let voxels = &filled[number];
		let (Some(first), Some(last)) = (voxels.first(), voxels.last()) else {
			continue;
		};
		if voxel < first.0 || voxel > last.0 {
			continue;
		}
		if let Ok(at) = voxels.binary_search_by_key(&voxel, |&(voxel, _)| voxel) {
			let share = voxels[at].1;
			if fillers[number].closes(share) {
				transmission *= 1.0 - fillers[number].opacity;
			} else {
				partial.push((number, share));
			}
		}
	}
	match partial.as_slice() {
		[] => {}
		[(number, share)] => transmission = fillers[*number].alone(*share, transmission),
		group => transmission = partial_cover(voxel as usize, transmission, group.iter().map(|&(number, _)| number), fillers, min, dims, top),
	}
	transmission
}

/// Whether two grids' transmissions are the same, bit for bit.
fn same_bits(a: &[f32], b: &[f32]) -> bool {
	a.len() == b.len() && a.par_chunks(1 << 16).zip(b.par_chunks(1 << 16)).all(|(a, b)| bytemuck::cast_slice::<f32, u32>(a) == bytemuck::cast_slice::<f32, u32>(b))
}

/// A rectangle of voxel columns, x0..x1 by z0..z1.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Columns {
	x0: usize,
	x1: usize,
	z0: usize,
	z1: usize,
}

impl Columns {
	fn add(columns: &mut Option<Columns>, x: usize, z: usize) {
		*columns = Some(match *columns {
			Some(c) => Columns { x0: c.x0.min(x), x1: c.x1.max(x + 1), z0: c.z0.min(z), z1: c.z1.max(z + 1) },
			None => Columns { x0: x, x1: x + 1, z0: z, z1: z + 1 },
		});
	}

	fn union(a: Option<Columns>, b: Option<Columns>) -> Option<Columns> {
		match (a, b) {
			(Some(a), Some(b)) => Some(Columns { x0: a.x0.min(b.x0), x1: a.x1.max(b.x1), z0: a.z0.min(b.z0), z1: a.z1.max(b.z1) }),
			(a, None) => a,
			(None, b) => b,
		}
	}

	/// One column wider on every side, within the grid.
	fn grown(self, nx: usize, nz: usize) -> Columns {
		Columns { x0: self.x0.saturating_sub(1), x1: (self.x1 + 1).min(nx), z0: self.z0.saturating_sub(1), z1: (self.z1 + 1).min(nz) }
	}
}

fn sparse_sky_enabled() -> bool {
	static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*ENABLED.get_or_init(|| std::env::var("R_OBJECT_SPARSE_SKY").as_deref() != Ok("0"))
}

/// One bit per column, one row per Z. A bit covers the column and its two X neighbours
/// in the layer below. The three neighbouring rows are combined when reading the bits.
struct SkyRows {
	words: Vec<u64>,
	stride: usize,
}

impl SkyRows {
	fn new(nx: usize, nz: usize) -> Self {
		let stride = nx.div_ceil(64);
		Self { words: vec![0; stride * (nz + 2)], stride }
	}

	fn mark(&mut self, x: usize, z: usize) {
		let word = (z + 1) * self.stride + x / 64;
		let bit = 1u64 << (x % 64);
		self.words[word] |= bit | (bit << 1) | (bit >> 1);
		if bit == 1 && x != 0 {
			self.words[word - 1] |= 1 << 63;
		}
		if bit == 1 << 63 && x / 64 + 1 < self.stride {
			self.words[word + 1] |= 1;
		}
	}

	fn below(&self, z: usize, word: usize) -> u64 {
		let i = z * self.stride + word;
		self.words[i] | self.words[i + self.stride] | self.words[i + 2 * self.stride]
	}
}

/// The sorted voxels in `through` changed transmission. Follow the light down only as far
/// as it changes. An equal stored visibility alone cannot stop it: several steps of light share one.
fn update_sky(through: &[u32], entering: &mut [u8], transmission: &[f32], values: &mut [u8], dims: [usize; 3], floors: &ChunkFloors, change: &mut impl RecordChange) -> usize {
	if through.is_empty() {
		return 0;
	}
	let [nx, ny, nz] = dims;
	let plane = nx * nz;
	let stored = visibilities();
	let mut above_rows = SkyRows::new(nx, nz);
	let mut next = SkyRows::new(nx, nz);
	let mut pending = through.iter().rev().map(|&v| v as usize).skip_while(|&v| v >= floors.sky_layers * plane).peekable();
	let mut visited = 0;
	let mut spread = false;
	for y in (0..floors.sky_layers.saturating_sub(1)).rev() {
		let base = (y + 1) * plane;
		while let Some(index) = pending.next_if(|&v| v >= base) {
			above_rows.mark(index % nx, (index - base) / nx);
			spread = true;
		}
		if !spread {
			if pending.peek().is_none() {
				break;
			}
			continue;
		}
		let (lower, upper) = entering.split_at_mut(base);
		let here = &mut lower[base - plane..];
		let above = &upper[..plane];
		let layer = &transmission[base..base + plane];
		let on_floor = floors.layers[y + 1];
		spread = false;
		next.words.fill(0);
		for z in 0..nz {
			for word in 0..above_rows.stride {
				let mut bits = above_rows.below(z, word);
				while bits != 0 {
					let x = 64 * word + bits.trailing_zeros() as usize;
					bits &= bits - 1;
					if x >= nx {
						break;
					}
					visited += 1;
					let light = entering_from(above, layer, x, z, [nx, nz], floors, on_floor);
					let old = &mut here[x + nx * z];
					if *old == light {
						continue;
					}
					*old = light;
					next.mark(x, z);
					spread = true;
					let value = stored[usize::from(light)];
					let at = &mut values[x + nx * (y + ny * z)];
					if *at != value {
						*at = value;
						change.add(x, y, z);
					}
				}
			}
		}
		std::mem::swap(&mut above_rows, &mut next);
	}
	visited
}

fn update_sky_rectangle(through: &[u32], entering: &mut [u8], transmission: &[f32], values: &mut [u8], dims: [usize; 3], floors: &ChunkFloors, change: &mut impl RecordChange) {
	let [nx, ny, nz] = dims;
	let stored = visibilities();
	let mut columns = vec![None; ny];
	for &voxel in through {
		let (x, rest) = (voxel as usize % nx, voxel as usize / nx);
		Columns::add(&mut columns[rest / nz], x, rest % nz);
	}
	// a layer's light reads the layer above's: from the highest changed layer down
	let mut reached: Option<Columns> = None;
	for y in (0..floors.sky_layers.saturating_sub(1)).rev() {
		reached = Columns::union(reached, columns[y + 1]).map(|columns| columns.grown(nx, nz));
		let Some(region) = reached else {
			continue;
		};
		let (lower, upper) = entering.split_at_mut(nx * nz * (y + 1));
		let here = &mut lower[nx * nz * y..];
		let above = &upper[..nx * nz];
		let layer = &transmission[nx * nz * (y + 1)..nx * nz * (y + 2)];
		let on_floor = floors.layers[y + 1];
		for z in region.z0..region.z1 {
			for x in region.x0..region.x1 {
				let light = entering_from(above, layer, x, z, [nx, nz], floors, on_floor);
				here[x + nx * z] = light;
				let value = stored[usize::from(light)];
				let at = &mut values[x + nx * (y + ny * z)];
				if *at != value {
					*at = value;
					change.add(x, y, z);
				}
			}
		}
	}
}

// Tiny edits cost more to dispatch to worker threads than to combine in place.
const SERIAL_EDITS: usize = 8;
const SERIAL_FILLERS: usize = 128;

/// [`full`]'s grid from a kept one with the same bounds: the voxels
/// the changed fillers covered or cover now get their transmission again ([`voxel_transmission`]),
/// and where one changed, the light below it is propagated again over the columns it can reach (a
/// voxel's light reads the 3 x 3 columns above it: one more column on each side per layer down), and
/// the sun's light where it can change ([`propagate_sun_again`]): under the same sun with no transmission
/// changed it is the kept one. Outside live clips a change covering more than a layer returns
/// `None` so the caller can rebuild.
#[allow(clippy::too_many_arguments)]
fn update(fillers: &[Filler], (keys, ranges): (&[u8], &[std::ops::Range<usize>]), (min, dims, sky_layers): (Vec3, [usize; 3], usize), (mut values, kept_sun): (Vec<u8>, Option<Vec<u8>>), mut detail: Detail, keep: bool, sun: Option<Vec3>, patches: Option<&mut Patches>) -> Option<GridState> {
	let [nx, _, nz] = dims;
	let live = patches.is_some();
	let mut affected = Vec::new();
	// (the sun's voxels of fillers no longer there)
	let mut gone = Vec::new();
	if ranges.len() != detail.ranges.len() {
		// Align the common suffix after an insertion or deletion. Removed
		// coverage must be revisited even when no new part replaces it.
		let common = ranges.len().min(detail.ranges.len());
		let prefix = (0..common).take_while(|&i| keys[ranges[i].clone()] == detail.keys[detail.ranges[i].clone()]).count();
		let suffix = ranges.iter().rev().zip(detail.ranges.iter().rev()).take(common - prefix)
			.take_while(|(a, b)| keys[(*a).clone()] == detail.keys[(*b).clone()]).count();
		let old = prefix..detail.ranges.len() - suffix;
		let inserted = ranges.len() - prefix - suffix;
		for list in detail.filled.splice(old.clone(), std::iter::repeat_with(Vec::new).take(inserted)) {
			affected.extend(list.into_iter().map(|(voxel, _)| voxel));
		}
		if let Some(sun) = detail.sun.as_mut() {
			for list in sun.cover.filled.splice(old.clone(), std::iter::repeat_with(Vec::new).take(inserted)) {
				gone.extend(list.into_iter().map(|(voxel, _)| voxel));
			}
		}
		detail.ranges.splice(old, std::iter::repeat_n(0..0, inserted));
	}
	let changed: Vec<usize> = (0..fillers.len()).filter(|&number| keys[ranges[number].clone()] != detail.keys[detail.ranges[number].clone()]).collect();
	let top = tune().sheet;
	let build = |&number: &usize| voxels(&fillers[number], min, dims, top);
	let fresh: Vec<Vec<(u32, f32)>> = if live && changed.len() <= SERIAL_EDITS {
		changed.iter().map(build).collect()
	} else {
		changed.par_iter().map(build).collect()
	};
	let covered: usize = changed.iter().zip(&fresh).map(|(&number, voxels)| detail.filled[number].len() + voxels.len()).sum();
	if !live && covered > nx * nz {
		return None;
	}
	affected.extend(changed.iter().zip(&fresh).flat_map(|(&number, voxels)| detail.filled[number].iter().chain(voxels).map(|&(voxel, _)| voxel)));
	affected.sort_unstable();
	affected.dedup();
	for (&number, voxels) in changed.iter().zip(fresh) {
		detail.filled[number] = voxels;
	}
	let transmissions: Vec<f32> = if affected.len() < 64 {
		let all: Vec<u32> = (0..fillers.len() as u32).collect();
		let combine = |&voxel: &u32| voxel_transmission(voxel, &all, fillers, &detail.filled, min, dims, top);
		if live && fillers.len() <= SERIAL_FILLERS {
			affected.iter().map(combine).collect()
		} else {
			affected.par_iter().map(combine).collect()
		}
	} else {
		let blocks = Blocks::new(fillers, &detail.filled, min, dims);
		affected.par_iter().map(|&voxel| voxel_transmission(voxel, blocks.near(voxel), fillers, &detail.filled, min, dims, top)).collect()
	};
	#[cfg(test)]
	tests::UPDATES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
	// the voxels whose transmission changed
	let mut through: Vec<u32> = Vec::new();
	for (&voxel, transmission) in affected.iter().zip(transmissions) {
		let old = &mut detail.transmission[voxel as usize];
		if old.to_bits() != transmission.to_bits() {
			*old = transmission;
			through.push(voxel);
		}
	}
	let mut change = Changes { overall: Change::NONE, patches };
	let floors = chunk_floors(min, dims, sky_layers);
	if sparse_sky_enabled() {
		update_sky(&through, &mut detail.entering, &detail.transmission, &mut values, dims, &floors, &mut change);
	} else {
		update_sky_rectangle(&through, &mut detail.entering, &detail.transmission, &mut values, dims, &floors, &mut change);
	}
	if keep {
		detail.keys = keys.to_vec();
		detail.ranges = ranges.to_vec();
	}
	// the sun's light: the kept one where nothing it passes through changed under the same sun, else propagated again
	// where it can change, else anew
	let kept_sun = kept_sun.filter(|_| sun.is_none() || detail.sun_from == sun);
	let (sun_values, sun_detail) = match (sun, kept_sun, detail.sun.take()) {
		(None, kept, _) => {
			if kept.is_some() {
				change.whole(dims);
			}
			(None, None)
		}
		(Some(sun), Some(mut values), Some(mut kept)) => {
			let through = SunCover::through(sun);
			let mut moved = kept.cover.update(fillers, &changed, gone, (min, dims), live);
			moved.retain(|&voxel| {
				let (old, fresh) = (&mut kept.transmission[voxel as usize], through(kept.cover.sides[voxel as usize]));
				std::mem::replace(old, fresh).to_bits() != fresh.to_bits()
			});
			if !moved.is_empty() {
				propagate_sun_again(&kept.transmission, &moved, &mut kept.light, &mut values, dims, sun, &mut change);
			}
			(Some(values), Some(kept))
		}
		// (what propagates it again let go of ([`GridState::forget_sun`]), and nothing moved)
		(Some(_), Some(values), None) if affected.is_empty() && changed.is_empty() => (Some(values), None),
		(Some(sun), _, kept) => {
			let cover = kept.map_or_else(
				|| SunCover::new(fillers, min, dims),
				|SunDetail { mut cover, .. }| {
					cover.update(fillers, &changed, gone, (min, dims), live);
					cover
				},
			);
			change.whole(dims);
			let (values, detail) = sun_anew(cover, dims, sun, keep);
			(Some(values), detail)
		}
	};
	detail.sun_from = sun;
	detail.sun = sun_detail;
	Some(GridState { origin: min, dims, sky_layers, sun_apart: false, values, sun: sun_values, change: change.overall, fillers: fillers.len(), detail: keep.then_some(detail) })
}

/// The height of a Roblox client's grid chunks (studs): their floors are the world heights that are a multiple of it
/// ([`ChunkFloors`]).
const CHUNK_HEIGHT: f32 = 64.0;
/// The width of a Roblox client's grid chunks along X and Z (studs): their sides are the multiples of it.
const CHUNK_WIDTH: f32 = 128.0;

/// Where a grid's chunk floors and chunk sides fall. A Roblox client propagates the sky's light chunk by chunk: the layer
/// just under a chunk's floor takes the light from the layer over the floor, but a neighbour there across one of the
/// chunk's sides (X or Z a multiple of [`CHUNK_WIDTH`]) it reads at its own column along that axis, as if the chunk's
/// edge went on. So beside a wall standing on a chunk side (z = 0 between the wall and the air before it) the air under
/// the floor reads its own lit column where the wall is, and is more open, while a roof standing on the floor still
/// closes the layer under it (its own column is the roof too). The client's frames (0.747, quality 21; the scene board's
/// probes of its `banding` wall, 80 x 40 x 1 studs, its front face 2.5 studs short of z = 0): just below y = 0, 64 and
/// -64 the wall reads more of the sky than its twin raised clear of the floor (by night under exposure +3 darker, by
/// 1.2-6.2 of 255 in red just below the floor, about half that further down; by day and at dusk brighter, 1-3 of 255),
/// a 4-stud-thick wall alike; nothing at y = 32; a 40-stud roof on the floor leaves the floor under it as its twin's; and
/// the scene board's `edges` walls, 120 x 70 studs across y = 0 but 30 studs from z = 0, show no band.
/// On every other layer a neighbour across one side gives its own light, and the one across two at once, over a corner where
/// four chunks meet, the mean of the two beside it ([`entering_at`]): one open voxel at such a corner lights seven of
/// the eight round it a layer down, and not the one over the corner (the_sky_goes_round_a_chunk_corner_as_recorded).
/// `R_OBJECT_NO_GRID_CHUNKS` leaves every layer as the others.
#[derive(Clone, PartialEq, Debug)]
struct ChunkFloors {
	/// Per layer: whether it stands on a chunk floor (the light leaving it crosses the floor)
	layers: Vec<bool>,
	/// Per column along X and along Z: the index of its chunk, counted from the first column's (so a grid moved by whole
	/// chunks has the same)
	x: Vec<i64>,
	z: Vec<i64>,
	/// [`Place::sky_layers`]: the layers from here up let the sky's light through whatever fills them
	sky_layers: usize,
}

impl ChunkFloors {
	/// None, for every layer
	fn none(ny: usize) -> ChunkFloors {
		ChunkFloors { layers: vec![false; ny], x: Vec::new(), z: Vec::new(), sky_layers: ny }
	}
}

/// The chunk floors and sides of a grid whose minimum corner is `min`, `dims` voxels.
fn chunk_floors(min: Vec3, [nx, ny, nz]: [usize; 3], sky_layers: usize) -> ChunkFloors {
	let (height, width) = (tune().chunk, tune().chunk_width);
	if !grid_chunks_enabled() || height.is_nan() || height <= 0.0 || width.is_nan() || width <= 0.0 {
		return ChunkFloors { sky_layers, ..ChunkFloors::none(ny) };
	}
	let index = |from: f32, n: usize| {
		let first = (from / width).floor() as i64;
		(0..n).map(|i| ((from + i as f32 * VOXEL) / width).floor() as i64 - first).collect()
	};
	ChunkFloors {
		layers: (0..ny).map(|layer| ((min.y + layer as f32 * VOXEL) / height).fract() == 0.0).collect(),
		x: index(min.x, nx),
		z: index(min.z, nz),
		sky_layers,
	}
}

fn grid_chunks_enabled() -> bool {
	static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*ENABLED.get_or_init(|| std::env::var_os("R_OBJECT_NO_GRID_CHUNKS").is_none())
}

/// What leaves a voxel of the sky's light `entering` it: what the parts in it cover (1 less its transmission, `through`) comes
/// off as a fixed amount of the open sky's light, whatever enters. So two roofs that let half of the light by each, one under
/// the other, let none by.
///
/// Roblox Studio (studio-automation, 2026-12-20, OutdoorAmbient alone): the floor under roofs 64 x 64 in two layers, under the
/// middle and 8, 4, 2 and 0 studs in from the edge, as the stored visibility: two of Transparency 0.5 0.016, 0.137, 0.531,
/// 0.792 and 0.896 (a fixed amount 0, 0.127, 0.539, 0.824 and 0.904; a share of what enters 0.682, 0.710, 0.833, 0.929 and
/// 0.961); two of slats over half of every voxel 0.047, 0.164, 0.547, 0.801 and 0.901; one across a grid line, 0.8 and 0.2 of
/// two layers, 0, 0.059, 0.460, 0.797 and 0.903. (Studio keeps the covers in bytes, rounded down: 127 and 127 of 255 leave the
/// 0.016, two slats of 63 a voxel the 0.047.) The walls of rooms say the same ([`Filler::sheet_share`]).
#[inline(always)]
fn pass(entering: u8, through: f32) -> u8 {
	// (a share that is a whole step but for the float's last bit keeps that step)
	entering.saturating_sub(((1.0 - through) * 255.0 + 1e-3) as u8)
}

/// The sky's light entering a voxel nothing covers.
const OPEN: u8 = 255;

/// The mean of two voxels' light, a half rounded up.
#[inline(always)]
fn mean_of_two(a: u8, b: u8) -> u8 {
	((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

/// The light entering a voxel from its eight neighbours one layer up, those of the column before along X first and within a
/// column by Z: their mean as the client takes it, in whole steps of 1/255, a half rounded up each time ([`mean_of_two`]):
/// the corners in pairs along X and those pairs' mean, the sides in pairs round the corner and those pairs' mean, then both.
///
/// So the light far down a high wall stops falling: a wall 300 studs high and 400 wide in the open reads 0.749 of the sky 110
/// studs below its middle and 0.840 20 above it (studio-automation sim-84ee404, Studio 0.751, once the light has settled), by this
/// mean 0.753 and 0.841, and by the exact one 0.678 and 0.820: 0.003 rms off over the wall for 0.039. And it is as light on each of
/// its four sides, which neighbour with neighbour in the order they come in is not: on pillars 40 and 64 studs wide and 400 high,
/// seen from +Z and from +X, this pairing is the closest on all four (1.13 of 255 rms, that one 1.30 and up to 1.4 off at the foot).
#[inline(always)]
fn mean_of_eight([a, b, c, d, e, f, g, h]: [u8; 8]) -> u8 {
	let four = |a, b, c, d| mean_of_two(mean_of_two(a, b), mean_of_two(c, d));
	mean_of_two(four(a, f, c, h), four(b, d, e, g))
}

/// The light entering the voxel at column (x, z) of a layer from the one above it, whose voxels pass on `passed` (by column,
/// [`OPEN`] outside the grid): the [`mean_of_eight`] of its neighbours, but for those across a chunk's side ([`ChunkFloors`]).
fn entering_at(passed: impl Fn(isize, isize) -> u8, x: usize, z: usize, floors: &ChunkFloors, under_floor: bool) -> u8 {
	let across = |chunks: &[i64], at: usize, beside: isize| usize::try_from(beside).is_ok_and(|beside| chunks.get(beside).is_some_and(|&chunk| chunk != chunks[at]));
	let own = (x as isize, z as isize);
	mean_of_eight([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)].map(|(along_x, along_z)| {
		let beside = (own.0 + along_x, own.1 + along_z);
		match (across(&floors.x, x, beside.0), across(&floors.z, z, beside.1)) {
			(over_x, over_z) if under_floor => passed(if over_x { own.0 } else { beside.0 }, if over_z { own.1 } else { beside.1 }),
			(true, true) => mean_of_two(passed(beside.0, own.1), passed(own.0, beside.1)),
			_ => passed(beside.0, beside.1),
		}
	}))
}

/// [`entering_at`] from the entering light of the layer above (`above`) and its transmission (`layer`).
fn entering_from(above: &[u8], layer: &[f32], x: usize, z: usize, [nx, nz]: [usize; 2], floors: &ChunkFloors, under_floor: bool) -> u8 {
	let passed = |x: isize, z: isize| match (usize::try_from(x), usize::try_from(z)) {
		(Ok(x), Ok(z)) if x < nx && z < nz => pass(above[x + nx * z], layer[x + nx * z]),
		_ => OPEN,
	};
	entering_at(passed, x, z, floors, under_floor)
}

/// The visibility stored for each step of the light entering a voxel: 1 - (1 - L)^4, of 255.
fn visibilities() -> &'static [u8; 256] {
	static STORED: std::sync::OnceLock<[u8; 256]> = std::sync::OnceLock::new();
	STORED.get_or_init(|| std::array::from_fn(|light| ((1.0 - (1.0 - light as f32 / 255.0).powi(4)) * 255.0).round() as u8))
}

/// Visibility per voxel (0..255, X fastest, then Y, then Z) from transmissions (X fastest, then Z,
/// then Y): the light entering each voxel from above, layer by layer from the top, is the [`mean_of_eight`] of what its
/// neighbours in the layer above let through ([`pass`], [`OPEN`] outside), across a chunk's side as [`entering_at`] says.
/// `kept` (X fastest, then Z, then Y) takes each layer's entering light.
fn propagate(transmission: &[f32], dims: [usize; 3], floors: &ChunkFloors, mut kept: Option<&mut [u8]>) -> Vec<u8> {
	let [nx, ny, nz] = dims;
	let size = nx * nz;
	let mut values = vec![255u8; nx * ny * nz];
	if size == 0 || ny == 0 {
		return values;
	}
	let stored = visibilities();
	let mut entering = vec![OPEN; size];
	// what the layer above lets through, in a border of open voxels
	let wide = nx + 2;
	let mut passed = vec![OPEN; wide * (nz + 2)];
	// while every voxel above let all the light through, each layer's entering light is whole: stored 255
	let mut open = true;
	let parallel = size >= 16_384;
	// the columns at the chunks' sides
	let sides = |chunks: &[i64]| -> Vec<usize> { (0..chunks.len()).filter(|&at| (at > 0 && chunks[at - 1] != chunks[at]) || chunks.get(at + 1).is_some_and(|&chunk| chunk != chunks[at])).collect() };
	let (sides_x, sides_z) = (sides(&floors.x), sides(&floors.z));
	for y in (0..ny).rev() {
		let layer: &[f32] = if y + 1 == ny { &[] } else { &transmission[size * (y + 1)..size * (y + 2)] };
		if open && (y + 1 >= floors.sky_layers || if parallel { layer.par_iter().all(|&through| through == 1.0) } else { layer.iter().all(|&through| through == 1.0) }) {
			if let Some(kept) = kept.as_deref_mut() {
				kept[size * y..size * (y + 1)].fill(OPEN);
			}
			continue;
		}
		open = false;
		let let_through = |(z, row): (usize, &mut [u8])| {
			for ((passed, &entering), &through) in row[1..=nx].iter_mut().zip(&entering[nx * z..nx * (z + 1)]).zip(&layer[nx * z..nx * (z + 1)]) {
				*passed = pass(entering, through);
			}
		};
		let rows = &mut passed[wide..wide * (nz + 1)];
		if parallel {
			rows.par_chunks_mut(wide).enumerate().for_each(let_through);
		} else {
			rows.chunks_mut(wide).enumerate().for_each(let_through);
		}
		let under_floor = floors.layers.get(y + 1).copied().unwrap_or(false);
		let enter = |(z, (light, values)): (usize, (&mut [u8], &mut [u8]))| {
			let [a, b, c, d, e, f, g, h] = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)].map(|(along_x, along_z)| &passed[wide * (z + along_z) + along_x..][..nx]);
			for (x, light) in light.iter_mut().enumerate() {
				*light = mean_of_eight([a[x], b[x], c[x], d[x], e[x], f[x], g[x], h[x]]);
			}
			let by_rule = |x: usize| entering_at(|x, z| passed[(x + 1) as usize + wide * (z + 1) as usize], x, z, floors, under_floor);
			let side = sides_z.binary_search(&z).is_ok();
			if under_floor && side {
				light.iter_mut().enumerate().for_each(|(x, light)| *light = by_rule(x));
			} else if under_floor || side {
				sides_x.iter().for_each(|&x| light[x] = by_rule(x));
			}
			for (value, &light) in values[nx * y..nx * (y + 1)].iter_mut().zip(&*light) {
				*value = stored[usize::from(light)];
			}
		};
		if parallel {
			entering.par_chunks_mut(nx).zip(values.par_chunks_mut(nx * ny)).enumerate().for_each(enter);
		} else {
			entering.chunks_mut(nx).zip(values.chunks_mut(nx * ny)).enumerate().for_each(enter);
		}
		if let Some(kept) = kept.as_deref_mut() {
			kept[size * y..size * (y + 1)].copy_from_slice(&entering);
		}
	}
	values
}

/// How a voxel shares out where its sun light comes from among its three neighbours towards the sun, one along each axis: by how much of
/// its volume the sun's rays reach through the side it has in common with each. (A point of the voxel lies t = u / d along the ray from
/// each such side, u its distance from it and d the sun's component across it, and the ray came in through the nearest: over the voxel's
/// points d times the integral over t, up to 1 over the largest component, of the product of 1 - t d' over the other two.)
///
/// Measured with our own automation tool (studio-automation ro-surf-1223/suncover, Roblox 0.751), a roof over whole voxels under five
/// suns: 0.534 / 0.343 / 0.123 along X, Y and Z for a sun along 0.768, 0.589, 0.250 (this gives 0.537 / 0.342 / 0.121), and 0.629 / 0.372
/// for one along 0, 0.804, 0.595 (0.630 / 0.370); all fifteen within 0.003. The components' magnitudes to the power 1.5, a fit
/// from before, are up to 0.023 off.
fn sun_shares(sun: Vec3) -> Vec3 {
	let d = sun.abs().as_dvec3();
	let far = 1.0 / d.max_element();
	if !far.is_finite() {
		return Vec3::Y;
	}
	let share = |along: f64, a: f64, b: f64| along * far * (1.0 - far * ((a + b) / 2.0 - far * a * b / 3.0));
	glam::DVec3::new(share(d.x, d.y, d.z), share(d.y, d.z, d.x), share(d.z, d.x, d.y)).as_vec3()
}

/// What leaves a voxel of the sun's light `entering` it, a share of the open sun's: [`pass`] in fractions, as the sun's light was
/// recorded (studio-automation ro-issues-1223/unions3); the cover itself isn't cut to whole steps here.
#[inline(always)]
fn pass_sun(entering: f32, through: f32) -> f32 {
	(entering - (1.0 - through)).max(0.0)
}

/// The sun's light per voxel (0..255 linear, X fastest, then Y, then Z): the light entering each voxel from its three
/// neighbours towards the sun, one along each axis, as each passed it on (its own light less what fills it, as the sky's:
/// [`pass_sun`]; 1 outside the grid), weighted by how much of a voxel the sun reaches through each ([`sun_shares`]): from the top layer
/// down, each layer's rows from the sun's side. Surfaces read it 6 studs along their normal, as the sky's
/// (shaders/shadow.wgsl `light_grid_sun`), within the Roblox client's chunks round Camera.Focus.
///
/// Fitted on the Roblox client (0.747, graphics quality 5, fixtures/quality-levels.luau `sunslice`, `sunfield`; notes/render.md
/// "Light grid", "The sun through the grid"): upright quads that fill no voxel through bars, slabs and walls 32 studs long
/// show the field across the sun's path; under a sun 26 degrees up a caster's shadow leaves it nearly level and sinks a
/// stud for every four along X, spreading as it goes (the sun's slope is one for two), under suns 60 and 70 degrees up it
/// falls straight down, sharp, and the light entering a voxel is the one its upstream neighbours let through: a block one
/// layer tall on a floor leaves the floor 6 studs up open, a block two layers tall shades it. Field shares off the client's
/// over the quads, rms: r-object's renders with the sweep along the sun's largest component, half of each voxel's light spread
/// over its 8 neighbours and read 2 studs out (P23), 0.0515 (under the 26-degree sun 0.073), with this rule 0.0150
/// (0.021; the weights then the components to the power 1.5, before [`sun_shares`] was measured), with the light leaving each voxel
/// stored instead of the light entering it 0.051. The `sunfield` floors 0.058 -> 0.017 and the faces turned from the sun 0.226 -> 0.043
/// of their light without the grid.
///
/// That a voxel takes a fixed amount off, and not a share of what enters it: our own automation tool (studio-automation
/// ro-issues-1223/unions3 sun-far, two takes, Roblox 0.751), the floor 640 studs down beside a block 24 x 8 x 24 that fills
/// its outer voxels by halves and quarters 3.6 levels of 255 off the client's (rms; a share 10.7), beside one 8 a side 1.3 (3.5).
fn propagate_sun(transmission: &[f32], dims: [usize; 3], sun: Vec3, mut kept: Option<&mut [f32]>) -> Vec<u8> {
	let [nx, ny, nz] = dims;
	if nx * ny * nz >= SUN_LAYERS_FROM && ny > 1 {
		return propagate_sun_layers(transmission, dims, sun, kept);
	}
	let size = nx * nz;
	let mut values = vec![255u8; nx * ny * nz];
	if size == 0 || ny == 0 {
		return values;
	}
	let Sweep { w, step_x, step_z, zs, ys, .. } = sweep(dims, sun);
	// the light the layer before passed on ([`pass_sun`]), 1 before the first
	let mut passed = vec![1.0f32; size];
	// the light the previous row along Z passed on
	let mut row_z = vec![1.0f32; nx];
	let rev_x = step_x > 0;
	for &y in &ys {
		let layer = &transmission[size * y..size * (y + 1)];
		let mut kept_layer = kept.as_deref_mut().map(|buf| &mut buf[size * y..size * (y + 1)]);
		for &z in &zs {
			let from_z = z as isize + step_z;
			let inside_z = from_z >= 0 && from_z < nz as isize;
			let row_off = nx * z;
			let val_off = nx * (y + ny * z);
			let lay_row = &layer[row_off..row_off + nx];
			let pass_row = &mut passed[row_off..row_off + nx];
			let val_row = &mut values[val_off..val_off + nx];
			let mut kept_row = kept_layer.as_deref_mut().map(|buf| &mut buf[row_off..row_off + nx]);
			let mut from_x_light = 1.0f32;
			let mut from_x_through = 1.0f32;
			macro_rules! step_voxel {
				($x:expr, $inside_z:expr) => {{
					let x = $x;
					let along_z = if $inside_z { row_z[x] } else { 1.0 };
					let here = whole_byte(w.x * pass_sun(from_x_light, from_x_through) + w.y * pass_row[x] + w.z * along_z);
					let t = lay_row[x];
					let pt = pass_sun(here, t);
					pass_row[x] = pt;
					row_z[x] = pt;
					val_row[x] = sun_value(here);
					if let Some(ref mut kr) = kept_row {
						kr[x] = here;
					}
					from_x_light = here;
					from_x_through = t;
				}};
			}
			match (rev_x, inside_z) {
				(true, true) => {
					for x in (0..nx).rev() {
						step_voxel!(x, true);
					}
				}
				(true, false) => {
					for x in (0..nx).rev() {
						step_voxel!(x, false);
					}
				}
				(false, true) => {
					for x in 0..nx {
						step_voxel!(x, true);
					}
				}
				(false, false) => {
					for x in 0..nx {
						step_voxel!(x, false);
					}
				}
			}
		}
	}
	values
}

/// Grids of this many voxels or more propagate the sun's light a layer per thread ([`propagate_sun_layers`]).
const SUN_LAYERS_FROM: usize = 1 << 20;

/// A pointer threads write disjoint elements through ([`propagate_sun_layers`]).
#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
// SAFETY: the threads given one write disjoint elements, and read another's only after its release ([`propagate_sun_layers`])
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

/// [`propagate_sun`] across several threads at once (optionally filling `kept` with each voxel's light):
/// a layer's row reads the row before it in its own layer and the same row of the layer before (towards the sun), so a
/// thread takes each row of its layers once the thread before has published that row of the layer before. When `kept` is
/// `None`, a compact ring buffer of `threads.max(2)` layers holds each voxel's passed light ([`pass_sun`]),
/// avoiding both the full-grid `light` allocation and previous-layer transmission reloads. Every voxel is computed from
/// the same values by the same operations as [`propagate_sun`]: the light and the values are its, bit for bit.
fn propagate_sun_layers(transmission: &[f32], dims: [usize; 3], sun: Vec3, kept: Option<&mut [f32]>) -> Vec<u8> {
	use std::sync::atomic::{AtomicUsize, Ordering};
	let [nx, ny, nz] = dims;
	let size = nx * nz;
	let mut values = vec![255u8; nx * ny * nz];
	if size == 0 || ny == 0 {
		return values;
	}
	let Sweep { w, step_x, step_z, zs, ys, .. } = sweep(dims, sun);
	let threads = std::thread::available_parallelism().map_or(1, |count| count.get()).clamp(1, 8).min(ny);
	let ring_slots = threads.max(2);
	let store_passed = kept.is_none();
	let mut ring = store_passed.then(|| vec![0.0f32; size * ring_slots]);
	let buf: &mut [f32] = match kept {
		Some(light) => {
			assert!(light.len() >= size * ny);
			light
		}
		None => ring.as_mut().unwrap(),
	};
	assert!(transmission.len() >= size * ny);
	// each layer's rows done (in the sweep's order of layers and rows)
	let done: Vec<AtomicUsize> = (0..ny).map(|_| AtomicUsize::new(0)).collect();
	let (buf_at, values_at) = (Shared(buf.as_mut_ptr()), Shared(values.as_mut_ptr()));
	let (zs, ys, done) = (&zs, &ys, &done);
	let rev_x = step_x > 0;
	std::thread::scope(|scope| {
		for first in 0..threads {
			scope.spawn(move || {
				let (buf_at, values_at) = (buf_at, values_at);
				let mut row_z = vec![1.0f32; nx];
				for order in (first..ny).step_by(threads) {
					let y = ys[order];
					let layer = &transmission[size * y..size * (y + 1)];
					let cur_base = size * if store_passed { order % ring_slots } else { y };
					let prev_y = (order > 0).then(|| ys[order - 1]);
					let prev_base = (order > 0).then(|| size * if store_passed { (order - 1) % ring_slots } else { ys[order - 1] });
					for (row, &z) in zs.iter().enumerate() {
						if order > 0 {
							let mut spins = 0u32;
							while done[order - 1].load(Ordering::Acquire) <= row {
								spins += 1;
								if spins < 64 {
									std::hint::spin_loop();
								} else {
									std::thread::yield_now();
								}
							}
						}
						let from_z = z as isize + step_z;
						let inside_z = from_z >= 0 && from_z < nz as isize;
						let row_off = nx * z;
						let lay_row = &layer[row_off..row_off + nx];
						let prev_lay_row = prev_y.map(|py| &transmission[size * py + row_off..size * py + row_off + nx]);
						let dst_val_off = nx * (y + ny * z);
						let mut from_x_light = 1.0f32;
						let mut from_x_through = 1.0f32;
						// SAFETY: all indices are within `buf`, `transmission`, and `values` (asserted above).
						// Each thread owns disjoint `y` slices in `values` and disjoint `cur_base` slots in `buf`
						// (`ys[order]` when `kept` is `Some`, or `order % ring_slots` where `ring_slots == threads`
						// when `threads >= 2`, or a single thread alternating 2 slots when `threads == 1`).
						// Waiting on `done[order - 1].load(Acquire) > row` transitively happens-after both
						// `order - 1` writing row `row` of `prev_base` and (in ring mode for `order >= threads`)
						// `order - threads + 1` finishing all reads of row `row` of `cur_base` (later rows never
						// revisit row `row`).
						unsafe {
							let cur_ptr = buf_at.0.add(cur_base + row_off);
							let val_ptr = values_at.0.add(dst_val_off);
							let prev_ptr = prev_base.map(|pb| buf_at.0.add(pb + row_off));
							macro_rules! step_layer {
								($x:expr, $inside_z:expr, $has_prev:expr, $passed_mode:expr) => {{
									let x = $x;
									let along_z = if $inside_z { row_z[x] } else { 1.0 };
									let passed = if $has_prev {
										if $passed_mode {
											*prev_ptr.unwrap().add(x)
										} else {
											pass_sun(*prev_ptr.unwrap().add(x), prev_lay_row.unwrap()[x])
										}
									} else {
										1.0
									};
									let here = whole_byte(w.x * pass_sun(from_x_light, from_x_through) + w.y * passed + w.z * along_z);
									let t = lay_row[x];
									let pt = pass_sun(here, t);
									row_z[x] = pt;
									*cur_ptr.add(x) = if $passed_mode { pt } else { here };
									*val_ptr.add(x) = sun_value(here);
									from_x_light = here;
									from_x_through = t;
								}};
							}
							macro_rules! run_row {
								($inside_z:expr, $has_prev:expr, $passed_mode:expr) => {
									if rev_x {
										for x in (0..nx).rev() {
											step_layer!(x, $inside_z, $has_prev, $passed_mode);
										}
									} else {
										for x in 0..nx {
											step_layer!(x, $inside_z, $has_prev, $passed_mode);
										}
									}
								};
							}
							match (inside_z, prev_base.is_some(), store_passed) {
								(true, true, true) => run_row!(true, true, true),
								(true, true, false) => run_row!(true, true, false),
								(true, false, true) => run_row!(true, false, true),
								(true, false, false) => run_row!(true, false, false),
								(false, true, true) => run_row!(false, true, true),
								(false, true, false) => run_row!(false, true, false),
								(false, false, true) => run_row!(false, false, true),
								(false, false, false) => run_row!(false, false, false),
							}
						}
						done[order].store(row + 1, Ordering::Release);
					}
				}
			});
		}
	});
	values
}

/// The sun's light entering a voxel as the client keeps it from one voxel to the next: in bytes, rounded up (a sum short of a
/// whole byte by less than a thousandth of one is that byte: the weights' own rounding).
///
/// Our own automation tool (studio-automation ro-issues-1223/parts walls and plates, two takes, Roblox 0.751), the floor 640 studs
/// down beside 72 blocks at two times of day: rounded up, where the exact sums and sums rounded to the nearest byte grow darker
/// with every voxel the light crosses, up to 10 levels of 255 under a plate 30 studs up at 16:30.
#[inline(always)]
fn whole_byte(light: f32) -> f32 {
	((light * 255.0 + 0.999) as i32).min(255) as f32 / 255.0
}

/// A voxel's stored sun light, of 255.
#[inline]
fn sun_value(light: f32) -> u8 {
	(light.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// How [`propagate_sun`] sweeps the grid under a sun: each axis's weight, the step towards the sun along X and Z
/// (+1 or -1), and the order it takes the columns, rows and layers in (from the sun's side).
struct Sweep {
	w: Vec3,
	step_x: isize,
	step_z: isize,
	xs: Vec<usize>,
	zs: Vec<usize>,
	ys: Vec<usize>,
}

fn sweep([nx, ny, nz]: [usize; 3], sun: Vec3) -> Sweep {
	let w = sun_shares(sun);
	// the neighbour towards the sun along X and Z, as a step through the indices (the layers from the sun's side too)
	let (step_x, step_z) = (if sun.x > 0.0 { 1isize } else { -1 }, if sun.z > 0.0 { 1isize } else { -1 });
	let xs: Vec<usize> = if step_x > 0 { (0..nx).rev().collect() } else { (0..nx).collect() };
	let zs: Vec<usize> = if step_z > 0 { (0..nz).rev().collect() } else { (0..nz).collect() };
	let ys: Vec<usize> = if sun.y >= 0.0 { (0..ny).rev().collect() } else { (0..ny).collect() };
	Sweep { w, step_x, step_z, xs, zs, ys }
}

/// [`propagate_sun`]'s light again after the transmissions of the voxels `through` names changed (`transmission`
/// holds the new ones), from `light`, each voxel's light it gave before (as the transmissions' layout), which takes the
/// new light, and `values` the new values. A voxel's light reads only its three neighbours towards the sun (their light
/// and transmission), so only the voxels one of whose neighbours changed are computed again, as [`propagate_sun`]
/// computes them, and a change goes no further than where the light it reaches comes out the same: the values are
/// those of the grid propagated anew, bit for bit. `change` takes the voxels whose value changed.
fn propagate_sun_again(transmission: &[f32], through: &[u32], light: &mut [f32], values: &mut [u8], dims: [usize; 3], sun: Vec3, change: &mut impl RecordChange) {
	let [nx, ny, nz] = dims;
	let size = nx * nz;
	let Sweep { w, step_x, step_z, xs, zs, ys } = sweep(dims, sun);
	// the changed transmissions by layer, as voxels in the layer
	let mut by_layer: Vec<Vec<u32>> = vec![Vec::new(); ny];
	for &voxel in through {
		by_layer[voxel as usize / size].push(voxel % size as u32);
	}
	let mut remaining = through.len();
	// the voxels of this layer and of the one before (in the sweep's order) whose light or transmission changed, as
	// flags with their list (to clear them) and their rows; this layer's changed transmissions
	let (mut before, mut before_list, mut before_rows) = (vec![false; size], Vec::<u32>::new(), vec![false; nz]);
	let (mut now, mut now_list, mut now_rows) = (vec![false; size], Vec::<u32>::new(), vec![false; nz]);
	let (mut moved, mut moved_rows) = (vec![false; size], vec![false; nz]);
	for (order, &y) in ys.iter().enumerate() {
		if before_list.is_empty() && remaining == 0 {
			break;
		}
		for &voxel in &by_layer[y] {
			moved[voxel as usize] = true;
			moved_rows[voxel as usize / nx] = true;
		}
		remaining -= by_layer[y].len();
		let base = size * y;
		let previous = (order > 0).then(|| size * ys[order - 1]);
		for &z in &zs {
			let from_z = z as isize + step_z;
			let inside_z = from_z >= 0 && from_z < nz as isize;
			if !(before_rows[z] || moved_rows[z] || inside_z && now_rows[from_z as usize]) {
				continue;
			}
			// whether the voxel before along X changed
			let mut from_changed = false;
			for (k, &x) in xs.iter().enumerate() {
				let index = x + nx * z;
				let neighbour = inside_z.then(|| x + nx * from_z as usize);
				if !(from_changed || before[index] || moved[index] || neighbour.is_some_and(|neighbour| now[neighbour])) {
					from_changed = false;
					continue;
				}
				let (from_x_light, from_x_through) = if k == 0 {
					(1.0f32, 1.0f32)
				} else {
					let from = (x as isize + step_x) as usize + nx * z;
					(light[base + from], transmission[base + from])
				};
				let along_z = match neighbour {
					Some(neighbour) => pass_sun(light[base + neighbour], transmission[base + neighbour]),
					None => 1.0,
				};
				let passed = match previous {
					Some(previous) => pass_sun(light[previous + index], transmission[previous + index]),
					None => 1.0,
				};
				let here = whole_byte(w.x * pass_sun(from_x_light, from_x_through) + w.y * passed + w.z * along_z);
				let differs = here.to_bits() != light[base + index].to_bits();
				if differs {
					light[base + index] = here;
					let value = sun_value(here);
					let at = &mut values[x + nx * (y + ny * z)];
					if *at != value {
						*at = value;
						change.add(x, y, z);
					}
				}
				from_changed = differs || moved[index];
				if from_changed && !now[index] {
					now[index] = true;
					now_list.push(index as u32);
					now_rows[z] = true;
				}
			}
		}
		for &voxel in &by_layer[y] {
			moved[voxel as usize] = false;
			moved_rows[voxel as usize / nx] = false;
		}
		for &index in &before_list {
			before[index as usize] = false;
			before_rows[index as usize / nx] = false;
		}
		before_list.clear();
		std::mem::swap(&mut before, &mut now);
		std::mem::swap(&mut before_list, &mut now_list);
		std::mem::swap(&mut before_rows, &mut now_rows);
	}
}

#[cfg(test)]
pub(super) mod tests {
	use glam::Affine3A;

	use super::*;

	pub(in crate::render) fn block(min: Vec3, max: Vec3) -> Part {
		Part {
			path: "Part".into(),
			class: "Part".into(),
			cframe: Affine3A::from_translation((min + max) * 0.5),
			size: max - min,
			geometry: Geometry::Block,
			color: Vec3::ONE,
			material: 256,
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
			composite: None,
			seed: 0,
			collision: None,
			adorned: None,
			referent: None,
		}
	}

	/// fixtures/lighting-style.luau "meshes" in a Roblox client: a MeshPart that collides as its box (the collision data
	/// Studio saves at CollisionFidelity Box, or the property on a part without saved data) leaves a shadowed light's
	/// voxel open where a Part, or a MeshPart at Default fidelity, of the same box closes it.
	#[test]
	fn mesh_parts_colliding_as_their_box_hold_a_local_lights_voxels_back_nowhere() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::types::{Enum, SharedString};
		let through = |class: &'static str, data: Option<&[u8]>, fidelity: Option<u32>| {
			let mut model = ModelBuilder::new("Meshes");
			let part = model.part(&PartSpec { class, cframe: Affine3A::from_translation(Vec3::new(2.0, 10.0, 2.0)), size: Vec3::splat(4.0), ..Default::default() });
			if class == "MeshPart" {
				// (a MeshPart without a mesh draws as a block)
				model.set(part, "MeshId", rbx_dom_weak::types::ContentId::from("rbxassetid://1"));
			}
			if let Some(data) = data {
				model.set(part, "PhysicalConfigData", SharedString::new(data.to_vec()));
			}
			if let Some(fidelity) = fidelity {
				model.set(part, "CollisionFidelity", Enum::from_u32(fidelity));
			}
			let scene = crate::scene::extract::extract(&model.into_document());
			let fillers = LocalFillers::new(&scene);
			let (min, dims) = (Vec3::new(0.0, 8.0, 0.0), [1, 1, 1]);
			fillers.cover(&fillers.query(min, dims), min, dims, Vec3::new(2.0, 10.0, 2.0), 100.0).map_or(1.0, |cover| 1.0 - cover[1][0])
		};
		assert_eq!(through("Part", None, None), 0.0);
		assert_eq!(through("MeshPart", None, None), 0.0, "Default fidelity: as its box");
		assert_eq!(through("MeshPart", Some(b"CSGPHS\x08hulls"), None), 0.0, "saved hulls: as its box");
		assert_eq!(through("MeshPart", Some(crate::scene::collision::BOX_DATA), None), 1.0, "saved at Box fidelity");
		assert_eq!(through("MeshPart", None, Some(2)), 1.0, "CollisionFidelity Box, no saved data");
		assert_eq!(through("MeshPart", None, Some(1)), 0.0, "Hull");
	}

	/// The stored visibility at a world point's voxel.
	fn at(grid: &LightGrid, point: Vec3) -> f32 {
		let v = ((point - grid.origin) / VOXEL).floor();
		let [nx, ny, _] = grid.dims;
		grid.values[v.x as usize + nx * (v.y as usize + ny * v.z as usize)] as f32 / 255.0
	}

	/// A MeshPart as Studio's files hold one: `told` is a CollisionFidelity other than Box, without saved data.
	fn mesh_part(size: Vec3, centre: Vec3, told: bool) -> Part {
		let mut part = block(centre - size * 0.5, centre + size * 0.5);
		part.class = "MeshPart".into();
		part.geometry = Geometry::MeshPart { mesh: "rbxassetid://1".into(), initial_size: Vec3::ONE, fidelity: 0 };
		part.collision = Some(Arc::new(crate::scene::collision::PartCollision {
			data: None,
			shape: None,
			can_collide: true,
			can_query: true,
			can_touch: true,
			box_fidelity: !told,
			told_solid: told,
		}));
		part
	}

	/// How much of a voxel left open in a ceiling 4 studs thick (8 to 12) `parts` fill, in 32nds: read in the voxel under the ceiling beside
	/// it, whose light is an eighth of what the opening lets through ([`propagate`]).
	fn filled_opening(parts: Vec<Part>) -> f32 {
		let ceiling = (-3..=3).flat_map(|x| (-3..=3).map(move |z| (x, z))).filter(|&at| at != (0, 0));
		let ceiling = ceiling.map(|(x, z)| Vec3::new(x as f32, 2.0, z as f32) * VOXEL).map(|low| block(low, low + VOXEL));
		let grid = build(&Scene { parts: ceiling.chain(parts).map(Arc::new).collect(), ..Default::default() }).unwrap();
		32.0 * (1.0 - 8.0 * (1.0 - (1.0 - at(&grid, Vec3::new(2.0, 6.0, 6.0))).powf(0.25)))
	}

	/// studio-automation ro-issues-1223/dense and dense3 in a Roblox client: MeshParts at Hull fidelity, each in an opening of a ceiling,
	/// take these 32nds of the sky's light from the floor under it: the less the farther their middle lies from the opening's, and by their
	/// longest side where that is under 4 studs. At CollisionFidelity Box, or without CastShadow, they take none. Every MeshPart let all of
	/// it by here. (The sizes are the hulls' own: that box mesh's is 1.033 of the part's size across and tall, 1.055 of it deep.)
	#[test]
	fn mesh_parts_darken_the_sky_by_the_shape_they_collide_with() {
		let middle = Vec3::new(2.0, 10.0, 2.0);
		// (the rule is a 32nd off the client in places, and the grid's bytes a fifth of one)
		let reads = |parts: Vec<Part>, client: f32, what: &str| {
			let fill = filled_opening(parts);
			assert!((fill - client).abs() < 1.3, "{what}: {fill} of 32, {client} in the client");
		};
		let opens = |parts: Vec<Part>, what: &str| assert!(filled_opening(parts).abs() < 0.3, "{what}");
		opens(Vec::new(), "nothing in it");
		let wall = Vec3::new(2.0 * 1.033, 4.0 * 1.033, 4.0);
		for (shift, client) in [(0.0, 32.0), (0.25, 21.0), (0.5, 13.0), (0.75, 7.0), (1.0, 4.0), (1.25, 1.0), (1.5, 0.0)] {
			reads(vec![mesh_part(wall, middle + Vec3::X * shift, true)], client, &format!("{shift} studs aside"));
		}
		for (side, client) in [(2.5, 9.0), (3.0, 15.0), (3.25, 20.0), (3.5, 25.0)] {
			reads(vec![mesh_part(Vec3::splat(side * 1.055), middle, true)], client, &format!("a cube {side} studs a side"));
		}
		opens(vec![mesh_part(wall, middle, false)], "CollisionFidelity Box");
		let mut bright = mesh_part(wall, middle, true);
		bright.cast_shadow = false;
		opens(vec![bright], "CastShadow off");
		let mut half = mesh_part(wall, middle, true);
		half.transparency = 0.5;
		reads(vec![half.clone()], 16.0, "Transparency 0.5");
		// a half-transparent block that fills the voxel whole, and the same MeshPart in it
		let mut pane = block(Vec3::new(0.0, 8.0, 0.0), Vec3::new(4.0, 12.0, 4.0));
		pane.transparency = 0.5;
		reads(vec![pane, half], 31.0, "a pane and a MeshPart, each half transparent");
		// beside a block 2 studs thick (half the voxel) what the two cover adds up; beside one of 1 stud that is less than its side's 0.70
		let cube = || mesh_part(Vec3::splat(4.0 * 1.033), middle + Vec3::X, true);
		let block = |thick: f32| block(Vec3::new(4.0 - thick, 8.0, 0.0), Vec3::new(4.0, 12.0, 4.0));
		reads(vec![block(2.0), cube()], 29.0, "beside 2 studs of block");
		reads(vec![block(1.0), cube()], 22.0, "beside 1 stud of block");
		// a plate thinner than the skins, through the opening's middle
		for (thin, size) in [(0.001, Vec3::new(0.001, 4.0, 4.0)), (0.09, Vec3::new(4.0, 0.09, 4.0))] {
			reads(vec![mesh_part(size, middle, true)], 32.0, &format!("a plate {thin} studs thick"));
		}
	}


	/// A turned MeshPart fills by the world's box round its own turned box, and no more of a voxel for being wider so (studio-automation
	/// ro-issues-1223/dense3 ball-yaw45: a ball's hull 3.9 studs across, 45 degrees round, 23, 17 and 12 of 32 at 0.5, 1 and 1.5 studs aside
	/// where it takes 21, 13 and 7 unturned, and 29 through the middle either way).
	#[test]
	fn a_turned_mesh_part_fills_by_its_turned_box() {
		let hull = |turn: f32| Hull::new(Vec3A::ZERO, Mat3A::from_rotation_y(turn.to_radians()), Vec3A::splat(4.0 * 0.974 * 0.5));
		for (turn, fills) in [(0.0, [29.0, 21.0, 13.0, 7.0]), (45.0, [29.0, 23.0, 17.0, 12.0])] {
			for (aside, fill) in fills.into_iter().enumerate() {
				let share = hull(turn).share(Vec3A::X * aside as f32 * 0.5) * HULL_STEPS;
				assert!((share.floor() - fill).abs() <= 1.0, "{turn} degrees round, {} aside: {share}, {fill} in the client", aside as f32 * 0.5);
			}
		}
	}

	#[test]
	fn roof_closes_the_layer_below_its_own() {
		// lg-height: a 48-stud roof at 8-9; the voxel under it (4-8) is closed, its own layer open
		let scene = Scene { parts: vec![Arc::new(block(Vec3::new(-24.0, 8.0, -24.0), Vec3::new(24.0, 9.0, 24.0)))], ..Default::default() };
		let grid = build(&scene).unwrap();
		assert_eq!(at(&grid, Vec3::new(2.0, 6.0, 2.0)), 0.0);
		assert_eq!(at(&grid, Vec3::new(2.0, 10.0, 2.0)), 1.0);
	}

	/// A block across a grid line fills each layer by its share of its height there (lg-layer in Studio 0.750; the board's
	/// camera fuzz cases, a 1-stud floor with its top 0.2-0.8 over a grid line, closed the layer over the line in full and
	/// left the ball on the floor black underneath), turned a little or not; one within a layer closes it whatever its
	/// thickness, and one a voxel's height or more in a layer closes that layer.
	#[test]
	fn a_block_across_a_grid_line_fills_each_layer_by_its_share() {
		let roof = |bottom: f32, top: f32, turn: f32| {
			let mut part = block(Vec3::new(-24.0, bottom, -24.0), Vec3::new(24.0, top, 24.0));
			part.cframe.matrix3 = Mat3A::from_rotation_y(turn);
			Scene { parts: vec![Arc::new(part)], ..Default::default() }
		};
		let open = |share: f32| 1.0 - share.powi(4);
		for turn in [0.0, 0.02] {
			// a 1-stud slab with its top 0.2 over 8: the layer 8-12 takes 0.2 of the light, 4-8 then the other 0.8
			let grid = build(&roof(7.2, 8.2, turn)).unwrap();
			assert!((at(&grid, Vec3::new(2.0, 6.0, 2.0)) - open(0.2)).abs() < 0.01, "turn {turn}: {}", at(&grid, Vec3::new(2.0, 6.0, 2.0)));
			assert!((at(&grid, Vec3::new(2.0, 2.0, 2.0)) - open(1.0)).abs() < 0.01, "turn {turn}: {}", at(&grid, Vec3::new(2.0, 2.0, 2.0)));
			// its top 0.8 over 8
			let grid = build(&roof(7.8, 8.8, turn)).unwrap();
			assert!((at(&grid, Vec3::new(2.0, 6.0, 2.0)) - open(0.8)).abs() < 0.01, "turn {turn}: {}", at(&grid, Vec3::new(2.0, 6.0, 2.0)));
			// within the layer 8-12 it closes it, however thin
			let grid = build(&roof(8.0, 8.1, turn)).unwrap();
			assert_eq!(at(&grid, Vec3::new(2.0, 6.0, 2.0)), 0.0, "turn {turn}");
			// 8 thick across two layers: both closed
			let grid = build(&roof(4.0, 12.0, turn)).unwrap();
			assert_eq!(at(&grid, Vec3::new(2.0, 6.0, 2.0)), 0.0, "turn {turn}");
			assert_eq!(at(&grid, Vec3::new(2.0, 2.0, 2.0)), 0.0, "turn {turn}");
		}
	}

	/// A part whose CFrame is not a number (a script's look-at along nothing leaves one) fills no voxel, wherever it comes
	/// among the parts: the grid is the other parts'. It made the grid's bounds NaN and every dimension 0 (a 0.86 x 0.43 x
	/// 0.43 part among five), and `corner` divided by zero.
	#[test]
	fn a_part_that_is_not_a_number_fills_nothing() {
		let roof = block(Vec3::new(-24.0, 8.0, -24.0), Vec3::new(24.0, 9.0, 24.0));
		let floor = block(Vec3::new(-30.0, -1.0, -30.0), Vec3::new(30.0, 0.0, 30.0));
		let mut lost = block(Vec3::ZERO, Vec3::new(0.86, 0.43, 0.43));
		lost.cframe = Affine3A { matrix3: Mat3A::from_cols_array(&[f32::NAN; 9]), translation: Vec3A::splat(f32::NAN) };
		let alone = build(&Scene { parts: vec![Arc::new(roof.clone()), Arc::new(floor.clone())], ..Default::default() }).unwrap();
		for parts in [vec![roof.clone(), floor.clone(), lost.clone()], vec![lost.clone(), roof.clone(), floor.clone()]] {
			let scene = Scene { parts: parts.into_iter().map(Arc::new).collect(), ..Default::default() };
			assert_eq!(filler_count(&scene), 2);
			let grid = build(&scene).unwrap();
			assert_eq!((grid.origin, grid.dims), (alone.origin, alone.dims));
			assert!(grid.values == alone.values);
		}
	}

	/// A part parked very far off (1e11 studs) leaves the grid at least a voxel along each axis: a float cannot hold the
	/// cut's span around the middle of such a scene, the cut came out empty, and `corner` divided by zero.
	#[test]
	fn a_part_parked_very_far_off_leaves_the_grid_a_voxel_at_least() {
		let roof = block(Vec3::new(-24.0, 8.0, -24.0), Vec3::new(24.0, 9.0, 24.0));
		let parked = block(Vec3::new(1.0e11, 0.0, 0.0), Vec3::new(1.0e11 + 4.0, 4.0, 4.0));
		let grid = build(&Scene { parts: vec![Arc::new(roof), Arc::new(parked)], ..Default::default() }).unwrap();
		assert!(grid.dims.iter().all(|&n| n >= 1), "{:?}", grid.dims);
		assert_eq!(grid.values.len(), grid.dims.iter().product::<usize>());
	}

	/// The same in a view's box, from 3e8 studs on: a part of 4 studs left the grid no voxel along the axis it lies far out on.
	#[test]
	fn a_part_far_off_leaves_the_grid_in_a_views_box_a_voxel_at_least() {
		let chunk = Vec3::new(128.0, 64.0, 128.0);
		for far in [3.0e8f32, 1.0e9, 1.0e10, 1.0e12] {
			for axis in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Y, Vec3::NEG_Z] {
				let middle = axis * far;
				let scene = Scene { parts: vec![Arc::new(block(middle - 2.0, middle + 2.0))], ..Default::default() };
				let light_box = LightBox::at((middle / chunk).floor() * chunk, (middle / chunk).floor() * chunk);
				for sun in [None, Some(Vec3::new(0.3, 0.9, 0.3).normalize())] {
					// (none at all where the box's own span is lost too)
					let Some(grid) = build_in(&scene, None, false, sun, Some(light_box)) else {
						assert!(far > 5.0e9, "{middle}");
						continue;
					};
					assert!(grid.dims.iter().all(|&n| n >= 1), "{middle}: {:?}", grid.dims);
					assert_eq!(grid.values.len(), grid.dims.iter().product::<usize>());
				}
			}
		}
	}

	#[test]
	fn parts_side_by_side_fill_a_voxel_together() {
		// two halves of every voxel from two parts close the layer below as one roof would
		let left = block(Vec3::new(-24.0, 8.0, -24.0), Vec3::new(0.0, 9.0, 24.0));
		let halves: Vec<Part> = (0..12).map(|k| block(Vec3::new(-24.0 + 4.0 * k as f32, 8.0, -24.0), Vec3::new(-22.0 + 4.0 * k as f32, 9.0, 24.0))).collect();
		let mut parts = vec![left];
		parts.extend(halves.iter().map(|part| {
			let mut part = part.clone();
			part.cframe.translation.x += 2.0;
			part
		}));
		parts.extend(halves);
		let grid = build(&Scene { parts: parts.into_iter().map(Arc::new).collect(), ..Default::default() }).unwrap();
		assert_eq!(at(&grid, Vec3::new(-10.0, 6.0, 2.0)), 0.0);
		assert_eq!(at(&grid, Vec3::new(10.0, 6.0, 2.0)), 0.0);
		// slats 1 wide every 2 studs: half of each voxel, 1 - 0.5^4 under them
		let slats = (0..24).map(|k| Arc::new(block(Vec3::new(-24.0 + 2.0 * k as f32, 8.0, -24.0), Vec3::new(-23.0 + 2.0 * k as f32, 9.0, 24.0)))).collect();
		let grid = build(&Scene { parts: slats, ..Default::default() }).unwrap();
		assert!((at(&grid, Vec3::new(2.0, 6.0, 2.0)) - 0.9375).abs() < 0.003);
	}

	#[test]
	fn an_upright_sheet_fills_part_of_its_voxels() {
		// lg-specular: an 80 x 40 x 0.5-stud wall darkens the open grid in front of it; slats
		// (parts_side_by_side_fill_a_voxel_together) keep their share
		let wall = block(Vec3::new(-40.0, -20.0, 6.25), Vec3::new(40.0, 20.0, 6.75));
		let grid = build(&Scene { parts: vec![Arc::new(wall)], ..Default::default() }).unwrap();
		assert!(at(&grid, Vec3::new(0.0, -10.0, 2.0)) < 0.95);
		// the light-grid fixture's "shapes" in the engine: a roof of sheets 0.5 thick, 4 tall through the layer from 8 to
		// 12, one in the middle of each column of voxels, leaves the voxels below SHEET of the light (the sheets'
		// coverage alone, 0.125, left them open; filling the voxels across their thickness closed them); turned 45
		// degrees alike, sheets 2 studs long one in each voxel half as much
		let sheets = |length: f32, turn: f32| -> Vec<Arc<Part>> {
			let mut parts = Vec::new();
			for i in -3..3 {
				for k in -3..3 {
					if length < 24.0 || k == 0 {
						let centre = Vec3::new(4.0 * i as f32 + 2.0, 10.0, if length < 24.0 { 4.0 * k as f32 + 2.0 } else { 0.0 });
						let mut sheet = block(Vec3::new(-0.25, -2.0, -length / 2.0), Vec3::new(0.25, 2.0, length / 2.0));
						sheet.cframe = Affine3A::from_rotation_translation(glam::Quat::from_rotation_y(turn.to_radians()), centre);
						parts.push(Arc::new(sheet));
					}
				}
			}
			parts
		};
		let below = |parts: Vec<Arc<Part>>| at(&build(&Scene { parts, ..Default::default() }).unwrap(), Vec3::new(2.0, 6.0, 2.0));
		let full = 1.0 - SHEET.powi(4);
		let long = below(sheets(24.0, 0.0));
		assert!((long - full).abs() < 0.01, "a roof of sheets: {long} below, {full} for voxels {SHEET} full");
		let turned = below(sheets(24.0, 45.0));
		assert!((turned - full).abs() < 0.1, "turned 45 degrees: {turned} below");
		let short = below(sheets(2.0, 0.0));
		let half = 1.0 - (SHEET / 2.0).powi(4);
		assert!((short - half).abs() < 0.01, "sheets 2 studs long: {short} below, {half} for voxels {} full", SHEET / 2.0);
		// each layer of a sheet takes its amount again ("walls": down a tall wall's face as in front of full voxels): sheets
		// from 4 to 12 close the layer under their top one
		let tall: Vec<Arc<Part>> = sheets(24.0, 0.0)
			.into_iter()
			.map(|sheet| {
				let mut sheet = (*sheet).clone();
				sheet.size.y = 8.0;
				sheet.cframe.translation.y = 8.0;
				Arc::new(sheet)
			})
			.collect();
		assert_eq!(at(&build(&Scene { parts: tall, ..Default::default() }).unwrap(), Vec3::new(2.0, 2.0, 2.0)), 0.0, "under sheets rising through two layers");
		// "lean": sheets from 8 up to 13, a stud over the layer from 8 to 12, leave the floor 0.417 of the sky in the client
		// (0.70 off the 0.825 the next layer leaves), up to 14 none of it (off 0.65)
		let over = |top: f32| -> f32 {
			let parts = sheets(24.0, 0.0)
				.into_iter()
				.map(|sheet| {
					let mut sheet = (*sheet).clone();
					sheet.size.y = top - 8.0;
					sheet.cframe.translation.y = (top + 8.0) / 2.0;
					Arc::new(sheet)
				})
				.collect();
			below(parts)
		};
		let a_stud_over = over(13.0);
		assert!((a_stud_over - 0.417).abs() < 0.02, "sheets a stud over the layer: {a_stud_over} below, 0.417 in the client");
		assert!(over(14.0) < 0.01, "sheets 2 studs over the layer: {} below", over(14.0));
		assert!((over(11.0) - 0.924).abs() < 0.01, "sheets 3 studs tall: {} below, 0.924 in the client", over(11.0));
	}

	/// Where a wall ends under a roof in one voxel, the larger of what they cover seen from above and the wall's side share fills it
	/// ([`Cover`]): strips of roof over half of every voxel of a layer, beside walls half a stud thick that stand 2 studs into it, leave
	/// 1 - (0.5 + 0.125 x 0.5) of the light, not the half the strips leave times the 0.65 the walls alone do.
	#[test]
	fn a_wall_under_a_roof_does_not_count_on_top_of_it() {
		let mut parts = Vec::new();
		for i in -3..3 {
			let x = 4.0 * i as f32;
			parts.push(Arc::new(block(Vec3::new(x, 10.0, -12.0), Vec3::new(x + 2.0, 10.5, 12.0))));
			parts.push(Arc::new(block(Vec3::new(x + 2.0, 0.0, -12.0), Vec3::new(x + 2.5, 10.0, 12.0))));
		}
		let below = |parts: Vec<Arc<Part>>| at(&build(&Scene { parts, ..Default::default() }).unwrap(), Vec3::new(2.0, 6.0, 2.0));
		let seen = |through: f32| 1.0 - (1.0 - through).powi(4);
		let walls: Vec<Arc<Part>> = parts.iter().skip(1).step_by(2).cloned().collect();
		assert!((below(walls.clone()) - seen(1.0 - SHEET / 2.0)).abs() < 0.01, "the walls alone: {}", below(walls));
		let both = below(parts);
		assert!((both - seen(1.0 - 0.5625)).abs() < 0.01, "under roof and walls: {both}, {} expected, {} one on top of the other", seen(1.0 - 0.5625), seen(0.5 * (1.0 - SHEET / 2.0)));
	}

	/// Roofs that let some light by, one under the other, each take a fixed amount off ([`pass`]): the floor under them in Roblox
	/// Studio (studio-automation, 2026-12-20; OutdoorAmbient alone), from under the middle out past the edge at x = 32.
	#[test]
	fn roofs_in_two_layers_close_the_sky_as_studios_do() {
		let roof = |low: f32, high: f32, through: f32| {
			let mut part = block(Vec3::new(-32.0, low, -32.0), Vec3::new(32.0, high, 32.0));
			part.transparency = through;
			vec![Arc::new(part)]
		};
		let slats = |low: f32| -> Vec<Arc<Part>> { (0..32).map(|k| Arc::new(block(Vec3::new(-32.0 + 2.0 * k as f32, low, -32.0), Vec3::new(-31.0 + 2.0 * k as f32, low + 1.0, 32.0)))).collect() };
		let floor = || Arc::new(block(Vec3::new(-128.0, -1.0, -128.0), Vec3::new(128.0, 0.0, 128.0)));
		for (name, roofs, studio) in [
			("two of Transparency 0.5", [roof(8.0, 9.0, 0.5), roof(12.0, 13.0, 0.5)].concat(), [0.016, 0.137, 0.531, 0.896, 0.979]),
			("two of slats", [slats(8.0), slats(12.0)].concat(), [0.047, 0.164, 0.547, 0.901, 0.979]),
			("one layer of slats", slats(8.0), [0.936, 0.936, 0.956, 0.985, 1.0]),
			("one across a grid line", roof(11.2, 12.2, 0.0), [0.0, 0.059, 0.460, 0.903, 0.978]),
		] {
			let grid = build(&Scene { parts: roofs.into_iter().chain([floor()]).collect(), ..Default::default() }).unwrap();
			for (x, studio) in [0.0f32, 24.0, 28.0, 32.0, 36.0].into_iter().zip(studio) {
				// (as the floor reads it: 6 studs up, between the middles of the voxels beside x; alike along Z)
				let ours = (at(&grid, Vec3::new(x - 2.0, 6.0, 2.0)) + at(&grid, Vec3::new(x + 2.0, 6.0, 2.0))) / 2.0;
				assert!((ours - studio).abs() < 0.05, "under {name} at x {x}: {ours} open, {studio} in Studio");
			}
		}
	}

	/// Two rooms side by side in Roblox Studio (studio-automation, 2026-12-20; OutdoorAmbient alone), open at the front, their walls
	/// 0.5 and 1 stud thick flush under roofs a stud thick: how open the back wall is, 2 studs from the room's outer side wall, and
	/// the middle of the floor. A sheet takes a fixed amount of the light in every layer it stands in: as a share of what enters,
	/// whole only 2 studs under its top, the middles of the back walls were 0.68 / 0.72 / 0.69 / 0.66 and 0.62 / 0.65 / 0.61 / 0.58
	/// open 1, 2.5, 4 and 5.5 studs up, for 0.57 / 0.62 / 0.63 / 0.65 and 0.50 / 0.54 / 0.55 / 0.56.
	///
	/// The pictures hold more than the grid's light: that Studio (0.751.0.7511587) draws the ambient occlusion though the scene
	/// sets AmbientOcclusionIntensity to 0 and it reads back 0. The thin-walled room without its roof, from the same camera, is 0.925
	/// open where the back wall's middle is a stud up and 0.97 above, along the nearer wall's outline; over 66 places r-object is
	/// 0.009 rms off that picture with its own occlusion and 0.051 without. So sixteen of the places read here are ones the roofless
	/// room shows as open as its grid. Over a lattice of 146 such places in sight in the two rooms the light in whole steps
	/// ([`mean_of_eight`]) is 0.005 rms off and 0.011 at most, exact fractions 0.007 and 0.014.
	///
	/// The other eight, the middles of the back walls, get the least light and are darkened in the pictures: 0.545 / 0.612 / 0.624 /
	/// 0.635 and 0.483 / 0.535 / 0.544 / 0.552 there. Here that darkening is taken off: what the roofless room's picture shows at
	/// the same place over its grid's light, 0.945 / 0.973 / 0.972 / 0.972. The right wall's is not recorded, only the left room
	/// stood without its roof: it takes the left wall's, mirrored. Whole steps are 0.001 off on the left and 0.009 at most on the
	/// right, exact fractions 0.012 and 0.015.
	#[test]
	fn the_walls_of_a_room_let_in_as_little_of_the_sky_as_studios() {
		let about = |centre: [f32; 3], size: [f32; 3]| {
			let (centre, half) = (Vec3::from(centre), Vec3::from(size) / 2.0);
			Arc::new(block(centre - half, centre + half))
		};
		let scene = Scene {
			parts: vec![
				about([0.0, -0.5, 0.0], [400.0, 1.0, 400.0]),
				about([-17.25, 4.0, -4.0], [0.5, 8.0, 16.0]),
				about([-6.75, 4.0, -4.0], [0.5, 8.0, 16.0]),
				about([-12.0, 4.0, -12.25], [11.0, 8.0, 0.5]),
				about([-12.0, 8.5, -4.25], [11.0, 1.0, 16.5]),
				about([6.5, 4.0, -4.0], [1.0, 8.0, 16.0]),
				about([17.5, 4.0, -4.0], [1.0, 8.0, 16.0]),
				about([12.0, 4.0, -12.5], [12.0, 8.0, 1.0]),
				about([12.0, 8.5, -4.5], [12.0, 1.0, 17.0]),
			],
			..Default::default()
		};
		let grid = build(&scene).unwrap();
		// (as a surface reads it: 6 studs out, between the voxels' middles)
		let read = |point: Vec3| -> f32 {
			let from = (point - grid.origin) / VOXEL - Vec3::splat(0.5);
			let (low, part) = (from.floor(), from - from.floor());
			(0..8)
				.map(|corner| {
					let step = Vec3::new((corner & 1) as f32, (corner >> 1 & 1) as f32, (corner >> 2 & 1) as f32);
					let share = (Vec3::ONE - step) * (Vec3::ONE - part) + step * part;
					share.element_product() * at(&grid, grid.origin + (low + step + Vec3::splat(0.5)) * VOXEL)
				})
				.sum()
		};
		for (side, wall, floor) in [(-1.0, [0.674, 0.703, 0.716, 0.729], [0.868, 0.662, 0.810, 0.957]), (1.0, [0.610, 0.633, 0.647, 0.660], [0.816, 0.571, 0.755, 0.941])] {
			let wall = [1.5, 2.5, 4.0, 5.5].into_iter().zip(wall).map(|(height, studio)| (Vec3::new(15.0 * side, height, -6.0), studio));
			let floor = [-9.0, -4.0, 0.0, 2.0].into_iter().zip(floor).map(|(z, studio)| (Vec3::new(12.0 * side, 6.0, z), studio));
			// (the middle of the back wall, the occlusion's darkening taken off)
			let middle = if side < 0.0 { [0.577, 0.629, 0.642, 0.653] } else { [0.511, 0.550, 0.560, 0.567] };
			let middle = [1.0, 2.5, 4.0, 5.5].into_iter().zip(middle).map(|(height, studio)| (Vec3::new(12.0 * side, height, -6.0), studio));
			for (point, studio) in wall.chain(floor).chain(middle) {
				let ours = read(point);
				assert!((ours - studio).abs() < 0.01, "6 studs out from the surface, at {point}: {ours} open, {studio} in Studio");
			}
		}
	}

	/// The light-grid fixture's "slant" in a Roblox client (0.747, 2026-12-02): rows of sheets 4 x 24, one in the middle of
	/// each column of voxels, through the layer from 8 to 12 and leaning off upright, leave the floor under them as voxels
	/// filled by the larger of the share of the voxel's side they cover (their height in it, thickness and all, 0.70 of it
	/// as upright) and the share of its cross-section they cover seen from above:
	/// 0.05 thick leaning 30 / 45 / 60 degrees 170 / 159 / 117 of 255 (open 181, upright 161), 0.5 thick 166 / 142 / 81;
	/// both sides alike (-45 as 45). r-object took a turned box by its stud cells' middles alone: 176 at 30 degrees, closed at 60.
	#[test]
	fn a_leaning_sheet_fills_by_its_side_or_from_above() {
		let below = |lean: f32, thick: f32| -> f32 {
			let parts = (-3..3)
				.map(|i| {
					let mut sheet = block(Vec3::new(-thick / 2.0, -2.0, -12.0), Vec3::new(thick / 2.0, 2.0, 12.0));
					sheet.cframe = Affine3A::from_rotation_translation(glam::Quat::from_rotation_z(lean.to_radians()), Vec3::new(4.0 * i as f32 + 2.0, 10.0, 0.0));
					Arc::new(sheet)
				})
				.collect();
			at(&build(&Scene { parts, ..Default::default() }).unwrap(), Vec3::new(2.0, 6.0, 2.0))
		};
		let side = |lean: f32, thick: f32| SHEET * (4.0 * lean.to_radians().cos() + thick * lean.to_radians().sin()) / 4.0;
		let above = |lean: f32, thick: f32| (4.0 * lean.to_radians().sin() + thick * lean.to_radians().cos()) / 4.0;
		for (lean, thick, share) in [(30.0, 0.05, side(30.0, 0.05)), (30.0, 0.5, side(30.0, 0.5)), (45.0, 0.05, above(45.0, 0.05)), (-45.0, 0.5, above(45.0, 0.5)), (60.0, 0.5, above(60.0, 0.5))] {
			let expected = 1.0 - share.powi(4);
			let got = below(lean, thick);
			assert!((got - expected).abs() < 0.01, "sheets {thick} thick leaning {lean}: {got} below, {expected} for voxels {share} full");
		}
	}

	/// The fixture's "slant" under the sun 50 degrees up along -X, seen from far above (past the shadow maps): the floor
	/// under the row of sheets 0.05 thick leaning 10 degrees is as dark as under the upright row (26 and 55 of 255 between
	/// the middle sheets, open 211), where r-object's cells' middles left it in the sun.
	#[test]
	fn a_leaning_sheet_shades_the_sun_as_an_upright_one() {
		let shade = |lean: f32| -> f32 {
			let mut parts: Vec<Arc<Part>> = (-3..3)
				.map(|i| {
					let mut sheet = block(Vec3::new(-0.025, -2.0, -12.0), Vec3::new(0.025, 2.0, 12.0));
					sheet.cframe = Affine3A::from_rotation_translation(glam::Quat::from_rotation_z(lean.to_radians()), Vec3::new(4.0 * i as f32 + 2.0, 10.0, 0.0));
					Arc::new(sheet)
				})
				.collect();
			parts.push(Arc::new(block(Vec3::new(-20.0, -1.0, -20.0), Vec3::new(20.0, 0.0, 20.0))));
			let mut scene = Scene { parts, ..Default::default() };
			(scene.environment.clock_time, scene.environment.geographic_latitude) = (14.667, 23.5);
			sun_read(&build(&scene).unwrap(), Vec3::new(4.0, 6.0, 0.0))
		};
		let (upright, leaning) = (shade(0.0), shade(10.0));
		assert!(upright < 0.3 && leaning < 0.3, "the floor under the rows: upright {upright}, leaning 10 degrees {leaning}");
	}

	/// The light-grid fixture's "shapes" in the engine (0.747), floors under 24 x 4 x 24 parts drawn by SpecialMeshes, 10 studs
	/// up: a Brick at Scale 0.5 across leaves the floor nearly open (the part's box closed it), a Cylinder (along X,
	/// 4 across) leaves it open, a Wedge closes the floor under its high side and not its low one, a Head closes a disc;
	/// a CylinderMesh, standing along Y 24 across, closes most of the floor under its middle and not its box's corners.
	#[test]
	fn special_meshes_fill_the_shapes_they_draw() {
		let special = |mesh_type: u32, size: Vec3, scale: Vec3| {
			let mut part = block(-size / 2.0 + Vec3::new(0.0, 10.0, 0.0), size / 2.0 + Vec3::new(0.0, 10.0, 0.0));
			part.geometry = Geometry::Special { mesh_type, mesh: None, scale, offset: Vec3::ZERO };
			build(&Scene { parts: vec![Arc::new(part)], ..Default::default() }).unwrap()
		};
		let slab = Vec3::new(24.0, 4.0, 24.0);
		assert_eq!(at(&special(mesh_type::BRICK, slab, Vec3::ONE), Vec3::new(2.0, 6.0, 2.0)), 0.0, "a Brick fills its box");
		assert!(at(&special(mesh_type::BRICK, slab, Vec3::new(0.5, 1.0, 0.5)), Vec3::new(2.0, 6.0, 2.0)) > 0.5, "a Brick at Scale 0.5 fills half its part across");
		assert!(at(&special(mesh_type::CYLINDER, slab, Vec3::ONE), Vec3::new(2.0, 6.0, 2.0)) > 0.99, "a Cylinder 4 across along X");
		// a CylinderMesh stands along Y: 24 across, it closes most of the floor under its middle (the Cylinder above, lying
		// along X 4 across, leaves it open) and leaves its box's corners open (below)
		let upright = special(mesh_type::CYLINDER_MESH, slab, Vec3::ONE);
		let under = at(&upright, Vec3::new(2.0, 6.0, 2.0));
		assert!(under < 0.5, "a CylinderMesh 24 across over the floor: {under}");
		let wedge = special(mesh_type::WEDGE, Vec3::new(24.0, 12.0, 24.0), Vec3::ONE);
		assert!(at(&wedge, Vec3::new(2.0, 2.0, 6.0)) < at(&wedge, Vec3::new(2.0, 2.0, -10.0)), "a Wedge rises towards +Z");
		let head = special(mesh_type::HEAD, slab, Vec3::ONE);
		assert_eq!(at(&head, Vec3::new(2.0, 6.0, 2.0)), 0.0, "a Head closes the floor under its middle");
		let block_roof = build(&Scene { parts: vec![Arc::new(block(Vec3::new(-12.0, 8.0, -12.0), Vec3::new(12.0, 12.0, 12.0)))], ..Default::default() }).unwrap();
		let open = |grid: &LightGrid| grid.values.iter().map(|&value| value as u32).sum::<u32>();
		assert!(open(&head) > open(&block_roof), "a Head's disc leaves its box's corners open");
		assert!(open(&upright) > open(&block_roof), "a CylinderMesh leaves its box's corners open");
	}

	/// The grid's sun read as a surface reads it (shaders/shadow.wgsl `light_grid_sun`): trilinear between voxel
	/// centres, 1 outside the grid.
	fn sun_read(grid: &LightGrid, point: Vec3) -> f32 {
		let sun = grid.sun.as_ref().expect("a sun channel");
		let [nx, ny, nz] = grid.dims;
		let u = (point - grid.origin) / VOXEL - Vec3::splat(0.5);
		let base = u.floor();
		let f = u - base;
		let mut total = 0.0;
		for corner in 0..8 {
			let offset = Vec3::new((corner & 1) as f32, ((corner >> 1) & 1) as f32, ((corner >> 2) & 1) as f32);
			let weight = (0..3).map(|axis| if offset[axis] > 0.5 { f[axis] } else { 1.0 - f[axis] }).product::<f32>();
			let v = base + offset;
			let value = if v.min_element() < 0.0 || v.x >= nx as f32 || v.y >= ny as f32 || v.z >= nz as f32 {
				1.0
			} else {
				sun[v.x as usize + nx * (v.y as usize + ny * v.z as usize)] as f32 / 255.0
			};
			total += weight * value;
		}
		total
	}

	/// The sun's light through the grid (render::lightgrid propagate_sun): a 48 x 1 x 48 roof 16 studs up, the sun 46.7
	/// degrees up towards -X (ClockTime 14.667 at the default latitude). The voxels under the roof's middle are in its
	/// shade, those under its edge towards the sun lighter than under the edge away from it, and past that edge the shade
	/// goes on (the light-grid fixture's "roof" at graphics quality 1 in the engine: offset along the sun), where the sky's
	/// visibility is closed under all of it. The channel is there whether the scene draws the shadow maps or not (past
	/// their reach the client shades the sun by it at every level).
	#[test]
	fn the_grid_passes_the_sun_along_its_direction() {
		let roof = block(Vec3::new(-24.0, 16.0, -24.0), Vec3::new(24.0, 17.0, 24.0));
		let mut scene = Scene { parts: vec![Arc::new(roof)], ..Default::default() };
		(scene.environment.clock_time, scene.environment.geographic_latitude) = (14.667, 41.733);
		let with_maps = build(&scene).unwrap().sun.expect("a sun channel with the shadow maps too");
		scene.environment.sun_shadow_maps = false;
		let grid = build(&scene).unwrap();
		assert_eq!(grid.sun.as_ref(), Some(&with_maps), "the same channel without the maps");
		// the voxels of the layer under the roof's (8 to 12)
		let sun = |x: f32| {
			let v = ((Vec3::new(x, 10.0, 2.0) - grid.origin) / VOXEL).floor();
			let [nx, ny, _] = grid.dims;
			grid.sun.as_ref().expect("a sun channel")[v.x as usize + nx * (v.y as usize + ny * v.z as usize)] as f32 / 255.0
		};
		assert_eq!(at(&grid, Vec3::new(14.0, 10.0, 2.0)), 0.0, "the sky closed");
		assert!(sun(0.0) < 0.05, "under the roof's middle: {}", sun(0.0));
		assert!(sun(-22.0) > sun(22.0) + 0.4, "the edge towards the sun lighter: {} against {}", sun(-22.0), sun(22.0));
		assert!(sun(26.0) < 0.5, "past the edge away from the sun, shaded: {}", sun(26.0));
		assert!(sun(-30.0) > 0.99, "past the edge towards the sun, lit: {}", sun(-30.0));
	}

	#[test]
	fn the_grid_only_carries_the_active_light_above_the_horizon() {
		let mut scene = Scene::default();
		scene.environment.environment_diffuse_scale = 1.0;
		for (clock, latitude, above) in [(4.74, 38.0, true), (4.82, 38.0, false), (19.18, 38.0, false), (19.22, 38.0, true), (19.68, -55.9, false), (19.73, -86.9, true)] {
			(scene.environment.clock_time, scene.environment.geographic_latitude) = (clock, latitude);
			assert_eq!(grid_sun(&scene).is_some(), above, "{clock} o'clock, latitude {latitude}");
		}
		scene.environment.clock_time = 19.0;
		scene.environment.environment_diffuse_scale = 0.0;
		assert_eq!(grid_sun(&scene), None);
	}

	/// The Roblox client's voxel sun round occupied voxels (0.747, graphics quality 5, fixtures/quality-levels.luau, the sun
	/// 26 degrees up), read 6 studs along the normal as a surface reads it: a block one layer tall on a floor leaves the
	/// floor beside it in the sun (`sunfield`: 1.00 from 2 studs past it; P23's sweep across the layers 0.73), a block two
	/// layers tall shades it (0.34, 0.47, 0.58 at 2, 4 and 6 studs past it); a 4 x 4 bar 16 studs up casts a shadow that
	/// leaves it nearly level and sinks a stud for every four along X (`sunslice` a1: 0.61 ten studs past the bar at its
	/// height, the sweep 0.85), and under a sun 60 degrees up towards +Z falls straight down, sharp.
	#[test]
	fn a_low_sun_crosses_the_layers() {
		let floor = || block(Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0));
		let low = |parts: Vec<Part>| {
			let mut scene = Scene { parts: parts.into_iter().map(Arc::new).collect(), ..Default::default() };
			(scene.environment.clock_time, scene.environment.geographic_latitude) = (16.2, 38.0);
			scene
		};
		let scene = low(vec![floor(), block(Vec3::new(8.0, 0.0, 8.0), Vec3::new(12.0, 4.0, 12.0)), block(Vec3::new(-24.0, 0.0, -24.0), Vec3::new(-16.0, 8.0, -16.0))]);
		let sun = grid_sun(&scene).unwrap();
		assert!(sun.x.abs() > sun.y, "the sun is low: {sun}");
		let grid = build(&scene).unwrap();
		// along the sun's bearing from each block's far side, the floor read 6 studs up
		let bearing = Vec3::new(-sun.x, 0.0, -sun.z).normalize();
		let past = |middle: Vec3, half: f32, distance: f32| sun_read(&grid, middle + bearing * (half * (bearing.x.abs() + bearing.z.abs()) + distance) + Vec3::Y * 6.0);
		for distance in [2.0, 4.0, 8.0] {
			let beside = past(Vec3::new(10.0, 0.0, 10.0), 2.0, distance);
			assert!(beside > 0.98, "a block one layer tall, {distance} studs past it: {beside}");
		}
		let (two, six) = (past(Vec3::new(-20.0, 0.0, -20.0), 4.0, 2.0), past(Vec3::new(-20.0, 0.0, -20.0), 4.0, 6.0));
		assert!(two > 0.2 && two < 0.45 && six > two + 0.15 && six < 0.75, "a block two layers tall: {two} 2 studs past, {six} 6");
		// the bar: x 0 to 4, 16 to 20 up, 32 studs along Z
		let scene = low(vec![floor(), block(Vec3::new(0.0, 16.0, -16.0), Vec3::new(4.0, 20.0, 16.0))]);
		let grid = build(&scene).unwrap();
		let level = sun_read(&grid, Vec3::new(14.0, 18.0, 0.0));
		assert!(level > 0.5 && level < 0.7, "ten studs past the bar at its height: {level}");
		let mut scene = scene;
		(scene.environment.clock_time, scene.environment.geographic_latitude) = (12.0, 53.5);
		let grid = build(&scene).unwrap();
		let (under, beside) = (sun_read(&grid, Vec3::new(2.0, 8.0, 0.0)), sun_read(&grid, Vec3::new(6.0, 8.0, 0.0)));
		assert!(under < 0.1 && beside > 0.95, "the sun 60 degrees up: under the bar {under}, a stud past its side {beside}");
	}

	/// What fills a voxel comes off the sun's light as a fixed amount, as off the sky's: two roofs that let half of it by each,
	/// one under the other, let none by, where a share of a share left a quarter. One alone lets its half by.
	#[test]
	fn two_half_open_roofs_let_no_sun_by() {
		let roof = |bottom: f32| {
			let mut roof = block(Vec3::new(-32.0, bottom, -32.0), Vec3::new(32.0, bottom + 4.0, 32.0));
			roof.transparency = 0.5;
			roof
		};
		let under = |roofs: Vec<Part>| {
			// the floor takes the grid down past the voxel that is read; without one it ends two voxels under the lowest roof
			let floor = block(Vec3::new(-32.0, -1.0, -32.0), Vec3::new(32.0, 0.0, 32.0));
			let mut scene = Scene { parts: roofs.into_iter().chain([floor]).map(Arc::new).collect(), ..Default::default() };
			(scene.environment.clock_time, scene.environment.geographic_latitude) = (12.0, 23.5);
			assert!(grid_sun(&scene).unwrap().y > 0.99, "the sun overhead");
			sun_read(&build(&scene).unwrap(), Vec3::new(2.0, 10.0, 2.0))
		};
		let (one, two) = (under(vec![roof(24.0)]), under(vec![roof(24.0), roof(16.0)]));
		assert!((one - 0.5).abs() < 0.02, "one roof: {one}");
		assert!(two < 0.02, "two roofs: {two}");
	}

	/// The sun's light goes from voxel to voxel in whole bytes, rounded up ([`whole_byte`]): behind a closed voxel, half of it from
	/// the voxel before and half from the open one above, the shade halves at each step and is gone after eight (the exact halves
	/// would leave it a byte darker from the third voxel on).
	#[test]
	fn the_sun_passes_in_bytes_rounded_up() {
		let mut transmission = [1.0f32; 10];
		transmission[9] = 0.0;
		let mut values = propagate_sun(&transmission, [10, 1, 1], Vec3::new(1.0, 1.0, 0.0).normalize(), None);
		values.reverse();
		assert_eq!(values, [255, 128, 192, 224, 240, 248, 252, 254, 255, 255]);
	}

	/// An upright sheet fills the voxel its top edge stands in by its whole share for the sun (`sunfield`, `sunslice`: walls
	/// 8 x 8 and 0.2, 1 and 2 thick on a floor shade the faces turned from the sun behind them alike, 0.19 / 0.29 / 0.41 /
	/// 0.59 of the light without the grid 1 / 3 / 5 / 7 studs up): 6 studs behind a 0.2-stud sheet 0.31 / 0.53 of the
	/// sun 5 / 7 studs up, with the sky's two thirds in its top voxel 0.47 / 0.67. The sky's visibility keeps its two
	/// thirds (an_upright_sheet_fills_part_of_its_voxels).
	#[test]
	fn an_upright_sheet_takes_the_sun_whole_where_its_top_stands() {
		let mut scene = Scene { parts: vec![Arc::new(block(Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0))), Arc::new(block(Vec3::new(1.9, 0.0, -12.0), Vec3::new(2.1, 8.0, 12.0)))], ..Default::default() };
		(scene.environment.clock_time, scene.environment.geographic_latitude) = (16.2, 38.0);
		let grid = build(&scene).unwrap();
		let behind = |height: f32| sun_read(&grid, Vec3::new(8.1, height, 0.0));
		assert!(behind(5.0) < 0.36 && behind(7.0) < 0.6, "behind the sheet 5 and 7 studs up: {} {}", behind(5.0), behind(7.0));
		assert!(behind(1.0) < behind(5.0) && behind(5.0) < behind(7.0));
	}

	/// What a voxel takes off a sun overhead ([`SunCover`]): pieces in one voxel each, 16 studs over a floor, whose light 6 studs up is the
	/// voxel's (studio-automation ro-surf-1223/suncover, Roblox 0.751, in 255ths, each read within 3): what a part covers seen from above,
	/// whatever its height, the parts added up.
	#[test]
	fn a_voxel_takes_off_an_overhead_sun_what_its_parts_cover_from_above() {
		/// A piece's lowest and highest corner
		type Piece = ([f32; 3], [f32; 3]);
		let wall = |x: f32, height: f32, thick: f32| ([x - thick / 2.0, 0.0, -8.0], [x + thick / 2.0, height, 8.0]);
		let roof = |from: f32, to: f32, y: f32| ([from, y, -8.0], [to, y + 0.5, 8.0]);
		let across = ([0.0, 0.0, 1.75], [4.0, 4.0, 2.25]);
		let corner = [([0.0, 2.0, 0.0], [2.0, 2.5, 2.0]), ([1.75, 0.0, 0.0], [2.25, 2.0, 2.0]), ([0.0, 0.0, 1.75], [2.0, 2.0, 2.25])];
		let recorded: [(&str, Vec<Piece>, f32); 14] = [
			("a wall 1 tall", vec![wall(2.0, 1.0, 0.5)], 30.9),
			("2 tall", vec![wall(2.0, 2.0, 0.5)], 30.4),
			("4 tall", vec![wall(2.0, 4.0, 0.5)], 31.4),
			("0.2 thick", vec![wall(2.0, 4.0, 0.2)], 11.7),
			("2 thick", vec![wall(2.0, 4.0, 2.0)], 126.8),
			("on the voxels' border", vec![wall(0.0, 4.0, 0.5)], 14.8),
			("two walls", vec![wall(1.0, 4.0, 0.5), wall(3.0, 4.0, 0.5)], 61.2),
			("crossed walls", vec![wall(2.0, 4.0, 0.5), across], 61.6),
			("half a roof", vec![roof(0.0, 2.0, 2.0)], 126.4),
			("and a wall at its edge", vec![roof(0.0, 2.0, 2.0), wall(2.0, 2.0, 0.5)], 157.1),
			("and a wall under it", vec![roof(0.0, 2.0, 2.0), wall(1.0, 2.0, 0.5)], 156.9),
			("two half roofs, one over the other", vec![roof(0.0, 2.0, 1.0), roof(0.0, 2.0, 3.0)], 252.6),
			("a room's corner", corner.to_vec(), 92.6),
			("a block 1 tall", vec![([0.0, 0.0, -8.0], [4.0, 1.0, 8.0])], 253.8),
		];
		for (name, pieces, taken) in recorded {
			let mut parts = vec![Arc::new(block(Vec3::new(-32.0, -1.0, -32.0), Vec3::new(32.0, 0.0, 32.0)))];
			parts.extend(pieces.into_iter().map(|(low, high)| Arc::new(block(Vec3::from(low) + Vec3::Y * 16.0, Vec3::from(high) + Vec3::Y * 16.0))));
			let mut scene = Scene { parts, ..Default::default() };
			(scene.environment.clock_time, scene.environment.geographic_latitude) = (12.0, 23.5);
			let got = 255.0 * (1.0 - sun_read(&build(&scene).unwrap(), Vec3::new(2.0, 6.0, 2.0)));
			assert!((got - taken).abs() < 3.0, "{name}: takes {got} of 255, {taken} in the recording");
		}
	}

	/// The sun's light under a roof half a stud thick over whole voxels, under four slanted suns (studio-automation ro-surf-1223/suncover,
	/// Roblox 0.751, in 255ths): in the middle what comes from above alone, in the voxels under its edge towards the sun what comes through
	/// one side too ([`sun_shares`]), and in the next what the roof's voxel lets by sideways, which is less the higher the sun stands
	/// ([`SunCover`]): one share per voxel closed it to every sun.
	#[test]
	fn a_roofs_edge_lets_a_slanted_sun_by_as_recorded() {
		let mut scene = Scene { parts: vec![Arc::new(block(Vec3::new(-64.0, -1.0, -64.0), Vec3::new(64.0, 0.0, 64.0))), Arc::new(block(Vec3::new(-24.0, 6.0, -24.0), Vec3::new(24.0, 6.5, 24.0)))], ..Default::default() };
		// ClockTime, latitude; the middle, the first and the second voxel from the edge along X, the first along Z
		for (clock, latitude, recorded) in [(15.5, 38.0, [88.2, 231.2, 115.5, 118.5]), (16.2, 38.0, [60.4, 236.3, 118.8, 90.1]), (13.2, 48.0, [166.5, 201.6, 166.9, 221.6]), (14.6, 50.0, [115.4, 197.0, 115.5, 176.4])] {
			(scene.environment.clock_time, scene.environment.geographic_latitude) = (clock, latitude);
			let grid = build(&scene).unwrap();
			let light = |x: f32, z: f32| 255.0 * sun_read(&grid, Vec3::new(x, 6.0, z));
			for (light, recorded) in [light(2.0, 2.0), light(-22.0, 2.0), light(-18.0, 2.0), light(2.0, 22.0)].into_iter().zip(recorded) {
				assert!((light - recorded).abs() < 3.0, "{clock} o'clock: {light} of 255, {recorded} in the recording");
			}
		}
	}

	/// What each side of a voxel is covered by: a wall across two voxels covers each by half its thickness' share, two walls in one voxel no
	/// more than its whole side, a half-transparent block half.
	#[test]
	fn the_covers_of_a_voxels_sides_stop_at_the_whole_side() {
		let sides = |parts: &[Part]| {
			let fillers: Vec<Filler> = parts.iter().map(|part| Filler::new(part, Fill::Box)).collect();
			SunCover::new(&fillers, Vec3::ZERO, [2, 1, 1]).sides
		};
		let wall = |x: f32| block(Vec3::new(x - 0.25, 0.0, 0.0), Vec3::new(x + 0.25, 4.0, 4.0));
		assert_eq!(sides(&[wall(4.0)]), [[127, 15, 15], [127, 15, 15]]);
		assert_eq!(sides(&[wall(1.0), wall(3.0)]), [[255, 62, 62], [0; 3]]);
		let mut glass = block(Vec3::ZERO, Vec3::new(4.0, 2.0, 4.0));
		glass.transparency = 0.5;
		assert_eq!(sides(&[glass]), [[63, 127, 63], [0; 3]]);
	}

	/// The light entering a layer, a voxel at a time, from the entering light and the transmission of the one above it.
	fn plain_layer(entering: &[u8], layer: &[f32], [nx, _, nz]: [usize; 3]) -> Vec<u8> {
		let at = |x: isize, z: isize| if x < 0 || z < 0 || x >= nx as isize || z >= nz as isize { OPEN } else { pass(entering[x as usize + nx * z as usize], layer[x as usize + nx * z as usize]) };
		let entering = |x: isize, z: isize| mean_of_eight([at(x - 1, z - 1), at(x - 1, z), at(x - 1, z + 1), at(x, z - 1), at(x, z + 1), at(x + 1, z - 1), at(x + 1, z), at(x + 1, z + 1)]);
		(0..nx * nz).map(|voxel| entering((voxel % nx) as isize, (voxel / nx) as isize)).collect()
	}

	/// The corners are paired with corners and the sides with sides; each half is rounded up, never the whole.
	#[test]
	fn the_mean_of_eight_rounds_every_half_up() {
		assert_eq!(mean_of_eight([OPEN; 8]), OPEN);
		assert_eq!(mean_of_eight([0; 8]), 0);
		assert_eq!(mean_of_eight([1, 0, 0, 0, 0, 0, 0, 0]), 1);
		assert_eq!(mean_of_eight([OPEN, 0, 0, 0, 0, 0, 0, 0]), 32);
		// (corners 13 and 15, 14; sides 12 and 15, 14)
		assert_eq!(mean_of_eight([10, 11, 12, 13, 14, 15, 16, 17]), 14);
		// a wall is as light on each of its four sides: three neighbours beside it, two and three further out
		for [near, own, far] in [[0, 20, 21], [0, 63, 203], [0, 120, 125], [0, 248, 253]] {
			let along_x = mean_of_eight([near, near, near, own, own, far, far, far]);
			assert_eq!(along_x, mean_of_eight([far, far, far, own, own, near, near, near]));
			assert_eq!(along_x, mean_of_eight([near, own, far, near, far, near, own, far]));
			assert_eq!(along_x, mean_of_eight([far, own, near, far, near, far, own, near]));
		}
	}

	/// A wall 300 studs high and 400 wide in the open, its face away from the chunks' sides: the light 6 studs before it,
	/// 40 to 88 studs to each side of its middle, read between voxels as the shader does. Recorded under OutdoorAmbient alone (studio-automation sim-84ee404,
	/// ro-issues-1224/wall back-900, two takes alike) 900 frames after the wall was made. At 90 frames, as the scene board has it
	/// (shapes/block-huge), the light still changes, by up to 15 of 255: the heights read there were up to 0.021 too light.
	#[test]
	fn a_high_wall_stays_as_light_as_recorded() {
		let dims = [100, 64, 24];
		let [nx, ny, nz] = dims;
		let transmission: Vec<f32> = (0..nx * ny * nz).map(|voxel| if voxel / nx % nz < 4 { 0.0 } else { 1.0 }).collect();
		let values = propagate(&transmission, dims, &ChunkFloors::none(ny), None);
		for (height, recorded) in [(110.0, 0.994), (80.0, 0.937), (50.0, 0.886), (20.0, 0.840), (-20.0, 0.797), (-50.0, 0.781), (-80.0, 0.760), (-110.0, 0.749)] {
			// (the top voxel is that under y = 128, the second voxel out has its middle 6 studs before the wall)
			let above = (height + 128.0) / VOXEL - 0.5;
			let light = |layer: usize| f32::from(values[nx / 2 + nx * (layer + ny * 5)]) / 255.0;
			let read = light(above as usize) + (light(above as usize + 1) - light(above as usize)) * above.fract();
			assert!((read - recorded).abs() < 0.018, "{read} at {height}, recorded {recorded}");
		}
	}

	#[test]
	fn propagation_matches_the_plain_loop() {
		let dims = [7, 5, 6];
		let [nx, ny, nz] = dims;
		let mut seed = 7u32;
		let transmission: Vec<f32> = (0..nx * ny * nz)
			.map(|_| {
				seed ^= seed << 13;
				seed ^= seed >> 17;
				seed ^= seed << 5;
				(seed % 1000) as f32 / 999.0
			})
			.collect();
		let mut expected = vec![255u8; nx * ny * nz];
		let mut entering = vec![OPEN; nx * nz];
		for y in (0..ny).rev() {
			if y + 1 < ny {
				entering = plain_layer(&entering, &transmission[nx * nz * (y + 1)..nx * nz * (y + 2)], dims);
			}
			for (voxel, &light) in entering.iter().enumerate() {
				expected[voxel % nx + nx * (y + ny * (voxel / nx))] = ((1.0 - (1.0 - f32::from(light) / 255.0).powi(4)) * 255.0).round() as u8;
			}
		}
		assert_eq!(propagate(&transmission, dims, &ChunkFloors::none(dims[1]), None), expected);
	}

	#[test]
	fn separated_sky_changes_stop_at_an_opaque_layer() {
		// Move light on both sides of word boundaries and at the two grid edges.
		let dims = [193, 24, 49];
		let [nx, ny, nz] = dims;
		let plane = nx * nz;
		let floors = chunk_floors(Vec3::ZERO, dims, dims[1]);
		let mut transmission = vec![1.0; plane * ny];
		transmission[plane * 18..plane * 19].fill(0.0);
		let mut entering = vec![0; plane * ny];
		let mut values = propagate(&transmission, dims, &floors, Some(&mut entering));
		let changed = [(64, 21, 0), (0, 23, 0), (63, 23, 7), (127, 23, 33), (192, 23, 48)];
		let through = changed.map(|(x, y, z)| (x + nx * z + plane * y) as u32);
		for fraction in [0.0, 0.999_99, 1.0] {
			for &v in &through {
				transmission[v as usize] = fraction;
			}
			let mut reference = entering.clone();
			let mut bytes = values.clone();
			let mut previous = Change::NONE;
			update_sky_rectangle(&through, &mut reference, &transmission, &mut bytes, dims, &floors, &mut previous);
			let mut change = Change::NONE;
			let visited = update_sky(&through, &mut entering, &transmission, &mut values, dims, &floors, &mut change);
			assert_eq!(change, previous);
			assert_eq!(values, bytes);
			assert_eq!(entering, reference);
			assert!(visited < plane, "{visited} cells visited for five isolated changes");
		}
	}

	#[test]
	fn resident_grid_matches_fresh_after_edits() {
		let mut scene = Scene::default();
		let mut seed = 0x7124_a3b5u32;
		let mut random = || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			seed
		};
		let special = |mesh_type| Geometry::Special { mesh_type, mesh: None, scale: Vec3::ONE, offset: Vec3::ZERO };
		let kinds = [
			Geometry::Block,
			Geometry::Ball,
			Geometry::Cylinder,
			Geometry::Wedge,
			Geometry::CornerWedge,
			special(mesh_type::HEAD),
			special(mesh_type::SPHERE),
		];
		let floor = block(Vec3::new(-24.0, -1.0, -24.0), Vec3::new(24.0, 0.0, 24.0));
		let pillar = block(Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 36.0, 1.0));
		scene.parts.extend([Arc::new(floor), Arc::new(pillar)]);
		for i in 0..28 {
			let mut part = block(Vec3::ZERO, Vec3::new(8.0, 12.0, 8.0));
			part.geometry = kinds[i % kinds.len()].clone();
			if i == 7 || i == 14 {
				part.size.x = 0.25;
				if i == 14 {
					part.cframe.matrix3 = glam::Mat3A::from_rotation_z(0.25);
				}
			}
			part.transparency = (random() % 100) as f32 * 0.01;
			scene.parts.push(Arc::new(part));
		}
		let day = Some(Vec3::new(0.31, 0.73, -0.5).normalize());
		let mut grid = build_from(&scene, None, true, day).unwrap();
		grid.check(&scene, day, None);
		let mut sun = day;
		// (whole, then cut to a view's box whose side runs through the parts, then to another, then to one under the parts,
		// the sun kept above it)
		let boxes = [
			None,
			Some(LightBox::at(Vec3::new(512.0, 128.0, 0.0), Vec3::new(512.0, 128.0, 0.0))),
			Some(LightBox::at(Vec3::new(-512.0, 0.0, 512.0), Vec3::ZERO)),
			Some(LightBox::at(Vec3::new(0.0, -128.0, 0.0), Vec3::ZERO)),
		];
		for step in 0..600 {
			let light_box = boxes[step / 150];
			let pos = 2 + random() as usize % (scene.parts.len() - 2);
			match step % 15 {
				0..=2 => {
					let part = Arc::make_mut(&mut scene.parts[pos]);
					part.cframe.translation.x = (random() % 51) as f32 * 0.25 - 6.0;
					part.cframe.matrix3 = glam::Mat3A::from_rotation_y(step as f32 * 0.13);
				}
				3 => {
					Arc::make_mut(&mut scene.parts[pos]).size.y = (random() % 22) as f32 + 0.125;
				}
				4 | 5 => {
					Arc::make_mut(&mut scene.parts[pos]).transparency = if step % 15 == 4 { 1.0 } else { 0.33 };
				}
				6 => {
					let part = Arc::make_mut(&mut scene.parts[pos]);
					part.cast_shadow = !part.cast_shadow;
				}
				7 => {
					scene.parts.insert(pos, Arc::new(block(Vec3::ZERO, Vec3::splat(4.0))));
				}
				8 => {
					scene.parts.swap(2, pos);
				}
				9 => {
					scene.parts.remove(pos);
				}
				10 | 11 => {
					Arc::make_mut(&mut scene.parts[1]).cframe.translation.x = if step % 15 == 10 { 39.0 } else { 0.0 };
				}
				12 => sun = None,
				13 => sun = Some(Vec3::new(-0.2, 0.15, 0.45).normalize()),
				_ => sun = day,
			}
			let mut patches = Patches::default();
			let before = (grid.origin, grid.dims, grid.sky_layers);
			grid = build_live(&scene, Some(grid), sun, light_box, &mut patches).unwrap();
			if matches!(step % 15, 7..=9) && before == (grid.origin, grid.dims, grid.sky_layers) {
				assert_ne!(grid.change, Change::Anew, "a count or order change rebuilt the grid");
			}
			grid.check(&scene, sun, light_box);
		}
	}

	#[test]
	fn resident_grid_texture_survives_another_scene_and_a_quiet_clip() {
		use crate::render::{gpu::Gpu, reuse::Reuse, resident_grid};
		let gpu = Gpu::new().expect("GPU or software adapter");
		let reuse = Reuse::default();
		let mut scene = Scene::default();
		let floor = block(Vec3::new(-100.0, -1.0, -12.0), Vec3::new(100.0, 0.0, 12.0));
		let roof = block(Vec3::new(-86.0, 12.0, -6.0), Vec3::new(-78.0, 16.0, 6.0));
		let mut other = Scene::default();
		other.parts.push(Arc::new(roof.clone()));
		scene.parts.extend([Arc::new(floor), Arc::new(roof.clone())]);
		let sun = Some(Vec3::new(0.5, 0.8, 0.1).normalize());
		let mut live = None;
		let mut previous: Option<(Arc<crate::render::prepared::PreparedGrid>, Vec<u8>)> = None;
		for step in 0..8 {
			match step {
				1 => {
					let lease = reuse.lease(&gpu);
					let _other = resident_grid(&gpu, &lease, &other, None, None, None).unwrap();
					if std::env::var_os("R_OBJECT_TEST_GRID_EXPIRY").is_some() {
						std::thread::sleep(std::time::Duration::from_secs(31));
					}
				}
				2 => scene.parts.push(Arc::new(roof.clone())),
				3 => Arc::make_mut(&mut scene.parts[2]).cframe.translation.x += 164.0,
				4 => {
					Arc::make_mut(&mut scene.parts[1]).transparency = 0.5;
					Arc::make_mut(&mut scene.parts[2]).transparency = 0.25;
				}
				5 => scene.parts.swap(1, 2),
				6 => {
					scene.parts.remove(1);
				}
				_ => {}
			}
			let sun = if step == 7 { None } else { sun };
			let lease = reuse.lease(&gpu);
			let next = resident_grid(&gpu, &lease, &scene, sun, None, live).unwrap();
			let fresh = resident_grid(&gpu, &lease, &scene, sun, None, None).unwrap();
			let read = crate::render::reuse::read_grid;
			let actual = read(&gpu, &next.drawn.texture);
			assert_eq!(actual, read(&gpu, &fresh.drawn.texture));
			if let Some((old, bytes)) = previous.take() {
				assert_eq!(read(&gpu, &old.texture), bytes);
				if step == 1 {
					assert!(Arc::ptr_eq(&old, &next.drawn));
				}
			}
			previous = Some((next.drawn.clone(), actual));
			live = Some(next);
		}
	}

	#[test]
	fn updates_match_a_grid_built_anew() {
		let mut seed = 99u32;
		let mut random = move || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			seed as f32 / u32::MAX as f32
		};
		// a floor and a tall pillar fix the grid's frame; blocks (some turned, some see-through),
		// balls, cylinders and wedges over it share voxels whole and in part
		let mut parts = vec![block(Vec3::new(-64.0, -1.0, -64.0), Vec3::new(64.0, 0.0, 64.0)), block(Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 60.0, 2.0))];
		for index in 0..60 {
			let position = Vec3::new(random() * 100.0 - 50.0, random() * 40.0, random() * 100.0 - 50.0);
			let size = Vec3::new(0.5 + random() * 9.0, 0.5 + random() * 5.0, 0.5 + random() * 9.0);
			let mut part = block(position, position + size);
			part.geometry = [Geometry::Block, Geometry::Ball, Geometry::Cylinder, Geometry::Wedge, Geometry::Block][index % 5].clone();
			if index % 3 == 0 {
				part.cframe = Affine3A::from_rotation_translation(glam::Quat::from_rotation_y(random() * 6.0), part.cframe.translation.into());
			}
			if index % 4 == 0 {
				part.transparency = 0.5;
			}
			parts.push(part);
		}
		let mut scene = Scene { parts: parts.into_iter().map(Arc::new).collect(), ..Default::default() };
		let mut state = build_from(&scene, None, true, grid_sun(&scene)).unwrap();
		let mut updated = 0;
		for step in 0..40 {
			// limbs swinging: a few parts move a little, turn, fade or stop filling (CastShadow)
			for index in [2 + step % 7, 9, 20 + step % 11, 33] {
				let part = Arc::make_mut(&mut scene.parts[index]);
				part.cframe.translation += glam::Vec3A::new(random() * 3.0 - 1.5, random() * 2.0 - 1.0, random() * 3.0 - 1.5);
				if step % 3 == 0 {
					part.cframe.matrix3 = glam::Mat3A::from_rotation_y(random() * 6.0) * part.cframe.matrix3;
				}
				if step % 5 == 0 {
					part.transparency = random();
				}
			}
			if step % 10 == 9 {
				let part = Arc::make_mut(&mut scene.parts[40]);
				part.cast_shadow = !part.cast_shadow;
			}
			let expected = build(&scene).unwrap();
			let fillers = filler_count(&scene);
			let previous = Some(state).filter(|state| state.fillers() == fillers);
			updated += usize::from(previous.as_ref().is_some_and(|previous| previous.origin == expected.origin && previous.dims == expected.dims));
			state = build_from(&scene, previous, true, grid_sun(&scene)).unwrap();
			assert_eq!((state.origin, state.dims), (expected.origin, expected.dims), "step {step}");
			assert!(state.values == expected.values, "step {step}: {} voxels differ", state.values.iter().zip(&expected.values).filter(|(a, b)| a != b).count());
		}
		assert!(updated >= 15, "only {updated} steps updated a kept grid");
	}

	/// How many grids came from a kept one ([`update`]).
	pub(super) static UPDATES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

	/// Parts of every kind the grid fills, moved, turned, resized, faded, parked on top of one another, taken
	/// out and put back at random: each grid updated from the one before is the grid built anew, voxel for
	/// voxel, the sky's light and the sun's.
	#[test]
	fn random_moves_removals_and_overlaps_update_to_the_grid_built_anew() {
		let mut seed = 0x2b5f_91c3u32;
		let mut random = move || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			seed as f32 / u32::MAX as f32
		};
		let kinds = [Geometry::Block, Geometry::Ball, Geometry::Cylinder, Geometry::Wedge, Geometry::CornerWedge];
		// a floor and a tall pillar fix the grid's frame
		let mut parts = vec![block(Vec3::new(-72.0, -1.0, -72.0), Vec3::new(72.0, 0.0, 72.0)), block(Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 68.0, 2.0))];
		for index in 0..90 {
			let position = Vec3::new(random() * 110.0 - 55.0, random() * 44.0, random() * 110.0 - 55.0);
			// (some big enough to hold whole voxels, some thin upright sheets)
			let size = match index % 6 {
				0 => Vec3::new(10.0 + random() * 14.0, 10.0 + random() * 14.0, 10.0 + random() * 14.0),
				1 => Vec3::new(0.5, 4.0 + random() * 8.0, 4.0 + random() * 12.0),
				_ => Vec3::new(0.5 + random() * 9.0, 0.5 + random() * 5.0, 0.5 + random() * 9.0),
			};
			let mut part = block(position, position + size);
			part.geometry = if index % 6 == 1 { Geometry::Block } else { kinds[index % kinds.len()].clone() };
			if index % 3 == 0 {
				part.cframe = Affine3A::from_rotation_translation(glam::Quat::from_euler(glam::EulerRot::YXZ, random() * 6.0, random() * 2.0 - 1.0, 0.0), part.cframe.translation.into());
			}
			if index % 4 == 0 {
				part.transparency = 0.25 + random() * 0.5;
			}
			parts.push(part);
		}
		let count = parts.len();
		let mut scene = Scene { parts: parts.into_iter().map(Arc::new).collect(), ..Default::default() };
		(scene.environment.clock_time, scene.environment.geographic_latitude) = (15.0, 30.0);
		let sun = grid_sun(&scene);
		assert!(sun.is_some(), "the sun is up");
		let mut state = build_from(&scene, None, true, sun).unwrap();
		let before = UPDATES.load(std::sync::atomic::Ordering::Relaxed);
		let (mut kept, mut changed_steps) = (0, 0);
		for step in 0..60 {
			let moved = 1 + (random() * 5.0) as usize;
			for _ in 0..moved {
				let index = 2 + (random() * (count - 2) as f32) as usize % (count - 2);
				let other = 2 + (random() * (count - 2) as f32) as usize % (count - 2);
				let onto = scene.parts[other].cframe.translation;
				let part = Arc::make_mut(&mut scene.parts[index]);
				match (random() * 7.0) as u32 {
					// a small move, a far one, onto another part, a turn, another size, a fade
					0 | 1 => part.cframe.translation += glam::Vec3A::new(random() * 4.0 - 2.0, random() * 3.0 - 1.5, random() * 4.0 - 2.0),
					2 => part.cframe.translation = glam::Vec3A::new(random() * 110.0 - 55.0, random() * 44.0, random() * 110.0 - 55.0),
					3 => part.cframe.translation = onto + glam::Vec3A::new(random() - 0.5, random() - 0.5, random() - 0.5),
					4 => part.cframe.matrix3 = glam::Mat3A::from_quat(glam::Quat::from_euler(glam::EulerRot::YXZ, random() * 6.0, random() * 2.0 - 1.0, random() - 0.5)) * part.cframe.matrix3,
					5 => part.size = (part.size * (0.6 + random() * 0.9)).max(Vec3::splat(0.3)),
					_ => part.transparency = (random() * 1.2 - 0.1).clamp(0.0, 0.95),
				}
			}
			// taken out and put back: as many fillers stay only while its place is kept by leaving the grid whole
			if step % 9 == 4 {
				let part = Arc::make_mut(&mut scene.parts[10 + step % 30]);
				part.cast_shadow = !part.cast_shadow;
			}
			let anew = build_from(&scene, None, false, sun).unwrap();
			let fillers = filler_count(&scene);
			let (values_before, sun_before) = (state.values.clone(), state.sun.clone());
			let previous = Some(state).filter(|state| state.fillers() == fillers && state.origin == anew.origin && state.dims == anew.dims);
			kept += usize::from(previous.is_some());
			let updating = previous.is_some();
			state = build_from(&scene, previous, true, sun).unwrap();
			assert_eq!((state.origin, state.dims), (anew.origin, anew.dims), "step {step}");
			assert!(state.values == anew.values, "step {step}: the sky's light differs in {} voxels", state.values.iter().zip(&anew.values).filter(|(a, b)| a != b).count());
			assert!(state.sun == anew.sun, "step {step}: the sun's light differs");
			// every voxel whose values changed lies in the change it reports
			if updating {
				changed_steps += usize::from(!state.change.none());
				within(&state, &values_before, sun_before.as_deref(), step);
			}
			// and what it keeps for the next update is what a grid built anew keeps
			let whole = build_from(&scene, None, true, sun).unwrap();
			let (kept_detail, whole_detail) = (state.detail.as_ref().unwrap(), whole.detail.as_ref().unwrap());
			assert!(kept_detail.transmission.iter().map(|value| value.to_bits()).eq(whole_detail.transmission.iter().map(|value| value.to_bits())), "step {step}: the kept transmissions differ");
			assert!(kept_detail.entering == whole_detail.entering, "step {step}: the kept entering light differs");
			assert!(kept_detail.filled == whole_detail.filled, "step {step}: the kept voxel lists differ");
			let (kept_sun, whole_sun) = (kept_detail.sun.as_ref().unwrap(), whole_detail.sun.as_ref().unwrap());
			assert!(kept_sun.light.iter().map(|value| value.to_bits()).eq(whole_sun.light.iter().map(|value| value.to_bits())), "step {step}: the kept sun light differs");
			assert!(kept_sun.transmission.iter().map(|value| value.to_bits()).eq(whole_sun.transmission.iter().map(|value| value.to_bits())), "step {step}: the sun's kept transmissions differ");
			assert!(kept_sun.cover.sides == whole_sun.cover.sides, "step {step}: the sun's kept covers differ");
			assert!(kept_sun.cover.filled == whole_sun.cover.filled, "step {step}: the kept voxel lists for the sun differ");
		}
		let updates = UPDATES.load(std::sync::atomic::Ordering::Relaxed) - before;
		assert!(kept >= 40 && updates >= 30, "{kept} steps had a grid to update, {updates} updates ran");
		assert!(changed_steps >= 20, "only {changed_steps} updates changed a voxel");
	}

	/// Every voxel whose sky or sun value differs from the grid's before an update lies in the change it reports.
	fn within(state: &GridState, values: &[u8], sun: Option<&[u8]>, step: usize) {
		let [nx, ny, _] = state.dims;
		let differs = |index: usize| values[index] != state.values[index] || sun.zip(state.sun.as_deref()).is_some_and(|(before, now)| before[index] != now[index]) || sun.is_some() != state.sun.is_some();
		for index in (0..values.len()).filter(|&index| differs(index)) {
			let (x, y, z) = (index % nx, index / nx % ny, index / (nx * ny));
			match state.change {
				Change::Anew => {}
				Change::Within { min, max } => assert!((0..3).all(|axis| (min[axis]..max[axis]).contains(&[x, y, z][axis])), "step {step}: voxel {:?} changed outside {:?}..{:?}", [x, y, z], min, max),
			}
		}
	}

	/// The sun's light propagated again where transmissions changed ([`propagate_sun_again`]) is the light propagated
	/// anew, bit for bit, under suns from every side, whatever changed: a voxel, many, none, a transmission set to what
	/// it was.
	#[test]
	fn the_sun_propagated_again_is_the_sun_propagated_anew() {
		let mut seed = 0x9e37_79b9u32;
		let mut random = move || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			seed as f32 / u32::MAX as f32
		};
		let dims = [9, 6, 7];
		let count = dims[0] * dims[1] * dims[2];
		let mut transmission: Vec<f32> = (0..count).map(|_| if random() < 0.6 { 1.0 } else { random() }).collect();
		let suns = [Vec3::new(0.4, 0.8, 0.3), Vec3::new(-0.5, 0.7, 0.2), Vec3::new(0.3, 0.9, -0.6), Vec3::new(-0.2, 0.5, -0.8), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.6, -0.3, 0.1)];
		for (round, sun) in suns.into_iter().enumerate() {
			let sun = sun.normalize();
			let mut light = vec![0.0f32; count];
			let mut values = propagate_sun(&transmission, dims, sun, Some(&mut light));
			for step in 0..40 {
				let changes = [0, 1, 1, 2, 5, 30][(random() * 6.0) as usize % 6];
				let mut through = Vec::new();
				for _ in 0..changes {
					let voxel = (random() * count as f32) as usize % count;
					let old = transmission[voxel];
					transmission[voxel] = match (random() * 4.0) as u32 {
						0 => 1.0,
						1 => 0.0,
						2 => old,
						_ => random(),
					};
					if transmission[voxel].to_bits() != old.to_bits() && !through.contains(&(voxel as u32)) {
						through.push(voxel as u32);
					}
				}
				let before = values.clone();
				let mut change = Change::NONE;
				propagate_sun_again(&transmission, &through, &mut light, &mut values, dims, sun, &mut change);
				let mut fresh = vec![0.0f32; count];
				let anew = propagate_sun(&transmission, dims, sun, Some(&mut fresh));
				assert!(values == anew, "sun {round} step {step}: {} values differ", values.iter().zip(&anew).filter(|(a, b)| a != b).count());
				assert!(light.iter().map(|value| value.to_bits()).eq(fresh.iter().map(|value| value.to_bits())), "sun {round} step {step}: the kept light differs");
				let state = GridState { origin: Vec3::ZERO, dims, sky_layers: dims[1], sun_apart: false, values: values.clone(), sun: None, change, fillers: 0, detail: None };
				within(&state, &before, None, step);
				assert_eq!(change.none(), before == values, "sun {round} step {step}");
			}
		}
	}

	/// A part moved within the voxels it fills (a block shifted inside its layer) leaves every voxel as it was: the
	/// update says nothing changed, and the grid is the one built anew.
	#[test]
	fn a_move_that_fills_the_same_voxels_changes_nothing() {
		let mut scene = Scene { parts: vec![Arc::new(block(Vec3::new(-40.0, -1.0, -40.0), Vec3::new(40.0, 0.0, 40.0))), Arc::new(block(Vec3::new(0.0, 9.0, 0.0), Vec3::new(8.0, 10.0, 8.0))), Arc::new(block(Vec3::new(30.0, 0.0, 30.0), Vec3::new(32.0, 40.0, 32.0)))], ..Default::default() };
		(scene.environment.clock_time, scene.environment.geographic_latitude) = (15.0, 30.0);
		let sun = grid_sun(&scene);
		assert!(sun.is_some(), "the sun is up");
		let first = build_from(&scene, None, true, sun).unwrap();
		assert_eq!(first.change, Change::Anew);
		Arc::make_mut(&mut scene.parts[1]).cframe.translation.y += 1.5;
		let updated = build_from(&scene, Some(first), true, sun).unwrap();
		assert!(updated.change.none(), "{:?}", updated.change);
		let anew = build_from(&scene, None, false, sun).unwrap();
		assert!(updated.values == anew.values && updated.sun == anew.sun);
		// then moved into the next layer: those voxels change
		Arc::make_mut(&mut scene.parts[1]).cframe.translation.y += 4.0;
		let (values, before_sun) = (updated.values.clone(), updated.sun.clone());
		let moved = build_from(&scene, Some(updated), true, sun).unwrap();
		assert!(!moved.change.none() && moved.change != Change::Anew, "{:?}", moved.change);
		within(&moved, &values, before_sun.as_deref(), 0);
		let anew = build_from(&scene, None, false, sun).unwrap();
		assert!(moved.values == anew.values && moved.sun == anew.sun);
	}

	/// What balls, cylinders, wedges, corner wedges and SpecialMeshes fill of the voxel they stand in, in 32nds as a Roblox client shows
	/// them (studio-automation ro-issues-1223/parts and shapes2, Roblox 0.751): each one's size, how far its middle stands from the
	/// voxel's and its turn about X, Y and Z in degrees ([`Filler::shape_share`]).
	#[test]
	fn a_shape_fills_a_voxel_by_how_near_its_middle_lies() {
		let special = |mesh_type: u32| Geometry::Special { mesh_type, mesh: None, scale: Vec3::ONE, offset: Vec3::ZERO };
		let still = [0.0; 3];
		type Row = ([f32; 3], [f32; 3], [f32; 3], u32);
		let shapes: [(&str, Geometry, Vec<Row>); 7] = [
			("ball", Geometry::Ball, vec![
				([5.0; 3], [-0.5, 0.0, 0.0], still, 32),
				([5.0; 3], [-1.0, 0.0, 0.0], still, 21),
				([5.0; 3], [-1.0, 0.0, 0.0], [30.0, 45.0, 60.0], 21),
				([5.0; 3], [2.0, 0.0, 0.0], still, 7),
				([6.0; 3], [-2.0, 0.0, 0.0], still, 13),
				([6.0; 3], [4.0, 0.0, 0.0], still, 0),
				([3.0; 3], [0.75, 0.0, 0.0], still, 13),
			]),
			("cylinder", Geometry::Cylinder, vec![
				([4.0, 2.0, 2.0], [0.0; 3], [0.0, 0.0, 30.0], 17),
				([4.0, 2.0, 2.0], [0.0; 3], [0.0, 0.0, 60.0], 15),
				([4.0, 2.0, 2.0], [0.0; 3], [0.0, 45.0, 0.0], 16),
				([2.0, 2.0, 2.0], [0.0; 3], [0.0, 0.0, 45.0], 11),
				([4.0, 1.0, 1.0], [0.0; 3], [0.0, 0.0, 45.0], 7),
				([4.0, 3.0, 3.0], [0.0; 3], [0.0, 0.0, 90.0], 18),
				([2.0, 2.0, 2.0], [-1.25, 0.0, 0.0], still, 7),
				// (standing on its rim, seen from the side: what an upright sheet fills)
				([2.0, 4.0, 4.0], [0.0; 3], [0.0, 45.0, 0.0], 22),
				([2.0, 4.0, 4.0], [-1.25, 0.0, 0.0], still, 19),
				([2.0, 4.0, 4.0], [2.0, 0.0, 0.0], still, 11),
				([1.0, 4.0, 4.0], [0.0; 3], [0.0, 0.0, 90.0], 32),
			]),
			("wedge", Geometry::Wedge, vec![
				([4.0; 3], [0.0; 3], still, 8),
				([4.0; 3], [0.0, 0.5, 0.0], still, 12),
				([4.0; 3], [0.0, 1.0, 0.0], still, 18),
				([4.0; 3], [0.0, 1.5, 0.0], still, 17),
				([4.0; 3], [0.0, 3.0, 0.0], still, 8),
				([4.0; 3], [0.0, -1.0, 0.0], still, 2),
				([4.0; 3], [0.0, 1.5, -1.5], still, 12),
				([4.0; 3], [0.0, 2.0, 2.0], still, 8),
				([1.5; 3], [0.0; 3], still, 4),
				([2.0; 3], [0.0, 0.0, 1.25], still, 1),
				([3.5; 3], [0.0; 3], still, 8),
				([4.0, 2.5, 4.0], [0.0; 3], still, 12),
				([4.0, 4.0, 2.0], [0.0; 3], still, 11),
				([8.0, 4.0, 8.0], [0.0, 0.0, -3.0], still, 21),
				([8.0, 4.0, 8.0], [0.0, 0.0, -1.0], still, 15),
				([8.0, 4.0, 8.0], [0.0, 0.0, 1.0], still, 3),
			]),
			("corner wedge", Geometry::CornerWedge, vec![
				([4.0; 3], [0.0; 3], still, 4),
				([4.0; 3], [0.0, 1.0, 0.0], still, 13),
				([4.0; 3], [0.0, 2.0, 0.0], still, 16),
				([4.0; 3], [0.0, 0.0, 1.0], still, 6),
				([4.0; 3], [0.0, 0.0, -0.5], still, 2),
				([4.0; 3], [-1.0, 0.0, 0.0], still, 6),
				([2.5; 3], [0.0; 3], still, 6),
				([4.0, 1.0, 4.0], [0.0; 3], still, 8),
				([1.0, 4.0, 4.0], [0.0; 3], still, 5),
			]),
			("sphere mesh", special(mesh_type::SPHERE), vec![([4.0; 3], [0.0; 3], still, 32), ([3.0; 3], [0.0; 3], still, 18), ([4.0; 3], [1.0, 0.0, 0.0], still, 13)]),
			("head mesh", special(mesh_type::HEAD), vec![([4.0; 3], [0.0; 3], still, 32), ([2.0; 3], [0.0; 3], still, 8)]),
			("wedge mesh", special(mesh_type::WEDGE), vec![([4.0; 3], [0.0; 3], still, 8)]),
		];
		for (name, geometry, rows) in shapes {
			for (size, shift, turn, reads) in rows {
				let mut part = block(-Vec3::from(size) * 0.5, Vec3::from(size) * 0.5);
				part.geometry = geometry.clone();
				let [x, y, z] = turn.map(f32::to_radians);
				part.cframe = Affine3A::from_rotation_translation(glam::Quat::from_euler(glam::EulerRot::XYZ, x, y, z), Vec3::splat(2.0) + Vec3::from(shift));
				let filler = Filler::new(&part, fill(&part).expect("it fills the grid"));
				let share = filler.added(Vec3A::ZERO).expect("a shape's share");
				assert_eq!((share * HULL_STEPS).round() as u32, reads, "a {name} {size:?} moved by {shift:?} and turned {turn:?}");
			}
		}
	}

	/// A ball's fill reaches no voxel its box doesn't, and one far larger than a voxel closes those well inside it and leaves
	/// those at its box's corners open.
	#[test]
	fn a_large_ball_closes_its_middle_and_not_its_corners() {
		let mut part = block(Vec3::splat(-20.0), Vec3::splat(20.0));
		part.geometry = Geometry::Ball;
		let grid = build(&Scene { parts: vec![Arc::new(part)], ..Default::default() }).unwrap();
		assert_eq!(at(&grid, Vec3::new(2.0, -22.0, 2.0)), 0.0, "the sky under its middle");
		assert!(at(&grid, Vec3::new(18.0, -22.0, 18.0)) > 0.9, "the sky under its box's corner: {}", at(&grid, Vec3::new(18.0, -22.0, 18.0)));
	}

	/// A sparse update's cost on a place of many blocks: `cargo test --release lightgrid_update_cost -- --ignored --nocapture`
	#[test]
	#[ignore]
	fn lightgrid_update_cost() {
		let mut parts = vec![block(Vec3::new(-1024.0, -1.0, -1024.0), Vec3::new(1024.0, 0.0, 1024.0))];
		let mut seed = 12345u32;
		let mut random = move || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			seed as f32 / u32::MAX as f32
		};
		for index in 0..30000 {
			let position = Vec3::new(random() * 1500.0 - 750.0, random() * 300.0, random() * 1500.0 - 750.0);
			let size = Vec3::new(1.0 + random() * 12.0, 1.0 + random() * 6.0, 1.0 + random() * 12.0);
			let mut part = block(position, position + size);
			part.cframe = Affine3A::from_rotation_translation(glam::Quat::from_rotation_y(random() * 6.0), part.cframe.translation.into());
			if index % 10 == 0 {
				part.geometry = [Geometry::Ball, Geometry::Cylinder, Geometry::Wedge][index / 10 % 3].clone();
				part.size *= 4.0;
			}
			parts.push(part);
		}
		let mut scene = Scene { parts: parts.into_iter().map(Arc::new).collect(), ..Default::default() };
		let start = std::time::Instant::now();
		let mut state = build_from(&scene, None, true, None).unwrap();
		eprintln!("{} parts: {:?} voxels built in {:.1} ms", scene.parts.len(), state.dims, start.elapsed().as_secs_f64() * 1000.0);
		// some parts' voxels combined again, asking every filler (as an update did) and those of the blocks: of the
		// three parts the updates below move, and of 300 parts (a wave of units walking)
		for moved in [vec![100usize, 5000, 20000], (0..300).map(|index| 50 + index * 97).collect()] {
			let fillers: Vec<Filler> = scene.parts.iter().filter_map(|part| fill(part).map(|fill| Filler::new(part, fill))).collect();
			let detail = state.detail.as_ref().unwrap();
			let top = tune().sheet;
			let every: Vec<u32> = (0..fillers.len() as u32).collect();
			let mut affected: Vec<u32> = moved.iter().flat_map(|&number| detail.filled[number].iter().map(|&(voxel, _)| voxel)).collect();
			affected.sort_unstable();
			affected.dedup();
			let mut by_every = Vec::new();
			let mut by_blocks = Vec::new();
			for _ in 0..9 {
				let start = std::time::Instant::now();
				let asked: Vec<f32> = affected.par_iter().map(|&voxel| voxel_transmission(voxel, &every, &fillers, &detail.filled, state.origin, state.dims, top)).collect();
				by_every.push(start.elapsed().as_secs_f64() * 1000.0);
				let start = std::time::Instant::now();
				let blocks = Blocks::new(&fillers, &detail.filled, state.origin, state.dims);
				let near: Vec<f32> = affected.par_iter().map(|&voxel| voxel_transmission(voxel, blocks.near(voxel), &fillers, &detail.filled, state.origin, state.dims, top)).collect();
				by_blocks.push(start.elapsed().as_secs_f64() * 1000.0);
				assert!(asked.iter().zip(&near).all(|(a, b)| a.to_bits() == b.to_bits()));
			}
			by_every.sort_by(f64::total_cmp);
			by_blocks.sort_by(f64::total_cmp);
			eprintln!("{} parts' {} voxels combined again: median {:.3} ms asking every filler, {:.3} ms by blocks (their index made each time)", moved.len(), affected.len(), by_every[4], by_blocks[4]);
		}
		let mut times = Vec::new();
		for step in 0..20 {
			for index in [100 + step * 37, 5000 + step * 91, 20000 + step * 13] {
				Arc::make_mut(&mut scene.parts[index]).cframe.translation += glam::Vec3A::new(1.5, 0.5, -1.0);
			}
			let start = std::time::Instant::now();
			state = build_from(&scene, Some(state), true, None).unwrap();
			times.push(start.elapsed().as_secs_f64() * 1000.0);
		}
		times.sort_by(f64::total_cmp);
		eprintln!("updates of 3 moved parts: median {:.2} ms, least {:.2} ms, most {:.2} ms", times[times.len() / 2], times[0], times[times.len() - 1]);
	}

	/// The build's cost on a place of many blocks: `cargo test --release lightgrid_cost -- --ignored --nocapture`
	#[test]
	#[ignore]
	fn lightgrid_cost() {
		let mut parts = vec![block(Vec3::new(-1024.0, -1.0, -1024.0), Vec3::new(1024.0, 0.0, 1024.0))];
		let mut seed = 12345u32;
		let mut random = move || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			seed as f32 / u32::MAX as f32
		};
		for _ in 0..30000 {
			let position = Vec3::new(random() * 1500.0 - 750.0, random() * 300.0, random() * 1500.0 - 750.0);
			let size = Vec3::new(1.0 + random() * 12.0, 1.0 + random() * 6.0, 1.0 + random() * 12.0);
			let mut part = block(position, position + size);
			part.cframe = Affine3A::from_rotation_translation(glam::Quat::from_rotation_y(random() * 6.0), part.cframe.translation.into());
			parts.push(part);
		}
		let scene = Scene { parts: parts.into_iter().map(Arc::new).collect(), ..Default::default() };
		let start = std::time::Instant::now();
		let grid = build(&scene).unwrap();
		eprintln!("{} parts: {:?} voxels in {:.1} ms", scene.parts.len(), grid.dims, start.elapsed().as_secs_f64() * 1000.0);
	}

	/// A negatively scaled Sphere `SpecialMesh` uses `abs(Scale)` in Roblox, so its light-grid
	/// occlusion and cache key must match the positive-scale sphere (not collapse to zero).
	#[test]
	fn mirrored_sphere_special_mesh_fills_light_grid_like_positive_scale() {
		let make = |scale: Vec3| {
			let mut sphere = block(Vec3::new(-4.0, 2.0, -4.0), Vec3::new(4.0, 10.0, 4.0));
			sphere.geometry = Geometry::Special { mesh_type: mesh_type::SPHERE, mesh: None, scale, offset: Vec3::ZERO };
			Scene {
				parts: vec![Arc::new(block(Vec3::new(-24.0, -2.0, -24.0), Vec3::new(24.0, 0.0, 24.0))), Arc::new(sphere)],
				..Default::default()
			}
		};
		let pos = make(Vec3::new(1.0, 1.0, 1.0));
		let pos_grid = build(&pos).expect("positive sphere grid");
		let pos_key = key(&pos, grid_sun(&pos), None);
		let empty = Scene { parts: vec![pos.parts[0].clone()], ..Default::default() };
		let empty_grid = build(&empty).expect("floor-only grid");
		assert_ne!(pos_grid.values, empty_grid.values, "positive sphere must darken the light grid");

		for scale in [Vec3::new(-1.0, 1.0, 1.0), Vec3::new(1.0, -1.0, 1.0), Vec3::new(-1.0, -1.0, -1.0)] {
			let neg = make(scale);
			let neg_grid = build(&neg).expect("mirrored sphere grid");
			assert_eq!(key(&neg, grid_sun(&neg), None), pos_key, "mirrored sphere {scale:?} must share light-grid key");
			assert_eq!((neg_grid.origin, neg_grid.dims, &neg_grid.values), (pos_grid.origin, pos_grid.dims, &pos_grid.values), "mirrored sphere {scale:?} must fill light grid identically to positive scale");
		}
	}

	/// The sun's light propagated a layer per thread is the plain sweep's, voxel for voxel and bit for bit, under suns
	/// from every side, with open voxels, closed ones and every share between.
	#[test]
	fn the_sun_propagated_by_layers_is_the_plain_sweep() {
		let mut seed = 0x2545_f491u32;
		let mut random = move || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			seed as f32 / u32::MAX as f32
		};
		for dims in [[37, 9, 23], [5, 2, 41], [64, 17, 3], [1, 6, 1]] {
			let count = dims[0] * dims[1] * dims[2];
			let transmission: Vec<f32> = (0..count).map(|_| match (random() * 4.0) as u32 { 0 | 1 => 1.0, 2 => 0.0, _ => random() }).collect();
			for sun in [Vec3::new(0.4, 0.8, 0.3), Vec3::new(-0.5, 0.7, 0.2), Vec3::new(0.3, 0.9, -0.6), Vec3::new(-0.2, 0.5, -0.8), Vec3::Y, Vec3::new(0.6, -0.3, 0.1)] {
				let sun = sun.normalize();
				let (mut plain, mut layered) = (vec![0.0f32; count], vec![0.0f32; count]);
				let expected = propagate_sun(&transmission, dims, sun, Some(&mut plain));
				let plain_unkept = propagate_sun(&transmission, dims, sun, None);
				assert!(plain_unkept == expected, "{dims:?} {sun}: unkept plain sweep differs");
				let values = propagate_sun_layers(&transmission, dims, sun, Some(&mut layered));
				assert!(values == expected, "{dims:?} {sun}: {} values differ", values.iter().zip(&expected).filter(|(a, b)| a != b).count());
				assert!(plain.iter().map(|light| light.to_bits()).eq(layered.iter().map(|light| light.to_bits())), "{dims:?} {sun}: the kept light differs");
				let ring_values = propagate_sun_layers(&transmission, dims, sun, None);
				assert!(ring_values == expected, "{dims:?} {sun}: ring layered sweep differs in {} values", ring_values.iter().zip(&expected).filter(|(a, b)| a != b).count());
			}
		}
	}

	/// Layers under open voxels alone are passed over as the light entering them is 1: the visibility and the
	/// light kept for every layer are those of the plain loop, open layers on top, a closed one, open ones again.
	#[test]
	fn open_layers_propagate_as_the_plain_loop() {
		let mut seed = 11u32;
		let mut random = move || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			(seed % 1000) as f32 / 999.0
		};
		for dims in [[9, 8, 7], [130, 4, 130]] {
			let [nx, ny, nz] = dims;
			for closed in [None, Some(ny - 1), Some(ny / 2), Some(0)] {
				let transmission: Vec<f32> = (0..nx * ny * nz).map(|voxel| if Some(voxel / (nx * nz)) <= closed && closed.is_some() { random() } else { 1.0 }).collect();
				let mut expected = vec![255u8; nx * ny * nz];
				let mut expected_kept = vec![0u8; nx * ny * nz];
				let mut entering = vec![OPEN; nx * nz];
				for y in (0..ny).rev() {
					if y + 1 < ny {
						entering = plain_layer(&entering, &transmission[nx * nz * (y + 1)..nx * nz * (y + 2)], dims);
					}
					for z in 0..nz {
						for x in 0..nx {
							expected[x + nx * (y + ny * z)] = visibilities()[usize::from(entering[x + nx * z])];
						}
					}
					expected_kept[nx * nz * y..nx * nz * (y + 1)].copy_from_slice(&entering);
				}
				let mut kept = vec![0u8; nx * ny * nz];
				assert_eq!(propagate(&transmission, dims, &ChunkFloors::none(dims[1]), Some(&mut kept)), expected, "{dims:?} closed from layer {closed:?}");
				assert_eq!(propagate(&transmission, dims, &ChunkFloors::none(dims[1]), None), expected, "{dims:?} unkept closed from layer {closed:?}");
				assert!(kept == expected_kept, "{dims:?} closed from layer {closed:?}: the kept light differs");
			}
		}
	}

	/// A Roblox client propagates the sky's light chunk by chunk ([`ChunkFloors`]): beside a wall standing on a chunk side
	/// (z = 0) across a chunk floor (y = 0) the air under the floor is more open than its twin's 20 studs higher, where no
	/// floor cuts the wall (the scene board's `banding` wall, 80 x 40 studs, the client's band below y = 0), while above
	/// the floor the two are the same voxel for voxel; the same wall 30 studs from the side has no band (the board's
	/// `edges` walls); and under a roof standing on the floor (y 0..4) the layer below stays as closed as its twin's (the
	/// client's frames of the floor under it, by day and by night, identical).
	#[test]
	fn the_sky_crosses_a_chunk_floor_as_a_client_does() {
		let scene = |parts: Vec<Part>| Scene { parts: parts.into_iter().map(Arc::new).collect(), ..Default::default() };
		let at = |grid: &GridState, point: Vec3| {
			let v = ((point - grid.origin) / VOXEL).floor();
			let [nx, ny, _] = grid.dims;
			grid.values[v.x as usize + nx * (v.y as usize + ny * v.z as usize)]
		};
		let wall = |dy: f32, dz: f32| {
			build_from(&scene(vec![block(Vec3::new(-40.0, -14.0 + dy, -3.5 + dz), Vec3::new(40.0, 26.0 + dy, -2.5 + dz))]), None, false, None).unwrap()
		};
		let (low, high) = (wall(0.0, 0.0), wall(20.0, 0.0));
		for y in [2.0, 6.0, 14.0] {
			assert_eq!(at(&low, Vec3::new(1.0, y, 2.0)), at(&high, Vec3::new(1.0, y + 20.0, 2.0)), "above the floor, y {y}");
		}
		for y in [-2.0, -6.0] {
			let (under, twin) = (at(&low, Vec3::new(1.0, y, 2.0)), at(&high, Vec3::new(1.0, y + 20.0, 2.0)));
			assert!(under >= twin + 2, "y {y}: {under} beside the wall under the floor against its twin's {twin}");
		}
		let (low, high) = (wall(0.0, -28.0), wall(20.0, -28.0));
		for y in [2.0, -2.0, -6.0, -10.0] {
			assert_eq!(at(&low, Vec3::new(1.0, y, -26.0)), at(&high, Vec3::new(1.0, y + 20.0, -26.0)), "away from the chunk's side, y {y}");
		}
		let roof = |dy: f32| {
			build_from(&scene(vec![block(Vec3::new(-20.0, 1.5 + dy, -20.0), Vec3::new(20.0, 2.5 + dy, 20.0)), block(Vec3::new(-30.0, -13.0 + dy, -30.0), Vec3::new(30.0, -12.0 + dy, 30.0))]), None, false, None).unwrap()
		};
		let (low, high) = (roof(0.0), roof(20.0));
		for y in [-2.0, -6.0] {
			for (x, z) in [(1.0, 1.0), (-1.0, -1.0), (9.0, -13.0)] {
				assert_eq!(at(&low, Vec3::new(x, y, z)), at(&high, Vec3::new(x, y + 20.0, z)), "under the roof, ({x}, {y}, {z})");
			}
		}
	}

	/// The sky's light under one open voxel of a closed roof, at a corner where four chunks meet, two layers down: what each
	/// voxel stores, read off a studio-automation recording of such roofs (Studio 0.751, 3d-light/lane-sky-grid-corners: the
	/// floor's light turned back into the grid's by the grid's own curve). The voxel over the corner from the open one takes
	/// none of its light; away from a corner the light spreads alike on all sides.
	#[test]
	fn the_sky_goes_round_a_chunk_corner_as_recorded() {
		let dims = [12, 4, 12];
		let [nx, ny, nz] = dims;
		let recorded = [
			[0.005, 0.003, 0.003, 0.004, 0.003, 0.006],
			[0.003, 0.001, 0.093, 0.152, 0.152, 0.066],
			[0.004, 0.093, 0.253, 0.127, 0.153, 0.127],
			[0.004, 0.152, 0.127, 0.474, 0.254, 0.181],
			[0.004, 0.152, 0.153, 0.255, 0.126, 0.127],
			[0.006, 0.066, 0.126, 0.181, 0.126, 0.069],
		];
		let mut transmission = vec![1.0f32; nx * ny * nz];
		transmission[nx * nz * 2..nx * nz * 3].fill(0.0);
		transmission[nx * nz * 2 + 6 + nx * 6] = 1.0;
		// the open voxel's lower sides on two chunk sides, x = z = -128
		let round = propagate(&transmission, dims, &chunk_floors(Vec3::new(-152.0, 4.0, -152.0), dims, ny), None);
		let (mut most, mut plain) = (0.0f32, 0.0f32);
		let away = propagate(&transmission, dims, &ChunkFloors::none(ny), None);
		for (z, row) in recorded.iter().enumerate() {
			for (x, &recorded) in row.iter().enumerate() {
				let at = (x + 3) + nx * ny * (z + 3);
				most = most.max((f32::from(round[at]) / 255.0 - recorded).abs());
				plain = plain.max((f32::from(away[at]) / 255.0 - recorded).abs());
			}
		}
		assert!(most < 0.012, "{most} off the recording");
		assert!(plain > 0.05, "the corner shows: without it {plain} off");
	}

	/// A clip's grid moved with its fillers by whole chunks (so its chunk floors and sides cut it where they did:
	/// [`chunk_floors`]) fills the same voxels at its new place: built from the one before, it keeps what that one
	/// propagated (no voxel's values change), and is the grid built anew there. Moved by a voxel, a chunk floor or side
	/// cuts it elsewhere: it is propagated again, as the grid built anew there.
	#[test]
	fn a_grid_moved_with_its_fillers_keeps_what_it_propagated() {
		let place = |offset: Vec3| {
			let parts = [
				block(Vec3::new(-20.0, -1.0, -20.0), Vec3::new(20.0, 0.0, 20.0)),
				block(Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 12.0, 2.0)),
				block(Vec3::new(4.5, 3.0, -6.0), Vec3::new(9.0, 3.5, 1.5)),
			];
			Scene { parts: parts.into_iter().map(|mut part| {
				part.cframe.translation += glam::Vec3A::from(offset);
				Arc::new(part)
			}).collect(), ..Default::default() }
		};
		for sun_up in [true, false] {
			let first = place(Vec3::ZERO);
			let sun = |scene: &Scene| if sun_up { grid_sun(scene) } else { None };
			let mut state = build_from(&first, None, true, sun(&first)).unwrap();
			for (step, offset) in [Vec3::new(128.0, 0.0, 0.0), Vec3::new(128.0, 64.0, -128.0), Vec3::new(-256.0, 64.0, 128.0), Vec3::new(-256.0, 68.0, 128.0)].into_iter().enumerate() {
				let moved = place(offset);
				let expected = build_from(&moved, None, true, sun(&moved)).unwrap();
				let origin = state.origin;
				state = build_from(&moved, Some(state), true, sun(&moved)).unwrap();
				assert_ne!(state.origin, origin, "step {step}: the grid moved");
				// (the last step moves it up a voxel: the floor at y = 64 cuts it elsewhere)
				assert_eq!(state.change.none(), step < 3, "step {step}: the grid moved whole kept what it propagated");
				assert_eq!((state.origin, state.dims), (expected.origin, expected.dims), "step {step}");
				assert!(state.values == expected.values && state.sun == expected.sun, "step {step}: the kept propagation differs from the grid built anew");
			}
		}
	}

	/// The share of the voxel (4..8, 0..4, 0..4) one part covers along each axis.
	fn covered(part: crate::scene::build::PartSpec) -> Option<[f32; 3]> {
		let mut model = crate::scene::build::ModelBuilder::new("Cover");
		model.part(&part);
		let fillers = LocalFillers::new(&crate::scene::extract::extract(&model.into_document()));
		let (min, dims) = (Vec3::ZERO, [3, 2, 1]);
		let cover = fillers.cover(&fillers.query(min, dims), min, dims, Vec3::new(2.0, 2.0, 2.0), 100.0)?;
		Some(cover.map(|axis| axis[1]))
	}

	/// A wall turned 1 degree about Y covers the voxels it stands in as the same wall aligned does: across it all of the
	/// cross-section it reaches over, along it only its thickness.
	#[test]
	fn a_turned_walls_voxels_are_covered_per_axis_as_an_aligned_walls() {
		use crate::scene::build::PartSpec;
		for degrees in [0.0f32, 1.0] {
			let cframe = Affine3A::from_rotation_translation(glam::Quat::from_rotation_y(degrees.to_radians()), Vec3::new(6.0, 4.0, 2.0));
			let cover = covered(PartSpec { cframe, size: Vec3::new(0.5, 8.0, 3.6), ..Default::default() }).expect("the wall's voxel");
			for (axis, (share, expected)) in cover.into_iter().zip([0.9, 0.1125, 0.125]).enumerate() {
				assert!((share - expected).abs() < 0.03, "{degrees} degrees, axis {axis}: {share}, {expected} expected");
			}
		}
	}

	/// studio-automation 3d-light/lane-voxel-parts: a 4-stud WedgePart filling its voxel holds back 0.32, 0.30 and 0.30 of the
	/// light crossing it along X, Y and Z, and 0.28, 0.30 and 0.30 turned by 90 degrees. Under a larger wedge's slope a voxel is
	/// covered as by a block; one the slope only touches from under is not.
	#[test]
	fn a_wedge_covers_three_tenths_of_the_voxel_its_slope_cuts_as_recorded() {
		use crate::scene::build::PartSpec;
		let wedge = |size: f32, centre: Vec3, degrees: f32| {
			let cframe = Affine3A::from_rotation_translation(glam::Quat::from_rotation_y(degrees.to_radians()), centre);
			covered(PartSpec { class: "WedgePart", cframe, size: Vec3::splat(size), ..Default::default() })
		};
		for (degrees, recorded) in [(0.0, [0.32, 0.30, 0.30]), (90.0, [0.28, 0.30, 0.30])] {
			let cover = wedge(4.0, Vec3::new(6.0, 2.0, 2.0), degrees).expect("the wedge's voxel");
			for (axis, (share, recorded)) in cover.into_iter().zip(recorded).enumerate() {
				assert!((share - recorded).abs() < 0.025, "{degrees} degrees, axis {axis}: {share}, {recorded} recorded");
			}
		}
		// a 12-stud wedge, full height at +Z: this voxel under its slope, on it and over it
		assert_eq!(wedge(12.0, Vec3::new(6.0, 6.0, -2.0), 0.0), Some([1.0; 3]));
		assert_eq!(wedge(12.0, Vec3::new(6.0, 6.0, 6.0), 0.0), Some([WEDGE_COVER; 3]));
		assert_eq!(wedge(12.0, Vec3::new(6.0, -2.0, 6.0), 0.0), None);
	}

	/// [`LocalFillers::cover`] takes the same from the parts its grid of them finds as from every part, and what a box covers of a
	/// voxel is what points along its columns count: aligned and turned boxes and sheets, overlapping transparent parts, and far
	/// from the origin.
	#[test]
	fn local_fillers_cover_what_points_through_the_parts_count() {
		// the share of the voxel from `at` across `axis`, by points a tenth of a stud apart along 12 x 12 columns
		fn counted(filler: &Filler, at: Vec3A, axis: usize) -> f32 {
			const SIDE: usize = 12;
			const STEP: f32 = 0.1;
			let around = (filler.half.length() * 2.0 / STEP) as i32 + 1;
			let in_voxel = (VOXEL / STEP).round() as i32;
			let mut covered = 0.0;
			for column in 0..SIDE * SIDE {
				let mut from = at;
				from[(axis + 1) % 3] += ((column % SIDE) as f32 + 0.5) * VOXEL / SIDE as f32;
				from[(axis + 2) % 3] += ((column / SIDE) as f32 + 0.5) * VOXEL / SIDE as f32;
				let (mut run, mut held) = (0, 0);
				for step in -around..in_voxel + around {
					let mut point = from;
					point[axis] += (step as f32 + 0.5) * STEP;
					if (filler.inverse * (point - filler.center)).abs().cmple(filler.half).all() {
						run += 1;
						held += (0..in_voxel).contains(&step) as i32;
					}
				}
				if held > 0 {
					covered += held as f32 / run.min(in_voxel) as f32;
				}
			}
			covered / (SIDE * SIDE) as f32
		}

		let mut seed = 0x9e37_79b9u32;
		let mut rand = || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			seed as f32 / u32::MAX as f32
		};
		for origin in [Vec3::ZERO, Vec3::new(12_000.0, -400.0, -8_000.0)] {
			let mut parts = Vec::new();
			// Large baseplate (hits overflow list)
			parts.push(Arc::new(block(origin + Vec3::new(-300.0, -4.0, -300.0), origin + Vec3::new(300.0, 0.0, 300.0))));
			// 80 mixed parts: aligned blocks, aligned sheets, turned blocks, turned sheets, transparent plates
			for idx in 0..80 {
				let pos = origin + Vec3::new((rand() - 0.5) * 80.0, (rand() - 0.5) * 32.0, (rand() - 0.5) * 80.0);
				let (size, rot) = match idx % 5 {
					0 => (Vec3::new(0.5 + rand() * 14.0, 0.05 + rand() * 12.0, 0.5 + rand() * 14.0), glam::Quat::IDENTITY),
					1 => (Vec3::new(0.3 + rand() * 2.0, 6.0 + rand() * 12.0, 4.0 + rand() * 16.0), glam::Quat::IDENTITY),
					2 => (
						Vec3::new(0.4 + rand() * 12.0, 0.4 + rand() * 12.0, 0.4 + rand() * 12.0),
						glam::Quat::from_euler(glam::EulerRot::YXZ, rand() * std::f32::consts::TAU, rand() * std::f32::consts::PI, rand() * std::f32::consts::PI),
					),
					3 => (Vec3::new(0.4 + rand() * 1.5, 5.0 + rand() * 12.0, 5.0 + rand() * 16.0), glam::Quat::from_rotation_y(rand() * std::f32::consts::TAU)),
					_ => (Vec3::new(10.0 + rand() * 10.0, 10.0 + rand() * 10.0, 10.0 + rand() * 10.0), glam::Quat::from_euler(glam::EulerRot::XYZ, 0.4, 0.7, 0.2)),
				};
				let mut part = block(Vec3::ZERO, size);
				part.cframe = Affine3A::from_rotation_translation(rot, pos);
				part.transparency = if idx % 3 == 0 { rand() * 0.95 } else { 0.0 };
				parts.push(Arc::new(part));
			}
			let scene = Scene { parts, ..Default::default() };
			let local = LocalFillers::new(&scene);
			let every: Vec<u32> = (0..local.fillers.len() as u32).collect();
			for &(offset, radius) in &[(Vec3::new(1.5, 3.0, -2.5), 26.0), (Vec3::new(-18.0, 8.0, 14.0), 18.0), (Vec3::ZERO, 0.0)] {
				let centre = origin + offset;
				let first = ((centre - (radius + 4.0)) * 0.25).floor();
				let last = ((centre + (radius + 4.0)) * 0.25).floor();
				let dims = [(last.x - first.x) as usize + 1, (last.y - first.y) as usize + 1, (last.z - first.z) as usize + 1];
				let min = first * VOXEL;
				let near = local.cover(&local.query(min, dims), min, dims, centre, radius);
				let all = local.cover(&every, min, dims, centre, radius);
				let bits = |cover: &Option<[Vec<f32>; 3]>| cover.as_ref().map(|axes| axes.each_ref().map(|axis| axis.iter().map(|share| share.to_bits()).collect::<Vec<_>>()));
				assert_eq!(bits(&near), bits(&all), "origin {origin} offset {offset} radius {radius}");
				let Some(cover) = near else {
					continue;
				};
				// every 7th voxel the parts cover in part, across one axis after the other
				let partial = (0..cover[0].len()).filter(|&voxel| cover.iter().any(|axis| axis[voxel] > 0.02 && axis[voxel] < 0.98)).step_by(7);
				let mut checked = 0;
				for (turn, voxel) in partial.enumerate() {
					let axis = turn % 3;
					let at = corner(voxel, min, dims);
					let expected = local.fillers.iter().map(|part| part.filler.opacity * counted(&part.filler, at, axis)).sum::<f32>().min(1.0);
					let share = cover[axis][voxel];
					assert!((share - expected).abs() < 0.12, "origin {origin} offset {offset} radius {radius} voxel {voxel} axis {axis}: {share}, counted {expected}");
					checked += 1;
				}
				assert!(radius == 0.0 || checked > 5, "{checked} voxels");
			}
		}
	}

	/// The single-pass filler builder, hoisted `SheetLayer`/`SlantLayer`, separable `Slant::cells_in_layer`,
	/// cached `combine_full` and the sun's covers must match the plain reference bit-for-bit across
	/// leaning planks/slabs, upright sheets, turned and aligned blocks, transparent overlaps, `keep` updates,
	/// and extreme coordinates (`2^24`, `1e11`, tiny sizes, NaN/Inf parts).
	#[test]
	fn full_grid_fast_matches_reference_bit_for_bit() {
		fn ref_slant_cells(slant: &Slant, corner: Vec3A) -> [f32; CELLS * CELLS] {
			let mut cells = [0.0f32; CELLS * CELLS];
			let mut section = Polygon::default();
			for point in slant.section {
				section.push(point);
			}
			let section = section.cut(|point| point[1] - corner.y).cut(|point| corner.y + VOXEL - point[1]);
			if section.count == 0 {
				return cells;
			}
			let (low, high) = section.points().iter().fold((f32::MAX, f32::MIN), |(low, high), point| (low.min(point[0]), high.max(point[0])));
			if high - low <= 1e-6 {
				return cells;
			}
			let reach_x = slant.along[0].abs() * slant.half_along + slant.across[0].abs() * (high - low) * 0.5;
			let reach_z = slant.along[1].abs() * slant.half_along + slant.across[1].abs() * (high - low) * 0.5;
			let mid = (low + high) * 0.5;
			let (centre_x, centre_z) = (slant.middle.x + slant.across[0] * mid, slant.middle.z + slant.across[1] * mid);
			if centre_x + reach_x <= corner.x || centre_x - reach_x >= corner.x + VOXEL || centre_z + reach_z <= corner.z || centre_z - reach_z >= corner.z + VOXEL {
				return cells;
			}
			let cell = VOXEL / CELLS as f32;
			let along = |point: [f32; 2]| (point[0] - slant.middle.x) * slant.along[0] + (point[1] - slant.middle.z) * slant.along[1];
			let across = |point: [f32; 2]| (point[0] - slant.middle.x) * slant.across[0] + (point[1] - slant.middle.z) * slant.across[1];
			let (a, b) = ((slant.across[0] * cell).abs(), (slant.across[1] * cell).abs());
			let spread = (a.min(b), a.max(b));
			for k in 0..CELLS {
				for i in 0..CELLS {
					let (x, z) = (corner.x + i as f32 * cell, corner.z + k as f32 * cell);
					let corners = [[x, z], [x + cell, z], [x + cell, z + cell], [x, z + cell]];
					let (mut u_lo, mut u_hi, mut v_lo, mut v_hi) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
					for point in corners {
						let (u, v) = (along(point), across(point));
						(u_lo, u_hi, v_lo, v_hi) = (u_lo.min(u), u_hi.max(u), v_lo.min(v), v_hi.max(v));
					}
					if u_hi < -slant.half_along || u_lo > slant.half_along || v_hi < low || v_lo > high {
						continue;
					}
					if u_lo >= -slant.half_along && u_hi <= slant.half_along {
						cells[i + CELLS * k] = if v_lo >= low && v_hi <= high { 1.0 } else { (between(high - v_lo, spread) - between(low - v_lo, spread)).clamp(0.0, 1.0) };
						continue;
					}
					let mut square = Polygon::default();
					for point in corners {
						square.push(point);
					}
					let cut = square
						.cut(|point| along(point) + slant.half_along)
						.cut(|point| slant.half_along - along(point))
						.cut(|point| across(point) - low)
						.cut(|point| high - across(point));
					cells[i + CELLS * k] = cut.area() / (cell * cell);
				}
			}
			cells
		}

		fn ref_filler_cells(filler: &Filler, at: Vec3A, top: f32) -> [f32; CELLS * CELLS] {
			if let Some(slant) = filler.slant {
				let mut cells = ref_slant_cells(&slant, at);
				let sheet = filler.sheet_share(at, top);
				if sheet > cells.iter().sum::<f32>() / (CELLS * CELLS) as f32 {
					cells = [sheet; CELLS * CELLS];
				}
				cells
			} else {
				filler.cells(at, top)
			}
		}

		fn ref_voxels(filler: &Filler, min: Vec3, dims: [usize; 3], top: f32) -> Vec<(u32, f32)> {
			let [nx, _, nz] = dims;
			let mut out = Vec::new();
			let Some((first, last)) = reach(filler, min, dims) else {
				return out;
			};
			for y in first[1]..=last[1] {
				for z in first[2]..=last[2] {
					for x in first[0]..=last[0] {
						let voxel = x + nx * (z + nz * y);
						let share = ref_filler_cells(filler, corner(voxel, min, dims), top).iter().sum::<f32>() / (CELLS * CELLS) as f32;
						if share > 0.0 {
							out.push((voxel as u32, share));
						}
					}
				}
			}
			out
		}

		fn ref_combine<V: AsRef<[(u32, f32)]>>(fillers: &[Filler], filled: &[V], (min, dims): (Vec3, [usize; 3]), top: f32) -> Vec<f32> {
			let [nx, ny, nz] = dims;
			let mut tx = vec![1.0f32; nx * ny * nz];
			let mut partial: Vec<(u32, u32, f32)> = Vec::new();
			for (number, list) in filled.iter().enumerate() {
				let opacity = fillers[number].opacity;
				for &(voxel, share) in list.as_ref() {
					if share >= 1.0 - 1e-6 {
						tx[voxel as usize] *= 1.0 - opacity;
					} else {
						partial.push((voxel, number as u32, share));
					}
				}
			}
			partial.sort_unstable_by_key(|&(voxel, number, _)| (voxel, number));
			for group in partial.chunk_by(|a, b| a.0 == b.0) {
				let voxel = group[0].0 as usize;
				if let [(_, number, share)] = group {
					tx[voxel] *= 1.0 - (share * fillers[*number as usize].opacity).min(1.0);
					continue;
				}
				// what the parts leave open seen from above, and what the sheets leave of the voxel's side: the less of the two
				let mut above = [1.0f32; CELLS * CELLS];
				let mut beside = 1.0f32;
				for &(_, number, _) in group {
					let filler = &fillers[number as usize];
					let at = corner(voxel, min, dims);
					let covered = filler.slant.map_or_else(|| filler.footprint(at), |slant| ref_slant_cells(&slant, at));
					for (cell, share) in above.iter_mut().zip(covered) {
						*cell *= 1.0 - (share * filler.opacity).min(1.0);
					}
					let sheet = filler.sheet_share(at, top);
					if sheet > covered.iter().sum::<f32>() / (CELLS * CELLS) as f32 {
						beside *= 1.0 - (sheet * filler.opacity).min(1.0);
					}
				}
				let open = above.iter().sum::<f32>() / (CELLS * CELLS) as f32;
				tx[voxel] *= if beside < open { beside } else { open };
			}
			tx
		}

		let mut seed = 0x51a7_c0deu32;
		let mut rand = || {
			seed ^= seed << 13;
			seed ^= seed >> 17;
			seed ^= seed << 5;
			seed as f32 / u32::MAX as f32
		};
		let sun_dir = Vec3::new(0.4, 0.85, -0.35).normalize();
		for origin in [Vec3::ZERO, Vec3::new(16_000.0, -120.0, -12_000.0), Vec3::new(16_777_216.0, 0.0, 16_777_216.0), Vec3::new(1e11, 0.0, -1e11)] {
			let mut parts = Vec::new();
			// Ground plate + NaN/Inf garbage part that must be skipped cleanly
			parts.push(Arc::new(block(origin + Vec3::new(-40.0, -4.0, -40.0), origin + Vec3::new(40.0, 0.0, 40.0))));
			let mut bad = block(Vec3::ZERO, Vec3::ONE);
			bad.cframe = Affine3A::from_translation(Vec3::new(f32::NAN, f32::INFINITY, 0.0));
			parts.push(Arc::new(bad));
			// 90 mixed parts: leaning planks (thin & thick), leaning slabs, upright sheets (aligned & turned),
			// turned non-sheet blocks, aligned blocks, tiny sheets, overlapping transparent parts
			for idx in 0..90 {
				let pos = origin + Vec3::new((rand() - 0.5) * 44.0, 1.0 + rand() * 20.0, (rand() - 0.5) * 44.0);
				let (size, rot) = match idx % 6 {
					0 => {
						// Thin leaning plank
						let yaw = rand() * std::f32::consts::TAU;
						let tilt = (5.0 + rand() * 80.0).to_radians();
						(Vec3::new(3.0 + rand() * 10.0, 4.0 + rand() * 14.0, 0.05 + rand() * 0.6), glam::Quat::from_rotation_y(yaw) * glam::Quat::from_rotation_x(tilt))
					}
					1 => {
						// Thick leaning slab (up to 3.9 studs thick)
						let yaw = rand() * std::f32::consts::TAU;
						let tilt = (10.0 + rand() * 75.0).to_radians();
						(Vec3::new(4.0 + rand() * 12.0, 6.0 + rand() * 16.0, 0.8 + rand() * 3.0), glam::Quat::from_rotation_y(yaw) * glam::Quat::from_rotation_z(tilt))
					}
					2 => (Vec3::new(0.2 + rand() * 2.5, 4.0 + rand() * 12.0, 3.0 + rand() * 14.0), glam::Quat::from_rotation_y(rand() * std::f32::consts::TAU)),
					3 => (Vec3::new(0.3 + rand() * 1.5, 3.0 + rand() * 10.0, 4.0 + rand() * 12.0), glam::Quat::IDENTITY),
					4 => (
						Vec3::new(0.5 + rand() * 10.0, 0.5 + rand() * 10.0, 0.5 + rand() * 10.0),
						glam::Quat::from_euler(glam::EulerRot::YXZ, rand() * std::f32::consts::TAU, rand() * std::f32::consts::PI, rand() * std::f32::consts::PI),
					),
					_ => (Vec3::new(1e-3 + rand() * 12.0, 1e-3 + rand() * 10.0, 1e-3 + rand() * 12.0), glam::Quat::IDENTITY),
				};
				let mut part = block(Vec3::ZERO, size);
				part.cframe = Affine3A::from_rotation_translation(rot, pos);
				part.transparency = if idx % 3 == 0 { rand() * 0.9 } else { 0.0 };
				parts.push(Arc::new(part));
			}
			let scene = Scene { parts, ..Default::default() };
			let fillers: Vec<Filler> = scene.parts.iter().filter_map(|p| fill(p).map(|f| Filler::new(p, f))).collect();
			let Place { origin: min, dims, .. } = place_in(&scene, None, true).unwrap();
			let top = tune().sheet;

			// Reference sky transmissions, and the sun's covers with every part asked about every voxel
			let ref_sky_lists: Vec<Vec<(u32, f32)>> = fillers.iter().map(|f| ref_voxels(f, min, dims, top)).collect();
			let ref_sky_tx = ref_combine(&fillers, &ref_sky_lists, (min, dims), top);
			// (where a stud is a float's last digits a turned box's rounding passes its reach: there the voxels it reaches alone)
			let local: Vec<_> = fillers.iter().map(|f| (LocalFiller::new(f.clone(), None, 0), reach(f, min, dims))).collect();
			let near = origin.abs().max_element() < 1e5;
			let reached = |span: &Option<([usize; 3], [usize; 3])>, voxel: usize| {
				let at = [voxel % dims[0], voxel / dims[0] / dims[2], voxel / dims[0] % dims[2]];
				span.is_some_and(|(first, last)| (0..3).all(|axis| (first[axis]..=last[axis]).contains(&at[axis])))
			};
			let ref_sides: Vec<Sides> = (0..dims.iter().product())
				.map(|voxel| {
					let shares = local.iter().filter(|(_, span)| near || reached(span, voxel)).filter_map(|(f, _)| Some(f.box_share(corner(voxel, min, dims))?.map(|share| (share * f.filler.opacity * 255.0 + 0.01).floor())));
					shares.fold([0.0f32; 3], |sum, share| std::array::from_fn(|axis| (sum[axis] + share[axis]).min(255.0))).map(|side| side as u8)
				})
				.collect();
			let cover = SunCover::new(&fillers, min, dims);
			assert!(cover.sides == ref_sides, "origin {origin}: {} voxels' covers for the sun differ", cover.sides.iter().zip(&ref_sides).filter(|(a, b)| a != b).count());
			let ref_sun_tx: Vec<f32> = ref_sides.iter().map(|&sides| SunCover::through(sun_dir)(sides)).collect();

			// Fast path: build_filler + combine_full
			let builds: Vec<FillerBuild> = fillers.iter().map(|f| build_filler(f, min, dims, top)).collect();
			for (idx, (b, r)) in builds.iter().zip(&ref_sky_lists).enumerate() {
				assert_eq!(b.sky.len(), r.len(), "origin {origin} filler {idx} sky len mismatch");
				for (&(av, as_), &(bv, bs)) in b.sky.iter().zip(r) {
					assert_eq!((av, as_.to_bits()), (bv, bs.to_bits()), "origin {origin} filler {idx} voxel {av}/{bv}: fast={as_} ref={bs}");
				}
			}
			for (i, (a, b)) in combine_full(&fillers, &builds, (min, dims), top).iter().zip(&ref_sky_tx).enumerate() {
				assert_eq!(a.to_bits(), b.to_bits(), "origin {origin} sky tx voxel {i}: fast={a} ref={b}");
			}

			// Full build_from (both keep=false and keep=true + incremental update)
			let ref_values = propagate(&ref_sky_tx, dims, &chunk_floors(min, dims, dims[1]), None);
			let ref_sun_values = propagate_sun(&ref_sun_tx, dims, sun_dir, None);
			for keep in [false, true] {
				let state = build_from(&scene, None, keep, Some(sun_dir)).unwrap();
				assert_eq!(state.values, ref_values, "origin {origin} keep={keep} sky values mismatch");
				assert_eq!(state.sun.as_deref(), Some(ref_sun_values.as_slice()), "origin {origin} keep={keep} sun values mismatch");
				if keep && origin == Vec3::ZERO {
					// Move one leaning plank and verify incremental update matches fresh build bit-for-bit
					let mut moved = scene.clone();
					let mut p = (*moved.parts[2]).clone();
					p.cframe.translation += Vec3A::new(3.0, 1.5, -2.0);
					moved.parts[2] = Arc::new(p);
					let updated = build_from(&moved, Some(state), true, Some(sun_dir)).unwrap();
					let fresh = build_from(&moved, None, false, Some(sun_dir)).unwrap();
					assert_eq!(updated.values, fresh.values, "incremental sky update mismatch");
					assert_eq!(updated.sun, fresh.sun, "incremental sun update mismatch");
				}
			}
		}
	}
}
