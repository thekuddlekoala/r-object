//! What a scene costs Roblox to draw from a camera: draw calls and triangles per render pass as
//! Roblox's own counters report them (`Stats.SceneDrawcallCount`, the Shift+F2 render stats,
//! `SceneAnalysisService:GetTriangleCompositionAsync`), the batches behind them, and what would cut
//! them most.
//!
//! Roblox draws its world in batches: every copy of one geometry with one appearance is one draw call
//! however many there are, however far apart and whatever their colours, sizes or rotations; most of
//! a map's draw calls come from what splits batches. The rules here were measured in the capture
//! Studio against those counters, one property at a time (notes/cost.md has each measurement), and
//! `r-object cost --studio` checks a whole scene's views against them.

pub mod agent;
pub mod attribute;
mod canvas;
pub use r_object_draw::cost::cull;
pub mod edits;
pub mod findings;
pub mod grid;
pub mod ids;
pub mod images;
pub mod memory;
pub use r_object_draw::cost::meshes;
pub mod pixels;
pub mod prices;
pub mod report;
#[cfg(windows)]
pub mod studio;
pub mod timeline;

use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::render::camera::Camera;
use crate::scene::extract::{GLASS, Undrawn, blank_decals, mesh_type};
use crate::scene::load::Document;
use crate::scene::{Geometry, Part, Scene, props};
use canvas::Area;
use cull::{Culler, world_box};
use meshes::Meshes;

#[doc(hidden)]
pub use r_object_scene::cost::in_scene;
#[doc(hidden)]
pub use r_object_draw::cost::in_draw;
pub(crate) use in_scene::FORCEFIELD;
pub(crate) use in_draw::{ALPHA_TRANSPARENCY, OCCLUDER_MIN_PIXELS, Occluder};
#[cfg(test)]
pub(crate) use in_draw::{occluding_for, triangles_box};
use in_draw::occluder_shape;
/// `Enum.Material.Plastic` and SmoothPlastic
const PLASTIC: u32 = 256;
const SMOOTH_PLASTIC: u32 = 272;
/// Roblox's own weighting of a draw call against triangles (its Studio assistant's scene-analysis
/// skill: "each draw call costs roughly the equivalent of 20,000 triangles"): how opportunities rank.
pub const TRIANGLES_PER_DRAW: f64 = 20_000.0;
/// Copies of one batch draw apart by distance from the camera: under 600 studs, under 1,200, beyond
/// (cost-probes m8).
const DISTANCE_BANDS: [f32; 2] = [600.0, 1200.0];

/// The level of detail an item draws from a camera at `eye` with a vertical field of view of `fov`
/// degrees, and its triangles there (crate::lod: by the distance to its box, Performance taking its
/// whole chain, Automatic its high-quality levels; a Performance mesh without a chain the levels
/// Roblox made for it, where its level-of-detail representation did not load). Roblox's cloud levels of detail (Workspace
/// MeshStreamingAndImprovedLods) replace this where enabled; many live places have it Disabled.
fn item_level(item: &Item, eye: Vec3, fov: f32) -> (usize, u64) {
	level_under(item, item.lod, eye, fov)
}

/// [`item_level`] under another fidelity's rule.
fn level_under(item: &Item, rule: Option<ItemLod>, eye: Vec3, fov: f32) -> (usize, u64) {
	let Some(rule) = rule else { return (0, u64::from(item.triangles[0])) };
	let (low, high) = item.level_bounds.unwrap_or(item.bounds);
	let by_distance = crate::lod::level_at(crate::lod::box_distance(eye, low, high), fov);
	if item.triangles.len() < 2 && rule.fidelity == crate::lod::PERFORMANCE {
		return (by_distance, (f64::from(item.triangles[0]) * f64::from(crate::lod::RUNTIME_LEVELS[by_distance])).round() as u64);
	}
	let level = crate::lod::fidelity_level(rule.fidelity, by_distance, item.triangles.len(), rule.high_quality);
	(level, u64::from(item.triangles[level]))
}

/// What a MeshPart's RenderFidelity takes of its chain (crate::lod).
#[derive(Clone, Copy, Debug)]
pub struct ItemLod {
	pub fidelity: u32,
	/// The file's high-quality levels (Automatic takes those)
	pub high_quality: u8,
}

/// Which of the two lists of see-through things a DepthOfFieldEffect makes Roblox draw a thing in (client 0.751): one
/// takes what is nearer than where the far blur is whole, the other what reaches past its start, so what lies between draws
/// twice (notes/cost.md "Under a DepthOfFieldEffect").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FarBlur {
	/// FocusDistance and InFocusRadius together, as depth along the view.
	start: f32,
	whole: f32,
}

impl FarBlur {
	fn new(start: f32) -> Self {
		let start = start.max(0.0);
		FarBlur { start, whole: (1280.0 * (start + 0.5)).sqrt() }
	}

	/// Whether a thing whose middle lies `depth` studs along the view and which reaches `radius` studs around it draws in
	/// the near list and in the far one. One wider than a third of the start's depth is always in the far one.
	fn lists(&self, depth: f32, radius: f32) -> (bool, bool) {
		(depth - radius < self.whole, depth + radius > self.start || radius * 3.0 > self.start)
	}
}

/// The cells of the world Roblox keeps its parts in ([`crate::lod::GROUP_CELL`]), each with the box round all that stand in
/// it.
#[derive(Default)]
struct Cells {
	index: HashMap<glam::IVec3, u32>,
	boxes: Vec<(Vec3, Vec3)>,
}

impl Cells {
	/// Adds a part to the cell of its middle (none for one that is not finite).
	fn add(&mut self, middle: Vec3, (low, high): (Vec3, Vec3)) -> Option<u32> {
		let index = *self.index.entry(crate::lod::group_cell(middle)?).or_insert_with(|| {
			self.boxes.push((low, high));
			self.boxes.len() as u32 - 1
		});
		let bounds = &mut self.boxes[index as usize];
		*bounds = (bounds.0.min(low), bounds.1.max(high));
		Some(index)
	}
}

/// A place in a depth-sorted list of see-through things, where only neighbours of one batch share a draw.
struct Sorted {
	depth: f32,
	/// Its label (`u32::MAX`: always alone), its level of detail and distance band, and the pass of a ForceField part.
	batch: (u32, u8, u8),
	item: usize,
	triangles: u64,
	/// Left out itself (out of view, hidden or too small), which still parts what sorts on either side of it.
	left_out: bool,
	/// Drawn in the near list as well.
	again: bool,
}

/// The depth-sorted lists of a view: refracting Glass, what draws sharp, and what a far blur takes.
#[derive(Default)]
struct Lists {
	glass: Vec<Sorted>,
	near: Vec<Sorted>,
	far: Vec<Sorted>,
}

/// Which of the distance bands copies batch apart by ([`DISTANCE_BANDS`]).
fn distance_band(distance: f32) -> usize {
	DISTANCE_BANDS.iter().filter(|edge| distance >= **edge).count()
}

/// The segments Roblox draws a Beam with from `eye`: all of them while its farther end is within 200 studs, then fewer,
/// falling to a tenth at 920 studs, at least one (Studio 0.751 Scene Analysis, two triangles a segment: a 40-segment
/// beam at 150, 200, 450, 600, 750, 825, 900 and 1,000 studs read 80, 78, 54, 38, 24, 16, 8 and 8 triangles, a
/// 10-segment one at 300, 600 and 900 read 16, 8 and 2, zoom made no difference, and a beam running 600 studs off
/// to the side took its far end's count). And no more than one for every 0.05 studs of it (client 0.751: of 10 segments a
/// beam 0.05, 0.1, 0.2 and 0.5 studs long drew 1, 2, 4 and 10).
fn beam_segments(beam: &crate::scene::beams::Beam, eye: Vec3) -> u32 {
	let far = eye.distance(Vec3::from(beam.attachment0.translation)).max(eye.distance(Vec3::from(beam.attachment1.translation)));
	let share = ((1000.0 - far) / 800.0).clamp(0.1, 1.0);
	let steps = (beam_length(beam) / 0.05 + 0.01) as u32;
	((beam.segments.max(1) as f32 * share).floor() as u32).min(steps).max(1)
}

/// The length of a straight Beam; of a curved one the most it can be.
fn beam_length(beam: &crate::scene::beams::Beam) -> f32 {
	(beam.attachment1.translation - beam.attachment0.translation).length() + beam.curve_size0.abs() + beam.curve_size1.abs()
}

/// Skinned meshes outside a Humanoid's model batch per cube of this many studs (cost-probes k2).
const SKINNED_CELL: f32 = 128.0;
/// Bones a FastCluster holds: a part takes one, each Bone under it one more (cost-probes m11, m12).
const CLUSTER_BONES: u32 = 72;

/// Roblox's render passes, as `SceneAnalysisService:GetTriangleCompositionAsync` names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Pass {
	Opaque,
	Transparent,
	Particles,
	#[serde(rename = "UI")]
	Ui,
	Sky,
	Cloud,
	GenericPostProcess,
	/// Left out of `total`: Roblox caches shadow maps, and its guidance leaves them out of budgets.
	Shadows,
	/// The ScreenGuis, left out of `total`: Roblox counts 2D UI apart from the scene (`Stats.UI2DDrawcallCount`).
	#[serde(rename = "UI2D")]
	Ui2d,
}

impl Pass {
	pub fn name(self) -> &'static str {
		match self {
			Pass::Opaque => "Opaque",
			Pass::Transparent => "Transparent",
			Pass::Particles => "Particles",
			Pass::Ui => "UI",
			Pass::Sky => "Sky",
			Pass::Cloud => "Cloud",
			Pass::GenericPostProcess => "GenericPostProcess",
			Pass::Shadows => "Shadows",
			Pass::Ui2d => "UI2D",
		}
	}
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Count {
	pub draws: u64,
	pub triangles: u64,
}

impl Count {
	pub fn add(&mut self, draws: u64, triangles: u64) {
		self.draws += draws;
		self.triangles += triangles;
	}

	/// Draw calls plus triangles at Roblox's weighting ([`TRIANGLES_PER_DRAW`]).
	pub fn weight(&self) -> f64 {
		self.draws as f64 + self.triangles as f64 / TRIANGLES_PER_DRAW
	}
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CostOptions {
	/// `Enum.Technology` to count for, the scene's Lighting's when absent (transparent Glass depends
	/// on it).
	pub technology: Option<u32>,
	/// Graphics quality level 1-21 (21 when absent: Studio's edit quality, where most was measured).
	pub quality: Option<u32>,
	/// Client graphics slider bar 1-10 (`SavedQualityLevel`), mapped to engine quality 1-21 via
	/// [`crate::lod::client_to_engine_quality`] (an even spread: bar 3 -> engine 5, 470 studs).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub client_quality: Option<u32>,
	/// Frustum culling only.
	pub no_occlusion: bool,
	/// Every mesh at full detail, as Studio draws at MeshPartDetailLevel Level00 (`cost --check` without `--lod`
	/// sets it; a fresh Studio profile starts at DistanceBased);
	/// otherwise each MeshPart at the level of detail its distance and RenderFidelity give
	/// (crate::lod: Performance its whole chain past 250, 500, 2,000 and 3,000 studs to its box at a
	/// 70-degree field of view, Automatic its high-quality levels).
	pub full_detail: bool,
	/// The triangles Roblox draws each mesh with, by its asset id, under 250 studs and from 250, 500, 2,000 and 3,000
	/// (`r-object cost --mesh-levels`), in place of what the mesh's file and RenderFidelity Automatic say ([`Meshes::with_levels`]).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub mesh_levels: Option<std::collections::BTreeMap<String, Vec<u32>>>,
	/// With `r-object cost --check`: Studio counts at the levels of detail too (its MeshPartDetailLevel
	/// DistanceBased and edit quality `quality` while it measures), not at full detail.
	pub studio_lod: bool,
	/// Batches, occluders used, missed occluders and tested groups listed per view in the job's report
	/// (24 when absent; cost.json lists every one).
	pub top: Option<usize>,
	/// No draw-call and heat images, only the numbers.
	pub no_images: bool,
	/// A grid run's cell size in studs (`r-object cost --grid`): its `grid<x>_<z>-<yaw>` views make
	/// `grid.json` and the grid pictures instead of an image per view.
	pub grid: Option<f32>,
	/// The area a grid run covers, as its report names it.
	pub grid_area: Option<String>,
	/// Write `items.json` (`r-object cost --items`): every item and, per view, the ones drawn (level,
	/// triangles) and the ones occlusion hides.
	pub items: bool,
	/// Estimate deduplicated mesh and texture memory in bytes (`r-object cost --memory`; off by default
	/// so runs that do not ask for memory read no textures and download no packs).
	pub memory: bool,
	/// Every emitter in `visible.fullest` (`r-object cost --all-emitters`), not the fullest few.
	pub all_emitters: bool,
	/// The cost loop (cost::agent): every view's work attributed to instances and priced in phone ms,
	/// the instance tree, ranked findings with their edits (`analysis.json`, `tree.json`,
	/// `analysis.txt`).
	pub attribute: bool,
	/// With `attribute`: count each view's pixels (a layers render of it): opaque pixels, blended
	/// layers and lights per instance.
	pub pixels: bool,
	/// `phone` or `desktop` (cost::prices::Preset): the device the pixels are counted for.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub preset: Option<String>,
	/// Pixels counted at this fraction of the preset's resolution each way (1: every pixel; the
	/// preset's own when absent: a third for the phone, a half for the desktop).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub pixel_scale: Option<u32>,
	/// With `attribute`: `<view>.heat-cost.png`, `-overdraw`, `-lights` and `-density`.
	pub heat: bool,
	/// With `attribute`: edits to try (cost::edits), each trial costed against the same views.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub edits: Option<edits::EditsFile>,
	/// With `edits`: draw every view before and after, and report the pixels each trial changes.
	pub look: bool,
	/// With `edits`: write each trial's changes and the Lune scripts applying them here.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub export: Option<std::path::PathBuf>,
	/// With `attribute`: instances explained view by view.
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub explain: Vec<String>,
	/// With `attribute`: limits per view (agent::Budget::parse).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub budget: Option<String>,
	/// With `budget`: the run fails when a view is over it.
	pub fail_over_budget: bool,
	/// Multi-frame timeline costing (`--duration` or `--times`): steps a playback from one load and
	/// writes `timeline.json` and `analysis.txt`.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub timeline: Option<timeline::TimelineOptions>,
}

impl CostOptions {
	pub(crate) fn quality(&self) -> u32 {
		if let Some(bar) = self.client_quality {
			crate::lod::client_to_engine_quality(bar)
		} else {
			self.quality.unwrap_or(21).clamp(1, 21)
		}
	}
}

/// What draws, as Roblox counts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Kind {
	Part,
	Decal,
	Texture,
	Highlight,
	Emitter,
	Beam,
	Trail,
	Billboard,
	Surface,
	Adornment,
	NameTag,
	ScreenGui,
}

/// Which clusters a part's draws join.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cluster {
	/// The world's instanced batches.
	Static,
	/// A Humanoid's model (a FastCluster): its parts batch only with each other. The second field
	/// counts the clusters it fills before (72 bones each).
	Character(u32, u16),
	/// A skinned mesh outside a Humanoid: FastClusters by the cell it is in, 72 bones each.
	Skinned([i32; 3], u16),
}

impl Cluster {
	/// The same model or cell's cluster of this number (from 0).
	fn numbered(self, number: u16) -> Self {
		match self {
			Cluster::Static => Cluster::Static,
			Cluster::Character(id, _) => Cluster::Character(id, number),
			Cluster::Skinned(cell, _) => Cluster::Skinned(cell, number),
		}
	}
}

/// One thing Roblox draws: its batch (`label`, shared by everything that draws with it), its pass
/// and triangles, and where it is.
#[derive(Clone, Debug)]
pub struct Item {
	pub kind: Kind,
	pub pass: Pass,
	/// Index into [`Analysis::labels`]: items with one label are one batch; `None` draws alone.
	pub label: Option<u32>,
	/// Drawn sorted by depth with the transparent geometry: one label shares a draw only with what
	/// lies at the same depth along the view (ForceField, transparent parts holding decals,
	/// Highlights; notes/cost.md "Sorted").
	pub sorted: bool,
	/// Draw calls each batch of it makes (2: ForceField, transparent Glass under Unified or below
	/// quality 16; 12: a SelectionBox).
	pub draws: u32,
	/// Triangles per level of detail (one entry: no chain), each draw's.
	pub triangles: Vec<u32>,
	/// A MeshPart whose level of detail steps down with distance (its fidelity's hold on its chain);
	/// `None`: always full detail.
	pub lod: Option<ItemLod>,
	/// The box its level goes by: the one round its batch's copies in its cell ([`crate::lod::group_boxes`]), its own when
	/// absent.
	pub level_bounds: Option<(Vec3, Vec3)>,
	/// A part's Size length: left out where the quality's view distance or size cull leaves it
	/// (crate::lod::Lod::drawn); `None` for what those do not cull.
	pub cull: Option<f32>,
	/// The box around it in the world, which the view takes it by.
	pub bounds: (Vec3, Vec3),
	/// The corners of a part's own box, turned as it is, by which it is hidden ([`Item::tested`]).
	pub corners: Option<[Vec3; 8]>,
	pub center: Vec3,
	/// Index into `scene.parts` (parts, their decals and Highlights).
	pub part: Option<usize>,
	pub path: String,
	/// The geometry and appearance parts of the label (opportunities compare them).
	pub geometry: Option<u32>,
	pub appearance: Option<u32>,
	pub transparent: bool,
	pub cluster: Cluster,
	/// Drawn only within this distance of the camera (a BillboardGui's MaxDistance, a Humanoid's
	/// NameDisplayDistance).
	pub max_distance: f32,
	/// Left out of occlusion culling (AlwaysOnTop Highlights and what a Highlight covers; no GUI is hidden anyway).
	pub always: bool,
	/// Every draw of it is wasted: nothing of it shows (a Beam or emitter at Transparency 1, a Beam
	/// of width 0).
	pub invisible: bool,
	/// A FastCluster's (a Humanoid's model, skinned meshes' cell) box: the cluster is culled as one.
	pub cluster_bounds: Option<(Vec3, Vec3)>,
	/// Drawn in the depth-sorted queue of transparent things, where only consecutive items of one
	/// batch share a draw (m10): transparent parts, decals on transparent or invisible parts, every
	/// emitter, beam and trail, GUIs and adornments not AlwaysOnTop; a ForceField part twice (its two
	/// passes, each a run of its own). Not a character's see-through parts.
	pub queued: u8,
	/// Refracting Glass: sorted among its like in a queue of its own.
	pub glass: bool,
	/// The cell of the world it stands in ([`Analysis::cells`]): a queued part or decal that is out of view or hidden still
	/// parts the runs around it while its cell is in view.
	pub cell: Option<u32>,
}

/// A large solid part that never occludes, and why: what a block inside it would hide is what
/// [`OcclusionWork::missed`] reports. (Not cut-outs and slightly transparent parts: a block would
/// show through them.)
struct NotOccluder {
	bounds: (Vec3, Vec3),
	cframe: glam::Affine3A,
	size: Vec3,
	reason: String,
	path: String,
}

/// Parts that never occlude, considered as missed occluders while they cover at least this share of
/// the view (smaller ones would hide little).
const MISSED_MIN_SHARE: f32 = 0.01;
/// Missed occluders tried per view, the largest on screen first.
const MISSED_PER_VIEW: usize = 12;
/// cost.json of more views than this is written compact (a grid's).
const PRETTY_VIEWS: usize = 64;

/// A scene prepared for the cost model: everything that draws, the occluders and the meshes.
pub struct Analysis {
	pub items: Vec<Item>,
	pub labels: Vec<String>,
	/// The mesh behind a geometry label (its key in `meshes`), and whether it is a union's.
	pub geometry_meshes: HashMap<u32, (String, bool)>,
	occluders: Vec<Occluder>,
	not_occluders: Vec<NotOccluder>,
	pub meshes: Meshes,
	/// The characters (Humanoid models) by path.
	pub characters: Vec<String>,
	/// `Enum.Technology` counted for.
	pub technology: u32,
	pub quality: u32,
	pub clouds: bool,
	/// Whether Lighting holds an Atmosphere, which takes the sky's place: no Sky pass is counted.
	pub atmosphere: bool,
	/// The far blur of a DepthOfFieldEffect. None without one, without FarIntensity, or below the quality that draws it.
	pub far_blur: Option<FarBlur>,
	/// The boxes round all parts, invisible ones too, in each cell of the world.
	cells: Vec<(Vec3, Vec3)>,
	pub sun: Vec3,
	pub moon: Vec3,
	/// The sun's and moon's angular sizes in degrees (0: not shown).
	pub celestial: (f32, f32),
	pub warnings: Vec<String>,
	/// Workspace.MeshStreamingAndImprovedLods as the place sets it (Enabled ignores RenderFidelity).
	pub mesh_streaming: Option<u32>,
	/// Each item's [`tested_group`], found once for every view that tests it
	tested_groups: Vec<std::sync::OnceLock<String>>,
	/// The emitters' items (by index into `items`) with their particles, for the share of each view
	/// they cover, and the `CameraFollow` part each rides on (scene::follow).
	emitters: HashMap<usize, EmitterItem>,
	/// The beams' and trails' items, for what their ribbons shade from each view.
	beams: HashMap<usize, crate::scene::beams::Beam>,
	trails: HashMap<usize, crate::scene::trails::Trail>,
	/// The SurfaceGuis' items with their face's centre and normal: each draws for an eye in front of its face only.
	surface_faces: HashMap<usize, (Vec3, Vec3)>,
	/// The BillboardGui each billboard item (one a texture run) is of, for the billboards counted once.
	billboard_guis: HashMap<usize, rbx_dom_weak::types::Ref>,
	/// The name tags' items (the name's, and apart the health bar's), for what a camera shows of them.
	name_tags: HashMap<usize, (crate::scene::guis::NameTag, bool)>,
}

/// An emitter's steady state, and the part following the camera it stands on, if any.
struct EmitterItem {
	emitter: crate::scene::particles::ParticleEmitter,
	particles: Vec<crate::render::particles::Particle>,
	follow: Option<crate::scene::follow::Follow>,
}

impl EmitterItem {
	/// How many viewports' worth of blended pixels its particles shade from `camera`, moved by
	/// `offset` (a CameraFollow part's): the GPU's fill work for them, however transparent.
	fn fill(&self, camera: &Camera, aspect: f32, offset: Vec3) -> f32 {
		if offset == Vec3::ZERO {
			return crate::render::particles::shaded(&self.emitter, &self.particles, camera, aspect);
		}
		let mut emitter = self.emitter.clone();
		emitter.cframe.translation += glam::Vec3A::from(offset);
		let particles: Vec<_> = self.particles.iter().map(|particle| crate::render::particles::Particle { position: particle.position + offset, ..*particle }).collect();
		crate::render::particles::shaded(&emitter, &particles, camera, aspect)
	}
}

/// The box Roblox culls a Beam by, in the world: its two ends, grown every way by half the largest of Width0, Width1, CurveSize0
/// and CurveSize1 (client 0.751: where 25 beams left the view, each to four sides, to a twentieth of a stud).
/// Where the curve really runs, a curve that bends the other way (a CurveSize below 0), Segments, FaceCamera and ZOffset change
/// nothing.
fn beam_box(beam: &crate::scene::beams::Beam) -> (Vec3, Vec3) {
	let (a, b) = (Vec3::from(beam.attachment0.translation), Vec3::from(beam.attachment1.translation));
	let reach = Vec3::splat(beam.width0.max(beam.width1).max(beam.curve_size0).max(beam.curve_size1).max(0.0) * 0.5);
	(a.min(b) - reach, a.max(b) + reach)
}

/// What a beam or trail shades from a view, in viewports, as its ribbon's triangles land on screen.
fn ribbon_fill(vertices: &[crate::render::beams::BeamVertex], camera: &Camera, aspect: f32) -> f64 {
	let view = camera.view_projection(aspect);
	crate::render::particles::shaded_area(&view, vertices.chunks_exact(3).map(|t| [Vec3::from(t[0].position), Vec3::from(t[1].position), Vec3::from(t[2].position)])) as f64
}

#[derive(Default)]
struct Labels {
	names: Vec<String>,
	index: HashMap<String, u32>,
}

impl Labels {
	fn of(&mut self, label: String) -> u32 {
		if let Some(&index) = self.index.get(&label) {
			return index;
		}
		let index = self.names.len() as u32;
		self.names.push(label.clone());
		self.index.insert(label, index);
		index
	}
}

fn material_name(value: u32) -> String {
	props::enum_name("Material", value).map(str::to_string).unwrap_or_else(|| format!("Material {value}"))
}

fn face_name(face: u32) -> &'static str {
	["Right", "Top", "Back", "Left", "Bottom", "Front"].get(face as usize).copied().unwrap_or("?")
}

/// What a part draws, as a box of its own axes: its cframe and size, or with a SpecialMesh those of the mesh, which its Scale and
/// Offset take past the part (a FileMesh's from its file, in studs; the others' from the part's Size).
fn drawn_block(part: &Part, meshes: &Meshes) -> (glam::Affine3A, Vec3) {
	let Geometry::Special { mesh_type: kind, scale, offset, .. } = &part.geometry else {
		return (part.cframe, part.size);
	};
	let (low, high) = match (*kind, meshes.of(&part.geometry)) {
		(mesh_type::FILE_MESH, Some(stats)) => stats.bounds,
		(mesh_type::FILE_MESH, None) => return (part.cframe, part.size),
		_ => (part.size * -0.5, part.size * 0.5),
	};
	let (low, high) = (low * *scale, high * *scale);
	(part.cframe * glam::Affine3A::from_translation((low + high) * 0.5 + *offset), (high - low).abs())
}

/// A part's geometry as Roblox batches it: its shape, mesh, file mesh or union.
fn geometry_label(part: &Part) -> String {
	match &part.geometry {
		Geometry::Block => "Block".into(),
		Geometry::Ball => "Ball".into(),
		Geometry::Cylinder => "Cylinder".into(),
		Geometry::Wedge => "Wedge".into(),
		Geometry::CornerWedge => "CornerWedge".into(),
		Geometry::Truss { style } => format!("Truss {style}"),
		Geometry::Cone => "Cone".into(),
		Geometry::MeshPart { mesh, .. } => format!("MeshPart {}", short(mesh)),
		Geometry::Special { mesh_type: kind, mesh, .. } => match (*kind, mesh) {
			(mesh_type::FILE_MESH, Some(mesh)) => format!("SpecialMesh {}", short(mesh)),
			// the same cylinder turned upright: labelled (and batched) as before it stood up
			(mesh_type::CYLINDER_MESH, _) => "SpecialMesh Cylinder".into(),
			// a BlockMesh, the Brick's block without its surface types: labelled (and batched) as before
			(mesh_type::BLOCK_MESH, _) => "SpecialMesh Brick".into(),
			(kind, _) => format!("SpecialMesh {}", props::enum_name("MeshType", kind).unwrap_or("?")),
		},
		Geometry::Union { .. } => format!("Union {}", meshes::mesh_key(&part.geometry).unwrap_or_default()),
		Geometry::Collision { key, .. } => format!("Collision {key:016x}"),
	}
}

/// An asset as labels show it: its id alone (`rbxassetid://123` as `123`), other content as given.
fn short(uri: &str) -> String {
	let canonical = meshes::canonical(uri);
	canonical.strip_prefix("rbxassetid://").map(str::to_string).unwrap_or(canonical)
}

/// The Reflectance from which a Plastic or SmoothPlastic part batches apart from those without any (client 0.751: 0.01 beside
/// 0 one draw, 0.02 two, 0.2 beside 0.5 one): the first that is 4 of 255.
const REFLECTIVE: f32 = 4.0 / 255.0;

/// A part's appearance as Roblox batches it: a SurfaceAppearance's maps (which then decide alone:
/// Material and TextureID no longer split; its TexturePack only when it has no maps: a large place's
/// views with copies of one mesh whose packs differ matched Studio without them), else its material (and
/// MaterialVariant), texture and, of the plastics, whether it reflects; and whether a mesh is DoubleSided.
fn appearance_label(part: &Part, scene: &Scene) -> String {
	let sides = if part.double_sided { " double-sided" } else { "" };
	if let Some(sa) = &part.surface_appearance {
		let maps = [&sa.color_map, &sa.normal_map, &sa.roughness_map, &sa.metalness_map];
		if maps.iter().all(|map| map.is_none()) {
			return format!("SurfaceAppearance pack {}{sides}", sa.texture_pack.as_deref().map(short).unwrap_or_else(|| "-".into()));
		}
		let maps: Vec<String> = maps.iter().map(|map| map.as_deref().map(short).unwrap_or_else(|| "-".into())).collect();
		return format!("SurfaceAppearance {}{sides}", maps.join("/"));
	}
	let mut label = material_name(part.material);
	if let Some(variant) = scene.materials.variant(part.material, &part.material_variant) {
		label.push_str(&format!(" ({})", variant.name));
	}
	if let Some(texture) = &part.texture {
		label.push_str(&format!(" texture {}", short(texture)));
	}
	if matches!(part.material, PLASTIC | SMOOTH_PLASTIC) && part.reflectance >= REFLECTIVE {
		label.push_str(" reflective");
	}
	label.push_str(sides);
	label
}

/// `Enum.SurfaceType`s that Roblox draws as cylinders on the face, and the triangles of each.
const HINGE: u32 = 6;
const MOTOR: u32 = 7;
const STEPPING_MOTOR: u32 = 8;
const CYLINDER_TRIANGLES: u32 = 96;

/// The surface types of a Plastic part's faces, but for the Smooth ones, as its batch takes them (client 0.751): two parts share
/// a draw only with the same type on the same face. So for a part's own shapes and the SpecialMeshes that show its surface; a Head,
/// a BlockMesh and a file's mesh do not, and in the other materials surface types split nothing. Decals on them split alike.
fn surface_types(part: &Part, scene: &Scene) -> String {
	let shows = match &part.geometry {
		Geometry::Block | Geometry::Ball | Geometry::Cylinder | Geometry::Wedge | Geometry::CornerWedge => true,
		Geometry::Special { mesh_type: kind, .. } => matches!(*kind, mesh_type::BRICK | mesh_type::SPHERE | mesh_type::CYLINDER | mesh_type::WEDGE),
		_ => false,
	};
	if !shows || part.material != PLASTIC || scene.materials.variant(part.material, &part.material_variant).is_some() {
		return String::new();
	}
	let named = |(face, &kind): (usize, &u32)| (kind != 0).then(|| format!(" {} {}", props::enum_name("SurfaceType", kind).unwrap_or("?"), face_name(face as u32)));
	part.surfaces.iter().enumerate().filter_map(named).collect()
}

/// Triangles a part's shape draws (a1, g1), per level of detail for meshes.
fn part_triangles(part: &Part, meshes: &Meshes) -> Vec<u32> {
	match &part.geometry {
		Geometry::Block | Geometry::Truss { .. } => vec![12],
		Geometry::Cone => vec![64],
		Geometry::Ball => vec![432],
		Geometry::Cylinder => vec![96],
		Geometry::Wedge | Geometry::CornerWedge => vec![10],
		Geometry::Special { mesh_type: kind, .. } if *kind != mesh_type::FILE_MESH => match *kind {
			mesh_type::SPHERE => vec![432],
			mesh_type::HEAD => vec![846],
			mesh_type::CYLINDER | mesh_type::CYLINDER_MESH => vec![96],
			mesh_type::WEDGE => vec![10],
			mesh_type::PRISM | mesh_type::PYRAMID | mesh_type::PARALLEL_RAMP | mesh_type::RIGHT_ANGLE_RAMP => vec![0],
			_ => vec![12],
		},
		geometry => meshes.of(geometry).map(|stats| stats.lods.clone()).unwrap_or_else(|| vec![0]),
	}
}

/// What a label says for the image of a Decal or Texture without one.
const NO_IMAGE: &str = "(no image)";

/// What `scene` leaves out of the world, and Roblox keeps or draws ([`crate::scene::extract::undrawn`]).
pub(crate) fn undrawn(scene: &Scene, document: &Document) -> Undrawn {
	crate::scene::extract::undrawn(document, &scene.parts.iter().filter_map(|part| part.referent).collect())
}

/// The parts whose meshes the analysis of a scene needs: its own, and those left out that draw something.
pub(crate) fn meshed_parts(scene: &Scene, undrawn: &Undrawn) -> Vec<std::sync::Arc<Part>> {
	scene.parts.iter().chain(undrawn.parts.iter().filter_map(|part| part.part.as_ref())).cloned().collect()
}

/// Triangles a Decal or Texture on a face of a part draws: a MeshPart uses dominant box-face
/// assignment (d1: 100 meshes with a Top decal, 39 triangles each of 238; exact for uniformly scaled
/// MeshParts); Unions keep the positive-component rule because the renderer uses a non-dominant rule for
/// them and no Studio count is recorded. A SpecialMesh's Head (846) or FileMesh draws its whole mesh again
/// whatever the face, a ball or sphere mesh one of its six patches (72), a cylinder's end caps 24 and its
/// side faces 12; blocks, wedges and corner wedges 2 (Studio 0.751 Scene Analysis, one Decal at a time;
/// the FileMesh in client 0.751, on six faces of five meshes, with an image and without).
fn decal_triangles(part: &Part, face: u32, meshes: &Meshes) -> u32 {
	match &part.geometry {
		Geometry::MeshPart { .. } => meshes.of(&part.geometry).map(|stats| stats.facing[face.min(5) as usize]).unwrap_or(2),
		Geometry::Union { .. } => meshes.of(&part.geometry).map(|stats| stats.facing_positive[face.min(5) as usize]).unwrap_or(2),
		Geometry::Special { mesh_type: mesh_type::FILE_MESH, .. } => meshes.of(&part.geometry).and_then(|stats| stats.lods.first().copied()).unwrap_or(2),
		Geometry::Special { mesh_type: mesh_type::HEAD, .. } => 846,
		Geometry::Ball | Geometry::Special { mesh_type: mesh_type::SPHERE, .. } => 72,
		// faces are NormalId values: 0 Right and 3 Left are a cylinder's end caps
		Geometry::Cylinder | Geometry::Special { mesh_type: mesh_type::CYLINDER | mesh_type::CYLINDER_MESH, .. } => {
			if face == 0 || face == 3 { 24 } else { 12 }
		}
		_ => 2,
	}
}

/// Whether Glass at a Transparency above 0 draws twice: always under Unified, under Future at
/// quality 14 and below (gl2: 1 draw at 16 to 21, 2 at 1 to 14).
fn glass_draws_twice(technology: u32, quality: u32) -> bool {
	match technology {
		3 | 4 => quality <= 15,
		_ => true,
	}
}

/// The Bones under a part (not those under parts inside it): each takes a bone of its FastCluster.
fn bones_under(document: &Document, referent: rbx_dom_weak::types::Ref) -> u32 {
	let Some(instance) = document.dom.get_by_ref(referent) else { return 0 };
	instance
		.children()
		.iter()
		.filter_map(|child| document.dom.get_by_ref(*child))
		.filter(|child| !props::class_is_a(child.class.as_str(), "BasePart"))
		.map(|child| (child.class == "Bone") as u32 + bones_under(document, child.referent()))
		.sum()
}

/// A FastCluster's number after the first, for its batch labels.
fn cluster_number(chunk: u16) -> String {
	if chunk == 0 { String::new() } else { format!(" (cluster {})", chunk + 1) }
}

/// The Humanoid models parts belong to, by instance: the nearest Model at or above it that holds a Humanoid. Each instance's
/// children are looked through once, however many parts are under it: a map can keep 170,000 parts in
/// one Model, and the Workspace is a Model too.
#[derive(Default)]
struct HumanoidModels(HashMap<rbx_dom_weak::types::Ref, Option<rbx_dom_weak::types::Ref>>);

impl HumanoidModels {
	/// The Humanoid model a part belongs to: the nearest ancestor Model holding a Humanoid.
	fn of(&mut self, document: &Document, part: rbx_dom_weak::types::Ref) -> Option<rbx_dom_weak::types::Ref> {
		let mut current = document.dom.get_by_ref(part)?.parent();
		let mut passed = Vec::new();
		let mut model = None;
		while let Some(instance) = document.dom.get_by_ref(current) {
			if let Some(&known) = self.0.get(&current) {
				model = known;
				break;
			}
			passed.push(current);
			if props::is_a(instance, "Model") && instance.children().iter().any(|child| document.dom.get_by_ref(*child).is_some_and(|child| child.class == "Humanoid")) {
				model = Some(current);
				break;
			}
			current = instance.parent();
		}
		self.0.extend(passed.into_iter().map(|referent| (referent, model)));
		model
	}
}

/// What one GUI quad draws with: Roblox starts a new draw where the texture changes.
#[derive(Clone, Debug, PartialEq, Eq)]
enum GuiTexture {
	Plain,
	Image(String),
	/// A background or image with rounded corners: only one of the same size and radius shares its draw.
	Rounded(String),
	/// Text of any font: the glyphs share one atlas.
	Glyphs,
	/// A UIStroke, or a CanvasGroup's draw: it joins no other.
	Own(usize),
	/// Where a screen GUI's draw ends whatever follows: round a gradient's object and a clipping frame's content.
	Break,
}

/// The quads of each draw of a BillboardGui's or SurfaceGui's content, two triangles a quad: its quads in the order
/// they draw, one draw per run of one texture (Studio 0.751 Scene Analysis "UI": ten frames one draw of twenty
/// triangles, a frame and a label two, three images of one picture one and of three pictures three, two triangles
/// a glyph and none a space, two fonts one draw). A shown background's border is four quads more. Text with a
/// TextStrokeTransparency draws each glyph five times; a UIStroke is a draw of its own, the glyphs again on text and
/// four or eight quads on a frame ([`gui_strokes`]). An object turned off the canvas's axes draws five quads for each of
/// its own ([`softened`]). A CanvasGroup draws its content and one quad more. What stands out of its `canvas` (its GUI pixels
/// across and down) draws nothing ([`canvas`]).
fn gui_runs(document: &Document, root: rbx_dom_weak::types::Ref, canvas: [f32; 2]) -> Vec<u32> {
	texture_runs(ordered_quads(document, root, false, 0.0, &Area::canvas(canvas)).into_iter().map(|quad| (0, quad))).into_iter().map(|(_, count)| count).collect()
}

/// The shown quads of a GUI, or of a CanvasGroup turned by `turned` degrees, in the order they draw: `area` is where what is in it
/// stands.
fn ordered_quads(document: &Document, root: rbx_dom_weak::types::Ref, screen: bool, turned: f32, area: &Area) -> Vec<(i32, GuiTexture, u32)> {
	let global = document.dom.get_by_ref(root).is_some_and(|gui| props::enum_value(gui, "ZIndexBehavior", 1) == 0);
	let mut quads = Vec::new();
	gui_quads(document, root, global, screen, turned, area, &mut quads);
	if global {
		quads.sort_by_key(|&(z, _, _)| z);
	}
	quads
}

/// A draw per run of one texture, ended at a `Break`: the root its first quad came under, and its quads.
fn texture_runs(quads: impl Iterator<Item = (usize, (i32, GuiTexture, u32))>) -> Vec<(usize, u32)> {
	let mut runs: Vec<(usize, GuiTexture, u32)> = Vec::new();
	let mut broken = false;
	for (root, (_, texture, count)) in quads {
		if texture == GuiTexture::Break {
			broken = true;
			continue;
		}
		match runs.last_mut() {
			Some((_, last, total)) if !broken && *last == texture => *total += count,
			_ => runs.push((root, texture, count)),
		}
		broken = false;
	}
	runs.into_iter().map(|(root, _, count)| (root, count)).collect()
}

/// The shown quads under `referent`, each with its ZIndex: siblings in ZIndex order (Sibling behaviour), or the tree's
/// order for the caller to sort (Global). A screen GUI's draws also end round a gradient's object and a clipping
/// frame's content, and a text's contextual UIStroke joins its glyphs (Studio 0.751, one case at a time). `turned`: how far
/// the parents turn them, in degrees. `area`: where they are placed.
fn gui_quads(document: &Document, referent: rbx_dom_weak::types::Ref, global: bool, screen: bool, turned: f32, area: &Area, quads: &mut Vec<(i32, GuiTexture, u32)>) {
	let Some(instance) = document.dom.get_by_ref(referent) else { return };
	let mut children: Vec<_> = instance.children().iter().filter_map(|&child| document.dom.get_by_ref(child)).collect();
	if !global {
		children.sort_by_key(|child| props::i32(child, "ZIndex", 1));
	}
	// a grid or table layout sizes its siblings, whatever their own Size
	let laid_out = children.iter().any(|child| matches!(child.class.as_str(), "UIGridLayout" | "UITableLayout"));
	let objects: Vec<_> = children.iter().copied().filter(|child| props::class_is_a(child.class.as_str(), "GuiObject")).collect();
	let mut places = area.place(document, &children, &objects).into_iter();
	for object in children {
		let class = object.class.as_str();
		if !props::class_is_a(class, "GuiObject") {
			gui_quads(document, object.referent(), global, screen, turned, area, quads);
			continue;
		}
		let place = places.next().unwrap_or(*area);
		if !props::bool(object, "Visible", true) {
			continue;
		}
		let z = props::i32(object, "ZIndex", 1);
		let turned = turned + props::f32(object, "Rotation", 0.0);
		let within = place.within(document, object, turned != 0.0);
		if class == "CanvasGroup" {
			if props::f32(object, "GroupTransparency", 0.0) < 1.0 && place.drawn() {
				let content = texture_runs(ordered_quads(document, object.referent(), screen, turned, &within).into_iter().map(|quad| (0, quad)));
				for (_, quad_count) in content {
					quads.push((z, GuiTexture::Own(quads.len()), quad_count));
				}
				quads.push((z, GuiTexture::Own(quads.len()), if corner(document, object).is_none() && softened(turned) { 5 } else { 1 }));
				gui_strokes(document, object, false, 0, screen, z, quads);
			}
			continue;
		}
		if !place.drawn() {
			gui_quads(document, object.referent(), global, screen, turned, &within, quads);
			continue;
		}
		let shaded = object.children().iter().filter_map(|&child| document.dom.get_by_ref(child)).any(|child| child.class == "UIGradient" && props::bool(child, "Enabled", true));
		let corner = corner(document, object);
		let edges = if shaded || corner.is_some() || !softened(turned) { 1 } else { 5 };
		let drawn = |texture: GuiTexture| match &corner {
			Some(corner) => GuiTexture::Rounded(format!("{texture:?} {corner}")),
			None => texture,
		};
		let gradient = screen && shaded;
		if gradient {
			quads.push((z, GuiTexture::Break, 0));
		}
		let roomless = !laid_out && takes_no_room(document, object);
		if props::f32(object, "BackgroundTransparency", 0.0) < 1.0 && !roomless {
			let border = if props::i32(object, "BorderSizePixel", 1) > 0 { 4 } else { 0 };
			quads.push((z, drawn(GuiTexture::Plain), (1 + border) * edges));
		}
		if matches!(class, "ImageLabel" | "ImageButton")
			&& !roomless
			&& props::f32(object, "ImageTransparency", 0.0) < 1.0
			&& let Some(image) = props::content(object, &["ImageContent", "Image"])
		{
			quads.push((z, drawn(GuiTexture::Image(image)), edges));
		}
		let mut glyphs = 0;
		if matches!(class, "TextLabel" | "TextButton" | "TextBox") && props::f32(object, "TextTransparency", 0.0) < 1.0 {
			glyphs = visible_glyphs(object);
			if glyphs > 0 {
				let mut copies = if props::f32(object, "TextStrokeTransparency", 1.0) < 1.0 { 5 } else { 1 };
				// a RichText <stroke> draws its glyphs once more
				if screen && props::bool(object, "RichText", false) && props::string(object, "Text").is_some_and(|text| text.contains("<stroke")) {
					copies += 1;
				}
				quads.push((z, GuiTexture::Glyphs, glyphs * copies));
			}
		}
		let text_object = matches!(class, "TextLabel" | "TextButton" | "TextBox");
		gui_strokes(document, object, text_object, glyphs, screen, z, quads);
		if gradient {
			quads.push((z, GuiTexture::Break, 0));
		}
		let clips = screen && props::bool(object, "ClipsDescendants", class == "ScrollingFrame");
		if clips {
			quads.push((z, GuiTexture::Break, 0));
		}
		gui_quads(document, object.referent(), global, screen, turned, &within, quads);
		let bars = if roomless { 0 } else { scroll_bars(object) };
		for piece in (0..bars).flat_map(|_| ["top", "middle", "bottom"]) {
			quads.push((z, GuiTexture::Image(format!("scroll bar {piece}")), 1));
		}
		if clips {
			quads.push((z, GuiTexture::Break, 0));
		}
	}
}

/// The scroll bars a ScrollingFrame shows, an image each for the top, middle and bottom of one (client 0.751: three draws of a quad a
/// bar): one for each way it scrolls in which its canvas outgrows its window. A canvas its content sizes, and one that outgrows the
/// window only at some size of the window's parent, are taken to fit: no layout is worked out here.
fn scroll_bars(object: &rbx_dom_weak::Instance) -> u32 {
	if object.class != "ScrollingFrame" || !props::bool(object, "ScrollingEnabled", true) || props::i32(object, "ScrollBarThickness", 12) <= 0 || props::f32(object, "ScrollBarImageTransparency", 0.0) >= 1.0 {
		return 0;
	}
	// Enum.ScrollingDirection: X 1, Y 2, XY 4; Enum.AutomaticSize: X 1, Y 2, XY 3
	let (direction, automatic) = (props::enum_value(object, "ScrollingDirection", 4), props::enum_value(object, "AutomaticCanvasSize", 0));
	let canvas = props::udim2(object, "CanvasSize").unwrap_or([0.0, 0.0, 2.0, 0.0]);
	let window = props::udim2(object, "Size").unwrap_or_default();
	let outgrows = |axis: usize| {
		let (scale, offset) = (canvas[axis * 2], canvas[axis * 2 + 1]);
		let length = (window[axis * 2] == 0.0).then_some(window[axis * 2 + 1]);
		automatic & (1 << axis) == 0 && (scale > 1.0 || (scale == 1.0 && offset > 0.0) || length.is_some_and(|length| scale * length + offset > length))
	};
	(0..2).filter(|&axis| (direction == 4 || direction == 1 << axis) && outgrows(axis)).count() as u32
}

/// Whether a GUI object takes no room, so its background, border and image draw nothing (an image label parked at size 0 to
/// preload its image): its Size is 0 across or down, with no AutomaticSize and no UIFlexItem or UISizeConstraint to give it room.
fn takes_no_room(document: &Document, object: &rbx_dom_weak::Instance) -> bool {
	let Some([x_scale, x_offset, y_scale, y_offset]) = props::udim2(object, "Size") else { return false };
	((x_scale == 0.0 && x_offset == 0.0) || (y_scale == 0.0 && y_offset == 0.0))
		&& props::enum_value(object, "AutomaticSize", 0) == 0
		&& !object.children().iter().filter_map(|&child| document.dom.get_by_ref(child)).any(|child| matches!(child.class.as_str(), "UIFlexItem" | "UISizeConstraint"))
}

/// Whether Roblox softens the edges of what is turned so far, in degrees, with four quads more round each of its own (client
/// 0.751: an image turned 0.1 degrees draws one quad, one turned 0.12, 5, 45, 89.8 or 90.2 five, one at a right angle one).
fn softened(turned: f32) -> bool {
	let past = turned.rem_euclid(90.0);
	past.min(90.0 - past) > 0.11
}

/// What tells a GUI object with rounded corners from others drawn alike, none for square ones: its Size and its UICorner's
/// radius (client 0.751: two of one size and radius share a draw, of two sizes or radii not). A shader rounds them, so no
/// quads soften their edges.
fn corner(document: &Document, object: &rbx_dom_weak::Instance) -> Option<String> {
	let corner = object.children().iter().filter_map(|&child| document.dom.get_by_ref(child)).find(|child| child.class == "UICorner")?;
	let radius = match props::get(corner, "CornerRadius") {
		Some(rbx_dom_weak::types::Variant::UDim(radius)) => [radius.scale, radius.offset as f32],
		_ => [0.0, 8.0],
	};
	(radius != [0.0, 0.0]).then(|| format!("{radius:?} {:?}", props::udim2(object, "Size")))
}

/// The Thickness past which a UIStroke with round joins draws a square frame's corners apart from its sides (client 0.751:
/// 1.7 four quads, 1.72 eight).
const ROUND_JOINS: f32 = 1.71;

/// The quads of each UIStroke of a GUI object: on a text object with ApplyStrokeMode Contextual its glyphs again, which a
/// screen GUI draws once, with the text; else round its frame, a draw of its own of eight quads, or of four round square
/// corners while it is thin, and four plain ones round square corners it joins by Bevel or Miter (client 0.751).
fn gui_strokes(document: &Document, object: &rbx_dom_weak::Instance, text_object: bool, glyphs: u32, screen: bool, z: i32, quads: &mut Vec<(i32, GuiTexture, u32)>) {
	let mut stroked = false;
	for stroke in object.children().iter().filter_map(|&child| document.dom.get_by_ref(child)).filter(|child| child.class == "UIStroke") {
		if !props::bool(stroke, "Enabled", true) || props::f32(stroke, "Transparency", 0.0) >= 1.0 || props::f32(stroke, "Thickness", 1.0) <= 0.0 {
			continue;
		}
		let contextual = text_object && props::enum_value(stroke, "ApplyStrokeMode", 0) == 0;
		if !contextual {
			let square = corner(document, object).is_none();
			let (texture, count) = match props::enum_value(stroke, "LineJoinMode", 0) {
				0 if square && props::f32(stroke, "Thickness", 1.0) < ROUND_JOINS => (GuiTexture::Own(quads.len()), 4),
				1 | 2 if square => (GuiTexture::Plain, 4),
				_ => (GuiTexture::Own(quads.len()), 8),
			};
			quads.push((z, texture, count));
		} else if glyphs > 0 && !screen {
			quads.push((z, GuiTexture::Own(quads.len()), glyphs));
		} else if glyphs > 0 && !stroked {
			stroked = true;
			quads.push((z, GuiTexture::Glyphs, glyphs));
		}
	}
}

/// The glyphs a TextLabel draws quads for: its text's characters but spaces, RichText's tags left out.
fn visible_glyphs(object: &rbx_dom_weak::Instance) -> u32 {
	let Some(mut text) = props::string(object, "Text") else { return 0 };
	if props::bool(object, "RichText", false) {
		let mut plain = String::with_capacity(text.len());
		let mut rest = text.as_str();
		while let Some(open) = rest.find('<') {
			let Some(close) = rest[open..].find('>') else { break };
			plain.push_str(&rest[..open]);
			rest = &rest[open + close + 1..];
		}
		plain.push_str(rest);
		for (entity, character) in [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&apos;", "'"), ("&amp;", "&")] {
			plain = plain.replace(entity, character);
		}
		text = plain;
	}
	text.chars().filter(|c| !c.is_whitespace() && !c.is_control()).count() as u32
}

/// The parts of an item not decided by the rule that made it.
impl Item {
	/// The corners of the box that occlusion tests it by: a FastCluster's in the world, for the cluster hides whole (client 0.751: a
	/// character of blocks behind a wall came back with all its triangles as its box passed the wall's edge), a part's own,
	/// or what is around anything else in the world.
	fn tested(&self) -> [Vec3; 8] {
		match (self.cluster_bounds, self.corners) {
			(Some(bounds), _) => cull::corners(bounds),
			(None, Some(corners)) => corners,
			(None, None) => cull::corners(self.bounds),
		}
	}
}

struct ItemBase {
	bounds: (Vec3, Vec3),
	center: Vec3,
	path: String,
}

fn effect(kind: Kind, pass: Pass, draws: u32, triangles: u32, base: ItemBase, invisible: bool, max_distance: f32, always: bool) -> Item {
	Item {
		kind,
		pass,
		label: None,
		sorted: pass == Pass::Transparent,
		draws,
		triangles: vec![triangles],
		lod: None,
		cull: None,
		bounds: base.bounds,
		corners: None,
		center: base.center,
		part: None,
		path: base.path,
		geometry: None,
		appearance: None,
		transparent: pass == Pass::Transparent,
		cluster: Cluster::Static,
		max_distance,
		always,
		invisible,
		cluster_bounds: None,
		level_bounds: None,
		queued: u8::from(pass == Pass::Transparent || (matches!(kind, Kind::Billboard | Kind::Surface | Kind::Adornment) && !always)),
		glass: false,
		cell: None,
	}
}

impl Analysis {
	/// Everything that draws in `scene` (read from `document`), by the measured rules.
	pub fn new(scene: &Scene, document: &Document, assets: &r_object_assets::Assets, options: &CostOptions) -> Self {
		Self::new_with(scene, document, assets, options, &HashMap::new())
	}

	/// [`Analysis::new`], the parts in `merges` (scene index: merge name) counted as one mesh per merge:
	/// copies of one appearance among them one batch (cost::edits' merge).
	pub fn new_with(scene: &Scene, document: &Document, assets: &r_object_assets::Assets, options: &CostOptions, merges: &HashMap<usize, String>) -> Self {
		let undrawn = undrawn(scene, document);
		let meshes = Meshes::load(&meshed_parts(scene, &undrawn), assets);
		Self::new_with_meshes(scene, document, undrawn, meshes, options, merges)
	}

	/// [`Analysis::new_with`] taking what is [`undrawn`] and already-loaded [`Meshes`] of the [`meshed_parts`] (reused across
	/// timeline frames).
	pub(crate) fn new_with_meshes(scene: &Scene, document: &Document, undrawn: Undrawn, meshes: Meshes, options: &CostOptions, merges: &HashMap<usize, String>) -> Self {
		let technology = options.technology.unwrap_or(scene.environment.technology);
		let quality = options.quality();
		let meshes = match &options.mesh_levels {
			Some(levels) => meshes.with_levels(levels),
			None => meshes,
		};
		let mut labels = Labels::default();
		let mut items = Vec::new();
		let mut occluders = Vec::new();
		let mut not_occluders = Vec::new();
		let mut warnings: Vec<String> = meshes.missing.iter().map(|missing| format!("mesh not loaded (its triangles count 0): {missing}")).collect();
		let mut characters: Vec<String> = Vec::new();
		let mut humanoid_models = HumanoidModels::default();
		let mut character_index: HashMap<rbx_dom_weak::types::Ref, u32> = HashMap::new();
		let mut cells = Cells::default();
		// each model or cell's clusters so far: (number of the last, bones in it)
		let mut cluster_fill: HashMap<Cluster, (u16, u32)> = HashMap::new();
		// each part's batch label, the cell of the world it stands in and its cluster, for its Highlight
		let mut part_labels: Vec<(Option<u32>, Option<u32>, Cluster)> = vec![(None, None, Cluster::Static); scene.parts.len()];
		let mut geometry_meshes = HashMap::new();

		// (and what the scene leaves out, where a Highlight covers it)
		let highlighted = undrawn.parts.iter().filter(|part| part.highlighted).filter_map(|part| part.part.as_ref());
		for (index, part) in scene.parts.iter().enumerate().map(|(index, part)| (Some(index), part)).chain(highlighted.map(|part| (None, part))) {
			// (an adornment's pieces are counted from its instance below, as a client's draws of it)
			if crate::scene::adornments::is_piece(part) {
				continue;
			}
			let (drawn_at, drawn_size) = drawn_block(part, &meshes);
			let bounds = world_box(&drawn_at, drawn_size);
			let center = Vec3::from(part.cframe.translation);
			let cluster = match part.referent.and_then(|referent| humanoid_models.of(document, referent)) {
				Some(model) => {
					let next = characters.len() as u32;
					let id = *character_index.entry(model).or_insert_with(|| {
						characters.push(document.path_of(model));
						next
					});
					Cluster::Character(id, 0)
				}
				None if part.skeleton.is_some() => Cluster::Skinned((center / SKINNED_CELL).floor().as_ivec3().to_array(), 0),
				None => Cluster::Static,
			};
			let cell = if cluster == Cluster::Static { cells.add(center, bounds) } else { None };
			let triangles = part_triangles(part, &meshes);
			let geometry = labels.of(index.and_then(|index| merges.get(&index)).map(|name| format!("merged mesh {name}")).unwrap_or_else(|| geometry_label(part)));
			if let Some(key) = meshes::mesh_key(&part.geometry) {
				geometry_meshes.entry(geometry).or_insert((key, matches!(part.geometry, Geometry::Union { .. })));
			}
			let mut look = appearance_label(part, scene);
			// (a character's or a skinned cluster's: not measured)
			if cluster == Cluster::Static {
				look.push_str(&surface_types(part, scene));
			}
			let appearance = labels.of(look);
			// characters and skinned meshes keep full detail and cull with their clusters (not measured)
			let lod = match &part.geometry {
				Geometry::MeshPart { fidelity, .. } if !options.full_detail && part.class == "MeshPart" && part.skeleton.is_none() && part.body_part.is_none() => {
					let high_quality = meshes.of(&part.geometry).map_or(0, |stats| stats.high_quality);
					let steps = *fidelity == crate::lod::PERFORMANCE || (*fidelity == crate::lod::AUTOMATIC && high_quality > 1 && triangles.len() > 1);
					steps.then_some(ItemLod { fidelity: *fidelity, high_quality })
				}
				_ => None,
			};
			let cull = (cluster == Cluster::Static).then(|| drawn_size.length());
			let transparent = part.transparency > 0.0;
			let seen = part.transparency < 1.0;
			// a part under a Highlight, whatever the Highlight shows and even with Enabled off, is never hidden by what stands
			// before it, nor its decals, and draws as the see-through ones do when it is invisible; but not in a Humanoid's model
			// (client 0.751)
			let covered = cluster == Cluster::Static && part.referent.is_some_and(|referent| undrawn.highlighted.contains(&referent));
			let drawn = seen || covered;
			let forcefield = part.material == FORCEFIELD;
			// a FastCluster holds 72 bones, a part one and each Bone under it one more; the next part
			// that overflows it starts another, drawn apart (m11: skinned meshes of 17 Bones four to a
			// draw, of 8 eight; m12: a Humanoid of 72 blocks one draw, 73 two, 145 three)
			let cluster = match cluster {
				Cluster::Character(..) | Cluster::Skinned(..) if drawn && !transparent => {
					let cost = 1 + part.referent.map_or(0, |referent| bones_under(document, referent));
					let fill = cluster_fill.entry(cluster).or_insert((0, 0));
					if fill.1 > 0 && fill.1 + cost > CLUSTER_BONES {
						*fill = (fill.0 + 1, 0);
					}
					fill.1 += cost;
					cluster.numbered(fill.0)
				}
				_ => cluster,
			};
			if drawn {
				let twice = forcefield || (part.material == GLASS && part.surface_appearance.is_none() && transparent && glass_draws_twice(technology, quality));
				let suffix = if transparent { " · transparent" } else { "" };
				let (pass, label, sorted) = match cluster {
					// a character's transparent parts draw one by one with the transparent geometry
					// (h1: 10 meshes at 0.5, Transparent +10)
					Cluster::Character(..) | Cluster::Skinned(..) if transparent => (Pass::Transparent, None, false),
					Cluster::Character(id, chunk) => (Pass::Opaque, Some(labels.of(format!("character {}{} · {}", characters[id as usize], cluster_number(chunk), labels.names[appearance as usize]))), false),
					Cluster::Skinned(cell, chunk) => (Pass::Opaque, Some(labels.of(format!("skinned meshes in cell {cell:?}{} · {}{suffix}", cluster_number(chunk), labels.names[appearance as usize]))), false),
					Cluster::Static => (Pass::Opaque, Some(labels.of(format!("{} · {}{suffix}", labels.names[geometry as usize], labels.names[appearance as usize]))), false),
				};
				if let Some(index) = index {
					part_labels[index] = (label, cell, cluster);
				}
				// ForceField's two passes are two queue entries of one draw each (a1, t1: a row across the
				// view two draws, along it two a part); a character's see-through parts are in no queue (client
				// 0.751: one between others of a run left them one draw)
				let queued = if forcefield { 2 } else if transparent && cluster == Cluster::Static { 1 } else { 0 };
				items.push(Item {
					kind: Kind::Part,
					pass,
					label,
					sorted,
					draws: if twice && !forcefield { 2 } else { 1 },
					triangles: triangles.clone(),
					lod,
					cull,
					bounds,
					corners: Some(cull::box_corners(&drawn_at, drawn_size)),
					center,
					part: index,
					path: part.path.clone(),
					geometry: Some(geometry),
					appearance: Some(appearance),
					transparent,
					cluster,
					max_distance: f32::INFINITY,
					always: covered,
					invisible: false,
					cluster_bounds: None,
					level_bounds: None,
					queued,
					glass: twice && !forcefield,
					cell,
				});
				// a Hinge, Motor or SteppingMotor surface has cylinders that no batch takes (client 0.751: one, two and three
				// blocks with one on top, in every material)
				if !transparent && cluster == Cluster::Static && matches!(part.geometry, Geometry::Block) {
					for cylinders in part.surfaces.iter().filter_map(|&kind| match kind { HINGE => Some(1), MOTOR | STEPPING_MOTOR => Some(2), _ => None }) {
						let base = ItemBase { bounds, center, path: part.path.clone() };
						items.push(Item { queued: 0, ..effect(Kind::Adornment, Pass::Opaque, cylinders, CYLINDER_TRIANGLES, base, false, f32::INFINITY, covered) });
					}
				}
				// occluders: opaque static parts of any material and thickness (a5: Neon and Glass walls and
				// walls of 0.01 studs hid like any), not a SurfaceAppearance whose alpha cuts holes (m17: an
				// AlphaMode Transparency one hid nothing, even without a map), nor unions or trusses (staff:
				// unions "can be occluded but are not used to occlude"); notes/occlusion.md "Occluders"
				let cutout = part.surface_appearance.as_ref().is_some_and(|appearance| appearance.alpha_mode == ALPHA_TRANSPARENCY);
				if !transparent && !cutout && cluster == Cluster::Static && !forcefield {
					match occluder_shape(part, &meshes) {
						Ok((triangles, detail)) => {
							let mesh = match &part.geometry {
								Geometry::MeshPart { mesh, .. } => Some(short(mesh)),
								_ => None,
							};
							let (positions, detail) = detail.unzip();
							occluders.push(Occluder { bounds, cframe: drawn_at, inv_cframe: drawn_at.inverse(), size: drawn_size, triangles, positions, detail, path: part.path.clone(), mesh });
						}
						Err(Some(reason)) => not_occluders.push(NotOccluder { bounds, cframe: drawn_at, size: drawn_size, reason, path: part.path.clone() }),
						Err(None) => {}
					}
				}
			}
			// decals: one batch per class, texture and face, across every part (d2: 1000 on top
			// faces one draw, six faces six); a character's fold into its cluster (R6: none of their own)
			if matches!(cluster, Cluster::Character(..)) {
				continue;
			}
			let shown = part.decals.iter().filter(|decal| decal.transparency < 1.0).map(|decal| (decal.face, decal.tiling.is_some(), short(&decal.texture)));
			// (and those without an image, which the scene leaves out and Roblox draws)
			let blank = part.referent.and_then(|referent| document.dom.get_by_ref(referent)).map_or_else(Vec::new, |part| blank_decals(document, part));
			for (face, tiled, image) in shown.chain(blank.into_iter().map(|(face, tiled)| (face, tiled, NO_IMAGE.to_string()))) {
				let triangles = decal_triangles(part, face, &meshes);
				if triangles == 0 && matches!(part.geometry, Geometry::MeshPart { .. }) {
					continue;
				}
				let (kind, class) = if tiled { (Kind::Texture, "Texture") } else { (Kind::Decal, "Decal") };
				// and per what they lie on: its geometry, material and whether it draws opaque, transparent
				// or not at all (m1, m2: one image on blocks and two meshes three draws, on blocks of two
				// materials two; the part's TextureID splits nothing; m16: on invisible blocks of twenty
				// materials one)
				let mut material = if seen { format!(" {}", material_name(part.material)) } else { String::new() };
				if let Some(variant) = scene.materials.variant(part.material, &part.material_variant).filter(|_| seen) {
					material.push_str(&format!(" ({})", variant.name));
				}
				if seen && cluster == Cluster::Static {
					material.push_str(&surface_types(part, scene));
				}
				let state = if !seen { " invisible" } else if transparent { " transparent" } else { "" };
				let label = labels.of(format!("{class} {image} · {} face · on {}{material}{state}", face_name(face), labels.names[geometry as usize]));
				items.push(Item {
					kind,
					pass: Pass::Opaque,
					label: Some(label),
					// on a transparent or invisible part they join the transparent queue (t1, m10)
					sorted: false,
					draws: 1,
					triangles: vec![triangles],
					lod: None,
					cull,
					bounds,
					corners: Some(cull::box_corners(&drawn_at, drawn_size)),
					center,
					part: index,
					path: part.path.clone(),
					geometry: None,
					appearance: None,
					transparent: transparent && seen,
					cluster,
					max_distance: f32::INFINITY,
					always: covered,
					invisible: false,
					cluster_bounds: None,
					level_bounds: None,
					queued: if transparent { 1 } else { 0 },
					glass: false,
					cell,
				});
			}
		}

		// what the scene leaves out still stands in its cell, and its Decals without an image draw
		for left_out in undrawn.parts.iter().filter(|part| !part.highlighted || part.part.is_none()) {
			let (drawn_at, drawn_size) = left_out.part.as_ref().map_or((left_out.cframe, left_out.size), |part| drawn_block(part, &meshes));
			let (center, bounds) = (Vec3::from(left_out.cframe.translation), world_box(&drawn_at, drawn_size));
			let cell = cells.add(center, bounds);
			let Some((part, instance)) = left_out.part.as_ref().and_then(|part| Some((part, document.dom.get_by_ref(part.referent?)?))) else { continue };
			for (face, tiled) in blank_decals(document, instance) {
				let triangles = decal_triangles(part, face, &meshes);
				if triangles == 0 {
					continue;
				}
				let (kind, class) = if tiled { (Kind::Texture, "Texture") } else { (Kind::Decal, "Decal") };
				let label = labels.of(format!("{class} {NO_IMAGE} · {} face · on {} invisible", face_name(face), geometry_label(part)));
				let base = ItemBase { bounds, center, path: part.path.clone() };
				items.push(Item { label: Some(label), cull: Some(drawn_size.length()), corners: Some(cull::box_corners(&drawn_at, drawn_size)), queued: 1, cell, ..effect(kind, Pass::Opaque, 1, triangles, base, false, f32::INFINITY, false) });
			}
		}

		// Highlights: each draws again the opaque parts that it is the one to show on, in the batches those make in each cell of
		// the world and each character (client 0.751), one with neither a fill nor an outline nothing (Studio 0.751)
		let mut shown_on: HashMap<rbx_dom_weak::types::Ref, Vec<usize>> = HashMap::new();
		for (index, part) in scene.parts.iter().enumerate() {
			if let Some(highlight) = part.referent.and_then(|referent| undrawn.highlight_on(document, referent)).filter(|_| crate::scene::extract::takes_highlight(part)) {
				shown_on.entry(highlight).or_default().push(index);
			}
		}
		let highlights = undrawn.highlights.iter().filter_map(|&referent| Some((document.dom.get_by_ref(referent)?, shown_on.get(&referent)?)));
		let highlights = highlights.filter(|(highlight, _)| props::bool(highlight, "Enabled", true) && (props::f32(highlight, "FillTransparency", 0.5) < 1.0 || props::f32(highlight, "OutlineTransparency", 0.0) < 1.0));
		for (number, (highlight, parts)) in highlights.enumerate() {
			for &index in parts {
				let part = &scene.parts[index];
				let (label, cell, cluster) = part_labels[index];
				let base = label.map(|label| labels.names[label as usize].clone()).unwrap_or_else(|| geometry_label(part));
				let label = labels.of(format!("Highlight {} · {base}{}", number + 1, cell.map_or(String::new(), |cell| format!(" · cell {cell}"))));
				let (drawn_at, drawn_size) = drawn_block(part, &meshes);
				let covered = part.skeleton.is_none() && part.referent.is_some_and(|referent| humanoid_models.of(document, referent).is_none());
				items.push(Item {
					kind: Kind::Highlight,
					pass: Pass::Opaque,
					label: Some(label),
					sorted: false,
					draws: 1,
					triangles: part_triangles(part, &meshes),
					lod: None,
					cull: None,
					bounds: world_box(&drawn_at, drawn_size),
					corners: Some(cull::box_corners(&drawn_at, drawn_size)),
					center: Vec3::from(part.cframe.translation),
					part: Some(index),
					path: part.path.clone(),
					geometry: None,
					appearance: None,
					transparent: false,
					cluster,
					max_distance: f32::INFINITY,
					always: props::enum_value(highlight, "DepthMode", 0) == 0 || covered,
					invisible: false,
					cluster_bounds: None,
					level_bounds: None,
					queued: 0,
					glass: false,
					cell: None,
				});
			}
		}

		// effects: each ParticleEmitter with live particles, each Beam and each Trail draws alone
		// (p1, tr1); a Beam at Transparency 1 or width 0 still does
		let mut emitter_items = HashMap::new();
		let (mut beam_items, mut trail_items) = (HashMap::new(), HashMap::new());
		for emitter in &scene.particles {
			let particles = crate::render::particles::simulate(emitter);
			if particles.is_empty() {
				continue;
			}
			// (and where its particles are, which may fly out of that box; a legacy effect's alone, whose box is not known)
			let legacy = emitter.mount.is_some();
			let (mut low, mut high) = Some(emitter.way().bounds(&emitter.cframe, emitter.size)).filter(|(low, high)| !legacy && low.is_finite() && high.is_finite()).unwrap_or((Vec3::INFINITY, Vec3::NEG_INFINITY));
			for particle in &particles {
				let around = Vec3::splat(if legacy { particle.size } else { 0.0 });
				low = low.min(particle.position - around);
				high = high.max(particle.position + around);
			}
			let invisible = emitter.transparency.iter().all(|key| key.1 - key.2.abs() >= 1.0);
			// sorted among the see-through things by where its parent (part or attachment) stands, not by its
			// cloud (Studio 0.751: an emitter whose cloud drifted between two see-through sheets while its part
			// stood behind them left them one draw, and one under an Attachment between them split them)
			let center = Vec3::from(emitter.cframe.translation);
			items.push(effect(Kind::Emitter, Pass::Transparent, 1, particles.len() as u32 * 2, ItemBase { bounds: (low, high), center, path: emitter.path.clone() }, invisible, f32::INFINITY, false));
			emitter_items.insert(items.len() - 1, EmitterItem { emitter: emitter.clone(), particles, follow: emitter.follow.filter(|_| emitter.births.is_none()) });
		}
		// (one of no length at all draws nothing, one of 0.001 studs does: client 0.751)
		for beam in scene.beams.iter().filter(|beam| beam_length(beam) > 0.0) {
			let (a, b) = (Vec3::from(beam.attachment0.translation), Vec3::from(beam.attachment1.translation));
			let bounds = beam_box(beam);
			let invisible = beam.transparency.iter().all(|(_, value, envelope)| value - envelope.abs() >= 1.0) || (beam.width0 == 0.0 && beam.width1 == 0.0);
			items.push(effect(Kind::Beam, Pass::Transparent, 1, beam.segments.max(1) * 2, ItemBase { bounds, center: (a + b) * 0.5, path: beam.path.clone() }, invisible, f32::INFINITY, false));
			beam_items.insert(items.len() - 1, beam.clone());
		}
		for trail in scene.trails.iter().filter(|trail| trail.points.len() >= 2) {
			let (mut low, mut high) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
			for point in &trail.points {
				low = low.min(point.position0.min(point.position1));
				high = high.max(point.position0.max(point.position1));
			}
			// sorted by its newest point (client 0.751: one that ended among see-through sheets split them, one that only ran
			// through them and ended beyond did not)
			let newest = &trail.points[trail.points.len() - 1];
			let center = (newest.position0 + newest.position1) * 0.5;
			items.push(effect(Kind::Trail, Pass::Transparent, 1, (trail.points.len() as u32 - 1) * 2, ItemBase { bounds: (low, high), center, path: trail.path.clone() }, false, f32::INFINITY, false));
			trail_items.insert(items.len() - 1, trail.clone());
		}

		// GUIs and adornments: a BillboardGui or SurfaceGui draws its content's texture runs in the UI pass (a
		// SurfaceGui from its face's side only); a SelectionBox is twelve draws (an edge each), a handle adornment one,
		// of its shape's triangles (v1)
		let mut billboards: HashMap<rbx_dom_weak::types::Ref, (Vec3, [f32; 4])> = HashMap::new();
		let mut surfaces: HashMap<rbx_dom_weak::types::Ref, (&crate::scene::guis::SurfaceGui, f32, bool)> = HashMap::new();
		let mut name_tags = HashMap::new();
		let mut screens = Vec::new();
		for gui in &scene.guis {
			match &gui.kind {
				crate::scene::guis::GuiKind::Billboard(billboard) => {
					billboards.insert(gui.referent, (billboard.anchor + billboard.world_offset, billboard.size));
				}
				crate::scene::guis::GuiKind::Surface(surface) => {
					surfaces.insert(gui.referent, (surface, gui.max_distance, gui.always_on_top));
				}
				// a ScreenGui of the player's PlayerGui: drawn whatever the camera sees (below)
				crate::scene::guis::GuiKind::Screen(screen) => screens.push((screen.display_order, gui.referent, gui.path.clone())),
				// the name (ten triangles a glyph: its stroked text) and, shown, the health bar (h1: one draw of 16)
				crate::scene::guis::GuiKind::NameTag(tag) => {
					let glyphs = tag.text.chars().filter(|c| !c.is_whitespace()).count() as u32;
					let bounds = (tag.head - Vec3::ONE, tag.head + Vec3::ONE);
					let base = ItemBase { bounds, center: tag.head, path: gui.path.clone() };
					name_tags.insert(items.len(), (tag.clone(), false));
					items.push(effect(Kind::NameTag, Pass::Ui, 1, glyphs * 10, base, false, f32::INFINITY, false));
					if tag.health.is_some() {
						let base = ItemBase { bounds, center: tag.head, path: gui.path.clone() };
						name_tags.insert(items.len(), (tag.clone(), true));
						items.push(effect(Kind::NameTag, Pass::Ui, 1, 16, base, false, f32::INFINITY, false));
					}
				}
				_ => {}
			}
		}
		// the ScreenGuis draw in DisplayOrder as one list: a run of one texture goes on from one into the next
		screens.sort_by_key(|&(order, ..)| order);
		let quads = screens.iter().enumerate().flat_map(|(screen, &(_, referent, _))| ordered_quads(document, referent, true, 0.0, &Area::unknown()).into_iter().map(move |quad| (screen, quad)));
		for (screen, quads) in texture_runs(quads) {
			let base = ItemBase { bounds: (Vec3::ZERO, Vec3::ZERO), center: Vec3::ZERO, path: screens[screen].2.clone() };
			items.push(effect(Kind::ScreenGui, Pass::Ui2d, 1, quads * 2, base, false, f32::INFINITY, true));
		}
		let mut surface_faces = HashMap::new();
		let mut billboard_guis = HashMap::new();
		let mut stack: Vec<rbx_dom_weak::types::Ref> = document.held_roots();
		while let Some(referent) = stack.pop() {
			let Some(instance) = document.dom.get_by_ref(referent) else { continue };
			stack.extend(instance.children().iter().copied());
			let class = instance.class.as_str();
			if matches!(class, "BillboardGui" | "SurfaceGui") && props::bool(instance, "Enabled", true) {
				let path = document.path_of(referent);
				if let Some(&(anchor, size)) = billboards.get(&referent) {
					let max_distance = props::f32(instance, "MaxDistance", f32::INFINITY);
					let max_distance = if max_distance > 0.0 { max_distance } else { f32::INFINITY };
					// culled by a world box around it (bb2: drawn 2-4 studs past the view's
					// edge at 25 studs, more as the camera tilts): its studs, its pixels at 30 studs
					let radius = (glam::Vec2::new(size[0] + size[1] * 0.04, size[2] + size[3] * 0.04).length() * 0.5).max(1.0);
					for quads in gui_runs(document, referent, [size[0] / 0.04 + size[1], size[2] / 0.04 + size[3]]) {
						let base = ItemBase { bounds: (anchor - Vec3::splat(radius), anchor + Vec3::splat(radius)), center: anchor, path: path.clone() };
						billboard_guis.insert(items.len(), referent);
						items.push(effect(Kind::Billboard, Pass::Ui, 1, quads * 2, base, false, max_distance, props::bool(instance, "AlwaysOnTop", false)));
					}
				} else if let Some(&(surface, max_distance, always)) = surfaces.get(&referent) {
					let corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(u, v)| surface.point(u, v));
					let bounds = corners.iter().fold((corners[0], corners[0]), |(low, high), &corner| (low.min(corner), high.max(corner)));
					let max_distance = if max_distance > 0.0 { max_distance } else { f32::INFINITY };
					for quads in gui_runs(document, referent, surface.canvas) {
						let base = ItemBase { bounds, center: surface.point(0.5, 0.5), path: path.clone() };
						surface_faces.insert(items.len(), (surface.point(0.5, 0.5), surface.normal()));
						items.push(effect(Kind::Surface, Pass::Ui, 1, quads * 2, base, false, max_distance, always));
					}
				}
			}
			let (draws, triangles) = match class {
				"SelectionBox" => (12, 12),
				"BoxHandleAdornment" => (1, 12),
				"SphereHandleAdornment" | "SelectionSphere" => (1, 324),
				// a cylinder with an InnerRadius draws nothing Scene Analysis counts
				"CylinderHandleAdornment" if props::f32(instance, "InnerRadius", 0.0) > 0.0 => (0, 0),
				"CylinderHandleAdornment" | "LineHandleAdornment" => (1, 96),
				"ConeHandleAdornment" => (1, 48),
				"ImageHandleAdornment" => (1, 2),
				_ => (0, 0),
			};
			if draws > 0 && props::bool(instance, "Visible", true) {
				let target = props::reference(instance, "Adornee").filter(|target| target.is_some()).unwrap_or_else(|| instance.parent());
				let part = document.dom.get_by_ref(target).filter(|part| props::is_a(part, "BasePart"));
				if let Some(part) = part
					&& let Some(cframe) = props::cframe(part, "CFrame")
				{
					let bounds = world_box(&cframe, props::vec3(part, "Size", Vec3::new(4.0, 1.0, 2.0)));
					let base = ItemBase { bounds, center: (bounds.0 + bounds.1) * 0.5, path: document.path_of(referent) };
					items.push(effect(Kind::Adornment, Pass::Ui, draws, triangles, base, false, f32::INFINITY, props::bool(instance, "AlwaysOnTop", false)));
				}
			}
		}

		// FastClusters are drawn whole: each part's box becomes its cluster's
		let mut boxes: HashMap<Cluster, (Vec3, Vec3)> = HashMap::new();
		for item in items.iter().filter(|item| matches!(item.cluster, Cluster::Character(..) | Cluster::Skinned(..))) {
			let entry = boxes.entry(item.cluster).or_insert(item.bounds);
			*entry = (entry.0.min(item.bounds.0), entry.1.max(item.bounds.1));
		}
		for item in &mut items {
			item.cluster_bounds = boxes.get(&item.cluster).copied();
		}
		// a mesh's copies in one cell of the world take one level of detail
		let stepping: Vec<usize> = (0..items.len()).filter(|&index| items[index].lod.is_some() && items[index].label.is_some()).collect();
		let copies: Vec<_> = stepping.iter().map(|&index| (items[index].label.unwrap_or_default(), items[index].center, items[index].bounds)).collect();
		for (index, bounds) in stepping.into_iter().zip(crate::lod::group_boxes(&copies)) {
			items[index].level_bounds = Some(bounds);
		}
		if !matches!(technology, 4 | 5) {
			warnings.push(format!("Lighting.Technology {technology}: the rules were measured under Future and Unified"));
		}
		// Decals and Textures on meshes: MeshParts use dominant-axis box-face assignment (matching
		// mesh.wgsl's `box_face` on uniformly scaled MeshParts) and skip empty faces; calibrated on
		// one probe mesh/face only (d1: 39/238) and uncalibrated generally (notes/cost.md, case e146).
		let (mesh_decals, mesh_decal_triangles) = items
			.iter()
			.filter(|item| matches!(item.kind, Kind::Decal | Kind::Texture))
			.filter(|item| item.part.is_some_and(|index| matches!(scene.parts[index].geometry, Geometry::MeshPart { .. } | Geometry::Union { .. })))
			.fold((0u32, 0u32), |(count, sum), item| (count + 1, sum + item.triangles.first().copied().unwrap_or(0)));
		if mesh_decals >= 20 && mesh_decal_triangles >= 20_000 {
			warnings.push(format!(
				"{mesh_decals} Decals or Textures on meshes count {mesh_decal_triangles} triangles: dominant-axis face assignment is calibrated on one mesh/face only (uncalibrated generally; read those triangles and draws as an upper bound; non-uniformly scaled MeshParts can differ)"
			));
		}
		let mesh_streaming = document
			.dom
			.root()
			.children()
			.iter()
			.filter_map(|child| document.dom.get_by_ref(*child))
			.find(|child| child.class == "Workspace")
			.and_then(|workspace| match props::get(workspace, "MeshStreamingAndImprovedLods") {
				Some(rbx_dom_weak::types::Variant::Enum(value)) => Some(value.to_u32()),
				_ => None,
			});
		let environment = &scene.environment;
		Analysis {
			tested_groups: (0..items.len()).map(|_| std::sync::OnceLock::new()).collect(),
			items,
			labels: labels.names,
			geometry_meshes,
			occluders,
			not_occluders,
			meshes,
			characters,
			technology,
			quality,
			clouds: environment.clouds.is_some(),
			atmosphere: environment.atmosphere.is_some(),
			far_blur: crate::render::post::depth_of_field(&environment.effects)
				.filter(|focus| focus[2] > 0.0 && crate::quality::Quality::new(quality, false, true).sun_rays_depth_of_field)
				.map(|focus| FarBlur::new(focus[0] + focus[1])),
			cells: cells.boxes,
			sun: crate::render::environment::sun_direction(environment.clock_time, environment.geographic_latitude),
			moon: crate::render::environment::moon_direction(environment.clock_time, environment.geographic_latitude),
			// a place without a Sky draws Roblox's default one: sun 21 degrees, moon 11
			celestial: match &environment.sky {
				Some(sky) if !sky.celestial_bodies_shown => (0.0, 0.0),
				Some(sky) => (sky.sun_angular_size, sky.moon_angular_size),
				None => (21.0, 11.0),
			},
			warnings,
			mesh_streaming,
			emitters: emitter_items,
			beams: beam_items,
			trails: trail_items,
			surface_faces,
			billboard_guis,
			name_tags,
		}
	}
}

/// The occluders Roblox's culling rasterizes from `camera`, those covering most of the view first: in the
/// view, not around the camera, large enough, and a mesh simple enough for its size on screen (one too
/// detailed for its size goes to `too_detailed` with the cells it takes and those it needs).
fn ranked_occluders<'a>(occluders: impl IntoIterator<Item = &'a Occluder>, culler: &Culler, camera: &Camera, mut too_detailed: impl FnMut(&'a Occluder, f32, f32)) -> Vec<(f32, &'a Occluder)> {
	let mut ranked: Vec<(f32, &Occluder)> = occluders
		.into_iter()
		.filter(|occluder| {
			let local = occluder.inv_cframe.transform_point3(camera.eye).abs();
			if local.cmple(occluder.size * 0.5).all() || !culler.in_frustum(occluder.bounds) {
				return false;
			}
			if let Err((cells, needed)) = occluder.large_enough(culler) {
				too_detailed(occluder, cells, needed);
				return false;
			}
			culler.screen_extent(occluder.bounds).1 >= OCCLUDER_MIN_PIXELS
		})
		.map(|occluder| {
			// how much of the view it covers: each face pair's area as seen from the camera
			let center = Vec3::from(occluder.cframe.translation);
			let to = center - camera.eye;
			let distance = to.length().max(1.0);
			let direction = to / distance;
			let half = occluder.size * 0.5;
			let axes = [Vec3::from(occluder.cframe.matrix3.x_axis), Vec3::from(occluder.cframe.matrix3.y_axis), Vec3::from(occluder.cframe.matrix3.z_axis)];
			let area = half.y * half.z * direction.dot(axes[0]).abs() + half.x * half.z * direction.dot(axes[1]).abs() + half.x * half.y * direction.dot(axes[2]).abs();
			(area / (distance * distance), occluder)
		})
		.collect();
	ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
	ranked
}

/// A culler for `camera` (a view of `aspect`) with what Roblox's occlusion culling rasterizes of
/// `occluders` from there, as a view's cost takes them ([`Analysis::view`]): every one, which
/// [`occluding_for`] limits to what may hide the boxes tested (tests).
#[cfg(test)]
pub(crate) fn occluding(occluders: &[Occluder], camera: &Camera, aspect: f32) -> Culler {
	let mut culler = Culler::new(camera, aspect);
	let ranked: Vec<&Occluder> = ranked_occluders(occluders, &culler, camera, |_, _, _| {}).into_iter().map(|(_, occluder)| occluder).collect();
	for (rank, occluder) in ranked.into_iter().enumerate() {
		culler.occlude_as(&occluder.triangles, rank.min(u16::MAX as usize - 1) as u16);
	}
	culler
}

/// A batch a view draws: its draw calls, instances and triangles.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Batch {
	pub label: String,
	pub pass: Pass,
	pub kind: Kind,
	pub draws: u64,
	pub instances: u64,
	pub triangles: u64,
	/// Sorted by depth: its instances draw apart unless they lie at one depth.
	#[serde(skip_serializing_if = "std::ops::Not::not")]
	pub sorted: bool,
	/// Every draw of it is wasted (nothing of it shows).
	#[serde(skip_serializing_if = "std::ops::Not::not")]
	pub invisible: bool,
	/// Paths of a few of its instances.
	pub examples: Vec<String>,
	/// Its items (indices into [`Analysis::items`]).
	#[serde(skip)]
	pub items: Vec<usize>,
}

impl Batch {
	pub fn weight(&self) -> f64 {
		self.draws as f64 + self.triangles as f64 / TRIANGLES_PER_DRAW
	}
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Visible {
	pub parts: u64,
	pub transparent_parts: u64,
	pub meshes: u64,
	pub unions: u64,
	pub decals: u64,
	pub emitters: u64,
	pub particles: u64,
	/// How many viewports' worth of pixels the particles in view cover (each particle's square on
	/// screen, overlaps counted each time): the blending work they give the GPU, which on phones is
	/// what transparent effects cost most.
	pub particle_fill: f64,
	/// The emitters covering most of the view, the most first (at most [`FULLEST`]).
	pub fullest: Vec<EmitterFill>,
	pub beams: u64,
	pub invisible_beams: u64,
	pub trails: u64,
	pub billboards: u64,
	pub highlights: u64,
	pub adornments: u64,
	pub characters: u64,
}

/// Emitters a view lists as covering most of it.
pub const FULLEST: usize = 8;

/// An emitter's share of a view's particle fill.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmitterFill {
	pub path: String,
	/// Viewports' worth of pixels its particles cover.
	pub fill: f64,
	pub particles: u64,
}

/// What occlusion culling does for one view: the objects it tests and the occluders it rasterizes
/// first.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OcclusionWork {
	/// Objects in the view the culler tests against its depth buffer, each by its screen box (a character's
	/// and a skinned mesh's by its cluster's).
	pub tested: u64,
	/// Parts able to occlude in the view (opaque, large enough, a mesh simple enough for its size).
	pub candidates: u64,
	/// Of them, meshes, and their triangles.
	pub candidate_meshes: u64,
	pub candidate_mesh_triangles: u64,
	/// Those rasterized, the ones covering most of the view first.
	pub occluders: u64,
	/// Of them, meshes; and their distinct vertex positions (a block counts 8).
	pub mesh_occluders: u64,
	pub occluder_positions: u64,
	/// Their pixels on a 256-pixel-wide view (overlaps counted each time), and their triangles.
	pub occluder_pixels: f64,
	pub occluder_triangles: u64,
	/// The tested objects' screen boxes in pixels of a 256-pixel-wide view, all of them and the
	/// hidden ones (a hidden box is checked to its last pixel).
	pub tested_pixels: f64,
	pub hidden_pixels: f64,
	/// Objects it hid.
	pub hidden: u64,
	/// Each occluder rasterized, the largest on screen first, with what it hides (in cost.json; the
	/// job's report keeps the first `top`).
	pub used: Vec<OccluderUse>,
	/// Large opaque parts that do not occlude, and what a block inside each would hide.
	pub missed: Vec<MissedOccluder>,
	/// Where the tested objects are: their model or folder (up to three names deep), most first.
	pub groups: Vec<TestedGroup>,
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OccluderUse {
	pub path: String,
	/// A mesh's asset id.
	#[serde(skip_serializing_if = "Option::is_none")]
	pub mesh_id: Option<String>,
	/// A mesh's distinct vertex positions (8 for a part's own shape), and its triangles.
	pub positions: u32,
	pub triangles: u32,
	pub mesh: bool,
	pub pixels: f32,
	/// Objects it hides (those most of whose screen box it covers), and their triangles.
	pub hidden: u64,
	pub hidden_triangles: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MissedOccluder {
	pub path: String,
	pub reason: String,
	pub pixels: f32,
	/// Objects drawn now that a block filling its box would hide, and their triangles.
	pub would_hide: u64,
	pub would_hide_triangles: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TestedGroup {
	pub group: String,
	pub tested: u64,
	pub hidden: u64,
}

/// An instance path's names: `A.B["C.d"].E` is A, B, C.d, E.
pub fn path_names(path: &str) -> Vec<&str> {
	let mut names = Vec::new();
	let mut rest = path;
	while !rest.is_empty() {
		if let Some(quoted) = rest.strip_prefix("[\"") {
			let end = quoted.find("\"]").unwrap_or(quoted.len());
			names.push(&quoted[..end]);
			rest = quoted.get(end + 2..).unwrap_or("");
		} else {
			let end = rest.find(['.', '[']).unwrap_or(rest.len());
			if end > 0 {
				names.push(&rest[..end]);
			}
			rest = &rest[end..];
		}
		rest = rest.strip_prefix('.').unwrap_or(rest);
	}
	names
}

/// The model or folder an object belongs to for [`TestedGroup`]: its nearest ancestor with a name of
/// its own (not "Model", "Folder", "default", ...), so that copies of one prop group together
/// wherever they stand; loose parts by the folder holding them.
fn tested_group(path: &str) -> String {
	const GENERIC: [&str; 12] = ["model", "folder", "default", "part", "meshpart", "union", "mesh", "meshes", "group", "assets", "props", "workspace"];
	let names = path_names(path);
	let parents = &names[..names.len().saturating_sub(1)];
	match parents.iter().rposition(|name| {
		let name = name.to_lowercase();
		!GENERIC.contains(&name.as_str()) && !name.chars().all(|c| c.is_ascii_digit())
	}) {
		Some(index) if index > 0 => format!("{} ({})", parents[index], parents[..index].join(".")),
		_ => format!("loose parts in {}", parents.join(".")),
	}
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Culled {
	/// Outside the view.
	pub frustum: u64,
	/// Hidden behind occluders.
	pub occluded: u64,
	/// Beyond their MaxDistance.
	pub distance: u64,
	/// Left out by the graphics quality: past its view distance, or too small on screen (crate::lod).
	pub quality: u64,
}

/// A view's cost, as Roblox's counters would report it from that camera.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewCost {
	pub name: String,
	/// Every pass but Shadows (Roblox's guidance leaves them out of budgets).
	pub total: Count,
	pub passes: BTreeMap<Pass, Count>,
	pub visible: Visible,
	pub culled: Culled,
	pub occlusion: OcclusionWork,
	/// Every batch drawn, the costliest first ([`Batch::weight`]); summary.json keeps the top ones.
	pub batches: Vec<Batch>,
	pub opportunities: Vec<report::Opportunity>,
	/// What RenderFidelity Performance would change for each mesh with a level-of-detail chain
	/// that draws full detail now.
	#[serde(skip_serializing_if = "Vec::is_empty")]
	pub level_gains: Vec<report::LevelGain>,
	/// Where the draws go: draw calls and the instances they draw, by kind (batches of copies,
	/// parts drawn alone, decals, sorted parts, characters, effects, GUIs, the sky).
	pub breakdown: BTreeMap<&'static str, (u64, u64)>,
	/// Each item drawn (index into [`Analysis::items`], its level of detail, the triangles its draws
	/// take), for `items.json` (`--items`).
	#[serde(skip)]
	pub drawn: Vec<(u32, u8, u64)>,
	/// Each item in view that occlusion culling hides, for `items.json`.
	#[serde(skip)]
	pub hidden: Vec<u32>,
}

/// One entry of `items.json`'s table (`r-object cost --items`): a thing the scene draws, where it is and
/// what it costs at each level of detail.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ItemEntry<'a> {
	path: &'a str,
	/// Its part's index in the scene (`r-object render --ids` numbers parts the same way, plus one).
	#[serde(skip_serializing_if = "Option::is_none")]
	part: Option<usize>,
	kind: Kind,
	pass: Pass,
	/// The mesh's asset id or content key (MeshParts and unions), if any.
	#[serde(skip_serializing_if = "Option::is_none")]
	mesh: Option<&'a str>,
	/// The name of the batch it draws in: things of one name draw together where their order allows.
	#[serde(skip_serializing_if = "Option::is_none")]
	batch: Option<&'a str>,
	/// Triangles per level of detail (one draw's).
	triangles: &'a [u32],
	draws: u32,
	/// RenderFidelity's hold on the chain (0 Automatic, 1 Precise, 2 Performance), when it steps.
	#[serde(skip_serializing_if = "Option::is_none")]
	fidelity: Option<u32>,
	min: [f32; 3],
	max: [f32; 3],
	center: [f32; 3],
	transparent: bool,
	/// Its part's CastShadow, Transparency, Size and class.
	#[serde(skip_serializing_if = "Option::is_none")]
	cast_shadow: Option<bool>,
	#[serde(skip_serializing_if = "Option::is_none")]
	part_transparency: Option<f32>,
	#[serde(skip_serializing_if = "Option::is_none")]
	size: Option<[f32; 3]>,
	#[serde(skip_serializing_if = "Option::is_none")]
	class: Option<&'a str>,
}

/// `items.json`: every item the analysis holds and, per view, what it draws and what occlusion hides.
fn write_items(path: &std::path::Path, scene: &Scene, analysis: &Analysis, costs: &[ViewCost]) -> anyhow::Result<()> {
	let items: Vec<ItemEntry> = analysis
		.items
		.iter()
		.map(|item| {
			let part = item.part.and_then(|index| scene.parts.get(index));
			ItemEntry {
				path: &item.path,
				part: item.part,
				kind: item.kind,
				pass: item.pass,
				mesh: item.geometry.and_then(|geometry| analysis.geometry_meshes.get(&geometry)).map(|(key, _)| key.as_str()),
				batch: item.label.map(|label| analysis.labels[label as usize].as_str()),
				triangles: &item.triangles,
				draws: item.draws,
				fidelity: item.lod.map(|lod| lod.fidelity),
				min: item.bounds.0.to_array(),
				max: item.bounds.1.to_array(),
				center: item.center.to_array(),
				transparent: item.transparent,
				cast_shadow: part.map(|part| part.cast_shadow),
				part_transparency: part.map(|part| part.transparency),
				size: part.map(|part| part.size.to_array()),
				class: part.map(|part| part.class.as_str()),
			}
		})
		.collect();
	let views: Vec<serde_json::Value> = costs
		.iter()
		.map(|cost| serde_json::json!({ "name": cost.name, "drawn": cost.drawn, "hidden": cost.hidden }))
		.collect();
	crate::output::write_json_atomic(path, &serde_json::json!({ "items": items, "views": views }), false)
}

/// What kind of draw a batch is, for [`ViewCost::breakdown`].
fn breakdown_kind(analysis: &Analysis, batch: &Batch) -> &'static str {
	let first = &analysis.items[batch.items[0]];
	match batch.kind {
		Kind::Part => match first.cluster {
			Cluster::Character(..) => "character draws",
			Cluster::Skinned(..) => "skinned-mesh clusters",
			Cluster::Static if batch.sorted => "sorted parts (ForceField, transparent with decals)",
			Cluster::Static if batch.instances > 1 => "batches of copies",
			Cluster::Static => "parts drawn alone",
		},
		Kind::Decal | Kind::Texture => "decal batches",
		Kind::Highlight => "highlight draws",
		Kind::Emitter => "emitters",
		Kind::Beam => "beams",
		Kind::Trail => "trails",
		Kind::Billboard | Kind::Surface | Kind::Adornment | Kind::NameTag => "GUIs and adornments",
		Kind::ScreenGui => "screen GUIs",
	}
}

/// Draws of the sky: one per face of the skybox the view sees, and the sun and moon (each a square
/// of its angular size) when in view (sky.luau: 1 at FOV 20 looking level, 3 at 70, 7 at 120).
fn sky(camera: &Camera, aspect: f32, sun: Vec3, moon: Vec3, (sun_size, moon_size): (f32, f32)) -> Count {
	let culler = Culler::new(&Camera { eye: Vec3::ZERO, world: glam::Affine3A { translation: glam::Vec3A::ZERO, ..camera.world }, ..*camera }, aspect);
	let mut count = Count::default();
	const DISTANCE: f32 = 1000.0;
	for axis in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Y, Vec3::NEG_Z] {
		let center = axis * DISTANCE;
		let half = (Vec3::ONE - axis.abs()) * DISTANCE;
		if culler.in_frustum((center - half - axis.abs(), center + half + axis.abs())) {
			count.add(1, 9);
		}
	}
	for (direction, size) in [(sun, sun_size), (moon, moon_size)] {
		if size <= 0.0 {
			continue;
		}
		let point = direction.normalize_or_zero() * DISTANCE;
		let half = (size.to_radians() * 0.5).tan() * DISTANCE;
		if culler.in_frustum((point - Vec3::splat(half), point + Vec3::splat(half))) {
			count.add(1, 2);
		}
	}
	count
}

impl Analysis {
	/// Puts a queued item into the lists it draws in from a view, with the triangles it draws there (None: it is left out
	/// itself and only parts what sorts on either side of it).
	fn sort_in(&self, lists: &mut Lists, culler: &Culler, camera: &Camera, (index, item): (usize, &Item), triangles: Option<u64>) {
		let depth = culler.depth_of(item.center);
		let level = item_level(item, camera.eye, camera.fov).0 as u8;
		let band = if item.cluster == Cluster::Static && item.label.is_some() { distance_band(item.center.distance(camera.eye)) as u8 } else { 0 };
		let (near, far) = match self.far_blur {
			// (Glass and adornments draw once, blurred or not)
			Some(blur) if !item.glass && item.kind != Kind::Adornment => blur.lists(depth, self.reach(index, item)),
			_ => (true, false),
		};
		for pass in 0..item.queued {
			let sorted = |again| Sorted {
				depth,
				batch: (item.label.unwrap_or(u32::MAX), level << 4 | band, pass),
				item: index,
				triangles: triangles.unwrap_or(0),
				left_out: triangles.is_none(),
				again,
			};
			if item.glass {
				lists.glass.push(sorted(false));
				continue;
			}
			if near {
				lists.near.push(sorted(false));
			}
			if far {
				lists.far.push(sorted(near));
			}
		}
	}

	/// How far around its middle a see-through thing reaches, as a far blur takes it: a part to its box's corners, a GUI
	/// nowhere, a beam to its ends, an emitter and a trail to the farthest corner of the box round their particles' and points'
	/// places, whatever their sizes and widths (client 0.751).
	fn reach(&self, index: usize, item: &Item) -> f32 {
		let corner = |middle: Vec3, places: &mut dyn Iterator<Item = Vec3>| places.fold(Vec3::ZERO, |far, place| far.max((place - middle).abs())).length();
		match item.kind {
			Kind::Billboard | Kind::Surface => 0.0,
			Kind::Beam => self.beams.get(&index).map_or(0.0, |beam| (beam.attachment1.translation - beam.attachment0.translation).length() * 0.5),
			Kind::Emitter => self.emitters.get(&index).map_or(0.0, |emitter| {
				corner(Vec3::from(emitter.emitter.cframe.translation), &mut emitter.particles.iter().map(|particle| particle.position))
			}),
			Kind::Trail => self.trails.get(&index).map_or(0.0, |trail| {
				corner(item.center, &mut trail.points.iter().flat_map(|point| [point.position0, point.position1]))
			}),
			_ => (item.bounds.1 - item.bounds.0).length() * 0.5,
		}
	}

	/// The cost from one camera (`aspect`: the view's width over its height).
	pub fn view(&self, name: &str, camera: &Camera, aspect: f32, options: &CostOptions) -> ViewCost {
		let mut culler = Culler::measured(camera, aspect);
		// the quality's view distance and size cull (crate::lod)
		let lod = crate::lod::Lod { quality: self.quality, cull: true };
		let mut occlusion = OcclusionWork::default();
		// meshes in the view too detailed for their size there (missed occluders)
		let too_detailed: std::cell::RefCell<Vec<(&Occluder, f32, f32)>> = std::cell::RefCell::new(Vec::new());
		if !options.no_occlusion {
			// every occluder that covers enough of the view: 472 views of ten maps matched Studio's draws best with no
			// limit once the occluder rules were right (-0.3 %; the 64 largest +3.9 %)
			let ranked = ranked_occluders(&self.occluders, &culler, camera, |occluder, cells, needed| too_detailed.borrow_mut().push((occluder, cells, needed)));
			occlusion.candidates = ranked.len() as u64;
			for (_, occluder) in &ranked {
				if occluder.positions.is_some() {
					occlusion.candidate_meshes += 1;
					occlusion.candidate_mesh_triangles += occluder.triangles.len() as u64;
				}
			}
			for (rank, (_, occluder)) in ranked.into_iter().enumerate() {
				let pixels = culler.screen_extent(occluder.bounds).0;
				occlusion.occluders += 1;
				occlusion.occluder_positions += occluder.positions.unwrap_or(8) as u64;
				occlusion.mesh_occluders += occluder.positions.is_some() as u64;
				occlusion.occluder_pixels += pixels as f64;
				occlusion.occluder_triangles += occluder.triangles.len() as u64;
				occlusion.used.push(OccluderUse {
					path: occluder.path.clone(),
					mesh_id: occluder.mesh.clone(),
					positions: occluder.positions.unwrap_or(8),
					triangles: occluder.triangles.len() as u32,
					mesh: occluder.positions.is_some(),
					pixels,
					hidden: 0,
					hidden_triangles: 0,
				});
				culler.occlude_as(&occluder.triangles, rank as u16);
			}
		}
		// tested objects drawn, for the missed occluders below; tested objects by group
		let mut shown: Vec<(usize, u64)> = Vec::new();
		let mut tested_groups: HashMap<&str, (u64, u64)> = HashMap::new();
		let mut culled = Culled::default();
		let mut visible = Visible::default();
		// batches by label, depth (sorted ones) and level of detail; items without a label alone
		let mut groups: HashMap<(u32, i64, u8, usize), usize> = HashMap::new();
		let mut batches: Vec<Batch> = Vec::new();
		let mut particles_pass = 0u64;
		// the see-through things in their depth-sorted lists, and which cells of the world bring theirs in
		let mut lists = Lists::default();
		let cells_seen: Vec<bool> = self.cells.iter().map(|&bounds| culler.in_frustum(bounds)).collect();
		let mut characters_seen: HashSet<u32> = HashSet::new();
		let mut billboards_seen: HashSet<Option<&rbx_dom_weak::types::Ref>> = HashSet::new();
		let record = options.items || options.attribute;
		let mut drawn: Vec<(u32, u8, u64)> = Vec::new();
		let mut hidden: Vec<u32> = Vec::new();
		let mut character_opaque: HashMap<u32, (HashSet<u32>, u64)> = HashMap::new();
		let look = -Vec3::from(camera.world.matrix3.z_axis);
		let mut fills: Vec<EmitterFill> = Vec::new();
		for (index, stored) in self.items.iter().enumerate() {
			// an emitter on a CameraFollow part stands under this view's camera, as a game's client
			// keeps it (scene::follow)
			let moved;
			let (item, offset) = match self.emitters.get(&index).and_then(|emitter| emitter.follow) {
				Some(follow) => {
					let offset = follow.offset(camera.eye, look);
					moved = Item { bounds: (stored.bounds.0 + offset, stored.bounds.1 + offset), center: stored.center + offset, ..stored.clone() };
					(&moved, offset)
				}
				None => (stored, Vec3::ZERO),
			};
			// a ScreenGui draws over the view, not at a place in the world
			let on_screen = item.kind == Kind::ScreenGui;
			if !on_screen && !culler.in_frustum(item.cluster_bounds.unwrap_or(item.bounds)) {
				culled.frustum += 1;
				if item.queued > 0 && item.cell.is_some_and(|cell| cells_seen[cell as usize]) {
					self.sort_in(&mut lists, &culler, camera, (index, item), None);
				}
				continue;
			}
			// a SurfaceGui draws from its face's side only
			if self.surface_faces.get(&index).is_some_and(|&(center, normal)| (camera.eye - center).dot(normal) <= 0.0) {
				culled.frustum += 1;
				continue;
			}
			// Roblox draws only the particles whose middle is in front of the camera (Studio 0.751: emitters
			// behind the camera whose particles drift forward counted those past its plane, 266 and 184 of
			// 400 as their spread predicts; one 50 studs back with 56-stud particles none; to the sides of
			// the view an emitter is kept or culled whole)
			let in_front = self.emitters.get(&index).map(|emitter| 2 * emitter.particles.iter().filter(|particle| (particle.position + offset - camera.eye).dot(look) > 0.0).count() as u64);
			if in_front == Some(0) {
				culled.frustum += 1;
				continue;
			}
			// the particle pass takes every emitter in view, hidden or not (o1: emitters behind
			// a wall lose their own draws, not the pass's)
			particles_pass += in_front.unwrap_or(0);
			let distance = if on_screen { 0.0 } else { item.center.distance(camera.eye) };
			if distance > item.max_distance {
				culled.distance += 1;
				continue;
			}
			// a name tag shows its name, its bar, both or neither (never the local character's own)
			if let Some((tag, bar)) = self.name_tags.get(&index)
				&& !tag.shown(camera.eye).is_ok_and(|(name, health)| (if *bar { health } else { name }) > 0.0)
			{
				culled.distance += 1;
				continue;
			}
			if let Some(diameter) = item.cull
				&& !lod.drawn(camera.eye, camera.fov, item.bounds, item.center, diameter)
			{
				culled.quality += 1;
				if item.queued > 0 {
					self.sort_in(&mut lists, &culler, camera, (index, item), None);
				}
				continue;
			}
			let box_tested = item.tested();
			// (no wall hides a BillboardGui or a SurfaceGui: client 0.751, both behind one that hid the parts there)
			let tested = !item.always && !matches!(item.kind, Kind::Billboard | Kind::Surface);
			occlusion.tested += u64::from(tested);
			let (level, triangles) = item_level(item, camera.eye, camera.fov);
			let beam = (item.kind == Kind::Beam).then(|| self.beams.get(&index)).flatten().map(|beam| 2 * u64::from(beam_segments(beam, camera.eye)));
			let triangles = in_front.or(beam).unwrap_or(triangles);
			if tested && !options.no_occlusion {
				let group = tested_groups.entry(self.tested_groups[index].get_or_init(|| tested_group(&item.path)).as_str()).or_default();
				group.0 += 1;
				let pixels = culler.screen_extent(item.cluster_bounds.unwrap_or(item.bounds)).0 as f64;
				occlusion.tested_pixels += pixels;
				if !culler.visible_box(box_tested) {
					occlusion.hidden_pixels += pixels;
					group.1 += 1;
					if let Some(owner) = culler.hidden_by(box_tested).and_then(|owner| occlusion.used.get_mut(owner as usize)) {
						owner.hidden += 1;
						owner.hidden_triangles += triangles;
					}
					culled.occluded += 1;
					if record {
						hidden.push(index as u32);
					}
					if item.queued > 0 && item.cell.is_some() {
						self.sort_in(&mut lists, &culler, camera, (index, item), None);
					}
					continue;
				}
				shown.push((index, triangles));
			}
			if record {
				drawn.push((index as u32, level as u8, triangles * item.draws as u64));
			}
			let depth = if item.sorted { (culler.depth_of(item.center) * 100.0).round() as i64 } else { 0 };
			// copies batch per distance band from the camera, 600 and 1,200 studs apart (m8: two blocks
			// or meshes at 50 and 602 studs two draws, at 900 and 1,250 two, none further to 6,000)
			let band = if item.cluster == Cluster::Static { distance_band(distance) as u8 } else { 0 };
			let key = match item.label {
				Some(label) => (label, depth, (level as u8) << 4 | band, usize::MAX),
				None => (u32::MAX, 0, 0, index),
			};
			if item.queued > 0 {
				self.sort_in(&mut lists, &culler, camera, (index, item), Some(triangles));
			}
			let batch = if item.queued > 0 { usize::MAX } else { *groups.entry(key).or_insert_with(|| {
				batches.push(Batch {
					label: match item.label {
						Some(label) => self.labels[label as usize].clone(),
						None => format!("{:?} {}", item.kind, item.path),
					},
					pass: item.pass,
					kind: item.kind,
					draws: item.draws as u64,
					instances: 0,
					triangles: 0,
					sorted: item.sorted,
					invisible: item.invisible,
					examples: Vec::new(),
					items: Vec::new(),
				});
				batches.len() - 1
			}) };
			if batch != usize::MAX {
				let entry = &mut batches[batch];
				entry.instances += 1;
				entry.triangles += triangles * item.draws as u64;
				if entry.examples.len() < 3 && !entry.examples.contains(&item.path) {
					entry.examples.push(item.path.clone());
				}
				entry.items.push(index);
			}
			match item.kind {
				Kind::Part => {
					visible.parts += 1;
					if item.transparent {
						visible.transparent_parts += 1;
					}
					if let Cluster::Character(id, _) = item.cluster {
						characters_seen.insert(id);
						if item.pass == Pass::Opaque {
							let entry = character_opaque.entry(id).or_default();
							entry.0.extend(item.appearance);
							entry.1 += triangles;
						}
					}
					match item.geometry.and_then(|geometry| self.geometry_meshes.get(&geometry)) {
						Some((_, true)) => visible.unions += 1,
						Some((_, false)) => visible.meshes += 1,
						None => {}
					}
				}
				Kind::Decal | Kind::Texture => visible.decals += 1,
				Kind::Highlight => visible.highlights += 1,
				Kind::Emitter => {
					visible.emitters += 1;
					visible.particles += triangles / 2;
					if let Some(emitter) = self.emitters.get(&index) {
						let fill = emitter.fill(camera, aspect, offset) as f64;
						visible.particle_fill += fill;
						fills.push(EmitterFill { path: item.path.clone(), fill, particles: triangles / 2 });
					}
				}
				Kind::Beam => {
					visible.beams += 1;
					if item.invisible {
						visible.invisible_beams += 1;
					}
					if let Some(beam) = self.beams.get(&index) {
						let (mut vertices, back) = (Vec::new(), Vec3::from(camera.world.matrix3.z_axis));
						crate::render::beams::triangles(beam, camera.eye, back, &mut vertices);
						let fill = ribbon_fill(&vertices, camera, aspect);
						visible.particle_fill += fill;
						fills.push(EmitterFill { path: item.path.clone(), fill, particles: 0 });
					}
				}
				Kind::Trail => {
					visible.trails += 1;
					if let Some(trail) = self.trails.get(&index) {
						let mut vertices = Vec::new();
						crate::render::trails::triangles(trail, camera.eye, &mut vertices);
						let fill = ribbon_fill(&vertices, camera, aspect);
						visible.particle_fill += fill;
						fills.push(EmitterFill { path: item.path.clone(), fill, particles: 0 });
					}
				}
				Kind::Billboard => visible.billboards += u64::from(billboards_seen.insert(self.billboard_guis.get(&index))),
				Kind::Surface => {}
				Kind::Adornment => visible.adornments += 1,
				Kind::NameTag | Kind::ScreenGui => {}
			}
		}
		fills.sort_by(|a, b| b.fill.total_cmp(&a.fill).then_with(|| a.path.cmp(&b.path)));
		if !options.all_emitters {
			fills.truncate(FULLEST);
		}
		visible.fullest = fills;
		// each list back to front, ties by batch: neighbours of one batch share a draw (m10)
		for mut list in [lists.glass, lists.near, lists.far] {
			list.sort_by(|a, b| b.depth.total_cmp(&a.depth).then(a.batch.cmp(&b.batch)).then(a.item.cmp(&b.item)));
			let mut run = None;
			let mut open = None;
			for sorted in list {
				if sorted.batch.0 == u32::MAX || run != Some(sorted.batch) {
					run = Some(sorted.batch);
					open = None;
				}
				if sorted.left_out {
					continue;
				}
				let item = &self.items[sorted.item];
				let batch = *open.get_or_insert_with(|| {
					batches.push(Batch {
						label: match item.label {
							Some(label) => self.labels[label as usize].clone(),
							None => format!("{:?} {}", item.kind, item.path),
						},
						pass: item.pass,
						kind: item.kind,
						draws: item.draws as u64,
						instances: 0,
						triangles: 0,
						sorted: true,
						invisible: item.invisible,
						examples: Vec::new(),
						items: Vec::new(),
					});
					batches.len() - 1
				});
				let entry = &mut batches[batch];
				if sorted.batch.2 == 0 && !sorted.again {
					entry.instances += 1;
				}
				entry.items.push(sorted.item);
				entry.triangles += sorted.triangles * item.draws as u64;
				if entry.examples.len() < 3 && !entry.examples.contains(&item.path) {
					entry.examples.push(item.path.clone());
				}
			}
		}
		let mut passes: BTreeMap<Pass, Count> = BTreeMap::new();
		for batch in &batches {
			passes.entry(batch.pass).or_default().add(batch.draws, batch.triangles);
		}
		// the particle pass: one draw over every live particle in view (p1)
		if particles_pass > 0 {
			passes.entry(Pass::Particles).or_default().add(1, particles_pass);
		}
		// (Studio 0.751 Scene Analysis: with any Atmosphere in Lighting no Sky pass, whatever its Density or
		// Haze; without one, a skybox's three draws and a fourth looking up, with a Sky object or without)
		if !self.atmosphere {
			let sky = sky(camera, aspect, self.sun, self.moon, self.celestial);
			if sky.draws > 0 {
				passes.entry(Pass::Sky).or_default().add(sky.draws, sky.triangles);
			}
		}
		// Terrain's Clouds: five cloud draws and a transparent one (x1)
		if self.clouds {
			passes.entry(Pass::Cloud).or_default().add(5, 5);
			passes.entry(Pass::Transparent).or_default().add(1, 1);
		}
		// characters under Unified: two post-process draws once any is in view, and dynamic shadows of
		// a draw per opaque appearance plus one (h1: blocks 2, three materials 4, R15 3, R6 2);
		// under Future neither (h2: their shadows are cached like the world's)
		visible.characters = characters_seen.len() as u64;
		if !characters_seen.is_empty() && self.technology == 5 {
			passes.entry(Pass::GenericPostProcess).or_default().add(2, 2);
			for id in &characters_seen {
				let (appearances, triangles) = character_opaque.get(id).cloned().unwrap_or_default();
				passes.entry(Pass::Shadows).or_default().add(appearances.len() as u64 + 1, triangles + 12);
			}
		}
		let mut total = Count::default();
		for (pass, count) in &passes {
			if !matches!(pass, Pass::Shadows | Pass::Ui2d) {
				total.add(count.draws, count.triangles);
			}
		}
		let opportunities = report::opportunities(self, &batches);
		let level_gains = report::level_gains(self, &batches, camera.eye, camera.fov);
		let mut breakdown: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
		for batch in &batches {
			let entry = breakdown.entry(breakdown_kind(self, batch)).or_default();
			entry.0 += batch.draws;
			entry.1 += batch.instances;
		}
		let fixed: u64 = [Pass::Sky, Pass::Cloud, Pass::Particles, Pass::GenericPostProcess].iter().filter_map(|pass| passes.get(pass)).map(|count| count.draws).sum();
		if fixed > 0 {
			breakdown.insert("sky, clouds and shared passes", (fixed, 0));
		}
		batches.sort_by(|a, b| b.weight().total_cmp(&a.weight()).then_with(|| a.label.cmp(&b.label)).then_with(|| a.pass.cmp(&b.pass)).then_with(|| a.kind.cmp(&b.kind)));
		occlusion.hidden = culled.occluded;
		if options.no_occlusion {
			occlusion.tested = 0;
		} else {
			// what a block filling each large non-occluder would hide of what is drawn now
			let mut missed: Vec<(f32, (Vec3, Vec3), &glam::Affine3A, Vec3, String, &String)> = self
				.not_occluders
				.iter()
				.filter(|part| {
					let local = part.cframe.inverse().transform_point3(camera.eye).abs();
					!local.cmple(part.size * 0.5).all() && culler.in_frustum(part.bounds)
				})
				.map(|part| (culler.screen_extent(part.bounds).0, part.bounds, &part.cframe, part.size, part.reason.clone(), &part.path))
				.collect();
			for (occluder, cells, needed) in too_detailed.into_inner() {
				let faces = occluder.detail.map_or(0, |detail| detail.faces);
				let reason = format!("a mesh of {faces} flat faces, too detailed for its size here (it would occlude {:.1} times as large)", (needed / cells.max(1.0)).sqrt());
				missed.push((culler.screen_extent(occluder.bounds).0, occluder.bounds, &occluder.cframe, occluder.size, reason, &occluder.path));
			}
			let least = MISSED_MIN_SHARE * cull::BUFFER_WIDTH as f32 * cull::BUFFER_WIDTH as f32 / aspect.max(0.01);
			missed.retain(|entry| entry.0 >= least);
			missed.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.5.cmp(b.5)));
			for (pixels, _, cframe, size, reason, path) in missed.into_iter().take(MISSED_PER_VIEW) {
				let mut trial = culler.clone();
				for triangle in cull::block_triangles(cframe, size) {
					trial.occlude(triangle);
				}
				let mut entry = MissedOccluder { path: path.clone(), reason, pixels, would_hide: 0, would_hide_triangles: 0 };
				for &(index, triangles) in &shown {
					// not what lies inside the part itself
					let item = &self.items[index];
					if item.path != entry.path && !trial.visible_box(item.tested()) {
						entry.would_hide += 1;
						entry.would_hide_triangles += triangles;
					}
				}
				if entry.would_hide > 0 {
					occlusion.missed.push(entry);
				}
			}
			occlusion.missed.sort_by(|a, b| b.would_hide.cmp(&a.would_hide).then_with(|| a.path.cmp(&b.path)));
			let mut groups: Vec<TestedGroup> = tested_groups.into_iter().map(|(group, (tested, hidden))| TestedGroup { group: group.to_string(), tested, hidden }).collect();
			groups.sort_by(|a, b| b.tested.cmp(&a.tested).then(a.group.cmp(&b.group)));
			groups.truncate(12);
			occlusion.groups = groups;
		}
		ViewCost { name: name.to_string(), total, passes, visible, culled, occlusion, batches, opportunities, level_gains, breakdown, drawn, hidden }
	}

	/// What the whole scene holds, whatever a view sees.
	pub fn scene_counts(&self) -> SceneCounts {
		let mut counts = SceneCounts::default();
		let mut batches = HashSet::new();
		let mut alone = 0;
		let mut meshes = HashSet::new();
		let mut billboards = HashSet::new();
		for (index, item) in self.items.iter().enumerate() {
			match item.label {
				Some(label) if !item.sorted => {
					batches.insert(label);
				}
				_ => alone += 1,
			}
			match item.kind {
				Kind::Part => {
					counts.parts += 1;
					if item.transparent {
						counts.transparent_parts += 1;
					}
					match item.geometry.and_then(|geometry| self.geometry_meshes.get(&geometry).map(|mesh| (geometry, mesh))) {
						Some((_, (_, true))) => counts.unions += 1,
						Some((geometry, (_, false))) => {
							counts.meshes += 1;
							meshes.insert(geometry);
						}
						None => {}
					}
				}
				Kind::Decal | Kind::Texture => counts.decals += 1,
				Kind::Emitter => counts.emitters += 1,
				Kind::Beam => {
					counts.beams += 1;
					if item.invisible {
						counts.invisible_beams += 1;
					}
				}
				Kind::Trail => counts.trails += 1,
				Kind::Billboard => counts.billboards += u64::from(billboards.insert(self.billboard_guis.get(&index))),
				Kind::Highlight => counts.highlights += 1,
				_ => {}
			}
		}
		counts.unique_meshes = meshes.len() as u64;
		counts.meshes_without_lods = self.meshes.stats.values().filter(|stats| stats.lods.len() == 1 && !stats.skinned).count() as u64;
		counts.characters = self.characters.len() as u64;
		counts.batches = batches.len() as u64 + alone;
		counts
	}
}

/// What the whole scene holds, whatever a view sees.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneCounts {
	pub parts: u64,
	pub transparent_parts: u64,
	pub meshes: u64,
	pub unique_meshes: u64,
	/// Distinct meshes whose file has no level-of-detail chain (no step down whatever the distance).
	pub meshes_without_lods: u64,
	pub unions: u64,
	pub decals: u64,
	pub emitters: u64,
	pub beams: u64,
	pub invisible_beams: u64,
	pub trails: u64,
	pub billboards: u64,
	pub highlights: u64,
	pub characters: u64,
	/// Batches were everything in view at once (no culling).
	pub batches: u64,
}

/// The cost of a job's views, and the opportunities over them all.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CostReport {
	pub technology: u32,
	pub quality: u32,
	pub occlusion: bool,
	/// Workspace.MeshStreamingAndImprovedLods as the file sets it (0 Default, 1 Disabled, 2 Enabled).
	#[serde(skip_serializing_if = "Option::is_none")]
	pub mesh_streaming: Option<u32>,
	pub scene: SceneCounts,
	/// Deduplicated mesh and texture memory upper-bound estimate in bytes (populated only when `--memory` is requested).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub memory: Option<memory::MemoryReport>,
	pub views: Vec<ViewCost>,
	/// The views' opportunities, what they would save on average over the views first.
	pub opportunities: Vec<report::Summary>,
	/// The report as text (`r-object cost` prints it).
	pub lines: Vec<String>,
	pub warnings: Vec<String>,
	/// The cost loop's summary (`analysis.txt`, and the what-if's), printed after `lines`.
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub agent: Vec<String>,
	/// Views over the run's budget (`--budget`).
	pub over_budget: usize,
}

/// A view's cost images and numbers for a job: the analysis of `scene` (read from `document`), each
/// view's cost from its camera and size (`shots`), `<view>.draws.png` and `<view>.heat.png` (unless
/// `no_images`), and `cost.json` with every batch. The report returned keeps each view's costliest
/// batches only.
pub fn run(
	renderer: &crate::render::Renderer,
	scene: &Scene,
	document: &Document,
	options: &CostOptions,
	views: &[crate::job::NamedView],
	shots: &[(Camera, u32, u32)],
	out: &std::path::Path,
	gpu: Option<&crate::budget::GpuGate>,
	reload: Option<&dyn Fn() -> anyhow::Result<Document>>,
	input: &str,
	// (Lighting, MaterialService) lent by another file
	lent: (bool, bool),
) -> anyhow::Result<CostReport> {
	// the cost loop: its own costing of every view (attributed, with pixels), the report's from it
	let (analysis, costs, memory, agent_lines, over_budget) = if options.attribute && options.grid.is_none() {
		let preset = agent::preset_of(options, shots.first().map_or((1920, 1080), |(_, width, height)| (*width, *height)))?;
		let quality = prices::Quality::of_scale(options.quality(), options.client_quality, preset.phone);
		let setup = agent::Setup { renderer, options, names: views.iter().map(|view| view.name.clone()).collect(), shots, preset, quality, gpu, lent_lighting: lent.0, lent_materials: lent.1 };
		let (costed, lines, over) = agent::run(&setup, scene, document, reload, out, input)?;
		(costed.analysis, costed.costs, costed.memory, lines, over)
	} else {
		let analysis = Analysis::new(scene, document, &renderer.assets, options);
		// each view on every core (a map's 20-stud grid, 440 views: 4.6 s one after another)
		let costs: Vec<ViewCost> = views.par_iter().zip(shots.par_iter()).map(|(view, (camera, width, height))| analysis.view(&view.name, camera, *width as f32 / (*height).max(1) as f32, options)).collect();
		let memory = options.memory.then(|| memory::measure(scene, &analysis.meshes, &renderer.assets));
		(analysis, costs, memory, Vec::new(), 0)
	};
	let mut grid_lines = Vec::new();
	if let Some(spacing) = options.grid {
		let cameras: Vec<Camera> = shots.iter().map(|(camera, _, _)| *camera).collect();
		let cells = grid::cells(&costs, &cameras);
		grid::write(&cells, spacing, out)?;
		if !options.no_images && !cells.is_empty() {
			let (spec, width, height) = grid::overhead(&cells, spacing);
			let camera = spec.place(None, width, height);
			let background = views.first().map(|view| view.view.background).unwrap_or_default();
			let request = crate::render::ViewRequest { width, height, camera: spec, background, msaa: 4, bloom: false, ..Default::default() };
			let (drawn, _) = renderer.render_gated(scene, std::slice::from_ref(&request), gpu)?;
			if let Some(image) = drawn.first() {
				let values: [(&str, grid::Value); 3] = [("draws", |cell| cell.draws), ("triangles", |cell| cell.triangles), ("occlusion", |cell| cell.occluder_positions)];
				for (suffix, value) in values {
					let painted = grid::paint(&image.rgba, &camera, image.width, image.height, &cells, spacing, value);
					crate::output::write_png(&out.join(format!("grid.{suffix}.png")), image.width, image.height, &painted, true)?;
				}
			}
		}
		grid_lines = grid::lines(&cells, spacing, options.grid_area.as_deref().unwrap_or("the map"));
	}
	if !options.no_images && options.grid.is_none() {
		let mut scenes = Vec::new();
		let mut requests = Vec::new();
		let mut names = Vec::new();
		for ((view, (camera, width, height)), cost) in views.iter().zip(shots).zip(&costs) {
			for (heat, suffix) in [(false, "draws"), (true, "heat")] {
				scenes.push(images::scene(scene, &analysis, cost, heat));
				requests.push(crate::render::ViewRequest {
					width: *width,
					height: *height,
					camera: camera.spec(),
					background: view.view.background,
					msaa: 4,
					bloom: false,
					..Default::default()
				});
				names.push(format!("{}.{suffix}.png", view.name));
			}
		}
		for ((cost_scene, request), name) in scenes.iter().zip(&requests).zip(&names) {
			let (drawn, _) = renderer.render_gated(cost_scene, std::slice::from_ref(request), gpu)?;
			if let Some(image) = drawn.first() {
				crate::output::write_png(&out.join(name), image.width, image.height, &image.rgba, true)?;
			}
		}
	}
	let mut warnings = analysis.warnings.clone();
	if let Some(mem) = &memory {
		warnings.extend(memory::missing_texture_warnings(mem));
	}
	let mut report = CostReport {
		technology: analysis.technology,
		quality: analysis.quality,
		occlusion: !options.no_occlusion,
		mesh_streaming: analysis.mesh_streaming,
		scene: analysis.scene_counts(),
		memory,
		opportunities: report::summarize(&costs),
		views: costs,
		lines: Vec::new(),
		warnings,
		agent: agent_lines,
		over_budget,
	};
	if options.items {
		write_items(&out.join("items.json"), scene, &analysis, &report.views)?;
	}
	report.lines = report::lines(&report);
	report.lines.extend(grid_lines);
	// a grid's hundreds of views written compact: pretty, a map's 20-stud grid (440 views) wrote
	// 140 MB here, 80 % of it each view's occluders
	if report.views.len() <= PRETTY_VIEWS {
		crate::output::write_json_atomic(&out.join("cost.json"), &report, true)?;
	} else {
		write_compact(&out.join("cost.json"), &mut report)?;
	}
	// the report the job returns (summary.json, the service's answer, --json) keeps each view's first
	// `top` batches, occluders used, missed occluders and tested groups; cost.json keeps every one (a
	// grid's summary.json held every occluder of every view: 134 MB, its --json 74 MB more)
	let top = options.top.unwrap_or(24);
	for view in &mut report.views {
		view.batches.truncate(top);
		view.occlusion.used.truncate(top);
		view.occlusion.missed.truncate(top);
		view.occlusion.groups.truncate(top);
	}
	Ok(report)
}

/// `report` as compact JSON, as serde writes it, its views serialized on every core a batch at a time
/// and written into the rest of it in order (a grid's 440 views: 80 MB).
fn write_compact(path: &std::path::Path, report: &mut CostReport) -> anyhow::Result<()> {
	use std::io::Write;
	let views = std::mem::take(&mut report.views);
	let shell = serde_json::to_vec(&*report);
	report.views = views;
	let shell = shell?;
	const MARK: &[u8] = b"\"views\":[]";
	let Some(at) = shell.windows(MARK.len()).position(|window| window == MARK) else {
		return crate::output::write_json_atomic(path, &*report, false);
	};
	let views = &report.views;
	crate::output::write_atomic_with(path, |writer| {
		writer.write_all(&shell[..at + MARK.len() - 1])?;
		let batch = rayon::current_num_threads().max(1) * 4;
		for (index, chunk) in views.chunks(batch).enumerate() {
			let written: Vec<Vec<u8>> = chunk.par_iter().map(serde_json::to_vec).collect::<Result<_, _>>()?;
			for (offset, view) in written.iter().enumerate() {
				if index + offset > 0 {
					writer.write_all(b",")?;
				}
				writer.write_all(view)?;
			}
		}
		writer.write_all(&shell[at + MARK.len() - 1..])?;
		Ok(())
	})
}

#[cfg(test)]
mod tests {
	use glam::{Affine3A, Vec3};
	use rbx_dom_weak::InstanceBuilder;
	use rbx_dom_weak::types::{Enum, NumberSequence, NumberSequenceKeypoint, Ref};

	use super::*;
	use crate::scene::build::{ModelBuilder, PartSpec};

	const WOOD: u32 = 512;

	fn analyze(model: ModelBuilder) -> (Analysis, Scene) {
		let document = model.into_document();
		let scene = crate::scene::extract::extract(&document);
		let state = std::env::temp_dir().join(format!("r-object-cost-test-{}", std::process::id()));
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&state) });
		(Analysis::new(&scene, &document, &assets, &CostOptions { technology: Some(4), ..Default::default() }), scene)
	}

	/// The view from 80 studs south and 60 up, looking at the origin.
	fn view(analysis: &Analysis) -> ViewCost {
		let camera = crate::render::camera::CameraSpec::LookAt { eye: [0.0, 60.0, 80.0], target: [0.0, 0.0, 0.0], fov: 70.0 }.place(None, 1644, 1116);
		analysis.view("test", &camera, 1644.0 / 1116.0, &CostOptions::default())
	}

	fn opaque(view: &ViewCost) -> Count {
		view.passes.get(&Pass::Opaque).copied().unwrap_or_default()
	}

	/// Rasterizing only the occluders that may write the pixels boxes are tested by answers each of those boxes as
	/// rasterizing all of them does: random blocks, cameras and boxes.
	#[test]
	fn occluders_for_the_tested_boxes_hide_what_all_of_them_hide() {
		let mut seed = 0x9e37_79b9_7f4a_7c15u64;
		let mut random = move || {
			seed ^= seed << 13;
			seed ^= seed >> 7;
			seed ^= seed << 17;
			(seed >> 40) as f32 / (1u64 << 24) as f32
		};
		let (mut compared, mut hidden, mut skipped) = (0, 0, 0);
		for _ in 0..160 {
			let eye = [random() * 80.0 - 40.0, random() * 30.0 + 2.0, random() * 80.0 - 40.0];
			let target = [random() * 20.0 - 10.0, random() * 5.0, random() * 20.0 - 10.0];
			let camera = crate::render::camera::CameraSpec::LookAt { eye, target, fov: 40.0 + random() * 50.0 }.place(None, 1920, 1080);
			let aspect = 1920.0 / 1080.0;
			let blocks: Vec<(Affine3A, Vec3)> = (0..40)
				.map(|_| {
					let rotation = glam::Quat::from_euler(glam::EulerRot::XYZ, random() * 6.3, random() * 6.3, random() * 6.3);
					let place = Vec3::new(random() * 60.0 - 30.0, random() * 10.0, random() * 60.0 - 30.0);
					(Affine3A::from_rotation_translation(rotation, place), Vec3::new(random() * 12.0 + 0.2, random() * 12.0 + 0.2, random() * 12.0 + 0.2))
				})
				.collect();
			let occluder = |(cframe, size): &(Affine3A, Vec3)| Occluder { bounds: cull::world_box(cframe, *size), cframe: *cframe, inv_cframe: cframe.inverse(), size: *size, triangles: cull::block_triangles(cframe, *size).to_vec(), positions: None, detail: None, path: String::new(), mesh: None };
			let all: Vec<Occluder> = blocks.iter().map(occluder).collect();
			let paired: Vec<(Occluder, (Vec3, Vec3))> = blocks.iter().map(occluder).map(|occluder| {
				let shape = triangles_box(&occluder);
				(occluder, shape)
			}).collect();
			let boxes: Vec<(Vec3, Vec3)> = (0..1 + (random() * 12.0) as usize)
				.map(|_| {
					let centre = Vec3::new(random() * 70.0 - 35.0, random() * 12.0, random() * 70.0 - 35.0);
					let half = Vec3::splat(random() * 2.0 + 0.1);
					(centre - half, centre + half)
				})
				.collect();
			let whole = occluding(&all, &camera, aspect);
			let refs: Vec<&(Occluder, (Vec3, Vec3))> = paired.iter().collect();
			let (within, rasterized) = occluding_for(&refs, &camera, aspect, &boxes);
			let ranked = ranked_occluders(&all, &cull::Culler::new(&camera, aspect), &camera, |_, _, _| {}).len();
			skipped += ranked - rasterized;
			for bounds in &boxes {
				assert_eq!(whole.visible(*bounds), within.visible(*bounds), "{bounds:?} from {eye:?} to {target:?}");
				compared += 1;
				hidden += usize::from(!whole.visible(*bounds));
			}
		}
		// (the comparison means something: boxes hidden, occluders left out)
		assert!(compared > 100 && hidden > 10 && skipped > 100, "{compared} boxes, {hidden} hidden, {skipped} occluders left out");
	}

	fn grid(model: &mut ModelBuilder, count: usize, spec: impl Fn(usize) -> PartSpec) -> Vec<Ref> {
		(0..count)
			.map(|index| {
				let position = Vec3::new((index % 10) as f32 * 6.0 - 27.0, 2.0, (index / 10) as f32 * 6.0 - 27.0);
				model.part(&PartSpec { cframe: Affine3A::from_translation(position), ..spec(index) })
			})
			.collect()
	}

	#[test]
	fn copies_batch_whatever_their_colour_size_and_transparency_but_not_their_material() {
		let mut model = ModelBuilder::new("Blocks");
		grid(&mut model, 100, |index| PartSpec { size: Vec3::splat(1.0 + (index % 4) as f32), color: [index as u8, 50, 200], material: PLASTIC, ..Default::default() });
		let (analysis, _) = analyze(model);
		assert_eq!(opaque(&view(&analysis)), Count { draws: 1, triangles: 1200 });

		let mut model = ModelBuilder::new("Materials");
		grid(&mut model, 100, |index| PartSpec { material: if index % 2 == 0 { PLASTIC } else { WOOD }, size: Vec3::splat(3.0), ..Default::default() });
		assert_eq!(opaque(&view(&analyze(model).0)).draws, 2);

		// transparent copies are a batch of their own, however transparent
		let mut model = ModelBuilder::new("Transparent");
		grid(&mut model, 100, |index| PartSpec { transparency: if index % 2 == 0 { 0.0 } else { 0.1 + (index % 9) as f32 / 10.0 }, size: Vec3::splat(3.0), ..Default::default() });
		let view = view(&analyze(model).0);
		assert_eq!(opaque(&view).draws, 2);
		assert_eq!(view.visible.transparent_parts, 50);
	}

	#[test]
	fn shapes_are_batches_of_their_own() {
		let mut model = ModelBuilder::new("Shapes");
		grid(&mut model, 40, |index| PartSpec { shape: Some([1, 0, 2, 1][index % 4]), size: Vec3::splat(3.0), ..Default::default() });
		model.part(&PartSpec { class: "WedgePart", size: Vec3::splat(3.0), ..Default::default() });
		// Block, Ball, Cylinder, Wedge
		assert_eq!(opaque(&view(&analyze(model).0)), Count { draws: 4, triangles: 20 * 12 + 10 * 432 + 10 * 96 + 10 });
	}

	#[test]
	fn decals_on_balls_cylinders_and_heads_draw_their_shape() {
		// Studio 0.751 Scene Analysis, one Decal at a time: a block's face 2 triangles, a ball's one of its six
		// patches, a cylinder's end cap 24 and its side 12, a Head SpecialMesh's its whole mesh, even on an
		// invisible head.
		let count = |shape: Option<u32>, head: bool, transparency: f32, face: Option<u32>| {
			let mut model = ModelBuilder::new("Decal");
			let part = model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 2.0, 0.0)), size: Vec3::splat(4.0), shape, transparency, ..Default::default() });
			if head {
				model.child(part, InstanceBuilder::new("SpecialMesh").with_property("MeshType", Enum::from_u32(mesh_type::HEAD)));
			}
			if let Some(face) = face {
				model.child(part, InstanceBuilder::new("Decal").with_property("Texture", "rbxasset://textures/face.png").with_property("Face", Enum::from_u32(face)));
			}
			opaque(&view(&analyze(model).0))
		};
		// (PartType: 0 ball, 1 block, 2 cylinder; NormalId: 1 top, 3 left, 5 front)
		for (shape, head, face, triangles) in [(Some(1), false, 5, 2), (Some(0), false, 5, 72), (Some(2), false, 3, 24), (Some(2), false, 1, 12), (None, true, 5, 846)] {
			let (bare, faced) = (count(shape, head, 0.0, None), count(shape, head, 0.0, Some(face)));
			assert_eq!((faced.draws - bare.draws, faced.triangles - bare.triangles), (1, triangles), "shape {shape:?} head {head} face {face}");
		}
		assert_eq!(count(None, true, 1.0, Some(5)), Count { draws: 1, triangles: 846 });
	}

	#[test]
	fn decals_batch_by_texture_and_face() {
		let mut model = ModelBuilder::new("Decals");
		let parts = grid(&mut model, 20, |_| PartSpec { size: Vec3::splat(3.0), ..Default::default() });
		for (index, part) in parts.iter().enumerate() {
			let face = if index % 2 == 0 { 1 } else { 5 };
			model.child(*part, InstanceBuilder::new("Decal").with_property("Texture", "rbxasset://textures/face.png").with_property("Face", Enum::from_u32(face)));
		}
		let view = view(&analyze(model).0);
		// the blocks, then the decals on their top and front faces
		assert_eq!(opaque(&view).draws, 3);
		assert!(view.opportunities.iter().any(|opportunity| opportunity.kind == "decalFaces" && opportunity.saves.draws == 1));
	}

	#[test]
	fn forcefield_draws_each_part_twice() {
		let mut model = ModelBuilder::new("ForceField");
		for index in 0..4 {
			model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 2.0, index as f32 * 6.0)), size: Vec3::splat(3.0), material: FORCEFIELD, ..Default::default() });
		}
		// four depths from this camera: a pair of draws each
		assert_eq!(opaque(&view(&analyze(model).0)).draws, 8);
	}

	#[test]
	fn beams_draw_alone_even_when_they_show_nothing() {
		let mut model = ModelBuilder::new("Beams");
		let parts = grid(&mut model, 4, |_| PartSpec { transparency: 1.0, size: Vec3::ONE, ..Default::default() });
		for (index, part) in parts.iter().enumerate() {
			let a = model.child(*part, InstanceBuilder::new("Attachment").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(-3.0, 0.0, 0.0)))));
			let b = model.child(*part, InstanceBuilder::new("Attachment").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(3.0, 2.0, 0.0)))));
			let mut beam = InstanceBuilder::new("Beam").with_property("Attachment0", a).with_property("Attachment1", b).with_property("Segments", 10i32);
			if index == 0 {
				beam = beam.with_property("Transparency", NumberSequence { keypoints: vec![NumberSequenceKeypoint::new(0.0, 1.0, 0.0), NumberSequenceKeypoint::new(1.0, 1.0, 0.0)] });
			}
			model.child(*part, beam);
		}
		let view = view(&analyze(model).0);
		assert_eq!(view.passes.get(&Pass::Transparent).copied().unwrap_or_default(), Count { draws: 4, triangles: 80 });
		assert_eq!(view.visible.invisible_beams, 1);
		// the invisible parts holding them draw nothing
		assert_eq!(opaque(&view).draws, 0);
	}

	#[test]
	fn a_humanoid_model_draws_apart_from_the_world() {
		let mut model = ModelBuilder::new("World");
		grid(&mut model, 10, |_| PartSpec { size: Vec3::splat(3.0), ..Default::default() });
		let character = model.child(model.model, InstanceBuilder::new("Model").with_name("Npc"));
		model.child(character, InstanceBuilder::new("Humanoid"));
		for index in 0..10 {
			let spec = PartSpec { cframe: Affine3A::from_translation(Vec3::new(index as f32 * 6.0 - 27.0, 2.0, 30.0)), size: Vec3::splat(3.0), ..Default::default() };
			let part = model.part(&spec);
			model.dom.transfer_within(part, character);
		}
		let (analysis, _) = analyze(model);
		let view = view(&analysis);
		// the world's blocks, and the character's (the same blocks, its own cluster)
		assert_eq!(opaque(&view).draws, 2);
		assert_eq!(view.visible.characters, 1);
	}

	/// Whose character a part is, with each instance above the parts looked through once: a world of 1,000 parts has as many
	/// to look at as one of ten.
	#[test]
	fn a_models_humanoid_is_looked_for_once_however_many_parts_it_holds() {
		let mut model = ModelBuilder::new("World");
		let loose = grid(&mut model, 1000, |_| PartSpec::default());
		let npc = model.child(model.model, InstanceBuilder::new("Model").with_name("Npc"));
		model.child(npc, InstanceBuilder::new("Humanoid"));
		let tool = model.child(npc, InstanceBuilder::new("Model").with_name("Tool"));
		// (one that holds a Humanoid of its own, inside the other)
		let rider = model.child(tool, InstanceBuilder::new("Model").with_name("Rider"));
		model.child(rider, InstanceBuilder::new("Humanoid"));
		let mut under = |holder: Ref| {
			let part = model.part(&PartSpec::default());
			model.dom.transfer_within(part, holder);
			part
		};
		let held = [(under(npc), Some(npc)), (under(tool), Some(npc)), (under(rider), Some(rider)), (under(npc), Some(npc))];
		let on_part = (under(held[1].0), Some(npc));
		let world = model.model;
		let document = model.into_document();
		let mut models = HumanoidModels::default();
		for (part, expected) in loose.into_iter().map(|part| (part, None)).chain(held).chain([on_part]) {
			assert_eq!(models.of(&document, part), expected);
		}
		let above_world = std::iter::successors(document.dom.get_by_ref(world), |instance| document.dom.get_by_ref(instance.parent())).count();
		assert_eq!(models.0.len(), above_world + 4, "the world and what is above it, the three models and the part that holds one");
	}

	/// The view a client's of 1920 x 1080 has from the origin along -Z.
	fn view_north(analysis: &Analysis) -> ViewCost {
		let camera = crate::render::camera::CameraSpec::LookAt { eye: [0.0; 3], target: [0.0, 0.0, -1.0], fov: 70.0 }.place(None, 1920, 1080);
		analysis.view("north", &camera, 1920.0 / 1080.0, &CostOptions::default())
	}

	/// A rig of blocks 40 studs away behind a wall at 10, moved to the right, as client 0.751 drew it: a character comes out from
	/// behind the wall as a whole, the same blocks without a Humanoid one by one.
	#[test]
	fn a_character_behind_a_wall_hides_and_shows_as_a_whole() {
		let pieces = [(Vec3::new(2.0, 2.0, 1.0), Vec3::ZERO), (Vec3::ONE, Vec3::new(0.0, 1.5, 0.0)), (Vec3::new(1.0, 2.0, 1.0), Vec3::new(-1.5, 0.0, 0.0)), (Vec3::new(1.0, 2.0, 1.0), Vec3::new(1.5, 0.0, 0.0)), (Vec3::new(1.0, 2.0, 1.0), Vec3::new(-0.5, -2.0, 0.0)), (Vec3::new(1.0, 2.0, 1.0), Vec3::new(0.5, -2.0, 0.0))];
		for (humanoid, right, drawn) in [(true, 13.5, 0), (true, 14.0, 6), (false, 13.5, 0), (false, 14.0, 1), (false, 15.0, 3), (false, 17.0, 6)] {
			let mut model = ModelBuilder::new("World");
			model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 0.0, -10.0)), size: Vec3::new(8.0, 10.0, 0.2), ..Default::default() });
			let rig = model.child(model.model, InstanceBuilder::new("Model").with_name("Rig"));
			if humanoid {
				model.child(rig, InstanceBuilder::new("Humanoid"));
			}
			for (size, at) in pieces {
				let part = model.part(&PartSpec { cframe: Affine3A::from_translation(at + Vec3::new(right, 0.0, -40.0)), size, ..Default::default() });
				model.dom.transfer_within(part, rig);
			}
			assert_eq!(opaque(&view_north(&analyze(model).0)).triangles, 12 + 12 * drawn, "humanoid {humanoid}, {right} studs to the right");
		}
	}

	/// Bars behind a wall, as client 0.751 draws them: hidden by their own box, not the one around them in the world. The first
	/// passes the wall's edge by that one alone. The second lies beside the view, just past its right side, and is still in it by
	/// that one: nothing can hide it.
	#[test]
	fn a_turned_part_is_hidden_by_its_own_box() {
		let bar = |place: Vec3, turn: f32, length: f32| (Affine3A::from_rotation_translation(glam::Quat::from_rotation_y(turn.to_radians()), place), Vec3::new(length, 1.0, 1.0));
		for (wide, (cframe, size), drawn) in [
			(9.0, bar(Vec3::new(15.0, 0.0, -40.0), 63.43, 22.36), 0),
			(6.0, bar(Vec3::new(15.0, 0.0, -40.0), 63.43, 22.36), 12),
			(40.0, bar(Vec3::new(0.0, 0.0, -40.0), 38.77, 30.0), 0),
			(40.0, bar(Vec3::new(51.67, 0.0, -37.66), 38.77, 30.0), 12),
			(40.0, bar(Vec3::new(80.0, 0.0, -37.66), 38.77, 30.0), 0),
		] {
			let mut model = ModelBuilder::new("Wall");
			model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 0.0, -10.0)), size: Vec3::new(wide, 20.0, 0.2), ..Default::default() });
			model.part(&PartSpec { cframe, size, ..Default::default() });
			assert_eq!(opaque(&view_north(&analyze(model).0)).triangles, 12 + drawn, "a wall {wide} wide, a bar at {}", cframe.translation);
		}
	}

	/// How far past the view's right edge the middle of a part 100 studs away still drew in client 0.751: by the box of the mesh its
	/// SpecialMesh draws, whatever its own Size.
	#[test]
	fn a_part_leaves_the_view_with_the_mesh_it_draws() {
		let edge = 35f32.to_radians().tan() * 1920.0 / 1080.0 * 100.0;
		for (kind, size, scale, offset, reach) in [
			(mesh_type::BRICK, 1.0, Vec3::new(20.0, 1.0, 1.0), Vec3::ZERO, 10.6),
			(mesh_type::BRICK, 20.0, Vec3::splat(0.1), Vec3::ZERO, 2.25),
			(mesh_type::SPHERE, 1.0, Vec3::splat(20.0), Vec3::ZERO, 22.47),
			(mesh_type::BRICK, 1.0, Vec3::new(20.0, 1.0, 1.0), Vec3::new(-30.0, 0.0, 0.0), 40.6),
		] {
			for (past, draws) in [(-0.2, 1), (0.2, 0)] {
				let mut model = ModelBuilder::new("Mesh");
				let part = model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(edge + reach + past, 0.0, -100.0)), size: Vec3::splat(size), ..Default::default() });
				let mesh = InstanceBuilder::new("SpecialMesh").with_property("MeshType", Enum::from_u32(kind));
				let vector = |v: Vec3| rbx_dom_weak::types::Vector3::new(v.x, v.y, v.z);
				model.child(part, mesh.with_property("Scale", vector(scale)).with_property("Offset", vector(offset)));
				assert_eq!(opaque(&view_north(&analyze(model).0)).draws, draws, "mesh type {kind} of {scale} at {offset}, {past:+} from {reach} past the edge");
			}
		}
	}

	#[test]
	fn a_humanoid_model_fills_a_cluster_per_72_parts() {
		for (parts, draws) in [(72, 1), (73, 2), (145, 3)] {
			let mut model = ModelBuilder::new("World");
			let character = model.child(model.model, InstanceBuilder::new("Model").with_name("Npc"));
			model.child(character, InstanceBuilder::new("Humanoid"));
			for index in 0..parts {
				let position = Vec3::new((index % 15) as f32 * 2.0 - 14.0, 2.0, (index / 15) as f32 * 2.0 - 10.0);
				let part = model.part(&PartSpec { cframe: Affine3A::from_translation(position), size: Vec3::ONE, ..Default::default() });
				model.dom.transfer_within(part, character);
			}
			assert_eq!(opaque(&view(&analyze(model).0)).draws, draws, "{parts} parts");
		}
	}

	#[test]
	fn a_beams_box_reaches_half_its_curve_size() {
		// a beam 15 studs behind the camera: drawn once its box (world-aligned, so its corner reaches
		// 1.4 times as far along this view) comes past it
		for (curve, drawn) in [(18.0f32, 0), (24.0, 1)] {
			let mut model = ModelBuilder::new("Beam");
			let eye = Vec3::new(0.0, 60.0, 80.0);
			let behind = eye + eye.normalize() * 15.0;
			let holder = model.part(&PartSpec { cframe: Affine3A::from_translation(behind), transparency: 1.0, size: Vec3::ONE, ..Default::default() });
			let a = model.child(holder, InstanceBuilder::new("Attachment"));
			let b = model.child(holder, InstanceBuilder::new("Attachment").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::X))));
			let beam = InstanceBuilder::new("Beam").with_property("Attachment0", a).with_property("Attachment1", b).with_property("Width0", 0.0f32).with_property("Width1", 0.0f32).with_property("CurveSize0", curve).with_property("CurveSize1", -curve);
			model.child(holder, beam);
			let view = view(&analyze(model).0);
			assert_eq!(view.passes.get(&Pass::Transparent).copied().unwrap_or_default().draws, drawn, "CurveSize {curve}");
		}
	}

	/// Where a beam left the view, camera moved to its right, left and down at 200 studs from it: the far edge of its box on that
	/// side, past the view's (client 0.751, beam_bounds).
	#[test]
	fn a_beam_leaves_the_view_by_its_widest_width_or_curve() {
		let along = Vec3::new(20.0, 0.0, 0.0);
		let cases: [(&str, Vec3, [f32; 4], [f32; 3]); 9] = [
			("1 wide", along, [1.0, 1.0, 0.0, 0.0], [21.13, 1.09, 0.87]),
			("6 wide", along, [6.0, 6.0, 0.0, 0.0], [26.76, 6.72, 5.09]),
			("2 and 10 wide", along, [2.0, 10.0, 0.0, 0.0], [31.2, 11.23, 8.52]),
			("no width", along, [0.0; 4], [20.03, -0.02, 0.01]),
			("CurveSize0 8", along, [1.0, 1.0, 8.0, 0.0], [28.98, 9.01, 6.8]),
			("both CurveSizes -8", along, [1.0, 1.0, -8.0, -8.0], [21.13, 1.09, 0.87]),
			("both CurveSizes 20, 6 wide", along, [6.0, 6.0, 20.0, 20.0], [42.44, 22.48, 17.02]),
			("slanted, 6 wide", Vec3::new(20.0, 10.0, 0.0), [6.0, 6.0, 0.0, 0.0], [26.76, 6.72, 5.09]),
			("toward the eye, 6 wide", Vec3::new(0.0, 0.0, 20.0), [6.0, 6.0, 0.0, 0.0], [6.72, 6.72, 5.09]),
		];
		let (up, right) = (35f32.to_radians().tan(), 35f32.to_radians().tan() * 1920.0 / 1080.0);
		for (name, to, [width0, width1, curve0, curve1], edges) in cases {
			let mut model = ModelBuilder::new("Beam");
			let holder = model.part(&PartSpec { size: Vec3::splat(0.05), ..Default::default() });
			let a = model.child(holder, InstanceBuilder::new("Attachment"));
			let b = model.child(holder, InstanceBuilder::new("Attachment").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(to))));
			let beam = InstanceBuilder::new("Beam").with_property("Attachment0", a).with_property("Attachment1", b);
			model.child(holder, beam.with_property("Width0", width0).with_property("Width1", width1).with_property("CurveSize0", curve0).with_property("CurveSize1", curve1));
			let (low, high) = beam_box(&crate::scene::extract::extract(&model.into_document()).beams[0]);
			// (the view widens with the depth of the box's far side)
			let found = [high.x - right * low.z, -low.x - right * low.z, -low.y - up * low.z];
			assert!(found.iter().zip(edges).all(|(found, edge)| (found - edge).abs() < 0.05), "{name}: {found:?}, the client's {edges:?}");
		}
	}

	/// The UI pass of the BillboardGuis, SurfaceGuis and adornments under one part before the test camera.
	#[test]
	fn guis_draw_their_texture_runs() {
		use rbx_dom_weak::types::{UDim, UDim2};

		let size = UDim2::new(UDim::new(4.0, 0), UDim::new(2.0, 0));
		// (an object without a Size takes no room: at the canvas's corner nothing of it draws)
		let full = UDim2::new(UDim::new(1.0, 0), UDim::new(1.0, 0));
		let frame = || InstanceBuilder::new("Frame").with_property("BorderSizePixel", 0i32).with_property("Size", full);
		let image = |uri: &str| InstanceBuilder::new("ImageLabel").with_property("BackgroundTransparency", 1.0f32).with_property("Size", full).with_property("Image", rbx_dom_weak::types::ContentId::from(uri));
		let mut model = ModelBuilder::new("Guis");
		let part = model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 2.0, 0.0)), size: Vec3::splat(4.0), transparency: 1.0, ..Default::default() });
		// ten frames: one draw of twenty triangles
		let gui = model.child(part, InstanceBuilder::new("BillboardGui").with_property("Size", size));
		for _ in 0..10 {
			model.child(gui, frame());
		}
		// a frame, then ten glyphs (a space has none): two
		let gui = model.child(part, InstanceBuilder::new("BillboardGui").with_property("Size", size));
		model.child(gui, frame());
		model.child(gui, InstanceBuilder::new("TextLabel").with_property("BackgroundTransparency", 1.0f32).with_property("Size", full).with_property("Text", "Hello World"));
		// three images of one picture in one draw, another after them in its own
		let gui = model.child(part, InstanceBuilder::new("BillboardGui").with_property("Size", size));
		for uri in ["rbxasset://textures/a.png", "rbxasset://textures/a.png", "rbxasset://textures/a.png", "rbxasset://textures/b.png"] {
			model.child(gui, image(uri));
		}
		// a SurfaceGui draws from its face's side only: Back (+Z) faces the camera, Front does not
		for face in [2, 5] {
			let gui = model.child(part, InstanceBuilder::new("SurfaceGui").with_property("Face", Enum::from_u32(face)));
			model.child(gui, frame());
		}
		model.child(part, InstanceBuilder::new("BoxHandleAdornment"));
		model.child(part, InstanceBuilder::new("SphereHandleAdornment"));
		let view = view(&analyze(model).0);
		assert_eq!(view.passes.get(&Pass::Ui).copied().unwrap_or_default(), Count { draws: 1 + 2 + 2 + 1 + 1 + 1, triangles: 20 + 22 + 8 + 2 + 12 + 324 });
		assert_eq!(view.visible.billboards, 3);
	}

	#[test]
	fn gui_borders_strokes_and_canvas_groups_draw_as_studio_counts_them() {
		use rbx_dom_weak::types::{UDim, UDim2};

		let size = UDim2::new(UDim::new(4.0, 0), UDim::new(2.0, 0));
		// (an object without a Size takes no room: at the canvas's corner nothing of it draws)
		let full = UDim2::new(UDim::new(1.0, 0), UDim::new(1.0, 0));
		let label = |text: &str| InstanceBuilder::new("TextLabel").with_property("BackgroundTransparency", 1.0f32).with_property("Size", full).with_property("Text", text);
		let frame = || InstanceBuilder::new("Frame").with_property("BorderSizePixel", 0i32).with_property("Size", full);
		let mut model = ModelBuilder::new("Guis");
		let part = model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 2.0, 0.0)), size: Vec3::splat(4.0), transparency: 1.0, ..Default::default() });
		let billboard = |model: &mut ModelBuilder| model.child(part, InstanceBuilder::new("BillboardGui").with_property("Size", size));
		// a frame's default border: five quads
		let gui = billboard(&mut model);
		model.child(gui, InstanceBuilder::new("Frame").with_property("Size", full));
		// two labels, their glyphs in one draw, stroked text five quads a glyph
		let gui = billboard(&mut model);
		model.child(gui, label("ab"));
		model.child(gui, label("cd").with_property("TextStrokeTransparency", 0.0f32));
		// a UIStroke draws the glyphs again, or round a frame, thin as this, four quads
		let gui = billboard(&mut model);
		let text = model.child(gui, label("ab"));
		model.child(text, InstanceBuilder::new("UIStroke"));
		let gui = billboard(&mut model);
		let outlined = model.child(gui, frame());
		model.child(outlined, InstanceBuilder::new("UIStroke"));
		// a CanvasGroup: its content, then one quad
		let gui = billboard(&mut model);
		let group = model.child(gui, InstanceBuilder::new("CanvasGroup").with_property("BorderSizePixel", 0i32).with_property("Size", full));
		model.child(group, frame());
		model.child(group, label("ab"));
		// a cylinder with an inner radius draws nothing
		model.child(part, InstanceBuilder::new("CylinderHandleAdornment").with_property("InnerRadius", 1.0f32));
		let view = view(&analyze(model).0);
		assert_eq!(view.passes.get(&Pass::Ui).copied().unwrap_or_default(), Count { draws: 1 + 1 + 2 + 2 + 3, triangles: 10 + 24 + 8 + 10 + 8 });
	}

	#[test]
	fn name_tags_draw_ten_triangles_a_glyph_and_a_shown_health_bar_one_draw_more() {
		let mut model = ModelBuilder::new("World");
		let character = model.child(model.model, InstanceBuilder::new("Model").with_name("Npc"));
		model.child(character, InstanceBuilder::new("Humanoid").with_property("Health", 50.0f32));
		let head = model.part(&PartSpec { name: "Head".into(), cframe: Affine3A::from_translation(Vec3::new(0.0, 12.0, 16.0)), size: Vec3::ONE, ..Default::default() });
		model.dom.transfer_within(head, character);
		let view = view(&analyze(model).0);
		assert_eq!(view.passes.get(&Pass::Ui).copied().unwrap_or_default(), Count { draws: 2, triangles: 3 * 10 + 16 });
	}

	#[test]
	fn a_recordings_local_character_shows_no_name_tag_of_its_own() {
		let mut model = ModelBuilder::new("World");
		let mut rig = |x: f32| {
			let character = model.child(model.model, InstanceBuilder::new("Model").with_name("Rig"));
			model.child(character, InstanceBuilder::new("Humanoid"));
			let head = model.part(&PartSpec { name: "Head".into(), cframe: Affine3A::from_translation(Vec3::new(x, 12.0, 16.0)), size: Vec3::ONE, ..Default::default() });
			model.dom.transfer_within(head, character);
			character
		};
		let local = rig(-4.0);
		rig(4.0);
		let root = model.dom.root_ref();
		let players = model.dom.insert(root, InstanceBuilder::new("Players"));
		model.dom.insert(players, InstanceBuilder::new("Player").with_property("Character", local));
		let view = view(&analyze(model).0);
		assert_eq!(view.passes.get(&Pass::Ui).copied().unwrap_or_default(), Count { draws: 1, triangles: 3 * 10 });
	}

	/// The ScreenGuis of the PlayerGui draw in UI2D, outside the total; an object with no room draws nothing.
	#[test]
	fn screen_guis_draw_apart_from_the_scene() {
		use rbx_dom_weak::types::{UDim, UDim2};

		let sized = |x: i32, y: i32| UDim2::new(UDim::new(0.0, x), UDim::new(0.0, y));
		let mut model = ModelBuilder::new("World");
		let player_gui = model.child(model.model, InstanceBuilder::new("PlayerGui"));
		let gui = model.child(player_gui, InstanceBuilder::new("ScreenGui"));
		model.child(gui, InstanceBuilder::new("Frame").with_property("BorderSizePixel", 0i32).with_property("Size", sized(100, 40)));
		// parked at size 0 to preload its image
		model.child(gui, InstanceBuilder::new("ImageLabel").with_property("Size", sized(0, 0)).with_property("Image", rbx_dom_weak::types::ContentId::from("rbxasset://textures/a.png")));
		model.child(gui, InstanceBuilder::new("TextLabel").with_property("BackgroundTransparency", 1.0f32).with_property("Size", sized(100, 40)).with_property("Text", "Hi there"));
		let shown = view(&analyze(model).0);
		assert_eq!(shown.passes.get(&Pass::Ui2d).copied(), Some(Count { draws: 2, triangles: 2 + 7 * 2 }));
		assert_eq!(shown.total, view(&analyze(ModelBuilder::new("World")).0).total);
	}

	/// Studio 0.751, one case at a time: screen GUIs join runs across ScreenGuis in DisplayOrder, end them round a
	/// gradient's object and a clipping frame's content, and draw a text's contextual stroke once with its text.
	#[test]
	fn screen_guis_share_and_end_their_runs() {
		use rbx_dom_weak::types::{UDim, UDim2};

		let sized = |x: i32, y: i32| UDim2::new(UDim::new(0.0, x), UDim::new(0.0, y));
		let frame = move || InstanceBuilder::new("Frame").with_property("BorderSizePixel", 0i32).with_property("Size", sized(60, 40));
		let label = move || InstanceBuilder::new("TextLabel").with_property("BackgroundTransparency", 1.0f32).with_property("Size", sized(100, 40)).with_property("Text", "Hi there");
		let shown = |build: &dyn Fn(&mut ModelBuilder, Ref)| {
			let mut model = ModelBuilder::new("World");
			let player_gui = model.child(model.model, InstanceBuilder::new("PlayerGui"));
			build(&mut model, player_gui);
			view(&analyze(model).0).passes.get(&Pass::Ui2d).copied().unwrap_or_default()
		};
		// two ScreenGuis of frames: one draw
		let two = shown(&|model: &mut ModelBuilder, player_gui: Ref| {
			for order in [5, 0] {
				let gui = model.child(player_gui, InstanceBuilder::new("ScreenGui").with_property("DisplayOrder", order));
				model.child(gui, frame());
			}
		});
		assert_eq!(two, Count { draws: 1, triangles: 4 });
		// text with a contextual UIStroke: the glyphs twice in one draw, however many strokes
		let stroked = shown(&|model: &mut ModelBuilder, player_gui: Ref| {
			let gui = model.child(player_gui, InstanceBuilder::new("ScreenGui"));
			let text = model.child(gui, label());
			model.child(text, InstanceBuilder::new("UIStroke"));
			model.child(text, InstanceBuilder::new("UIStroke").with_property("Thickness", 4.0f32));
		});
		assert_eq!(stroked, Count { draws: 1, triangles: 4 * 7 });
		// a gradient's frame and a clipping frame's content each draw apart from the frames round them
		for clips in [false, true] {
			let apart = shown(&|model: &mut ModelBuilder, player_gui: Ref| {
				let gui = model.child(player_gui, InstanceBuilder::new("ScreenGui"));
				model.child(gui, frame());
				if clips {
					let window = model.child(gui, frame().with_property("BackgroundTransparency", 1.0f32).with_property("ClipsDescendants", true));
					model.child(window, frame());
				} else {
					let shaded = model.child(gui, frame());
					model.child(shaded, InstanceBuilder::new("UIGradient"));
				}
				model.child(gui, frame());
			});
			assert_eq!(apart, Count { draws: 3, triangles: 6 }, "clips {clips}");
		}
	}

	/// Client 0.751, one case at a time: the draws and quads of turned and rounded objects and of strokes by their joins.
	#[test]
	fn turned_and_rounded_gui_objects_and_strokes_draw_the_quads_roblox_gives_them() {
		use rbx_dom_weak::types::{UDim, UDim2};

		let frame = |side: i32, rotation: f32| {
			InstanceBuilder::new("Frame").with_property("BorderSizePixel", 0i32).with_property("Size", UDim2::new(UDim::new(0.0, side), UDim::new(0.0, side))).with_property("Rotation", rotation)
		};
		let image = |rotation: f32| {
			let label = InstanceBuilder::new("ImageLabel").with_property("Size", UDim2::new(UDim::new(0.0, 60), UDim::new(0.0, 60)));
			label.with_property("BackgroundTransparency", 1.0f32).with_property("Image", rbx_dom_weak::types::ContentId::from("rbxasset://textures/a.png")).with_property("Rotation", rotation)
		};
		let rounded = |object: InstanceBuilder, radius: i32| object.with_child(InstanceBuilder::new("UICorner").with_property("CornerRadius", UDim::new(0.0, radius)));
		let stroked = |object: InstanceBuilder, thickness: f32, join: u32| object.with_child(InstanceBuilder::new("UIStroke").with_property("Thickness", thickness).with_property("LineJoinMode", Enum::from_u32(join)));
		let shown = |objects: Vec<InstanceBuilder>| {
			let mut model = ModelBuilder::new("World");
			let player_gui = model.child(model.model, InstanceBuilder::new("PlayerGui"));
			model.child(player_gui, InstanceBuilder::new("ScreenGui").with_children(objects));
			let count = view(&analyze(model).0).passes.get(&Pass::Ui2d).copied().unwrap_or_default();
			(count.draws, count.triangles / 2)
		};
		assert_eq!([0.1, 0.2, 30.0, 89.8, 90.0, 180.0].map(|turn| shown(vec![image(turn)])), [(1, 1), (1, 5), (1, 5), (1, 5), (1, 1), (1, 1)]);
		assert_eq!(shown(vec![frame(200, 30.0).with_child(image(0.0)).with_child(image(-30.0))]), (2, 5 + 5 + 1), "turned by their parent, and back");
		assert_eq!(shown(vec![rounded(frame(60, 30.0), 8)]), (1, 1), "rounded corners");
		assert_eq!(shown(vec![frame(60, 30.0).with_child(InstanceBuilder::new("UIGradient"))]), (1, 1), "a gradient");
		assert_eq!([1.0, 3.0].map(|thickness| shown(vec![stroked(frame(60, 0.0), thickness, 0)])), [(2, 1 + 4), (2, 1 + 8)]);
		assert_eq!([1, 2].map(|join| shown(vec![stroked(frame(60, 0.0), 3.0, join), stroked(frame(60, 0.0), 3.0, join)])), [(1, 10), (1, 10)], "Bevel and Miter");
		assert_eq!(shown(vec![stroked(rounded(frame(60, 0.0), 8), 1.0, 2)]), (2, 1 + 8), "round corners' stroke");
		assert_eq!(shown(vec![rounded(frame(60, 0.0), 8), rounded(frame(60, 0.0), 8)]), (1, 2));
		assert_eq!(shown(vec![rounded(frame(60, 0.0), 8), rounded(frame(60, 0.0), 9), rounded(frame(90, 0.0), 9)]), (3, 3), "other radii and sizes");
		let scrolling = |canvas: [f32; 2]| {
			let size = UDim2::new(UDim::new(0.0, 60), UDim::new(0.0, 60));
			let scale = UDim2::new(UDim::new(canvas[0], 0), UDim::new(canvas[1], 0));
			InstanceBuilder::new("ScrollingFrame").with_property("BorderSizePixel", 0i32).with_property("Size", size).with_property("CanvasSize", scale)
		};
		assert_eq!([[0.0, 2.0], [2.0, 0.0], [2.0, 2.0], [1.0, 1.0]].map(|canvas| shown(vec![scrolling(canvas)])), [(4, 4), (4, 4), (7, 7), (1, 1)], "a bar for each way the canvas outgrows the window");
		assert_eq!(shown(vec![scrolling([0.0, 2.0]).with_property("ScrollBarThickness", 0i32)]), (1, 1));
		assert_eq!(shown(vec![scrolling([0.0, 2.0]).with_property("ScrollingEnabled", false)]), (1, 1));
		assert_eq!(shown(vec![scrolling([2.0, 2.0]).with_property("ScrollingDirection", Enum::from_u32(2))]), (4, 4), "down only");
	}

	/// A point `ahead` studs along the test view's look (behind the camera when negative), `aside` studs east.
	fn along(ahead: f32, aside: f32) -> Vec3 {
		let eye = Vec3::new(0.0, 60.0, 80.0);
		eye - eye.normalize() * ahead + Vec3::X * aside
	}

	/// An emitter of `rate` particles a second living 2 s under `holder`, sent out its back face (+Z) at `speed`
	/// (0: they stay where they appear).
	fn particle_emitter(model: &mut ModelBuilder, holder: Ref, rate: f32, speed: f32) {
		let emitter = InstanceBuilder::new("ParticleEmitter")
			.with_property("Rate", rate)
			.with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(2.0, 2.0))
			.with_property("Speed", rbx_dom_weak::types::NumberRange::new(speed, speed))
			.with_property("EmissionDirection", Enum::from_u32(2));
		model.child(holder, emitter);
	}

	/// Where one emitter at a time, 200 studs before the camera, left the view in client 0.751: how far past the view's left, right,
	/// lower and upper edge its middle stood, in studs.
	#[test]
	fn an_emitter_leaves_the_view_by_the_box_roblox_gives_it() {
		use crate::scene::particles::ParticleEmitter;
		fn flat(size: f32) -> crate::scene::particles::NumberKeys {
			vec![(0.0, size, 0.0), (1.0, size, 0.0)]
		}
		let quarter = Affine3A::from_rotation_z(45f32.to_radians());
		// (its name, whether the part is turned 45 degrees, what it sets, how far past each edge it left)
		type Case = (&'static str, bool, fn(&mut ParticleEmitter), [f32; 4]);
		let cases: [Case; 15] = [
			("size 0.2", false, |e| e.size_keys = flat(0.2), [2.28, 2.28, 1.73, 1.73]),
			("size 5", false, |e| e.size_keys = flat(5.0), [11.31, 11.31, 8.52, 8.52]),
			("an envelope of 1", false, |e| e.size_keys = vec![(0.0, 1.0, 1.0), (1.0, 1.0, 1.0)], [4.58, 4.58, 3.44, 3.44]),
			("in a part turned 45 degrees", true, |e| e.size = Vec3::new(20.0, 4.0, 6.0), [14.88, 14.88, 12.67, 12.67]),
			("speed 10", false, |e| e.speed = (10.0, 10.0), [2.28, 22.32, 1.73, 1.73]),
			("speed 1, size 4", false, |e| (e.speed, e.size_keys) = ((1.0, 1.0), flat(4.0)), [8.62, 11.07, 6.87, 6.87]),
			("speed -10 to -5", false, |e| e.speed = (-10.0, -5.0), [12.26, 2.28, 1.73, 1.73]),
			("spread 45", false, |e| (e.speed, e.spread_angle) = ((10.0, 10.0), glam::Vec2::splat(45.0)), [19.87, 39.91, 25.79, 25.79]),
			("spread 45, turned 45 degrees", true, |e| (e.speed, e.spread_angle) = ((10.0, 10.0), glam::Vec2::splat(45.0)), [30.32, 44.50, 22.03, 36.20]),
			("spread 45, size 4", false, |e| (e.speed, e.spread_angle, e.size_keys) = ((10.0, 10.0), glam::Vec2::splat(45.0), flat(4.0)), [24.62, 46.64, 30.86, 30.86]),
			("spread 120", false, |e| (e.speed, e.spread_angle) = ((10.0, 10.0), glam::Vec2::splat(120.0)), [33.89, 43.87, 31.19, 31.19]),
			("spread -15 and 1000", false, |e| (e.speed, e.spread_angle) = ((10.0, 10.0), glam::Vec2::new(-15.0, 1000.0)), [42.13, 46.80, 20.71, 20.71]),
			("speed 10, held back 10", false, |e| (e.speed, e.acceleration) = ((10.0, 10.0), Vec3::new(-10.0, 0.0, 0.0)), [2.28, 7.11, 1.73, 1.73]),
			("speed 20, drag 5, up 10", false, |e| (e.speed, e.drag, e.acceleration) = ((20.0, 20.0), 5.0, Vec3::new(0.0, 10.0, 0.0)), [2.28, 12.98, 1.73, 7.72]),
			("pulled 10 to the right, turned 45 degrees", true, |e| e.acceleration = Vec3::new(10.0, 0.0, 0.0), [2.68, 22.72, 12.14, 12.14]),
		];
		let mut model = ModelBuilder::new("Emitter");
		let part = model.part(&PartSpec { size: Vec3::splat(0.05), ..Default::default() });
		particle_emitter(&mut model, part, 30.0, 0.0);
		let plain = crate::scene::extract::extract(&model.into_document()).particles[0].clone();
		let (up, right) = (35f32.to_radians().tan(), 35f32.to_radians().tan() * 1920.0 / 1080.0);
		for (name, turned, set, edges) in cases {
			let mut emitter = ParticleEmitter { emission_direction: 0, size_keys: flat(1.0), ..plain.clone() };
			set(&mut emitter);
			emitter.cframe = if turned { quarter } else { Affine3A::IDENTITY };
			let (low, high) = emitter.way().bounds(&emitter.cframe, emitter.size);
			// (the view widens with the depth of the box's far side)
			let found = [-low.x - right * low.z, high.x - right * low.z, -low.y - up * low.z, high.y - up * low.z];
			assert!(found.iter().zip(edges).all(|(found, edge)| (found - edge).abs() < 0.1), "{name}: {found:?}, the client's {edges:?}");
		}
	}

	/// Emitters of a map with LockedToPart whose Acceleration, by the world's axes, would put them in or out of the view the other way:
	/// whether client 0.751 took their particles in. Each part's up axis leans 80 degrees to a side, its particles fly out below it.
	#[test]
	fn a_locked_emitters_box_lies_along_its_own_axes() {
		let mut model = ModelBuilder::new("Emitter");
		let part = model.part(&PartSpec { size: Vec3::new(2.38, 0.41, 5.35), ..Default::default() });
		particle_emitter(&mut model, part, 25.0, 0.0);
		let plain = crate::scene::extract::extract(&model.into_document()).particles[0].clone();
		let specks = crate::scene::particles::ParticleEmitter { emission_direction: 4, locked_to_part: true, speed: (15.52, 20.69), lifetime: (2.0, 2.5), drag: 5.0, acceleration: Vec3::new(0.0, 20.69, 0.0), size_keys: vec![(0.0, 0.724, 0.18), (1.0, 0.0, 0.0)], ..plain };
		let lean = |to: f32| Affine3A::from_cols(glam::Vec3A::X * -to, glam::Vec3A::new(0.0, 0.1737, 0.9848 * to), glam::Vec3A::new(0.0, 0.9848, -0.1737 * to), glam::Vec3A::ZERO);
		let (north, east, south, west) = (Vec3::NEG_Z, Vec3::X, Vec3::Z, Vec3::NEG_X);
		// (where it stands, which way its up axis leans along Z, the camera's place and way, whether its particles counted)
		for (at, leans, eye, way, counted) in [
			(Vec3::new(-13.64, 37.87, -110.52), -1.0, Vec3::new(100.32, 64.88, -26.24), north, true),
			(Vec3::new(-14.19, 37.87, 55.95), 1.0, Vec3::new(100.32, 64.88, -26.24), south, true),
			(Vec3::new(71.31, 37.87, 55.95), 1.0, Vec3::new(30.87, 65.3, 31.86), south, true),
			(Vec3::new(42.81, 37.87, 55.95), 1.0, Vec3::new(30.87, 65.3, 31.86), east, false),
			(Vec3::new(14.31, 37.87, 55.95), 1.0, Vec3::new(30.87, 65.3, 31.86), west, false),
			(Vec3::new(-70.64, 37.87, -110.52), -1.0, Vec3::new(30.87, 65.3, 31.86), west, false),
			(Vec3::new(14.86, 37.87, -110.52), -1.0, Vec3::new(-34.01, 72.85, -31.05), east, false),
		] {
			let target = eye + way * 0.996_8 + Vec3::NEG_Y * 0.079_7;
			let camera = crate::render::camera::CameraSpec::LookAt { eye: eye.to_array(), target: target.to_array(), fov: 70.0 }.place(None, 1920, 1080);
			let bounds = specks.way().bounds(&Affine3A { translation: at.into(), ..lean(leans) }, specks.size);
			assert_eq!(Culler::new(&camera, 1920.0 / 1080.0).in_frustum(bounds), counted, "at {at} from {eye} looking {way}");
		}
	}

	#[test]
	fn an_atmosphere_takes_the_skys_place() {
		for (atmosphere, sky_draws) in [(false, true), (true, false)] {
			let mut dom = rbx_dom_weak::WeakDom::new(InstanceBuilder::new("DataModel"));
			let root = dom.root_ref();
			dom.insert(root, InstanceBuilder::new("Workspace").with_child(InstanceBuilder::new("Part")));
			let lighting = dom.insert(root, InstanceBuilder::new("Lighting"));
			if atmosphere {
				dom.insert(lighting, InstanceBuilder::new("Atmosphere").with_property("Density", 0.0f32));
			}
			let document = crate::scene::load::Document::new(dom);
			let scene = crate::scene::extract::extract(&document);
			let state = std::env::temp_dir().join(format!("r-object-cost-test-{}", std::process::id()));
			let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&state) });
			let view = view(&Analysis::new(&scene, &document, &assets, &CostOptions::default()));
			assert_eq!(view.passes.get(&Pass::Sky).is_some_and(|sky| sky.draws > 0), sky_draws, "atmosphere {atmosphere}");
		}
	}

	/// What a camera at `eye` looking along -Z counts of `parts` in a Workspace with `effects` in its Lighting.
	fn seen_from(eye: Vec3, parts: Vec<InstanceBuilder>, effects: Vec<InstanceBuilder>) -> ViewCost {
		let mut dom = rbx_dom_weak::WeakDom::new(InstanceBuilder::new("DataModel"));
		let root = dom.root_ref();
		dom.insert(root, InstanceBuilder::new("Workspace").with_children(parts));
		// (Unified: Glass draws twice at any quality)
		dom.insert(root, InstanceBuilder::new("Lighting").with_property("Technology", rbx_dom_weak::types::Enum::from_u32(5)).with_children(effects));
		let document = crate::scene::load::Document::new(dom);
		let scene = crate::scene::extract::extract(&document);
		let state = std::env::temp_dir().join(format!("r-object-cost-test-{}", std::process::id()));
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(state) });
		let camera = crate::render::camera::CameraSpec::LookAt { eye: eye.to_array(), target: (eye - Vec3::Z).to_array(), fov: 70.0 }.place(None, 1920, 1080);
		Analysis::new(&scene, &document, &assets, &CostOptions::default()).view("test", &camera, 1920.0 / 1080.0, &CostOptions::default())
	}

	fn block_at(size: Vec3, position: Vec3, transparency: f32) -> InstanceBuilder {
		InstanceBuilder::new("Part")
			.with_property("Size", rbx_dom_weak::types::Vector3::new(size.x, size.y, size.z))
			.with_property("Transparency", transparency)
			.with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(position)))
	}

	fn wedge_at(position: Vec3, transparency: f32) -> InstanceBuilder {
		block_at(Vec3::splat(3.0), position, transparency).with_property("Shape", rbx_dom_weak::types::Enum::from_u32(3))
	}

	fn billboard_at(position: Vec3, on_top: bool) -> InstanceBuilder {
		let frame = InstanceBuilder::new("Frame")
			.with_property("Size", rbx_dom_weak::types::UDim2::new(rbx_dom_weak::types::UDim::new(1.0, 0), rbx_dom_weak::types::UDim::new(1.0, 0)))
			.with_property("BorderSizePixel", 0i32);
		let gui = InstanceBuilder::new("BillboardGui")
			.with_property("Size", rbx_dom_weak::types::UDim2::new(rbx_dom_weak::types::UDim::new(3.0, 0), rbx_dom_weak::types::UDim::new(3.0, 0)))
			.with_property("AlwaysOnTop", on_top)
			.with_child(frame);
		block_at(Vec3::ONE, position, 1.0).with_child(gui)
	}

	/// Client 0.751: a wall that hides a part hides neither a BillboardGui nor a SurfaceGui behind it.
	#[test]
	fn no_wall_hides_a_gui() {
		let seen = |parts: Vec<InstanceBuilder>| {
			let view = seen_from(Vec3::ZERO, parts, Vec::new());
			[Pass::Opaque, Pass::Ui].map(|pass| view.passes.get(&pass).map_or((0, 0), |count| (count.draws, count.triangles)))
		};
		let far = Vec3::new(0.0, 0.0, -20.0);
		let sign = || {
			let sides = |scale: f32| rbx_dom_weak::types::UDim2::new(rbx_dom_weak::types::UDim::new(scale, 0), rbx_dom_weak::types::UDim::new(scale, 0));
			let frame = InstanceBuilder::new("Frame").with_property("Size", sides(1.0)).with_property("BorderSizePixel", 0i32);
			// (Enum.NormalId.Back, the face towards the camera)
			block_at(Vec3::ONE, far, 1.0).with_child(InstanceBuilder::new("SurfaceGui").with_property("Face", rbx_dom_weak::types::Enum::from_u32(2)).with_child(frame))
		};
		let wall = || block_at(Vec3::new(60.0, 40.0, 0.5), Vec3::new(0.0, 0.0, -10.0), 0.0);
		assert_eq!(seen(vec![wall(), block_at(Vec3::ONE, far, 0.0)]), [(1, 12), (0, 0)], "the wall hides a block");
		assert_eq!(seen(vec![wall(), billboard_at(far, false)]), [(1, 12), (1, 2)], "not a billboard");
		assert_eq!(seen(vec![wall(), sign()]), [(1, 12), (1, 2)], "nor a sign");
	}

	#[test]
	fn see_through_things_out_of_view_part_a_run_while_their_cell_is_in_view() {
		// eight cards 20 to 34 studs ahead, in the cell of the world from X 0 to 128 and Z -128 to 0
		let eye = Vec3::new(64.0, 32.0, 0.0);
		let cards = |more: Vec<InstanceBuilder>| {
			let mut parts: Vec<InstanceBuilder> = (0..8).map(|i| block_at(Vec3::new(3.0, 3.0, 0.2), eye + Vec3::new((i as f32 - 4.0) * 2.0, 0.0, -20.0 - 2.0 * i as f32), 0.5)).collect();
			parts.extend(more);
			opaque(&seen_from(eye, parts, Vec::new())).draws
		};
		let ahead = |side: f32, depth: f32| eye + Vec3::new(side, 0.0, -depth);
		assert_eq!(cards(vec![]), 1);
		assert_eq!(cards(vec![wedge_at(ahead(20.0, 27.0), 0.5)]), 3, "one in view among them");
		assert_eq!(cards(vec![wedge_at(ahead(50.0, 27.0), 0.5)]), 2, "out of view, in their cell");
		assert_eq!(cards(vec![wedge_at(ahead(70.0, 27.0), 0.5)]), 1, "out of view, alone in the next cell");
		assert_eq!(cards(vec![wedge_at(ahead(70.0, 27.0), 0.5), block_at(Vec3::ONE, ahead(66.0, 100.0), 1.0)]), 2, "with an invisible part of that cell in view");
		assert_eq!(cards(vec![wedge_at(ahead(56.0, 40.0), 0.5)]), 1, "out of view, behind them all");
		let wall = block_at(Vec3::new(24.0, 24.0, 0.5), ahead(20.0, 12.0), 0.0);
		assert_eq!(cards(vec![wedge_at(ahead(30.0, 27.0), 0.5), wall]), 1 + 2, "hidden behind a wall");
		// what is not in their list
		let glass = |side: f32| wedge_at(ahead(side, 27.0), 0.5).with_property("Material", rbx_dom_weak::types::Enum::from_u32(GLASS));
		assert_eq!([cards(vec![glass(20.0)]), cards(vec![glass(50.0)])], [1 + 2, 1], "refracting Glass");
		let character = InstanceBuilder::new("Model").with_children([InstanceBuilder::new("Humanoid"), wedge_at(ahead(20.0, 27.0), 0.5).with_name("HumanoidRootPart")]);
		assert_eq!(cards(vec![character]), 1, "a character's see-through part");
		assert_eq!([cards(vec![billboard_at(ahead(20.0, 27.0), false)]), cards(vec![billboard_at(ahead(20.0, 27.0), true)])], [2, 1], "a billboard, and one on top of everything");
	}

	#[test]
	fn a_far_blur_draws_see_through_things_by_where_they_lie_in_it() {
		// in focus to 30 studs
		let field = |far: f32| {
			vec![
				InstanceBuilder::new("DepthOfFieldEffect")
					.with_property("FocusDistance", 20.0f32)
					.with_property("InFocusRadius", 10.0f32)
					.with_property("FarIntensity", far)
					.with_property("NearIntensity", 0.75f32),
			]
		};
		let drawn = |size: Vec3, transparency: f32, ahead: f32, far: f32| opaque(&seen_from(Vec3::ZERO, vec![block_at(size, Vec3::new(0.0, 0.0, -ahead), transparency)], field(far)));
		let (once, twice) = (Count { draws: 1, triangles: 12 }, Count { draws: 2, triangles: 24 });
		// (client 0.751: a 2-stud block drew twice from 28.27 to 199.31 studs)
		let cube = Vec3::splat(2.0);
		assert_eq!([28.2, 28.35, 199.2, 199.45].map(|ahead| drawn(cube, 0.5, ahead, 0.2)), [once, twice, twice, once]);
		assert_eq!(drawn(cube, 0.5, 60.0, 0.0), once, "no far blur");
		assert_eq!(drawn(cube, 0.0, 60.0, 0.2), once, "opaque");
		// one that reaches farther around its middle than a third of the focus draws twice wherever it stands
		assert_eq!([13.9, 14.2].map(|side| drawn(Vec3::new(side, side, 1.0), 0.5, 5.0, 0.2)), [once, twice]);
		let glass = block_at(cube, Vec3::new(0.0, 0.0, -60.0), 0.5).with_property("Material", rbx_dom_weak::types::Enum::from_u32(GLASS));
		assert_eq!(opaque(&seen_from(Vec3::ZERO, vec![glass], field(0.2))), twice, "refracting Glass draws twice as ever");
		let gui = seen_from(Vec3::ZERO, vec![billboard_at(Vec3::new(0.0, 0.0, -60.0), false)], field(0.2));
		assert_eq!(gui.passes.get(&Pass::Ui).copied().unwrap_or_default(), Count { draws: 2, triangles: 4 });
		// the two lists batch apart: cards in focus and cards where the blur is whole share no draw, and each draws once
		let cards = |depths: &[f32]| {
			let parts = depths.iter().flat_map(|&depth| (0..8).map(move |i| block_at(Vec3::new(3.0, 3.0, 0.2), Vec3::new((i as f32 - 4.0) * 0.5, 0.0, -depth - i as f32 * 0.5), 0.5)));
			opaque(&seen_from(Vec3::ZERO, parts.collect(), field(0.2)))
		};
		assert_eq!(cards(&[15.0]), Count { draws: 1, triangles: 96 });
		assert_eq!(cards(&[15.0, 210.0]), Count { draws: 2, triangles: 192 });
		assert_eq!(cards(&[15.0, 100.0, 210.0]), Count { draws: 2, triangles: 384 });
	}

	/// 300 particles standing on a part 40 studs wide and deep drew twice from 28.2 studs before the focus ends in client 0.751: from the
	/// corner of the box round them, farther than any of them stands from the part's middle.
	#[test]
	fn an_emitter_reaches_to_the_corner_of_its_particles_box_under_a_far_blur() {
		let twice = |ahead: f32| {
			let emitter = InstanceBuilder::new("ParticleEmitter")
				.with_property("Rate", 300f32)
				.with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(1.0, 1.0))
				.with_property("Speed", rbx_dom_weak::types::NumberRange::new(0.0, 0.0));
			let field = InstanceBuilder::new("DepthOfFieldEffect").with_property("FocusDistance", 100f32).with_property("InFocusRadius", 0f32).with_property("FarIntensity", 0.5f32);
			let plate = block_at(Vec3::new(40.0, 0.2, 40.0), Vec3::new(0.0, 0.0, -ahead), 1.0).with_child(emitter);
			seen_from(Vec3::ZERO, vec![plate], vec![field]).passes.get(&Pass::Transparent).copied().unwrap_or_default().draws == 2
		};
		assert_eq!([71.0, 72.4].map(twice), [false, true]);
	}

	#[test]
	fn plastic_that_reflects_and_double_sided_meshes_batch_apart() {
		// (client 0.751: a hundred parts, every other one changed)
		let draws = |material: u32, reflectance: [f32; 2]| {
			let parts = reflectance.iter().enumerate().map(|(i, &reflectance)| {
				block_at(Vec3::splat(2.0), Vec3::new(i as f32 * 4.0, 0.0, -20.0), 0.0)
					.with_property("Material", rbx_dom_weak::types::Enum::from_u32(material))
					.with_property("Reflectance", reflectance)
			});
			opaque(&seen_from(Vec3::ZERO, parts.collect(), Vec::new())).draws
		};
		for plastic in [PLASTIC, SMOOTH_PLASTIC] {
			assert_eq!([[0.0, 0.5], [0.0, 0.02], [0.0, 0.01], [0.2, 0.5]].map(|pair| draws(plastic, pair)), [2, 2, 1, 1], "{plastic}");
		}
		assert_eq!(draws(WOOD, [0.0, 0.5]), 1, "other materials");
		let mesh = |side: f32, double_sided: bool| {
			block_at(Vec3::splat(2.0), Vec3::new(side, 0.0, -20.0), 0.0).with_class("MeshPart").with_property("MeshId", "rbxassetid://1").with_property("DoubleSided", double_sided)
		};
		assert_eq!(opaque(&seen_from(Vec3::ZERO, vec![mesh(0.0, false), mesh(4.0, false)], Vec::new())).draws, 1);
		assert_eq!(opaque(&seen_from(Vec3::ZERO, vec![mesh(0.0, false), mesh(4.0, true)], Vec::new())).draws, 2);
	}

	/// Two parts side by side as client 0.751 drew them: surface types split a Plastic batch, face by face.
	#[test]
	fn plastic_with_other_surface_types_batches_apart() {
		const STUDS: u32 = 3;
		const INLET: u32 = 4;
		const WELD: u32 = 2;
		const NEON: u32 = 288;
		let number = rbx_dom_weak::types::Enum::from_u32;
		// (a file that leaves the types out means a Part's defaults, studs on top and inlets below)
		let smoothed = |part: InstanceBuilder| ["Top", "Bottom", "Front", "Back", "Left", "Right"].iter().fold(part, |part, face| part.with_property(format!("{face}Surface").as_str(), number(0)));
		let draws = |material: u32, shape: u32, mesh: Option<(&str, u32)>, faces: [&[(&str, u32)]; 2]| {
			let parts = faces.iter().enumerate().map(|(i, faces)| {
				let part = smoothed(block_at(Vec3::splat(2.0), Vec3::new(i as f32 * 4.0, 0.0, -20.0), 0.0)).with_property("Material", number(material)).with_property("Shape", number(shape));
				let part = faces.iter().fold(part, |part, &(face, kind)| part.with_property(face, number(kind)));
				match mesh {
					Some(("SpecialMesh", kind)) => part.with_child(InstanceBuilder::new("SpecialMesh").with_property("MeshType", number(kind))),
					Some((class, _)) => part.with_child(InstanceBuilder::new(class)),
					None => part,
				}
			});
			opaque(&seen_from(Vec3::ZERO, parts.collect(), Vec::new())).draws
		};
		let smooth: &[(&str, u32)] = &[];
		let studs: &[(&str, u32)] = &[("TopSurface", STUDS)];
		assert_eq!(draws(PLASTIC, 1, None, [smooth, studs]), 2, "studs on one");
		assert_eq!(draws(PLASTIC, 1, None, [studs, studs]), 1, "on both");
		assert_eq!(draws(PLASTIC, 1, None, [studs, &[("FrontSurface", STUDS)]]), 2, "on another face");
		assert_eq!(draws(PLASTIC, 1, None, [studs, &[("TopSurface", STUDS), ("BottomSurface", INLET)]]), 2, "and inlets below");
		assert_eq!(draws(PLASTIC, 1, None, [&[("LeftSurface", WELD)], &[("RightSurface", WELD)]]), 2, "types that look smooth too");
		assert_eq!([0, 2, 3, 4].map(|shape| draws(PLASTIC, shape, None, [smooth, studs])), [2; 4], "a ball, a cylinder and wedges");
		assert_eq!([SMOOTH_PLASTIC, WOOD, NEON].map(|material| draws(material, 1, None, [smooth, studs])), [1; 3], "other materials");
		let special = |kind: u32| Some(("SpecialMesh", kind));
		assert_eq!([mesh_type::BRICK, mesh_type::SPHERE, mesh_type::CYLINDER, mesh_type::WEDGE].map(|kind| draws(PLASTIC, 1, special(kind), [smooth, studs])), [2; 4], "SpecialMeshes that show the surface");
		assert_eq!(draws(PLASTIC, 1, special(mesh_type::HEAD), [smooth, studs]), 1, "a Head");
		assert_eq!(draws(PLASTIC, 1, Some(("BlockMesh", 0)), [smooth, studs]), 1, "a BlockMesh");
		// and the decals on them
		let pictures = |kind: u32| {
			let part = |i: usize| smoothed(block_at(Vec3::splat(2.0), Vec3::new(i as f32 * 4.0, 0.0, -20.0), 0.0)).with_property("Material", number(PLASTIC));
			let decal = || InstanceBuilder::new("Decal").with_property("Texture", "rbxassetid://1").with_property("Face", number(2));
			let parts = vec![part(0).with_child(decal()), part(1).with_property("TopSurface", number(kind)).with_child(decal())];
			opaque(&seen_from(Vec3::ZERO, parts, Vec::new()))
		};
		assert_eq!([0, STUDS].map(pictures), [Count { draws: 2, triangles: 28 }, Count { draws: 4, triangles: 28 }]);
	}

	/// One, two and three blocks with a hinge or a motor on top in client 0.751.
	#[test]
	fn hinges_and_motors_draw_cylinders_of_their_own() {
		let number = rbx_dom_weak::types::Enum::from_u32;
		let drawn = |kind: u32, count: usize| {
			let part = |i: usize| block_at(Vec3::splat(2.0), Vec3::new(i as f32 * 4.0 - 4.0, 0.0, -20.0), 0.0).with_property("TopSurface", number(kind));
			let count = opaque(&seen_from(Vec3::ZERO, (0..count).map(part).collect(), Vec::new()));
			(count.draws, count.triangles)
		};
		assert_eq!([1, 2, 3].map(|count| drawn(HINGE, count)), [(2, 108), (3, 216), (4, 324)]);
		assert_eq!([1, 2, 3].map(|count| drawn(MOTOR, count)), [(3, 204), (5, 408), (7, 612)]);
	}

	#[test]
	fn a_beam_with_no_length_draws_nothing_and_a_short_one_few_segments() {
		let beam = |length: f32, curve: f32| {
			let end = |x: f32| InstanceBuilder::new("Attachment").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(x, 0.0, 0.0))));
			let (from, to) = (end(0.0), end(length));
			let beam = InstanceBuilder::new("Beam")
				.with_property("Attachment0", from.referent())
				.with_property("Attachment1", to.referent())
				.with_property("Segments", 10i32)
				.with_property("CurveSize0", curve);
			let view = seen_from(Vec3::ZERO, vec![block_at(Vec3::ONE, Vec3::new(0.0, 0.0, -20.0), 1.0).with_children([from, to, beam])], Vec::new());
			let count = view.passes.get(&Pass::Transparent).copied().unwrap_or_default();
			(count.draws, count.triangles)
		};
		assert_eq!([0.0, 0.001, 0.05, 0.1, 0.2, 0.5, 10.0].map(|length| beam(length, 0.0)), [(0, 0), (1, 2), (1, 2), (1, 4), (1, 8), (1, 20), (1, 20)]);
		assert_eq!(beam(0.0, 2.0), (1, 20), "a loop");
	}

	#[test]
	fn decals_without_an_image_draw_all_the_same() {
		let decal = |transparency: f32| InstanceBuilder::new("Decal").with_property("Face", rbx_dom_weak::types::Enum::from_u32(5)).with_property("Transparency", transparency);
		let drawn = |part: InstanceBuilder| opaque(&seen_from(Vec3::ZERO, vec![part], Vec::new()));
		let block = |transparency: f32| block_at(Vec3::splat(2.0), Vec3::new(0.0, 0.0, -20.0), transparency);
		assert_eq!(drawn(block(0.0).with_child(decal(0.0))), Count { draws: 2, triangles: 12 + 2 });
		assert_eq!(drawn(block(0.0).with_child(decal(1.0))), Count { draws: 1, triangles: 12 }, "invisible itself");
		assert_eq!(drawn(block(1.0).with_child(decal(0.0))), Count { draws: 1, triangles: 2 }, "on an invisible part");
	}

	#[test]
	fn particles_behind_the_camera_are_not_counted() {
		// the particle pass of one emitter in a 40-stud box around a point `ahead` of the camera
		let particles = |ahead: f32| {
			let mut model = ModelBuilder::new("Cloud");
			let holder = model.part(&PartSpec { cframe: Affine3A::from_translation(along(ahead, 0.0)), transparency: 1.0, size: Vec3::splat(40.0), ..Default::default() });
			particle_emitter(&mut model, holder, 100.0, 0.0);
			let view = view(&analyze(model).0);
			view.passes.get(&Pass::Particles).copied().unwrap_or_default().triangles
		};
		// all 200 particles in front; about half of them with the box centred on the camera; none behind it
		assert_eq!(particles(60.0), 400);
		let around = particles(0.0);
		assert!((120..=280).contains(&around), "{around}");
		assert_eq!(particles(-60.0), 0);
	}

	#[test]
	fn a_beam_draws_fewer_segments_far_off() {
		let mut model = ModelBuilder::new("Beams");
		for distance in [100.0, 300.0, 600.0, 1500.0] {
			let holder = model.part(&PartSpec { cframe: Affine3A::from_translation(along(distance, 0.0)), transparency: 1.0, size: Vec3::ONE, ..Default::default() });
			let a = model.child(holder, InstanceBuilder::new("Attachment").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(-Vec3::X))));
			let b = model.child(holder, InstanceBuilder::new("Attachment").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::X))));
			model.child(holder, InstanceBuilder::new("Beam").with_property("Attachment0", a).with_property("Attachment1", b).with_property("Segments", 10i32));
		}
		let view = view(&analyze(model).0);
		// 10, 8, 4 and 1 segments of two triangles
		assert_eq!(view.passes.get(&Pass::Transparent).copied().unwrap_or_default(), Count { draws: 4, triangles: 46 });
	}

	#[test]
	fn an_emitter_sorts_by_its_parent() {
		// two see-through sheets 40 and 80 studs ahead, an emitter's part 100 ahead whose particles drift back between
		// the sheets: the emitter sorts behind both, and between them only when it hangs from an Attachment 60 ahead
		for (attached, speed, sheet_draws) in [(false, 30.0, 1), (true, 0.0, 2)] {
			let mut model = ModelBuilder::new("Sheets");
			for (ahead, aside) in [(40.0, -3.0), (80.0, 3.0)] {
				model.part(&PartSpec { cframe: Affine3A::from_translation(along(ahead, aside)), transparency: 0.5, size: Vec3::new(4.0, 4.0, 0.2), ..Default::default() });
			}
			let holder = model.part(&PartSpec { cframe: Affine3A::from_translation(along(100.0, 0.0)), transparency: 1.0, size: Vec3::ONE, ..Default::default() });
			let parent = if attached {
				let offset = along(60.0, 0.0) - along(100.0, 0.0);
				model.child(holder, InstanceBuilder::new("Attachment").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(offset))))
			} else {
				holder
			};
			particle_emitter(&mut model, parent, 40.0, speed);
			let view = view(&analyze(model).0);
			assert_eq!(opaque(&view).draws, sheet_draws, "attached {attached}");
		}
	}

	#[test]
	fn a_wall_hides_what_is_behind_it() {
		let mut model = ModelBuilder::new("Wall");
		grid(&mut model, 20, |index| PartSpec { material: [256, 512, 784, 800, 816, 832, 848, 864, 880, 896, 912, 928, 944, 960, 976, 992, 1008, 1024, 1040, 1056][index], size: Vec3::splat(2.0), ..Default::default() });
		let wall = PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 30.0, 45.0)), size: Vec3::new(400.0, 200.0, 4.0), material: PLASTIC, ..Default::default() };
		model.part(&wall);
		let (analysis, _) = analyze(model);
		let view = view(&analysis);
		assert_eq!(opaque(&view).draws, 1);
		assert_eq!(view.culled.occluded, 20);
		let frustum = analysis.view("test", &crate::render::camera::CameraSpec::LookAt { eye: [0.0, 60.0, 80.0], target: [0.0, 0.0, 0.0], fov: 70.0 }.place(None, 1644, 1116), 1644.0 / 1116.0, &CostOptions { no_occlusion: true, ..Default::default() });
		assert_eq!(opaque(&frustum).draws, 20);
		// the work: 21 objects tested, all of them occluders (the cubes too: a few pixels wide), the
		// wall, the largest, hiding the 20
		assert_eq!((view.occlusion.tested, view.occlusion.occluders, view.occlusion.hidden), (21, 21, 20));
		assert_eq!(view.occlusion.used[0].hidden, 20);
	}

	/// A mesh's occluder as the limit on its detail sees it: its flat faces, how much of its box they fill along each axis, its box.
	fn detailed(faces: u32, fill: [f32; 3], cframe: Affine3A, size: Vec3) -> Occluder {
		Occluder { bounds: cull::world_box(&cframe, size), cframe, inv_cframe: cframe.inverse(), size, triangles: Vec::new(), positions: Some(faces), detail: Some(meshes::Detail { faces, fill }), path: String::new(), mesh: None }
	}

	/// The cells of the occlusion buffer that meshes' boxes took on screen, faced straight on, when they began to hide a block
	/// behind them (client 0.751, occluder_many): their flat faces, and how full of them the box is seen so.
	#[test]
	fn a_mesh_hides_from_the_size_its_detail_asks() {
		let recorded = [
			(92, 0.76, 503.0), (128, 0.77, 697.0), (139, 0.88, 645.0), (178, 0.85, 874.0), (233, 1.0, 958.0), (288, 1.0, 1226.0), (364, 0.45, 3540.0), (512, 0.78, 2690.0),
			(529, 1.0, 2258.0), (714, 0.53, 5609.0), (1057, 1.0, 4228.0), (1876, 1.0, 7557.0), (2346, 0.85, 11329.0), (3064, 0.72, 16991.0),
		];
		for (faces, front, cells) in recorded {
			let needed = detailed(faces, [0.0, 0.0, front], Affine3A::IDENTITY, Vec3::ONE).cells_needed(Vec3::Z * 10.0);
			assert!((needed / cells - 1.0f32).abs() < 0.07, "{faces} faces filling {front} of the box: {needed}, the client's {cells}");
		}
		// a block's own shape at any size
		let block = Occluder { detail: None, ..detailed(6, [1.0; 3], Affine3A::IDENTITY, Vec3::ONE) };
		assert_eq!(block.cells_needed(Vec3::Z * 10.0), 0.0);
	}

	/// Meshes turned to the camera 60 studs before them: the cells their turned extent was wide when they began to hide a block
	/// behind them (client 0.751, occluder_turned). Measured by the box around them in the world instead of their
	/// own, some of them would have to be a third larger.
	#[test]
	fn a_turned_mesh_is_measured_by_its_own_box() {
		type Case = (u32, [f32; 3], [f32; 3], (f32, f32), f32);
		let recorded: [Case; 14] = [
			(1288, [1.0, 1.0, 0.86], [10.0, 4.02, 2.32], (0.0, 0.0), 128.9),
			(1288, [1.0, 1.0, 0.86], [10.0, 4.02, 2.32], (0.0, 30.0), 133.6),
			(1288, [1.0, 1.0, 0.86], [10.0, 4.02, 2.32], (0.0, 45.0), 130.0),
			(1288, [1.0, 1.0, 0.86], [10.0, 4.02, 2.32], (35.0, 30.0), 105.0),
			(1167, [1.0; 3], [2.02, 10.0, 8.23], (0.0, 45.0), 91.0),
			(1167, [1.0; 3], [2.02, 10.0, 8.23], (35.0, 30.0), 132.4),
			(1101, [0.91, 1.0, 0.91], [9.98, 5.45, 10.0], (0.0, 30.0), 136.0),
			(706, [0.4, 1.0, 0.4], [7.45, 10.0, 7.46], (0.0, 0.0), 105.9),
			(706, [0.4, 1.0, 0.4], [7.45, 10.0, 7.46], (0.0, 45.0), 105.9),
			(2790, [0.57, 0.79, 0.57], [10.0, 6.75, 10.0], (0.0, 30.0), 275.0),
			(2790, [0.57, 0.79, 0.57], [10.0, 6.75, 10.0], (35.0, 30.0), 212.3),
			(988, [1.0, 0.7, 0.93], [10.0, 1.86, 3.76], (0.0, 60.0), 171.4),
			(296, [1.0; 3], [4.92, 10.0, 4.98], (0.0, 45.0), 45.4),
			(296, [1.0; 3], [4.92, 10.0, 4.98], (35.0, 30.0), 53.3),
		];
		let camera = crate::render::camera::CameraSpec::LookAt { eye: [0.0; 3], target: [0.0, 0.0, -1.0], fov: 70.0 }.place(None, 1920, 1080);
		let aspect = 1920.0 / 1080.0;
		let culler = cull::Culler::measured(&camera, aspect);
		for (faces, fill, size, (pitch, yaw), across) in recorded {
			let turn = glam::Quat::from_rotation_x(pitch.to_radians()) * glam::Quat::from_rotation_y(yaw.to_radians());
			let extent = |size: Vec3| {
				let (low, high) = cull::world_box(&Affine3A::from_quat(turn), size);
				high - low
			};
			let size = Vec3::from(size);
			for (share, hides) in [(0.95, false), (1.05, true)] {
				let wide = extent(size).x.max(extent(size).y);
				let size = size * (across * share / 512.0 * 2.0 * 60.0 * 35f32.to_radians().tan() * aspect / wide);
				let place = Vec3::NEG_Z * (60.0 + extent(size).z * 0.5);
				let mesh = detailed(faces, fill, Affine3A::from_rotation_translation(turn, place), size);
				assert_eq!(mesh.large_enough(&culler).is_ok(), hides, "{faces} faces turned {pitch} and {yaw}, {across} cells wide times {share}: {:?}", mesh.large_enough(&culler));
			}
		}
	}

	#[test]
	fn any_material_and_thickness_occludes_and_a_ball_does() {
		const NEON: u32 = 288;
		for (wall, label) in [
			(PartSpec { size: Vec3::new(400.0, 200.0, 4.0), material: NEON, ..Default::default() }, "Neon"),
			(PartSpec { size: Vec3::new(400.0, 200.0, 0.05), material: PLASTIC, ..Default::default() }, "0.05 studs"),
			(PartSpec { size: Vec3::splat(400.0), shape: Some(0), ..Default::default() }, "a ball"),
		] {
			let mut model = ModelBuilder::new("Wall");
			grid(&mut model, 20, |_| PartSpec { size: Vec3::splat(2.0), ..Default::default() });
			let at = if label == "a ball" { Vec3::new(0.0, 30.0, -160.0) } else { Vec3::new(0.0, 30.0, 45.0) };
			model.part(&PartSpec { cframe: Affine3A::from_translation(at), ..wall });
			let view = view(&analyze(model).0);
			if label == "a ball" {
				// a ball behind the grid hides nothing of it, and nothing hides the ball
				assert_eq!(view.occlusion.hidden, 0, "{label}");
			} else {
				assert_eq!(view.occlusion.hidden, 20, "{label}");
			}
		}
		// a ball halfway between the camera and the grid, covering it
		let mut model = ModelBuilder::new("Ball");
		grid(&mut model, 20, |_| PartSpec { size: Vec3::splat(2.0), ..Default::default() });
		model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 30.0, 40.0)), size: Vec3::splat(60.0), shape: Some(0), ..Default::default() });
		assert_eq!(view(&analyze(model).0).occlusion.hidden, 20);
	}

	#[test]
	fn tested_objects_group_by_their_named_model() {
		assert_eq!(path_names(r#"Map.Assets.Bush["Plane.049"].Leaf"#), vec!["Map", "Assets", "Bush", "Plane.049", "Leaf"]);
		assert_eq!(tested_group("MainLobby.Assets.Model.Model.challengedoor1.default"), "challengedoor1 (MainLobby.Assets.Model.Model)");
		assert_eq!(tested_group("MainLobby.Assets.Model.Part"), "loose parts in MainLobby.Assets.Model");
		assert_eq!(tested_group(r#"Map.Assets.Bush["Plane.049"]"#), "Bush (Map.Assets)");
	}

	#[test]
	fn mesh_decals_skip_zero_triangle_faces_while_block_decals_keep_all_six() {
		let temp = std::env::temp_dir().join(format!("r-object-cost-decal-test-{}", std::process::id()));
		let _ = std::fs::create_dir_all(&temp);
		let mesh_path = temp.join("flat_top.mesh");
		let mesh_text = concat!(
			"version 1.01\n2\n",
			"[-1,0,1][0,1,0][0,0,0][1,0,1][0,1,0][1,0,0][1,0,-1][0,1,0][0,1,0]",
			"[-1,0,1][0,1,0][0,0,0][1,0,-1][0,1,0][1,0,0][-1,0,-1][0,1,0][0,1,0]\n"
		);
		std::fs::write(&mesh_path, mesh_text).unwrap();
		let mesh_uri = format!("file://{}", mesh_path.to_string_lossy().replace('\\', "/"));

		let mut model = ModelBuilder::new("MeshDecal");
		let mp = model.child(
			model.model,
			InstanceBuilder::new("MeshPart")
				.with_name("Flat")
				.with_property("Size", rbx_dom_weak::types::Vector3::new(4.0, 0.2, 4.0))
				.with_property("InitialSize", rbx_dom_weak::types::Vector3::new(2.0, 0.1, 2.0))
				.with_property("MeshId", rbx_dom_weak::types::ContentId::from(mesh_uri))
				.with_property("CFrame", crate::scene::build::cframe(Affine3A::IDENTITY)),
		);
		for face in 0..6u32 {
			model.child(mp, InstanceBuilder::new("Texture").with_name(format!("T{face}")).with_property("Texture", "rbxasset://textures/face.png").with_property("Face", Enum::from_u32(face)));
		}
		let v = view(&analyze(model).0);
		let tex_batches: Vec<&Batch> = v.batches.iter().filter(|b| b.kind == Kind::Texture).collect();
		assert_eq!(tex_batches.iter().map(|b| b.draws).sum::<u64>(), 1);
		assert_eq!(tex_batches.iter().map(|b| b.triangles).sum::<u64>(), 2);

		// Plain block still submits all 6 faces x 2 tris = 12 tris
		let mut block_model = ModelBuilder::new("BlockDecal");
		let block = block_model.part(&PartSpec { size: Vec3::splat(4.0), ..Default::default() });
		for face in 0..6u32 {
			block_model.child(block, InstanceBuilder::new("Texture").with_name(format!("T{face}")).with_property("Texture", "rbxasset://textures/face.png").with_property("Face", Enum::from_u32(face)));
		}
		let bv = view(&analyze(block_model).0);
		let btex: Vec<&Batch> = bv.batches.iter().filter(|b| b.kind == Kind::Texture).collect();
		assert_eq!(btex.iter().map(|b| b.draws).sum::<u64>(), 6);
		assert_eq!(btex.iter().map(|b| b.triangles).sum::<u64>(), 12);
		let _ = std::fs::remove_dir_all(&temp);
	}

	#[test]
	fn a_client_quality_bar_is_spread_over_the_engine_levels() {
		let mut model = ModelBuilder::new("QualityDist");
		model.part(&PartSpec { name: "Near".into(), cframe: Affine3A::from_translation(Vec3::new(-40.0, 0.0, -100.0)), size: Vec3::splat(20.0), ..Default::default() });
		model.part(&PartSpec { name: "Far".into(), cframe: Affine3A::from_translation(Vec3::new(40.0, 0.0, -380.0)), size: Vec3::splat(20.0), ..Default::default() });
		let document = model.into_document();
		let scene = crate::scene::extract::extract(&document);
		let state = std::env::temp_dir().join(format!("r-object-cost-qual-test-{}", std::process::id()));
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&state) });
		let cam = crate::render::camera::CameraSpec::LookAt { eye: [0.0, 0.0, 0.0], target: [0.0, 0.0, -100.0], fov: 70.0 }.place(None, 1920, 1080);

		let edit2 = CostOptions { quality: Some(2), ..Default::default() };
		let client3 = CostOptions { client_quality: Some(3), ..Default::default() };
		let client1 = CostOptions { client_quality: Some(1), ..Default::default() };

		let v_e2 = Analysis::new(&scene, &document, &assets, &edit2).view("v", &cam, 16.0 / 9.0, &edit2);
		let v_c3 = Analysis::new(&scene, &document, &assets, &client3).view("v", &cam, 16.0 / 9.0, &client3);
		let v_c1 = Analysis::new(&scene, &document, &assets, &client1).view("v", &cam, 16.0 / 9.0, &client1);

		assert_eq!(v_e2.visible.parts, 1);
		assert_eq!(v_c3.visible.parts, 2);
		assert_eq!(v_c1.visible.parts, 1);

		let q_e2 = prices::Quality::of_scale(edit2.quality(), edit2.client_quality, true);
		let q_c3 = prices::Quality::of_scale(client3.quality(), client3.client_quality, true);
		assert_eq!((q_e2.scale, q_e2.view_distance, q_e2.mapping_basis), ("edit", 300.0, None));
		assert_eq!((q_c3.scale, q_c3.client_level, q_c3.level, q_c3.view_distance), ("client", Some(3), 5, 470.0));
		assert!(q_c3.mapping_basis.is_some_and(|s| s.contains("unmeasured")));
		assert!(!q_c3.sun_shadows && !q_c3.per_pixel_lights && !q_c3.bloom);
		let _ = std::fs::remove_dir_all(&state);
	}

	#[test]
	fn special_mesh_decals_draw_the_whole_mesh_and_many_mesh_decals_warn_uncalibrated() {
		let temp = std::env::temp_dir().join(format!("r-object-cost-special-decal-test-{}", std::process::id()));
		let _ = std::fs::create_dir_all(&temp);
		// Tilted triangle (normal ≈ (+0.577, +0.577, +0.577)): the dominant axis gives it to one face.
		let tilted_path = temp.join("tilted.mesh");
		let mut tilted_body = String::from("version 1.01\n1000\n");
		for _ in 0..1000 {
			tilted_body.push_str("[1,0,0][0,1,0][0,0,0][0,1,0][0,1,0][1,0,0][0,0,1][0,1,0][0,1,0]");
		}
		tilted_body.push('\n');
		std::fs::write(&tilted_path, &tilted_body).unwrap();
		let mesh_uri = format!("file://{}", tilted_path.to_string_lossy().replace('\\', "/"));

		// a FileMesh with 6 Textures draws the whole mesh for each, whichever way its triangles face (client 0.751)
		let mut sp_model = ModelBuilder::new("SpecialDecal");
		let part = sp_model.part(&PartSpec { size: Vec3::splat(4.0), ..Default::default() });
		sp_model.child(
			part,
			InstanceBuilder::new("SpecialMesh")
				.with_property("MeshType", Enum::from_u32(mesh_type::FILE_MESH))
				.with_property("MeshId", rbx_dom_weak::types::ContentId::from(mesh_uri.clone())),
		);
		for face in 0..6u32 {
			sp_model.child(part, InstanceBuilder::new("Texture").with_name(format!("T{face}")).with_property("Texture", "rbxasset://textures/face.png").with_property("Face", Enum::from_u32(face)));
		}
		let sp_v = view(&analyze(sp_model).0);
		let sp_tex: Vec<&Batch> = sp_v.batches.iter().filter(|b| b.kind == Kind::Texture).collect();
		assert_eq!(sp_tex.iter().map(|b| b.draws).sum::<u64>(), 6, "a FileMesh skips no face");
		assert_eq!(sp_tex.iter().map(|b| b.triangles).sum::<u64>(), 6000, "each of the six draws the mesh's 1000 triangles");

		// MeshPart with 24 textures (24 * 1000 = 24,000 tris) triggers honest uncalibrated upper-bound warning
		let mut warn_model = ModelBuilder::new("WarnMeshDecal");
		for i in 0..24 {
			let mp = warn_model.child(
				warn_model.model,
				InstanceBuilder::new("MeshPart")
					.with_name(format!("M{i}"))
					.with_property("Size", rbx_dom_weak::types::Vector3::new(2.0, 2.0, 2.0))
					.with_property("InitialSize", rbx_dom_weak::types::Vector3::new(2.0, 2.0, 2.0))
					.with_property("MeshId", rbx_dom_weak::types::ContentId::from(mesh_uri.clone()))
					.with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new((i as f32) * 3.0, 0.0, 0.0)))),
			);
			// Face 0 (Right +X) wins the (+1,+1,+1) tie in box_face
			warn_model.child(mp, InstanceBuilder::new("Texture").with_name("T0").with_property("Texture", "rbxasset://textures/face.png").with_property("Face", Enum::from_u32(0)));
		}
		let (warn_analysis, _) = analyze(warn_model);
		assert!(
			warn_analysis.warnings.iter().any(|w| w.contains("uncalibrated generally") && w.contains("upper bound")),
			"expected honest uncalibrated upper-bound warning, got: {:?}",
			warn_analysis.warnings
		);
		let _ = std::fs::remove_dir_all(&temp);
	}

	#[test]
	fn a_highlight_with_neither_fill_nor_outline_draws_nothing() {
		let drawn = |transparency: f32| {
			let mut model = ModelBuilder::new("Highlights");
			let part = model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 2.0, 0.0)), size: Vec3::splat(4.0), ..Default::default() });
			model.child(part, InstanceBuilder::new("Highlight").with_property("FillTransparency", transparency).with_property("OutlineTransparency", transparency));
			opaque(&view(&analyze(model).0))
		};
		assert_eq!((drawn(1.0), drawn(0.5)), (Count { draws: 1, triangles: 12 }, Count { draws: 2, triangles: 24 }));
	}

	/// The draws and triangles that Highlights add in client 0.751, each one's alone and all together, the parts standing on
	/// both sides of a cell's edge.
	#[test]
	fn a_part_shows_one_highlight_and_batches_by_cell_under_it() {
		// (what holds the parts, from which each Highlight hangs: 0 the Model, 1 a Model in it, 2 the last part, 3 the World with
		// the Model its Adornee)
		let added = |parts: &[(u32, f32)], inner: usize, over: &[u8], enabled: &[bool]| {
			let make = |enabled: &[bool]| {
				let mut model = ModelBuilder::new("World");
				let elsewhere = over.iter().zip(enabled).find(|(over, _)| **over == 3).map(|(_, &on)| model.child(model.model, InstanceBuilder::new("Highlight").with_property("Enabled", on)));
				let holder = model.child(model.model, InstanceBuilder::new("Model").with_name("Holder"));
				let within = model.child(holder, InstanceBuilder::new("Model").with_name("Within"));
				let mut last = holder;
				for (index, &(material, x)) in parts.iter().enumerate() {
					let part = model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(x, 4.0, -30.0)), size: Vec3::splat(1.5), ..Default::default() });
					model.set(part, "Material", Enum::from_u32(material));
					model.dom.transfer_within(part, if index < inner { within } else { holder });
					last = part;
				}
				if let Some(elsewhere) = elsewhere {
					model.set(elsewhere, "Adornee", holder);
				}
				for (over, &on) in over.iter().zip(enabled).filter(|(over, _)| **over != 3) {
					model.child([holder, within, last][*over as usize], InstanceBuilder::new("Highlight").with_property("Enabled", on).with_property("FillTransparency", 1f32));
				}
				opaque(&view_north(&analyze(model).0))
			};
			let (off, on) = (make(&vec![false; enabled.len()]), make(enabled));
			(on.draws - off.draws, on.triangles - off.triangles)
		};
		let (plastic, wood) = (272, 512); // Enum.Material
		let row: Vec<(u32, f32)> = (1..=3).map(|i| (plastic, (i - 2) as f32 * 2.5)).collect();
		let seven: Vec<(u32, f32)> = (1..=7).map(|i| (plastic, (i - 4) as f32 * 2.5)).collect();
		assert_eq!(added(&seven, 0, &[0], &[true]), (2, 84), "seven alike in two cells");
		assert_eq!(added(&[(plastic, 2.0), (wood, 4.0), (plastic, 6.0)], 0, &[0], &[true]), (2, 36), "two materials in one");
		assert_eq!(added(&row, 0, &[0, 0], &[true, false]), (0, 0), "two in one Model, the first enabled");
		assert_eq!(added(&row, 0, &[0, 0], &[false, true]), (2, 36), "the second enabled");
		assert_eq!(added(&row, 0, &[0, 0], &[true, true]), (2, 36), "both");
		assert_eq!(added(&row, 0, &[3, 0], &[true, true]), (2, 36), "one elsewhere, over the Model");
		assert_eq!(added(&row, 0, &[0, 2], &[true, false]), (2, 24), "one over a part of it");
		assert_eq!(added(&row, 0, &[0, 2], &[true, true]), (3, 36), "both of those");
		let (inner, outer) = ([(plastic, -2.5), (plastic, 0.0), (plastic, 2.5), (plastic, 5.0)], [true, true]);
		assert_eq!(added(&inner, 3, &[1, 0], &[false, true]), (1, 12), "a Model in the Model: the outer one's");
		assert_eq!(added(&inner, 3, &[1, 0], &outer), (3, 48), "and both");
	}

	/// What client 0.751 drew of the parts of a Model or Folder under a Highlight whose fill and outline are both transparent.
	#[test]
	fn a_highlight_makes_the_invisible_parts_it_covers_draw() {
		let (block, wedge) = (1, 3); // Enum.PartType
		// (its class and Humanoid, the Highlight's Enabled if there is one, each part's shape, place and transparency)
		let drawn = |class: &str, humanoid: bool, highlight: Option<bool>, parts: &[(u32, Vec3, f32)]| {
			let mut model = ModelBuilder::new("World");
			let holder = model.child(model.model, InstanceBuilder::new(class).with_name("Holder"));
			if humanoid {
				model.child(holder, InstanceBuilder::new("Humanoid"));
			}
			for &(shape, at, transparency) in parts {
				let part = model.part(&PartSpec { shape: Some(shape), cframe: Affine3A::from_translation(at + Vec3::new(0.0, 0.0, -30.0)), size: Vec3::splat(2.0), transparency, ..Default::default() });
				model.dom.transfer_within(part, holder);
			}
			if let Some(enabled) = highlight {
				model.child(holder, InstanceBuilder::new("Highlight").with_property("Enabled", enabled).with_property("FillTransparency", 1f32).with_property("OutlineTransparency", 1f32));
			}
			opaque(&view_north(&analyze(model).0))
		};
		let row = [(block, Vec3::new(-3.0, 0.0, 0.0), 1.0), (block, Vec3::ZERO, 1.0), (block, Vec3::new(3.0, 0.0, 0.0), 1.0)];
		let (nothing, row_drawn) = (Count::default(), Count { draws: 1, triangles: 36 });
		assert_eq!(drawn("Model", false, None, &row), nothing, "without a Highlight");
		assert_eq!(drawn("Model", false, Some(true), &row), row_drawn, "three in a Model");
		assert_eq!(drawn("Model", false, Some(false), &row), row_drawn, "a Highlight that is not Enabled");
		assert_eq!(drawn("Folder", false, Some(true), &row), nothing, "a Folder");
		assert_eq!(drawn("Model", true, Some(true), &row), nothing, "a Humanoid's model");
		// they draw among the see-through parts: with those of their shape and material, a draw apart where another lies between
		let deep = |middle| [(block, Vec3::new(-3.0, 0.0, 0.0), 1.0), (middle, Vec3::new(0.0, 0.0, -5.0), 0.5), (block, Vec3::new(3.0, 0.0, -10.0), 1.0)];
		assert_eq!(drawn("Model", false, Some(true), &deep(block)), row_drawn, "round a half-transparent block");
		assert_eq!(drawn("Model", false, Some(true), &deep(wedge)).draws, 3, "round a half-transparent wedge");
	}

	/// A block with a Decal behind a wall in client 0.751, under a Highlight that shows nothing.
	#[test]
	fn what_a_highlight_covers_is_never_hidden() {
		let behind = |highlight: Option<bool>, humanoid: bool, transparency: f32| {
			let mut model = ModelBuilder::new("World");
			model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 0.0, -10.0)), size: Vec3::new(30.0, 20.0, 0.5), ..Default::default() });
			let holder = model.child(model.model, InstanceBuilder::new("Model"));
			let part = model.part(&PartSpec { cframe: Affine3A::from_translation(Vec3::new(0.0, 0.0, -40.0)), size: Vec3::splat(2.0), transparency, ..Default::default() });
			model.child(part, InstanceBuilder::new("Decal").with_property("Texture", "rbxassetid://1").with_property("Face", Enum::from_u32(2)));
			model.dom.transfer_within(part, holder);
			if humanoid {
				model.child(holder, InstanceBuilder::new("Humanoid"));
			}
			if let Some(enabled) = highlight {
				model.child(holder, InstanceBuilder::new("Highlight").with_property("Enabled", enabled).with_property("FillTransparency", 1f32).with_property("OutlineTransparency", 1f32));
			}
			opaque(&view_north(&analyze(model).0)).triangles - 12
		};
		assert_eq!(behind(None, false, 0.0), 0, "without a Highlight");
		assert_eq!([true, false].map(|enabled| behind(Some(enabled), false, 0.0)), [14; 2], "with one, enabled or not");
		assert_eq!(behind(Some(false), false, 0.5), 14, "see-through");
		assert_eq!(behind(Some(true), true, 0.0), 0, "a Humanoid's model");
	}

	#[test]
	fn the_places_mesh_lod_setting_is_read() {
		let mut document = ModelBuilder::new("Lods").into_document();
		let root = document.dom.root_ref();
		document.dom.insert(root, InstanceBuilder::new("Workspace").with_property("MeshStreamingAndImprovedLods", Enum::from_u32(1)));
		let scene = crate::scene::extract::extract(&document);
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(std::env::temp_dir().join("r-object-cost-lods")) });
		assert_eq!(Analysis::new(&scene, &document, &assets, &CostOptions::default()).mesh_streaming, Some(1));
	}
}
