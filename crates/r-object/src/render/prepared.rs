//! Immutable part preparation, shared by renders whose inputs agree byte for byte. Public scenes
//! can be edited directly, so a clone's identity or an extraction generation is not enough: every
//! lookup encodes the current inputs, including poses and material variants. Effects and Lighting
//! stay outside this cache and are prepared at their current moment.
//!
//! Three levels: a whole scene's preparation (its draws, instance buffer and light grid), each
//! part's own preparation (what a scene whose other parts changed reuses: a clip's map around a few
//! moving limbs), and the light grid by the parts that fill it.
//!
//! A scene some of whose loads failed is kept too, while the resource caches remember those failures:
//! until the first is due to be retried ([`Retry`]), when it is prepared again and its loads with it.
//! A library caller drawing one scene again and again from a moving camera (an editor's viewport)
//! prepared a place with a few assets it could not load anew every frame.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use glam::{Affine3A, Vec3};
use parking_lot::Mutex;

use super::{DrawItem, GpuTexture, InstanceData};
use crate::scene::{Geometry, MaterialVariant, Materials, Part, Scene, SurfaceAppearance, Tiling};

const KEPT_FOR: Duration = Duration::from_secs(30);
const KEPT_SCENES: usize = 8;

static NEXT_PART_ID: AtomicU64 = AtomicU64::new(1);

/// One part's draws and instances, indexed from its own first instance and draw (a scene's
/// preparation lays them after the parts before it).
#[derive(Clone)]
#[doc(hidden)]
pub struct PreparedPart {
	/// Prepared without a material map that was still loading for the window.
	pub streaming: bool,
	/// Monotonic identifier unique to this prepared part instance (for clip-local deduplication).
	pub id: u64,
	pub instances: Vec<InstanceData>,
	pub draws: Vec<DrawItem>,
	/// Its main draw (instance, index into `draws`), for its Highlights
	pub main: Option<(u32, usize)>,
	/// Its mesh's box as drawn, in its own space (`None`: the mesh did not load)
	pub drawn: Option<(Vec3, Vec3)>,
	/// Its material tiles with the Organic noise
	pub organic: bool,
	/// It shows built-in SmoothPlastic or Plastic, and so lies under every other material in one plane while it is opaque ([`draw_order`])
	pub plain: bool,
	/// What its material resolution could not load (replayed on clip-local reuse)
	pub material_missing: Vec<String>,
	/// What its draws could not load (its material's own are reported before them)
	pub missing: Vec<String>,
	/// Cached mesh-local transform, decal projection-box local transform, and mesh AABB for O(1) CFrame-only patching.
	pub local: Affine3A,
	pub box_local: Affine3A,
	pub mesh_bounds: (Vec3, Vec3),
	/// True when every draw/instance of this part can be updated purely from `part.cframe` (non-skinned, no joint surfaces).
	pub transform_only_ok: bool,
}

impl PreparedPart {
	#[doc(hidden)]
	pub fn next_id() -> u64 {
		NEXT_PART_ID.fetch_add(1, Ordering::Relaxed)
	}

	fn bytes(&self) -> u64 {
		(std::mem::size_of::<Self>() + std::mem::size_of_val(self.instances.as_slice()) + std::mem::size_of_val(self.draws.as_slice())) as u64
	}
}

/// A light grid's texture, kept by the parts that fill it (`lightgrid::key`).
#[doc(hidden)]
pub struct PreparedGrid {
	pub texture: wgpu::Texture,
	pub view: wgpu::TextureView,
	pub origin: Vec3,
	pub size: Vec3,
	/// The sun's direction its second channel carries (render::lightgrid::grid_sun), none without one
	pub sun: Option<Vec3>,
	pub bytes: u64,
}

struct KeptPart {
	/// Highlight membership and kept Glass, which depend on the part's place in its scene
	flags: u8,
	part: Arc<PreparedPart>,
	used: Instant,
	bytes: u64,
}

/// The parts prepared under one material configuration (`part_context`).
struct PartTable {
	context: Vec<u8>,
	/// By the part's key bytes, hashed by foldhash: SipHash over a 5,053-part map's 1.9 MB of keys took
	/// 1.35 ms of every frame's preparation
	parts: HashMap<Box<[u8]>, KeptPart, foldhash::fast::RandomState>,
	bytes: u64,
	used: Instant,
}

struct KeptGrid {
	key: Vec<u8>,
	grid: Arc<PreparedGrid>,
	used: Instant,
}

struct KeptState {
	state: super::lightgrid::GridState,
	/// The grid drawn from it, whose texture holds its values
	drawn: Option<Arc<PreparedGrid>>,
	used: Instant,
}

impl KeptState {
	fn bytes(&self) -> u64 {
		self.state.bytes() + self.drawn.as_ref().map_or(0, |drawn| drawn.bytes)
	}
}

#[doc(hidden)]
pub struct PreparedGeometry {
	pub draws: Vec<DrawItem>,
	pub instances: wgpu::Buffer,
	pub no_lights: wgpu::Buffer,
	/// The light grid's view, minimum corner, size and the sun its second channel carries ([`PreparedGrid`])
	pub light_grid: Option<(wgpu::TextureView, Vec3, Vec3, Option<Vec3>)>,
	pub light_grid_texture: Option<wgpu::Texture>,
	/// The view's box the grid was made for and whether it was to carry the sun, none without GlobalShadows
	pub grid_for: Option<(Option<super::light_box::LightBox>, bool)>,
	/// Where the grid lies (`lightgrid::place_in`)
	pub grid_place: Option<super::lightgrid::Place>,
	pub bounds: Option<(Vec3, Vec3)>,
	pub organic_noise: Option<Arc<GpuTexture>>,
	pub surface_maps: Option<(Arc<GpuTexture>, Arc<GpuTexture>)>,
	/// The detail normal maps, where a part draws one (render::detail)
	pub detail_maps: Option<Arc<super::detail::DetailMaps>>,
	pub part_draws: Vec<Option<(u32, usize)>>,
	/// The prepared parts its draws came from, and each draw's among them (`parts[draw_parts[i]]`
	/// drew `draws[i]`): a clip's residency knows a part it has seen by its preparation
	/// (render::residency::ClipResidency)
	pub parts: Vec<Arc<PreparedPart>>,
	pub draw_parts: Vec<u32>,
	pub instance_count: usize,
	/// What it owns: its draw list, instance and light buffers and light grid
	pub bytes: u64,
	/// The meshes and textures its draws hold, the organic noise and surface maps: their caches'
	/// too, but kept alive by it past those caches' budgets
	pub held: u64,
	/// What its parts could not load, reported again by every render that draws it
	pub missing: Vec<String>,
	/// The kinds of pipelines its draws take, in a view that draws by coverage and in one that does not
	/// ([`PreparedGeometry::families`]): found when first asked for
	pub families: std::sync::OnceLock<[super::DrawFamilies; 2]>,
	/// Shadow-casting parts indexed for Soft local-light visibility (`lightgrid::LocalFillers`), built lazily
	/// on the first Soft view with shadowed local lights and shared across views and LOD variants.
	pub local_fillers: Arc<std::sync::OnceLock<super::lightgrid::LocalFillers>>,
	/// Cached `[organic_noise, surface_albedo, surface_normal]` views (all loaded whole) so
	/// `frame_bind_group` avoids per-call texture mutex locks.
	pub frame_views: Arc<std::sync::OnceLock<[wgpu::TextureView; 3]>>,
}

impl PreparedGeometry {
	/// The kinds of pipelines all its draws take together, in a view that draws by coverage (4 samples) or not.
	pub fn families(&self, coverage: bool) -> &super::DrawFamilies {
		&self.families.get_or_init(|| [false, true].map(|coverage| super::DrawFamilies::of(self.draws.iter(), coverage)))[coverage as usize]
	}

	/// What keeping it holds on to
	fn kept_bytes(&self) -> u64 {
		self.bytes + self.held
	}

	/// The same preparation drawing `draws` instead (as many, in the same order: one view's levels of
	/// detail, render::levels); never kept, so nothing made for it (shadow maps) outlives the view.
	pub fn with_draws(&self, draws: Vec<DrawItem>) -> Self {
		debug_assert_eq!(draws.len(), self.draws.len());
		Self {
			draws,
			instances: self.instances.clone(),
			no_lights: self.no_lights.clone(),
			light_grid: self.light_grid.clone(),
			light_grid_texture: self.light_grid_texture.clone(),
			grid_for: self.grid_for,
			grid_place: self.grid_place,
			bounds: self.bounds,
			organic_noise: self.organic_noise.clone(),
			surface_maps: self.surface_maps.clone(),
			detail_maps: self.detail_maps.clone(),
			part_draws: self.part_draws.clone(),
			parts: self.parts.clone(),
			draw_parts: self.draw_parts.clone(),
			instance_count: self.instance_count,
			bytes: 0,
			held: 0,
			missing: self.missing.clone(),
			families: std::sync::OnceLock::new(),
			local_fillers: self.local_fillers.clone(),
			frame_views: self.frame_views.clone(),
		}
	}

	/// Where the light grid of its `scene` lies in a view's box, one that carries the sun or not.
	pub fn placed_in(&self, scene: &Scene, light_box: Option<super::light_box::LightBox>, sun: bool) -> Option<super::lightgrid::Place> {
		if self.grid_for? == (light_box, sun) { self.grid_place } else { super::lightgrid::place_in(scene, light_box, sun) }
	}

	/// Whether its own grid lies there.
	pub fn grid_lies_in(&self, scene: &Scene, light_box: Option<super::light_box::LightBox>, sun: bool) -> bool {
		light_box.is_none() || self.grid_place == self.placed_in(scene, light_box, sun)
	}
}

/// What the resource caches a scene's preparation loads through remember of failed loads now
/// (`Renderer::failures`): when the first failure they remember is retried, and how many they have let
/// go of before their time (each retried by its next request).
#[derive(Clone, Copy, Debug, Default)]
#[doc(hidden)]
pub struct Failures {
	pub retried: Option<Instant>,
	pub dropped: u64,
}

impl Failures {
	/// These and one more cache's ([`super::resources::Cache::failures_for`]).
	pub fn and(self, (retried, dropped): (Option<Instant>, u64)) -> Self {
		let retried = match (self.retried, retried) {
			(Some(a), Some(b)) => Some(a.min(b)),
			(a, b) => a.or(b),
		};
		Self { retried, dropped: self.dropped + dropped }
	}
}

/// How long a preparation some of whose loads failed stands for a fresh one: a fresh one meets the
/// same failures while the caches remember them, so until the first of those is retried, as long as
/// the caches let go of none.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct Retry {
	#[doc(hidden)]
	pub until: Instant,
	dropped: u64,
}

impl Retry {
	/// From the caches' failures before and after a preparation. None when they remember none after it
	/// (a failure it met was not remembered, or was retried meanwhile), let go of one during it, or the
	/// first is due already: then it is not kept, and the next render prepares the scene again.
	pub fn of(before: Failures, after: Failures) -> Option<Self> {
		let first = after.retried?;
		let until = before.retried.map_or(first, |earlier| earlier.min(first));
		(after.dropped == before.dropped && until > Instant::now()).then_some(Self { until, dropped: before.dropped })
	}

	/// Whether the failures it was made under are all still remembered at `now`, with `dropped` failures
	/// let go of by then.
	pub fn holds(&self, now: Instant, dropped: u64) -> bool {
		now < self.until && dropped == self.dropped
	}
}

#[doc(hidden)]
pub struct Kept {
	key: Arc<SceneKey>,
	geometry: Arc<PreparedGeometry>,
	used: Instant,
	/// Until when it stands for a fresh preparation, when some of its loads failed
	#[doc(hidden)]
	pub retry: Option<Retry>,
	/// True when prepared by an offline view on an online service with missing assets: reusable by
	/// offline views (e.g. multi-frame clips), skipped by online views so offline misses never
	/// shadow online fetches.
	offline_only: bool,
}

impl Kept {
	/// Whether it is still kept at `now` (with `dropped` failures let go of, when known).
	fn live(&self, now: Instant, dropped: Option<u64>) -> bool {
		now.duration_since(self.used) < KEPT_FOR && self.retry.is_none_or(|retry| dropped.map_or(now < retry.until, |dropped| retry.holds(now, dropped)))
	}
}

#[doc(hidden)]
pub struct Preparations {
	#[doc(hidden)]
	pub kept: Mutex<Vec<Kept>>,
	/// The keys' hashes of scenes prepared lately and not kept whole, some of their parts prepared anew
	/// ([`Preparations::repeated`])
	seen: Mutex<Vec<(u64, Instant)>>,
	parts: Mutex<Vec<PartTable>>,
	grids: Mutex<Vec<KeptGrid>>,
	/// Grids kept to be updated for a scene whose parts moved (`lightgrid::build_from`)
	states: Mutex<Vec<KeptState>>,
	budget: u64,
}

impl Preparations {
	pub fn new(budget: u64) -> Self {
		Self { kept: Mutex::default(), seen: Mutex::default(), parts: Mutex::default(), grids: Mutex::default(), states: Mutex::default(), budget }
	}

	/// Whether a scene with this key was prepared lately and not kept whole, as some of its parts were
	/// prepared anew; notes it otherwise. A scene drawn again unchanged is kept from its second
	/// preparation, though the parts that are never kept on their own (skinned ones, those whose loads
	/// failed) are prepared anew each time: after an edit, an editor's scene with one was prepared anew
	/// on every frame from then on. A clip's frames, each a scene of its own, are not kept.
	pub fn repeated(&self, key: &SceneKey) -> bool {
		let mut seen = self.seen.lock();
		seen.retain(|(_, at)| at.elapsed() < KEPT_FOR);
		if let Some(index) = seen.iter().position(|(hash, _)| *hash == key.hash) {
			seen.swap_remove(index);
			return true;
		}
		seen.push((key.hash, Instant::now()));
		if seen.len() > KEPT_SCENES {
			seen.remove(0);
		}
		false
	}

	/// Takes the most recently kept grid state with `fillers` fillers, to update for another scene, and the grid drawn
	/// from it.
	pub fn take_grid_state(&self, fillers: usize) -> Option<(super::lightgrid::GridState, Option<Arc<PreparedGrid>>)> {
		let mut states = self.states.lock();
		states.retain(|entry| entry.used.elapsed() < KEPT_FOR);
		let index = states.iter().enumerate().filter(|(_, entry)| entry.state.fillers() == fillers).max_by_key(|(_, entry)| entry.used).map(|(index, _)| index)?;
		let entry = states.swap_remove(index);
		Some((entry.state, entry.drawn))
	}

	/// Keeps a grid state for the next scene's update, and the grid drawn from it (whose texture the next grid
	/// starts from), within the budget (the least recently used go first): over it, without the grid drawn, then
	/// without what propagates the sun's light again where it changed (lightgrid::GridState::forget_sun).
	pub fn keep_grid_state(&self, mut state: super::lightgrid::GridState, mut drawn: Option<Arc<PreparedGrid>>) {
		if state.bytes() + drawn.as_ref().map_or(0, |drawn| drawn.bytes) > self.budget {
			drawn = None;
		}
		if state.bytes() > self.budget {
			state.forget_sun();
		}
		if state.bytes() > self.budget {
			return;
		}
		let mut states = self.states.lock();
		states.retain(|entry| entry.used.elapsed() < KEPT_FOR);
		states.push(KeptState { state, drawn, used: Instant::now() });
		let mut total: u64 = states.iter().map(KeptState::bytes).sum();
		while total > self.budget || states.len() > KEPT_SCENES {
			let oldest = states.iter().enumerate().min_by_key(|(_, entry)| entry.used).map(|(index, _)| index).unwrap();
			total -= states.swap_remove(oldest).bytes();
		}
	}

	/// Each part `wanted` names: its kept preparation under `context`, where its key (`key.parts`) and
	/// flags agree (`None` for the others).
	pub fn parts_where(&self, context: &[u8], key: &SceneKey, flags: &[u8], wanted: impl Fn(usize) -> bool) -> Vec<Option<Arc<PreparedPart>>> {
		let mut tables = self.parts.lock();
		let Some(table) = tables.iter_mut().find(|table| table.context == context) else {
			return vec![None; key.parts.len()];
		};
		let now = Instant::now();
		table.used = now;
		key.parts
			.iter()
			.zip(flags)
			.enumerate()
			.map(|(position, (bytes, &flags))| {
				if !wanted(position) {
					return None;
				}
				let kept = table.parts.get_mut(&bytes[..]).filter(|kept| kept.flags == flags)?;
				kept.used = now;
				Some(kept.part.clone())
			})
			.collect()
	}

	/// Keeps parts prepared under `context` (key bytes, flags, preparation), then lets go of those
	/// unused for a while and, past the budget, of the least recently used.
	pub fn keep_parts<'a>(&self, context: &[u8], parts: impl Iterator<Item = (&'a [u8], u8, Arc<PreparedPart>)>) {
		let now = Instant::now();
		let mut tables = self.parts.lock();
		let index = match tables.iter().position(|table| table.context == context) {
			Some(index) => index,
			None => {
				tables.push(PartTable { context: context.to_vec(), parts: HashMap::default(), bytes: 0, used: now });
				tables.len() - 1
			}
		};
		let table = &mut tables[index];
		table.used = now;
		for (key, flags, part) in parts {
			let bytes = part.bytes() + key.len() as u64 + std::mem::size_of::<KeptPart>() as u64;
			table.bytes += bytes;
			if let Some(old) = table.parts.insert(key.into(), KeptPart { flags, part, used: now, bytes }) {
				table.bytes -= old.bytes;
			}
		}
		Self::expire_parts(&mut tables, now);
		let mut total: u64 = tables.iter().map(|table| table.bytes + table.context.len() as u64).sum();
		if total > self.budget {
			let mut ages: Vec<(Instant, usize, Box<[u8]>)> = tables.iter().enumerate().flat_map(|(index, table)| table.parts.iter().map(move |(key, kept)| (kept.used, index, key.clone()))).collect();
			ages.sort_unstable_by_key(|(used, ..)| *used);
			for (_, index, key) in ages {
				if total <= self.budget {
					break;
				}
				let table = &mut tables[index];
				if let Some(kept) = table.parts.remove(&key) {
					table.bytes -= kept.bytes;
					total -= kept.bytes;
				}
			}
			tables.retain(|table| !table.parts.is_empty());
		}
	}

	fn expire_parts(tables: &mut Vec<PartTable>, now: Instant) {
		for table in tables.iter_mut() {
			let mut freed = 0;
			table.parts.retain(|_, kept| {
				let keep = now.duration_since(kept.used) < KEPT_FOR;
				if !keep {
					freed += kept.bytes;
				}
				keep
			});
			table.bytes -= freed;
		}
		tables.retain(|table| !table.parts.is_empty() && now.duration_since(table.used) < KEPT_FOR);
	}

	/// The light grid kept for `key`.
	pub fn grid(&self, key: &[u8]) -> Option<Arc<PreparedGrid>> {
		let mut grids = self.grids.lock();
		grids.retain(|entry| entry.used.elapsed() < KEPT_FOR);
		let entry = grids.iter_mut().find(|entry| entry.key == key)?;
		entry.used = Instant::now();
		Some(entry.grid.clone())
	}

	/// Whether the grid was kept: the caller then takes its texture out of its lease.
	pub fn keep_grid(&self, key: Vec<u8>, grid: Arc<PreparedGrid>) -> bool {
		let bytes = grid.bytes + key.len() as u64;
		if bytes > self.budget {
			return false;
		}
		let mut grids = self.grids.lock();
		grids.retain(|entry| entry.used.elapsed() < KEPT_FOR && entry.key != key);
		grids.push(KeptGrid { key, grid, used: Instant::now() });
		let mut total: u64 = grids.iter().map(|entry| entry.grid.bytes + entry.key.len() as u64).sum();
		while total > self.budget || grids.len() > KEPT_SCENES {
			let oldest = grids.iter().enumerate().min_by_key(|(_, entry)| entry.used).map(|(index, _)| index).unwrap();
			let entry = grids.swap_remove(oldest);
			total -= entry.grid.bytes + entry.key.len() as u64;
		}
		true
	}

	/// The preparation kept for `key`, the resource caches having let go of `dropped` failures by now
	/// ([`Failures`]). Offline-only entries (prepared with missing assets by an offline view on an
	/// online service) are returned only when `offline_view` is `true`.
	pub fn get(&self, key: &SceneKey, dropped: u64, offline_view: bool) -> Option<Arc<PreparedGeometry>> {
		let mut kept = self.kept.lock();
		let now = Instant::now();
		kept.retain(|entry| entry.live(now, (entry.offline_only == offline_view).then_some(dropped)));
		let entry = kept.iter_mut().find(|entry| entry.key.same(key) && (!entry.offline_only || offline_view))?;
		entry.used = now;
		Some(entry.geometry.clone())
	}

	/// Keeps a scene's preparation for its next frame or group of views when what it owns fits the
	/// budget (one some of whose loads failed, until `retry`). The others kept go, the least recently
	/// used first, while what they all own and hold (meshes and textures included) is past it: a map
	/// whose textures alone are past the budget (a large place's 1.6 GB) is kept for its clip's next
	/// frame, and nothing else with it.
	pub fn insert(&self, key: Arc<SceneKey>, geometry: Arc<PreparedGeometry>, retry: Option<Retry>, offline_only: bool) -> bool {
		if geometry.bytes + key.bytes() > self.budget {
			return false;
		}
		let cost = |entry: &Kept| entry.geometry.kept_bytes() + entry.key.bytes();
		let mut kept = self.kept.lock();
		let now = Instant::now();
		kept.retain(|entry| entry.live(now, None));
		if offline_only && kept.iter().any(|entry| entry.key.same(&key) && !entry.offline_only) {
			return false;
		}
		kept.retain(|entry| !(entry.key.same(&key) && (!offline_only || entry.offline_only)));
		kept.push(Kept { key, geometry, used: now, retry, offline_only });
		let mut total: u64 = kept.iter().map(cost).sum();
		while (total > self.budget && kept.len() > 1) || kept.len() > KEPT_SCENES {
			// never the one just kept (the last)
			let others = kept.len() - 1;
			let oldest = kept[..others].iter().enumerate().min_by_key(|(_, entry)| entry.used).map(|(index, _)| index).unwrap();
			total -= cost(&kept.remove(oldest));
		}
		true
	}

	pub fn trim(&self) {
		let now = Instant::now();
		self.kept.lock().retain(|entry| entry.live(now, None));
		self.seen.lock().retain(|(_, at)| at.elapsed() < KEPT_FOR);
		Self::expire_parts(&mut self.parts.lock(), Instant::now());
		self.grids.lock().retain(|entry| entry.used.elapsed() < KEPT_FOR);
		self.states.lock().retain(|entry| entry.used.elapsed() < KEPT_FOR);
	}

	/// Lets go of every kept preparation, part, grid and grid state; returns their bytes.
	pub fn clear(&self) -> u64 {
		let scenes: u64 = std::mem::take(&mut *self.kept.lock()).iter().map(|entry| entry.geometry.kept_bytes()).sum();
		self.seen.lock().clear();
		let parts: u64 = std::mem::take(&mut *self.parts.lock()).iter().map(|table| table.bytes).sum();
		let grids: u64 = std::mem::take(&mut *self.grids.lock()).iter().map(|entry| entry.grid.bytes).sum();
		let states: u64 = std::mem::take(&mut *self.states.lock()).iter().map(|entry| entry.state.bytes()).sum();
		scenes + parts + grids + states
	}

	pub fn stats(&self) -> (usize, u64) {
		let kept = self.kept.lock();
		(kept.len(), kept.iter().map(|entry| entry.geometry.kept_bytes() + entry.key.bytes()).sum())
	}

	/// Kept parts and their bytes, kept grids and grid states and theirs.
	pub fn part_stats(&self) -> (usize, u64, usize, u64) {
		let tables = self.parts.lock();
		let grids = self.grids.lock();
		let states = self.states.lock();
		let grid_bytes: u64 = grids.iter().map(|entry| entry.grid.bytes).sum::<u64>() + states.iter().map(|entry| entry.state.bytes()).sum::<u64>();
		(tables.iter().map(|table| table.parts.len()).sum(), tables.iter().map(|table| table.bytes).sum(), grids.len() + states.len(), grid_bytes)
	}
}

/// Lengths and option tags make this an unambiguous encoding, compared in full rather than by a
/// hash. Floats keep their bits (including signed zero). Exhaustive destructuring makes a newly
/// added part or material field require an explicit decision here before the renderer compiles.
#[derive(Default)]
struct Key(Vec<u8>);

impl Key {
	fn number(&mut self, value: u64) {
		self.0.extend_from_slice(&value.to_le_bytes());
	}

	fn floats(&mut self, values: &[f32]) {
		self.0.extend_from_slice(bytemuck::cast_slice(values));
	}

	fn vector(&mut self, value: Vec3) {
		self.floats(&value.to_array());
	}

	fn frame(&mut self, value: Affine3A) {
		self.floats(&value.to_cols_array());
	}

	fn bytes(&mut self, value: &[u8]) {
		self.number(value.len() as u64);
		self.0.extend_from_slice(value);
	}

	fn text(&mut self, value: &str) {
		self.bytes(value.as_bytes());
	}

	fn optional<T>(&mut self, value: Option<T>, write: impl FnOnce(&mut Self, T)) {
		self.number(value.is_some() as u64);
		if let Some(value) = value {
			write(self, value);
		}
	}

	fn texture(&mut self, value: &Option<String>) {
		self.optional(value.as_deref(), Self::content);
	}

	/// A content URI as the resource caches key it: a local file's with its stamp (a file rewritten
	/// under the same path draws anew), other URIs as they are.
	fn content(&mut self, uri: &str) {
		self.text(&keyed(uri));
	}

	fn appearance(&mut self, appearance: &SurfaceAppearance) {
		let SurfaceAppearance { color_map, normal_map, metalness_map, roughness_map, texture_pack, alpha_mode, color, emissive_mask, pixelated, emissive_strength, emissive_tint } =
			appearance;
		for texture in [color_map, normal_map, metalness_map, roughness_map, texture_pack, emissive_mask] {
			self.texture(texture);
		}
		self.number(*alpha_mode as u64);
		self.number(*pixelated as u64);
		self.vector(*color);
		self.floats(&[*emissive_strength]);
		self.vector(*emissive_tint);
	}

	fn geometry(&mut self, geometry: &Geometry) {
		match geometry {
			Geometry::Block => self.number(0),
			Geometry::Ball => self.number(1),
			Geometry::Cylinder => self.number(2),
			Geometry::Wedge => self.number(3),
			Geometry::CornerWedge => self.number(4),
			Geometry::Truss { style } => {
				self.number(5);
				self.number(*style as u64);
			}
			Geometry::Cone => self.number(10),
			Geometry::MeshPart { mesh, initial_size, fidelity } => {
				self.number(6);
				self.text(&keyed(mesh));
				self.vector(*initial_size);
				self.number(*fidelity as u64);
			}
			Geometry::Special { mesh_type, mesh, scale, offset } => {
				self.number(7);
				self.number(*mesh_type as u64);
				self.texture(mesh);
				self.vector(*scale);
				self.vector(*offset);
			}
			Geometry::Union { asset, mesh_data, initial_size, use_part_color, fidelity, smoothing } => {
				self.number(8);
				self.texture(asset);
				self.optional(mesh_data.as_ref(), |key, data| key.bytes(data));
				self.vector(*initial_size);
				self.number(*use_part_color as u64);
				self.number(*fidelity as u64);
				self.number(smoothing.to_bits() as u64);
			}
			Geometry::Collision { key, initial_size, .. } => {
				self.number(9);
				self.number(*key);
				self.vector(*initial_size);
			}
		}
	}

	fn part(&mut self, part: &Part) {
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
			// read by the collisions-only view, which makes parts of its own: no pixel of this part
			collision: _,
			adorned,
			// which instance it came from: no pixel either
			referent: _,
		} = part;
		self.text(path);
		self.text(class);
		self.frame(*cframe);
		self.vector(*size);
		self.geometry(geometry);
		self.vector(*color);
		self.number(*material as u64);
		self.optional(*own_material, |key, material| key.number(material as u64));
		self.text(material_variant);
		self.floats(&[*transparency, *reflectance]);
		self.number(*cast_shadow as u64);
		self.number(*shadow_only as u64);
		self.number(*double_sided as u64);
		self.texture(texture);
		self.vector(*vertex_color);
		self.optional(surface_appearance.as_ref(), Self::appearance);
		self.number(decals.len() as u64);
		for decal in decals {
			let crate::scene::Decal { face, texture, color, transparency, z_index, tiling, uv_offset, uv_scale, surface } = decal;
			self.number(*face as u64);
			self.content(texture);
			self.vector(*color);
			self.floats(&[*transparency]);
			self.floats(uv_offset);
			self.floats(uv_scale);
			let crate::scene::DecalSurface { normal_map, metalness_map, roughness_map, emissive_mask, emissive_strength, emissive_tint, rotation, pixelated, texture_pack } = surface;
			for map in [normal_map, metalness_map, roughness_map, emissive_mask, texture_pack] {
				self.texture(map);
			}
			self.vector(*emissive_tint);
			self.floats(&[*emissive_strength, *rotation]);
			self.number(*pixelated as u64);
			self.number(*z_index as u64);
			self.optional(tiling.as_ref(), |key, tiling| {
				let Tiling { studs_per_tile_u, studs_per_tile_v, offset_studs_u, offset_studs_v } = tiling;
				key.floats(&[*studs_per_tile_u, *studs_per_tile_v, *offset_studs_u, *offset_studs_v]);
			});
		}
		for surface in surfaces {
			self.number(*surface as u64);
		}
		self.optional(skeleton.as_ref(), |key, skeleton| {
			let crate::scene::Skeleton { bones, face } = skeleton.as_ref();
			let mut bones: Vec<_> = bones.iter().collect();
			bones.sort_by_key(|(name, _)| *name);
			key.number(bones.len() as u64);
			for (name, frame) in bones {
				key.text(name);
				key.frame(*frame);
			}
			key.optional(face.as_ref(), |key, face| key.floats(face));
		});
		self.optional(*body_part, |key, part| key.number(part as u64));
		self.number(*in_character as u64);
		self.optional(*ripples, |key, at| key.floats(&[at]));
		self.optional(adorned.as_ref(), |key, adorned| {
			let crate::scene::Adorned { lit, on_top, pixels, outline, facing } = adorned;
			key.number(*lit as u64);
			key.number(*facing as u64);
			key.floats(&[*pixels]);
			key.optional(*outline, |key, radius| key.floats(&[radius]));
			key.optional(*on_top, |key, order| key.number(order as i64 as u64));
		});
		self.optional(composite.as_ref(), |key, composite| {
			let crate::scene::character::Composite { layout, colors, pants, shirt, graphic, overlay } = composite;
			key.number(*layout as u64);
			key.number(colors.len() as u64);
			for color in colors {
				key.floats(color);
			}
			for layer in [pants, shirt, graphic, overlay] {
				key.optional(layer.as_ref(), |key, layer| {
					let crate::scene::character::Layer { image, tint } = layer;
					key.content(image);
					key.floats(tint);
				});
			}
		});
		// the material offsets drawn from it
		self.number(*seed);
	}

	fn materials(&mut self, materials: &Materials) {
		let Materials { use_2022, variants, overrides } = materials;
		self.number(*use_2022 as u64);
		self.number(variants.len() as u64);
		for variant in variants {
			let MaterialVariant {
				name,
				base_material,
				color_map,
				normal_map,
				metalness_map,
				roughness_map,
				emissive_mask,
				texture_pack,
				studs_per_tile,
				pattern,
				alpha_mode,
				emissive_strength,
				emissive_tint,
			} = variant;
			self.text(name);
			self.number(*base_material as u64);
			for texture in [color_map, normal_map, metalness_map, roughness_map, emissive_mask, texture_pack] {
				self.texture(texture);
			}
			self.floats(&[*studs_per_tile, *emissive_strength]);
			self.number(*pattern as u64);
			self.number(*alpha_mode as u64);
			self.vector(*emissive_tint);
		}
		self.number(overrides.len() as u64);
		for (material, name) in overrides {
			self.number(*material as u64);
			self.text(name);
		}
	}
}

/// A scene's key, and where each part's own key lies in it.
#[doc(hidden)]
pub struct SceneKey {
	/// Each part's encoding (one a scene before held shared, [`key`])
	pub parts: Vec<Arc<[u8]>>,
	/// What the parts' preparation reads from the scene beyond them: its materials, Neon share, light
	/// grid, ViewportFrame, Highlight membership and kept Glass
	pub tail: Vec<u8>,
	/// Hashed from the parts' and the tail's: keys whose hashes differ are different keys
	pub hash: u64,
	/// Stamped keys (`uri -> stamped_uri`) observed for local files while encoding this key (empty
	/// when the scene references no local files). Used to verify that every local resource loaded
	/// during preparation matches the key before caching a part or scene.
	pub local_keys: HashMap<String, String>,
	/// Local files hashed in full because their volume provided no trusted OS change token.
	pub untrusted_hashes: usize,
}

impl SceneKey {
	/// The same key: every part's bytes and the tail the same.
	pub fn same(&self, other: &SceneKey) -> bool {
		self.hash == other.hash && self.parts.len() == other.parts.len() && self.tail == other.tail && self.parts.iter().zip(&other.parts).all(|(a, b)| Arc::ptr_eq(a, b) || a[..] == b[..])
	}

	/// Its bytes: what a kept scene's preparation costs to keep its key.
	pub fn bytes(&self) -> u64 {
		(self.tail.len() + self.parts.iter().map(|part| part.len()).sum::<usize>()) as u64
	}

	/// All of it in one (the part count, each part's bytes, the tail), for comparisons in tests.
	#[doc(hidden)]
	pub fn flat(&self) -> Vec<u8> {
		let mut out = (self.parts.len() as u64).to_le_bytes().to_vec();
		for part in &self.parts {
			out.extend_from_slice(part);
		}
		out.extend_from_slice(&self.tail);
		out
	}
}

/// A clip's last frame's preparation, which its next frame's starts from (render::ClipKept): a part
/// whose key bytes and flags are the last frame's, under the same material configuration, is the
/// last frame's preparation of it, as the kept parts' table would give (the same bytes prepare the
/// same), found by comparing its bytes instead of hashing and looking up all of a map's; and where
/// the parts that changed draw as many instances and draws as before, the frame's draws and
/// instances are the last frame's with theirs written over, laid out exactly as anew.
#[derive(Default)]
#[doc(hidden)]
pub struct ClipGeometry {
	pub last: Mutex<Option<LastFrame>>,
}

#[doc(hidden)]
pub struct LastFrame {
	pub key: Arc<SceneKey>,
	pub context: Vec<u8>,
	pub flags: Vec<u8>,
	/// Each part's preparation may stand for a part with its key and flags within this clip
	pub reusable: Vec<bool>,
	/// Each part whose preparation depended on a failed or offline-fallback load (must check `retry`
	/// before clip-local reuse so expired or dropped failures are retried)
	pub had_failures: Vec<bool>,
	/// Until when failed parts in this clip-local frame stand for fresh preparations
	pub retry: Option<Retry>,
	pub geometry: Arc<PreparedGeometry>,
	/// The instances `geometry`'s buffer holds
	pub instances: Vec<InstanceData>,
	/// Each part's mesh box as drawn, and its first instance and draw
	pub drawn: Vec<Option<(Vec3, Vec3)>>,
	pub offsets: Vec<(u32, u32)>,
	/// Some of its parts were kept from an earlier scene and others changed
	pub moving: bool,
}

/// What a frame's preparation leaves for its clip's next frame besides its geometry ([`LastFrame`]).
#[doc(hidden)]
pub struct FramePieces {
	pub context: Vec<u8>,
	pub flags: Vec<u8>,
	pub reusable: Vec<bool>,
	pub had_failures: Vec<bool>,
	pub instances: Vec<InstanceData>,
	pub drawn: Vec<Option<(Vec3, Vec3)>>,
	pub offsets: Vec<(u32, u32)>,
}

impl FramePieces {
	pub fn finish(self, key: Arc<SceneKey>, geometry: Arc<PreparedGeometry>, moving: bool, retry: Option<Retry>) -> LastFrame {
		let FramePieces { context, flags, reusable, had_failures, instances, drawn, offsets } = self;
		LastFrame { key, context, flags, reusable, had_failures, retry, geometry, instances, drawn, offsets, moving }
	}
}

/// `R_OBJECT_CLIP_GEOMETRY`: `off` prepares every clip frame as a scene of its own, `check` also lays each
/// patched frame out anew and panics where they differ.
#[derive(Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum ClipGeometryMode {
	On,
	Off,
	Check,
}

#[doc(hidden)]
pub fn clip_geometry() -> ClipGeometryMode {
	static MODE: std::sync::OnceLock<ClipGeometryMode> = std::sync::OnceLock::new();
	*MODE.get_or_init(|| match std::env::var("R_OBJECT_CLIP_GEOMETRY").ok().as_deref().map(str::trim) {
		Some("off" | "0") => ClipGeometryMode::Off,
		Some("check") => ClipGeometryMode::Check,
		_ => ClipGeometryMode::On,
	})
}

/// A frame's parts laid out one after another: their instances, draws (each draw's instance and a
/// decal's order moved by where its part starts), each part's main draw, each draw's part, each
/// part's drawn box, and where each part's instances and draws start.
#[doc(hidden)]
pub struct Layout {
	pub instances: Vec<InstanceData>,
	pub draws: Vec<DrawItem>,
	pub part_draws: Vec<Option<(u32, usize)>>,
	pub draw_parts: Vec<u32>,
	pub drawn: Vec<Option<(Vec3, Vec3)>>,
	pub offsets: Vec<(u32, u32)>,
}

impl Layout {
	pub fn of(parts: &[Arc<PreparedPart>]) -> Self {
		let mut instances = Vec::with_capacity(parts.iter().map(|part| part.instances.len()).sum());
		let mut draws: Vec<DrawItem> = Vec::with_capacity(parts.iter().map(|part| part.draws.len()).sum());
		// each part's main draw (instance, index into draws), for its Highlights
		let mut part_draws: Vec<Option<(u32, usize)>> = Vec::with_capacity(parts.len());
		let mut draw_parts: Vec<u32> = Vec::with_capacity(draws.capacity());
		part_draws.resize(parts.len(), None);
		let mut drawn = vec![None; parts.len()];
		let mut offsets = vec![(0, 0); parts.len()];
		for index in draw_order(parts) {
			let part = &parts[index];
			let (instance, draw) = (instances.len() as u32, draws.len());
			offsets[index] = (instance, draw as u32);
			instances.extend_from_slice(&part.instances);
			draw_parts.extend(std::iter::repeat_n(index as u32, part.draws.len()));
			draws.extend(part.draws.iter().map(|item| placed(item, instance, draw)));
			part_draws[index] = part.main.map(|(main, index)| (main + instance, index + draw));
			drawn[index] = part.drawn;
		}
		Self { instances, draws, part_draws, draw_parts, drawn, offsets }
	}

	/// Where `self` and `other` differ, if they do (`R_OBJECT_CLIP_GEOMETRY=check`).
	pub fn difference(&self, other: &Layout) -> Option<String> {
		if bytemuck::cast_slice::<InstanceData, u8>(&self.instances) != bytemuck::cast_slice::<InstanceData, u8>(&other.instances) {
			return Some("instances".into());
		}
		if self.part_draws != other.part_draws || self.draw_parts != other.draw_parts || self.drawn != other.drawn || self.offsets != other.offsets || self.draws.len() != other.draws.len() {
			return Some("parts' draws, boxes or places".into());
		}
		self.draws.iter().zip(&other.draws).position(|(a, b)| !a.same(b)).map(|index| format!("draw {index}"))
	}
}

fn draw_cell(part: &PreparedPart) -> i64 {
	part.draws.first().map(|draw| draw.center.x / super::culling::CLUSTER_CELL.x).filter(|x| x.is_finite()).map_or(i64::MIN, |x| x.floor() as i64)
}

/// The order parts' draws go down in, and so which of two opaque faces in one plane shows where they overlap: the later
/// draw, as the depth test keeps the later of equal depths. Opaque parts of SmoothPlastic and Plastic go down before all others,
/// wherever they stand and whichever was made first: Studio 0.752.400 showed the other material over them in every
/// pair tried in four sessions (22 materials over each in three of them), made first and last, and in one of the sessions from
/// either side of the cell edge at X 0 too (the scene board's coplanar/twin-neon-plastic, Neon made first and SmoothPlastic after it, shows the
/// Neon in 0.751). The other materials' order among themselves, and that of SmoothPlastic and Plastic, held through a
/// session and changed in the next, so they are not told apart: a Roblox client draws the parts of
/// one world cell ([`super::culling::CLUSTER_CELL`] along X: 128 studs from 0) in the order they were made and the cells
/// along +X after those before them (the scene board's coplanar group, two sessions each: panels at X -1 and +1, either side
/// of the cell edge at 0, show the +X panel whichever was made first, at 6 to 1,600 studs; panels at +5 and +7, and at -21
/// and -19, each pair inside one cell, show the one made last; two parts in one place the one made last; notes/render.md
/// "Coplanar faces"). Which order cells apart along Y or Z take is not known, so only X's cell decides. See-through parts keep their
/// places among each other whatever their material: what blends is sorted by distance and size, and ties go by these places.
pub(super) fn draw_order(parts: &[Arc<PreparedPart>]) -> Vec<usize> {
	let mut order: Vec<((bool, i64), usize)> = parts.iter().enumerate().map(|(index, part)| (draw_group(part), index)).collect();
	order.sort_unstable();
	order.into_iter().map(|(_, index)| index).collect()
}

/// Whether a part goes down before all others in [`draw_order`]: an opaque one of SmoothPlastic or Plastic.
#[doc(hidden)]
pub fn lies_under(part: &PreparedPart) -> bool {
	part.plain && part.main.and_then(|(_, main)| part.draws.get(main)).is_some_and(|draw| !draw.transparent)
}

/// What decides a part's place in [`draw_order`] before the order the parts were made in: whether it lies under the others, then its
/// cell along X.
#[doc(hidden)]
pub fn draw_group(part: &PreparedPart) -> (bool, i64) {
	(!lies_under(part), draw_cell(part))
}

/// With unchanged counts, a move preserves the layout if the new key still fits between
/// the two adjacent owners. Check each changed key against the final positions of its neighbors.
/// Empty parts have no slots to check, so rebuild on entering or leaving their sentinel cell.
#[doc(hidden)]
pub fn fits_draw_slot(parts: &[Arc<PreparedPart>], owners: &[u32], pos: usize, first: u32, old: (bool, i64)) -> bool {
	let group = draw_group(&parts[pos]);
	if group == old {
		return true;
	}
	if group.1 == i64::MIN || old.1 == i64::MIN {
		return false;
	}
	let start = first as usize;
	let end = start + parts[pos].draws.len();
	let key = |slot: usize| {
		let index = owners[slot] as usize;
		(draw_group(&parts[index]), index)
	};
	(start == 0 || key(start - 1) < (group, pos)) && (end == owners.len() || (group, pos) < key(end))
}

/// A part's draw placed after the instances and draws before its part.
#[doc(hidden)]
pub fn placed(item: &DrawItem, instance: u32, draw: usize) -> DrawItem {
	let mut item = item.clone();
	item.instance += instance;
	if item.decal {
		item.decal_order.0 += draw as u32;
	}
	item
}

impl LastFrame {
	/// This frame's layout, the last frame's with the parts not `reused` written over: `None` when
	/// one of those draws a number of instances or draws other than the last frame's part there, or takes
	/// another place in [`draw_order`].
	pub fn patched(&self, parts: &[Arc<PreparedPart>], reused: &[bool]) -> Option<Layout> {
		let last = &self.geometry.parts;
		if last.len() != parts.len() || self.offsets.len() != parts.len() {
			return None;
		}
		let changed: Vec<usize> = (0..parts.len()).filter(|&position| !reused[position]).collect();
		// Offsets also encode the order of equal-depth draws. Crossing a cell edge or taking another
		// material can change that order even when both parts still draw the same number of faces.
		if changed.iter().any(|&position| {
			let (part, old) = (&parts[position], &last[position]);
			part.instances.len() != old.instances.len() || part.draws.len() != old.draws.len() || draw_group(part) != draw_group(old)
		}) {
			return None;
		}
		let mut instances = self.instances.clone();
		let mut draws = self.geometry.draws.clone();
		let mut part_draws = self.geometry.part_draws.clone();
		let mut drawn = self.drawn.clone();
		for position in changed {
			let part = &parts[position];
			let (instance, draw) = self.offsets[position];
			let (first, start) = (instance as usize, draw as usize);
			instances[first..first + part.instances.len()].copy_from_slice(&part.instances);
			for (index, item) in part.draws.iter().enumerate() {
				draws[start + index] = placed(item, instance, start);
			}
			part_draws[position] = part.main.map(|(main, index)| (main + instance, index + start));
			drawn[position] = part.drawn;
		}
		Some(Layout { instances, draws, part_draws, draw_parts: self.geometry.draw_parts.clone(), drawn, offsets: self.offsets.clone() })
	}

	/// Whether part `position` of `key` (with `flags`, under the same material configuration) is this
	/// frame's part there.
	pub fn same_part(&self, position: usize, key: &SceneKey, flags: &[u8], failures_hold: bool) -> bool {
		self.reusable.get(position).copied().unwrap_or(false)
			&& (failures_hold || !self.had_failures.get(position).copied().unwrap_or(false))
			&& self.flags.get(position) == flags.get(position)
			&& self.key.parts.get(position).is_some_and(|bytes| Arc::ptr_eq(bytes, &key.parts[position]) || bytes[..] == key.parts[position][..])
	}

	/// Looks up unchanged parts from this clip-local frame by `(part key bytes, flags)` when the part
	/// count changed between frames (e.g. parts spawning or despawning mid-clip), so unchanged parts
	/// are not re-prepared from scratch.
	pub fn lookup_by_key(&self, key: &SceneKey, flags: &[u8], failures_hold: bool) -> Vec<Option<Arc<PreparedPart>>> {
		let mut index: HashMap<(&[u8], u8), usize, foldhash::fast::RandomState> = HashMap::with_capacity_and_hasher(self.key.parts.len(), foldhash::fast::RandomState::default());
		for position in 0..self.key.parts.len() {
			if self.reusable.get(position).copied().unwrap_or(false)
				&& (failures_hold || !self.had_failures.get(position).copied().unwrap_or(false))
				&& let Some(&flag) = self.flags.get(position)
			{
				index.entry((&self.key.parts[position][..], flag)).or_insert(position);
			}
		}
		key.parts
			.iter()
			.zip(flags)
			.map(|(part_key, &flag)| index.get(&(&part_key[..], flag)).map(|&position| self.geometry.parts[position].clone()))
			.collect()
	}
}

/// What a part's preparation reads beyond the part itself (the rest of its key is the part's own
/// encoding and its flags in the scene).
#[doc(hidden)]
pub fn part_context(materials: &Materials, neon_share: f32, viewport: bool, surface_maps: bool, play: bool) -> Vec<u8> {
	let mut key = Key::default();
	key.materials(materials);
	key.floats(&[neon_share]);
	key.number(viewport as u64);
	key.number(surface_maps as u64);
	key.number(play as u64);
	key.0
}

thread_local! {
	/// Whether the part being encoded names a local file (its key carries the file's stamp then,
	/// which can change while the part does not: [`key`] encodes such a part every time).
	static LOCAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
	/// While [`key`] encodes a scene's parts: the local files' URIs it met, each with its file's stamp
	/// as [`keyed`] writes it, read once a key rather than once for every part naming the file (a scene
	/// of 3,000 parts, 800 of them naming 20 files, read the stamps 2,000 times a frame: 26 ms of its
	/// key's 27)
	#[doc(hidden)]
	pub static STAMPED: std::cell::RefCell<Option<HashMap<String, (String, bool)>>> = const { std::cell::RefCell::new(None) };
}

/// A content URI as [`Key::content`] writes it, noting a local file's.
fn keyed(uri: &str) -> String {
	if !super::names_local_file(uri) {
		return super::content_key(uri);
	}
	LOCAL.set(true);
	STAMPED.with_borrow_mut(|stamped| {
		let Some(stamped) = stamped else {
			return super::content_key(uri);
		};
		if let Some((keyed, _)) = stamped.get(uri) {
			return keyed.clone();
		}
		let (keyed, untrusted) = super::content_key_checked(uri);
		stamped.insert(uri.to_string(), (keyed.clone(), untrusted));
		keyed
	})
}

/// [`STAMPED`] for as long as it lives (a panic past it leaves no stamps behind for later keys).
struct Stamping;

impl Stamping {
	fn start() -> Self {
		STAMPED.set(Some(HashMap::new()));
		Self
	}

	fn finish(self) -> (HashMap<String, String>, usize) {
		let map = STAMPED.take().unwrap_or_default();
		std::mem::forget(self);
		let mut untrusted = 0usize;
		let keys = map
			.into_iter()
			.map(|(uri, (stamped, is_untrusted))| {
				untrusted += usize::from(is_untrusted);
				(uri, stamped)
			})
			.collect();
		(keys, untrusted)
	}
}

impl Drop for Stamping {
	fn drop(&mut self) {
		STAMPED.set(None);
	}
}

/// The key bytes of parts encoded lately, by the part's `Arc` ([`key`]): a clip's frames take its
/// map's parts again and again (scene::extract::RootReuse, each producer document its own `Arc`s).
/// Each entry holds a `Weak` of its part, so its allocation is never another part's while the entry
/// lives, and a part whose `Arc` is the entry's is the part encoded (`Arc::make_mut` of a part held
/// only once moves it elsewhere when weak references exist; shared, it copies it). Equal bytes are
/// held once (`interned`), so the documents' copies of a map share them.
#[derive(Default)]
struct PartKeys {
	at: HashMap<usize, PartKey, foldhash::fast::RandomState>,
	interned: HashMap<u64, Vec<Arc<[u8]>>, foldhash::fast::RandomState>,
	/// The entries past which the dead ones (their part dropped) go
	sweep_at: usize,
}

/// A part held weakly, its key bytes and their hash.
type PartKey = (std::sync::Weak<Part>, Arc<[u8]>, u64);

static PART_KEYS: parking_lot::Mutex<Option<PartKeys>> = parking_lot::Mutex::new(None);

/// Lets go of the parts' keys kept for later scenes (a quiet service's); returns their bytes.
#[doc(hidden)]
pub fn release_part_keys() -> u64 {
	PART_KEYS.lock().take().map_or(0, |keys| keys.interned.values().flatten().map(|bytes| bytes.len() as u64).sum::<u64>() + (keys.at.len() * std::mem::size_of::<Part>()) as u64)
}

#[doc(hidden)]
pub fn key(scene: &Scene, neon_share: f32, light_grid: bool) -> Arc<SceneKey> {
	let kept = scene.parts.len() >= KEYS_KEPT_FROM;
	// the parts encoded lately (the same `Arc`s) have the bytes they had then
	let found: Vec<Option<(Arc<[u8]>, u64)>> = match kept {
		true => {
			let cache = PART_KEYS.lock();
			match cache.as_ref() {
				Some(cache) => scene.parts.iter().map(|part| cache.at.get(&(Arc::as_ptr(part) as usize)).map(|(_, bytes, hash)| (bytes.clone(), *hash))).collect(),
				None => vec![None; scene.parts.len()],
			}
		}
		false => vec![None; scene.parts.len()],
	};
	let mut parts: Vec<Arc<[u8]>> = Vec::with_capacity(scene.parts.len());
	let mut hashes = Vec::with_capacity(scene.parts.len());
	// the parts encoded now that can be found by their `Arc` later (no local file)
	let mut fresh: Vec<usize> = Vec::new();
	let mut encoded = Key(Vec::with_capacity(512));
	let stamping = Stamping::start();
	for (index, (part, found)) in scene.parts.iter().zip(found).enumerate() {
		match found {
			Some((bytes, hash)) => {
				parts.push(bytes);
				hashes.push(hash);
			}
			None => {
				LOCAL.set(false);
				encoded.0.clear();
				encoded.part(part);
				hashes.push(hash_bytes(&encoded.0));
				parts.push(Arc::from(&encoded.0[..]));
				if kept && !LOCAL.get() {
					fresh.push(index);
				}
			}
		}
	}
	if !fresh.is_empty() {
		let mut cache = PART_KEYS.lock();
		let cache = cache.get_or_insert_with(PartKeys::default);
		for index in fresh {
			let (bytes, hash) = (&mut parts[index], hashes[index]);
			let same = cache.interned.entry(hash).or_default();
			match same.iter().find(|known| known[..] == bytes[..]) {
				Some(known) => *bytes = known.clone(),
				None => same.push(bytes.clone()),
			}
			cache.at.insert(Arc::as_ptr(&scene.parts[index]) as usize, (Arc::downgrade(&scene.parts[index]), bytes.clone(), hash));
		}
		if cache.at.len() > cache.sweep_at {
			cache.at.retain(|_, (part, _, _)| part.strong_count() > 0);
			cache.interned.retain(|_, same| {
				same.retain(|bytes| Arc::strong_count(bytes) > 1);
				!same.is_empty()
			});
			cache.sweep_at = (cache.at.len() * 2).max(65_536);
		}
	}
	if clip_geometry() == ClipGeometryMode::Check {
		for (part, bytes) in scene.parts.iter().zip(&parts) {
			let mut anew = Key::default();
			anew.part(part);
			assert!(anew.0[..] == bytes[..], "a part's key bytes found by its Arc differ from those made anew");
		}
	}
	let mut tail = Key::default();
	tail.materials(&scene.materials);
	let (local_keys, untrusted_hashes) = stamping.finish();
	tail.floats(&[neon_share]);
	tail.number(light_grid as u64);
	// a ViewportFrame's MeshParts draw their vertex alpha (TEX_VERTEX_ALPHA)
	tail.number(scene.environment.viewport.is_some() as u64);
	// Highlight membership can keep otherwise invisible parts drawing. Its style is per frame.
	tail.number(scene.highlights.len() as u64);
	for highlight in &scene.highlights {
		tail.number(highlight.parts.len() as u64);
		for part in &highlight.parts {
			tail.number(*part as u64);
		}
	}
	tail.number(scene.kept_glass.len() as u64);
	for part in &scene.kept_glass {
		tail.number(*part as u64);
	}
	// the whole key's hash from its parts' (and their count) and the tail's
	let mut whole = Vec::with_capacity(8 * (hashes.len() + 2));
	whole.extend_from_slice(&(parts.len() as u64).to_le_bytes());
	for hash in &hashes {
		whole.extend_from_slice(&hash.to_le_bytes());
	}
	whole.extend_from_slice(&hash_bytes(&tail.0).to_le_bytes());
	let hash = hash_bytes(&whole);
	Arc::new(SceneKey { parts, tail: tail.0, hash, local_keys, untrusted_hashes })
}

/// Scenes this many parts or more keep their parts' keys for later scenes (a clip's frames; a small
/// scene encodes in no time).
const KEYS_KEPT_FROM: usize = 256;

/// Bytes hashed (foldhash with a fixed seed), to tell keys apart before comparing them whole.
fn hash_bytes(bytes: &[u8]) -> u64 {
	use std::hash::{BuildHasher, Hasher};
	let mut hasher = foldhash::quality::FixedState::with_seed(0x726f_725f_6b65_7973).build_hasher();
	hasher.write(bytes);
	hasher.finish()
}



