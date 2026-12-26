//! What the crate `effects` has of `render::live_gpu`, which itself is in `render`

use super::*;
use bytemuck::Zeroable;
use crate::render::in_draw::TEX_DECAL;
use crate::render::in_draw::TEX_DECAL_FACE_ONLY;
use crate::render::in_draw::TEX_DECAL_MESH_UV;
use crate::render::in_draw::TEX_DECAL_TILED;
use crate::render::in_draw::decal_runs;
use crate::render::in_draw::names_local_file;
use crate::render::in_light::EffectBindings;
use crate::render::in_light::LightData;
use glam::Affine3A;
use glam::Mat4;
use glam::Vec3;
use glam::Vec3A;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::hash::BuildHasher;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;
use std::time::Instant;
use super::super::highlights::PreparedHighlights;
use super::super::ids::IdPipelines;

/// Per-clip cache of [`PreparedHighlights`] so unchanged Highlights do not allocate a new GPU id
/// buffer and bind group every frame.
#[doc(hidden)]
pub struct CachedHighlights {
	styles: Vec<Highlight>,
	part_draws: Vec<Option<(u32, usize)>>,
	instance_count: usize,
	prepared: Option<Arc<PreparedHighlights>>,
}

impl CachedHighlights {
	#[doc(hidden)]
	pub fn get_or_build(
		slot: &mut Option<Self>,
		device: &wgpu::Device,
		pipelines: &IdPipelines,
		highlights: &[Highlight],
		part_draws: &[Option<(u32, usize)>],
		instance_count: usize,
	) -> Option<Arc<PreparedHighlights>> {
		let capped = &highlights[..highlights.len().min(255)];
		if let Some(cached) = slot.as_ref()
			&& cached.instance_count == instance_count
			&& cached.styles == capped
		{
			let mut cursor = 0usize;
			let mut draws_match = true;
			'outer: for h in capped {
				for &part in &h.parts {
					let current = part_draws.get(part).copied().flatten();
					if cached.part_draws.get(cursor).copied().flatten() != current {
						draws_match = false;
						break 'outer;
					}
					cursor += 1;
				}
			}
			if draws_match && cursor == cached.part_draws.len() {
				return cached.prepared.clone();
			}
		}
		let mut sig = Vec::new();
		for h in capped {
			for &part in &h.parts {
				sig.push(part_draws.get(part).copied().flatten());
			}
		}
		let prepared = PreparedHighlights::new(device, pipelines, highlights, part_draws, instance_count).map(Arc::new);
		*slot = Some(Self { styles: capped.to_vec(), part_draws: sig, instance_count, prepared: prepared.clone() });
		prepared
	}
}

/// The groups of the emitters that read one texture, by their detail's and warp's textures.
type ParticleGroupEntries = Vec<(Option<String>, Option<String>, particles::ParticleGroup)>;
/// An emitter's textures: its own, its detail's, its warp's.
type ParticleKey = (Option<String>, Option<String>, Option<String>);
type BeamGroupEntry = (Option<Arc<wgpu::BindGroup>>, Option<String>);

fn particle_key(emitter: &ParticleEmitter) -> ParticleKey {
	let (detail, warp) = emitter.layer_textures();
	(emitter.texture.clone(), detail.map(str::to_string), warp.map(str::to_string))
}

fn same_particle_key(emitter: &ParticleEmitter, key: &ParticleKey) -> bool {
	let (detail, warp) = emitter.layer_textures();
	emitter.texture.as_deref() == key.0.as_deref() && detail == key.1.as_deref() && warp == key.2.as_deref()
}

/// Whether one of an emitter's textures is a local file (whose stamp only the full `effect_hash` checks).
fn particle_reads_local_file(emitter: &ParticleEmitter) -> bool {
	let (detail, warp) = emitter.layer_textures();
	[emitter.texture.as_deref(), detail, warp].into_iter().flatten().any(|uri| !is_remote_uri_fast(uri) && names_local_file(uri))
}

/// Zero-alloc fast check + per-URI bind-group cache for `ClipKept::effects_fast` when no effect
/// references a local file.
#[doc(hidden)]
pub struct FastEffectBindings {
	pub sig: (u64, u64, usize, usize, usize),
	pub levels_version: u64,
	pub all_base_zero: bool,
	pub offline_view: bool,
	pub live_retry: Option<(Instant, u64)>,
	pub bindings: Arc<EffectBindings>,
	particle_keys: Vec<ParticleKey>,
	beam_keys: Vec<Option<String>>,
	trail_keys: Vec<Option<String>>,
	particle_missing: Vec<bool>,
	beam_missing: Vec<bool>,
	trail_missing: Vec<bool>,
	particle_none: ParticleGroupEntries,
	particle_uri: HashMap<String, ParticleGroupEntries>,
	beam_none: Option<BeamGroupEntry>,
	beam_uri: HashMap<String, BeamGroupEntry>,
	trail_none: Option<BeamGroupEntry>,
	trail_uri: HashMap<String, BeamGroupEntry>,
	held: Vec<(Arc<resources::GpuTexture>, wgpu::TextureView)>,
}

impl FastEffectBindings {
	/// The cached group of an emitter with these textures.
	fn particle_entry(&self, emitter: &ParticleEmitter) -> Option<&particles::ParticleGroup> {
		let entries = match emitter.texture.as_deref() {
			None => &self.particle_none,
			Some(uri) => self.particle_uri.get(uri)?,
		};
		let (detail, warp) = emitter.layer_textures();
		entries.iter().find(|(d, w, _)| d.as_deref() == detail && w.as_deref() == warp).map(|(_, _, entry)| entry)
	}

	fn retry_holds(&self, now: Instant, dropped: u64) -> bool {
		let retry_ok = self.bindings.retry.is_none_or(|retry| retry.holds(now, dropped));
		let live_ok = self.live_retry.is_none_or(|(until, was_dropped)| now < until && dropped == was_dropped);
		retry_ok && live_ok
	}

	/// O(effects) zero-hash, zero-alloc incremental reuse: returns cached `EffectBindings` directly
	/// when all effect URIs match, patches ONLY changed indices in place via `Arc::make_mut` when
	/// lengths match and all changed URIs are cached (zero `HashSet`/vec allocations), or assembles
	/// from cached per-URI bind groups when lengths change. Returns `None` if any URI is a local
	/// file or unseen in the per-URI cache.
	#[doc(hidden)]
	pub fn try_reuse_fast(
		&mut self,
		scene: &Scene,
		levels_now: u64,
		offline_view: bool,
		now: Instant,
		dropped: u64,
	) -> Option<Arc<EffectBindings>> {
		// Once every held effect texture is at base level 0 (`load_whole_in`), its `TextureView`
		// is permanently immutable, so unrelated material textures bumping global `levels_version`
		// never invalidate these effect bind groups.
		if (!self.all_base_zero && self.levels_version != levels_now)
			|| self.offline_view != offline_view
			|| (self.bindings.offline_only && !offline_view)
			|| !self.retry_holds(now, dropped)
		{
			return None;
		}
		// Super-fast in-place path when counts match: zero hashing/allocations even if other unchanged
		// effects have missing-texture warnings, as long as changed slots neither had nor add warnings.
		if scene.particles.len() == self.particle_keys.len()
			&& scene.beams.len() == self.beam_keys.len()
			&& scene.trails.len() == self.trail_keys.len()
		{
			let mut changed_p: Vec<(usize, particles::ParticleGroup)> = Vec::new();
			let mut changed_b: Vec<(usize, Option<Arc<wgpu::BindGroup>>)> = Vec::new();
			let mut changed_t: Vec<(usize, Option<Arc<wgpu::BindGroup>>)> = Vec::new();
			let mut fell_back_missing = false;

			for (i, (emitter, key)) in scene.particles.iter().zip(&self.particle_keys).enumerate() {
				if same_particle_key(emitter, key) {
					continue;
				}
				if particle_reads_local_file(emitter) {
					return None;
				}
				let entry = self.particle_entry(emitter)?;
				if self.particle_missing[i] || !entry.reasons.is_empty() {
					fell_back_missing = true;
					break;
				}
				changed_p.push((i, entry.clone()));
			}
			if !fell_back_missing {
				for (i, (beam, prev_uri)) in scene.beams.iter().zip(&self.beam_keys).enumerate() {
					if beam.texture.as_deref() == prev_uri.as_deref() {
						continue;
					}
					if let Some(uri) = beam.texture.as_deref()
						&& !is_remote_uri_fast(uri)
						&& names_local_file(uri)
					{
						return None;
					}
					let entry = match beam.texture.as_deref() {
						None => self.beam_none.as_ref()?,
						Some(uri) => self.beam_uri.get(uri)?,
					};
					if self.beam_missing[i] || entry.1.is_some() {
						fell_back_missing = true;
						break;
					}
					changed_b.push((i, entry.0.clone()));
				}
			}
			if !fell_back_missing {
				for (i, (trail, prev_uri)) in scene.trails.iter().zip(&self.trail_keys).enumerate() {
					if trail.texture.as_deref() == prev_uri.as_deref() {
						continue;
					}
					if let Some(uri) = trail.texture.as_deref()
						&& !is_remote_uri_fast(uri)
						&& names_local_file(uri)
					{
						return None;
					}
					let entry = match trail.texture.as_deref() {
						None => self.trail_none.as_ref()?,
						Some(uri) => self.trail_uri.get(uri)?,
					};
					if self.trail_missing[i] || entry.1.is_some() {
						fell_back_missing = true;
						break;
					}
					changed_t.push((i, entry.0.clone()));
				}
			}
			if !fell_back_missing {
				if changed_p.is_empty() && changed_b.is_empty() && changed_t.is_empty() {
					return Some(self.bindings.clone());
				}
				let bindings = Arc::make_mut(&mut self.bindings);
				bindings.hash = 0;
				bindings.held.clear();
				self.sig = (0, 0, usize::MAX, usize::MAX, usize::MAX);
				for (i, val) in changed_p {
					bindings.particles[i] = val;
					self.particle_keys[i] = particle_key(&scene.particles[i]);
				}
				for (i, val) in changed_b {
					bindings.beams[i] = val;
					self.beam_keys[i] = scene.beams[i].texture.clone();
				}
				for (i, val) in changed_t {
					bindings.trails[i] = val;
					self.trail_keys[i] = scene.trails[i].texture.clone();
				}
				return Some(self.bindings.clone());
			}
		}

		// Length changed or missing-asset entries present: verify no local files and assemble from cached maps.
		let sig = effect_fast_signature(scene)?;
		if self.sig == sig
			&& scene.particles.len() == self.particle_keys.len()
			&& scene.beams.len() == self.beam_keys.len()
			&& scene.trails.len() == self.trail_keys.len()
		{
			return Some(self.bindings.clone());
		}
		let mut particles = Vec::with_capacity(scene.particles.len());
		let mut beams = Vec::with_capacity(scene.beams.len());
		let mut trails = Vec::with_capacity(scene.trails.len());
		let mut missing = Vec::new();
		// each texture's reason once, however many emitters and groups share it, as a fresh render reports it
		let mut reported_p: std::collections::HashSet<&particles::LoadedAs> = std::collections::HashSet::new();
		let mut reported_b: std::collections::HashSet<Option<&str>> = std::collections::HashSet::new();
		let mut reported_t: std::collections::HashSet<Option<&str>> = std::collections::HashSet::new();

		let mut particle_missing = Vec::with_capacity(scene.particles.len());
		let mut beam_missing = Vec::with_capacity(scene.beams.len());
		let mut trail_missing = Vec::with_capacity(scene.trails.len());
		for emitter in &scene.particles {
			let entry = self.particle_entry(emitter)?;
			particle_missing.push(!entry.reasons.is_empty());
			for (_, why) in entry.reasons.iter().filter(|(loaded_as, _)| reported_p.insert(loaded_as)) {
				missing.push(format!("{}: {why}", emitter.path));
			}
			particles.push(entry.clone());
		}
		for beam in &scene.beams {
			let entry = match beam.texture.as_deref() {
				None => self.beam_none.as_ref()?,
				Some(uri) => self.beam_uri.get(uri)?,
			};
			beam_missing.push(entry.1.is_some());
			if let Some(why) = &entry.1
				&& reported_b.insert(beam.texture.as_deref())
			{
				missing.push(format!("{}: {why}", beam.path));
			}
			beams.push(entry.0.clone());
		}
		for trail in &scene.trails {
			let entry = match trail.texture.as_deref() {
				None => self.trail_none.as_ref()?,
				Some(uri) => self.trail_uri.get(uri)?,
			};
			trail_missing.push(entry.1.is_some());
			if let Some(why) = &entry.1
				&& reported_t.insert(trail.texture.as_deref())
			{
				missing.push(format!("{}: {why}", trail.path));
			}
			trails.push(entry.0.clone());
		}

		let made = Arc::new(EffectBindings {
			hash: 0,
			held: Vec::new(),
			particles,
			beams,
			trails,
			missing,
			retry: self.bindings.retry,
			offline_only: self.bindings.offline_only,
		});
		self.sig = sig;
		self.particle_keys = scene.particles.iter().map(particle_key).collect();
		self.beam_keys = scene.beams.iter().map(|b| b.texture.clone()).collect();
		self.trail_keys = scene.trails.iter().map(|t| t.texture.clone()).collect();
		self.particle_missing = particle_missing;
		self.beam_missing = beam_missing;
		self.trail_missing = trail_missing;
		self.bindings = made.clone();
		Some(made)
	}

	/// Merges a freshly built [`EffectBindings`] into the per-clip fast cache, retaining previously
	/// seen per-URI bind groups while `levels_version` and `offline_view` hold.
	#[allow(clippy::too_many_arguments)]
	#[doc(hidden)]
	pub fn merge_into(
		slot: &mut Option<Self>,
		scene: &Scene,
		sig: (u64, u64, usize, usize, usize),
		levels_version: u64,
		offline_view: bool,
		live_retry: Option<(Instant, u64)>,
		bindings: Arc<EffectBindings>,
		loaded_by_uri: Option<&HashMap<String, Arc<resources::GpuTexture>>>,
	) {
		let bindings_base_zero = bindings.held.iter().all(|(tex, _)| tex.held().is_some_and(|h| h.base == 0));
		let reuse_maps = slot.as_ref().is_some_and(|prev| prev.offline_view == offline_view && (prev.all_base_zero || prev.levels_version == levels_version));
		let particle_keys: Vec<ParticleKey> = scene.particles.iter().map(particle_key).collect();
		let beam_keys: Vec<Option<String>> = scene.beams.iter().map(|b| b.texture.clone()).collect();
		let trail_keys: Vec<Option<String>> = scene.trails.iter().map(|t| t.texture.clone()).collect();
		let fast = if reuse_maps {
			let fast = slot.as_mut().expect("checked above");
			fast.sig = sig;
			fast.levels_version = levels_version;
			fast.all_base_zero &= bindings_base_zero;
			fast.live_retry = live_retry;
			fast.bindings = bindings.clone();
			fast.particle_keys = particle_keys;
			fast.beam_keys = beam_keys;
			fast.trail_keys = trail_keys;
			fast.particle_missing.clear();
			fast.beam_missing.clear();
			fast.trail_missing.clear();
			fast
		} else {
			*slot = Some(Self {
				sig,
				levels_version,
				all_base_zero: bindings_base_zero,
				offline_view,
				live_retry,
				bindings: bindings.clone(),
				particle_keys,
				beam_keys,
				trail_keys,
				particle_missing: Vec::with_capacity(scene.particles.len()),
				beam_missing: Vec::with_capacity(scene.beams.len()),
				trail_missing: Vec::with_capacity(scene.trails.len()),
				particle_none: Vec::new(),
				particle_uri: HashMap::new(),
				beam_none: None,
				beam_uri: HashMap::new(),
				trail_none: None,
				trail_uri: HashMap::new(),
				held: Vec::new(),
			});
			slot.as_mut().expect("just inserted")
		};

		// Keep any newly held textures alive for the clip so cached BindGroups stay backed.
		for (tex, view) in &bindings.held {
			if !fast.held.iter().any(|(existing, _)| existing.id == tex.id) {
				fast.held.push((tex.clone(), view.clone()));
			}
		}

		for (emitter, group) in scene.particles.iter().zip(&bindings.particles) {
			fast.particle_missing.push(!group.reasons.is_empty());
			let (detail, warp) = emitter.layer_textures();
			let entries = match emitter.texture.as_deref() {
				None => &mut fast.particle_none,
				Some(uri) => fast.particle_uri.entry(uri.to_string()).or_default(),
			};
			match entries.iter_mut().find(|(d, w, _)| d.as_deref() == detail && w.as_deref() == warp) {
				Some(slot) => slot.2 = group.clone(),
				None => entries.push((detail.map(str::to_string), warp.map(str::to_string), group.clone())),
			}
		}
		for (beam, group) in scene.beams.iter().zip(&bindings.beams) {
			let reason = if let Some(loaded_map) = loaded_by_uri {
				beam.texture.as_deref().and_then(|key| loaded_map.get(key)).and_then(|t| t.stand_in.as_deref().map(str::to_string))
			} else {
				None
			};
			fast.beam_missing.push(reason.is_some());
			let entry = (group.clone(), reason);
			match beam.texture.as_deref() {
				None => fast.beam_none = Some(entry),
				Some(uri) => {
					fast.beam_uri.insert(uri.to_string(), entry);
				}
			}
		}
		for (trail, group) in scene.trails.iter().zip(&bindings.trails) {
			let reason = if let Some(loaded_map) = loaded_by_uri {
				trail.texture.as_deref().and_then(|key| loaded_map.get(key)).and_then(|t| t.stand_in.as_deref().map(str::to_string))
			} else {
				None
			};
			fast.trail_missing.push(reason.is_some());
			let entry = (group.clone(), reason);
			match trail.texture.as_deref() {
				None => fast.trail_none = Some(entry),
				Some(uri) => {
					fast.trail_uri.insert(uri.to_string(), entry);
				}
			}
		}
	}
}

#[inline]
#[doc(hidden)]
pub fn is_remote_uri_fast(uri: &str) -> bool {
	uri.is_empty()
		|| uri.starts_with("rbxassetid://")
		|| uri.starts_with("rbxasset://")
		|| uri.starts_with("http://")
		|| uri.starts_with("https://")
		|| uri.bytes().all(|b| b.is_ascii_digit())
}

/// Computes a zero-allocation 128-bit signature of every effect's texture URI (an emitter's detail's
/// and warp's too) in order, returning `None` if any effect names a local file
/// (so local files always run full stamp-checked `effect_hash`).
#[doc(hidden)]
pub fn effect_fast_signature(scene: &Scene) -> Option<(u64, u64, usize, usize, usize)> {
	let mut h1 = foldhash::quality::FixedState::with_seed(0x9e37_79b9_7f4a_7c15).build_hasher();
	let mut h2 = foldhash::quality::FixedState::with_seed(0xd1b5_4a32_d192_ed03).build_hasher();
	let mut feed = |uri: Option<&str>, tag: u8| -> bool {
		tag.hash(&mut h1);
		tag.hash(&mut h2);
		match uri {
			None => {
				false.hash(&mut h1);
				false.hash(&mut h2);
				true
			}
			Some(uri) => {
				if !is_remote_uri_fast(uri) && names_local_file(uri) {
					return false;
				}
				true.hash(&mut h1);
				true.hash(&mut h2);
				uri.hash(&mut h1);
				uri.hash(&mut h2);
				true
			}
		}
	};
	for emitter in &scene.particles {
		let (detail, warp) = emitter.layer_textures();
		if !feed(emitter.texture.as_deref(), 1) || !feed(detail, 5) || !feed(warp, 6) {
			return None;
		}
	}
	for beam in &scene.beams {
		if !feed(beam.texture.as_deref(), 3) {
			return None;
		}
	}
	for trail in &scene.trails {
		if !feed(trail.texture.as_deref(), 4) {
			return None;
		}
	}
	Some((h1.finish(), h2.finish(), scene.particles.len(), scene.beams.len(), scene.trails.len()))
}

/// Incremental cache of `Scene::framing_bounds_drawn` that updates in O(dirty) when moving parts
/// stay on the same side of the median / 90th-percentile distance quantiles and do not shrink an
/// extreme boundary, matching `Scene::framing_bounds_drawn` bit-for-bit.
#[doc(hidden)]
pub struct BoundsCache {
	middle: Vec3,
	p90_dist: f32,
	limit: f32,
	#[doc(hidden)]
	pub bounds: Option<(Vec3, Vec3)>,
	centers: Vec<Vec3>,
	boxes: Vec<(Vec3, Vec3)>,
}

#[inline]
fn part_world_box(part: &Part, drawn: Option<(Vec3, Vec3)>) -> (Vec3, Vec3) {
	let half = part.size * 0.5;
	let (low, high) = drawn.unwrap_or((-half, half));
	let center = Vec3::from(part.cframe.transform_point3a(Vec3A::from((low + high) * 0.5)));
	let extent = Vec3::from(part.cframe.matrix3.abs() * Vec3A::from((high - low) * 0.5));
	(center - extent, center + extent)
}

#[inline]
fn strictly_same_side(old: f32, new: f32, pivot: f32) -> bool {
	(old < pivot && new < pivot) || (old > pivot && new > pivot)
}

#[inline]
#[doc(hidden)]
pub fn box_strictly_inside(inner: (Vec3, Vec3), outer: (Vec3, Vec3)) -> bool {
	inner.0.x > outer.0.x && inner.0.y > outer.0.y && inner.0.z > outer.0.z && inner.1.x < outer.1.x && inner.1.y < outer.1.y && inner.1.z < outer.1.z
}

impl BoundsCache {
	pub fn from_scene(scene: &Scene, drawn: &[Option<(Vec3, Vec3)>]) -> Self {
		let centers: Vec<Vec3> = scene.parts.iter().map(|part| Vec3::from(part.cframe.translation)).collect();
		let boxes: Vec<(Vec3, Vec3)> = scene.parts.iter().enumerate().map(|(i, part)| part_world_box(part, drawn.get(i).copied().flatten())).collect();
		if scene.parts.len() <= 8 {
			let bounds = scene.framing_bounds_drawn(drawn);
			return Self { middle: Vec3::ZERO, p90_dist: 0.0, limit: 0.0, bounds, centers, boxes };
		}
		let median = |axis: usize| {
			let mut values: Vec<f32> = centers.iter().map(|center| center[axis]).collect();
			let middle = values.len() / 2;
			*values.select_nth_unstable_by(middle, f32::total_cmp).1
		};
		let middle = Vec3::new(median(0), median(1), median(2));
		let mut distances: Vec<f32> = centers.iter().map(|center| center.distance(middle)).collect();
		let tenth = distances.len() * 9 / 10;
		let p90_dist = *distances.select_nth_unstable_by(tenth, f32::total_cmp).1;
		let limit = (p90_dist * 10.0).max(50.0);
		let mut min = Vec3::splat(f32::INFINITY);
		let mut max = Vec3::splat(f32::NEG_INFINITY);
		for (i, &(low, high)) in boxes.iter().enumerate() {
			if centers[i].distance(middle) <= limit {
				min = min.min(low);
				max = max.max(high);
			}
		}
		let bounds = if min.x <= max.x {
			Some((min, max))
		} else {
			let mut all_min = Vec3::splat(f32::INFINITY);
			let mut all_max = Vec3::splat(f32::NEG_INFINITY);
			for &(low, high) in &boxes {
				all_min = all_min.min(low);
				all_max = all_max.max(high);
			}
			(all_min.x <= all_max.x).then_some((all_min, all_max))
		};
		Self { middle, p90_dist, limit, bounds, centers, boxes }
	}

	pub fn update_dirty(&mut self, scene: &Scene, drawn: &[Option<(Vec3, Vec3)>], dirty: &[usize]) -> Option<(Vec3, Vec3)> {
		if scene.parts.len() <= 8 || scene.parts.len() != self.centers.len() || self.bounds.is_none() {
			*self = Self::from_scene(scene, drawn);
			return self.bounds;
		}
		if dirty.is_empty() {
			return self.bounds;
		}
		let (mut cur_min, mut cur_max) = self.bounds.expect("checked above");
		let mut need_rebuild = false;
		let mut updates: Vec<(usize, Vec3, (Vec3, Vec3), bool)> = Vec::with_capacity(dirty.len());
		for &pos in dirty {
			let old_center = self.centers[pos];
			let new_center = Vec3::from(scene.parts[pos].cframe.translation);
			let old_box = self.boxes[pos];
			let new_box = part_world_box(&scene.parts[pos], drawn.get(pos).copied().flatten());
			if !new_center.is_finite() || !new_box.0.is_finite() || !new_box.1.is_finite() {
				need_rebuild = true;
				break;
			}
			// Check median invariance on all 3 axes (or unchanged coordinate)
			let center_same = old_center.x.to_bits() == new_center.x.to_bits()
				&& old_center.y.to_bits() == new_center.y.to_bits()
				&& old_center.z.to_bits() == new_center.z.to_bits();
			if !center_same {
				let axis_ok = (old_center.x.to_bits() == new_center.x.to_bits() || strictly_same_side(old_center.x, new_center.x, self.middle.x))
					&& (old_center.y.to_bits() == new_center.y.to_bits() || strictly_same_side(old_center.y, new_center.y, self.middle.y))
					&& (old_center.z.to_bits() == new_center.z.to_bits() || strictly_same_side(old_center.z, new_center.z, self.middle.z));
				if !axis_ok {
					need_rebuild = true;
					break;
				}
			}
			let old_dist = old_center.distance(self.middle);
			let new_dist = new_center.distance(self.middle);
			if old_dist.to_bits() != new_dist.to_bits() && !strictly_same_side(old_dist, new_dist, self.p90_dist) {
				need_rebuild = true;
				break;
			}
			let was_in = old_dist <= self.limit;
			let now_in = new_dist <= self.limit;
			if was_in != now_in {
				need_rebuild = true;
				break;
			}
			if was_in && !box_strictly_inside(old_box, (cur_min, cur_max)) {
				// Boundary part moved: could shrink overall min/max if new_box moved inward
				if new_box.0.x > old_box.0.x
					|| new_box.0.y > old_box.0.y
					|| new_box.0.z > old_box.0.z
					|| new_box.1.x < old_box.1.x
					|| new_box.1.y < old_box.1.y
					|| new_box.1.z < old_box.1.z
				{
					need_rebuild = true;
					break;
				}
			}
			updates.push((pos, new_center, new_box, now_in));
		}
		if need_rebuild {
			*self = Self::from_scene(scene, drawn);
			return self.bounds;
		}
		for (pos, new_center, new_box, now_in) in updates {
			self.centers[pos] = new_center;
			self.boxes[pos] = new_box;
			if now_in {
				cur_min = cur_min.min(new_box.0);
				cur_max = cur_max.max(new_box.1);
			}
		}
		self.bounds = Some((cur_min, cur_max));
		self.bounds
	}
}

#[inline]
#[doc(hidden)]
pub fn can_fast_patch_transparency_from_old(old_transparency: f32, new: &Part, prev: &prepared::PreparedPart, viewport: bool, flag: u8) -> bool {
	if flag & 2 != 0
		|| new.shadow_only
		|| !new.decals.is_empty()
		|| new.surface_appearance.is_some()
		|| prev.instances.len() != 1
		|| prev.draws.len() != 1
		|| prev.draws[0].shadow_cutout
	{
		return false;
	}
	let opaque = if viewport { 0.0 } else { crate::scene::opaque_transparency(new) };
	old_transparency > opaque
		&& old_transparency < 1.0
		&& new.transparency > opaque
		&& new.transparency < 1.0
		&& crate::scene::casts_shadow(old_transparency) == crate::scene::casts_shadow(new.transparency)
}

#[doc(hidden)]
pub fn can_fast_patch_tiling(part: &Part, prev: &prepared::PreparedPart) -> bool {
	if part.shadow_only || !prev.missing.is_empty() {
		return false;
	}
	let mut decal_insts = prev.instances.iter().filter(|inst| inst.flags[1] & TEX_DECAL != 0);
	for decal in &part.decals {
		let Some(inst) = decal_insts.next() else {
			return false;
		};
		if decal.tiling.is_some() && (inst.flags[1] & TEX_DECAL_TILED == 0 || inst.flags[2] != decal.face.min(5)) {
			return false;
		}
	}
	decal_insts.next().is_none()
}

/// Per-part cached bind mesh, skin source, and persistent GPU vertex buffer for remote live
/// skinned parts (`SkinnedPose`), avoiding per-frame cache locks, string allocations, and
/// `wgpu::Buffer` reallocations.
#[doc(hidden)]
pub struct CachedSkin {
	#[doc(hidden)]
	pub uri: String,
	#[doc(hidden)]
	pub bind: Arc<super::super::GpuMesh>,
	#[doc(hidden)]
	pub local: Affine3A,
	#[doc(hidden)]
	pub source: Arc<super::super::skinning::SkinSource>,
	#[doc(hidden)]
	pub vertex_buffer: wgpu::Buffer,
	#[doc(hidden)]
	pub scratch_verts: Vec<super::super::geometry::Vertex>,
	#[doc(hidden)]
	pub pose: Option<u64>,
	#[doc(hidden)]
	pub mesh: Option<Arc<super::super::GpuMesh>>,
}

/// Persistent GPU scene state kept across live frames on [`ClipKept`].
#[doc(hidden)]
pub struct LiveGpuCache {
	pub gpu_scene: GpuScene,
	pub no_lights: wgpu::Buffer,
	pub prev_parts: Vec<Arc<Part>>,
	pub walk_id: Option<u64>,
	pub walk_generation: u64,
	pub prev_part_uids: Vec<u64>,
	pub any_non_reusable: bool,
	pub last_materials: crate::scene::Materials,
	pub last_neon_share: f32,
	pub last_viewport: bool,
	pub last_play: bool,
	pub offline_view: bool,
	pub retry: Option<prepared::Retry>,
	pub live_retry: Option<(Instant, u64)>,
	pub prev_flags: Vec<u8>,
	pub has_flags: bool,
	pub prev_kept_glass: Vec<usize>,
	pub prev_highlight_parts: Vec<usize>,
	pub reusable: Vec<bool>,
	pub had_failures: Vec<bool>,
	pub skinned_cache: Vec<Option<CachedSkin>>,
	pub skin_deferred: Vec<bool>,
	pub any_skin_deferred: bool,
	pub geometry: Arc<prepared::PreparedGeometry>,
	pub instances: Vec<InstanceData>,
	pub drawn: Vec<Option<(Vec3, Vec3)>>,
	pub offsets: Vec<(u32, u32)>,
	pub bounds_cache: BoundsCache,
	pub maps_ready: bool,
	#[doc(hidden)]
	pub grid: Option<Box<super::super::LiveGrid>>,
	pub last_grid_sun: Option<Vec3>,
	pub last_global_shadows: bool,
	pub any_organic: bool,
	pub any_detail_lobe: bool,
	pub any_missing: bool,
}

impl LiveGpuCache {
	/// Seeds a fresh [`LiveGpuCache`] from the result of a full `prepare_geometry` pass, replacing
	/// `geometry.instances` and `geometry.no_lights` with the persistent [`GpuScene`] buffers before
	/// wrapping `geometry` in an `Arc` so leased frame-0 buffers return cleanly to the lease pool.
	#[allow(clippy::too_many_arguments)]
	pub fn seed(
		gpu: &super::super::gpu::Gpu,
		scene: &Scene,
		mut geometry: prepared::PreparedGeometry,
		mut instances: Vec<InstanceData>,
		drawn: Vec<Option<(Vec3, Vec3)>>,
		offsets: Vec<(u32, u32)>,
		neon_share: f32,
		offline_view: bool,
		retry: Option<prepared::Retry>,
		dropped_failures: u64,
		flags: Vec<u8>,
		mut reusable: Vec<bool>,
		had_failures: Vec<bool>,
		maps_ready: bool,
		last_grid_sun: Option<Vec3>,
	) -> (Self, Arc<prepared::PreparedGeometry>) {
		// Within a single live clip's `LiveGpuCache`, stable live skinned parts whose slot index
		// has not shifted keep their posed vertex buffer valid until their pose changes.
		for (pos, part) in scene.parts.iter().enumerate() {
			if part.skeleton.is_some() && !had_failures[pos] {
				reusable[pos] = true;
			}
		}
		let mut gpu_scene = GpuScene::new();
		gpu_scene.clusters.rebuild(&mut instances);
		gpu_scene.dirty_instances.mark_range(0..instances.len());
		let instance_buffer = gpu_scene.sync_instances(gpu, &instances);
		let no_lights = gpu.device.create_buffer(&wgpu::BufferDescriptor {
			label: Some("gpu_scene no lights"),
			size: std::mem::size_of::<LightData>() as u64,
			usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
			mapped_at_creation: false,
		});
		gpu.write_buffer(&no_lights, 0, bytemuck::bytes_of(&LightData::zeroed()));
		geometry.instances = instance_buffer;
		geometry.no_lights = no_lights.clone();
		let has_flags = flags.iter().any(|&f| f != 0);
		let any_organic = geometry.parts.iter().any(|p| p.organic);
		let any_detail_lobe = !scene.materials.use_2022 && instances.iter().any(|inst| inst.lobe[2] > 0.0);
		let any_missing = had_failures.iter().any(|&f| f);
		let live_retry = (any_missing && retry.is_none() && !offline_view).then(|| (Instant::now() + resources::FAILURE_TTL, dropped_failures));
		let bounds_cache = BoundsCache::from_scene(scene, &drawn);
		let geometry = Arc::new(geometry);
		let prev_highlight_parts: Vec<usize> = scene.highlights.iter().flat_map(|h| h.parts.iter().copied()).collect();
		let skinned_cache: Vec<Option<CachedSkin>> = (0..scene.parts.len()).map(|_| None).collect();
		let any_non_reusable = reusable.iter().any(|&r| !r);
		let (walk_id, walk_generation, prev_part_uids, prev_parts) = match scene.live_edits.0.as_ref() {
			Some(edits) if edits.part_uids.len() == scene.parts.len() => (Some(edits.walk_id), edits.generation, edits.part_uids.clone(), Vec::new()),
			_ => (None, 0, Vec::new(), scene.parts.clone()),
		};
		let cache = Self {
			gpu_scene,
			no_lights,
			prev_parts,
			walk_id,
			walk_generation,
			prev_part_uids,
			any_non_reusable,
			last_materials: scene.materials.clone(),
			last_neon_share: neon_share,
			last_viewport: scene.environment.viewport.is_some(),
			last_play: scene.play,
			offline_view,
			retry,
			live_retry,
			prev_flags: flags,
			has_flags,
			prev_kept_glass: scene.kept_glass.clone(),
			prev_highlight_parts,
			reusable,
			had_failures,
			skinned_cache,
			skin_deferred: vec![false; scene.parts.len()],
			any_skin_deferred: false,
			geometry: geometry.clone(),
			instances,
			drawn,
			offsets,
			bounds_cache,
			maps_ready,
			grid: None,
			last_grid_sun,
			last_global_shadows: scene.environment.global_shadows,
			any_organic,
			any_detail_lobe,
			any_missing,
		};
		(cache, geometry)
	}
}

/// Applies an O(1) in-place transform, tiled-`Texture` offset, and/or in-bucket transparency patch
/// (or the water's ripples between two maps) directly on `part_arc` via `Arc::make_mut` (zero heap allocations when uniquely owned).
/// Preserves `PreparedPart::id` when only decal tiling changed (so `KeptShadows` does not invalidate
/// static shadow maps) unless one of those decals casts, and bumps `PreparedPart::id` whenever `cframe` changed.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn patch_part_transform_in_place(
	part: &Part,
	part_arc: &mut Arc<prepared::PreparedPart>,
	instances: &mut [InstanceData],
	draws: &mut [DrawItem],
	first_inst: usize,
	first_draw: usize,
	cframe_changed: bool,
	tiling_changed: bool,
	transparency_changed: bool,
	gpu_scene: &mut GpuScene,
	dirty_inst_indices: &mut Vec<usize>,
) {
	let prev = Arc::make_mut(part_arc);
	// (a decal that casts the sun's shadow, on a part that casts none itself, moves it with its tiling: kept cascades
	// it reaches are drawn again, as for a part that moved)
	if cframe_changed || (tiling_changed && prev.draws.iter().any(|draw| draw.decal && draw.casts_shadow)) {
		prev.id = prepared::PreparedPart::next_id();
	}
	if prev.instances.is_empty() && prev.draws.is_empty() {
		return;
	}

	if cframe_changed {
		let world = part.cframe * prev.local;
		let projection_box = part.cframe * prev.box_local;
		let model = Mat4::from(world).to_cols_array_2d();
		let normal_matrix = Mat4::from_mat3(glam::Mat3::from(world.matrix3).inverse().transpose()).to_cols_array_2d();
		let part_inverse = Mat4::from(projection_box).inverse().to_cols_array_2d();
		let sort_center = sort_point(part);
		let (low, high) = prev.mesh_bounds;
		let scale = world.matrix3.x_axis.length().max(world.matrix3.y_axis.length()).max(world.matrix3.z_axis.length());
		let main_bound = (world.transform_point3((low + high) * 0.5), (high - low).length() * 0.5 * scale);
		let decal_bound = (Vec3::from(part.cframe.translation), 0.0);

		for (local_i, inst) in prev.instances.iter_mut().enumerate() {
			inst.model = model;
			inst.normal_matrix = normal_matrix;
			inst.part_inverse = part_inverse;
			let global_i = first_inst + local_i;
			instances[global_i].model = model;
			instances[global_i].normal_matrix = normal_matrix;
			instances[global_i].part_inverse = part_inverse;
			gpu_scene.dirty_instances.mark(global_i);
			dirty_inst_indices.push(global_i);
		}
		for (local_d, draw) in prev.draws.iter_mut().enumerate() {
			let drawn_bounds = Bounds::new(draw.mesh.drawn, world);
			let hollow = hollow_in(draw.mesh.hollow, world);
			// (a decal that casts the sun's shadow takes its part's sphere, as prepared)
			let bound = if draw.decal && !draw.casts_shadow { decal_bound } else { main_bound };
			draw.center = sort_center;
			draw.bound = bound;
			draw.drawn_bounds = drawn_bounds;
			draw.hollow = hollow;
			let global_d = first_draw + local_d;
			let gdraw = &mut draws[global_d];
			gdraw.center = sort_center;
			gdraw.bound = bound;
			gdraw.drawn_bounds = drawn_bounds;
			gdraw.hollow = hollow;
			if draw.decal {
				let inst = &prev.instances[draw.instance as usize];
				let runs = decal_runs(&draw.mesh, &prev.local, &projection_box, inst);
				// Only eligibility can change on a transform-only update.
				if runs.is_some() != draw.runs.is_some() {
					draw.runs = runs.cloned();
					gdraw.runs.clone_from(&draw.runs);
				}
			}
		}
	}

	if tiling_changed && let Some(at) = part.ripples {
		// (as Renderer::part_material: .y is 0 where the maps could not be read, and the water smooth)
		for (local_i, inst) in prev.instances.iter_mut().enumerate().filter(|(_, inst)| inst.tiling[1] > 0.0) {
			inst.tiling[0] = at.fract();
			let global_i = first_inst + local_i;
			instances[global_i].tiling = inst.tiling;
			gpu_scene.dirty_instances.mark(global_i);
		}
	}
	if tiling_changed {
		// (the part's decals' instances in their order, each tiled one drawn tiled: can_fast_patch_tiling)
		let decal_insts = prev.instances.iter_mut().enumerate().filter(|(_, inst)| inst.flags[1] & TEX_DECAL != 0);
		for ((local_i, inst), decal) in decal_insts.zip(&part.decals) {
			if let Some(t) = &decal.tiling {
				let mesh_uv = (inst.flags[1] & TEX_DECAL_MESH_UV != 0) && (inst.flags[1] & TEX_DECAL_FACE_ONLY == 0);
				let tiling = super::super::decal_tiling(part, decal.face, t, mesh_uv);
				inst.tiling = tiling;
				let global_i = first_inst + local_i;
				instances[global_i].tiling = tiling;
				gpu_scene.dirty_instances.mark(global_i);
			}
		}
	}

	if transparency_changed {
		let opacity = super::super::unclamped_opacity(part.transparency);
		let inst = &mut prev.instances[0];
		inst.color[3] = opacity;
		inst.texture[2] = opacity;
		instances[first_inst].color[3] = opacity;
		instances[first_inst].texture[2] = opacity;
		gpu_scene.dirty_instances.mark(first_inst);
	}
}

/// Conservative frustum pre-filter for live particle simulation: returns `Some(ahead)` where
/// emitters whose conservative world bounding box lies completely outside every view's frustum
/// skip `particles::simulate` (`Vec::new()`), while all potentially visible emitters run the
/// exact cached simulation + precomputation in one parallel rayon pass. Produces 0 px diff.
#[doc(hidden)]
pub fn frustum_prepare_particles(
	scene: &Scene,
	groups: &[particles::ParticleGroup],
	views: &[ViewRequest],
	bounds: Option<(Vec3, Vec3)>,
	sim_cache: &Mutex<particles::LiveParticleSimCache>,
) -> Option<particles::PreparedParticles> {
	if views.is_empty() || scene.particles.is_empty() {
		return None;
	}
	let frustums = view_frustums(views, bounds);
	let mut cache = sim_cache.lock();
	Some(cache.prepare_filtered(&scene.particles, groups, |_idx, emitter| {
		!emitter_strictly_outside_frustums(emitter, &frustums)
	}))
}

/// Each view's frustum, a camera that frames the scene placed by `bounds`.
#[doc(hidden)]
pub fn view_frustums(views: &[ViewRequest], bounds: Option<(Vec3, Vec3)>) -> Vec<Frustum> {
	views
		.iter()
		.map(|view| {
			let camera = view.camera.place(bounds, view.width.max(1), view.height.max(1));
			let aspect = view.width.max(1) as f32 / view.height.max(1) as f32;
			Frustum::new(camera.view_projection(aspect))
		})
		.collect()
}

#[inline]
fn mat3a_bits_eq(a: glam::Mat3A, b: glam::Mat3A) -> bool {
	let col_eq = |u: Vec3A, v: Vec3A| u.x.to_bits() == v.x.to_bits() && u.y.to_bits() == v.y.to_bits() && u.z.to_bits() == v.z.to_bits();
	col_eq(a.x_axis, b.x_axis) && col_eq(a.y_axis, b.y_axis) && col_eq(a.z_axis, b.z_axis)
}

#[inline]
fn mat3a_near_orthonormal(m: glam::Mat3A) -> bool {
	(m.x_axis.length_squared() - 1.0).abs() <= 0.05
		&& (m.y_axis.length_squared() - 1.0).abs() <= 0.05
		&& (m.z_axis.length_squared() - 1.0).abs() <= 0.05
}

#[doc(hidden)]
pub fn emitter_strictly_outside_frustums(emitter: &crate::scene::particles::ParticleEmitter, frustums: &[Frustum]) -> bool {
	// Never cull camera-following emitters, negative-drag emitters, non-finite transforms, or non-live steady emitters.
	if emitter.follow.is_some() || emitter.drag < 0.0 || !emitter.cframe.is_finite() {
		return false;
	}
	let Some(births) = &emitter.births else {
		return false;
	};
	if births.is_empty() {
		return true;
	}
	let max_size = emitter.size_keys.iter().map(|&(_, value, envelope)| value.abs() + envelope.abs()).fold(0.0f32, f32::max);
	if !emitter.size_keys.is_empty() && max_size == 0.0 {
		return true;
	}
	let max_squash = emitter.squash.iter().map(|&(_, value, envelope)| value.abs() + envelope.abs()).fold(0.0f32, f32::max);
	if !max_size.is_finite() || !max_squash.is_finite() || max_size > 200.0 || max_squash > 4.0 {
		return false;
	}
	let mut min_pos = Vec3A::splat(f32::INFINITY);
	let mut max_pos = Vec3A::splat(f32::NEG_INFINITY);
	let mut max_size_sq = 0.0f32;
	let mut max_age = 0.0f32;
	let mut max_inherited = 0.0f32;
	let mut last_bm: Option<glam::Mat3A> = None;
	let mut last_fm: Option<glam::Mat3A> = None;
	let mut last_origin: Option<Vec3A> = None;
	let mut last_size: Option<Vec3> = None;
	for birth in births.iter() {
		let age = emitter.age(birth);
		if age < 0.0 || !age.is_finite() {
			return false;
		}
		if age > max_age {
			max_age = age;
		}
		max_inherited = max_inherited.max(super::super::particles::inherited(emitter, birth).length());
		let bm = birth.cframe.matrix3;
		if !last_bm.is_some_and(|prev| mat3a_bits_eq(prev, bm)) {
			if !bm.is_finite() || !mat3a_near_orthonormal(bm) {
				return false;
			}
			last_bm = Some(bm);
		}
		let origin = if emitter.locked_to_part {
			let follow = birth.follow.unwrap_or(emitter.cframe);
			let fm = follow.matrix3;
			if !last_fm.is_some_and(|prev| mat3a_bits_eq(prev, fm)) {
				if !fm.is_finite() || !mat3a_near_orthonormal(fm) {
					return false;
				}
				last_fm = Some(fm);
			}
			follow.translation
		} else {
			birth.cframe.translation
		};
		if !last_origin.is_some_and(|prev| prev.x.to_bits() == origin.x.to_bits() && prev.y.to_bits() == origin.y.to_bits() && prev.z.to_bits() == origin.z.to_bits()) {
			if !origin.is_finite() {
				return false;
			}
			min_pos = min_pos.min(origin);
			max_pos = max_pos.max(origin);
			last_origin = Some(origin);
		}
		if !last_size.is_some_and(|prev| prev.x.to_bits() == birth.size.x.to_bits() && prev.y.to_bits() == birth.size.y.to_bits() && prev.z.to_bits() == birth.size.z.to_bits()) {
			if !birth.size.is_finite() {
				return false;
			}
			max_size_sq = max_size_sq.max(birth.size.length_squared());
			last_size = Some(birth.size);
		}
	}
	let max_half = max_size_sq.sqrt() * 0.5;
	let max_age = max_age.min(20.0);
	let max_speed = emitter.fastest() + max_inherited;
	let wind = emitter.wind.length();
	let accel = emitter.acceleration.length();
	let shape_scale = (1.0 + emitter.widest_partial()).max(1.5);
	let quad_pad = max_size * 2.0f32.powf(max_squash) * 2.5 + emitter.z_offset.abs();
	let dt = max_age.max(1.0 / 60.0);
	let travel = (max_speed + wind) * dt + 0.5 * accel * max_age * max_age;
	let pad = (max_half * shape_scale + travel) * 1.1 + quad_pad + 2.0;
	if !pad.is_finite() {
		return false;
	}
	let aabb = Bounds::new((Vec3::from(min_pos) - Vec3::splat(pad), Vec3::from(max_pos) + Vec3::splat(pad)), Affine3A::IDENTITY);
	!frustums.iter().any(|f| f.intersects(aabb))
}
