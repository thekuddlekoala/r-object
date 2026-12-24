//! A live scene's terrain ([`super::super::live::Live`]): its voxels kept apart from the document and changed chunk by chunk as the
//! takes bring them, each chunk's parts kept until a cell they are drawn from changes. What it draws is what [`super::add`] draws of
//! the same voxels and properties, in the same order.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::IVec3;
use rayon::prelude::*;
use rbx_dom_weak::types::Ref;

use super::super::load::Document;
use super::super::particles::{global_wind, recorded_wind};
use super::super::playback::Changes;
use super::super::{Materials, Part};
use super::{CHUNK, Cell, ChunkMesh, Look, Voxels, dresses, grass_part, mesh_chunk, phases, solid_parts, water_part};

type Key = (i32, i32, i32);

struct Chunk {
	mesh: ChunkMesh,
	solid: Vec<Arc<Part>>,
	/// The water and the grass as they were last drawn
	water: Option<Arc<Part>>,
	grass: Option<Arc<Part>>,
}

/// What the parts were last made with
struct Made {
	terrain: Ref,
	path: String,
	look: Look,
	materials: Materials,
	phases: ((f32, f32), f32),
}

#[derive(Default)]
#[doc(hidden)]
pub struct LiveTerrain {
	/// A serialized take carries full snapshots on its root Terrain. Typed takes send deltas separately.
	snapshot: Option<Ref>,
	snapshot_warning: Option<String>,
	voxels: Voxels,
	chunks: BTreeMap<Key, Chunk>,
	/// The chunks whose surfaces a changed cell may have changed
	stale: BTreeSet<Key>,
	/// The slots' entries changed: a slot may show another MaterialVariant in the same colour
	slots_changed: bool,
	made: Option<Made>,
	parts: Vec<Arc<Part>>,
	/// The chunks meshed so far
	#[doc(hidden)]
	pub meshed: usize,
}

impl LiveTerrain {
	/// Takes a take's chunks ([`Voxels::encode`]'s form) in place of its own, an all-Air one for a chunk that emptied, and its slot
	/// entries in place of all of its own.
	#[doc(hidden)]
	pub fn merge(&mut self, bytes: &[u8]) -> Result<(), String> {
		self.apply(Voxels::decode(bytes)?);
		Ok(())
	}

	/// Remember the root of a serialized recording at graft time, before its playback actions are applied.
	#[doc(hidden)]
	pub fn graft(&mut self, document: &Document, tops: &[Ref]) {
		let dom = &document.dom;
		self.snapshot = self.snapshot.or_else(|| {
			tops.iter().copied().find(|&top| dom.get_by_ref(top).is_some_and(|instance| instance.class == "Terrain" && instance.parent() == dom.root_ref()))
		});
	}

	/// Read the applied value, including when a frame is resolved again. Omitted chunks in a full snapshot
	/// have emptied, whereas a typed take omits the chunks that stayed the same.
	#[doc(hidden)]
	pub fn sync_snapshot(&mut self, document: &Document, changes: &Changes, rebuilt: bool) -> Option<&str> {
		let root = self.snapshot?;
		if !rebuilt && !changes.came.contains(&root) && !changes.props.iter().any(|&(target, name)| target == root && name.as_str() == super::VOXELS) {
			return self.snapshot_warning.as_deref();
		}
		let bytes = document.dom.get_by_ref(root).and_then(super::recorded_bytes);
		self.snapshot_warning = None;
		let snapshot = match bytes.as_deref().map(Voxels::decode).transpose() {
			Ok(voxels) => voxels.unwrap_or_default(),
			Err(error) => {
				self.snapshot_warning = Some(super::decode_warning(&document.path_of(root), &error));
				Voxels::default()
			}
		};
		let gone: Vec<_> = self.voxels.chunks.keys().filter(|key| !snapshot.chunks.contains_key(*key)).copied().collect();
		for key in gone {
			self.mark(key, &[Cell::default(); super::CHUNK_CELLS]);
			self.voxels.chunks.remove(&key);
		}
		self.apply(snapshot);
		self.snapshot_warning.as_deref()
	}

	fn apply(&mut self, changed: Voxels) {
		self.slots_changed |= self.voxels.slots != changed.slots;
		self.voxels.slots = changed.slots;
		for (key, cells) in changed.chunks {
			self.mark(key, &cells[..]);
			if cells.iter().all(|cell| *cell == Cell::default()) {
				self.voxels.chunks.remove(&key);
			} else {
				self.voxels.chunks.insert(key, cells);
			}
		}
	}

	/// Marks the chunks drawn from the cells of `key` that `cells` changes: a chunk is meshed from its cells and one more on every
	/// side ([`super::Field`]).
	fn mark(&mut self, key: Key, cells: &[Cell]) {
		let old = self.voxels.chunks.get(&key);
		let (mut low, mut high) = (IVec3::splat(CHUNK), IVec3::splat(-1));
		for (index, cell) in cells.iter().enumerate() {
			if old.map_or(Cell::default(), |old| old[index]) != *cell {
				let index = index as i32;
				let at = IVec3::new(index / (CHUNK * CHUNK), index / CHUNK % CHUNK, index % CHUNK);
				low = low.min(at);
				high = high.max(at);
			}
		}
		if high.x < 0 {
			return;
		}
		let first = IVec3::from(key) - IVec3::from(low.to_array().map(|at| i32::from(at == 0)));
		let last = IVec3::from(key) + IVec3::from(high.to_array().map(|at| i32::from(at == CHUNK - 1)));
		for x in first.x..=last.x {
			for y in first.y..=last.y {
				for z in first.z..=last.z {
					self.stale.insert((x, y, z));
				}
			}
		}
	}

	/// Whether its water's waves or its grass's sway look otherwise at `time` than they were last drawn.
	#[doc(hidden)]
	pub fn moves(&self, time: f32) -> bool {
		let Some(made) = &self.made else { return false };
		let (wave, sway) = phases(&made.look, time);
		self.chunks.values().any(|chunk| (wave != made.phases.0 && chunk.water.is_some()) || (sway != made.phases.1 && chunk.grass.is_some()))
	}

	/// The parts that draw the terrain at `time` in the look `document`'s recorded Terrain gives it (a Terrain at its root, as a
	/// recorder writes it): a part that looks as it did is the one of the call before.
	#[doc(hidden)]
	pub fn parts(&mut self, document: &Document, materials: &Materials, time: f32) -> &[Arc<Part>] {
		if self.chunks.is_empty() && self.stale.is_empty() {
			return &self.parts;
		}
		let root = document.dom.root_ref();
		let recorded = |terrain: &Ref| document.dom.get_by_ref(*terrain).is_some_and(|instance| instance.class == "Terrain" && instance.parent() == root);
		let found = self.made.as_ref().map(|made| made.terrain).filter(recorded).or_else(|| document.dom.root().children().iter().copied().find(recorded));
		let Some((terrain, instance)) = found.and_then(|terrain| Some((terrain, document.dom.get_by_ref(terrain)?))) else {
			self.parts.clear();
			self.made = None;
			return &self.parts;
		};
		let look = Look::read(instance, &self.voxels, recorded_wind(instance).unwrap_or_else(|| global_wind(document)));
		let old = self.made.take().filter(|made| made.terrain == terrain);
		// (what the surfaces and the blades are made with: [`mesh_chunk`])
		let same_mesh = old.as_ref().is_some_and(|old| old.look.ground() == look.ground());
		if !same_mesh {
			self.stale.extend(self.chunks.keys().copied());
		}
		let redress = std::mem::take(&mut self.slots_changed) || old.as_ref().is_none_or(|old| old.materials != *materials);
		let path = old.as_ref().map_or_else(|| document.path_of(terrain), |old| old.path.clone());
		let stale: Vec<Key> = std::mem::take(&mut self.stale).into_iter().collect();
		self.meshed += stale.len();
		let mut changed = redress || !stale.is_empty();
		if changed {
			let dresses = dresses(&self.voxels, &look, materials);
			let voxels = &self.voxels;
			let meshed: Vec<(Key, Option<ChunkMesh>)> = stale.into_par_iter().map(|key| (key, mesh_chunk(voxels, &look, IVec3::from(key)))).collect();
			for (key, mesh) in meshed {
				match mesh {
					Some(mesh) if self.chunks.get(&key).is_some_and(|chunk| chunk.mesh.key == mesh.key) => {}
					Some(mesh) => {
						let solid = if redress { Vec::new() } else { solid_parts(&path, terrain, &mesh, &dresses) };
						self.chunks.insert(key, Chunk { mesh, solid, water: None, grass: None });
					}
					None => {
						self.chunks.remove(&key);
					}
				}
			}
			if redress {
				self.chunks.par_iter_mut().for_each(|(_, chunk)| chunk.solid = solid_parts(&path, terrain, &chunk.mesh, &dresses));
			}
		}
		let phases = phases(&look, time);
		let new_water = old.as_ref().is_none_or(|old| old.look.water != look.water || old.phases.0 != phases.0);
		let new_grass = old.as_ref().is_none_or(|old| old.look.wind != look.wind || old.look.grass_length != look.grass_length || old.phases.1 != phases.1);
		changed |= self.chunks.values().any(|chunk| (new_water && chunk.water.is_some()) || (new_grass && chunk.grass.is_some()));
		if changed {
			self.chunks.par_iter_mut().for_each(|(_, chunk)| {
				if new_water || chunk.water.is_none() {
					chunk.water = water_part(&path, terrain, &chunk.mesh, &look, phases.0).map(Arc::new);
				}
				if new_grass || chunk.grass.is_none() {
					chunk.grass = grass_part(&path, terrain, &chunk.mesh, &look, phases.1).map(Arc::new);
				}
			});
			self.parts.clear();
			self.parts.extend(self.chunks.values().flat_map(|chunk| chunk.solid.iter().cloned()));
			self.parts.extend(self.chunks.values().filter_map(|chunk| chunk.water.clone()));
			self.parts.extend(self.chunks.values().filter_map(|chunk| chunk.grass.clone()));
		}
		self.made = Some(Made { terrain, path, look, materials: materials.clone(), phases });
		&self.parts
	}
}
