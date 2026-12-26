//! Smooth terrain: the Terrain's voxels drawn as a smooth surface, its water and its grass.
//!
//! What the documentation states (create.roblox.com/docs, github.com/Roblox/creator-docs at 922ac3d7):
//! - Terrain "is based on a 4×4×4 grid of cells, where each cell has a number between 0 and 1 representing how much the geometry
//!   should occupy the cell, and the material of the cell. The occupancy determines how the cell will morph together with
//!   surrounding cells" (Terrain). Cell `(x, y, z)` spans `4x .. 4x + 4` on each axis (CellCornerToWorld, CellCenterToWorld), and
//!   cells go from -32000 to 32000 (MaxExtents).
//! - Each voxel's material is a slot from 0 to 63: 0 is Air, 1 is Water, 2 to 22 the default materials, 23 to 63 free for custom
//!   materials set with SetMaterialSlot; a cleared slot's terrain "turns bright purple" (Custom terrain materials).
//! - MaterialColors gives each default material its colour, the "tint applied to the material's base texture"; with default
//!   colours the materials match the colour key table of the Environmental terrain guide.
//! - Water takes WaterColor, WaterTransparency, WaterReflectance, and waves WaterWaveSize studs high that "move up and down"
//!   WaterWaveSpeed times a minute; Decoration grows animated grass on Grass, GrassLength long, swaying in Workspace.GlobalWind.
//!
//! Our own choices where the docs say nothing: the surface is a surface net (Gibson, "Constrained elastic surface nets", 1998)
//! over occupancy sampled at the cell centres, crossing at 0.5; a base material shows the maps the Materials guide lists for it
//! (parts/materials, its 2022 maps) in its tint, 8 studs a tile as on a part; grass is thin blades, [`GRASS_PER_STUD2`] per square stud, GrassLength studs tall.
//!
//! The voxels: a Terrain in a place file keeps them in `SmoothGrid`, whose format is not documented and not read here (the
//! scene says so). r-engine's recorder writes them in the [`VOXELS`] property instead, a format of our own ([`Voxels::encode`]).

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use glam::{Affine3A, IVec3, Vec3};
use rayon::prelude::*;
use rbx_dom_weak::Instance;
use rbx_dom_weak::types::{MaterialColors, Ref, TerrainMaterials, Variant};

use super::collision::Triangles;
use super::load::Document;
use super::{Geometry, Part, Scene, props};

mod old_materials;

/// The Terrain property r-engine's recorder writes the voxels to (BinaryString, [`Voxels::encode`])
pub const VOXELS: &str = "RVoxels";
/// The Terrain property a place file keeps its voxels in (format not documented, not read)
pub const SMOOTH_GRID: &str = "SmoothGrid";
const MAGIC: &[u8; 4] = b"RTV1";
/// Cells per side of a chunk: one drawn part per chunk and kind
pub const CHUNK: i32 = 16;
#[doc(hidden)]
pub const CHUNK_CELLS: usize = (CHUNK * CHUNK * CHUNK) as usize;
/// Studs per cell side (Terrain: "a 4×4×4 grid of cells")
pub const CELL: f32 = 4.0;
/// The farthest cell on each axis (Terrain.MaxExtents: -32000 to 32000 in cell coordinates)
pub const MAX_CELL: i32 = 32000;
/// The occupancy the surface passes through (own)
const ISO: f32 = 0.5;
#[doc(hidden)]
pub const SMOOTH_PLASTIC: u32 = 272;
const WATER: u32 = 2048;
/// The most transparent a water part gets.
#[doc(hidden)]
pub const CLEAR_WATER: f32 = 0.999;
/// Slot 0 is Air and slot 1 is Water (Custom terrain materials)
pub const AIR_SLOT: u8 = 0;
pub const WATER_SLOT: u8 = 1;
pub const SLOTS: usize = 64;
/// A slot that was cleared or never set: "the affected terrain turns bright purple" (the exact purple is our own)
pub const INVALID: [u8; 3] = [255, 0, 255];
/// The default materials in slots 2 to 22. The docs list the materials but not their slots: this is the order of the
/// MaterialColors blob (rbx-dom's documentation, MIT), Grass first.
pub const DEFAULT_MATERIALS: [&str; 21] = [
	"Grass", "Slate", "Concrete", "Brick", "Sand", "WoodPlanks", "Rock", "Glacier", "Snow", "Sandstone", "Mud", "Basalt", "Ground", "CrackedLava", "Asphalt",
	"Cobblestone", "Ice", "LeafyGrass", "Salt", "Limestone", "Pavement",
];
/// Terrain.WaterColor's default: "[0.05, 0.33, 0.36] (a dark teal)"
pub const WATER_COLOR: Vec3 = Vec3::new(0.05, 0.33, 0.36);
/// Terrain.WaterTransparency's default: "0.3"
pub const WATER_TRANSPARENCY: f32 = 0.3;
/// Terrain.WaterReflectance's default: "1"
pub const WATER_REFLECTANCE: f32 = 1.0;
/// Studs a built-in material's tile is across on the terrain, as on a part (render::materials, BUILT_IN_STUDS_PER_TILE): the
/// terrain's chunks are placed a whole number of tiles apart, so their textures meet without a seam
#[doc(hidden)]
pub const BUILT_IN_TILE: f32 = 8.0;
/// Grass blades per square stud of grass facing up (own)
pub const GRASS_PER_STUD2: f32 = 1.5;
/// A blade's width at its foot in studs (own)
const BLADE_WIDTH: f32 = 0.2;
/// Steps a wave or sway cycle is drawn in: a mesh per step is kept, not one per frame (own)
const WAVE_STEPS: f32 = 64.0;
const SWAY_STEPS: f32 = 32.0;
/// Path suffixes of the drawn parts that move with time
#[doc(hidden)]
pub const WATER_SUFFIX: &str = "#water";
#[doc(hidden)]
pub const GRASS_SUFFIX: &str = "#grass";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Cell {
	/// The solid material's slot (0 to 63)
	pub slot: u8,
	/// SolidOccupancy, 0 to 255 for 0 to 1
	pub solid: u8,
	/// LiquidOccupancy, 0 to 255 for 0 to 1
	pub liquid: u8,
}

/// A material slot set with SetMaterialSlot (or cleared with ResetMaterialSlot)
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SlotEntry {
	pub slot: u8,
	/// The base material's Enum.Material value
	pub base: u32,
	/// The tint
	pub color: [u8; 3],
	pub cleared: bool,
	/// The MaterialVariant's name, empty for none
	pub variant: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Voxels {
	pub chunks: BTreeMap<(i32, i32, i32), Box<[Cell; CHUNK_CELLS]>>,
	pub slots: Vec<SlotEntry>,
}

fn split(cell: IVec3) -> ((i32, i32, i32), usize) {
	let chunk = IVec3::new(cell.x.div_euclid(CHUNK), cell.y.div_euclid(CHUNK), cell.z.div_euclid(CHUNK));
	let at = cell - chunk * CHUNK;
	((chunk.x, chunk.y, chunk.z), ((at.x * CHUNK + at.y) * CHUNK + at.z) as usize)
}

fn in_extents(cell: IVec3) -> bool {
	cell.abs().max_element() <= MAX_CELL
}

impl Voxels {
	pub fn get(&self, cell: IVec3) -> Cell {
		let (chunk, at) = split(cell);
		self.chunks.get(&chunk).map_or(Cell::default(), |cells| cells[at])
	}

	/// Sets a cell; cells outside MaxExtents are left out
	pub fn set(&mut self, cell: IVec3, value: Cell) {
		if !in_extents(cell) {
			return;
		}
		let (chunk, at) = split(cell);
		if value == Cell::default() && !self.chunks.contains_key(&chunk) {
			return;
		}
		self.chunks.entry(chunk).or_insert_with(|| Box::new([Cell::default(); CHUNK_CELLS]))[at] = value;
	}

	/// The [`VOXELS`] format, little-endian: `RTV1`; a u8 count of slot entries, each a u8 slot, a u16 base Enum.Material value,
	/// u8 red, green, blue, a u8 flag (1: cleared), a u8 name length and the MaterialVariant name; a u32 count of chunks, each three
	/// i32 chunk coordinates (16 cells a side) and runs covering its 4096 cells in the order `(x * 16 + y) * 16 + z`, each a u16
	/// length, the u8 slot, u8 solid occupancy and u8 liquid occupancy (0 to 255 for 0 to 1).
	pub fn encode(&self) -> Vec<u8> {
		let mut out = MAGIC.to_vec();
		let slots: Vec<&SlotEntry> = self.slots.iter().take(255).collect();
		out.push(slots.len() as u8);
		for entry in slots {
			out.push(entry.slot);
			out.extend_from_slice(&(entry.base as u16).to_le_bytes());
			out.extend_from_slice(&entry.color);
			out.push(entry.cleared as u8);
			let name = &entry.variant.as_bytes()[..entry.variant.len().min(255)];
			out.push(name.len() as u8);
			out.extend_from_slice(name);
		}
		out.extend_from_slice(&(self.chunks.len() as u32).to_le_bytes());
		for (&(x, y, z), cells) in &self.chunks {
			for coordinate in [x, y, z] {
				out.extend_from_slice(&coordinate.to_le_bytes());
			}
			let mut at = 0;
			while at < CHUNK_CELLS {
				let cell = cells[at];
				let run = cells[at..].iter().take_while(|&&other| other == cell).count();
				out.extend_from_slice(&(run as u16).to_le_bytes());
				out.extend_from_slice(&[cell.slot, cell.solid, cell.liquid]);
				at += run;
			}
		}
		out
	}

	pub fn decode(bytes: &[u8]) -> Result<Voxels, String> {
		let mut reader = Reader { bytes, at: 0 };
		if reader.take(4)? != MAGIC {
			return Err("not RTV1 terrain voxels".into());
		}
		let mut voxels = Voxels::default();
		for _ in 0..reader.u8()? {
			let slot = reader.u8()?;
			let base = u32::from(reader.u16()?);
			let color = [reader.u8()?, reader.u8()?, reader.u8()?];
			let cleared = reader.u8()? & 1 != 0;
			let length = reader.u8()? as usize;
			let variant = String::from_utf8_lossy(reader.take(length)?).into_owned();
			if usize::from(slot) < SLOTS {
				voxels.slots.retain(|entry| entry.slot != slot);
				voxels.slots.push(SlotEntry { slot, base, color, cleared, variant });
			}
		}
		for _ in 0..reader.u32()? {
			let chunk = (reader.i32()?, reader.i32()?, reader.i32()?);
			let mut cells = Box::new([Cell::default(); CHUNK_CELLS]);
			let mut at = 0;
			while at < CHUNK_CELLS {
				let run = reader.u16()? as usize;
				let cell = Cell { slot: reader.u8()?, solid: reader.u8()?, liquid: reader.u8()? };
				if run == 0 || at + run > CHUNK_CELLS {
					return Err(format!("a run of {run} cells at cell {at} of a chunk"));
				}
				let cell = if usize::from(cell.slot) < SLOTS { cell } else { Cell { slot: AIR_SLOT, ..cell } };
				cells[at..at + run].fill(cell);
				at += run;
			}
			let origin = IVec3::new(chunk.0, chunk.1, chunk.2) * CHUNK;
			if !in_extents(origin) && !in_extents(origin + IVec3::splat(CHUNK - 1)) {
				continue;
			}
			if !in_extents(origin) || !in_extents(origin + IVec3::splat(CHUNK - 1)) {
				for (index, cell) in cells.iter_mut().enumerate() {
					let local = IVec3::new(index as i32 / (CHUNK * CHUNK), index as i32 / CHUNK % CHUNK, index as i32 % CHUNK);
					if !in_extents(origin + local) {
						*cell = Cell::default();
					}
				}
			}
			voxels.chunks.insert(chunk, cells);
		}
		Ok(voxels)
	}
}

struct Reader<'a> {
	bytes: &'a [u8],
	at: usize,
}

impl<'a> Reader<'a> {
	fn take(&mut self, count: usize) -> Result<&'a [u8], String> {
		let end = self.at.checked_add(count).filter(|&end| end <= self.bytes.len()).ok_or("terrain voxels end early")?;
		let taken = &self.bytes[self.at..end];
		self.at = end;
		Ok(taken)
	}
	fn u8(&mut self) -> Result<u8, String> {
		Ok(self.take(1)?[0])
	}
	fn u16(&mut self) -> Result<u16, String> {
		Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
	}
	fn u32(&mut self) -> Result<u32, String> {
		Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
	}
	fn i32(&mut self) -> Result<i32, String> {
		Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
	}
}

#[derive(Clone, Debug, PartialEq)]
pub struct Water {
	/// sRGB bytes of WaterColor
	pub color: [u8; 3],
	pub transparency: f32,
	pub reflectance: f32,
	/// Studs from trough to crest, 0 to 1
	pub wave_size: f32,
	/// Up-and-down cycles a minute, 0 to 100
	pub wave_speed: f32,
}

/// What the Terrain's properties make of its voxels
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
	/// Each slot's colour (sRGB bytes): MaterialColors for the default slots, the tint of a set slot, [`INVALID`] otherwise
	pub colors: [[u8; 3]; SLOTS],
	/// Slots whose base material is Grass (they grow the decoration)
	pub grass: [bool; SLOTS],
	pub water: Water,
	pub decoration: bool,
	pub grass_length: f32,
	pub wind: Vec3,
}

fn material_value(name: &str) -> Option<u32> {
	props::database().enums.get("Material").and_then(|descriptor| descriptor.items.get(name).copied())
}

fn byte(channel: f32) -> u8 {
	(channel.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn material_colors(instance: &Instance) -> MaterialColors {
	let decode = |bytes: &[u8]| MaterialColors::decode(bytes).ok().or_else(|| MaterialColors::decode(&unbase64(bytes)?).ok()).unwrap_or_default();
	match props::get(instance, "MaterialColors") {
		Some(Variant::MaterialColors(colors)) => colors.clone(),
		Some(Variant::BinaryString(bytes)) => decode(bytes.as_ref()),
		Some(Variant::String(text)) => decode(text.as_bytes()),
		_ => MaterialColors::new(),
	}
}

/// Binary data a playback action set as base64 text (standard alphabet, padding optional)
pub fn unbase64(text: &[u8]) -> Option<Vec<u8>> {
	let value = |byte: u8| -> Option<u32> {
		Some(match byte {
			b'A'..=b'Z' => byte - b'A',
			b'a'..=b'z' => byte - b'a' + 26,
			b'0'..=b'9' => byte - b'0' + 52,
			b'+' => 62,
			b'/' => 63,
			_ => return None,
		} as u32)
	};
	let digits: Vec<u8> = text.iter().copied().filter(|byte| !byte.is_ascii_whitespace()).collect();
	let digits = digits.strip_suffix(b"==").or_else(|| digits.strip_suffix(b"=")).unwrap_or(&digits);
	if digits.len() % 4 == 1 {
		return None;
	}
	let mut out = Vec::with_capacity(digits.len() * 3 / 4);
	for group in digits.chunks(4) {
		let mut bits = 0u32;
		for (index, &digit) in group.iter().enumerate() {
			bits |= value(digit)? << (18 - 6 * index);
		}
		out.extend_from_slice(&bits.to_be_bytes()[1..group.len()]);
	}
	Some(out)
}

fn clamp_f32(instance: &Instance, name: &str, fallback: f32, low: f32, high: f32) -> f32 {
	let value = props::f32(instance, name, fallback);
	if value.is_finite() { value.clamp(low, high) } else { fallback }
}

impl Look {
	/// A default slot's colour in a Terrain that sets none
	fn default_color(slot: usize) -> [u8; 3] {
		let material = slot.checked_sub(2).and_then(|index| DEFAULT_MATERIALS.get(index)).and_then(|name| TerrainMaterials::from_str(name).ok());
		material.map_or(INVALID, |material| {
			let color = MaterialColors::new().get_color(material);
			[color.r, color.g, color.b]
		})
	}

	pub fn read(instance: &Instance, voxels: &Voxels, wind: Vec3) -> Look {
		let colors = material_colors(instance);
		let grass = material_value("Grass");
		let mut look = Look {
			colors: [INVALID; SLOTS],
			grass: [false; SLOTS],
			water: Water {
				color: props::color(instance, "WaterColor", WATER_COLOR).to_array().map(byte),
				transparency: clamp_f32(instance, "WaterTransparency", WATER_TRANSPARENCY, 0.0, 1.0),
				reflectance: clamp_f32(instance, "WaterReflectance", WATER_REFLECTANCE, 0.0, 1.0),
				wave_size: clamp_f32(instance, "WaterWaveSize", 0.15, 0.0, 1.0),
				wave_speed: clamp_f32(instance, "WaterWaveSpeed", 10.0, 0.0, 100.0),
			},
			decoration: props::bool(instance, "Decoration", false),
			grass_length: clamp_f32(instance, "GrassLength", 0.7, 0.1, 1.0),
			wind: if wind.is_finite() { wind } else { Vec3::ZERO },
		};
		look.colors[usize::from(WATER_SLOT)] = look.water.color;
		for (index, name) in DEFAULT_MATERIALS.iter().enumerate() {
			let slot = index + 2;
			if let Ok(material) = TerrainMaterials::from_str(name) {
				let color = colors.get_color(material);
				look.colors[slot] = [color.r, color.g, color.b];
			}
			look.grass[slot] = *name == "Grass";
		}
		for entry in &voxels.slots {
			let slot = usize::from(entry.slot);
			if slot <= usize::from(WATER_SLOT) {
				continue;
			}
			if entry.cleared {
				look.colors[slot] = INVALID;
				look.grass[slot] = false;
			} else {
				look.colors[slot] = entry.color;
				look.grass[slot] = Some(entry.base) == grass;
			}
		}
		look
	}

	/// What the solid surfaces and their blades are made with ([`mesh_chunk`]): the water's colour is its part's alone ([`water_part`])
	#[doc(hidden)]
	pub fn ground(&self) -> ([[u8; 3]; SLOTS], [bool; SLOTS], bool) {
		let mut colors = self.colors;
		colors[usize::from(WATER_SLOT)] = [0; 3];
		(colors, self.grass, self.decoration)
	}
}

/// What a scene keeps of its terrain to draw the moving parts (water waves, grass) at any time
pub struct Drawn {
	key: u64,
	path: String,
	referent: Ref,
	#[doc(hidden)]
	pub look: Look,
	meshed: Arc<Vec<ChunkMesh>>,
}

impl PartialEq for Drawn {
	fn eq(&self, other: &Self) -> bool {
		self.key == other.key && self.path == other.path
	}
}

impl std::fmt::Debug for Drawn {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		write!(f, "Terrain {} ({:016x})", self.path, self.key)
	}
}

#[derive(Clone, Copy, Debug)]
struct Blade {
	foot: Vec3,
	side: Vec3,
	height: f32,
	phase: f32,
	color: [u8; 3],
}

/// The Terrain a document draws: Workspace.Terrain in a place, a Terrain at the top of a recording's scene. Where both are there,
/// the one that holds voxels: a playback gives a recording, which has no Workspace, an empty Workspace.Terrain to hold its Clouds
/// (load::Document::give_lighting), and that must not hide the Terrain the run built.
pub fn find(document: &Document) -> Option<Ref> {
	let dom = &document.dom;
	let root = dom.root();
	let of_class = |parent: &Instance, class: &str| parent.children().iter().copied().find(|&child| dom.get_by_ref(child).is_some_and(|child| child.class == class));
	// (its own bytes: a class default SmoothGrid holds none)
	let holds_voxels = |terrain: Ref| dom.get_by_ref(terrain).is_some_and(|terrain| props::binary(terrain, VOXELS).is_some() || props::binary(terrain, SMOOTH_GRID).is_some());
	let in_workspace = of_class(root, "Workspace").and_then(|workspace| dom.get_by_ref(workspace)).and_then(|workspace| of_class(workspace, "Terrain"));
	match (in_workspace, of_class(root, "Terrain")) {
		(Some(in_workspace), Some(at_root)) if !holds_voxels(in_workspace) && holds_voxels(at_root) => Some(at_root),
		(Some(in_workspace), _) => Some(in_workspace),
		(None, at_root) => at_root,
	}
}

/// What one chunk draws, its positions in world studs (empty: nothing of the kind)
#[doc(hidden)]
pub struct ChunkMesh {
	/// What it was made from: its cells, those around them and the look. The same chunk is the same part in two scenes.
	#[doc(hidden)]
	pub key: u64,
	solid: Triangles,
	/// The slots of `solid`'s triangles (the cell each lies on: [`surface`])
	faces: Vec<u8>,
	water: Triangles,
	/// The water as its last two shapes ([`water_part`]): a playback extracts its scene at rest and draws it at the frame's time
	waved: Mutex<Vec<(u64, Shape)>>,
	grass: Vec<Blade>,
}

/// A mesh about its own middle: where that lies, how large it is, and the mesh
#[derive(Clone)]
struct Shape {
	centre: Vec3,
	size: Vec3,
	mesh: Arc<Triangles>,
}
const WAVED_KEPT: usize = 2;

/// The last few terrains meshed: playback extracts a scene again and again with the same voxels
static MESHED: Mutex<Vec<(u64, Arc<Vec<ChunkMesh>>)>> = Mutex::new(Vec::new());
const MESHED_KEPT: usize = 4;

fn hash_of(value: impl Hash) -> u64 {
	let mut hasher = std::hash::DefaultHasher::new();
	value.hash(&mut hasher);
	hasher.finish()
}

/// A recording starts with binary voxels. A playback action can set them as base64 text.
#[doc(hidden)]
pub fn recorded_bytes(instance: &Instance) -> Option<Vec<u8>> {
	let bytes = props::binary(instance, VOXELS)?;
	Some(if bytes.starts_with(MAGIC) { bytes } else { unbase64(&bytes).unwrap_or(bytes) })
}

#[doc(hidden)]
pub fn decode_warning(path: &str, error: &str) -> String {
	format!("{path}: {error}: the terrain is not drawn")
}

/// Adds the terrain's parts to a scene being extracted (solid surfaces now, water and grass for the scene's time)
#[doc(hidden)]
pub fn add(document: &Document, scene: &mut Scene) {
	scene.terrain = None;
	let Some(referent) = find(document) else { return };
	let Some(instance) = document.dom.get_by_ref(referent) else { return };
	let path = document.path_of(referent);
	let Some(bytes) = recorded_bytes(instance) else {
		if props::binary(instance, SMOOTH_GRID).is_some() {
			scene.warnings.push(format!("{path}: its voxels are saved in SmoothGrid, a format whose layout is not documented: the terrain is not drawn"));
		}
		return;
	};
	let voxels = match Voxels::decode(&bytes) {
		Ok(voxels) => voxels,
		Err(error) => {
			scene.warnings.push(decode_warning(&path, &error));
			return;
		}
	};
	let look = Look::read(instance, &voxels, super::particles::global_wind(document));
	let key = hash_of((&bytes, format!("{:?}", look.colors), look.grass, look.water.color, look.decoration, look.grass_length.to_bits()));
	let meshed = {
		let kept = MESHED.lock().unwrap().iter().find(|(kept, _)| *kept == key).map(|(_, meshed)| meshed.clone());
		match kept {
			Some(meshed) => meshed,
			None => {
				let meshed = Arc::new(mesh(&voxels, &look));
				let mut kept = MESHED.lock().unwrap();
				kept.retain(|(other, _)| *other != key);
				kept.insert(0, (key, meshed.clone()));
				kept.truncate(MESHED_KEPT);
				meshed
			}
		}
	};
	let dresses = dresses(&voxels, &look, &scene.materials);
	scene.parts.extend(meshed.iter().flat_map(|mesh| solid_parts(&path, referent, mesh, &dresses)));
	scene.terrain = Some(Arc::new(Drawn { key, path, referent, look, meshed }));
	advance(scene, scene.time);
}

/// Draws the terrain's water and grass as they are at `time` seconds (they move: waves, sway)
pub fn advance(scene: &mut Scene, time: f32) {
	let Some(drawn) = scene.terrain.clone() else { return };
	scene.parts.retain(|part| !moves(part));
	let (water, sway_phase) = phases(&drawn.look, time);
	scene.parts.extend(drawn.meshed.iter().filter_map(|mesh| water_part(&drawn.path, drawn.referent, mesh, &drawn.look, water)).map(Arc::new));
	scene.parts.extend(drawn.meshed.iter().filter_map(|mesh| grass_part(&drawn.path, drawn.referent, mesh, &drawn.look, sway_phase)).map(Arc::new));
}

/// Whether the part is terrain water or grass, which [`advance`] makes anew for every moment
fn moves(part: &Part) -> bool {
	part.class == "Terrain" && (part.path.ends_with(WATER_SUFFIX) || part.path.ends_with(GRASS_SUFFIX))
}

/// Whether the scene has parts that are others at another time with no playback changing them: a terrain's water or grass
pub fn moving(scene: &Scene) -> bool {
	scene.terrain.is_some() && scene.parts.iter().any(|part| moves(part))
}

/// Where the scene's water and grass are in their cycles at `time`: they look alike at two times that share it
#[doc(hidden)]
pub fn moves_at(scene: &Scene, time: f32) -> [f32; 3] {
	scene.terrain.as_ref().map_or([0.0; 3], |drawn| {
		let ((waves, ripples), sway) = phases(&drawn.look, time);
		[waves, ripples, sway]
	})
}

/// Where the water's waves and ripples ([`ripples`]) and the grass's sway are in their cycles at `time`
#[doc(hidden)]
pub fn phases(look: &Look, time: f32) -> ((f32, f32), f32) {
	let waves_hz = if look.water.wave_size > 0.0 { look.water.wave_speed / wave_length(look.water.wave_size) } else { 0.0 };
	((phase(time, waves_hz, WAVE_STEPS), ripples(look.water.wave_speed, time)), phase(time, sway(look.wind).0, SWAY_STEPS))
}

/// A chunk's solid surface: missing slots in purple, then each dressed slot's faces in their material
#[doc(hidden)]
pub fn solid_parts(path: &str, referent: Ref, mesh: &ChunkMesh, dresses: &[Option<Dress>]) -> Vec<Arc<Part>> {
	let key = hash_of((mesh.key, "solid"));
	let (plain, dressed) = undress(&mesh.solid, &mesh.faces, dresses);
	// (which of the chunk's triangles the undressed part holds: a slot may take a dress while the cells stay)
	let plain_key = if dressed.is_empty() { key } else { hash_of((key, dressed.keys().collect::<Vec<_>>())) };
	let mut parts: Vec<Arc<Part>> = part(path, referent, &plain, plain_key, None, 0.0, 0.0, true, false).map(Arc::new).into_iter().collect();
	for ((slot, variant), triangles) in &dressed {
		let Some(dress) = &dresses[usize::from(*slot)] else { continue };
		let (name, tile) = &dress.faces[*variant];
		let alike = dress.faces.each_ref().map(|face| face == &dress.faces[*variant]);
		let key = hash_of((key, slot, variant, alike, dress.tint, dress.level.to_bits(), tile.to_bits()));
		parts.extend(part(path, referent, triangles, key, Some(*tile), 0.0, 0.0, true, false).map(|part| {
			// (one seed for the whole terrain: its chunks' tiles line up)
			Arc::new(Part { color: Vec3::splat(dress.level), material: dress.base, material_variant: name.clone(), seed: u64::from(*slot), ..part })
		}));
	}
	parts
}

/// The water's ripples run through a loop of this many maps, blended into one another, at 1.2 maps a second per WaterWaveSpeed: 20
/// seconds at 1 and 2 at the default 10. At 0 they stand still. (Studio 0.751, 83 timed pictures of a striped floor through the
/// water at speeds of 0, 1, 10 and 100.)
const RIPPLE_MAPS: f32 = 24.0;
const RIPPLES_PER_SPEED: f32 = 1.2;

/// How far through their loop (0 to [`RIPPLE_MAPS`]) the ripples are at `time`, in steps of an eighth of a map
fn ripples(speed: f32, time: f32) -> f32 {
	phase(time, speed * RIPPLES_PER_SPEED / RIPPLE_MAPS, RIPPLE_MAPS * 8.0) * RIPPLE_MAPS
}

/// The two maps the ripples are between at `at` of their loop, in the user's Studio install
#[doc(hidden)]
pub fn ripple_maps(at: f32) -> [String; 2] {
	let first = at.max(0.0) as u32 % RIPPLE_MAPS as u32;
	[first, (first + 1) % RIPPLE_MAPS as u32].map(|map| format!("rbxasset://textures/water/normal_{:02}.dds", map + 1))
}

#[doc(hidden)]
pub fn water_part(path: &str, referent: Ref, mesh: &ChunkMesh, look: &Look, (phase, ripples): (f32, f32)) -> Option<Part> {
	if mesh.water.indices.is_empty() {
		return None;
	}
	let Water { color, transparency, reflectance, wave_size, .. } = look.water;
	let key = hash_of((mesh.key, "water", color, wave_size.to_bits(), phase.to_bits()));
	// (made again only when the waves have moved, their size or the colour changed: the ripples move over the same mesh)
	let shape = {
		let mut waved = mesh.waved.lock().unwrap();
		if let Some(at) = waved.iter().position(|(kept, _)| *kept == key) {
			waved[..=at].rotate_right(1);
		} else {
			let mut moved = waves(&mesh.water, wave_size, phase);
			moved.colors.fill([color[0], color[1], color[2], 255]);
			waved.truncate(WAVED_KEPT - 1);
			waved.insert(0, (key, shape(moved, None)));
		}
		waved[0].1.clone()
	};
	// (a part at Transparency 1 is not drawn: clear water still reflects, and hides what is far)
	let transparency = transparency.min(CLEAR_WATER);
	Some(Part { material: WATER, ripples: Some(ripples), ..shaped(&format!("{path}{WATER_SUFFIX}"), referent, shape, key, transparency, reflectance, false, false) })
}

#[doc(hidden)]
pub fn grass_part(path: &str, referent: Ref, mesh: &ChunkMesh, look: &Look, phase: f32) -> Option<Part> {
	if mesh.grass.is_empty() {
		return None;
	}
	let triangles = blade_mesh(&mesh.grass, look.grass_length, sway(look.wind).1, phase);
	let key = hash_of((mesh.key, "grass", look.grass_length.to_bits(), look.wind.to_array().map(f32::to_bits), phase.to_bits()));
	part(&format!("{path}{GRASS_SUFFIX}"), referent, &triangles, key, None, 0.0, 0.0, false, true)
}

/// Where in its cycle (0 to 1) a motion of `hz` cycles a second is at `time`, rounded to one of `steps`
fn phase(time: f32, hz: f32, steps: f32) -> f32 {
	if hz.is_nan() || hz <= 0.0 || !time.is_finite() {
		return 0.0;
	}
	let cycle = (f64::from(time) * f64::from(hz)).rem_euclid(1.0) as f32;
	((cycle * steps).round() % steps) / steps
}

/// A textured material's look on the terrain: its base material, the MaterialVariant (and the studs its tiles are across) that the
/// faces up, to the sides and down take (Enum.TerrainFace's order; no name: the base material's own maps), and its tint: `tint`
/// times `level`, which is above 1 where bytes can't hold it ([`old_materials`])
#[doc(hidden)]
pub struct Dress {
	base: u32,
	faces: [(String, f32); 3],
	tint: [u8; 3],
	level: f32,
}

/// The name a MaterialVariant's TerrainDetail of a face is kept under among the variants ([`super::Materials`])
#[doc(hidden)]
pub fn detail_name(variant: &str, face: u32) -> String {
	format!("{variant}\0terrain {face}")
}

/// Each slot's MaterialVariant: the one it names, else its base material's override. Without either, Terrain:SetMaterialSlot
/// uses the base material's own appearance in the slot's tint. A deleted variant leaves that same base and tint.
#[doc(hidden)]
pub fn dresses(voxels: &Voxels, look: &Look, materials: &super::Materials) -> Vec<Option<Dress>> {
	let mut dresses: Vec<Option<Dress>> = (0..SLOTS).map(|_| None).collect();
	let defaults = DEFAULT_MATERIALS.map(material_value);
	for (slot, dress) in dresses.iter_mut().enumerate() {
		let entry = voxels.slots.iter().rev().find(|entry| usize::from(entry.slot) == slot);
		let (base, name) = match entry {
			Some(entry) if entry.cleared || !defaults.contains(&Some(entry.base)) => continue,
			Some(entry) => (entry.base, entry.variant.as_str()),
			None => match slot.checked_sub(2).and_then(|index| defaults.get(index)) {
				Some(&Some(own)) => (own, ""),
				_ => continue,
			},
		};
		let Some(variant) = materials.variant(base, name) else {
			let (tint, level) = match defaults.iter().position(|own| *own == Some(base)) {
				Some(index) if !materials.use_2022 => {
					let tint = old_materials::tint(index, Look::default_color(index + 2), look.colors[slot]);
					let level = tint.max_element().max(1.0);
					((tint / level).to_array().map(byte), level)
				}
				_ => (look.colors[slot], 1.0),
			};
			*dress = Some(Dress { base, faces: std::array::from_fn(|_| (String::new(), BUILT_IN_TILE)), tint, level });
			continue;
		};
		let face = |face: u32| {
			let detail = detail_name(&variant.name, face);
			let shown = materials.variants.iter().find(|other| other.base_material == base && other.name == detail).unwrap_or(variant);
			(shown.name.clone(), shown.studs_per_tile)
		};
		// (a default material in its own colour takes its variant's as it is)
		let tint = if entry.is_none() && look.colors[slot] == Look::default_color(slot) { [255; 3] } else { look.colors[slot] };
		*dress = Some(Dress { base, faces: [face(0), face(1), face(2)], tint, level: 1.0 });
	}
	dresses
}

/// A chunk's triangles apart: those of the slots without a dress, and by slot and face those of the ones with, in their tint. A
/// triangle is its cell's slot's (`faces`, one a triangle: [`surface`]), and up, to the side or down by the axis it faces most.
#[allow(clippy::type_complexity)]
fn undress(triangles: &Triangles, faces: &[u8], dresses: &[Option<Dress>]) -> (Triangles, BTreeMap<(u8, usize), Triangles>) {
	let mut plain = Triangles { indices: Vec::new(), ..triangles.clone() };
	let mut dressed: BTreeMap<(u8, usize), (Triangles, BTreeMap<u32, u32>)> = BTreeMap::new();
	for (index, triangle) in triangles.indices.as_chunks::<3>().0.iter().enumerate() {
		let slot = faces[index];
		let Some(dress) = dresses.get(usize::from(slot)).and_then(Option::as_ref) else {
			plain.indices.extend_from_slice(triangle);
			continue;
		};
		let [a, b, c] = [0, 1, 2].map(|corner| Vec3::from(triangles.positions[triangle[corner] as usize]));
		let normal = (b - a).cross(c - a);
		let face = if normal.y.abs() < normal.x.abs().max(normal.z.abs()) {
			1
		} else if normal.y > 0.0 {
			0
		} else {
			2
		};
		// (faces that look alike are one part)
		let face = dress.faces.iter().position(|shown| *shown == dress.faces[face]).unwrap_or(face);
		let (mesh, kept) = dressed.entry((slot, face)).or_default();
		for &vertex in triangle {
			let index = *kept.entry(vertex).or_insert_with(|| {
				mesh.positions.push(triangles.positions[vertex as usize]);
				mesh.normals.push(triangles.normals[vertex as usize]);
				let [r, g, b] = dress.tint;
				mesh.colors.push([r, g, b, 255]);
				mesh.positions.len() as u32 - 1
			});
			mesh.indices.push(index);
		}
	}
	(plain, dressed.into_iter().map(|(key, (mesh, _))| (key, mesh)).collect())
}

/// A drawn part holding one mesh, its positions in world studs; with `tile` its middle is a whole number of tiles from the world's
#[allow(clippy::too_many_arguments)]
fn part(path: &str, referent: Ref, triangles: &Triangles, key: u64, tile: Option<f32>, transparency: f32, reflectance: f32, cast_shadow: bool, double_sided: bool) -> Option<Part> {
	(!triangles.indices.is_empty()).then(|| shaped(path, referent, shape(triangles.clone(), tile), key, transparency, reflectance, cast_shadow, double_sided))
}

/// `mesh`, in world studs, about its middle, with `tile` a whole number of tiles from the world's
fn shape(mut mesh: Triangles, tile: Option<f32>) -> Shape {
	let (low, high) = mesh.positions.iter().fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)), |(low, high), &p| (low.min(Vec3::from(p)), high.max(Vec3::from(p))));
	let middle = (low + high) * 0.5;
	let (centre, size) = match tile.filter(|tile| *tile > 0.0) {
		Some(tile) => {
			let centre = (middle / tile).round() * tile;
			(centre, (low - centre).abs().max((high - centre).abs()) * 2.0)
		}
		None => (middle, high - low),
	};
	for position in &mut mesh.positions {
		*position = (Vec3::from(*position) - centre).to_array();
	}
	Shape { centre, size: size.max(Vec3::splat(0.01)), mesh: Arc::new(mesh) }
}

#[allow(clippy::too_many_arguments)]
fn shaped(path: &str, referent: Ref, Shape { centre, size, mesh }: Shape, key: u64, transparency: f32, reflectance: f32, cast_shadow: bool, double_sided: bool) -> Part {
	Part {
		path: path.to_string(),
		class: "Terrain".into(),
		cframe: Affine3A::from_translation(centre),
		size,
		geometry: Geometry::Collision { mesh, key, initial_size: size },
		color: Vec3::ONE,
		material: SMOOTH_PLASTIC,
		own_material: None,
		material_variant: String::new(),
		transparency,
		reflectance,
		cast_shadow,
		shadow_only: false,
		double_sided,
		texture: None,
		vertex_color: Vec3::ONE,
		surface_appearance: None,
		decals: Vec::new(),
		surfaces: [0; 6],
		skeleton: None,
		body_part: None,
		composite: None,
		in_character: false,
		ripples: None,
		adorned: None,
		seed: key,
		collision: None,
		referent: Some(referent),
	}
}

/// The samples one chunk is meshed from: its cells and one more on every side
struct Field {
	/// The world cell of local sample (0, 0, 0)
	low: IVec3,
	solid: Vec<f32>,
	liquid: Vec<f32>,
	slot: Vec<u8>,
}

const SIDE: i32 = CHUNK + 2;

fn at(local: IVec3) -> usize {
	((local.x * SIDE + local.y) * SIDE + local.z) as usize
}

impl Field {
	fn of(voxels: &Voxels, chunk: IVec3) -> Field {
		let low = chunk * CHUNK - IVec3::ONE;
		let count = (SIDE * SIDE * SIDE) as usize;
		let mut field = Field { low, solid: vec![0.0; count], liquid: vec![0.0; count], slot: vec![0; count] };
		for x in 0..SIDE {
			for y in 0..SIDE {
				for z in 0..SIDE {
					let local = IVec3::new(x, y, z);
					let cell = voxels.get(low + local);
					let index = at(local);
					// Air has no visual appearance: an Air cell's occupancy draws nothing
					field.solid[index] = if cell.slot == AIR_SLOT || cell.slot == WATER_SLOT { 0.0 } else { f32::from(cell.solid) / 255.0 };
					field.liquid[index] = if cell.slot == WATER_SLOT { f32::from(cell.solid.max(cell.liquid)) / 255.0 } else { f32::from(cell.liquid) / 255.0 };
					field.slot[index] = cell.slot;
				}
			}
		}
		field
	}

	/// The world position of a sample: its cell's centre
	fn centre(&self, local: IVec3) -> Vec3 {
		((self.low + local).as_vec3() + 0.5) * CELL
	}
}

const AXES: [IVec3; 3] = [IVec3::X, IVec3::Y, IVec3::Z];

/// One dual vertex per cube of 8 samples the surface passes through: the mean of the crossings on its edges, its normal against
/// the gradient of the trilinear field
fn dual_vertex(field: &Field, values: &[f32], cube: IVec3) -> Option<(Vec3, Vec3)> {
	let corner = |dx: i32, dy: i32, dz: i32| values[at(cube + IVec3::new(dx, dy, dz))];
	let mut sum = Vec3::ZERO;
	let mut count = 0;
	for (a, b) in CUBE_EDGES {
		let (va, vb) = (corner(a.x, a.y, a.z), corner(b.x, b.y, b.z));
		if (va > ISO) != (vb > ISO) {
			let t = ((ISO - va) / (vb - va)).clamp(0.0, 1.0);
			sum += a.as_vec3().lerp(b.as_vec3(), t);
			count += 1;
		}
	}
	if count == 0 {
		return None;
	}
	let local = sum / count as f32;
	let (u, v, w) = (local.x, local.y, local.z);
	let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
	let gx = lerp(lerp(corner(1, 0, 0) - corner(0, 0, 0), corner(1, 1, 0) - corner(0, 1, 0), v), lerp(corner(1, 0, 1) - corner(0, 0, 1), corner(1, 1, 1) - corner(0, 1, 1), v), w);
	let gy = lerp(lerp(corner(0, 1, 0) - corner(0, 0, 0), corner(1, 1, 0) - corner(1, 0, 0), u), lerp(corner(0, 1, 1) - corner(0, 0, 1), corner(1, 1, 1) - corner(1, 0, 1), u), w);
	let gz = lerp(lerp(corner(0, 0, 1) - corner(0, 0, 0), corner(1, 0, 1) - corner(1, 0, 0), u), lerp(corner(0, 1, 1) - corner(0, 1, 0), corner(1, 1, 1) - corner(1, 1, 0), u), v);
	let normal = -Vec3::new(gx, gy, gz);
	let normal = if normal.length_squared() > 1e-12 { normal.normalize() } else { Vec3::Y };
	Some((field.centre(cube) + local * CELL, normal))
}

const CUBE_EDGES: [(IVec3, IVec3); 12] = [
	(IVec3::new(0, 0, 0), IVec3::new(1, 0, 0)),
	(IVec3::new(0, 1, 0), IVec3::new(1, 1, 0)),
	(IVec3::new(0, 0, 1), IVec3::new(1, 0, 1)),
	(IVec3::new(0, 1, 1), IVec3::new(1, 1, 1)),
	(IVec3::new(0, 0, 0), IVec3::new(0, 1, 0)),
	(IVec3::new(1, 0, 0), IVec3::new(1, 1, 0)),
	(IVec3::new(0, 0, 1), IVec3::new(0, 1, 1)),
	(IVec3::new(1, 0, 1), IVec3::new(1, 1, 1)),
	(IVec3::new(0, 0, 0), IVec3::new(0, 0, 1)),
	(IVec3::new(1, 0, 0), IVec3::new(1, 0, 1)),
	(IVec3::new(0, 1, 0), IVec3::new(0, 1, 1)),
	(IVec3::new(1, 1, 0), IVec3::new(1, 1, 1)),
];

/// A surface net of `values` through one chunk: a quad around every edge this chunk owns (its lower sample inside the chunk)
/// where `crosses(inside, outside)` says the surface is drawn. Each quad takes its inside cell's slot for both triangles.
/// Only water and missing materials keep the vertex colour. Other faces take their slot's tint in [`undress`].
fn surface(field: &Field, values: &[f32], crosses: impl Fn(usize, usize) -> bool, color: [u8; 3]) -> (Triangles, Vec<u8>) {
	let mut mesh = Triangles::default();
	let mut faces = Vec::new();
	let mut vertex_of: Vec<Option<u32>> = vec![None; (SIDE * SIDE * SIDE) as usize];
	let mut vertex = |mesh: &mut Triangles, cube: IVec3| -> Option<u32> {
		if cube.min_element() < 0 || cube.max_element() > CHUNK {
			return None;
		}
		let index = at(cube);
		if let Some(vertex) = vertex_of[index] {
			return Some(vertex);
		}
		let (position, normal) = dual_vertex(field, values, cube)?;
		let id = mesh.positions.len() as u32;
		mesh.positions.push(position.to_array());
		mesh.normals.push(normal.to_array());
		let [r, g, b] = color;
		mesh.colors.push([r, g, b, 255]);
		vertex_of[index] = Some(id);
		Some(id)
	};
	for x in 1..=CHUNK {
		for y in 1..=CHUNK {
			for z in 1..=CHUNK {
				let low = IVec3::new(x, y, z);
				for axis in 0..3 {
					let high = low + AXES[axis];
					let (lo, hi) = (at(low), at(high));
					let outward = if crosses(lo, hi) {
						1.0
					} else if crosses(hi, lo) {
						-1.0
					} else {
						continue;
					};
					let (b, c) = (AXES[(axis + 1) % 3], AXES[(axis + 2) % 3]);
					let cubes = [low - b - c, low - c, low, low - b];
					let Some(quad) = cubes.iter().map(|&cube| vertex(&mut mesh, cube)).collect::<Option<Vec<u32>>>() else { continue };
					// Counter-clockwise seen from +axis; turned round when the outside is below
					if outward > 0.0 {
						mesh.indices.extend_from_slice(&[quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
					} else {
						mesh.indices.extend_from_slice(&[quad[0], quad[2], quad[1], quad[0], quad[3], quad[2]]);
					}
					let cell = field.slot[if outward > 0.0 { lo } else { hi }];
					faces.extend_from_slice(&[cell, cell]);
				}
			}
		}
	}
	(mesh, faces)
}

/// A gentle brightness variation of our own (value noise, 8 studs across), 0.94 to 1.06
fn variation(position: Vec3) -> f32 {
	let scaled = position / 8.0;
	let base = scaled.floor();
	let fraction = scaled - base;
	let smooth = fraction * fraction * (Vec3::splat(3.0) - 2.0 * fraction);
	let corner = |offset: Vec3| {
		let point = (base + offset).as_ivec3();
		(hash_of(point.to_array()) >> 40) as f32 / (1u64 << 24) as f32
	};
	let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
	let x0 = lerp(lerp(corner(Vec3::ZERO), corner(Vec3::X), smooth.x), lerp(corner(Vec3::Y), corner(Vec3::new(1.0, 1.0, 0.0)), smooth.x), smooth.y);
	let x1 = lerp(lerp(corner(Vec3::Z), corner(Vec3::new(1.0, 0.0, 1.0)), smooth.x), lerp(corner(Vec3::new(0.0, 1.0, 1.0)), corner(Vec3::ONE), smooth.x), smooth.y);
	0.94 + 0.12 * lerp(x0, x1, smooth.z)
}

fn scaled(color: [u8; 3], by: f32) -> [u8; 3] {
	color.map(|channel| (f32::from(channel) * by).round().clamp(0.0, 255.0) as u8)
}

/// Every chunk's surfaces, in the chunks' order
fn mesh(voxels: &Voxels, look: &Look) -> Vec<ChunkMesh> {
	// An edge belongs to the chunk of its lower sample, so a chunk's surface may be drawn by the chunk below or behind it
	let mut chunks = std::collections::BTreeSet::new();
	for &(x, y, z) in voxels.chunks.keys() {
		for dx in -1..=0 {
			for dy in -1..=0 {
				for dz in -1..=0 {
					chunks.insert((x + dx, y + dy, z + dz));
				}
			}
		}
	}
	let chunks: Vec<(i32, i32, i32)> = chunks.into_iter().collect();
	chunks.into_par_iter().filter_map(|chunk| mesh_chunk(voxels, look, IVec3::from(chunk))).collect()
}

/// One chunk's surfaces; none where it draws nothing
#[doc(hidden)]
pub fn mesh_chunk(voxels: &Voxels, look: &Look, chunk: IVec3) -> Option<ChunkMesh> {
	let field = Field::of(voxels, chunk);
	let (solid, faces) = surface(&field, &field.solid, |inside, outside| field.solid[inside] > ISO && field.solid[outside] <= ISO, INVALID);
	let water_inside = |index: usize| field.liquid[index] > ISO && field.solid[index] <= ISO;
	let open = |index: usize| field.liquid[index] <= ISO && field.solid[index] <= ISO;
	let (water, _) = surface(&field, &field.liquid, |inside, outside| water_inside(inside) && open(outside), look.water.color);
	if solid.indices.is_empty() && water.indices.is_empty() {
		return None;
	}
	let grass = if look.decoration { grass(&solid, &faces, look) } else { Vec::new() };
	let bits = |samples: &[f32]| samples.iter().map(|sample| sample.to_bits()).collect::<Vec<u32>>();
	let key = hash_of((chunk.to_array(), bits(&field.solid), bits(&field.liquid), &field.slot, look.ground()));
	Some(ChunkMesh { key, solid, faces, water, waved: Mutex::default(), grass })
}

/// Grass blades take the same slot as the face they grow on, even where several materials share its vertices.
fn grass(solid: &Triangles, faces: &[u8], look: &Look) -> Vec<Blade> {
	let mut blades = Vec::new();
	for (triangle, &slot) in solid.indices.chunks_exact(3).zip(faces) {
		let slot = usize::from(slot);
		if !look.grass[slot] {
			continue;
		}
		let [a, b, c] = [0, 1, 2].map(|corner| Vec3::from(solid.positions[triangle[corner] as usize]));
		let cross = (b - a).cross(c - a);
		let area = cross.length() * 0.5;
		if area <= 1e-6 || cross.normalize().y < 0.6 {
			continue;
		}
		let seed = hash_of([a, b, c].map(|p| p.to_array().map(f32::to_bits)));
		let wanted = area * GRASS_PER_STUD2;
		let count = wanted.floor() as u64 + u64::from(unit(seed, 0) < wanted.fract());
		let color = scaled(look.colors[slot], variation(a));
		for index in 0..count {
			let (mut u, mut v) = (unit(seed, 1 + index * 4), unit(seed, 2 + index * 4));
			if u + v > 1.0 {
				(u, v) = (1.0 - u, 1.0 - v);
			}
			let angle = unit(seed, 3 + index * 4) * std::f32::consts::TAU;
			blades.push(Blade {
				foot: a + (b - a) * u + (c - a) * v,
				side: Vec3::new(angle.cos(), 0.0, angle.sin()),
				height: 0.6 + 0.4 * unit(seed, 4 + index * 4),
				phase: unit(seed ^ 0x5bd1_e995, index),
				color,
			});
		}
	}
	blades
}

/// A number from 0 to 1 drawn from a seed and an index
fn unit(seed: u64, index: u64) -> f32 {
	(hash_of((seed, index)) >> 40) as f32 / (1u64 << 24) as f32
}

/// The grass's sway: cycles a second and how far the wind leans the tips, as a share of a blade's height (own: a gentle sway
/// with no wind, faster and leaning along the wind as it grows)
fn sway(wind: Vec3) -> (f32, Vec3) {
	let flat = Vec3::new(wind.x, 0.0, wind.z);
	let strength = flat.length();
	let lean = if strength > 1e-6 { flat / strength * (strength / 30.0).min(1.0) * 0.6 } else { Vec3::ZERO };
	(0.4 + 0.02 * strength.min(50.0), lean)
}

fn blade_mesh(blades: &[Blade], length: f32, lean: Vec3, phase: f32) -> Triangles {
	let mut mesh = Triangles::default();
	for blade in blades {
		let height = length * blade.height;
		let swing = (std::f32::consts::TAU * (phase + blade.phase)).sin() * 0.15;
		let tip_offset = (lean + blade.side.cross(Vec3::Y) * swing) * height;
		let tip = blade.foot + Vec3::Y * height + tip_offset;
		let half = blade.side * (BLADE_WIDTH * 0.5);
		let normal = blade.side.cross(tip - blade.foot).normalize_or(Vec3::X);
		let first = mesh.positions.len() as u32;
		for (position, shade) in [(blade.foot - half, 0.8), (blade.foot + half, 0.8), (tip, 1.05)] {
			mesh.positions.push(position.to_array());
			mesh.normals.push(normal.to_array());
			let [r, g, b] = scaled(blade.color, shade);
			mesh.colors.push([r, g, b, 255]);
		}
		mesh.indices.extend_from_slice(&[first, first + 1, first + 2]);
	}
	mesh
}

/// How long the water's waves are along X and along Z, in studs, at a WaterWaveSize of `size`
pub fn wave_length(size: f32) -> f32 {
	85.0 * size.sqrt()
}

/// The water's height offset at a point, `phase` through the cycle: waves 1.27 studs up and down per WaterWaveSize that stand along Z
/// and go along X, WaterWaveSpeed studs a second towards -X (Studio 0.751: the outlines of thin strips of water along X and Z at six
/// sizes, and 150 timed ones at speeds of 0, 1, 10 and 100)
pub fn wave_height(x: f32, z: f32, size: f32, phase: f32) -> f32 {
	let tau = std::f32::consts::TAU;
	let length = wave_length(size);
	1.27 * size * (tau * z / length).sin() * (tau * (x / length + phase)).cos()
}

/// Moves the water's surface facing up by the waves. Its normals stay: Studio's water reflects the same sky at a WaterWaveSize of 0,
/// 0.5 and 1.
fn waves(triangles: &Triangles, size: f32, phase: f32) -> Triangles {
	let mut moved = triangles.clone();
	if size <= 0.0 {
		return moved;
	}
	for (position, normal) in moved.positions.iter_mut().zip(&moved.normals) {
		if normal[1] >= 0.5 {
			position[1] += wave_height(position[0], position[2], size, phase);
		}
	}
	moved
}

