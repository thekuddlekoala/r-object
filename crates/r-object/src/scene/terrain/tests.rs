//! What Roblox's documentation states about Terrain's picture, one test per sentence quoted (create.roblox.com/docs, from
//! github.com/Roblox/creator-docs at 922ac3d7). Pages: Terrain (C), Environmental terrain (G:terrain), Custom terrain materials
//! (G:custom), Global wind (G:wind).

use glam::{IVec3, Vec3};
use rbx_dom_weak::types::{Color3, Color3uint8, MaterialColors, TerrainMaterials, Variant, Vector3};
use rbx_dom_weak::{InstanceBuilder, WeakDom};

use super::super::extract::extract;
use super::super::load::Document;
use super::super::{Geometry, Part, Scene};
use super::*;

mod own;

pub(in crate::scene) const GRASS: u8 = 2;
const LEAFY_GRASS: u8 = 19;
pub(in crate::scene) const ROCK: u8 = 8;

pub(in crate::scene) fn fill(voxels: &mut Voxels, low: IVec3, high: IVec3, cell: Cell) {
	for x in low.x..=high.x {
		for y in low.y..=high.y {
			for z in low.z..=high.z {
				voxels.set(IVec3::new(x, y, z), cell);
			}
		}
	}
}

pub(in crate::scene) fn full(slot: u8) -> Cell {
	Cell { slot, solid: 255, liquid: 0 }
}

fn water() -> Cell {
	Cell { slot: AIR_SLOT, solid: 0, liquid: 255 }
}

/// A place with the 2022 materials whose Workspace.Terrain holds `voxels` and `properties`
fn place(voxels: &Voxels, properties: Vec<(&str, Variant)>, wind: Vec3) -> Document {
	let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
	let root = dom.root_ref();
	let workspace = dom.insert(root, InstanceBuilder::new("Workspace").with_property("GlobalWind", Vector3::new(wind.x, wind.y, wind.z)));
	let mut terrain = InstanceBuilder::new("Terrain").with_name("Terrain").with_property(VOXELS, Variant::BinaryString(voxels.encode().into()));
	for (name, value) in properties {
		terrain = terrain.with_property(name, value);
	}
	dom.insert(workspace, terrain);
	dom.insert(root, InstanceBuilder::new("MaterialService").with_property("Use2022Materials", true));
	Document::new(dom)
}

fn drawn(voxels: &Voxels, properties: Vec<(&str, Variant)>) -> Scene {
	extract(&place(voxels, properties, Vec3::ZERO))
}

fn terrain_parts<'a>(scene: &'a Scene, suffix: &'a str) -> impl Iterator<Item = &'a Part> + 'a {
	scene.parts.iter().map(|part| &**part).filter(move |part| part.class == "Terrain" && part.path.ends_with(suffix) && (suffix != "Terrain" || !part.path.contains('#')))
}

/// Every vertex of the parts, in world studs, with its colour
fn vertices<'a>(parts: impl Iterator<Item = &'a Part>) -> Vec<(Vec3, [u8; 4])> {
	let mut out = Vec::new();
	for part in parts {
		let Geometry::Collision { mesh, .. } = &part.geometry else { panic!("terrain drawn as {:?}", part.geometry) };
		for (position, color) in mesh.positions.iter().zip(&mesh.colors) {
			out.push((part.cframe.transform_point3(Vec3::from(*position)), *color));
		}
	}
	out
}

fn solid(scene: &Scene) -> Vec<(Vec3, [u8; 4])> {
	vertices(terrain_parts(scene, "Terrain"))
}

fn bounds(points: &[(Vec3, [u8; 4])]) -> (Vec3, Vec3) {
	points.iter().fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)), |(low, high), (p, _)| (low.min(*p), high.max(*p)))
}

/// Terrain "It is based on a 4×4×4 grid of cells, where each cell has a number between 0 and 1 representing how much the
/// geometry should occupy the cell": a block of full cells 0 to 2 on each axis is drawn from 0 to 12 studs; CellCornerToWorld
/// puts cell (x, y, z)'s corner at (x * 4, y * 4, z * 4).
#[test]
fn full_cells_fill_their_four_stud_cubes() {
	let mut voxels = Voxels::default();
	fill(&mut voxels, IVec3::ZERO, IVec3::splat(2), full(ROCK));
	let points = solid(&drawn(&voxels, vec![]));
	assert!(!points.is_empty(), "no terrain drawn");
	let (low, high) = bounds(&points);
	assert!(low.abs_diff_eq(Vec3::ZERO, 1e-3) && high.abs_diff_eq(Vec3::splat(12.0), 1e-3), "{low} .. {high}");
	let top = points.iter().filter(|(p, _)| (p.x - 6.0).abs() < 2.1 && (p.z - 6.0).abs() < 2.1).map(|(p, _)| p.y).fold(f32::NEG_INFINITY, f32::max);
	assert!((top - 12.0).abs() < 1e-3, "top {top}");
}

/// Every triangle, world-space, as its three corners and the mean of its vertex normals
fn triangles<'a>(parts: impl Iterator<Item = &'a Part>) -> Vec<([Vec3; 3], Vec3)> {
	let mut out = Vec::new();
	for part in parts {
		let Geometry::Collision { mesh, .. } = &part.geometry else { panic!("terrain drawn as {:?}", part.geometry) };
		for triangle in mesh.indices.chunks_exact(3) {
			let corners = [0, 1, 2].map(|corner| part.cframe.transform_point3(Vec3::from(mesh.positions[triangle[corner] as usize])));
			let normal = [0, 1, 2].map(|corner| Vec3::from(mesh.normals[triangle[corner] as usize])).into_iter().sum::<Vec3>();
			out.push((corners, part.cframe.transform_vector3(normal)));
		}
	}
	out
}

/// Terrain "The occupancy determines how the cell will morph together with surrounding cells, and the result is the illusion
/// of having no grid constraint": lowering a top cell's occupancy lowers the surface over it, smoothly, not in 4 stud steps.
#[test]
fn occupancy_shapes_the_surface() {
	let height_over = |occupancy: u8| {
		let mut voxels = Voxels::default();
		fill(&mut voxels, IVec3::new(-3, 0, -3), IVec3::new(3, 0, 3), full(ROCK));
		voxels.set(IVec3::new(0, 1, 0), Cell { slot: ROCK, solid: occupancy, liquid: 0 });
		let points = solid(&drawn(&voxels, vec![]));
		points.iter().filter(|(p, _)| (p.x - 2.0).abs() < 2.0 && (p.z - 2.0).abs() < 2.0).map(|(p, _)| p.y).fold(f32::NEG_INFINITY, f32::max)
	};
	let (full_top, three_quarters, half) = (height_over(255), height_over(191), height_over(128));
	assert!(full_top > three_quarters && three_quarters > half && half >= 4.0 - 1e-3, "{full_top} {three_quarters} {half}");
	assert!(full_top < 8.0 + 1e-3 && (full_top - three_quarters) < 4.0, "{full_top} {three_quarters}");
}

/// G:terrain lists Air with "no visual appearance": occupied Air cells draw nothing.
#[test]
fn air_draws_nothing() {
	let mut voxels = Voxels::default();
	fill(&mut voxels, IVec3::ZERO, IVec3::splat(2), Cell { slot: AIR_SLOT, solid: 255, liquid: 0 });
	assert!(solid(&drawn(&voxels, vec![])).is_empty());
}

/// Terrain.MaxExtents "spans from (-32000, -32000, -32000) to (32000, 32000, 32000) in cell coordinates": cells past it hold
/// nothing.
#[test]
fn cells_past_the_extents_are_dropped() {
	let mut voxels = Voxels::default();
	voxels.set(IVec3::new(32_001, 0, 0), full(ROCK));
	voxels.set(IVec3::new(32_000, 0, 0), full(ROCK));
	assert_eq!(voxels.get(IVec3::new(32_001, 0, 0)), Cell::default());
	assert_eq!(voxels.get(IVec3::new(32_000, 0, 0)), full(ROCK));
	let decoded = Voxels::decode(&voxels.encode()).unwrap();
	assert_eq!(decoded.get(IVec3::new(32_001, 0, 0)), Cell::default());
	assert_eq!(decoded.get(IVec3::new(32_000, 0, 0)), full(ROCK));
}

/// G:terrain colour key: "With default colors, solid materials still match this table." A block of each is drawn in its colour of the
/// key: Terrain material Asphalt, Terrain material Basalt, Terrain material Brick, Terrain material Cobblestone, Terrain material
/// Concrete, Terrain material CrackedLava, Terrain material Glacier, Terrain material Grass, Terrain material Ground, Terrain material
/// Ice, Terrain material LeafyGrass, Terrain material Limestone, Terrain material Mud, Terrain material Pavement, Terrain material
/// Rock, Terrain material Salt, Terrain material Sand, Terrain material Sandstone, Terrain material Slate, Terrain material Snow and
/// Terrain material WoodPlanks.
#[test]
fn default_colors_are_the_colour_key() {
	let table: [(&str, [u8; 3]); 21] = [
		("Asphalt", [115, 123, 107]),
		("Basalt", [30, 30, 37]),
		("Brick", [138, 86, 62]),
		("Cobblestone", [132, 123, 90]),
		("Concrete", [127, 102, 63]),
		("CrackedLava", [232, 156, 74]),
		("Glacier", [101, 176, 234]),
		("Grass", [106, 127, 63]),
		("Ground", [102, 92, 59]),
		("Ice", [129, 194, 224]),
		("LeafyGrass", [115, 132, 74]),
		("Limestone", [206, 173, 148]),
		("Mud", [58, 46, 36]),
		("Pavement", [148, 148, 140]),
		("Rock", [102, 108, 111]),
		("Salt", [198, 189, 181]),
		("Sand", [143, 126, 95]),
		("Sandstone", [137, 90, 71]),
		("Slate", [63, 127, 107]),
		("Snow", [195, 199, 218]),
		("WoodPlanks", [139, 109, 79]),
	];
	let bare = WeakDom::new(InstanceBuilder::new("Terrain"));
	let look = Look::read(bare.root(), &Voxels::default(), Vec3::ZERO);
	for (name, color) in table {
		let slot = DEFAULT_MATERIALS.iter().position(|material| *material == name).unwrap() + 2;
		assert_eq!(look.colors[slot], color, "{name}");
		let mut voxels = Voxels::default();
		fill(&mut voxels, IVec3::ZERO, IVec3::splat(1), full(slot as u8));
		let points = solid(&drawn(&voxels, vec![]));
		assert!(!points.is_empty() && points.iter().all(|(_, drawn)| drawn[..3] == color), "{name}");
	}
}

/// Terrain:GetMaterialColor "This color represents the tint applied to the material's base texture"; Terrain:SetMaterialColor
/// "Terrain material will shift its base color toward specified color", kept in Terrain.MaterialColors; G:terrain "A material's color
/// applies to all terrain of that material in the place".
#[test]
fn material_colors_tint_their_material() {
	let mut colors = MaterialColors::new();
	colors.set_color(TerrainMaterials::Rock, Color3uint8::new(200, 20, 20));
	let mut voxels = Voxels::default();
	fill(&mut voxels, IVec3::ZERO, IVec3::splat(1), full(ROCK));
	fill(&mut voxels, IVec3::new(10, 0, 0), IVec3::new(11, 1, 1), full(ROCK));
	let points = solid(&drawn(&voxels, vec![("MaterialColors", Variant::MaterialColors(colors))]));
	assert!(!points.is_empty() && points.iter().all(|(_, color)| color[..3] == [200, 20, 20]), "{:?}", &points[..points.len().min(3)]);
}

/// G:custom "Slot 0 is Air and slot 1 is Water ... Slots 2 to 22 hold the default terrain materials ... Slots 23 to 63 are free
/// for custom materials", set with SetMaterialSlot's base material and "color as a tint"; G:terrain "it doesn't change custom
/// terrain materials", "To give one area its own color, such as a single cliff or a patch of darker grass, create a custom terrain
/// material for it instead": the rock beside it keeps its own.
#[test]
fn custom_slots_draw_their_tint() {
	let mut colors = MaterialColors::new();
	colors.set_color(TerrainMaterials::Rock, Color3uint8::new(200, 20, 20));
	let mut voxels = Voxels::default();
	voxels.slots.push(SlotEntry { slot: 40, base: 896, color: [190, 90, 60], cleared: false, variant: String::new() });
	fill(&mut voxels, IVec3::ZERO, IVec3::splat(1), full(40));
	fill(&mut voxels, IVec3::new(10, 0, 0), IVec3::new(11, 1, 1), full(ROCK));
	let points = solid(&drawn(&voxels, vec![("MaterialColors", Variant::MaterialColors(colors))]));
	let (custom, rock): (Vec<_>, Vec<_>) = points.iter().partition(|(p, _)| p.x < 20.0);
	assert!(!custom.is_empty() && custom.iter().all(|(_, color)| color[..3] == [190, 90, 60]));
	assert!(!rock.is_empty() && rock.iter().all(|(_, color)| color[..3] == [200, 20, 20]));
}

/// G:custom "Calling SetMaterialSlot on slots 2 to 22 restyles that default material everywhere".
#[test]
fn a_set_default_slot_restyles_its_material() {
	let mut voxels = Voxels::default();
	voxels.slots.push(SlotEntry { slot: GRASS, base: 896, color: [10, 10, 200], cleared: false, variant: String::new() });
	fill(&mut voxels, IVec3::ZERO, IVec3::splat(1), full(GRASS));
	assert!(solid(&drawn(&voxels, vec![])).iter().all(|(_, color)| color[..3] == [10, 10, 200]));
}

/// Terrain:ResetMaterialSlot "Any voxel whose SolidMaterialIndex channel still references the cleared slot renders using an
/// invalid-material indicator"; G:custom "Terrain that still uses it turns bright purple until you repaint it".
#[test]
fn cleared_and_unset_slots_turn_purple() {
	for entry in [Some(SlotEntry { slot: 40, base: 896, color: [190, 90, 60], cleared: true, variant: String::new() }), None] {
		let mut voxels = Voxels::default();
		voxels.slots.extend(entry);
		fill(&mut voxels, IVec3::ZERO, IVec3::splat(1), full(40));
		let points = solid(&drawn(&voxels, vec![]));
		assert!(!points.is_empty() && points.iter().all(|(_, color)| color[..3] == INVALID));
	}
}

fn pool() -> Voxels {
	let mut voxels = Voxels::default();
	fill(&mut voxels, IVec3::new(-8, -2, -8), IVec3::new(8, -1, 8), full(ROCK));
	fill(&mut voxels, IVec3::new(-6, 0, -6), IVec3::new(6, 1, 6), water());
	voxels
}

/// Terrain.WaterColor "The tint color applied to Terrain water.", "The default value is [0.05, 0.33, 0.36] (a dark teal).";
/// Terrain.WaterTransparency "The default value is 0.3."; Terrain.WaterReflectance "The default value is 1". Terrain material Water.
#[test]
fn water_takes_its_documented_defaults() {
	let scene = drawn(&pool(), vec![]);
	let water: Vec<&Part> = terrain_parts(&scene, WATER_SUFFIX).collect();
	assert!(!water.is_empty(), "no water drawn");
	for part in &water {
		assert_eq!((part.transparency, part.reflectance), (0.3, 1.0));
	}
	// The docs give the default to two decimals
	let documented = [0.05f32, 0.33, 0.36];
	assert!(vertices(water.into_iter()).iter().all(|(_, color)| (0..3).all(|channel| (f32::from(color[channel]) / 255.0 - documented[channel]).abs() <= 0.005 + 0.5 / 255.0)));
}

/// Terrain.WaterColor, "The tint of Terrain water."; Terrain.WaterTransparency "on a scale of 0 (fully opaque) to 1 (fully
/// transparent)", Terrain.WaterReflectance "on a scale of 0 (no reflections) to 1 (fully opaque reflections)".
#[test]
fn water_takes_its_properties() {
	let scene = drawn(&pool(), vec![("WaterColor", Color3::new(1.0, 0.0, 0.5).into()), ("WaterTransparency", 0.8f32.into()), ("WaterReflectance", 0.25f32.into())]);
	let water: Vec<&Part> = terrain_parts(&scene, WATER_SUFFIX).collect();
	assert!(!water.is_empty() && water.iter().all(|part| (part.transparency, part.reflectance) == (0.8, 0.25)));
	assert!(vertices(water.into_iter()).iter().all(|(_, color)| color[..3] == [255, 0, 128]));
	let clamped = drawn(&pool(), vec![("WaterTransparency", 3.0f32.into()), ("WaterReflectance", (-1.0f32).into())]);
	assert!(terrain_parts(&clamped, WATER_SUFFIX).all(|part| (part.transparency, part.reflectance) == (CLEAR_WATER, 0.0)));
}

fn top_heights(scene: &mut Scene, time: f32) -> Vec<f32> {
	advance(scene, time);
	let mut points = vertices(terrain_parts(scene, WATER_SUFFIX));
	points.retain(|(p, _)| p.x.abs() < 18.0 && p.z.abs() < 18.0 && p.y > 4.0);
	points.sort_by(|a, b| (a.0.x, a.0.z).partial_cmp(&(b.0.x, b.0.z)).unwrap());
	points.iter().map(|(p, _)| p.y).collect()
}

/// Terrain.WaterWaveSize "Sets the maximum height of Terrain water waves in studs. This is currently constrained to between 0
/// and 1." In Studio they go 1.27 studs up and as far down per WaterWaveSize (studio-public-api water-ripples, waves).
#[test]
fn waves_are_as_high_as_studios() {
	for (size, expected) in [(0.5f32, 1.27f32), (1.0, 2.54), (4.0, 2.54)] {
		let mut scene = drawn(&pool(), vec![("WaterWaveSize", size.into()), ("WaterWaveSpeed", 85.0f32.into())]);
		let mut low = f32::INFINITY;
		let mut high = f32::NEG_INFINITY;
		for step in 0..64 {
			for height in top_heights(&mut scene, step as f32 / 64.0) {
				low = low.min(height);
				high = high.max(height);
			}
		}
		// (the pool is too narrow for the crest of the longest)
		assert!(high - low <= expected + 1e-3 && high - low > expected * 0.9, "size {size}: {low} .. {high}");
	}
	let mut still = drawn(&pool(), vec![("WaterWaveSize", 0.0f32.into())]);
	let heights = top_heights(&mut still, 0.3);
	assert!(heights.iter().all(|height| (height - heights[0]).abs() < 1e-4), "{heights:?}");
}

/// Studio's waves stand along Z and go along X: at a WaterWaveSize of 0.25 they are 42.5 studs long, a quarter of that from none to
/// the highest (studio-public-api water-ripples, waves).
#[test]
fn waves_stand_along_z_and_go_along_x() {
	let quarter = 42.5 / 4.0;
	let height = |x: f32, z: f32, phase: f32| wave_height(x, z, 0.25, phase);
	assert!(height(3.0, 0.0, 0.2).abs() < 1e-4, "none along Z = 0");
	assert!((height(0.0, quarter, 0.0) - 0.3175).abs() < 1e-4 && (height(0.0, -quarter, 0.0) + 0.3175).abs() < 1e-4);
	assert!(height(quarter, quarter, 0.0).abs() < 1e-4);
	assert!((height(-quarter, quarter, 0.25) - 0.3175).abs() < 1e-4, "a quarter of the cycle on, the crest is a quarter of a wave nearer -X");
}

/// Terrain.WaterWaveSpeed "... This is currently constrained to between 0 and 100." In Studio the waves go that many studs a second
/// (studio-public-api water-ripples, timed).
#[test]
fn waves_go_wave_speed_studs_a_second() {
	let mut scene = drawn(&pool(), vec![("WaterWaveSize", 1.0f32.into()), ("WaterWaveSpeed", 42.5f32.into())]);
	let start = top_heights(&mut scene, 0.0);
	assert_eq!(top_heights(&mut scene, 2.0), start, "waves of 85 studs are back after 2 s");
	assert_ne!(top_heights(&mut scene, 1.0), start, "half way through at 1 s");
	let mut capped = drawn(&pool(), vec![("WaterWaveSize", 1.0f32.into()), ("WaterWaveSpeed", 1000.0f32.into())]);
	let start = top_heights(&mut capped, 0.0);
	assert_eq!(top_heights(&mut capped, 0.85), start, "capped at 100: back after 0.85 s");
	let mut still = drawn(&pool(), vec![("WaterWaveSize", 1.0f32.into()), ("WaterWaveSpeed", 0.0f32.into())]);
	let start = top_heights(&mut still, 0.0);
	assert_eq!(top_heights(&mut still, 0.37), start);
}

/// The ripples run through their 24 maps in 20 seconds at a WaterWaveSpeed of 1, whatever the WaterWaveSize, and stand still at 0
/// (studio-public-api water-ripples, timed).
#[test]
fn ripples_run_through_their_loop_with_wave_speed() {
	for (speed, time, expected) in [(1.0f32, 0.0f32, 0.0f32), (1.0, 5.0, 6.0), (1.0, 20.0, 0.0), (10.0, 0.5, 6.0), (10.0, 2.0, 0.0), (100.0, 0.05, 6.0), (0.0, 7.3, 0.0)] {
		for size in [0.0f32, 1.0] {
			let mut scene = drawn(&pool(), vec![("WaterWaveSize", size.into()), ("WaterWaveSpeed", speed.into())]);
			advance(&mut scene, time);
			let water = scene.parts.iter().find(|part| part.path.ends_with(WATER_SUFFIX)).expect("water");
			assert_eq!(water.ripples, Some(expected), "speed {speed}, {time} s, size {size}");
		}
	}
}

/// The water's mesh is made again only when the waves have moved, their size or the colour changed: at every other step of the
/// ripples, and always at a WaterWaveSize of 0, it is the one of the moment before.
#[test]
fn ripples_move_over_the_same_mesh() {
	let water = |scene: &mut Scene, time: f32| {
		advance(scene, time);
		scene.parts.iter().filter(|part| part.path.ends_with(WATER_SUFFIX)).map(|part| {
			let Geometry::Collision { mesh, .. } = &part.geometry else { panic!("{:?}", part.geometry) };
			(std::sync::Arc::as_ptr(mesh), part.ripples.unwrap())
		}).unzip::<_, _, Vec<_>, Vec<_>>()
	};
	// (a colour no other test has: scenes of one terrain share its chunks)
	let color = |blue: f32| ("WaterColor", Color3::new(0.3, 0.7, blue).into());
	let mut flat = drawn(&pool(), vec![color(0.1), ("WaterWaveSize", 0.0f32.into())]);
	let (meshes, ripples) = water(&mut flat, 0.0);
	assert!(meshes.len() > 1, "a pool of one chunk");
	for frame in 1..30 {
		let (now, moved) = water(&mut flat, frame as f32 / 30.0);
		assert_eq!(now, meshes, "frame {frame}");
		assert_ne!(moved, ripples, "frame {frame}");
	}
	// (at the default waves a step is 0.051 s, one of the ripples 0.0104 s)
	let mut waves = drawn(&pool(), vec![color(0.2)]);
	let (at_rest, _) = water(&mut waves, 0.0);
	assert_eq!(water(&mut waves, 0.02).0, at_rest, "before the waves' first step");
	let (moved, _) = water(&mut waves, 0.03);
	assert!(moved.iter().zip(&at_rest).all(|(now, then)| now != then), "the waves' first step");
	assert_eq!(water(&mut waves, 0.0).0, at_rest, "at rest again, as each frame's scene is extracted");
	assert_eq!(water(&mut waves, 0.04).0, moved);
}

/// G:terrain "By default, terrain water ripples, oscillates, and shimmers with a subtle motion."; "Materials affect both the shape
/// and appearance of terrain in the world; for example, animated grass renders only on the Grass material and the Water material
/// ripples" (the grass: decoration_grows_grass_on_grass_only): the water moves and the rock about it does not.
#[test]
fn default_water_moves() {
	let mut scene = drawn(&pool(), vec![]);
	let start = top_heights(&mut scene, 0.0);
	let rock = solid(&scene);
	assert_ne!(top_heights(&mut scene, 1.5), start);
	assert_eq!(solid(&scene), rock);
}

fn meadow(material: u8) -> Voxels {
	let mut voxels = Voxels::default();
	fill(&mut voxels, IVec3::new(-4, -1, -4), IVec3::new(4, -1, 4), full(material));
	voxels
}

fn blades(scene: &Scene) -> Vec<(Vec3, [u8; 4])> {
	vertices(terrain_parts(scene, GRASS_SUFFIX))
}

/// Terrain.Decoration "Currently enables or disables animated grass on the Grass terrain material".
#[test]
fn decoration_grows_grass_on_grass_only() {
	let on = || vec![("Decoration", Variant::Bool(true))];
	assert!(!blades(&drawn(&meadow(GRASS), on())).is_empty(), "no grass on Grass");
	assert!(blades(&drawn(&meadow(LEAFY_GRASS), on())).is_empty(), "grass on LeafyGrass");
	assert!(blades(&drawn(&meadow(ROCK), on())).is_empty(), "grass on Rock");
	assert!(blades(&drawn(&meadow(GRASS), vec![("Decoration", Variant::Bool(false))])).is_empty(), "grass with Decoration off");
}

/// Terrain.GrassLength "Specifies the length of animated grass ... Valid values are between 0.1 and 1.";
/// G:terrain "Adjust the grass length by entering a value between 0.1 and 1 for the GrassLength property."
#[test]
fn grass_length_sets_the_blades_height() {
	let tallest = |length: f32| {
		let scene = drawn(&meadow(GRASS), vec![("Decoration", Variant::Bool(true)), ("GrassLength", length.into())]);
		blades(&scene).iter().map(|(p, _)| p.y).fold(f32::NEG_INFINITY, f32::max)
	};
	let (short, long, past) = (tallest(0.2), tallest(1.0), tallest(5.0));
	assert!(short > 0.0 && short <= 0.2 + 1e-3, "{short}");
	assert!(long > 0.5 && long <= 1.0 + 1e-3, "{long}");
	assert_eq!(past, long, "GrassLength is at most 1");
	assert!(tallest(0.0) > 0.0 && tallest(0.0) <= 0.1 + 1e-3, "GrassLength is at least 0.1");
}

/// G:terrain "By default, grass sways gently in a simulated wind, and you can adjust the direction/strength of its animation
/// through global wind"; G:wind "The GlobalWind vector sets the direction and strength that wind blows through a game, affecting
/// terrain grass".
#[test]
fn grass_sways_and_leans_with_the_wind() {
	let tips = |wind: Vec3, time: f32| {
		let mut scene = extract(&place(&meadow(GRASS), vec![("Decoration", Variant::Bool(true)), ("GrassLength", 1.0f32.into())], wind));
		advance(&mut scene, time);
		blades(&scene).chunks_exact(3).map(|blade| blade[2].0 - (blade[0].0 + blade[1].0) * 0.5).collect::<Vec<Vec3>>()
	};
	let calm = tips(Vec3::ZERO, 0.0);
	assert_ne!(tips(Vec3::ZERO, 0.6), calm, "no sway without wind");
	let mean_x = |tips: &[Vec3]| tips.iter().map(|tip| tip.x).sum::<f32>() / tips.len() as f32;
	assert!(mean_x(&tips(Vec3::new(30.0, 0.0, 0.0), 0.0)) > mean_x(&calm) + 0.3, "the wind doesn't lean the grass");
	assert!(mean_x(&tips(Vec3::new(-30.0, 0.0, 0.0), 0.0)) < mean_x(&calm) - 0.3);
}
