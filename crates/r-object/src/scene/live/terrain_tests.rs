//! A live scene's terrain and wind: what typed takes bring chunk by chunk is drawn as a file of the same cells is.

use std::sync::Arc;

use glam::{IVec3, Vec3};
use rbx_dom_weak::types::{CFrame, Color3, Matrix3, Variant, Vector3};
use rbx_dom_weak::{InstanceBuilder, WeakDom, ustr};

use super::{Live, Mode};
use crate::scene::load::Document;
use crate::scene::terrain::tests::{GRASS, ROCK, fill, full};
use crate::scene::terrain::{self, Cell, SlotEntry, VOXELS, Voxels};
use crate::scene::typed_delta::{TypedDeltaAction, TypedDeltaFrame, TypedDeltaInstance, TypedDeltaTarget, TypedDeltaValue};
use crate::scene::Part;

/// The chunks of `to` that differ from `from`, one that emptied as Air, and all its slot entries: a typed take's terrain
fn changed(from: &Voxels, to: &Voxels) -> Vec<u8> {
	let air = || Box::new([Cell::default(); 4096]);
	let mut out = Voxels { slots: to.slots.clone(), ..Default::default() };
	for key in from.chunks.keys().chain(to.chunks.keys()) {
		let cells = to.chunks.get(key).cloned().unwrap_or_else(air);
		if from.chunks.get(key).cloned().unwrap_or_else(air) != cells {
			out.chunks.insert(*key, cells);
		}
	}
	out.encode()
}

fn root_terrain(wind: f32) -> InstanceBuilder {
	InstanceBuilder::new("Terrain").with_name("Terrain").with_property("Decoration", true).with_property("WaterWaveSize", 0.5f32).with_property("WaterColor", Color3::new(0.05, 0.33, 0.36)).with_property("GlobalWind", Vector3::new(wind, 0.0, 0.0))
}

fn take(frame: u32) -> TypedDeltaFrame {
	let time = f64::from(frame) / 60.0;
	TypedDeltaFrame { frame, time, frames: vec![time], ..Default::default() }
}

fn set(frame: u32, target: TypedDeltaTarget, property: &str, value: TypedDeltaValue) -> TypedDeltaAction {
	TypedDeltaAction::Set { at: f64::from(frame) / 60.0, target, property: ustr(property), value }
}

fn live(mode: Mode) -> Live {
	Live::new().without_screen().with_mode(mode)
}

/// The scene's terrain parts, but for the instance they name
fn terrain_parts(parts: &[Arc<Part>]) -> Vec<Part> {
	parts.iter().filter(|part| part.class == "Terrain").map(|part| Part { referent: None, ..Part::clone(part) }).collect()
}

/// What a recording of a Terrain with `voxels` draws at `time`
fn of_a_file(voxels: &Voxels, wind: f32, time: f32) -> Vec<Part> {
	let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
	let root = dom.root_ref();
	dom.insert(root, root_terrain(wind).with_property(VOXELS, Variant::BinaryString(voxels.encode().into())));
	let mut scene = crate::scene::extract::extract(&Document::new(dom));
	terrain::advance(&mut scene, time);
	terrain_parts(&scene.parts)
}

/// Fills, edits, clears, a slot's new colour and a wind, take by take: every frame draws what a file of its cells draws, the scene
/// kept from frame to frame and the one resolved anew alike.
#[test]
fn a_live_terrain_is_drawn_as_a_file_of_its_cells() {
	let mut live = live(Mode::Check);
	let (mut sent, mut voxels) = (Voxels::default(), Voxels::default());
	let mut wind = 0.0;
	for frame in 0..12u32 {
		let mut next = take(frame);
		match frame {
			// ground over four chunks and more, and a pool beside it
			1 => {
				next.file_roots.push(root_terrain(wind));
				fill(&mut voxels, IVec3::new(-20, -3, -20), IVec3::new(20, 0, 20), full(GRASS));
				fill(&mut voxels, IVec3::new(24, -2, 0), IVec3::new(40, 0, 16), Cell { slot: terrain::WATER_SLOT, solid: 255, liquid: 0 });
			}
			// one cell inside a chunk, one at the corner of eight
			2 => voxels.set(IVec3::new(5, 1, 5), full(ROCK)),
			3 => voxels.set(IVec3::new(0, 0, 0), Cell::default()),
			4 => fill(&mut voxels, IVec3::new(-5, 1, -5), IVec3::new(-1, 6, -1), Cell { slot: ROCK, solid: 140, liquid: 0 }),
			5 => voxels.slots.push(SlotEntry { slot: ROCK, base: 896, color: [200, 30, 40], cleared: false, variant: String::new() }),
			6 => {
				wind = 25.0;
				next.actions.push(set(frame, TypedDeltaTarget::Terrain, "GlobalWind", TypedDeltaValue::Json(serde_json::json!([25.0, 0.0, 0.0]))));
			}
			// (a recording whose clouds are set is given a Workspace.Terrain to hold them: its own Terrain stays the one drawn)
			7 => next.actions.push(set(frame, TypedDeltaTarget::Clouds, "Cover", TypedDeltaValue::Float(0.4))),
			8 => fill(&mut voxels, IVec3::new(-20, -3, -20), IVec3::new(-10, 0, 20), Cell::default()),
			// Terrain:Clear
			9 => voxels.chunks.clear(),
			10 => fill(&mut voxels, IVec3::new(100, 0, 100), IVec3::new(103, 3, 103), full(ROCK)),
			_ => {}
		}
		if sent != voxels {
			next.terrain = Some(changed(&sent, &voxels));
			sent = voxels.clone();
		}
		live.push_typed(next).unwrap();
		let drawn = terrain_parts(&live.frame().unwrap().parts);
		let file = of_a_file(&voxels, wind, live.time());
		assert_eq!(drawn.len(), file.len(), "frame {frame}");
		assert_eq!(drawn.is_empty(), matches!(frame, 0 | 9), "frame {frame}");
		for (index, (drawn, file)) in drawn.iter().zip(&file).enumerate() {
			assert!(drawn == file, "frame {frame}: part {index} ({}) differs", file.path);
		}
	}
	assert_eq!((live.differed(), live.documents_differed()), (0, 0));
}

/// Serialized takes carry the whole Terrain. A paste adds a distant region, replacing its material leaves
/// the first region alone, and pasting empty cells or clearing removes geometry even without an Air chunk.
#[test]
fn serialized_terrain_edits_replace_the_previous_snapshot() {
	use super::LiveFrame;
	use crate::studio::mcp::base64_encode;

	let mut source = Voxels::default();
	fill(&mut source, IVec3::splat(2), IVec3::splat(4), full(ROCK));
	let mut pasted = source.clone();
	fill(&mut pasted, IVec3::new(34, 2, 2), IVec3::new(36, 4, 4), full(ROCK));
	let mut replaced = pasted.clone();
	fill(&mut replaced, IVec3::new(34, 2, 2), IVec3::new(36, 4, 4), full(GRASS));
	let empty = Voxels::default();
	let file = super::tests::model(vec![root_terrain(0.0).with_property(VOXELS, Variant::BinaryString(source.encode().into()))]);
	for single in [true, false] {
		let mut typed = live(Mode::Kept).with_single_doc(single);
		let mut sent = &empty;
		let mut live = live(Mode::Check).with_single_doc(single);
		let mut original = None;
		for (frame, cells) in [&source, &pasted, &replaced, &source, &empty, &pasted].into_iter().enumerate() {
			let mut delta = take(frame as u32);
			let time = delta.time as f32;
			if frame == 0 {
				delta.file_roots.push(root_terrain(0.0));
			}
			delta.terrain = Some(changed(sent, cells));
			typed.push_typed(delta).unwrap();
			sent = cells;

			let mut entries = serde_json::json!({"frames": [time]});
			if frame != 0 {
				entries["actions"] = serde_json::json!([{"at": time, "target": "Terrain", "set": {"RVoxels": base64_encode(&cells.encode())}}]);
			}
			let playback = serde_json::to_vec(&entries).unwrap();
			let mut next = LiveFrame { playback: &playback, ..Default::default() };
			let parents = [String::new()];
			if frame == 0 {
				next.scene = Some(&file);
				next.parents = &parents;
			}
			live.push(next).unwrap();
			let drawn = live.frame().unwrap();
			let parts = terrain_parts(&drawn.parts);
			assert_eq!(parts, of_a_file(cells, 0.0, time), "frame {frame}, single {single}");
			assert_eq!(parts, terrain_parts(&typed.frame().unwrap().parts), "typed frame {frame}, single {single}");
			assert_eq!(parts.len(), [1, 2, 3, 1, 0, 2][frame]);
			assert_eq!(parts.iter().any(|part| part.path.ends_with("#grass")), frame == 2);
			if frame == 0 {
				original = Some(drawn.parts[0].clone());
			} else if frame < 4 {
				assert!(Arc::ptr_eq(&drawn.parts[0], original.as_ref().unwrap()), "unchanged source on frame {frame}");
			}
		}
		assert_eq!((live.differed(), live.documents_differed()), (0, 0));
	}
}

/// A damaged recording leaves its other parts visible. No older surface survives a failed read,
/// including a repeated draw and a later frame that changes only the other part.
#[test]
fn broken_snapshot_clears_the_surface_until_a_valid_update() {
	use super::LiveFrame;
	use crate::studio::mcp::base64_encode;

	let mut cells = Voxels::default();
	fill(&mut cells, IVec3::new(-2, 1, 1), IVec3::new(1, 3, 3), full(ROCK));
	fill(&mut cells, IVec3::new(2, 1, 1), IVec3::new(4, 3, 3), full(terrain::WATER_SLOT));
	let valid = cells.encode();
	let file = super::tests::model(vec![
		root_terrain(0.0).with_property(VOXELS, Variant::BinaryString(valid.clone().into())),
		InstanceBuilder::new("Part").with_name("Marker").with_property("Anchored", true),
	]);
	for single in [true, false] {
		let mut live = live(Mode::Check).with_single_doc(single);
		let parents = [String::new(), String::new()];
		live.push(LiveFrame { scene: Some(&file), parents: &parents, playback: br#"{"frames":[0]}"#, ..Default::default() }).unwrap();
		assert_eq!(terrain_parts(&live.frame().unwrap().parts), of_a_file(&cells, 0.0, 0.0));
		for time in 1..=4 {
			let mut action = match time {
				1 => serde_json::json!({"target": "Terrain", "set": {"RVoxels": base64_encode(&valid[..8])}}),
				2 => serde_json::json!({"target": "Marker", "set": {"Transparency": 0.5}}),
				3 => serde_json::json!({"target": "Terrain", "set": {"RVoxels": base64_encode(&Voxels::default().encode())}}),
				_ => serde_json::json!({"target": "Terrain", "set": {"RVoxels": base64_encode(&valid)}}),
			};
			action["at"] = time.into();
			let playback = serde_json::to_vec(&serde_json::json!({"frames": [time], "actions": [action]})).unwrap();
			live.push(LiveFrame { playback: &playback, ..Default::default() }).unwrap();
			for _ in 0..2 {
				let scene = live.frame().unwrap();
				assert_eq!(scene.parts.iter().filter(|p| p.class == "Part").count(), 1);
				assert_eq!(scene.warnings.iter().filter(|w| w.contains("terrain voxels end early")).count(), usize::from(time < 3));
				if time == 4 {
					assert_eq!(terrain_parts(&scene.parts), of_a_file(&cells, 0.0, 4.0));
				} else {
					assert!(terrain_parts(&scene.parts).is_empty());
				}
			}
		}
		assert_eq!((live.differed(), live.documents_differed()), (0, 0));
	}
}

/// Changing only a slot's base changes the material even when the cells and tint stay the same. Clearing it and
/// bringing it back as Grass must also remove and restore the decoration.
#[test]
fn live_slot_edits_change_the_material_without_repainting_cells() {
	let mut live = live(Mode::Kept);
	let mut voxels = Voxels::default();
	fill(&mut voxels, IVec3::splat(1), IVec3::splat(3), full(40));
	let mut sent = Voxels::default();
	for (frame, (base, cleared)) in [(896, false), (1296, false), (1280, false), (1280, true), (1280, false)].into_iter().enumerate() {
		voxels.slots = vec![SlotEntry { slot: 40, base, color: [20, 200, 30], cleared, variant: String::new() }];
		let mut next = take(frame as u32);
		if frame == 0 {
			next.file_roots.push(root_terrain(0.0));
		}
		next.terrain = Some(changed(&sent, &voxels));
		sent = voxels.clone();
		let before = live.terrain.meshed;
		live.push_typed(next).unwrap();
		assert!(!live.is_still_since_draw());
		let scene = live.frame().unwrap();
		let parts = terrain_parts(&scene.parts);
		let ground = parts.iter().find(|part| !part.path.ends_with("#grass")).unwrap();
		assert_eq!(ground.material, if cleared { 272 } else { base });
		assert_eq!(parts.iter().any(|part| part.path.ends_with("#grass")), !cleared && base == 1280);
		if frame == 1 {
			assert!(scene.live_edits.0.as_ref().unwrap().parts.iter().any(|(_, edit)| edit.full));
			assert_eq!(live.terrain.meshed, before, "the base alone needs no new surface");
		}
		assert_eq!(parts, of_a_file(&voxels, 0.0, live.time()), "frame {frame}");
	}
}

/// An edit meshes the chunks its cells are drawn in and no others, and the GPU is told of those parts alone.
#[test]
fn an_edit_changes_only_the_chunks_around_it() {
	let mut live = live(Mode::Kept);
	let mut voxels = Voxels::default();
	fill(&mut voxels, IVec3::new(0, 0, 0), IVec3::new(16 * 12 - 1, 3, 16 * 12 - 1), full(ROCK));
	let mut first = take(0);
	first.file_roots.push(root_terrain(0.0));
	first.terrain = Some(voxels.encode());
	live.push_typed(first).unwrap();
	let parts = live.frame().unwrap().parts.len();
	let uids = live.frame().unwrap().live_edits.0.as_ref().map(|edits| edits.part_uids.len());
	assert!(parts > 100 && uids == Some(0), "{parts} parts, {uids:?} uids on a still frame");
	let edit = |live: &mut Live, frame: u32, cell: IVec3, value: Cell, voxels: &mut Voxels| {
		let before = voxels.clone();
		voxels.set(cell, value);
		let meshed = live.terrain.meshed;
		let mut next = take(frame);
		next.terrain = Some(changed(&before, voxels));
		live.push_typed(next).unwrap();
		assert!(!live.is_still_since_draw());
		let edits = live.frame().unwrap().live_edits.0.clone().unwrap();
		(live.terrain.meshed - meshed, edits)
	};
	// in a chunk's middle
	let (meshed, edits) = edit(&mut live, 1, IVec3::new(24, 4, 24), full(ROCK), &mut voxels);
	assert_eq!((meshed, edits.resized, edits.parts.len()), (1, false, 1));
	assert!(edits.parts[0].1.full);
	// on an edge between two
	let (meshed, edits) = edit(&mut live, 2, IVec3::new(32, 4, 24), full(ROCK), &mut voxels);
	assert_eq!((meshed, edits.resized, edits.parts.len()), (2, false, 2));
	// where there was nothing: the parts there were keep their uids
	let (_, edits) = edit(&mut live, 3, IVec3::new(400, 8, 400), full(ROCK), &mut voxels);
	assert!(edits.resized);
	let old = edits.part_uids;
	let (_, edits) = edit(&mut live, 4, IVec3::new(440, 8, 440), full(ROCK), &mut voxels);
	assert!(edits.resized && old.iter().all(|uid| edits.part_uids.contains(uid)));
	// a take without terrain
	let meshed = live.terrain.meshed;
	live.push_typed(take(5)).unwrap();
	assert!(live.is_still_since_draw(), "bare rock is still");
	live.frame().unwrap();
	assert_eq!(live.terrain.meshed, meshed);
}

/// Water's waves and ripples move on their own: a frame that changes nothing is drawn again when they have, and not where
/// WaterWaveSpeed is 0.
#[test]
fn water_is_not_still() {
	let mut live = live(Mode::Kept);
	let mut voxels = Voxels::default();
	fill(&mut voxels, IVec3::ZERO, IVec3::new(8, 2, 8), Cell { slot: terrain::WATER_SLOT, solid: 255, liquid: 0 });
	let mut first = take(0);
	first.file_roots.push(root_terrain(0.0));
	first.terrain = Some(voxels.encode());
	first.actions.push(set(0, TypedDeltaTarget::Terrain, "WaterWaveSpeed", TypedDeltaValue::Json(serde_json::json!(0.0))));
	live.push_typed(first).unwrap();
	live.frame().unwrap();
	live.push_typed(take(30)).unwrap();
	assert!(live.is_still_since_draw(), "a WaterWaveSpeed of 0");
	let mut moving = take(31);
	moving.actions.push(set(31, TypedDeltaTarget::Terrain, "WaterWaveSpeed", TypedDeltaValue::Json(serde_json::json!(10.0))));
	live.push_typed(moving).unwrap();
	live.frame().unwrap();
	live.push_typed(take(60)).unwrap();
	assert!(!live.is_still_since_draw(), "half a second on");
	// (a script that fades its colour meshes nothing again)
	live.frame().unwrap();
	let meshed = live.terrain.meshed;
	let mut next = take(61);
	next.actions.push(set(61, TypedDeltaTarget::Terrain, "WaterColor", TypedDeltaValue::Json(serde_json::json!([1.0, 0.0, 0.0]))));
	live.push_typed(next).unwrap();
	let parts = terrain_parts(&live.frame().unwrap().parts);
	let crate::scene::Geometry::Collision { mesh, .. } = &parts[0].geometry else { panic!("{:?}", parts[0].geometry) };
	assert!(mesh.colors.iter().all(|color| *color == [255, 0, 0, 255]));
	assert_eq!(live.terrain.meshed, meshed);
}

/// Workspace.GlobalWind reaches the particles it drives while the place plays: "If true, emitted particles follow the
/// Workspace.GlobalWind vector" (ParticleEmitter.WindAffectsDrag).
#[test]
fn a_winds_change_reaches_the_particles() {
	let mut live = live(Mode::Check);
	let mut first = take(0);
	let instance = |record_id, parent_record, class: &str, path: &str, properties: Vec<(&str, Variant)>| TypedDeltaInstance {
		record_id,
		parent_record,
		parent_folder: None,
		create_folder: None,
		class_name: class.into(),
		name: class.into(),
		path: path.into(),
		properties: properties.into_iter().map(|(name, value)| (ustr(name), value)).collect(),
		inline_refs: Vec::new(),
	};
	let frame = CFrame::new(Vector3::new(0.0, 3.0, 0.0), Matrix3::identity());
	first.instances.push(instance(0, None, "Part", "Part", vec![("Size", Vector3::new(2.0, 2.0, 2.0).into()), ("CFrame", frame.into())]));
	first.instances.push(instance(1, Some(0), "ParticleEmitter", "Part.ParticleEmitter", vec![("Rate", 20.0f32.into()), ("Drag", 2.0f32.into()), ("WindAffectsDrag", true.into())]));
	live.push_typed(first).unwrap();
	let wind = |live: &mut Live| live.frame().unwrap().particles.iter().map(|emitter| emitter.wind).collect::<Vec<_>>();
	assert_eq!(wind(&mut live), [Vec3::ZERO]);
	// the first wind brings the Terrain it is recorded on
	let mut next = take(1);
	next.file_roots.push(root_terrain(12.0));
	live.push_typed(next).unwrap();
	assert_eq!(wind(&mut live), [Vec3::new(12.0, 0.0, 0.0)]);
	let mut next = take(2);
	next.actions.push(set(2, TypedDeltaTarget::Terrain, "GlobalWind", TypedDeltaValue::Json(serde_json::json!([0.0, 0.0, -7.0]))));
	live.push_typed(next).unwrap();
	assert!(!live.is_still_since_draw());
	assert_eq!(wind(&mut live), [Vec3::new(0.0, 0.0, -7.0)]);
	assert_eq!((live.differed(), live.documents_differed()), (0, 0));
}

/// A later MaterialService changes the custom slot without a voxel edit. A duplicate snapshot and
/// a rebuild for Clouds must each leave exactly one copy of the ground, grass and water.
#[test]
fn recorded_mixture_follows_the_material_service() {
	use super::LiveFrame;
	use crate::studio::mcp::base64_encode;
	use rbx_dom_weak::types::Enum;

	let mut cells = Voxels::default();
	cells.slots.push(SlotEntry { slot: 40, base: 896, color: [90, 110, 150], cleared: false, variant: "Stone".into() });
	for (x, slot) in [(1, 40), (6, GRASS), (11, terrain::WATER_SLOT)] {
		fill(&mut cells, IVec3::new(x, 2, 2), IVec3::new(x + 2, 4, 4), full(slot));
	}
	let bytes = cells.encode();
	let model = super::tests::model(vec![root_terrain(0.0).with_property(VOXELS, Variant::BinaryString(bytes.clone().into()))]);
	let archive = r_object_archive::Builder::model(model.clone()).build().unwrap();
	let variant = InstanceBuilder::new("MaterialVariant").with_name("Stone").with_property("BaseMaterial", Enum::from_u32(896));
	let service = super::tests::model(vec![InstanceBuilder::new("MaterialService").with_name("MaterialService").with_child(variant)]);
	let parents = [String::new()];
	for file in [&model, &archive] {
		for mode in [Mode::Check, Mode::Anew] {
			let mut live = live(mode);
			for time in 0..=4 {
				let scene = match time {
					0 => Some(file.as_slice()),
					1 => Some(service.as_slice()),
					_ => None,
				};
				let actions = match time {
					2 => serde_json::json!([{"at": time, "target": "Terrain", "set": {"RVoxels": base64_encode(&bytes)}}]),
					3 => serde_json::json!([{"at": time, "target": "Workspace.Terrain.Clouds", "set": {"Cover": 0.4}}]),
					4 => serde_json::json!([{"at": time, "target": "Terrain", "set": {"RVoxels": base64_encode(&Voxels::default().encode())}}]),
					_ => serde_json::json!([]),
				};
				let playback = serde_json::to_vec(&serde_json::json!({"frames": [time], "actions": actions})).unwrap();
				live.push(LiveFrame { scene, parents: &parents, playback: &playback, ..Default::default() }).unwrap();
				let drawn = live.frame().unwrap();
				let parts = terrain_parts(&drawn.parts);
				if time == 4 {
					assert!(parts.is_empty());
					assert!(drawn.materials.variant(896, "Stone").is_some());
					continue;
				}
				assert_eq!(parts.len(), 4);
				assert_eq!(parts.iter().filter(|p| p.path.ends_with("#grass")).count(), 1);
				assert_eq!(parts.iter().filter(|p| p.path.ends_with("#water")).count(), 1);
				let ground = parts.iter().find(|p| p.material == 896).unwrap();
				assert_eq!(ground.material_variant, if time == 0 { "" } else { "Stone" });
			}
			assert_eq!((live.differed(), live.documents_differed()), (0, 0));
		}
	}
}
