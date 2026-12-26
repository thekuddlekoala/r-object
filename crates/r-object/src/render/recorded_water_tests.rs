// parity-page: doc-tests area=terrain
//! Terrain's water against Studio 0.751.0.7511593 at quality 21 (studio-public-api, water-look: macOS, Apple M4 Pro). A flat pool
//! without waves under a black sky, lit by the ambient light or the sun alone, seen from above. Each value is the median of a patch,
//! which leaves out the glints of the ripples. Without an install the water is smooth and has none.

use glam::{IVec3, Vec3};
use rbx_dom_weak::types::{CFrame, Color3, ContentId, Enum, Matrix3, Variant, Vector3};
use rbx_dom_weak::{InstanceBuilder, WeakDom};

use super::camera::CameraSpec;
use super::documented_tests::Studio;
use super::recorded_scenes::{Shot, Verdict};
use super::live_gpu::{PartDiff, classify_part_diff};
use super::{Background, ClipKept, ViewRequest};
use crate::scene::{Environment, Scene};
use crate::scene::extract::extract;
use crate::scene::load::Document;
use crate::scene::terrain::{Cell, VOXELS, Voxels};

static POOL: Shot = Shot::installed_at("board/terrain-water.rbxl", [0.0, 110.0, -0.001], [0.0, 0.0, 0.0], 40.0, (2234, 1238), 21);

/// Water of WaterTransparency 0.3 without reflections in the ambient light, over plates and over the open sky.
/// tools/board/places/terrain-water.rbxl holds r-object's voxels; in Studio (Edit mode, an unpublished place) a script filled the same
/// block and made the same plates. Two takes, the scene built anew for each, are alike at every point (studio-public-api water-look,
/// recorded). Needs Roblox's default sky from an install.
#[test]
fn a_pool_over_plates_and_over_the_sky_shows_studios_colours() {
	POOL.shows(&[
		// under 6 studs of water: a white plate, a black one, a red one and a grey one
		([1557, 824], [108.0, 125.0, 128.0]),
		([1264, 824], [2.0, 36.0, 42.375]),
		([970, 824], [108.0, 36.0, 42.0625]),
		([677, 824], [37.125, 66.0, 70.0]),
		// a white one under 18 studs
		([718, 433], [107.0, 124.0, 127.0]),
		// a half-clear one under the water, which doesn't show: the sky under the water does
		([1557, 414], [14.0, 71.0, 92.0]),
		([1117, 186], [13.1875, 67.25, 89.0]),
		// a half-clear one over the water
		([1282, 388], [117.0, 145.0625, 154.0]),
	]);
}

/// The ripples fray the red plate's sides as far as in Studio. Without them it is a rectangle from 856 to 1084 across and from 708 to
/// 940 down. The two takes are alike to the pixel, as the pool's WaterWaveSpeed is 0. Which way a side goes at a spot is Studio's own
/// draw, so its picture is not matched pixel by pixel. Needs Roblox's default sky from an install.
#[test]
fn ripples_fray_a_plates_sides_as_studios() {
	POOL.judged(|picture| {
		let (mut outside, mut gaps, mut left, mut right) = (0, 0, usize::MAX, 0);
		for y in (600..1100).step_by(4) {
			for x in (700..1300).step_by(4) {
				let [red, green, _] = picture.level([x, y]);
				if red - green > 36.0 {
					(left, right) = (left.min(x), right.max(x));
					outside += i32::from(!(852..=1088).contains(&x) || !(704..=944).contains(&y));
				} else {
					gaps += i32::from((864..=1076).contains(&x) && (716..=932).contains(&y));
				}
			}
		}
		let (mut worst, mut misses) = (0.0f32, Vec::new());
		let compared = [("points of red outside the rectangle", outside, 201, 40), ("points without red in it", gaps, 231, 40), ("farthest left", left as i32, 804, 12), ("farthest right", right as i32, 1136, 12)];
		for (name, shown, studio, within) in compared {
			let off = (shown - studio).abs();
			worst = worst.max(off as f32);
			if off > within {
				misses.push(format!("{name}: {shown}, Studio {studio}"));
			}
		}
		Verdict { worst, misses, of: compared.len() }
	});
}

const TEAL: [f32; 3] = [0.05, 0.33, 0.36];
/// Color3.fromRGB(128, 128, 128)
const GREY: [f32; 3] = [128.0 / 255.0; 3];

/// What shows over a white and over a black plate 7 studs under the water, with `extra` over them.
fn seen(studio: &Studio, color: [f32; 3], transparency: f32, reflectance: f32, extra: Option<InstanceBuilder>, light: impl FnOnce(&mut Environment)) -> [[i32; 3]; 2] {
	seen_from(70.0, studio, color, transparency, reflectance, extra, light)
}

/// [`seen`] from `height` studs over the water, the plates about as large in the picture as from 70.
fn seen_from(height: f32, studio: &Studio, color: [f32; 3], transparency: f32, reflectance: f32, extra: Option<InstanceBuilder>, light: impl FnOnce(&mut Environment)) -> [[i32; 3]; 2] {
	let scene = pool(studio, color, transparency, reflectance, extra, light, 0.0);
	let pixels = from_above(studio, &scene, height, None);
	[60, 140].map(|x| {
		let patch: Vec<_> = (90..110).flat_map(|y| (x - 10..x + 10).map(move |x| (x, y))).map(|(x, y)| pixels[y * 200 + x]).collect();
		[0, 1, 2].map(|channel| patch.iter().map(|pixel| i32::from(pixel[channel])).sum::<i32>() / patch.len() as i32)
	})
}

/// A pool over a white and a black plate under a black sky.
fn pool(studio: &Studio, color: [f32; 3], transparency: f32, reflectance: f32, extra: Option<InstanceBuilder>, light: impl FnOnce(&mut Environment), wave_speed: f32) -> Scene {
	let mut voxels = Voxels::default();
	for x in -10..10 {
		for y in -6..0 {
			for z in -6..6 {
				voxels.set(IVec3::new(x, y, z), Cell { slot: 0, solid: 0, liquid: 255 });
			}
		}
	}
	let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
	let root = dom.root_ref();
	let workspace = dom.insert(root, InstanceBuilder::new("Workspace"));
	let water: [(&str, Variant); 6] = [
		(VOXELS, Variant::BinaryString(voxels.encode().into())),
		("WaterColor", Color3::new(color[0], color[1], color[2]).into()),
		("WaterTransparency", transparency.into()),
		("WaterReflectance", reflectance.into()),
		("WaterWaveSize", 0.0f32.into()),
		("WaterWaveSpeed", wave_speed.into()),
	];
	dom.insert(workspace, water.into_iter().fold(InstanceBuilder::new("Terrain"), |terrain, (name, value)| terrain.with_property(name, value)));
	for (x, shade) in [(-10.0, 1.0), (10.0, 0.0)] {
		dom.insert(workspace, plate(Vec3::new(x, -7.5, 0.0), Color3::new(shade, shade, shade)));
	}
	if let Some(extra) = extra {
		dom.insert(workspace, extra);
	}
	let black = studio.flat("black.png", [0, 0, 0, 255]);
	let sky = ["SkyboxBk", "SkyboxDn", "SkyboxFt", "SkyboxLf", "SkyboxRt", "SkyboxUp"].into_iter().fold(InstanceBuilder::new("Sky").with_property("CelestialBodiesShown", false), |sky, face| {
		sky.with_property(face, ContentId::from(black.as_str()))
	});
	let lighting = dom.insert(root, InstanceBuilder::new("Lighting"));
	dom.insert(lighting, sky);
	let mut scene = extract(&Document::new(dom));
	let environment = &mut scene.environment;
	(environment.ambient, environment.outdoor_ambient, environment.brightness) = (Vec3::ZERO, Vec3::ZERO, 0.0);
	(environment.environment_diffuse_scale, environment.environment_specular_scale) = (0.0, 0.0);
	light(environment);
	scene
}

/// The scene's 200 x 200 pixels from `height` studs over the water, at a graphics quality level
fn from_above(studio: &Studio, scene: &Scene, height: f32, quality: Option<u32>) -> Vec<[u8; 4]> {
	let (images, _) = studio.renderer.render(scene, &[above(height, quality)]).unwrap();
	images[0].rgba.as_chunks::<4>().0.to_vec()
}

fn above(height: f32, quality: Option<u32>) -> ViewRequest {
	ViewRequest { width: 200, height: 200, camera: CameraSpec::LookAt { eye: [0.0, height, 0.02], target: [0.0; 3], fov: 2.0 * (70.0 * 10f32.to_radians().tan() / height).atan().to_degrees() }, background: Background::Color([0.0; 3]), bloom: false, quality, ..Default::default() }
}

fn plate(position: Vec3, color: Color3) -> InstanceBuilder {
	InstanceBuilder::new("Part")
		.with_property("Anchored", true)
		.with_property("Size", Vector3::new(20.0, 1.0, 20.0))
		.with_property("CFrame", CFrame::new(Vector3::new(position.x, position.y, position.z), Matrix3::identity()))
		.with_property("Color", color)
		.with_property("Material", Enum::from_u32(272))
}

fn ambient(environment: &mut Environment) {
	(environment.ambient, environment.outdoor_ambient) = (Vec3::ONE, Vec3::ONE);
}

fn near(name: &str, shown: [i32; 3], studio: [i32; 3], within: i32) {
	assert!((0..3).all(|channel| (shown[channel] - studio[channel]).abs() <= within), "{name}: {shown:?}, Studio {studio:?}");
}

/// Terrain.WaterTransparency and Terrain.WaterColor: the water and what is behind it mix in linear light.
#[test]
fn water_mixes_with_what_is_behind_it_in_linear_light() {
	let studio = Studio::without_an_install("water-mix");
	for (name, color, transparency, white, black) in [
		("opaque", TEAL, 0.0, [3, 73, 83], [3, 73, 83]),
		("0.1", TEAL, 0.1, [69, 112, 119], [2, 68, 77]),
		("0.3", TEAL, 0.3, [145, 162, 165], [2, 55, 64]),
		("0.5", TEAL, 0.5, [183, 190, 191], [2, 42, 48]),
		("0.8", TEAL, 0.8, [213, 214, 215], [1, 19, 22]),
		("black water", [0.0; 3], 0.3, [145; 3], [1; 3]),
		("grey water", [0.5; 3], 0.3, [179; 3], [104; 3]),
	] {
		let shown = seen(&studio, color, transparency, 0.0, None, ambient);
		near(&format!("{name} over white"), shown[0], white, 4);
		near(&format!("{name} over black"), shown[1], black, 4);
	}
}

/// Terrain.WaterReflectance: from above it takes 0.31 of the water away for the sky, here a black one.
#[test]
fn water_from_above_reflects_a_third_of_its_reflectance() {
	let studio = Studio::without_an_install("water-reflectance");
	for (reflectance, white, black) in [(0.0, [145, 162, 165], [2, 55, 64]), (0.5, [133, 150, 152], [2, 48, 56]), (1.0, [118, 134, 137], [2, 41, 47])] {
		let shown = seen(&studio, TEAL, 0.3, reflectance, None, ambient);
		near(&format!("{reflectance} over white"), shown[0], white, 4);
		near(&format!("{reflectance} over black"), shown[1], black, 4);
	}
}

/// The sun lights water the same from any height in the sky, where a plate's light falls with it.
#[test]
fn the_suns_height_does_not_change_the_waters_light() {
	let studio = Studio::without_an_install("water-sun");
	for clock_time in [12.0, 15.0, 16.5] {
		let shown = seen(&studio, GREY, 0.0, 0.0, None, |environment| (environment.brightness, environment.clock_time) = (2.0, clock_time));
		near(&format!("at {clock_time}"), shown[1], [131; 3], 3);
	}
}

/// A part with Transparency under the water does not show through it, one above the water does.
#[test]
fn a_transparent_part_under_the_water_is_not_seen() {
	let studio = Studio::without_an_install("water-transparent-part");
	let red = |y: f32| plate(Vec3::new(10.0, y, 0.0), Color3::new(1.0, 0.0, 0.0)).with_property("Transparency", 0.5f32);
	let shown = |extra: Option<InstanceBuilder>| seen(&studio, TEAL, 0.6, 0.0, extra, ambient)[1];
	let (none, under, above) = (shown(None), shown(Some(red(-3.0))), shown(Some(red(3.0))));
	near("under the water", under, none, 1);
	assert!(above[0] > none[0] + 40, "above the water: {above:?}, without it {none:?}");
}

/// Water closes from 250 studs away to 500: clear black water over a white plate.
#[test]
fn far_water_hides_what_is_under_it() {
	let studio = Studio::without_an_install("water-far");
	for (height, white) in [(110.0, 197), (200.0, 197), (300.0, 182), (400.0, 130), (500.0, 3)] {
		let shown = seen_from(height, &studio, [0.0; 3], 1.0, 0.0, None, |environment| (environment.ambient, environment.outdoor_ambient) = (Vec3::splat(200.0 / 255.0), Vec3::splat(200.0 / 255.0)));
		near(&format!("{height} studs away"), shown[0], [white; 3], 3);
	}
}

/// The first map of the ripples' loop level and the thirteenth leaning along X all over, half the loop on: what is behind the water
/// moves by 0.05 of the picture's width then, and by half of it half way between two maps. The same scene at the same time is the same
/// picture, and a WaterWaveSpeed of 0 holds it still. Below graphics quality level 16 nothing moves, as with Glass: Studio's ripples
/// bend from 16 and not at 1 to 15 (studio-public-api water-ripples, levels). The maps are the test's own.
#[test]
fn ripples_shift_what_is_behind_the_water_with_time() {
	let studio = Studio::without_an_install("water-ripples");
	for map in 1..=24 {
		studio.installed_flat(&format!("textures/water/normal_{map:02}.dds"), [128, 128, 128, if map == 13 { 255 } else { 128 }]);
	}
	let edge_at = |quality: Option<u32>, speed: f32, time: f32| {
		let mut scene = pool(&studio, [0.0; 3], 1.0, 0.0, None, ambient, speed);
		crate::scene::terrain::advance(&mut scene, time);
		let pixels = from_above(&studio, &scene, 70.0, quality);
		// where the white plate on the left ends on the middle row
		let end = (0..200).rfind(|x| pixels[100 * 200 + x][0] > 120).expect("the white plate") as i32;
		(end, pixels)
	};
	let edge = |speed: f32, time: f32| edge_at(None, speed, time);
	let (start, still) = edge(10.0, 0.0);
	assert!((start - 99).abs() <= 1, "{start}");
	assert_eq!(edge(0.0, 1.0).1, still, "a WaterWaveSpeed of 0");
	let (leaning, first) = edge(10.0, 1.0);
	assert!((leaning - start - 10).abs() <= 1, "{start}, then {leaning}");
	assert_eq!(edge(10.0, 1.0).1, first, "the same time again");
	assert_eq!(edge(10.0, 3.0).1, first, "a loop on");
	let (between, _) = edge(10.0, 1.0 + 0.5 / 12.0);
	assert!((between - start - 5).abs() <= 1, "{start}, then {between}");
	for (quality, moved) in [(1, 0), (10, 0), (15, 0), (16, 10), (18, 10)] {
		let (end, _) = edge_at(Some(quality), 10.0, 1.0);
		assert!((end - start - moved).abs() <= 1, "level {quality}: {start}, then {end}");
	}
}

/// The sun's glint on the ripples fades with the view depth, to none at the level's per-pixel radius: 73 studs at graphics quality
/// level 7, 257 at 10 and 1,200 from 19; under PrioritizeLightingQuality false 30 at 10 and 57 at 11. So water 40 studs away has none
/// through level 6, or 10. Studio's black sea under the sun alone, at every level (studio-public-api water-ripples, levels). The maps
/// are the test's own, and flat.
#[test]
fn glints_reach_as_far_as_the_quality_level_lights_per_pixel() {
	let studio = Studio::without_an_install("water-glints");
	for map in 1..=24 {
		studio.installed_flat(&format!("textures/water/normal_{map:02}.dds"), [128, 128, 128, 128]);
	}
	let glint = |quality: u32, prioritize: bool, brightness: f32| {
		let scene = pool(&studio, [0.0; 3], 0.0, 0.0, None, |environment| {
			(environment.brightness, environment.clock_time, environment.geographic_latitude) = (brightness, 12.0, 0.0);
			environment.prioritize_lighting_quality = prioritize;
		}, 0.0);
		i32::from(from_above(&studio, &scene, 40.0, Some(quality))[100 * 200 + 100][0])
	};
	// as bright as at level 21 under a sun dimmed as much as the glint fades
	for (quality, prioritize, radius) in [(1, true, 0.0), (6, true, 34.0), (7, true, 73.0), (10, true, 257.0), (16, true, 775.0), (10, false, 30.0), (11, false, 57.0), (14, false, 240.0), (18, false, 910.0)] {
		let left = if radius > 40.0 { 1.0 - 40.0 / radius } else { 0.0 };
		let (shown, faded) = (glint(quality, prioritize, 10.0), glint(21, true, 10.0 * left / (1.0 - 40.0 / 1200.0)));
		assert!((shown - faded).abs() <= 1, "level {quality}, PrioritizeLightingQuality {prioritize}: {shown}, not {faded}");
	}
	assert!(glint(21, true, 10.0) > 30, "too dark to tell");
}

/// The ripples move over a mesh that stays: a clip and a live view, which keep the scene from frame to frame, draw the picture of
/// the moment, and no two moments share one.
#[test]
fn a_kept_scene_draws_the_ripples_of_the_moment() {
	let studio = Studio::without_an_install("water-kept");
	for map in 1..=24 {
		studio.installed_flat(&format!("textures/water/normal_{map:02}.dds"), [128, 128, 128, 128 + 5 * map]);
	}
	let scene_at = |step: u32| {
		let mut scene = pool(&studio, [0.0; 3], 1.0, 0.0, None, ambient, 10.0);
		crate::scene::terrain::advance(&mut scene, step as f32 / 96.0);
		scene
	};
	let water = |scene: &Scene| scene.parts.iter().find(|part| part.ripples.is_some()).expect("water").clone();
	// (eight steps from a map to the next: 7 to 8 takes other maps, and so does 9 to 40)
	let steps = [4u32, 5, 7, 8, 9, 40, 4];
	let fresh = steps.map(|step| from_above(&studio, &scene_at(step), 70.0, None));
	assert_eq!(fresh[0], fresh[6]);
	assert!((0..5).all(|index| fresh[index] != fresh[index + 1]), "two moments share a picture");
	for (name, kept) in [("a clip", ClipKept::new()), ("a live view", ClipKept::live())] {
		for (step, fresh) in steps.iter().zip(&fresh) {
			let (images, _) = studio.renderer.render_kept(&scene_at(*step), &[above(70.0, None)], &kept).unwrap();
			assert!(images[0].rgba.as_chunks::<4>().0 == &fresh[..], "{name}, step {step}");
		}
	}
	let diff = |a: u32, b: u32| classify_part_diff(&water(&scene_at(a)), &water(&scene_at(b)));
	assert!(diff(4, 4) == PartDiff::Same);
	assert!(diff(4, 5) == PartDiff::Fast { cframe: false, tiling: true, transparency: false }, "between the same two maps only the instance changes");
	assert!(diff(7, 8) == PartDiff::Full, "other maps");
}
