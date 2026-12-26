//! What a Roblox client draws at each graphics quality level, 1 to 21 (notes/render.md "Graphics quality
//! levels"): measured in a rendered Roblox client (0.747, desktop 1600 x 900, one level pinned a
//! session) with `fixtures/quality-levels.luau`, under `LightingStyle` Realistic or Soft and
//! `PrioritizeLightingQuality` true or false.
//!
//! A view asks for a level with `ViewRequest::quality` (`--quality`); without one it draws level 21 under the scene's
//! Lighting, as a client at 21 draws it, with nothing culled. [`Quality`] holds every switch the level moves. The renderer
//! follows the sun's shadow maps' reach and the voxel sun past it, local lights' per-pixel reach, the shading's
//! tiers (per pixel round the focus, high quality round the camera), the built-in glow, BloomEffect, ambient
//! occlusion, anti-aliasing, SunRays and DepthOfField, Glass refraction, the view distance and size cull
//! (`crate::lod`) and the particles' Rate.
//!
//! Studio's edit quality is not the client's run-time level: `r-object cost` and `r-object cost --check` keep Studio's
//! edit table (`crate::lod::Lod::view_distance`, notes/cost.md "Quality").

use serde::Serialize;

/// The highest level, what every picture draws without a level.
pub const TOP: u32 = 21;

/// Where the sun's shadow maps reach from the camera: full to `full`, fading linearly to nothing at `gone`
/// (studs, by a point's distance from the camera, not its depth); past it the light grid's voxel sun (within the chunks a
/// client keeps round Camera.Focus: shaders/shadow.wgsl `light_grid_sun`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SunReach {
	pub full: f32,
	pub gone: f32,
}

/// What a graphics quality level draws.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Quality {
	pub level: u32,
	/// Whether any part is lit per pixel, with the direct specular: those within `lit_radius` of the focus (from
	/// level 5; 7 under PrioritizeLightingQuality false). Below, every part takes the lowest shading.
	pub specular: bool,
	/// The sun's shadow maps (from level 8; 14 under PrioritizeLightingQuality false; never under LightingStyle Soft with
	/// it false), `None` below: the voxel sun everywhere.
	pub sun_shadows: Option<SunReach>,
	/// Local lights per pixel, with their shadows, within this distance of the camera; through the light
	/// grid's voxels past it and everywhere at 0 (below 14, 17 under PrioritizeLightingQuality false, every
	/// level under Soft). Infinite: as level 21 (r-object's own handover at 580-600 studs).
	pub light_reach: f32,
	/// The high-quality shading's radius from the camera (metals' and Foil's reflections, the sky's specular
	/// on SmoothPlastic, textures' detail), halfway through its blend of a quarter of it each way: 0 none,
	/// infinite everywhere. Past it, within `lit_radius` of the focus, the low-quality shading: per pixel with the
	/// direct specular, without the sky's specular, normal maps or metalness.
	pub shading_radius: f32,
	/// How far a part's cluster (`back_light_radius`) may be from the view's focus (Camera.Focus) and still be lit per
	/// pixel, with the direct specular (the low-quality shading, and the high-quality one within `shading_radius`): none
	/// at levels 1-4, 9.85 studs at 5, 34 at 6, 73 at 7 ... 581 at 14, 935 at 17, 1,200 from 19; under
	/// PrioritizeLightingQuality false none through 6, 2.1 at 7 ... 98 at 12; past it the lowest shading (lit by vertex:
	/// no specular per pixel, the sky's light the same from every side).
	pub lit_radius: f32,
	/// How far a part's cluster may be from the view's focus and still take the sun as the parts round the focus do,
	/// faces turned away from it unlit. Past it a face turned away from the sun takes 0.41 · |n·l| of the sun's light
	/// (through the light grid's voxel sun). A cluster is the parts whose middles share a 128 x 64 x 128-stud cell of the
	/// world, by the box round them all, and a part's box distance is its cluster's: 0 (every part) at levels 1-5, 5
	/// studs at 6, 19.5 at 7, 39 at 8, 66.5 at 9 ... 525.5 at 18, 599.5 from 19 (the shadow maps' reach from 9 to 17);
	/// under PrioritizeLightingQuality false 0 through 9, 3 at 10 ... 51 at 13, then about the maps' reach under false;
	/// under LightingStyle Soft with it false 0 at every level, where no level draws the maps.
	pub back_light_radius: f32,
	/// The built-in glow round Neon: 0 at levels 1-5, 1 at 6-11, 2 from 12 (render/bloom.rs GLOW_TIERS).
	pub glow: u8,
	/// BloomEffect (from 12).
	pub bloom_effect: bool,
	/// Ambient occlusion (from 20).
	pub ambient_occlusion: bool,
	/// Anti-aliasing samples: 1 at levels 1-16, 2 at 17, 4 from 18.
	pub msaa: u32,
	/// Glass refracts what is behind it (from 16; plain blending below; mesh.wgsl `fs_glass`), and so do the water's ripples (`fs_water`).
	pub glass_refraction: bool,
	/// SunRaysEffect and DepthOfFieldEffect (from 16).
	pub sun_rays_depth_of_field: bool,
	/// A part farther from the camera (to its world box) is not drawn.
	pub view_distance: f32,
	/// A part whose box's diagonal · 3,780 is under its centre's distance · tan(fov / 2) times this is not
	/// drawn.
	pub size_cull: f32,
	/// The share of what an emitter's Rate emits that it makes (`Emit` bursts in full).
	pub particle_rate: f32,
}

/// The sun's shadow maps under PrioritizeLightingQuality true (the `coverage` station: rails 6 studs up
/// running away from the camera, three cameras looking 10, 45 and 0 degrees down putting each strip's end
/// at the same distance): full to, gone by (studs) at levels 8-18; 587.5 with no fade from 19, as 21
/// (render::SUN_SHADOWS). "Gone by" follows 2.5 L² - 15.5 L + 3 within 6 studs; level 8's is that formula
/// (no strip is that near: a column 10 studs off casts its shadow at 8 and none at 7), 18's full-to
/// unmeasured (its strip's last 15 studs taken as the fade, the levels below fading over 12-17; 9's over 7).
const SUN_REACH: [(f32, f32); 11] = [
	(26.0, 40.0),
	(59.0, 66.0),
	(86.0, 98.0),
	(122.0, 135.0),
	(163.0, 177.0),
	(208.0, 224.0),
	(260.0, 276.0),
	(316.0, 331.0),
	(376.0, 391.0),
	(439.0, 456.0),
	(520.0, 535.0),
];

/// Under PrioritizeLightingQuality false the maps start at 14: gone by 84, 136, 208, ~308 and ~440 studs at
/// 14-18 (the fade not measured: 14 studs taken, as true's), 587.5 from 19.
const SUN_REACH_UNPRIORITIZED: [f32; 5] = [84.0, 136.0, 208.0, 308.0, 440.0];

/// Level 21's reach (render::SUN_SHADOWS: the client's shadow stops 587.5 studs from the camera).
const SUN_REACH_TOP: f32 = crate::render::SUN_SHADOWS.reach;

/// The view distance by level, from the camera to a part's box: a client's round figures (E16: one isolated cube stepped
/// across each in 0.5 % steps: 499.6 drawn / 502.1 not at 1, 799.2 / 804.4 at 2, 1,195 / 1,202 at 3, 1,599.5 / 1,604.5 at 4, 8
/// and 12, 2,189 / 2,200 at 13, 2,999 / 3,011 at 14, 3,985 / 4,004 at 15, 5,968 / 6,006 at 16, 9,994 / 10,043 at 17, 99,725 /
/// 100,728 at 21 with the fog off; the P23 pillars, `far` and `farfine`, agree). Wherever Camera.Focus is: in the board's
/// view-distance scenes a client at level 1 with its Focus held 1,020 studs ahead draws the floor and the pillars near its
/// camera, and r-object's frame drawn by the camera alone is that client's to the level. Under PrioritizeLightingQuality false
/// the same.
fn view_distance(level: u32) -> f32 {
	match level {
		0 | 1 => 500.0,
		2 => 800.0,
		3 => 1200.0,
		4..=12 => 1600.0,
		13 => 2200.0,
		14 => 3000.0,
		15 => 4000.0,
		16 => 6000.0,
		17 => 10000.0,
		_ => 100_000.0,
	}
}

/// The size cull by level (the `tiny` station: cubes 0.05-0.6 studs 120 studs off at a field of view of 70),
/// halfway between the last cube drawn and the first culled in Size length · 3,780 / (distance · tan(fov / 2)):
/// none of the cubes at 1-3 (taken a step above 4-5's), the 0.6 at 4-5, 0.54 at 6-7, 0.48 at 8-9, 0.43 at
/// 10-11, 0.38, 0.34, 0.30, 0.27, 0.24, 0.21, 0.18, 0.15 and 0.13 at 12-20, 0.09 at 21 (above 13 the smallest
/// are under 2 pixels: the culled one may only miss every pixel, so those are at most these). About 1.75
/// times Studio's 28 - level through 13.
fn size_cull(level: u32) -> f32 {
	match level {
		0..=3 => 50.0,
		4 | 5 => 44.4,
		6 | 7 => 39.7,
		8 | 9 => 35.4,
		10 | 11 => 31.5,
		12 => 28.0,
		13 => 24.9,
		14 => 22.2,
		15 => 19.8,
		16 => 17.5,
		17 => 15.2,
		18 => 12.9,
		19 => 10.9,
		20 => 9.3,
		_ => 6.2,
	}
}

/// Per-pixel local lights' reach under PrioritizeLightingQuality true (`lightline`: 22 shadowed lights 20
/// studs apart along a rail, ±10 studs): ~55 at 14, 104, 175, 275, 410 at 15-18; r-object's 580-600 from 19
/// (render::local_light_far starts the handover to the voxels 5 studs short of it).
const LIGHT_REACH: [f32; 5] = [55.0, 104.0, 175.0, 275.0, 410.0];
/// Under false: ~93 at 17, ~170 at 18, ~284 from 19.
const LIGHT_REACH_UNPRIORITIZED: [f32; 3] = [93.0, 170.0, 284.0];

/// The high-quality shading's radius under PrioritizeLightingQuality true (`hqline`: Metal and Foil strips
/// 800 studs long): 55 studs at 7 to 756 at 17, past the strip from 18.
const SHADING_RADIUS: [f32; 11] = [55.0, 94.0, 142.0, 191.0, 246.0, 310.0, 382.0, 449.0, 547.0, 657.0, 756.0];
/// Under false, from 12: ~73, 126, 186 at 12-14, 15 not measured (between 14's and 16's), 367, 525, 755 at 16-18.
const SHADING_RADIUS_UNPRIORITIZED: [f32; 7] = [73.0, 126.0, 186.0, 276.0, 367.0, 525.0, 755.0];

/// The per-pixel lighting's radius around the focus by level, by the distance of a part's cluster's box (the box round
/// the parts whose middles share its 128 x 64 x 128-stud cell, as `back_light_radius`'s): halfway between the farthest
/// cluster lit per pixel and the nearest lit by vertex. P23c (the `kinds` station's plates, tops and the cylinder's
/// glare, Camera.Focus moved along the view and behind it; the clusters' boxes separate every case, the parts' own
/// misplace 2-34 of 75-340): 9.85 studs at 5 (9.7 / 10.0), 34 at 6 (32.6 / 35.2), 73 at 7 (71.9 / 73.9), 175 at 9
/// (173.6 / 176.6), 935 at 17 (933.3 / 936.4), 1,200 at 19, 20 and 21 (1,198.5 / 1,201.2); P23b's from the `shading`
/// station by the parts' boxes at the others (122 at 8, 257, 307, 382, 482, 581, 676 and 775 at 10-16, 1,075 at 18; 12
/// and 16 within P23c's 336 / 424 and 736 / 823). About 11.5 (level - 4)^1.7 through 18, levelling off by 19.
const LIT_RADIUS: [f32; 17] = [9.85, 34.0, 73.0, 122.0, 175.0, 257.0, 307.0, 382.0, 482.0, 581.0, 676.0, 775.0, 935.0, 1075.0, 1200.0, 1200.0, 1200.0];
/// Under PrioritizeLightingQuality false, from 7 (P23c, the same sweeps under false): 2.1 at 7 (2.0 / 2.2), 5.3 at 8
/// (4.6 / 6.1), 14.8 at 9 (14.4 / 15.1), 30 at 10 (28.9 / 31.4), 57 at 11 (56.5 / 57.1), 98 at 12 (96.8 / 100), 155 at
/// 13 (153.8 / 156.6), 240 at 14 (236.5 / 243.8), 350 at 15 (346.5 / 353), 490 at 16 (486.5 / 492.8), 680 at 17 (676.4 / 683.3), 910 at 18
/// (906.5 / 912.6), 1,200 at 19 and 21 (1,196.4 / 1,203.2; 20 taken as them); none below 7. Not two levels after true's,
/// as P23b took it from one floor 13 studs from the focus (by vertex at 6 and 7, per pixel at 12).
const LIT_RADIUS_UNPRIORITIZED: [f32; 15] = [2.1, 5.3, 14.8, 30.0, 57.0, 98.0, 155.0, 240.0, 350.0, 490.0, 680.0, 910.0, 1200.0, 1200.0, 1200.0];

/// The radius round the focus past which a part's cluster takes the sun on faces turned from it (the `chunk` station:
/// 4-stud white balls in 128 x 64 x 128-stud cells under the sun alone, Camera.Focus moved along a line out of a
/// cluster's box; between the last focus distance from the box with the balls' far sides black and the first with them
/// lit): none at 1-5 (lit with the focus in the box), 5 studs at 6 (4 / 6), 19.5 at 7 (19 / 20), 39 at 8 (38 / 40), 66.5
/// at 9 (66 / 67), 99 at 10 (98 / 100), 135 at 11 (134 / 136), 177 at 12 (176 / 178), 224 at 13 (223 / 225), 277 at 14
/// (276 / 278), 332 at 15 (331 / 333), 391.5 at 16 (390 / 393), 457 at 17 (456 / 458), 525.5 at 18 (524 / 527), 599.5 at
/// 19-21 (597 / 600 at 19 and 20, 599 / 602 at 21): from 9 to 17 the shadow maps' "gone by" ([`SUN_REACH`]) within 1.5
/// studs, though the maps reach from the camera by point and this from the focus by cluster. LightingStyle Soft the same
/// (38 / 40 at 8, 66 / 68 at 9, 276 / 278 at 14, 599 / 602 at 21).
const BACK_LIGHT_RADIUS: [f32; 16] = [5.0, 19.5, 39.0, 66.5, 99.0, 135.0, 177.0, 224.0, 277.0, 332.0, 391.5, 457.0, 525.5, 599.5, 599.5, 599.5];
/// Under PrioritizeLightingQuality false: none through 9 (7: lit with the focus in the box; 8 and 9 not measured), 3 at
/// 10 (0 / 6), 13 at 11 (12 / 14), 27 at 12 (26 / 28), 51 at 13 (48 / 54), 86 at 14 (84 / 88), 137 at 15 (136 / 138),
/// 207.5 at 16 (205 / 210), 308.5 at 17 (307 / 310), 437.5 at 18 (435 / 440), 599.5 at 21 (599 / 602; 19 and 20 taken
/// as 21): from 14 the maps' reach under false ([`SUN_REACH_UNPRIORITIZED`]) within 2 studs.
const BACK_LIGHT_RADIUS_UNPRIORITIZED: [f32; 12] = [3.0, 13.0, 27.0, 51.0, 86.0, 137.0, 207.5, 308.5, 437.5, 599.5, 599.5, 599.5];

fn back_light_radius(level: u32, prioritize: bool) -> f32 {
	match (prioritize, level) {
		(true, 0..=5) | (false, 0..=9) => 0.0,
		(true, _) => BACK_LIGHT_RADIUS[(level.min(TOP) - 6) as usize],
		(false, _) => BACK_LIGHT_RADIUS_UNPRIORITIZED[(level.min(TOP) - 10) as usize],
	}
}

fn lit_radius(level: u32, prioritize: bool) -> f32 {
	match (prioritize, level) {
		(true, 0..=4) | (false, 0..=6) => 0.0,
		(true, _) => LIT_RADIUS[(level.min(TOP) - 5) as usize],
		(false, _) => LIT_RADIUS_UNPRIORITIZED[(level.min(TOP) - 7) as usize],
	}
}

impl Quality {
	/// What `level` (1-21; 0 taken as 1, above 21 as 21) draws under a LightingStyle (`soft`) and
	/// PrioritizeLightingQuality (`prioritize`).
	pub fn new(level: u32, soft: bool, prioritize: bool) -> Self {
		let level = level.clamp(1, TOP);
		// LightingStyle Soft with PrioritizeLightingQuality false draws no sun shadow maps at any level (R30, the `coverage`
		// station in a client at 14, 17, 19, 20 and 21, two sessions at 14, 17 and 21: none of the rails' strips, the voxel
		// sun alone; Soft with it true draws them as Realistic, the same pictures to 0.01 of 255 at 14 and 17)
		let sun_shadows = if soft && !prioritize {
			None
		} else if prioritize {
			match level {
				0..=7 => None,
				8..=18 => {
					let (full, gone) = SUN_REACH[(level - 8) as usize];
					Some(SunReach { full, gone })
				}
				_ => Some(SunReach { full: SUN_REACH_TOP, gone: SUN_REACH_TOP }),
			}
		} else {
			match level {
				0..=13 => None,
				14..=18 => {
					let gone = SUN_REACH_UNPRIORITIZED[(level - 14) as usize];
					Some(SunReach { full: gone - 14.0, gone })
				}
				_ => Some(SunReach { full: SUN_REACH_TOP, gone: SUN_REACH_TOP }),
			}
		};
		let light_reach = match (soft, prioritize, level) {
			(true, ..) => 0.0,
			(false, true, 0..=13) | (false, false, 0..=16) => 0.0,
			(false, true, 14..=18) => LIGHT_REACH[(level - 14) as usize],
			(false, true, _) => f32::INFINITY,
			(false, false, 17 | 18) => LIGHT_REACH_UNPRIORITIZED[(level - 17) as usize],
			(false, false, _) => LIGHT_REACH_UNPRIORITIZED[2],
		};
		let shading_radius = match (prioritize, level) {
			(true, 0..=6) | (false, 0..=11) => 0.0,
			(true, 7..=17) => SHADING_RADIUS[(level - 7) as usize],
			(false, 12..=18) => SHADING_RADIUS_UNPRIORITIZED[(level - 12) as usize],
			_ => f32::INFINITY,
		};
		Self {
			level,
			specular: level >= if prioritize { 5 } else { 7 },
			sun_shadows,
			light_reach,
			shading_radius,
			lit_radius: lit_radius(level, prioritize),
			// under Soft with PrioritizeLightingQuality false every face turned from the sun takes its back light, round the focus
			// too (R-DEFAULT-LIGHTING, a client at 21 in three sessions: the `chunk` balls' far sides 128-130 of 255 where
			// Realistic with false and Soft with true leave them at 1; `kinds`' shapes alike)
			back_light_radius: if soft && !prioritize { 0.0 } else { back_light_radius(level, prioritize) },
			glow: match level {
				0..=5 => 0,
				6..=11 => 1,
				_ => 2,
			},
			bloom_effect: level >= 12,
			ambient_occlusion: level >= 20,
			msaa: match level {
				0..=16 => 1,
				17 => 2,
				_ => 4,
			},
			glass_refraction: level >= 16,
			sun_rays_depth_of_field: level >= 16,
			view_distance: view_distance(level),
			size_cull: size_cull(level),
			particle_rate: level.max(2) as f32 / TOP as f32,
		}
	}

	/// Level 21 under Realistic and PrioritizeLightingQuality true. A view without a level draws level 21 under its
	/// scene's Lighting ([`Quality::for_environment`]), which is this one under those.
	pub fn top() -> Self {
		Self::new(TOP, false, true)
	}

	/// What a scene's Lighting (its LightingStyle and PrioritizeLightingQuality) draws at `level`.
	pub fn for_environment(level: u32, environment: &crate::scene::Environment) -> Self {
		Self::new(level, environment.lighting_style == crate::scene::environment::LIGHTING_STYLE_SOFT, environment.prioritize_lighting_quality)
	}

	/// Whether a part that draws within this box, of this centre and diagonal, is drawn from `eye` under a
	/// vertical field of view of `fov` degrees (the view distance and the size cull).
	pub fn drawn(&self, eye: glam::Vec3, fov: f32, (min, max): (glam::Vec3, glam::Vec3), center: glam::Vec3, diameter: f32) -> bool {
		if crate::lod::box_distance(eye, min, max) > self.view_distance {
			return false;
		}
		let distance = center.distance(eye) * (fov.to_radians() * 0.5).tan();
		distance <= 0.0 || diameter * 3780.0 >= distance * self.size_cull
	}
}

#[cfg(test)]
mod tests {
	use glam::{Affine3A, Vec3};

	use super::*;

	/// The `tiny` station in the client: cubes 0.05-0.6 studs side by side 120 studs out (x -16 to 16), the
	/// camera at their height, fields of view 70 and 8. The smallest drawn per level, and the next one
	/// culled through 13 (above, the culled ones are under 2 pixels and may only have missed every pixel).
	#[test]
	fn the_size_cull_leaves_out_the_cubes_the_client_did() {
		let sizes = [0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.18, 0.21, 0.24, 0.27, 0.3, 0.34, 0.38, 0.43, 0.48, 0.54, 0.6];
		let eye = Vec3::new(0.0, 50.0, 0.0);
		let drawn = |quality: &Quality, index: usize, fov: f32| {
			let size = Vec3::splat(sizes[index]);
			let position = Vec3::new(-16.0 + 32.0 * index as f32 / (sizes.len() - 1) as f32, 50.0, -120.0);
			let bounds = crate::lod::world_box(&Affine3A::from_translation(position), size);
			quality.drawn(eye, fov, bounds, position, size.length())
		};
		let smallest = [(3, None), (4, Some(0.6)), (5, Some(0.6)), (6, Some(0.54)), (7, Some(0.54)), (8, Some(0.48)), (9, Some(0.48)), (10, Some(0.43)), (11, Some(0.43)), (12, Some(0.38)), (13, Some(0.34)), (14, Some(0.3)), (15, Some(0.27)), (16, Some(0.24)), (17, Some(0.21)), (18, Some(0.18)), (19, Some(0.15)), (20, Some(0.13)), (21, Some(0.09))];
		for level in 1..=21u32 {
			let quality = Quality::new(level, false, true);
			let expected = smallest.iter().find(|(at, _)| *at >= level).unwrap().1;
			let first = sizes.iter().position(|&size| Some(size) == expected);
			for index in 0..sizes.len() {
				let shown = drawn(&quality, index, 70.0);
				match first {
					None => assert!(!shown, "level {level}: the {} cube is culled", sizes[index]),
					Some(first) if index >= first => assert!(shown, "level {level}: the {} cube is drawn", sizes[index]),
					Some(first) if index + 1 == first && level <= 13 => assert!(!shown, "level {level}: the {} cube is culled", sizes[index]),
					_ => {}
				}
				// (at 8 the cubes at the row's ends, 0.05 and 0.6, are out of the client's view)
				if (1..sizes.len() - 1).contains(&index) {
					assert!(drawn(&quality, index, 8.0), "level {level}: every cube at a field of view of 8");
				}
			}
		}
	}

	/// The last cube drawn and the first not, by the distance from the eye to its box (E16's sweeps; the `far` and
	/// `farfine` pillars agree but at exactly the figure, where a pillar draws by a float's luck: 500, 800, 1,200,
	/// 4,000 and 6,000 left out there, 2,200, 3,000 and 10,000 drawn; and 19,000 drawn at 18-21).
	#[test]
	fn the_view_distance_ends_where_the_clients_did() {
		let cases: [(&[u32], f32, Option<f32>); 11] = [
			(&[1], 499.6, Some(502.1)),
			(&[2], 799.2, Some(804.4)),
			(&[3], 1195.2, Some(1201.5)),
			(&[4, 8, 12], 1599.5, Some(1604.5)),
			(&[13], 2189.0, Some(2205.0)),
			(&[14], 2998.8, Some(3011.1)),
			(&[15], 3984.8, Some(4003.8)),
			(&[16], 5967.8, Some(6005.9)),
			(&[17], 9994.2, Some(10043.3)),
			(&[18, 21], 19000.0, None),
			(&[18, 21], 99724.7, Some(100728.1)),
		];
		let eye = Vec3::new(0.0, 50.0, 0.0);
		let pillar = |distance: f32| {
			let width = 0.02 * distance;
			let center = Vec3::new(0.0, 50.0, -(distance + width * 0.5));
			(crate::lod::world_box(&Affine3A::from_translation(center), Vec3::new(width, 0.25 * distance, width)), center, Vec3::new(width, 0.25 * distance, width).length())
		};
		for (levels, shown, hidden) in cases {
			for &level in levels {
				for prioritize in [true, false] {
					let quality = Quality::new(level, false, prioritize);
					let (bounds, center, diameter) = pillar(shown);
					assert!(quality.drawn(eye, 70.0, bounds, center, diameter), "level {level}: {shown} drawn");
					if let Some(hidden) = hidden {
						let (bounds, center, diameter) = pillar(hidden);
						assert!(!quality.drawn(eye, 70.0, bounds, center, diameter), "level {level}: {hidden} not drawn");
					}
				}
			}
		}
	}

	#[test]
	fn each_level_holds_its_switches() {
		let top = Quality::top();
		assert_eq!(top.sun_shadows, Some(SunReach { full: 587.5, gone: 587.5 }));
		assert_eq!((top.light_reach, top.shading_radius), (f32::INFINITY, f32::INFINITY));
		assert!(top.specular && top.bloom_effect && top.ambient_occlusion && top.glass_refraction && top.sun_rays_depth_of_field);
		assert_eq!((top.glow, top.msaa, top.particle_rate), (2, 4, 1.0));
		// the shadow maps: none below 8, gone by 66 at 9 (full to 59), 587.5 from 19
		assert_eq!(Quality::new(7, false, true).sun_shadows, None);
		assert_eq!(Quality::new(9, false, true).sun_shadows, Some(SunReach { full: 59.0, gone: 66.0 }));
		for level in 9..=18 {
			let gone = Quality::new(level, false, true).sun_shadows.unwrap().gone;
			let fit = 2.5 * (level * level) as f32 - 15.5 * level as f32 + 3.0;
			assert!((gone - fit).abs() <= 6.0, "level {level}: {gone} against the fit's {fit}");
		}
		assert_eq!(Quality::new(19, false, true).sun_shadows.unwrap().gone, 587.5);
		assert_eq!(Quality::new(13, false, false).sun_shadows, None);
		assert_eq!(Quality::new(14, false, false).sun_shadows.unwrap().gone, 84.0);
		// none at any level under Soft with PrioritizeLightingQuality false; under Soft with it true as under Realistic
		for level in [8, 14, 17, 19, 21] {
			assert_eq!(Quality::new(level, true, false).sun_shadows, None, "level {level}");
			assert_eq!(Quality::new(level, true, true).sun_shadows, Quality::new(level, false, true).sun_shadows, "level {level}");
		}
		assert!(!Quality::new(4, false, true).specular && Quality::new(5, false, true).specular);
		assert!(!Quality::new(6, false, false).specular && Quality::new(7, false, false).specular);
		assert_eq!(Quality::new(13, false, true).light_reach, 0.0);
		assert_eq!(Quality::new(14, false, true).light_reach, 55.0);
		assert_eq!(Quality::new(16, false, false).light_reach, 0.0);
		assert_eq!(Quality::new(21, false, false).light_reach, 284.0);
		assert_eq!(Quality::new(21, true, true).light_reach, 0.0);
		assert_eq!(Quality::new(6, false, true).shading_radius, 0.0);
		assert_eq!(Quality::new(7, false, true).shading_radius, 55.0);
		assert_eq!(Quality::new(18, false, true).shading_radius, f32::INFINITY);
		assert_eq!(Quality::new(11, false, false).shading_radius, 0.0);
		assert_eq!(Quality::new(18, false, false).shading_radius, 755.0);
		assert_eq!([4, 5, 6, 14, 15, 17, 19, 21].map(|level| Quality::new(level, false, true).lit_radius), [0.0, 9.85, 34.0, 581.0, 676.0, 935.0, 1200.0, 1200.0]);
		assert_eq!([6, 7, 8, 12, 13].map(|level| Quality::new(level, false, false).lit_radius), [0.0, 2.1, 5.3, 98.0, 155.0]);
		for level in 1..=21 {
			for prioritize in [true, false] {
				let quality = Quality::new(level, false, prioritize);
				assert_eq!(quality.specular, quality.lit_radius > 0.0, "level {level}: specular where any part is lit per pixel");
			}
		}
		for (level, radius) in [(5, 9.85), (6, 34.0), (7, 73.0), (8, 122.0), (9, 175.0), (10, 257.0), (11, 307.0), (12, 382.0), (13, 482.0), (14, 581.0), (15, 676.0), (16, 775.0), (17, 935.0), (18, 1075.0)] {
			assert_eq!(Quality::new(level, false, true).lit_radius, radius);
		}
		assert_eq!([1, 5, 6, 7, 18, 19, 21].map(|level| Quality::new(level, false, true).back_light_radius), [0.0, 0.0, 5.0, 19.5, 525.5, 599.5, 599.5]);
		assert_eq!([9, 10, 13, 14, 21].map(|level| Quality::new(level, false, false).back_light_radius), [0.0, 3.0, 51.0, 86.0, 599.5]);
		for level in 1..=21 {
			assert_eq!(Quality::new(level, true, true).back_light_radius, Quality::new(level, false, true).back_light_radius);
			if (9..=17).contains(&level) {
				let gone = Quality::new(level, false, true).sun_shadows.unwrap().gone;
				let radius = Quality::new(level, false, true).back_light_radius;
				assert!((radius - gone).abs() <= 1.5, "level {level}: {radius} against the maps' {gone}");
			}
			if level > 1 {
				for prioritize in [true, false] {
					assert!(Quality::new(level, false, prioritize).back_light_radius >= Quality::new(level - 1, false, prioritize).back_light_radius);
				}
			}
			// under Soft with it false every part, at every level
			assert_eq!(Quality::new(level, true, false).back_light_radius, 0.0, "level {level}");
		}
		assert_eq!([5, 6, 11, 12].map(|level| Quality::new(level, false, true).glow), [0, 1, 1, 2]);
		assert!(!Quality::new(11, false, true).bloom_effect && Quality::new(12, false, true).bloom_effect);
		assert!(!Quality::new(19, false, true).ambient_occlusion && Quality::new(20, false, true).ambient_occlusion);
		assert_eq!([16, 17, 18].map(|level| Quality::new(level, false, true).msaa), [1, 2, 4]);
		assert!(!Quality::new(15, false, true).glass_refraction && Quality::new(16, false, true).sun_rays_depth_of_field);
		// Rate: max(level, 2) / 21 (Rate 300 for 2.7 s: 0.100 of 21's at 1 and 2, 0.240 at 5, 0.480 at 10)
		for (level, share) in [(1, 0.0952), (2, 0.0952), (5, 0.238), (10, 0.476), (16, 0.762)] {
			assert!((Quality::new(level, false, true).particle_rate - share).abs() < 0.001, "level {level}");
		}
		// out of range: 0 as 1, above 21 as 21
		assert_eq!(Quality::new(0, false, true), Quality::new(1, false, true));
		assert_eq!(Quality::new(30, false, true), top);
	}
}
