//! Playback: an effect at a moment of its timeline (notes/render.md "Playback"). Time 0 is when the
//! effect is placed in the world (an attack clones its effects then); `time` is the moment drawn.
//! Actions emit particles, enable and disable emitters, trails, beams and lights, change TimeScale
//! and set properties at given times; tweens interpolate properties; motion moves parts, models and
//! attachments along keyframed CFrames. The state at `time` is applied to the model before its scene
//! is extracted ([`Resolved::apply_state`]); then trails get the points their attachments left and
//! emitters the particles they emitted, when and where ([`Resolved::apply_history`]).


use anyhow::{Context, Result, bail};
use glam::{Affine3A, Quat, Vec3};
use rayon::prelude::*;
use rbx_dom_weak::Instance;
use rbx_dom_weak::types::{Ref, Variant};
use serde::{Deserialize, Serialize};

use super::nonfinite;
use super::load::Document;
use super::trails::TrailPoint;
use super::{Scene, props};

#[doc(hidden)]
pub use r_object_scene::scene::playback::in_scene;
pub(crate) use in_scene::skewed;
pub use in_scene::{Action, Birth, Births, Change, Emit, Motion, MotionKey, Tween, TweenKey, resolve};

/// Studio's rendered frames come at 60 a second: trails take a point and the world updates once a
/// frame (the capture Studio's RenderStepped, 58-60 a second in edit mode).
pub const FRAME_RATE: f32 = 60.0;

/// The most of a frame's step that counts towards Rate emission in that frame (the rest counts with
/// the next one; particle-rate-start).
const EMISSION_STEP: f32 = 1.0 / 60.0;

/// How close a tween's steps must come to its delay or its iteration's length to reach it: the f32
/// times of frames a minute or more into a playback are several microseconds off their 1/60 s grid,
/// and an exact multiple of a frame (a delay of 0.25 s, 15 frames) must end on its frame. Also how far
/// after a moment drawn a frame may come and still be drawn ([`drawn_through`]).
const FRAME_SLACK: f32 = 1e-4;

/// One unit in the last decimal place of a recorded event or key time.
const KEY_SLACK: f32 = 1e-5;

/// How far a Rate emitter's count must pass a whole particle before it emits one. A Roblox client
/// emits a particle once its count is past a whole one, not on reaching it: on the sim's exact
/// 60-frames-a-second clock Rate 60 emits from the second frame after it is switched on and Rate 30
/// every second frame from the third, Rate 15 waits from the eighth to the ninth (fixtures/
/// playback-timing.luau "rate", Rates 1-60 switched on and parented in, two sessions alike).
const RATE_WHOLE: f64 = 1e-9;

/// A frame's step of particle time `step` (its wall step `wall`) as Rate emission counts it: the part
/// that counts in that frame (at most 1/60 s of wall time's worth) and the rest, which counts with the
/// next frame (particle-rate-start). Steps within 0.1 ms of 1/60 s are a 60-frames-a-second grid's and
/// count exactly 1/60 s: the f32 times of a long playback are a few microseconds apart from their frames,
/// which would decide a whole particle reached exactly (Rate 60, 30, 20...) one way or the other.
fn emission_step(step: f32, wall: f32) -> (f64, f64) {
	const STEP: f64 = 1.0 / 60.0;
	let snap = |value: f64| if (value - STEP).abs() < 1e-4 { STEP } else { value };
	let (step, wall) = (snap(f64::from(step)), snap(f64::from(wall)));
	let counted = step * (STEP / wall.max(1e-6)).min(1.0);
	(counted, step - counted)
}

/// The least of the effects' level of detail (crate::render::distance_lod) a trail's MinLength is divided by:
/// from 955 studs on Studio's trails spaced their points ten times MinLength (trail-lod).
const TRAIL_LOD_FLOOR: f32 = 0.1;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Playback {
	/// The moment drawn, seconds after the start.
	#[serde(default)]
	pub time: f32,
	/// What happens when (any order).
	#[serde(default)]
	pub actions: Vec<Action>,
	/// Properties interpolated over time.
	#[serde(default)]
	pub tweens: Vec<Tween>,
	/// Parts, models and attachments moving along keyframed CFrames.
	#[serde(default)]
	pub motion: Vec<Motion>,
	/// When the world updates, seconds after the start (Studio's rendered frames, as a capture
	/// recorded them): trails take a point at each, and every event happens at the first of them at
	/// or after its time. Default: every 1/60 s from 0.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub frames: Option<Vec<f32>>,
	/// Emitters and trails enabled in the file have been running this many seconds at time 0
	/// (default 0: they start at 0, as an effect cloned into the world does).
	#[serde(default)]
	pub prewarm: f32,
	/// A recording of play (an engine emulator's `r-engine record`): drawn as a running game draws it
	/// ([`super::Scene::play`]).
	#[serde(default, skip_serializing_if = "std::ops::Not::not")]
	pub play: bool,
	/// The recording is of a script r-object ran (a `.luau` input): the world is what the script made, not a file's
	/// ([`super::Scene::scripted`]).
	#[serde(skip)]
	pub scripted: bool,
	/// The camera the playback was watched through (a recording's camera track: `r-object video
	/// --camera-track` gives it), each key from its moment until the next: Studio updates only the
	/// emitters it could draw, so one out of that camera's view neither emits nor ages ([`ViewerKey`]).
	/// Empty: every emitter runs all along.
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub viewer: Vec<ViewerKey>,
	/// Where the picture is drawn from when there is no `viewer` (a still's camera): trails space their
	/// points by their distance from it ([`Resolved::apply_history`]). None: as from up close.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub trail_eye: Option<[f32; 3]>,
	/// What kind of device the recorded client ran on (a recording's `summary.json` beside its playback: its client
	/// profile's `device.kind`), `None` when the recording does not say (a desktop's: [`super::chrome::Device`]).
	#[serde(skip)]
	pub device: Option<String>,
	/// Draws every emitter's random stream anew, as another cast of the same effect would show (how far
	/// one draw strays from another: notes/render.md "Particles"); empty: the streams of every other render.
	/// In the job, not the environment, so it reaches whichever service runs it.
	#[serde(default, skip_serializing_if = "String::is_empty")]
	pub salt: String,
}

/// One key of the camera a playback was watched through: from `at` the camera stands at this Roblox
/// CFrame (x, y, z and the rotation's rows), with this vertical field of view (degrees) and the view's
/// width over its height.
///
/// Studio does not update an emitter it does not draw (particle-offscreen: Rate columns and a burst
/// started while the camera looked the other way for 3 s show, once it is back, a column grown from
/// the emitter since then and the burst still a heap at the emitter, at 0.1, 0.5 and 1.5 s; one watched
/// for 1.5 s, unseen for 1 s and frozen as the camera came back holds its 1.5 s column, no gap at its
/// foot; an emitter 2 studs past the view's edge sending its particles across it runs). What counts is
/// the box it is culled by ([`super::particles::Way`]; client 0.751, three seconds beside the view: one 10
/// studs past the edge whose particles fly 40 along it stands still, one 70 past whose particles Drag stops
/// at 48 runs, for its box reaches 166; particle-offscreen-reach: emitters 1, 5 and 10 studs past the edge
/// whose particles fly 15 studs in their life run, one 20 studs past does not, and one 20 studs past whose
/// particles fly 30 does). One behind a wall runs. A cutscene
/// that builds its scene away from the camera and runs its emitters while it loads (one ran six seconds
/// so in Studio) shows them starting as its camera arrives.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ViewerKey {
	pub at: f32,
	pub cframe: [f32; 12],
	pub fov: f32,
	pub aspect: f32,
}

/// Precomputed camera frustum parameters for [`ViewerKey::sees`], hoisting `tan()` and `sqrt()` out of
/// per-emitter loops.
#[derive(Clone, Copy, Debug)]
struct PreparedViewer {
	eye: Vec3,
	/// The normals of the view's four sides and its near plane, into it, of length 1.
	planes: [Vec3; 5],
}

impl PreparedViewer {
	fn of(key: &ViewerKey) -> Self {
		let c = &key.cframe;
		let eye = Vec3::new(c[0], c[1], c[2]);
		let right = Vec3::new(c[3], c[6], c[9]);
		let up = Vec3::new(c[4], c[7], c[10]);
		let back = Vec3::new(c[5], c[8], c[11]);
		let half_height = (key.fov.clamp(1.0, 179.0).to_radians() * 0.5).tan();
		let half_width = half_height * key.aspect.max(1e-3);
		let (across, down) = (back * -half_width, back * -half_height);
		Self { eye, planes: [across - right, across + right, down - up, down + up, -back].map(Vec3::normalize_or_zero) }
	}

	/// How far a box (its least and greatest corner) reaches past the side of the view it reaches least past, in studs: above 0 some
	/// of it is in the view (its four sides and its near plane). So far, at least, it has to move or grow for that to change.
	#[inline]
	fn depth_in(&self, (low, high): (Vec3, Vec3)) -> f32 {
		if !(low.is_finite() && high.is_finite()) {
			return f32::INFINITY;
		}
		let (offset, half) = ((low + high) * 0.5 - self.eye, (high - low) * 0.5);
		self.planes.iter().map(|plane| plane.dot(offset) + plane.abs().dot(half)).fold(f32::INFINITY, f32::min)
	}

	#[inline]
	fn sees(&self, bounds: (Vec3, Vec3)) -> bool {
		self.depth_in(bounds) > 0.0
	}
}

impl ViewerKey {
	/// Whether some of a box is in this camera's view.
	#[doc(hidden)]
	pub fn sees(&self, bounds: (Vec3, Vec3)) -> bool {
		PreparedViewer::of(self).sees(bounds)
	}
}

/// TweenService's easing (`Enum.EasingStyle`, `Enum.EasingDirection`) of a 0..1 fraction.
pub fn ease(alpha: f32, style: Option<&str>, direction: Option<&str>) -> f32 {
	let t = alpha.clamp(0.0, 1.0);
	let ease_in = |t: f32| -> f32 {
		match style.unwrap_or("Linear") {
			"Sine" => 1.0 - (t * std::f32::consts::FRAC_PI_2).cos(),
			"Quad" => t * t,
			"Cubic" => t * t * t,
			"Quart" => t.powi(4),
			"Quint" => t.powi(5),
			"Exponential" => {
				if t <= 0.0 {
					0.0
				} else {
					2f32.powf(10.0 * t - 10.0)
				}
			}
			"Circular" => 1.0 - (1.0 - t * t).max(0.0).sqrt(),
			"Back" => 2.70158 * t * t * t - 1.70158 * t * t,
			// not Penner's (period 0.3): Studio's GetValue is sin(13π/2·t)·2^(10(t−1)), a period of 4/13
			"Elastic" => {
				if t <= 0.0 || t >= 1.0 {
					t
				} else {
					(6.5 * std::f32::consts::PI * t).sin() * 2f32.powf(10.0 * t - 10.0)
				}
			}
			"Bounce" => 1.0 - bounce_out(1.0 - t),
			_ => t,
		}
	};
	match direction.unwrap_or("Out") {
		"In" => ease_in(t),
		"InOut" => {
			if t < 0.5 {
				ease_in(2.0 * t) * 0.5
			} else {
				1.0 - ease_in(2.0 - 2.0 * t) * 0.5
			}
		}
		_ => 1.0 - ease_in(1.0 - t),
	}
}

fn bounce_out(t: f32) -> f32 {
	let (n, d) = (7.5625, 2.75);
	if t < 1.0 / d {
		n * t * t
	} else if t < 2.0 / d {
		let t = t - 1.5 / d;
		n * t * t + 0.75
	} else if t < 2.5 / d {
		let t = t - 2.25 / d;
		n * t * t + 0.9375
	} else {
		let t = t - 2.625 / d;
		n * t * t + 0.984375
	}
}

/// [`resolve`] for many paths of one document: each parent's children by name indexed at its first
/// lookup, each path found once (a cutscene's 17,000 actions name parts in a folder of 3,000: a scan
/// of the folder per action took a second a document).
#[doc(hidden)]
pub struct Paths<'d> {
	document: &'d Document,
	cache: std::cell::RefCell<PathCache>,
}

/// What [`Paths`] has found: each parent's children by name, and each path (a live scene keeps it from take to take
/// while no instance comes: [`live`]).
#[derive(Default)]
struct PathCache {
	children: std::collections::HashMap<Ref, std::collections::HashMap<String, Vec<Ref>>>,
	found: std::collections::HashMap<String, Vec<Ref>>,
}

impl<'d> Paths<'d> {
	#[doc(hidden)]
	pub fn new(document: &'d Document) -> Self {
		Self::with(document, PathCache::default())
	}

	fn with(document: &'d Document, cache: PathCache) -> Self {
		Self { document, cache: std::cell::RefCell::new(cache) }
	}

	fn into_cache(self) -> PathCache {
		self.cache.into_inner()
	}

	/// What `path` names, as [`resolve`] finds it.
	fn get(&self, path: &str) -> Result<Vec<Ref>> {
		if let Some(found) = self.cache.borrow().found.get(path) {
			return Ok(found.clone());
		}
		let document = self.document;
		if path.trim().is_empty() {
			return Ok(document.roots.clone());
		}
		let segments = super::load::split_path(path)?;
		let mut current = vec![document.dom.root_ref()];
		for segment in &segments {
			let mut next = Vec::new();
			for &referent in &current {
				let Some(instance) = document.dom.get_by_ref(referent) else {
					continue;
				};
				if segment == "*" {
					next.extend(instance.children().iter().copied());
					continue;
				}
				let mut cache = self.cache.borrow_mut();
				let by_name = cache.children.entry(referent).or_insert_with(|| {
					let mut by_name: std::collections::HashMap<String, Vec<Ref>> = std::collections::HashMap::new();
					for &child in instance.children() {
						if let Some(child_instance) = document.dom.get_by_ref(child) {
							by_name.entry(child_instance.name.clone()).or_default().push(child);
						}
					}
					by_name
				});
				if let Some(named) = by_name.get(segment.as_str()) {
					next.extend(named.iter().copied());
				}
			}
			// a name that is not there is a mistake; every child of what has none is nothing
			if next.is_empty() && segment != "*" {
				bail!("playback: no instance {path:?} ({segment:?} not found)");
			}
			current = next;
		}
		self.cache.borrow_mut().found.insert(path.to_string(), current.clone());
		Ok(current)
	}

	/// An action's new parent: the first instance at `path`, or none for "" and "nil".
	fn parent(&self, path: &str) -> Result<Ref> {
		let path = path.trim();
		if path.is_empty() || path == "nil" {
			return Ok(Ref::none());
		}
		self.get(path)?.first().copied().with_context(|| format!("playback: no parent {path:?}"))
	}
}

/// Read the seed before parent actions can change an emitter's path or its place
/// among same-named children. A live recording can gain either the emitter or
/// the action after it starts.
fn keep_emitter_seeds(file: &Document, parents: &std::collections::HashMap<Ref, usize>, effects: impl Iterator<Item = Ref>, seeds: &mut std::collections::HashMap<Ref, u64>) {
	if parents.is_empty() {
		return;
	}
	for id in effects {
		let Some(instance) = file.dom.get_by_ref(id).filter(|instance| instance.class == "ParticleEmitter") else { continue };
		if seeds.contains_key(&id) {
			continue;
		}
		let Some(parent) = file.dom.get_by_ref(instance.parent()) else { continue };
		let together = std::iter::successors(Some(parent), |ancestor| file.dom.get_by_ref(ancestor.parent()))
			.any(|ancestor| parents.contains_key(&ancestor.referent()));
		if !together && !parents.contains_key(&id) {
			continue;
		}
		if parent.children().len() == 1 || (!together && parents.len() == 1) {
			seeds.insert(id, super::particles::seed(file, id));
			continue;
		}
		// Count in file order once for a whole group, even when separate actions move its members.
		let mut copies = std::collections::HashMap::new();
		for &child in parent.children() {
			let Some(sibling) = file.dom.get_by_ref(child).filter(|sibling| sibling.class == "ParticleEmitter") else { continue };
			let copy = copies.entry(sibling.name.as_str()).or_insert(0);
			if together || parents.contains_key(&child) {
				seeds.entry(child).or_insert_with(|| super::particles::seed_for_copy(file, child, *copy));
			}
			*copy += 1;
		}
	}
}

/// When each of `instances` is in the world while the playback parents things elsewhere (`parents`, each
/// instance's (time, new parent; none out of the world) in time order): (time, in the world) from `start`,
/// a change at every parenting that moves it in or out, for those whose own or an ancestor's parent the
/// playback sets; the rest are left out.
fn world_spans(document: &Document, parents: &[(Ref, Vec<(f32, Ref)>)], start: f32, instances: impl Iterator<Item = Ref>) -> Vec<(Ref, Vec<(f32, bool)>)> {
	if parents.is_empty() {
		return Vec::new();
	}
	let moved: std::collections::HashMap<Ref, &[(f32, Ref)]> = parents.iter().map(|(referent, events)| (*referent, events.as_slice())).collect();
	let mut times: Vec<f32> = parents.iter().flat_map(|(_, events)| events.iter().map(|&(time, _)| time)).filter(|&time| time > start).collect();
	times.sort_by(f32::total_cmp);
	times.dedup();
	// the parent at `time`: the last one the playback gave at or before it, else the file's
	let parent_at = |referent: Ref, time: f32| -> Ref {
		match moved.get(&referent).and_then(|events| events[..events.partition_point(|(at, _)| *at <= time + 1e-6)].last()) {
			Some(&(_, parent)) => parent,
			None => document.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent()),
		}
	};
	let in_world = |referent: Ref, time: f32| -> bool {
		let mut current = referent;
		for _ in 0..4096 {
			if document.roots.contains(&current) && document.root_stands(current, |referent| parent_at(referent, time)) {
				return true;
			}
			current = parent_at(current, time);
			// (nil, or a GUI above: nothing in the world)
			let Some(holder) = document.dom.get_by_ref(current) else {
				return false;
			};
			if super::extract::walk_stops(document, current, holder.class.as_str()) {
				return false;
			}
		}
		false
	};
	let mut out = Vec::new();
	for referent in instances {
		// only what has the playback's parenting in its line
		let mut current = referent;
		let mut touched = false;
		while current.is_some() {
			if moved.contains_key(&current) {
				touched = true;
				break;
			}
			current = document.dom.get_by_ref(current).map_or(Ref::none(), |instance| instance.parent());
		}
		if !touched {
			continue;
		}
		let mut spans = vec![(start, in_world(referent, start))];
		for &time in &times {
			let inside = in_world(referent, time);
			if spans.last().is_some_and(|&(_, last)| last != inside) {
				spans.push((time, inside));
			}
		}
		if spans.len() > 1 {
			out.push((referent, spans));
		}
	}
	out
}

/// Whether a client runs nothing of an instance of `class` out of the world, and starts it afresh back in
/// ([`Timeline::in_world`]): emitters, trails, beams and the legacy Fire, Smoke and Sparkles; an Explosion
/// goes off again ([`Timeline::goes_off_entering`]). A ForceField back in fades in as a new one does
/// ([`Resolved::forcefield_onset`]).
fn world_runs(class: &str) -> bool {
	matches!(class, "ParticleEmitter" | "Trail" | "Beam" | "Fire" | "Smoke" | "Sparkles" | "Explosion")
}

#[doc(hidden)]
pub fn descendants(document: &Document, referent: Ref) -> Vec<Ref> {
	let mut list = Vec::new();
	let mut stack = vec![referent];
	while let Some(current) = stack.pop() {
		list.push(current);
		if let Some(instance) = document.dom.get_by_ref(current) {
			stack.extend(instance.children().iter().copied());
		}
	}
	list
}

#[doc(hidden)]
pub fn affine(components: &[f32], rest: Affine3A) -> Result<Affine3A> {
	match components.len() {
		3 => Ok(Affine3A::from_mat3_translation(rest.matrix3.into(), Vec3::new(components[0], components[1], components[2]))),
		12 => Ok(cframe_transform(components.try_into()?)),
		count => bail!("playback: a CFrame has 3 or 12 numbers, not {count}"),
	}
}

/// A Roblox CFrame's 12 numbers (position, then the rotation by rows) as a transform.
pub fn cframe_transform(c: &[f32; 12]) -> Affine3A {
	let matrix = glam::Mat3::from_cols(Vec3::new(c[3], c[6], c[9]), Vec3::new(c[4], c[7], c[10]), Vec3::new(c[5], c[8], c[11]));
	Affine3A::from_mat3_translation(matrix, Vec3::new(c[0], c[1], c[2]))
}

/// A transform as a Roblox CFrame's 12 numbers (position, then the rotation by rows).
pub fn transform_cframe(transform: &Affine3A) -> [f32; 12] {
	let (m, p) = (transform.matrix3, transform.translation);
	[p.x, p.y, p.z, m.x_axis.x, m.y_axis.x, m.z_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y, m.x_axis.z, m.y_axis.z, m.z_axis.z]
}

/// A rotation without scale (an odd CFrame may carry some), for slerping.
fn rotation(transform: &Affine3A) -> Quat {
	let m = transform.matrix3;
	let x = Vec3::from(m.x_axis).normalize_or(Vec3::X);
	let y = Vec3::from(m.y_axis);
	let z = x.cross(y).normalize_or(Vec3::Z);
	Quat::from_mat3(&glam::Mat3::from_cols(x, z.cross(x), z))
}

/// `alpha` of the way from `a` to `b`: the position lerped, the rotation slerped. What a motion draws
/// between two keys, and a camera track ([`crate::video::track_camera`]) the same way, so a camera that
/// rides a moving part stays where it is on the part.
pub fn between(a: &Affine3A, b: &Affine3A, alpha: f32) -> Affine3A {
	let position = Vec3::from(a.translation).lerp(Vec3::from(b.translation), alpha);
	Affine3A::from_rotation_translation(rotation(a).slerp(rotation(b), alpha), position)
}

/// The last world update before `time`: the playback's frames, else the 1/60 s grid ([`frame_times`]);
/// `time` itself when there is none. A recorded key at `time` held its value up to this update.
pub fn update_before(frames: Option<&[f32]>, time: f32) -> f32 {
	match frames {
		Some(frames) => match frames.partition_point(|&frame| frame < time - KEY_SLACK) {
			0 => time,
			index => frames[index - 1],
		},
		// in f64: a key minutes in is closer to its update than f32 tells apart
		None => (((f64::from(time) - 1e-5) * f64::from(FRAME_RATE)).floor() / f64::from(FRAME_RATE)) as f32,
	}
}

#[doc(hidden)]
pub type Key<T> = (f32, T, Option<String>, Option<String>);

enum KeySample<'a, T> {
	Key(&'a T),
	Between(&'a T, &'a T, f32),
}

/// A recording rounds times to five decimals. As in [`quantize`], a frame within one such unit
/// of a key is that key, on either side. Use its value directly: even a tiny blend from a distant
/// position can put a burst out of view. Leave the frame clock and the rest of each curve alone.
fn sample_keys<'a, T>(keys: &'a [Key<T>], t: f32, cursor: Option<&mut usize>) -> Option<KeySample<'a, T>> {
	let last = keys.last()?;
	if t > last.0 {
		return Some(KeySample::Key(&last.1));
	}
	let index = if let Some(cursor) = cursor {
		while *cursor < keys.len() && keys[*cursor].0 < t {
			*cursor += 1;
		}
		*cursor
	} else if keys.len() >= 2 && keys[keys.len() - 2].0 < t {
		keys.len() - 1
	} else {
		keys.partition_point(|key| key.0 < t)
	};
	if index == 0 {
		return Some(KeySample::Key(&keys[0].1));
	}
	let (t0, a, ..) = &keys[index - 1];
	let Some((t1, b, easing, direction)) = keys.get(index) else {
		return Some(KeySample::Key(&last.1));
	};
	if t - t0 <= KEY_SLACK && t - t0 < t1 - t {
		return Some(KeySample::Key(a));
	}
	if t1 - t <= KEY_SLACK {
		return Some(KeySample::Key(b));
	}
	Some(KeySample::Between(a, b, ease((t - t0) / (t1 - t0), easing.as_deref(), direction.as_deref())))
}

/// A target's resolved motion: its keys as world transforms and its pose at rest.
#[derive(Clone, Debug, PartialEq)]
#[doc(hidden)]
pub struct Track {
	#[doc(hidden)]
	pub referent: Ref,
	#[doc(hidden)]
	pub rest: Affine3A,
	#[doc(hidden)]
	pub keys: Vec<Key<Affine3A>>,
	/// [`Motion::physics_from`]
	#[doc(hidden)]
	pub physics_from: Option<f32>,
}

impl Track {
	#[doc(hidden)]
	pub fn pose(&self, t: f32) -> Affine3A {
		self.sample(t, None)
	}

	/// Like [`Track::pose`], advancing a monotonic key cursor in O(1) amortized across sorted `t`.
	#[doc(hidden)]
	pub fn pose_cursor(&self, t: f32, cursor: &mut usize) -> Affine3A {
		self.sample(t, Some(cursor))
	}

	fn sample(&self, t: f32, cursor: Option<&mut usize>) -> Affine3A {
		match sample_keys(&self.keys, t, cursor) {
			None => self.rest,
			Some(KeySample::Key(pose)) => *pose,
			// A held pose stays exact: even a lerp with itself or rebuilding the rotation from
			// its quaternion can shift a still part enough to change its shading.
			Some(KeySample::Between(a, b, _)) if a == b => *a,
			Some(KeySample::Between(a, b, alpha)) => between(a, b, alpha),
		}
	}

	/// What the motion does to everything under the target at `t` (its pose over its rest).
	fn delta(&self, t: f32) -> Affine3A {
		self.pose(t) * self.rest.inverse()
	}
}

/// An instance's world CFrame in the file: a part's CFrame, an attachment's (its parent's times its
/// own), a model's pivot (WorldPivot, else its PrimaryPart's CFrame, else the centre of its parts).
pub fn rest_cframe(document: &Document, referent: Ref) -> Option<Affine3A> {
	let instance = document.dom.get_by_ref(referent)?;
	if props::is_a(instance, "Attachment") {
		return super::beams::world_cframe(document, referent);
	}
	if props::is_a(instance, "BasePart") {
		return props::cframe(instance, "CFrame");
	}
	if props::is_a(instance, "PVInstance") || instance.class == "Folder" {
		if let Some(pivot) = props::cframe(instance, "WorldPivotData") {
			return Some(pivot);
		}
		if let Some((_, primary)) = props::reference(instance, "PrimaryPart").and_then(|id| super::beams::primary_part(document, id)) {
			return Some(primary);
		}
		let centers: Vec<Vec3> = descendants(document, referent)
			.into_iter()
			.filter_map(|child| document.dom.get_by_ref(child))
			.filter(|child| props::is_a(child, "BasePart"))
			.filter_map(|part| props::cframe(part, "CFrame").map(|cframe| Vec3::from(cframe.translation)))
			.collect();
		if centers.is_empty() {
			return Some(Affine3A::IDENTITY);
		}
		let (min, max) = centers.iter().fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)), |(min, max), center| (min.min(*center), max.max(*center)));
		return Some(Affine3A::from_translation((min + max) * 0.5));
	}
	None
}

/// The world updates of a playback up to `end`: its frame times (finite and sorted in ascending
/// time order), or every 1/60 s from 0, and every 1/60 s of the prewarm before 0.
#[doc(hidden)]
pub fn frame_times(frames: Option<&[f32]>, end: f32, prewarm: f32) -> Vec<f32> {
	let mut times: Vec<f32> = (1..=(prewarm.max(0.0) * FRAME_RATE).ceil() as usize).rev().map(|index| -(index as f32) / FRAME_RATE).collect();
	match frames {
		Some(frames) => {
			let mut recorded: Vec<f32> = frames.iter().copied().filter(|&time| time.is_finite() && time >= 0.0 && time <= end + 1e-4).collect();
			recorded.sort_by(f32::total_cmp);
			times.extend(recorded);
		}
		None => times.extend((0..=(end.max(0.0) * FRAME_RATE + 1e-3).floor() as usize).map(|index| index as f32 / FRAME_RATE)),
	}
	times
}

/// The time an event happens: the first frame at or after it (events between frames wait for the
/// next one, as a script's do). `frames` is sorted in ascending time order.
#[doc(hidden)]
pub fn quantize(frames: &[f32], time: f32) -> f32 {
	let target = time - KEY_SLACK;
	if let Some(&last) = frames.last() {
		if last < target {
			return time;
		}
		if frames.len() >= 2 && frames[frames.len() - 2] < target {
			return last;
		}
	}
	let index = frames.partition_point(|&frame| frame < target);
	frames.get(index).copied().unwrap_or(time)
}

/// What a moment at `time` draws of `grid` (sorted in ascending time order): how many of its frames, every one up to
/// [`FRAME_SLACK`] after `time`, and the moment drawn. With `recorded` frames that is the last of them where that one
/// comes after `time`: a recording writes its frames' times rounded (k/60 s at 5 decimals, up for k = 1, 4, 7...), so a
/// clip's moment k/60 s falls microseconds before the time of the frame it is, and shows that frame's emits and sets as
/// it does the trails and Rate steps drawn through it. The 1/60 s grid of a playback without them is exact: a moment
/// before one of its frames is before it.
fn drawn_through(grid: &[f32], recorded: bool, time: f32) -> (usize, f32) {
	let end = grid.partition_point(|&frame| frame <= time + FRAME_SLACK);
	let moment = grid[..end].last().filter(|_| recorded).map_or(time, |&last| last.max(time));
	(end, moment)
}

/// When a TimeScale set at `time` starts to count: the frame before the one it is set in, whose
/// step it already governs (particle-emission emit-times, timescale-change: frozen particles are a
/// frame younger than the frame they were frozen in).
#[doc(hidden)]
pub fn quantize_step(frames: &[f32], time: f32) -> f32 {
	let index = frames.partition_point(|&frame| frame < time - KEY_SLACK);
	if index < frames.len() { frames[index.saturating_sub(1)] } else { time }
}

/// The client's device a recording says it ran on: its folder's `summary.json` (`r-engine record` writes it with the recording)
/// holds the client profile it ran with, when it had one.
fn recorded_device(folder: &std::path::Path) -> Option<String> {
	let summary: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("summary.json")).ok()?).ok()?;
	summary["clientProfile"]["profile"]["device"]["kind"].as_str().map(str::to_string)
}

/// A JSON value as the Variant of the type `existing` has (the property's current value or default):
/// UDim2s are `[xScale, xOffset, yScale, yOffset]`, UDims `[scale, offset]`, binary strings base64 and Rects `[minX, minY,
/// maxX, maxY]` (a GUI's sizes, placements and image rects, as a SurfaceGui's content animates them;
/// offsets round to whole pixels, as Roblox stores them). A property keeps its type, as in Roblox,
/// where `Size = "big"` is an error: a value its type cannot take is one here too, never stored (r-object's
/// readers would draw the property's default, and rbx_binary refuses a GUI holding it: guis::content).
#[doc(hidden)]
pub fn variant(value: &serde_json::Value, existing: Option<&Variant>) -> Result<Variant> {
	use rbx_dom_weak::types::{BrickColor, Color3, Color3uint8, ColorSequence, ColorSequenceKeypoint, Content, ContentId, EnumItem, Font, FontStyle, FontWeight, NumberRange, NumberSequence, NumberSequenceKeypoint, Rect, UDim, UDim2, Vector2, Vector3};
	let numbers = |value: &serde_json::Value| -> Option<Vec<f32>> { value.as_array().map(|array| array.iter().filter_map(nonfinite::number).map(|item| item as f32).collect()) };
	// "nan", "inf" and "-inf" are numbers where the property is one
	let spelled = match (value, existing) {
		(serde_json::Value::String(text), Some(Variant::Float32(_))) => nonfinite::word(text).map(|number| Variant::Float32(number as f32)),
		(serde_json::Value::String(text), Some(Variant::Float64(_))) => nonfinite::word(text).map(Variant::Float64),
		(serde_json::Value::String(text), Some(Variant::NumberSequence(_))) => nonfinite::word(text)
			.map(|number| NumberSequence { keypoints: vec![NumberSequenceKeypoint::new(0.0, number as f32, 0.0), NumberSequenceKeypoint::new(1.0, number as f32, 0.0)] }.into()),
		_ => None,
	};
	if let Some(converted) = spelled {
		return Ok(converted);
	}
	let converted = match (value, existing) {
		(serde_json::Value::Bool(flag), _) => Variant::Bool(*flag),
		(serde_json::Value::Number(number), existing) => {
			let number = number.as_f64().unwrap_or_default();
			match existing {
				Some(Variant::Float64(_)) => Variant::Float64(number),
				Some(Variant::Int32(_)) => Variant::Int32(number as i32),
				Some(Variant::Int64(_)) => Variant::Int64(number as i64),
				Some(Variant::NumberSequence(_)) => NumberSequence { keypoints: vec![NumberSequenceKeypoint::new(0.0, number as f32, 0.0), NumberSequenceKeypoint::new(1.0, number as f32, 0.0)] }.into(),
				Some(Variant::NumberRange(_)) => NumberRange::new(number as f32, number as f32).into(),
				Some(Variant::Enum(_)) => rbx_dom_weak::types::Enum::from_u32(number as u32).into(),
				Some(Variant::EnumItem(item)) => EnumItem { ty: item.ty.clone(), value: number as u32 }.into(),
				Some(Variant::BrickColor(_)) => match BrickColor::from_number(number as u16) {
					Some(color) => color.into(),
					None => bail!("{} is not a BrickColor number", shown(value)),
				},
				// text, as Luau writes a number given to a string property (`Text = 5` shows "5")
				Some(Variant::String(_)) => Variant::String(number.to_string()),
				_ => Variant::Float32(number as f32),
			}
		}
		(serde_json::Value::String(text), existing) => match existing {
			// "" clears it, as `Image = ""` leaves ImageContent none
			Some(Variant::Content(_)) if text.trim().is_empty() => Content::none().into(),
			Some(Variant::Content(_)) => Content::from_uri(text.as_str()).into(),
			Some(Variant::ContentId(_)) => ContentId::from(text.as_str()).into(),
			// bytes travel as base64 text, as r-engine records a Terrain's voxels
			Some(Variant::BinaryString(_)) => match crate::scene::terrain::unbase64(text.as_bytes()) {
				Some(bytes) => Variant::BinaryString(bytes.into()),
				None => bail!("{} is not base64", shown(value)),
			},
			// (as it records the colours SetMaterialColor sets)
			Some(existing @ Variant::MaterialColors(_)) => {
				match crate::scene::terrain::unbase64(text.as_bytes()).and_then(|bytes| rbx_dom_weak::types::MaterialColors::decode(&bytes).ok()) {
					Some(colors) => Variant::MaterialColors(colors),
					None => bail!("{} is not {}", shown(value), takes(existing)),
				}
			}
			_ => Variant::String(text.clone()),
		},
		// sequences: [[time, value, envelope], ...] or [[time, r, g, b], ...]
		(serde_json::Value::Array(items), existing) if items.first().is_some_and(|item| item.is_array()) => {
			let rows: Vec<Vec<f32>> = items.iter().map(|item| numbers(item).unwrap_or_default()).collect();
			match existing {
				Some(Variant::ColorSequence(_)) => {
					if rows.iter().any(|row| row.len() < 4) {
						bail!("playback: a ColorSequence key is [time, r, g, b]");
					}
					ColorSequence { keypoints: rows.iter().map(|row| ColorSequenceKeypoint::new(row[0], Color3::new(row[1], row[2], row[3]))).collect() }.into()
				}
				_ => {
					if rows.iter().any(|row| row.len() < 2) {
						bail!("playback: a NumberSequence key is [time, value, envelope]");
					}
					NumberSequence { keypoints: rows.iter().map(|row| NumberSequenceKeypoint::new(row[0], row[1], row.get(2).copied().unwrap_or(0.0))).collect() }.into()
				}
			}
		}
		(serde_json::Value::Array(_), existing) => {
			let numbers = numbers(value).unwrap_or_default();
			match (numbers.len(), existing) {
				(2, Some(Variant::NumberRange(_))) => NumberRange::new(numbers[0], numbers[1]).into(),
				(2, Some(Variant::UDim(_))) => UDim::new(numbers[0], numbers[1].round() as i32).into(),
				(4, Some(Variant::UDim2(_))) => UDim2::new(UDim::new(numbers[0], numbers[1].round() as i32), UDim::new(numbers[2], numbers[3].round() as i32)).into(),
				(4, Some(Variant::Rect(_))) => Rect::new(Vector2::new(numbers[0], numbers[1]), Vector2::new(numbers[2], numbers[3])).into(),
				(2, Some(Variant::Vector2(_))) => Vector2::new(numbers[0], numbers[1]).into(),
				(3, Some(Variant::ColorSequence(_))) => {
					let color = Color3::new(numbers[0], numbers[1], numbers[2]);
					ColorSequence { keypoints: vec![ColorSequenceKeypoint::new(0.0, color), ColorSequenceKeypoint::new(1.0, color)] }.into()
				}
				// (a team's colour in recordings: its Color3, the palette's nearest one)
				(3, Some(Variant::BrickColor(_))) => nearest_brick_color([numbers[0], numbers[1], numbers[2]]).into(),
				(3, Some(Variant::Color3(_))) => Color3::new(numbers[0], numbers[1], numbers[2]).into(),
				(3, Some(Variant::Color3uint8(_))) => Color3uint8::new((numbers[0] * 255.0).round() as u8, (numbers[1] * 255.0).round() as u8, (numbers[2] * 255.0).round() as u8).into(),
				(3, _) => Vector3::new(numbers[0], numbers[1], numbers[2]).into(),
				// a model's pivot (WorldPivotData) holds an optional one
				(12, Some(Variant::OptionalCFrame(_))) => Variant::OptionalCFrame(Some(crate::scene::build::cframe(affine(&numbers, Affine3A::IDENTITY)?))),
				(12, _) => crate::scene::build::cframe(affine(&numbers, Affine3A::IDENTITY)?).into(),
				(_, Some(existing)) => bail!("{} is not {}", shown(value), takes(existing)),
				(count, None) => bail!("playback: a value of {count} numbers"),
			}
		}
		// a FontFace, as r-engine records one: {"family": uri, "weight": 100..900, "style": 0 or 1}
		(serde_json::Value::Object(map), Some(font @ Variant::Font(_))) => {
			let family = map.get("family").and_then(|family| family.as_str());
			let weight = map.get("weight").and_then(|weight| weight.as_u64()).and_then(|weight| u16::try_from(weight).ok()).and_then(FontWeight::from_u16);
			let style = map.get("style").and_then(|style| style.as_u64()).and_then(|style| u8::try_from(style).ok()).and_then(FontStyle::from_u8);
			match (family, weight, style) {
				(Some(family), Some(weight), Some(style)) => Font { family: family.to_string(), weight, style, cached_face_id: None }.into(),
				_ => bail!("{} is not {}", shown(value), takes(font)),
			}
		}
		(other, _) => bail!("playback: cannot set {other}"),
	};
	if let Some(existing) = existing
		&& converted.ty() != existing.ty()
	{
		bail!("{} is not {}", shown(value), takes(existing));
	}
	Ok(converted)
}

/// The BrickColor nearest a colour (0..1 components).
fn nearest_brick_color(color: [f32; 3]) -> rbx_dom_weak::types::BrickColor {
	use rbx_dom_weak::types::BrickColor;
	let distance = |brick: &BrickColor| {
		let rgb = brick.to_color3uint8();
		[rgb.r, rgb.g, rgb.b].into_iter().zip(color).map(|(have, want)| (have as f32 / 255.0 - want).powi(2)).sum::<f32>()
	};
	(1..=1100u16).filter_map(BrickColor::from_number).min_by(|a, b| distance(a).total_cmp(&distance(b))).unwrap_or(BrickColor::MediumStoneGrey)
}

/// A playback value as messages quote it: text in quotes, anything else as JSON.
fn shown(value: &serde_json::Value) -> String {
	match value {
		serde_json::Value::String(text) => format!("{text:?}"),
		other => other.to_string(),
	}
}

/// What a property of `existing`'s type takes in a playback, for messages.
fn takes(existing: &Variant) -> String {
	match existing {
		Variant::UDim2(_) => "a UDim2 ([xScale, xOffset, yScale, yOffset])".into(),
		Variant::UDim(_) => "a UDim ([scale, offset])".into(),
		Variant::Rect(_) => "a Rect ([minX, minY, maxX, maxY])".into(),
		Variant::Vector2(_) => "a Vector2 ([x, y])".into(),
		Variant::Vector3(_) => "a Vector3 ([x, y, z])".into(),
		Variant::Color3(_) | Variant::Color3uint8(_) => "a Color3 ([r, g, b] from 0 to 1, or #rrggbb)".into(),
		Variant::CFrame(_) | Variant::OptionalCFrame(_) => "a CFrame (its 12 numbers, x, y, z, R00 ... R22)".into(),
		Variant::NumberSequence(_) => "a NumberSequence (a number, or [[time, value, envelope], ...])".into(),
		Variant::ColorSequence(_) => "a ColorSequence ([r, g, b], or [[time, r, g, b], ...])".into(),
		Variant::NumberRange(_) => "a NumberRange (a number, or [min, max])".into(),
		Variant::Bool(_) => "a bool (true or false)".into(),
		Variant::Float32(_) | Variant::Float64(_) | Variant::Int32(_) | Variant::Int64(_) => "a number".into(),
		Variant::Enum(_) | Variant::EnumItem(_) => "an enum (its item's number)".into(),
		Variant::String(_) => "text".into(),
		Variant::MaterialColors(_) => "a MaterialColors (its bytes as base64)".into(),
		Variant::Content(_) | Variant::ContentId(_) => "content (a URI, \"\" for none)".into(),
		Variant::Font(_) => "a Font ({\"family\": URI, \"weight\": 100 to 900, \"style\": 0 or 1})".into(),
		other => format!("a {:?}", other.ty()),
	}
}

/// A keyframe tween's value at `time`: its first key's before it, its last key's after it, eased
/// between; keys relative to the property's value in the file (`initial`) taken from it.
#[doc(hidden)]
pub fn tween_at(tween: &Tween, time: f32, initial: Option<&serde_json::Value>) -> Option<serde_json::Value> {
	let mut keys: Vec<&TweenKey> = tween.keys.iter().collect();
	keys.sort_by(|a, b| a.at.total_cmp(&b.at));
	let value = |key: &TweenKey| resolved_value(&key.value, initial, initial).unwrap_or_else(|| key.value.clone());
	let first = keys.first()?;
	if time <= first.at {
		return Some(value(first));
	}
	Some(match keys.windows(2).find(|pair| time <= pair[1].at) {
		Some(pair) => {
			let span = pair[1].at - pair[0].at;
			let alpha = if span > 1e-6 { ease((time - pair[0].at) / span, pair[1].easing.as_deref(), pair[1].direction.as_deref()) } else { 1.0 };
			lerp_value(&value(pair[0]), &value(pair[1]), alpha)
		}
		None => value(keys[keys.len() - 1]),
	})
}

/// A property value between two keys (numbers, vectors, colours, sequences key by key; a CFrame's
/// position lerped and its rotation slerped, as CFrame:Lerp), `alpha` of the way; anything else
/// changes at the end.
#[doc(hidden)]
pub fn lerp_value(a: &serde_json::Value, b: &serde_json::Value, alpha: f32) -> serde_json::Value {
	let cframe = |value: &serde_json::Value| -> Option<Affine3A> {
		let numbers: Vec<f32> = value.as_array().filter(|array| array.len() == 12)?.iter().map(|item| item.as_f64().map(|item| item as f32)).collect::<Option<_>>()?;
		affine(&numbers, Affine3A::IDENTITY).ok()
	};
	match (a, b) {
		(serde_json::Value::Number(a), serde_json::Value::Number(b)) => {
			let (a, b) = (a.as_f64().unwrap_or_default(), b.as_f64().unwrap_or_default());
			serde_json::json!(a + (b - a) * alpha as f64)
		}
		// a skewed CFrame (a window camera's: scene::guis) has no rotation to slerp: its numbers are
		// lerped one by one below, so it stays as skewed as its keys
		(serde_json::Value::Array(_), serde_json::Value::Array(_)) if cframe(a).is_some_and(|from| !skewed(&from)) && cframe(b).is_some_and(|to| !skewed(&to)) => {
			let (from, to) = (cframe(a).unwrap_or_default(), cframe(b).unwrap_or_default());
			let position = Vec3::from(from.translation).lerp(Vec3::from(to.translation), alpha);
			cframe_json(Affine3A::from_rotation_translation(rotation(&from).slerp(rotation(&to), alpha), position))
		}
		(serde_json::Value::Array(a), serde_json::Value::Array(b)) if a.len() == b.len() => {
			serde_json::Value::Array(a.iter().zip(b).map(|(a, b)| lerp_value(a, b, alpha)).collect())
		}
		_ => if alpha < 1.0 { a.clone() } else { b.clone() },
	}
}

/// A CFrame as a playback value: `CFrame.new(x, y, z, R00, R01, R02, R10, R11, R12, R20, R21, R22)`'s numbers.
#[doc(hidden)]
pub fn cframe_json(cframe: Affine3A) -> serde_json::Value {
	let (m, t) = (cframe.matrix3, cframe.translation);
	serde_json::json!([t.x, t.y, t.z, m.x_axis.x, m.y_axis.x, m.z_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y, m.x_axis.z, m.y_axis.z, m.z_axis.z])
}

/// A property's value as the file holds it (or its class's default), as a playback value: what a
/// tween starts from when nothing changed the property before, and `{"initial": true}`. A content
/// value is the URI drawn from either of its names ("" for none).
#[doc(hidden)]
pub fn authored(instance: &Instance, property: &str) -> Option<serde_json::Value> {
	use serde_json::json;
	if let Some(names) = super::load::content_names(instance.class.as_str(), property) {
		let uri = if instance.class == "CharacterMesh" {
			super::character::character_mesh_asset(instance, names)
		} else {
			props::content(instance, &[names.content, names.legacy])
		};
		return Some(json!(uri.unwrap_or_default()));
	}
	let number = |value: f32| nonfinite::json(value as f64);
	let numbers = |values: &[f32]| serde_json::Value::Array(values.iter().map(|&value| number(value)).collect());
	let value = props::get(instance, property)?;
	if nonfinite::is_field_of_view(property) {
		match value {
			Variant::Float32(fov) => return Some(number(nonfinite::instance_field_of_view(*fov))),
			Variant::Float64(fov) => return Some(number(nonfinite::instance_field_of_view(*fov as f32))),
			_ => {}
		}
	}
	if nonfinite::holds(value) {
		match value {
			Variant::Float32(value) => return Some(number(*value)),
			Variant::Float64(value) => return Some(nonfinite::json(*value)),
			Variant::Color3(color) => return Some(numbers(&[color.r, color.g, color.b])),
			Variant::Vector2(vector) => return Some(numbers(&[vector.x, vector.y])),
			Variant::UDim(udim) => return Some(numbers(&[udim.scale, udim.offset as f32])),
			Variant::UDim2(udim) => return Some(numbers(&[udim.x.scale, udim.x.offset as f32, udim.y.scale, udim.y.offset as f32])),
			Variant::NumberSequence(sequence) => return Some(sequence.keypoints.iter().map(|key| numbers(&[key.time, key.value, key.envelope])).collect()),
			Variant::ColorSequence(sequence) => return Some(sequence.keypoints.iter().map(|key| numbers(&[key.time, key.color.r, key.color.g, key.color.b])).collect()),
			_ => {}
		}
	}
	Some(match value {
		Variant::Bool(value) => json!(value),
		Variant::Float32(value) => json!(value),
		Variant::Float64(value) => json!(value),
		Variant::Int32(value) => json!(value),
		Variant::Int64(value) => json!(value),
		Variant::Enum(value) => json!(value.to_u32()),
		Variant::Color3(color) => json!([color.r, color.g, color.b]),
		Variant::Color3uint8(color) => json!([color.r as f32 / 255.0, color.g as f32 / 255.0, color.b as f32 / 255.0]),
		Variant::Vector3(vector) => json!([vector.x, vector.y, vector.z]),
		Variant::Vector2(vector) => json!([vector.x, vector.y]),
		Variant::UDim(udim) => json!([udim.scale, udim.offset]),
		Variant::UDim2(udim) => json!([udim.x.scale, udim.x.offset, udim.y.scale, udim.y.offset]),
		Variant::Rect(rect) => json!([rect.min.x, rect.min.y, rect.max.x, rect.max.y]),
		Variant::NumberRange(range) => json!([range.min, range.max]),
		Variant::NumberSequence(sequence) => json!(sequence.keypoints.iter().map(|key| [key.time, key.value, key.envelope]).collect::<Vec<_>>()),
		Variant::ColorSequence(sequence) => json!(sequence.keypoints.iter().map(|key| [key.time, key.color.r, key.color.g, key.color.b]).collect::<Vec<_>>()),
		Variant::CFrame(_) | Variant::OptionalCFrame(_) => cframe_json(props::cframe(instance, property)?),
		Variant::String(text) => json!(text),
		Variant::ContentId(id) => json!(id.as_str()),
		Variant::Content(content) => json!(content.as_uri().unwrap_or_default()),
		_ => return None,
	})
}

/// A playback value as the property then takes it: `{"add": x}` added to `current` (a number, or a
/// vector or colour component by component; a number adds to every component), `{"initial": true}`
/// its value in the file, anything else as it is. None when there is nothing to add to.
fn resolved_value(value: &serde_json::Value, current: Option<&serde_json::Value>, initial: Option<&serde_json::Value>) -> Option<serde_json::Value> {
	fn added(base: &serde_json::Value, add: &serde_json::Value) -> serde_json::Value {
		match (base, add) {
			(serde_json::Value::Number(a), serde_json::Value::Number(b)) => serde_json::json!(a.as_f64().unwrap_or_default() + b.as_f64().unwrap_or_default()),
			(serde_json::Value::Array(a), serde_json::Value::Array(b)) if a.len() == b.len() => serde_json::Value::Array(a.iter().zip(b).map(|(a, b)| added(a, b)).collect()),
			(serde_json::Value::Array(a), serde_json::Value::Number(_)) => serde_json::Value::Array(a.iter().map(|a| added(a, add)).collect()),
			_ => base.clone(),
		}
	}
	match value {
		serde_json::Value::Object(map) if map.get("initial").and_then(|flag| flag.as_bool()) == Some(true) => initial.cloned(),
		serde_json::Value::Object(map) if map.contains_key("add") => Some(added(current.or(initial)?, &map["add"])),
		other => Some(other.clone()),
	}
}

/// A TweenService tween's value `elapsed` seconds into one of its iterations from `from` (to `to`, and
/// back again within the iteration when it reverses), held at the iteration's end past it.
fn tweened(channel: &Channel, tween: &Tween, from: &serde_json::Value, elapsed: f32) -> serde_json::Value {
	let to = tween.to.as_ref().and_then(|to| resolved_value(to, Some(from), channel.initial.as_ref())).unwrap_or_else(|| from.clone());
	let duration = tween.duration.max(0.0);
	let cycle = tween_cycle(tween);
	if duration <= 0.0 || elapsed >= cycle {
		return channel.written(if tween.reverses { from.clone() } else { to });
	}
	let elapsed = elapsed.max(0.0);
	// reversing, time carries through the turn: the way back is the same curve traced backwards
	let progress = if elapsed <= duration { elapsed / duration } else { 2.0 - elapsed / duration };
	channel.interpolate(from, &to, ease(progress, Some(tween.easing.as_deref().unwrap_or("Quad")), Some(tween.direction.as_deref().unwrap_or("Out"))))
}

/// One iteration of a TweenService tween: its duration, twice that when it reverses.
fn tween_cycle(tween: &Tween) -> f32 {
	tween.duration.max(0.0) * if tween.reverses { 2.0 } else { 1.0 }
}

/// A TweenService tween as a Roblox client steps it, once a frame after the frame's scripts and before
/// its render (TweenService's clock is the frames' steps; a headless and a rendered client step it by
/// RenderStepped's deltaTime, 1/60 s each frame): in the frame it is played in it takes the property
/// from every tween before (they write no more) and takes its first step, so that frame draws it a
/// step in, from the value the property had then (that frame's sets before or after the Play
/// included); a delay counts those steps until they reach it, its last frame writing nothing and its
/// leftover dropped, and the playing steps start from that frame; an iteration ends at the first frame
/// its steps reach its length (twice that reversing, the turn's time carried), writing its end, and a
/// repeat starts again from the next frame, after the delay again when it has one, from the same start
/// value. A set is lost in a frame the tween writes (fixtures: notes/render.md "Playback").
struct Running {
	tween: std::sync::Arc<Tween>,
	/// The value it goes from, taken at its first playing step.
	from: Option<serde_json::Value>,
	/// Where the steps of the current phase are counted from: the frame before the one the tween was
	/// played in, the frame its delay ended in, or the frame its last iteration ended in.
	origin: f32,
	/// Counting its delay (no writes) rather than playing.
	delaying: bool,
	/// Iterations finished.
	done: i32,
}

/// One property of one instance over a playback: what sets and tweens it, in time order, or a
/// keyframe tween holding it at every moment.
#[doc(hidden)]
pub struct Channel {
	#[doc(hidden)]
	pub referent: Ref,
	/// One timeline under the public name, including writes under the file or legacy name.
	#[doc(hidden)]
	pub property: &'static str,
	/// The other name, set alike where the instance holds it.
	#[doc(hidden)]
	pub alias: Option<&'static str>,
	/// CharacterMesh's legacy name takes an int64 instead of a URI.
	#[doc(hidden)]
	pub integer_id: bool,
	/// The value in the file (or the class's default).
	#[doc(hidden)]
	pub initial: Option<serde_json::Value>,
	#[doc(hidden)]
	pub events: Vec<(f32, Event)>,
	#[doc(hidden)]
	pub keyframes: Option<std::sync::Arc<Tween>>,
	/// Pre-sorted and pre-resolved keyframe entries (populated in [`Channel::finalize`]).
	#[doc(hidden)]
	pub sorted_keyframes: Vec<Key<serde_json::Value>>,
	/// Precomputed state immediately after each event in `events` (populated in [`Channel::finalize`]),
	/// so [`Channel::at`] runs in O(log E) with bit-for-bit identical results.
	#[doc(hidden)]
	pub states: Vec<(f32, ChannelState)>,
	/// How many of `events` (sorted) `states` follow: a live scene's later events go on from there ([`live`])
	#[doc(hidden)]
	pub done: usize,
	/// Some of those is a tween's play
	#[doc(hidden)]
	pub tweens: bool,
}

#[doc(hidden)]
pub enum ChannelState {
	Value {
		json: Option<serde_json::Value>,
		/// Lazily converted primary property Variant (base document state is invariant across frames)
		primary: std::sync::OnceLock<Variant>,
		/// Lazily converted alias property Variant (`Some(None)` when instance lacks the alias property)
		alias: std::sync::OnceLock<Option<Variant>>,
	},
	/// A TweenService tween's iteration: its value `t - start` into it from `from` ([`tweened`]).
	Tween { start: f32, from: serde_json::Value, tween: std::sync::Arc<Tween> },
}

impl ChannelState {
	fn value(json: Option<serde_json::Value>) -> Self {
		Self::Value { json, primary: std::sync::OnceLock::new(), alias: std::sync::OnceLock::new() }
	}
}

#[doc(hidden)]
pub enum Event {
	/// The value from this time on (an action's `set` or `enabled`).
	Set(serde_json::Value),
	/// A TweenService tween starts.
	Tween(std::sync::Arc<Tween>),
}

/// Keep integer JSON exact even above f64's last consecutive integer. Recordings can also
/// spell an ID as a floating-point number.
fn character_mesh_id(value: &serde_json::Value) -> Option<i64> {
	value.as_i64().or_else(|| {
		let number = value.as_f64()?;
		let range = i64::MIN as f64..-(i64::MIN as f64);
		(value.is_f64() && range.contains(&number)).then_some(number as i64)
	})
}

impl Channel {
	/// Limit each written sample, leaving the tween's target alone. Later changes start from what was written.
	fn written(&self, value: serde_json::Value) -> serde_json::Value {
		if nonfinite::is_field_of_view(self.property)
			&& let Some(fov) = nonfinite::number(&value)
		{
			return nonfinite::json(nonfinite::instance_field_of_view(fov as f32) as f64);
		}
		value
	}

	/// Check the spelling used by the recording before the two names share one timeline.
	fn check_asset(&self, name: &str, value: &serde_json::Value) -> Result<()> {
		if self.integer_id && !value.is_object() {
			if self.alias == Some(name) && (character_mesh_id(value).is_none() || value.as_f64().is_some_and(|number| number.fract() != 0.0)) {
				bail!("playback: CharacterMesh.{name} takes an integer asset ID, got {}", shown(value));
			}
			if name == self.property && !value.is_string() {
				bail!("playback: CharacterMesh.{name} takes a content URI, got {}", shown(value));
			}
		}
		Ok(())
	}

	fn interpolate(&self, from: &serde_json::Value, to: &serde_json::Value, alpha: f32) -> serde_json::Value {
		// Asset IDs step like their URI aliases. Numeric interpolation invents IDs and rounds large keys.
		if self.integer_id {
			return if alpha < 1.0 { from.clone() } else { to.clone() };
		}
		self.written(lerp_value(from, to, alpha))
	}

	fn primary_variant(&self, value: &serde_json::Value, existing: Option<&Variant>) -> Result<Variant> {
		use rbx_dom_weak::types::Content;
		if !self.integer_id {
			return variant(value, existing);
		}
		if let Some(id) = character_mesh_id(value) {
			let content = if id > 0 { Content::from_uri(format!("rbxassetid://{id}")) } else { Content::none() };
			return Ok(Variant::Content(content));
		}
		variant(value, Some(&Variant::Content(Content::none())))
	}

	fn alias_variant(&self, value: &serde_json::Value, old: &Variant) -> Result<Variant> {
		if !self.integer_id {
			return variant(value, Some(old));
		}
		if let Some(id) = character_mesh_id(value) {
			return Ok(Variant::Int64(id));
		}
		// A URI without a numeric ID (including a clear) must not leave the old asset as a fallback.
		let uri = value.as_str().context("expected an asset ID or content URI")?;
		let id = match r_object_assets::ContentId::parse(uri) {
			Ok(r_object_assets::ContentId::Asset { id, .. }) => i64::try_from(id).unwrap_or_default(),
			_ => 0,
		};
		Ok(Variant::Int64(id))
	}

	#[doc(hidden)]
	pub fn finalize(&mut self, grid: &[f32]) {
		let initial = self.initial.as_ref();
		if let Some(tween) = &self.keyframes {
			let mut keys: Vec<&TweenKey> = tween.keys.iter().collect();
			keys.sort_by(|a, b| a.at.total_cmp(&b.at));
			self.sorted_keyframes = keys
				.into_iter()
				.map(|key| {
					let value = resolved_value(&key.value, initial, initial).unwrap_or_else(|| key.value.clone());
					(key.at, value, key.easing.clone(), key.direction.clone())
				})
				.collect();
			return;
		}
		// sets and plays in time order, an action's before a tween's at one time; the tweens stepped frame
		// by frame on the playback's grid as a Roblox client steps them ([`Running`])
		self.events.sort_by(|a, b| a.0.total_cmp(&b.0));
		let events = &self.events;
		let current = |value: &Option<serde_json::Value>| value.clone().or_else(|| self.initial.clone());
		let previous_frame = |t: f32| match grid.partition_point(|&frame| frame < t - KEY_SLACK) {
			0 => t - EMISSION_STEP,
			index => grid[index - 1],
		};
		let mut value: Option<serde_json::Value> = None;
		let mut running: Option<Running> = None;
		let mut states: Vec<(f32, ChannelState)> = Vec::with_capacity(events.len());
		let mut next = 0usize;
		let mut last: Option<f32> = None;
		loop {
			// the next frame: the next event's, or the next one of the grid while a tween runs
			let after = |t: f32| last.is_none_or(|last| t > last + 1e-6);
			let event_time = events.get(next).map(|(time, _)| *time);
			let time = if running.is_some() {
				let index = grid.partition_point(|&frame| last.is_some_and(|last| frame <= last + 1e-6));
				match (grid.get(index).copied(), event_time) {
					(Some(frame), Some(event)) if event < frame - 1e-6 && after(event) => event,
					(Some(frame), _) => frame,
					(None, Some(event)) => event,
					(None, None) => break,
				}
			} else {
				match event_time {
					Some(event) => event,
					None => break,
				}
			};
			last = Some(time);
			let first = next;
			while next < events.len() && events[next].0 <= time + 1e-6 {
				next += 1;
			}
			let here = &events[first..next];
			// a tween played in the frame takes the property from the one before before either steps: that
			// one writes no more (its value stays the last it wrote), and the frame's sets reach the new one
			if here.iter().any(|(_, event)| matches!(event, Event::Tween(_))) {
				running = None;
			}
			// a set is lost in a frame the running tween writes (its step comes after the frame's scripts)
			let writes = running.as_ref().is_some_and(|run| !run.delaying);
			for (_, event) in here {
				match event {
					Event::Set(set) => {
						if !writes {
							value = resolved_value(set, current(&value).as_ref(), initial).map(|v| self.written(v)).or(value);
						}
					}
					Event::Tween(tween) => running = Some(Running { tween: tween.clone(), from: None, origin: previous_frame(time), delaying: tween.delay > 0.0, done: 0 }),
				}
			}
			// the frame's tween step
			let mut piece = None;
			if let Some(run) = running.as_mut() {
				let tween = run.tween.clone();
				if run.delaying {
					// the delay ends in the frame its steps reach it, which writes nothing
					if time - run.origin >= tween.delay - FRAME_SLACK {
						run.delaying = false;
						run.origin = time;
						if run.from.is_none() {
							run.from = current(&value);
						}
					}
				} else {
					if run.from.is_none() {
						run.from = current(&value);
					}
					match run.from.clone() {
						// nothing to go from (a value r-object cannot read): the end at once
						None => {
							value = tween.to.as_ref().and_then(|to| resolved_value(to, None, initial)).map(|v| self.written(v));
							running = None;
						}
						Some(from) => {
							let elapsed = time - run.origin;
							let cycle = tween_cycle(&tween);
							if cycle <= 0.0 || elapsed >= cycle - FRAME_SLACK {
								// the iteration ends: its end value, then the next one from the next frame
								value = Some(tweened(self, &tween, &from, cycle));
								run.done += 1;
								if tween.repeat_count < 0 || run.done <= tween.repeat_count {
									run.origin = time;
									run.delaying = tween.delay > 0.0;
								} else {
									running = None;
								}
							} else {
								value = Some(tweened(self, &tween, &from, elapsed));
								piece = Some(ChannelState::Tween { start: run.origin, from, tween });
							}
						}
					}
				}
			}
			let state = piece.unwrap_or_else(|| ChannelState::value(value.clone()));
			// the same piece goes on: one state per change
			let same = match (states.last().map(|(_, state)| state), &state) {
				(Some(ChannelState::Value { json: a, .. }), ChannelState::Value { json: b, .. }) => a == b,
				(Some(ChannelState::Tween { start: a, tween: ta, .. }), ChannelState::Tween { start: b, tween: tb, .. }) => a.to_bits() == b.to_bits() && std::sync::Arc::ptr_eq(ta, tb),
				_ => false,
			};
			if !same {
				states.push((time, state));
			}
		}
		self.states = states;
		self.done = self.events.len();
		self.tweens = self.events.iter().any(|(_, event)| matches!(event, Event::Tween(_)));
	}

	/// The property at `t`; None while nothing has changed it.
	#[doc(hidden)]
	pub fn at(&self, t: f32) -> Option<serde_json::Value> {
		if self.keyframes.is_some() {
			return Some(match sample_keys(&self.sorted_keyframes, t, None)? {
				KeySample::Key(value) => self.written(value.clone()),
				KeySample::Between(a, b, alpha) => self.interpolate(a, b, alpha),
			});
		}
		let index = self.states.partition_point(|(time, _)| *time <= t + 1e-6);
		if index == 0 {
			return None;
		}
		match &self.states[index - 1].1 {
			ChannelState::Value { json, .. } => json.clone(),
			ChannelState::Tween { start, from, tween } => Some(tweened(self, tween, from, t - start)),
		}
	}

	/// Reads the part's size (the file's before its first write) at `t` without cloning `serde_json::Value` on the common
	/// non-tweened path.
	fn part_size_at(&self, t: f32) -> Option<Vec3> {
		let to_vec3 = |value: &serde_json::Value| -> Option<Vec3> {
			let values = value.as_array().filter(|values| values.len() == 3)?;
			Some(Vec3::new(values[0].as_f64().unwrap_or_default() as f32, values[1].as_f64().unwrap_or_default() as f32, values[2].as_f64().unwrap_or_default() as f32))
		};
		if self.keyframes.is_none() {
			let index = self.states.partition_point(|(time, _)| *time <= t + 1e-6);
			if index == 0 {
				return self.initial.as_ref().and_then(to_vec3);
			}
			if let ChannelState::Value { json, .. } = &self.states[index - 1].1 {
				return json.as_ref().or(self.initial.as_ref()).and_then(to_vec3);
			}
		}
		self.at(t).as_ref().and_then(to_vec3)
	}

	/// Reads a scalar property at `t` without cloning `serde_json::Value` on the common non-tweened path.
	#[doc(hidden)]
	pub fn at_f32(&self, t: f32) -> Option<f32> {
		if self.keyframes.is_none() {
			let index = self.states.partition_point(|(time, _)| *time <= t + 1e-6);
			if index == 0 {
				return None;
			}
			if let ChannelState::Value { json, .. } = &self.states[index - 1].1 {
				return json.as_ref().and_then(|v| v.as_f64()).map(|v| v as f32);
			}
		}
		self.at(t).and_then(|v| v.as_f64()).map(|v| v as f32)
	}
}

/// What an action or tween with `class` applies to: every instance of that class (or one inheriting
/// it) at or under each target; without one, the targets.
fn of_class(document: &Document, targets: Vec<Ref>, class: Option<&str>) -> Vec<Ref> {
	match class {
		None => targets,
		Some(class) => targets.into_iter().flat_map(|target| descendants(document, target)).filter(|&referent| document.dom.get_by_ref(referent).is_some_and(|instance| props::is_a(instance, class))).collect(),
	}
}


/// What draws nothing in the world but changes the Lighting it is in: post effects, a Sky, an
/// Atmosphere.
fn environment_class(class: &str) -> bool {
	matches!(class, "Sky" | "Atmosphere" | "BloomEffect" | "BlurEffect" | "ColorCorrectionEffect" | "ColorGradingEffect" | "DepthOfFieldEffect" | "SunRaysEffect")
}

/// An instance's dotted path from the file's root, for messages.
fn path_of(document: &Document, referent: Ref) -> String {
	let mut names = Vec::new();
	let mut current = referent;
	while let Some(instance) = document.dom.get_by_ref(current) {
		if current == document.dom.root_ref() {
			break;
		}
		names.push(instance.name.clone());
		current = instance.parent();
	}
	names.reverse();
	names.join(".")
}

/// The classes `enabled` turns on and off: effects, lights, Highlights, and post effects (with a Sky
/// and an Atmosphere, which a playback keeps out of the Lighting while their Enabled is false).
fn switchable(class: &str) -> bool {
	matches!(class, "ParticleEmitter" | "Trail" | "Beam" | "PointLight" | "SpotLight" | "SurfaceLight" | "Highlight" | "Fire" | "Smoke" | "Sparkles") || environment_class(class)
}

/// Whether an `enabled` action switches `instance` (`referent`, at or under one of its `targets`): what
/// is switchable, of its class if it names one. A Sky, an Atmosphere or a post effect only when its path
/// or class is named: under a broader path (`--disable ""`, bisecting a frame) it is the look the effects
/// play in, not one of them.
fn switches(action: &Action, instance: &Instance, referent: Ref, targets: &[Ref]) -> bool {
	let class = instance.class.as_str();
	switchable(class) && action.class.as_deref().is_none_or(|named| props::is_a(instance, named)) && (!environment_class(class) || action.class.is_some() || targets.contains(&referent))
}

/// The classes with a TimeScale (`timeScale` sets it).
fn timed(class: &str) -> bool {
	matches!(class, "ParticleEmitter" | "Fire" | "Smoke" | "Sparkles" | "Explosion")
}

/// How an `"emit"` mode plays a ParticleEmitter by its EmitCount, EmitDelay and EmitDuration
/// attributes, a convention effect scripts use (r-object's own reading of it, not measured in Studio).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByAttributes {
	/// `"attributes"`: EmitCount (5 without one) EmitDelay after the call (at once without one), and
	/// Enabled from the call until EmitDuration after it, 0 without one (an emitter enabled in the file
	/// is switched off at once too).
	Attributes,
	/// `"immediate"`: the same without the delay: EmitCount at once whatever its EmitDelay.
	Immediate,
	/// `"cutscene"`: cutscene timing: after EmitDelay, enabled for EmitDuration when it is above 0 (no burst), else EmitCount emitted
	/// (`ParticleEmitter:Emit`'s own 16 without one).
	Cutscene,
	/// `"delayed"`: r-object's rule before 2026-10-10, which the Studio timeline runs were captured with
	/// and still play (`studio::calibrate::timeline`'s runner): EmitCount (5 without one) after
	/// EmitDelay, and enabled from then for EmitDuration when it is above 0.
	Delayed,
}

impl ByAttributes {
	pub fn parse(mode: &str) -> Result<Self> {
		Ok(match mode {
			"attributes" => Self::Attributes,
			"immediate" => Self::Immediate,
			"cutscene" => Self::Cutscene,
			"delayed" => Self::Delayed,
			other => bail!("playback: emit {other:?} (a count, \"attributes\", \"immediate\", \"cutscene\" or \"delayed\")"),
		})
	}

	/// An emitter's events for an emit called at `at` (each at the first frame at or after its
	/// time, as a script's waits end).
	fn schedule(self, instance: &Instance, grid: &[f32], at: f32, timeline: &mut Timeline) {
		let delay = props::attribute_number(instance, "EmitDelay").unwrap_or(0.0).max(0.0);
		let duration = props::attribute_number(instance, "EmitDuration").unwrap_or(0.0).max(0.0);
		let count = |default: f32| props::attribute_number(instance, "EmitCount").unwrap_or(default).max(0.0).round() as u32;
		match self {
			// Enabled = true, then Enabled = false Duration later, both from the call
			Self::Attributes | Self::Immediate => {
				let burst = if self == Self::Attributes { at + delay } else { at };
				timeline.emits.push(Burst::at(quantize(grid, burst), count(5.0)));
				timeline.enabled.push((quantize(grid, at), true));
				timeline.enabled.push((quantize(grid, at + duration), false));
			}
			Self::Cutscene if duration > 0.0 => {
				timeline.enabled.push((quantize(grid, at + delay), true));
				timeline.enabled.push((quantize(grid, at + delay + duration), false));
			}
			Self::Cutscene => timeline.emits.push(Burst::at(quantize(grid, at + delay), count(16.0))),
			Self::Delayed => {
				let start = quantize(grid, at + delay);
				timeline.emits.push(Burst::at(start, count(5.0)));
				if duration > 0.0 {
					timeline.enabled.push((start, true));
					timeline.enabled.push((quantize(grid, at + delay + duration), false));
				}
			}
		}
	}
}

/// One burst of an emitter's playback: when and how many. It leaves from where the emitter's part or
/// attachment is at that time, the frame's particle step ([`Action::cframe`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc(hidden)]
pub struct Burst {
	#[doc(hidden)]
	pub at: f32,
	#[doc(hidden)]
	pub count: u32,
}

impl Burst {
	fn at(at: f32, count: u32) -> Self {
		Self { at, count }
	}
}

/// Precomputed piecewise-linear integral of a sorted `(time, scale)` step function from `start`.
/// Produces bit-for-bit identical `f32` results to [`Timeline::integral`] in O(log N) time.
#[derive(Clone, Debug, Default, PartialEq)]
#[doc(hidden)]
pub struct ScaleCurve {
	valid: bool,
	/// True when every active scale is non-negative (so the integral is non-decreasing in time).
	monotonic: bool,
	start: f32,
	initial_scale: f32,
	/// Active knots strictly after `start`: `(time, scale_after, cumulative_integral_at_time)`.
	knots: Vec<(f32, f32, f32)>,
}

impl ScaleCurve {
	#[doc(hidden)]
	pub fn from_scales(scales: &[(f32, f32)], start: f32) -> Self {
		let mut initial_scale = scales.first().map(|(_, scale)| *scale).unwrap_or(1.0);
		let mut monotonic = initial_scale >= 0.0;
		let mut knots = Vec::new();
		let mut total = 0.0f32;
		let mut previous = start;
		let mut scale = initial_scale;
		for &(time, next) in scales {
			if time <= start {
				scale = next;
				initial_scale = next;
				monotonic = next >= 0.0;
				continue;
			}
			total += (time - previous) * scale;
			knots.push((time, next, total));
			previous = time;
			scale = next;
			monotonic &= next >= 0.0;
		}
		Self { valid: true, monotonic, start, initial_scale, knots }
	}

	fn valid_for(&self, start: f32) -> bool {
		self.valid && self.start.to_bits() == start.to_bits()
	}

	/// Takes the curve on through `scales` appended to those it was made from, each after `start` and the last of them:
	/// the curve [`ScaleCurve::from_scales`] makes from them all, bit for bit (the same sums in the same order).
	fn extend(&mut self, scales: &[(f32, f32)]) {
		let (mut previous, mut scale, mut total) = match self.knots.last() {
			Some(&(time, scale, total)) => (time, scale, total),
			None => (self.start, self.initial_scale, 0.0f32),
		};
		for &(time, next) in scales {
			total += (time - previous) * scale;
			self.knots.push((time, next, total));
			previous = time;
			scale = next;
			self.monotonic &= next >= 0.0;
		}
	}

	#[doc(hidden)]
	pub fn at(&self, t: f32) -> f32 {
		if let Some(&(previous, scale, total)) = self.knots.last()
			&& previous < t
		{
			return total + (t - previous).max(0.0) * scale;
		}
		let index = self.knots.partition_point(|&(time, _, _)| time < t);
		if index == 0 {
			(t - self.start).max(0.0) * self.initial_scale
		} else {
			let (previous, scale, total) = self.knots[index - 1];
			total + (t - previous).max(0.0) * scale
		}
	}
}

/// What happens to one emitter or trail over the playback.
#[derive(Clone, Debug, Default, PartialEq)]
#[doc(hidden)]
pub struct Timeline {
	/// (time, enabled)
	#[doc(hidden)]
	pub enabled: Vec<(f32, bool)>,
	/// (time, TimeScale) for ageing: from the step of the frame it is set in
	#[doc(hidden)]
	pub time_scale: Vec<(f32, f32)>,
	/// (time, TimeScale) for spawning and dying: from the step after the frame it is set in
	#[doc(hidden)]
	pub spawn_scale: Vec<(f32, f32)>,
	#[doc(hidden)]
	pub emits: Vec<Burst>,
	#[doc(hidden)]
	pub clears: Vec<f32>,
	/// (time, offset) of each Beam:SetTextureOffset
	#[doc(hidden)]
	pub offsets: Vec<(f32, f32)>,
	#[doc(hidden)]
	pub time_curve: ScaleCurve,
	#[doc(hidden)]
	pub spawn_curve: ScaleCurve,
}

impl Timeline {
	/// The lengths of its lists of events: enabled, time_scale, spawn_scale, emits, clears, offsets.
	fn lens(&self) -> [usize; 6] {
		[self.enabled.len(), self.time_scale.len(), self.spawn_scale.len(), self.emits.len(), self.clears.len(), self.offsets.len()]
	}

	fn sorted(mut self, start: f32) -> Self {
		self.enabled.sort_by(|a, b| a.0.total_cmp(&b.0));
		self.time_scale.sort_by(|a, b| a.0.total_cmp(&b.0));
		self.spawn_scale.sort_by(|a, b| a.0.total_cmp(&b.0));
		self.emits.sort_by(|a, b| a.at.total_cmp(&b.at));
		self.clears.sort_by(f32::total_cmp);
		self.offsets.sort_by(|a, b| a.0.total_cmp(&b.0));
		self.time_curve = ScaleCurve::from_scales(&self.time_scale, start);
		self.spawn_curve = ScaleCurve::from_scales(&self.spawn_scale, start);
		self
	}

	#[doc(hidden)]
	pub fn with_curves(mut self, start: f32) -> Self {
		self.time_curve = ScaleCurve::from_scales(&self.time_scale, start);
		self.spawn_curve = ScaleCurve::from_scales(&self.spawn_scale, start);
		self
	}

	/// Whether [`Timeline::extend_masked`] can take this timeline, `base` [`masked`] by a view (its curves from
	/// `start`), on through the view's new turns: each after `start`, the turn before and every time the two
	/// timelines hold.
	#[doc(hidden)]
	pub fn masked_extends(&self, base: &Timeline, turns: &[(f32, f32)], start: f32) -> bool {
		let Some(&(first, _)) = turns.first() else {
			return false;
		};
		let before = |list: &[(f32, f32)]| list.last().is_none_or(|&(time, _)| time < first);
		first > start
			&& !self.time_scale.is_empty()
			&& !self.spawn_scale.is_empty()
			&& [&self.time_scale, &self.spawn_scale, &base.time_scale, &base.spawn_scale].into_iter().all(|list| before(list.as_slice()))
			&& turns.windows(2).all(|pair| pair[0].0 < pair[1].0)
			&& self.time_curve.valid_for(start)
			&& self.spawn_curve.valid_for(start)
	}

	/// This timeline, `base` [`masked`] by a view, taken on through the view's new turns `(from, seen)`
	/// ([`Timeline::masked_extends`]): what masking `base` by the whole view gives, bit for bit (each turn's scale its
	/// own `seen` times `base`'s, the curves summed on in the same order: [`ScaleCurve::extend`]), without going over
	/// the session again.
	#[doc(hidden)]
	pub fn extend_masked(&mut self, base: &Timeline, turns: &[(f32, f32)]) {
		let time_scale: Vec<(f32, f32)> = turns.iter().map(|&(from, seen)| (from, step_value(&base.time_scale, from) * seen)).collect();
		let spawn_scale: Vec<(f32, f32)> = turns.iter().map(|&(from, seen)| (from, step_value(&base.spawn_scale, from) * seen)).collect();
		self.time_curve.extend(&time_scale);
		self.spawn_curve.extend(&spawn_scale);
		self.time_scale.extend(time_scale);
		self.spawn_scale.extend(spawn_scale);
	}

	/// A corrected mount can change visibility for an interval already stepped. A
	/// turn at the last stepped frame affects only the next interval.
	fn same_clocks_before(&self, other: &Self, end: f32) -> bool {
		if std::ptr::eq(self, other) {
			return true;
		}
		let through = |scales: &[(f32, f32)]| scales.partition_point(|&(at, _)| at < end);
		let same = |a: &[(f32, f32)], b: &[(f32, f32)]| a[..through(a)] == b[..through(b)];
		same(&self.time_scale, &other.time_scale) && same(&self.spawn_scale, &other.spawn_scale)
	}

	#[doc(hidden)]
	pub fn enabled_at(&self, t: f32) -> bool {
		if let Some(&(last_t, on)) = self.enabled.last()
			&& last_t <= t + 1e-6
		{
			return on;
		}
		let index = self.enabled.partition_point(|(time, _)| *time <= t + 1e-6);
		index > 0 && self.enabled[index - 1].1
	}

	/// Earliest enable event `(time, true)` strictly after `t + 1e-6`, if any.
	fn next_enabled_after(&self, t: f32) -> Option<f32> {
		let index = self.enabled.partition_point(|(time, _)| *time <= t + 1e-6);
		self.enabled[index..].iter().find(|(_, on)| *on).map(|&(time, _)| time)
	}

	/// Forced switches ([`Action::force`], in time order) win: from the first on only they switch it,
	/// and its emits while forced off are dropped.
	fn force(&mut self, switches: &[(f32, bool)]) {
		let Some(&(first, _)) = switches.first() else {
			return;
		};
		self.enabled.retain(|(time, _)| *time < first - 1e-6);
		self.enabled.extend_from_slice(switches);
		let off = |t: f32| {
			let index = switches.partition_point(|(time, _)| *time <= t + 1e-6);
			index > 0 && !switches[index - 1].1
		};
		self.emits.retain(|burst| !off(burst.at));
	}

	/// Out of the world (`spans`: (time, in the world) from the start, [`world_spans`]) a Roblox client runs
	/// nothing of an emitter: taken out, its particles are gone and it emits no more; parented back in it
	/// starts as one switched on in that frame (its Rate counted from there), and an Emit made while it was
	/// out leaves then (`fixtures/playback-timing.luau` "parentout", a 0.747 client on its exact frame
	/// clock: a Rate 10 emitter switched on, parented out after 9 frames and in after 21 showed only the
	/// particle of its seventh frame back, as its switched-on twin's first; one under a Model parented out
	/// and back alike; three emitted 3 frames after it was parented out, back in 3 frames later, left in
	/// that frame). Trails, Beams and the legacy Fire, Smoke and Sparkles alike (`fixtures/playback-timing.luau`
	/// "parentout2", the same client and clock, three sessions; [`world_runs`]): a Trail taken out, or its
	/// part's Model, keeps nothing of what it left and starts afresh where it is back (one switched off and on
	/// keeps both pieces); a Beam's TextureSpeed scroll starts again at 0 back in, as a beam switched on does
	/// (0.387 of its length behind its twin's, which had scrolled for 334 frames: 0.398 by that); a Fire, a
	/// Smoke and a Sparkles parented out and back hold what their twins switched on that frame hold (light
	/// 471 / 97 / 261 against 453 / 96 / 254; on throughout 544 / 1,394 / 572). Studio recordings hide what
	/// is not there with Enabled, so this decides hand-written playbacks.
	fn in_world(mut self, spans: &[(f32, bool)]) -> Self {
		let world_at = |t: f32| {
			let index = spans.partition_point(|(time, _)| *time <= t + 1e-6);
			index == 0 || spans[index - 1].1
		};
		let mut times: Vec<f32> = self.enabled.iter().map(|&(time, _)| time).chain(spans.iter().map(|&(time, _)| time)).collect();
		times.sort_by(f32::total_cmp);
		times.dedup();
		let mut enabled = Vec::new();
		for time in times {
			let on = self.enabled_at(time) && world_at(time);
			if enabled.last().is_none_or(|&(_, last)| last != on) {
				enabled.push((time, on));
			}
		}
		self.enabled = enabled;
		// gone with what the frame it leaves in spawned: out of the world it takes no step (a clear keeps its
		// own frame's births)
		for pair in spans.windows(2) {
			if pair[0].1 && !pair[1].1 {
				self.clears.push(pair[1].0 + 1e-5);
			}
		}
		self.emits = std::mem::take(&mut self.emits)
			.into_iter()
			.filter_map(|burst| {
				if world_at(burst.at) {
					return Some(burst);
				}
				spans.iter().find(|&&(time, inside)| inside && time > burst.at + 1e-6).map(|&(time, _)| Burst::at(time, burst.count))
			})
			.collect();
		self
	}

	/// An Explosion goes off each time it enters the world, as when it is first parented there, and once
	/// for what went off with it in a frame (a Roblox client, 0.747 on its exact frame clock: Explosions
	/// parented out 6 frames after going off were gone in the next capture, and back in 14 and 54 frames
	/// later went off again, as one first parented in then did; `fixtures/playback-timing.luau`
	/// "parentout3"). Out of the world it is gone ([`Timeline::in_world`]).
	fn goes_off_entering(mut self, spans: &[(f32, bool)]) -> Self {
		for pair in spans.windows(2) {
			if !pair[0].1 && pair[1].1 && !self.emits.iter().any(|burst| (burst.at - pair[1].0).abs() < 1e-5) {
				self.emits.push(Burst::at(pair[1].0, 1));
			}
		}
		self
	}

	fn last_clear(&self, t: f32) -> Option<f32> {
		if let Some(&last) = self.clears.last()
			&& last <= t + 1e-6
		{
			return Some(last);
		}
		let index = self.clears.partition_point(|&time| time <= t + 1e-6);
		(index > 0).then(|| self.clears[index - 1])
	}

	/// Whether a Rate particle born in `frame` outlives a Clear in the frame `cleared`: one of a later frame does, and one of the
	/// same frame while the emitter is on at its end. A client 0.751 emitter at one particle a frame went on at one a frame from
	/// its Clear, and showed one more after it was switched off; switched off and cleared in one frame, in either order and from
	/// any of the frame's events, it showed none.
	fn outlives(&self, frame: f32, cleared: f32) -> bool {
		frame > cleared || frame == cleared && self.enabled_at(frame)
	}

	fn cleared_between(&self, previous: f32, frame: f32) -> bool {
		let Some(&last) = self.clears.last() else {
			return false;
		};
		if last <= previous {
			return false;
		}
		let index = self.clears.partition_point(|&clear| clear <= previous);
		self.clears.get(index).is_some_and(|&clear| clear <= frame + 1e-6)
	}

	/// Particle time at `t`: the integral of TimeScale from the start (TimeScale slows ageing and
	/// emission alike: notes/render.md "Particles").
	#[doc(hidden)]
	pub fn particle_time(&self, start: f32, t: f32) -> f32 {
		if self.time_curve.valid_for(start) {
			self.time_curve.at(t)
		} else {
			Self::integral(&self.time_scale, start, t)
		}
	}

	/// The spawning clock at `t`: as particle time, but a TimeScale set in a frame counts from the
	/// frame's next step.
	fn spawn_time(&self, start: f32, t: f32) -> f32 {
		if self.spawn_curve.valid_for(start) {
			self.spawn_curve.at(t)
		} else {
			Self::integral(&self.spawn_scale, start, t)
		}
	}

	#[doc(hidden)]
	pub fn integral(scales: &[(f32, f32)], start: f32, t: f32) -> f32 {
		let mut total = 0.0;
		let mut previous = start;
		let mut scale = scales.first().map(|(_, scale)| *scale).unwrap_or(1.0);
		for &(time, next) in scales {
			if time <= start {
				scale = next;
				continue;
			}
			if time >= t {
				break;
			}
			total += (time - previous) * scale;
			previous = time;
			scale = next;
		}
		total + (t - previous).max(0.0) * scale
	}
}

/// Two step functions of time multiplied (each as [`Timeline::integral`] reads one: a value from its
/// time on, the first one before it too).
#[doc(hidden)]
pub fn masked(scales: &[(f32, f32)], view: &[(f32, f32)]) -> Vec<(f32, f32)> {
	let mut times: Vec<f32> = scales.iter().chain(view).map(|&(time, _)| time).collect();
	times.sort_by(f32::total_cmp);
	times.dedup();
	times.into_iter().map(|t| (t, step_value(scales, t) * step_value(view, t))).collect()
}

/// A step function's value at `t` as [`masked`] reads one: from its time on, the first one before it too (1 where
/// there is none).
fn step_value(list: &[(f32, f32)], t: f32) -> f32 {
	match list.partition_point(|(time, _)| *time <= t) {
		0 => list.first().map_or(1.0, |&(_, value)| value),
		index => list[index - 1].1,
	}
}

/// What [`Resolved::apply_state`] changed in a document, to put back with [`Undo::restore`]: the
/// document then draws another moment without being read again (a video's frames).
#[derive(Default)]
pub struct Undo {
	changes: Vec<Was>,
	/// Each parent whose child list lost an instance, mapped once to its original child order before
	/// any reparenting in this frame (avoids O(N^2) order clones and O(N^3) restores when thousands
	/// of instances leave one container).
	parent_orders: std::collections::HashMap<Ref, Vec<Ref>>,
	/// First parent each reparented referent had before this frame, in first-seen order so restoring
	/// single-move batches preserves original child order on the first pass.
	reparented: Vec<(Ref, Ref)>,
	reparented_seen: std::collections::HashSet<Ref>,
}

/// One change [`Undo`] puts back.
enum Was {
	/// A property and what it held (None: unset).
	Property(Ref, rbx_dom_weak::Ustr, Option<Variant>),
	/// An instance's parent before this reparent.
	Parent(Ref, Ref),
}

impl Undo {
	/// What the state changed, in the order it changed it.
	pub fn changes(&self) -> impl Iterator<Item = Change> + '_ {
		self.changes.iter().map(|was| match was {
			Was::Property(referent, name, _) => Change::Property(*referent, *name),
			Was::Parent(referent, parent) => Change::Parent(*referent, *parent),
		})
	}

	/// Puts every change back as it was.
	pub fn restore(self, document: &mut Document) {
		for was in self.changes.into_iter().rev() {
			if let Was::Property(referent, name, old) = was
				&& let Some(instance) = document.dom.get_by_ref_mut(referent)
			{
				match old {
					Some(value) => {
						instance.properties.insert(name, value);
					}
					None => {
						instance.properties.remove(&name);
					}
				}
			}
		}
		// Restore reparented children in their original parent's saved child order first so bulk
		// restores append directly in original order (O(N)) even when detaches ran in reverse order.
		let mut original_parent: std::collections::HashMap<Ref, Ref, foldhash::fast::RandomState> =
			self.reparented.iter().copied().collect();
		for (parent, order) in &self.parent_orders {
			for &child in order {
				if original_parent.get(&child) == Some(parent) {
					document.dom.transfer_within(child, *parent);
					original_parent.remove(&child);
				}
			}
		}
		for (referent, parent) in self.reparented {
			if original_parent.remove(&referent).is_some() {
				document.dom.transfer_within(referent, parent);
			}
		}
		for (parent, order) in self.parent_orders {
			let prefix = match document.dom.get_by_ref(parent) {
				Some(instance) => {
					let current = instance.children();
					if current == order.as_slice() {
						continue;
					}
					current.iter().zip(&order).take_while(|(a, b)| a == b).count()
				}
				None => continue,
			};
			for child in &order[prefix..] {
				if document.dom.get_by_ref(*child).is_some_and(|instance| instance.parent() == parent) {
					document.dom.transfer_within(*child, parent);
				}
			}
		}
	}

	/// Sets a property of `referent`, keeping what it held.
	fn set(&mut self, document: &mut Document, referent: Ref, name: &str, value: Variant) {
		// a part moved or resized keeps the random draws of where it was loaded (Part::seed)
		if matches!(name, "CFrame" | "Size") {
			document.keep_seed(referent);
		}
		if let Some(instance) = document.dom.get_by_ref_mut(referent) {
			let name = rbx_dom_weak::ustr(name);
			if instance.properties.get(&name) == Some(&value) {
				return;
			}
			let old = instance.properties.insert(name, value);
			self.changes.push(Was::Property(referent, name, old));
		}
	}

	/// Parents `referent` to `parent` (none: out of the world), keeping where it was.
	#[doc(hidden)]
	pub fn reparent(&mut self, document: &mut Document, referent: Ref, parent: Ref) {
		let Some(old) = document.dom.get_by_ref(referent).map(|instance| instance.parent()) else {
			return;
		};
		if old == parent || (parent.is_some() && document.dom.get_by_ref(parent).is_none()) {
			return;
		}
		if old.is_some() {
			self.parent_orders.entry(old).or_insert_with(|| {
				document.dom.get_by_ref(old).map(|instance| instance.children().to_vec()).unwrap_or_default()
			});
		}
		if self.reparented_seen.insert(referent) {
			self.reparented.push((referent, old));
		}
		document.dom.transfer_within(referent, parent);
		self.changes.push(Was::Parent(referent, old));
	}
}

#[doc(hidden)]
pub mod live;
mod live_emitters;
pub(crate) use live::Changes;

/// A property's name for as long as the process runs: a resolution keys its channels by it without
/// borrowing the playback ([`Resolved`] outlives the playback's growth in a live scene).
fn interned(name: &str) -> &'static str {
	rbx_dom_weak::ustr(name).as_str()
}

/// A motion key as its track holds it: its moment, the target's world CFrame then, its easing.
fn track_key(motion: &Motion, rest: Affine3A, key: &MotionKey) -> Result<Key<Affine3A>> {
	let pose = if motion.relative { rest * affine(&key.cframe, Affine3A::IDENTITY)? } else { affine(&key.cframe, rest)? };
	Ok((key.at, pose, key.easing.clone(), key.direction.clone()))
}

/// An effect's timeline from the file's state, before the playback's events (None for what has none): an
/// emitter, trail or legacy effect enabled in the file runs from the start (the prewarm before it), at its TimeScale.
fn file_timeline(instance: &Instance, prewarm: f32) -> Option<Timeline> {
	let class = instance.class.as_str();
	if !matches!(class, "ParticleEmitter" | "Trail" | "Beam" | "Fire" | "Smoke" | "Sparkles" | "ForceField" | "Explosion") {
		return None;
	}
	let mut timeline = Timeline::default();
	// an Explosion is not switched on: it goes off (below); a ForceField's systems run on and it
	// shows while Visible, fading in when shown after the start ([`Resolved::forcefield_onset`])
	let on = match class {
		"Explosion" => false,
		"ForceField" => true,
		_ => props::bool(instance, "Enabled", true),
	};
	if on {
		timeline.enabled.push((-prewarm, true));
	}
	if timed(class) {
		timeline.time_scale.push((-prewarm, props::time_scale(instance)));
		timeline.spawn_scale.push((-prewarm, props::time_scale(instance)));
	}
	Some(timeline)
}

/// The effects a playback takes out of the world and back, by instance: their timeline before that, and when each is in the world
type OutOfWorld = std::collections::HashMap<Ref, (Timeline, Vec<(f32, bool)>)>;
/// A reference property's keys: the instance, the property and each key's moment and referent
type RefKeys = (Ref, &'static str, Vec<(f32, Ref)>);

/// Where an action's effect events go: each effect's timeline, or, for an effect the playback takes out of the world
/// and back, the timeline before that (`raw`, a live scene's: [`Resolved::out_of_world`]); each one given events is
/// noted in `touched` with its lists' lengths before ([`Timeline::lens`]). `bursts` counts what these actions emit from an
/// emitter in one frame ([`MOST_EMITTED`]).
struct TimelineSink<'m> {
	timelines: &'m mut std::collections::HashMap<Ref, Timeline>,
	raw: Option<&'m mut OutOfWorld>,
	touched: Option<&'m mut std::collections::HashMap<Ref, [usize; 6]>>,
	bursts: std::collections::HashMap<(Ref, u32), u64>,
}

/// The most particles a playback may emit from one emitter in one frame. This is r-object's own limit and says nothing of
/// Roblox's: a burst's particles have 20 bits of the random stream's number, so with more they would share their
/// streams with the next burst's, and each takes memory as long as the emitter's history is kept.
const MOST_EMITTED: u64 = 1 << 20;

impl TimelineSink<'_> {
	/// Counts a burst of `referent`'s, and refuses one past [`MOST_EMITTED`] in its frame
	fn count(&mut self, document: &Document, referent: Ref, burst: Burst) -> Result<()> {
		let emitted = self.bursts.entry((referent, burst.at.to_bits())).or_default();
		*emitted += u64::from(burst.count);
		if *emitted > MOST_EMITTED {
			bail!("playback: {} is to emit {emitted} particles in the frame at {} s: r-object takes at most {MOST_EMITTED} from an emitter in one frame", path_of(document, referent), burst.at);
		}
		Ok(())
	}

	fn get(&mut self, referent: Ref) -> Option<&mut Timeline> {
		let raw = self.raw.as_deref().is_some_and(|raw| raw.contains_key(&referent));
		let timeline = if raw { self.raw.as_deref_mut().and_then(|map| map.get_mut(&referent)).map(|(timeline, _)| timeline) } else { self.timelines.get_mut(&referent) }?;
		if let Some(touched) = self.touched.as_deref_mut() {
			touched.entry(referent).or_insert_with(|| timeline.lens());
		}
		Some(timeline)
	}
}

/// The instances at or under `target` an action reaches: all of them, or, for an action given again to instances that
/// came later (a live scene's: [`live`]), those (each at or under it).
fn reached<'r>(document: &Document, target: Ref, reach: Option<&'r [Ref]>) -> std::borrow::Cow<'r, [Ref]> {
	match reach {
		Some(reach) => std::borrow::Cow::Borrowed(reach),
		None => std::borrow::Cow::Owned(descendants(document, target)),
	}
}

/// What an action's `set` and `parent` apply to of its `targets` ([`of_class`]): for an action given again to instances that
/// came later, those of its class, and none without a class (a target itself is never one of them).
fn set_on(action: &Action, document: &Document, targets: Vec<Ref>, reach: Option<&[Ref]>) -> Vec<Ref> {
	match (reach, action.class.as_deref()) {
		(None, class) => of_class(document, targets, class),
		(Some(_), None) => Vec::new(),
		(Some(reach), Some(class)) => reach.iter().copied().filter(|&referent| document.dom.get_by_ref(referent).is_some_and(|instance| props::is_a(instance, class))).collect(),
	}
}

/// What an action does to the effects at or under its target: their switches, TimeScales, bursts and clears (to those
/// of `reach` only when it is given: [`reached`]).
fn effect_events(action: &Action, document: &Document, paths: &Paths<'_>, grid: &[f32], sink: &mut TimelineSink<'_>, reach: Option<&[Ref]>) -> Result<()> {
	let at = quantize(grid, action.at);
	let by_attributes = match &action.emit {
		Some(Emit::Mode(mode)) => Some(ByAttributes::parse(mode)?),
		_ => None,
	};
	// an emit's `cframe` and `partSize` (where a recording saw the emitter at the call) are checked but
	// not used: a Roblox client spawns an Emit's particles at its next particle step, from where the
	// emitter is then ([`Action::cframe`])
	match &action.cframe {
		Some(_) if !matches!(action.emit, Some(Emit::Count(_))) => bail!("playback: {}: a cframe goes with an emit count", action.target),
		Some(components) if components.len() != 12 => bail!("playback: {}: an emit's cframe has 12 numbers, not {}", action.target, components.len()),
		_ => {}
	}
	// a script's `effect.Enabled = false` or `effect.TimeScale = 0`: the target's own (or, with a class, every such effect's
	// at or under it), as [`StateEvents::add`] sets them
	let set_enabled = action.set.get("Enabled").and_then(|value| value.as_bool());
	let set_scale = action.set.get("TimeScale").and_then(|value| value.as_f64()).map(|scale| (scale as f32).clamp(0.0, 1.0));
	if set_enabled.is_some() || set_scale.is_some() {
		for referent in set_on(action, document, paths.get(&action.target)?, reach) {
			let Some(instance) = document.dom.get_by_ref(referent) else {
				continue;
			};
			let class = instance.class.as_str();
			let (enabled, scale) = (set_enabled.filter(|_| switchable(class)), set_scale.filter(|_| timed(class)));
			if enabled.is_none() && scale.is_none() {
				continue;
			}
			let Some(timeline) = sink.get(referent) else {
				continue;
			};
			timeline.enabled.extend(enabled.map(|enabled| (at, enabled)));
			if let Some(scale) = scale {
				timeline.time_scale.push((quantize_step(grid, action.at), scale));
				timeline.spawn_scale.push((at, scale));
			}
		}
	}
	// What only sets or parents touches no effect timeline otherwise; skip the path lookup and subtree walk.
	if action.enabled.is_none() && action.time_scale.is_none() && action.emit.is_none() && action.texture_offset.is_none() && !action.clear {
		return Ok(());
	}
	for target in paths.get(&action.target)? {
		for &referent in reached(document, target, reach).iter() {
			let Some(instance) = document.dom.get_by_ref(referent) else {
				continue;
			};
			if action.class.as_deref().is_some_and(|class| !props::is_a(instance, class)) {
				continue;
			}
			let class = instance.class.as_str();
			let does_enabled = action.enabled.is_some() && switchable(class);
			let does_scale = action.time_scale.is_some() && timed(class);
			let does_emit = (class == "Explosion" && action.emit.is_some())
				|| (class == "ParticleEmitter" && (matches!(action.emit, Some(Emit::Count(_))) || by_attributes.is_some()));
			let does_offset = action.texture_offset.is_some() && class == "Beam";
			if !does_enabled && !does_scale && !does_emit && !does_offset && !action.clear {
				continue;
			}
			let Some(timeline) = sink.get(referent) else {
				continue;
			};
			let emitted_before = timeline.emits.len();
			if let Some(enabled) = action.enabled
				&& does_enabled
			{
				timeline.enabled.push((at, enabled));
			}
			if let Some(scale) = action.time_scale
				&& does_scale
			{
				let scale = scale.clamp(0.0, 1.0);
				timeline.time_scale.push((quantize_step(grid, action.at), scale));
				timeline.spawn_scale.push((at, scale));
			}
			// an Explosion goes off at each emit (a copy of it parented then)
			if class == "Explosion" && action.emit.is_some() {
				timeline.emits.push(Burst::at(at, 1));
			}
			if class == "ParticleEmitter" {
				match (&action.emit, by_attributes) {
					(Some(Emit::Count(count)), _) => timeline.emits.push(Burst::at(at, *count)),
					(_, Some(by_attributes)) => by_attributes.schedule(instance, grid, action.at, timeline),
					_ => {}
				}
			}
			if action.clear {
				// what the frame's earlier actions emitted is among the "existing particles that have been emitted" and goes with
				// the rest; what this action or a later one of the frame emits stays (the burst itself is kept, so later ones are unchanged)
				for burst in timeline.emits[..emitted_before].iter_mut().filter(|burst| (burst.at - at).abs() < 1e-6) {
					burst.count = 0;
				}
				timeline.clears.push(at);
			}
			if let Some(offset) = action.texture_offset
				&& does_offset
			{
				timeline.offsets.push((at, offset));
			}
			let emitted = timeline.emits.get(emitted_before).copied();
			if action.clear {
				sink.bursts.remove(&(referent, at.to_bits()));
			}
			if let Some(burst) = emitted {
				sink.count(document, referent, burst)?;
			}
		}
	}
	Ok(())
}

/// Every property set or switched and every instance parented elsewhere or given another reference, their events in
/// the actions' order (sorted by time after: [`Channel::finalize`]).
#[derive(Default)]
#[doc(hidden)]
pub struct StateEvents {
	#[doc(hidden)]
	pub channels: Vec<Channel>,
	known: std::collections::HashMap<(Ref, &'static str), usize>,
	parents: Vec<(Ref, Vec<(f32, Ref)>)>,
	parent_by_ref: std::collections::HashMap<Ref, usize>,
	refs: Vec<RefKeys>,
	ref_by_key: std::collections::HashMap<(Ref, &'static str), usize>,
}

/// What [`StateEvents::add`] gave events (a live scene's take: [`live`]), each once or more.
#[derive(Default)]
#[doc(hidden)]
pub struct StateTouched {
	channels: Vec<usize>,
	parents: Vec<usize>,
	refs: Vec<usize>,
}

impl StateEvents {
	/// The channel of a property of an instance, made when there is none.
	fn channel(&mut self, document: &Document, referent: Ref, property: &str) -> usize {
		let instance = document.dom.get_by_ref(referent);
		let names = instance.and_then(|instance| match property {
			"MaterialVariant" | "MaterialVariantSerialized" if props::is_a(instance, "BasePart") => Some(("MaterialVariant", "MaterialVariantSerialized")),
			"Use2022Materials" | "Use2022MaterialsXml" if instance.class == "MaterialService" => Some(("Use2022Materials", "Use2022MaterialsXml")),
			_ => super::load::content_names(instance.class.as_str(), property).map(|names| (names.content, names.legacy)),
		});
		let (property, alias) = match names {
			Some((name, other)) => (name, Some(other)),
			None => (interned(property), None),
		};
		let channels = &mut self.channels;
		*self.known.entry((referent, property)).or_insert_with(|| {
			// Restore what the file draws even when only the serialized property has a value.
			let initial = instance.and_then(|instance| match alias {
				Some("MaterialVariantSerialized") => Some(serde_json::json!(super::extract::material_variant_name(instance))),
				Some("Use2022MaterialsXml") => Some(serde_json::json!(super::extract::uses_2022(instance))),
				_ => authored(instance, property),
			});
			let integer_id = alias.is_some() && instance.is_some_and(|instance| instance.class == "CharacterMesh");
			channels.push(Channel {
				referent,
				property,
				alias,
				integer_id,
				initial,
				events: Vec::new(),
				keyframes: None,
				sorted_keyframes: Vec::new(),
				states: Vec::new(),
				done: 0,
				tweens: false,
			});
			channels.len() - 1
		})
	}

	/// An action's sets, switches, new parents and references (to those of `reach` only when it is given: [`reached`]).
	#[doc(hidden)]
	pub fn add(&mut self, action: &Action, document: &Document, paths: &Paths<'_>, grid: &[f32], reach: Option<&[Ref]>, mut touched: Option<&mut StateTouched>) -> Result<()> {
		let at = quantize(grid, action.at);
		let mut targets = paths.get(&action.target)?;
		let own = if action.set.is_empty() && action.parent.is_none() {
			Vec::new()
		} else {
			set_on(action, document, if action.enabled.is_none() { std::mem::take(&mut targets) } else { targets.clone() }, reach)
		};
		for &referent in &own {
			for (name, value) in &action.set {
				// an instance reference names an instance by its path (null: none), as a beam is given
				// its attachments after it appeared
				if document.dom.get_by_ref(referent).is_some_and(|instance| props::is_reference(instance, name)) {
					let named = match value {
						serde_json::Value::Null => Ref::none(),
						serde_json::Value::String(path) if path.trim().is_empty() || path.trim() == "nil" => Ref::none(),
						serde_json::Value::String(path) => paths.get(path)?.first().copied().with_context(|| format!("playback: {}.{name}: no instance {path:?}", path_of(document, referent)))?,
						other => bail!("playback: {}.{name} is an instance reference: the path of the instance it names, or null for none, not {}", path_of(document, referent), shown(other)),
					};
					let name = interned(name);
					let refs = &mut self.refs;
					let idx = *self.ref_by_key.entry((referent, name)).or_insert_with(|| {
						refs.push((referent, name, Vec::new()));
						refs.len() - 1
					});
					refs[idx].2.push((at, named));
					if let Some(touched) = touched.as_deref_mut() {
						touched.refs.push(idx);
					}
					continue;
				}
				let Some(value) = nonfinite::taken(document.dom.get_by_ref(referent), name, value) else {
					continue;
				};
				let index = self.channel(document, referent, name);
				self.channels[index].check_asset(name, &value)?;
				self.channels[index].events.push((at, Event::Set(value)));
				if let Some(touched) = touched.as_deref_mut() {
					touched.channels.push(index);
				}
			}
		}
		if let Some(path) = &action.parent {
			let parent = paths.parent(path)?;
			for &referent in &own {
				if parent.is_some() && descendants(document, referent).contains(&parent) {
					bail!("playback: {} cannot go under {path:?}, which is in it", path_of(document, referent));
				}
				let parents = &mut self.parents;
				let idx = *self.parent_by_ref.entry(referent).or_insert_with(|| {
					parents.push((referent, Vec::new()));
					parents.len() - 1
				});
				parents[idx].1.push((at, parent));
				if let Some(touched) = touched.as_deref_mut() {
					touched.parents.push(idx);
				}
			}
		}
		if let Some(enabled) = action.enabled {
			for &target in &targets {
				for &referent in reached(document, target, reach).iter() {
					if document.dom.get_by_ref(referent).is_some_and(|instance| switches(action, instance, referent, &targets)) {
						let index = self.channel(document, referent, "Enabled");
						self.channels[index].events.push((at, Event::Set(serde_json::Value::Bool(enabled))));
						if let Some(touched) = touched.as_deref_mut() {
							touched.channels.push(index);
						}
					}
				}
			}
		}
		Ok(())
	}
}

/// What a [`Resolved`] reads of the playback it was resolved from, its own copy.
#[derive(Clone, Debug, Default)]
struct Settings {
	prewarm: f32,
	viewer: Vec<ViewerKey>,
	trail_eye: Option<[f32; 3]>,
	device: Option<String>,
	frames: Option<Vec<f32>>,
	/// Whether it has an action or a tween (events the grid times)
	events: bool,
	/// The latest of its actions' and tweens' moments, ten seconds on ([`Playback::latest`]); None without any
	events_latest: Option<f32>,
}

impl Settings {
	fn of(playback: &Playback) -> Self {
		let ats = playback.actions.iter().map(|action| action.at).chain(playback.tweens.iter().map(|tween| tween.at));
		let events_latest = ats.map(|at| at + 10.0).reduce(f32::max);
		Self {
			prewarm: playback.prewarm,
			viewer: playback.viewer.clone(),
			trail_eye: playback.trail_eye,
			device: playback.device.clone(),
			frames: playback.frames.clone(),
			events: !playback.actions.is_empty() || !playback.tweens.is_empty(),
			events_latest,
		}
	}

	/// [`Playback::latest`]
	fn latest(&self, time: f32) -> f32 {
		match self.events_latest {
			Some(latest) => time.max(latest),
			None => time,
		}
	}
}

/// Per-frame timing and substep counts from [`Resolved::apply_history_timed`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HistoryStats {
	pub particle_ms: f64,
	pub particle_substeps: u64,
	/// Before the particles (the trails and what comes first), and after them (beams, Roblox's own GUI)
	pub before_ms: f64,
	pub after_ms: f64,
	/// A live scene's emitters that went on from the frame before ([`live_emitters`])
	pub emitters_kept: u64,
}

/// A playback ready to apply to one document: targets resolved, events at their frames. Only the
/// moment drawn and the frames up to it depend on the time: [`Resolved::at`] moves it to another
/// moment of the same document (a clip's frames), which resolving again gave exactly (a barrage
/// recording's 6,021 actions took 42 ms a frame to resolve).
pub struct Resolved<'a> {
	/// What it reads of the playback it was resolved from: its own copy, which a live scene extends frame by frame
	playback: Settings,
	/// The moment drawn, seconds after the start
	time: f32,
	/// Every frame up to `latest`: the times events wait for
	grid: Vec<f32>,
	/// The last time `grid` covers: ten seconds past the last event, or the moment drawn after that
	latest: f32,
	tracks: Vec<Track>,
	/// The tracks each of the playback's motions made, in its order (a live scene adds keys to them: [`live`])
	motion_tracks: Vec<std::ops::Range<usize>>,
	/// First index in `tracks` for each track target referent, for O(1) lookup.
	track_by_ref: std::collections::HashMap<Ref, usize>,
	/// Per instance, the nearest moving target at or above it (index into `tracks`).
	moving: parking_lot::RwLock<std::collections::HashMap<Ref, Option<usize>>>,
	/// What `moving` holds before a moment's own lookups, kept apart (a live scene's: [`live`]); empty otherwise.
	moving_base: std::collections::HashMap<Ref, Option<usize>>,
	/// What the tracks move, found at the first moment's state (every moment starts from the file's:
	/// [`Undo::restore`]), so later moments need not walk the document again, and `moving` as that walk
	/// left it (what a moment's history then reads, as when each moment walked)
	movers: std::sync::OnceLock<Movers>,
	#[doc(hidden)]
	pub timelines: std::collections::HashMap<Ref, Timeline>,
	/// Original seeds for emitters affected by parent actions.
	emitter_seeds: std::collections::HashMap<Ref, u64>,
	/// The effects the playback takes out of the world and back: their timelines before that, and when each is in the
	/// world ([`Timeline::in_world`])
	out_of_world: OutOfWorld,
	frames: Vec<f32>,
	/// Every property set, switched or tweened.
	channels: Vec<Channel>,
	/// Index in `channels` by `(referent, property)` for O(1) lookup.
	channel_by_key: std::collections::HashMap<(Ref, &'static str), usize>,
	/// Every instance parented elsewhere: (time, parent; none out of the world), in time order.
	parents: Vec<(Ref, Vec<(f32, Ref)>)>,
	/// Index in `parents` by moved referent for O(1) lookup.
	parent_by_ref: std::collections::HashMap<Ref, usize>,
	/// Every instance reference set (a beam given its attachments after it appeared): (instance,
	/// property, (time, the instance it names; none for null) in time order).
	refs: Vec<RefKeys>,
	ref_by_key: std::collections::HashMap<(Ref, &'static str), usize>,
	/// Only implicit model pivots need their possible part contributors.
	birth_boxes: parking_lot::Mutex<std::collections::HashMap<Ref, std::sync::Arc<BirthBox>>>,
	birth_children: std::sync::OnceLock<std::collections::HashMap<Ref, Vec<Ref>>>,
	/// Where the file has each of `parents`' instances, and what it has each of `refs`' references name.
	homes: Vec<Ref>,
	named: Vec<Ref>,
	/// The forced switches of every instance they reach ([`Action::force`]): (time, on), in time order.
	forced: std::collections::HashMap<Ref, Vec<(f32, bool)>>,
	/// Each Rate emitter's monotonic accumulator and live-birth ring through the last grid frame
	/// drawn ([`Resolved::apply_history_timed`]), by its instance and which of its systems it is
	/// ([`system_key`]).
	scans: parking_lot::Mutex<std::collections::HashMap<(Ref, u64), RateScan>>,
	/// Each Trail's incremental grid scan up to the last frame drawn, so later moments append new
	/// grid points instead of replaying from `t = 0`.
	#[doc(hidden)]
	pub trails: parking_lot::Mutex<std::collections::HashMap<Ref, TrailScan>>,
	/// Each Beam's incremental grid scroll offset up to the last frame drawn.
	beams: parking_lot::Mutex<std::collections::HashMap<Ref, BeamScan>>,
	/// Scroll through the frames a live recording has forgotten. A correction replays only the retained suffix.
	beam_prefixes: std::collections::HashMap<Ref, BeamScan>,
	/// Each emitter's viewer-masked timeline (with precomputed [`ScaleCurve`]s) over the grid
	/// ([`Resolved::watched_timeline`]), worked out once per grid.
	views: parking_lot::Mutex<std::collections::HashMap<(Ref, u64), std::sync::Arc<Timeline>>>,
	/// What Roblox's own GUI is read from over the recording, with the local player and the stats it was read
	/// for ([`Resolved::chrome_track`]).
	chrome: parking_lot::Mutex<Option<(ChromePlaces, std::sync::Arc<super::chrome::Track>)>>,
	/// What a live scene keeps from frame to frame beside ([`live`])
	live: Option<Box<live::Extra>>,
	/// The history's fast forms ([`history_fast`]), a live scene's only ([`Self::for_live`]); off, it works out every
	/// moment as before them
	fast: bool,
	#[doc(hidden)]
	pub trail_full_scans: std::sync::atomic::AtomicUsize,
	#[doc(hidden)]
	pub trail_frames_scanned: std::sync::atomic::AtomicUsize,
	/// (made from the playback; it reads nothing of it after: [`Settings`])
	_playback: std::marker::PhantomData<&'a Playback>,
}

/// The local player and its stats.
type ChromePlaces = (Option<Ref>, Vec<Ref>);

struct BirthBox {
	fixed: super::beams::PartsBox,
	/// Parts with a varying pose, size or ancestor, and whether to check membership.
	parts: Vec<(Ref, bool)>,
}

#[derive(Default)]
struct Movers {
	list: Vec<Mover>,
	at_rest: std::collections::HashMap<Ref, Option<usize>>,
	/// Exact time-invariant `tracks[index].rest.inverse() * part_rest` for moving parts carried by
	/// an ancestor track (`tracks[index].referent != part`), captured once on the rest document.
	part_in_track: std::collections::HashMap<Ref, (usize, Affine3A)>,
	/// A carried pivot cannot be recovered from today's pose after a large translation.
	model_rest: std::collections::HashMap<Ref, Affine3A>,
}

impl Movers {
	fn add(&mut self, r: &Resolved<'_>, file: &Document, instance: &Instance) {
		let referent = instance.referent();
		if props::is_a(instance, "BasePart") {
			if let Some(index) = r.track_of(file, referent) {
				self.list.push(Mover::Part(referent, index));
				if r.tracks[index].referent != referent && let Some(rest) = props::cframe(instance, "CFrame") {
					self.part_in_track.insert(referent, (index, r.tracks[index].rest.inverse() * rest));
				}
			}
		} else if props::is_a(instance, "Model") && let Some(index) = r.track_of(file, referent) {
			self.list.push(Mover::Model(referent, index));
			if r.tracks[index].referent != referent && let Some(rest) = props::cframe(instance, "WorldPivotData") {
				self.model_rest.insert(referent, rest);
			}
		}
	}
}

/// Parts and model pivots move before local property overrides. World-keyed attachments follow afterwards.
#[derive(Clone, Copy)]
enum Mover {
	Part(Ref, usize),
	Model(Ref, usize),
}

/// Whether a live scene's history takes its fast forms ([`Resolved::for_live`]); `R_OBJECT_LIVE_HISTORY_FAST=0` puts back the
/// forms before them exactly. A scene drawn once (`r-object render`, `r-object video`) never takes them. On, a live scene works out
/// each emitter's history from the frame before where it is worked out the same way each frame
/// ([`live_emitters::LiveEmitters`]), and each trail's and beam's from theirs; what it hands the draw is what the forms
/// before hand it, bit for bit. An emitter on a moving part goes on too, its births' places worked out again each frame: its
/// particles start at the track's pose at their frame times the pose's inverse at the moment drawn times the emitter's frame
/// drawn, which differs by a last bit from moment to moment. (Its exact place on the track, as a trail's attachment's
/// is, held from frame to frame but drew a few pixels a level apart in `r-object video`.) Its births keep the particles it
/// draws none of, as before: they take room under the 4,096 a Rate's births fill.
#[doc(hidden)]
pub fn history_fast() -> bool {
	static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*FAST.get_or_init(|| !std::env::var("R_OBJECT_LIVE_HISTORY_FAST").is_ok_and(|value| value.trim() == "0"))
}

/// Whether a beam scrolls at its TextureSpeed as the file has it until a playback first changes it, keeping the scroll
/// built up when it drops to 0 (unless `R_OBJECT_BEAM_SCROLL_KEPT=0`: at the speed it has at the moment drawn all along, as
/// before, so a beam held at 0 drew unscrolled). [`Resolved::beam_scroll`]
fn beam_scroll_kept() -> bool {
	static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*ON.get_or_init(|| !std::env::var("R_OBJECT_BEAM_SCROLL_KEPT").is_ok_and(|value| value.trim() == "0"))
}

/// One birth recorded by [`RateScan`] so forward steps materialize still-living particles without
/// re-scanning already-processed grid frames.
#[derive(Clone, Copy)]
struct RateBirth {
	frame: f32,
	pt: f32,
	cur_s: f32,
	stream: u64,
}

/// An emitter's Rate accumulator after frame `index - 1` of the grid, made at the moment `time` for
/// this `rate` and longest lifetime. With non-negative `TimeScale`, births already expired at `time`
/// stay expired at every later moment, so forward steps drop expired entries from `live` and advance
/// only across newly-reached grid frames `index..frames.len()`.
#[derive(Clone)]
struct RateScan {
	/// The previous view while a scan travels between resolutions or has no live slot.
	mask: Option<std::sync::Arc<Timeline>>,
	/// The Rate spawns before each burst (in the timeline's emits' order) the scan has passed.
	burst_rates: Vec<u64>,
	time: f32,
	rate: f32,
	longest: f32,
	index: usize,
	accumulated: f64,
	deferred: f64,
	on: bool,
	previous: Option<f32>,
	stream: u64,
	live: std::collections::VecDeque<RateBirth>,
	capped: bool,
}

impl RateScan {
	/// A scan from the grid's first frame.
	fn new(time: f32, rate: f32, longest: f32) -> Self {
		Self {
			mask: None,
			burst_rates: Vec::new(), time, rate, longest, index: 0, accumulated: 0.0, deferred: 0.0, on: false,
			previous: None, stream: 0, live: std::collections::VecDeque::new(), capped: false,
		}
	}

	/// Steps Rate's accumulator through `frames` from `index` on (the playback's frames through the moment drawn; module
	/// docs of [`Resolved::emitter_history`]'s Rate). The births already dead at `now` leave the live ring first; a
	/// `monotonic` clock's births go into it, the others to `direct` (frame, particle time, spawn time, stream). The
	/// substeps taken.
	#[allow(clippy::too_many_arguments)]
	fn step(&mut self, frames: &[f32], timeline: &Timeline, start: f32, now: f32, cleared: f32, longest: f32, rate: f64, monotonic: bool, mut direct: impl FnMut(f32, f32, f32, u64)) -> u64 {
		while self.live.front().is_some_and(|birth| !timeline.outlives(birth.frame, cleared) || (now - birth.pt).max(0.0) > longest) {
			self.live.pop_front();
		}
		self.capped = false;
		let mut previous_spawn = self.previous.map(|prev| timeline.spawn_time(start, prev));
		let mut substeps = 0u64;
		let frame_count = frames.len();
		let mut index = self.index;
		while index < frame_count {
			let frame = frames[index];
			while self.burst_rates.len() < timeline.emits.len() && timeline.emits[self.burst_rates.len()].at <= frame + 1e-6 {
				self.burst_rates.push(self.stream);
			}
			let enabled = timeline.enabled_at(frame);
			// Contiguous disabled span: neither `on` nor `enabled` produces births or mutates
			// accumulator state; jump straight to the next enable event while keeping the exact
			// `previous` frame needed for its `deferred` head start.
			if !self.on && !enabled {
				match timeline.next_enabled_after(frame) {
					Some(next_on) => {
						let next_idx = frames.partition_point(|&f| f < next_on - 1e-6).max(index + 1);
						if next_idx >= frame_count {
							self.previous = Some(frames[frame_count - 1]);
							break;
						}
						self.previous = Some(frames[next_idx - 1]);
						previous_spawn = None;
						index = next_idx;
						continue;
					}
					None => {
						self.previous = Some(frames[frame_count - 1]);
						break;
					}
				}
			}
			substeps += 1;
			let mut frame_spawn = None;
			if self.on && let Some(prev) = self.previous {
				let prev_s = previous_spawn.unwrap_or_else(|| timeline.spawn_time(start, prev));
				let cur_s = timeline.spawn_time(start, frame);
				frame_spawn = Some(cur_s);
				let (counted, rest) = emission_step(cur_s - prev_s, frame - prev);
				self.accumulated += rate * (self.deferred + counted);
				self.deferred = rest;
				if self.accumulated > 1.0 + RATE_WHOLE {
					let pt = timeline.particle_time(start, frame);
					let age = (now - pt).max(0.0);
					while self.accumulated > 1.0 + RATE_WHOLE {
						self.accumulated -= 1.0;
						self.stream += 1;
						if timeline.outlives(frame, cleared) && age <= longest {
							if monotonic && !self.capped {
								if self.live.len() < 8192 {
									self.live.push_back(RateBirth { frame, pt, cur_s, stream: self.stream });
								} else {
									self.capped = true;
								}
							} else if !monotonic {
								direct(frame, pt, cur_s, self.stream);
							}
						}
					}
				}
			}
			if enabled && !self.on {
				self.accumulated = 0.0;
				// the enabling frame's own excess over 1/60 s, counted with the next frame
				self.deferred = match self.previous {
					Some(prev) => {
						let prev_s = previous_spawn.unwrap_or_else(|| timeline.spawn_time(start, prev));
						let cur_s = frame_spawn.unwrap_or_else(|| timeline.spawn_time(start, frame));
						frame_spawn = Some(cur_s);
						emission_step(cur_s - prev_s, frame - prev).1
					}
					None => 0.0,
				};
			}
			self.on = enabled;
			self.previous = Some(frame);
			previous_spawn = frame_spawn;
			index += 1;
		}
		self.index = frame_count;
		substeps
	}
}

/// Where an emitter emits from at the moment drawn ([`Resolved::emitter_place`]): the part, attachment or mount it
/// follows, that one's frame now, its moving target and how its frame follows that target over time.
struct EmitterPlace {
	parent: Ref,
	parent_now: Affine3A,
	track: Option<usize>,
	anchor: TrailAnchor,
	/// Its parent or a local CFrame can differ between births.
	historical: bool,
	/// It stays where it is whatever moves (`parent_now` is its own frame): a legacy system with no mount, an emitter
	/// outside a part or an attachment
	fixed: bool,
}

/// Births and the viewer must sample the same mount, including its rounding.
#[derive(Clone, Copy)]
struct EmitterFrames<'a> {
	anchor: &'a TrailAnchor,
	source: Option<(&'a Document, Ref)>,
}

impl EmitterFrames<'_> {
	/// The bounds at the particle step belong to the same parent as its frame.
	fn size_at(self, r: &Resolved<'_>, emitter: &super::particles::ParticleEmitter, size_channel: Option<&Channel>, time: f32) -> Vec3 {
		if let Some((document, id)) = self.source && r.parent_by_ref.contains_key(&id) {
			let parent = r.birth_parent(document, id, time);
			let Some(part) = document.dom.get_by_ref(parent).filter(|instance| props::is_a(instance, "BasePart")) else {
				return Vec3::ZERO;
			};
			return r.channel(parent, "Size").and_then(|channel| channel.part_size_at(time))
				.unwrap_or_else(|| props::vec3(part, "Size", Vec3::new(4.0, 1.0, 2.0)));
		}
		size_channel.and_then(|channel| channel.part_size_at(time)).unwrap_or(emitter.size)
	}

	/// A property override on a tracked attachment can expose the track of a
	/// supporting part. An unrelated track's first key must not restart this scan.
	fn changed_from(self, r: &Resolved<'_>, live: &live::Extra) -> f32 {
		let mut from = match *self.anchor {
			TrailAnchor::Dynamic { track, .. } | TrailAnchor::Tracked { track, .. } => live.track_from.get(&track).copied().unwrap_or(f32::INFINITY),
			TrailAnchor::Static { .. } => f32::INFINITY,
		};
		let Some((document, emitter)) = self.source else { return from };
		from = from.min(live.written_from);
		if live.track_from.is_empty() {
			return from;
		}
		if r.parent_by_ref.contains_key(&emitter) {
			return from.min(live.motion_from);
		}
		for at in r.birth_chain(document, emitter, r.time) {
			if r.changing_mount(at) || document.dom.get_by_ref(at).is_some_and(|instance| {
				props::is_a(instance, "Model") && !props::is_a(instance, "WorldRoot") && r.birth_primary(document, at, r.time).is_none()
					&& (r.channel(at, "WorldPivotData").is_some() || props::cframe(instance, "WorldPivotData").is_none())
			}) {
				return from.min(live.motion_from);
			}
			let track = r.birth_track(at);
			if let Some(changed) = track.and_then(|track| live.track_from.get(&track)) {
				from = from.min(*changed);
			}
		}
		from
	}

	fn sample(self, r: &Resolved<'_>, time: f32) -> Affine3A {
		if let Some((document, emitter)) = self.source && let Some(frame) = r.birth_frame(document, emitter, time) {
			return frame;
		}
		self.anchor.sample(&r.tracks, time)
	}
}

/// How one endpoint of a Trail is anchored over time so [`TrailScan`] keys on exact, time-invariant
/// transform bits when the attachment rides a moving track (reusing cached points on every frame
/// without `pose(time)^-1` drift or rescans from `t = 0`).
#[derive(Clone, Copy)]
enum TrailAnchor {
	/// Attachment rides `tracks[track]` at a fixed local transform `local` relative to `pose(t)`.
	Tracked { track: usize, local: Affine3A },
	/// Fallback when a property channel or complex ancestry overrides the tracked frame.
	Dynamic { track: usize, inv: Affine3A, cframe: Affine3A },
	/// Attachment does not belong to any moving track.
	Static { cframe: Affine3A },
}

impl TrailAnchor {
	fn sample(&self, tracks: &[Track], t: f32) -> Affine3A {
		match *self {
			Self::Tracked { track, local } => tracks[track].pose(t) * local,
			Self::Dynamic { track, inv, cframe } => (tracks[track].pose(t) * inv) * cframe,
			Self::Static { cframe } => cframe,
		}
	}

	/// Like [`TrailAnchor::sample`], using a monotonic track key cursor across sorted `t`.
	fn sample_cursor(&self, tracks: &[Track], t: f32, cursor: &mut usize) -> Affine3A {
		match *self {
			Self::Tracked { track, local } => tracks[track].pose_cursor(t, cursor) * local,
			Self::Dynamic { track, inv, cframe } => (tracks[track].pose_cursor(t, cursor) * inv) * cframe,
			Self::Static { cframe } => cframe,
		}
	}

	fn bits_eq(&self, other: &Self) -> bool {
		match (self, other) {
			(Self::Tracked { track: t1, local: l1 }, Self::Tracked { track: t2, local: l2 }) => t1 == t2 && affine_bits_eq(l1, l2),
			(Self::Dynamic { track: t1, inv: i1, cframe: c1 }, Self::Dynamic { track: t2, inv: i2, cframe: c2 }) => t1 == t2 && affine_bits_eq(i1, i2) && affine_bits_eq(c1, c2),
			(Self::Static { cframe: c1 }, Self::Static { cframe: c2 }) => affine_bits_eq(c1, c2),
			_ => false,
		}
	}
}

/// A trail's grid-frame ribbon history through `self.frames[..index]`, before appending any
/// between-frame head or trimming expired / over-length tail points. Reused only when every
/// [`TrailAnchor`] bit matches identically so `MinLength` decisions never drift with frame order,
/// density, or thread scheduling while hitting the cache on every moving-part frame.
///
/// Of the points that expired it keeps the last one the moment drawn dropped, and the length of the
/// ribbon behind it (`dropped`): the points before that one are older than Lifetime at every later
/// moment too, and all they gave was that length, summed in their order. A Lifetime longer than one the
/// history was cut for (`cut_for`) would want those points back: the history is then made again from
/// the first frame.
#[derive(Clone)]
#[doc(hidden)]
pub struct TrailScan {
	time: f32,
	index: usize,
	attachment0: Ref,
	attachment1: Ref,
	anchor0: TrailAnchor,
	anchor1: TrailAnchor,
	min_length: f32,
	previous: f32,
	fresh: bool,
	#[doc(hidden)]
	pub points: Vec<TrailPoint>,
	/// The newest point while it still follows the attachments (MinLength over 0).
	pending: Option<TrailPoint>,
	/// The length of the ribbon behind `points[0]`: that of the expired points no longer kept
	#[doc(hidden)]
	pub dropped: f32,
	/// The shortest Lifetime points were let go for (infinite: none were)
	#[doc(hidden)]
	pub cut_for: f32,
}

/// A beam's accumulated `TextureSpeed` scroll through `self.frames[..index]` (excluding the
/// fractional trailing step to `self.time`).
#[derive(Clone, Copy)]
struct BeamScan {
	time: f32,
	index: usize,
	speed: f32,
	offset: f64,
	previous: Option<f32>,
}

fn affine_bits_eq(a: &Affine3A, b: &Affine3A) -> bool {
	a.translation.to_array().map(f32::to_bits) == b.translation.to_array().map(f32::to_bits)
		&& a.matrix3.x_axis.to_array().map(f32::to_bits) == b.matrix3.x_axis.to_array().map(f32::to_bits)
		&& a.matrix3.y_axis.to_array().map(f32::to_bits) == b.matrix3.y_axis.to_array().map(f32::to_bits)
		&& a.matrix3.z_axis.to_array().map(f32::to_bits) == b.matrix3.z_axis.to_array().map(f32::to_bits)
}

/// One continuous emitter still enabled past the playback's last event (never disabled or moved
/// out of the world). Its particle count climbs for its longest particle lifetime after it was enabled,
/// reaching steady state at `steady_state_at`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopingEmitter {
	pub path: String,
	pub class: String,
	/// Enabled in the file before any playback action (starts empty at `t=0` unless `prewarm > 0`).
	pub file_enabled: bool,
	/// Earliest non-negative time in seconds when steady state is reached.
	pub steady_state_at: f32,
}

/// Natural-end and looping-emitter provenance for a [`Playback`] on a [`Document`].
#[derive(Clone, Debug, PartialEq)]
pub struct NaturalEnd {
	/// Resolved end time in seconds (clamped to `[0.1, 120.0]`, fallback `2.0`).
	pub seconds: f32,
	/// Short provenance tag: `"actions"`, `"tweens"`, `"infinite-tween"`, `"motion"`,
	/// `"looping-emitters"`, `"looping-emitters-and-playback"`, or `"fallback-empty"`.
	pub source: &'static str,
	/// Human-readable explanation of where `seconds` came from.
	pub detail: String,
	/// True when no playback events or looping emitters existed and the 2 s fallback ran.
	pub fallback: bool,
	/// True when at least one tween repeats forever (`repeatCount < 0`; sampled for 1 cycle).
	pub has_infinite_tween: bool,
	/// Continuous emitters still enabled past the playback's last event, in deterministic path order.
	pub looping_emitters: Vec<LoopingEmitter>,
	/// Earliest moment `>= 0` when all `looping_emitters` reach steady state (`None` if none).
	pub steady_state_at: Option<f32>,
}

impl Playback {
	/// Supply the updates in a window that gives every frame drawn, unless the playback already gives them.
	/// Before the window the usual grid still runs. Prewarm is added by `frame_times` at resolution.
	#[doc(hidden)]
	pub fn supply_frames(&mut self, times: &[f64]) {
		let Some(&first) = times.first() else { return };
		if self.frames.is_some() {
			return;
		}
		let first = first as f32;
		let mut frames = frame_times(None, first, 0.0);
		frames.truncate(frames.partition_point(|&frame| frame < first - FRAME_SLACK));
		frames.extend(times.iter().map(|&time| time as f32));
		frames.dedup();
		self.frames = Some(frames);
	}

	/// Reads a playback JSON file from disk.
	pub fn load_file(path: &std::path::Path) -> Result<Self> {
		let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
		let mut playback: Self = serde_json::from_slice(&bytes).with_context(|| format!("--playback {}", path.display()))?;
		playback.device = path.parent().and_then(recorded_device);
		Ok(playback)
	}

	/// Applies CLI overrides (`--emit`, `--enable`, `--disable`, `--set`, `--tween`, `--parent`,
	/// `R_OBJECT_PARTICLE_SALT`, `--time`) on top of a playback loaded from a file.
	pub fn merge_overlay(&mut self, overlay: Playback, override_time: Option<f32>) {
		if let Some(time) = override_time {
			self.time = time;
		}
		if !overlay.salt.is_empty() {
			self.salt = overlay.salt;
		}
		self.actions.extend(overlay.actions);
		self.tweens.extend(overlay.tweens);
		self.motion.extend(overlay.motion);
		if overlay.play {
			self.play = true;
		}
		if !overlay.viewer.is_empty() {
			self.viewer = overlay.viewer;
		}
		if overlay.frames.is_some() {
			self.frames = overlay.frames;
		}
		if overlay.prewarm != 0.0 {
			self.prewarm = overlay.prewarm;
		}
	}

	/// Resolves the effective playback for a job: inline `playback` (when supplied directly), else
	/// `playback_file` read from disk, with any `overlay` and explicit `time` override merged on top.
	pub fn resolve_source(playback: Option<&Playback>, file: Option<&std::path::Path>, overlay: Option<&Playback>, time: Option<f32>) -> Result<Option<Playback>> {
		if playback.is_none() && file.is_none() && overlay.is_none() && time.is_none() {
			return Ok(None);
		}
		let mut resolved = match (playback, file) {
			(Some(playback), _) => playback.clone(),
			(None, Some(path)) => Self::load_file(path)?,
			(None, None) => Playback::default(),
		};
		match overlay {
			Some(overlay) => resolved.merge_overlay(overlay.clone(), time),
			None => {
				if let Some(time) = time {
					resolved.time = time;
				}
			}
		}
		Ok(Some(resolved))
	}

	/// No motion, tweens, property sets, switching or parenting at any moment: only emits (and
	/// Clear, TimeScale), which the extracted scene's history carries ([`Resolved::apply_history`]).
	pub fn changes_nothing(&self) -> bool {
		self.motion.is_empty() && self.tweens.is_empty() && self.actions.iter().all(|action| action.set.is_empty() && action.enabled.is_none() && action.parent.is_none())
	}

	/// Whether one path names Lighting, a child of Lighting, or Workspace.Terrain.Clouds.
	pub(crate) fn path_touches_lighting(path: &str) -> bool {
		let clouds = |segments: &[String]| segments.len() >= super::load::CLOUDS_PATH.len() && segments.iter().zip(super::load::CLOUDS_PATH).all(|(segment, name)| segment == name);
		// (what the camera holds: its post effects)
		let camera = |segments: &[String]| segments.len() > 2 && segments[0] == "Workspace" && segments[1] == "Camera";
		super::load::split_path(path).is_ok_and(|segments| segments.first().is_some_and(|first| first == "Lighting") || clouds(&segments) || camera(&segments))
	}

	/// Whether one action touches Lighting or Workspace.Terrain.Clouds.
	#[doc(hidden)]
	pub fn action_touches_lighting(action: &Action) -> bool {
		Self::path_touches_lighting(&action.target) || action.parent.as_deref().is_some_and(Self::path_touches_lighting)
	}

	/// Whether it names the Lighting or the Terrain's Clouds (a target or a new parent under either): a
	/// model file is then given them for it to change ([`super::load::Document::give_lighting`]).
	pub fn touches_lighting(&self) -> bool {
		self.actions.iter().any(Self::action_touches_lighting) || self.tweens.iter().any(|tween| Self::path_touches_lighting(&tween.target))
	}

	/// Resolves targets and events against `document` (before [`Resolved::apply_state`]).
	pub fn resolve<'a>(&'a self, document: &Document) -> Result<Resolved<'a>> {
		self.resolve_at(document, self.time)
	}

	/// The last time a moment at `time` waits for frames up to: events up to some time after the
	/// moment drawn wait for frames too.
	fn latest(&self, time: f32) -> f32 {
		self.actions.iter().map(|action| action.at).chain(self.tweens.iter().map(|tween| tween.at)).map(|at| at + 10.0).fold(time, f32::max)
	}

	/// Natural end of the playback in seconds (for `r-object cost --duration auto`): the latest action
	/// (plus the maximum particle/trail lifetime tail, clamped to 10 s), tween finish (one cycle for
	/// infinite repeats), motion keyframe, or looping emitter steady-state window (`steady_state_at + 1 s`),
	/// falling back to 2 s and capped at 120 s.
	///
	/// Detailed natural-end and looping-emitter analysis of this playback against `document`.
	pub fn natural_end_info(&self, document: &Document) -> NaturalEnd {
		let mut action_end = 0.0f32;
		let mut tween_end = 0.0f32;
		let mut motion_end = 0.0f32;
		let mut has_infinite_tween = false;

		for action in &self.actions {
			let at = if action.at.is_finite() { action.at.max(0.0) } else { 0.0 };
			action_end = action_end.max(at);
			if (action.emit.is_some() || action.enabled.is_some())
				&& let Ok(targets) = resolve(document, &action.target)
			{
				for target in targets {
					for referent in descendants(document, target) {
						let Some(instance) = document.dom.get_by_ref(referent) else {
							continue;
						};
						if action.class.as_deref().is_some_and(|class| !props::is_a(instance, class)) {
							continue;
						}
						let life = match instance.class.as_str() {
							"ParticleEmitter" => match props::get(instance, "Lifetime") {
								Some(Variant::NumberRange(range)) => range.min.max(range.max),
								_ => 10.0,
							},
							"Trail" => props::f32(instance, "Lifetime", 2.0),
							"Fire" => 1.5,
							"Smoke" => super::legacy::SMOKE_LIFE,
							"Sparkles" => 1.5,
							"Explosion" => 1.0,
							_ => continue,
						};
						let life = if life.is_finite() { life.clamp(0.0, 10.0) } else { 0.0 };
						let (delay, dur) = match &action.emit {
							Some(Emit::Mode(_)) => (
								props::attribute_number(instance, "EmitDelay").unwrap_or(0.0).max(0.0),
								props::attribute_number(instance, "EmitDuration").unwrap_or(0.0).max(0.0),
							),
							_ => (0.0, 0.0),
						};
						action_end = action_end.max(at + delay + dur + life);
					}
				}
			}
		}
		for tween in &self.tweens {
			if !tween.keys.is_empty() {
				for key in &tween.keys {
					if key.at.is_finite() {
						tween_end = tween_end.max(key.at.max(0.0));
					}
				}
			} else if tween.to.is_some() {
				let at = if tween.at.is_finite() { tween.at.max(0.0) } else { 0.0 };
				let delay = if tween.delay.is_finite() { tween.delay.max(0.0) } else { 0.0 };
				let dur = if tween.duration.is_finite() { tween.duration.max(0.0) } else { 0.0 };
				let cycle = dur * if tween.reverses { 2.0 } else { 1.0 };
				let repeats = if tween.repeat_count < 0 {
					has_infinite_tween = true;
					1.0
				} else {
					tween.repeat_count as f32 + 1.0
				};
				tween_end = tween_end.max(at + delay + cycle * repeats);
			}
		}
		for motion in &self.motion {
			for key in &motion.keys {
				if key.at.is_finite() {
					motion_end = motion_end.max(key.at.max(0.0));
				}
			}
		}

		let finite_end = action_end.max(tween_end).max(motion_end);
		let looping_emitters = self.detect_looping_emitters(document);
		let steady_state_at = looping_emitters.iter().map(|e| e.steady_state_at).reduce(f32::max);
		let steady_window = steady_state_at.map(|t| t + 1.0);

		let finite_parts = || {
			let mut parts = Vec::new();
			if action_end > 0.0 {
				parts.push(format!("actions {:.2}s", action_end));
			}
			if tween_end > 0.0 {
				if has_infinite_tween {
					parts.push(format!("infinite tween 1 cycle {:.2}s", tween_end));
				} else {
					parts.push(format!("tweens {:.2}s", tween_end));
				}
			}
			if motion_end > 0.0 {
				parts.push(format!("motion {:.2}s", motion_end));
			}
			parts.join(", ")
		};

		let (raw_seconds, source, detail, fallback) = if let Some(steady_at) = steady_state_at {
			let target = steady_window.unwrap_or(steady_at + 1.0);
			let combined = finite_end.max(target);
			let count = looping_emitters.len();
			if finite_end > 0.0 {
				(
					combined,
					"looping-emitters-and-playback",
					format!(
						"{count} looping emitter{} (steady state at {steady_at:.2}s + 1.00s window) and playback ({})",
						if count == 1 { "" } else { "s" },
						finite_parts()
					),
					false,
				)
			} else {
				(
					combined,
					"looping-emitters",
					format!(
						"{count} looping emitter{} still running (steady state at {steady_at:.2}s + 1.00s steady window)",
						if count == 1 { "" } else { "s" }
					),
					false,
				)
			}
		} else if !finite_end.is_finite() || finite_end <= 0.0 {
			(
				2.0,
				"fallback-empty",
				"fallback 2.00s (no playback actions, tweens, motion, or looping emitters)".to_string(),
				true,
			)
		} else {
			let source = if tween_end >= action_end && tween_end >= motion_end {
				if has_infinite_tween { "infinite-tween" } else { "tweens" }
			} else if action_end >= motion_end {
				"actions"
			} else {
				"motion"
			};
			(finite_end, source, finite_parts(), false)
		};

		let seconds = if !raw_seconds.is_finite() || raw_seconds <= 0.0 {
			2.0
		} else {
			raw_seconds.clamp(0.1, 120.0)
		};

		NaturalEnd {
			seconds,
			source,
			detail,
			fallback,
			has_infinite_tween,
			looping_emitters,
			steady_state_at,
		}
	}

	/// Continuous emitters (`ParticleEmitter` with `Rate > 0`, `Fire`, `Smoke`, `Sparkles`) that are
	/// in the world and still enabled after the playback's last event.
	fn detect_looping_emitters(&self, document: &Document) -> Vec<LoopingEmitter> {
		struct State {
			path: String,
			class: String,
			initial_in_world: bool,
			initial_enabled: bool,
			in_world: Vec<(f32, bool)>,
			enabled: Vec<(f32, bool)>,
			forced: Vec<(f32, bool)>,
			rate_events: Vec<(f32, f32)>,
			time_scale_events: Vec<(f32, f32)>,
			raw_life: f32,
		}

		let mut world_set: std::collections::HashSet<Ref> = std::collections::HashSet::new();
		for &root in &document.roots {
			world_set.extend(descendants(document, root));
		}

		let prewarm = if self.prewarm.is_finite() { self.prewarm.max(0.0) } else { 0.0 };
		let mut states: std::collections::HashMap<Ref, State> = std::collections::HashMap::new();
		for instance in document.dom.descendants() {
			let class = instance.class.as_str();
			if !matches!(class, "ParticleEmitter" | "Fire" | "Smoke" | "Sparkles") {
				continue;
			}
			let referent = instance.referent();
			let initial_in_world = world_set.contains(&referent);
			let initial_enabled = props::bool(instance, "Enabled", true);
			let initial_rate = if class == "ParticleEmitter" {
				props::f32(instance, "Rate", 20.0).max(0.0)
			} else {
				1.0
			};
			let initial_time_scale = props::time_scale(instance);
			let raw_life = match class {
				"ParticleEmitter" => match props::get(instance, "Lifetime") {
					Some(Variant::NumberRange(range)) => range.min.max(range.max),
					_ => 10.0,
				},
				"Fire" => 1.5,
				"Smoke" => super::legacy::SMOKE_LIFE,
				"Sparkles" => 1.5,
				_ => 0.0,
			};
			states.insert(
				referent,
				State {
					path: path_of(document, referent),
					class: class.to_string(),
					initial_in_world,
					initial_enabled,
					in_world: vec![(-prewarm, initial_in_world)],
					enabled: if initial_enabled { vec![(-prewarm, true)] } else { Vec::new() },
					forced: Vec::new(),
					rate_events: vec![(-prewarm, initial_rate)],
					time_scale_events: vec![(-prewarm, initial_time_scale)],
					raw_life,
				},
			);
		}
		if states.is_empty() {
			return Vec::new();
		}

		for action in &self.actions {
			let at = if action.at.is_finite() { action.at.max(0.0) } else { 0.0 };
			let Ok(targets) = resolve(document, &action.target) else {
				continue;
			};
			let by_attributes = match &action.emit {
				Some(Emit::Mode(mode)) => ByAttributes::parse(mode).ok(),
				_ => None,
			};
			for &target in &targets {
				for referent in descendants(document, target) {
					let Some(instance) = document.dom.get_by_ref(referent) else {
						continue;
					};
					let Some(state) = states.get_mut(&referent) else {
						continue;
					};
					if action.class.as_deref().is_some_and(|class| !props::is_a(instance, class)) {
						continue;
					}
					if let Some(on) = action.enabled {
						if action.force {
							state.forced.push((at, on));
						} else {
							state.enabled.push((at, on));
						}
					}
					if let Some(ts) = action.time_scale {
						state.time_scale_events.push((at, ts.clamp(0.0, 1.0)));
					}
					if instance.class == "ParticleEmitter"
						&& let Some(mode) = by_attributes
					{
						let delay = props::attribute_number(instance, "EmitDelay").unwrap_or(0.0).max(0.0);
						let dur = props::attribute_number(instance, "EmitDuration").unwrap_or(0.0).max(0.0);
						match mode {
							ByAttributes::Attributes | ByAttributes::Immediate => {
								state.enabled.push((at, true));
								state.enabled.push((at + dur, false));
							}
							ByAttributes::Cutscene | ByAttributes::Delayed if dur > 0.0 => {
								state.enabled.push((at + delay, true));
								state.enabled.push((at + delay + dur, false));
							}
							_ => {}
						}
					}
				}
			}

			// Property sets (`set`) and parenting (`parent`) use `of_class` targeting.
			if !action.set.is_empty() || action.parent.is_some() {
				let own = of_class(document, targets, action.class.as_deref());
				if !action.set.is_empty() {
					for &referent in &own {
						let Some(state) = states.get_mut(&referent) else {
							continue;
						};
						if let Some(v) = action.set.get("Enabled").and_then(|v| v.as_bool()) {
							state.enabled.push((at, v));
						}
						if state.class == "ParticleEmitter"
							&& let Some(v) = action.set.get("Rate").and_then(|v| v.as_f64())
						{
							state.rate_events.push((at, (v as f32).max(0.0)));
						}
						if let Some(v) = action.set.get("TimeScale").and_then(|v| v.as_f64()) {
							state.time_scale_events.push((at, (v as f32).clamp(0.0, 1.0)));
						}
					}
				}
				if let Some(path) = &action.parent {
					let trimmed = path.trim();
					let into_world = if trimmed.is_empty() || trimmed == "nil" {
						false
					} else if let Ok(parents) = resolve(document, trimmed) {
						parents.first().is_some_and(|p| world_set.contains(p) || document.roots.contains(p))
					} else {
						false
					};
					for &moved in &own {
						for descendant in descendants(document, moved) {
							if let Some(state) = states.get_mut(&descendant) {
								state.in_world.push((at, into_world));
							}
						}
					}
				}
			}
		}

		// Finite tweens on Rate / TimeScale can turn a looping emitter off.
		for tween in &self.tweens {
			if tween.repeat_count < 0 || tween.reverses {
				continue;
			}
			let prop = tween.property.as_str();
			if prop != "Rate" && prop != "TimeScale" {
				continue;
			}
			let Ok(targets) = resolve(document, &tween.target) else {
				continue;
			};
			let final_val = if let Some(last) = tween.keys.last() {
				last.value.as_f64().map(|v| (last.at, v as f32))
			} else if let Some(to) = tween.to.as_ref().and_then(|v| v.as_f64()) {
				let at = if tween.at.is_finite() { tween.at.max(0.0) } else { 0.0 };
				let delay = if tween.delay.is_finite() { tween.delay.max(0.0) } else { 0.0 };
				let dur = if tween.duration.is_finite() { tween.duration.max(0.0) } else { 0.0 };
				// each iteration after its delay ([`Running`])
				Some((at + (delay + dur) * (tween.repeat_count as f32 + 1.0), to as f32))
			} else {
				None
			};
			let Some((end_at, end_val)) = final_val else {
				continue;
			};
			for referent in of_class(document, targets, tween.class.as_deref()) {
				if let Some(state) = states.get_mut(&referent) {
					if prop == "Rate" && state.class == "ParticleEmitter" {
						state.rate_events.push((end_at, end_val.max(0.0)));
					} else if prop == "TimeScale" {
						state.time_scale_events.push((end_at, end_val.clamp(0.0, 1.0)));
					}
				}
			}
		}

		let open_since = |events: &mut Vec<(f32, bool)>| -> Option<f32> {
			events.sort_by(|a, b| a.0.total_cmp(&b.0));
			if !events.last().is_some_and(|(_, on)| *on) {
				return None;
			}
			let mut since = events.last().unwrap().0;
			for &(t, on) in events.iter().rev() {
				if on {
					since = t;
				} else {
					break;
				}
			}
			Some(since)
		};

		let mut out = Vec::new();
		for mut state in states.into_values() {
			if !state.forced.is_empty() {
				state.forced.sort_by(|a, b| a.0.total_cmp(&b.0));
				let first = state.forced[0].0;
				state.enabled.retain(|(t, _)| *t < first - 1e-6);
				state.enabled.extend_from_slice(&state.forced);
			}
			let Some(in_world_since) = open_since(&mut state.in_world) else {
				continue;
			};
			let Some(enabled_since_raw) = open_since(&mut state.enabled) else {
				continue;
			};
			state.rate_events.sort_by(|a, b| a.0.total_cmp(&b.0));
			let final_rate = state.rate_events.last().map(|(_, r)| *r).unwrap_or(0.0);
			if final_rate <= 0.0 {
				continue;
			}
			state.time_scale_events.sort_by(|a, b| a.0.total_cmp(&b.0));
			let final_ts = state.time_scale_events.last().map(|(_, s)| *s).unwrap_or(1.0);
			if final_ts <= 0.0 {
				continue;
			}
			let enabled_since = enabled_since_raw.max(in_world_since);
			let lifetime = if state.raw_life.is_finite() {
				(state.raw_life.max(0.0) / final_ts).clamp(0.0, 20.0)
			} else {
				0.0
			};
			let steady_state_at = (enabled_since + lifetime).max(0.0);
			out.push(LoopingEmitter {
				path: state.path,
				class: state.class,
				file_enabled: state.initial_in_world && state.initial_enabled,
				steady_state_at,
			});
		}
		out.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.class.cmp(&b.class)));
		out
	}

	/// [`Playback::resolve`] for the moment `time` (whatever `self.time` holds).
	pub fn resolve_at<'a>(&'a self, document: &Document, time: f32) -> Result<Resolved<'a>> {
		self.resolve_owned(document, time)
	}

	/// [`Playback::resolve_at`], holding nothing of the playback: a live scene keeps it while its recording grows
	/// ([`live`]).
	pub(crate) fn resolve_owned(&self, document: &Document, time: f32) -> Result<Resolved<'static>> {
		self.resolve_with(document, time, &Paths::new(document))
	}

	/// [`Playback::resolve_owned`] finding the targets with `paths`.
	fn resolve_with(&self, document: &Document, time: f32, paths: &Paths<'_>) -> Result<Resolved<'static>> {
		let latest = self.latest(time);
		let grid = frame_times(self.frames.as_deref(), latest, self.prewarm);
		let mut tracks = Vec::new();
		let mut motion_tracks = Vec::with_capacity(self.motion.len());
		for motion in &self.motion {
			let first = tracks.len();
			for referent in paths.get(&motion.target)? {
				if let Some(tag) = &motion.tagged {
					if !document.dom.get_by_ref(referent).is_some_and(|instance| super::follow::has_tag(instance, tag)) {
						continue;
					}
				}
				let rest = rest_cframe(document, referent).with_context(|| format!("playback: {} has no CFrame to move", motion.target))?;
				let mut keys = Vec::new();
				for key in &motion.keys {
					keys.push(track_key(motion, rest, key)?);
				}
				keys.sort_by(|a, b| a.0.total_cmp(&b.0));
				tracks.push(Track { referent, rest, keys, physics_from: motion.physics_from });
			}
			motion_tracks.push(first..tracks.len());
		}
		// every emitter, trail and legacy effect's events, from the file's state and the actions
		let mut timelines: std::collections::HashMap<Ref, Timeline> = std::collections::HashMap::new();
		for instance in document.dom.descendants() {
			if let Some(timeline) = file_timeline(instance, self.prewarm) {
				timelines.insert(instance.referent(), timeline);
			}
		}
		{
			let mut sink = TimelineSink { timelines: &mut timelines, raw: None, touched: None, bursts: Default::default() };
			for action in &self.actions {
				effect_events(action, document, paths, &grid, &mut sink, None)?;
			}
		}
		// an Explosion nothing emits goes off when the effect is placed in the world, at 0
		for instance in document.dom.descendants() {
			if instance.class == "Explosion"
				&& let Some(timeline) = timelines.get_mut(&instance.referent())
				&& timeline.emits.is_empty()
			{
				timeline.emits.push(Burst::at(quantize(&grid, 0.0), 1));
			}
		}
		// forced switches win over the playback's own
		let forced = self.forced_switches(document, paths, &grid)?;
		for (referent, switches) in &forced {
			if let Some(timeline) = timelines.get_mut(referent) {
				timeline.force(switches);
			}
		}
		let start = -self.prewarm;
		let mut timelines: std::collections::HashMap<Ref, Timeline> = timelines.into_iter().map(|(referent, timeline)| (referent, timeline.sorted(start))).collect();
		// every property set, switched or tweened, and every instance parented elsewhere, their events
		// in time order (an action's before a tween's at the same time)
		let mut state = StateEvents::default();
		for action in &self.actions {
			state.add(action, document, paths, &grid, None, None)?;
		}
		let tweens: Vec<std::sync::Arc<Tween>> = self.tweens.iter().cloned().map(std::sync::Arc::new).collect();
		for tween in &tweens {
			if tween.keys.is_empty() && tween.to.is_none() {
				bail!("playback: tween {}.{} has neither keys nor to", tween.target, tween.property);
			}
			// played in the frame at or after `at` (its delay is counted from there: [`Running`])
			let start = quantize(&grid, tween.at);
			for referent in of_class(document, paths.get(&tween.target)?, tween.class.as_deref()) {
				let index = state.channel(document, referent, &tween.property);
				if state.channels[index].integer_id {
					for value in tween.to.iter().chain(tween.keys.iter().map(|key| &key.value)) {
						state.channels[index].check_asset(&tween.property, value)?;
					}
				}
				if tween.keys.is_empty() {
					state.channels[index].events.push((start, Event::Tween(tween.clone())));
				} else {
					state.channels[index].keyframes = Some(tween.clone());
				}
			}
		}
		let StateEvents { mut channels, known, mut parents, parent_by_ref, mut refs, ref_by_key } = state;
		for channel in &mut channels {
			channel.finalize(&grid);
		}
		for (_, events) in &mut parents {
			events.sort_by(|a, b| a.0.total_cmp(&b.0));
		}
		// what a Roblox client runs of an emitter, a trail, a beam or a legacy effect the playback takes out of
		// the world and back ([`Timeline::in_world`])
		let mut out_of_world = std::collections::HashMap::new();
		for (referent, spans) in world_spans(document, &parents, start, timelines.keys().copied().filter(|&referent| document.dom.get_by_ref(referent).is_some_and(|instance| world_runs(instance.class.as_str())))) {
			if let Some(timeline) = timelines.get_mut(&referent) {
				let explosion = document.dom.get_by_ref(referent).is_some_and(|instance| instance.class == "Explosion");
				let moved = out_of_world_timeline(timeline, &spans, explosion, start);
				out_of_world.insert(referent, (std::mem::replace(timeline, moved), spans));
			}
		}
		for (_, _, events) in &mut refs {
			events.sort_by(|a, b| a.0.total_cmp(&b.0));
		}
		let mut emitter_seeds = std::collections::HashMap::new();
		keep_emitter_seeds(document, &parent_by_ref, timelines.keys().copied(), &mut emitter_seeds);
		let homes = parents.iter().map(|(referent, _)| document.dom.get_by_ref(*referent).map_or(Ref::none(), |instance| instance.parent())).collect();
		let named = refs.iter().map(|(referent, property, _)| document.dom.get_by_ref(*referent).and_then(|instance| props::reference(instance, property)).unwrap_or(Ref::none())).collect();
		let mut track_by_ref = std::collections::HashMap::with_capacity(tracks.len());
		for (index, track) in tracks.iter().enumerate() {
			track_by_ref.entry(track.referent).or_insert(index);
		}
		let (end, time) = drawn_through(&grid, self.frames.is_some(), time);
		let frames = grid[..end].to_vec();
		Ok(Resolved {
			playback: Settings::of(self),
			time,
			grid,
			latest,
			tracks,
			motion_tracks,
			track_by_ref,
			moving: Default::default(),
			moving_base: Default::default(),
			movers: Default::default(),
			out_of_world,
			emitter_seeds,
			timelines,
			frames,
			channels,
			channel_by_key: known,
			parents,
			parent_by_ref,
			refs,
			ref_by_key,
			birth_boxes: Default::default(),
			birth_children: Default::default(),
			homes,
			named,
			forced,
			scans: Default::default(),
			trails: Default::default(),
			beams: Default::default(),
			beam_prefixes: Default::default(),
			views: Default::default(),
			chrome: Default::default(),
			live: None,
			fast: false,
			trail_full_scans: Default::default(),
			trail_frames_scanned: Default::default(),
			_playback: std::marker::PhantomData,
		})
	}

	/// The forced switches ([`Action::force`]) of every switchable instance they reach: at or under
	/// the target in the file, and at or under whatever the playback parents under what they reach.
	fn forced_switches(&self, document: &Document, paths: &Paths<'_>, grid: &[f32]) -> Result<std::collections::HashMap<Ref, Vec<(f32, bool)>>> {
		let mut forced: std::collections::HashMap<Ref, Vec<(f32, bool)>> = std::collections::HashMap::new();
		if !self.actions.iter().any(|action| action.force && action.enabled.is_some()) {
			return Ok(forced);
		}
		// (instance, new parent) of every parenting into the world
		let mut moves: Vec<(Ref, Ref)> = Vec::new();
		for action in &self.actions {
			let Some(path) = &action.parent else {
				continue;
			};
			let parent = paths.parent(path)?;
			if parent.is_some() {
				moves.extend(of_class(document, paths.get(&action.target)?, action.class.as_deref()).into_iter().map(|referent| (referent, parent)));
			}
		}
		for action in self.actions.iter().filter(|action| action.force) {
			let Some(on) = action.enabled else {
				continue;
			};
			let at = quantize(grid, action.at);
			let targets = paths.get(&action.target)?;
			let mut reached: std::collections::HashSet<Ref> = std::collections::HashSet::new();
			for &target in &targets {
				reached.extend(descendants(document, target));
			}
			loop {
				let before = reached.len();
				for &(moved, parent) in &moves {
					if reached.contains(&parent) && !reached.contains(&moved) {
						reached.extend(descendants(document, moved));
					}
				}
				if reached.len() == before {
					break;
				}
			}
			for referent in reached {
				if document.dom.get_by_ref(referent).is_some_and(|instance| switches(action, instance, referent, &targets)) {
					forced.entry(referent).or_default().push((at, on));
				}
			}
		}
		for switches in forced.values_mut() {
			switches.sort_by(|a, b| a.0.total_cmp(&b.0));
		}
		Ok(forced)
	}
}

/// What a moment's history keeps for a later moment of a playback that only grows at its end (a recording drawn as it is
/// made: [`super::live`]): the emitters' Rate scans, the trails' scans and the beams' forgotten prefixes. A later
/// moment resolved anew takes them up ([`Resolved::resume`]) where its frames begin with the ones they covered, as
/// [`Resolved::at`] keeps them for a moment of the same resolution.
#[doc(hidden)]
pub struct Scans {
	grid: Vec<f32>,
	scans: std::collections::HashMap<(Ref, u64), RateScan>,
	trails: std::collections::HashMap<Ref, TrailScan>,
	beam_prefixes: std::collections::HashMap<Ref, BeamScan>,
}

impl Resolved<'_> {
	/// What this moment's history keeps for a later one ([`Scans`]).
	#[doc(hidden)]
	pub fn into_scans(self) -> Scans {
		let mut scans = self.scans.into_inner();
		let mut trails = self.trails.into_inner();
		if let Some(live) = self.live {
			live.emitters.into_inner().into_scans(&mut scans, &mut trails);
		}
		Scans { grid: self.frames, scans, trails, beam_prefixes: self.beam_prefixes }
	}

	/// Marks this as a live scene's, whether it keeps its history from frame to frame or works it out anew at each
	/// (a live scene's Anew and Check modes): it takes the history's fast forms where `fast` ([`history_fast`] but in tests).
	#[doc(hidden)]
	pub fn for_live(&mut self, fast: bool) {
		self.fast = fast;
	}

	/// Takes up what an earlier moment's history kept, when this one's frames begin with the frames it covered (as
	/// [`Resolved::at`] keeps a resolution's scans while its grid only grows).
	#[doc(hidden)]
	pub fn resume(&mut self, kept: Scans) {
		// Matching frame times alone cannot validate a beam's speed, switches or offsets. Only the
		// forgotten prefix is immutable, even when a failed grow already appended more frames.
		let common = kept.grid.iter().zip(&self.frames).take_while(|(a, b)| a.to_bits() == b.to_bits()).count();
		self.beam_prefixes = kept.beam_prefixes;
		self.beam_prefixes.retain(|_, scan| scan.index <= common);
		if common < kept.grid.len() {
			return;
		}
		*self.scans.get_mut() = kept.scans;
		*self.trails.get_mut() = kept.trails;
	}
}

impl Resolved<'_> {
	/// The moment this resolved playback currently stands at.
	pub fn time(&self) -> f32 {
		self.time
	}

	/// The moment drawn for `time` in this playback: `time`, or the recorded frame just after it that it draws
	/// ([`drawn_through`]).
	pub fn moment(&self, time: f32) -> f32 {
		drawn_through(&self.grid, self.playback.frames.is_some(), time).1
	}

	/// The frame the moment shows: the last of the playback's frames at or before it, as its events wait for them (a
	/// moment a few microseconds before a frame, its time rounded, still shows the frame before, unless the frame's own
	/// time is the rounded one, a recorded frame's: [`drawn_through`]).
	pub fn frame_time(&self) -> f32 {
		match self.grid.partition_point(|&frame| frame <= self.time + 1e-6) {
			0 => self.time,
			count => self.grid[count - 1],
		}
	}

	/// The kind of device the recorded client ran on (a desktop's unless its recording says otherwise).
	pub fn device(&self) -> super::chrome::Device {
		match self.playback.device.as_deref() {
			Some("touch" | "phone" | "tablet") => super::chrome::Device::Touch,
			Some("gamepad" | "console") => super::chrome::Device::Gamepad,
			_ => super::chrome::Device::Desktop,
		}
	}

	/// Moves to the moment `time` of the same document, as resolving it there gives, when its frames
	/// are those this one waits for (false: resolve again).
	pub fn at(&mut self, time: f32) -> bool {
		let latest = self.playback.latest(time);
		if latest.to_bits() != self.latest.to_bits() {
			// with no action or tween nothing is timed by the grid: resolving again gives this but for
			// the grid's end (a map clip without a playback resolved its whole document every frame)
			if self.playback.events {
				return false;
			}
			let new_grid = frame_times(self.playback.frames.as_deref(), latest, self.playback.prewarm);
			let extends_prefix = new_grid.len() >= self.grid.len() && self.grid.iter().zip(&new_grid).all(|(a, b)| a.to_bits() == b.to_bits());
			self.grid = new_grid;
			self.latest = latest;
			self.views.get_mut().clear();
			if !extends_prefix || !self.playback.viewer.is_empty() {
				self.scans.get_mut().clear();
			}
			if !extends_prefix {
				self.trails.get_mut().clear();
				self.beams.get_mut().clear();
				self.beam_prefixes.clear();
			}
		}
		let (end, moment) = drawn_through(&self.grid, self.playback.frames.is_some(), time);
		self.time = moment;
		self.frames.clear();
		self.frames.extend_from_slice(&self.grid[..end]);
		// what moves each instance follows the parents of the moment drawn
		self.moving.get_mut().clear();
		true
	}

	/// A tracked attachment can itself frame another track, even through Folders. The file's
	/// traversal order stops being useful once a parent action moves one under another.
	fn ordered_attachments(&self, document: &Document) -> Vec<(Ref, usize)> {
		let mut attachments: Vec<_> = self.track_by_ref.iter().filter_map(|(&referent, &track)| {
			let instance = document.dom.get_by_ref(referent)?;
			props::is_a(instance, "Attachment").then_some((referent, track))
		}).collect();
		attachments.sort_by_cached_key(|&(referent, track)| {
			let mut depth = 0usize;
			let mut current = referent;
			while let Some(instance) = document.dom.get_by_ref(current) {
				if props::is_a(instance, "BasePart") || props::is_a(instance, "Model") {
					break;
				}
				depth += 1;
				current = instance.parent();
			}
			(depth, track)
		});
		attachments
	}

	/// Read the same posed parent as extraction, after parts, pivots, references and parents
	/// have settled. A local property set or tween still wins over world motion.
	fn attachment_local(&self, document: &Document, referent: Ref, track: usize) -> Option<Variant> {
		if self.changed_value(referent, "CFrame", self.time).is_some() {
			return None;
		}
		let parent = document.dom.get_by_ref(referent)?.parent();
		let frame = super::beams::parent_frame(document, parent).unwrap_or(Affine3A::IDENTITY);
		Some(crate::scene::build::cframe(frame.inverse() * self.tracks[track].pose(self.time)).into())
	}

	/// The nearest moving target at or above an instance.
	fn track_of(&self, document: &Document, referent: Ref) -> Option<usize> {
		if let Some(known) = self.moving.read().get(&referent) {
			return *known;
		}
		if let Some(known) = self.moving_base.get(&referent) {
			return *known;
		}
		let found = match self.track_by_ref.get(&referent).copied() {
			Some(index) => Some(index),
			None => {
				let parent = document.dom.get_by_ref(referent).map(|instance| instance.parent()).filter(|parent| parent.is_some());
				parent.and_then(|parent| self.track_of(document, parent))
			}
		};
		self.moving.write().insert(referent, found);
		found
	}

	/// An emitter's viewer-masked timeline over the grid ([`Playback::viewer`]), none without a
	/// viewer: from each frame of the grid's previous one on, 1 where the viewer's camera at that
	/// frame has some of the box the emitter is culled by in view ([`super::particles::Way::bounds`]),
	/// else 0, masked into `time_scale` and `spawn_scale` with precomputed [`ScaleCurve`]s. Worked
	/// out once per grid.
	fn watched_timeline(&self, referent: Ref, base: &Timeline, emitter: &super::particles::ParticleEmitter, mount: EmitterFrames<'_>, size_channel: Option<&Channel>) -> Option<std::sync::Arc<Timeline>> {
		let viewer = &self.playback.viewer;
		if viewer.is_empty() {
			return None;
		}
		if let Some(live) = &self.live {
			return Some(self.watched_live(live, referent, base, emitter, mount, size_channel));
		}
		let view_key = (referent, system_key(emitter));
		if let Some(cached) = self.views.lock().get(&view_key) {
			return Some(cached.clone());
		}
		let way = emitter.way();
		let mut view: Vec<(f32, f32)> = Vec::new();
		let mut viewer_idx = 0usize;
		let static_emitter = mount.source.is_none() && matches!(mount.anchor, TrailAnchor::Static { .. }) && size_channel.is_none();
		let static_bounds = match mount.anchor {
			TrailAnchor::Static { cframe } => way.bounds(cframe, emitter.size),
			_ => (Vec3::ZERO, Vec3::ZERO),
		};
		let mut last_viewer_idx = usize::MAX;
		let mut last_seen = 0.0f32;
		for (index, &frame) in self.grid.iter().enumerate() {
			while viewer_idx + 1 < viewer.len() && viewer[viewer_idx + 1].at <= frame + 1e-4 {
				viewer_idx += 1;
			}
			let seen = if static_emitter {
				if viewer_idx != last_viewer_idx {
					last_viewer_idx = viewer_idx;
					last_seen = if viewer[viewer_idx].sees(static_bounds) { 1.0 } else { 0.0 };
				}
				last_seen
			} else {
				let bounds = way.bounds(&mount.sample(self, frame), mount.size_at(self, emitter, size_channel, frame));
				if viewer[viewer_idx].sees(bounds) { 1.0 } else { 0.0 }
			};
			let from = if index == 0 { f32::NEG_INFINITY } else { self.grid[index - 1] };
			if view.last().is_none_or(|&(_, last)| last != seen) {
				view.push((from, seen));
			}
		}
		let masked_timeline = std::sync::Arc::new(
			Timeline {
				enabled: base.enabled.clone(),
				time_scale: masked(&base.time_scale, &view),
				spawn_scale: masked(&base.spawn_scale, &view),
				emits: base.emits.clone(),
				clears: base.clears.clone(),
				offsets: base.offsets.clone(),
				time_curve: ScaleCurve::default(),
				spawn_curve: ScaleCurve::default(),
			}
			.with_curves(-self.playback.prewarm),
		);
		self.views.lock().insert(view_key, masked_timeline.clone());
		Some(masked_timeline)
	}

	/// Sets the model's state at the moment drawn: every moving part's CFrame and every moving
	/// attachment's (relative to its parent), the actions' `set`s and Enabled, and the tweens. What it
	/// changed comes back to undo.
	pub fn apply_state(&self, document: &mut Document) -> Result<Undo> {
		if self.parents.len() > 1 {
			self.check_parents(document, self.parents.iter().map(|&(child, _)| child))?;
		}
		let mut undo = Undo::default();
		let time = self.time;
		// motion: parts follow their nearest moving target, moving attachments are placed, and models'
		// pivots go along as PivotTo carries them (an attachment under a model is relative to its pivot:
		// an effect's pieces fly with the attachments under their models)
		let mut moves: Vec<(Ref, Affine3A)> = Vec::new();
		let mut pivots: Vec<(Ref, Affine3A)> = Vec::new();
		if !self.tracks.is_empty() {
			let mut first = false;
			let Movers { list: movers, at_rest, .. } = self.movers.get_or_init(|| {
				first = true;
				let mut movers = Movers::default();
				for instance in document.dom.descendants() {
					movers.add(self, document, instance);
				}
				movers.at_rest = self.moving.read().clone();
				movers
			});
			// (a moment moved to with `at` starts from what the walk left, as the walk itself did)
			if !first {
				let mut moving = self.moving.write();
				for (&referent, &found) in at_rest {
					moving.insert(referent, found);
				}
			}
			for &mover in movers {
				// a track's own target goes where its keys put it; what hangs under it follows by the delta
				// (pose times rest inverse times rest: exact in theory, but a part parked far away, as the
				// game's part pools park theirs 9e9 studs out, loses its place to f32 rounding that way)
				match mover {
					Mover::Part(referent, index) => {
						if let Some(rest) = document.dom.get_by_ref(referent).and_then(|instance| props::cframe(instance, "CFrame")) {
							let track = &self.tracks[index];
							moves.push((referent, if track.referent == referent { track.pose(time) } else { track.delta(time) * rest }));
						}
					}
					Mover::Model(referent, index) => {
						if let Some(rest) = document.dom.get_by_ref(referent).and_then(|instance| props::cframe(instance, "WorldPivotData")) {
							let track = &self.tracks[index];
							pivots.push((referent, if track.referent == referent { track.pose(time) } else { track.delta(time) * rest }));
						}
					}
				}
			}
		}
		for (referent, cframe) in moves {
			undo.set(document, referent, "CFrame", crate::scene::build::cframe(cframe).into());
		}
		for (referent, pivot) in pivots {
			undo.set(document, referent, "WorldPivotData", Variant::OptionalCFrame(Some(crate::scene::build::cframe(pivot))));
		}
		// every property as its sets, switches and tweens leave it by then
		for channel in &self.channels {
			if channel.keyframes.is_none() {
				let index = channel.states.partition_point(|(at, _)| *at <= time + 1e-6);
				if index == 0 {
					continue;
				}
				if let ChannelState::Value { json, primary, alias } = &channel.states[index - 1].1 {
					let Some(value) = json.as_ref() else {
						continue;
					};
					let converted = match primary.get() {
						Some(cached) => cached.clone(),
						None => {
							let existing = document.dom.get_by_ref(channel.referent).and_then(|instance| props::get(instance, channel.property).cloned());
							let converted = channel.primary_variant(value, existing.as_ref()).with_context(|| format!("playback: {}.{}", path_of(document, channel.referent), channel.property))?;
							// (a relative local path set is read where the document's are)
							let converted = document.local_content(converted);
							let _ = primary.set(converted.clone());
							converted
						}
					};
					undo.set(document, channel.referent, channel.property, converted);
					if let Some(alias_name) = channel.alias {
						let converted = match alias.get() {
							Some(cached) => cached.clone(),
							None => {
								let computed = match document.dom.get_by_ref(channel.referent).and_then(|instance| instance.properties.get(&rbx_dom_weak::ustr(alias_name)).cloned()) {
									Some(old) => {
										let converted = channel.alias_variant(value, &old).with_context(|| format!("playback: {}.{alias_name}", path_of(document, channel.referent)))?;
										Some(document.local_content(converted))
									}
									None => None,
								};
								let _ = alias.set(computed.clone());
								computed
							}
						};
						if let Some(converted) = converted {
							undo.set(document, channel.referent, alias_name, converted);
						}
					}
					continue;
				}
			}
			let Some(value) = channel.at(time) else {
				continue;
			};
			let existing = document.dom.get_by_ref(channel.referent).and_then(|instance| props::get(instance, channel.property).cloned());
			let converted = channel.primary_variant(&value, existing.as_ref()).with_context(|| format!("playback: {}.{}", path_of(document, channel.referent), channel.property))?;
			// (a relative local path set is read where the document's are)
			let converted = document.local_content(converted);
			undo.set(document, channel.referent, channel.property, converted);
			// the other name too where the instance holds it, which would draw otherwise
			if let Some(alias) = channel.alias
				&& let Some(old) = document.dom.get_by_ref(channel.referent).and_then(|instance| instance.properties.get(&rbx_dom_weak::ustr(alias)).cloned())
			{
				let converted = channel.alias_variant(&value, &old).with_context(|| format!("playback: {}.{alias}", path_of(document, channel.referent)))?;
				let converted = document.local_content(converted);
				undo.set(document, channel.referent, alias, converted);
			}
		}
		// and every instance under the parent it has by then (a post effect in the Lighting).
		// Apply non-null reparents in forward order (preserving arrival order under new parents)
		// and detaches (parent = none) in reverse order so bulk removal from a large container
		// pops from the back in O(N) rather than shifting its child Vec in O(N^2).
		let mut detaches: Vec<Ref> = Vec::new();
		for (referent, events) in &self.parents {
			let pos = events.partition_point(|(at, _)| *at <= time + 1e-6);
			if pos > 0 {
				let target = events[pos - 1].1;
				if target.is_some() {
					undo.reparent(document, *referent, target);
				} else {
					detaches.push(*referent);
				}
			}
		}
		for referent in detaches.into_iter().rev() {
			undo.reparent(document, referent, Ref::none());
		}
		// every instance reference as its sets leave it (a beam's attachments)
		for (referent, property, events) in &self.refs {
			let pos = events.partition_point(|(at, _)| *at <= time + 1e-6);
			if pos > 0 {
				undo.set(document, *referent, property, Variant::Ref(events[pos - 1].1));
			}
		}
		for (referent, track) in self.ordered_attachments(document) {
			if let Some(local) = self.attachment_local(document, referent, track) {
				undo.set(document, referent, "CFrame", local);
			}
		}
		// forced switches over whatever switched, set or tweened Enabled
		for (referent, switches) in &self.forced {
			let pos = switches.partition_point(|(at, _)| *at <= time + 1e-6);
			if pos > 0 {
				undo.set(document, *referent, "Enabled", Variant::Bool(switches[pos - 1].1));
			}
		}
		Ok(undo)
	}

	/// Every instance whose state it changes at some moment: the moving targets (what hangs under
	/// them moves with them), every property's instance, every instance parented elsewhere and each
	/// of its new parents, every forced switch's instance, every instance whose references it sets.
	/// What it leaves alone is as in the file at every moment (video.rs: a root none of these is at,
	/// under or above is extracted once).
	pub fn touched(&self) -> Vec<Ref> {
		let mut touched: Vec<Ref> = self.tracks.iter().map(|track| track.referent).collect();
		touched.extend(self.channels.iter().map(|channel| channel.referent));
		for (referent, events) in &self.parents {
			touched.push(*referent);
			touched.extend(events.iter().map(|(_, parent)| *parent).filter(|parent| parent.is_some()));
		}
		touched.extend(self.forced.keys().copied());
		touched.extend(self.refs.iter().map(|(referent, ..)| *referent));
		touched
	}

	/// The channel of one property of one instance, if anything changes it.
	fn channel(&self, referent: Ref, property: &str) -> Option<&Channel> {
		self.channel_by_key.get(&(referent, property)).map(|&index| &self.channels[index])
	}

	/// What the playback last set or tweened a property to by `time` (events of the frame at `time` included); `None`
	/// before its first change, or when the playback never changes it.
	pub fn changed_value(&self, referent: Ref, property: &str, time: f32) -> Option<serde_json::Value> {
		self.channel(referent, property)?.at(time)
	}

	/// Every value the playback sets a property to, with its time, oldest first (a tween's pieces left out).
	pub fn change_times(&self, referent: Ref, property: &str) -> Vec<(f32, serde_json::Value)> {
		let states = self.channel(referent, property).map(|channel| channel.states.as_slice()).unwrap_or_default();
		states
			.iter()
			.filter_map(|(time, state)| match state {
				ChannelState::Value { json: Some(value), .. } => Some((*time, value.clone())),
				_ => None,
			})
			.collect()
	}

	/// What a property is at the playback's frames: each value it changes to, with the frame's time, oldest first. A
	/// keyframe tween's are its own values at its keys' frames (their times are rounded to 10 microseconds in a recording)
	/// and between them where each frame stands.
	pub(super) fn steps(&self, referent: Ref, property: &str) -> Vec<(f32, serde_json::Value)> {
		let Some(channel) = self.channel(referent, property) else {
			return Vec::new();
		};
		let keyed = &channel.sorted_keyframes;
		if channel.keyframes.is_none() && !channel.states.iter().any(|(_, state)| matches!(state, ChannelState::Tween { .. })) {
			return self.change_times(referent, property);
		}
		let last = self.grid.last().copied().unwrap_or(0.0);
		let end = keyed.last().map_or(last, |key| key.0);
		let further = (1..).map(|index| last + index as f32 / FRAME_RATE).take_while(|&frame| frame <= end + 1.0 / FRAME_RATE);
		let mut steps: Vec<(f32, serde_json::Value)> = Vec::new();
		for frame in self.grid.iter().copied().filter(|&frame| frame >= 0.0).chain(further) {
			if let Some(value) = channel.at(frame)
				&& steps.last().is_none_or(|(_, before)| *before != value)
			{
				steps.push((frame, value));
			}
		}
		steps
	}

	/// The playback's frames, to ten seconds past its last event.
	pub(super) fn frames_to_come(&self) -> &[f32] {
		&self.grid
	}

	/// What the file has a reference of an instance's name, and what the playback sets it to (time, instance: none for
	/// null), oldest first; `None` when it never sets it.
	pub(super) fn reference_steps(&self, referent: Ref, property: &str) -> Option<(Ref, &[(f32, Ref)])> {
		let &index = self.ref_by_key.get(&(referent, property))?;
		Some((self.named[index], &self.refs[index].2))
	}

	/// Every instance the playback parents elsewhere: where the file has it, and where it is put (none: out of the world),
	/// oldest first.
	pub(super) fn parent_steps(&self) -> impl Iterator<Item = (Ref, Ref, &[(f32, Ref)])> {
		self.parents.iter().zip(&self.homes).map(|((referent, changes), home)| (*referent, *home, changes.as_slice()))
	}

	/// What Roblox's own GUI is read from over the recording, made once for a local player and its stats.
	pub(super) fn chrome_track(&self, places: ChromePlaces, make: impl FnOnce() -> super::chrome::Track) -> std::sync::Arc<super::chrome::Track> {
		let mut kept = self.chrome.lock();
		match kept.as_ref() {
			Some((of, track)) if *of == places => track.clone(),
			_ => {
				let track = std::sync::Arc::new(make());
				*kept = Some((places, track.clone()));
				track
			}
		}
	}

	/// The value a property the playback changes holds in the file (or its class's default, when the file has none).
	pub fn file_value(&self, referent: Ref, property: &str) -> Option<serde_json::Value> {
		self.channel(referent, property)?.initial.clone()
	}

	/// Whether all it changes over time is the Lighting, what is in it, the Terrain's Clouds, and the
	/// post effects, Skies and Atmospheres it moves (which draw nothing in the world): what is drawn stays
	/// as in the file, and each moment needs only its Lighting read again (video.rs).
	pub fn changes_only_lighting(&self, document: &Document) -> bool {
		let clouds = document.clouds();
		let lit = |referent: Ref| -> bool {
			if document.dom.get_by_ref(referent).is_some_and(|instance| environment_class(instance.class.as_str())) {
				return true;
			}
			let mut current = referent;
			while let Some(instance) = document.dom.get_by_ref(current) {
				if Some(current) == document.lighting || Some(current) == clouds {
					return true;
				}
				current = instance.parent();
			}
			false
		};
		self.tracks.is_empty() && self.channels.iter().all(|channel| lit(channel.referent)) && self.parents.iter().all(|(referent, _)| lit(*referent)) && self.refs.iter().all(|(referent, ..)| lit(*referent))
	}

	/// Fills the extracted scene's history: each trail's points and each emitter's particles (when
	/// and where it emitted them). `document` is the model at the moment drawn (after `apply_state`),
	/// the scene extracted from it.
	pub fn apply_history(&self, document: &Document, scene: &mut Scene) {
		let _ = self.apply_history_timed(document, scene);
	}

	/// The share of its opacity a ForceField shows at `time` when it was shown after the playback's start
	/// (parented into the world, or set Visible, whichever came last), `None` for anything else: a Roblox
	/// client fades a ForceField in as a whole, its shield, rings and stars alike, one first parented in,
	/// one parented out and back and one set Visible again alike (0.747 on its exact frame clock,
	/// `fixtures/playback-timing.luau` "parentout3": its light 0.006 / 0.067 / 0.218 / 0.484 / 0.753 /
	/// 0.964 / 1.0 of its twin's 12 / 25 / 40 / 60 / 80 / 100 / 150 frames after, two sessions within
	/// 0.006). Its systems' opacity times smoothstep((t + 0.055) / 1.895) gives that light through r-object's
	/// blending and bloom (a shield's light grows as about the 1.4th power of its opacity) within 0.025 at
	/// 18 moments, 0.013 rms.
	fn forcefield_onset(&self, document: &Document, referent: Ref, time: f32) -> Option<f32> {
		const FROM: f32 = -0.055;
		const SPAN: f32 = 1.895;
		if document.dom.get_by_ref(referent).is_none_or(|instance| instance.class != "ForceField") {
			return None;
		}
		let start = -self.playback.prewarm;
		// the start of its present run in the world and of its present run of Visible
		let mut since = f32::NEG_INFINITY;
		for (_, spans) in world_spans(document, &self.parents, start, std::iter::once(referent)) {
			for pair in spans.windows(2) {
				if !pair[0].1 && pair[1].1 && pair[1].0 <= time + 1e-6 {
					since = since.max(pair[1].0);
				}
			}
		}
		if let Some(channel) = self.channel(referent, "Visible") {
			let visible = |t: f32| channel.at(t).or_else(|| channel.initial.clone()).and_then(|value| value.as_bool()).unwrap_or(true);
			for &(at, _) in &channel.events {
				if at <= time + 1e-6 && at > start && !visible(at - 1e-4) && visible(at) {
					since = since.max(at);
				}
			}
		}
		if since <= start {
			return None;
		}
		let x = ((time - since - FROM) / SPAN).clamp(0.0, 1.0);
		Some(x * x * (3.0 - 2.0 * x))
	}

	/// Where an emitter's particles start over time: the pose at `t` of the track that moves it times the pose's inverse at
	/// the moment drawn times the frame it emits from then (`parent_now`), with every history form ([`history_fast`]);
	/// that frame where nothing moves it.
	fn emitter_anchor(&self, track: Option<usize>, parent_now: Affine3A, time: f32) -> TrailAnchor {
		match track {
			None => TrailAnchor::Static { cframe: parent_now },
			Some(index) => TrailAnchor::Dynamic { track: index, inv: self.tracks[index].pose(time).inverse(), cframe: parent_now },
		}
	}

	/// Exact anchor for one Trail attachment at `time`: when the attachment rides a moving track
	/// without an overriding `CFrame` property channel, computes its time-invariant local transform
	/// relative to `tracks[index].pose(t)` directly from `document` (and `movers.part_in_track` for
	/// parts inside moving models) so [`TrailScan`] matches exact bits and hits the cache every frame.
	fn trail_anchor(&self, document: &Document, attachment: Ref, cframe: Affine3A, track: Option<usize>, time: f32) -> TrailAnchor {
		let Some(index) = track else {
			return TrailAnchor::Static { cframe };
		};
		let track_ref = self.tracks[index].referent;
		if self.channel(track_ref, "CFrame").is_none() {
			let mut cur = attachment;
			let mut local = Affine3A::IDENTITY;
			while let Some(instance) = document.dom.get_by_ref(cur) {
				if cur == track_ref {
					// Only `BasePart` and `Attachment` tracks share `tracks[index].pose(t)` as the
					// parent frame (`beams::world_cframe`); a `Model` track moves its `WorldPivotData`,
					// which frames its attachments only without a `PrimaryPart` (`beams::model_pivot`).
					if props::is_a(instance, "BasePart") || props::is_a(instance, "Attachment") {
						return TrailAnchor::Tracked { track: index, local };
					}
					break;
				}
				if props::is_a(instance, "Attachment") {
					local = props::cframe(instance, "CFrame").unwrap_or(Affine3A::IDENTITY) * local;
					cur = instance.parent();
					continue;
				}
				if props::is_a(instance, "BasePart") {
					if self.channel(cur, "CFrame").is_none()
						&& let Some(movers) = self.movers.get()
						&& let Some(&(part_track, part_offset)) = movers.part_in_track.get(&cur)
						&& part_track == index
					{
						return TrailAnchor::Tracked { track: index, local: part_offset * local };
					}
					break;
				}
				break;
			}
		}
		TrailAnchor::Dynamic { track: index, inv: self.tracks[index].pose(time).inverse(), cframe }
	}

	/// The applied document holds today's parents. Before a first move use the file's parent,
	/// including when the emitter itself moved between attachments.
	fn birth_parent(&self, document: &Document, referent: Ref, time: f32) -> Ref {
		if let Some(&index) = self.parent_by_ref.get(&referent) {
			let changes = &self.parents[index].1;
			let end = changes.partition_point(|(at, _)| *at <= time + 1e-6);
			return changes[..end].last().map_or(self.homes[index], |&(_, parent)| parent);
		}
		document.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent())
	}

	/// Two individually legal parent writes can close a loop. Check the final
	/// links together before applying them, without walking unrelated subtrees.
	fn check_parents(&self, document: &Document, children: impl Iterator<Item = Ref>) -> Result<()> {
		// Once a walk reaches a root, a later walk can stop as soon as it joins it.
		let mut visited = std::collections::HashMap::new();
		for (walk, mut current) in children.enumerate() {
			while current.is_some() {
				if let Some(previous) = visited.insert(current, walk) {
					if previous == walk {
						bail!("playback: cyclic parent assignment at {}", self.time);
					}
					break;
				}
				current = self.birth_parent(document, current, self.time);
			}
		}
		Ok(())
	}

	fn changing_mount(&self, at: Ref) -> bool {
		self.parent_by_ref.contains_key(&at) || self.ref_by_key.contains_key(&(at, "PrimaryPart"))
	}

	/// Use the file's mover assignment. The drawn parent may have changed.
	fn birth_track(&self, at: Ref) -> Option<usize> {
		self.track_by_ref.get(&at).copied()
			.or_else(|| self.moving_base.get(&at).copied().flatten())
			.or_else(|| self.movers.get()?.at_rest.get(&at).copied().flatten())
	}

	fn birth_primary(&self, document: &Document, model: Ref, time: f32) -> Option<Ref> {
		let primary = match self.reference_steps(model, "PrimaryPart") {
			Some((initial, changes)) => {
				let end = changes.partition_point(|(at, _)| *at <= time + 1e-6);
				changes[..end].last().map_or(initial, |&(_, part)| part)
			}
			None => props::reference(document.dom.get_by_ref(model)?, "PrimaryPart")?,
		};
		super::beams::primary_part(document, primary).map(|_| primary)
	}

	/// A property value takes precedence over Motion. Before the first set, use
	/// the file value, never a later override in the posed document.
	fn birth_pose(&self, document: &Document, at: Ref, property: &str, time: f32) -> Option<Affine3A> {
		let instance = document.dom.get_by_ref(at)?;
		let channel = self.channel(at, property);
		let frame = |value| match value {
			Variant::CFrame(frame) | Variant::OptionalCFrame(Some(frame)) => Some(props::to_affine(&frame)),
			_ => None,
		};
		if let Some(channel) = channel
			&& let Some(value) = live::channel_value(document, channel, time, props::get(instance, property)).ok()?
		{
			return frame(value);
		}
		if property == "CFrame" {
			if let Some(&index) = self.track_by_ref.get(&at) {
				return Some(self.tracks[index].pose(time));
			}
			if let Some(&(index, local)) = self.movers.get().and_then(|movers| movers.part_in_track.get(&at)) {
				return Some(self.tracks[index].pose(time) * local);
			}
		}
		let initial = match channel {
			Some(channel) => frame(channel.primary_variant(channel.initial.as_ref()?, None).ok()?)?,
			None => props::cframe(instance, property)?,
		};
		if property == "WorldPivotData" && let Some(index) = self.birth_track(at) {
			let track = &self.tracks[index];
			return Some(if track.referent == at {
				track.pose(time)
			} else {
				track.delta(time) * *self.movers.get()?.model_rest.get(&at)?
			});
		}
		Some(initial)
	}

	/// Visit the union of possible children once per implicit pivot. Include
	/// moved-out parts too. The union can contain cycles even in a valid clip.
	fn birth_box(&self, document: &Document, model: Ref) -> BirthBox {
		let children = self.birth_children.get_or_init(|| {
			let mut children = std::collections::HashMap::<Ref, Vec<Ref>>::new();
			for ((child, changes), &home) in self.parents.iter().zip(&self.homes) {
				for parent in std::iter::once(home).chain(changes.iter().map(|&(_, parent)| parent)) {
					children.entry(parent).or_default().push(*child);
				}
			}
			children
		});
		let mut bounds = BirthBox { fixed: Default::default(), parts: Vec::new() };
		let mut seen = std::collections::HashSet::new();
		let mut stack = vec![(model, false)];
		while let Some((at, moved)) = stack.pop() {
			if !seen.insert(at) {
				continue;
			}
			let Some(instance) = document.dom.get_by_ref(at) else { continue };
			let moved = moved || (at != model && self.parent_by_ref.contains_key(&at));
			stack.extend(instance.children().iter().map(|&child| (child, moved)));
			if let Some(extra) = children.get(&at) {
				stack.extend(extra.iter().map(|&child| (child, true)));
			}
			if !props::is_a(instance, "BasePart") {
				continue;
			}
			if moved || self.birth_track(at).is_some() || self.channel(at, "CFrame").is_some() || self.channel(at, "Size").is_some() {
				bounds.parts.push((at, moved));
			} else if let Some(frame) = props::cframe(instance, "CFrame") {
				bounds.fixed.add(frame, props::vec3(instance, "Size", Vec3::new(4.0, 1.0, 2.0)));
			}
		}
		bounds
	}

	fn birth_bounds(&self, document: &Document, model: Ref) -> std::sync::Arc<BirthBox> {
		self.birth_boxes.lock().entry(model).or_insert_with(|| std::sync::Arc::new(self.birth_box(document, model))).clone()
	}

	fn birth_box_center(&self, document: &Document, model: Ref, time: f32) -> Affine3A {
		let cached = self.birth_bounds(document, model);
		let mut bounds = cached.fixed;
		for &(part, moved) in &cached.parts {
			if moved {
				let parents = std::iter::successors(Some(part), |&at| {
					let parent = self.birth_parent(document, at, time);
					parent.is_some().then_some(parent)
				});
				if !parents.take(4096).any(|at| at == model) {
					continue;
				}
			}
			let Some(frame) = self.birth_pose(document, part, "CFrame", time) else { continue };
			let default = Vec3::new(4.0, 1.0, 2.0);
			let size = match self.channel(part, "Size") {
				Some(channel) => channel.part_size_at(time).unwrap_or(default),
				None => document.dom.get_by_ref(part).map_or(default, |instance| props::vec3(instance, "Size", default)),
			};
			bounds.add(frame, size);
		}
		Affine3A::from_translation(bounds.center())
	}

	/// Follow the spatial ancestry through non-spatial containers as beams::parent_frame does. Bound the walk
	/// even for a cyclic parent assignment at a frame the caller skipped.
	fn birth_chain<'a>(&'a self, document: &'a Document, emitter: Ref, time: f32) -> impl Iterator<Item = Ref> + 'a {
		let parent = self.birth_parent(document, emitter, time);
		std::iter::successors(Some(parent), move |&current| {
			let instance = document.dom.get_by_ref(current)?;
			if props::is_a(instance, "BasePart") || props::is_a(instance, "WorldRoot") {
				return None;
			}
			if props::is_a(instance, "Model") {
				return self.birth_primary(document, current, time);
			}
			let next = self.birth_parent(document, current, time);
			next.is_some().then_some(next)
		}).take(4096)
	}

	/// A property channel overrides Motion only once it has a value. A part's CFrame is
	/// absolute, an attachment's is local, and an attachment's Motion is already in world space.
	fn birth_frame(&self, document: &Document, emitter: Ref, time: f32) -> Option<Affine3A> {
		// Match beams::parent_frame: settle each parent's world pose before applying its
		// child. Combining a small tip with a large local offset first can erase the tip.
		let mut inner = [None, None];
		let mut above = Vec::new();
		let mut chain = self.birth_chain(document, emitter, time).peekable();
		let base = loop {
			let current = chain.next()?;
			let instance = document.dom.get_by_ref(current)?;
			if instance.class == "Terrain" || props::is_a(instance, "WorldRoot") {
				break Affine3A::IDENTITY;
			}
			let local = if props::is_a(instance, "Model") {
				let Some(&primary) = chain.peek() else {
					break self.birth_pose(document, current, "WorldPivotData", time)
						.unwrap_or_else(|| self.birth_box_center(document, current, time));
				};
				self.birth_pose(document, primary, "PivotOffset", time).unwrap_or(Affine3A::IDENTITY)
			} else if props::is_a(instance, "Attachment") || props::is_a(instance, "BasePart") {
				let frame = self.birth_pose(document, current, "CFrame", time).unwrap_or(Affine3A::IDENTITY);
				if props::is_a(instance, "BasePart") || (self.track_by_ref.contains_key(&current) && self.changed_value(current, "CFrame", time).is_none()) {
					break frame;
				}
				frame
			} else {
				if self.birth_parent(document, current, time).is_none() {
					break Affine3A::IDENTITY;
				}
				continue;
			};
			if let Some(slot) = inner.iter_mut().find(|slot| slot.is_none()) {
				*slot = Some(local);
			} else {
				above.push(local);
			}
		};
		Some(above.into_iter().rev().chain(inner.into_iter().rev().flatten()).fold(base, |world, local| world * local))
	}

	/// Where an emitter emits from at the moment drawn ([`EmitterPlace`]); None where its part has no frame.
	fn emitter_place(&self, document: &Document, emitter: &super::particles::ParticleEmitter, referent: Ref) -> Option<EmitterPlace> {
		// a legacy effect's system follows its mount (an Explosion's stays where it went off)
		let parent = emitter.mount.unwrap_or_else(|| document.dom.get_by_ref(referent).map(|instance| instance.parent()).unwrap_or_else(Ref::none));
		// an emitter outside a part or an attachment stays at the world's origin whatever moves
		// (vfx-model-emitter)
		let orphan = emitter.mount.is_none() && document.dom.get_by_ref(parent).is_none_or(|instance| !props::is_a(instance, "BasePart") && !props::is_a(instance, "Attachment"));
		let fixed = emitter.mount.is_some_and(|mount| mount.is_none()) || orphan;
		let parent_now = if fixed {
			emitter.cframe
		} else {
			let frame = rest_cframe(document, parent)?;
			// a legacy effect's system keeps its own frame on the mount (its offset along the effect's up
			// axis, the turn a system emitting outwards takes): scene::legacy made it from the same rest
			if emitter.mount.is_some() { emitter.cframe } else { frame }
		};
		let track = if fixed { None } else { self.track_of(document, parent) };
		let mut historical = emitter.mount.is_none() && !fixed
			&& (self.parent_by_ref.contains_key(&referent)
				|| self.birth_chain(document, referent, self.time).any(|at| {
					self.channel(at, "CFrame").is_some() || self.changing_mount(at)
						|| self.channel(at, "WorldPivotData").is_some()
						|| document.dom.get_by_ref(at).is_some_and(|instance| {
							// A moving folder carries parts below it, but supplies no
							// frame to an attachment between it and a part above it.
							if instance.class == "Folder" && self.track_by_ref.contains_key(&at) {
								return true;
							}
							props::is_a(instance, "Model") && !props::is_a(instance, "WorldRoot")
								&& match self.birth_primary(document, at, self.time) {
									Some(part) => self.birth_track(part).is_some() || track.is_some() || self.channel(part, "PivotOffset").is_some(),
									None => self.movers.get().is_some_and(|movers| movers.model_rest.contains_key(&at))
										|| (props::cframe(instance, "WorldPivotData").is_none()
											&& (!self.parents.is_empty() || !self.tracks.is_empty() || !self.channels.is_empty())),
								}
						})
				}));
		// Inverting today's pose loses small birth coordinates when a moving part parks
		// far away. Use the track directly, or its one fixed attachment offset. Longer
		// chains need birth_frame to compose their offsets in parent order.
		let target = track.filter(|_| !historical && emitter.mount.is_none()).map(|index| self.tracks[index].referent);
		let anchor = match target {
			Some(id) if parent == id || (emitter.attachment && document.dom.get_by_ref(parent)?.parent() == id) => {
				self.trail_anchor(document, parent, parent_now, track, self.time)
			}
			_ => {
				if emitter.attachment && let Some(instance) = target.and_then(|id| document.dom.get_by_ref(id)) {
					historical = props::is_a(instance, "BasePart") || props::is_a(instance, "Attachment");
				}
				self.emitter_anchor(track, parent_now, self.time)
			}
		};
		Some(EmitterPlace { parent, parent_now, track, anchor, historical, fixed })
	}

	/// One emitter's particles at the moment drawn ([`Resolved::apply_history_timed`]), and the substeps its Rate's
	/// scan took. A live scene's emitter with the fast forms keeps its own scan and view and what this worked out
	/// (`kept`: [`live_emitters::Kept`]); otherwise the resolution's maps hold them.
	fn emitter_history(&self, document: &Document, emitter: &mut super::particles::ParticleEmitter, mut kept: Option<&mut live_emitters::Kept>) -> u64 {
		let time = self.time;
		let empty_timeline = Timeline::default();
		let Some(referent) = emitter.referent else {
			return 0;
		};
		// (only legacy effects' systems have a mount)
		if emitter.mount.is_some()
			&& let Some(shown) = self.forcefield_onset(document, referent, time)
		{
			for key in &mut emitter.transparency {
				key.1 = 1.0 - shown * (1.0 - key.1);
				key.2 *= shown;
			}
		}
		let base_timeline = self.timelines.get(&referent).unwrap_or(&empty_timeline);
		let Some(EmitterPlace { parent, parent_now, track, anchor, historical, fixed }) = self.emitter_place(document, emitter, referent) else {
			return 0;
		};
		let mount = EmitterFrames { anchor: &anchor, source: historical.then_some((document, referent)) };
		let frame_at = |t: f32| mount.sample(self, t);
		// LockedToPart particles stay behind once physics moves the part (Motion::physics_from)
		let physics = track.and_then(|index| self.tracks[index].physics_from).filter(|&from| emitter.locked_to_part && time > from);
		let follow_of = |born: f32| physics.map(|from| frame_at(born.max(from)));
		// a part emitter spawns over the part's size at the time (an attack run: a burst at 0 from
		// parts tweened from 0.001 to 20 studs leaves from their centre); a legacy effect's own size
		let size_index = if emitter.mount.is_none() { self.channel_by_key.get(&(parent, "Size")).copied() } else { None };
		let size_channel = size_index.map(|index| &self.channels[index]);
		let size_at = |t: f32| -> Vec3 { mount.size_at(self, emitter, size_channel, t) };
		let pushed = |t: f32| self.pushed(track, t);
		let velocity_at = |t: f32| if pushed(t) { (Vec3::from(frame_at(t + 1.0 / 120.0).translation) - Vec3::from(frame_at(t - 1.0 / 120.0).translation)) * 60.0 } else { Vec3::ZERO };
		// out of the viewer's view the emitter's clock stands still: it neither emits nor ages
		// In a live slot the view owns the previous mask. Elsewhere the scan carries it.
		let had_view = kept.as_ref().is_some_and(|slot| slot.view.is_some());
		let watched_tl = match kept.as_deref_mut() {
			Some(kept) if !self.playback.viewer.is_empty() => {
				let live = self.live.as_deref().expect("a kept emitter is a live scene's");
				let version = live.version(referent);
				let key = live::view_key(self, emitter, mount, size_channel);
				// (one that left the scene and came back goes on from the scan it left: [`live_emitters::LiveEmitters::align`])
				let view = kept.view.get_or_insert_with(|| live.views.lock().remove(&(referent, system_key(emitter))).unwrap_or_else(live::ViewScan::new));
				let (timeline, revised) = view.advance(self, live, || base_timeline, emitter, mount, size_channel, Some(key), version);
				if revised {
					kept.rate = None;
					self.scans.lock().remove(&(referent, system_key(emitter)));
				}
				Some(timeline.clone())
			}
			_ => self.watched_timeline(referent, base_timeline, emitter, mount, size_channel),
		};
		let timeline = watched_tl.as_deref().unwrap_or(base_timeline);
		let start = -self.playback.prewarm;
		let now = timeline.particle_time(start, time);
		let spawn_now = timeline.spawn_time(start, time);
		let cleared = timeline.last_clear(time).unwrap_or(f32::NEG_INFINITY);
		let longest = self.longest_born(emitter, referent);
		let mut births = Vec::new();
		// (each birth's frame, and for Dynamic anchors its cached track poses [t, t+1/120, t-1/120], for a kept emitter)
		let mut birth_frames: Vec<f32> = Vec::new();
		let mut birth_poses: Vec<[Affine3A; 3]> = Vec::new();
		let keeping = kept.is_some();
		let keeping_dynamic = keeping && !historical && matches!(anchor, TrailAnchor::Dynamic { .. });
		let sample_birth = |at: f32| -> (Affine3A, Vec3, Option<[Affine3A; 3]>) {
			if keeping_dynamic && let TrailAnchor::Dynamic { track, inv, cframe } = anchor {
				let p0 = self.tracks[track].pose(at);
				let p1 = self.tracks[track].pose(at + 1.0 / 120.0);
				let p2 = self.tracks[track].pose(at - 1.0 / 120.0);
				let cf = (p0 * inv) * cframe;
				let vel = if pushed(at) { (Vec3::from(((p1 * inv) * cframe).translation) - Vec3::from(((p2 * inv) * cframe).translation)) * 60.0 } else { Vec3::ZERO };
				(cf, vel, Some([p0, p1, p2]))
			} else {
				(frame_at(at), velocity_at(at), None)
			}
		};
		// each particle's place among the emitter's spawns: the burst particles before a burst, and (once
		// Rate's scan has passed it) the Rate spawns before it
		let per_burst = emitter.emit_count.unwrap_or(1) as u64;
		let mut bursts_before = Vec::with_capacity(timeline.emits.len() + 1);
		let (ordinal, particles) = self.live.as_ref().and_then(|live| live.prior.get(&referent)).copied().unwrap_or_default();
		bursts_before.push(particles * per_burst);
		for emitted in &timeline.emits {
			bursts_before.push(bursts_before[bursts_before.len() - 1] + emitted.count as u64 * per_burst);
		}
		let mut burst_births: Vec<(usize, usize)> = Vec::new();
		for (burst, emitted) in timeline.emits.iter().enumerate() {
			let (at, count) = (emitted.at, emitted.count);
			if at > time + 1e-6 || at < cleared {
				continue;
			}
			let pt = timeline.particle_time(start, at);
			let spawned = timeline.spawn_time(start, at);
			// where its part or attachment is at the burst's frame, whatever moved it between Emit calls
			// in that frame: a Roblox client spawns an Emit's particles at its next particle step
			// ([`Action::cframe`])
			let (cframe, velocity, poses) = sample_birth(at);
			let size = size_at(at);
			for index in 0..count * emitter.emit_count.unwrap_or(1) {
				burst_births.push((births.len(), burst));
				births.push(Birth { at, born: pt, spawned, cframe, velocity, stream: (1 << 40) + ((ordinal + burst as u64) << 20) + index as u64, index: bursts_before[burst] + index as u64, size, follow: follow_of(at) });
				if keeping {
					birth_frames.push(at);
					if let Some(p) = poses {
						birth_poses.push(p);
					}
				}
			}
		}
		let burst_count = births.len();
		let mut substeps_taken = 0u64;
		let mut scanned: Option<(bool, bool)> = None;
		// Rate: Studio's per-frame accumulator, in step across emitters (particle-emission rate,
		// particle-moving stream: the particles sit where the emitter was at frames). Each frame's
		// step spawns with the state of the frame before: an emitter enabled in a frame adds Rate times
		// each later step's particle time and emits a particle at that frame for every whole one, the
		// frame it is disabled in still counts, and a TimeScale set in a frame spawns at the old one
		// for that step (particle-rate-edges: Rate 4 enabled at 0.37 s emits in the frame of its
		// disabling at 1.62 s; frozen emitters still spawn in the freezing frame). A step counts up to
		// 1/60 s in its own frame and the rest with the next frame (particle-rate-start: Rates 2-18
		// from the first frame and from 0.3 s, 22 ms frames: Studio's particles a frame younger where a
		// long frame crossed a whole one by less than its excess over 1/60 s; 155 of 166 ages, 109
		// before). That rest is the frame's, not the emitter's: an emitter enabled in a long frame
		// counts the frame's excess with the next one too (particle-rate-fast: Rates 4-65 enabled at 0.2
		// s in three captures; their particles' ages fit a head start of the enabling frame's excess
		// over 1/60 s, 0 / 5.1 / 7.0 ms there, 102 of 112 against 90 without it). The first frame's
		// own step is not recorded, so emitters enabled in it (from the file, or by an action at 0)
		// start without one: Studio's there fit head starts of 8, 0 and 21 ms in the three captures
		if emitter.rate > 0.0 {
			// births already dead at the moment drawn take no room under the cap: counted from 0, Rate
			// 400 filled it with particles long gone by 10.2 s and the emitter stopped (map
			// clips from 10 s: a map's Specks thinned to none, 4,718 particles to 1,464)
			let monotonic = timeline.time_curve.valid_for(start) && timeline.time_curve.monotonic;
			let scan_key = (referent, system_key(emitter));
			// Advance strictly forward from the previous moment's live-birth ring when valid,
			// so already-scanned grid frames are never replayed.
			let resume = if monotonic {
				let scan = match kept.as_deref_mut() {
					// (or the one a resolution made anew took up: [`Resolved::resume`])
					Some(kept) => kept.rate.take().or_else(|| self.scans.lock().remove(&scan_key)),
					None => self.scans.lock().remove(&scan_key),
				};
				scan.filter(|scan| {
					!scan.capped
						&& (had_view || scan.mask.is_some()) == watched_tl.is_some()
						&& scan.mask.as_ref().is_none_or(|old| old.same_clocks_before(timeline, scan.time))
						&& scan.time <= time
						&& scan.rate.to_bits() == emitter.rate.to_bits()
						&& scan.longest.to_bits() == longest.to_bits()
						&& scan.index <= self.frames.len()
						// A switch on the last frame affects the next step. A newly
						// arrived burst must precede Rate births on its own frame.
						&& scan.previous.is_none_or(|frame| timeline.enabled_at(frame) == scan.on)
						&& scan.live.back().is_none_or(|last| {
							timeline.emits.get(scan.burst_rates.len()).is_none_or(|burst| burst.at > last.frame + 1e-6)
						})
				})
			} else {
				None
			};
			let mut scan = resume.unwrap_or_else(|| RateScan::new(time, emitter.rate, longest));
			// the bursts at or before a frame come before its Rate spawns
			let through = |frame: f32| bursts_before[timeline.emits.partition_point(|emitted| emitted.at <= frame + 1e-6)];
			let substeps = scan.step(&self.frames, timeline, start, now, cleared, longest, f64::from(emitter.rate), monotonic, |frame, pt, cur_s, stream| {
				if births.len() < 4096 {
					births.push(Birth {
						at: frame,
						born: pt,
						spawned: cur_s,
						cframe: frame_at(frame),
						velocity: velocity_at(frame),
						stream,
						index: stream - 1 + through(frame),
						size: size_at(frame),
						follow: follow_of(frame),
					});
				}
			});
			let capped = scan.capped;
			if monotonic {
				for birth in &scan.live {
					if births.len() >= 4096 {
						break;
					}
					let (cframe, velocity, poses) = sample_birth(birth.frame);
					births.push(Birth {
						at: birth.frame,
						born: birth.pt,
						spawned: birth.cur_s,
						cframe,
						velocity,
						stream: birth.stream,
						index: birth.stream - 1 + through(birth.frame),
						size: size_at(birth.frame),
						follow: follow_of(birth.frame),
					});
					if keeping {
						birth_frames.push(birth.frame);
						if let Some(p) = poses {
							birth_poses.push(p);
						}
					}
				}
			}
			// a burst the scan has not reached comes after every Rate spawn so far
			for (at_birth, burst) in burst_births.drain(..) {
				births[at_birth].index += scan.burst_rates.get(burst).copied().unwrap_or(scan.stream);
			}
			if monotonic {
				(scan.time, scan.rate, scan.longest) = (time, emitter.rate, longest);
				scan.mask = if kept.is_none() { watched_tl.clone() } else { None };
				match kept.as_deref_mut() {
					Some(kept) => kept.rate = Some(scan),
					None => {
						self.scans.lock().insert(scan_key, scan);
					}
				}
			}
			substeps_taken = substeps;
			scanned = Some((monotonic, capped));
		}
		emitter.cframe = parent_now;
		emitter.clocks = (now, spawn_now);
		if let Some(kept) = kept {
			// (it goes on from here next frame whenever Rate's scan goes on and the clock never runs back,
			// including Dynamic moving emitters which refresh living births with exact `(pose * inv) * cframe` arithmetic)
			let incremental = self.fast
				&& emitter.mount.is_none()
				&& physics.is_none()
				&& scanned.is_none_or(|(monotonic, capped)| monotonic && !capped)
				&& timeline.time_curve.valid_for(start)
				&& timeline.time_curve.monotonic;
			kept.worked = Some(live_emitters::Worked {
				props: live_emitters::signature(emitter),
				parent,
				fixed,
				track,
				anchor,
				historical,
				chain: live_emitters::place_chain(document, parent, track.map(|index| self.tracks[index].referent)),
				size_index,
				version: self.live.as_deref().map_or(0, |live| live.version(referent)),
				cleared,
				longest,
				incremental,
				bursts: burst_count,
				burst_next: timeline.emits.partition_point(|emitted| emitted.at <= time + 1e-6),
				frames: birth_frames.into(),
				poses: birth_poses.into(),
				bursts_before,
				stream: kept.rate.as_ref().map_or(0, |scan| scan.stream),
			});
		}
		emitter.births = Some(std::sync::Arc::new(births.into()));
		substeps_taken
	}

	/// Whether the physics moves what `track` carries at `t`: a part moved by its CFrame has no velocity of its own.
	fn pushed(&self, track: Option<usize>, t: f32) -> bool {
		track.and_then(|index| self.tracks[index].physics_from).is_some_and(|from| t >= from)
	}

	/// When an attachment of `trail` last became another one, at or before `time`: the trail starts anew there.
	fn reattached(&self, trail: Ref, time: f32) -> f32 {
		["Attachment0", "Attachment1"].into_iter().filter_map(|name| self.reference_steps(trail, name)).fold(f32::NEG_INFINITY, |last, (first, events)| {
			let end = events.partition_point(|(at, _)| *at <= time + 1e-6);
			// Skip repeated writes of the same attachment.
			for index in (0..end).rev() {
				let (at, named) = events[index];
				let previous = if index == 0 { first } else { events[index - 1].1 };
				if named != previous {
					return last.max(at);
				}
			}
			last
		})
	}

	/// The longest life a particle still out may have: a changed Lifetime leaves those emitted before as they are.
	fn longest_born(&self, emitter: &super::particles::ParticleEmitter, referent: Ref) -> f32 {
		if emitter.mount.is_none() && self.channel(referent, "Lifetime").is_some() { crate::render::particles::LONGEST_LIFE } else { emitter.lifetime.0.max(emitter.lifetime.1) }
	}

	/// What the particles of `emitter` were emitted with, where Lifetime, Speed, Rotation, RotSpeed or what [`Launch`] holds changed while
	/// any still out was: these go for "newly emitted particles" only. By the recording's time: the emitter's clock stands still out of the view and at
	/// TimeScale 0, where what it was set to before a particle and after it would share one moment.
	fn born_with(&self, document: &Document, emitter: &super::particles::ParticleEmitter) -> Option<std::sync::Arc<[(f32, super::particles::BornWith)]>> {
		let referent = emitter.referent?;
		// a Smoke's puffs keep the Size they were emitted at; of the other legacy effects nothing is kept
		let smoke = emitter.mount.is_some() && document.dom.get_by_ref(referent).is_some_and(|instance| instance.class == "Smoke");
		if emitter.mount.is_some() && !smoke {
			return None;
		}
		const NAMES: [&str; 11] = ["Lifetime", "Speed", "Rotation", "RotSpeed", "SpreadAngle", "EmissionDirection", "Shape", "ShapeInOut", "ShapeStyle", "ShapePartial", "VelocityInheritance"];
		let size = if smoke { self.channel(referent, "Size") } else { None };
		let channels = NAMES.map(|name| if smoke { None } else { self.channel(referent, name) });
		if size.is_none() && channels.iter().all(Option::is_none) {
			return None;
		}
		// (a burst's births stay when they are gone)
		let out = |birth: &&Birth| emitter.age(birth) <= crate::render::particles::LONGEST_LIFE;
		let oldest = emitter.births.as_ref()?.iter().filter(out).map(|birth| birth.at).reduce(f32::min)?;
		// the moments any of them may have changed: a set's own, and each frame of a tween
		let mut moments = vec![f32::NEG_INFINITY];
		for channel in channels.iter().flatten().chain(&size) {
			for (index, (at, state)) in channel.states.iter().enumerate().filter(|(_, (at, _))| *at <= self.time + 1e-6) {
				moments.push(*at);
				if matches!(state, ChannelState::Tween { .. }) {
					let until = channel.states.get(index + 1).map_or(self.time, |next| next.0.min(self.time));
					moments.extend(self.frames.iter().copied().filter(|frame| frame > at && *frame <= until));
				}
			}
			if channel.keyframes.is_some() {
				moments.extend(self.frames.iter().copied());
			}
		}
		moments.sort_by(f32::total_cmp);
		moments.dedup();
		let pair = |channel: Option<&Channel>, t: f32, now: (f32, f32)| -> (f32, f32) {
			let Some(channel) = channel else { return now };
			let value = if t.is_finite() { channel.at(t) } else { None };
			let number = |value: &serde_json::Value| value.as_f64().map(|value| value as f32);
			match value.as_ref().or(channel.initial.as_ref()) {
				Some(serde_json::Value::Array(ends)) if ends.len() == 2 => number(&ends[0]).zip(number(&ends[1])).unwrap_or(now),
				Some(value) => number(value).map_or(now, |value| (value, value)),
				None => now,
			}
		};
		let range = |index: usize, t: f32, now: (f32, f32)| pair(channels[index], t, now);
		let number = |index: usize, t: f32, now: f32| range(index, t, (now, now)).0;
		let item = |index: usize, t: f32, now: u32| number(index, t, now as f32).max(0.0) as u32;
		let launch = |t: f32| super::particles::Launch {
			spread_angle: glam::Vec2::from(range(4, t, emitter.spread_angle.into())),
			emission_direction: item(5, t, emitter.emission_direction),
			shape: item(6, t, emitter.shape),
			shape_in_out: item(7, t, emitter.shape_in_out),
			shape_style: item(8, t, emitter.shape_style),
			shape_partial: number(9, t, emitter.shape_partial),
			velocity_inheritance: number(10, t, emitter.velocity_inheritance),
		};
		let smoke_start = |t: f32| super::legacy::smoke_start(pair(size, t, (1.0, 1.0)).0.clamp(0.1, 100.0));
		let now = smoke_start(self.time);
		let mut changes: Vec<(f32, super::particles::BornWith)> = Vec::new();
		// from what the oldest particle out was emitted with on
		let first = moments.partition_point(|t| *t <= oldest + 1e-6).max(1) - 1;
		for &t in &moments[first..] {
			let size_add = if smoke { smoke_start(t) - now } else { 0.0 };
			let with = super::particles::BornWith { lifetime: range(0, t, emitter.lifetime), speed: range(1, t, emitter.speed), rotation: range(2, t, emitter.rotation), rot_speed: range(3, t, emitter.rot_speed), size_add, launch: launch(t) };
			if changes.last().is_none_or(|(_, last)| *last != with) {
				changes.push((t, with));
			}
		}
		(changes.len() > 1).then(|| changes.into())
	}

	/// Where a trail's two attachments are over time ([`Resolved::trail_anchor`]).
	fn trail_anchors(&self, document: &Document, trail: &super::trails::Trail) -> (TrailAnchor, TrailAnchor) {
		let track0 = self.track_of(document, trail.attachment0);
		let track1 = self.track_of(document, trail.attachment1);
		(self.trail_anchor(document, trail.attachment0, trail.cframe0, track0, self.time), self.trail_anchor(document, trail.attachment1, trail.cframe1, track1, self.time))
	}

	/// A trail's points at the moment drawn ([`Resolved::apply_history_timed`]), its attachments anchored so: its scan
	/// (`kept`, where it holds) taken on through the frames not scanned yet, and what the next moment goes on from.
	fn trail_history(&self, trail: &mut super::trails::Trail, anchor0: TrailAnchor, anchor1: TrailAnchor, kept: Option<TrailScan>, next_frame: Option<f32>) -> TrailScan {
		let time = self.time;
		let empty_timeline = Timeline::default();
		let timeline = self.timelines.get(&trail.referent).unwrap_or(&empty_timeline);
		let sample = |t: f32| -> TrailPoint {
			let cframe0 = anchor0.sample(&self.tracks, t);
			let cframe1 = anchor1.sample(&self.tracks, t);
			TrailPoint {
				time: t,
				position0: Vec3::from(cframe0.translation),
				position1: Vec3::from(cframe1.translation),
				starts_strip: false,
			}
		};
		let middle = |point: &TrailPoint| (point.position0 + point.position1) * 0.5;
		let moved = |from: &TrailPoint, to: &TrailPoint| from.position0.distance(to.position0).max(from.position1.distance(to.position1));
		// MinLength as it stood at each frame: "changing this property will only affect new segments that are drawn; any old
		// segments that have already been drawn will maintain their current length"
		// (create.roblox.com/docs/reference/engine/classes/Trail#MinLength)
		let min_channel = self.channel(trail.referent, "MinLength");
		let min_before = min_channel.and_then(|channel| channel.initial.as_ref()).and_then(|value| value.as_f64()).map(|value| value as f32);
		let min_now = trail.min_length;
		let min_at = |frame: f32| -> f32 { min_channel.map_or(min_now, |channel| channel.at_f32(frame).or(min_before).unwrap_or(min_now)) };
		// With MinLength over 0 the newest point follows the attachments, keeping the time it was made,
		// until it is MinLength from the point before (or there is none): then it stays, and the next
		// frame makes a new one where the attachments are, checked at once. So a point is as old as the
		// frame after the one before it was left: a frame older than its place where MinLength is two
		// frames of the motion, three where it is four, none where it is under a frame's. Far off the
		// spacing grows as the effects' level of detail falls, MinLength / max(lod, 0.1) by the distance
		// from the camera (trail-minlength, trail-lod: Studio's trails 40 to 2,365 studs off read so,
		// rms 0.017-0.030 of their opacity along them where r-object's points at their own frames read 0.044
		// near and 0.40 far, the far ones' heads already half opaque and their tails cut short;
		// `fixtures/draw-order.luau` "minlength" in a Roblox client: MinLength 2 and 4 at 60 studs 0.024-
		// 0.034 against 0.055-0.11, MinLength 6 at 600 studs, spaced twice it, 0.027-0.031 against 0.12,
		// MinLength 0.05 and 0 as before). MinLength 0 keeps a point each frame the attachments moved.
		let viewer = &self.playback.viewer;
		let trail_eye = self.playback.trail_eye.map(Vec3::from);
		let spacing = |point: &TrailPoint, frame: f32| -> f32 {
			let eye = if viewer.is_empty() {
				trail_eye
			} else {
				let c = &viewer[viewer.partition_point(|key| key.at <= frame + 1e-4).saturating_sub(1)].cframe;
				Some(Vec3::new(c[0], c[1], c[2]))
			};
			let min_length = min_at(frame).max(1e-4);
			eye.map_or(min_length, |eye| min_length / crate::render::distance_lod(eye.distance(middle(point))).max(TRAIL_LOD_FLOOR))
		};
		let lifetime = trail.lifetime.max(0.0);
		// Even when both ends match the last draw, one may have changed and changed back between draws.
		let from = self.reattached(trail.referent, time);
		let (mut points, mut previous, mut fresh, mut pending, first, mut dropped_before, mut cut_for) = match kept {
			Some(scan)
				if scan.time <= time
					&& from <= scan.time + 1e-6
					&& scan.index <= self.frames.len()
					&& scan.attachment0 == trail.attachment0
					&& scan.attachment1 == trail.attachment1
					&& (min_channel.is_some() || scan.min_length.to_bits() == trail.min_length.to_bits())
					&& scan.anchor0.bits_eq(&anchor0)
					&& scan.anchor1.bits_eq(&anchor1)
					// (the points it let go of are expired under this Lifetime too)
					&& lifetime <= scan.cut_for =>
			{
				(scan.points, scan.previous, scan.fresh, scan.pending, scan.index, scan.dropped, scan.cut_for)
			}
			_ => (Vec::new(), f32::NEG_INFINITY, true, None, self.frames.partition_point(|&frame| frame < from - 1e-6), 0.0f32, f32::INFINITY),
		};
		if first == 0 && crate::testing::on() {
			self.trail_full_scans.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
		}
		let mut idx = first;
		while idx < self.frames.len() {
			if crate::testing::on() {
				self.trail_frames_scanned.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
			}
			let frame = self.frames[idx];
			// Clear() drops what the trail left so far
			if timeline.cleared_between(previous, frame) {
				points.clear();
				pending = None;
				(dropped_before, cut_for) = (0.0, f32::INFINITY);
			}
			previous = frame;
			if !timeline.enabled_at(frame) {
				fresh = true;
				// a disabled trail keeps the point that was following its attachments where it was
				if let Some(point) = pending.take() {
					points.push(point);
				}
				// Fast-skip contiguous disabled spans while keeping Clear() state exact.
				let next_idx = match timeline.next_enabled_after(frame) {
					Some(next_on) => idx + 1 + self.frames[idx + 1..].partition_point(|&f| f < next_on - 1e-6),
					None => self.frames.len(),
				};
				if next_idx > idx + 1 {
					let last_skipped = self.frames[next_idx - 1];
					if timeline.cleared_between(previous, last_skipped) {
						points.clear();
						(dropped_before, cut_for) = (0.0, f32::INFINITY);
					}
					previous = last_skipped;
				}
				idx = next_idx;
				continue;
			}
			idx += 1;
			let mut point = sample(frame);
			if min_at(frame) > 0.0 {
				// the point following the attachments moves with them, or a new one starts there
				let point = match pending.take() {
					Some(following) => TrailPoint { position0: point.position0, position1: point.position1, ..following },
					None => TrailPoint { starts_strip: fresh, ..point },
				};
				fresh = false;
				if point.starts_strip || points.last().is_none_or(|last| moved(last, &point) >= spacing(&point, frame)) {
					points.push(point);
				} else {
					pending = Some(point);
				}
				continue;
			}
			// (MinLength 0 from here on: the point that was following the attachments stays where it was)
			points.extend(pending.take());
			// a new point once either attachment moved from the last one
			if !fresh
				&& let Some(last) = points.last()
				&& moved(last, &point) < 1e-4
			{
				continue;
			}
			point.starts_strip = fresh;
			fresh = false;
			points.push(point);
		}
		// (the history kept for the next frame: these, less what this moment drops below)
		let scanned = points.len();
		// the head follows the attachments while enabled, unless the very next grid frame disables or
		// clears the trail (a pooled part parked offscreen on its disable frame must not pull the head
		// partway to the park position at moments just before that frame)
		let stopping = next_frame.is_some_and(|next| !timeline.enabled_at(next) || timeline.cleared_between(previous, next));
		if let Some(mut following) = pending {
			// the point following the attachments is the head, as old as when it was made
			if timeline.enabled_at(time) && !stopping {
				let now = sample(time);
				following.position0 = now.position0;
				following.position1 = now.position1;
			}
			points.push(following);
		} else if timeline.enabled_at(time)
			&& !stopping
			&& let Some(last) = points.last()
			&& last.time < time - 1e-6
		{
			let head = sample(time);
			if moved(last, &head) > 1e-4 {
				points.push(head);
			}
		}
		// points older than Lifetime are gone
		let mut dropped = dropped_before;
		let mut drop_count = 0usize;
		// the last of the history's points dropped here, and the ribbon's length behind it: the history
		// starts there from now on (TrailScan). Its own length to the point after it is not kept: that
		// point may be the head, which moves
		let mut kept_from = (0usize, dropped_before);
		while points.len() - drop_count > 1 && time - points[drop_count].time > lifetime {
			if drop_count < scanned {
				kept_from = (drop_count, dropped);
			}
			let gone = &points[drop_count];
			let next = &points[drop_count + 1];
			if !next.starts_strip {
				dropped += middle(gone).distance(middle(next));
			}
			drop_count += 1;
		}
		if kept_from.0 > 0 {
			cut_for = cut_for.min(lifetime);
		}
		let scan = TrailScan {
			time,
			index: self.frames.len(),
			attachment0: trail.attachment0,
			attachment1: trail.attachment1,
			anchor0,
			anchor1,
			min_length: trail.min_length,
			previous,
			fresh,
			points: points[kept_from.0..scanned].to_vec(),
			pending,
			dropped: kept_from.1,
			cut_for,
		};
		if drop_count > 0 {
			points.drain(..drop_count);
			points[0].starts_strip = true;
		}
		if points.len() == 1 && time - points[0].time > lifetime {
			points.clear();
		}
		// MaxLength keeps the newest points within that many studs of the head, whole points
		// (trail-shape maxlength: 3 studs of 0.267-stud steps leave 11 of them, 2.935 studs)
		if trail.max_length > 0.0 {
			let mut length = 0.0;
			for index in (1..points.len()).rev() {
				if points[index].starts_strip {
					continue;
				}
				let step = middle(&points[index]).distance(middle(&points[index - 1]));
				if length + step > trail.max_length + 1e-4 {
					dropped += points[..index].windows(2).filter(|pair| !pair[1].starts_strip).map(|pair| middle(&pair[0]).distance(middle(&pair[1]))).sum::<f32>() + step;
					points.drain(..index);
					points[0].starts_strip = true;
					break;
				}
				length += step;
			}
		}
		trail.points = points;
		trail.time = time;
		trail.dropped_length = dropped;
		scan
	}

	/// A beam's TextureSpeed scroll at the moment drawn ([`Resolved::apply_history_timed`]): its scan (`kept`, where it
	/// holds) taken on through the frames not scanned yet, and the texture's offset now. Before the playback first changes
	/// the speed, the beam scrolls at the file's (the channel's initial value): a beam held at TextureSpeed 0 keeps the
	/// scroll it built up, as a Roblox client's does (the scene board's animated-textures beams, held and slowed to
	/// 0.0001 alike). The scroll starts at moment 0, in a recording of play too: a speed a script sets after k
	/// RenderSteppeds finds the texture moved by (k - 1) / 60 s (a Roblox client 0.751, the same beams: k = 10, 30
	/// and 45, speeds 0.5 to 3.3 either way, each TextureMode). A client 0.747's recordings had it a frame less, and
	/// recordings of play started a frame later for it.
	fn beam_scroll(&self, beam: &super::beams::Beam, kept: Option<BeamScan>) -> (BeamScan, f32) {
		self.scan_beam(beam.referent, beam.texture_speed, beam.texture.is_some(), kept, &self.frames, self.time)
	}

	/// Also used before trimming a live recording, including beams with no drawable endpoints.
	fn scan_beam(&self, referent: Ref, speed: f32, textured: bool, kept: Option<BeamScan>, frames: &[f32], time: f32) -> (BeamScan, f32) {
		let empty_timeline = Timeline::default();
		let timeline = self.timelines.get(&referent).unwrap_or(&empty_timeline);
		let speed_channel = self.channel(referent, "TextureSpeed");
		let initial = speed_channel.filter(|_| beam_scroll_kept()).and_then(|channel| channel.initial.as_ref()).and_then(|value| value.as_f64()).map(|value| value as f32);
		let speed_at = |t: f32| -> f32 { speed_channel.and_then(|channel| channel.at_f32(t)).or(initial).unwrap_or(speed) };
		// With the file speed known, a later change does not affect the steps already taken.
		// A parked scan can be older than the prefix that now stands in for discarded channel states.
		let valid = |scan: &BeamScan| scan.time <= time && scan.index <= frames.len() && (initial.is_some() || scan.speed.to_bits() == speed.to_bits());
		let prefix = self.beam_prefixes.get(&referent).copied().filter(valid);
		let scan = kept.filter(valid).filter(|scan| prefix.is_none_or(|old| scan.index >= old.index)).or(prefix);
		let (mut offset, mut previous, first) = scan.map_or((0.0f64, None, 0usize), |scan| (scan.offset, scan.previous, scan.index));
		// SetTextureOffset does nothing without a texture at the call's frame. Both texture names share one channel.
		let textured_at = |frame| {
			let Some(channel) = self.channel(referent, "TextureContent") else {
				return textured;
			};
			let value = channel.at(frame);
			value.as_ref().or(channel.initial.as_ref()).and_then(|value| value.as_str()).is_some_and(|uri| !uri.trim().is_empty())
		};
		let mut next = if first == 0 { 0 } else { timeline.offsets.partition_point(|(at, _)| *at <= frames[first - 1] + 1e-6) };
		for &frame in &frames[first..] {
			let from = next;
			while next < timeline.offsets.len() && timeline.offsets[next].0 <= frame + 1e-6 {
				next += 1;
			}
			let put = timeline.offsets[from..next].last().filter(|_| textured_at(frame));
			if !timeline.enabled_at(frame) {
				offset = 0.0;
				previous = None;
				continue;
			}
			if let Some(prev) = previous
				&& frame > prev
			{
				offset += (speed_at(frame) * (frame - prev)) as f64;
			}
			if let Some(&(_, put)) = put {
				offset = -(put as f64);
			}
			previous = Some(frame);
		}
		let scan = BeamScan { time, index: frames.len(), speed, offset, previous };
		// Fractional trailing step from the last grid frame to `time` (not cached in BeamScan).
		let mut final_offset = offset;
		if !timeline.enabled_at(time) {
			final_offset = 0.0;
		} else if let Some(prev) = previous
			&& time > prev
		{
			final_offset += (speed_at(time) * (time - prev)) as f64;
		}
		(scan, final_offset.rem_euclid(1.0) as f32)
	}

	/// [`Resolved::apply_history`], returning particle stepping time and evaluated emission substeps
	/// for per-frame reporting.
	pub fn apply_history_timed(&self, document: &Document, scene: &mut Scene) -> HistoryStats {
		let history_start = std::time::Instant::now();
		let time = self.time;
		// the moment drawn
		scene.time = time;
		super::terrain::advance(scene, time);
		// the model is placed at the start, its lights with it
		for light in &mut scene.lights {
			light.placed = true;
		}
		let next_frame = self.grid.get(self.grid.partition_point(|&frame| frame <= time + 1e-6)).copied();
		match self.live.as_deref() {
			// a live scene's trails go on from the frame before ([`live_emitters`])
			Some(live) if self.fast => self.live_trails(live, document, &mut scene.trails, next_frame),
			_ => {
				for trail in &mut scene.trails {
					let (anchor0, anchor1) = self.trail_anchors(document, trail);
					let kept = self.trails.lock().get(&trail.referent).cloned();
					let scan = self.trail_history(trail, anchor0, anchor1, kept, next_frame);
					self.trails.lock().insert(trail.referent, scan);
				}
			}
		}
		// Both history paths key their caches by seed. Set it before live slots are aligned.
		if !self.emitter_seeds.is_empty() {
			for emitter in &mut scene.particles {
				if let Some(&seed) = emitter.referent.and_then(|id| self.emitter_seeds.get(&id)) {
					emitter.seed = seed;
				}
			}
		}
		// each emitter's particles on every core: what one emits depends on no other
		let particle_start = std::time::Instant::now();
		let before_ms = (particle_start - history_start).as_secs_f64() * 1000.0;
		let particle_substeps = std::sync::atomic::AtomicU64::new(0);
		let play = |emitter: &mut super::particles::ParticleEmitter| {
			let substeps = self.emitter_history(document, emitter, None);
			emitter.born_with = self.born_with(document, emitter);
			if substeps > 0 {
				particle_substeps.fetch_add(substeps, std::sync::atomic::Ordering::Relaxed);
			}
		};
		let mut emitters_kept = 0;
		match self.live.as_deref() {
			// a live scene's emitters go on from the frame before ([`live_emitters`])
			Some(live) if self.fast => {
				let (substeps, kept) = self.live_particles(live, document, &mut scene.particles);
				particle_substeps.fetch_add(substeps, std::sync::atomic::Ordering::Relaxed);
				emitters_kept = kept;
			}
			_ => {
				if crate::par::spread(scene.particles.len(), crate::par::CLIP_EMITTERS) {
					scene.particles.par_iter_mut().for_each(play);
				} else {
					scene.particles.iter_mut().for_each(play);
				}
			}
		}
		let particle_ms = particle_start.elapsed().as_secs_f64() * 1000.0;
		let after_start = std::time::Instant::now();
		// beams: TextureSpeed scrolls the texture frame by frame, each frame by its step times the speed
		// set in that frame, from the frame the beam is enabled in; a disabled beam starts again at 0
		// (beam-scroll: within 0.003 of a repeat in every mode, late, toggle and tween)
		match self.live.as_deref() {
			// a live scene's beams go on from the frame before ([`live_emitters`])
			Some(live) if self.fast => self.live_beams(live, &mut scene.beams),
			_ => {
				for beam in &mut scene.beams {
					let kept = self.beams.lock().get(&beam.referent).copied();
					let (scan, offset) = self.beam_scroll(beam, kept);
					self.beams.lock().insert(beam.referent, scan);
					beam.texture_offset = offset;
				}
			}
		}
		// a client's own GUI over the game's, last of the GUIs (a recording of play: a client's view)
		if !self.live.as_ref().is_some_and(|live| live.no_chrome)
			&& let Some(chrome) = super::chrome::read(document, self, self.device())
		{
			scene.guis.push(super::guis::chrome(chrome));
		}
		HistoryStats { particle_ms, particle_substeps: particle_substeps.load(std::sync::atomic::Ordering::Relaxed), before_ms, after_ms: after_start.elapsed().as_secs_f64() * 1000.0, emitters_kept }
	}
}

/// The command line's forms of playback events (`r-object render` and `r-object video` --set, --tween,
/// --parent). `<path>.<Property>` names a property: the instance path dotted from the file's root
/// (`Lighting.Grade`, `Lighting.*`, `Effect["A.B"]`) and the property last.
pub mod spec {
	use anyhow::{Context, Result, bail};

	use super::{Action, Tween};

	/// A value: true / false, a number, `#rrggbb` (a colour), numbers with commas (a vector, or a
	/// colour 0-1), a JSON array as a playback file writes one (`[0.3, 0, 0.3, 0]` a UDim2, `[[0, 1, 0],
	/// [1, 0, 0]]` a NumberSequence), `initial` (the property's value in the file), else text.
	pub fn value(text: &str) -> serde_json::Value {
		let text = text.trim();
		match text {
			"true" => return serde_json::json!(true),
			"false" => return serde_json::json!(false),
			"initial" => return serde_json::json!({"initial": true}),
			_ => {}
		}
		if let Ok(number) = text.parse::<f64>() {
			return serde_json::json!(number);
		}
		// a playback file's arrays, which the commas below would leave as text ("[0.3" is no number)
		if text.starts_with('[')
			&& let Ok(array @ serde_json::Value::Array(_)) = serde_json::from_str(text)
		{
			return array;
		}
		if let Some(hex) = text.strip_prefix('#')
			&& hex.len() == 6
			&& let Ok(rgb) = u32::from_str_radix(hex, 16)
		{
			return serde_json::json!([((rgb >> 16) & 255) as f64 / 255.0, ((rgb >> 8) & 255) as f64 / 255.0, (rgb & 255) as f64 / 255.0]);
		}
		match text.split(',').map(|part| part.trim().parse::<f64>().ok()).collect::<Option<Vec<f64>>>() {
			Some(numbers) if numbers.len() > 1 => serde_json::json!(numbers),
			_ => serde_json::json!(text),
		}
	}

	/// An instance path from its segments, quoting those that hold a dot.
	fn join_path(segments: &[String]) -> String {
		let mut path = String::new();
		for segment in segments {
			if segment.contains(['.', '[', ']']) {
				let quote = if segment.contains('"') { '\'' } else { '"' };
				path.push_str(&format!("[{quote}{segment}{quote}]"));
			} else {
				if !path.is_empty() {
					path.push('.');
				}
				path.push_str(segment);
			}
		}
		path
	}

	/// `<path>.<Property>[+|-]=<value>`: the instance path, the property and the value (with `+=` or
	/// `-=`, added to the property's value then).
	fn assignment(text: &str) -> Result<(String, String, serde_json::Value)> {
		let equals = text.find('=').with_context(|| format!("{text:?}: <path>.<Property>=<value>"))?;
		let (left, right) = (&text[..equals], &text[equals + 1..]);
		let (left, sign) = match left.strip_suffix('+') {
			Some(left) => (left, Some(1.0)),
			None => match left.strip_suffix('-') {
				Some(left) => (left, Some(-1.0)),
				None => (left, None),
			},
		};
		let mut segments = crate::scene::load::split_path(left)?;
		if segments.len() < 2 {
			bail!("{text:?}: name the instance and the property, <path>.<Property>");
		}
		let property = segments.pop().unwrap_or_default();
		let value = match sign {
			Some(sign) => serde_json::json!({ "add": scaled(&value(right), sign) }),
			None => value(right),
		};
		Ok((join_path(&segments), property, value))
	}

	fn scaled(value: &serde_json::Value, by: f64) -> serde_json::Value {
		match value {
			serde_json::Value::Number(number) => serde_json::json!(number.as_f64().unwrap_or_default() * by),
			serde_json::Value::Array(items) => serde_json::Value::Array(items.iter().map(|item| scaled(item, by)).collect()),
			other => other.clone(),
		}
	}

	/// `text`'s `@<seconds>` at its end, if it has one.
	fn at(text: &str) -> Result<(&str, f32)> {
		match text.rsplit_once('@') {
			Some((rest, seconds)) => Ok((rest, seconds.trim().parse().with_context(|| format!("{text:?}: the seconds after @"))?)),
			None => Ok((text, 0.0)),
		}
	}

	/// `--set <path>.<Property>[+|-]=<value>[@<seconds>]`.
	pub fn set(text: &str) -> Result<Action> {
		let (rest, seconds) = at(text)?;
		let (target, property, value) = assignment(rest)?;
		Ok(Action { at: seconds, target, set: [(property, value)].into(), ..Default::default() })
	}

	/// `--tween <path>.<Property>[+|-]=<value>[@<start>[+<duration>]][:<EasingStyle>][:<EasingDirection>]
	/// [:reverses][:repeat=<n>][:delay=<s>][:class=<Class>]`: TweenService from the property's value
	/// at the start (TweenInfo's 1 s, Quad, Out unless given).
	pub fn tween(text: &str) -> Result<Tween> {
		let mut tokens = text.split(':');
		let head = tokens.next().unwrap_or_default();
		let (rest, timing) = head.rsplit_once('@').unwrap_or((head, ""));
		let (target, property, to) = assignment(rest)?;
		let mut tween = Tween { target, property, to: Some(to), duration: 1.0, ..Default::default() };
		if !timing.is_empty() {
			let (start, duration) = timing.split_once('+').unwrap_or((timing, ""));
			tween.at = start.trim().parse().with_context(|| format!("{text:?}: the start after @"))?;
			if !duration.is_empty() {
				tween.duration = duration.trim().parse().with_context(|| format!("{text:?}: the duration after +"))?;
			}
		}
		const STYLES: [&str; 11] = ["Linear", "Sine", "Quad", "Cubic", "Quart", "Quint", "Exponential", "Circular", "Back", "Elastic", "Bounce"];
		for token in tokens.map(str::trim).filter(|token| !token.is_empty()) {
			let (key, setting) = token.split_once('=').unwrap_or((token, ""));
			match (key.to_ascii_lowercase().as_str(), setting) {
				("in", "") => tween.direction = Some("In".into()),
				("out", "") => tween.direction = Some("Out".into()),
				("inout", "") => tween.direction = Some("InOut".into()),
				("reverses", "") => tween.reverses = true,
				("repeat", count) => tween.repeat_count = count.trim().parse().with_context(|| format!("{text:?}: repeat=<times again, -1 for ever>"))?,
				("delay", seconds) => tween.delay = seconds.trim().parse().with_context(|| format!("{text:?}: delay=<seconds>"))?,
				("class", class) if !class.is_empty() => tween.class = Some(class.trim().to_string()),
				(style, "") if STYLES.iter().any(|name| name.eq_ignore_ascii_case(style)) => tween.easing = STYLES.iter().find(|name| name.eq_ignore_ascii_case(style)).map(|name| name.to_string()),
				_ => bail!("{text:?}: {token:?} is not an easing style ({}), a direction (In, Out, InOut), reverses, repeat=<n>, delay=<s> or class=<Class>", STYLES.join(", ")),
			}
		}
		Ok(tween)
	}

	/// `--parent <path>=<new parent path>[@<seconds>]` ("" or nil: out of the world).
	pub fn parent(text: &str) -> Result<Action> {
		let (rest, seconds) = at(text)?;
		let (target, parent) = rest.split_once('=').with_context(|| format!("{text:?}: <path>=<new parent path>[@<seconds>]"))?;
		Ok(Action { at: seconds, target: target.trim().to_string(), parent: Some(parent.trim().to_string()), ..Default::default() })
	}
}


#[cfg(test)]
mod skewed_cframes {
	use super::*;

	/// A window camera's skewed CFrame tweened from key to key stays skewed: its numbers are lerped,
	/// where an upright CFrame's rotation is slerped (which squares the axes).
	#[test]
	fn a_skewed_cframe_tween_keeps_its_skew() {
		let a = serde_json::json!([1.0, 2.0, 3.0, -0.85, 0.0, 0.0, 0.0, 0.75, 0.0, -0.014, -0.11, -1.0]);
		let b = serde_json::json!([3.0, 2.0, 3.0, -0.71, 0.0, 0.0, 0.0, 0.65, 0.0, -0.005, -0.09, -1.0]);
		let numbers = |value: &serde_json::Value| -> Vec<f64> { value.as_array().unwrap().iter().map(|n| n.as_f64().unwrap()).collect() };
		assert_eq!(numbers(&lerp_value(&a, &b, 0.0)), numbers(&a));
		let half = numbers(&lerp_value(&a, &b, 0.5));
		assert!((half[3] + 0.78).abs() < 1e-6 && (half[7] - 0.7).abs() < 1e-6 && (half[0] - 2.0).abs() < 1e-6, "{half:?}");
		let upright = serde_json::json!([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
		assert!(!skewed(&affine(&numbers(&upright).iter().map(|&n| n as f32).collect::<Vec<_>>(), Affine3A::IDENTITY).unwrap()));
		assert!(skewed(&affine(&numbers(&a).iter().map(|&n| n as f32).collect::<Vec<_>>(), Affine3A::IDENTITY).unwrap()));
	}
}

/// Which of its instance's emitters this is, for what its history keeps from moment to moment: a legacy effect draws
/// several, told apart by the system's name at the end of their path (FNV-1a), and a ParticleEmitter is the only one. The
/// rest of the path changes where the playback parents the instance elsewhere, while its history goes on.
fn system_key(emitter: &super::particles::ParticleEmitter) -> u64 {
	if emitter.mount.is_none() {
		return 0;
	}
	let name = emitter.path.rsplit('#').next().unwrap_or_default();
	name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3))
}

/// The timeline of an effect the playback takes out of the world and back (`spans`: [`world_spans`]), from `raw`, the one
/// it would have in the world throughout.
fn out_of_world_timeline(raw: &Timeline, spans: &[(f32, bool)], explosion: bool, start: f32) -> Timeline {
	let moved = raw.clone().in_world(spans);
	if explosion { moved.goes_off_entering(spans) } else { moved }.sorted(start)
}


#[cfg(test)]
mod nonfinite_tests {
	use super::*;
	use rbx_dom_weak::types::{Color3, UDim, UDim2, Vector2};
	use rbx_dom_weak::{InstanceBuilder, WeakDom, ustr};

	/// A ScreenGui's box with a corner, stroke, padding and scale, a child, a label, a list and a 3D part.
	fn gui() -> Document {
		let none = UDim::new(0.0, 0);
		let frame = |name: &str| {
			InstanceBuilder::new("Frame")
				.with_name(name)
				.with_property("Position", UDim2::new(UDim::new(0.0, 20), UDim::new(0.0, 20)))
				.with_property("Size", UDim2::new(UDim::new(0.0, 60), UDim::new(0.0, 40)))
				.with_property("AnchorPoint", Vector2::new(0.0, 0.0))
				.with_property("Rotation", 0.0f32)
				.with_property("BackgroundTransparency", 0.0f32)
				.with_property("BackgroundColor3", Color3::new(1.0, 0.0, 0.0))
				.with_property("Visible", true)
		};
		let item = |name: &str| {
			InstanceBuilder::new("Frame")
				.with_name(name)
				.with_property("Size", UDim2::new(UDim::new(0.0, 16), UDim::new(0.0, 30)))
				.with_property("Rotation", 0.0f32)
				.with_property("Visible", true)
		};
		let padding = InstanceBuilder::new("UIPadding")
			.with_property("PaddingLeft", none)
			.with_property("PaddingRight", none)
			.with_property("PaddingTop", none)
			.with_property("PaddingBottom", none);
		let screen = InstanceBuilder::new("ScreenGui")
			.with_name("G")
			.with_child(
				frame("Box")
					.with_child(InstanceBuilder::new("UICorner").with_property("CornerRadius", UDim::new(0.0, 4)))
					.with_child(InstanceBuilder::new("UIStroke").with_property("Thickness", 2.0f32).with_property("Enabled", true))
					.with_child(padding)
					.with_child(InstanceBuilder::new("UIScale").with_property("Scale", 1.0f32))
					.with_child(frame("Child")),
			)
			.with_child(InstanceBuilder::new("TextLabel").with_name("Label").with_property("Text", "x").with_property("TextTransparency", 0.0f32))
			.with_child(frame("List").with_child(InstanceBuilder::new("UIListLayout").with_property("Padding", none)).with_child(item("A")).with_child(item("B")));
		let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
		let root = dom.root_ref();
		let service = dom.insert(root, InstanceBuilder::new("StarterGui"));
		dom.insert(service, screen);
		let workspace = dom.insert(root, InstanceBuilder::new("Workspace"));
		dom.insert(workspace, InstanceBuilder::new("Part").with_property("Transparency", 0.25f32));
		Document::new(dom)
	}

	/// The instance at a dotted path, each step a name or a class.
	fn found(dom: &WeakDom, path: &str) -> Ref {
		path.split('.').fold(dom.root_ref(), |at, name| {
			let children = dom.get_by_ref(at).unwrap().children();
			*children.iter().find(|&&child| dom.get_by_ref(child).is_some_and(|child| child.name == name || child.class == name)).unwrap_or_else(|| panic!("{path}"))
		})
	}

	fn held<'a>(dom: &'a WeakDom, path: &str, property: &str) -> &'a Variant {
		dom.get_by_ref(found(dom, path)).unwrap().properties.get(&ustr(property)).unwrap_or_else(|| panic!("{path}.{property}"))
	}

	/// The document after one set, its GUI's copy as r-interface takes it, and whether that copy was rewritten.
	fn played(target: &str, property: &str, value: serde_json::Value) -> (Document, WeakDom, bool) {
		let mut document = gui();
		let playback: Playback = serde_json::from_value(serde_json::json!({
			"time": 1.0,
			"actions": [{"at": 0.5, "target": target, "set": {property: value}}],
		}))
		.unwrap();
		let _undo = playback.resolve(&document).unwrap().apply_state(&mut document).unwrap();
		let screen = found(&document.dom, "StarterGui.G");
		let mut copy = WeakDom::new(InstanceBuilder::new("DataModel"));
		let clone = document.dom.clone_into_external(screen, &mut copy);
		let root = copy.root_ref();
		copy.transfer_within(clone, root);
		let rewritten = crate::scene::nonfinite::sanitize_gui(&mut copy, clone);
		// (paths into the copy start at the ScreenGui, under its own model)
		let service = copy.insert(root, InstanceBuilder::new("StarterGui"));
		copy.transfer_within(clone, service);
		(document, copy, rewritten)
	}

	const BOX: &str = "StarterGui.G.Box";

	fn hidden(copy: &WeakDom, path: &str) -> bool {
		*held(copy, path, "Visible") == Variant::Bool(false)
	}

	/// One recording per measured case: a Position, Size, AnchorPoint, Rotation or UIScale that is
	/// not finite draws nothing of the object.
	#[test]
	fn an_object_with_no_place_is_not_drawn() {
		for (target, property, value) in [
			(BOX, "Position", serde_json::json!(["nan", 20, 0, 20])),
			(BOX, "Position", serde_json::json!(["inf", 20, 0, 20])),
			(BOX, "Size", serde_json::json!(["nan", 60, 0, 40])),
			(BOX, "Size", serde_json::json!([0, 60, "-inf", 40])),
			(BOX, "AnchorPoint", serde_json::json!(["nan", 0])),
			(BOX, "Rotation", serde_json::json!("nan")),
			(BOX, "Rotation", serde_json::json!("inf")),
			("StarterGui.G.Box.UIScale", "Scale", serde_json::json!("nan")),
		] {
			let (_, copy, rewritten) = played(target, property, value.clone());
			assert!(rewritten && hidden(&copy, BOX), "{property} {value}");
		}
		let (_, copy, _) = played(BOX, "AnchorPoint", serde_json::json!(["inf", "-inf"]));
		assert_eq!(*held(&copy, BOX, "AnchorPoint"), Variant::Vector2(Vector2::new(1.0, 0.0)));
		let (_, copy, _) = played("StarterGui.G.Box.UIScale", "Scale", serde_json::json!("inf"));
		assert_eq!(*held(&copy, "StarterGui.G.Box.UIScale", "Scale"), Variant::Float32(1000.0));
	}

	#[test]
	fn a_bad_background_stroke_and_corner_draw_as_a_client_draws_them() {
		let (_, copy, _) = played(BOX, "BackgroundTransparency", serde_json::json!("nan"));
		assert_eq!(*held(&copy, BOX, "BackgroundTransparency"), Variant::Float32(1.0));
		assert!(!hidden(&copy, BOX), "what it holds still draws");
		let (_, copy, _) = played(BOX, "BackgroundTransparency", serde_json::json!("-inf"));
		assert_eq!(*held(&copy, BOX, "BackgroundTransparency"), Variant::Float32(0.0));
		let (_, copy, _) = played(BOX, "BackgroundColor3", serde_json::json!(["nan", 0.5, "inf"]));
		assert_eq!(*held(&copy, BOX, "BackgroundColor3"), Variant::Color3(Color3::new(0.0, 0.5, 0.0)));
		for (value, radius) in [("nan", 1.0), ("inf", 1.0), ("-inf", 0.0)] {
			let (_, copy, _) = played("StarterGui.G.Box.UICorner", "CornerRadius", serde_json::json!([value, 0]));
			assert_eq!(*held(&copy, "StarterGui.G.Box.UICorner", "CornerRadius"), Variant::UDim(UDim::new(radius, 0)), "{value}");
		}
		for value in ["nan", "inf", "-inf"] {
			let (_, copy, _) = played("StarterGui.G.Box.UIStroke", "Thickness", serde_json::json!(value));
			assert_eq!(*held(&copy, "StarterGui.G.Box.UIStroke", "Enabled"), Variant::Bool(false), "{value}");
		}
		let (_, copy, _) = played("StarterGui.G.Label", "TextTransparency", serde_json::json!("-inf"));
		assert_eq!(*held(&copy, "StarterGui.G.Label", "TextTransparency"), Variant::Float32(1.0));
	}

	#[test]
	fn a_nan_left_or_top_padding_pads_by_the_parents_size() {
		const PADDING: &str = "StarterGui.G.Box.UIPadding";
		for side in ["PaddingLeft", "PaddingTop"] {
			let (_, copy, _) = played(PADDING, side, serde_json::json!(["nan", 0]));
			assert_eq!(*held(&copy, PADDING, side), Variant::UDim(UDim::new(1.0, 0)), "{side}");
			assert!(!hidden(&copy, "StarterGui.G.Box.Child"));
		}
		for (side, value) in [("PaddingRight", "nan"), ("PaddingBottom", "nan"), ("PaddingLeft", "inf"), ("PaddingTop", "-inf"), ("PaddingRight", "inf")] {
			let (_, copy, _) = played(PADDING, side, serde_json::json!([value, 0]));
			assert!(hidden(&copy, "StarterGui.G.Box.Child") && !hidden(&copy, BOX), "{side} {value}");
		}
	}

	#[test]
	fn a_list_item_with_no_size_takes_the_whole_list_with_it() {
		for (target, property, value) in [
			("StarterGui.G.List.A", "Size", serde_json::json!(["nan", 16, 0, 30])),
			("StarterGui.G.List.UIListLayout", "Padding", serde_json::json!(["nan", 0])),
		] {
			let (_, copy, _) = played(target, property, value);
			let list = "StarterGui.G.List";
			assert!(hidden(&copy, "StarterGui.G.List.A") && hidden(&copy, "StarterGui.G.List.B") && !hidden(&copy, list), "{property}");
		}
		let (_, copy, _) = played("StarterGui.G.List.A", "Rotation", serde_json::json!("nan"));
		assert!(!hidden(&copy, "StarterGui.G.List.A"), "a list's item with a bad rotation still draws");
	}

	/// The 3D scene keeps the value it had, a camera's field of view is clamped as Roblox clamps it
	/// (a NaN holds the one before),
	/// text stays text, and a playback of plain numbers is as before.
	#[test]
	fn only_gui_instances_take_them_and_numbers_are_as_before() {
		let (document, _, rewritten) = played("Workspace.Part", "Transparency", serde_json::json!("nan"));
		assert_eq!(*held(&document.dom, "Workspace.Part", "Transparency"), Variant::Float32(0.25));
		assert!(!rewritten);
		let (document, _, rewritten) = played("StarterGui.G.Label", "Text", serde_json::json!("nan"));
		assert_eq!(*held(&document.dom, "StarterGui.G.Label", "Text"), Variant::String("nan".into()));
		assert!(!rewritten);
		let (document, copy, rewritten) = played(BOX, "BackgroundTransparency", serde_json::json!(0.5));
		assert_eq!(*held(&document.dom, BOX, "BackgroundTransparency"), Variant::Float32(0.5));
		assert_eq!(*held(&copy, BOX, "BackgroundTransparency"), Variant::Float32(0.5));
		assert!(!rewritten);
		let key = r#""cframe":[0,0,0,1,0,0,0,1,0,0,0,1]"#;
		let text = format!(r#"[{{"at":0,{key},"fov":"nan"}},{{"at":1,{key},"fov":"inf"}},{{"at":2,{key},"fov":"-inf"}},{{"at":3,{key},"fov":55}},{{"at":4,{key}}}]"#);
		let keys: Vec<crate::video::CameraKey> = serde_json::from_str(&text).unwrap();
		let (keys, _) = crate::video::normalize_camera_track(keys, true);
		assert_eq!(keys.iter().map(|key| key.fov).collect::<Vec<_>>(), [70.0, 120.0, 1.0, 55.0, 70.0]);
	}
}
