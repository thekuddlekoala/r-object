//! A recording drawn while it is made (r-interface's `play` window): [`Live`] takes what a recorder streaming a run
//! hands over after each frame (r-engine's `Recorder::take`: the scene's new instances, the playback's new entries, the camera's
//! new keys) and gives the scene and the camera of the latest frame.
//!
//! The rule it keeps: its scene and camera at a frame are what `r-object video` draws from the written recording of the same run
//! at that frame's moment (a streaming recorder writes exactly what its takes handed over). It holds the takes as one
//! growing recording, a document and a playback. The recording's resolution is kept from frame to frame and extended by
//! each take's entries, and a copy of the document is kept at the latest frame's state, each take setting what it changed
//! ([`super::playback::LiveState`]): a frame's work grows with what its take holds, not with the recording. What a take
//! cannot extend it by (an entry out of time order, an action whose effect reaches back) is resolved anew, as a clip
//! resolves its moments. `R_OBJECT_LIVE=anew` resolves every frame anew ([`super::playback::Playback::resolve_at`], the state
//! applied, extracted and undone, the history's scans taken up from the frame before: [`super::playback::Scans`]);
//! `R_OBJECT_LIVE_CHECK=1` does both and says where they differ.
//!
//! A host that draws only the latest frames forgets the history before a moment behind them ([`Live::forget_before`]): each
//! motion keeps its last key before that moment, each property its value then, each action that holds the latest of
//! something it sets; the rest goes. The frames from that moment on are drawn as before. What still looks further back (an
//! emitter's view worked out anew from the first frame, a resolution made anew) finds the world as it stood at that moment
//! all along.
//!
//! Its frames draw what a clip of the recording draws, with the same differences from a client: where the written
//! recording knows the future and the stream does not, they differ (a reference to an instance that comes later, which the
//! file holds from the start; the first frame of a recording whose camera moves on frame 1, which `r-object video` draws from
//! frame 1's camera).

use std::collections::HashMap;

use anyhow::{Context, Result};
use rbx_dom_weak::types::Ref;
use serde::Deserialize;

use super::load::Document;
use super::playback::{Action, Changes, FileOverlay, LiveState, Motion, Playback, Scans, ViewerKey};
use super::{Part, Scene};
use crate::render::camera::CameraSpec;
use crate::video::CameraKey;

/// Whether [`Live`] keeps a single [`Document`] with a sparse file-state overlay instead of a
/// full duplicate `Document` (`R_OBJECT_LIVE_SINGLE_DOC=0` disables and restores the dual-document
/// layout).
pub fn single_doc_enabled() -> bool {
	std::env::var("R_OBJECT_LIVE_SINGLE_DOC").as_deref() != Ok("0")
}

/// How [`Live`] stores the latest applied frame state alongside the file document.
enum KeptDoc {
	/// Full duplicate document (when `R_OBJECT_LIVE_SINGLE_DOC=0`).
	Dual(Document),
	/// Sparse file-vs-applied delta over `Live::document` (default).
	Single(FileOverlay),
}

/// What one take of a streaming recorder hands over (r-engine's `Streamed`, borrowed).
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveFrame<'a> {
	/// The scene's new instances: a model file whose top-level instances go under `parents`, in order
	pub scene: Option<&'a [u8]>,
	/// The dotted path of the instance each top-level instance of `scene` goes under (empty: the recording's root)
	pub parents: &'a [String],
	/// Instance references to set as the file's values: (instance, property, the instance it names), each a path
	pub refs: &'a [(String, String, String)],
	/// The playback's new entries: `{"actions": [...], "motion": [...], "frames": [...]}`
	pub playback: &'a [u8],
	/// The camera's new keys (camera.json's form)
	pub camera: &'a [u8],
}

/// The playback entries of one take.
#[derive(Deserialize, Default)]
struct Entries {
	#[serde(default)]
	actions: Vec<Action>,
	#[serde(default)]
	motion: Vec<Motion>,
	#[serde(default)]
	frames: Vec<f32>,
}

/// How a live scene resolves its frames (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
	/// The resolution kept and extended take by take
	Kept,
	/// Resolved anew each frame (`R_OBJECT_LIVE=anew`)
	Anew,
	/// Both, compared (`R_OBJECT_LIVE_CHECK=1`)
	Check,
}

/// A recording drawn while it is made (module docs).
pub struct Live {
	document: Document,
	playback: Playback,
	/// Each moving target's entry in the playback's motion, by its path: the takes' keys go on its keys
	motion: HashMap<String, usize>,
	/// O(1) mapping from stable streaming recorder IDs to live DOM referents, paths, and motion indices.
	records: super::typed_delta::RecordTable,
	/// Indices of existing `playback.motion` entries that received new keys or `physics_from` updates since the last frame.
	touched_motion: Vec<usize>,
	camera: Vec<CameraKey>,
	/// The width over the height of the view the frames are drawn at: the emitters a client updates are those its camera
	/// could draw ([`ViewerKey`])
	aspect: f32,
	/// The history's scans of the last frame resolved anew
	scans: Option<Scans>,
	/// The Lighting and the Terrain's Clouds a playback that changes them is given are given
	lit: bool,
	/// The walk's stretches kept between frames resolved anew ([`super::extract::RootReuse`], as a clip keeps them), for
	/// the instances the playback touched and the takes of new instances there were when they were made (a new instance
	/// anywhere makes them anew: they hold the document's shape)
	reuse: Option<(Vec<Ref>, u64, super::extract::RootReuse)>,
	/// The takes that brought new instances so far
	grafts: u64,
	/// Leaves out the recording's `PlayerGui` (its ScreenGuis), which the host draws itself ([`Live::without_screen`])
	screen: bool,
	/// The recording's resolution kept at its latest frame, the document at that frame's state
	/// (or its sparse overlay over `self.document`) and its walk ([`super::extract::kept::KeptWalk`]:
	/// the scene kept; `None` while shed for idle standby via [`Live::shed_walk`])
	kept: Option<(LiveState, KeptDoc, Option<super::extract::kept::KeptWalk>)>,
	/// Whether [`Live::kept`] uses [`KeptDoc::Single`] instead of cloning `self.document`.
	single_doc: bool,
	/// The last scene resolved anew ([`Live::frame`])
	resolved_anew: Option<Scene>,
	/// What came since the frame last drawn: each new subtree's top, each reference set as the file's
	grafted: Vec<Ref>,
	file_refs: Vec<(Ref, &'static str)>,
	/// The document changed otherwise since (given a Lighting): the kept resolution is made anew
	anew: bool,
	mode: Mode,
	/// The frames drawn, and of those the ones `R_OBJECT_LIVE_CHECK` found different
	drawn: u64,
	differed: u64,
	/// The frames `R_OBJECT_LIVE_CHECK` found the kept document different in
	documents_differed: u64,
	/// The frames whose kept resolution was made anew after the first (a take it could not be extended by)
	remade: u64,
	/// Whether any take since the last [`Live::frame`] changed instances, references, actions, motion, lighting, or aspect
	dirty_since_draw: bool,
	/// Latest timestamp of any action or motion key kept in `playback`, so advancing past a future event is never called still
	max_event_at: f32,
	/// Camera bit-signature and moment of the last [`Live::frame`]
	last_drawn_camera: Option<([u32; 12], u32, Option<u32>)>,
	last_drawn_time: f32,
	/// The last kept frame's ms: grow, apply, extract, history ([`Live::frame_times`]), and the history's parts: before the
	/// particles, the particles, after them ([`super::playback::HistoryStats`])
	times: [f64; 4],
	history_parts: [f64; 3],
	/// The emitters the kept frames drew, and those of them that went on from the frame before
	/// ([`super::playback::HistoryStats::emitters_kept`])
	emitters_drawn: u64,
	emitters_kept: u64,
	/// Whether its history takes the fast forms ([`super::playback::history_fast`])
	history_fast: bool,
	/// Where [`Live::forget_before`] goes on from
	forgetting: Forgetting,
	/// The terrain drawn from typed chunk changes or the recording's full snapshots
	terrain: super::terrain::LiveTerrain,
}

/// Where [`Live::forget_before`] goes on from: the next motion and channel it looks at, and its calls.
#[derive(Default)]
struct Forgetting {
	motion: usize,
	channel: usize,
	calls: u64,
}

/// The calls [`Live::forget_before`] spreads a sweep of the motion and the channels over (and forgets actions once in).
const FORGET_SWEEP: usize = 240;

/// What [`Live::forget_before`] forgot: motion keys (the playback's and its tracks'), channel states and actions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Forgot {
	pub keys: usize,
	pub track_keys: usize,
	pub states: usize,
	pub actions: usize,
}

/// Bit-exact signature of a [`CameraSpec::CFrame`] (what [`Live::camera`] always returns), for change detection.
fn camera_bits(spec: &CameraSpec) -> Option<([u32; 12], u32, Option<u32>)> {
	match spec {
		CameraSpec::CFrame { components, fov, near } => Some((components.map(f32::to_bits), fov.to_bits(), near.map(f32::to_bits))),
		_ => None,
	}
}

/// Whether a recording's path is in its `PlayerGui` (the scene's root of the local player's ScreenGuis).
fn in_player_gui(path: &str) -> bool {
	path == "PlayerGui" || path.starts_with("PlayerGui.") || path.starts_with("PlayerGui[")
}

impl Default for Live {
	fn default() -> Self {
		Self::new()
	}
}

impl Live {
	/// An empty recording of play.
	pub fn new() -> Self {
		let mut document = Document::new(rbx_dom_weak::WeakDom::new(rbx_dom_weak::InstanceBuilder::new("DataModel")));
		document.play = true;
		let playback = Playback { play: true, frames: Some(Vec::new()), ..Default::default() };
		let mode = if std::env::var_os("R_OBJECT_LIVE_CHECK").is_some_and(|value| !value.is_empty() && value != "0") {
			Mode::Check
		} else if std::env::var("R_OBJECT_LIVE").is_ok_and(|value| value == "anew") {
			Mode::Anew
		} else {
			Mode::Kept
		};
		Self {
			document,
			playback,
			motion: HashMap::new(),
			records: super::typed_delta::RecordTable::new(),
			touched_motion: Vec::new(),
			camera: Vec::new(),
			aspect: 16.0 / 9.0,
			scans: None,
			lit: false,
			reuse: None,
			grafts: 0,
			screen: true,
			kept: None,
			single_doc: single_doc_enabled(),
			resolved_anew: None,
			grafted: Vec::new(),
			file_refs: Vec::new(),
			anew: false,
			mode,
			drawn: 0,
			differed: 0,
			documents_differed: 0,
			remade: 0,
			dirty_since_draw: true,
			max_event_at: f32::NEG_INFINITY,
			last_drawn_camera: None,
			last_drawn_time: f32::NEG_INFINITY,
			times: [0.0; 4],
			history_parts: [0.0; 3],
			emitters_drawn: 0,
			emitters_kept: 0,
			history_fast: super::playback::history_fast(),
			forgetting: Forgetting::default(),
			terrain: Default::default(),
		}
	}

	/// Resolves each frame as `mode` says, whatever the environment says (tests).
	#[cfg(test)]
	fn with_mode(mut self, mode: Mode) -> Self {
		self.mode = mode;
		self
	}

	/// Takes the history's fast forms or not, whatever `R_OBJECT_LIVE_HISTORY_FAST` says (tests).
	#[cfg(test)]
	fn with_history_fast(mut self, fast: bool) -> Self {
		self.history_fast = fast;
		self
	}

	/// Selects single-document overlay or dual-document mode regardless of `R_OBJECT_LIVE_SINGLE_DOC` (tests).
	#[cfg(test)]
	fn with_single_doc(mut self, single: bool) -> Self {
		self.single_doc = single;
		self
	}

	/// Ensures `self.document` holds the exact file state when single-document overlay mode is active.
	fn ensure_file(&mut self) {
		if let Some((_, KeptDoc::Single(overlay), _)) = self.kept.as_mut() {
			overlay.switch_to_file(&mut self.document);
		}
	}

	/// Ensures `self.document` holds the latest applied state when single-document overlay mode is active.
	fn ensure_applied(&mut self) {
		if let Some((_, KeptDoc::Single(overlay), _)) = self.kept.as_mut() {
			overlay.switch_to_applied(&mut self.document);
		}
	}

	/// Leaves the recording's ScreenGuis out (the instances and the changes in its `PlayerGui`): a host that draws the
	/// screen's GUI over the world itself (r-interface's `play`) spends nothing on them. The world is drawn as before (a clip drawn
	/// with `R_OBJECT_NO_GUIS=screen`).
	pub fn without_screen(mut self) -> Self {
		self.ensure_file();
		self.screen = false;
		self.kept = None;
		self.dirty_since_draw = true;
		self
	}

	/// The width over the height of the view the next frames are drawn at.
	pub fn set_aspect(&mut self, aspect: f32) {
		if aspect.is_finite() && aspect > 0.0 && aspect.to_bits() != self.aspect.to_bits() {
			self.aspect = aspect;
			self.dirty_since_draw = true;
		}
	}

	/// Adds a take.
	pub fn push(&mut self, frame: LiveFrame<'_>) -> Result<()> {
		if let Some(bytes) = frame.scene {
			let mut fragment = super::load::read_bytes(bytes).context("a live frame's new instances")?;
			let mut parents = frame.parents.to_vec();
			if !self.screen {
				let tops: Vec<Ref> = fragment.dom.root().children().to_vec();
				let mut kept = Vec::with_capacity(parents.len());
				for (top, parent) in tops.into_iter().zip(parents) {
					let player_gui = parent.trim().is_empty() && fragment.dom.get_by_ref(top).is_some_and(|instance| instance.class == "PlayerGui");
					if player_gui || in_player_gui(&parent) {
						fragment.dom.destroy(top);
					} else {
						kept.push(parent);
					}
				}
				parents = kept;
			}
			if !parents.is_empty() {
				self.ensure_file();
				let tops: Vec<Ref> = fragment.dom.root().children().to_vec();
				self.document.graft(fragment, &parents)?;
				self.terrain.graft(&self.document, &tops);
				self.grafted.extend(tops);
				self.grafts += 1;
				self.dirty_since_draw = true;
			}
		}
		let screen = self.screen;
		if !frame.refs.is_empty() {
			self.ensure_file();
		}
		for (instance, property, named) in frame.refs.iter().filter(|(instance, ..)| screen || !in_player_gui(instance)) {
			let (Some(&instance), Some(&named)) = (super::playback::resolve(&self.document, instance)?.first(), super::playback::resolve(&self.document, named)?.first()) else {
				continue;
			};
			if let Some(holder) = self.document.dom.get_by_ref_mut(instance) {
				holder.properties.insert(property.as_str().into(), rbx_dom_weak::types::Variant::Ref(named));
				self.file_refs.push((instance, rbx_dom_weak::ustr(property).as_str()));
				self.grafts += 1;
				self.dirty_since_draw = true;
			}
		}
		let entries: Entries = if frame.playback.is_empty() { Entries::default() } else { serde_json::from_slice(frame.playback).context("a live frame's playback")? };
		let actions_before = self.playback.actions.len();
		for action in entries.actions.into_iter().filter(|action| screen || !in_player_gui(&action.target)) {
			self.dirty_since_draw = true;
			self.max_event_at = self.max_event_at.max(action.at);
			self.playback.actions.push(action);
		}
		// (a rig moving in a ScreenGui's ViewportFrame is left out with its ScreenGui)
		for motion in entries.motion.into_iter().filter(|motion| screen || !in_player_gui(&motion.target)) {
			self.dirty_since_draw = true;
			for key in &motion.keys {
				self.max_event_at = self.max_event_at.max(key.at);
			}
			match self.motion.get(&motion.target) {
				Some(&index) => {
					let kept = &mut self.playback.motion[index];
					kept.keys.extend(motion.keys);
					kept.physics_from = motion.physics_from;
					self.touched_motion.push(index);
				}
				None => {
					let index = self.playback.motion.len();
					self.motion.insert(motion.target.clone(), index);
					self.playback.motion.push(motion);
				}
			}
		}
		if let Some(frames) = self.playback.frames.as_mut() {
			frames.extend(entries.frames);
		}
		if !frame.camera.is_empty() {
			let keys: Vec<CameraKey> = serde_json::from_slice(frame.camera).context("a live frame's camera keys")?;
			for mut key in keys {
				key.hold_fov(self.camera.last().map_or_else(crate::render::camera::default_fov, |last| last.fov));
				self.playback.viewer.push(ViewerKey { at: key.at, cframe: key.cframe, fov: key.fov, aspect: self.aspect });
				self.camera.push(key);
			}
		}
		// (a playback that changes the Lighting or the Terrain's Clouds draws them from the recording's own, else r-object's default:
		// job::SceneCache::give_lighting without another place's; only check the actions added in this take)
		if !self.lit && self.playback.actions[actions_before..].iter().any(Playback::action_touches_lighting) {
			self.ensure_file();
			self.document.give_lighting(None);
			self.lit = true;
			self.grafts += 1;
			self.anew = true;
			self.dirty_since_draw = true;
		}
		Ok(())
	}

	/// Adds a typed streaming take directly into the live document and playback without `.rbxm` or JSON
	/// serialization/deserialization ([`super::typed_delta::TypedDeltaFrame`]).
	pub fn push_typed(&mut self, mut frame: super::typed_delta::TypedDeltaFrame) -> Result<()> {
		self.push_typed_reuse(&mut frame)
	}

	/// Like [`Live::push_typed`], borrowing `frame` mutably so callers can reuse `TypedDeltaFrame`
	/// vector capacities across frames with zero per-frame allocations.
	pub fn push_typed_reuse(&mut self, frame: &mut super::typed_delta::TypedDeltaFrame) -> Result<()> {
		let screen = self.screen;
		if let Some(terrain) = frame.terrain.take() {
			self.terrain.merge(&terrain).map_err(|error| anyhow::anyhow!("{error}"))?;
			self.dirty_since_draw = true;
		}
		if !frame.instances.is_empty() || !frame.file_roots.is_empty() || !frame.refs.is_empty() {
			self.ensure_file();
			let (tops, refs) = self.records.apply_instances(&mut self.document, frame, screen)?;
			if !tops.is_empty() {
				self.grafted.extend(tops);
				self.grafts += 1;
				self.dirty_since_draw = true;
			}
			if !refs.is_empty() {
				self.file_refs.extend(refs);
				self.grafts += 1;
				self.dirty_since_draw = true;
			}
		}
		let actions_before = self.playback.actions.len();
		if !frame.actions.is_empty() {
			self.records.convert_actions(frame, screen, &mut self.playback.actions);
			for action in &self.playback.actions[actions_before..] {
				self.dirty_since_draw = true;
				self.max_event_at = self.max_event_at.max(action.at);
			}
		}
		for entry in &frame.motion {
			if !screen && self.records.referent(entry.record_id).is_none() {
				continue;
			}
			let physics_from = entry.physics_from.map(|v| v as f32);
			if let Some(index) = self.records.motion_index(entry.record_id) {
				self.dirty_since_draw = true;
				let kept = &mut self.playback.motion[index];
				let max_at = self.records.extend_motion_keys(frame, entry, &mut kept.keys);
				self.max_event_at = self.max_event_at.max(max_at);
				kept.physics_from = physics_from;
				self.touched_motion.push(index);
				continue;
			}
			let Some(path) = self.records.path(entry.record_id) else {
				continue;
			};
			if !screen && in_player_gui(path) {
				continue;
			}
			self.dirty_since_draw = true;
			let index = match self.motion.get(path) {
				Some(&index) => {
					let kept = &mut self.playback.motion[index];
					let max_at = self.records.extend_motion_keys(frame, entry, &mut kept.keys);
					self.max_event_at = self.max_event_at.max(max_at);
					kept.physics_from = physics_from;
					self.touched_motion.push(index);
					index
				}
				None => {
					let mut keys = Vec::with_capacity(entry.keys_len as usize);
					let max_at = self.records.extend_motion_keys(frame, entry, &mut keys);
					self.max_event_at = self.max_event_at.max(max_at);
					let index = self.playback.motion.len();
					let target = path.to_string();
					self.motion.insert(target.clone(), index);
					self.playback.motion.push(Motion { target, tagged: None, relative: false, keys, physics_from });
					index
				}
			};
			self.records.set_motion_index(entry.record_id, index);
		}
		if let Some(frames) = self.playback.frames.as_mut() {
			frames.extend(frame.frames.iter().map(|&t| t as f32));
		}
		if !frame.camera.is_empty() {
			for mut key in super::typed_delta::RecordTable::camera_keys(frame) {
				key.hold_fov(self.camera.last().map_or_else(crate::render::camera::default_fov, |last| last.fov));
				self.playback.viewer.push(ViewerKey { at: key.at, cframe: key.cframe, fov: key.fov, aspect: self.aspect });
				self.camera.push(key);
			}
		}
		if !self.lit && self.playback.actions[actions_before..].iter().any(Playback::action_touches_lighting) {
			self.ensure_file();
			self.document.give_lighting(None);
			self.lit = true;
			self.grafts += 1;
			self.anew = true;
			self.dirty_since_draw = true;
		}
		Ok(())
	}

	/// Whether drawing the latest frame would produce the exact same scene and camera as the last [`Live::frame`]:
	/// no new instances, references, actions, motion, camera change, future event, local GUI files,
	/// or time-evolving effects (active emitters, live trails, scrolling beams). Used by live hosts (`r-interface` `play`) to
	/// skip redundant 3D draws on idle frames.
	pub fn is_still_since_draw(&self) -> bool {
		if self.mode != Mode::Kept || self.screen || self.drawn == 0 || self.dirty_since_draw || self.anew || !self.grafted.is_empty() || !self.file_refs.is_empty() {
			return false;
		}
		if !self.playback.tweens.is_empty() {
			return false;
		}
		let Some((state, kept_doc, Some(walk))) = self.kept.as_ref() else {
			return false;
		};
		let applied = match kept_doc {
			KeptDoc::Dual(doc) => doc,
			KeptDoc::Single(_) => &self.document,
		};
		let time = self.time();
		if !time.is_finite() || time < self.last_drawn_time || self.max_event_at > self.last_drawn_time {
			return false;
		}
		if camera_bits(&self.camera()) != self.last_drawn_camera {
			return false;
		}
		if self.terrain.moves(time) {
			return false;
		}
		let scene = walk.scene();
		if !state.effects_still(applied, scene, scene.time, time) {
			return false;
		}
		if scene.guis.iter().any(|gui| {
			!gui.local_files.is_empty()
				|| gui.viewports.iter().any(|viewport| !viewport.over_local_files().is_empty())
		}) {
			return false;
		}
		true
	}

	/// The latest frame's moment, seconds after the recording's first.
	pub fn time(&self) -> f32 {
		self.playback.frames.as_ref().and_then(|frames| frames.last().copied()).unwrap_or(0.0)
	}

	/// The camera of the latest frame (the recording's camera track at its moment: `r-object video --camera-track`).
	pub fn camera(&self) -> CameraSpec {
		if self.camera.is_empty() {
			return CameraSpec::CFrame { components: crate::video::default_camera_cframe(), fov: crate::render::camera::default_fov(), near: None };
		}
		crate::video::track_camera(&self.camera, self.time(), self.playback.frames.as_deref()).0
	}

	/// The scene of the latest frame, as a clip of the written recording resolves it at that frame's moment.
	pub fn scene(&mut self) -> Result<Scene> {
		self.frame().cloned()
	}

	/// [`Live::scene`], kept by the live scene (drawn from where it is: a frame's scene changes where the takes changed
	/// it, and is not copied).
	pub fn frame(&mut self) -> Result<&Scene> {
		self.drawn += 1;
		match self.mode {
			Mode::Kept => {
				self.scene_kept(None)?;
			}
			Mode::Anew => {
				let scene = self.scene_anew(None)?;
				self.dirty_since_draw = false;
				self.last_drawn_camera = camera_bits(&self.camera());
				self.last_drawn_time = self.time();
				self.resolved_anew = Some(scene);
				return Ok(self.resolved_anew.as_ref().expect("resolved above"));
			}
			Mode::Check => {
				let mut kept_document = None;
				self.scene_kept(Some(&mut kept_document))?;
				self.ensure_file();
				let anew_result = self.scene_anew(kept_document.as_ref());
				self.ensure_applied();
				let mut anew = anew_result?;
				if !self.screen {
					anew.guis.retain(|gui| !matches!(gui.kind, super::guis::GuiKind::Screen(_) | super::guis::GuiKind::Chrome(_)));
				}
				let kept = self.kept.as_ref().expect("kept above").2.as_ref().expect("walk built above");
				let (a, b) = (compared(kept.scene()), compared(&anew));
				let same = same_at_recording_precision(&a, &b);
				if !same {
					self.differed += 1;
				}
				// (the first few)
				if !same && self.differed <= 3 {
					let at = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
					let from = at.saturating_sub(300);
					let around = |text: &str| text.get(from..(at + 300).min(text.len())).unwrap_or("").to_string();
					eprintln!(
						"live check: frame {} at {:.5}: the kept scene differs from the one resolved anew ({} of {} frames so far) at byte {at}:\n  kept: ...{}\n  anew: ...{}",
						self.drawn,
						self.time(),
						self.differed,
						self.drawn,
						around(&a),
						around(&b)
					);
				}
			}
		}
		self.dirty_since_draw = false;
		self.last_drawn_camera = camera_bits(&self.camera());
		self.last_drawn_time = self.time();
		Ok(self.kept.as_ref().expect("kept above").2.as_ref().expect("walk built above").scene())
	}

	/// Drops the extracted `KeptWalk` scene while keeping `LiveState` (including particle/trail
	/// scans) and the applied `Document`/`FileOverlay`. The next [`Live::frame`] re-extracts the
	/// scene identically from the applied document (used to cut parked standby commit).
	pub fn shed_walk(&mut self) {
		if let Some((_, _, walk)) = self.kept.as_mut() {
			*walk = None;
			self.dirty_since_draw = true;
		}
	}

	/// The ms the last frame's kept scene took to grow by its take, to apply it, to step the walk and to work out its
	/// history (as `R_OBJECT_PROFILE` prints them).
	pub fn frame_times(&self) -> [f64; 4] {
		self.times
	}

	/// The frames `R_OBJECT_LIVE_CHECK` found the kept scene different in (tests).
	#[cfg(test)]
	fn differed(&self) -> u64 {
		self.differed
	}

	/// The frames `R_OBJECT_LIVE_CHECK` found the kept document different in (tests).
	#[cfg(test)]
	fn documents_differed(&self) -> u64 {
		self.documents_differed
	}

	/// The frames whose kept resolution was made anew after the first (tests).
	#[cfg(test)]
	fn remade(&self) -> u64 {
		self.remade
	}

	/// Brings the kept scene to the latest frame: the kept resolution extended by the takes since the frame before, the
	/// document set where they changed it, the walk stepped again where that reaches. With `compare`, a copy of the
	/// document at the frame's state goes there.
	fn scene_kept(&mut self, compare: Option<&mut Option<Document>>) -> Result<()> {
		let time = self.time();
		static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
		let profile = *PROFILE.get_or_init(|| std::env::var_os("R_OBJECT_PROFILE").is_some());
		let started = std::time::Instant::now();
		// (a frame drawn by the latest camera: a ViewportFrame's world in a GUI out of its view is read when it comes into view; a
		// checked one reads everything, as the scene resolved anew does)
		let view = match (self.mode, self.camera()) {
			(Mode::Kept, CameraSpec::CFrame { components, fov, .. }) => super::guis::ViewCone::of(components, fov),
			_ => None,
		};
		let grafted = std::mem::take(&mut self.grafted);
		let file_refs = std::mem::take(&mut self.file_refs);
		let touched_motion = std::mem::take(&mut self.touched_motion);
		let mut changes = Changes::default();
		let (grown, reason) = match (self.kept.as_mut(), self.anew) {
			(Some((state, kept_doc, _)), false) => {
				if let KeptDoc::Single(overlay) = kept_doc
					&& state.needs_file_for_grow(&self.playback, &grafted, &file_refs)
				{
					overlay.switch_to_file(&mut self.document);
				}
				match state.grow(&self.playback, &self.document, &grafted, &file_refs, &touched_motion) {
					Ok(grown) => {
						let reason = grown.anew;
						(reason.is_none().then_some(grown), reason)
					}
					Err(error) => {
						self.ensure_file();
						self.kept = None;
						return Err(error);
					}
				}
			}
			_ => (None, Some(if self.kept.is_none() { "first frame" } else { "the document changed" })),
		};
		let grown_at = started.elapsed();
		let applied_at;
		match grown {
			Some(grown) => {
				let (state, kept_doc, walk) = self.kept.as_mut().expect("grown above");
				let apply_res = match kept_doc {
					KeptDoc::Dual(applied) => state.apply(&self.document, applied, &grown, &mut changes),
					KeptDoc::Single(overlay) => {
						overlay.switch_to_applied(&mut self.document);
						state.apply_single(&mut self.document, overlay, &grown, &mut changes)
					}
				};
				if let Err(error) = apply_res {
					self.ensure_file();
					self.kept = None;
					return Err(error);
				}
				applied_at = started.elapsed();
				let applied = match kept_doc {
					KeptDoc::Dual(applied) => &*applied,
					KeptDoc::Single(_) => &self.document,
				};
				match walk {
					Some(walk) => walk.update_seen(applied, &changes, view),
					None => *walk = Some(super::extract::kept::KeptWalk::new(applied, !self.screen)),
				}
			}
			None => {
				self.ensure_file();
				let scans = self.kept.take().map(|(state, _, _)| state.into_live_scans(&self.document));
				self.remade += u64::from(scans.is_some());
				let (mut state, kept_doc) = if self.single_doc {
					let (state, overlay) = LiveState::new_in_place(&self.playback, &mut self.document, time, !self.screen, self.history_fast)?;
					(state, KeptDoc::Single(overlay))
				} else {
					let mut applied = self.document.copy();
					let state = LiveState::new(&self.playback, &self.document, time, !self.screen, self.history_fast, &mut applied)?;
					(state, KeptDoc::Dual(applied))
				};
				if let Some(scans) = scans {
					state.resume(scans, &self.document);
				}
				applied_at = started.elapsed();
				let applied = match &kept_doc {
					KeptDoc::Dual(applied) => applied,
					KeptDoc::Single(_) => &self.document,
				};
				let walk = super::extract::kept::KeptWalk::new(applied, !self.screen);
				self.kept = Some((state, kept_doc, Some(walk)));
				self.anew = false;
			}
		}
		let extracted_at = started.elapsed();
		let (state, kept_doc, walk) = self.kept.as_mut().expect("kept above");
		let walk = walk.as_mut().expect("walk built above");
		let applied = match kept_doc {
			KeptDoc::Dual(applied) => &*applied,
			KeptDoc::Single(_) => &self.document,
		};
		if let Some(warning) = self.terrain.sync_snapshot(applied, &changes, reason.is_some()) {
			walk.warn_terrain(warning);
		}
		walk.set_terrain(self.terrain.parts(applied, &walk.scene().materials, time));
		let history = state.resolved().apply_history_timed(applied, walk.scene_mut());
		let history_at = started.elapsed();
		self.emitters_drawn += walk.scene().particles.len() as u64;
		self.emitters_kept += history.emitters_kept;
		if let Some(compare) = compare {
			*compare = Some(applied.copy());
		}
		let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1000.0;
		self.times = [ms(grown_at), ms(applied_at - grown_at), ms(extracted_at - applied_at), ms(history_at - extracted_at)];
		self.history_parts = [history.before_ms, history.particle_ms, history.after_ms];
		if profile {
			eprintln!(
				"profile: live kept {:.2} ms: grow {:.3}, apply {:.3}, extract {:.3}, history {:.3} [before {:.3}, particles {:.3} in {} steps, {} of {} emitters kept, after {:.3}] ({} actions, {} motion tracks; {} props, {} parents, {} came; {} stepped, {} moved in{}{})",
				ms(started.elapsed()),
				ms(grown_at),
				ms(applied_at - grown_at),
				ms(extracted_at - applied_at),
				ms(history_at - extracted_at),
				history.before_ms,
				history.particle_ms,
				history.particle_substeps,
				history.emitters_kept,
				walk.scene().particles.len(),
				history.after_ms,
				self.playback.actions.len(),
				self.playback.motion.len(),
				changes.props.len(),
				changes.parents.len(),
				changes.came.len(),
				walk.stepped,
				walk.moved,
				if reason.is_some() { ", anew: " } else { "" },
				reason.unwrap_or("")
			);
		}
		Ok(())
	}

	/// [`Live::scene`] resolved anew at the latest frame. With `compare`, the document's state at the frame is checked
	/// against it.
	fn scene_anew(&mut self, compare: Option<&Document>) -> Result<Scene> {
		let time = self.time();
		static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
		let profile = *PROFILE.get_or_init(|| std::env::var_os("R_OBJECT_PROFILE").is_some());
		let started = std::time::Instant::now();
		let Self { document, playback, scans, reuse, grafts, documents_differed, history_fast, terrain, .. } = self;
		let mut resolved = playback.resolve_at(document, time)?;
		resolved.for_live(*history_fast);
		let resolved_at = started.elapsed();
		if let Some(kept) = scans.take() {
			resolved.resume(kept);
		}
		// (made on the file's state, before the moment's: video.rs Builder::scene_checked)
		let touched = resolved.touched();
		if reuse.as_ref().is_none_or(|(kept, made_at, _)| *kept != touched || made_at != grafts) {
			let made = super::extract::RootReuse::new(document, &touched);
			*reuse = Some((touched, *grafts, made));
		}
		let reused_at = started.elapsed();
		let undo = resolved.apply_state(document)?;
		let applied_at = started.elapsed();
		if let Some(compare) = compare
			&& let Some(difference) = differs(document, compare)
		{
			*documents_differed += 1;
			eprintln!("live check: at {time:.5}: the kept document differs from the state resolved anew: {difference}");
		}
		// (checked, the whole walk: a RootReuse walks a stretch where the file has it, not where a parent action puts it)
		let mut scene = if compare.is_some() { super::extract::extract(document) } else { super::extract::extract_reusing(document, &mut reuse.as_mut().expect("made above").2, &undo) };
		// Extraction already draws a serialized snapshot. Only typed takes bring their voxels separately.
		if scene.terrain.is_none() {
			let drawn = terrain.parts(document, &scene.materials, time);
			scene.parts.extend_from_slice(drawn);
		}
		let extracted_at = started.elapsed();
		resolved.apply_history(document, &mut scene);
		let history_at = started.elapsed();
		undo.restore(document);
		*scans = Some(resolved.into_scans());
		if profile {
			let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1000.0;
			eprintln!(
				"profile: live scene {:.1} ms: resolve {:.1}, reuse {:.1}, state {:.1}, extract {:.1}, history {:.1}, restore {:.1} ({} actions, {} motion tracks, {} instances)",
				ms(started.elapsed()),
				ms(resolved_at),
				ms(reused_at - resolved_at),
				ms(applied_at - reused_at),
				ms(extracted_at - applied_at),
				ms(history_at - extracted_at),
				ms(started.elapsed() - history_at),
				playback.actions.len(),
				playback.motion.len(),
				document.dom.descendants().count()
			);
		}
		Ok(scene)
	}

	/// Forgets the recording's history before `cut` (seconds after its first frame; module docs): each motion's keys before
	/// its last one before `cut`, each property's states before its value then, the actions before `cut` that hold the latest
	/// of nothing they set (an Emit or a Clear, a value set again later). The scene and camera of every frame from `cut` on
	/// stay as they were. Each call does a slice of the work ([`FORGET_SWEEP`] calls sweep the motion and the properties, and
	/// forget actions once), so a host calls it every frame with `cut` a window behind its latest frame; a list is cut when
	/// what it would forget is at least half what it keeps. Nothing the kept resolution has not taken in is forgotten, and
	/// nothing under `R_OBJECT_LIVE=anew` or `R_OBJECT_LIVE_CHECK`, or while a playback it cannot extend (tweens, forced switches)
	/// resolves each frame anew from the whole recording.
	pub fn forget_before(&mut self, cut: f32) -> Forgot {
		let mut forgot = Forgot::default();
		if self.mode != Mode::Kept || !cut.is_finite() || cut <= 0.0 {
			return forgot;
		}
		let Some((state, _, _)) = self.kept.as_mut() else {
			return forgot;
		};
		if state.unsupported() {
			return forgot;
		}
		let cut = state.begin_sweep(&self.document, &self.playback, cut);
		let motions = self.playback.motion.len();
		for _ in 0..motions.div_ceil(FORGET_SWEEP) {
			let index = self.forgetting.motion % motions;
			self.forgetting.motion = index + 1;
			let Some(taken) = state.keys_taken(index) else { continue };
			let keys = &mut self.playback.motion[index].keys;
			let taken = taken.min(keys.len());
			let floor = state.motion_floor(index, cut);
			let before = keys[..taken].partition_point(|key| key.at < floor - 1e-3);
			let count = before.saturating_sub(1);
			let cut_keys = count > 0 && count * 2 >= keys.len() - count && keys[..before].windows(2).all(|pair| pair[0].at <= pair[1].at);
			if cut_keys {
				keys.drain(..count);
				forgot.keys += count;
			}
			// (its tracks by their own keys: [`super::playback::LiveState::forget_motion`])
			forgot.track_keys += state.forget_motion(index, if cut_keys { count } else { 0 }, cut);
		}
		let channels = state.channel_count();
		for _ in 0..channels.div_ceil(FORGET_SWEEP) {
			let index = self.forgetting.channel % channels;
			self.forgetting.channel = index + 1;
			forgot.states += state.forget_channel(&self.document, index, cut);
		}
		self.forgetting.calls += 1;
		if self.forgetting.calls.is_multiple_of(FORGET_SWEEP as u64) {
			forgot.actions = self.forget_actions_mode(cut, false);
		}
		forgot
	}

	/// Runs a full, eager sweep of [`Live::forget_before`] across every motion track, channel, and
	/// action before `cut`, shrinking drained vectors to fit (used before an idle standby parks).
	/// Honors `Needs::floor` for every live emitter and trail so future frames remain bit-identical.
	pub fn forget_before_all(&mut self, cut: f32) -> Forgot {
		let mut forgot = Forgot::default();
		if self.mode != Mode::Kept || !cut.is_finite() || cut <= 0.0 {
			return forgot;
		}
		let Some((state, _, _)) = self.kept.as_mut() else {
			return forgot;
		};
		if state.unsupported() {
			return forgot;
		}
		let cut = state.begin_sweep(&self.document, &self.playback, cut);
		for index in 0..self.playback.motion.len() {
			let Some(taken) = state.keys_taken(index) else { continue };
			let keys = &mut self.playback.motion[index].keys;
			let taken = taken.min(keys.len());
			let floor = state.motion_floor(index, cut);
			let before = keys[..taken].partition_point(|key| key.at < floor - 1e-3);
			let count = before.saturating_sub(1);
			let cut_keys = count > 0 && keys[..before].windows(2).all(|pair| pair[0].at <= pair[1].at);
			if cut_keys {
				keys.drain(..count);
				keys.shrink_to_fit();
				forgot.keys += count;
			}
			forgot.track_keys += state.forget_motion_mode(index, if cut_keys { count } else { 0 }, cut, true);
		}
		for index in 0..state.channel_count() {
			forgot.states += state.forget_channel_mode(&self.document, index, cut, true);
		}
		forgot.actions = self.forget_actions_mode(cut, true);
		forgot
	}

	/// The actions before `cut` that hold the latest of nothing they set, forgotten ([`Live::forget_before`]). Returns how many.
	fn forget_actions_mode(&mut self, cut: f32, eager: bool) -> usize {
		let Some((state, doc, _)) = self.kept.as_mut() else {
			return 0;
		};
		let taken = state.actions_taken().min(self.playback.actions.len());
		let actions = &self.playback.actions[..taken];
		let Some(last) = state.last_frame_before(cut) else { return 0 };
		let before_cut = |action: &Action| action.at - 1e-5 <= last;
		// After a correction the recording can be in arrival order. Match the channels' stable
		// frame order without moving actions (the live resolution holds their original indices).
		let order = (!actions.is_sorted_by(|a, b| a.at <= b.at)).then(|| {
			let mut entries: Vec<_> = actions.iter().enumerate().filter(|(_, action)| before_cut(action))
				.map(|(i, action)| (state.action_frame(action.at), i)).collect();
			entries.sort_unstable_by(|(a, i), (b, j)| a.total_cmp(b).then(i.cmp(j)));
			entries
		});
		let before = order.as_ref().map_or_else(|| actions.partition_point(before_cut), Vec::len);
		let index_at = |i: usize| order.as_ref().map_or(i, |entries| entries[i].1);
		if before == 0 {
			return 0;
		}
		// what each action sets, latest first: (what, its target, its class, the property)
		let mut latest: std::collections::HashSet<(u8, &str, Option<&str>, &str)> = std::collections::HashSet::new();
		let mut relative: std::collections::HashSet<(&str, Option<&str>, &str)> = std::collections::HashSet::new();
		for i in 0..before {
			let action = &actions[index_at(i)];
			for (property, value) in &action.set {
				// (a value relative to the one before: `{"add": ..}`, `{"initial": true}`; its property keeps every action)
				if value.as_object().is_some_and(|map| map.contains_key("add") || map.contains_key("initial")) {
					relative.insert((action.target.as_str(), action.class.as_deref(), property.as_str()));
				}
			}
		}
		let overlay = match doc {
			KeptDoc::Single(overlay) => Some(&*overlay),
			KeptDoc::Dual(_) => None,
		};
		let needed = state.particle_history(&self.document, overlay);
		let mut kept = vec![true; self.playback.actions.len()];
		let mut forgotten = 0;
		for i in (0..before).rev() {
			let index = index_at(i);
			let action = &actions[index];
			// A protected write must not shadow the last pose before the oldest birth.
			if needed(action) {
				continue;
			}
			let (target, class) = (action.target.as_str(), action.class.as_deref());
			let mut holds = action.force;
			for property in action.set.keys() {
				holds |= relative.contains(&(target, class, property.as_str())) | latest.insert((0, target, class, property.as_str()));
			}
			if action.enabled.is_some() {
				holds |= latest.insert((1, target, class, ""));
			}
			if action.time_scale.is_some() {
				holds |= latest.insert((2, target, class, ""));
			}
			if action.parent.is_some() {
				holds |= latest.insert((3, target, class, ""));
			}
			if !holds && action.texture_offset.is_none_or(|_| state.offset_before_cut(action.at, cut)) {
				kept[index] = false;
				forgotten += 1;
			}
		}
		drop(needed);
		drop(latest);
		drop(relative);
		drop(order);
		// (a few, against the actions kept: once their dropping would move as much as it frees)
		if !eager && forgotten * 2 < self.playback.actions.len() - forgotten {
			return 0;
		}
		if forgotten == 0 {
			return 0;
		}
		let dropped = actions.iter().zip(&kept).filter_map(|(action, &keep)| (!keep).then_some(action));
		let calls = dropped.clone().any(|action| action.emit.is_some() || action.clear).then_some(last);
		let parents = dropped.clone().any(|action| action.parent.is_some()).then_some(last);
		if !state.checkpoint_beams(&self.document, overlay, dropped, cut) {
			return 0;
		}
		let mut index = 0;
		self.playback.actions.retain(|_| {
			index += 1;
			kept[index - 1]
		});
		if eager {
			self.playback.actions.shrink_to_fit();
		}
		state.forgot_actions(&kept, calls, parents);
		forgotten
	}

	/// The recording so far: its document (the file's state) and its playback.
	pub fn recording(&self) -> (&Document, &Playback) {
		(&self.document, &self.playback)
	}
}

/// A scene as text to compare, its lineage in name order (a HashMap's own order differs from map to map).
fn compared(scene: &Scene) -> String {
	use std::fmt::Write;
	let lineage: std::collections::BTreeMap<_, _> = scene.lineage.iter().collect();
	// (a name tag tests its occluders as a set: guis.rs NameTag)
	let mut guis = scene.guis.clone();
	for gui in &mut guis {
		super::guis::kept_world_form(gui);
		if let super::guis::GuiKind::NameTag(tag) = &mut gui.kind {
			let mut occluders: Vec<String> = tag.occluders.iter().map(|occluder| format!("{occluder:?}")).collect();
			occluders.sort();
			tag.occluders = std::sync::Arc::new(Vec::new());
			gui.path.push_str(&format!(" occluders {occluders:?}"));
		}
	}
	// (a skeleton's bones as a set: a map's order is its own)
	let bare = |parts: &[std::sync::Arc<Part>]| -> Vec<(Part, String)> {
		parts
			.iter()
			.map(|part| {
				let bones = part.skeleton.as_ref().map(|skeleton| (skeleton.bones.iter().collect::<std::collections::BTreeMap<_, _>>(), skeleton.face));
				let mut bare = Part::clone(part);
				bare.skeleton = None;
				(bare, format!("{bones:?}"))
			})
			.collect()
	};
	for gui in &mut guis {
		for viewport in &mut gui.viewports {
			let mut world = Scene::clone(&viewport.scene);
			let parts = bare(&world.parts);
			world.parts = parts.iter().map(|(part, _)| std::sync::Arc::new(part.clone())).collect();
			viewport.scene = std::sync::Arc::new(world);
			gui.path.push_str(&format!(" bones {:?}", parts.iter().map(|(_, bones)| bones).collect::<Vec<_>>()));
		}
	}
	let parts = bare(&scene.parts);
	let mut text = String::new();
	let _ = write!(text, "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {lineage:?}", parts, scene.lights, scene.beams, scene.highlights, scene.kept_glass, scene.particles, scene.trails, guis, scene.skipped_guis, scene.environment, scene.materials, scene.warnings);
	let _ = write!(text, " {:?} {:?} {:?} {:?}", scene.live, scene.setting, scene.time, scene.play);
	text
}

/// Whether two property values are the same: equal, or written the same (a NaN equals a NaN: a CFrame whose position is
/// NaN is the same CFrame, which `==` says is not).
fn same_variant(a: &rbx_dom_weak::types::Variant, b: &rbx_dom_weak::types::Variant) -> bool {
	// (and at the recording's precision: a part's frame the kept document works out through its joints is the recorded one
	// but for the recording's rounding, as in the scene: [`same_at_recording_precision`])
	a == b || same_at_recording_precision(&format!("{a:?}"), &format!("{b:?}"))
}

/// How far apart two of a scene's numbers may be and be the same: the recording keeps five decimals (r-engine
/// `record::encode::round`), so a value the kept walk works out from it (a part's frame through its joints) and the
/// recorded one may part in the fifth decimal.
const RECORDED_PRECISION: f64 = 2e-5;

/// Whether two scenes as text ([`compared`]) are the same at the recording's precision: the same text, but for numbers
/// [`RECORDED_PRECISION`] apart or less.
fn same_at_recording_precision(a: &str, b: &str) -> bool {
	if a == b {
		return true;
	}
	let number_at = |text: &[u8], at: usize| -> Option<(f64, usize)> {
		let mut end = at;
		if end < text.len() && text[end] == b'-' {
			end += 1;
		}
		let digits = end;
		while end < text.len() && (text[end].is_ascii_digit() || text[end] == b'.' || ((text[end] == b'e' || text[end] == b'E') && end > digits) || ((text[end] == b'-' || text[end] == b'+') && end > digits && matches!(text[end - 1], b'e' | b'E'))) {
			end += 1;
		}
		if end == digits || !text[digits].is_ascii_digit() {
			return None;
		}
		std::str::from_utf8(&text[at..end]).ok()?.parse::<f64>().ok().map(|value| (value, end))
	};
	let (a, b) = (a.as_bytes(), b.as_bytes());
	let (mut i, mut j) = (0, 0);
	while i < a.len() && j < b.len() {
		// (a number starts where the text before it is not part of a name: what follows a letter or `_` is a name's)
		let starts = |text: &[u8], at: usize| at == 0 || !(text[at - 1].is_ascii_alphanumeric() || text[at - 1] == b'_' || text[at - 1] == b'.');
		if starts(a, i) && starts(b, j)
			&& let (Some((x, end_a)), Some((y, end_b))) = (number_at(a, i), number_at(b, j))
		{
			if (x - y).abs() > RECORDED_PRECISION && !(x.is_nan() && y.is_nan()) {
				return false;
			}
			(i, j) = (end_a, end_b);
			continue;
		}
		if a[i] != b[j] {
			return false;
		}
		i += 1;
		j += 1;
	}
	i == a.len() && j == b.len()
}

/// Where two documents of the same referents differ: an instance's parent, children's order or a property; None when
/// they do not.
fn differs(a: &Document, b: &Document) -> Option<String> {
	for instance in a.dom.descendants() {
		let referent = instance.referent();
		let Some(other) = b.dom.get_by_ref(referent) else {
			return Some(format!("{} is not in the kept document", a.path_of(referent)));
		};
		if instance.parent() != other.parent() {
			return Some(format!("{}: parent {:?}, kept {:?}", a.path_of(referent), instance.parent(), other.parent()));
		}
		if instance.children() != other.children() {
			return Some(format!("{}: children {:?}, kept {:?}", a.path_of(referent), instance.children(), other.children()));
		}
		for (name, value) in &instance.properties {
			if !other.properties.get(name).is_some_and(|other| same_variant(value, other)) {
				return Some(format!("{}.{name}: {value:?}, kept {:?}", a.path_of(referent), other.properties.get(name)));
			}
		}
		for name in other.properties.keys() {
			if !instance.properties.contains_key(name) {
				return Some(format!("{}.{name}: none, kept {:?}", a.path_of(referent), other.properties.get(name)));
			}
		}
	}
	if a.roots != b.roots {
		return Some("the roots".into());
	}
	None
}

#[cfg(test)]
#[path = "live_terrain_tests.rs"]
mod terrain_tests;

#[cfg(test)]
mod tests {
	/// The live check compares at the recording's precision: a frame worked out from five-decimal values and the recorded
	/// one are the same; a sixth of a stud is not (000923's NPC torso: -0.05610001 kept, -0.0561 resolved anew).
	#[test]
	fn the_live_check_compares_at_the_recordings_precision() {
		use super::same_at_recording_precision;
		let kept = "Part { cframe: Affine3A { x_axis: Vec3A(-0.05610001, -0.008889962, -0.9983858) }, size: Vec3(2.0, 2.0, 1.000002) }";
		let anew = "Part { cframe: Affine3A { x_axis: Vec3A(-0.0561, -0.00889, -0.99839) }, size: Vec3(2.0, 2.0, 1.000002) }";
		assert!(same_at_recording_precision(kept, anew));
		assert!(!same_at_recording_precision(kept, &anew.replace("-0.0561,", "-0.0571,")));
		assert!(!same_at_recording_precision(kept, &anew.replace("size", "scale")));
		assert!(same_at_recording_precision("path: \"Part2\", 1e-6", "path: \"Part2\", 0.0"));
		assert!(!same_at_recording_precision("path: \"Part2\"", "path: \"Part3\""));
	}

	/// A property whose value has a NaN in it is the same as itself: the check reported a CFrame with a NaN position as
	/// different in every frame (a lobby model's ModelMeshCFrame).
	#[test]
	fn a_nan_property_is_the_same_as_itself() {
		use super::same_variant;
		use rbx_dom_weak::types::{CFrame, Matrix3, Variant, Vector3};
		let nan = Variant::CFrame(CFrame::new(Vector3::new(f32::NAN, f32::NAN, f32::NAN), Matrix3::identity()));
		assert!(nan != nan.clone(), "(as == has it)");
		assert!(same_variant(&nan, &nan.clone()));
		assert!(!same_variant(&nan, &Variant::CFrame(CFrame::new(Vector3::new(0.0, f32::NAN, 0.0), Matrix3::identity()))));
		// and a frame worked out through joints is the recorded one at the recording's five decimals (000923's NPC torso)
		let at = |x: f32| Variant::CFrame(CFrame::new(Vector3::new(216.93982, -126.84431, -34.42862), Matrix3::new(Vector3::new(x, 0.05101, 0.99712), Vector3::new(0.0, 1.0, 0.0), Vector3::new(0.0, 0.0, 1.0))));
		assert!(same_variant(&at(-0.05610001), &at(-0.0561)));
		assert!(!same_variant(&at(-0.0571), &at(-0.0561)));
	}

	use rbx_dom_weak::types::{CFrame, Matrix3, Vector3};
	use rbx_dom_weak::{InstanceBuilder, WeakDom};

	use super::{Live, LiveFrame};
	use crate::scene::{Playback, Scene, load};

	/// An rbxm of `roots` (built under a model's root, in order).
	pub(super) fn model(roots: Vec<InstanceBuilder>) -> Vec<u8> {
		let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
		let root = dom.root_ref();
		let refs: Vec<_> = roots.into_iter().map(|builder| dom.insert(root, builder)).collect();
		let mut bytes = Vec::new();
		rbx_binary::to_writer(&mut bytes, &dom, &refs).unwrap();
		bytes
	}

	fn mover() -> InstanceBuilder {
		let emitter = InstanceBuilder::new("ParticleEmitter").with_name("Sparks").with_property("Enabled", false).with_property("Rate", 30.0f32);
		InstanceBuilder::new("Part")
			.with_name("Mover")
			.with_property("Anchored", true)
			.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 5.0, 0.0), Matrix3::identity()))
			.with_child(InstanceBuilder::new("Attachment").with_name("Tip"))
			.with_child(emitter)
	}

	fn late() -> InstanceBuilder {
		InstanceBuilder::new("Part").with_name("Late").with_property("Anchored", true).with_property("Transparency", 1.0f32).with_property("CFrame", CFrame::new(Vector3::new(4.0, 2.0, 0.0), Matrix3::identity()))
	}

	/// The moment of frame `n` as a recording writes it.
	fn at(frame: u32) -> f64 {
		((frame as f64 / 60.0) * 1e5).round() / 1e5
	}

	/// What each take of the stream adds: (new roots, actions, motion), frame by frame.
	fn take(frame: u32) -> (Vec<InstanceBuilder>, Vec<serde_json::Value>, Vec<serde_json::Value>) {
		let t = at(frame);
		let mut roots = Vec::new();
		let mut actions = Vec::new();
		let mut motion = Vec::new();
		if frame == 0 {
			roots.push(mover());
		}
		if frame >= 1 {
			let x = frame as f64 * 0.5;
			motion.push(serde_json::json!({"keys": [{"at": t, "cframe": [x, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}], "target": "Mover"}));
		}
		if frame == 3 {
			actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "enabled": true, "target": "Mover.Sparks"}));
		}
		if frame == 5 {
			roots.push(late());
			actions.push(serde_json::json!({"at": t, "set": {"Transparency": 0.0}, "target": "Late"}));
		}
		(roots, actions, motion)
	}

	/// A scene as text without what differs between two loads of the same file (referents) or between runs (map order), and
	/// without where a chrome was read (its `Origin`, which compares equal to any other: a live scene's holds the frames so
	/// far, the written recording's all of them).
	fn text(mut scene: Scene) -> String {
		scene.lineage.clear();
		let text = format!("{scene:?}");
		let mut out = String::with_capacity(text.len());
		let mut rest = text.as_str();
		while let Some(found) = rest.find("Ref(Some(") {
			out.push_str(&rest[..found]);
			out.push_str("Ref(Some)");
			let after = &rest[found + "Ref(Some(".len()..];
			let end = after.find("))").map_or(after.len(), |end| end + 2);
			rest = &after[end..];
		}
		out.push_str(rest);
		while let Some(found) = out.find("origin: Origin(") {
			let open = found + "origin: Origin".len();
			let mut depth = 0;
			let close = out[open..]
				.char_indices()
				.find(|&(_, c)| {
					depth += match c {
						'(' | '[' | '{' => 1,
						')' | ']' | '}' => -1,
						_ => 0,
					};
					depth == 0
				})
				.map_or(out.len(), |(at, _)| open + at + 1);
			out.replace_range(found..close, "origin");
		}
		out
	}

	#[test]
	fn a_live_scene_without_the_screen_leaves_the_player_gui_out() {
		let mut live = Live::new().without_screen();
		let gui = InstanceBuilder::new("PlayerGui").with_name("PlayerGui").with_child(InstanceBuilder::new("ScreenGui").with_name("Hud"));
		let scene = model(vec![mover(), gui]);
		let parents = [String::new(), String::new()];
		let playback = serde_json::to_vec(&serde_json::json!({
			"actions": [{"at": 0.0, "set": {"Enabled": false}, "target": "PlayerGui.Hud"}, {"at": 0.0, "set": {"Transparency": 0.5}, "target": "Mover"}],
			"motion": [],
			"frames": [0.0]
		}))
		.unwrap();
		live.push(LiveFrame { scene: Some(&scene), parents: &parents, refs: &[], playback: &playback, camera: b"[]" }).unwrap();
		// a ScreenGui that comes later, under the PlayerGui already handed over
		let later = model(vec![InstanceBuilder::new("ScreenGui").with_name("Later")]);
		live.push(LiveFrame { scene: Some(&later), parents: &["PlayerGui".to_string()], refs: &[], playback: b"{\"frames\":[0.01667]}", camera: b"[]" }).unwrap();
		let (document, playback) = live.recording();
		assert!(document.dom.descendants().all(|instance| instance.class != "PlayerGui" && instance.class != "ScreenGui"));
		assert_eq!(playback.actions.len(), 1);
		assert_eq!(playback.actions[0].target, "Mover");
		assert!(live.scene().is_ok());
	}

	/// A rig moving in a ViewportFrame of a ScreenGui: its motion is left out with the PlayerGui it moves in, as its
	/// actions are (a track kept would move an instance the scene does not hold).
	#[test]
	fn a_live_scene_without_the_screen_leaves_a_rig_moving_in_the_player_gui_out() {
		let mut live = Live::new().without_screen();
		let rig = InstanceBuilder::new("Model").with_name("Rig").with_child(InstanceBuilder::new("Part").with_name("Torso").with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity())));
		let world_model = InstanceBuilder::new("WorldModel").with_name("WorldModel").with_child(rig);
		let viewport = InstanceBuilder::new("ViewportFrame").with_name("ViewportFrame").with_child(world_model);
		let gui = InstanceBuilder::new("PlayerGui").with_name("PlayerGui").with_child(InstanceBuilder::new("ScreenGui").with_name("Rewards").with_child(viewport));
		let scene = model(vec![mover(), gui]);
		let parents = [String::new(), String::new()];
		let key = |x: f64| serde_json::json!([x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
		let playback = serde_json::to_vec(&serde_json::json!({
			"motion": [{"keys": [{"at": 0.0, "cframe": key(0.0)}], "target": "PlayerGui.Rewards.ViewportFrame.WorldModel.Rig.Torso"}, {"keys": [{"at": 0.0, "cframe": key(1.0)}], "target": "Mover"}],
			"frames": [0.0]
		}))
		.unwrap();
		live.push(LiveFrame { scene: Some(&scene), parents: &parents, refs: &[], playback: &playback, camera: b"[]" }).unwrap();
		let more = serde_json::to_vec(&serde_json::json!({"motion": [{"keys": [{"at": 0.01667, "cframe": key(2.0)}], "target": "PlayerGui.Rewards.ViewportFrame.WorldModel.Rig.Torso"}], "frames": [0.01667]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &more, camera: b"[]" }).unwrap();
		let (_, playback) = live.recording();
		assert_eq!(playback.motion.len(), 1);
		assert_eq!(playback.motion[0].target, "Mover");
		assert!(live.scene().is_ok());
	}

	#[test]
	fn a_live_frame_reaches_decal_actions_received_in_advance() {
		use rbx_dom_weak::types::Content;
		let badge = InstanceBuilder::new("Decal").with_name("Badge").with_property("TextureContent", Content::from_uri("rbxassetid://1")).with_property("ZIndex", 2i32);
		let grid = InstanceBuilder::new("Texture").with_name("Grid").with_property("TextureContent", Content::from_uri("rbxassetid://2")).with_property("ZIndex", -2i32);
		let plate = InstanceBuilder::new("Part")
			.with_name("Plate")
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))
			.with_children([badge, grid]);
		let panels = InstanceBuilder::new("Folder").with_name("Panels").with_child(plate);
		let scene = model(vec![InstanceBuilder::new("Model").with_name("Rack").with_child(panels)]);
		let first = br#"{"frames":[0.0],"actions":[
			{"at":0.03,"target":"Rack","class":"Decal","set":{"Transparency":0.25}},
			{"at":0.03,"target":"Rack.Panels","class":"Texture","set":{"ZIndex":4,"Transparency":0}},
			{"at":0.05,"target":"Rack.Panels.Plate.Grid","set":{"Transparency":1}},
			{"at":0.07,"target":"Rack.Panels.Plate.Grid","parent":"Rack.Panels","set":{"Transparency":0}},
			{"at":0.09,"target":"Rack.Panels.Plate.Grid","parent":"Rack.Panels.Plate"}
		]}"#;
		for single in [true, false] {
			let mut live = Live::new().with_mode(super::Mode::Check).with_single_doc(single);
			live.push(LiveFrame { scene: Some(&scene), parents: &[String::new()], playback: first, ..Default::default() }).unwrap();
			// Only the frame times arrive now. On the shared face the higher visible ZIndex wins.
			for (time, expected_grid, top) in [
				(0.0, Some((-2, 0.0)), 2),
				(0.02, Some((-2, 0.0)), 2),
				(0.04, Some((4, 0.0)), 4),
				(0.06, Some((4, 1.0)), 2),
				(0.08, None, 2),
				(0.10, Some((4, 0.0)), 4),
				(0.12, Some((4, 0.0)), 4),
			] {
				if time > 0.0 {
					let playback = serde_json::to_vec(&serde_json::json!({"frames": [time]})).unwrap();
					live.push(LiveFrame { playback: &playback, ..Default::default() }).unwrap();
				}
				let decals = &live.frame().unwrap().parts[0].decals;
				let grid = decals.iter().find(|d| d.tiling.is_some());
				assert_eq!(grid.map(|d| (d.z_index, d.transparency)), expected_grid, "single={single} at {time}");
				let badge = decals.iter().find(|d| d.tiling.is_none()).unwrap();
				assert_eq!(badge.transparency, if time < 0.03 { 0.0 } else { 0.25 });
				assert_eq!(decals.iter().filter(|d| d.transparency < 1.0).map(|d| d.z_index).max(), Some(top));
			}
			assert_eq!(live.documents_differed(), 0);
			assert_eq!(live.differed(), 0);
			assert!(live.remade() <= 4, "keep the frames between and after the actions incremental");
		}
	}

	#[test]
	fn a_live_scene_is_the_written_recording_at_each_frame() {
		const FRAMES: u32 = 40;
		let mut live = Live::new();
		let (mut all_actions, mut keys) = (Vec::new(), Vec::new());
		for frame in 0..FRAMES {
			let (roots, actions, motion) = take(frame);
			let scene = (!roots.is_empty()).then(|| model(roots));
			let parents: Vec<String> = scene.iter().map(|_| String::new()).collect();
			let playback = serde_json::to_vec(&serde_json::json!({"actions": actions, "motion": motion, "frames": [at(frame)]})).unwrap();
			all_actions.extend(actions);
			keys.extend(motion.iter().flat_map(|entry| entry["keys"].as_array().unwrap().clone()));
			live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &[], playback: &playback, camera: b"[]" }).unwrap();
			let drawn = live.scene().unwrap();
			// the written recording: every instance in one file, the playback whole, resolved at this frame
			let mut document = load::read_bytes(&model(vec![mover(), late()])).unwrap();
			document.play = true;
			let written = serde_json::json!({"actions": all_actions, "motion": [{"keys": keys, "target": "Mover"}], "frames": (0..FRAMES).map(at).collect::<Vec<_>>(), "play": true});
			let playback: Playback = serde_json::from_value(written).unwrap();
			// (the written file holds the late part from the start, hidden: a live scene before it came draws it nowhere either)
			let time = at(frame) as f32;
			let resolved = playback.resolve_at(&document, time).unwrap();
			let undo = resolved.apply_state(&mut document).unwrap();
			let mut whole = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut whole);
			undo.restore(&mut document);
			if frame >= 5 {
				assert_eq!(text(drawn), text(whole), "frame {frame}");
			} else {
				// (before it came, the written file's late part is a hidden part the live scene does not have)
				let mut whole = whole;
				whole.parts.retain(|part| part.transparency < 1.0);
				let mut drawn = drawn;
				drawn.parts.retain(|part| part.transparency < 1.0);
				assert_eq!(text(drawn), text(whole), "frame {frame}");
			}
		}
	}

	#[test]
	fn a_late_emit_moves_the_new_quads_but_preserves_the_previous_snapshot() {
		use crate::render::{camera::CameraSpec, particles};
		use rbx_dom_weak::types::NumberRange;

		let dust = InstanceBuilder::new("ParticleEmitter").with_name("Dust")
			.with_property("Rate", 125.0f32)
			.with_property("Speed", NumberRange::new(0.0, 0.0))
			.with_property("Lifetime", NumberRange::new(1.0, 1.0))
			.with_property("LockedToPart", false);
		let arm = InstanceBuilder::new("Part").with_name("Arm")
			.with_property("Transparency", 1.0f32)
			.with_property("CFrame", CFrame::new(Vector3::new(-3.0, 0.0, 0.0), Matrix3::identity()))
			.with_child(InstanceBuilder::new("Attachment").with_name("Tip").with_child(dust));
		let bytes = model(vec![arm]);
		let camera = CameraSpec::LookAt { eye: [0.0, 0.0, 16.0], target: [0.0; 3], fov: 60.0 }.place(None, 64, 64);
		let view = camera.view_projection(1.0);
		let corners = |scene: &Scene| {
			let emitter = &scene.particles[0];
			let mut vertices = Vec::new();
			particles::quads(emitter, &particles::simulate(emitter), &camera, 1.0, Some(&view), &mut vertices);
			vertices.into_iter().map(|v| {
				let at = view.project_point3(glam::Vec3::from(v.position));
				assert!(at.x.abs() < 1.0 && at.y.abs() < 1.0 && (0.0..1.0).contains(&at.z) && v.color[3] > 0.0);
				at.x
			}).collect::<Vec<_>>()
		};
		let mut live = Live::new().without_screen().with_mode(super::Mode::Check).with_single_doc(true).with_history_fast(true);
		live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback: br#"{"frames":[0,0.01,0.02]}"#, ..Default::default() }).unwrap();
		let before = live.scene().unwrap();
		let left = corners(&before);
		assert_eq!(left.len(), 12);
		assert!(left.iter().all(|&x| x < 0.0));

		// The edit and burst arrive one take late, at the same time as the second Rate birth.
		let playback = br#"{"frames":[0.03],"actions":[
			{"at":0.02,"target":"Arm.Tip.Dust","class":"ParticleEmitter","emit":1},
			{"at":0.02,"target":"Arm","set":{"CFrame":[3,0,0,1,0,0,0,1,0,0,0,1]}}
		]}"#;
		live.push(LiveFrame { playback, ..Default::default() }).unwrap();
		let after = live.frame().unwrap();
		let births = after.particles[0].births.as_ref().unwrap();
		assert_eq!(births.iter().map(|b| (b.index, b.cframe.translation.x)).collect::<Vec<_>>(), [(1, 3.0), (0, -3.0), (2, 3.0), (3, 3.0)]);
		let moved = corners(after);
		assert_eq!(moved.len(), 24);
		assert!(moved[..6].iter().all(|&x| x < 0.0));
		assert!(moved[6..].iter().all(|&x| x > 0.0));
		assert_eq!(corners(&before), left);
		assert_eq!((live.differed(), live.documents_differed(), live.remade()), (0, 0, 0));
	}

	#[test]
	fn a_queued_burst_keeps_the_older_live_birth_across_a_sweep() {
		let bytes = model(vec![InstanceBuilder::new("Part").with_name("Arm")
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))
			.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Dust")
				.with_property("Rate", 0.0f32)
				.with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(1.0, 1.0)))]);
		let first = br#"{"frames":[0,0.01,0.02],"actions":[
			{"at":0.01,"target":"Arm.Dust","emit":1},
			{"at":0.035,"target":"Arm.Dust","emit":1},
			{"at":0.035,"target":"Arm","set":{"CFrame":[4,0,0,1,0,0,0,1,0,0,0,1]}}
		]}"#;
		let positions = |scene: &Scene| scene.particles[0].births.as_ref().unwrap().iter().map(|b| b.cframe.translation.x).collect::<Vec<_>>();
		for fast in [true, false] {
			let mut live = Live::new().with_mode(super::Mode::Kept).with_history_fast(fast);
			live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback: first, ..Default::default() }).unwrap();
			let before = live.scene().unwrap();
			assert_eq!(positions(&before), [0.0]);
			live.push(LiveFrame { playback: br#"{"frames":[0.03]}"#, ..Default::default() }).unwrap();
			assert_eq!(positions(live.frame().unwrap()), [0.0]);
			live.push(LiveFrame { playback: br#"{"frames":[0.04]}"#, ..Default::default() }).unwrap();
			live.forget_before_all(0.04);
			assert_eq!(positions(live.frame().unwrap()), [0.0, 4.0]);
			assert_eq!(positions(&before), [0.0]);
			assert_eq!(live.remade(), 1);
		}
	}


	#[test]
	fn queued_endpoints_survive_a_sweep_and_a_later_file_reference() {
		let end = |name: &str, x| InstanceBuilder::new("Attachment").with_name(name)
			.with_property("CFrame", CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity()));
		let bytes = model(vec![InstanceBuilder::new("Part").with_name("Arm")
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))
			.with_children([end("A", 1.0), end("B", 2.0), end("C", 3.0), InstanceBuilder::new("Beam").with_name("Ray")])]);
		let reference = |name: &str, target: &str| ("Arm.Ray".to_string(), name.to_string(), target.to_string());
		for single in [true, false] {
			for mode in [super::Mode::Check, super::Mode::Kept] {
				let mut live = Live::new().with_mode(mode).with_single_doc(single);
				let first = br#"{"frames":[0,0.02],"actions":[
					{"at":0.055,"target":"Arm.Ray","set":{"Attachment0":"Arm.B"}},
					{"at":0,"target":"Arm.Ray","set":{"Attachment0":"Arm.A"}},
					{"at":0.095,"target":"Arm.Ray","set":{"Attachment0":null}},
					{"at":0.12,"target":"Arm.Ray","set":{"Attachment0":"Arm.B"}},
					{"at":0.14,"target":"Arm.Ray","set":{"Attachment0":null}}
				]}"#;
				live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], refs: &[reference("Attachment1", "Arm.C")], playback: first, ..Default::default() }).unwrap();
				let x = |scene: &Scene| scene.beams.first().map(|beam| beam.attachment0.translation.x);
				let before = live.scene().unwrap();
				assert_eq!(x(&before), Some(1.0));
				live.forget_before_all(0.02);
				live.push(LiveFrame { refs: &[reference("Attachment0", "Arm.C")], playback: br#"{"frames":[0.04]}"#, ..Default::default() }).unwrap();
				assert_eq!(x(live.frame().unwrap()), Some(1.0));
				live.push(LiveFrame { playback: br#"{"frames":[0.06,0.08]}"#, ..Default::default() }).unwrap();
				let middle = live.scene().unwrap();
				assert_eq!(x(&middle), Some(2.0));
				let swept = live.forget_before_all(0.08);
				assert_eq!(swept.actions, usize::from(mode == super::Mode::Kept));
				// Both calls land in the same frame. The later call wins despite its earlier raw time.
				live.push(LiveFrame { playback: br#"{"actions":[{"at":0.09,"target":"Arm.Ray","set":{"Attachment0":"Arm.A"}}]}"#, ..Default::default() }).unwrap();
				live.push(LiveFrame { playback: br#"{"frames":[0.10]}"#, ..Default::default() }).unwrap();
				assert_eq!(x(live.frame().unwrap()), Some(1.0));
				assert_eq!(x(live.frame().unwrap()), Some(1.0));
				live.push(LiveFrame { playback: br#"{"frames":[0.12]}"#, ..Default::default() }).unwrap();
				assert_eq!(x(live.frame().unwrap()), Some(2.0));
				live.push(LiveFrame { playback: br#"{"frames":[0.14]}"#, ..Default::default() }).unwrap();
				assert_eq!(x(live.frame().unwrap()), None);
				assert_eq!(x(&middle), Some(2.0));
				assert_eq!(x(&before), Some(1.0));
				assert_eq!((live.differed(), live.documents_differed(), live.remade()), (0, 0, 2));
			}
		}
	}

	#[test]
	fn exact_frame_sets_already_received_stay_incremental() {
		let bytes = model(vec![InstanceBuilder::new("Part").with_name("Pad")
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))]);
		let actions: Vec<_> = (1..=12).rev().map(|i| serde_json::json!({"at": at(i), "target":"Pad", "set":{"Transparency": i as f32 / 16.0}})).collect();
		let first = serde_json::to_vec(&serde_json::json!({"frames":[0], "actions":actions})).unwrap();
		for single in [true, false] {
			let mut live = Live::new().with_mode(super::Mode::Check).with_single_doc(single);
			live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback: &first, ..Default::default() }).unwrap();
			let before = live.scene().unwrap();
			for i in 1..=14 {
				let playback = serde_json::to_vec(&serde_json::json!({"frames":[at(i)]})).unwrap();
				live.push(LiveFrame { playback: &playback, ..Default::default() }).unwrap();
				assert_eq!(live.frame().unwrap().parts[0].transparency, i.min(12) as f32 / 16.0);
			}
			assert_eq!(before.parts[0].transparency, 0.0);
			assert_eq!((live.differed(), live.documents_differed(), live.remade()), (0, 0, 0));
		}
	}

	#[test]
	fn tracked_endpoints_follow_world_keys_across_folder_moves() {
		let frame = |x| CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity());
		let tip = InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", frame(2.0))
			.with_child(InstanceBuilder::new("Attachment").with_name("Child").with_property("CFrame", frame(1.0)));
		let mount = InstanceBuilder::new("Folder").with_name("Mount").with_child(InstanceBuilder::new("Folder").with_name("Inner").with_child(tip));
		let world = InstanceBuilder::new("Folder").with_name("World").with_children([
			InstanceBuilder::new("Part").with_name("A").with_property("CFrame", frame(10.0)).with_child(mount),
			InstanceBuilder::new("Part").with_name("B").with_property("CFrame", frame(30.0))
				.with_child(InstanceBuilder::new("Attachment").with_name("Anchor").with_property("CFrame", frame(5.0))),
			InstanceBuilder::new("Attachment").with_name("Fixed"),
			InstanceBuilder::new("Beam").with_name("Ray").with_property("TextureSpeed", 1.0f32),
			InstanceBuilder::new("Trail").with_name("Ribbon").with_property("MinLength", 0.0f32).with_property("Enabled", true),
		]);
		let bytes = model(vec![world]);
		let tip = "World.A.Mount.Inner.Tip";
		let anchor = "World.B.Anchor";
		let pair = |name: &str, target: &str| ["World.Ray", "World.Ribbon"].map(|of| (of.to_string(), name.to_string(), target.to_string()));
		let fixed = pair("Attachment1", "World.Fixed");
		let ends = pair("Attachment0", tip);
		let children = pair("Attachment0", &format!("{tip}.Child"));
		let parents = [String::new()];
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			let mut live = Live::new().with_mode(super::Mode::Check).with_single_doc(single).with_history_fast(fast);
			let mut offset = 0.0;
			for i in 0..=13 {
				let t = at(i);
				let motion = |target: &str, x: f32| serde_json::json!({"target": target, "keys": [{"at": t, "cframe": [x, 0, 0]}]});
				let parent = |target: &str| serde_json::json!({"at": t, "target": "World.A.Mount", "parent": target});
				let local = |target: &str, x: f32| serde_json::json!({"at": t, "target": target, "set": {"CFrame": [x, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]}});
				let keys = match i {
					0 => vec![motion(tip, 12.0), motion("World.B", 30.0), motion(anchor, 35.0)],
					3 => vec![motion("World.B", 40.0)],
					4 => vec![motion(tip, 14.0), motion(anchor, 46.0)],
					5 => vec![motion(anchor, 60.0)],
					9 => vec![motion(tip, 99.0)],
					10 => vec![motion("World.B", 50.0)],
					_ => vec![],
				};
				let actions = match i {
					2 => vec![parent("World.B")],
					4 | 7 => vec![parent(anchor)],
					6 => vec![parent("")],
					8 => vec![local(anchor, 3.0)],
					9 => vec![local(tip, 4.0)],
					12 => vec![serde_json::json!({"at": t, "target": tip, "parent": ""})],
					13 => vec![serde_json::json!({"at": t, "target": tip, "parent": "World.A.Mount.Inner"})],
					_ => vec![],
				};
				let refs: &[_] = match i {
					0 => &fixed,
					1 => &ends,
					11 => &children,
					_ => &[],
				};
				let playback = serde_json::to_vec(&serde_json::json!({"frames": [t], "motion": keys, "actions": actions})).unwrap();
				live.push(LiveFrame {
					scene: (i == 0).then_some(bytes.as_slice()),
					parents: if i == 0 { &parents } else { &[] },
					refs,
					playback: &playback,
					camera: b"[]",
				}).unwrap();
				let scene = live.frame().unwrap();
				if i == 0 || i == 12 {
					assert!(scene.beams.is_empty() && scene.trails.is_empty(), "frame {i}");
					continue;
				}
				let x = match i {
					1..=3 => 12.0,
					4..=8 => 14.0,
					9 => 47.0,
					10 => 57.0,
					_ => 58.0,
				};
				let trail = &scene.trails[0];
				assert_eq!(trail.cframe0.translation.x, x, "frame {i}");
				if (4..=7).contains(&i) {
					assert_eq!(trail.points.last().unwrap().position0.x, x);
				}
				if i == 6 {
					// A detached Folder still supplies a frame for the Trail. The Beam needs a drawn endpoint.
					assert!(scene.beams.is_empty());
				} else {
					let beam = &scene.beams[0];
					assert_eq!(beam.attachment0.translation.x, x, "frame {i}");
					assert!(i == 1 || beam.texture_offset > offset, "scroll stalled or restarted at frame {i}");
					offset = beam.texture_offset;
				}
			}
			assert_eq!((live.differed(), live.documents_differed(), live.remade()), (0, 0, 0), "single={single} fast={fast}");
		}
	}

	#[test]
	fn tracked_endpoints_use_the_applied_model_pivot() {
		let frame = |x| CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity());
		let part = |name: &str, x: f32| InstanceBuilder::new("Part").with_name(name).with_property("CFrame", frame(x));
		let rig = InstanceBuilder::new("Model").with_name("Rig").with_property("WorldPivotData", rbx_dom_weak::types::Variant::OptionalCFrame(None)).with_children([
			part("Left", 10.0),
			part("Right", 30.0).with_property("PivotOffset", frame(2.0)),
			InstanceBuilder::new("Folder").with_name("Mount").with_child(InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", frame(1.0))),
			InstanceBuilder::new("Folder").with_name("Parts"),
			InstanceBuilder::new("Attachment").with_name("Fixed"),
			InstanceBuilder::new("Beam").with_name("Ray"),
		]);
		let bytes = model(vec![rig]);
		let extra = model(vec![part("Extra", 90.0)]);
		let refs = [
			("Rig.Ray".to_string(), "Attachment0".to_string(), "Rig.Mount.Tip".to_string()),
			("Rig.Ray".to_string(), "Attachment1".to_string(), "Rig.Fixed".to_string()),
		];
		let primary = [("Rig".to_string(), "PrimaryPart".to_string(), "Rig.Left".to_string())];
		let root = [String::new()];
		let parts = ["Rig.Parts".to_string()];
		for single in [true, false] {
			let mut live = Live::new().with_mode(super::Mode::Check).with_single_doc(single);
			for (i, pivot) in [20.0, 50.0, 55.0, 20.0, 32.0, 42.0, 55.0, 65.0, 70.0, 70.0].into_iter().enumerate() {
				let t = at(i as u32);
				let key = |target: &str, x: f32| serde_json::json!({"target": target, "keys": [{"at": t, "cframe": [x, 0, 0]}]});
				let motion = match i {
					0 => vec![key("Rig.Mount.Tip", 21.0), key("Rig.Left", 10.0), key("Rig.Right", 30.0)],
					2 => vec![key("Rig.Left", 20.0)],
					5 => vec![key("Rig.Right", 40.0)],
					7 => vec![key("Rig.Left", 30.0), key("Rig.Right", 100.0)],
					_ => vec![],
				};
				let actions = match i {
					4 => vec![serde_json::json!({"at": t, "target": "Rig", "set": {"PrimaryPart": "Rig.Right"}})],
					6 => vec![serde_json::json!({"at": t, "target": "Rig", "set": {"PrimaryPart": null}})],
					8 => vec![
						serde_json::json!({"at": t, "target": "Rig", "set": {"PrimaryPart": "Rig.Right"}}),
						serde_json::json!({"at": t, "target": "Rig.Right", "set": {"CFrame": [70, -2, 0, 0, -1, 0, 1, 0, 0, 0, 0, 1]}}),
					],
					9 => vec![serde_json::json!({"at": t, "target": "Rig.Right", "set": {"PivotOffset": [5, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]}})],
					_ => vec![],
				};
				let playback = serde_json::to_vec(&serde_json::json!({"frames": [t], "actions": actions, "motion": motion})).unwrap();
				live.push(LiveFrame {
					scene: match i {
						0 => Some(bytes.as_slice()),
						1 => Some(extra.as_slice()),
						_ => None,
					},
					parents: match i {
						0 => &root,
						1 => &parts,
						_ => &[],
					},
					refs: match i {
						0 => &refs,
						3 => &primary,
						_ => &[],
					},
					playback: &playback,
					camera: b"[]",
				}).unwrap();
				let beam = &live.frame().unwrap().beams[0];
				assert_eq!(beam.attachment0, glam::Affine3A::from_translation(glam::Vec3::X * 21.0), "frame {i}");
				assert_eq!(beam.attachment1.translation.y, if i == 9 { 3.0 } else { 0.0 }, "frame {i}");
				assert_eq!(beam.attachment1.translation.x, pivot, "frame {i}");
			}
			assert_eq!((live.differed(), live.documents_differed(), live.remade()), (0, 0, 0));
		}
	}

	#[test]
	fn an_attachment_track_under_a_folder_does_not_repeat_the_primary_parts_motion() {
		let frame = |x| CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity());
		let scene = model(vec![
			InstanceBuilder::new("Model").with_name("Rig").with_children([
				InstanceBuilder::new("Part").with_name("Body").with_property("CFrame", frame(10.0)),
				InstanceBuilder::new("Folder").with_name("Mount").with_child(InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", frame(2.0))),
			]),
			InstanceBuilder::new("Attachment").with_name("Fixed"),
			InstanceBuilder::new("Beam").with_name("Ray"),
		]);
		let refs = [
			("Rig".to_string(), "PrimaryPart".to_string(), "Rig.Body".to_string()),
			("Ray".to_string(), "Attachment0".to_string(), "Rig.Mount.Tip".to_string()),
			("Ray".to_string(), "Attachment1".to_string(), "Fixed".to_string()),
		];
		let parents = [String::new(), String::new(), String::new()];
		for single in [true, false] {
			let mut live = Live::new().with_mode(super::Mode::Check).with_single_doc(single);
			for (i, body) in [10.0, 30.0, 40.0].into_iter().enumerate() {
				let t = at(i as u32);
				let tip = if i == 0 { 12.0 } else { 32.0 };
				let motion = |target: &str, x: f32| serde_json::json!({"target": target, "keys": [{"at": t, "cframe": [x, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]}]});
				let mut keys = vec![motion("Rig.Body", body)];
				if i < 2 {
					keys.push(motion("Rig.Mount.Tip", tip));
				}
				let playback = serde_json::to_vec(&serde_json::json!({"frames": [t], "motion": keys})).unwrap();
				live.push(LiveFrame {
					scene: (i == 0).then_some(scene.as_slice()),
					parents: if i == 0 { &parents } else { &[] },
					refs: if i == 0 { &refs } else { &[] },
					playback: &playback,
					camera: b"[]",
				}).unwrap();
				assert_eq!(live.frame().unwrap().beams[0].attachment0.translation.x, tip);
			}
			assert_eq!(live.differed(), 0);
			assert_eq!(live.documents_differed(), 0);
			assert_eq!(live.remade(), 0);
		}
	}

	/// A small random stream, the same for a seed: a rig walking and holding still, a trail and an emitter on it, effects
	/// switched under a model that new parts keep coming into, a model parented out of the world and back and into a
	/// folder, parts parented into a folder in another order than they first moved, beams given their attachments later
	/// by reference, Explosions, two frames in a take at times.
	struct Stream {
		seed: u64,
		frame: u32,
		parts: u32,
		beams: u32,
	}

	/// A take: new roots (with their parents' paths), references, playback entries, camera keys
	type Take = (Vec<(InstanceBuilder, String)>, Vec<(String, String, String)>, serde_json::Value, serde_json::Value);

	impl Stream {
		fn next(&mut self) -> u64 {
			self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			self.seed >> 33
		}

		fn chance(&mut self, percent: u64) -> bool {
			self.next() % 100 < percent
		}

		fn world() -> InstanceBuilder {
			let body = InstanceBuilder::new("Part")
				.with_name("Body")
				.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
				.with_property("CFrame", CFrame::new(Vector3::new(0.0, 3.0, 0.0), Matrix3::identity()))
				.with_child(InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", CFrame::new(Vector3::new(0.0, 1.0, 0.0), Matrix3::identity())))
				.with_child(InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", CFrame::new(Vector3::new(0.0, -1.0, 0.0), Matrix3::identity())))
				.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Sparks").with_property("Enabled", false).with_property("Rate", 40.0f32))
				.with_child(InstanceBuilder::new("PointLight").with_name("Lamp").with_property("Enabled", false));
			let rig = InstanceBuilder::new("Model").with_name("Rig").with_child(body);
			let core = InstanceBuilder::new("Part")
				.with_name("Core")
				.with_property("CFrame", CFrame::new(Vector3::new(6.0, 2.0, 0.0), Matrix3::identity()))
				.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Glow").with_property("Rate", 15.0f32))
				.with_child(InstanceBuilder::new("Fire").with_name("Flame").with_property("Enabled", false));
			let fx = InstanceBuilder::new("Model").with_name("Fx").with_child(core);
			let pad = InstanceBuilder::new("Part").with_name("Pad").with_property("Size", Vector3::new(8.0, 1.0, 8.0)).with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()));
			let crates = (0..3).map(|index| InstanceBuilder::new("Part").with_name(format!("Crate{index}")).with_property("CFrame", CFrame::new(Vector3::new(-4.0 - index as f32 * 2.0, 1.0, 3.0), Matrix3::identity())));
			InstanceBuilder::new("Folder").with_name("World").with_child(rig).with_child(fx).with_child(pad).with_children(crates).with_child(InstanceBuilder::new("Folder").with_name("Store"))
		}

		/// The next take: new roots (with their parents' paths), references, playback entries, camera keys.
		fn take(&mut self) -> Take {
			let mut roots = Vec::new();
			let mut refs = Vec::new();
			let mut actions = Vec::new();
			let mut motion = Vec::new();
			let mut frames = Vec::new();
			let mut camera = Vec::new();
			if self.frame == 0 {
				roots.push((Self::world(), String::new()));
			}
			let count = if self.frame > 0 && self.chance(20) { 2 } else { 1 };
			for _ in 0..count {
				let frame = self.frame;
				self.frame += 1;
				let t = at(frame);
				frames.push(t);
				let x = (frame as f64 * 0.3).sin() * 4.0;
				camera.push(serde_json::json!({"at": t, "cframe": [x, 6.0, 14.0, 1.0, 0.0, 0.0, 0.0, 0.94, 0.33, 0.0, -0.33, 0.94], "fov": 70.0}));
				// the rig walks, or holds still (no key) for a while
				if frame == 0 || self.chance(70) {
					let y = 3.0 + (frame % 7) as f64 * 0.1;
					motion.push(serde_json::json!({"keys": [{"at": t, "cframe": [x, y, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}], "target": "World.Rig.Body"}));
				}
				if self.chance(30) {
					actions.push(serde_json::json!({"at": t, "set": {"Transparency": (self.next() % 10) as f64 / 10.0}, "target": "World.Pad"}));
				}
				if self.chance(15) {
					actions.push(serde_json::json!({"at": t, "enabled": self.chance(50), "target": "World.Fx"}));
				}
				if self.chance(15) {
					actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "enabled": self.chance(60), "target": "World.Rig.Body.Sparks"}));
				}
				if self.chance(10) {
					actions.push(serde_json::json!({"at": t, "emit": 1 + self.next() % 5, "target": "World.Rig.Body.Sparks"}));
				}
				if self.chance(8) {
					actions.push(serde_json::json!({"at": t, "set": {"Enabled": self.chance(50)}, "target": "World.Rig.Body.Lamp"}));
				}
				if self.chance(6) {
					let to = ["", "World", "World.Store"][(self.next() % 3) as usize];
					actions.push(serde_json::json!({"at": t, "parent": to, "target": "World.Fx"}));
				}
				if self.chance(6) {
					let index = self.next() % 3;
					let to = ["World.Store", "World", ""][(self.next() % 3) as usize];
					actions.push(serde_json::json!({"at": t, "parent": to, "target": format!("World.Crate{index}")}));
				}
				if self.chance(10) {
					// a new part with its emitter under the switched model, after its switches
					let name = format!("P{}", self.parts);
					self.parts += 1;
					let part = InstanceBuilder::new("Part")
						.with_name(name.clone())
						.with_property("CFrame", CFrame::new(Vector3::new(6.0, 4.0 + self.parts as f32, 0.0), Matrix3::identity()))
						.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Puff").with_property("Rate", 8.0f32));
					roots.push((part, "World.Fx".into()));
					if self.chance(50) {
						actions.push(serde_json::json!({"at": t, "set": {"Color": [0.2, 0.4, 0.9]}, "target": format!("World.Fx.{name}")}));
					}
				}
				if self.chance(5) {
					let name = format!("Boom{}", self.parts);
					self.parts += 1;
					roots.push((InstanceBuilder::new("Explosion").with_name(name), "World".into()));
				}
				if self.chance(6) {
					// a model with an emitter that appears now: the recorder hides it from the start (out of the world at 0)
					// and shows it at its frame, in one take
					let name = format!("Prop{}", self.parts);
					self.parts += 1;
					let base = InstanceBuilder::new("Part")
						.with_name("Base")
						.with_property("CFrame", CFrame::new(Vector3::new(-6.0, 1.0 + self.parts as f32, -3.0), Matrix3::identity()))
						.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 12.0f32));
					roots.push((InstanceBuilder::new("Model").with_name(name.clone()).with_child(base), "World".into()));
					actions.push(serde_json::json!({"at": 0.0, "parent": "", "target": format!("World.{name}")}));
					actions.push(serde_json::json!({"at": t, "parent": "World", "target": format!("World.{name}")}));
				}
				if self.chance(6) {
					let name = format!("Beam{}", self.beams);
					self.beams += 1;
					roots.push((InstanceBuilder::new("Beam").with_name(name.clone()).with_property("Width0", 0.5f32).with_property("Width1", 0.5f32), "World.Rig.Body".into()));
					refs.push((format!("World.Rig.Body.{name}"), "Attachment0".into(), "World.Rig.Body.A0".into()));
					refs.push((format!("World.Rig.Body.{name}"), "Attachment1".into(), "World.Fx.Core".into()));
				}
			}
			// (the recorder hands over a take's actions record by record, not in time order)
			if actions.len() > 1 && self.chance(50) {
				actions.reverse();
			}
			let playback = serde_json::json!({"actions": actions, "motion": motion, "frames": frames});
			(roots, refs, playback, serde_json::Value::Array(camera))
		}
	}

	/// What a recorder hides from the start as it appears later (parented out of the world at 0 and back at its frame, in
	/// the take it came in) extends the kept resolution, after other actions and parentings, and draws what resolving anew
	/// draws.
	#[test]
	fn what_came_hidden_from_the_start_extends_the_kept_resolution() {
		let mut live = Live::new().with_mode(super::Mode::Check);
		let mut frame = 0;
		for index in 0..12 {
			let t = at(frame);
			let mut roots = Vec::new();
			let mut actions = vec![
				serde_json::json!({"at": t, "set": {"Transparency": (index % 3) as f64 / 4.0}, "target": "World.Pad"}),
				serde_json::json!({"at": t, "parent": (["World.Store", "World"][index % 2]), "target": "World.Crate1"}),
			];
			if index == 0 {
				roots.push((Stream::world(), String::new()));
			} else if index % 3 == 0 {
				let name = format!("Prop{index}");
				let base = InstanceBuilder::new("Part")
					.with_name("Base")
					.with_property("CFrame", CFrame::new(Vector3::new(-6.0, 1.0, -3.0), Matrix3::identity()))
					.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 12.0f32));
				roots.push((InstanceBuilder::new("Model").with_name(name.clone()).with_child(base), "World".into()));
				actions.push(serde_json::json!({"at": 0.0, "parent": "", "target": format!("World.{name}")}));
				actions.push(serde_json::json!({"at": t, "parent": "World", "target": format!("World.{name}")}));
			}
			frame += 1;
			let parents: Vec<String> = roots.iter().map(|(_, parent)| parent.clone()).collect();
			let scene = (!roots.is_empty()).then(|| model(roots.into_iter().map(|(root, _)| root).collect()));
			let playback = serde_json::to_vec(&serde_json::json!({"actions": actions, "frames": [t]})).unwrap();
			live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &[], playback: &playback, camera: b"[]" }).unwrap();
			live.scene().unwrap();
		}
		assert_eq!((live.differed(), live.documents_differed(), live.remade()), (0, 0, 0));
		// (an earlier action on what was there before is still made anew)
		let t = at(frame);
		let actions = serde_json::json!([{"at": 0.0, "parent": "", "target": "World.Crate2"}]);
		let playback = serde_json::to_vec(&serde_json::json!({"actions": actions, "frames": [t]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &playback, camera: b"[]" }).unwrap();
		live.scene().unwrap();
		assert_eq!((live.differed(), live.documents_differed(), live.remade()), (0, 0, 1));
	}

	#[test]
	fn live_viewport_zoom_starts_from_the_limit_when_the_camera_returns() {
		use crate::render::camera::CameraSpec;
		use crate::scene::guis::ViewportKind;
		use glam::{Vec3, Vec4};
		use serde_json::json;

		let view = "PlayerGui.Menu.View";
		let lens = "PlayerGui.Menu.View.Lens";
		let other = "PlayerGui.Menu.View.Other";
		let yaw = Matrix3::new(Vector3::new(0.0, 0.0, 1.0), Vector3::new(0.0, 1.0, 0.0), Vector3::new(-1.0, 0.0, 0.0));
		let camera = |name: &str, fov: f32| InstanceBuilder::new("Camera").with_name(name).with_property("FieldOfView", fov)
			.with_property("CFrame", CFrame::new(Vector3::new(10.0, 0.0, 0.0), yaw));
		let frame = InstanceBuilder::new("ViewportFrame").with_name("View")
			.with_child(camera("Lens", 70.0)).with_child(camera("Other", 40.0))
			.with_child(InstanceBuilder::new("WorldModel").with_child(InstanceBuilder::new("Part")));
		let menu = InstanceBuilder::new("ScreenGui").with_name("Menu").with_child(frame);
		let bytes = model(vec![InstanceBuilder::new("PlayerGui").with_name("PlayerGui").with_child(menu)]);
		let mut live = Live::new().with_mode(super::Mode::Kept);
		live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], refs: &[(view.into(), "CurrentCamera".into(), lens.into())], ..Default::default() }).unwrap();
		let steps = [
			(lens, json!({"FieldOfView":70}), 70.0f32),
			(lens, json!({"FieldOfView":{"add":60}}), 120.0),
			(view, json!({"CurrentCamera":other}), 40.0),
			(lens, json!({"FieldOfView":{"add":-1}}), 40.0),
			(view, json!({"CurrentCamera":lens}), 119.0),
			(lens, json!({"FieldOfView":{"add":-130}}), 1.0),
			(lens, json!({"FieldOfView":{"add":1}}), 2.0),
		];
		for (i, (target, set, expected)) in steps.into_iter().enumerate() {
			let t = at(i as u32);
			let playback = serde_json::to_vec(&json!({"frames":[t], "actions":[{"at":t, "target":target, "set":set}]})).unwrap();
			live.push(LiveFrame { playback: &playback, ..Default::default() }).unwrap();
			let scene = live.frame().unwrap();
			let viewport = scene.guis.iter().flat_map(|gui| &gui.viewports).next().unwrap();
			let ViewportKind::Framed(camera) = &viewport.kind else { panic!("expected a framed world") };
			assert_eq!(camera.fov, expected, "frame {i}");
			let spec = CameraSpec::CFrame { components: camera.camera, fov: camera.fov, near: None };
			for (w, h) in [(400, 200), (200, 400)] {
				let placed = spec.place(None, w, h);
				let aspect = w as f32 / h as f32;
				let up = (expected.to_radians() * 0.5).tan();
				// Looking down -X with -Z to the right.
				let point = Vec3::new(0.0, 2.5 * up, -5.0 * aspect * up);
				let ndc = placed.view_projection(aspect).project_point3(point);
				assert!((ndc.x - 0.5).abs() < 1e-5 && (ndc.y - 0.25).abs() < 1e-5);
				let ray = placed.ray_unprojection(aspect) * Vec4::new(0.5, 0.25, 1.0, 1.0);
				assert!(ray.truncate().normalize().distance((point - placed.eye).normalize()) < 1e-5);
			}
			assert_eq!(live.remade(), 0);
		}
	}

	#[test]
	fn live_is_still_since_draw_tracks_camera_actions_and_effects() {
		let mut live = Live::new().without_screen();
		assert!(!live.is_still_since_draw(), "not still before the first draw");
		let cam = |x: f64, at: f64| serde_json::to_vec(&serde_json::json!([{"at": at, "cframe": [x, 5.0, 12.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "fov": 70.0}])).unwrap();
		let scene_bytes = model(vec![mover()]);
		let pb0 = serde_json::to_vec(&serde_json::json!({"frames": [0.0]})).unwrap();
		live.push(LiveFrame { scene: Some(&scene_bytes), parents: &[String::new()], refs: &[], playback: &pb0, camera: &cam(0.0, 0.0) }).unwrap();
		assert!(!live.is_still_since_draw());
		live.frame().unwrap();
		assert!(live.is_still_since_draw(), "still right after drawing a static scene");

		// Advancing frame with identical camera and no world deltas stays still.
		let pb1 = serde_json::to_vec(&serde_json::json!({"frames": [at(1)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb1, camera: &cam(0.0, at(1)) }).unwrap();
		assert!(live.is_still_since_draw(), "identical camera key and empty delta stays still");

		// PlayerGui-only actions are filtered out by `without_screen`, so the 3D world remains still.
		let pb_gui = serde_json::to_vec(&serde_json::json!({"actions": [{"at": at(2), "set": {"Visible": false}, "target": "PlayerGui.Hud"}], "frames": [at(2)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb_gui, camera: &cam(0.0, at(2)) }).unwrap();
		assert!(live.is_still_since_draw(), "PlayerGui-only action does not dirty the 3D world");

		// Moving the camera breaks stillness until redrawn.
		let pb3 = serde_json::to_vec(&serde_json::json!({"frames": [at(3)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb3, camera: &cam(1.0, at(3)) }).unwrap();
		assert!(!live.is_still_since_draw(), "camera move breaks stillness");
		live.frame().unwrap();
		assert!(live.is_still_since_draw(), "still again after redrawing");

		// Enabling a particle emitter via timeline action breaks stillness on subsequent frames even with empty takes.
		let pb4 = serde_json::to_vec(&serde_json::json!({"actions": [{"at": at(4), "class": "ParticleEmitter", "enabled": true, "target": "Mover.Sparks"}], "frames": [at(4)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb4, camera: &cam(1.0, at(4)) }).unwrap();
		assert!(!live.is_still_since_draw());
		live.frame().unwrap();
		let pb5 = serde_json::to_vec(&serde_json::json!({"frames": [at(5)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb5, camera: &cam(1.0, at(5)) }).unwrap();
		assert!(!live.is_still_since_draw(), "active ParticleEmitter is never still when time advances");
	}

	#[test]
	fn a_kept_live_scene_is_the_scene_resolved_anew_at_each_frame() {
		for seed in [1u64, 7, 42, 1234] {
			let mut live = Live::new().with_mode(super::Mode::Check);
			let mut stream = Stream { seed, frame: 0, parts: 0, beams: 0 };
			while stream.frame < 150 {
				let (roots, refs, playback, camera) = stream.take();
				let parents: Vec<String> = roots.iter().map(|(_, parent)| parent.clone()).collect();
				let scene = (!roots.is_empty()).then(|| model(roots.into_iter().map(|(root, _)| root).collect()));
				let playback = serde_json::to_vec(&playback).unwrap();
				let camera = serde_json::to_vec(&camera).unwrap();
				live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &refs, playback: &playback, camera: &camera }).unwrap();
				live.scene().unwrap();
			}
			assert_eq!((live.differed(), live.documents_differed()), (0, 0), "seed {seed}");
		}
	}

	/// A board of ViewportFrames on a part in the world, as a shop's billboard shows its units: a skinned rig whose Bones and
	/// parts move, one in a frame the GUI hides, one that fades away whole, a camera in a frame's world, a joint that takes
	/// another part, parts that come into a world and leave it for the place's; and a label beside them.
	struct Board {
		seed: u64,
		frame: u32,
		/// What the next takes may change besides the rigs' motion
		events: bool,
		added: u32,
		out: bool,
		/// Where the camera looks in each frame: at the board, or away from it (none: no camera keys)
		look: Option<fn(u32) -> bool>,
	}

	impl Board {
		fn next(&mut self) -> u64 {
			self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			self.seed >> 33
		}

		fn chance(&mut self, percent: u64) -> bool {
			self.events && self.next() % 100 < percent
		}

		fn frame(name: &str, class: &str) -> InstanceBuilder {
			let place = CFrame::new(Vector3::new(0.0, 1.0, 12.0), Matrix3::identity());
			let body = InstanceBuilder::new("MeshPart").with_name("Body").with_property("MeshId", rbx_dom_weak::types::ContentId::from("rbxassetid://1")).with_property("HasSkinnedMesh", true).with_property("Size", Vector3::new(2.0, 3.0, 1.0)).with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()));
			let hip = InstanceBuilder::new("Bone").with_name("Hip").with_child(InstanceBuilder::new("Bone").with_name("Knee"));
			let root = InstanceBuilder::new("Part").with_name("Root").with_property("Size", Vector3::new(1.0, 1.0, 1.0)).with_child(hip);
			let spare = InstanceBuilder::new("Part").with_name("Spare").with_property("CFrame", CFrame::new(Vector3::new(3.0, 0.0, 0.0), Matrix3::identity())).with_child(InstanceBuilder::new("Bone").with_name("Wing"));
			let joint = InstanceBuilder::new("Motor6D").with_name("Joint").with_property("Part0", root.referent()).with_property("Part1", body.referent());
			// (an emitter on the rig: a ViewportFrame draws none)
			let aura = InstanceBuilder::new("ParticleEmitter").with_name("Aura").with_property("Rate", 20.0f32);
			let root = root.with_child(aura);
			let rig = InstanceBuilder::new("Model").with_name("Rig").with_child(body).with_child(root).with_child(spare).with_child(joint);
			InstanceBuilder::new(class)
				.with_name(name)
				.with_property("CameraCFrame", place)
				.with_property("CameraFieldOfView", 50.0f32)
				.with_child(InstanceBuilder::new("WorldModel").with_name("World").with_child(rig))
				.with_child(InstanceBuilder::new("UICorner").with_name("Corner"))
		}

		fn take(&mut self) -> Take {
			let frame = self.frame;
			self.frame += 1;
			let t = at(frame);
			let (mut roots, mut actions, mut motion) = (Vec::new(), Vec::new(), Vec::new());
			if frame == 0 {
				let hidden = InstanceBuilder::new("Frame").with_name("Panel").with_property("Visible", false).with_child(Self::frame("Hidden", "ViewportFrame"));
				let label = InstanceBuilder::new("TextLabel").with_name("Label").with_property("Text", "Units").with_property("ZIndex", 3i32);
				let board = InstanceBuilder::new("SurfaceGui").with_name("Board").with_child(Self::frame("Shown", "ViewportFrame")).with_child(Self::frame("Fading", "ViewportFrame")).with_child(hidden).with_child(label);
				let sign = InstanceBuilder::new("BillboardGui").with_name("Sign").with_child(Self::frame("Shown", "ViewportFrame"));
				let post = InstanceBuilder::new("Part").with_name("Post").with_property("Size", Vector3::new(8.0, 6.0, 1.0)).with_child(board).with_child(sign);
				roots.push((InstanceBuilder::new("Folder").with_name("World").with_child(post), String::new()));
				// a menu's, on the screen (a live scene without its screen leaves it out)
				let menu = InstanceBuilder::new("ScreenGui").with_name("Menu").with_child(Self::frame("Shown", "ViewportFrame")).with_child(InstanceBuilder::new("TextLabel").with_name("Label"));
				roots.push((InstanceBuilder::new("PlayerGui").with_name("PlayerGui").with_child(menu), String::new()));
			}
			// (moved, not turned: a turn's keys rounded to f32 are not quite a rotation, which a kept and a fresh document
			// round apart)
			let (sin, cos) = (frame as f64 * 0.07).sin_cos();
			let turned = |x: f64| serde_json::json!([x + sin, cos, 0.25 * sin, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
			for (at_frame, x) in [("World.Post.Board.Shown", 0.0), ("World.Post.Board.Fading", 0.5), ("World.Post.Board.Panel.Hidden", 1.0), ("World.Post.Sign.Shown", 1.5), ("PlayerGui.Menu.Shown", 2.0)] {
				for (what, x) in [("Root", x), ("Root.Hip", x + 0.1), ("Root.Hip.Knee", x + 0.2), ("Body", x + 0.3)] {
					if !self.events || self.next() % 100 < 70 {
						motion.push(serde_json::json!({"keys": [{"at": t, "cframe": turned(x)}], "target": format!("{at_frame}.World.Rig.{what}")}));
					}
				}
			}
			if self.chance(10) {
				let visible = self.next().is_multiple_of(2);
				actions.push(serde_json::json!({"at": t, "set": {"Visible": visible}, "target": "World.Post.Board.Panel"}));
			}
			if self.chance(12) {
				let gone = if self.next().is_multiple_of(2) { 1.0 } else { 0.0 };
				for part in ["Body", "Root", "Spare"] {
					actions.push(serde_json::json!({"at": t, "set": {"Transparency": gone}, "target": format!("World.Post.Board.Fading.World.Rig.{part}")}));
				}
			}
			if self.chance(10) {
				let text = format!("Units {frame}");
				actions.push(serde_json::json!({"at": t, "set": {"Text": text}, "target": "World.Post.Board.Label"}));
			}
			if self.chance(10) {
				let opacity = (self.next() % 3) as f64 * 0.5;
				actions.push(serde_json::json!({"at": t, "set": {"ImageTransparency": opacity}, "target": "World.Post.Board.Shown"}));
			}
			if self.chance(10) {
				actions.push(serde_json::json!({"at": t, "set": {"Enabled": !self.next().is_multiple_of(3)}, "target": "World.Post.Sign"}));
			}
			if self.chance(10) {
				let text = format!("Menu {frame}");
				actions.push(serde_json::json!({"at": t, "set": {"Text": text}, "target": "PlayerGui.Menu.Label"}));
			}
			// the joint takes another part, whose Bones are others
			if self.chance(10) {
				let part = if self.next().is_multiple_of(2) { "Root" } else { "Spare" };
				actions.push(serde_json::json!({"at": t, "set": {"Part0": format!("World.Post.Board.Shown.World.Rig.{part}")}, "target": "World.Post.Board.Shown.World.Rig.Joint"}));
			}
			// a part that comes: into a frame's world, or into the place (which changes nothing in the GUIs)
			if self.chance(12) {
				self.added += 1;
				let part = InstanceBuilder::new("Part").with_name(format!("Extra{}", self.added)).with_property("CFrame", CFrame::new(Vector3::new(1.0, 2.0, 0.0), Matrix3::identity()));
				roots.push((part, if self.next().is_multiple_of(2) { "World.Post.Board.Shown.World.Rig".to_string() } else { "World".to_string() }));
			}
			// the spare part leaves its rig for the place and comes back, moving all the while (not with a camera: a scene
			// resolved anew, which that test compares with, walks a moved stretch where the file has it)
			if self.look.is_none() && self.chance(10) {
				self.out = !self.out;
				actions.push(serde_json::json!({"at": t, "parent": if self.out { "World" } else { "World.Post.Sign.Shown.World.Rig" }, "target": "World.Post.Sign.Shown.World.Rig.Spare"}));
			}
			let playback = serde_json::json!({"actions": actions, "motion": motion, "frames": [t]});
			// the board (the post at the origin) seen from 30 studs in front, or the camera turned round
			let camera = match self.look {
				Some(look) => {
					let turn = if look(frame) { 1.0 } else { -1.0 };
					serde_json::json!([{"at": t, "cframe": [0.0, 3.0, -30.0, -turn, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -turn], "fov": 70.0}])
				}
				None => serde_json::json!([]),
			};
			(roots, Vec::new(), playback, camera)
		}

		fn run(seed: u64, events: bool, screen: bool, frames: u32, each: impl FnMut(u32, &Scene)) {
			Self::run_with(seed, events, screen, frames, super::Mode::Check, None, each);
		}

		#[allow(clippy::too_many_arguments)]
		fn run_with(seed: u64, events: bool, screen: bool, frames: u32, mode: super::Mode, look: Option<fn(u32) -> bool>, mut each: impl FnMut(u32, &Scene)) {
			let live = Live::new().with_mode(mode);
			let mut live = if screen { live } else { live.without_screen() };
			let mut board = Board { seed, frame: 0, events, added: 0, out: false, look };
			while board.frame < frames {
				let (roots, refs, playback, camera) = board.take();
				let parents: Vec<String> = roots.iter().map(|(_, parent)| parent.clone()).collect();
				let scene = (!roots.is_empty()).then(|| model(roots.into_iter().map(|(root, _)| root).collect()));
				let playback = serde_json::to_vec(&playback).unwrap();
				let camera = serde_json::to_vec(&camera).unwrap();
				live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &refs, playback: &playback, camera: &camera }).unwrap();
				each(board.frame, &live.scene().unwrap());
			}
			assert_eq!((live.differed(), live.documents_differed()), (0, 0), "seed {seed}, screen {screen}");
		}
	}

	/// What a GUI's ViewportFrames show is, whatever changes in and around them, what a GUI read anew shows.
	#[test]
	fn a_guis_viewport_worlds_kept_are_the_worlds_read_anew() {
		for seed in [3u64, 11, 77, 2026] {
			for screen in [false, true] {
				Board::run(seed, true, screen, 150, |_, _| {});
			}
		}
	}

	/// While only what is in its ViewportFrames moves, a GUI is not read again: its content stays the one it had.
	#[test]
	fn a_rig_moving_in_a_viewport_frame_leaves_its_guis_content_alone() {
		// (the world's two; and the screen's, in a live scene that keeps its screen)
		for (screen, guis) in [(false, 2), (true, 3)] {
			let mut first: Vec<std::sync::Arc<Vec<u8>>> = Vec::new();
			let mut bones = vec![std::collections::BTreeSet::new(); guis];
			Board::run(5, false, screen, 40, |frame, scene| {
				// (the GUIs with ViewportFrames: a scene with its screen holds Roblox's own too)
				let shown: Vec<_> = scene.guis.iter().filter(|gui| !gui.viewports.is_empty()).collect();
				let content: Vec<_> = shown.iter().map(|gui| gui.content.clone()).collect();
				assert_eq!(content.len(), guis);
				if frame == 2 {
					first = content;
				} else if frame > 2 {
					assert!(content.iter().zip(&first).all(|(now, then)| std::sync::Arc::ptr_eq(now, then)), "frame {frame}, screen {screen}");
				}
				for (gui, places) in shown.iter().zip(&mut bones) {
					// (a bone of the part joined to the skinned one: the joints are found)
					let skeleton = gui.viewports[0].scene.parts.iter().find_map(|part| part.skeleton.as_ref()).expect("a skinned part");
					places.insert(format!("{:?}", skeleton.bones.get("Hip").expect("the joined part's bone")));
				}
			});
			assert!(bones.iter().all(|bones| bones.len() == 40), "and the rigs moved in every frame");
		}
	}

	/// While the camera looks away from a board its ViewportFrames keep what they showed, however their rigs move; when it
	/// turns back they show at once what a GUI read anew shows.
	#[test]
	fn a_guis_viewport_worlds_out_of_view_wait_until_it_comes_into_view() {
		fn look(frame: u32) -> bool {
			!(10..30).contains(&frame) && !(45..47).contains(&frame)
		}
		// (two loads of the file: their referents differ)
		let compared = |scene: &Scene| {
			let text = super::compared(scene);
			let mut out = String::with_capacity(text.len());
			let mut rest = text.as_str();
			while let Some(found) = rest.find("Ref(Some(") {
				out.push_str(&rest[..found]);
				out.push_str("Ref(Some)");
				let after = &rest[found + "Ref(Some(".len()..];
				rest = &after[after.find("))").map_or(after.len(), |end| end + 2)..];
			}
			out.push_str(rest);
			out
		};
		let mut anew = Vec::new();
		// (as a checked live scene compares it: without the screen's GUIs, which a scene without its screen leaves out)
		Board::run_with(9, true, false, 60, super::Mode::Anew, Some(look), |_, scene| {
			let mut scene = scene.clone();
			scene.guis.retain(|gui| !matches!(gui.kind, crate::scene::guis::GuiKind::Screen(_) | crate::scene::guis::GuiKind::Chrome(_)));
			anew.push(compared(&scene));
		});
		let mut held = None;
		Board::run_with(9, true, false, 60, super::Mode::Kept, Some(look), |frame, scene| {
			// (a GUI read whole, as a change in its own content reads it, shows its worlds as they are: what is held starts again)
			let worlds: Vec<_> = scene.guis.iter().flat_map(|gui| gui.viewports.iter().map(move |viewport| (gui.content.clone(), viewport.scene.clone()))).collect();
			if look(frame - 1) {
				let (kept, fresh) = (compared(scene), &anew[frame as usize - 1]);
				if &kept != fresh {
					let at = kept.bytes().zip(fresh.bytes()).take_while(|(x, y)| x == y).count();
					panic!("frame {frame}, in view, at byte {at}:\n  kept: {}\n  anew: {}", &kept[at.saturating_sub(200)..(at + 300).min(kept.len())], &fresh[at.saturating_sub(200)..(at + 300).min(fresh.len())]);
				}
				held = None;
			} else if let Some(held) = &held {
				type Held = Vec<(std::sync::Arc<Vec<u8>>, std::sync::Arc<Scene>)>;
				let read_whole = |a: &Held, b: &Held| a.len() != b.len() || a.iter().zip(b).any(|(a, b)| !std::sync::Arc::ptr_eq(&a.0, &b.0));
				let same = |a: &Held, b: &Held| a.iter().zip(b).all(|(a, b)| std::sync::Arc::ptr_eq(&a.1, &b.1));
				if !read_whole(&worlds, held) {
					assert!(same(&worlds, held), "frame {frame}, out of view");
				}
			}
			if !look(frame - 1) && held.as_ref().is_none_or(|held| held.len() != worlds.len() || held.iter().zip(&worlds).any(|(a, b)| !std::sync::Arc::ptr_eq(&a.0, &b.0))) {
				held = Some(worlds);
			}
		});
	}

	/// A long session of moving emitters ([`fast_live_history_draws_what_the_forms_before_draw_across_moving_emitters_bursts_and_long_sessions`]): a
	/// part's and an attachment's on a rig that walks round and turns (and holds still a while), a still one's, a burst-only
	/// one's; bursts, Rate switched off and on, Clears, lifetimes short enough that births die all along, and a camera that
	/// cuts away from them and back.
	struct Session {
		seed: u64,
		frame: u32,
		away: bool,
		smoke_out: bool,
	}

	impl Session {
		fn next(&mut self) -> u64 {
			self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			self.seed >> 33
		}

		fn chance(&mut self, percent: u64) -> bool {
			self.next() % 100 < percent
		}

		fn world() -> InstanceBuilder {
			let emitter = |name: &str, rate: f32, life: (f32, f32)| {
				InstanceBuilder::new("ParticleEmitter").with_name(name).with_property("Rate", rate).with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(life.0, life.1)).with_property("Speed", rbx_dom_weak::types::NumberRange::new(2.0, 4.0))
			};
			let body = InstanceBuilder::new("Part")
				.with_name("Body")
				.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
				.with_property("CFrame", CFrame::new(Vector3::new(0.0, 3.0, 4.0), Matrix3::identity()))
				.with_child(InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", CFrame::new(Vector3::new(0.5, 1.0, 0.0), Matrix3::identity())).with_child(emitter("Wisp", 30.0, (0.4, 0.8))))
				.with_child(emitter("Sparks", 25.0, (0.5, 1.0)));
			let post = InstanceBuilder::new("Part").with_name("Post").with_property("CFrame", CFrame::new(Vector3::new(5.0, 2.0, 0.0), Matrix3::identity())).with_child(emitter("Smoke", 12.0, (1.0, 2.0)));
			let ground = InstanceBuilder::new("Part").with_name("Ground").with_property("CFrame", CFrame::new(Vector3::new(-5.0, 1.0, 0.0), Matrix3::identity())).with_child(emitter("Dust", 0.0, (0.3, 0.6)));
			InstanceBuilder::new("Folder").with_name("World").with_child(InstanceBuilder::new("Model").with_name("Rig").with_child(body)).with_child(post).with_child(ground)
		}

		fn take(&mut self) -> Take {
			let mut actions = Vec::new();
			let mut motion = Vec::new();
			let roots = if self.frame == 0 { vec![(Self::world(), String::new())] } else { Vec::new() };
			let frame = self.frame;
			self.frame += 1;
			let t = at(frame);
			// the camera looks at the emitters, or cuts away from them for a while
			if self.chance(3) {
				self.away = !self.away;
			}
			let x = if self.away { 400.0 } else { (frame as f64 * 0.02).sin() * 2.0 };
			let camera = serde_json::json!([{"at": t, "cframe": [x, 6.0, 16.0, 1.0, 0.0, 0.0, 0.0, 0.94, 0.33, 0.0, -0.33, 0.94], "fov": 70.0}]);
			// the rig walks round, turning, or holds still (no key) for a while
			if frame == 0 || self.chance(80) {
				let angle = frame as f64 * 0.05;
				let (sin, cos) = angle.sin_cos();
				motion.push(serde_json::json!({"keys": [{"at": t, "cframe": [4.0 * sin, 3.0, 4.0 * cos, cos, 0.0, sin, 0.0, 1.0, 0.0, -sin, 0.0, cos]}], "target": "World.Rig.Body"}));
			}
			if self.chance(6) {
				actions.push(serde_json::json!({"at": t, "emit": 1 + self.next() % 6, "target": "World.Rig.Body.Sparks"}));
			}
			if self.chance(8) {
				actions.push(serde_json::json!({"at": t, "emit": 1 + self.next() % 6, "target": "World.Ground.Dust"}));
			}
			if self.chance(4) {
				actions.push(serde_json::json!({"at": t, "enabled": self.chance(50), "target": "World.Rig.Body.Sparks"}));
			}
			if self.chance(4) {
				actions.push(serde_json::json!({"at": t, "enabled": self.chance(60), "target": "World.Rig.Body.Tip.Wisp"}));
			}
			if self.chance(2) {
				actions.push(serde_json::json!({"at": t, "clear": true, "target": "World.Post.Smoke"}));
			}
			// Smoke leaves the world and comes back: it goes on from the scans it left
			if self.chance(3) {
				self.smoke_out = !self.smoke_out;
				actions.push(serde_json::json!({"at": t, "parent": if self.smoke_out { "" } else { "World.Post" }, "target": "World.Post.Smoke"}));
			}
			if self.chance(2) {
				actions.push(serde_json::json!({"at": t, "clear": true, "target": "World.Rig.Body.Sparks"}));
			}
			let playback = serde_json::json!({"actions": actions, "motion": motion, "frames": [t]});
			(roots, Vec::new(), playback, camera)
		}
	}

	#[test]
	fn fast_live_history_draws_what_the_forms_before_draw_across_moving_emitters_bursts_and_long_sessions() {
		for seed in [3u64, 11] {
			// a live scene with the fast forms against one with the forms before (`R_OBJECT_LIVE_HISTORY_FAST=0`, what a live scene
			// drew before them), each frame: the whole scene (`compared`) and its history bit for bit
			let mut fast = Live::new().with_mode(super::Mode::Kept).with_history_fast(true);
			let mut before = Live::new().with_mode(super::Mode::Kept).with_history_fast(false);
			let mut session = Session { seed, frame: 0, away: false, smoke_out: false };
			while session.frame < 500 {
				let (roots, refs, playback, camera) = session.take();
				let parents: Vec<String> = roots.iter().map(|(_, parent)| parent.clone()).collect();
				let scene = (!roots.is_empty()).then(|| model(roots.into_iter().map(|(root, _)| root).collect()));
				let playback = serde_json::to_vec(&playback).unwrap();
				let camera = serde_json::to_vec(&camera).unwrap();
				for live in [&mut fast, &mut before] {
					live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &refs, playback: &playback, camera: &camera }).unwrap();
				}
				let drawn = fast.frame().unwrap();
				let births: usize = drawn.particles.iter().map(|emitter| emitter.births.as_ref().map_or(0, |births| births.len())).sum();
				let drawn_before = before.frame().unwrap();
				if history_hash(drawn) != history_hash(drawn_before) {
					panic!("seed {seed}: frame {} ({births} births): {}", session.frame, history_difference(drawn, drawn_before));
				}
				let (a, b) = (without_referents(&super::compared(drawn)), without_referents(&super::compared(drawn_before)));
				if a != b {
					let at = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
					let near = |text: &str| String::from_utf8_lossy(&text.as_bytes()[at.saturating_sub(200)..(at + 200).min(text.len())]).into_owned();
					panic!("seed {seed}: frame {}: the scenes differ at byte {at}: {} / {}", session.frame, near(&a), near(&b));
				}
			}
			// (the still emitters went on from the frame before, not worked out again but for the clears, switches and
			// bursts; the two on the moving rig are worked out again each frame, as the forms before work out every one)
			assert!(fast.emitters_kept * 10 >= fast.emitters_drawn * 3, "seed {seed}: {} of {} emitters went on", fast.emitters_kept, fast.emitters_drawn);
			assert_eq!(before.emitters_kept, 0, "seed {seed}");
		}
	}

	/// A live scene that forgets its history behind a window draws every frame as one that keeps it all (the whole scene and
	/// its history bit for bit: moving emitters, bursts, switches, clears, an emitter leaving the world and coming back, a
	/// part's Transparency set every frame and its Color now and then), and holds at most half again the window's keys,
	/// states and actions, while the other's grow with the frames.
	#[test]
	fn a_live_scene_forgetting_behind_a_window_draws_every_frame_as_before() {
		// (cut at the latest frame: every list keeps only what the frame reads, a track back to its emitters' oldest live
		// birth)
		const WINDOW: f32 = 0.0;
		let window_frames = (WINDOW * 60.0) as usize;
		for seed in [5u64, 17] {
			let mut forgetting = Live::new().with_mode(super::Mode::Kept).with_history_fast(true);
			let mut keeping = Live::new().with_mode(super::Mode::Kept).with_history_fast(true);
			let mut session = Session { seed, frame: 0, away: false, smoke_out: false };
			let mut forgot = super::Forgot::default();
			while session.frame < 1200 {
				let frame = session.frame;
				let (roots, refs, mut playback, camera) = session.take();
				let t = at(frame);
				let actions = playback["actions"].as_array_mut().unwrap();
				actions.push(serde_json::json!({"at": t, "set": {"Transparency": (frame % 7) as f64 * 0.1}, "target": "World.Post"}));
				if frame.is_multiple_of(10) {
					actions.push(serde_json::json!({"at": t, "set": {"Color": [(frame % 3) as f64 * 0.3, 0.5, 0.2]}, "target": "World.Ground"}));
				}
				let parents: Vec<String> = roots.iter().map(|(_, parent)| parent.clone()).collect();
				let scene = (!roots.is_empty()).then(|| model(roots.into_iter().map(|(root, _)| root).collect()));
				let playback = serde_json::to_vec(&playback).unwrap();
				let camera = serde_json::to_vec(&camera).unwrap();
				for live in [&mut forgetting, &mut keeping] {
					live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &refs, playback: &playback, camera: &camera }).unwrap();
				}
				let time = forgetting.time();
				let gone = forgetting.forget_before(time - WINDOW);
				forgot = super::Forgot { keys: forgot.keys + gone.keys, track_keys: forgot.track_keys + gone.track_keys, states: forgot.states + gone.states, actions: forgot.actions + gone.actions };
				let drawn = forgetting.frame().unwrap();
				let drawn_kept = keeping.frame().unwrap();
				if history_hash(drawn) != history_hash(drawn_kept) {
					panic!("seed {seed}: frame {frame}: {}", history_difference(drawn, drawn_kept));
				}
				let (a, b) = (without_referents(&super::compared(drawn)), without_referents(&super::compared(drawn_kept)));
				if a != b {
					let at = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
					let near = |text: &str| String::from_utf8_lossy(&text.as_bytes()[at.saturating_sub(200)..(at + 200).min(text.len())]).into_owned();
					panic!("seed {seed}: frame {frame}: the scenes differ at byte {at}: {} / {}", near(&a), near(&b));
				}
			}
			assert!(forgot.keys > 0 && forgot.track_keys > 0 && forgot.states > 0 && forgot.actions > 0, "seed {seed}: {forgot:?}");
			let keys = |live: &Live| live.playback.motion.iter().map(|motion| motion.keys.len()).sum::<usize>();
			let held = |live: &Live| live.kept.as_ref().unwrap().0.held();
			let _ = window_frames;
			// (what the live births read back to, half again: the rig's emitters' particles live up to 2 s, longer while the
			// camera looks away)
			assert!(keys(&forgetting) * 3 <= keys(&keeping), "seed {seed}: {} of {} motion keys held", keys(&forgetting), keys(&keeping));
			assert!(held(&forgetting)[0] * 3 <= held(&keeping)[0], "seed {seed}: {:?} / {:?}", held(&forgetting), held(&keeping));
			assert!(held(&forgetting)[1] * 3 <= held(&keeping)[1], "seed {seed}: {:?} / {:?}", held(&forgetting), held(&keeping));
			// (actions: forgotten once a sweep)
			let actions = forgetting.playback.actions.len();
			assert!(actions * 2 <= keeping.playback.actions.len(), "seed {seed}: {actions} actions held");
			assert!(keys(&keeping) >= 800 && keeping.playback.actions.len() >= 1200, "seed {seed}: the other keeps every key and action");
		}
	}

	/// Where two frames' histories first differ ([`history_hash`]), kept / anew.
	fn history_difference(a: &Scene, b: &Scene) -> String {
		if a.time.to_bits() != b.time.to_bits() {
			return format!("time {} / {}", a.time, b.time);
		}
		for (x, y) in a.particles.iter().zip(&b.particles) {
			let path = &x.path;
			if x.path != y.path || x.cframe != y.cframe || x.transparency != y.transparency {
				return format!("{path}: emitter {:?} / {:?}", (&x.path, x.cframe, &x.transparency), (&y.path, y.cframe, &y.transparency));
			}
			let (p, q) = (x.births.as_deref(), y.births.as_deref());
			if p.map(|births| births.len()) != q.map(|births| births.len()) {
				let streams = |emitter: &crate::scene::particles::ParticleEmitter| emitter.births.as_deref().map(|births| births.iter().map(|birth| (birth.stream, emitter.age(birth))).collect::<Vec<_>>());
				return format!("{path}: births {:?} / {:?}", streams(x), streams(y));
			}
			for (index, (u, v)) in p.into_iter().flatten().zip(q.into_iter().flatten()).enumerate() {
				if format!("{u:?}") != format!("{v:?}") {
					return format!("{path}: birth {index}: {u:?} / {v:?}");
				}
			}
		}
		if a.particles.len() != b.particles.len() {
			return format!("{} / {} emitters", a.particles.len(), b.particles.len());
		}
		for (x, y) in a.trails.iter().zip(&b.trails) {
			if format!("{x:?}") != format!("{y:?}") {
				return format!("trail {}: {:?} / {:?}", x.path, (x.time, x.dropped_length, &x.points), (y.time, y.dropped_length, &y.points));
			}
		}
		for (x, y) in a.beams.iter().zip(&b.beams) {
			if x.texture_offset.to_bits() != y.texture_offset.to_bits() {
				return format!("beam {}: offset {} / {}", x.path, x.texture_offset, y.texture_offset);
			}
		}
		"no difference found".into()
	}

	/// A scene's [`super::compared`] text with each referent put as the order it first comes in: two live scenes load a
	/// recording each, with referents of their own.
	fn without_referents(text: &str) -> String {
		use std::fmt::Write;
		const REF: &str = "Ref(Some(";
		let mut seen: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
		let mut out = String::with_capacity(text.len());
		let mut rest = text;
		while let Some(at) = rest.find(REF) {
			let start = at + REF.len();
			let len = rest[start..].find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len() - start);
			let count = seen.len();
			let index = *seen.entry(&rest[start..start + len]).or_insert(count);
			out.push_str(&rest[..start]);
			let _ = write!(out, "#{index}");
			rest = &rest[start + len..];
		}
		out.push_str(rest);
		out
	}

	/// What a frame's history wrote into a scene, bit for bit: each emitter's frame, opacities and births, each trail's
	/// points, each beam's scroll, the moment.
	fn history_hash(scene: &Scene) -> u64 {
		let mut hash = 0xcbf2_9ce4_8422_2325u64;
		let mut add = |word: u64| hash = (hash.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
		let affine = |add: &mut dyn FnMut(u64), affine: &glam::Affine3A| affine.to_cols_array().iter().for_each(|value| add(u64::from(value.to_bits())));
		add(u64::from(scene.time.to_bits()));
		for emitter in &scene.particles {
			add(emitter.path.len() as u64);
			affine(&mut add, &emitter.cframe);
			for key in &emitter.transparency {
				add((u64::from(key.0.to_bits()) << 32) | u64::from(key.1.to_bits()));
				add(u64::from(key.2.to_bits()));
			}
			match &emitter.births {
				None => add(u64::MAX),
				Some(births) => {
					add(births.len() as u64);
					for birth in births.iter() {
						add((u64::from(emitter.age(birth).to_bits()) << 32) | u64::from(emitter.lived(birth).to_bits()));
						affine(&mut add, &birth.cframe);
						birth.velocity.to_array().iter().chain(birth.size.to_array().iter()).for_each(|value| add(u64::from(value.to_bits())));
						add(birth.stream);
						add(birth.index);
						match &birth.follow {
							Some(follow) => affine(&mut add, follow),
							None => add(u64::MAX - 1),
						}
					}
				}
			}
		}
		for trail in &scene.trails {
			add((u64::from(trail.time.to_bits()) << 32) | u64::from(trail.dropped_length.to_bits()));
			add(trail.points.len() as u64);
			for point in &trail.points {
				add(u64::from(point.time.to_bits()) | (u64::from(point.starts_strip) << 32));
				point.position0.to_array().iter().chain(point.position1.to_array().iter()).for_each(|value| add(u64::from(value.to_bits())));
			}
		}
		for beam in &scene.beams {
			add(u64::from(beam.texture_offset.to_bits()));
		}
		hash
	}

	/// A written recording of play (`r-interface play --session`'s `record`: scene.rbxm, playback.json and camera.json in the folder
	/// `R_OBJECT_LIVE_REPLAY`) handed to a live scene without the screen, as r-interface's play window hands a run over: a frame's
	/// entries a take (the written file's instances all in the first). One line a frame into `R_OBJECT_LIVE_REPLAY_OUT`: the
	/// frame, its moment, the ms of grow, apply, extract and history, the births drawn, [`history_hash`], the emitters kept
	/// and drawn, and the history's ms before the particles, of them and after.
	/// `R_OBJECT_LIVE_REPLAY_FRAMES` stops after that many frames; `R_OBJECT_LIVE_REPLAY_CHECK=1` resolves each frame anew as well and
	/// counts the frames whose scenes differ.
	#[test]
	#[ignore = "needs a recording: R_OBJECT_LIVE_REPLAY=<folder>"]
	fn replay_a_written_recording() {
		use std::io::Write;
		let Some(folder) = std::env::var_os("R_OBJECT_LIVE_REPLAY").map(std::path::PathBuf::from) else {
			return;
		};
		let limit = std::env::var("R_OBJECT_LIVE_REPLAY_FRAMES").ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(usize::MAX);
		let check = std::env::var("R_OBJECT_LIVE_REPLAY_CHECK").is_ok_and(|value| value == "1");
		let scene = std::fs::read(folder.join("scene.rbxm")).unwrap();
		let playback: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("playback.json")).unwrap()).unwrap();
		let camera: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("camera.json")).unwrap()).unwrap();
		let frames: Vec<f64> = playback["frames"].as_array().unwrap().iter().map(|frame| frame.as_f64().unwrap()).collect();
		let frames = &frames[..frames.len().min(limit)];
		// the take each entry comes in: the first frame at or after it
		let take_of = |at: f64| frames.partition_point(|&frame| frame < at - 1e-6);
		let mut actions: Vec<Vec<serde_json::Value>> = vec![Vec::new(); frames.len()];
		for action in playback["actions"].as_array().into_iter().flatten() {
			let take = take_of(action["at"].as_f64().unwrap_or(0.0));
			if take < frames.len() {
				actions[take].push(action.clone());
			}
		}
		let mut motion: Vec<Vec<serde_json::Value>> = vec![Vec::new(); frames.len()];
		for entry in playback["motion"].as_array().into_iter().flatten() {
			let mut by_take: std::collections::BTreeMap<usize, Vec<serde_json::Value>> = std::collections::BTreeMap::new();
			for key in entry["keys"].as_array().into_iter().flatten() {
				by_take.entry(take_of(key["at"].as_f64().unwrap_or(0.0))).or_default().push(key.clone());
			}
			let physics_from = entry.get("physics_from").and_then(serde_json::Value::as_f64);
			let mut template = entry.clone();
			template["keys"] = serde_json::Value::Array(Vec::new());
			for (take, keys) in by_take.into_iter().filter(|(take, _)| *take < frames.len()) {
				let mut part = template.clone();
				part["keys"] = serde_json::Value::Array(keys);
				// (physics takes the part over from its moment on)
				if physics_from.is_some_and(|from| frames[take] < from) {
					part.as_object_mut().unwrap().remove("physics_from");
				}
				motion[take].push(part);
			}
		}
		let mut keys: Vec<Vec<serde_json::Value>> = vec![Vec::new(); frames.len()];
		for key in camera.as_array().into_iter().flatten() {
			let take = take_of(key["at"].as_f64().unwrap_or(0.0));
			if take < frames.len() {
				keys[take].push(key.clone());
			}
		}
		let tops = load::read_bytes(&scene).unwrap().dom.root().children().len();
		let parents = vec![String::new(); tops];
		let mut live = Live::new().without_screen();
		if check {
			live = live.with_mode(super::Mode::Check);
		}
		live.set_aspect(16.0 / 9.0);
		let mut out = std::env::var_os("R_OBJECT_LIVE_REPLAY_OUT").map(|path| std::io::BufWriter::new(std::fs::File::create(path).unwrap()));
		let started = std::time::Instant::now();
		for (index, &frame) in frames.iter().enumerate() {
			let entries = serde_json::json!({"actions": actions[index], "motion": motion[index], "frames": [frame]});
			let entries = serde_json::to_vec(&entries).unwrap();
			let camera = serde_json::to_vec(&keys[index]).unwrap();
			let first = index == 0;
			let (kept_before, drawn_before) = (live.emitters_kept, live.emitters_drawn);
			live.push(LiveFrame { scene: first.then_some(scene.as_slice()), parents: if first { parents.as_slice() } else { &[] }, refs: &[], playback: &entries, camera: &camera }).unwrap();
			let drawn = live.frame().unwrap();
			let births: usize = drawn.particles.iter().map(|emitter| emitter.births.as_ref().map_or(0, |births| births.len())).sum();
			let hash = history_hash(drawn);
			let [grow, apply, extract, history] = live.frame_times();
			// (and of the frame's emitters, how many went on from the frame before)
			let (kept, emitters) = (live.emitters_kept - kept_before, live.emitters_drawn - drawn_before);
			if let Some(out) = out.as_mut() {
				let [before, particles, after] = live.history_parts;
				writeln!(out, "{index}\t{frame:.5}\t{grow:.4}\t{apply:.4}\t{extract:.4}\t{history:.4}\t{births}\t{hash:016x}\t{kept}\t{emitters}\t{before:.4}\t{particles:.4}\t{after:.4}").unwrap();
			}
		}
		eprintln!(
			"replayed {} frames in {:.1} s ({} actions, {} motion tracks); {} differed, {} documents differed, {} remade",
			frames.len(),
			started.elapsed().as_secs_f64(),
			live.playback.actions.len(),
			live.playback.motion.len(),
			live.differed,
			live.documents_differed,
			live.remade
		);
	}

	/// An explicit BodyColors value matching its class default still wins over a conflicting
	/// BrickColor. The binary writer omits the palette property, but a typed take can hold both.
	#[test]
	fn clothing_body_color_precedence_survives_live_default_stripping() {
		use crate::scene::typed_delta::{TypedDeltaFrame, TypedDeltaInstance};
		use rbx_dom_weak::types::{BrickColor, Content, Enum, Variant};
		use rbx_dom_weak::{Ustr, ustr};

		let precise = crate::scene::props::default(ustr("BodyColors"), ustr("TorsoColor3")).unwrap();
		let Variant::Color3(rgb) = precise else { panic!("expected TorsoColor3") };
		let expected = glam::Vec3::new(rgb.r, rgb.g, rgb.b);
		assert_ne!(expected, glam::Vec3::X);

		for (rig, class, torso) in [(0, "Part", "Torso"), (1, "MeshPart", "UpperTorso")] {
			let mut instances = Vec::new();
			let mut root = InstanceBuilder::new("Model").with_name("Rig");
			let mut add = |class: &str, name: &str, properties: Vec<(Ustr, Variant)>| {
				let record_id = instances.len() as u32;
				if record_id != 0 {
					root.add_child(InstanceBuilder::new(class).with_name(name).with_properties(properties.clone()));
				}
				instances.push(TypedDeltaInstance {
					record_id,
					parent_record: (record_id != 0).then_some(0),
					parent_folder: None,
					create_folder: None,
					class_name: class.into(),
					name: name.into(),
					path: if record_id == 0 { name.into() } else { format!("Rig.{name}") },
					properties,
					inline_refs: Vec::new(),
				});
			};
			add("Model", "Rig", vec![]);
			add("Humanoid", "Humanoid", vec![(ustr("RigType"), Enum::from_u32(rig).into())]);
			add(class, torso, vec![(ustr("BrickColor"), BrickColor::ReallyBlue.into())]);
			add("Pants", "Pants", vec![(ustr("PantsTemplateContent"), Content::from_uri("rbxassetid://2").into())]);
			add("BodyColors", "BodyColors", vec![(ustr("TorsoColor3"), precise.clone()), (ustr("TorsoColor"), BrickColor::ReallyRed.into())]);

			let bytes = model(vec![root]);
			let offline = crate::scene::extract::extract(&load::read_bytes(&bytes).unwrap());
			let mut binary = Live::new();
			binary.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback: br#"{"frames":[0]}"#, ..Default::default() }).unwrap();
			let mut typed = Live::new();
			typed.push_typed(TypedDeltaFrame { instances, frames: vec![0.0], ..Default::default() }).unwrap();
			for (source, scene) in [("offline", offline), ("binary", binary.scene().unwrap()), ("typed", typed.scene().unwrap())] {
				let part = scene.parts.iter().find(|part| part.path.ends_with(torso)).expect(torso);
				assert_eq!(part.color, expected, "{source} {torso}");
				let composite = part.composite.as_ref().unwrap();
				assert_eq!(composite.pants.as_ref().unwrap().image, "rbxassetid://2");
				assert_eq!(composite.colors[0], expected.to_array(), "{source} {torso}");
			}
		}
	}

	/// Differential proof: identical multi-frame streams fed through `Live::push` (.rbxm + JSON)
	/// and `Live::push_typed` (`TypedDeltaFrame`) must yield identical scenes, histories, and cameras
	/// on every single frame (including multi-root folders, ContentId folding, inline/cross-take refs,
	/// `Set`/`SetRef`/`Enabled`/`TimeScale`/`Emit`/`Clear`/`Parent`/`Stage`, `Lighting`, `PlayerGui`
	/// filtering, and moving/reparented attachments).
	#[test]
	fn typed_delta_matches_rbxm_live_scene_every_frame() {
		use crate::scene::typed_delta::{
			TypedDeltaAction, TypedDeltaCameraKey, TypedDeltaFolder, TypedDeltaFrame, TypedDeltaInstance, TypedDeltaMotion, TypedDeltaMotionKey, TypedDeltaRef, TypedDeltaTarget, TypedDeltaValue,
		};
		use rbx_dom_weak::types::{ContentId, Variant};
		use rbx_dom_weak::ustr;

		for screen in [false, true] {
			let mut rbxm_live = if screen { Live::new() } else { Live::new().without_screen() };
			let mut typed_live = if screen { Live::new() } else { Live::new().without_screen() };
			rbxm_live.set_aspect(16.0 / 9.0);
			typed_live.set_aspect(16.0 / 9.0);

			for frame in 0u32..16 {
				let t = at(frame);
				let cam_cf = [frame as f64 * 0.25, 6.0, 14.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
				let mut typed = TypedDeltaFrame {
					frame,
					time: t,
					frames: vec![t],
					camera: vec![TypedDeltaCameraKey { at: t, cframe: cam_cf, fov: 70.0 }],
					..Default::default()
				};
				let mut rbxm_roots: Vec<(InstanceBuilder, String)> = Vec::new();
				let mut rbxm_refs: Vec<(String, String, String)> = Vec::new();
				let mut rbxm_actions: Vec<serde_json::Value> = Vec::new();
				let mut rbxm_motion: Vec<serde_json::Value> = Vec::new();

				if frame == 0 {
					let part_cf = CFrame::new(Vector3::new(0.0, 3.0, 0.0), Matrix3::identity());
					let part2_cf = CFrame::new(Vector3::new(5.0, 3.0, 0.0), Matrix3::identity());
					let att_cf = CFrame::new(Vector3::new(0.0, 1.0, 0.0), Matrix3::identity());

					// World (0) -> Body (1) -> Tip (2, Attachment), Sparks (3, ParticleEmitter with legacy ContentId Texture);
					// World (0) -> TargetPart (4); ~Lighting -> SkyA (5) + BloomA (6) (two instances in one new folder);
					// PlayerGui -> Hud (7) (filtered when !screen).
					let leaf_color = rbx_dom_weak::types::Color3::new(0.23333, 0.40555, 0.21444);
					let body = InstanceBuilder::new("Part")
						.with_name("Body")
						.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
						.with_property("Color", leaf_color)
						.with_property("CFrame", part_cf)
						.with_child(InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", att_cf))
						.with_child(
							InstanceBuilder::new("ParticleEmitter")
								.with_name("Sparks")
								.with_property("Enabled", false)
								.with_property("Rate", 20.0f32)
								.with_property("Texture", Variant::ContentId(ContentId::from("rbxasset://textures/particles/sparkles_main.dds"))),
						);
					let target_part = InstanceBuilder::new("Part")
						.with_name("TargetPart")
						.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
						.with_property("CFrame", part2_cf);
					let world = InstanceBuilder::new("Folder").with_name("World").with_child(body).with_child(target_part);
					let lighting_folder = InstanceBuilder::new("Folder")
						.with_name("~Lighting")
						.with_child(InstanceBuilder::new("BloomEffect").with_name("BloomA").with_property("Enabled", true))
						.with_child(InstanceBuilder::new("BlurEffect").with_name("BlurA").with_property("Enabled", false));
					let player_gui = InstanceBuilder::new("PlayerGui").with_name("PlayerGui").with_child(InstanceBuilder::new("ScreenGui").with_name("Hud"));
					let starter_gui = InstanceBuilder::new("StarterGui").with_name("~StarterGui").with_property("TopbarEnabled", true);
					rbxm_roots.push((world, String::new()));
					rbxm_roots.push((lighting_folder, String::new()));
					rbxm_roots.push((player_gui, String::new()));
					rbxm_roots.push((starter_gui, String::new()));

					typed.instances = vec![
						TypedDeltaInstance {
							record_id: 0,
							parent_record: None,
							parent_folder: None,
							create_folder: None,
							class_name: "Folder".into(),
							name: "World".into(),
							path: "World".into(),
							properties: Vec::new(),
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 1,
							parent_record: Some(0),
							parent_folder: None,
							create_folder: None,
							class_name: "Part".into(),
							name: "Body".into(),
							path: "World.Body".into(),
							properties: vec![(ustr("Size"), Vector3::new(2.0, 2.0, 2.0).into()), (ustr("Color"), leaf_color.into()), (ustr("CFrame"), part_cf.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 2,
							parent_record: Some(1),
							parent_folder: None,
							create_folder: None,
							class_name: "Attachment".into(),
							name: "Tip".into(),
							path: "World.Body.Tip".into(),
							properties: vec![(ustr("CFrame"), att_cf.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 3,
							parent_record: Some(1),
							parent_folder: None,
							create_folder: None,
							class_name: "ParticleEmitter".into(),
							name: "Sparks".into(),
							path: "World.Body.Sparks".into(),
							properties: vec![
								(ustr("Enabled"), false.into()),
								(ustr("Rate"), 20.0f32.into()),
								(ustr("Texture"), Variant::ContentId(ContentId::from("rbxasset://textures/particles/sparkles_main.dds"))),
							],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 4,
							parent_record: Some(0),
							parent_folder: None,
							create_folder: None,
							class_name: "Part".into(),
							name: "TargetPart".into(),
							path: "World.TargetPart".into(),
							properties: vec![(ustr("Size"), Vector3::new(2.0, 2.0, 2.0).into()), (ustr("CFrame"), part2_cf.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 5,
							parent_record: None,
							parent_folder: Some("~Lighting"),
							create_folder: Some(TypedDeltaFolder { class_name: "Folder", name: "~Lighting" }),
							class_name: "BloomEffect".into(),
							name: "BloomA".into(),
							path: "~Lighting.BloomA".into(),
							properties: vec![(ustr("Enabled"), true.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 6,
							parent_record: None,
							parent_folder: Some("~Lighting"),
							create_folder: None,
							class_name: "BlurEffect".into(),
							name: "BlurA".into(),
							path: "~Lighting.BlurA".into(),
							properties: vec![(ustr("Enabled"), false.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 7,
							parent_record: None,
							parent_folder: Some("PlayerGui"),
							create_folder: Some(TypedDeltaFolder { class_name: "PlayerGui", name: "PlayerGui" }),
							class_name: "ScreenGui".into(),
							name: "Hud".into(),
							path: "PlayerGui.Hud".into(),
							properties: Vec::new(),
							inline_refs: Vec::new(),
						},
					];
					typed.file_roots = vec![InstanceBuilder::new("StarterGui").with_name("~StarterGui").with_property("TopbarEnabled", true)];
				}

				// Frame 1+: move Body and its Attachment Tip; verify the local pose updates when either Body or Tip moves.
				if (1..=10).contains(&frame) {
					let x = frame as f64 * 0.4;
					let body_cf = [x, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
					let start = typed.motion_keys.len() as u32;
					typed.motion_keys.push(TypedDeltaMotionKey { at: t, cframe: body_cf });
					typed.motion.push(TypedDeltaMotion { record_id: 1, physics_from: None, keys_start: start, keys_len: 1 });
					rbxm_motion.push(serde_json::json!({"keys": [{"at": t, "cframe": body_cf}], "target": "World.Body"}));
				}
				if frame == 1 || frame == 4 || frame == 9 {
					let tip_cf = [frame as f64 * 0.5, 4.5, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
					let start = typed.motion_keys.len() as u32;
					typed.motion_keys.push(TypedDeltaMotionKey { at: t, cframe: tip_cf });
					typed.motion.push(TypedDeltaMotion { record_id: 2, physics_from: None, keys_start: start, keys_len: 1 });
					rbxm_motion.push(serde_json::json!({"keys": [{"at": t, "cframe": tip_cf}], "target": "World.Body.Tip"}));
				}
				// Frame 2: enable emitter, burst, PlayerGui action (filtered when !screen), and Lighting change.
				if frame == 2 {
					typed.actions.push(TypedDeltaAction::Enabled { at: t, record_id: 3, class: ustr("ParticleEmitter"), enabled: true });
					typed.actions.push(TypedDeltaAction::Emit { at: t, record_id: 3, class: ustr("ParticleEmitter"), emit: 3, cframe: None, part_size: None });
					typed.actions.push(TypedDeltaAction::Set { at: t, target: TypedDeltaTarget::Record(7), property: ustr("Enabled"), value: TypedDeltaValue::Bool(false) });
					typed.actions.push(TypedDeltaAction::Set { at: t, target: TypedDeltaTarget::Lighting, property: ustr("Brightness"), value: TypedDeltaValue::Float(2.5) });
					rbxm_actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "enabled": true, "target": "World.Body.Sparks"}));
					rbxm_actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "emit": 3, "target": "World.Body.Sparks"}));
					rbxm_actions.push(serde_json::json!({"at": t, "set": {"Enabled": false}, "target": "PlayerGui.Hud"}));
					rbxm_actions.push(serde_json::json!({"at": t, "set": {"Brightness": 2.5}, "target": "Lighting"}));
				}
				// Frame 5: graft a Beam with a cross-take ref and a SetRef, plus TimeScale.
				if frame == 5 {
					rbxm_roots.push((InstanceBuilder::new("Beam").with_name("Ray").with_property("Width0", 0.5f32).with_property("Width1", 0.5f32), "World.Body".into()));
					rbxm_refs.push(("World.Body.Ray".into(), "Attachment0".into(), "World.Body.Tip".into()));
					rbxm_actions.push(serde_json::json!({"at": t, "set": {"Attachment1": "World.TargetPart"}, "target": "World.Body.Ray"}));
					rbxm_actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "timeScale": 0.5, "target": "World.Body.Sparks"}));

					typed.instances.push(TypedDeltaInstance {
						record_id: 8,
						parent_record: Some(1),
						parent_folder: None,
						create_folder: None,
						class_name: "Beam".into(),
						name: "Ray".into(),
						path: "World.Body.Ray".into(),
						properties: vec![(ustr("Width0"), 0.5f32.into()), (ustr("Width1"), 0.5f32.into())],
						inline_refs: Vec::new(),
					});
					typed.refs.push(TypedDeltaRef { source_record: 8, property: ustr("Attachment0"), target_record: 2 });
					typed.actions.push(TypedDeltaAction::SetRef { at: t, record_id: 8, property: ustr("Attachment1"), target_record: Some(4) });
					typed.actions.push(TypedDeltaAction::TimeScale { at: t, record_id: 3, class: ustr("ParticleEmitter"), time_scale: 0.5 });
				}
				// Frame 7: reparent moving Attachment Tip onto TargetPart, then move TargetPart on frame 8+!
				if frame == 7 {
					typed.actions.push(TypedDeltaAction::Parent { at: t, record_id: 2, parent_record: Some(4), parent_path: "World.TargetPart".into() });
					typed.actions.push(TypedDeltaAction::Clear { at: t, record_id: 3, class: ustr("ParticleEmitter") });
					typed.actions.push(TypedDeltaAction::Set { at: t, target: TypedDeltaTarget::Clouds, property: ustr("Cover"), value: TypedDeltaValue::Float(0.4) });
					rbxm_actions.push(serde_json::json!({"at": t, "parent": "World.TargetPart", "target": "World.Body.Tip"}));
					rbxm_actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "clear": true, "target": "World.Body.Sparks"}));
					rbxm_actions.push(serde_json::json!({"at": t, "set": {"Cover": 0.4}, "target": "Workspace.Terrain.Clouds"}));
				}
				if (8..=12).contains(&frame) {
					let tcf = [5.0, 3.0 + (frame - 7) as f64 * 0.3, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
					let start = typed.motion_keys.len() as u32;
					typed.motion_keys.push(TypedDeltaMotionKey { at: t, cframe: tcf });
					typed.motion.push(TypedDeltaMotion { record_id: 4, physics_from: None, keys_start: start, keys_len: 1 });
					rbxm_motion.push(serde_json::json!({"keys": [{"at": t, "cframe": tcf}], "target": "World.TargetPart"}));
				}

				// After the motion keys stop, a discrete write must leave the preceding burst in place.
				if frame == 13 {
					typed.actions.push(TypedDeltaAction::Emit { at: t, record_id: 3, class: ustr("ParticleEmitter"), emit: 1, cframe: None, part_size: None });
					rbxm_actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "emit": 1, "target": "World.Body.Sparks"}));
				}
				if frame == 14 {
					let value = serde_json::json!([30.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
					rbxm_actions.push(serde_json::json!({"at": t, "set": {"CFrame": value}, "target": "World.Body"}));
					typed.actions.push(TypedDeltaAction::Set { at: t, target: TypedDeltaTarget::Record(1), property: ustr("CFrame"), value: TypedDeltaValue::Json(value) });
				}

				let parents: Vec<String> = rbxm_roots.iter().map(|(_, parent)| parent.clone()).collect();
				let scene_bytes = (!rbxm_roots.is_empty()).then(|| model(rbxm_roots.into_iter().map(|(root, _)| root).collect()));
				let playback_bytes = serde_json::to_vec(&serde_json::json!({"actions": rbxm_actions, "motion": rbxm_motion, "frames": [t]})).unwrap();
				let camera_bytes = serde_json::to_vec(&serde_json::json!([{"at": t, "cframe": cam_cf, "fov": 70.0}])).unwrap();

				rbxm_live
					.push(LiveFrame { scene: scene_bytes.as_deref(), parents: &parents, refs: &rbxm_refs, playback: &playback_bytes, camera: &camera_bytes })
					.unwrap();
				typed_live.push_typed(typed).unwrap();

				let a_cam = rbxm_live.camera();
				let b_cam = typed_live.camera();
				assert_eq!(format!("{a_cam:?}"), format!("{b_cam:?}"), "screen={screen} frame={frame}: camera mismatch");

				let a_scene = rbxm_live.frame().unwrap();
				let b_scene = typed_live.frame().unwrap();
				assert_eq!(history_hash(a_scene), history_hash(b_scene), "screen={screen} frame={frame}: history_hash mismatch: {}", history_difference(a_scene, b_scene));
				if frame == 14 {
					let sparks = &a_scene.particles[0];
					assert_eq!(sparks.cframe.translation.x, 30.0);
					let births = sparks.births.as_ref().unwrap();
					let burst = births.iter().find(|birth| birth.stream >= 1 << 40).unwrap();
					assert_eq!(burst.cframe.translation.x, 4.0);
				}
				let (a_txt, b_txt) = (without_referents(&super::compared(a_scene)), without_referents(&super::compared(b_scene)));
				if a_txt != b_txt {
					let at = a_txt.bytes().zip(b_txt.bytes()).take_while(|(x, y)| x == y).count();
					let near = |s: &str| String::from_utf8_lossy(&s.as_bytes()[at.saturating_sub(200)..(at + 200).min(s.len())]).into_owned();
					panic!("screen={screen} frame={frame}: scene mismatch at byte {at}:\n  rbxm:  {}\n  typed: {}", near(&a_txt), near(&b_txt));
				}
			}
		}
	}

	/// A track whose last key lands on frame `k` leaves `between(..., 1.0)` for its raw last key on frame `k + 1`
	/// even when it receives no new keys: tracked attachments (including those under moving parents) must
	/// settle identically to a fresh `Resolved::apply_state`, and `fast=true` must match `fast=false` bit-for-bit
	/// across both `BasePart` and `Attachment` movers.
	#[test]
	fn live_settles_part_and_attachment_tracks_when_keys_stop() {
		let mut fast = Live::new().with_mode(super::Mode::Kept).with_history_fast(true);
		let mut before = Live::new().with_mode(super::Mode::Kept).with_history_fast(false);
		let mut att_check = Live::new().with_mode(super::Mode::Check).with_history_fast(true);
		// Rounded 5-decimal rotation where `between(..., 1.0)` re-normalizes by ~1e-6 vs the raw key.
		let rot_a = [-0.38766f32, 0.0, 0.9218, 0.0, 1.0, 0.0, -0.9218, 0.0, -0.38766];
		let rot_b = [-0.29059f32, 0.15142, -0.94479, 0.46211, 0.88682, 0.0, 0.83786, -0.4366, -0.32767];
		let cf = |x: f32, y: f32, z: f32, r: [f32; 9]| [x, y, z, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]];
		let id_cf = CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity());

		let cam = serde_json::to_vec(&serde_json::json!([{"at": 0.0, "cframe": [0.0, 5.0, 20.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "fov": 70.0}])).unwrap();
		let scene0 = model(vec![
			InstanceBuilder::new("Folder").with_name("World").with_children([
				InstanceBuilder::new("Part")
					.with_name("Eyes")
					.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
					.with_property("CFrame", id_cf),
				InstanceBuilder::new("Part")
					.with_name("Core")
					.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
					.with_property("CFrame", id_cf)
					.with_children([
						InstanceBuilder::new("Attachment")
							.with_name("Arc")
							.with_property("CFrame", id_cf)
							.with_children([
								InstanceBuilder::new("ParticleEmitter")
									.with_name("Spark")
									.with_property("Rate", 20.0f32)
									.with_property("Enabled", true)
									.with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(0.5, 0.8))
									.with_property("Speed", rbx_dom_weak::types::NumberRange::new(2.0, 4.0)),
							]),
					]),
			]),
		]);
		let pb0 = serde_json::to_vec(&serde_json::json!({
			"frames": [0.0],
			"motion": [
				{"target": "World.Eyes", "keys": [{"at": 0.0, "cframe": cf(1.0, 2.0, 3.0, rot_a)}]},
				{"target": "World.Core", "keys": [{"at": 0.0, "cframe": cf(0.0, 0.0, 0.0, rot_a)}]},
				{"target": "World.Core.Arc", "keys": [{"at": 0.0, "cframe": cf(0.0, 1.0, 0.0, rot_b)}]},
			]
		}))
		.unwrap();
		let att_pb0 = serde_json::to_vec(&serde_json::json!({
			"frames": [0.0],
			"motion": [
				{"target": "World.Core.Arc", "keys": [{"at": 0.0, "cframe": cf(0.0, 1.0, 0.0, rot_b)}]},
			]
		}))
		.unwrap();
		for live in [&mut fast, &mut before] {
			live.push(LiveFrame { scene: Some(&scene0), parents: &[String::new()], refs: &[], playback: &pb0, camera: &cam }).unwrap();
			let _ = live.frame().unwrap();
		}
		att_check.push(LiveFrame { scene: Some(&scene0), parents: &[String::new()], refs: &[], playback: &att_pb0, camera: &cam }).unwrap();
		let _ = att_check.frame().unwrap();

		for frame in 1..=8 {
			let t = frame as f32 * 0.1;
			let mut motion = Vec::new();
			let mut att_motion = Vec::new();
			if frame <= 2 {
				motion.push(serde_json::json!({"target": "World.Eyes", "keys": [{"at": t, "cframe": cf(1.0, 2.0 - frame as f32 * 5.0, 3.0, rot_a)}]}));
			}
			if frame <= 4 {
				motion.push(serde_json::json!({"target": "World.Core", "keys": [{"at": t, "cframe": cf(frame as f32 * 0.5, 0.0, 0.0, rot_a)}]}));
			}
			if frame <= 3 || frame == 6 {
				let entry = serde_json::json!({"target": "World.Core.Arc", "keys": [{"at": t, "cframe": cf(frame as f32 * 0.5, 1.0 + frame as f32 * 0.25, 0.0, rot_b)}]});
				motion.push(entry.clone());
				att_motion.push(entry);
			}
			let pb = serde_json::to_vec(&serde_json::json!({"frames": [t], "motion": motion})).unwrap();
			let att_pb = serde_json::to_vec(&serde_json::json!({"frames": [t], "motion": att_motion})).unwrap();
			let cam_k = serde_json::to_vec(&serde_json::json!([{"at": t, "cframe": [0.0, 5.0, 20.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "fov": 70.0}])).unwrap();
			fast.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb, camera: &cam_k }).unwrap();
			before.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb, camera: &cam_k }).unwrap();
			att_check.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &att_pb, camera: &cam_k }).unwrap();
			let a = fast.frame().unwrap();
			let b = before.frame().unwrap();
			assert_eq!(history_hash(a), history_hash(b), "frame {frame}: {}", history_difference(a, b));
			assert_eq!(without_referents(&super::compared(a)), without_referents(&super::compared(b)), "frame {frame}: scene mismatch");
			let _ = att_check.frame().unwrap();
		}
		assert_eq!(att_check.documents_differed, 0, "attachment document drifted after track stopped receiving keys");
		assert_eq!(att_check.differed, 0, "attachment scene drifted after track stopped receiving keys");
	}

	#[test]
	fn a_live_beam_keeps_its_scroll_when_held_after_forgetting_speed_edits() {
		use glam::Vec3;
		use serde_json::json;

		let panels = |beam: &crate::scene::Beam| {
			let mut vertices = Vec::new();
			crate::render::beams::triangles(beam, Vec3::Z * 10.0, Vec3::Z, &mut vertices);
			assert!(!vertices.is_empty());
			vertices.into_iter().map(|vertex| (vertex.position, vertex.uvq)).collect::<Vec<_>>()
		};
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			let mut live = ray_stream(Live::new().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast));
			let mut whole = ray_stream(Live::new().with_mode(super::Mode::Anew));
			// First draw at 1/8. The next take revises the first step from three cycles/s to two.
			for (t, speed, phase) in [(0.25, 3.0, 0.375), (0.375, -0.5, 0.1875), (0.5, -0.5, 0.125), (0.625, 0.0, 0.125), (0.75, -2.0, 0.875)] {
				let set = if t == 0.625 {
					json!({"TextureSpeed": speed, "Width1": 3, "TextureLength": 2, "TextureMode": 1})
				} else if t == 0.75 {
					json!({"TextureSpeed": speed, "Width0": 2, "TextureLength": 3, "TextureMode": 0})
				} else {
					json!({"TextureSpeed": speed})
				};
				let mut actions = Vec::new();
				if t == 0.375 {
					actions.push(json!({"at": 0.25, "target": "World.Ray", "set": {"TextureSpeed": 2}}));
				}
				actions.push(json!({"at": t, "target": "World.Ray", "set": set}));
				let playback = serde_json::to_vec(&json!({"frames": [t], "actions": actions})).unwrap();
				let frame = LiveFrame { playback: &playback, camera: b"[]", ..Default::default() };
				live.push(frame).unwrap();
				whole.push(frame).unwrap();
				whole.scans = None;
				let fresh = &whole.frame().unwrap().beams[0];
				let beam = &live.frame().unwrap().beams[0];
				assert_eq!(beam.texture_speed, fresh.texture_speed);
				assert_eq!(beam.texture_offset, fresh.texture_offset, "time {t}, single {single}, fast {fast}");
				assert_eq!(beam.texture_offset, phase);
				assert_eq!(panels(beam), panels(fresh));
				if t == 0.5 {
					assert_eq!(live.forget_before_all(0.45).states, 1);
				}
			}
			// A missing endpoint skips a draw. Reattaching and holding still includes the skipped step.
			for stream in [&mut live, &mut whole] {
				let hide = br#"{"frames":[0.875],"actions":[{"at":0.875,"target":"World.Ray","set":{"Attachment1":null}}]}"#;
				stream.push(LiveFrame { playback: hide, ..Default::default() }).unwrap();
				assert!(stream.frame().unwrap().beams.is_empty());
				let show = br#"{"frames":[1],"actions":[{"at":1,"target":"World.Ray","set":{"Attachment1":"World.End","TextureSpeed":0}}]}"#;
				stream.push(LiveFrame { playback: show, ..Default::default() }).unwrap();
				assert_eq!(stream.frame().unwrap().beams[0].texture_offset, 0.625);
			}
			assert_eq!(live.remade(), 0);
		}
	}

	#[test]
	fn a_kept_beam_gains_and_switches_an_endpoint_on_a_reference_only_frame() {
		let end = |name: &str, x: f32| InstanceBuilder::new("Attachment").with_name(name).with_property("CFrame", CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity()));
		let world = InstanceBuilder::new("Folder").with_name("World").with_children([
			end("Start", 0.0),
			end("Left", -5.0),
			end("Right", 8.0),
			InstanceBuilder::new("Beam").with_name("Ray"),
		]);
		let bytes = model(vec![world]);
		for single in [true, false] {
			let mut live = Live::new().with_mode(super::Mode::Check).with_single_doc(single);
			let start = [("World.Ray".to_string(), "Attachment0".to_string(), "World.Start".to_string())];
			live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], refs: &start, playback: br#"{"frames":[0.0]}"#, camera: b"[]" }).unwrap();
			assert!(live.frame().unwrap().beams.is_empty());
			for (frame, (target, x)) in [("Left", -5.0), ("Right", 8.0)].into_iter().enumerate() {
				let refs = [("World.Ray".to_string(), "Attachment1".to_string(), format!("World.{target}"))];
				let playback = serde_json::to_vec(&serde_json::json!({"frames": [at(frame as u32 + 1)]})).unwrap();
				live.push(LiveFrame { refs: &refs, playback: &playback, camera: b"[]", ..Default::default() }).unwrap();
				let scene = live.frame().unwrap();
				assert_eq!(scene.beams.len(), 1);
				assert_eq!(scene.beams[0].attachment1.translation.x, x);
			}
			assert_eq!(live.differed(), 0);
			assert_eq!(live.documents_differed(), 0);
			assert_eq!(live.remade(), 0);
		}
	}

	fn scrolling_ray(fast: bool) -> Live {
		ray_stream(Live::new().with_mode(super::Mode::Kept).with_history_fast(fast))
	}

	/// A beam at 1 texture length a second, drawn first at 1/8 s: the stream begins there, so its texture has not moved yet.
	fn ray_stream(live: Live) -> Live {
		ray_stream_of(live, br#"{"frames":[0.125]}"#, 0.0)
	}

	fn ray_stream_of(mut live: Live, playback: &[u8], offset: f32) -> Live {
		let end = |name: &str, x: f32| InstanceBuilder::new("Attachment").with_name(name).with_property("CFrame", CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity()));
		let bytes = model(vec![InstanceBuilder::new("Folder").with_name("World").with_children([
			end("Start", 0.0),
			end("End", 8.0),
			InstanceBuilder::new("Beam").with_name("Ray").with_property("TextureSpeed", 1.0f32)
				.with_property("Texture", rbx_dom_weak::types::ContentId::from("rbxassetid://1")),
		])]);
		let refs = [("Attachment0", "Start"), ("Attachment1", "End")].map(|(property, name)| ("World.Ray".to_string(), property.to_string(), format!("World.{name}")));
		live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], refs: &refs, playback, camera: b"[]" }).unwrap();
		assert_eq!(live.frame().unwrap().beams[0].texture_offset, offset);
		live
	}

	/// Roblox moves the texture from the moment the beam is made (simulator recordings, Roblox Studio 0.751: a speed set
	/// after k steps finds it moved by k - 1 sixtieths of a second), so a stream's first step counts like any later one.
	#[test]
	fn a_beam_scrolls_from_the_first_frame_of_its_stream() {
		for mode in [super::Mode::Kept, super::Mode::Anew] {
			let mut live = ray_stream_of(Live::new().with_mode(mode), br#"{"frames":[0,0.125]}"#, 0.125);
			assert_eq!(ray_phase(&mut live, br#"{"frames":[0.25]}"#), Some(0.25));
		}
	}

	/// A stream's Lighting as the same playback drawn at once has it, under either name of its time and for what the file
	/// leaves out, with the moves before the window forgotten.
	#[test]
	fn a_live_time_of_day_is_the_one_drawn_at_once() {
		let bytes = model(vec![InstanceBuilder::new("Lighting").with_property("TimeOfDay", "14:00:00")]);
		let parents = [String::new()];
		let actions = [
			serde_json::json!({"at": 0.125, "target": "Lighting", "set": {"TimeOfDay": {"add": 2}, "Ambient": {"add": 0.25}}}),
			serde_json::json!({"at": 0.25, "target": "Lighting", "set": {"TimeOfDay": "18:30:00"}}),
			serde_json::json!({"at": 0.375, "target": "Lighting", "set": {"ClockTime": 7, "GlobalShadows": {"initial": true}}}),
			serde_json::json!({"at": 0.5, "target": "Lighting", "set": {"TimeOfDay": "26:00:00"}}),
			serde_json::json!({"at": 0.625, "target": "Lighting", "set": {"ClockTime": {"add": 1}}}),
			serde_json::json!({"at": 0.75, "target": "Lighting", "set": {"ClockTime": 24}}),
			serde_json::json!({"at": 0.875, "target": "Lighting", "set": {"ClockTime": {"initial": true}, "Ambient": {"initial": true}}}),
		];
		for mode in [super::Mode::Kept, super::Mode::Anew] {
			let mut live = Live::new().without_screen().with_mode(mode);
			for (i, time) in [14.0, 16.0, 18.5, 7.0, 2.0, 3.0, 0.0, 14.0].into_iter().enumerate() {
				let at = i as f32 * 0.125;
				let playback = serde_json::to_vec(&serde_json::json!({"frames": [at], "actions": actions.get(i.wrapping_sub(1)).into_iter().collect::<Vec<_>>()})).unwrap();
				live.push(LiveFrame { scene: (i == 0).then_some(bytes.as_slice()), parents: if i == 0 { &parents } else { &[] }, playback: &playback, ..Default::default() }).unwrap();
				let mut document = crate::scene::load::read_bytes(&bytes).unwrap();
				let whole: crate::scene::Playback = serde_json::from_value(serde_json::json!({"frames": (0..=i).map(|i| i as f32 * 0.125).collect::<Vec<_>>(), "actions": &actions[..i]})).unwrap();
				let undo = whole.resolve_at(&document, at).unwrap().apply_state(&mut document).unwrap();
				let whole = crate::scene::extract::environment(&document).unwrap();
				undo.restore(&mut document);
				assert_eq!(whole.clock_time, time, "at {at}");
				assert_eq!(live.frame().unwrap().environment, whole, "at {at}");
				live.forget_before_all(at);
			}
			for (set, message) in [(r#"{"ClockTime":"noon"}"#, "ClockTime: \"noon\" is not a number"), (r#"{"TimeOfDay":true}"#, "TimeOfDay: true is not text")] {
				let mut live = Live::new().without_screen().with_mode(mode);
				live.push(LiveFrame { scene: Some(&bytes), parents: &parents, playback: br#"{"frames":[0]}"#, ..Default::default() }).unwrap();
				live.frame().unwrap();
				let playback = format!(r#"{{"frames":[0.02],"actions":[{{"at":0.02,"target":"Lighting","set":{set}}}]}}"#);
				let error = live.push(LiveFrame { playback: playback.as_bytes(), ..Default::default() }).and_then(|_| live.frame().map(|_| ())).unwrap_err();
				assert!(format!("{error:#}").ends_with(message), "{error:#}");
			}
		}
	}

	fn ray_phase(live: &mut Live, playback: &[u8]) -> Option<f32> {
		live.push(LiveFrame { playback, ..Default::default() }).unwrap();
		live.frame().unwrap().beams.first().map(|beam| beam.texture_offset)
	}

	fn captioned_arm() -> Vec<u8> {
		let caption = InstanceBuilder::new("TextLabel").with_name("Caption").with_property("Text", "start");
		let board = InstanceBuilder::new("SurfaceGui").with_name("Board").with_child(caption);
		let dust = InstanceBuilder::new("ParticleEmitter").with_name("Dust")
			.with_property("Rate", 0.0f32)
			.with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(2.0, 2.0));
		model(vec![InstanceBuilder::new("Part").with_name("Arm")
			.with_property("Size", Vector3::new(4.0, 4.0, 1.0))
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))
			.with_children([board, dust])])
	}

	fn check_caption(scene: &Scene, text: &str) {
		let gui = scene.guis.iter().find(|gui| gui.path.ends_with("Board")).unwrap();
		let dom = &gui.dom.as_ref().unwrap().dom;
		let label = dom.descendants().find(|instance| instance.name == "Caption").unwrap();
		assert_eq!(label.properties.get(&rbx_dom_weak::ustr("Text")), Some(&rbx_dom_weak::types::Variant::String(text.to_owned())));
	}

	#[test]
	fn an_empty_grid_retimes_the_initial_emit_to_the_first_recorded_pose() {
		let bytes = captioned_arm();
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast);
			let playback = br#"{"frames":[],"actions":[{"at":0,"target":"Arm.Dust","emit":1}]}"#;
			live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback, ..Default::default() }).unwrap();
			let before = live.scene().unwrap();
			live.push(LiveFrame::default()).unwrap();
			assert_eq!(live.forget_before_all(1.0).actions, 0);
			check_caption(live.frame().unwrap(), "start");
			let playback = br#"{"frames":[0.25],"actions":[
				{"at":0.25,"target":"Arm","set":{"CFrame":[4,0,0,1,0,0,0,1,0,0,0,1]}},
				{"at":0.25,"target":"Arm.Board.Caption","set":{"Text":"first"}}
			]}"#;
			live.push(LiveFrame { playback, ..Default::default() }).unwrap();
			assert_eq!(live.forget_before_all(0.25).actions, 0);
			let frame = live.frame().unwrap();
			check_caption(frame, "first");
			let births = frame.particles[0].births.as_ref().unwrap();
			assert_eq!(births.len(), 1);
			assert_eq!((births[0].index, births[0].born, births[0].cframe.translation.x), (0, 0.25, 4.0));
			check_caption(&before, "start");
			assert_eq!(before.particles[0].births.as_ref().unwrap()[0].born, 0.0);
		}
	}

	#[test]
	fn a_drained_queue_keeps_burst_indices_across_a_later_caption_and_beam_revision() {
		let bytes = captioned_arm();
		let first = br#"{"frames":[0.25,0.375,0.5],"actions":[
			{"at":0.25,"target":"Arm.Dust","emit":2},
			{"at":0.25,"target":"World.Ray","textureOffset":0.25},
			{"at":0.375,"target":"Arm.Dust","emit":3},
			{"at":0.375,"target":"Arm.Dust","clear":true},
			{"at":0.375,"target":"Arm.Board.Caption","set":{"Text":"old"}},
			{"at":0.375,"target":"Arm.Board.Caption","set":{"Text":"cleared"}},
			{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":2}},
			{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":0}}
		]}"#;
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			for eager in [true, false] {
				let mut live = ray_stream(Live::new().without_screen().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast));
				live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback: first, ..Default::default() }).unwrap();
				let before = live.scene().unwrap();
				check_caption(&before, "cleared");
				assert_eq!(before.beams[0].texture_offset, 0.75);
				assert!(before.particles[0].births.as_ref().unwrap().is_empty());
				let dropped = if eager {
					live.forget_before_all(0.5).actions
				} else {
					(0..super::FORGET_SWEEP).map(|_| live.forget_before(0.5).actions).sum()
				};
				assert_eq!(dropped, 6);
				let next = br#"{"actions":[
					{"at":0.625,"target":"Arm.Dust","emit":1},
					{"at":0.625,"target":"Arm.Board.Caption","set":{"Text":"queued"}},
					{"at":0.625,"target":"World.Ray","set":{"TextureSpeed":3}}
				]}"#;
				assert_eq!(ray_phase(&mut live, next), Some(0.75));
				check_caption(live.frame().unwrap(), "cleared");
				let due = br#"{"frames":[0.625],"actions":[
					{"at":0.625,"target":"Arm.Board.Caption","set":{"Text":"now"}},
					{"at":0.625,"target":"World.Ray","set":{"TextureSpeed":1}},
					{"at":0.625,"target":"Arm","set":{"CFrame":[5,0,0,1,0,0,0,1,0,0,0,1]}}
				]}"#;
				live.push(LiveFrame { playback: due, ..Default::default() }).unwrap();
				assert_eq!(live.forget_before_all(0.625).actions, 0);
				let scene = live.frame().unwrap();
				check_caption(scene, "now");
				assert_eq!(scene.beams[0].texture_offset, 0.875);
				let births = scene.particles[0].births.as_ref().unwrap();
				assert_eq!(births.len(), 1);
				assert_eq!((births[0].index, births[0].stream, births[0].cframe.translation.x), (2, (1 << 40) + (2 << 20), 5.0));
				check_caption(&before, "cleared");
			}
		}
	}

	#[test]
	fn an_old_burst_does_not_pin_an_unrelated_parts_poses() {
		let bytes = captioned_arm();
		let pad = model(vec![InstanceBuilder::new("Part").with_name("Pad")
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))]);
		let playback = br#"{"frames":[0,0.125,0.25,0.375,0.5],"actions":[
			{"at":0,"target":"Arm.Dust","emit":1},
			{"at":0.125,"target":"Pad","set":{"CFrame":[1,0,0,1,0,0,0,1,0,0,0,1]}},
			{"at":0.25,"target":"Pad","set":{"CFrame":[2,0,0,1,0,0,0,1,0,0,0,1]}},
			{"at":0.375,"target":"Pad","set":{"CFrame":[3,0,0,1,0,0,0,1,0,0,0,1]}}
		]}"#;
		for fast in [true, false] {
			let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_history_fast(fast);
			live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], ..Default::default() }).unwrap();
			live.push(LiveFrame { scene: Some(&pad), parents: &[String::new()], playback, ..Default::default() }).unwrap();
			assert_eq!(live.frame().unwrap().particles[0].births.as_ref().unwrap().len(), 1);
			let swept = live.forget_before_all(0.5);
			assert_eq!((swept.actions, swept.states), (2, 2));
			assert_eq!(live.playback.actions.len(), 2);
			assert_eq!(live.forget_before_all(0.5).actions, 0);
		}
	}

	#[test]
	fn a_sweep_before_a_queued_emit_keeps_the_first_rate_pose() {
		let bytes = model(vec![InstanceBuilder::new("Part").with_name("Arm")
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))
			.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Dust")
				.with_property("Rate", 80.0f32)
				.with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(1.0, 1.0)))]);
		let playback = br#"{"frames":[0,0.015625,0.03125,0.046875],"actions":[
			{"at":0.015625,"target":"Arm","set":{"CFrame":[1,0,0,1,0,0,0,1,0,0,0,1]}},
			{"at":0.03125,"target":"Arm","set":{"CFrame":[2,0,0,1,0,0,0,1,0,0,0,1]}},
			{"at":0.0625,"target":"Arm.Dust","emit":1}
		]}"#;
		let births = |scene: &Scene| scene.particles[0].births.as_ref().unwrap().iter().map(|b| (b.index, b.cframe.translation.x)).collect::<Vec<_>>();
		for fast in [true, false] {
			let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_history_fast(fast);
			live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback, ..Default::default() }).unwrap();
			assert_eq!(births(live.frame().unwrap()), [(0, 1.0), (1, 2.0), (2, 2.0)]);
			let swept = live.forget_before_all(0.046875);
			assert_eq!((swept.states, swept.actions), (0, 0));
			live.push(LiveFrame { playback: br#"{"frames":[0.0625]}"#, ..Default::default() }).unwrap();
			// Rate adds 1.25 per step. At exactly five it has crossed four whole counts.
			assert_eq!(births(live.frame().unwrap()), [(3, 2.0), (0, 1.0), (1, 2.0), (2, 2.0), (4, 2.0)]);
		}
	}

	/// As scene::playback's an_emitter_brought_into_view_emits_with_what_it_has_then, one frame at a time.
	#[test]
	fn a_live_emitter_brought_into_view_emits_with_what_it_has_then() {
		let range = |value: f32| rbx_dom_weak::types::NumberRange::new(value, value);
		let at = |x: f32| CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity());
		let jet = || {
			InstanceBuilder::new("ParticleEmitter")
				.with_name("Jet")
				.with_property("Enabled", false)
				.with_property("Rate", 20.0f32)
				.with_property("Lifetime", range(4.0))
				.with_property("Speed", range(5.0))
				.with_property("Rotation", range(10.0))
				.with_property("RotSpeed", range(5.0))
		};
		let part = |name: &str, x: f32| InstanceBuilder::new("Part").with_name(name).with_property("CFrame", at(x));
		let names = ["Still", "Moved", "Board", "Stream"];
		let bytes = model(vec![
			part("Still", 0.0).with_child(jet()),
			part("Moved", 10_000.0).with_child(jet()),
			part("Board", 0.0).with_child(InstanceBuilder::new("Attachment").with_name("At").with_property("CFrame", at(10_000.0)).with_child(jet())),
			part("Stream", 10_000.0).with_child(jet()),
		]);
		let mut actions = Vec::new();
		for (mover, target, starts) in [("", "Still.Jet", r#""emit":1"#), ("Moved", "Moved.Jet", r#""emit":1"#), ("Board.At", "Board.At.Jet", r#""emit":1"#), ("Stream", "Stream.Jet", r#""enabled":true"#)] {
			if !mover.is_empty() {
				actions.push(format!(r#"{{"at":0.5,"target":"{mover}","set":{{"CFrame":[0,0,0,1,0,0,0,1,0,0,0,1]}}}}"#));
			}
			actions.push(format!(r#"{{"at":0.5,"target":"{target}","set":{{"Lifetime":[2,2],"Speed":[1,1],"Rotation":[70,70],"RotSpeed":[50,50]}}}}"#));
			actions.push(format!(r#"{{"at":0.5,"target":"{target}",{starts}}}"#));
		}
		let actions = actions.join(",");
		let roots = names.map(|_| String::new());
		let mut wrong = Vec::new();
		for fast in [true, false] {
			let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_history_fast(fast);
			for step in 0..=20 {
				let playback = format!(r#"{{"frames":[{}],"actions":[{}]}}"#, step as f32 * 0.0625, if step == 8 { actions.as_str() } else { "" });
				let first = step == 0;
				live.push(LiveFrame {
					scene: first.then_some(&bytes[..]),
					parents: if first { &roots } else { &[] },
					playback: playback.as_bytes(),
					camera: if first { br#"[{"at":0,"cframe":[0,0,30,1,0,0,0,1,0,0,0,1],"fov":70}]"# } else { b"" },
					..Default::default()
				})
				.unwrap();
				let scene = live.frame().unwrap();
				for name in names {
					let emitter = scene.particles.iter().find(|emitter| emitter.path.starts_with(name)).unwrap();
					let particles = crate::render::particles::simulate(emitter);
					assert!(step < 10 || !particles.is_empty(), "{name}, fast={fast}, step {step}: no particles");
					for particle in particles {
						let turned = 70.0 + 50.0 * (2.0 - particle.age);
						if (particle.velocity.length() - 1.0).abs() > 1e-3 || (particle.rotation - turned).abs() > 0.1 {
							wrong.push(format!("{name}, fast={fast}, step {step}: moves at {}, not 1; turned {}, not {turned}", particle.velocity.length(), particle.rotation));
						}
					}
				}
			}
		}
		assert!(wrong.is_empty(), "{wrong:#?}");
	}

	#[test]
	fn an_unapplied_correction_excludes_its_whole_frame_from_the_beam_checkpoint() {
		let bytes = captioned_arm();
		let first = br#"{"frames":[0.25,0.375,0.5],"actions":[
			{"at":0.25,"target":"World.Ray","textureOffset":0.125},
			{"at":0.25,"target":"World.Ray","textureOffset":0.875},
			{"at":0.25,"target":"World.Ray","textureOffset":0.5},
			{"at":0.25,"target":"World.Ray","textureOffset":0.25},
			{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":2}},
			{"at":0.375,"target":"Arm.Board.Caption","set":{"Text":"old"}},
			{"at":0.375,"target":"Arm.Dust","emit":3},
			{"at":0.5,"target":"World.Ray","set":{"TextureSpeed":0}}
		]}"#;
		let revision = br#"{"frames":[0.625],"actions":[
			{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":1}},
			{"at":0.375,"target":"Arm.Board.Caption","set":{"Text":"revised"}},
			{"at":0.375,"target":"Arm.Dust","clear":true},
			{"at":0.375,"target":"Arm.Dust","emit":1}
		]}"#;
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			for eager in [true, false] {
				let mut live = ray_stream(Live::new().without_screen().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast));
				live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback: first, ..Default::default() }).unwrap();
				let earlier = live.scene().unwrap();
				assert_eq!(earlier.beams[0].texture_offset, 0.0);
				live.push(LiveFrame { playback: revision, ..Default::default() }).unwrap();
				// Four disposable offsets also meet the sliced sweep's admission threshold.
				let dropped = if eager {
					live.forget_before_all(0.5).actions
				} else {
					(0..super::FORGET_SWEEP).map(|_| live.forget_before(0.5).actions).sum()
				};
				assert_eq!(dropped, 4);
				let scene = live.frame().unwrap();
				assert_eq!(scene.beams[0].texture_offset, 0.875);
				check_caption(scene, "revised");
				let births = scene.particles[0].births.as_ref().unwrap();
				assert_eq!(births.len(), 1);
				assert_eq!((births[0].index, births[0].stream), (0, (1 << 40) + (1 << 20)));
				check_caption(&earlier, "old");
				assert_eq!(earlier.particles[0].births.as_ref().unwrap().len(), 3);
			}
		}
	}

	#[test]
	fn queued_beam_steps_cross_a_rolling_sweep_then_resume_from_the_checkpoint() {
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			let mut live = ray_stream(Live::new().without_screen().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast));
			let first = br#"{"frames":[0.25,0.375,0.5],"actions":[
				{"at":0.875,"target":"World.Ray","set":{"TextureSpeed":0}},
				{"at":0.25,"target":"World.Ray","set":{"TextureSpeed":2}},
				{"at":0.25,"target":"World.Ray","textureOffset":0.25},
				{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":3}},
				{"at":0.375,"target":"World.Ray","textureOffset":0.5},
				{"at":0.5,"target":"World.Ray","set":{"TextureSpeed":1}},
				{"at":0.5,"target":"World.Ray","textureOffset":0.125},
				{"at":0.75,"target":"World.Ray","set":{"TextureSpeed":2}},
				{"at":0.79,"target":"World.Ray","set":{"TextureSpeed":3}},
				{"at":0.9,"target":"World.Ray","textureOffset":0.25}
			]}"#;
			assert_eq!(ray_phase(&mut live, first), Some(0.875));
			let mut dropped = 0;
			for i in 1..=super::FORGET_SWEEP {
				let t = 0.5 + i as f32 / 1024.0;
				let playback = serde_json::to_vec(&serde_json::json!({"frames":[t]})).unwrap();
				live.push(LiveFrame { playback: &playback, ..Default::default() }).unwrap();
				dropped += live.forget_before(t - 0.03125).actions;
				assert!(!live.is_still_since_draw());
				assert_eq!(live.frame().unwrap().beams[0].texture_offset, (0.875 + (t - 0.5)) % 1.0);
			}
			assert_eq!(dropped, 5);
			assert_eq!(live.kept.as_ref().unwrap().0.beam_prefix_count(), 1);
			assert_eq!(ray_phase(&mut live, br#"{"frames":[0.75]}"#), Some(0.140625));
			assert_eq!(live.remade(), 1);
			live.shed_walk();
			live.push(LiveFrame { playback: br#"{"frames":[0.8125,0.875]}"#, ..Default::default() }).unwrap();
			live.forget_before_all(0.875);
			// Rebuild on the off-grid speed. The checkpoint must still include the old offset.
			assert_eq!(live.frame().unwrap().beams[0].texture_offset, 0.328125);
			assert_eq!(live.remade(), 2);
			assert_eq!(ray_phase(&mut live, br#"{"frames":[1]}"#), Some(0.75));
			assert_eq!(live.remade(), 3);
		}
	}

	#[test]
	fn delayed_bursts_and_clear_keep_recording_order_after_a_beam_cut() {
		let arm = InstanceBuilder::new("Part").with_name("Arm")
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))
			.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Dust")
				.with_property("Rate", 0.0f32)
				.with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(2.0, 2.0)));
		let bytes = model(vec![arm]);
		let first = br#"{"frames":[0.25,0.375,0.5],"actions":[
			{"at":0.25,"target":"Arm","set":{"CFrame":[1,0,0,1,0,0,0,1,0,0,0,1]}},
			{"at":0.25,"target":"Arm.Dust","emit":1},
			{"at":0.25,"target":"World.Ray","set":{"TextureSpeed":2}},
			{"at":0.25,"target":"World.Ray","textureOffset":0.5},
			{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":1}},
			{"at":0.375,"target":"Arm","set":{"CFrame":[2,0,0,1,0,0,0,1,0,0,0,1]}}
		]}"#;
		let later = br#"{"actions":[
			{"at":0.6,"target":"Arm.Dust","emit":1},
			{"at":0.72,"target":"Arm.Dust","emit":3},
			{"at":0.7,"target":"Arm.Dust","clear":true},
			{"at":0.68,"target":"Arm.Dust","emit":1},
			{"at":0.925,"target":"Arm.Dust","emit":1},
			{"at":0.7,"target":"Arm","set":{"CFrame":[4,0,0,1,0,0,0,1,0,0,0,1]}}
		]}"#;
		let births = |scene: &Scene| scene.particles[0].births.as_ref().unwrap().iter().map(|b| (b.index, b.cframe.translation.x)).collect::<Vec<_>>();
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			for cut_first in [true, false] {
				let mut live = ray_stream(Live::new().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast));
				live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback: first, ..Default::default() }).unwrap();
				let before = live.scene().unwrap();
				assert_eq!(births(&before), [(0, 1.0)]);
				if !cut_first {
					live.push(LiveFrame { playback: later, ..Default::default() }).unwrap();
				}
				let swept = live.forget_before_all(0.5);
				assert_eq!((swept.states, swept.actions), (1, 2));
				assert_eq!(live.kept.as_ref().unwrap().0.beam_prefix_count(), 1);
				if cut_first {
					live.push(LiveFrame { playback: later, ..Default::default() }).unwrap();
				}
				assert_eq!(births(live.frame().unwrap()), [(0, 1.0)]);
				assert_eq!(ray_phase(&mut live, br#"{"frames":[0.625]}"#), Some(0.875));
				assert_eq!(births(live.frame().unwrap()), [(0, 1.0), (1, 2.0)]);
				live.push(LiveFrame { playback: br#"{"frames":[0.75]}"#, ..Default::default() }).unwrap();
				live.forget_before_all(0.75);
				// The three calls share a frame. Clear cancels the first, despite its later raw time.
				assert_eq!(births(live.frame().unwrap()), [(2, 4.0)]);
				assert_eq!(live.frame().unwrap().beams[0].texture_offset, 0.0);
				assert_eq!(ray_phase(&mut live, br#"{"frames":[0.875]}"#), Some(0.125));
				// The old poses can now go. The cleared bursts still number the next one.
				assert_eq!(live.forget_before_all(0.875).actions, 1);
				assert_eq!(ray_phase(&mut live, br#"{"frames":[1]}"#), Some(0.25));
				assert_eq!(births(live.frame().unwrap()), [(2, 4.0), (3, 4.0)]);
				assert_eq!(births(&before), [(0, 1.0)]);
			}
		}
	}

	#[test]
	fn a_swept_exit_still_clears_the_raw_calls_when_the_emitter_returns() {
		let bytes = captioned_arm();
		let first = br#"{"frames":[0,0.015625,0.03125,0.046875],"actions":[
			{"at":0,"target":"Arm.Dust","emit":2},
			{"at":0.015625,"target":"Arm.Dust","parent":""},
			{"at":0.03125,"target":"Arm.Dust","parent":"Arm"}
		]}"#;
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast);
			live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback: first, ..Default::default() }).unwrap();
			let before = live.scene().unwrap();
			assert!(before.particles[0].births.as_ref().unwrap().is_empty());
			assert!(live.forget_before_all(0.046875).actions > 0);
			let queued = br#"{"actions":[{"at":0.0625,"target":"Arm.Dust","emit":1}]}"#;
			live.push(LiveFrame { playback: queued, ..Default::default() }).unwrap();
			assert!(live.frame().unwrap().particles[0].births.as_ref().unwrap().is_empty());
			live.push(LiveFrame { playback: br#"{"frames":[0.0625]}"#, ..Default::default() }).unwrap();
			let frame = live.frame().unwrap();
			assert_eq!(frame.particles[0].seed, before.particles[0].seed);
			let births = frame.particles[0].births.as_ref().unwrap();
			assert_eq!(births.len(), 1);
			assert_eq!((births[0].index, births[0].stream), (2, (1 << 40) + (1 << 20)));
			assert!(before.particles[0].births.as_ref().unwrap().is_empty());
		}
	}

	#[test]
	fn a_new_path_after_a_sweep_counts_the_switches_before_the_last_clear() {
		let part = |name: &str, x| InstanceBuilder::new("Part").with_name(name)
			.with_property("CFrame", CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity()));
		let jet = InstanceBuilder::new("ParticleEmitter").with_name("Jet").with_property("Rate", 128.0f32)
			.with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(1.0, 1.0));
		let dust = InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 0.0f32);
		let bytes = model(vec![part("Arm", 1.0).with_child(jet), part("Pad", 9.0).with_child(dust)]);
		let first = br#"{"frames":[0,0.015625,0.03125,0.046875,0.0625],"actions":[
			{"at":0,"target":"Pad.Dust","emit":1},
			{"at":0,"target":"Arm.Jet","enabled":false},
			{"at":0.015625,"target":"Arm.Jet","enabled":true},
			{"at":0.03125,"target":"Arm.Jet","emit":2},
			{"at":0.046875,"target":"Arm.Jet","clear":true}
		]}"#;
		let queued = br#"{"actions":[
			{"at":0.078125,"target":"Arm.Jet","parent":"Pad"},
			{"at":0.078125,"target":"Arm.Jet","emit":1}
		]}"#;
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast);
			live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new(), String::new()], playback: first, ..Default::default() }).unwrap();
			let before = live.scene().unwrap();
			let original = before.particles.iter().find(|e| e.path == "Arm.Jet").unwrap();
			assert_eq!(original.births.as_ref().unwrap().front().unwrap().stream, 2);
			assert!(live.forget_before_all(0.0625).actions > 0);
			live.push(LiveFrame { playback: queued, ..Default::default() }).unwrap();
			live.frame().unwrap();
			live.push(LiveFrame { playback: br#"{"frames":[0.078125]}"#, ..Default::default() }).unwrap();
			let frame = live.frame().unwrap();
			let jet = frame.particles.iter().find(|e| e.path == "Pad.Jet").unwrap();
			assert_eq!(jet.seed, original.seed);
			let births = jet.births.as_ref().unwrap();
			// Five Rate spawns and the cleared pair precede this frame's burst.
			assert_eq!(births.iter().map(|b| (b.index, b.stream, b.cframe.translation.x)).collect::<Vec<_>>(), [
				(7, (1 << 40) + (1 << 20), 9.0),
				(3, 2, 1.0), (4, 3, 1.0), (5, 4, 1.0), (6, 5, 1.0),
				(8, 6, 9.0), (9, 7, 9.0),
			]);
		}
	}

	/// A Fire's two systems go on from their own Rate counts where its new parent changes both their paths, as in a scene
	/// that kept every action.
	#[test]
	fn a_fire_moved_after_a_sweep_goes_on_as_if_nothing_was_swept() {
		let part = |name: &str, x| InstanceBuilder::new("Part").with_name(name)
			.with_property("CFrame", CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity()));
		let bytes = model(vec![part("Arm", 1.0).with_child(InstanceBuilder::new("Fire").with_name("Flame")), part("Pad", 9.0)]);
		let first = br#"{"frames":[0,0.25,0.5,0.75,1],"actions":[
			{"at":0,"target":"Arm.Flame","enabled":false},
			{"at":0.5,"target":"Arm.Flame","enabled":true}
		]}"#;
		let moved = br#"{"actions":[{"at":1.25,"target":"Arm.Flame","parent":"Pad"}]}"#;
		for (single, fast) in [(true, true), (true, false), (false, true), (false, false)] {
			let run = |sweep: bool| {
				let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast);
				live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new(), String::new()], playback: first, ..Default::default() }).unwrap();
				live.scene().unwrap();
				if sweep {
					assert!(live.forget_before_all(1.0).actions > 0);
				}
				live.push(LiveFrame { playback: moved, ..Default::default() }).unwrap();
				live.frame().unwrap();
				live.push(LiveFrame { playback: br#"{"frames":[1.25,1.5]}"#, ..Default::default() }).unwrap();
				let systems = &live.frame().unwrap().particles;
				systems.iter().map(|e| (e.path.clone(), e.births.as_ref().unwrap().iter().map(|b| (b.index, b.stream, b.born, b.cframe.translation.x)).collect::<Vec<_>>())).collect::<Vec<_>>()
			};
			let whole = run(false);
			assert_eq!(whole.len(), 2);
			assert!(whole.iter().all(|(path, births)| path.starts_with("Pad.Flame#") && !births.is_empty()), "{whole:?}");
			assert_eq!(run(true), whole, "single={single}, fast={fast}");
		}
	}

	#[test]
	fn an_emitter_grafted_after_a_move_keeps_its_file_seed_through_a_sweep_and_rebuild() {
		let root = model(vec![InstanceBuilder::new("Model").with_name("Fx")
			.with_child(mover()).with_child(InstanceBuilder::new("Folder").with_name("Rack"))]);
		let dust = |rate: f32| model(vec![InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", rate)]);
		let seeds = |scene: &Scene| {
			let mut rows: Vec<_> = scene.particles.iter().map(|e| (e.rate as u32, e.seed)).collect();
			rows.sort_unstable();
			rows
		};
		let parents = ["Fx.Mover".to_string()];
		let first = br#"{"frames":[0,0.01,0.02],"actions":[
			{"at":0,"target":"Fx.Mover.Sparks","set":{"Name":"Old"}},
			{"at":0.01,"target":"Fx.Mover.Sparks","set":{"Name":"Dust"}}
		]}"#;
		for single in [true, false] {
			for fast in [true, false] {
				let mut file = load::read_bytes(&root).unwrap();
				let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_single_doc(single).with_history_fast(fast);
				live.push(LiveFrame { scene: Some(&root), parents: &[String::new()], playback: first, ..Default::default() }).unwrap();
				let original = seeds(&crate::scene::extract::extract(&file));
				assert_eq!(seeds(live.frame().unwrap()), original);
				let moved = br#"{"frames":[0.03],"actions":[{"at":0.03,"target":"Fx.Mover","parent":"Fx.Rack"}]}"#;
				live.push(LiveFrame { playback: moved, ..Default::default() }).unwrap();
				assert_eq!(seeds(live.frame().unwrap()), original);
				assert_eq!(live.forget_before_all(0.03).actions, 1);
				// The first graft extends the resolution. A same-named sibling forces a rebuild.
				for (rate, at, remade) in [(20.0, 0.04, 0), (40.0, 0.05, 1)] {
					let bytes = dust(rate);
					file.graft(load::read_bytes(&bytes).unwrap(), &parents).unwrap();
					let expected = seeds(&crate::scene::extract::extract(&file));
					let playback = serde_json::to_vec(&serde_json::json!({"frames":[at]})).unwrap();
					live.push(LiveFrame { scene: Some(&bytes), parents: &parents, playback: &playback, ..Default::default() }).unwrap();
					let frame = live.frame().unwrap();
					assert!(frame.particles.iter().any(|e| e.path == "Fx.Rack.Mover.Dust"));
					assert_eq!(seeds(frame), expected);
					assert_eq!(live.remade(), remade);
					live.shed_walk();
					assert_eq!(seeds(live.frame().unwrap()), expected);
				}
			}
		}
	}

	#[test]
	fn queued_class_sets_on_a_graft_share_the_next_frame_in_recording_order() {
		let root = model(vec![InstanceBuilder::new("Folder").with_name("Rack")]);
		let pad = model(vec![InstanceBuilder::new("Part").with_name("Pad")
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))]);
		let first = br#"{"frames":[0],"actions":[
			{"at":0.055,"target":"Rack","class":"Part","set":{"Transparency":0.75}},
			{"at":0.035,"target":"Rack","class":"Part","set":{"Transparency":0.25}},
			{"at":0.08,"target":"Rack","class":"Part","set":{"Transparency":0.5}}
		]}"#;
		for single in [true, false] {
			let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_single_doc(single);
			live.push(LiveFrame { scene: Some(&root), parents: &[String::new()], playback: first, ..Default::default() }).unwrap();
			assert!(live.frame().unwrap().parts.is_empty());
			live.push(LiveFrame { scene: Some(&pad), parents: &["Rack".to_string()], playback: br#"{"frames":[0.02]}"#, ..Default::default() }).unwrap();
			assert_eq!(live.frame().unwrap().parts[0].transparency, 0.0);
			live.push(LiveFrame { playback: br#"{"frames":[0.06]}"#, ..Default::default() }).unwrap();
			// The take has arrived but the grid used by the sweep still ends at 0.02.
			assert_eq!(live.forget_before_all(0.06).actions, 0);
			assert_eq!(live.frame().unwrap().parts[0].transparency, 0.25);
			live.push(LiveFrame { playback: br#"{"frames":[0.08]}"#, ..Default::default() }).unwrap();
			assert!(!live.is_still_since_draw());
			assert_eq!(live.frame().unwrap().parts[0].transparency, 0.5);
			assert_eq!(live.forget_before_all(0.08).actions, 1);
		}
	}

	#[test]
	fn a_typed_beam_keeps_the_latest_hold_after_a_late_correction_and_rebuild() {
		use crate::scene::typed_delta::{TypedDeltaAction, TypedDeltaFrame, TypedDeltaInstance, TypedDeltaTarget, TypedDeltaValue};
		use rbx_dom_weak::{types::Variant, ustr};

		let set = |at, property: &str, value| TypedDeltaAction::Set {
			at, target: TypedDeltaTarget::Record(3), property: ustr(property), value: TypedDeltaValue::Float(value),
		};
		let instance = |record_id, class: &str, name: &str| TypedDeltaInstance {
			record_id, parent_record: (record_id != 0).then_some(0), parent_folder: None, create_folder: None,
			class_name: class.into(), name: name.into(), path: if record_id == 0 { name.into() } else { format!("World.{name}") },
			properties: Vec::new(), inline_refs: Vec::new(),
		};
		for fast in [true, false] {
			let mut live = Live::new().without_screen().with_mode(super::Mode::Kept).with_history_fast(fast);
			let mut end = instance(2, "Attachment", "End");
			end.properties.push((ustr("CFrame"), Variant::CFrame(CFrame::new(Vector3::new(8.0, 0.0, 0.0), Matrix3::identity()))));
			let mut ray = instance(3, "Beam", "Ray");
			ray.properties.push((ustr("TextureSpeed"), Variant::Float32(1.0)));
			ray.properties.push((ustr("Texture"), Variant::ContentId(rbx_dom_weak::types::ContentId::from("rbxassetid://1"))));
			ray.inline_refs = vec![(ustr("Attachment0"), 1), (ustr("Attachment1"), 2)];
			let mut frame = TypedDeltaFrame {
				instances: vec![instance(0, "Folder", "World"), instance(1, "Attachment", "Start"), end, ray],
				frames: vec![0.125], time: 0.125, ..Default::default()
			};
			live.push_typed_reuse(&mut frame).unwrap();
			assert_eq!(live.frame().unwrap().beams[0].texture_offset, 0.0);
			for (i, (time, actions, expected)) in [
				(0.25, vec![set(0.25, "TextureSpeed", 3.0)], 0.375),
				(0.25, vec![set(0.25, "TextureSpeed", 2.0)], 0.25),
				(0.375, vec![], 0.5),
				(0.5, vec![set(0.5, "TextureSpeed", 0.0)], 0.5),
				(0.625, vec![set(0.375, "TextureSpeed", 1.0), set(0.625, "Width1", 2.0)], 0.375),
				(0.75, vec![set(0.5, "Width0", 3.0)], 0.375),
				(0.875, vec![], 0.375),
			].into_iter().enumerate() {
				let mut frame = TypedDeltaFrame { frame: i as u32 + 1, time, frames: vec![time], actions, ..Default::default() };
				live.push_typed_reuse(&mut frame).unwrap();
				let beam = &live.frame().unwrap().beams[0];
				assert_eq!(beam.texture_offset, expected, "frame {i}, fast {fast}");
				if time >= 0.5 {
					assert_eq!(beam.texture_speed, 0.0);
				}
				if time == 0.625 {
					assert_eq!(live.forget_before_all(0.55).actions, 3);
				}
				assert_eq!(live.remade(), u64::from(i >= 4) + u64::from(i >= 5));
			}
		}
	}

	#[test]
	fn a_beam_checkpoint_follows_the_removed_actions_file_targets() {
		let end = |name: &str, x: f32| InstanceBuilder::new("Attachment").with_name(name).with_property("CFrame", CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity()));
		let bytes = model(vec![InstanceBuilder::new("Folder").with_name("World").with_children([
			end("Start", 0.0), end("End", 8.0),
			InstanceBuilder::new("Folder").with_name("Holder").with_child(InstanceBuilder::new("Beam").with_name("Ray")
				.with_property("TextureSpeed", 1.0f32).with_property("Texture", rbx_dom_weak::types::ContentId::from("rbxassetid://1"))),
			InstanceBuilder::new("Beam").with_name("Idle"),
			InstanceBuilder::new("PointLight").with_name("Lamp"),
		])]);
		for single in [true, false] {
			let mut live = Live::new().with_mode(super::Mode::Kept).with_single_doc(single);
			let playback = br#"{"frames":[0,0.125,0.25,0.375],"actions":[
				{"at":0.125,"target":"World.Lamp","enabled":false},
				{"at":0.25,"target":"World.Lamp","enabled":true}
			]}"#;
			live.push(LiveFrame { scene: Some(&bytes), parents: &[String::new()], playback, ..Default::default() }).unwrap();
			assert!(live.frame().unwrap().beams.is_empty());
			assert_eq!(live.forget_before_all(0.3).actions, 1);
			assert_eq!(live.kept.as_ref().unwrap().0.beam_prefix_count(), 0);
			let park = br#"{"frames":[0.5,0.5625,0.625],"actions":[
				{"at":0.5,"target":"World.Holder","class":"Beam","textureOffset":0.25},
				{"at":0.625,"target":"World.Holder.Ray","parent":"World"}
			]}"#;
			assert_eq!(ray_phase(&mut live, park), None);
			assert_eq!(live.forget_before_all(0.55).actions, 1);
			assert_eq!(live.kept.as_ref().unwrap().0.beam_prefix_count(), 1);
			let show = br#"{"frames":[0.75],"actions":[
				{"at":0.5625,"target":"World.Holder.Ray","set":{"Width0":2}},
				{"at":0.75,"target":"World.Holder.Ray","set":{"Attachment0":"World.Start","Attachment1":"World.End"}}
			]}"#;
			assert_eq!(ray_phase(&mut live, show), Some(0.0));
			assert_eq!(live.remade(), 1);
		}
	}

	#[test]
	fn a_beam_skipped_by_a_sliced_cut_needs_no_checkpoint() {
		let mut live = scrolling_ray(true);
		let steps = br#"{"frames":[0.25,0.375,0.5,0.625],"actions":[
			{"at":0.25,"target":"World.Ray","set":{"TextureSpeed":2}},
			{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":1}},
			{"at":0.5,"target":"World.Ray","set":{"TextureSpeed":2}},
			{"at":0.625,"target":"World.Ray","set":{"TextureSpeed":0}}
		]}"#;
		assert_eq!(ray_phase(&mut live, steps), Some(0.625));
		assert_eq!(live.forget_before(0.45).states, 0);
		assert_eq!(live.kept.as_ref().unwrap().0.beam_prefix_count(), 0);
		assert_eq!(live.forget_before(0.55).states, 2);
		assert_eq!(live.kept.as_ref().unwrap().0.beam_prefix_count(), 1);
	}

	#[test]
	fn a_beam_replays_the_waiting_step_after_a_take_ends_on_an_earlier_frame() {
		for fast in [true, false] {
			let mut live = scrolling_ray(fast);
			let rewind = br#"{"frames":[0.375,0.25],"actions":[{"at":0.25,"target":"World.Ray","set":{"TextureSpeed":2}}]}"#;
			assert_eq!(ray_phase(&mut live, rewind), Some(0.25));
			let hold = br#"{"frames":[0.5],"actions":[{"at":0.5,"target":"World.Ray","set":{"TextureSpeed":0}}]}"#;
			assert_eq!(ray_phase(&mut live, hold), Some(0.5));
			assert_eq!(ray_phase(&mut live, br#"{"frames":[0.625]}"#), Some(0.5));
			assert_eq!(live.remade(), 2);
		}
	}

	#[test]
	fn a_beam_revision_can_end_at_the_same_speed() {
		// Anew takes scans from the preceding resolution even when frame times have not changed.
		for mut live in [scrolling_ray(true), scrolling_ray(false), ray_stream(Live::new().with_mode(super::Mode::Anew))] {
			assert_eq!(ray_phase(&mut live, br#"{"frames":[0.25],"actions":[{"at":0.25,"target":"World.Ray","set":{"TextureSpeed":3}}]}"#), Some(0.375));
			let revised = ray_phase(&mut live, br#"{"frames":[0.375],"actions":[
				{"at":0.25,"target":"World.Ray","set":{"TextureSpeed":2}},
				{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":3}}
			]}"#);
			let held = ray_phase(&mut live, br#"{"frames":[0.5],"actions":[{"at":0.5,"target":"World.Ray","set":{"TextureSpeed":0}}]}"#);
			// Two eighth-second steps at 2 and 3 cycles/s. The hold contributes zero.
			assert_eq!((revised, held), (Some(0.625), Some(0.625)));
		}
	}

	#[test]
	fn a_beam_width_edit_cannot_erase_trimmed_scroll() {
		for fast in [true, false] {
			let mut live = scrolling_ray(fast);
			let steps = br#"{"frames":[0.25,0.375,0.5],"actions":[
				{"at":0.25,"target":"World.Ray","set":{"TextureSpeed":2}},
				{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":-0.5}}
			]}"#;
			assert_eq!(ray_phase(&mut live, steps), Some(0.125));
			live.forget_before_all(0.45);
			let hold = br#"{"frames":[0.625],"actions":[
				{"at":0.5,"target":"World.Ray","set":{"Width0":2}},
				{"at":0.625,"target":"World.Ray","set":{"TextureSpeed":0}}
			]}"#;
			assert_eq!(ray_phase(&mut live, hold), Some(0.125), "fast {fast}");
		}
	}

	#[test]
	fn a_beam_without_an_endpoint_keeps_the_texture_at_an_offset_through_trimming() {
		for fast in [true, false] {
			for trim in [false, true] {
				let mut live = scrolling_ray(fast);
				let gap = br#"{"frames":[0.25,0.375,0.5],"actions":[
					{"at":0.25,"target":"World.Ray","set":{"Attachment1":null,"TextureSpeed":0,"Texture":""}},
					{"at":0.375,"target":"World.Ray","textureOffset":0.25},
					{"at":0.5,"target":"World.Ray","set":{"TextureContent":"rbxassetid://2"}}
				]}"#;
				assert_eq!(ray_phase(&mut live, gap), None);
				let next = br#"{"frames":[0.625]}"#;
				assert_eq!(ray_phase(&mut live, next), None);
				if trim {
					live.forget_before_all(0.55);
				}
				let show = br#"{"frames":[0.75],"actions":[{"at":0.75,"target":"World.Ray","set":{"Attachment1":"World.End"}}]}"#;
				assert_eq!(ray_phase(&mut live, show), Some(0.0), "fast {fast}, trim {trim}");
			}
		}
	}

	#[test]
	fn a_beam_offset_added_at_the_last_draw_replaces_its_phase() {
		for fast in [true, false] {
			let mut live = scrolling_ray(fast);
			assert_eq!(ray_phase(&mut live, br#"{"frames":[0.25]}"#), Some(0.125));
			let revised = br#"{"frames":[0.375],"actions":[{"at":0.25,"target":"World.Ray","textureOffset":0.25}]}"#;
			assert_eq!(ray_phase(&mut live, revised), Some(0.875), "fast {fast}");
		}
	}

	#[test]
	fn a_beam_replays_only_the_retained_steps_after_a_speed_correction() {
		for fast in [true, false] {
			for rebuild in [true, false] {
				let mut live = scrolling_ray(fast);
				let steps = br#"{"frames":[0.25,0.375,0.5],"actions":[
					{"at":0.25,"target":"World.Ray","set":{"TextureSpeed":2}},
					{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":-0.5}},
					{"at":0.5,"target":"World.Ray","set":{"TextureSpeed":3}}
				]}"#;
				assert_eq!(ray_phase(&mut live, steps), Some(0.5625));
				if rebuild {
					// An unrelated later edit forces the correction below through resume.
					let width = br#"{"frames":[0.625],"actions":[{"at":0.625,"target":"World.Ray","set":{"Width0":2}}]}"#;
					assert_eq!(ray_phase(&mut live, width), Some(0.9375));
					assert_eq!(live.forget_before_all(0.45).actions, 1);
				} else {
					// One sliced sweep cuts the speed channel before the actions are cut.
					assert_eq!(live.forget_before(0.45).states, 1);
				}
				let fix = br#"{"frames":[0.75],"actions":[
					{"at":0.5,"target":"World.Ray","set":{"TextureSpeed":1}},
					{"at":0.75,"target":"World.Ray","set":{"TextureSpeed":0}}
				]}"#;
				// The longer recording has one extra eighth at the corrected speed.
				assert_eq!(ray_phase(&mut live, fix), Some(if rebuild { 0.4375 } else { 0.3125 }));
				assert_eq!(live.remade(), u64::from(rebuild));
			}
		}
	}

	#[test]
	fn a_parked_beam_integrates_speed_changes_across_successive_cuts() {
		for fast in [true, false] {
			let mut live = scrolling_ray(fast);
			let leave = br#"{"frames":[0.25,0.375,0.5],"actions":[
				{"at":0.25,"target":"World.Ray","set":{"Attachment1":null,"TextureSpeed":2}},
				{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":-0.5}},
				{"at":0.5,"target":"World.Ray","set":{"TextureSpeed":3}}
			]}"#;
			assert_eq!(ray_phase(&mut live, leave), None);
			assert_eq!(live.forget_before_all(0.45).states, 1);
			let revise = br#"{"frames":[0.625,0.75],"actions":[
				{"at":0.5,"target":"World.Ray","set":{"TextureSpeed":1}},
				{"at":0.625,"target":"World.Ray","set":{"TextureSpeed":-2}},
				{"at":0.75,"target":"World.Ray","set":{"TextureSpeed":0}}
			]}"#;
			assert_eq!(ray_phase(&mut live, revise), None);
			assert_eq!(live.forget_before_all(0.7).states, 2);
			let show = br#"{"frames":[0.875],"actions":[{"at":0.875,"target":"World.Ray","set":{"Attachment1":"World.End"}}]}"#;
			// (2 - 0.5 + 1 - 2) / 8, held through reattachment.
			assert_eq!(ray_phase(&mut live, show), Some(0.0625));
		}
	}

	#[test]
	fn a_beam_offset_survives_action_only_trimming_and_resume() {
		for fast in [true, false] {
			let mut live = scrolling_ray(fast);
			let set = br#"{"frames":[0.25,0.375,0.5],"actions":[
				{"at":0.25,"target":"World.Ray","textureOffset":0.5},
				{"at":0.5,"target":"World.Ray","set":{"Width1":2}}
			]}"#;
			assert_eq!(ray_phase(&mut live, set), Some(0.75));
			let gone = live.forget_before_all(0.35);
			assert_eq!((gone.states, gone.actions), (0, 1));
			let fix = br#"{"frames":[0.625],"actions":[{"at":0.375,"target":"World.Ray","set":{"TextureSpeed":0}}]}"#;
			assert_eq!(ray_phase(&mut live, fix), Some(0.5));
			assert_eq!(live.remade(), 1);
		}
	}

	#[test]
	fn a_beam_texture_correction_can_cancel_a_scanned_offset() {
		for fast in [true, false] {
			let mut live = scrolling_ray(fast);
			let set = br#"{"frames":[0.25],"actions":[{"at":0.25,"target":"World.Ray","textureOffset":0.25}]}"#;
			assert_eq!(ray_phase(&mut live, set), Some(0.75));
			let fix = br#"{"frames":[0.375],"actions":[
				{"at":0.25,"target":"World.Ray","set":{"Texture":""}},
				{"at":0.375,"target":"World.Ray","set":{"TextureContent":"rbxassetid://2"}}
			]}"#;
			assert_eq!(ray_phase(&mut live, fix), Some(0.25));
		}
	}

	#[test]
	fn a_beam_offset_waiting_for_a_retained_frame_survives_resume() {
		let mut live = scrolling_ray(true);
		let set = br#"{"frames":[0.25,0.5],"actions":[
			{"at":0.3,"target":"World.Ray","textureOffset":0.25},
			{"at":0.5,"target":"World.Ray","set":{"Width0":2}}
		]}"#;
		assert_eq!(ray_phase(&mut live, set), Some(0.75));
		assert_eq!(live.forget_before_all(0.4).actions, 0);
		live.anew = true;
		assert_eq!(ray_phase(&mut live, br#"{"frames":[0.625]}"#), Some(0.875));
		assert_eq!(live.remade(), 1);
	}

	/// Single-document overlay mode (`R_OBJECT_LIVE_SINGLE_DOC`) must produce bit-identical
	/// documents and scenes to `Mode::Anew` across grafts, reparents, child-order updates,
	/// property overrides, pure-motion frames, and `anew` rebuilds.
	#[test]
	fn single_doc_overlay_matches_anew_across_reparents_grafts_and_motion() {
		for single in [true, false] {
			let mut live = Live::new().with_mode(super::Mode::Check).with_single_doc(single);
			let cf = |x: f64| serde_json::json!([x, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
			let box_a = InstanceBuilder::new("Folder")
				.with_name("BoxA")
				.with_children([
					InstanceBuilder::new("Part")
						.with_name("First")
						.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
						.with_property("CFrame", CFrame::new(Vector3::new(0.0, 1.0, 0.0), Matrix3::identity())),
					InstanceBuilder::new("Part")
						.with_name("Second")
						.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
						.with_property("CFrame", CFrame::new(Vector3::new(4.0, 1.0, 0.0), Matrix3::identity())),
				]);
			let box_b = InstanceBuilder::new("Folder").with_name("BoxB").with_child(
				InstanceBuilder::new("Part")
					.with_name("MovedIn")
					.with_property("Size", Vector3::new(1.0, 1.0, 1.0))
					.with_property("CFrame", CFrame::new(Vector3::new(-4.0, 1.0, 0.0), Matrix3::identity())),
			);
			let scene0 = model(vec![box_a, box_b]);
			let pb0 = serde_json::to_vec(&serde_json::json!({
				"frames": [0.0],
				"actions": [
					{"at": 0.0, "target": "BoxA.First", "set": {"Transparency": 0.25}},
					{"at": 0.0, "target": "BoxB.MovedIn", "parent": "BoxA"},
					{"at": 0.0, "target": "BoxA.First", "parent": ""},
				],
				"motion": [
					{"target": "BoxA.Second", "keys": [{"at": 0.0, "cframe": cf(4.0)}]}
				]
			}))
			.unwrap();
			live.push(LiveFrame { scene: Some(&scene0), parents: &[String::new(), String::new()], refs: &[], playback: &pb0, camera: b"[]" }).unwrap();
			let _ = live.frame().unwrap();

			// Pure-motion frame (zero file-state swap in single-doc mode).
			let pb1 = serde_json::to_vec(&serde_json::json!({
				"frames": [0.1],
				"motion": [{"target": "BoxA.Second", "keys": [{"at": 0.1, "cframe": cf(6.0)}]}]
			}))
			.unwrap();
			live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb1, camera: b"[]" }).unwrap();
			let _ = live.frame().unwrap();

			// Graft a new child under BoxA while BoxA has both a detached file child and a moved-in child.
			let grafted = model(vec![
				InstanceBuilder::new("Part")
					.with_name("Third")
					.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
					.with_property("CFrame", CFrame::new(Vector3::new(8.0, 1.0, 0.0), Matrix3::identity())),
			]);
			let pb2 = serde_json::to_vec(&serde_json::json!({
				"frames": [0.2],
				"actions": [
					{"at": 0.2, "target": "BoxA.First", "parent": "BoxA"},
					{"at": 0.2, "target": "BoxA.Second", "set": {"Transparency": 0.5}},
				],
				"motion": [{"target": "BoxA.Second", "keys": [{"at": 0.2, "cframe": cf(8.0)}]}]
			}))
			.unwrap();
			live.push(LiveFrame { scene: Some(&grafted), parents: &["BoxA".to_string()], refs: &[], playback: &pb2, camera: b"[]" }).unwrap();
			let _ = live.frame().unwrap();

			// Trigger an `anew` rebuild via a Lighting action.
			let pb3 = serde_json::to_vec(&serde_json::json!({
				"frames": [0.3],
				"actions": [{"at": 0.3, "target": "Lighting", "set": {"Brightness": 3.0}}]
			}))
			.unwrap();
			live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb3, camera: b"[]" }).unwrap();
			let _ = live.frame().unwrap();

			assert_eq!(live.documents_differed(), 0, "single={single}: document differed from anew");
			assert_eq!(live.differed(), 0, "single={single}: scene differed from anew");
		}
	}

	/// Stripping reflection-default properties from non-GUI visual instances (`strip_default_properties`)
	/// must produce an identical extracted `Scene` while dropping redundant default `Variant`s.
	#[test]
	fn strip_default_properties_preserves_extracted_scene_identically() {
		use rbx_dom_weak::types::{Color3, Enum};

		let make_dom = || {
			rbx_dom_weak::WeakDom::new(
				InstanceBuilder::new("DataModel").with_child(
					InstanceBuilder::new("Part")
						.with_name("Block")
						.with_property("Size", Vector3::new(4.0, 2.0, 4.0))
						.with_property("CFrame", CFrame::new(Vector3::new(0.0, 1.0, 0.0), Matrix3::identity()))
						.with_property("Transparency", 0.0f32)
						.with_property("Reflectance", 0.0f32)
						.with_property("CastShadow", true)
						.with_property("Anchored", false)
						.with_property("Material", Enum::from_u32(256))
						.with_property("Color", Color3::new(0.5, 0.25, 0.75))
						.with_child(
							InstanceBuilder::new("PointLight")
								.with_name("Lamp")
								.with_property("Enabled", true)
								.with_property("Shadows", false)
								.with_property("Brightness", 1.0f32)
								.with_property("Range", 8.0f32),
						),
				),
			)
		};
		let mut kept_props = make_dom();
		let mut stripped_dom = make_dom();
		let mut stack = vec![stripped_dom.root_ref()];
		let mut before_count = 0usize;
		let mut after_count = 0usize;
		while let Some(r) = stack.pop() {
			if let Some(inst) = stripped_dom.get_by_ref(r) {
				stack.extend_from_slice(inst.children());
			}
			if let Some(inst) = stripped_dom.get_by_ref_mut(r) {
				super::super::load::normalize_typed_instance(inst);
				before_count += inst.properties.len();
				super::super::typed_delta::strip_default_properties(inst);
				after_count += inst.properties.len();
			}
		}
		let mut kept_stack = vec![kept_props.root_ref()];
		while let Some(r) = kept_stack.pop() {
			if let Some(inst) = kept_props.get_by_ref(r) {
				kept_stack.extend_from_slice(inst.children());
			}
			if let Some(inst) = kept_props.get_by_ref_mut(r) {
				super::super::load::normalize_typed_instance(inst);
			}
		}
		assert!(after_count < before_count, "expected default properties to be stripped ({before_count} -> {after_count})");

		let doc_kept = super::super::load::Document::new(kept_props);
		let doc_stripped = super::super::load::Document::new(stripped_dom);
		let scene_kept = super::super::extract::extract(&doc_kept);
		let scene_stripped = super::super::extract::extract(&doc_stripped);
		assert_eq!(without_referents(&super::compared(&scene_kept)), without_referents(&super::compared(&scene_stripped)));
	}

	/// Shedding `KeptWalk` while parked (`Live::shed_walk`) and re-calling `Live::frame` (followed by
	/// further motion/property takes) must match an uninterrupted `Live` scene byte-for-byte.
	#[test]
	fn shed_walk_rebuilds_identical_scene_and_preserves_history() {
		let scene = model(vec![
			InstanceBuilder::new("Part")
				.with_name("Mover")
				.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
				.with_property("CFrame", CFrame::new(Vector3::new(0.0, 1.0, 0.0), Matrix3::identity()))
				.with_child(
					InstanceBuilder::new("ParticleEmitter")
						.with_name("Sparks")
						.with_property("Rate", 20.0f32),
				),
		]);
		let cf = |x: f32| [x, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
		let pb0 = serde_json::to_vec(&serde_json::json!({
			"frames": [0.0, 0.1, 0.2],
			"actions": [{"at": 0.1, "target": "Mover", "set": {"Transparency": 0.25}}],
			"motion": [{"target": "Mover", "keys": [{"at": 0.0, "cframe": cf(0.0)}, {"at": 0.2, "cframe": cf(4.0)}]}]
		}))
		.unwrap();
		let pb1 = serde_json::to_vec(&serde_json::json!({
			"frames": [0.3],
			"actions": [{"at": 0.3, "target": "Mover", "set": {"Transparency": 0.5}}],
			"motion": [{"target": "Mover", "keys": [{"at": 0.3, "cframe": cf(6.0)}]}]
		}))
		.unwrap();

		let mut control = Live::new().with_mode(super::Mode::Kept);
		control.single_doc = true;
		control.push(LiveFrame { scene: Some(&scene), parents: &[String::new()], refs: &[], playback: &pb0, camera: b"[]" }).unwrap();
		let expected_0 = super::compared(control.frame().unwrap());
		control.forget_before_all(0.2);

		let mut shed = Live::new().with_mode(super::Mode::Kept);
		shed.single_doc = true;
		shed.push(LiveFrame { scene: Some(&scene), parents: &[String::new()], refs: &[], playback: &pb0, camera: b"[]" }).unwrap();
		let _ = shed.frame().unwrap();
		shed.forget_before_all(0.2);
		shed.shed_walk();
		assert!(!shed.is_still_since_draw());
		let rebuilt_0 = super::compared(shed.frame().unwrap());
		assert_eq!(without_referents(&expected_0), without_referents(&rebuilt_0), "rebuilt frame after shed_walk must match");

		control.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb1, camera: b"[]" }).unwrap();
		shed.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb1, camera: b"[]" }).unwrap();
		let expected_1 = super::compared(control.frame().unwrap());
		let rebuilt_1 = super::compared(shed.frame().unwrap());
		assert_eq!(without_referents(&expected_1), without_referents(&rebuilt_1), "subsequent frame after shed_walk must match");
	}
}
