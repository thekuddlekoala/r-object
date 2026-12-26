//! A resolution a live scene keeps from frame to frame ([`crate::scene::live`]): resolved once, then extended by each
//! take's new frames, actions, motion keys, camera keys and instances, and applied to a document kept at the latest
//! frame's state by setting only what the take changed.
//!
//! The rule it keeps: after each take, it and the document it applies to are what resolving the whole recording anew at
//! the latest frame gives, and what [`Resolved::apply_state`] makes of the file's document then
//! ([`crate::scene::live::Live`] checks it frame by frame under `R_OBJECT_LIVE_CHECK`). Each piece is worked out by the code
//! that resolves a recording at once ([`effect_events`], [`StateEvents::add`], [`track_key`], [`file_timeline`]), on the
//! new entries only: a recording's entries come in time order, so what an earlier take worked out stays as it was, and the
//! new events go after it. Where that does not hold (an entry before the last one, an action of a kind whose effect
//! reaches back or forward in time, a new instance an earlier path could name) the take says so ([`Grown::anew`]) and
//! the live scene resolves the recording anew. One entry before the last is taken up: a parenting of an instance that came
//! in the same take (a recorder hides an instance that appears later by taking it out of the world from the start), which
//! changes nothing an earlier take worked out ([`parents_only`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use anyhow::Result;
use glam::{Affine3A, Vec3};
use rbx_dom_weak::types::{Ref, Variant};

use super::{
	Action, Channel, ChannelState, Document, Emit, Event, Movers, Mover, PathCache, Paths, Playback, PreparedViewer, Resolved, StateEvents, StateTouched, Timeline, TimelineSink, Track, TrailAnchor, Burst,
	descendants, effect_events, file_timeline, masked, out_of_world_timeline, props, quantize, rest_cframe, system_key, track_key, world_runs, world_spans,
};

/// What a live scene's resolution keeps beside its own fields ([`Resolved::live`]).
pub(super) struct Extra {
	take: u64,
	/// Roblox's own GUI is left out (a live scene without the screen: [`crate::scene::live::Live::without_screen`])
	pub(super) no_chrome: bool,
	/// Each emitter's view over the frames so far ([`Resolved::watched_live`])
	pub(super) views: parking_lot::Mutex<HashMap<(Ref, u64), ViewScan>>,
	/// Precomputed camera frustum params parallel to `Resolved::playback.viewer` (avoids per-emitter `tan`/`sqrt`).
	pub(super) prepared_viewer: Vec<PreparedViewer>,
	/// Each effect's timeline's version: a view masks it again when it changes
	versions: HashMap<Ref, u64>,
	/// The tracks the last take gave keys, and the moment after which their poses may differ from before
	pub(super) track_from: HashMap<usize, f32>,
	/// First frame at which a new CFrame or parent assignment takes effect.
	pub(super) written_from: f32,
	/// Earliest change across tracks, for mounts that can have changed parents.
	pub(super) motion_from: f32,
	/// Each emitter's history from the frame before ([`super::live_emitters`])
	pub(super) emitters: parking_lot::Mutex<super::live_emitters::LiveEmitters>,
	/// What else the last take changed that an emitter's history is worked out from: the effects whose timelines it
	/// changed; whether instances came or went or moved under others, or the movers were found again (any emitter's
	/// place may have changed: `places` too); the channels it gave states; and the instances whose place-making
	/// channels changed (a new channel, an attachment's: what an emitter's place on its track follows)
	pub(super) touched: Vec<Ref>,
	pub(super) structure: bool,
	pub(super) channels: Vec<usize>,
	pub(super) places: bool,
	pub(super) place_refs: Vec<Ref>,
	/// Some channel is new (a property the playback had not set before)
	pub(super) new_channels: bool,
	/// What the last frame's live particles read of the past ([`Needs`])
	pub(super) needs: parking_lot::Mutex<Needs>,
	/// Burst ordinals and particle counts before the last compacted clear.
	pub(super) prior: HashMap<Ref, (u64, u64)>,
}

/// How far back the last frame's live particles read ([`Resolved::live_particles`]): an emitter worked out again reads its
/// track and the properties of its place's chain at each live birth's frame, so a track keeps its keys, and a channel of
/// those instances its states, back to the oldest of them ([`LiveState::forget_motion`], [`LiveState::forget_channel`]).
#[derive(Default)]
pub(super) struct Needs {
	/// By track: the frame of the oldest live birth of an emitter on it
	pub(super) tracks: HashMap<usize, f32>,
	/// By instance (each emitter, and the instances its place is worked out from): the same
	pub(super) refs: HashMap<Ref, f32>,
	/// The oldest live birth of an emitter whose place is not known (every list keeps back to it)
	pub(super) all: Option<f32>,
}

impl Needs {
	/// A list's cut no later than what reads it: `cut`, or the oldest birth `track` or `referent` reads back to.
	pub(super) fn floor(&self, cut: f32, track: Option<usize>, referent: Option<Ref>) -> f32 {
		let mut floor = cut;
		if let Some(all) = self.all {
			floor = floor.min(all);
		}
		if let Some(at) = track.and_then(|track| self.tracks.get(&track)) {
			floor = floor.min(*at);
		}
		if let Some(at) = referent.and_then(|referent| self.refs.get(&referent)) {
			floor = floor.min(*at);
		}
		floor
	}
}

impl Extra {
	/// The version of an effect's timeline: it changes with the timeline.
	pub(super) fn version(&self, referent: Ref) -> u64 {
		self.versions.get(&referent).copied().unwrap_or(0)
	}

	/// Notes an effect's timeline changed.
	fn bump(&mut self, referent: Ref) {
		*self.versions.entry(referent).or_default() += 1;
		self.touched.push(referent);
	}
}

/// Frustum margin band (in studs) within which past frames of a `TrailAnchor::Dynamic` emitter are
/// recorded as border frames and re-checked on ULP-level `(inv, cframe)` drift.
const DYNAMIC_BORDER_BAND: f32 = 1.0;

/// Margin-verified incremental view state for a `TrailAnchor::Dynamic` emitter: proves all past frames
/// outside [`DYNAMIC_BORDER_BAND`] keep the exact same visibility under ULP-level `(inv, cframe)` drift,
/// and re-evaluates only the few border frames.
struct DynamicViewState {
	/// Non-`(inv, cframe)` inputs (track, size channel index, the particles' way, the part's size).
	base_key: [u32; 19],
	/// Reference `inv * cframe` from when the scan started at frame 0.
	ref_local: Affine3A,
	/// Max `||(inv_k * cframe_k).translation - ref_local.translation||` over all frames scanned since frame 0.
	max_local_drift: f32,
	/// Max `||(inv_k * cframe_k).matrix3 - ref_local.matrix3||_F` over all frames scanned since frame 0.
	max_turn: f32,
	/// Max [`crate::scene::particles::Way::reach`] of the box over `0..scan.frames`: a turn moves its middle and its
	/// sides by less than four times that.
	max_reach: f32,
	/// Max `||inv.matrix3||_F * ||cframe.translation|| + ||inv.translation||` over all frames scanned since frame 0.
	max_cf_scale: f32,
	/// Max `||tracks[track].pose(frame).matrix3||_F` over `0..scan.frames`.
	max_p_mat_norm: f32,
	/// Max `||tracks[track].pose(frame).translation||` over `0..scan.frames`.
	max_p_trans_norm: f32,
	/// Past frames `(grid_index, viewer_index, seen)` within [`DYNAMIC_BORDER_BAND`] of any frustum plane.
	border_frames: Vec<(usize, usize, bool)>,
}

#[inline]
fn mat3a_frob(m: glam::Mat3A) -> f32 {
	(m.x_axis.length_squared() + m.y_axis.length_squared() + m.z_axis.length_squared()).sqrt()
}

/// An emitter's view as [`Resolved::watched_timeline`] works it out, through the frames scanned so far.
pub(super) struct ViewScan {
	take: u64,
	/// What it was worked out for: the emitter's reach and frame, bit for bit ([`view_key`])
	key: Vec<u32>,
	/// Cached `(way, a static emitter's box)` valid while `key` holds.
	cached_way: Option<(crate::scene::particles::Way, (Vec3, Vec3))>,
	/// Margin-verified state for incremental `TrailAnchor::Dynamic` scanning.
	dynamic: Option<DynamicViewState>,
	/// The grid's frames scanned
	frames: usize,
	/// The viewer's key the last frame scanned was seen from
	viewer: usize,
	/// (the static emitter's: the viewer key it last looked from, and what it saw)
	last_viewer: usize,
	last_seen: f32,
	/// (from, seen, the frame it starts at)
	view: Vec<(f32, f32, usize)>,
	/// The timeline masked, the version of the emitter's it was masked from and how much of the view it holds
	masked: Option<(Arc<Timeline>, u64, usize)>,
}

/// What a take changed of a [`LiveState`]'s resolution, which [`LiveState::apply`] sets in the document drawn.
#[derive(Default)]
#[doc(hidden)]
pub struct Grown {
	/// Why it could not be extended: the recording is resolved anew
	#[doc(hidden)]
	pub anew: Option<&'static str>,
	channels: Vec<usize>,
	tracks: Vec<usize>,
	/// Previously active tracks whose `last_key.0 >= prev_time`, needing one final `apply` after time advances past their last key.
	settle_tracks: Vec<usize>,
	/// The movers were found again (a new moving target)
	movers: bool,
	/// New movers (in new instances)
	new_movers: usize,
	parents: Vec<usize>,
	refs: Vec<usize>,
	file_refs: Vec<(Ref, &'static str)>,
	grafted: Vec<Ref>,
}

/// Sparse delta between the file [`Document`] and the latest applied frame state over a single
/// shared `Document`, avoiding duplicating untouched instances and properties in [`crate::scene::live::Live`].
#[doc(hidden)]
pub struct FileOverlay {
	/// True while `document` holds the applied frame state (and `props`/`seeds` hold file values).
	/// False while `document` holds the file state (and `props`/`seeds`/`applied_*` hold applied values).
	in_applied: bool,
	/// When `in_applied == true`: original file value (`None` = unset in file) for each modified `(Ref, prop)`.
	/// When `in_applied == false`: saved applied value (`None` = unset in applied) for each modified `(Ref, prop)`.
	props: HashMap<(Ref, rbx_dom_weak::Ustr), Option<Variant>, foldhash::fast::RandomState>,
	/// Original file parent for every instance playback has ever reparented.
	file_parent: HashMap<Ref, Ref, foldhash::fast::RandomState>,
	/// Original file children order for every non-null parent that has ever lost or gained a reparented child.
	file_orders: HashMap<Ref, Vec<Ref>, foldhash::fast::RandomState>,
	/// Saved applied parents while `in_applied == false` (only entries where `applied_parent != file_parent`).
	applied_parent: HashMap<Ref, Ref, foldhash::fast::RandomState>,
	/// Saved applied moved-in child orders per non-null target parent while `in_applied == false`.
	applied_moved_in_orders: HashMap<Ref, Vec<Ref>, foldhash::fast::RandomState>,
	/// Swapped with `document.seeds` on `switch_to_file` / `switch_to_applied` (empty while `in_applied == true`).
	seeds: HashMap<Ref, u64>,
}

impl FileOverlay {
	fn from_undo(undo: super::Undo, applied_doc: &Document) -> Self {
		let mut props: HashMap<(Ref, rbx_dom_weak::Ustr), Option<Variant>, foldhash::fast::RandomState> = HashMap::default();
		for was in undo.changes {
			if let super::Was::Property(referent, name, old) = was {
				props.entry((referent, name)).or_insert(old);
			}
		}
		let mut file_parent: HashMap<Ref, Ref, foldhash::fast::RandomState> = HashMap::default();
		for (referent, orig_parent) in undo.reparented {
			file_parent.insert(referent, orig_parent);
		}
		let mut file_orders: HashMap<Ref, Vec<Ref>, foldhash::fast::RandomState> = undo.parent_orders.into_iter().collect();
		// Any non-null target parent that received a moved-in child without losing any of its own
		// file children is not in `undo.parent_orders`; derive its pristine file children by omitting
		// children whose file parent is elsewhere.
		for (&referent, &orig_parent) in &file_parent {
			if let Some(cur_parent) = applied_doc.dom.get_by_ref(referent).map(|instance| instance.parent())
				&& cur_parent.is_some()
				&& cur_parent != orig_parent
				&& !file_orders.contains_key(&cur_parent)
			{
				let orig_children: Vec<Ref> = applied_doc
					.dom
					.get_by_ref(cur_parent)
					.map(|instance| {
						instance
							.children()
							.iter()
							.copied()
							.filter(|child| file_parent.get(child).copied().unwrap_or(cur_parent) == cur_parent)
							.collect()
					})
					.unwrap_or_default();
				file_orders.insert(cur_parent, orig_children);
			}
		}
		Self {
			in_applied: true,
			props,
			file_parent,
			file_orders,
			applied_parent: HashMap::default(),
			applied_moved_in_orders: HashMap::default(),
			seeds: HashMap::new(),
		}
	}

	/// Swaps the properties and seeds held here with `doc`'s own.
	fn swap_values(&mut self, doc: &mut Document) {
		for (&(referent, name), other) in &mut self.props {
			if let Some(instance) = doc.dom.get_by_ref_mut(referent) {
				let cur = match other.take() {
					Some(value) => instance.properties.insert(name, value),
					None => instance.properties.remove(&name),
				};
				*other = cur;
			}
		}
		doc.swap_seeds(&mut self.seeds);
	}

	/// Restores `doc` to the exact file state, saving the current applied values inside this overlay.
	#[doc(hidden)]
	pub fn switch_to_file(&mut self, doc: &mut Document) {
		if !self.in_applied {
			return;
		}
		self.swap_values(doc);
		self.applied_parent.clear();
		self.applied_moved_in_orders.clear();
		for (&referent, &orig_parent) in &self.file_parent {
			let cur = doc.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent());
			if cur != orig_parent {
				self.applied_parent.insert(referent, cur);
			}
		}
		for &cur_parent in self.applied_parent.values() {
			if cur_parent.is_some() && !self.applied_moved_in_orders.contains_key(&cur_parent) {
				let moved: Vec<Ref> = doc
					.dom
					.get_by_ref(cur_parent)
					.map(|instance| {
						instance
							.children()
							.iter()
							.copied()
							.filter(|child| self.applied_parent.get(child) == Some(&cur_parent))
							.collect()
					})
					.unwrap_or_default();
				self.applied_moved_in_orders.insert(cur_parent, moved);
			}
		}
		let mut remaining: HashMap<Ref, Ref, foldhash::fast::RandomState> = self
			.applied_parent
			.keys()
			.filter_map(|&referent| self.file_parent.get(&referent).map(|&fp| (referent, fp)))
			.collect();
		for (&parent, order) in &self.file_orders {
			if !parent.is_some() {
				continue;
			}
			for &child in order {
				if remaining.get(&child) == Some(&parent) {
					doc.dom.transfer_within(child, parent);
					remaining.remove(&child);
				}
			}
		}
		for (referent, orig_parent) in remaining {
			if doc.dom.get_by_ref(referent).is_some() {
				doc.dom.transfer_within(referent, orig_parent);
			}
		}
		for (&parent, order) in &self.file_orders {
			if !parent.is_some() {
				continue;
			}
			let prefix = match doc.dom.get_by_ref(parent) {
				Some(instance) => {
					let current = instance.children();
					if current == order.as_slice() {
						continue;
					}
					current.iter().zip(order).take_while(|(a, b)| a == b).count()
				}
				None => continue,
			};
			for &child in &order[prefix..] {
				if doc.dom.get_by_ref(child).is_some_and(|instance| instance.parent() == parent) {
					doc.dom.transfer_within(child, parent);
				}
			}
		}
		self.in_applied = false;
	}

	/// Restores `doc` from the file state back to the latest applied frame state (preserving any new
	/// children grafted while in file state).
	#[doc(hidden)]
	pub fn switch_to_applied(&mut self, doc: &mut Document) {
		if self.in_applied {
			return;
		}
		self.swap_values(doc);
		for (&parent, order) in &mut self.file_orders {
			if let Some(instance) = doc.dom.get_by_ref(parent) {
				order.clear();
				order.extend_from_slice(instance.children());
			}
		}
		let mut detached: HashSet<Ref, foldhash::fast::RandomState> = HashSet::default();
		for (&parent, order) in &self.file_orders {
			if !parent.is_some() {
				continue;
			}
			for &child in order.iter().rev() {
				if self.applied_parent.contains_key(&child) && detached.insert(child) {
					doc.dom.transfer_within(child, Ref::none());
				}
			}
		}
		for &referent in self.applied_parent.keys() {
			if detached.insert(referent) && doc.dom.get_by_ref(referent).is_some() {
				doc.dom.transfer_within(referent, Ref::none());
			}
		}
		for (target, moved) in self.applied_moved_in_orders.drain() {
			for child in moved {
				if doc.dom.get_by_ref(child).is_some() && doc.dom.get_by_ref(target).is_some() {
					doc.dom.transfer_within(child, target);
				}
			}
		}
		self.applied_parent.clear();
		self.in_applied = true;
	}

	#[inline]
	fn record_prop(&mut self, referent: Ref, name: rbx_dom_weak::Ustr, current: Option<Variant>) {
		debug_assert!(self.in_applied);
		self.props.entry((referent, name)).or_insert(current);
	}

	#[inline]
	fn file_prop<'a>(&'a self, applied_doc: &'a Document, referent: Ref, name: rbx_dom_weak::Ustr) -> Option<&'a Variant> {
		debug_assert!(self.in_applied);
		match self.props.get(&(referent, name)) {
			Some(saved) => saved.as_ref(),
			None => applied_doc.dom.get_by_ref(referent).and_then(|instance| instance.properties.get(&name)),
		}
	}

	#[inline]
	fn file_parent(&self, applied_doc: &Document, referent: Ref) -> Ref {
		debug_assert!(self.in_applied);
		self.file_parent
			.get(&referent)
			.copied()
			.unwrap_or_else(|| applied_doc.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent()))
	}

	#[inline]
	fn file_children<'a>(&'a self, applied_doc: &'a Document, parent: Ref) -> &'a [Ref] {
		debug_assert!(self.in_applied);
		match self.file_orders.get(&parent) {
			Some(order) => order.as_slice(),
			None => applied_doc.dom.get_by_ref(parent).map_or(&[], |instance| instance.children()),
		}
	}

	fn record_reparent(&mut self, applied_doc: &Document, referent: Ref, now_parent: Ref, target: Ref) {
		debug_assert!(self.in_applied);
		self.file_parent.entry(referent).or_insert(now_parent);
		if now_parent.is_some() {
			self.file_orders.entry(now_parent).or_insert_with(|| {
				applied_doc.dom.get_by_ref(now_parent).map(|instance| instance.children().to_vec()).unwrap_or_default()
			});
		}
		if target.is_some() {
			self.file_orders.entry(target).or_insert_with(|| {
				applied_doc.dom.get_by_ref(target).map(|instance| instance.children().to_vec()).unwrap_or_default()
			});
		}
	}
}

enum FileView<'a> {
	Dual(&'a Document),
	Single(&'a mut FileOverlay),
}

impl FileView<'_> {
	/// Record the original value once in single-document mode, and report only actual changes.
	fn write_property(&mut self, applied: &mut Document, referent: Ref, name: rbx_dom_weak::Ustr, value: Option<Variant>, changes: &mut Changes) {
		let Some(instance) = applied.dom.get_by_ref(referent) else {
			return;
		};
		if instance.properties.get(&name) == value.as_ref() {
			return;
		}
		// a part moved or resized keeps the random draws of where it was loaded (Part::seed)
		if matches!(name.as_str(), "CFrame" | "Size") {
			applied.keep_seed(referent);
		}
		if let Some(instance) = applied.dom.get_by_ref_mut(referent) {
			if let FileView::Single(overlay) = self
				&& !overlay.props.contains_key(&(referent, name))
			{
				overlay.record_prop(referent, name, instance.properties.get(&name).cloned());
			}
			match value {
				Some(value) => {
					if let Some(slot) = instance.properties.get_mut(&name) {
						*slot = value;
					} else {
						instance.properties.insert(name, value);
					}
				}
				None => {
					instance.properties.remove(&name);
				}
			}
		}
		changes.props.push((referent, name));
	}
}

/// What [`LiveState::apply`] changed in the document drawn.
#[derive(Default, Debug)]
#[doc(hidden)]
pub struct Changes {
	/// Each property set or put back
	#[doc(hidden)]
	pub props: Vec<(Ref, rbx_dom_weak::Ustr)>,
	/// Each instance put under another parent, with the one it had
	#[doc(hidden)]
	pub parents: Vec<(Ref, Ref)>,
	/// Each parent whose children's order changed
	#[doc(hidden)]
	pub orders: Vec<Ref>,
	/// The instances that came (each new subtree's top)
	#[doc(hidden)]
	pub came: Vec<Ref>,
}

/// File poses and overrides parallel to [`Movers::list`].
#[derive(Clone, Copy)]
struct MoverCache {
	rest: Option<Affine3A>,
	is_self: bool,
	has_override: bool,
}

/// Readers of the posed frame, indexed only as far as the next tracked attachment.
/// Marking that attachment in parent-first order propagates to the rest of the chain.
struct AttachmentFrames {
	order: Vec<(Ref, usize)>,
	readers: HashMap<Ref, Vec<usize>>,
	boxes: HashSet<Ref>,
	dirty: Vec<bool>,
}

impl AttachmentFrames {
	fn new(r: &Resolved<'_>, document: &Document) -> Self {
		let order = r.ordered_attachments(document);
		let mut readers: HashMap<Ref, Vec<usize>> = HashMap::new();
		let mut boxes = HashSet::new();
		for (index, &(referent, _)) in order.iter().enumerate() {
			readers.entry(referent).or_default().push(index);
			let mut current = document.dom.get_by_ref(referent).expect("tracked attachment").parent();
			while let Some(instance) = document.dom.get_by_ref(current) {
				if instance.class == "Terrain" || props::is_a(instance, "WorldRoot") {
					break;
				}
				if props::is_a(instance, "Model") {
					readers.entry(current).or_default().push(index);
					if let Some(primary) = props::reference(instance, "PrimaryPart")
						&& crate::scene::beams::primary_part(document, primary).is_some()
					{
						readers.entry(primary).or_default().push(index);
					} else if props::cframe(instance, "WorldPivotData").is_none() {
						boxes.insert(current);
					}
					break;
				}
				let part = props::is_a(instance, "BasePart");
				if part || props::is_a(instance, "Attachment") {
					readers.entry(current).or_default().push(index);
					if part || r.track_by_ref.contains_key(&current) {
						break;
					}
				}
				current = instance.parent();
			}
		}
		Self { dirty: vec![true; order.len()], order, readers, boxes }
	}

	fn mark(&mut self, referent: Ref) {
		if let Some(indices) = self.readers.get(&referent) {
			for &index in indices {
				self.dirty[index] = true;
			}
		}
	}

	fn update(&mut self, r: &Resolved<'_>, document: &Document, grown: &Grown, changes: &Changes) {
		if self.order.is_empty() {
			return;
		}
		if !changes.parents.is_empty() || !changes.came.is_empty()
			|| grown.refs.iter().any(|&index| r.refs[index].1 == "PrimaryPart")
			|| grown.file_refs.iter().any(|&(_, name)| name == "PrimaryPart")
			|| grown.channels.iter().any(|&index| r.channels[index].property == "WorldPivotData")
		{
			*self = Self::new(r, document);
			return;
		}
		for &track in grown.tracks.iter().chain(&grown.settle_tracks) {
			self.mark(r.tracks[track].referent);
		}
		for &index in &grown.channels {
			let channel = &r.channels[index];
			if channel.property == "CFrame" {
				self.mark(channel.referent);
			}
		}
		for &(referent, name) in &changes.props {
			if matches!(name.as_str(), "CFrame" | "Size" | "PivotOffset" | "WorldPivotData") {
				self.mark(referent);
				if !self.boxes.is_empty() && document.dom.get_by_ref(referent).is_some_and(|instance| props::is_a(instance, "BasePart")) {
					let mut current = referent;
					while let Some(instance) = document.dom.get_by_ref(current) {
						if self.boxes.contains(&current) {
							self.mark(current);
						}
						current = instance.parent();
					}
				}
			}
		}
	}
}

fn changes_place(name: &str) -> bool {
	matches!(name, "CFrame" | "PivotOffset" | "WorldPivotData" | "PrimaryPart" | "Size")
}

fn birth_property(name: &str) -> bool {
	changes_place(name) || matches!(name, "Enabled" | "TimeScale" | "Rate" | "Lifetime" | "Speed" | "Rotation" | "RotSpeed")
}

/// A write already resolved beyond the last recorded frame. Indices stay valid
/// when old actions are forgotten, since channels and references are append-only.
enum Pending {
	Channel(usize),
	Reference(usize),
	Resolve,
}

/// When each effect was in the world: (time, in the world) at every change
type WorldSpans = HashMap<Ref, Vec<(f32, bool)>>;

/// Move the old timeline lists only while rebuilding. Cleared calls still
/// determine both burst ordinals and particle indices.
#[doc(hidden)]
pub struct LiveScans {
	scans: super::Scans,
	through: Option<f32>,
	prior: HashMap<Ref, (u64, u64)>,
	calls: Vec<(Ref, Vec<Burst>, Vec<f32>)>,
	/// The frame the removed parentings go through, and when each effect was in the world up to it ([`world_spans`])
	worlds: Option<(f32, WorldSpans)>,
}

/// A recording's resolution a live scene extends take by take (module docs).
#[doc(hidden)]
pub struct LiveState {
	resolved: Resolved<'static>,
	paths: PathCache,
	/// Each channel by the content ID name it also sets ([`Channel::alias`])
	alias_of: HashMap<(Ref, &'static str), usize>,
	/// How much of the playback it holds: actions, each motion's keys, frames, camera keys
	actions: usize,
	keys: Vec<usize>,
	frames: usize,
	viewer: usize,
	/// The actions that reach under their target (effects, switches, a class's instances), by target: what an instance
	/// that comes under it is given ([`LiveState::graft`])
	reaching: HashMap<Ref, Vec<usize>>,
	/// Some action names everything drawn or every child (`""`, `*`): a new instance changes what it names
	wildcards: bool,
	/// The Explosions that went off at 0 for want of an emit ([`Playback::resolve_at`]), and those an emit reaches
	explosions_at_start: HashSet<Ref>,
	emitted: HashSet<Ref>,
	/// The effects (of [`world_runs`] classes) with an instance the playback parents in their file's line, and whether
	/// each is in the world now
	world: HashMap<Ref, bool>,
	/// The latest action's frame, and the latest parenting's
	last_action: f32,
	last_parent: f32,
	/// Latest first, so the next frame takes its writes from the end.
	pending: Vec<(f32, Pending)>,
	/// Frame through which the timelines own calls removed from the recording.
	calls_through: Option<f32>,
	/// Frame through which [`Resolved::out_of_world`] owns parentings removed from the recording.
	parents_through: Option<f32>,
	/// Each parented instance's parent at the latest frame (by its index in [`Resolved::parents`])
	targets: Vec<Ref>,
	/// The instances under each parent that are not its in the file, by their index in [`Resolved::parents`]
	moved_in: HashMap<Ref, BTreeMap<usize, Ref>>,
	/// Each mover's index in [`Movers::list`], by its instance
	mover_index: HashMap<Ref, usize>,
	/// Part and model mover indices by track.
	track_movers: Vec<Vec<usize>>,
	/// Tracked attachments depend on the applied hierarchy, independent of file-space movers.
	attachments: Option<AttachmentFrames>,
	/// Precomputed per-mover data parallel to [`Movers::list`].
	mover_cache: Vec<MoverCache>,
	/// Frame-stamped cache of `tracks[i].delta(time)` so shared parent tracks compute `pose * rest^-1` once per frame.
	delta_cache: Vec<(u64, Affine3A)>,
	apply_epoch: u64,
	/// Reusable buffer for dirty mover indices in `LiveState::apply`.
	scratch_dirty_movers: Vec<usize>,
	/// Track indices whose last key timestamp was `>= resolved.time` at the end of the previous frame
	/// (so `Track::pose(time)` can still change on the next frame even without new keys, e.g. leaving `between(..., 1.0)`).
	unsettled_tracks: Vec<usize>,
	/// Why it cannot be extended at all: each frame is resolved anew
	unsupported: Option<&'static str>,
}

impl LiveState {
	/// The recording resolved at its latest frame, and `applied`, a copy of `file`, brought to that frame's state.
	#[doc(hidden)]
	pub fn new(playback: &Playback, file: &Document, time: f32, no_chrome: bool, fast: bool, applied: &mut Document) -> Result<Self> {
		let mut state = Self::build_on_file(playback, file, time, no_chrome, fast)?;
		let _ = state.resolved.apply_state(applied)?;
		state.resolved.moving.get_mut().clear();
		Ok(state)
	}

	/// Like [`LiveState::new`], but mutates `document` in place from file state to applied state and
	/// returns the sparse [`FileOverlay`] capturing the file baseline without cloning `document`.
	#[doc(hidden)]
	pub fn new_in_place(playback: &Playback, document: &mut Document, time: f32, no_chrome: bool, fast: bool) -> Result<(Self, FileOverlay)> {
		let mut state = Self::build_on_file(playback, document, time, no_chrome, fast)?;
		let undo = state.resolved.apply_state(document)?;
		state.resolved.moving.get_mut().clear();
		let overlay = FileOverlay::from_undo(undo, document);
		Ok((state, overlay))
	}

	fn build_on_file(playback: &Playback, file: &Document, time: f32, no_chrome: bool, fast: bool) -> Result<Self> {
		let paths = Paths::new(file);
		let mut resolved = playback.resolve_with(file, time, &paths)?;
		resolved.for_live(fast);
		let prepared_viewer = resolved.playback.viewer.iter().map(PreparedViewer::of).collect();
		resolved.live = Some(Box::new(Extra {
			take: 0,
			no_chrome,
			views: Default::default(),
			prepared_viewer,
			versions: Default::default(),
			track_from: Default::default(),
			written_from: f32::INFINITY,
			motion_from: f32::INFINITY,
			emitters: Default::default(),
			touched: Vec::new(),
			structure: false,
			channels: Vec::new(),
			places: false,
			place_refs: Vec::new(),
			new_channels: false,
			needs: Default::default(),
			prior: Default::default(),
		}));
		let alias_of = resolved.channels.iter().enumerate().filter_map(|(index, channel)| channel.alias.map(|alias| ((channel.referent, alias), index))).collect();
		let mut state = Self {
			resolved,
			paths: PathCache::default(),
			alias_of,
			actions: 0,
			keys: playback.motion.iter().map(|motion| motion.keys.len()).collect(),
			frames: playback.frames.as_ref().map_or(0, Vec::len),
			viewer: playback.viewer.len(),
			reaching: HashMap::new(),
			wildcards: false,
			explosions_at_start: HashSet::new(),
			emitted: HashSet::new(),
			world: HashMap::new(),
			last_action: f32::NEG_INFINITY,
			last_parent: f32::NEG_INFINITY,
			pending: Vec::new(),
			calls_through: None,
			parents_through: None,
			targets: Vec::new(),
			moved_in: HashMap::new(),
			mover_index: HashMap::new(),
			track_movers: Vec::new(),
			attachments: None,
			mover_cache: Vec::new(),
			delta_cache: Vec::new(),
			apply_epoch: 0,
			scratch_dirty_movers: Vec::new(),
			unsettled_tracks: Vec::new(),
			unsupported: (!playback.tweens.is_empty()).then_some("tweens"),
		};
		let paths = Paths::with(file, paths.into_cache());
		for (index, action) in playback.actions.iter().enumerate() {
			state.note(file, &paths, index, action)?;
		}
		state.actions = playback.actions.len();
		state.paths = paths.into_cache();
		let r = &state.resolved;
		if state.last_action > r.time {
			for (i, channel) in r.channels.iter().enumerate() {
				for &(at, _) in channel.events.iter().rev().take_while(|(at, _)| *at > r.time) {
					state.pending.push((at, Pending::Channel(i)));
				}
			}
			for (i, (_, _, events)) in r.refs.iter().enumerate() {
				for &(at, _) in events.iter().rev().take_while(|(at, _)| *at > r.time) {
					state.pending.push((at, Pending::Reference(i)));
				}
			}
			state.pending.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
		}
		for (&referent, timeline) in &r.timelines {
			if file.dom.get_by_ref(referent).is_some_and(|instance| instance.class == "Explosion") && !state.emitted.contains(&referent) && !timeline.emits.is_empty() {
				state.explosions_at_start.insert(referent);
			}
		}
		state.last_parent = r.parents.iter().flat_map(|(_, events)| events.iter().map(|&(at, _)| at)).fold(f32::NEG_INFINITY, f32::max);
		let effects: Vec<Ref> = r.timelines.keys().copied().filter(|&referent| file.dom.get_by_ref(referent).is_some_and(|instance| world_runs(instance.class.as_str()))).collect();
		for referent in effects {
			state.note_world(file, referent);
		}
		let r = &state.resolved;
		let targets: Vec<Ref> = r.parents.iter().map(|(referent, events)| target_at(file, *referent, events, r.time)).collect();
		for (index, &target) in targets.iter().enumerate() {
			let referent = r.parents[index].0;
			if target.is_some() && file.dom.get_by_ref(referent).map(|instance| instance.parent()) != Some(target) {
				state.moved_in.entry(target).or_default().insert(index, referent);
			}
		}
		state.targets = targets;
		state.unsettled_tracks = state.resolved.tracks.iter().enumerate().filter_map(|(i, track)| track.keys.last().is_some_and(|k| k.0 >= state.resolved.time).then_some(i)).collect();
		state.find_movers(file);
		Ok(state)
	}

	/// Whether [`LiveState::grow`] will read file-state properties or parents from `file` for this take.
	/// Pure-motion / camera-only / idle takes do not touch `file`, so single-document mode skips
	/// switching to file state entirely on those frames.
	#[doc(hidden)]
	pub fn needs_file_for_grow(&self, playback: &Playback, grafted: &[Ref], file_refs: &[(Ref, &'static str)]) -> bool {
		!grafted.is_empty()
			|| !file_refs.is_empty()
			|| playback.actions.len() > self.actions
			|| playback.motion.len() > self.keys.len()
	}

	/// The resolution at the latest frame.
	#[doc(hidden)]
	pub fn resolved(&self) -> &Resolved<'static> {
		&self.resolved
	}

	/// Whether every time-evolving effect in `scene` (particles, ForceField onset, trails, scrolling beams, textured ForceFields)
	/// produces the exact same result from `from` through `to` with no new actions or motion.
	#[doc(hidden)]
	pub fn effects_still(&self, applied: &Document, scene: &crate::scene::Scene, from: f32, to: f32) -> bool {
		if to == from {
			return true;
		}
		let r = &self.resolved;
		for emitter in &scene.particles {
			if emitter.births.as_deref().is_some_and(|births| !births.is_empty()) || !emitter.bursts.is_empty() {
				return false;
			}
			if let Some(referent) = emitter.referent {
				if emitter.mount.is_some() && r.forcefield_onset(applied, referent, to) != r.forcefield_onset(applied, referent, from) {
					return false;
				}
				if let Some(timeline) = r.timelines.get(&referent) {
					if emitter.rate > 0.0
						&& (timeline.enabled_at(from) || timeline.enabled_at(to) || timeline.next_enabled_after(from).is_some_and(|next| next <= to + 1e-6))
					{
						return false;
					}
					if timeline.emits.iter().any(|burst| burst.at > from - 1e-6 && burst.at <= to + 1e-6) {
						return false;
					}
				} else if emitter.enabled && emitter.rate > 0.0 {
					return false;
				}
			} else if emitter.enabled && emitter.rate > 0.0 {
				return false;
			}
		}
		for trail in &scene.trails {
			if !trail.points.is_empty() {
				return false;
			}
			let active = r.timelines.get(&trail.referent).map_or(trail.enabled, |timeline| {
				timeline.enabled_at(from) || timeline.enabled_at(to) || timeline.next_enabled_after(from).is_some_and(|next| next <= to + 1e-6)
			});
			if active {
				return false;
			}
		}
		for beam in &scene.beams {
			if beam.texture_speed != 0.0 {
				let active = r.timelines.get(&beam.referent).is_none_or(|timeline| {
					timeline.enabled_at(from) || timeline.enabled_at(to) || timeline.next_enabled_after(from).is_some_and(|next| next <= to + 1e-6)
				});
				if active {
					return false;
				}
			}
		}
		!scene.parts.iter().any(|part| part.forcefield_texture().is_some())
	}

	/// What its history keeps for a resolution made anew ([`super::Scans`]).
	#[doc(hidden)]
	pub fn into_scans(self) -> super::Scans {
		self.resolved.into_scans()
	}

	/// A kept scene also needs the calls a sweep removed from its actions.
	#[doc(hidden)]
	pub fn into_live_scans(mut self, file: &Document) -> LiveScans {
		let mut calls = Vec::new();
		let mut prior = self.resolved.live.as_mut().map(|live| std::mem::take(&mut live.prior)).unwrap_or_default();
		let mut removed = HashMap::new();
		if let Some(through) = self.calls_through {
			let r = &mut self.resolved;
			for (&id, timeline) in &mut r.timelines {
				let moved = r.out_of_world.get_mut(&id);
				let direct = moved.is_none();
				let raw = moved.map_or(timeline, |(raw, _)| raw);
				if (raw.emits.is_empty() && raw.clears.is_empty()) || file.dom.get_by_ref(id).is_none_or(|instance| instance.class != "ParticleEmitter") {
					continue;
				}
				raw.emits.truncate(raw.emits.partition_point(|burst| burst.at <= through));
				raw.clears.truncate(raw.clears.partition_point(|&at| at <= through));
				// A clear removes earlier births. A burst cancelled on its
				// frame still takes an ordinal, but contributes zero particles.
				// Reparenting can defer calls, so preserve raw order there.
				if direct && let Some(&clear) = raw.clears.last() {
					let n = raw.emits.partition_point(|burst| burst.at < clear);
					let n = n + raw.emits[n..].iter().take_while(|burst| burst.at == clear && burst.count == 0).count();
					if n != 0 {
						let (ordinal, particles) = prior.entry(id).or_default();
						*ordinal += n as u64;
						*particles += raw.emits[..n].iter().map(|burst| u64::from(burst.count)).sum::<u64>();
						raw.emits = raw.emits.split_off(n);
						removed.insert(id, n);
					}
					raw.clears = vec![clear];
				}
				if !raw.emits.is_empty() || !raw.clears.is_empty() {
					calls.push((id, std::mem::take(&mut raw.emits), std::mem::take(&mut raw.clears)));
				}
			}
		}
		let through = self.calls_through;
		// The recording still has each instance's last parent, but not when an effect left the world and came back.
		let worlds = self.parents_through.map(|through| {
			let before = |spans: &[(f32, bool)]| spans[..spans.partition_point(|&(at, _)| at <= through)].to_vec();
			(through, self.resolved.out_of_world.iter().map(|(&id, (_, spans))| (id, before(spans))).filter(|(_, spans)| spans.len() > 1).collect())
		});
		let mut scans = self.into_scans();
		for (&(id, _), scan) in &mut scans.scans {
			if let Some(&n) = removed.get(&id) {
				scan.burst_rates = scan.burst_rates.split_off(n.min(scan.burst_rates.len()));
			}
		}
		LiveScans { scans, through, prior, calls, worlds }
	}

	/// Splice by frame, never by count. A retained mixed action may have
	/// replayed some of the prefix. World spans are applied to raw calls once.
	#[doc(hidden)]
	pub fn resume(&mut self, kept: LiveScans, file: &Document) {
		let r = &mut self.resolved;
		r.resume(kept.scans);
		let start = -r.playback.prewarm;
		if let Some((through, worlds)) = kept.worlds {
			self.parents_through = Some(through);
			for (id, mut spans) in worlds {
				let Some(timeline) = r.timelines.get_mut(&id) else { continue };
				// (none here where the parentings left never take it out of the world, or back)
				let (raw, now) = r.out_of_world.entry(id).or_insert_with(|| (timeline.clone(), Vec::new()));
				let (before, after) = now.split_at(now.partition_point(|&(at, _)| at <= through));
				// A parenting that came late for its frame can leave it elsewhere than the removed ones did.
				for (at, inside) in before.last().map(|&(_, inside)| (through, inside)).into_iter().chain(after.iter().copied()) {
					if spans.last().is_some_and(|&(_, last)| last != inside) {
						spans.push((at, inside));
					}
				}
				*now = spans;
				let explosion = file.dom.get_by_ref(id).is_some_and(|instance| instance.class == "Explosion");
				*timeline = out_of_world_timeline(raw, now, explosion, start);
			}
		}
		let Some(through) = kept.through else { return };
		self.calls_through = Some(through);
		if let Some(live) = r.live.as_mut() {
			live.prior = kept.prior;
		}
		for (id, mut emits, mut clears) in kept.calls {
			let Some(timeline) = r.timelines.get_mut(&id) else { continue };
			let raw = r.out_of_world.get_mut(&id).map_or(&mut *timeline, |(raw, _)| raw);
			emits.extend(raw.emits.iter().filter(|burst| burst.at > through).copied());
			clears.extend(raw.clears.iter().copied().filter(|&at| at > through));
			raw.emits = emits;
			raw.clears = clears;
			// (never an Explosion: only ParticleEmitters' calls are kept)
			if let Some((raw, spans)) = r.out_of_world.get(&id) {
				*timeline = out_of_world_timeline(raw, spans, false, start);
			}
		}
	}

	/// Whether it cannot be extended at all (each frame is resolved anew from the whole recording, which then keeps it all).
	#[doc(hidden)]
	pub fn unsupported(&self) -> bool {
		self.unsupported.is_some()
	}

	/// How many of the playback's motion `index`'s keys it took in (None: not that motion yet).
	#[doc(hidden)]
	pub fn keys_taken(&self, index: usize) -> Option<usize> {
		self.keys.get(index).copied()
	}

	/// How many of the playback's actions it took in.
	#[doc(hidden)]
	pub fn actions_taken(&self) -> usize {
		self.actions
	}

	/// A sweep can run between push and grow. Only the drawn grid can be checkpointed.
	#[doc(hidden)]
	pub fn begin_sweep(&mut self, document: &Document, playback: &Playback, cut: f32) -> f32 {
		// A correction between push and grow can still revise an earlier
		// step. Keep that whole frame out of every checkpoint in this sweep.
		let cut = playback.actions[self.actions.min(playback.actions.len())..].iter()
			.fold(cut, |cut, action| cut.min(self.action_frame(action.at)));
		let r = &mut self.resolved;
		if !r.fast && r.live.is_some() {
			let mut needs = Needs::default();
			let mut retain = |id, frame: f32| {
				let oldest = frame - super::live_emitters::NEED_MARGIN;
				for at in std::iter::once(id).chain(r.birth_chain(document, id, frame)) {
					// Moving parent chains and model pivots can involve other
					// supports between births. Keep the conservative floor there.
					if r.changing_mount(at) || document.dom.get_by_ref(at).is_some_and(|instance| props::is_a(instance, "Model") && !props::is_a(instance, "WorldRoot")) {
						needs.all = Some(needs.all.map_or(oldest, |old| old.min(oldest)));
					}
					let first = needs.refs.entry(at).or_insert(oldest);
					*first = first.min(oldest);
					if let Some(track) = r.birth_track(at) {
						let first = needs.tracks.entry(track).or_insert(oldest);
						*first = first.min(oldest);
					}
				}
			};
			for (&id, timeline) in &r.timelines {
				if timeline.emits.is_empty() || document.dom.get_by_ref(id).is_none_or(|instance| instance.class != "ParticleEmitter") {
					continue;
				}
				let clear = timeline.last_clear(r.time).unwrap_or(f32::NEG_INFINITY);
				let first = timeline.emits.partition_point(|burst| burst.at < clear);
				if let Some(burst) = timeline.emits[first..].iter().take_while(|burst| burst.at <= r.time + 1e-6).find(|burst| burst.count != 0) {
					retain(id, burst.at);
				}
			}
			for (&(id, _), scan) in r.scans.lock().iter() {
				if scan.time == r.time && let Some(birth) = scan.live.front() {
					retain(id, birth.frame);
				}
			}
			if let Some(live) = r.live.as_mut() {
				*live.needs.get_mut() = needs;
			}
		}
		cut.min(r.time)
	}

	/// Latest eligible frame. A raw time before the cut can land on a retained frame.
	#[doc(hidden)]
	pub fn last_frame_before(&self, cut: f32) -> Option<f32> {
		let frames = &self.resolved.frames;
		let end = frames.partition_point(|&frame| frame < cut - FORGET_MARGIN);
		frames[..end].last().copied()
	}

	/// A delayed event may require replay. Preserve burst order (even a cleared
	/// burst contributes to stream indices) and the poses read by live births.
	#[doc(hidden)]
	pub fn particle_history<'a>(&'a self, document: &Document, overlay: Option<&FileOverlay>) -> impl Fn(&Action) -> bool + use<'a> {
		let r = &self.resolved;
		let needs = r.live.as_ref().map(|live| live.needs.lock());
		// Subtree actions resolve on the file, including with a single applied document.
		let mut scopes = HashMap::new();
		if let Some(needs) = &needs {
			for (&id, &floor) in &needs.refs {
				let mut at = id;
				while at.is_some() {
					let held = scopes.entry(at).or_insert(f32::INFINITY);
					if *held <= floor {
						break;
					}
					*held = floor;
					at = match overlay {
						Some(overlay) if overlay.in_applied => overlay.file_parent(document, at),
						_ => document.dom.get_by_ref(at).map_or(Ref::none(), |instance| instance.parent()),
					};
				}
			}
		}
		let oldest = needs.as_ref().and_then(|needs| needs.refs.values().copied().chain(needs.all).reduce(f32::min));
		let last = oldest.and_then(|at| self.last_frame_before(at)).unwrap_or(f32::NEG_INFINITY);
		move |action: &Action| {
			let call = action.emit.is_some() || action.clear;
			let targets = || self.paths.found.get(&action.target);
			if call && !self.pending.is_empty() && targets().is_some_and(|ids| ids.iter().any(|id| {
				// Keep the previous group while its next burst is queued.
				// Older groups are already represented by the timeline.
				let Some(timeline) = r.timelines.get(id) else { return false };
				if timeline.emits.last().is_none_or(|burst| burst.at <= r.time) {
					return false;
				}
				let end = timeline.clears.partition_point(|&at| at <= r.time);
				end < 2 || self.action_frame(action.at) >= timeline.clears[end - 2]
			})) {
				return true;
			}
			if oldest.is_none() || action.at - 1e-5 <= last {
				return false;
			}
			if action.parent.is_some() {
				return true;
			}
			let effect = call || action.enabled.is_some() || action.time_scale.is_some();
			if !effect && !action.set.keys().any(|name| birth_property(name)) {
				return false;
			}
			targets().is_none_or(|ids| ids.iter().any(|&id| {
				let scope = if effect || action.class.is_some() { scopes.get(&id).copied().unwrap_or(f32::INFINITY) } else { f32::INFINITY };
				let floor = needs.as_ref().map_or(scope, |needs| needs.floor(scope, None, Some(id)));
				floor < f32::INFINITY && self.last_frame_before(floor).is_none_or(|at| action.at - 1e-5 > at)
			}))
		}
	}

	/// The playback's motion `index` forgot its first `count` keys ([`crate::scene::live::Live::forget_before`]): its tracks
	/// forget theirs before `cut` too ([`forget_track`]). Returns the tracks' keys forgotten.
	#[doc(hidden)]
	pub fn forget_motion(&mut self, index: usize, count: usize, cut: f32, eager: bool) -> usize {
		if let Some(taken) = self.keys.get_mut(index) {
			*taken -= count.min(*taken);
		}
		let Some(tracks) = self.resolved.motion_tracks.get(index).cloned() else {
			return 0;
		};
		let needs = self.resolved.live.as_ref().map(|live| live.needs.lock());
		let floor = |track: usize| needs.as_ref().map_or(cut, |needs| needs.floor(cut, Some(track), Some(self.resolved.tracks[track].referent)));
		let floors: Vec<(usize, f32)> = tracks.map(|track| (track, floor(track))).collect();
		drop(needs);
		floors.into_iter().map(|(track, floor)| forget_track(&mut self.resolved.tracks[track], floor, eager)).sum()
	}

	/// How far back the playback's motion `index` is read ([`Needs`]): `cut`, or its tracks' oldest live birth.
	#[doc(hidden)]
	pub fn motion_floor(&self, index: usize, cut: f32) -> f32 {
		let (Some(live), Some(tracks)) = (self.resolved.live.as_ref(), self.resolved.motion_tracks.get(index)) else {
			return cut;
		};
		let needs = live.needs.lock();
		tracks.clone().map(|track| needs.floor(cut, Some(track), Some(self.resolved.tracks[track].referent))).fold(cut, f32::min)
	}

	/// The keys its tracks hold, and the states and events its channels hold (tests).
	#[doc(hidden)]
	pub fn held(&self) -> [usize; 3] {
		let r = &self.resolved;
		[r.tracks.iter().map(|track| track.keys.len()).sum(), r.channels.iter().map(|channel| channel.states.len()).sum(), r.channels.iter().map(|channel| channel.events.len()).sum()]
	}

	/// How many channels it holds.
	#[doc(hidden)]
	pub fn channel_count(&self) -> usize {
		self.resolved.channels.len()
	}

	#[doc(hidden)]
	pub fn action_frame(&self, at: f32) -> f32 {
		quantize(&self.resolved.grid, at)
	}

	/// An offset between frames belongs to the next grid frame. A raw timestamp before
	/// the cut can still be waiting for a frame outside the checkpoint.
	#[doc(hidden)]
	pub fn offset_before_cut(&self, at: f32, cut: f32) -> bool {
		let frame = self.action_frame(at);
		frame < cut - FORGET_MARGIN && frame + 1e-6 < self.resolved.time
	}

	/// Compact the scroll independently of extraction. A beam can spend the entire window
	/// without an endpoint, including before its first draw. Keep the latest frame revisable.
	fn checkpoint_beam(&mut self, document: &Document, referent: Ref, cut: f32) {
		let r = &mut self.resolved;
		let Some(instance) = document.dom.get_by_ref(referent).filter(|instance| instance.class == "Beam") else { return };
		let end = r.frames.partition_point(|&frame| frame < cut - FORGET_MARGIN && frame + 1e-6 < r.time);
		if end == 0 || r.beam_prefixes.get(&referent).is_some_and(|scan| scan.index >= end) {
			return;
		}
		// In single-document mode these may be the applied values. A channel supplies its
		// own file value before its first event, so the fallback matters only without one.
		let speed = props::f32(instance, "TextureSpeed", 1.0);
		let textured = props::content(instance, &["TextureContent", "Texture"]).is_some();
		let (prefix, _) = r.scan_beam(referent, speed, textured, None, &r.frames[..end], r.frames[end - 1]);
		r.beam_prefixes.insert(referent, prefix);
	}

	/// A rebuild can lose offsets and switch events with the actions, even when no channel was cut.
	#[doc(hidden)]
	pub fn checkpoint_beams<'a>(&mut self, document: &Document, overlay: Option<&FileOverlay>, dropped: impl Iterator<Item = &'a Action>, cut: f32) -> bool {
		let mut scopes = HashSet::new();
		let mut parents = false;
		for action in dropped {
			parents |= action.parent.is_some();
			let subtree = action.texture_offset.is_some() || action.enabled.is_some();
			if subtree || action.set.keys().any(|name| matches!(name.as_str(), "TextureSpeed" | "Texture" | "TextureContent" | "Enabled")) {
				scopes.insert((action.target.as_str(), action.class.as_deref(), subtree || action.class.is_some()));
			}
		}
		let mut beams = HashSet::new();
		// A moved ancestor can have acquired children through earlier parent actions.
		// Only effects with a parent track in their line can have changed world membership.
		if parents {
			beams.extend(self.world.keys().copied());
		}
		let mut stack = Vec::new();
		for (path, class, subtree) in scopes {
			// StateEvents::add already resolved these paths on the file, before any overlay.
			if path.trim().is_empty() {
				stack.extend_from_slice(&document.roots);
			} else if let Some(targets) = self.paths.found.get(path) {
				stack.extend_from_slice(targets);
			} else {
				// Retain the actions if a target is ever evicted from the file's path cache.
				return false;
			}
			while let Some(referent) = stack.pop() {
				let Some(instance) = document.dom.get_by_ref(referent) else { continue };
				if instance.class == "Beam" && class.is_none_or(|class| props::is_a(instance, class)) {
					beams.insert(referent);
				}
				if subtree {
					let children = match overlay {
						Some(overlay) if overlay.in_applied => overlay.file_children(document, referent),
						_ => instance.children(),
					};
					stack.extend_from_slice(children);
				}
			}
		}
		for referent in beams {
			self.checkpoint_beam(document, referent, cut);
		}
		true
	}

	#[doc(hidden)]
	pub fn beam_prefix_count(&self) -> usize {
		self.resolved.beam_prefixes.len()
	}

	/// Channel `index` forgets its states before `cut` ([`forget_channel`]). Returns the states forgotten.
	#[doc(hidden)]
	pub fn forget_channel(&mut self, document: &Document, index: usize, cut: f32, eager: bool) -> usize {
		let floor = match (self.resolved.live.as_ref(), self.resolved.channels.get(index)) {
			(Some(live), Some(channel)) if self.resolved.fast || birth_property(channel.property) => live.needs.lock().floor(cut, None, Some(channel.referent)),
			_ => cut,
		};
		let Some(channel) = self.resolved.channels.get(index) else { return 0 };
		let Some((forgotten, through)) = channel_cut(channel, floor, eager) else { return 0 };
		if matches!(channel.property, "TextureSpeed" | "TextureContent") {
			self.checkpoint_beam(document, channel.referent, floor);
		}
		forget_channel(&mut self.resolved.channels[index], forgotten, through, eager)
	}

	/// The playback's actions were kept as `kept` says (by their index before; [`crate::scene::live::Live::forget_before`]): the
	/// actions it took in and those that reach under their targets are counted and named as they are now.
	/// `calls` and `parents`: the frame the sweep went through, where it took emits or clears, and parentings.
	#[doc(hidden)]
	pub fn forgot_actions(&mut self, kept: &[bool], calls: Option<f32>, parents: Option<f32>) {
		for (through, at) in [(&mut self.calls_through, calls), (&mut self.parents_through, parents)] {
			if let Some(at) = at {
				*through = Some(through.map_or(at, |old| old.max(at)));
			}
		}
		let mut now = Vec::with_capacity(kept.len());
		let mut next = 0usize;
		for &keep in kept {
			now.push(keep.then_some(next));
			next += usize::from(keep);
		}
		let taken = self.actions.min(kept.len());
		self.actions = kept[..taken].iter().filter(|&&keep| keep).count() + (self.actions - taken);
		self.reaching.retain(|_, indices| {
			indices.retain_mut(|index| match now.get(*index).copied().flatten() {
				Some(moved) => {
					*index = moved;
					true
				}
				None => false,
			});
			!indices.is_empty()
		});
	}

	/// Notes an action the resolution holds: what it reaches, what it needs.
	fn note(&mut self, file: &Document, paths: &Paths<'_>, index: usize, action: &Action) -> Result<()> {
		if action.force {
			self.unsupported = Some("forced switches");
		}
		if matches!(action.emit, Some(Emit::Mode(_))) {
			self.unsupported = Some("emits by attributes");
		}
		let wild = |path: &str| path.trim().is_empty() || path.contains('*');
		if wild(&action.target) || action.parent.as_deref().is_some_and(|path| path.contains('*')) || action.set.values().any(|value| value.as_str().is_some_and(|text| text.contains('*'))) {
			self.wildcards = true;
		}
		let effect = action.enabled.is_some() || action.time_scale.is_some() || action.emit.is_some() || action.texture_offset.is_some() || action.clear;
		let reaches = effect || (action.class.is_some() && (!action.set.is_empty() || action.parent.is_some()));
		if reaches || action.emit.is_some() {
			let targets = paths.get(&action.target)?;
			if reaches {
				for &target in &targets {
					self.reaching.entry(target).or_default().push(index);
				}
			}
			if action.emit.is_some() {
				for &target in &targets {
					for referent in descendants(file, target) {
						if file.dom.get_by_ref(referent).is_some_and(|instance| instance.class == "Explosion" && action.class.as_deref().is_none_or(|class| props::is_a(instance, class))) {
							self.emitted.insert(referent);
						}
					}
				}
			}
		}
		let at = quantize(&self.resolved.grid, action.at);
		self.last_action = self.last_action.max(at);
		if at > self.resolved.time && (effect || action.parent.is_some() || action.set.contains_key("Enabled") || action.set.contains_key("TimeScale")) {
			self.pending.push((at, Pending::Resolve));
		}
		Ok(())
	}

	/// Notes whether an effect has an instance the playback parents in its file's line, and if so whether it is in the
	/// world now.
	fn note_world(&mut self, file: &Document, referent: Ref) {
		let r = &self.resolved;
		let mut current = referent;
		let mut touched = false;
		while current.is_some() {
			if r.parent_by_ref.contains_key(&current) {
				touched = true;
				break;
			}
			current = file.dom.get_by_ref(current).map_or(Ref::none(), |instance| instance.parent());
		}
		if !touched {
			return;
		}
		let inside = match r.out_of_world.get(&referent) {
			Some((_, spans)) => spans.last().is_some_and(|&(_, inside)| inside),
			None => in_world(file, &r.parents, &r.parent_by_ref, referent, -r.playback.prewarm),
		};
		self.world.insert(referent, inside);
	}

	/// Finds what the tracks move in the file's document, as [`Resolved::apply_state`] does for each moment.
	fn find_movers(&mut self, file: &Document) {
		let r = &mut self.resolved;
		r.moving.get_mut().clear();
		r.moving_base.clear();
		let mut movers = Movers::default();
		if !r.tracks.is_empty() {
			for instance in file.dom.descendants() {
				movers.add(r, file, instance);
			}
		}
		r.moving_base = std::mem::take(r.moving.get_mut());
		let list = &movers.list;
		self.mover_index = list.iter().enumerate().map(|(index, mover)| (mover_ref(*mover), index)).collect();
		self.track_movers = vec![Vec::new(); r.tracks.len()];
		self.attachments = None;
		self.mover_cache.clear();
		self.mover_cache.reserve(list.len());
		for (index, &mover) in list.iter().enumerate() {
			let entry = match mover {
				Mover::Part(referent, track) => {
					self.track_movers[track].push(index);
					let rest = file.dom.get_by_ref(referent).and_then(|instance| props::cframe(instance, "CFrame"));
					let is_self = r.tracks[track].referent == referent;
					let has_override = r.channel_by_key.contains_key(&(referent, "CFrame"))
						|| self.alias_of.contains_key(&(referent, "CFrame"))
						|| r.ref_by_key.contains_key(&(referent, "CFrame"));
					MoverCache { rest, is_self, has_override }
				}
				Mover::Model(referent, track) => {
					self.track_movers[track].push(index);
					let rest = file.dom.get_by_ref(referent).and_then(|instance| props::cframe(instance, "WorldPivotData"));
					let is_self = r.tracks[track].referent == referent;
					let has_override = r.channel_by_key.contains_key(&(referent, "WorldPivotData"))
						|| self.alias_of.contains_key(&(referent, "WorldPivotData"))
						|| r.ref_by_key.contains_key(&(referent, "WorldPivotData"));
					MoverCache { rest, is_self, has_override }
				}
			};
			self.mover_cache.push(entry);
		}
		r.movers = std::sync::OnceLock::from(movers);
	}

	/// Extends the resolution by what the playback gained since the last take: its new frames, camera keys, actions and
	/// motion keys (`touched_motion`: indices of existing `playback.motion` entries that gained keys or changed `physics_from`),
	/// and the instances `file` gained (`grafted`: each new subtree's top) and the references it was given
	/// (`file_refs`). When it cannot, [`Grown::anew`] says why, and it is to be made anew.
	#[doc(hidden)]
	pub fn grow(&mut self, playback: &Playback, file: &Document, grafted: &[Ref], file_refs: &[(Ref, &'static str)], touched_motion: &[usize]) -> Result<Grown> {
		let mut grown = Grown::default();
		if let Some(reason) = self.unsupported {
			grown.anew = Some(reason);
			return Ok(grown);
		}
		if !playback.tweens.is_empty() {
			grown.anew = Some("tweens");
			return Ok(grown);
		}
		let start = -self.resolved.playback.prewarm;
		let prev_time = self.resolved.time;
		// the frames, in order
		let frames = playback.frames.as_deref().unwrap_or(&[]);
		if frames.len() < self.frames {
			grown.anew = Some("fewer frames");
			return Ok(grown);
		}
		{
			let r = &mut self.resolved;
			// With no recorded frame, time zero was provisional. Even an
			// action at zero must move onto the first positive frame.
			if r.grid.is_empty() && self.actions != 0 && !frames.is_empty() {
				grown.anew = Some("first frame after actions on an empty grid");
				return Ok(grown);
			}
			// A rewind can leave later frames on the sorted grid but outside the drawn prefix.
			// Resolve once more to bring those frames back before taking new incremental steps.
			let mut previous = r.grid.last().copied().unwrap_or(0.0).max(0.0);
			if r.frames.len() != r.grid.len() || r.grid.len() < self.frames {
				grown.anew = Some("frames beyond the last draw");
				return Ok(grown);
			}
			for &frame in &frames[self.frames..] {
				if !frame.is_finite() || frame < previous {
					grown.anew = Some("a frame out of order");
					return Ok(grown);
				}
				previous = frame;
			}
			r.grid.extend_from_slice(&frames[self.frames..]);
			r.frames.extend_from_slice(&frames[self.frames..]);
			if let Some(kept) = r.playback.frames.as_mut() {
				kept.extend_from_slice(&frames[self.frames..]);
			}
			self.frames = frames.len();
			r.time = frames.last().copied().unwrap_or(0.0);
			let new_viewer = &playback.viewer[self.viewer.min(playback.viewer.len())..];
			r.playback.viewer.extend_from_slice(new_viewer);
			if let Some(extra) = r.live.as_mut() {
				extra.prepared_viewer.extend(new_viewer.iter().map(PreparedViewer::of));
			}
			self.viewer = playback.viewer.len();
		}
		let new_actions = &playback.actions[self.actions.min(playback.actions.len())..];
		let grid_end = self.resolved.grid.last().copied().unwrap_or(f32::NEG_INFINITY);
		// the actions before the last one, or parenting at the last parenting's frame: each taken up only when it parents
		// what came in this take ([`parents_only`]), else why the take is made anew
		let mut early: Vec<(usize, &'static str)> = Vec::new();
		// A graft or completed file reference changes the file baseline, even before the first timed set.
		let mut written_from = if !grafted.is_empty() || file_refs.iter().any(|&(_, name)| name == "PrimaryPart") {
			f32::NEG_INFINITY
		} else {
			f32::INFINITY
		};
		// Exact-frame sets only need settling, even on a take with no new actions.
		// Re-quantizing can coalesce writes in a different order. Parenting and
		// effects also need their spans and step clocks worked out again.
		let ahead = |at: f32| at - 1e-5 > grid_end;
		while self.pending.last().is_some_and(|&(at, _)| !ahead(at)) {
			let (at, pending) = self.pending.pop().unwrap();
			let exact = quantize(&self.resolved.grid, at) == at;
			let property = match pending {
				Pending::Channel(i) if exact => {
					grown.channels.push(i);
					self.resolved.channels[i].property
				}
				Pending::Reference(i) if exact => {
					grown.refs.push(i);
					self.resolved.refs[i].1
				}
				_ => {
					grown.anew = Some("a frame reached an earlier take's action");
					return Ok(grown);
				}
			};
			if changes_place(property) {
				written_from = written_from.min(at);
			}
		}
		for (offset, action) in new_actions.iter().enumerate() {
			// (an action ahead of the frames: the frame it waits for is not known yet)
			if ahead(action.at) {
				grown.anew = Some("an action ahead of its frame");
				return Ok(grown);
			}
			let at = quantize(&self.resolved.grid, action.at);
			if action.parent.is_some() || action.set.keys().any(|name| changes_place(name)) {
				written_from = written_from.min(at);
			}
			if at < self.last_action {
				early.push((offset, "an action before the last"));
			} else if action.parent.is_some() && at <= self.last_parent {
				early.push((offset, "a parenting at the last one's frame"));
			}
		}
		if let Some(extra) = self.resolved.live.as_mut() {
			extra.track_from.clear();
			extra.touched.clear();
		}
		let channels_before = self.resolved.channels.len();
		let mut paths = Paths::with(file, std::mem::take(&mut self.paths));
		let result = self.grow_with(playback, file, &mut paths, new_actions, prev_time, &early, grafted, file_refs, touched_motion, start, &mut grown);
		self.paths = paths.into_cache();
		result?;
		if grown.anew.is_some() {
			return Ok(grown);
		}
		let r = &mut self.resolved;
		if r.time != prev_time {
			let prev_unsettled = std::mem::take(&mut self.unsettled_tracks);
			for track_idx in prev_unsettled {
				grown.settle_tracks.push(track_idx);
				if r.tracks.get(track_idx).and_then(|t| t.keys.last()).is_some_and(|k| k.0 >= r.time) {
					self.unsettled_tracks.push(track_idx);
				}
			}
		}
		for &track_idx in &grown.tracks {
			if r.tracks.get(track_idx).and_then(|t| t.keys.last()).is_some_and(|k| k.0 >= r.time) {
				self.unsettled_tracks.push(track_idx);
			}
		}
		if self.unsettled_tracks.len() > 1 {
			self.unsettled_tracks.sort_unstable();
			self.unsettled_tracks.dedup();
		}
		if let Some(extra) = r.live.as_mut() {
			extra.take += 1;
			extra.written_from = written_from;
			extra.motion_from = extra.track_from.values().copied().fold(f32::INFINITY, f32::min);
			extra.structure = !grown.parents.is_empty() || !grown.grafted.is_empty() || grown.movers || grown.new_movers > 0;
			extra.channels.clone_from(&grown.channels);
			extra.new_channels = grown.channels.iter().any(|&index| index >= channels_before);
			if !grown.parents.is_empty() {
				let _ = r.birth_children.take();
			}
			if extra.structure || grown.channels.iter().any(|&index| index >= channels_before && matches!(r.channels[index].property, "CFrame" | "Size")) {
				r.birth_boxes.get_mut().clear();
			}
			extra.places = extra.structure
				|| grown.refs.iter().any(|&index| matches!(r.refs[index].1, "PrimaryPart" | "Attachment0" | "Attachment1"))
				|| grown.file_refs.iter().any(|&(_, name)| matches!(name, "PrimaryPart" | "Attachment0" | "Attachment1"));
			extra.place_refs.clear();
			for &index in &grown.channels {
				let referent = r.channels[index].referent;
				if index >= channels_before || file.dom.get_by_ref(referent).is_none_or(|instance| props::is_a(instance, "Attachment")) {
					extra.place_refs.push(referent);
				}
			}
		}
		let r = &mut self.resolved;
		r.playback.events = !playback.actions.is_empty();
		if let Some(latest) = new_actions.iter().map(|action| action.at + 10.0).reduce(f32::max) {
			r.playback.events_latest = Some(r.playback.events_latest.map_or(latest, |kept| kept.max(latest)));
		}
		r.latest = r.playback.latest(r.time);
		self.actions = playback.actions.len();
		Ok(grown)
	}

	#[allow(clippy::too_many_arguments)]
	fn grow_with(
		&mut self,
		playback: &Playback,
		file: &Document,
		paths: &mut Paths<'_>,
		new_actions: &[Action],
		prev_time: f32,
		early: &[(usize, &'static str)],
		grafted: &[Ref],
		file_refs: &[(Ref, &'static str)],
		touched_motion: &[usize],
		start: f32,
		grown: &mut Grown,
	) -> Result<()> {
		if !grafted.is_empty() {
			self.graft(playback, file, paths, grafted, start, grown)?;
			if grown.anew.is_some() {
				return Ok(());
			}
		}
		if !early.is_empty() {
			let came: HashSet<Ref> = grown.grafted.iter().flat_map(|&top| descendants(file, top)).collect();
			for &(offset, reason) in early {
				let action = &new_actions[offset];
				if !parents_only(action) || !paths.get(&action.target)?.iter().all(|target| came.contains(target)) {
					grown.anew = Some(reason);
					return Ok(());
				}
			}
		}
		for &(referent, property) in file_refs {
			if let Some(&index) = self.resolved.ref_by_key.get(&(referent, property)) {
				self.resolved.named[index] = file.dom.get_by_ref(referent).and_then(|instance| props::reference(instance, property)).unwrap_or(Ref::none());
			}
			grown.file_refs.push((referent, property));
		}
		// the actions' events
		let mut lens: HashMap<Ref, [usize; 6]> = HashMap::new();
		{
			let r = &mut self.resolved;
			let mut sink = TimelineSink { timelines: &mut r.timelines, raw: Some(&mut r.out_of_world), touched: Some(&mut lens), bursts: Default::default() };
			for action in new_actions {
				effect_events(action, file, paths, &r.grid, &mut sink, None)?;
			}
		}
		let old_parents = self.resolved.parents.len();
		let old_refs = self.resolved.refs.len();
		let old_channels = self.resolved.channels.len();
		let mut touched = StateTouched::default();
		{
			let r = &mut self.resolved;
			let mut state = StateEvents {
				channels: std::mem::take(&mut r.channels),
				known: std::mem::take(&mut r.channel_by_key),
				parents: std::mem::take(&mut r.parents),
				parent_by_ref: std::mem::take(&mut r.parent_by_ref),
				refs: std::mem::take(&mut r.refs),
				ref_by_key: std::mem::take(&mut r.ref_by_key),
			};
			let mut result = Ok(());
			for action in new_actions {
				result = state.add(action, file, paths, &r.grid, None, Some(&mut touched));
				if result.is_err() {
					break;
				}
			}
			let StateEvents { channels, known, parents, parent_by_ref, refs, ref_by_key } = state;
			(r.channels, r.channel_by_key, r.parents, r.parent_by_ref, r.refs) = (channels, known, parents, parent_by_ref, refs);
			r.ref_by_key = ref_by_key;
			result?;
		}
		let first = self.actions.min(playback.actions.len());
		for (offset, action) in new_actions.iter().enumerate() {
			self.note(file, paths, first + offset, action)?;
		}
		// an Explosion that went off at 0 for want of an emit and now has one
		if lens.keys().any(|referent| self.explosions_at_start.contains(referent) && self.emitted.contains(referent)) {
			grown.anew = Some("an Explosion's first emit");
			return Ok(());
		}
		// Inspect the new events before merging. The final speed can equal the old one even
		// when the first event in this take changes an already integrated step.
		let mut revised: HashMap<Ref, f32> = HashMap::new();
		let mut revise = |referent, at: f32| {
			if at <= prev_time + 1e-6 && file.dom.get_by_ref(referent).is_some_and(|instance| instance.class == "Beam") {
				let first = revised.entry(referent).or_insert(at);
				*first = first.min(at);
			}
		};
		for (&referent, lens) in &lens {
			let r = &self.resolved;
			if let Some(raw) = r.out_of_world.get(&referent).map(|(raw, _)| raw).or_else(|| r.timelines.get(&referent)) {
				for &(at, _) in &raw.enabled[lens[0]..] {
					revise(referent, at);
				}
				for &(at, _) in &raw.offsets[lens[5]..] {
					revise(referent, at);
				}
			}
			self.settle_timeline(file, referent, Some(*lens), start);
		}
		// the channels given events: their states on from the last
		let mut channels = touched.channels;
		channels.extend(old_channels..self.resolved.channels.len());
		channels.sort_unstable();
		channels.dedup();
		let fast = self.resolved.fast;
		for &index in &channels {
			let channel = &mut self.resolved.channels[index];
			if let Some(alias) = channel.alias {
				self.alias_of.insert((channel.referent, alias), index);
			}
			if matches!(channel.property, "TextureSpeed" | "TextureContent") {
				for &(at, _) in &channel.events[channel.done..] {
					revise(channel.referent, at);
				}
			}
			extend(channel, &self.resolved.grid, fast);
		}
		grown.channels.extend(channels);
		// parentings and references, in time order (stably, as resolving sorts them)
		let mut parents = touched.parents;
		parents.sort_unstable();
		parents.dedup();
		for &index in &parents {
			self.resolved.parents[index].1.sort_by(|a, b| a.0.total_cmp(&b.0));
		}
		for index in old_parents..self.resolved.parents.len() {
			let referent = self.resolved.parents[index].0;
			self.resolved.homes.push(file.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent()));
			self.targets.push(file.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent()));
		}
		let mut refs = touched.refs;
		refs.sort_unstable();
		refs.dedup();
		for &index in &refs {
			self.resolved.refs[index].2.sort_by(|a, b| a.0.total_cmp(&b.0));
		}
		for index in old_refs..self.resolved.refs.len() {
			let (referent, property, _) = self.resolved.refs[index];
			self.resolved.named.push(file.dom.get_by_ref(referent).and_then(|instance| props::reference(instance, property)).unwrap_or(Ref::none()));
		}
		grown.refs.extend(refs);
		// what the new parentings take out of the world and back
		if !parents.is_empty() {
			self.parented(file, &parents, old_parents, start, !early.is_empty(), &mut revise);
			grown.parents.extend(parents);
		}
		if !revised.is_empty() {
			if let Some(live) = self.resolved.live.as_mut() {
				live.emitters.get_mut().revise_beams(&revised);
			}
			let parked = self.resolved.beams.get_mut();
			for (referent, at) in revised {
				if parked.get(&referent).is_some_and(|scan| at <= scan.time + 1e-6) {
					parked.remove(&referent);
				}
			}
		}
		// the motion's new keys and new moving targets
		self.motion(playback, file, paths, touched_motion, grown)?;
		if grown.movers {
			self.find_movers(file);
		}
		Ok(())
	}

	/// An effect's timeline after it was given events (`lens`: its lists' lengths before; None: made anew): the new ones
	/// in time order after the old ones, as resolving sorts them, and taken out of the world where the playback takes it.
	fn settle_timeline(&mut self, file: &Document, referent: Ref, lens: Option<[usize; 6]>, start: f32) {
		let r = &mut self.resolved;
		let explosion = file.dom.get_by_ref(referent).is_some_and(|instance| instance.class == "Explosion");
		match r.out_of_world.get_mut(&referent) {
			Some((raw, spans)) => {
				if let Some(lens) = lens {
					merge(raw, lens);
				}
				let timeline = out_of_world_timeline(raw, spans, explosion, start);
				r.timelines.insert(referent, timeline);
			}
			None => {
				if let Some(timeline) = r.timelines.get_mut(&referent) {
					match lens {
						Some(lens) => {
							let scales = timeline.time_scale.len() != lens[1] || timeline.spawn_scale.len() != lens[2];
							merge(timeline, lens);
							if scales {
								*timeline = std::mem::take(timeline).with_curves(start);
							}
						}
						None => *timeline = std::mem::take(timeline).sorted(start),
					}
				}
			}
		}
		if let Some(extra) = r.live.as_mut() {
			extra.bump(referent);
		}
	}

	/// What the take's parentings (`parents`, by index; those from `old` on new) take out of the world and back: each
	/// effect with one in its line is looked at the take's parenting moments, and its timeline worked out again when it
	/// came in or went out ([`world_spans`]). `early`: some of them came before the last parenting's frame (of what came
	/// in this take, [`parents_only`]): the effects under the new ones are looked at every parenting moment, as resolving
	/// looks at them.
	fn parented(&mut self, file: &Document, parents: &[usize], old: usize, start: f32, early: bool, revise: &mut impl FnMut(Ref, f32)) {
		// the effects under what the playback parents for the first time
		let mut whole: Vec<Ref> = Vec::new();
		for index in old..self.resolved.parents.len() {
			let referent = self.resolved.parents[index].0;
			let effects: Vec<Ref> = descendants(file, referent)
				.into_iter()
				.filter(|effect| (early || !self.world.contains_key(effect)) && self.resolved.timelines.contains_key(effect) && file.dom.get_by_ref(*effect).is_some_and(|instance| world_runs(instance.class.as_str())))
				.collect();
			super::keep_emitter_seeds(file, &self.resolved.parent_by_ref, effects.iter().copied(), &mut self.resolved.emitter_seeds);
			for effect in effects {
				if early {
					whole.push(effect);
					continue;
				}
				// (in the world as at the start until now: nothing in its line was parented before)
				let inside = in_world(file, &self.resolved.parents, &self.resolved.parent_by_ref, effect, start);
				self.world.insert(effect, inside);
			}
		}
		let mut times: Vec<f32> = parents.iter().flat_map(|&index| self.resolved.parents[index].1.iter().map(|&(at, _)| at)).filter(|&at| at > self.last_parent && at > start).collect();
		times.sort_by(f32::total_cmp);
		times.dedup();
		let mut changed: Vec<(Ref, Vec<(f32, bool)>)> = Vec::new();
		{
			let r = &self.resolved;
			for (&effect, &inside) in &self.world {
				let mut now = inside;
				let mut changes = Vec::new();
				for &time in &times {
					let at = in_world(file, &r.parents, &r.parent_by_ref, effect, time);
					if at != now {
						changes.push((time, at));
						now = at;
					}
				}
				if !changes.is_empty() {
					changed.push((effect, changes));
				}
			}
		}
		if let Some(&last) = times.last() {
			self.last_parent = self.last_parent.max(last);
		}
		for (effect, changes) in changed {
			revise(effect, changes[0].0);
			self.world.insert(effect, changes.last().is_some_and(|&(_, inside)| inside));
			let r = &mut self.resolved;
			match r.out_of_world.get_mut(&effect) {
				Some((_, spans)) => spans.extend(changes),
				None => {
					let raw = r.timelines.get(&effect).cloned().unwrap_or_default();
					let first = in_world(file, &r.parents, &r.parent_by_ref, effect, start);
					let mut spans = vec![(start, first)];
					spans.extend(changes);
					r.out_of_world.insert(effect, (raw, spans));
				}
			}
			self.settle_timeline(file, effect, None, start);
		}
		// (each effect under a new parenting, its spans from the start as resolving finds them: [`world_spans`] of the same
		// parentings)
		let mut seen: HashSet<Ref> = HashSet::new();
		whole.retain(|&effect| seen.insert(effect));
		for effect in whole {
			revise(effect, start);
			let r = &mut self.resolved;
			let raw = match r.out_of_world.remove(&effect) {
				Some((raw, _)) => raw,
				None => r.timelines.get(&effect).cloned().unwrap_or_default(),
			};
			match world_spans(file, &r.parents, start, std::iter::once(effect)).pop() {
				Some((_, spans)) => {
					self.world.insert(effect, spans.last().is_some_and(|&(_, inside)| inside));
					r.out_of_world.insert(effect, (raw, spans));
				}
				None => {
					let inside = in_world(file, &r.parents, &r.parent_by_ref, effect, start);
					self.world.insert(effect, inside);
					r.timelines.insert(effect, raw);
				}
			}
			self.settle_timeline(file, effect, None, start);
		}
		// each parented instance's parent now
		let r = &self.resolved;
		for &index in parents {
			let (referent, events) = &r.parents[index];
			let target = target_at(file, *referent, events, r.time);
			let home = file.dom.get_by_ref(*referent).map_or(Ref::none(), |instance| instance.parent());
			let before = self.targets[index];
			if before.is_some() && before != home
				&& let Some(moved) = self.moved_in.get_mut(&before)
			{
				moved.remove(&index);
			}
			if target.is_some() && target != home {
				self.moved_in.entry(target).or_default().insert(index, *referent);
			}
			self.targets[index] = target;
		}
	}

	/// The motion's new keys (for `touched_motion` existing entries only, O(dirty) instead of scanning all tracks),
	/// and the tracks of new moving targets.
	fn motion(&mut self, playback: &Playback, file: &Document, paths: &Paths<'_>, touched_motion: &[usize], grown: &mut Grown) -> Result<()> {
		let existing_len = self.keys.len();
		if !touched_motion.is_empty() {
			let mut touched: Vec<usize> = touched_motion.iter().copied().filter(|&index| index < existing_len).collect();
			touched.sort_unstable();
			touched.dedup();
			for index in touched {
				let motion = &playback.motion[index];
				let taken = self.keys[index].min(motion.keys.len());
				let new_keys = &motion.keys[taken..];
				let r = &mut self.resolved;
				for track_index in r.motion_tracks[index].clone() {
					let track = &mut r.tracks[track_index];
					let physics = track.physics_from != motion.physics_from;
					track.physics_from = motion.physics_from;
					if new_keys.is_empty() {
						if physics {
							grown.tracks.push(track_index);
						}
						continue;
					}
					let old = track.keys.len();
					let last = track.keys.last().map(|key| (key.0, key.1));
					for key in new_keys {
						let key = track_key(motion, track.rest, key)?;
						track.keys.push(key);
					}
					let ordered = track.keys[old.saturating_sub(1)..].windows(2).all(|pair| pair[0].0 <= pair[1].0);
					// the moment after which its poses may differ from the ones before: none were before its last key, and
					// a first new key where the last one stood holds it to there
					let from = if !ordered {
						track.keys.sort_by(|a, b| a.0.total_cmp(&b.0));
						f32::NEG_INFINITY
					} else {
						match last {
							Some((at, pose)) if track.keys[old].0 > at && track.keys[old].1 == pose => track.keys[old].0,
							Some((at, _)) => at,
							None => f32::NEG_INFINITY,
						}
					};
					grown.tracks.push(track_index);
					if let Some(extra) = r.live.as_mut() {
						let entry = extra.track_from.entry(track_index).or_insert(from);
						*entry = entry.min(from);
					}
				}
				self.keys[index] = motion.keys.len();
			}
		}
		for motion in &playback.motion[existing_len..] {
			let r = &mut self.resolved;
			let first = r.tracks.len();
			for referent in paths.get(&motion.target)? {
				if let Some(tag) = &motion.tagged
					&& !file.dom.get_by_ref(referent).is_some_and(|instance| crate::scene::follow::has_tag(instance, tag))
				{
					continue;
				}
				let rest = rest_cframe(file, referent).ok_or_else(|| anyhow::anyhow!("playback: {} has no CFrame to move", motion.target))?;
				let mut keys = Vec::new();
				for key in &motion.keys {
					keys.push(track_key(motion, rest, key)?);
				}
				keys.sort_by(|a, b| a.0.total_cmp(&b.0));
				let track_index = r.tracks.len();
				r.tracks.push(Track { referent, rest, keys, physics_from: motion.physics_from });
				r.track_by_ref.entry(referent).or_insert(track_index);
				grown.tracks.push(track_index);
				if let Some(extra) = r.live.as_mut() {
					extra.track_from.insert(track_index, f32::NEG_INFINITY);
				}
			}
			r.motion_tracks.push(first..r.tracks.len());
			self.keys.push(motion.keys.len());
			grown.movers = true;
		}
		Ok(())
	}

	/// Takes in new instances (`tops`: each new subtree's top, already in `file`): their effects' timelines, the
	/// earlier actions that reach under where they came (as resolving the recording anew gives them those actions'
	/// events), what moves them.
	fn graft(&mut self, playback: &Playback, file: &Document, paths: &mut Paths<'_>, tops: &[Ref], start: f32, grown: &mut Grown) -> Result<()> {
		if self.wildcards {
			grown.anew = Some("a new instance where an action names every child");
			return Ok(());
		}
		let mut all: Vec<Ref> = Vec::new();
		for &top in tops {
			let Some(instance) = file.dom.get_by_ref(top) else {
				continue;
			};
			let parent = instance.parent();
			// (a name a sibling has: an earlier path names the new one too)
			if file.dom.get_by_ref(parent).is_some_and(|parent| parent.children().iter().any(|&child| child != top && file.dom.get_by_ref(child).is_some_and(|child| child.name == instance.name))) {
				grown.anew = Some("a new instance named as a sibling");
				return Ok(());
			}
			// (a moving model's pivot from its parts' centre)
			let mut current = parent;
			while let Some(ancestor) = file.dom.get_by_ref(current) {
				if let Some(&track) = self.resolved.track_by_ref.get(&current)
					&& rest_cframe(file, current).is_none_or(|rest| rest != self.resolved.tracks[track].rest)
				{
					grown.anew = Some("new parts in a moving model without a pivot");
					return Ok(());
				}
				current = ancestor.parent();
			}
			paths.add_child(parent, top, &instance.name);
			all.extend(descendants(file, top));
			grown.grafted.push(top);
		}
		let fresh: Vec<Ref> = all.iter().copied().filter(|&referent| file.dom.get_by_ref(referent).and_then(|instance| file_timeline(instance, self.resolved.playback.prewarm)).is_some()).collect();
		super::keep_emitter_seeds(file, &self.resolved.parent_by_ref, fresh.iter().copied(), &mut self.resolved.emitter_seeds);
		for &referent in &fresh {
			if let Some(timeline) = file.dom.get_by_ref(referent).and_then(|instance| file_timeline(instance, self.resolved.playback.prewarm)) {
				self.resolved.timelines.insert(referent, timeline);
			}
		}
		// the earlier actions that reach under the new instances, in their order, each with the new instances under its
		// target
		let mut reach_of: std::collections::BTreeMap<usize, Vec<Ref>> = std::collections::BTreeMap::new();
		for &top in &grown.grafted {
			let under = descendants(file, top);
			let mut current = file.dom.get_by_ref(top).map_or(Ref::none(), |instance| instance.parent());
			while let Some(ancestor) = file.dom.get_by_ref(current) {
				if let Some(reaching) = self.reaching.get(&current) {
					for &index in reaching {
						reach_of.entry(index).or_default().extend(under.iter().copied());
					}
				}
				current = ancestor.parent();
			}
		}
		let old_channels = self.resolved.channels.len();
		let old_parents = self.resolved.parents.len();
		let old_refs = self.resolved.refs.len();
		let mut touched = StateTouched::default();
		for (&index, reach) in &reach_of {
			let action = &playback.actions[index];
			if paths.get(&action.target)?.len() != 1 {
				grown.anew = Some("a new instance under an action of many targets");
				return Ok(());
			}
			let r = &mut self.resolved;
			let mut sink = TimelineSink { timelines: &mut r.timelines, raw: None, touched: None, bursts: Default::default() };
			effect_events(action, file, paths, &r.grid, &mut sink, Some(reach))?;
			let mut state = StateEvents {
				channels: std::mem::take(&mut r.channels),
				known: std::mem::take(&mut r.channel_by_key),
				parents: std::mem::take(&mut r.parents),
				parent_by_ref: std::mem::take(&mut r.parent_by_ref),
				refs: std::mem::take(&mut r.refs),
				ref_by_key: std::mem::take(&mut r.ref_by_key),
			};
			let result = state.add(action, file, paths, &r.grid, Some(reach), Some(&mut touched));
			let StateEvents { channels, known, parents, parent_by_ref, refs, ref_by_key } = state;
			(r.channels, r.channel_by_key, r.parents, r.parent_by_ref, r.refs) = (channels, known, parents, parent_by_ref, refs);
			r.ref_by_key = ref_by_key;
			result?;
		}
		if self.resolved.parents.len() != old_parents || touched.parents.iter().any(|&index| index < old_parents) || self.resolved.refs.len() != old_refs || touched.refs.iter().any(|&index| index < old_refs) {
			// (an earlier action parenting a class's instances, or setting their references: not taken up later)
			grown.anew = Some("a new instance an earlier action parents");
			return Ok(());
		}
		// the new channels' states
		for index in old_channels..self.resolved.channels.len() {
			let channel = &mut self.resolved.channels[index];
			if let Some(alias) = channel.alias {
				self.alias_of.insert((channel.referent, alias), index);
			}
			channel.finalize(&self.resolved.grid);
			if channel.events.last().is_some_and(|(at, _)| *at > self.resolved.time) {
				grown.anew = Some("a new instance under a pending set");
				return Ok(());
			}
			grown.channels.push(index);
		}
		// the new effects: an Explosion nothing emits goes off at 0, then their events in time order, then out of the world
		// where the playback takes their line
		for &referent in &fresh {
			let explosion = file.dom.get_by_ref(referent).is_some_and(|instance| instance.class == "Explosion");
			if let Some(timeline) = self.resolved.timelines.get_mut(&referent) {
				if explosion {
					if timeline.emits.is_empty() {
						timeline.emits.push(Burst::at(quantize(&self.resolved.grid, 0.0), 1));
						self.explosions_at_start.insert(referent);
					} else {
						self.emitted.insert(referent);
					}
				}
				*timeline = std::mem::take(timeline).sorted(start);
			}
			if file.dom.get_by_ref(referent).is_some_and(|instance| world_runs(instance.class.as_str())) {
				let spans = world_spans(file, &self.resolved.parents, start, std::iter::once(referent));
				for (effect, spans) in spans {
					let raw = self.resolved.timelines.get(&effect).cloned().unwrap_or_default();
					self.resolved.out_of_world.insert(effect, (raw, spans));
					self.settle_timeline(file, effect, None, start);
				}
				self.note_world(file, referent);
			}
			if let Some(extra) = self.resolved.live.as_mut() {
				extra.bump(referent);
			}
		}
		// what moves the new instances
		if !self.resolved.tracks.is_empty() {
			let r = &mut self.resolved;
			// (what the last frame's history found is not the file's)
			r.moving.get_mut().clear();
			let mut movers = Movers::default();
			for &referent in &all {
				if let Some(instance) = file.dom.get_by_ref(referent) {
					movers.add(r, file, instance);
				}
			}
			let found = std::mem::take(r.moving.get_mut());
			r.moving_base.extend(found);
			let Movers { list, part_in_track, model_rest, .. } = movers;
			grown.new_movers = list.len();
			if let Some(movers) = r.movers.get_mut() {
				if self.track_movers.len() < r.tracks.len() {
					self.track_movers.resize_with(r.tracks.len(), Vec::new);
				}
				for mover in list {
					let mover_idx = movers.list.len();
					self.mover_index.insert(mover_ref(mover), mover_idx);
					let entry = match mover {
						Mover::Part(referent, track) => {
							self.track_movers[track].push(mover_idx);
							let rest = file.dom.get_by_ref(referent).and_then(|instance| props::cframe(instance, "CFrame"));
							let is_self = r.tracks[track].referent == referent;
							let has_override = r.channel_by_key.contains_key(&(referent, "CFrame"))
								|| self.alias_of.contains_key(&(referent, "CFrame"))
								|| r.ref_by_key.contains_key(&(referent, "CFrame"));
							MoverCache { rest, is_self, has_override }
						}
						Mover::Model(referent, track) => {
							self.track_movers[track].push(mover_idx);
							let rest = file.dom.get_by_ref(referent).and_then(|instance| props::cframe(instance, "WorldPivotData"));
							let is_self = r.tracks[track].referent == referent;
							let has_override = r.channel_by_key.contains_key(&(referent, "WorldPivotData"))
								|| self.alias_of.contains_key(&(referent, "WorldPivotData"))
								|| r.ref_by_key.contains_key(&(referent, "WorldPivotData"));
							MoverCache { rest, is_self, has_override }
						}
					};
					self.mover_cache.push(entry);
					movers.list.push(mover);
				}
				movers.part_in_track.extend(part_in_track);
				movers.model_rest.extend(model_rest);
			}
		}
		Ok(())
	}

	/// Brings `applied` (the document at the last frame's state) to the latest frame's: the instances that came, then
	/// every property, parent and reference the take changed, set as [`Resolved::apply_state`] sets them on the file's
	/// document. What it changed goes in `changes`.
	#[doc(hidden)]
	pub fn apply(&mut self, file: &Document, applied: &mut Document, grown: &Grown, changes: &mut Changes) -> Result<()> {
		self.apply_with(FileView::Dual(file), applied, grown, changes)
	}

	/// Single-document variant of [`LiveState::apply`]: mutates `applied` in place while recording
	/// original file properties and parents in `overlay`.
	#[doc(hidden)]
	pub fn apply_single(&mut self, applied: &mut Document, overlay: &mut FileOverlay, grown: &Grown, changes: &mut Changes) -> Result<()> {
		self.apply_with(FileView::Single(overlay), applied, grown, changes)
	}

	fn apply_with(&mut self, mut file_view: FileView<'_>, applied: &mut Document, grown: &Grown, changes: &mut Changes) -> Result<()> {
		if !grown.parents.is_empty() {
			let document = match &file_view {
				FileView::Dual(file) => *file,
				FileView::Single(_) => &*applied,
			};
			self.resolved.check_parents(document, grown.parents.iter().map(|&index| self.resolved.parents[index].0))?;
		}
		// the new instances, under their parents where they are now
		match &mut file_view {
			FileView::Dual(file) => {
				for &top in &grown.grafted {
					copy_into(file, top, applied);
					changes.came.push(top);
				}
				if !grown.grafted.is_empty() {
					applied.roots = file.roots.clone();
					applied.lighting = file.lighting;
					applied.material_service = file.material_service;
					applied.notes = file.notes.clone();
					let parents: Vec<Ref> = grown.grafted.iter().filter_map(|&top| file.dom.get_by_ref(top).map(|instance| instance.parent())).collect();
					for parent in parents {
						if self.moved_in.get(&parent).is_some_and(|moved| !moved.is_empty()) {
							self.order_with(&file_view, applied, parent, changes);
						}
					}
				}
			}
			FileView::Single(overlay) => {
				for &top in &grown.grafted {
					changes.came.push(top);
				}
				if !grown.grafted.is_empty() {
					let parents: Vec<Ref> = grown.grafted.iter().map(|&top| overlay.file_parent(applied, top)).collect();
					for parent in parents {
						if self.moved_in.get(&parent).is_some_and(|moved| !moved.is_empty()) {
							self.order_with(&file_view, applied, parent, changes);
							if !changes.orders.contains(&parent) {
								changes.orders.push(parent);
							}
						}
					}
				}
			}
		}
		// (Roblox's own GUI is read over the frames so far: anew each frame, as a resolution made anew reads it)
		*self.resolved.chrome.get_mut() = None;
		// Keep `MoverCache::has_override` accurate when any new channel, alias, or ref targets a mover's property.
		if let Some(movers) = self.resolved.movers.get() {
			for &index in &grown.channels {
				let channel = &self.resolved.channels[index];
				if (matches!(channel.property, "CFrame" | "WorldPivotData")
					|| channel.alias.is_some_and(|a| matches!(a, "CFrame" | "WorldPivotData")))
					&& let Some(&mover_idx) = self.mover_index.get(&channel.referent)
				{
					let want = match movers.list[mover_idx] {
						Mover::Part(..) => "CFrame",
						Mover::Model(..) => "WorldPivotData",
					};
					if channel.property == want || channel.alias == Some(want) {
						self.mover_cache[mover_idx].has_override = true;
					}
				}
			}
			for &index in &grown.refs {
				let (referent, property, _) = self.resolved.refs[index];
				if matches!(property, "CFrame" | "WorldPivotData")
					&& let Some(&mover_idx) = self.mover_index.get(&referent)
				{
					let want = match movers.list[mover_idx] {
						Mover::Part(..) => "CFrame",
						Mover::Model(..) => "WorldPivotData",
					};
					if property == want {
						self.mover_cache[mover_idx].has_override = true;
					}
				}
			}
		}
		// Keep `r.moving` clean for `apply_history` (zero lock via `get_mut()`).
		self.resolved.moving.get_mut().clear();
		self.apply_epoch += 1;
		let epoch = self.apply_epoch;
		if self.delta_cache.len() < self.resolved.tracks.len() {
			self.delta_cache.resize(self.resolved.tracks.len(), (0, Affine3A::IDENTITY));
		}
		let cframe_ustr = rbx_dom_weak::ustr("CFrame");
		let pivot_ustr = rbx_dom_weak::ustr("WorldPivotData");
		let mut override_keys: Vec<(Ref, &'static str, Option<Variant>)> = Vec::new();
		if let Some(movers) = self.resolved.movers.get() {
			let r = &self.resolved;
			let time = r.time;
			let mover_cache = &self.mover_cache;
			let delta_cache = &mut self.delta_cache;
			let mut eval_and_apply = |mover_idx: usize, file_view: &mut FileView<'_>| {
				let mover = movers.list[mover_idx];
				let mc = mover_cache[mover_idx];
				let delta_of = |delta_cache: &mut [(u64, Affine3A)], track: usize| -> Affine3A {
					let slot = &mut delta_cache[track];
					if slot.0 != epoch {
						slot.0 = epoch;
						slot.1 = r.tracks[track].delta(time);
					}
					slot.1
				};
				let (referent, prop_str, prop_ustr, val, is_part) = match mover {
					Mover::Part(referent, track) => {
						let Some(rest) = mc.rest else { return };
						let cframe = if mc.is_self { r.tracks[track].pose(time) } else { delta_of(delta_cache, track) * rest };
						(referent, "CFrame", cframe_ustr, Variant::from(crate::scene::build::cframe(cframe)), true)
					}
					Mover::Model(referent, track) => {
						let Some(rest) = mc.rest else { return };
						let pivot = if mc.is_self { r.tracks[track].pose(time) } else { delta_of(delta_cache, track) * rest };
						(referent, "WorldPivotData", pivot_ustr, Variant::OptionalCFrame(Some(crate::scene::build::cframe(pivot))), false)
					}
				};
				if mc.has_override {
					override_keys.push((referent, prop_str, Some(val)));
				} else if is_part {
					if applied.dom.get_by_ref(referent).is_some_and(|instance| instance.properties.get(&prop_ustr) != Some(&val)) {
						applied.keep_seed(referent);
						if let Some(instance) = applied.dom.get_by_ref_mut(referent) {
							if let FileView::Single(overlay) = file_view
								&& !overlay.props.contains_key(&(referent, prop_ustr))
							{
								overlay.record_prop(referent, prop_ustr, instance.properties.get(&prop_ustr).cloned());
							}
							if let Some(slot) = instance.properties.get_mut(&prop_ustr) {
								*slot = val;
							} else {
								instance.properties.insert(prop_ustr, val);
							}
						}
						changes.props.push((referent, prop_ustr));
					}
				} else if let Some(instance) = applied.dom.get_by_ref_mut(referent) {
					let changed = match instance.properties.get_mut(&prop_ustr) {
						Some(slot) if *slot == val => false,
						Some(slot) => {
							if let FileView::Single(overlay) = file_view
								&& !overlay.props.contains_key(&(referent, prop_ustr))
							{
								overlay.record_prop(referent, prop_ustr, Some(slot.clone()));
							}
							*slot = val;
							true
						}
						None => {
							if let FileView::Single(overlay) = file_view
								&& !overlay.props.contains_key(&(referent, prop_ustr))
							{
								overlay.record_prop(referent, prop_ustr, None);
							}
							instance.properties.insert(prop_ustr, val);
							true
						}
					};
					if changed {
						changes.props.push((referent, prop_ustr));
					}
				}
			};
			if grown.movers {
				for mover_idx in 0..movers.list.len() {
					eval_and_apply(mover_idx, &mut file_view);
				}
			} else {
				let first_new = movers.list.len() - grown.new_movers;
				let mut dirty_movers = std::mem::take(&mut self.scratch_dirty_movers);
				dirty_movers.clear();
				for &track in &grown.tracks {
					if let Some(list) = self.track_movers.get(track) {
						dirty_movers.extend_from_slice(list);
					}
				}
				dirty_movers.extend(first_new..movers.list.len());
				dirty_movers.sort_unstable();
				dirty_movers.dedup();
				for &mover_idx in &dirty_movers {
					eval_and_apply(mover_idx, &mut file_view);
				}
				self.scratch_dirty_movers = dirty_movers;
			}
		}
		if !override_keys.is_empty() || !grown.channels.is_empty() || !grown.refs.is_empty() || !grown.file_refs.is_empty() {
			let mut settled: std::collections::HashSet<(Ref, &'static str), foldhash::fast::RandomState> = std::collections::HashSet::default();
			for (referent, property, mover) in override_keys {
				settled.insert((referent, property));
				self.settle(&mut file_view, applied, referent, property, mover, changes)?;
			}
			for &index in &grown.channels {
				let channel = &self.resolved.channels[index];
				let (referent, property, alias) = (channel.referent, channel.property, channel.alias);
				for name in std::iter::once(property).chain(alias) {
					if settled.insert((referent, name)) {
						let mover = self.mover_value(referent, name);
						self.settle(&mut file_view, applied, referent, name, mover, changes)?;
					}
				}
			}
			for &index in &grown.refs {
				let (referent, property, _) = self.resolved.refs[index];
				if settled.insert((referent, property)) {
					self.settle(&mut file_view, applied, referent, property, None, changes)?;
				}
			}
			for &(referent, property) in &grown.file_refs {
				if settled.insert((referent, property)) {
					self.settle(&mut file_view, applied, referent, property, None, changes)?;
				}
				// With one document a completed reference is already in place before settle.
				// Only overlaid properties have a previous applied value to compare against.
				if let FileView::Single(overlay) = &file_view {
					let key = (referent, rbx_dom_weak::ustr(property));
					if !overlay.props.contains_key(&key) {
						changes.props.push(key);
					}
				}
			}
		}
		// the parents, in the order resolving keeps them
		let mut orders: Vec<Ref> = Vec::new();
		for &index in &grown.parents {
			let referent = self.resolved.parents[index].0;
			let target = self.targets[index];
			let home = match &file_view {
				FileView::Dual(file) => file.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent()),
				FileView::Single(overlay) => overlay.file_parent(applied, referent),
			};
			let now = applied.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent());
			// (a parent not in the document leaves it where the file has it)
			let target = if target.is_some() && applied.dom.get_by_ref(target).is_none() { home } else { target };
			if target != now {
				if let FileView::Single(overlay) = &mut file_view {
					overlay.record_reparent(applied, referent, now, target);
				}
				applied.dom.transfer_within(referent, target);
				changes.parents.push((referent, now));
				if target.is_some() {
					orders.push(target);
				}
			}
		}
		orders.sort_unstable_by_key(|parent| format!("{parent:?}"));
		orders.dedup();
		for parent in orders {
			self.order_with(&file_view, applied, parent, changes);
		}
		// Read applied parents, including changes to ancestors, and the final model pivots.
		let r = &self.resolved;
		if !r.tracks.is_empty() {
			let frames = match &mut self.attachments {
				Some(frames) => {
					frames.update(r, applied, grown, changes);
					frames
				}
				None => self.attachments.insert(AttachmentFrames::new(r, applied)),
			};
			for index in 0..frames.order.len() {
				if !frames.dirty[index] {
					continue;
				}
				let (referent, track) = frames.order[index];
				frames.mark(referent);
				frames.dirty[index] = false;
				if let Some(local) = r.attachment_local(applied, referent, track) {
					file_view.write_property(applied, referent, cframe_ustr, Some(local), changes);
				}
			}
		}
		Ok(())
	}

	/// A moving instance's CFrame or pivot as its mover sets it at the latest frame, when it has one.
	fn mover_value(&self, referent: Ref, property: &str) -> Option<Variant> {
		if !matches!(property, "CFrame" | "WorldPivotData") {
			return None;
		}
		let r = &self.resolved;
		let movers = r.movers.get()?;
		let time = r.time;
		let mover_idx = *self.mover_index.get(&referent)?;
		let mover = movers.list[mover_idx];
		let mc = self.mover_cache[mover_idx];
		match mover {
			Mover::Part(of, track) if of == referent && property == "CFrame" => {
				let rest = mc.rest?;
				let moving = &r.tracks[track];
				return Some(crate::scene::build::cframe(if mc.is_self { moving.pose(time) } else { moving.delta(time) * rest }).into());
			}
			Mover::Model(of, track) if of == referent && property == "WorldPivotData" => {
				let rest = mc.rest?;
				let moving = &r.tracks[track];
				return Some(Variant::OptionalCFrame(Some(crate::scene::build::cframe(if mc.is_self { moving.pose(time) } else { moving.delta(time) * rest }))));
			}
			_ => {}
		}
		None
	}

	/// Sets one property of one instance in `applied` as [`Resolved::apply_state`] leaves it at the latest frame: the
	/// file's value, its mover's (`mover`), its channel's or its alias channel's, its reference's, the last of these that
	/// sets it.
	fn settle(&self, file_view: &mut FileView<'_>, applied: &mut Document, referent: Ref, property: &'static str, mover: Option<Variant>, changes: &mut Changes) -> Result<()> {
		let r = &self.resolved;
		let time = r.time;
		let name = rbx_dom_weak::ustr(property);
		let (class, file_value_owned) = match &*file_view {
			FileView::Dual(file) => {
				let Some(file_instance) = file.dom.get_by_ref(referent) else {
					return Ok(());
				};
				(file_instance.class, file_instance.properties.get(&name).cloned())
			}
			FileView::Single(overlay) => {
				let Some(instance) = applied.dom.get_by_ref(referent) else {
					return Ok(());
				};
				(instance.class, overlay.file_prop(applied, referent, name).cloned())
			}
		};
		let moved = mover.is_some();
		let mut value = mover;
		if let Some(&index) = r.channel_by_key.get(&(referent, property)) {
			let channel = &r.channels[index];
			// (what the document holds there then: the mover's value, else the file's or its class's default)
			let existing = if moved {
				value.as_ref()
			} else {
				file_value_owned.as_ref().or_else(|| props::default(class, name))
			};
			if let Some(converted) = channel_value(applied, channel, time, existing)? {
				value = Some(converted);
			}
		} else if let Some(&index) = self.alias_of.get(&(referent, property)) {
			let channel = &r.channels[index];
			if let Some(old) = file_value_owned.as_ref()
				&& let Some(converted) = alias_value(applied, channel, time, old)?
			{
				value = Some(converted);
			}
		}
		if let Some(&index) = r.ref_by_key.get(&(referent, property)) {
			let events = &r.refs[index].2;
			let pos = if events.last().is_some_and(|(at, _)| *at <= time + 1e-6) {
				events.len()
			} else {
				events.partition_point(|(at, _)| *at <= time + 1e-6)
			};
			if pos > 0 {
				value = Some(Variant::Ref(events[pos - 1].1));
			}
		}
		file_view.write_property(applied, referent, name, value.or(file_value_owned), changes);
		Ok(())
	}

	/// Puts `parent`'s children in the order [`Resolved::apply_state`] leaves them in: the file's that are still there, in
	/// the file's order, then those the playback put there, in the order it first parents them.
	fn order_with(&self, file_view: &FileView<'_>, applied: &mut Document, parent: Ref, changes: &mut Changes) {
		let r = &self.resolved;
		let mut desired: Vec<Ref> = Vec::new();
		let file_children: &[Ref] = match file_view {
			FileView::Dual(file) => file.dom.get_by_ref(parent).map_or(&[], |instance| instance.children()),
			FileView::Single(overlay) => overlay.file_children(applied, parent),
		};
		for &child in file_children {
			let stays = match r.parent_by_ref.get(&child) {
				Some(&index) => self.targets[index] == parent || (self.targets[index].is_some() && applied.dom.get_by_ref(self.targets[index]).is_none()),
				None => true,
			};
			if stays {
				desired.push(child);
			}
		}
		if let Some(moved) = self.moved_in.get(&parent) {
			desired.extend(moved.values().copied());
		}
		let Some(current) = applied.dom.get_by_ref(parent).map(|instance| instance.children().to_vec()) else {
			return;
		};
		if current == desired {
			return;
		}
		let same = current.iter().zip(&desired).take_while(|(a, b)| a == b).count();
		for &child in &desired[same..] {
			if applied.dom.get_by_ref(child).is_some() {
				applied.dom.transfer_within(child, parent);
			}
		}
		changes.orders.push(parent);
	}
}

/// What a channel sets its property to at `time` in a document whose value there is `existing` (None: it sets
/// nothing then), converted as [`Resolved::apply_state`] converts it.
pub(super) fn channel_value(document: &Document, channel: &Channel, time: f32, existing: Option<&Variant>) -> Result<Option<Variant>> {
	if channel.keyframes.is_none() {
		let index = if channel.states.last().is_some_and(|(at, _)| *at <= time + 1e-6) {
			channel.states.len()
		} else {
			channel.states.partition_point(|(at, _)| *at <= time + 1e-6)
		};
		if index == 0 {
			return Ok(None);
		}
		if let ChannelState::Value { json, primary, .. } = &channel.states[index - 1].1 {
			let Some(value) = json.as_ref() else {
				return Ok(None);
			};
			let converted = match primary.get() {
				Some(cached) => cached.clone(),
				None => {
					let converted = channel.primary_variant(value, existing).map_err(|error| error.context(format!("playback: {}", channel.property)))?;
					let converted = document.local_content(converted);
					let _ = primary.set(converted.clone());
					converted
				}
			};
			return Ok(Some(converted));
		}
	}
	let Some(value) = channel.at(time) else {
		return Ok(None);
	};
	let converted = channel.primary_variant(&value, existing).map_err(|error| error.context(format!("playback: {}", channel.property)))?;
	Ok(Some(document.local_content(converted)))
}

/// What a channel sets its content ID name (its alias) to at `time`, where the instance holds `old` there.
fn alias_value(document: &Document, channel: &Channel, time: f32, old: &Variant) -> Result<Option<Variant>> {
	if channel.keyframes.is_none() {
		let index = if channel.states.last().is_some_and(|(at, _)| *at <= time + 1e-6) {
			channel.states.len()
		} else {
			channel.states.partition_point(|(at, _)| *at <= time + 1e-6)
		};
		if index == 0 {
			return Ok(None);
		}
		if let ChannelState::Value { json, alias, .. } = &channel.states[index - 1].1 {
			let Some(value) = json.as_ref() else {
				return Ok(None);
			};
			let converted = match alias.get() {
				Some(cached) => cached.clone(),
				None => {
					let computed = Some(document.local_content(channel.alias_variant(value, old)?));
					let _ = alias.set(computed.clone());
					computed
				}
			};
			return Ok(converted);
		}
	}
	let Some(value) = channel.at(time) else {
		return Ok(None);
	};
	Ok(Some(document.local_content(channel.alias_variant(&value, old)?)))
}

/// The instance a mover moves.
fn mover_ref(mover: Mover) -> Ref {
	match mover {
		Mover::Part(referent, _) | Mover::Model(referent, _) => referent,
	}
}

/// Whether an action only parents its target (a path naming no wildcard) elsewhere: one before the last that parents what
/// came in its take changes nothing an earlier take worked out (what it parents has no state, timeline or parenting from
/// before, and nothing else is under it), and resolving takes each parenting in its time order whichever take it came in.
fn parents_only(action: &Action) -> bool {
	let wild = |path: &str| path.trim().is_empty() || path.contains('*');
	action.parent.as_deref().is_some_and(|parent| !parent.contains('*'))
		&& !wild(&action.target)
		&& action.set.is_empty()
		&& action.class.is_none()
		&& action.enabled.is_none()
		&& action.time_scale.is_none()
		&& action.emit.is_none()
		&& action.texture_offset.is_none()
		&& !action.clear
		&& !action.force
		&& action.cframe.is_none()
}

/// The parent an instance the playback parents has at `time`: the last one it was given by then, else the file's.
fn target_at(file: &Document, referent: Ref, events: &[(f32, Ref)], time: f32) -> Ref {
	let pos = events.partition_point(|(at, _)| *at <= time + 1e-6);
	if pos > 0 { events[pos - 1].1 } else { file.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent()) }
}

/// Whether an instance is in the world at `time` while the playback parents things elsewhere, as [`world_spans`] finds it.
fn in_world(file: &Document, parents: &[(Ref, Vec<(f32, Ref)>)], parent_by_ref: &HashMap<Ref, usize>, referent: Ref, time: f32) -> bool {
	let parent_at = |referent: Ref| -> Ref {
		match parent_by_ref.get(&referent) {
			Some(&index) => target_at(file, referent, &parents[index].1, time),
			None => file.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent()),
		}
	};
	let mut current = referent;
	for _ in 0..4096 {
		if file.roots.contains(&current) {
			return true;
		}
		current = parent_at(current);
		if current.is_none() {
			return false;
		}
	}
	false
}

/// A timeline's lists after events were added at their ends (`lens`: their lengths before): each in time order, the
/// new ones after the old ones at one time, as resolving sorts them all.
fn merge(timeline: &mut Timeline, lens: [usize; 6]) {
	fn merged<T>(list: &mut [T], from: usize, at: impl Fn(&T) -> f32) {
		if from >= list.len() {
			return;
		}
		list[from..].sort_by(|a, b| at(a).total_cmp(&at(b)));
		if from > 0 && at(&list[from]) < at(&list[from - 1]) {
			list.sort_by(|a, b| at(a).total_cmp(&at(b)));
		}
	}
	merged(&mut timeline.enabled, lens[0], |event| event.0);
	merged(&mut timeline.time_scale, lens[1], |event| event.0);
	merged(&mut timeline.spawn_scale, lens[2], |event| event.0);
	merged(&mut timeline.emits, lens[3], |burst| burst.at);
	merged(&mut timeline.clears, lens[4], |&clear| clear);
	merged(&mut timeline.offsets, lens[5], |event| event.0);
}

/// A channel's states on through its new events ([`Channel::finalize`] for the events after those its states follow),
/// worked out from the start where that would not give the same: a tween, keyframes, new events at or before the last.
#[doc(hidden)]
pub fn extend(channel: &mut Channel, grid: &[f32], fast: bool) {
	let from = channel.done;
	// (a tween's state comes of a tween's play: [`Channel::finalize`] notes those it went through, the take's are the rest;
	// `R_OBJECT_LIVE_HISTORY_FAST=0` looks through them all, as before)
	let tweened = channel.keyframes.is_some()
		|| if fast {
			channel.tweens || channel.events.get(from..).is_some_and(|new| new.iter().any(|(_, event)| matches!(event, Event::Tween(_))))
		} else {
			channel.events.iter().any(|(_, event)| matches!(event, Event::Tween(_))) || channel.states.iter().any(|(_, state)| matches!(state, ChannelState::Tween { .. }))
		};
	if from == 0 || tweened || from > channel.events.len() {
		channel.finalize(grid);
		return;
	}
	channel.events[from..].sort_by(|a, b| a.0.total_cmp(&b.0));
	if channel.events.get(from).is_some_and(|event| event.0 <= channel.events[from - 1].0 + 1e-6) {
		channel.finalize(grid);
		return;
	}
	let initial = channel.initial.as_ref();
	let mut value: Option<serde_json::Value> = match channel.states.last() {
		Some((_, ChannelState::Value { json, .. })) => json.clone(),
		_ => None,
	};
	let mut next = from;
	while next < channel.events.len() {
		let time = channel.events[next].0;
		let first = next;
		while next < channel.events.len() && channel.events[next].0 <= time + 1e-6 {
			next += 1;
		}
		for (_, event) in &channel.events[first..next] {
			if let Event::Set(set) = event {
				let current = value.as_ref().or(initial);
				if let Some(resolved) = super::resolved_value(set, current, initial) {
					value = Some(channel.written(resolved));
				}
			}
		}
		let same = matches!(channel.states.last(), Some((_, ChannelState::Value { json, .. })) if *json == value);
		if !same {
			channel.states.push((time, ChannelState::value(value.clone())));
		}
	}
	channel.done = channel.events.len();
}

/// How far before the cut an entry stands to be the state kept at it: later than this, a frame at the cut could read it
/// apart from the one before (a key exactly at a frame lerps from the one before; a state within its 1e-6 of it).
const FORGET_MARGIN: f32 = 1e-3;

/// Forgets a track's keys before its last one before `cut` ([`FORGET_MARGIN`]), when they are at least half as many as
/// those kept (so each key is moved about once and the track holds at most half again what it needs): its pose at `cut` and
/// after is what it was ([`Track::pose`] holds the first key before it). Returns the keys forgotten.
pub(super) fn forget_track(track: &mut Track, cut: f32, eager: bool) -> usize {
	let before = track.keys.partition_point(|key| key.0 < cut - FORGET_MARGIN);
	if before < 2 {
		return 0;
	}
	let forgotten = before - 1;
	if (!eager && forgotten * 2 < track.keys.len() - forgotten) || !track.keys[..before].windows(2).all(|pair| pair[0].0 <= pair[1].0) {
		return 0;
	}
	track.keys.drain(..forgotten);
	if eager {
		track.keys.shrink_to_fit();
	}
	forgotten
}

/// Plans the cut of a channel's states before its last one before `cut` ([`FORGET_MARGIN`]), and its events up to that state's made
/// one set of its value at its moment (what [`Channel::finalize`] works out again on from there), when they are at least half
/// as many as those kept: its value at `cut` and after is what it was. A keyframe tween's channel, or one a tween plays,
/// keeps all. Returns the counts of states and events to replace.
fn channel_cut(channel: &Channel, cut: f32, eager: bool) -> Option<(usize, usize)> {
	if channel.keyframes.is_some() || channel.tweens {
		return None;
	}
	let before = channel.states.partition_point(|(at, _)| *at < cut - FORGET_MARGIN);
	if before < 2 {
		return None;
	}
	let forgotten = before - 1;
	if !eager && forgotten * 2 < channel.states.len() - forgotten {
		return None;
	}
	let (at, ChannelState::Value { json: Some(_), .. }) = &channel.states[forgotten] else {
		return None;
	};
	let at = *at;
	let done = channel.done.min(channel.events.len());
	let through = channel.events[..done].partition_point(|(time, _)| *time <= at + 1e-6);
	if through == 0 || !channel.events[..through].windows(2).all(|pair| pair[0].0 <= pair[1].0) || channel.events[..through].iter().any(|(_, event)| matches!(event, Event::Tween(_))) {
		return None;
	}
	Some((forgotten, through))
}

fn forget_channel(channel: &mut Channel, forgotten: usize, through: usize, eager: bool) -> usize {
	let (at, ChannelState::Value { json: Some(value), .. }) = &channel.states[forgotten] else { unreachable!() };
	let (at, value) = (*at, value.clone());
	let done = channel.done.min(channel.events.len());
	channel.states.drain(..forgotten);
	channel.events.splice(..through, [(at, Event::Set(value))]).for_each(drop);
	channel.done = done - through + 1;
	if eager {
		channel.states.shrink_to_fit();
		channel.events.shrink_to_fit();
	}
	forgotten
}

/// Copies an instance and everything under it from `file` into `applied` with the same referents, under the parent it
/// has in `file`.
fn copy_into(file: &Document, top: Ref, applied: &mut Document) {
	let builder = |instance: &rbx_dom_weak::Instance| {
		rbx_dom_weak::InstanceBuilder::new(instance.class).with_referent(instance.referent()).with_name(instance.name.clone()).with_properties(instance.properties.iter().map(|(name, value)| (*name, value.clone())))
	};
	let mut queue: std::collections::VecDeque<Ref> = std::collections::VecDeque::from([top]);
	while let Some(referent) = queue.pop_front() {
		if let Some(instance) = file.dom.get_by_ref(referent) {
			if applied.dom.get_by_ref(instance.parent()).is_some() && applied.dom.get_by_ref(referent).is_none() {
				applied.dom.insert(instance.parent(), builder(instance));
			}
			queue.extend(instance.children().iter().copied());
		}
	}
}

impl Paths<'_> {
	/// Notes a child that came under `parent` in the children indexed for it.
	fn add_child(&mut self, parent: Ref, child: Ref, name: &str) {
		if let Some(by_name) = self.cache.get_mut().children.get_mut(&parent) {
			by_name.entry(name.to_string()).or_default().push(child);
		}
	}
}

/// What an emitter's view is worked out for, bit for bit: whether it stands still, where (its anchor: its frame, or its
/// track and its place on it), its size channel and its particles' way.
pub(super) fn view_key(r: &Resolved<'_>, emitter: &crate::scene::particles::ParticleEmitter, mount: super::EmitterFrames<'_>, size_channel: Option<&Channel>) -> Vec<u32> {
	let mut key: Vec<u32> = Vec::with_capacity(48);
	key.push(u32::from(mount.source.is_none() && matches!(mount.anchor, TrailAnchor::Static { .. }) && size_channel.is_none()));
	match *mount.anchor {
		_ if mount.source.is_some() => key.extend([4, u32::MAX]),
		TrailAnchor::Tracked { track, local } => {
			key.extend([1, track as u32]);
			key.extend(local.to_cols_array().map(f32::to_bits));
		}
		TrailAnchor::Dynamic { track, inv, cframe } => {
			key.extend([2, track as u32]);
			key.extend(inv.to_cols_array().map(f32::to_bits));
			key.extend(cframe.to_cols_array().map(f32::to_bits));
		}
		TrailAnchor::Static { cframe } => {
			key.extend([3, u32::MAX]);
			key.extend(cframe.to_cols_array().map(f32::to_bits));
		}
	}
	key.push(size_channel.and_then(|channel| r.channel_by_key.get(&(channel.referent, channel.property)).map(|&index| index as u32)).unwrap_or(u32::MAX));
	key.extend(emitter.way().bits());
	key.extend([emitter.size.x, emitter.size.y, emitter.size.z].map(f32::to_bits));
	key
}

impl Resolved<'_> {
	/// [`Resolved::watched_timeline`] for a live scene's resolution: the view kept from the frame before and scanned on
	/// through the new frames (from where a track's new keys may have moved the emitter), the same as working it out over
	/// the whole grid each frame.
	#[allow(clippy::too_many_arguments)]
	pub(super) fn watched_live(&self, live: &Extra, referent: Ref, base: &Timeline, emitter: &crate::scene::particles::ParticleEmitter, mount: super::EmitterFrames<'_>, size_channel: Option<&Channel>) -> Arc<Timeline> {
		let view_key_of = (referent, system_key(emitter));
		let key = view_key(self, emitter, mount, size_channel);
		let version = live.version(referent);
		let mut views = live.views.lock();
		let scan = views.entry(view_key_of).or_insert_with(ViewScan::new);
		scan.advance(self, live, || base, emitter, mount, size_channel, Some(key), version).0.clone()
	}
}

impl ViewScan {
	pub(super) fn mask(&self) -> Option<Arc<Timeline>> {
		self.masked.as_ref().map(|(timeline, _, _)| timeline.clone())
	}

	pub(super) fn new() -> Self {
		ViewScan { take: 0, key: Vec::new(), cached_way: None, dynamic: None, frames: 0, viewer: 0, last_viewer: usize::MAX, last_seen: 0.0, view: Vec::new(), masked: None }
	}

	/// Scans the view on through the frames not scanned yet, from where a track's new keys may have moved the emitter
	/// or from the first frame where it was worked out for another `key` ([`view_key`]; None: the caller knows it is the
	/// same), and returns a borrowed reference to the masked timeline (`base`'s at `version`, masked again only when
	/// either changed) with zero `Arc` refcount churn. The flag says whether a
	/// previously stepped interval needs its births and clocks rebuilt.
	#[allow(clippy::too_many_arguments)]
	pub(super) fn advance<'a, 'b>(
		&'a mut self,
		r: &Resolved<'_>,
		live: &Extra,
		base: impl FnOnce() -> &'b Timeline,
		emitter: &crate::scene::particles::ParticleEmitter,
		mount: super::EmitterFrames<'_>,
		size_channel: Option<&Channel>,
		key: Option<Vec<u32>>,
		version: u64,
	) -> (&'a Arc<Timeline>, bool) {
		let anchor = mount.anchor;
		let viewer = &r.playback.viewer;
		let prepared_viewer = &live.prepared_viewer;
		let scan = self;
		// from where its frames are to be scanned again
		let mut from = scan.frames;
		// A key appended at the last drawn timestamp replaces the camera for
		// that frame, including the interval that led to it.
		if from > 0 && let Some(next) = viewer.get(scan.viewer + 1)
			&& next.at <= r.grid[from - 1] + 1e-4
		{
			from = r.grid[..from].partition_point(|&frame| frame + 1e-4 < next.at);
		}
		// Only the latest take carries its correction times. After an absence
		// the view may have missed an earlier change, even at the same pose.
		if live.take.saturating_sub(scan.take) > 1 {
			from = 0;
			scan.cached_way = None;
			scan.dynamic = None;
		}
		scan.take = live.take;
		if mount.source.is_none() && let TrailAnchor::Dynamic { track, inv, cframe } = *anchor
			&& r.fast
		{
			let size_idx = size_channel.and_then(|channel| r.channel_by_key.get(&(channel.referent, channel.property)).copied());
			let size_dirty = size_idx.is_some_and(|idx| live.channels.contains(&idx));
			let way = scan.cached_way.filter(|_| key.is_none()).map_or_else(|| emitter.way(), |(way, _)| way);
			let mut base_key = [0; 19];
			base_key[..13].copy_from_slice(&way.bits());
			base_key[13..].copy_from_slice(&[
				track as u32,
				size_idx.map_or(u32::MAX, |idx| idx as u32),
				emitter.size.x.to_bits(),
				emitter.size.y.to_bits(),
				emitter.size.z.to_bits(),
				u32::from(size_channel.is_some()),
			]);
			let cur_local = inv * cframe;
			let cur_cf_scale = mat3a_frob(inv.matrix3) * Vec3::from(cframe.translation).length() + Vec3::from(inv.translation).length();
			let effective_from = match live.track_from.get(&track) {
				Some(&moved) => from.min(r.grid.partition_point(|&frame| frame <= moved)),
				None => from,
			};
			let mut reused = false;
			if let Some(dyn_state) = scan.dynamic.as_mut()
				&& !size_dirty
				&& dyn_state.base_key == base_key
			{
				let local_diff = Vec3::from(cur_local.translation - dyn_state.ref_local.translation).length();
				let turn_diff = mat3a_frob(cur_local.matrix3 - dyn_state.ref_local.matrix3);
				let fp_slack = 5e-6 * (1.0 + dyn_state.max_p_mat_norm * (cur_cf_scale + dyn_state.max_cf_scale + dyn_state.max_reach) + dyn_state.max_p_trans_norm);
				let turned = 4.0 * dyn_state.max_reach * (turn_diff + dyn_state.max_turn);
				let delta_bound = dyn_state.max_p_mat_norm * (local_diff + dyn_state.max_local_drift + turned) + fp_slack;
				if delta_bound.is_finite() && delta_bound < DYNAMIC_BORDER_BAND {
					let mut all_borders_hold = true;
					for &(j, v_idx, was_seen) in &dyn_state.border_frames {
						if j >= effective_from {
							continue;
						}
						let frame = r.grid[j];
						let size = size_channel.and_then(|channel| channel.part_size_at(frame)).unwrap_or(emitter.size);
						let bounds = way.bounds(&((r.tracks[track].pose(frame) * inv) * cframe), size);
						if prepared_viewer[v_idx].sees(bounds) != was_seen {
							all_borders_hold = false;
							break;
						}
					}
					if all_borders_hold {
						from = effective_from;
						if from < scan.frames {
							dyn_state.border_frames.retain(|&(j, _, _)| j < from);
						}
						if from < r.grid.len() {
							dyn_state.max_local_drift = dyn_state.max_local_drift.max(local_diff);
							dyn_state.max_turn = dyn_state.max_turn.max(turn_diff);
							dyn_state.max_cf_scale = dyn_state.max_cf_scale.max(cur_cf_scale);
						}
						reused = true;
					}
				}
			}
			if !reused {
				from = 0;
				scan.cached_way = Some((way, (Vec3::ZERO, Vec3::ZERO)));
				scan.dynamic = Some(DynamicViewState {
					base_key,
					ref_local: cur_local,
					max_local_drift: 0.0,
					max_turn: 0.0,
					max_reach: 0.0,
					max_cf_scale: cur_cf_scale,
					max_p_mat_norm: 0.0,
					max_p_trans_norm: 0.0,
					border_frames: Vec::new(),
				});
			}
		} else {
			scan.dynamic = None;
			if key.as_ref().is_some_and(|key| *key != scan.key) {
				from = 0;
				scan.cached_way = None;
			} else if mount.source.is_some() {
				let changed = mount.changed_from(r, live);
				// Appending a key can change interpolation after the old key. A
				// write can also change the frame at the write itself.
				from = from.min(r.grid.partition_point(|&frame| frame <= changed && frame + 1e-6 < live.written_from));
			} else if let TrailAnchor::Tracked { track: index, .. } | TrailAnchor::Dynamic { track: index, .. } = *anchor
				&& let Some(&moved) = live.track_from.get(&index)
			{
				from = from.min(r.grid.partition_point(|&frame| frame <= moved));
			}
		}
		let mut previous = None;
		if from < scan.frames {
			previous = scan.masked.take().map(|(timeline, _, _)| (timeline, r.grid[scan.frames - 1]));
			scan.view.truncate(scan.view.partition_point(|&(_, _, start)| start < from));
			scan.frames = from;
			scan.viewer = 0;
			if from > 0 {
				let frame = r.grid[from - 1];
				scan.viewer = viewer.partition_point(|key| key.at <= frame + 1e-4).saturating_sub(1);
			}
			scan.last_viewer = usize::MAX;
		}
		if let Some(key) = key {
			scan.key = key;
		}
		let (way, static_bounds) = *scan.cached_way.get_or_insert_with(|| {
			let way = emitter.way();
			let bounds = match anchor {
				TrailAnchor::Static { cframe } => way.bounds(cframe, emitter.size),
				_ => (Vec3::ZERO, Vec3::ZERO),
			};
			(way, bounds)
		});
		let static_emitter = mount.source.is_none() && matches!(anchor, TrailAnchor::Static { .. }) && size_channel.is_none();
		let mut track_cursor = if scan.frames < r.grid.len() {
			match *anchor {
				TrailAnchor::Tracked { track, .. } | TrailAnchor::Dynamic { track, .. } => {
					let first_frame = r.grid[scan.frames];
					r.tracks[track].keys.partition_point(|k| k.0 < first_frame)
				}
				TrailAnchor::Static { .. } => 0,
			}
		} else {
			0
		};
		let view_before = scan.view.len();
		for index in scan.frames..r.grid.len() {
			let frame = r.grid[index];
			while scan.viewer + 1 < viewer.len() && viewer[scan.viewer + 1].at <= frame + 1e-4 {
				scan.viewer += 1;
			}
			let seen = if static_emitter {
				if scan.viewer != scan.last_viewer {
					scan.last_viewer = scan.viewer;
					scan.last_seen = if prepared_viewer[scan.viewer].sees(static_bounds) { 1.0 } else { 0.0 };
				}
				scan.last_seen
			} else if let TrailAnchor::Dynamic { track, inv, cframe } = *anchor
				&& let Some(dyn_state) = scan.dynamic.as_mut()
			{
				let p = r.tracks[track].pose_cursor(frame, &mut track_cursor);
				dyn_state.max_p_mat_norm = dyn_state.max_p_mat_norm.max(mat3a_frob(p.matrix3));
				dyn_state.max_p_trans_norm = dyn_state.max_p_trans_norm.max(Vec3::from(p.translation).length());
				let size = size_channel.and_then(|channel| channel.part_size_at(frame)).unwrap_or(emitter.size);
				dyn_state.max_reach = dyn_state.max_reach.max(way.reach(size));
				let bounds = way.bounds(&((p * inv) * cframe), size);
				let depth = prepared_viewer[scan.viewer].depth_in(bounds);
				let visible = depth > 0.0;
				if depth.abs() <= DYNAMIC_BORDER_BAND {
					dyn_state.border_frames.push((index, scan.viewer, visible));
				}
				if visible { 1.0 } else { 0.0 }
			} else {
				let at = match anchor {
					_ if mount.source.is_some() => mount.sample(r, frame),
					TrailAnchor::Static { cframe } => *cframe,
					moving => moving.sample_cursor(&r.tracks, frame, &mut track_cursor),
				};
				let bounds = way.bounds(&at, mount.size_at(r, emitter, size_channel, frame));
				if prepared_viewer[scan.viewer].sees(bounds) { 1.0 } else { 0.0 }
			};
			let from = if index == 0 { f32::NEG_INFINITY } else { r.grid[index - 1] };
			if scan.view.last().is_none_or(|&(_, last, _)| last != seen) {
				scan.view.push((from, seen, index));
			}
		}
		scan.frames = r.grid.len();
		if let Some((_, at_version, at_len)) = &scan.masked
			&& *at_version == version
			&& *at_len == scan.view.len()
			&& view_before == scan.view.len()
		{
			return (&scan.masked.as_ref().expect("checked above").0, false);
		}
		let base = base();
		// the view went on: its new turns taken onto the timeline masked last, when they come after every time it holds
		let start = -r.playback.prewarm;
		if r.fast
			&& let Some((masked, at_version, at_len)) = &mut scan.masked
			&& *at_version == version
			&& *at_len > 0
		{
			let turns: Vec<(f32, f32)> = scan.view[*at_len..].iter().map(|&(from, seen, _)| (from, seen)).collect();
			if masked.masked_extends(base, &turns, start) {
				Arc::make_mut(masked).extend_masked(base, &turns);
				*at_len = scan.view.len();
				return (&scan.masked.as_ref().expect("checked above").0, false);
			}
		}
		let view: Vec<(f32, f32)> = scan.view.iter().map(|&(from, seen, _)| (from, seen)).collect();
		let masked_timeline = Arc::new(
			Timeline {
				enabled: base.enabled.clone(),
				time_scale: masked(&base.time_scale, &view),
				spawn_scale: masked(&base.spawn_scale, &view),
				emits: base.emits.clone(),
				clears: base.clears.clone(),
				offsets: base.offsets.clone(),
				time_curve: Default::default(),
				spawn_curve: Default::default(),
			}
			.with_curves(-r.playback.prewarm),
		);
		let revised = previous.is_some_and(|(old, end)| !old.same_clocks_before(&masked_timeline, end));
		scan.masked = Some((masked_timeline, version, scan.view.len()));
		(&scan.masked.as_ref().expect("populated above").0, revised)
	}
}

