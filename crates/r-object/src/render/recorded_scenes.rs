//! The scenes the recorded_*_tests modules hold r-object to: each is a place under fixtures/recorded or tools/board/places, built by the script
//! Studio was recorded running, drawn once from the recording's camera at the recording's size. A test reads the mean of the 4x4
//! pixels round each of its points, chosen on r-object's own picture before the recording was made.
//!
//! The materials show the maps Roblox's documentation lists, taken from this machine's asset store or fetched from Roblox as any
//! render fetches them. Every test says on stderr how much it compared, past libtest's capture, so a passing one's line is in the log
//! too: "compared 21 of 21", or "compared 0 of 21:" and why. A test that compares nothing passes for one reason alone, a map that is
//! not on this machine and can't be downloaded now ([`left_out`]); with the map in the store, or any other file missing, it fails. Where
//! its result is kept (R_OBJECT_TEST_LOG_DIR, CI's test logs) it fails either way, so it never counts as a match it did not show.
//!
//! A scene is drawn from the recording's camera (eye, target and field of view), or, where a case is about the camera itself
//! (`Camera.FieldOfView`, `FieldOfViewMode`), through the Camera its script left, which its place file holds: drawn from a camera
//! the test hands over, such a case would pass whatever r-object does with the property.
//!
//! A scene is one of two kinds, said where its [`Shot`] is made:
//! - [`Shot::new`]: lit by a sky of its own, or taking no light from the sky at all. It reads no Roblox install, so every machine
//!   draws it alike, and it is always compared.
//! - [`Shot::installed`]: lit by Roblox's default sky, which r-object reads from the user's own install and holds no copy of. On a
//!   machine without one (public CI) such a scene is drawn, so that a crash still fails, and nothing is compared: its cases are
//!   scored on a machine that has an install, and the parity page counts them from that run's record
//!   (tools/parity-page/check-installed.mjs). `R_OBJECT_REQUIRE_INSTALL=1` makes a missing install a failure, and each comparison
//!   that was made writes a line to the folder `R_OBJECT_INSTALLED_RECORD` names, so a run that compared nothing can't be read as
//!   one that passed. A test of such a scene says so in its comment ("Needs Roblox's default sky from an install."), and the
//!   page's collector refuses a test whose comment and scene disagree.

use std::io::Write;
use std::panic::Location;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

pub(super) use super::recorded_pictures::Picture;
use super::recorded_pictures::{Place, one_at_a_time};
use super::*;
use crate::scene::load::read_bytes;
use crate::scene::playback::Playback;

/// What the recordings count as a match: each channel within 2 of 255.
#[doc(hidden)]
pub const MATCH: f32 = 2.0;
/// How far the mean difference between neighbouring pixels of a pattern of thin lines may be from Studio's: a texture read at the nearer
/// of its two levels instead of a blend is 0.6 to 1.4 off.
const LINES: f32 = 0.3;

/// How many pictures a moving scene's levels are the means of (water; grass), and the seconds from one to the next
/// ([`Shot::shows_on_average`], [`Shot::shows_on_long_average`]).
const MOMENTS: usize = 24;
const LONG: usize = 144;
const APART: f32 = 0.75;

/// The view Studio drew (a recording's manifest: view).
#[doc(hidden)]
pub const VIEW: (u32, u32) = (2880, 1620);

/// One side of Roblox's default sky, as an install holds it.
const DEFAULT_SKY: &str = "textures/sky/sky512_up.tex";

/// A recorded scene, its picture kept for the tests that read it ([`super::recorded_pictures`]).
#[doc(hidden)]
pub struct Shot {
	/// fixtures/recorded/<scene>.rbxl or board/<file> under tools/board/places.
	scene: &'static str,
	camera: View,
	/// Whether Roblox's default sky lights it, which an install alone holds.
	installed: bool,
	/// The view drawn, in pixels: the recording's ([`VIEW`]), or another a recording was taken at ([`Shot::installed_at`]).
	size: (u32, u32),
	/// The graphics quality level it is drawn at: the recordings' 21 where None.
	quality: Option<u32>,
	/// Device pixels per GUI pixel where the recording's client drew at a display scale of its own (`--dpi-scale`); else the
	/// view's default (ViewRequest::gui_scale).
	gui_scale: Option<f32>,
	playback: Option<fn() -> Playback>,
	/// Which random draws its particles take: 0 for those the place's own instances give, any other number for draws of their own.
	draw: u64,
	picture: Place,
	/// The scene again with every part's texture at another of the places Studio may start it ([`Shot::judged_over_starts`]).
	starts: [Place; STARTS - 1],
}

/// The starts a texture is judged at that Studio places anew on every part it makes: as many as the recordings have takes.
pub(super) const STARTS: usize = 5;

/// Where a scene is seen from.
enum View {
	/// The recording's camera: `CFrame.lookAt(eye, target)` and its vertical field of view.
	LookAt { eye: [f32; 3], target: [f32; 3], fov: f32 },
	/// The Workspace's CurrentCamera its place file holds, with every property the script gave it.
	ItsOwn,
}

/// What a comparison found.
#[doc(hidden)]
pub struct Verdict {
	/// The largest difference from Studio, in levels of 255.
	#[doc(hidden)]
	pub worst: f32,
	/// What differs by more than is allowed, in words.
	#[doc(hidden)]
	pub misses: Vec<String>,
	/// How many things were compared.
	#[doc(hidden)]
	pub of: usize,
}

/// A renderer for the scenes of one kind, which share their maps, and whether it has Roblox's default sky to read.
struct Bench {
	renderer: Mutex<Renderer>,
	assets: r_object_assets::Assets,
	sky: bool,
}

fn bench(installed: bool) -> &'static Bench {
	static SHARED: [OnceLock<Bench>; 2] = [OnceLock::new(), OnceLock::new()];
	SHARED[installed as usize].get_or_init(|| {
		// (kept between runs: the maps are downloaded once)
		let state = std::env::temp_dir().join("r-object-recorded-scenes");
		// a scene with a sky of its own reads no install, whatever this machine has
		let studio_content = (!installed).then(|| state.join("no-install"));
		if let Some(content) = &studio_content {
			std::fs::create_dir_all(content).unwrap();
		}
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { studio_content, store: r_object_assets::store::default_dir(), ..r_object_assets::AssetConfig::new(&state) });
		let sky = assets.studio_file(DEFAULT_SKY).is_some();
		Bench { renderer: Mutex::new(Renderer::new(super::test_gpu(), assets.clone()).expect("a renderer")), assets, sky }
	})
}

/// Lets go of what `renderer` keeps of a scene just drawn but its sky, the one thing most of the scenes share: each scene is
/// drawn once ([`super::recorded_pictures`]), and a hundred of them left every cache filled to its budget, 1 GB, for the run's
/// end. What another scene shows again is read from the disk cache.
fn let_go(renderer: &Renderer) {
	renderer.preparations.clear();
	renderer.shadows.clear();
	renderer.skins.release_posed();
	renderer.gui_textures.shrink_to(0);
	renderer.gui_uploads.trim(true);
	renderer.effect_bindings.lock().clear();
	renderer.staging.release();
	renderer.environments.shrink_to(16 << 20);
	renderer.skies.shrink_to(16 << 20);
	renderer.textures.shrink_to(0);
	renderer.packs.shrink_to(0);
	renderer.meshes.shrink_to(0);
	renderer.materials.lock().retain(|_, material| material.strong_count() > 0);
	renderer.megabuffer.prune();
	renderer.prune_bindless();
	renderer.assets.release_memory();
}

fn fixtures() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/recorded")
}

/// A recorded fixture or the board's own place file, and the view of it `from` at the recordings' size.
fn read(name: &str, from: &View, playback: Option<fn() -> Playback>) -> (crate::scene::Scene, ViewRequest) {
	let (folder, file) = match name.strip_prefix("board/") {
		Some(file) => (Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/board/places"), file.to_owned()),
		None => (fixtures(), format!("{name}.rbxl")),
	};
	let path = folder.join(file);
	let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
	let mut document = read_bytes(&bytes).expect("a place");
	document.read_relative_to(&folder);
	let scene = match playback {
		Some(actions) => super::vfx_docs_tests::play(&mut document, actions()),
		None => crate::scene::extract::extract(&document),
	};
	let camera = match *from {
		View::LookAt { eye, target, fov } => CameraSpec::LookAt { eye, target, fov },
		// (never the default view a scene without a Camera gets: that would compare another picture)
		View::ItsOwn => CameraSpec::Instance(scene.camera.unwrap_or_else(|| panic!("{name} holds no Camera to draw through"))),
	};
	let request = ViewRequest { width: VIEW.0, height: VIEW.1, camera, ..Default::default() };
	(scene, request)
}

/// The name tags ([`guis::name_tags`]) a view of a recorded scene draws. No picture is drawn, so it needs no install.
#[doc(hidden)]
pub fn name_tags(name: &str, eye: [f32; 3], target: [f32; 3], fov: f32) -> Vec<(String, crate::scene::guis::TagPart, f32)> {
	let (scene, request) = read(name, &View::LookAt { eye, target, fov }, None);
	guis::name_tags(&scene, &request.camera.place(None, request.width, request.height), &request)
}

/// Notes a comparison that was made, for the run's record: where the test asked for it, whether it held and how far off it was.
fn note(at: &Location, verdict: &Verdict) {
	static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
	let Some(folder) = std::env::var_os("R_OBJECT_INSTALLED_RECORD").filter(|folder| !folder.is_empty()) else {
		return;
	};
	let folder = PathBuf::from(folder);
	let _held = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
	std::fs::create_dir_all(&folder).expect("the record's folder");
	let mut file = std::fs::OpenOptions::new().create(true).append(true).open(folder.join(format!("scored-{}.tsv", std::process::id()))).expect("the record");
	let result = if verdict.misses.is_empty() { "pass" } else { "fail" };
	writeln!(file, "{}\t{}\t{result}\t{:.3}", at.file().replace('\\', "/"), at.line(), verdict.worst).expect("the record");
}

/// Says a line past libtest's capture, which keeps what a passing test prints to itself.
fn say(line: &str) {
	let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// The Roblox file a missing map's message names.
fn roblox_file(message: &str) -> Option<&str> {
	let start = message.find("rbxassetid://").or_else(|| message.find("rbxasset://"))?;
	let rest = &message[start..];
	let scheme = rest.find("://")? + 3;
	let end = rest[scheme..].find([':', ' ', ',', '"', '\\', ')']).map_or(rest.len(), |end| scheme + end);
	Some(&rest[..end])
}

/// Why a scene that lacks these Roblox files may be left out: each is a download that is not on this machine (`here`) and did not come
/// now. `Err` says what else is wrong: a test can't be let off for that, or it would compare nothing every time and pass.
fn left_out(missing: &[String], here: impl Fn(&str) -> bool) -> Result<String, String> {
	let wrong: Vec<String> = missing
		.iter()
		.filter_map(|message| match roblox_file(message) {
			Some(file) if !file.starts_with("rbxassetid://") => Some(format!("{message} (a file of a Roblox install, not a download)")),
			Some(file) => here(file).then(|| format!("{file} is in this machine's asset store, yet was not drawn: {message}")),
			None => Some(message.clone()),
		})
		.collect();
	if !wrong.is_empty() {
		return Err(format!("{} of {} missing maps have no excuse: {}", wrong.len(), missing.len(), wrong[..wrong.len().min(3)].join("; ")));
	}
	let more = missing.len().saturating_sub(3);
	Ok(format!("could not be downloaded: {}{}", missing[..missing.len().min(3)].join("; "), if more > 0 { format!(" and {more} more") } else { String::new() }))
}

impl Shot {
	/// A scene lit by a sky of its own, or none: it reads no install, so every machine draws it alike, and it is always compared.
	#[doc(hidden)]
	pub const fn new(scene: &'static str, eye: [f32; 3], target: [f32; 3], fov: f32) -> Self {
		Self { scene, camera: View::LookAt { eye, target, fov }, installed: false, size: VIEW, quality: None, gui_scale: None, playback: None, draw: 0, picture: Place::new(), starts: [const { Place::new() }; STARTS - 1] }
	}

	/// A scene lit by Roblox's default sky: compared where an install has it.
	#[doc(hidden)]
	pub const fn installed(scene: &'static str, eye: [f32; 3], target: [f32; 3], fov: f32) -> Self {
		Self { scene, camera: View::LookAt { eye, target, fov }, installed: true, size: VIEW, quality: None, gui_scale: None, playback: None, draw: 0, picture: Place::new(), starts: [const { Place::new() }; STARTS - 1] }
	}

	/// Device pixels per logical pixel from the recording, independent of the scene's sky.
	#[doc(hidden)]
	pub const fn with_gui_scale(mut self, gui_scale: f32) -> Self {
		self.gui_scale = Some(gui_scale);
		self
	}

	/// A scene lit by Roblox's default sky and seen through the Camera its script left.
	#[doc(hidden)]
	pub const fn installed_through_its_camera(scene: &'static str) -> Self {
		Self { scene, camera: View::ItsOwn, installed: true, size: VIEW, quality: None, gui_scale: None, playback: None, draw: 0, picture: Place::new(), starts: [const { Place::new() }; STARTS - 1] }
	}

	/// A scene lit by Roblox's default sky, recorded at another view size (`size`, pixels) and graphics quality level: what a
	/// view draws (the parts' size cull) follows both, so it is drawn at the recording's.
	#[doc(hidden)]
	pub const fn installed_at(scene: &'static str, eye: [f32; 3], target: [f32; 3], fov: f32, size: (u32, u32), quality: u32) -> Self {
		Self { scene, camera: View::LookAt { eye, target, fov }, installed: true, size, quality: Some(quality), gui_scale: None, playback: None, draw: 0, picture: Place::new(), starts: [const { Place::new() }; STARTS - 1] }
	}

	/// Recorded at another view size (`size`, pixels) and graphics quality level.
	#[doc(hidden)]
	pub const fn seen_at(mut self, size: (u32, u32), quality: u32) -> Self {
		self.size = size;
		self.quality = Some(quality);
		self
	}

	/// Replay calls the place cannot store, such as a burst followed by Clear.
	#[doc(hidden)]
	pub const fn with_playback(mut self, playback: fn() -> Playback) -> Self {
		self.playback = Some(playback);
		self
	}

	/// The same scene with other random draws: one more of the pictures a random effect can give (recorded_cells.rs).
	#[doc(hidden)]
	pub const fn with_draw(mut self, draw: u64) -> Self {
		self.draw = draw;
		self
	}

	#[doc(hidden)]
	pub fn picture(&'static self) -> Picture {
		self.picture_at(0)
	}

	/// The scene with its textures at one of [`STARTS`] starts, the first the one it is drawn with everywhere else.
	fn picture_at(&'static self, start: usize) -> Picture {
		let place = if start == 0 { &self.picture } else { &self.starts[start - 1] };
		place.picture(|| {
			let (mut scene, request) = self.read();
			for part in &mut scene.parts {
				// (materials::texture_start draws from six bits of the seed for each axis)
				let seed = part.seed.rotate_right(6 * start as u32);
				std::sync::Arc::make_mut(part).seed = seed;
			}
			let (rgba, missing) = self.render(&scene, request, true);
			(rgba, self.size.0, missing)
		})
	}

	/// The level at a point of a scene that needs no install: the mean of 4x4 pixels, as [`Shot::shows`] reads it.
	#[doc(hidden)]
	pub fn level(&'static self, at: [usize; 2]) -> [f32; 3] {
		assert!(!self.installed, "{} needs an install", self.scene);
		self.picture().level(at)
	}

	fn read(&self) -> (crate::scene::Scene, ViewRequest) {
		let (mut scene, request) = read(self.scene, &self.camera, self.playback);
		for emitter in &mut scene.particles {
			emitter.seed = emitter.seed.wrapping_add(self.draw.wrapping_mul(0x9e37_79b9_7f4a_7c15));
		}
		(scene, ViewRequest { width: self.size.0, height: self.size.1, quality: self.quality, gui_scale: self.gui_scale, ..request })
	}

	/// The scene's picture and the Roblox files it lacks. `last`: no other picture of this scene follows, so what the renderer keeps of it goes.
	fn render(&self, scene: &crate::scene::Scene, request: ViewRequest, last: bool) -> (Vec<u8>, Vec<String>) {
		let renderer = bench(self.installed).renderer.lock().unwrap_or_else(PoisonError::into_inner);
		let one = one_at_a_time();
		let (mut images, stats) = renderer.render(scene, &[request]).expect("a render");
		if last {
			let_go(&renderer);
		}
		drop((one, renderer));
		let (missing, other): (Vec<_>, Vec<_>) = stats.missing.into_iter().partition(|what| roblox_file(what).is_some());
		if !other.is_empty() {
			say(&format!("{}: drawn without {} of its own images: {}", self.scene, other.len(), other[0]));
		}
		(images.remove(0).rgba, missing)
	}

	/// A negative control must fail the same comparison at one or more of the recorded points.
	#[doc(hidden)]
	pub fn check_control(&'static self, points: &[([usize; 2], [f32; 3])]) {
		if self.installed && !bench(true).sky {
			return;
		}
		let picture = self.picture();
		assert!(picture.missing().is_empty(), "control missing: {:?}", picture.missing());
		assert!(!self.compare(&picture, points).misses.is_empty(), "{} also matches its negative control", self.scene);
	}

	/// Holds the scene's picture to what `judge` finds in it. Nothing is compared, and nothing can pass, where the scene needs an
	/// install this machine lacks or its maps could not be fetched.
	#[track_caller]
	#[doc(hidden)]
	pub fn judged(&'static self, judge: impl FnOnce(&Picture) -> Verdict) {
		self.judged_at(1, |pictures| judge(&pictures[0]));
	}

	/// [`Shot::judged`] over [`STARTS`] pictures, each with the textures at another start: what Studio's average of as many takes is held
	/// against. One start alone lies as far from that average as one of its takes may.
	#[track_caller]
	#[doc(hidden)]
	pub fn judged_over_starts(&'static self, judge: impl FnOnce(&[Picture]) -> Verdict) {
		self.judged_at(STARTS, judge);
	}

	#[track_caller]
	fn judged_at(&'static self, starts: usize, judge: impl FnOnce(&[Picture]) -> Verdict) {
		self.held(|| {
			let pictures = (0..starts).map(|start| self.picture_at(start)).collect::<Vec<_>>();
			let missing = pictures.iter().map(Picture::missing).find(|missing| !missing.is_empty()).map(<[String]>::to_vec).unwrap_or_default();
			(judge(&pictures), missing)
		});
	}

	/// [`Shot::judged`] for what `find` draws itself: what it found, and the Roblox files its pictures lack.
	#[track_caller]
	fn held(&self, find: impl FnOnce() -> (Verdict, Vec<String>)) {
		let at = Location::caller();
		if self.installed && !bench(true).sky {
			assert!(std::env::var_os("R_OBJECT_REQUIRE_INSTALL").is_none_or(|value| value != "1"), "{} needs Roblox's default sky, and no install here has it", self.scene);
			// (drawn all the same: a crash fails here too)
			let of = find().0.of;
			say(&format!("{}:{} {}: compared 0 of {of}: it needs Roblox's default sky from an install, and this machine has none", at.file(), at.line(), self.scene));
			return;
		}
		let (verdict, missing) = find();
		if !missing.is_empty() {
			let offline = bench(self.installed).assets.with_offline(true);
			let why = left_out(&missing, |file| offline.fetch(file).is_ok()).unwrap_or_else(|wrong| panic!("{} compared nothing: {wrong}", self.scene));
			assert!(std::env::var_os("R_OBJECT_TEST_LOG_DIR").is_none(), "{} maps {why}", missing.len());
			say(&format!("{}:{} {}: compared 0 of {}: {} maps {why}", at.file(), at.line(), self.scene, verdict.of, missing.len()));
			return;
		}
		assert!(verdict.of > 0, "{}: nothing to compare", self.scene);
		say(&format!("{}:{} {}: compared {} of {}", at.file(), at.line(), self.scene, verdict.of, verdict.of));
		if self.installed {
			note(at, &verdict);
		}
		assert!(verdict.misses.is_empty(), "{} of {} differ: {}", verdict.misses.len(), verdict.of, verdict.misses.join("; "));
	}

	/// Every point shows the level Studio recorded there: the mean of the same 4x4 pixels, unrounded.
	#[track_caller]
	#[doc(hidden)]
	pub fn shows(&'static self, points: &[([usize; 2], [f32; 3])]) {
		assert!(points.len() >= 4);
		// (a mean of 16 pixels is a whole number of sixteenths)
		assert!(points.iter().flat_map(|&(_, studio)| studio).all(|level| (level * 16.0).fract() == 0.0), "rounded off the recording, so it can pass where its own levels would not");
		self.judged(|picture| self.compare(picture, points));
	}

	/// [`Shot::shows`] with a level read over 3 x 3 pixels, Studio's the mean of two recordings.
	#[track_caller]
	#[doc(hidden)]
	pub fn shows_in_threes(&'static self, points: &[([usize; 2], [f32; 3])]) {
		assert!(points.len() >= 4);
		self.judged(|picture| compared(points.iter().map(|&(at, studio)| (format!("{at:?}"), picture.mean(at, 3), studio))));
	}

	/// A pattern of thin lines has Studio's strength in the squares that reach `half` pixels from their middles: the mean level, held
	/// as any other, and the mean difference between neighbouring pixels, held to [`LINES`].
	#[track_caller]
	#[doc(hidden)]
	pub fn shows_lines(&'static self, squares: &[([usize; 2], usize, [f32; 2])]) {
		assert!(squares.len() >= 4);
		self.judged(|picture| {
			let mut verdict = Verdict { worst: 0.0, misses: Vec::new(), of: 0 };
			for &([x, y], half, studio) in squares {
				let side = 2 * half + 1;
				let gray = |column: usize, row: usize| picture.at(x - half + column, y - half + row)[..3].iter().map(|&level| f64::from(level)).sum::<f64>() / 3.0;
				let rows: Vec<Vec<f64>> = (0..side).map(|row| (0..side).map(|column| gray(column, row)).collect()).collect();
				let mean = rows.iter().flatten().sum::<f64>() / (side * side) as f64;
				let across: f64 = rows.iter().flat_map(|row| row.windows(2)).map(|pair| (pair[1] - pair[0]).abs()).sum();
				let down: f64 = rows.windows(2).flat_map(|pair| pair[0].iter().zip(&pair[1])).map(|(above, below)| (below - above).abs()).sum();
				let strength = (across + down) / (2 * side * (side - 1)) as f64;
				let (off, lines) = ((mean as f32 - studio[0]).abs(), (strength as f32 - studio[1]).abs());
				verdict.worst = verdict.worst.max(off).max(lines);
				verdict.of += 1;
				if off > MATCH || lines > LINES {
					verdict.misses.push(format!("[{x}, {y}]: mean {mean:.2}, lines {strength:.2}, Studio {studio:?}"));
				}
			}
			verdict
		});
	}

	/// [`Shot::shows`] with one more point, `open`, that is known to be past a match until its cause is found: every other point matches, and this
	/// one is off by more than a match allows and by at most `worst` in any channel. So it fails where the point gets worse, and where it matches
	/// again, as the test that is ignored for it can then run.
	#[track_caller]
	#[doc(hidden)]
	pub fn shows_but_one(&'static self, points: &[([usize; 2], [f32; 3])], open: ([usize; 2], [f32; 3]), worst: f32) {
		assert!(points.len() >= 4 && worst > MATCH);
		assert!(points.iter().chain([&open]).flat_map(|&(_, studio)| studio).all(|level| (level * 16.0).fract() == 0.0), "rounded off the recording");
		self.judged(|picture| {
			let mut verdict = self.compare(picture, points);
			let (at, studio) = open;
			let level = picture.level(at);
			let off = level.iter().zip(studio).map(|(level, studio)| (level - studio).abs()).fold(0.0, f32::max);
			verdict.of += 1;
			if off > worst {
				verdict.misses.push(format!("{at:?}: {level:.2?}, Studio {studio:?}: known to be off, but by no more than {worst}"));
			} else if off <= MATCH {
				verdict.misses.push(format!("{at:?}: {level:.2?}, Studio {studio:?}: it matches again, so the test ignored for it can run and this one can go"));
			}
			verdict
		});
	}

	fn compare(&self, picture: &Picture, points: &[([usize; 2], [f32; 3])]) -> Verdict {
		assert_eq!(picture.size(), (self.size.0 as usize, self.size.1 as usize));
		compared(points.iter().map(|&(at, studio)| (format!("{at:?}"), picture.level(at), studio)))
	}

	/// [`Shot::shows`] for a Terrain's water, which moves by itself: a point's level is its mean over [`MOMENTS`] pictures [`APART`] seconds
	/// apart, in the recordings and here.
	#[track_caller]
	#[doc(hidden)]
	pub fn shows_on_average(&self, points: &[([usize; 2], [f32; 3])]) {
		self.averaged(MOMENTS, points);
	}

	/// [`Shot::shows_on_average`] for a Terrain's grass, whose sway takes [`LONG`] pictures: two recordings of 24 were up to 2.8 of 255 apart.
	#[track_caller]
	#[doc(hidden)]
	pub fn shows_on_long_average(&self, points: &[([usize; 2], [f32; 3])]) {
		self.averaged(LONG, points);
	}

	#[track_caller]
	fn averaged(&self, moments: usize, points: &[([usize; 2], [f32; 3])]) {
		assert!(points.len() >= 4);
		self.held(|| {
			let (mut scene, request) = self.read();
			// (water and grass repeat: a picture two moments share is drawn once and counts twice)
			let mut drawn: Vec<([f32; 3], f32, f32)> = Vec::new();
			for moment in 0..moments {
				let time = moment as f32 * APART;
				let at = crate::scene::terrain::moves_at(&scene, time);
				match drawn.iter_mut().find(|(other, ..)| *other == at) {
					Some((.., count)) => *count += 1.0,
					None => drawn.push((at, time, 1.0)),
				}
			}
			let (mut sums, mut missing) = (vec![[0.0f32; 3]; points.len()], Vec::new());
			for (index, &(_, time, count)) in drawn.iter().enumerate() {
				crate::scene::terrain::advance(&mut scene, time);
				let (rgba, lacking) = self.render(&scene, request.clone(), index + 1 == drawn.len());
				let picture = Picture::of(&rgba, self.size.0);
				for (sum, &(at, _)) in sums.iter_mut().zip(points) {
					*sum = std::array::from_fn(|channel| sum[channel] + count * picture.level(at)[channel]);
				}
				missing = lacking;
			}
			let means = sums.iter().map(|sum| sum.map(|channel| channel / moments as f32));
			(compared(points.iter().zip(means).map(|(&(at, studio), mean)| (format!("{at:?}"), mean, studio))), missing)
		});
	}

	/// For Clouds, which stand elsewhere every minute and cover as much of the sky all the same: the mean of each band of rows over the pictures
	/// from all of `places` (studs east and south of the camera's own), in the recordings and here.
	#[track_caller]
	#[doc(hidden)]
	pub fn shows_from_places(&self, places: &[[f32; 2]], bands: &[(std::ops::Range<usize>, [f32; 3])]) {
		let View::LookAt { eye, target, fov } = self.camera else { panic!("{} is seen through its own Camera", self.scene) };
		self.held(|| {
			let (scene, request) = self.read();
			let (mut sums, mut missing) = (vec![[0.0f64; 3]; bands.len()], Vec::new());
			for (index, &[east, south]) in places.iter().enumerate() {
				let moved = |[x, y, z]: [f32; 3]| [x + east, y, z + south];
				let camera = CameraSpec::LookAt { eye: moved(eye), target: moved(target), fov };
				let (rgba, lacking) = self.render(&scene, ViewRequest { camera, ..request.clone() }, index + 1 == places.len());
				for (sum, (rows, _)) in sums.iter_mut().zip(bands) {
					let row = self.size.0 as usize * 4;
					for pixel in rgba[rows.start * row..rows.end * row].chunks_exact(4) {
						*sum = std::array::from_fn(|channel| sum[channel] + f64::from(pixel[channel]));
					}
				}
				missing = lacking;
			}
			let mean = |sum: &[f64; 3], rows: &std::ops::Range<usize>| sum.map(|channel| (channel / (rows.len() * self.size.0 as usize * places.len()) as f64) as f32);
			(compared(sums.iter().zip(bands).map(|(sum, (rows, studio))| (format!("rows {rows:?}"), mean(sum, rows), *studio))), missing)
		});
	}
}

/// Holds each level (where it was read, r-object's and Studio's) to [`MATCH`].
fn compared(levels: impl Iterator<Item = (String, [f32; 3], [f32; 3])>) -> Verdict {
	let mut verdict = Verdict { worst: 0.0, misses: Vec::new(), of: 0 };
	for (at, level, studio) in levels {
		let off = level.iter().zip(studio).map(|(level, studio)| (level - studio).abs()).fold(0.0, f32::max);
		verdict.worst = verdict.worst.max(off);
		verdict.of += 1;
		if off > MATCH {
			verdict.misses.push(format!("{at}: {level:.1?}, Studio {studio:?}"));
		}
	}
	verdict
}

// Unscored width diagnostic. Studio 0.751.0.7511587, Level21, studio-automation
// obj-effects-2/wave-1222/line-widths, sessions mxz048g4-789f and mxz0an5n-a46b, identical pictures.
// The points come from the scene geometry after recording. They include edges and cannot decide the
// separate audit-adornments cases. Keep those cases and their original points independent.
#[test]
#[ignore = "diagnostic: compare line widths against the recorded sweep"]
fn line_widths_at_four_distances_and_on_top() {
	static LINES: Shot = Shot::new("line-widths", [0.0, 5.0, 0.0], [0.0, 5.0, -10.0], 50.0).with_gui_scale(1.5);
	// At each projected midpoint, read a cross of 4x4 means. All three channels agree in both takes.
	// First column at 30 studs, Thickness 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 24.
	let rows: [([usize; 2], [f32; 17]); 28] = [
		([745, 128], [5.75, 5.75, 5.6875, 5.75, 5.6875, 5.8125, 5.6875, 5.8125, 5.625, 32.75, 22.625, 10.5, 5.875, 7.3125, 16.4375, 31.375, 25.0]),
		([745, 226], [5.625, 5.6875, 5.6875, 5.6875, 39.625, 5.625, 5.625, 5.6875, 5.75, 6.9375, 15.4375, 30.3125, 49.3125, 21.75, 9.9375, 6.375, 13.625]),
		([745, 325], [5.625, 5.6875, 5.625, 5.625, 26.125, 5.625, 5.5625, 5.625, 5.625, 55.8125, 35.6875, 19.375, 15.4375, 45.4375, 59.9375, 58.0625, 38.75]),
		([745, 423], [5.5625, 5.5625, 5.5, 5.5625, 55.1875, 5.4375, 5.5, 5.5625, 5.5625, 44.6875, 59.875, 59.8125, 59.875, 39.0625, 34.6875, 42.1875, 58.375]),
		([745, 522], [5.4375, 5.5, 5.5, 5.5, 61.1875, 5.4375, 5.4375, 5.5, 5.375, 63.8125, 66.75, 63.5625, 67.9375, 59.8125, 59.9375, 62.625, 67.375]),
		([745, 620], [5.375, 5.375, 5.375, 5.375, 88.0625, 5.375, 5.375, 5.3125, 5.4375, 67.625, 60.375, 61.9375, 71.875, 99.25, 84.125, 69.125, 60.9375]),
		([745, 719], [5.25, 5.375, 5.25, 5.375, 85.5, 5.25, 5.25, 5.3125, 5.25, 114.0, 114.25, 114.0625, 97.1875, 86.6875, 100.5625, 114.1875, 114.125]),
		([745, 817], [5.25, 5.125, 5.3125, 5.1875, 114.1875, 5.125, 5.25, 5.1875, 5.125, 145.5625, 142.9375, 127.375, 116.875, 117.8125, 129.3125, 144.5, 144.8125]),
		([745, 915], [5.0625, 5.125, 5.125, 5.125, 168.5, 5.1875, 5.125, 5.0625, 5.0625, 125.9375, 141.875, 162.875, 168.5625, 161.1875, 141.75, 134.8125, 140.6875]),
		([745, 1014], [5.0625, 5.0, 5.0, 5.0625, 221.0625, 5.125, 5.0, 5.0, 5.0625, 184.9375, 202.6875, 221.4375, 223.0, 201.625, 184.1875, 172.625, 168.5]),
		([745, 1112], [5.0, 5.0, 5.0, 5.0, 223.0, 46.1875, 5.0, 5.0, 5.0, 190.0, 209.5, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0]),
		([745, 1211], [5.0, 5.0, 5.0, 59.5, 223.0, 32.4375, 5.0, 5.0, 5.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0]),
		([745, 1309], [5.0, 5.0, 5.0, 98.25, 223.0, 114.0, 5.0, 5.0, 5.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0]),
		([745, 1408], [5.0, 5.0, 5.0, 223.0, 223.0, 171.0, 5.0, 5.0, 5.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0]),
		// Second column, 1, 4 and 12 at 5, 10, 20 and 30 studs, then 4 and 12 at 30 with AlwaysOnTop.
		([2077, 128], [5.6875, 5.8125, 5.75, 5.625, 7.0, 5.6875, 5.8125, 5.625, 5.75, 50.75, 36.25, 19.6875, 8.6875, 15.625, 30.8125, 49.5, 39.625]),
		([2077, 226], [5.6875, 5.6875, 5.6875, 5.625, 88.9375, 5.75, 5.625, 5.625, 5.625, 114.375, 111.9375, 93.25, 84.9375, 106.25, 114.25, 114.375, 113.0625]),
		([2077, 325], [5.625, 5.5625, 5.6875, 59.9375, 223.0, 47.75, 5.625, 5.5625, 5.5625, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0]),
		([2077, 423], [5.5, 5.625, 5.5, 5.4375, 21.3125, 5.5625, 5.5, 5.5, 5.5, 15.5, 30.625, 49.5, 38.875, 9.6875, 6.25, 13.625, 27.9375]),
		([2077, 522], [5.4375, 5.5, 5.4375, 5.4375, 95.4375, 5.3125, 5.4375, 5.5, 5.4375, 106.1875, 114.1875, 114.25, 112.9375, 84.9375, 87.4375, 103.375, 114.25]),
		([2077, 620], [5.4375, 5.375, 5.375, 56.0, 223.0, 59.75, 5.375, 5.375, 5.3125, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0]),
		([2077, 719], [5.3125, 5.25, 5.3125, 5.25, 48.25, 5.25, 5.25, 5.3125, 5.25, 9.375, 6.0, 13.8125, 28.0625, 41.3125, 23.1875, 10.6875, 5.875]),
		([2077, 817], [5.125, 5.25, 5.125, 5.25, 114.0, 5.1875, 5.125, 5.25, 5.125, 84.875, 87.6875, 103.375, 114.1875, 114.125, 97.875, 85.875, 86.3125]),
		([2077, 915], [5.1875, 5.0, 5.125, 17.125, 223.0, 60.6875, 5.125, 5.0625, 5.125, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0]),
		([2077, 1014], [5.0625, 5.0, 5.0625, 5.0625, 11.9375, 5.0, 5.0, 5.0, 5.0625, 41.0, 22.75, 10.3125, 5.5625, 25.5625, 44.625, 44.375, 25.375]),
		([2077, 1112], [5.0, 5.0, 5.0, 5.0, 100.1875, 5.0, 5.0, 5.0, 5.0, 114.0, 97.375, 85.5, 86.4375, 114.0, 114.0, 114.0, 100.75]),
		([2077, 1211], [5.0, 5.0, 5.0, 59.5, 223.0, 31.375, 5.0, 5.0, 5.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0]),
		([2077, 1309], [5.0, 5.0, 5.0, 5.0, 114.0, 5.0, 5.0, 5.0, 5.0, 98.25, 85.8125, 86.0625, 99.375, 114.0, 114.0, 102.0, 86.875]),
		([2077, 1408], [5.0, 5.0, 5.0, 60.75, 223.0, 16.4375, 5.0, 5.0, 5.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0, 223.0]),
	];
	let mut points = Vec::new();
	for ([x, y], levels) in rows {
		let across = (0..9).filter(|&i| i != 4).map(|i| [x + 4 * i - 16, y]);
		let down = (0..9).map(|i| [x, y + 4 * i - 16]);
		points.extend(down.chain(across).zip(levels).map(|(at, level)| (at, [level; 3])));
	}
	LINES.shows(&points);
}

/// The camera scenes' place files hold the Camera their script left, facing the way it looked: drawn through it, a scene whose
/// Camera keeps the default mode (Vertical) shows what the recording's own eye, target and field of view show, pixel for pixel. A
/// Camera put into a place file the wrong way round once drew such a scene from behind.
#[test]
fn a_scene_drawn_through_its_own_camera_is_seen_as_the_recording_saw_it() {
	static THROUGH: Shot = Shot::installed_through_its_camera("audit-camera-camera-fieldofview-20");
	static GIVEN: Shot = Shot::installed("audit-camera-camera-fieldofview-20", [0.0, 5.0, 20.0], [0.0, 5.0, 0.0], 20.0);
	let (through, given) = (THROUGH.picture(), GIVEN.picture());
	assert_eq!(through.size(), given.size());
	let (width, height) = through.size();
	let differ = (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).filter(|&(x, y)| through.at(x, y) != given.at(x, y)).count();
	assert_eq!(differ, 0, "{differ} of {} pixels differ", width * height);
}

/// A map missing for any reason but a download that isn't here and didn't come now is a failure: the sun's test on ClayRoofTiles once
/// passed with no word of whether it had compared its 21 fronts.
#[test]
fn a_test_that_compares_nothing_passes_only_for_a_download_that_did_not_come() {
	let refused = |id: u64| format!("rbxassetid://{id}: HTTP 429");
	let none_here = |_: &str| false;
	assert_eq!(roblox_file("Part.Decal: decal: rbxassetid://12: offline and not cached"), Some("rbxassetid://12"));
	assert_eq!(roblox_file("rbxasset://textures/sky/sky512_up.tex not found"), Some("rbxasset://textures/sky/sky512_up.tex"));
	assert_eq!(roblox_file("file:///images/a.png not found"), None);
	let why = left_out(&[refused(1), refused(2), refused(3), refused(4)], none_here).expect("four refused downloads");
	assert!(why.contains("rbxassetid://1: HTTP 429") && why.ends_with("and 1 more"), "{why}");
	let stored = left_out(&[refused(1), refused(2)], |file| file == "rbxassetid://2").expect_err("one of them is on this machine");
	assert!(stored.contains("1 of 2") && stored.contains("rbxassetid://2 is in this machine's asset store"), "{stored}");
	assert!(left_out(&["rbxasset://textures/a.png not found".into()], none_here).is_err(), "an install's file is not a download");
	assert!(left_out(&["a map nobody names".into()], none_here).is_err());
}
