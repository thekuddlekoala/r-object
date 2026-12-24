//! What Roblox's documentation states about how surfaces and effects draw, one test per sentence it quotes.
//! The pages are those of create.roblox.com/docs, from github.com/Roblox/creator-docs at 922ac3d7.

use glam::{Affine3A, Quat, Vec3};
use rbx_dom_weak::InstanceBuilder;
use rbx_dom_weak::types::{Color3, ContentId, Enum, NumberRange, NumberSequence, NumberSequenceKeypoint, Ref, Variant, Vector3};

use super::fixture_state::{FixtureState, file_uri};
use super::camera::{Camera, CameraSpec};
use super::particles::{ParticleVertex, quads, simulate};
use super::vfx_docs_tests::play;
use super::{Background, ViewRequest};
use crate::scene::build::{ModelBuilder, PartSpec, cframe};
use crate::scene::extract::extract;
use crate::scene::playback::{Action, Emit, Motion, MotionKey, Playback};
use crate::scene::{ParticleEmitter, Scene};

/// A camera at +Z looking along -Z: +X is right on the screen and +Y up.
fn front() -> Camera {
	CameraSpec::LookAt { eye: [0.0, 0.0, 20.0], target: [0.0; 3], fov: 70.0 }.place(None, 512, 512)
}

/// The emitter `builder` makes on an attachment of a part standing at `frame`, with one particle `age` seconds old.
fn one_particle(frame: Affine3A, age: f32, builder: InstanceBuilder) -> ParticleEmitter {
	let mut model = ModelBuilder::new("Docs");
	let holder = model.part(&PartSpec { name: "Holder".into(), cframe: frame, ..Default::default() });
	let attachment = model.child(holder, InstanceBuilder::new("Attachment"));
	model.child(attachment, builder.with_property("Rate", 0.0f32));
	let mut emitter = extract(&model.into_document()).particles.remove(0);
	emitter.bursts = vec![(age, 1)];
	emitter
}

/// How far the top edge of the one particle's picture is turned clockwise on the screen, in degrees.
#[doc(hidden)]
pub fn turned_clockwise(emitter: &ParticleEmitter) -> f32 {
	let mut vertices: Vec<ParticleVertex> = Vec::new();
	quads(emitter, &simulate(emitter), &front(), 1.0, None, &mut vertices);
	let corner = |u: f32, v: f32| vertices.iter().find(|vertex| (vertex.uv[0] - u).abs() < 1e-5 && (vertex.uv[1] - v).abs() < 1e-5).map(|vertex| Vec3::from(vertex.position)).expect("a corner");
	let top = (corner(0.0, 0.0) + corner(1.0, 0.0)) * 0.5 - (corner(0.0, 1.0) + corner(1.0, 1.0)) * 0.5;
	top.x.atan2(top.y).to_degrees()
}

/// The one particle, just born, of an emitter on an attachment of a part standing at `frame`: its turn on the screen (degrees
/// anticlockwise, of the picture's top edge) and whether the picture is mirrored, seen from +Z.
fn born(frame: Affine3A, builder: InstanceBuilder) -> (f32, bool) {
	let emitter = one_particle(frame, 0.0, builder);
	let mut vertices: Vec<ParticleVertex> = Vec::new();
	quads(&emitter, &simulate(&emitter), &front(), 1.0, None, &mut vertices);
	let corner = |u: f32, v: f32| vertices.iter().find(|vertex| (vertex.uv[0] - u).abs() < 1e-5 && (vertex.uv[1] - v).abs() < 1e-5).map(|vertex| Vec3::from(vertex.position)).expect("a corner");
	// the image's right (u) and down (v) on the screen: a picture as drawn has v clockwise of u, a mirrored one anticlockwise
	let (u, v) = (corner(1.0, 0.0) - corner(0.0, 0.0), corner(0.0, 1.0) - corner(0.0, 0.0));
	(-turned_clockwise(&emitter), u.x * v.y - u.y * v.x > 0.0)
}

/// ParticleEmitter.Rotation and ParticleEmitter.RotSpeed: a newborn particle's turn on the screen. Studio turns the
/// picture anticlockwise by Rotation, and by RotSpeed times the life the particle has left, so it is born at Rotation + RotSpeed ·
/// Lifetime and a positive RotSpeed turns it clockwise to its Rotation (the documentation calls Rotation clockwise; Studio turns it
/// the other way). A VelocityPerpendicular card moving away from the camera is drawn as a camera-facing one; one moving towards it
/// shows the picture mirrored, turned the other way by the same amount. Scene: fixtures/particle-angles.luau, each case's turn
/// against its Rotation 0 twin's in a client's picture (two takes, alike to 0.05°). Recording:
/// automation/inbox-r-object-52/particle-angles/20261219-123844.
#[test]
fn a_new_particle_is_turned_as_recorded() {
	let up = Affine3A::IDENTITY;
	let towards = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
	let away = Affine3A::from_rotation_x(-std::f32::consts::FRAC_PI_2);
	// (where the attachment points, Rotation, RotSpeed, Lifetime, the recorded turn, mirrored)
	let recorded: [(Affine3A, f32, f32, f32, f32, bool); 15] = [
		(up, 30.0, 0.0, 1.0, 30.5, false),
		(up, -60.0, 0.0, 1.0, -60.5, false),
		(up, 0.0, 90.0, 1.0, 91.5, false),
		(up, 0.0, 90.0, 0.5, 45.8, false),
		(up, 30.0, 90.0, 1.0, 121.4, false),
		(up, 0.0, -90.0, 1.0, -90.6, false),
		(up, 0.0, 45.0, 2.0, 91.55, false),
		(towards, 0.0, 0.0, 1.0, -1.5, true),
		(towards, 30.0, 0.0, 1.0, -31.4, true),
		(towards, 0.0, 90.0, 1.0, -90.95, true),
		(towards, 30.0, 90.0, 1.0, -120.35, true),
		(away, 0.0, 0.0, 1.0, 0.0, false),
		(away, 30.0, 0.0, 1.0, 30.6, false),
		(away, 0.0, 90.0, 1.0, 91.55, false),
		(away, 30.0, 90.0, 1.0, 121.45, false),
	];
	for (frame, rotation, rot_speed, lifetime, turn, mirrored) in recorded {
		let moving = frame != up;
		let builder = InstanceBuilder::new("ParticleEmitter")
			.with_property("Rotation", NumberRange::new(rotation, rotation))
			.with_property("RotSpeed", NumberRange::new(rot_speed, rot_speed))
			.with_property("Lifetime", NumberRange::new(lifetime, lifetime))
			.with_property("Speed", NumberRange::new(if moving { 0.001 } else { 0.0 }, if moving { 0.001 } else { 0.0 }))
			.with_property("Orientation", Enum::from_u32(if moving { 3 } else { 0 }));
		let (drawn, flipped) = born(frame, builder);
		let gap = (drawn - turn + 180.0).rem_euclid(360.0) - 180.0;
		assert!(gap.abs() < 2.0 && flipped == mirrored, "Rotation {rotation}, RotSpeed {rot_speed}, Lifetime {lifetime}, VelocityPerpendicular {moving} (towards {}): turned {drawn}, mirrored {flipped}; recorded {turn}, {mirrored}", frame == towards);
	}
}

/// ParticleEmitter.Acceleration: "It is defined using a Vector3 to determine the acceleration on the global X/Y/Z axes and is measured
/// in studs per second squared." So it is for a free emitter. A LockedToPart one accelerates its particles along its own axes, its part's or
/// its attachment's: of 200 particles sped up by 40 along Y for their second, 5 studs before the camera with that axis turned at it, client
/// 0.751 counted 101 still before it locked, and all of them free.
#[test]
fn acceleration_is_on_the_worlds_axes_or_a_locked_emitters_own() {
	let turned = Affine3A::from_rotation_translation(Quat::from_rotation_z(1.2), Vec3::new(1.0, 2.0, 3.0));
	for (locked, fallen) in [(false, Vec3::new(1.0, -3.0, 3.0)), (true, turned.transform_point3(Vec3::new(0.0, -5.0, 0.0)))] {
		let emitter = one_particle(turned, 1.0, InstanceBuilder::new("ParticleEmitter").with_property("Lifetime", NumberRange::new(4.0, 4.0)).with_property("Speed", NumberRange::new(0.0, 0.0)).with_property("Acceleration", Vector3::new(0.0, -10.0, 0.0)).with_property("LockedToPart", locked));
		let at = simulate(&emitter)[0].position;
		assert!(at.distance(fallen) < 1e-3, "LockedToPart {locked}: {at}");
	}
}

/// A part moved 10 studs a second along X, by the physics or by its CFrame, with an emitter that emits one particle at 0.5 s: the
/// scene at 1.5 s.
fn shed(physics: bool, inheritance: f32) -> Scene {
	let mut model = ModelBuilder::new("Docs");
	let holder = model.part(&PartSpec { name: "Holder".into(), ..Default::default() });
	let attachment = model.child(holder, InstanceBuilder::new("Attachment"));
	model.child(
		attachment,
		InstanceBuilder::new("ParticleEmitter")
			.with_name("Shed")
			.with_property("Rate", 0.0f32)
			.with_property("Lifetime", NumberRange::new(4.0, 4.0))
			.with_property("Speed", NumberRange::new(0.0, 0.0))
			.with_property("VelocityInheritance", inheritance),
	);
	let mut document = model.into_document();
	let key = |at: f32| MotionKey { at, cframe: vec![at * 10.0, 0.0, 0.0], easing: Some("Linear".into()), ..Default::default() };
	let motion = vec![Motion { target: "Docs.Holder".into(), keys: vec![key(0.0), key(2.0)], physics_from: physics.then_some(0.0), ..Default::default() }];
	let actions = vec![Action { at: 0.5, target: "Docs.Holder.Attachment.Shed".into(), emit: Some(Emit::Count(1)), ..Default::default() }];
	let playback = Playback { time: 1.5, motion, actions, ..Default::default() };
	play(&mut document, playback)
}

/// ParticleEmitter.VelocityInheritance: "A value of 0 means that no velocity is inherited, while a value of 1 means the particle will
/// have the exact same speed as the parent BasePart."
#[test]
fn particles_inherit_their_parts_velocity() {
	for (physics, inheritance, x) in [(true, 1.0f32, 15.0f32), (true, 0.5, 10.0), (true, 0.0, 5.0), (false, 1.0, 5.0)] {
		let scene = shed(physics, inheritance);
		let particles = simulate(&scene.particles[0]);
		assert_eq!(particles.len(), 1);
		assert!((particles[0].position.x - x).abs() < 0.2, "physics {physics}, VelocityInheritance {inheritance}: {}", particles[0].position);
	}
}

/// An instance to make, once or with another property each time (an `InstanceBuilder` is neither read nor cloned).
#[derive(Clone)]
#[doc(hidden)]
pub struct Made {
	#[doc(hidden)]
	pub class: &'static str,
	name: Option<&'static str>,
	properties: Vec<(&'static str, Variant)>,
}

impl Made {
	#[doc(hidden)]
	pub fn new(class: &'static str) -> Self {
		Self { class, name: None, properties: Vec::new() }
	}

	#[doc(hidden)]
	pub fn with_name(mut self, name: &'static str) -> Self {
		self.name = Some(name);
		self
	}

	/// With this value for `property`, in place of the one it had.
	#[doc(hidden)]
	pub fn with_property(mut self, property: &'static str, value: impl Into<Variant>) -> Self {
		self.properties.retain(|(name, _)| *name != property);
		self.properties.push((property, value.into()));
		self
	}
}

impl From<Made> for InstanceBuilder {
	fn from(made: Made) -> Self {
		made.properties.into_iter().fold(InstanceBuilder::new(made.class).with_name(made.name.unwrap_or(made.class)), |builder, (name, value)| builder.with_property(name, value))
	}
}

/// A renderer of its own with a folder for the images and meshes a test makes.
#[doc(hidden)]
pub struct Studio {
	#[doc(hidden)]
	pub renderer: super::Renderer,
	state: FixtureState,
}

#[doc(hidden)]
pub const SIDE: usize = 96;

/// The folder a Studio made without an install has for Roblox's content: empty, but for what a test puts there.
const NO_INSTALL: &str = "no-roblox-install";

/// An uncompressed DDS file `width` pixels wide of these RGBA pixels.
#[doc(hidden)]
pub fn dds(width: u32, pixels: &[[u8; 4]]) -> Vec<u8> {
	let mut bytes = b"DDS ".to_vec();
	let mut word = |value: u32| bytes.extend_from_slice(&value.to_le_bytes());
	[124, 0x100f, pixels.len() as u32 / width, width, width * 4, 0, 1].into_iter().for_each(&mut word);
	(0..11).for_each(|_| word(0));
	[32, 0x41, 0, 32, 0x0000_00ff, 0x0000_ff00, 0x00ff_0000, 0xff00_0000].into_iter().for_each(&mut word);
	[0x1000, 0, 0, 0, 0].into_iter().for_each(&mut word);
	bytes.extend(pixels.iter().flatten());
	bytes
}

impl Studio {
	#[doc(hidden)]
	pub fn new(name: &str) -> Self {
		Self::with(name, true)
	}

	/// One that finds no Roblox install's content: what it draws takes nothing from Roblox's files.
	#[doc(hidden)]
	pub fn without_an_install(name: &str) -> Self {
		Self::with(name, false)
	}

	fn with(name: &str, install: bool) -> Self {
		let state = FixtureState::new(name);
		let mut config = r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(state.path()) };
		if !install {
			let empty = state.path().join(NO_INSTALL);
			std::fs::create_dir(&empty).unwrap();
			config.studio_content = Some(empty);
		}
		Self { renderer: super::Renderer::new(super::test_gpu(), r_object_assets::Assets::new(config)).expect("a renderer"), state }
	}

	#[doc(hidden)]
	pub fn file(&self, name: &str, bytes: &[u8]) -> ContentId {
		let path = self.state.path().join(name);
		std::fs::write(&path, bytes).unwrap();
		ContentId::from(file_uri(&path).as_str())
	}

	/// Puts a flat image of one colour where an install has `rbxasset://{path}`, for a Studio made without one.
	#[doc(hidden)]
	pub fn installed_flat(&self, path: &str, color: [u8; 4]) {
		let path = self.state.path().join(NO_INSTALL).join(path);
		std::fs::create_dir_all(path.parent().unwrap()).unwrap();
		std::fs::write(path, dds(16, &[color; 256])).unwrap();
	}

	/// An image `width` pixels wide of these RGBA pixels.
	#[doc(hidden)]
	pub fn image(&self, name: &str, width: u32, pixels: &[[u8; 4]]) -> ContentId {
		self.file(name, &dds(width, pixels))
	}

	/// A flat image of one colour.
	#[doc(hidden)]
	pub fn flat(&self, name: &str, color: [u8; 4]) -> ContentId {
		self.image(name, 16, &[color; 256])
	}

	/// The scene `model` makes, seen from -Z over `background` with `light` set on its environment: the red of each pixel.
	fn red(&self, model: ModelBuilder, background: f32, light: impl FnOnce(&mut crate::scene::Environment)) -> Vec<u8> {
		self.picture(&lit(model, light), background).iter().step_by(4).copied().collect()
	}

	#[doc(hidden)]
	pub fn picture(&self, scene: &Scene, background: f32) -> Vec<u8> {
		self.view(scene, background).0
	}

	/// What a picture of the scene could not draw as it should, and why.
	#[doc(hidden)]
	pub fn missing(&self, scene: &Scene) -> Vec<String> {
		self.view(scene, 0.0).1
	}

	fn view(&self, scene: &Scene, background: f32) -> (Vec<u8>, Vec<String>) {
		let request = ViewRequest { width: SIDE as u32, height: SIDE as u32, camera: CameraSpec::LookAt { eye: [0.0, 0.0, -10.0], target: [0.0; 3], fov: 30.0 }, background: Background::Color([background; 3]), bloom: false, ..Default::default() };
		let (images, stats) = self.renderer.render(scene, std::slice::from_ref(&request)).unwrap();
		(images[0].rgba.clone(), stats.missing)
	}
}

/// The scene of `model` in the dark: no ambient, no sun, no sky, until `light` sets some.
#[doc(hidden)]
pub fn lit(model: ModelBuilder, light: impl FnOnce(&mut crate::scene::Environment)) -> Scene {
	let mut scene = extract(&model.into_document());
	let environment = &mut scene.environment;
	(environment.ambient, environment.outdoor_ambient, environment.brightness) = (Vec3::ZERO, Vec3::ZERO, 0.0);
	(environment.environment_diffuse_scale, environment.environment_specular_scale) = (0.0, 0.0);
	environment.global_shadows = false;
	light(environment);
	scene
}

#[doc(hidden)]
pub fn daylight(environment: &mut crate::scene::Environment) {
	environment.ambient = Vec3::splat(0.5);
}

fn pixel(picture: &[u8], x: usize, y: usize) -> i32 {
	picture[y * SIDE + x] as i32
}

/// A plate 4 studs wide facing the camera at -Z, with `decal` on it.
fn plate(decal: InstanceBuilder) -> ModelBuilder {
	let mut model = ModelBuilder::new("Docs");
	let plate = model.part(&PartSpec { name: "Plate".into(), size: Vec3::new(4.0, 4.0, 1.0), ..Default::default() });
	model.child(plate, decal.with_property("Face", Enum::from_u32(5)));
	model
}

/// Decal.Rotation: "This property controls the rotation angle of the decal texture in degrees. Rotation is applied to the UV
/// coordinates in the clockwise direction." Coordinates a quarter turn on clockwise show the image's top half at the face's left.
#[test]
fn a_decals_rotation_turns_its_uvs_clockwise() {
	let studio = Studio::new("rotation");
	let top: Vec<[u8; 4]> = (0..256).map(|index| if index < 128 { [255; 4] } else { [0, 0, 0, 255] }).collect();
	let image = studio.image("top.dds", 16, &top);
	let shown = |rotation: f32| {
		let picture = studio.red(plate(InstanceBuilder::new("Decal").with_property("Texture", image.clone()).with_property("Rotation", rotation)), 0.0, daylight);
		// the middle of the face's top, right, bottom and left half
		[(48, 34), (62, 48), (48, 62), (34, 48)].map(|(x, y)| pixel(&picture, x, y) > 60)
	};
	assert_eq!(shown(0.0).map(|lit| lit as u8)[0], 1);
	assert_eq!(shown(0.0).map(|lit| lit as u8)[2], 0);
	let quarter = shown(90.0);
	assert!(quarter[3] && !quarter[1], "top, right, bottom, left: {quarter:?}");
	let half = shown(180.0);
	assert!(half[2] && !half[0], "top, right, bottom, left: {half:?}");
}

#[doc(hidden)]
pub fn morning(environment: &mut crate::scene::Environment) {
	(environment.clock_time, environment.geographic_latitude, environment.brightness) = (9.0, 30.0, 2.0);
}

/// Decal.NormalMap: "A normal map perturbs the surface normals used in lighting calculations"; SurfaceAppearance.NormalMap: "normals
/// pointing towards the right side of the screen should appear more red, and normals pointing towards the top side ... more green".
#[test]
fn a_decals_normal_map_turns_its_surface() {
	let studio = Studio::new("normals");
	let color = studio.flat("color.dds", [255; 4]);
	let shown = |name: &str, normal: [u8; 3], rotation: f32| {
		let map = studio.flat(name, [normal[0], normal[1], normal[2], 255]);
		let decal = InstanceBuilder::new("Decal").with_property("ColorMap", color.clone()).with_property("NormalMap", map).with_property("Rotation", rotation);
		pixel(&studio.red(plate(decal), 0.0, morning), 48, 48)
	};
	let up = shown("up.dds", [127, 235, 190], 0.0);
	assert!((shown("down.dds", [127, 20, 190], 180.0) - up).abs() <= 3, "a map turned half round leans the other way");
}

/// SurfaceAppearance.NormalMap: "This range is stretched slightly from -1 to 1 so that a byte value of 127 maps to exactly 0.", and "A
/// uniform (127, 127, 255) image translates to a completely flat normal map".
#[test]
fn a_normal_map_of_127_127_255_is_flat() {
	let studio = Studio::new("flat-normal");
	let quad = studio.file("quad.mesh", &super::vertex_colour_tests::quad_mesh([255; 4]));
	let (color, flat) = (studio.flat("color.dds", [255; 4]), studio.flat("flat.dds", [127, 127, 255, 255]));
	let shown = |normal: bool, spun: f32| {
		let mut model = ModelBuilder::new("Docs");
		// the sun grazes the quad, where a normal off by 1/255 shows most
		let sun = super::environment::sun_direction(9.0, 30.0);
		let across = sun.cross(Vec3::Y).normalize();
		let facing = (across + sun * 0.03).normalize();
		let turned = Affine3A::from_quat(Quat::from_rotation_arc(Vec3::NEG_Z, if facing.z < 0.0 { facing } else { (sun * 0.03 - across).normalize() }) * Quat::from_rotation_z(spun));
		let body = model.part(&PartSpec { class: "MeshPart", name: "Quad".into(), size: Vec3::new(4.0, 4.0, 0.001), cframe: turned, ..Default::default() });
		model.set(body, "MeshId", quad.clone());
		model.set(body, "InitialSize", Vector3::new(4.0, 4.0, 0.0));
		let mut appearance = InstanceBuilder::new("SurfaceAppearance").with_property("ColorMap", color.clone());
		if normal {
			appearance = appearance.with_property("NormalMap", flat.clone());
		}
		model.child(body, appearance);
		let picture = studio.red(model, 0.0, |environment| {
			morning(environment);
			environment.brightness = 30.0;
		});
		pixel(&picture, 48, 48)
	};
	// turned half round in its own plane it leans the same way only if it doesn't lean
	let half = std::f32::consts::PI;
	let (none, flat) = ([shown(false, 0.0), shown(false, half)], [shown(true, 0.0), shown(true, half)]);
	assert!(none[0] > 30, "lit: {none:?}");
	assert!(none.iter().chain(&flat).all(|lit| (lit - none[0]).abs() <= 1), "no map {none:?}, a flat one {flat:?}");
}

/// BasePart.Reflectance: "a value of 1 indicates the part should fully reflect. Reflectance is not affected by Transparency unless the
/// part is fully transparent, in which case reflectance will not render at all." Unmodified Studio in Edit mode shows otherwise for a part
/// seen through: an orange SmoothPlastic pane at Transparency 0.99 and Reflectance 1 before a wall half black and half white reads 11 of 255
/// in red over the black and 209 over the white, and at 0.8 and 0.6 36 and 203 (two takes each, the side set see_reflect, studio-public-api
/// 0.751.0.7511587): what is behind shows through it as through a part without Reflectance. A recording of what Roblox does, which this holds
/// r-object to over the page's line; an opaque part does fully reflect, and a fully transparent one reflects nothing, as the page says.
#[test]
fn a_see_through_part_shows_what_is_behind_its_mirror() {
	let studio = Studio::new("reflectance");
	let over = |reflectance: f32, transparency: f32, background: f32| {
		let mut model = ModelBuilder::new("Docs");
		model.part(&PartSpec { name: "Pane".into(), size: Vec3::new(4.0, 4.0, 1.0), reflectance, transparency, ..Default::default() });
		pixel(&studio.red(model, background, daylight), 48, 48)
	};
	let shows = |reflectance: f32, transparency: f32| over(reflectance, transparency, 1.0) - over(reflectance, transparency, 0.0);
	assert!(shows(1.0, 0.99) > 150, "behind a nearly clear mirror the background shows, as Studio's 11 against 209: {}", shows(1.0, 0.99));
	assert!((shows(1.0, 0.6) - shows(0.0, 0.6)).abs() <= 3, "as much as behind a part without Reflectance: {} against {}", shows(1.0, 0.6), shows(0.0, 0.6));
	assert!(shows(1.0, 0.0).abs() <= 1, "an opaque full mirror hides it: {}", shows(1.0, 0.0));
	assert!(over(1.0, 1.0, 0.0) < 5, "a fully transparent part reflects nothing");
}

/// MeshType: "The mesh is a prism.", "The mesh is a pyramid.", "The mesh is a parallel ramp."; Enum.MeshType.RightAngleRamp: "The mesh is a
/// right angle ramp."; Enum.MeshType.CornerWedge: "The mesh is a corner wedge." All five types are deprecated. Studio draws the corner
/// wedge, and nothing at all for the other four, no mesh and no shadow (3d-surface/audit-special-mesh/2026-12-18-203639-ed8836): a
/// recording of what Roblox does, which this holds r-object to over the one-line summaries.
#[test]
fn the_older_mesh_types() {
	let studio = Studio::new("mesh-types");
	let covered = |mesh_type: u32, turned: f32| {
		let mut model = ModelBuilder::new("Docs");
		let body = model.part(&PartSpec { name: "Body".into(), size: Vec3::splat(1.5), cframe: Affine3A::from_rotation_y(turned), color: [255; 3], ..Default::default() });
		model.child(body, InstanceBuilder::new("SpecialMesh").with_property("MeshType", Enum::from_u32(mesh_type)));
		studio.red(model, 0.0, daylight).iter().filter(|&&red| red > 20).count() as f32
	};
	let side = std::f32::consts::FRAC_PI_2;
	let (front, across) = (covered(6, 0.0), covered(6, side));
	let seen = (covered(11, 0.0) / front, covered(11, side) / across);
	assert!((seen.0 - 0.5).abs() < 0.18 && (seen.1 - 0.5).abs() < 0.18, "a corner wedge covers {seen:?} of a block from its front and side");
	let empty = super::docs_meshes_tests::on_a_floor(&studio, None);
	assert!(super::docs_meshes_tests::on_a_floor(&studio, Some(11)).furthest(&empty) > 60, "a corner wedge and its shadow show");
	for (mesh_type, name) in [(7, "prism"), (8, "pyramid"), (9, "parallel ramp"), (10, "right angle ramp")] {
		assert_eq!((covered(mesh_type, 0.0), covered(mesh_type, side)), (0.0, 0.0), "a {name} covers nothing from its front and side");
		assert!(super::docs_meshes_tests::on_a_floor(&studio, Some(mesh_type)).furthest(&empty) <= 2, "a {name} leaves the floor as it is, with no shadow");
	}
}

/// Beam.Texture: "If this property is not set, the beam will be displayed as a solid line; this also occurs when the texture is set to
/// an invalid content ID or the image associated with the texture has not yet loaded."; Trail.Texture: the same, "as a solid plane".
#[test]
fn a_beam_or_trail_without_its_image_is_solid() {
	let studio = Studio::new("strips");
	for class in ["Beam", "Trail"] {
		let shown = |texture: Option<&str>| {
			let mut model = ModelBuilder::new("Docs");
			let holder = model.part(&PartSpec { name: "Holder".into(), transparency: 1.0, ..Default::default() });
			let ends: Vec<Ref> = [-1.5f32, 1.5].iter().map(|&x| model.child(holder, InstanceBuilder::new("Attachment").with_property("CFrame", cframe(Affine3A::from_translation(if class == "Beam" { Vec3::X * x } else { Vec3::Y * x }))))).collect();
			let mut strip = InstanceBuilder::new(class).with_property("Transparency", NumberSequence { keypoints: vec![NumberSequenceKeypoint::new(0.0, 0.0, 0.0), NumberSequenceKeypoint::new(1.0, 0.0, 0.0)] }).with_property("FaceCamera", class == "Beam").with_property("LightInfluence", 0.0f32);
			if class == "Beam" {
				strip = strip.with_property("Width0", 2.0f32).with_property("Width1", 2.0f32);
			}
			if let Some(texture) = texture {
				strip = strip.with_property("Texture", ContentId::from(texture));
			}
			let strip = model.child(holder, strip);
			model.set(strip, "Attachment0", ends[0]);
			model.set(strip, "Attachment1", ends[1]);
			let mut scene = lit(model, daylight);
			for trail in &mut scene.trails {
				let point = |time: f32, x: f32, starts_strip: bool| crate::scene::trails::TrailPoint { time, position0: Vec3::new(x, 1.5, 0.0), position1: Vec3::new(x, -1.5, 0.0), starts_strip };
				(trail.points, trail.time) = (vec![point(0.0, -1.5, true), point(0.1, 1.5, false)], 0.1);
			}
			studio.picture(&scene, 0.0)
		};
		let (solid, broken) = (shown(None), shown(Some("rbxassetid://1")));
		assert!(solid[(48 * SIDE + 48) * 4] > 100, "{class} without a texture");
		assert!(solid == broken, "{class}: a texture that doesn't load draws as none");
	}
}

/// Particles, beams and trails lit by the world take the sky's light from all sides alike, whichever way they face, as a world GUI does
/// (common.wgsl `even_light`): under a sky white in one image of six they read the same whichever of the six it is.
#[test]
fn particles_beams_and_trails_take_the_skys_light_from_every_side_alike() {
	let studio = Studio::new("even-sky");
	let image = |name: &str, level: u8| String::from(studio.flat(name, [level, level, level, 255]).as_str());
	let (white, black) = (image("white", 255), image("black", 0));
	let blank = ContentId::from(white.as_str());
	for class in ["ParticleEmitter", "Beam", "Trail"] {
		let seen: Vec<i32> = (0..6)
			.map(|side| {
				let mut model = ModelBuilder::new("Docs");
				let holder = model.part(&PartSpec { name: "Holder".into(), transparency: 1.0, cast_shadow: false, ..Default::default() });
				let ends: Vec<Ref> = [-1.5f32, 1.5].iter().map(|&x| model.child(holder, InstanceBuilder::new("Attachment").with_property("CFrame", cframe(Affine3A::from_translation(if class == "Beam" { Vec3::X * x } else { Vec3::Y * x }))))).collect();
				let mut strip = InstanceBuilder::new(class).with_property("LightInfluence", 1.0f32).with_property("Texture", blank.clone());
				if class != "ParticleEmitter" {
					strip = strip.with_property("Transparency", NumberSequence { keypoints: vec![NumberSequenceKeypoint::new(0.0, 0.0, 0.0), NumberSequenceKeypoint::new(1.0, 0.0, 0.0)] }).with_property("FaceCamera", class == "Beam");
				}
				if class == "Beam" {
					strip = strip.with_property("Width0", 2.0f32).with_property("Width1", 2.0f32);
				}
				let strip = model.child(holder, strip);
				if class != "ParticleEmitter" {
					model.set(strip, "Attachment0", ends[0]);
					model.set(strip, "Attachment1", ends[1]);
				}
				let mut scene = lit(model, |environment| {
					environment.environment_diffuse_scale = 1.0;
					let skybox = std::array::from_fn(|index| if index == side { white.clone() } else { black.clone() });
					environment.sky = Some(crate::scene::environment::Sky { skybox, celestial_bodies_shown: false, star_count: 0, ..Default::default() });
				});
				for trail in &mut scene.trails {
					let point = |time: f32, x: f32, starts_strip: bool| crate::scene::trails::TrailPoint { time, position0: Vec3::new(x, 1.5, 0.0), position1: Vec3::new(x, -1.5, 0.0), starts_strip };
					(trail.points, trail.time) = (vec![point(0.0, -1.5, true), point(0.1, 1.5, false)], 0.1);
				}
				for emitter in &mut scene.particles {
					(emitter.bursts, emitter.rate, emitter.speed, emitter.size_keys) = (vec![(0.5, 1)], 0.0, (0.0, 0.0), vec![(0.0, 2.0, 0.0), (1.0, 2.0, 0.0)]);
				}
				studio.picture(&scene, 0.0)[(48 * SIDE + 48) * 4] as i32
			})
			.collect();
		let (least, most) = (seen.iter().min().unwrap(), seen.iter().max().unwrap());
		assert!(*least > 60 && most - least <= 1, "{class}: {seen:?}");
	}
}

/// Lighting's fog takes a particle by its corners' distances and a beam by each pixel's own: in a black fog from 10 to 10.6 studs a
/// square whose middle is 10 studs off and whose corners are 10.4 shows one level all over, less than the middle of a beam as large.
#[test]
fn fog_takes_a_particle_by_its_corners_and_a_beam_by_its_pixels() {
	let studio = Studio::new("corner-fog");
	let blank = ContentId::from(studio.flat("white", [255; 4]).as_str());
	let seen = |class: &str| -> [i32; 3] {
		let mut model = ModelBuilder::new("Docs");
		let holder = model.part(&PartSpec { name: "Holder".into(), transparency: 1.0, cast_shadow: false, ..Default::default() });
		let ends: Vec<Ref> = [-2.0f32, 2.0].iter().map(|&x| model.child(holder, InstanceBuilder::new("Attachment").with_property("CFrame", cframe(Affine3A::from_translation(if class == "Beam" { Vec3::X * x } else { Vec3::ZERO }))))).collect();
		let mut shown = InstanceBuilder::new(class).with_property("LightInfluence", 0.0f32).with_property("Texture", blank.clone());
		if class == "Beam" {
			shown = shown.with_property("Transparency", NumberSequence { keypoints: vec![NumberSequenceKeypoint::new(0.0, 0.0, 0.0), NumberSequenceKeypoint::new(1.0, 0.0, 0.0)] }).with_property("FaceCamera", true).with_property("Width0", 4.0f32).with_property("Width1", 4.0f32);
		}
		// (in a part a particle starts anywhere inside it, in an Attachment at its middle)
		let shown = model.child(if class == "Beam" { holder } else { ends[0] }, shown);
		if class == "Beam" {
			model.set(shown, "Attachment0", ends[0]);
			model.set(shown, "Attachment1", ends[1]);
		}
		let mut scene = lit(model, |environment| (environment.fog_color, environment.fog_start, environment.fog_end) = (Vec3::ZERO, 10.0, 10.6));
		for emitter in &mut scene.particles {
			(emitter.bursts, emitter.rate, emitter.speed, emitter.size_keys) = (vec![(0.5, 1)], 0.0, (0.0, 0.0), vec![(0.0, 2.0, 0.0), (1.0, 2.0, 0.0)]);
		}
		let picture = studio.picture(&scene, 0.0);
		// the middle, half way to a corner and nearly at it
		[48, 64, 80].map(|at: usize| picture[(at * SIDE + at) * 4] as i32)
	};
	let (square, beam) = (seen("ParticleEmitter"), seen("Beam"));
	assert!(square[0] > 5 && square.iter().all(|level| (level - square[0]).abs() <= 1), "{square:?}");
	assert!(beam[0] > beam[1] + 8 && beam[1] > beam[2] + 60 && beam[0] > square[0] + 60, "{beam:?} and {square:?}");
}

/// HandleAdornment.AlwaysOnTop on an ImageHandleAdornment: "If true, forces this adornment to render on top of all 3D objects in the
/// workspace."; ImageHandleAdornment.ImageContent: "The rendered image is tinted by the inherited HandleAdornment.Color3 property".
#[test]
fn an_image_adornment_always_on_top_shows_through_a_wall() {
	let studio = Studio::new("image-on-top");
	let white = studio.flat("white.dds", [255; 4]);
	let image = |on_top: bool, z_index: i32| InstanceBuilder::new("ImageHandleAdornment").with_property("Image", white.clone()).with_property("Size", rbx_dom_weak::types::Vector2::new(3.0, 3.0)).with_property("AlwaysOnTop", on_top).with_property("ZIndex", z_index);
	let shown = |builder: InstanceBuilder, wall: bool| {
		let mut model = ModelBuilder::new("Docs");
		let root = model.model;
		if wall {
			model.part(&PartSpec { name: "Wall".into(), size: Vec3::new(6.0, 6.0, 0.5), cframe: Affine3A::from_translation(Vec3::new(0.0, 0.0, -3.0)), color: [0; 3], ..Default::default() });
		}
		let target = model.part(&PartSpec { name: "Target".into(), size: Vec3::splat(0.2), transparency: 1.0, ..Default::default() });
		let adornment = model.child(root, builder.with_property("Color3", Color3::new(1.0, 1.0, 1.0)));
		model.set(adornment, "Adornee", target);
		pixel(&studio.red(model, 0.0, daylight), 48, 48)
	};
	assert!(shown(image(false, 1), false) > 60, "the image shows without a wall");
	assert!(shown(image(false, 1), true) < 10, "behind the wall without AlwaysOnTop");
	assert!(shown(image(true, -1), true) < 10, "ZIndex -1 overrides AlwaysOnTop");
	assert!(shown(image(true, 1), true) > 60, "on top of the wall");
}

/// LineHandleAdornment.Thickness: "The thickness of the line in pixels."
#[test]
fn a_line_is_as_many_pixels_wide_near_and_far() {
	let studio = Studio::new("line");
	for away in [0.0f32, 40.0] {
		let mut model = ModelBuilder::new("Docs");
		let root = model.model;
		let target = model.part(&PartSpec { name: "Target".into(), size: Vec3::splat(0.2), transparency: 1.0, cframe: Affine3A::from_translation(Vec3::Z * away), ..Default::default() });
		let upright = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2) * Affine3A::from_translation(Vec3::Z * 50.0);
		let line = model.child(root, InstanceBuilder::new("LineHandleAdornment").with_property("Length", 100.0f32).with_property("Thickness", 6.0f32).with_property("CFrame", cframe(upright)).with_property("Color3", Color3::new(1.0, 1.0, 1.0)));
		model.set(line, "Adornee", target);
		let picture = studio.red(model, 0.0, |_| {});
		let wide = (0..SIDE).filter(|&x| pixel(&picture, x, 48) > 100).count() as i32;
		assert!((wide - 6).abs() <= 1, "{wide} pixels wide, {away} studs further away");
	}
}

/// SelectionSphere: "a ring/outline in addition to a surface": the outline's middle is empty.
#[test]
fn a_selection_spheres_outline_is_a_ring() {
	let studio = Studio::new("ring");
	let mut model = ModelBuilder::new("Docs");
	let root = model.model;
	let target = model.part(&PartSpec { name: "Target".into(), size: Vec3::splat(3.0), transparency: 1.0, ..Default::default() });
	let sphere = model.child(root, InstanceBuilder::new("SelectionSphere").with_property("Color3", Color3::new(1.0, 1.0, 1.0)));
	model.set(sphere, "Adornee", target);
	let picture = studio.red(model, 0.0, |_| {});
	assert!(pixel(&picture, 48, 48) < 10);
	assert!((0..48).any(|x| pixel(&picture, x, 48) > 100) && (49..SIDE).any(|x| pixel(&picture, x, 48) > 100));
}

/// ParticleEmitter.Speed: "changing Speed does not affect active particles and they retain whatever speed they already have"; Lifetime:
/// "existing particles will stay active until their randomly chosen lifetime ends"; Rotation: "existing particles maintain the rotation at
/// which they were originally emitted"; RotSpeed: "changing this property doesn't affect active particles".
#[test]
fn particles_keep_what_they_were_emitted_with() {
	let mut model = ModelBuilder::new("Docs");
	let holder = model.part(&PartSpec { name: "Holder".into(), ..Default::default() });
	let attachment = model.child(holder, InstanceBuilder::new("Attachment"));
	model.child(
		attachment,
		InstanceBuilder::new("ParticleEmitter")
			.with_name("Jet")
			.with_property("Rate", 0.0f32)
			.with_property("Lifetime", NumberRange::new(4.0, 4.0))
			.with_property("Speed", NumberRange::new(2.0, 2.0))
			.with_property("Rotation", NumberRange::new(10.0, 10.0))
			.with_property("RotSpeed", NumberRange::new(5.0, 5.0)),
	);
	let mut document = model.into_document();
	let target = "Docs.Holder.Attachment.Jet";
	let change = |property: &str, value: f32| (property.to_string(), serde_json::json!([value, value]));
	let actions = vec![
		Action { at: 0.5, target: target.into(), emit: Some(Emit::Count(1)), ..Default::default() },
		Action { at: 1.0, target: target.into(), set: [change("Lifetime", 0.5), change("Speed", 9.0), change("Rotation", 70.0), change("RotSpeed", 50.0)].into(), ..Default::default() },
		Action { at: 1.25, target: target.into(), emit: Some(Emit::Count(1)), ..Default::default() },
	];
	let playback = Playback { time: 1.5, actions, ..Default::default() };
	let particles = simulate(&play(&mut document, playback).particles[0]);
	assert_eq!(particles.len(), 2, "the older one outlives the shorter Lifetime");
	let (older, newer) = (&particles[0], &particles[1]);
	assert!((older.velocity.length() - 2.0).abs() < 1e-3 && (newer.velocity.length() - 9.0).abs() < 1e-3, "{} and {}", older.velocity, newer.velocity);
	// turned by the life each has left (a_new_particle_is_turned_as_recorded): 10 + 5 · 3 and 70 + 50 · 0.25
	assert!((older.rotation - 25.0).abs() < 0.2 && (newer.rotation - 82.5).abs() < 0.6, "turned {} and {}", older.rotation, newer.rotation);
}

/// Union mesh data (CSGMDL version 2, XOR-obfuscated as the mesh crate reads it) of one quad of these corners facing `normal`.
#[doc(hidden)]
pub fn one_face_union(corners: [Vec3; 4], normal: Vec3) -> Vec<u8> {
	const KEY: [u8; 31] = [86, 46, 110, 88, 49, 32, 48, 4, 52, 105, 12, 119, 12, 1, 94, 0, 26, 96, 55, 105, 29, 82, 43, 7, 79, 36, 89, 101, 83, 4, 122];
	let mut bytes = b"CSGMDL".to_vec();
	let word = |bytes: &mut Vec<u8>, value: u32| bytes.extend_from_slice(&value.to_le_bytes());
	word(&mut bytes, 2);
	bytes.extend_from_slice(&[0xAB; 32]);
	word(&mut bytes, 4);
	word(&mut bytes, 84);
	for (index, corner) in corners.iter().enumerate() {
		for value in corner.to_array().into_iter().chain(normal.to_array()) {
			bytes.extend_from_slice(&value.to_le_bytes());
		}
		bytes.extend_from_slice(&[255; 4]);
		word(&mut bytes, index as u32 % 6 + 1);
		bytes.extend_from_slice(&[0; 8 + 16]);
		for value in [1.0f32, 0.0, 0.0] {
			bytes.extend_from_slice(&value.to_le_bytes());
		}
		bytes.extend_from_slice(&[0; 16]);
	}
	word(&mut bytes, 6);
	let winding = if (corners[1] - corners[0]).cross(corners[2] - corners[0]).dot(normal) > 0.0 { [0u32, 1, 2, 0, 2, 3] } else { [0, 2, 1, 0, 3, 2] };
	for index in winding {
		word(&mut bytes, index);
	}
	for (offset, byte) in bytes.iter_mut().enumerate() {
		*byte ^= KEY[offset % KEY.len()];
	}
	bytes
}

/// G:parts/solid-modeling: "PartOperations always have boxmapped UVs, which means each face will have the material/texture/decal from
/// one direction (one of -x, +x, -y, +y, -z, +z) applied to it." A union's one slanted face, seen from -Z, with a white Front (-Z) decal
/// and a red Top (+Y) decal drawn after it: it takes the Front one alone while it faces more to -Z than up, the Top one alone once it
/// faces more up.
#[test]
fn a_unions_face_takes_the_decal_of_one_direction() {
	let studio = Studio::new("union-boxmap");
	let (white, red) = (studio.flat("white.dds", [255; 4]), studio.flat("red.dds", [255, 0, 0, 255]));
	let shown = |normal: Vec3| {
		let along = Vec3::X.cross(normal).normalize();
		let corners = [-Vec3::X - along, Vec3::X - along, Vec3::X + along, -Vec3::X + along];
		let extent = corners.iter().fold(Vec3::ZERO, |most, corner| most.max(corner.abs())) * 2.0;
		let mut model = ModelBuilder::new("Docs");
		let root = model.model;
		let union = model.child(
			root,
			InstanceBuilder::new("UnionOperation")
				.with_property("CFrame", cframe(Affine3A::IDENTITY))
				.with_property("Size", Vector3::new(extent.x, extent.y, extent.z))
				.with_property("InitialSize", Vector3::new(extent.x, extent.y, extent.z))
				.with_property("UsePartColor", true)
				.with_property("Color", Color3::new(0.0, 0.0, 0.0))
				.with_property("MeshData", rbx_dom_weak::types::BinaryString::from(one_face_union(corners, normal))),
		);
		for (face, image) in [(5u32, &white), (1, &red)] {
			model.child(union, InstanceBuilder::new("Decal").with_property("Texture", image.clone()).with_property("Face", Enum::from_u32(face)));
		}
		let picture = studio.picture(&lit(model, daylight), 0.0);
		let at = (48 * SIDE + 48) * 4;
		(picture[at] as i32, picture[at + 1] as i32)
	};
	let (red_front, green_front) = shown(Vec3::new(0.0, 0.6, -0.8));
	assert!(green_front > 100 && red_front > 100, "facing more to -Z: the white Front decal alone, red {red_front} green {green_front}");
	let (red_top, green_top) = shown(Vec3::new(0.0, 0.8, -0.6));
	assert!(red_top > 100 && green_top < 30, "facing more up: the red Top decal, red {red_top} green {green_top}");
}

/// Smoke.Size: "determines the size of the newly emit smoke particles. Unlike Smoke.Color, this property will not change the size of existing
/// particles." A Smoke whose Size goes from 1 to 10 at 2 s, at 2.5 s: its puffs from before are as large as those of a Smoke kept at 1,
/// those emitted since larger.
#[test]
fn smoke_puffs_keep_the_size_they_were_emitted_at() {
	let puffs = |changed: bool| {
		let mut model = ModelBuilder::new("Docs");
		let holder = model.part(&PartSpec { name: "Holder".into(), ..Default::default() });
		model.child(holder, InstanceBuilder::new("Smoke").with_name("Puffs").with_property("Size", 1.0f32).with_property("RiseVelocity", 2.0f32));
		let mut document = model.into_document();
		let actions = if changed { vec![Action { at: 2.0, target: "Docs.Holder.Puffs".into(), set: [("Size".to_string(), serde_json::json!(10.0))].into(), ..Default::default() }] } else { Vec::new() };
		let playback = Playback { time: 2.5, actions, ..Default::default() };
		simulate(&play(&mut document, playback).particles[0])
	};
	let (kept, changed) = (puffs(false), puffs(true));
	assert_eq!(kept.len(), changed.len());
	let (mut older, mut newer) = (0, 0);
	for (kept, changed) in kept.iter().zip(&changed) {
		assert!((kept.age - changed.age).abs() < 1e-4, "the same puffs: ages {} and {}", kept.age, changed.age);
		if changed.age > 0.5 + 1e-3 {
			older += 1;
			assert!((changed.size - kept.size).abs() < 1e-3, "a puff {} s old: {} against {}", changed.age, changed.size, kept.size);
		} else if changed.age < 0.5 - 1e-3 {
			newer += 1;
			assert!(changed.size > kept.size + 4.0, "a puff {} s old: {} against {}", changed.age, changed.size, kept.size);
		}
	}
	assert!(older > 3 && newer > 1, "{older} older and {newer} newer puffs");
}
