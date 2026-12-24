//! A Roblox model → the scene description the renderer draws.
//!
//! [`load`] reads `.rbxm` / `.rbxmx` / `.rbxl` / `.rbxlx`, alone or in a `.rbx` archive, into a DOM, [`extract`] walks it into a
//! [`Scene`]: every visible part with its geometry, material and surface decorations, the lights,
//! and the environment (Lighting, Sky, Atmosphere, post effects). Asset URIs stay unresolved here;
//! the renderer fetches and decodes them through its caches.

#[doc(hidden)]
pub mod adornments;
pub mod bones;
pub mod beams;
pub mod build;
pub mod character;
pub mod chrome;
pub mod collision;
#[doc(hidden)]
pub mod constraints;
pub mod environment;
pub mod extract {
    #[doc(hidden)]
    pub mod in_scene;
    /// `Enum.MeshType` values
    pub mod mesh_type;
    #[allow(unused_imports)]
    pub(crate) use crate::scene::load::Document;
    #[allow(unused_imports)]
    pub(crate) use crate::scene::extract::in_scene::{current_seed, walk_stops};
    #[allow(unused_imports)]
    pub(crate) use crate::scene::props;
}
pub mod follow;
pub mod guis {
    #[doc(hidden)]
    pub mod in_scene;
    #[allow(unused_imports)]
    pub(crate) use crate::scene::guis::in_scene::{Gui, SkippedGui};
    #[allow(unused_imports)]
    pub(crate) use crate::scene::{Scene, props};
}
pub mod legacy {
    #[doc(hidden)]
    pub mod in_scene;
}
pub mod load;
#[doc(hidden)]
pub mod nonfinite;
pub mod particles;
pub mod playback {
    #[doc(hidden)]
    pub mod in_scene;
    #[allow(unused_imports)]
    pub(crate) use crate::scene::playback::in_scene::{Birth, Births, Change, resolve};
    #[allow(unused_imports)]
    pub(crate) use crate::scene::load::Document;
    #[allow(unused_imports)]
    pub(crate) use anyhow::bail;
}
pub mod terrain;
pub mod camera;
pub mod props;
pub mod trails;

use std::sync::Arc;

use glam::{Affine3A, Vec3};

pub use adornments::Adorned;
pub use bones::Skeleton;
pub use beams::Beam;
pub use environment::Environment;
pub use particles::ParticleEmitter;
pub use trails::Trail;

/// Parts up to this Transparency draw as opaque ones, ambient occlusion included (ao-transparency:
/// 0.005 and 0.01 as 0; 0.015 blends), and only those and Glass take Highlights
/// (vfx-highlight-transparent: 0.01 highlighted, 0.015 not). Anything past it is transparent: in a Roblox
/// 0.747 client a flat MeshPart whose vertex alpha fades from 255 in its middle to 0 at its rim is a solid
/// disc at 0, 0.005 and 0.01 and a soft glow from 0.0101 up, Neon or Plastic, one- or two-sided; a texture
/// at alpha 64 the same, and an untextured card blends with the wall behind it from 0.0101.
pub const OPAQUE_TRANSPARENCY: f32 = 0.01;

/// Where a part's Transparency cuts its shadows (docs/rendering.md "Shadows and Transparency"): below
/// it the sun's and local lights' full shadow, from it up none, whatever the Material (the engine,
/// 0.747: plates 0.00005 apart cast the sun's full shadow up to 0.74795 and none from 0.748).
pub const SHADOW_CUT_TRANSPARENCY: f32 = 0.748;

/// Whether a part at this Transparency casts shadows ([`SHADOW_CUT_TRANSPARENCY`]; below 0 too).
pub fn casts_shadow(transparency: f32) -> bool {
	transparency < SHADOW_CUT_TRANSPARENCY
}

/// The Transparency up to which a part draws as an opaque one: [`OPAQUE_TRANSPARENCY`], none for a part of a
/// Humanoid's model ([`Part::in_character`]). A Roblox 0.747 client draws a character part's own texture alpha as
/// its coverage from Transparency 0.00001 up, its sun shadow cut by it too (fixtures/texture-alpha-avatars.luau:
/// a Head, an Accessory's Handle, a part of the model and one a Model further down, each under a white image at
/// alpha 0, show the wall behind them at 0.00001 and cast nothing; alone, a MeshPart shows the image's stored
/// white up to 0.01 and casts its whole shadow).
pub fn opaque_transparency(part: &Part) -> f32 {
	if part.in_character { 0.0 } else { OPAQUE_TRANSPARENCY }
}

/// Whether a MeshPart's mesh is an `EditableMesh` as the engine emulator records it (a `file://` FileMesh
/// snapshot under its state dir's `editable-meshes`, rewritten whenever the mesh changes). A Roblox client
/// casts no shadow from such a part, the sun's or local lights', opaque or not, whatever its CastShadow
/// (fixtures/texture-alpha.luau and fixtures/leaf-shadows.luau in a 0.747 client: a quad, a closed box and a
/// textured quad, and a part given the mesh with ApplyMesh); a file mesh's part casts.
pub fn is_editable_mesh_uri(uri: &str) -> bool {
	uri.starts_with("file://") && (uri.contains("/editable-meshes/") || uri.contains("\\editable-meshes\\"))
}

/// The attribute that makes a part shadow-only, set to the boolean `true` ([`Part::shadow_only`]):
/// a hint to this renderer alone, which the Roblox engine does not know.
pub const SHADOW_ONLY: &str = "RObjectShadowOnly";

/// The Lighting attribute that draws a scene without the sun's shadow maps, set to the boolean `true`
/// ([`Environment::sun_shadow_maps`]): a hint to this renderer alone, which the Roblox engine does not know.
pub const NO_SUN_SHADOW_MAPS: &str = "RObjectNoSunShadowMaps";

/// Per-part incremental edit recorded by [`extract::kept::KeptWalk`] so [`crate::render::live_gpu::LiveGpuCache`]
/// can update GPU scene data in O(dirty) without holding strong `Arc<Part>` clones (letting `KeptWalk`
/// mutate `Part` and `Skeleton` in place with zero heap allocations).
#[derive(Clone, Copy, Debug, Default)]
#[doc(hidden)]
pub struct LivePartEdit {
	pub cframe: bool,
	pub tiling: bool,
	pub transparency: bool,
	pub skeleton: bool,
	pub full: bool,
	pub old_transparency: Option<f32>,
	pub lightgrid_dirty: bool,
	pub local_filler_dirty: bool,
	pub new_uid: u64,
}

/// Frame-level incremental part delta attached to a `KeptWalk`-owned [`Scene`].
#[derive(Clone, Debug, Default)]
#[doc(hidden)]
pub struct LiveSceneEdits {
	pub walk_id: u64,
	pub generation: u64,
	pub resized: bool,
	pub removed_filler: bool,
	pub removed_local_filler: bool,
	pub parts: Vec<(usize, LivePartEdit)>,
	/// Populated on frame 0 (`generation == 0`) and on any `resized` frame so `LiveGpuCache`
	/// matches unchanged parts by stable `u64` UID without retaining strong `Arc<Part>` clones.
	pub part_uids: Vec<u64>,
}

/// Wrapper around `Option<LiveSceneEdits>` that is transparent to `PartialEq` and `Debug` so
/// scene equality checks (`R_OBJECT_LIVE_CHECK`, unit tests) remain completely unaffected.
/// Cloning a [`Scene`] drops the delta (`Self(None)`) so only direct `&Scene` borrows from
/// `KeptWalk` can take the `LiveSceneEdits` fast path.
#[doc(hidden)]
#[derive(Default)]
pub struct SceneLiveEdits(#[doc(hidden)] pub Option<LiveSceneEdits>);

impl Clone for SceneLiveEdits {
	fn clone(&self) -> Self {
		Self(None)
	}
}

impl PartialEq for SceneLiveEdits {
	fn eq(&self, _other: &Self) -> bool {
		true
	}
}

impl std::fmt::Debug for SceneLiveEdits {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str("..")
	}
}

/// One list per effect instance, with each ancestor's path shared by its descendants.
pub type Lineage = Arc<[Arc<str>]>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scene {
	pub parts: Vec<Arc<Part>>,
	pub lights: Vec<Light>,
	/// Beams (ribbons between two attachments), drawn with the transparent geometry.
	pub beams: Vec<Beam>,
	/// Highlights (fill and outline over their adornee's parts), drawn over the finished image.
	pub highlights: Vec<Highlight>,
	/// Glass parts at Transparency 1 or more that a Highlight keeps drawing as Glass, a disabled one
	/// too (indices into `parts`; notes/materials.md "Glass").
	pub kept_glass: Vec<usize>,
	/// Particle emitters (the renderer simulates their particles).
	pub particles: Vec<ParticleEmitter>,
	/// Trails (ribbons left by moving attachments: only a playback moves them).
	pub trails: Vec<Trail>,
	/// SurfaceGuis and BillboardGuis (their content drawn by r-interface).
	pub guis: Vec<guis::Gui>,
	/// GUIs present in the file that extraction skipped (disabled, missing adornee, etc.).
	pub skipped_guis: Vec<guis::SkippedGui>,
	pub environment: Environment,
	/// The place's own camera, its Workspace's CurrentCamera.
	pub camera: Option<camera::CameraInstance>,
	/// MaterialService: the material generation and the MaterialVariants parts can use.
	pub materials: Materials,
	/// Things the extraction skipped or could not represent (unsupported classes, odd values).
	pub warnings: Vec<String>,
	/// Each emitter's, beam's and trail's path to the paths of what holds it, the file's topmost
	/// first and its own last (`Document::lineage`): the lints group by what holds an instance
	/// without reading its path back (crate::lint).
	pub lineage: std::collections::HashMap<String, Lineage>,
	/// Drawn again and again with its poses changing (a live preview scrubbing an animation): each
	/// skinned part keeps one vertex buffer, written over for a new pose, instead of a cached copy per
	/// pose (allocated and uploaded anew), and its parts' meshes and materials are looked up on the
	/// rendering thread (its first render or a prefetch loads them; render::each_part). Its renders
	/// and prefetches must not overlap one another.
	pub live: bool,
	/// The path segment of the Folder holding another file's world drawn around the model
	/// (`--map`, [`load::Document::add_setting`]): drawn, never framed ([`Scene::framing_subject`]).
	pub setting: Option<String>,
	/// The moment drawn, seconds after its playback's start (0 for a still).
	pub time: f32,
	/// Drawn as a running game draws it (a recording of play, the playback's `play`): a
	/// SurfaceAppearance map that cannot be loaded is left out, where Studio's edit mode hides the part
	/// (measured in a playtest 2026-10-16: refused, unauthorized and missing Color, Normal and Metalness
	/// maps all draw; notes/render.md "SurfaceAppearance").
	pub play: bool,
	/// Its world was made by a script r-object ran (a `.luau` input), not read from a place or model file. See-through
	/// parts tied in distance and size draw the one made first on top when a script made them, and the one later in the
	/// file on top when they were read from one (render: the blended order's ties).
	pub scripted: bool,
	/// The folder its job's caller works in ([`load::Document::relative_to`]): r-interface's release program is started
	/// there (render::r_interface). None: the process's own.
	pub folder: Option<std::path::PathBuf>,
	/// Incremental per-frame part edit list populated by [`extract::kept::KeptWalk`] for O(dirty) live GPU updates.
	/// The terrain drawn into `parts`, kept to draw its water and grass at other times (terrain::advance)
	pub terrain: Option<std::sync::Arc<terrain::Drawn>>,
	#[doc(hidden)]
	pub live_edits: SceneLiveEdits,
}

impl Scene {
	/// The scene as a ViewportFrame draws it (notes/render.md "ViewportFrames"): lit by the frame's own
	/// light alone ([`Environment::viewport_frame`]), its parts without local lights, Highlights,
	/// GUIs, particles, beams or trails.
	pub fn in_viewport_frame(&mut self, lighting: environment::ViewportLighting) {
		self.environment = Environment::viewport_frame(lighting);
		self.keep_parts_only();
	}

	/// Gives the scene another MaterialService (a place's, lent), its ViewportFrames' worlds too: a Roblox client
	/// draws a frame's world with the place's materials, as it draws the place (fixtures/screen-guis.luau
	/// "vp-metal-ladder" in a 0.747 client: a place without a MaterialService, Metal and DiamondPlate in a frame as
	/// the pre-2022 set draws them, the world's alike).
	pub fn take_materials(&mut self, materials: &Materials) {
		for viewport in self.guis.iter_mut().flat_map(|gui| gui.viewports.iter_mut()).filter(|viewport| viewport.has_world()) {
			if viewport.scene.materials != *materials {
				std::sync::Arc::make_mut(&mut viewport.scene).materials = materials.clone();
			}
		}
		self.materials = materials.clone();
	}

	/// Lights the scene by `environment`. What its ViewportFrames show turns with it: their Skies have the angle of Lighting's
	/// Sky, so a frame read under another Lighting is brought up to date here ([`Scene::turn_viewport_skies`]).
	pub fn set_environment(&mut self, environment: Environment) {
		self.environment = environment;
		self.turn_viewport_skies();
	}

	/// Gives the Sky in each ViewportFrame the SkyboxOrientation of Lighting's Sky, none without one
	/// (https://create.roblox.com/docs/environment/skybox#orientation). Only a frame whose angle differs is copied.
	#[doc(hidden)]
	pub fn turn_viewport_skies(&mut self) {
		let angle = self.environment.sky.as_ref().map_or(Vec3::ZERO, |sky| sky.skybox_orientation);
		for viewport in self.guis.iter_mut().flat_map(|gui| gui.viewports.iter_mut()) {
			if viewport.scene.environment.sky.as_ref().is_none_or(|sky| sky.skybox_orientation == angle) {
				continue;
			}
			let environment = &mut std::sync::Arc::make_mut(&mut viewport.scene).environment;
			let lighting = environment.viewport.as_mut().and_then(|lighting| lighting.sky.as_mut());
			for sky in environment.sky.as_mut().into_iter().chain(lighting) {
				sky.skybox_orientation = angle;
			}
		}
	}

	/// Whether the scene holds what a ViewportFrame leaves out (local lights, Highlights and the Glass
	/// they keep, GUIs, particles, beams, trails).
	#[doc(hidden)]
	pub fn has_more_than_parts(&self) -> bool {
		!(self.lights.is_empty() && self.highlights.is_empty() && self.kept_glass.is_empty() && self.guis.is_empty() && self.particles.is_empty() && self.beams.is_empty() && self.trails.is_empty())
	}

	/// Leaves out what a ViewportFrame does not draw ([`Scene::has_more_than_parts`]).
	#[doc(hidden)]
	pub fn keep_parts_only(&mut self) {
		self.lights.clear();
		self.highlights.clear();
		self.kept_glass.clear();
		self.guis.clear();
		self.skipped_guis.clear();
		self.particles.clear();
		self.beams.clear();
		self.trails.clear();
	}

	/// What an orbit frames when the scene has a setting ([`Scene::setting`]): its parts, particles,
	/// beams and trails outside it, nothing else. `None` without a setting.
	pub fn framing_subject(&self) -> Option<Scene> {
		let setting = self.setting.as_deref()?;
		let under = format!("{setting}.");
		let outside = |path: &str| path != setting && !path.starts_with(&under);
		Some(Scene {
			parts: self.parts.iter().filter(|part| outside(&part.path)).cloned().collect(),
			particles: self.particles.iter().filter(|emitter| outside(&emitter.path)).cloned().collect(),
			beams: self.beams.iter().filter(|beam| outside(&beam.path)).cloned().collect(),
			trails: self.trails.iter().filter(|trail| outside(&trail.path)).cloned().collect(),
			environment: self.environment.clone(),
			..Default::default()
		})
	}

	/// World-space bounds of every part (each part's oriented box), `None` for an empty scene.
	pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
		let mut min = Vec3::splat(f32::INFINITY);
		let mut max = Vec3::splat(f32::NEG_INFINITY);
		for part in &self.parts {
			let half = part.size * 0.5;
			let extent = part.cframe.matrix3.abs() * glam::Vec3A::from(half);
			let center = Vec3::from(part.cframe.translation);
			min = min.min(center - Vec3::from(extent));
			max = max.max(center + Vec3::from(extent));
		}
		(min.x <= max.x).then_some((min, max))
	}

	/// The box of what is at or under an instance (`--focus`): `path` dotted from the file's root, or
	/// its last names (`Head`, `Armor.Torso`). Its parts' boxes, else (an effect whose parts draw
	/// nothing) its emitters' places and its beams' and trails' ends, at least a stud across; None
	/// when nothing is there.
	pub fn bounds_at(&self, path: &str) -> Option<(Vec3, Vec3)> {
		let path = path.trim_matches('.');
		let (under, last, inside) = (format!("{path}."), format!(".{path}"), format!(".{path}."));
		let at = |other: &str| other == path || other.starts_with(&under) || other.ends_with(&last) || other.contains(&inside);
		let mut boxes: Vec<(Vec3, Vec3)> = self
			.parts
			.iter()
			.filter(|part| at(&part.path))
			.map(|part| {
				let extent = Vec3::from(part.cframe.matrix3.abs() * glam::Vec3A::from(part.size * 0.5));
				let center = Vec3::from(part.cframe.translation);
				(center - extent, center + extent)
			})
			.collect();
		if boxes.is_empty() {
			let point = |cframe: &Affine3A, half: Vec3| {
				let center = Vec3::from(cframe.translation);
				(center - half, center + half)
			};
			boxes.extend(self.particles.iter().filter(|emitter| at(&emitter.path)).map(|emitter| point(&emitter.cframe, emitter.size * 0.5)));
			boxes.extend(self.beams.iter().filter(|beam| at(&beam.path)).flat_map(|beam| [point(&beam.attachment0, Vec3::ZERO), point(&beam.attachment1, Vec3::ZERO)]));
			boxes.extend(self.trails.iter().filter(|trail| at(&trail.path)).flat_map(|trail| [point(&trail.cframe0, Vec3::ZERO), point(&trail.cframe1, Vec3::ZERO)]));
		}
		let (low, high) = boxes.into_iter().reduce(|(low, high), (min, max)| (low.min(min), high.max(max)))?;
		let (middle, half) = ((low + high) * 0.5, ((high - low) * 0.5).max(Vec3::splat(0.5)));
		Some((middle - half, middle + half))
	}

	/// Bounds for framing the camera and fitting the shadow map: [`Scene::bounds`] without extreme
	/// outliers, parts whose centre lies more than ten times the 90th-percentile distance (and at
	/// least 50 studs) from the median centre — a place's kill brick a million studs below the map
	/// would otherwise shrink everything else to a dot.
	pub fn framing_bounds(&self) -> Option<(Vec3, Vec3)> {
		self.framing_bounds_drawn(&[])
	}

	/// [`Scene::framing_bounds`] by what each part draws: `drawn[i]` is part i's drawn box in its own
	/// space, its box where `None`. A mesh can reach far outside its part's box (a SpecialMesh's file
	/// mesh at its Scale: an accessory's Handle) or fill little of it (a sword's thin blade).
	pub fn framing_bounds_drawn(&self, drawn: &[Option<(Vec3, Vec3)>]) -> Option<(Vec3, Vec3)> {
		let world_box = |index: usize, part: &Part| {
			let half = part.size * 0.5;
			let (low, high) = match drawn.get(index) {
				Some(Some(drawn)) => *drawn,
				_ => (-half, half),
			};
			let center = Vec3::from(part.cframe.transform_point3a(glam::Vec3A::from((low + high) * 0.5)));
			let extent = Vec3::from(part.cframe.matrix3.abs() * glam::Vec3A::from((high - low) * 0.5));
			(center - extent, center + extent)
		};
		let union = |parts: &mut dyn Iterator<Item = (usize, &Arc<Part>)>| {
			let mut min = Vec3::splat(f32::INFINITY);
			let mut max = Vec3::splat(f32::NEG_INFINITY);
			for (index, part) in parts {
				let (low, high) = world_box(index, part);
				min = min.min(low);
				max = max.max(high);
			}
			(min.x <= max.x).then_some((min, max))
		};
		if self.parts.len() <= 8 {
			return union(&mut self.parts.iter().enumerate());
		}
		let centers: Vec<Vec3> = self.parts.iter().map(|part| Vec3::from(part.cframe.translation)).collect();
		let median = |axis: usize| {
			let mut values: Vec<f32> = centers.iter().map(|center| center[axis]).collect();
			// the value sorting puts at the middle, found without sorting them all (a 10,636-part map's clip frames)
			let middle = values.len() / 2;
			*values.select_nth_unstable_by(middle, f32::total_cmp).1
		};
		let middle = Vec3::new(median(0), median(1), median(2));
		let mut distances: Vec<f32> = centers.iter().map(|center| center.distance(middle)).collect();
		let tenth = distances.len() * 9 / 10;
		let limit = (*distances.select_nth_unstable_by(tenth, f32::total_cmp).1 * 10.0).max(50.0);
		let mut kept = self.parts.iter().enumerate().filter(|(index, _)| centers[*index].distance(middle) <= limit);
		union(&mut kept).or_else(|| union(&mut self.parts.iter().enumerate()))
	}
}

#[derive(Clone, Debug, PartialEq)]
pub struct Part {
	/// Dotted path from the model root, for diagnostics and `inspect`.
	pub path: String,
	pub class: String,
	/// The part's CFrame (rotation + position), without its size.
	pub cframe: Affine3A,
	pub size: Vec3,
	pub geometry: Geometry,
	/// Part colour, sRGB 0..1.
	pub color: Vec3,
	/// `Enum.Material` value: the one it is drawn as, which on a FileMesh or a MeshType Head isn't always its own.
	pub material: u32,
	/// The part's own `Material` where `material` isn't it: its Decals and Textures shine by it ([`Part::decal_material`]).
	pub own_material: Option<u32>,
	pub material_variant: String,
	pub transparency: f32,
	pub reflectance: f32,
	/// CastShadow, false for a MeshPart showing an EditableMesh ([`is_editable_mesh_uri`]).
	pub cast_shadow: bool,
	/// The [`SHADOW_ONLY`] attribute: nothing of the part is drawn, and with CastShadow it casts an
	/// opaque part's shadows at any Transparency.
	pub shadow_only: bool,
	pub double_sided: bool,
	/// `MeshPart.TextureID` / `SpecialMesh.TextureId`.
	pub texture: Option<String>,
	/// `SpecialMesh.VertexColor` (multiplies the mesh texture), 1,1,1 otherwise.
	pub vertex_color: Vec3,
	pub surface_appearance: Option<SurfaceAppearance>,
	pub decals: Vec<Decal>,
	/// `Enum.SurfaceType` per face, in `Enum.NormalId` order (Right, Top, Back, Left, Bottom, Front).
	pub surfaces: [u32; 6],
	/// MeshParts saved with `HasSkinnedMesh`: the Bones that pose their skinned mesh (`bones`).
	pub skeleton: Option<Arc<Skeleton>>,
	/// A Humanoid's body part (a limb of its rig type, R6 `Torso`, R15 `UpperTorso`, ..., a child of
	/// the Humanoid's model): the rig type, `Enum.HumanoidRigType` (0 R6, 1 R15).
	pub body_part: Option<u32>,
	/// A dressed character's body part: the composited texture (body colours and clothing) it draws.
	pub composite: Option<character::Composite>,
	/// A part of a Humanoid's model, at any depth (its body parts, its accessories' handles, anything else in it;
	/// [`character::Characters::holds`]): see [`opaque_transparency`].
	pub in_character: bool,
	/// What an adornment's piece has that a part doesn't.
	pub adorned: Option<Adorned>,
	/// How far the ripples of the terrain's water are through their loop of maps ([`terrain::ripples`]); None for any other part.
	pub ripples: Option<f32>,
	/// Stands in for what Studio draws at random per part (some materials' texture offset, the
	/// Organic noise offset; notes/materials.md "Random offsets"): [`part_seed`] of the part's position
	/// and size as loaded. Studio draws them once per part and load (material-offsets), not again as
	/// the part moves, so a playback moving or resizing it leaves its seed as it was
	/// ([`load::Document::loaded_seed`]).
	pub seed: u64,
	/// What it collides with, for the collisions-only view ([`collision`]); None for parts made in code
	pub collision: Option<Arc<collision::PartCollision>>,
	/// The instance it was read from: what holds it (a Humanoid's model, a Highlight) for the cost
	/// model (crate::cost); None for parts made in code
	pub referent: Option<rbx_dom_weak::types::Ref>,
}

impl Part {
	/// The texture a ForceField shows, its mesh's own (`MeshPart.TextureID`, `SpecialMesh.TextureId`): it moves with the
	/// scene's time (mesh.wgsl `forcefield_band`), so two moments of a scene with one draw apart.
	pub fn forcefield_texture(&self) -> Option<&String> {
		self.texture.as_ref().filter(|_| self.material == crate::cost::FORCEFIELD && self.surface_appearance.is_none())
	}

	/// The `Enum.Material` value its Decals and Textures shine by: the part's own, whatever its mesh is drawn as.
	pub fn decal_material(&self) -> u32 {
		self.own_material.unwrap_or(self.material)
	}
}

/// How long a truss is at most, in studs: "it must be 2*2*n studs where n is a multiple of 2 with a maximum of 512"
/// (reference/engine/classes/TrussPart).
pub const TRUSS_LONGEST: f32 = 512.0;

/// What a TrussPart of `size` draws: its box (2 x 2 across, a whole number of 2-stud segments along its axis), where
/// that box's centre lies along the axis in the part's space, the axis (0 X, 1 Y, 2 Z) and the number of segments.
/// The axis is the longest side (X before Y before Z where they tie); along it the segments run from the part box's
/// negative end, as many as fit whole, at least one; a part shorter than 2 studs draws one segment about its centre;
/// across it is 2 x 2 about the centre whatever its size (a Roblox client, 0.747: ten trusses 0.5 to 7 studs tall and
/// ten of other sizes along each axis, seen from 400 studs: 2.9 and 3.1 draw one segment from the bottom, 4.9 to 5.1
/// two, 7 three; 0.5 and 1 one centred; 3 x 3 x 3 along X, 2 x 4 x 4 along Y). At most [`TRUSS_LONGEST`].
pub fn truss_box(size: Vec3) -> (Vec3, f32, usize, u32) {
	let size = if size.is_finite() { size.min(Vec3::splat(TRUSS_LONGEST)) } else { Vec3::splat(2.0) };
	let axis = if size.x >= size.y && size.x >= size.z {
		0
	} else if size.y >= size.z {
		1
	} else {
		2
	};
	let length = size[axis].max(2.0);
	let segments = ((length / 2.0).floor() as u32).max(1);
	let mut drawn = Vec3::splat(2.0);
	drawn[axis] = segments as f32 * 2.0;
	(drawn, (drawn[axis] - length) * 0.5, axis, segments)
}

/// A part's seed ([`Part::seed`]) from its position and size: FNV-1a over their bits.
pub fn part_seed(position: Vec3, size: Vec3) -> u64 {
	let mut hash = 0xcbf29ce484222325u64;
	for value in [position.x, position.y, position.z, size.x, size.y, size.z] {
		for byte in value.to_bits().to_le_bytes() {
			hash ^= byte as u64;
			hash = hash.wrapping_mul(0x100000001b3);
		}
	}
	hash
}

#[derive(Clone, Debug, PartialEq)]
pub enum Geometry {
	Block,
	/// Sphere of diameter `min(size)`.
	Ball,
	/// Cylinder along the part's X axis.
	Cylinder,
	Wedge,
	CornerWedge,
	Truss { style: u32 },
	/// A cone in the part's box, its base the disc on the +Z face, its point the -Z face's middle (a
	/// ConeHandleAdornment's piece: scene::adornments).
	Cone,
	/// A MeshPart: the mesh asset scaled by `size / initial_size`.
	MeshPart { mesh: String, initial_size: Vec3, fidelity: u32 },
	/// A part modified by a SpecialMesh / BlockMesh / CylinderMesh (`mesh_type` is `Enum.MeshType`, or
	/// `extract::mesh_type::CYLINDER_MESH` for a CylinderMesh, `BLOCK_MESH` for a BlockMesh).
	Special { mesh_type: u32, mesh: Option<String>, scale: Vec3, offset: Vec3 },
	/// A union / negate / intersect operation: its mesh data, inline or behind `AssetId`, its `Enum.RenderFidelity` and its
	/// SmoothingAngle in degrees (0: the mesh's own normals).
	Union { asset: Option<String>, mesh_data: Option<Arc<Vec<u8>>>, initial_size: Vec3, use_part_color: bool, fidelity: u32, smoothing: f32 },
	/// The collisions-only view's MeshPart or union: its decoded collision triangles (each hull its own
	/// vertex colour), centred on the part and scaled by `size / initial_size`; `key` names the data
	Collision { mesh: Arc<collision::Triangles>, key: u64, initial_size: Vec3 },
}

/// A `Highlight`: the parts of its adornee it draws on (indices into [`Scene::parts`]) and how.
#[derive(Clone, Debug, PartialEq)]
pub struct Highlight {
	pub parts: Vec<usize>,
	/// sRGB 0..1
	pub fill_color: Vec3,
	pub fill_transparency: f32,
	/// sRGB 0..1
	pub outline_color: Vec3,
	pub outline_transparency: f32,
	/// `Enum.HighlightDepthMode`: 0 AlwaysOnTop, 1 Occluded.
	pub depth_mode: u32,
}

/// `MaterialService`: which built-in material textures apply and the place's MaterialVariants.
#[derive(Clone, Debug, PartialEq)]
pub struct Materials {
	/// `MaterialService.Use2022Materials`. A place file without a MaterialService loads with the
	/// pre-2022 materials, as the engine reads it (false); a model or a script's scene, which has no
	/// place of its own, the 2022 ones every new place uses (true, the default).
	pub use_2022: bool,
	pub variants: Vec<MaterialVariant>,
	/// `MaterialService.<Material>Name`: the variant a base material uses unless a part names one.
	pub overrides: Vec<(u32, String)>,
}

impl Default for Materials {
	fn default() -> Self {
		Self { use_2022: true, variants: Vec::new(), overrides: Vec::new() }
	}
}

impl Materials {
	/// The variant a part with `material` and `MaterialVariant = name` uses: the named one, else the
	/// base material's override; `None` for the built-in material.
	pub fn variant(&self, material: u32, name: &str) -> Option<&MaterialVariant> {
		let find = |name: &str| self.variants.iter().find(|variant| variant.base_material == material && variant.name == name);
		if !name.is_empty()
			&& let Some(variant) = find(name)
		{
			return Some(variant);
		}
		let (_, name) = self.overrides.iter().find(|(base, _)| *base == material)?;
		find(name)
	}

	/// Whether the alpha of `part`'s colour map is its coverage: a SurfaceAppearance's, or its MaterialVariant's, in AlphaMode
	/// Transparency.
	pub fn cuts_out(&self, part: &Part) -> bool {
		const TRANSPARENCY: u32 = 1;
		match &part.surface_appearance {
			Some(appearance) => appearance.alpha_mode == TRANSPARENCY,
			None => part.texture.is_none() && self.variant(part.material, &part.material_variant).is_some_and(|variant| variant.alpha_mode == TRANSPARENCY && variant.color_map.is_some()),
		}
	}
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaterialVariant {
	pub name: String,
	/// `Enum.Material` it applies to.
	pub base_material: u32,
	pub color_map: Option<String>,
	pub normal_map: Option<String>,
	pub metalness_map: Option<String>,
	pub roughness_map: Option<String>,
	pub emissive_mask: Option<String>,
	/// The pack published with the variant (its maps when the per-map properties are empty).
	pub texture_pack: Option<String>,
	pub studs_per_tile: f32,
	/// `Enum.MaterialPattern`: 0 Regular, 1 Organic.
	pub pattern: u32,
	/// `Enum.AlphaMode`: how the colour map's alpha is used (3 Opaque, the default: not at all).
	pub alpha_mode: u32,
	pub emissive_strength: f32,
	/// sRGB 0..1.
	pub emissive_tint: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceAppearance {
	pub color_map: Option<String>,
	pub normal_map: Option<String>,
	pub metalness_map: Option<String>,
	pub roughness_map: Option<String>,
	/// `SurfaceAppearance.TexturePack`: the published pack (its maps when the per-map properties are
	/// empty).
	pub texture_pack: Option<String>,
	/// `Enum.AlphaMode`
	pub alpha_mode: u32,
	/// Tint, sRGB 0..1.
	pub color: Vec3,
	/// `SurfaceAppearance.EmissiveMaskContent`: where it glows (render::part_material).
	pub emissive_mask: Option<String>,
	/// ResampleMode Pixelated: the colour map's pixels keep their edges.
	pub pixelated: bool,
	pub emissive_strength: f32,
	/// `EmissiveTint`, as stored (0..1).
	pub emissive_tint: Vec3,
}

/// One as `extract` reads it with no property set.
#[doc(hidden)]
impl Default for SurfaceAppearance {
	fn default() -> Self {
		Self { color_map: None, normal_map: None, metalness_map: None, roughness_map: None, texture_pack: None, alpha_mode: 0, color: Vec3::ONE, emissive_mask: None, pixelated: false, emissive_strength: 1.0, emissive_tint: Vec3::ONE }
	}
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decal {
	/// `Enum.NormalId` of the face it is drawn on.
	pub face: u32,
	pub texture: String,
	/// `Decal.Color3`, sRGB 0..1.
	pub color: Vec3,
	pub transparency: f32,
	pub z_index: i32,
	/// Set for `Texture` (tiled) instances.
	pub tiling: Option<Tiling>,
	/// `UVOffset` and `UVScale`: a Decal shows its image at uv * scale + offset of the face's own uv
	/// (notes/render.md "Decals").
	pub uv_offset: [f32; 2],
	pub uv_scale: [f32; 2],
	pub surface: DecalSurface,
}

/// What a Decal or Texture has besides its image: the maps that make it a PBR surface, and how its image is turned and sampled.
#[derive(Clone, Debug, PartialEq)]
pub struct DecalSurface {
	pub normal_map: Option<String>,
	pub metalness_map: Option<String>,
	pub roughness_map: Option<String>,
	pub emissive_mask: Option<String>,
	pub emissive_strength: f32,
	pub emissive_tint: Vec3,
	/// Degrees the UV coordinates turn clockwise.
	pub rotation: f32,
	/// ResampleMode Pixelated: the image's pixels keep their edges.
	pub pixelated: bool,
	/// `Decal.TexturePackContent`: its maps packed into one texture pack, drawn where it has no image or map of its own.
	pub texture_pack: Option<String>,
}

impl Default for DecalSurface {
	fn default() -> Self {
		Self {
			normal_map: None,
			metalness_map: None,
			roughness_map: None,
			emissive_mask: None,
			emissive_strength: 1.0,
			emissive_tint: Vec3::ONE,
			rotation: 0.0,
			pixelated: false,
			texture_pack: None,
		}
	}
}

impl DecalSurface {
	pub fn has_maps(&self) -> bool {
		self.normal_map.is_some() || self.metalness_map.is_some() || self.roughness_map.is_some() || self.emissive_mask.is_some()
	}
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tiling {
	pub studs_per_tile_u: f32,
	pub studs_per_tile_v: f32,
	pub offset_studs_u: f32,
	pub offset_studs_v: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightKind {
	Point,
	Spot,
	Surface,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Light {
	pub path: String,
	pub kind: LightKind,
	/// CFrame of what the light is attached to (a part's CFrame, or an Attachment's world CFrame).
	pub cframe: Affine3A,
	/// Size of the parent part (SurfaceLight emits from one of its faces); zero for attachments.
	pub part_size: Vec3,
	/// sRGB 0..1.
	pub color: Vec3,
	pub brightness: f32,
	pub range: f32,
	/// Spot / surface cone angle in degrees.
	pub angle: f32,
	/// `Enum.NormalId` the spot / surface light faces.
	pub face: u32,
	pub shadows: bool,
	/// Placed with an effect at the start of a playback: Studio's voxels of far lights do not take it
	/// up while the camera stays (notes/render.md "Local lights": light-latency).
	pub placed: bool,
}
