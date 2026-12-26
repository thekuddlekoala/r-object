//! Lighting, Sky, Atmosphere and post effects, as Roblox property values.
//!
//! A model has no Lighting of its own, so renders use [`Environment::default`] unless a place file
//! (its Lighting service) or an environment file provides one. The default is r-object's capture place
//! (`r-object studio open`): what parity is measured against.

use glam::Vec3;
use rbx_dom_weak::{Instance, WeakDom};

use super::props;

#[derive(Clone, Debug, PartialEq)]
pub struct Environment {
	/// `Enum.Technology`; Studio no longer exposes it to scripts (`LightingStyle` replaced it), kept
	/// for files that still carry it.
	pub technology: u32,
	/// `Enum.LightingStyle`: 0 Realistic, 1 Soft ([`Environment::soft_lighting`]).
	pub lighting_style: u32,
	pub prioritize_lighting_quality: bool,
	pub ambient: Vec3,
	pub outdoor_ambient: Vec3,
	pub brightness: f32,
	pub clock_time: f32,
	pub geographic_latitude: f32,
	pub color_shift_top: Vec3,
	pub color_shift_bottom: Vec3,
	pub environment_diffuse_scale: f32,
	pub environment_specular_scale: f32,
	pub exposure_compensation: f32,
	/// How much of the ambient occlusion is applied, 0 (none) to 1 (all of it).
	pub ambient_occlusion_intensity: f32,
	pub shadow_softness: f32,
	pub global_shadows: bool,
	/// The sun's shadow maps are drawn (off by the Lighting attribute [`super::NO_SUN_SHADOW_MAPS`]: a
	/// view at a graphics quality without them, where only what fills the light grid stops the sun).
	pub sun_shadow_maps: bool,
	pub fog_color: Vec3,
	pub fog_start: f32,
	pub fog_end: f32,
	pub sky: Option<Sky>,
	pub atmosphere: Option<Atmosphere>,
	/// The Atmosphere's `StartDistance`: how far from the camera its fog begins, in studs ([`Environment::atmosphere_start`]).
	pub atmosphere_start_distance: f32,
	pub effects: Vec<PostEffect>,
	/// `Workspace.Terrain`'s Clouds, when enabled (not part of Lighting, but a place's look).
	pub clouds: Option<Clouds>,
	/// What a ViewportFrame draws is lit by the frame's own light instead of Lighting's
	/// ([`Environment::viewport_frame`]; notes/render.md "ViewportFrames").
	pub viewport: Option<ViewportLighting>,
}

/// A ViewportFrame's lighting: its `Ambient`, `LightColor` and `LightDirection`, and a Sky child.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewportLighting {
	pub ambient: Vec3,
	pub light_color: Vec3,
	/// `LightDirection` as set (any length): the way the light travels.
	pub light_direction: Vec3,
	/// A Sky child of the frame: its light at [`VIEWPORT_SKY`], diffuse and reflected ([`Environment::viewport_frame`]).
	pub sky: Option<Sky>,
}

/// A ViewportFrame's Sky child lights its world at this share of its light in Lighting's world, its diffuse
/// light and its reflections alike, metals metallic as at EnvironmentSpecularScale 1: "lighting inside the
/// ViewportFrame acts similarly to when Lighting.EnvironmentSpecularScale and Lighting.EnvironmentDiffuseScale are
/// both set to 1" (docs https://create.roblox.com/docs/ui/viewport-frames, creator-docs 922ac3d7).
pub const VIEWPORT_SKY: f32 = 1.0;

/// The attribute the engine leaves on a place's Lighting whose Technology it has turned into a LightingStyle.
const MIGRATED_LIGHTING: &str = "RBX_LightingTechnologyUnifiedMigration";

/// Gives a place file's `lighting` the LightingStyle and PrioritizeLightingQuality that Studio and a client have of it. Without
/// [`MIGRATED_LIGHTING`] (or with it false) they are what its Technology becomes, whatever the file saves of the two: Future
/// Realistic and true, ShadowMap Soft and true, any other and none saved Soft and false. With it, as in the places Studio saves,
/// the file's. Measured on 0.750 (Studio's edit view and a Roblox client, Technology 0 to 5 and none, both saved pairs alike; a
/// 0.747 client the same, but Realistic and true where the file saves no Technology).
///
/// Returns the Technology it migrated (None for a Lighting with the marker), so the place's loader can add what Studio adds with
/// it ([`compatibility_effects`]): a Lighting that saves none is migrated as Compatibility (Studio's edit view records
/// RBX_OriginalTechnologyOnFileLoad 2 for it and adds the same effects, 0.751.0.7511587).
pub(crate) fn migrate_lighting_style(lighting: &mut Instance) -> Option<u32> {
	use rbx_dom_weak::types::{Enum, Variant};
	if props::attribute_flag(lighting, MIGRATED_LIGHTING) {
		return None;
	}
	let technology = match lighting.properties.get(&rbx_dom_weak::ustr("Technology")) {
		Some(Variant::Enum(technology)) => technology.to_u32(),
		_ => TECHNOLOGY_COMPATIBILITY,
	};
	let (style, prioritize_quality) = match lighting.properties.get(&rbx_dom_weak::ustr("Technology")) {
		// (Future)
		Some(Variant::Enum(technology)) if technology.to_u32() == 4 => (0, true),
		// (ShadowMap)
		Some(Variant::Enum(technology)) if technology.to_u32() == 3 => (LIGHTING_STYLE_SOFT, true),
		_ => (LIGHTING_STYLE_SOFT, false),
	};
	lighting.properties.insert(rbx_dom_weak::ustr("LightingStyle"), Variant::Enum(Enum::from_u32(style)));
	lighting.properties.insert(rbx_dom_weak::ustr("PrioritizeLightingQuality"), Variant::Bool(prioritize_quality));
	// (Studio leaves on the Lighting it migrates (edit view, 0.751.0.7511587): RBX_LightingTechnologyUnifiedMigration true and
	// RBX_OriginalTechnologyOnFileLoad, the file's Technology (Legacy recorded as 1, a Lighting saving none as 2), on every place; on a
	// Compatibility place also RBX_BackupBrightness and RBX_BackupExposureCompensation, the values it had before (1 and 0 where it saved
	// none), and RBX_LightingCompatibilityMigrated true. A Voxel place gets no backups.)
	set_attribute(lighting, MIGRATED_LIGHTING, Variant::Bool(true));
	set_attribute(lighting, "RBX_OriginalTechnologyOnFileLoad", Variant::Float64(f64::from(if technology == 0 { 1 } else { technology })));
	Some(technology)
}

/// Sets attribute `name` of `instance` to `value`, beside the attributes it has.
fn set_attribute(instance: &mut Instance, name: &str, value: rbx_dom_weak::types::Variant) {
	use rbx_dom_weak::types::{Attributes, Variant};
	let key = rbx_dom_weak::ustr("Attributes");
	let mut attributes = match instance.properties.remove(&key) {
		Some(Variant::Attributes(attributes)) => attributes,
		_ => Attributes::new(),
	};
	attributes.insert(name.to_string(), value);
	instance.properties.insert(key, Variant::Attributes(attributes));
}

/// `Enum.Technology.Compatibility`'s value.
pub(crate) const TECHNOLOGY_COMPATIBILITY: u32 = 2;

/// What Studio does to a Compatibility place's Lighting (`lighting` in `dom`) as it opens it without [`MIGRATED_LIGHTING`],
/// beside the style [`migrate_lighting_style`] gives (Studio's edit view, 0.751.0.7511587, read before any script ran, on
/// Compatibility places saving no effect, a disabled BloomEffect, an enabled one, an enabled or a disabled ColorGradingEffect,
/// an enabled BloomEffect and a ColorGradingEffect, a disabled BloomEffect and a disabled ColorGradingEffect, and an enabled
/// ColorCorrectionEffect):
/// - its first saved ColorGradingEffect is enabled and given the Retro tonemapper (a Voxel place reads a saved preset 0 as
///   Default: the migration does it), or where it saves none, a ColorGradingEffect "ColorGrading" (Retro) is added;
/// - where it saves no enabled BloomEffect, a BloomEffect "Bloom" (Intensity 0, Size 24, Threshold 0.95) is added, beside a
///   disabled one it keeps;
/// - what is added comes after the saved children, the ColorGradingEffect first; other children (a ColorCorrectionEffect) do not
///   count and are kept (a Sky is not read);
/// - Brightness becomes [`compatibility_brightness`] of it (an unsaved Brightness reads 1 in such a file) and ExposureCompensation
///   0, whatever it saved: Studio's grid of saved Brightness 0.5, 1, 2, 2.5 and 3 at ExposureCompensation -1, 0 and 0.5 reads
///   0.5605743, 1.9812492, 3.1333864, 3.135266 and 3.135266 at every exposure, as the conversion gives them, and 0 for the exposure.
pub(crate) fn migrate_compatibility(dom: &mut rbx_dom_weak::WeakDom, lighting: rbx_dom_weak::types::Ref) {
	use rbx_dom_weak::types::{Enum, Variant};
	let Some(instance) = dom.get_by_ref(lighting) else {
		return;
	};
	let children: Vec<&Instance> = instance.children().iter().filter_map(|&child| dom.get_by_ref(child)).collect();
	let grading = children.iter().find(|child| child.class == "ColorGradingEffect").map(|child| child.referent());
	let enabled_bloom = children.iter().any(|child| child.class == "BloomEffect" && props::bool(child, "Enabled", true));
	// (what the file saves, else 1 and 0: Studio backs up an unsaved Brightness as 1, where the class default the reflection
	// database gives, read from a migrated Studio, is already the converted 1.98125)
	let saved = |name: &str, unsaved: f32| match instance.properties.get(&rbx_dom_weak::ustr(name)) {
		Some(Variant::Float32(value)) => *value,
		Some(Variant::Float64(value)) => *value as f32,
		_ => unsaved,
	};
	let brightness = saved("Brightness", 1.0);
	let exposure = saved("ExposureCompensation", 0.0);
	if let Some(instance) = dom.get_by_ref_mut(lighting) {
		instance.properties.insert(rbx_dom_weak::ustr("Brightness"), Variant::Float32(compatibility_brightness(brightness)));
		instance.properties.insert(rbx_dom_weak::ustr("ExposureCompensation"), Variant::Float32(0.0));
		set_attribute(instance, "RBX_BackupBrightness", Variant::Float64(f64::from(brightness)));
		set_attribute(instance, "RBX_BackupExposureCompensation", Variant::Float64(f64::from(exposure)));
		set_attribute(instance, "RBX_LightingCompatibilityMigrated", Variant::Bool(true));
	}
	let [added_grading, added_bloom] = compatibility_effects();
	match grading.and_then(|grading| dom.get_by_ref_mut(grading)) {
		Some(grading) => {
			grading.properties.insert(rbx_dom_weak::ustr("Enabled"), Variant::Bool(true));
			grading.properties.insert(rbx_dom_weak::ustr("TonemapperPreset"), Variant::Enum(Enum::from_u32(1)));
		}
		None => {
			dom.insert(lighting, added_grading);
		}
	}
	if !enabled_bloom {
		dom.insert(lighting, added_bloom);
	}
}

/// The sun's Brightness under Voxel that gives a Compatibility place's `brightness` (Roblox's published conversion: docs
/// https://devforum.roblox.com/t/compatibility-lighting-becomes-retro-tone-mapping-sunset-migration/3128560 and, for its
/// float32 rounding, https://devforum.roblox.com/t/compatibility-lighting-brightness-is-not-migrated-correctly-when-opening-a-place-file-in-studio/4715913/2): clamped to 0-5, from 0.5 up 3.135266 + (0.5605744 - 3.135266) / (1 + (b / 92.74922)^3.400255)^3365850,
/// below it b x 1.44611366946, in float32 throughout (`1 + ...` rounded before the outer power, which is what makes 1 come out
/// 1.98125: in double it would be 1.84).
pub(crate) fn compatibility_brightness(brightness: f32) -> f32 {
	let b = brightness.clamp(0.0, 5.0);
	if b >= 0.5 {
		let inner: f32 = 1.0 + (b / 92.749_22_f32).powf(3.400_255);
		3.135_266 + (0.560_574_4 - 3.135_266) / inner.powf(3_365_850.0)
	} else {
		b * 1.446_113_7
	}
}

/// The ColorGradingEffect "ColorGrading" with the Retro tonemapper and the BloomEffect "Bloom" of Intensity 0, Size 24 and
/// Threshold 0.95, both enabled, that Studio adds to a Compatibility place's Lighting ([`migrate_compatibility`]).
pub(crate) fn compatibility_effects() -> [rbx_dom_weak::InstanceBuilder; 2] {
	use rbx_dom_weak::{InstanceBuilder, types::Enum};
	[
		InstanceBuilder::new("ColorGradingEffect").with_name("ColorGrading").with_property("Enabled", true).with_property("TonemapperPreset", Enum::from_u32(1)),
		InstanceBuilder::new("BloomEffect")
			.with_name("Bloom")
			.with_property("Enabled", true)
			.with_property("Intensity", 0.0f32)
			.with_property("Size", 24.0f32)
			.with_property("Threshold", 0.95f32),
	]
}

/// `Enum.LightingStyle.Soft`'s value.
pub const LIGHTING_STYLE_SOFT: u32 = 1;

impl Environment {
	/// `LightingStyle` Soft: every surface takes its local light from the lights' 4-stud voxels, as
	/// surfaces 600 studs and more from the camera do under Realistic (no shadow maps, no n·l, no
	/// specular; notes/render.md "Lighting style"). The sun, the sky and everything else are drawn as
	/// under Realistic.
	pub fn soft_lighting(&self) -> bool {
		self.lighting_style == LIGHTING_STYLE_SOFT
	}

	/// What a ViewportFrame draws: one directional light (`LightColor` along `LightDirection`), a flat
	/// `Ambient`, no sky light (EnvironmentDiffuseScale and EnvironmentSpecularScale 0, Roblox's
	/// ViewportFrame reference) unless the frame holds a Sky, no shadows, fog, Atmosphere, clouds or
	/// post effects; the render leaves out its local lights, ambient occlusion and bloom too.
	pub fn viewport_frame(lighting: ViewportLighting) -> Self {
		// with a Sky child its light at [`VIEWPORT_SKY`] (its diffuse light by EnvironmentDiffuseScale, its
		// reflections in the render: render::Renderer's sky_specular_colour) and metals metallic, as at
		// EnvironmentSpecularScale 1; without one neither (the reference: they act as 0)
		let (diffuse_scale, specular_scale) = if lighting.sky.is_some() { (VIEWPORT_SKY, 1.0) } else { (0.0, 0.0) };
		Self {
			ambient: lighting.ambient,
			outdoor_ambient: Vec3::ZERO,
			brightness: 1.0,
			color_shift_top: Vec3::ZERO,
			color_shift_bottom: Vec3::ZERO,
			environment_diffuse_scale: diffuse_scale,
			environment_specular_scale: specular_scale,
			exposure_compensation: 0.0,
			global_shadows: false,
			sky: lighting.sky.clone(),
			viewport: Some(lighting),
			..Self::default()
		}
	}
}

impl Environment {
	/// A ViewportFrame without a Sky: it shows no sky (its target is cleared to the frame's fill) and
	/// takes no light from one ([`Environment::viewport_frame`]), so the default sky is not needed there:
	/// should it fail to be made, the picture is the same and nothing is missing.
	pub fn default_sky_unused(&self) -> bool {
		self.viewport.as_ref().is_some_and(|viewport| viewport.sky.is_none())
	}
}

impl Default for Environment {
	fn default() -> Self {
		Self {
			technology: 5,
			lighting_style: 0,
			prioritize_lighting_quality: true,
			ambient: Vec3::splat(70.0 / 255.0),
			outdoor_ambient: Vec3::splat(70.0 / 255.0),
			brightness: 2.0,
			clock_time: 14.5,
			geographic_latitude: 0.0,
			color_shift_top: Vec3::ZERO,
			color_shift_bottom: Vec3::ZERO,
			environment_diffuse_scale: 1.0,
			environment_specular_scale: 1.0,
			exposure_compensation: 0.0,
			ambient_occlusion_intensity: 1.0,
			shadow_softness: 0.2,
			global_shadows: true,
			sun_shadow_maps: true,
			fog_color: Vec3::splat(0.75),
			fog_start: 0.0,
			fog_end: 100000.0,
			sky: None,
			atmosphere: None,
			atmosphere_start_distance: 0.0,
			effects: Vec::new(),
			clouds: None,
			viewport: None,
		}
	}
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clouds {
	pub cover: f32,
	pub density: f32,
	pub color: Vec3,
}

impl Clouds {
	/// A Clouds instance's properties; None when it is disabled.
	pub fn read(instance: &Instance) -> Option<Self> {
		if !props::bool(instance, "Enabled", true) {
			return None;
		}
		Some(Self {
			cover: props::f32(instance, "Cover", 0.5),
			density: props::f32(instance, "Density", 0.7),
			color: props::color(instance, "Color", Vec3::ONE),
		})
	}
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sky {
	/// Back, Down, Front, Left, Right, Up.
	pub skybox: [String; 6],
	pub skybox_orientation: Vec3,
	pub celestial_bodies_shown: bool,
	pub sun_texture: String,
	pub sun_angular_size: f32,
	pub moon_texture: String,
	pub moon_angular_size: f32,
	pub star_count: i32,
}

impl Default for Sky {
	fn default() -> Self {
		Self {
			skybox: [
				"rbxasset://textures/sky/sky512_bk.tex".into(),
				"rbxasset://textures/sky/sky512_dn.tex".into(),
				"rbxasset://textures/sky/sky512_ft.tex".into(),
				"rbxasset://textures/sky/sky512_lf.tex".into(),
				"rbxasset://textures/sky/sky512_rt.tex".into(),
				"rbxasset://textures/sky/sky512_up.tex".into(),
			],
			skybox_orientation: Vec3::ZERO,
			celestial_bodies_shown: true,
			sun_texture: "rbxasset://sky/sun.jpg".into(),
			sun_angular_size: 21.0,
			moon_texture: "rbxasset://sky/moon.jpg".into(),
			moon_angular_size: 11.0,
			star_count: 3000,
		}
	}
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atmosphere {
	pub density: f32,
	pub offset: f32,
	pub color: Vec3,
	pub decay: Vec3,
	pub glare: f32,
	pub haze: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PostEffect {
	Bloom { intensity: f32, size: f32, threshold: f32 },
	ColorCorrection { brightness: f32, contrast: f32, saturation: f32, tint: Vec3 },
	/// `TonemapperPreset`: 0 Default, 1 Retro.
	ColorGrading { tonemapper: u32 },
	SunRays { intensity: f32, spread: f32 },
	DepthOfField { far_intensity: f32, focus_distance: f32, in_focus_radius: f32, near_intensity: f32 },
	Blur { size: f32 },
}

impl Environment {
	/// Reads a Lighting instance and its children (Sky, Atmosphere, enabled post effects).
	pub fn from_lighting(dom: &WeakDom, lighting: &Instance) -> Self {
		let mut environment = Self::from_properties(lighting);
		for child in lighting.children().iter().filter_map(|&child| dom.get_by_ref(child)) {
			environment.apply_child(child);
		}
		environment
	}

	/// What a Lighting without the property is drawn with, as the property's value: None for one it holds, for one not read
	/// here, and for ClockTime, which a file gives as TimeOfDay.
	pub(super) fn unheld(lighting: &Instance, property: &str) -> Option<rbx_dom_weak::types::Variant> {
		if lighting.class != "Lighting" || property == "ClockTime" || lighting.properties.contains_key(&rbx_dom_weak::ustr(property)) {
			return None;
		}
		Self::from_properties(lighting).lighting_properties().into_iter().find_map(|(name, value)| (name == property).then_some(value))
	}

	/// Lighting's own properties, without its children.
	fn from_properties(lighting: &Instance) -> Self {
		let fallback = Self::default();
		// what a Lighting that doesn't hold the property has, where the documentation states it: the property database's
		// Ambient, GlobalShadows and ShadowSoftness are others (https://create.roblox.com/docs/reference/engine/classes/Lighting)
		let holds = |name: &str| lighting.properties.contains_key(&rbx_dom_weak::ustr(name));
		let color = |name: &str, documented: Vec3| if holds(name) { props::color(lighting, name, documented) } else { documented };
		let number = |name: &str, documented: f32| if holds(name) { props::f32(lighting, name, documented) } else { documented };
		Self {
			technology: props::enum_value(lighting, "Technology", fallback.technology),
			lighting_style: props::enum_value(lighting, "LightingStyle", fallback.lighting_style),
			prioritize_lighting_quality: props::bool(lighting, "PrioritizeLightingQuality", fallback.prioritize_lighting_quality),
			ambient: color("Ambient", Vec3::ZERO),
			outdoor_ambient: color("OutdoorAmbient", Vec3::splat(127.0 / 255.0)),
			brightness: props::f32(lighting, "Brightness", fallback.brightness),
			clock_time: clock_time(lighting).unwrap_or(fallback.clock_time),
			geographic_latitude: props::f32(lighting, "GeographicLatitude", fallback.geographic_latitude),
			color_shift_top: props::color(lighting, "ColorShift_Top", fallback.color_shift_top),
			color_shift_bottom: props::color(lighting, "ColorShift_Bottom", fallback.color_shift_bottom),
			environment_diffuse_scale: number("EnvironmentDiffuseScale", 0.0),
			environment_specular_scale: number("EnvironmentSpecularScale", 0.0),
			exposure_compensation: number("ExposureCompensation", 0.0),
			ambient_occlusion_intensity: props::f32(lighting, "AmbientOcclusionIntensity", 1.0),
			shadow_softness: number("ShadowSoftness", 0.2),
			global_shadows: !holds("GlobalShadows") || props::bool(lighting, "GlobalShadows", true),
			sun_shadow_maps: !props::attribute_flag(lighting, super::NO_SUN_SHADOW_MAPS),
			fog_color: props::color(lighting, "FogColor", fallback.fog_color),
			fog_start: props::f32(lighting, "FogStart", fallback.fog_start),
			fog_end: props::f32(lighting, "FogEnd", fallback.fog_end),
			sky: None,
			atmosphere: None,
			atmosphere_start_distance: 0.0,
			effects: Vec::new(),
			clouds: None,
			viewport: None,
		}
	}

	/// The Lighting properties this environment reads from ([`Environment::from_lighting`] of a
	/// Lighting holding them gives it back, but for its children): what a model's Lighting holds when
	/// a playback changes r-object's default one.
	pub fn lighting_properties(&self) -> Vec<(&'static str, rbx_dom_weak::types::Variant)> {
		use rbx_dom_weak::types::{Color3, Enum, Variant};
		let color = |value: Vec3| Variant::Color3(Color3::new(value.x, value.y, value.z));
		vec![
			("Technology", Enum::from_u32(self.technology).into()),
			("LightingStyle", Enum::from_u32(self.lighting_style).into()),
			("PrioritizeLightingQuality", self.prioritize_lighting_quality.into()),
			("Ambient", color(self.ambient)),
			("OutdoorAmbient", color(self.outdoor_ambient)),
			("Brightness", self.brightness.into()),
			("ClockTime", self.clock_time.into()),
			("GeographicLatitude", self.geographic_latitude.into()),
			("ColorShift_Top", color(self.color_shift_top)),
			("ColorShift_Bottom", color(self.color_shift_bottom)),
			("EnvironmentDiffuseScale", self.environment_diffuse_scale.into()),
			("EnvironmentSpecularScale", self.environment_specular_scale.into()),
			("ExposureCompensation", self.exposure_compensation.into()),
			("AmbientOcclusionIntensity", self.ambient_occlusion_intensity.into()),
			("ShadowSoftness", self.shadow_softness.into()),
			("GlobalShadows", self.global_shadows.into()),
			("FogColor", color(self.fog_color)),
			("FogStart", self.fog_start.into()),
			("FogEnd", self.fog_end.into()),
		]
	}

	/// The Atmosphere as a Roblox client draws it: none while Lighting holds no Sky (0.747, fixtures/sky-fog.luau:
	/// with the built-in sky and no Sky instance an Atmosphere leaves the sky as it is, haze and glare and all, by
	/// day and at night, and distant surfaces keep Lighting's fog instead of fading into it; a Sky with its default
	/// faces brings it all back).
	pub fn drawn_atmosphere(&self) -> Option<Atmosphere> {
		self.atmosphere.filter(|_| self.sky.is_some())
	}

	/// `AmbientOcclusionIntensity` within its range, 0 to 1 (0 for a NaN).
	pub fn ambient_occlusion_share(&self) -> f32 {
		if self.ambient_occlusion_intensity.is_nan() { 0.0 } else { self.ambient_occlusion_intensity.clamp(0.0, 1.0) }
	}

	/// Applies the post effects of the current camera, which work there as in Lighting; a ColorGradingEffect works in Lighting alone.
	pub(crate) fn apply_camera(&mut self, dom: &WeakDom, camera: &Instance) {
		for child in camera.children().iter().filter_map(|&child| dom.get_by_ref(child)) {
			if props::is_a(child, "PostEffect") && child.class != "ColorGradingEffect" {
				self.apply_child(child);
			}
		}
	}

	/// The Sky a ViewportFrame holds, turned as Lighting's Sky is: a frame has no SkyboxOrientation of its own.
	pub(crate) fn viewport_sky(document: &super::load::Document, frame: &Instance) -> Option<Sky> {
		let sky = Self::from_lighting(&document.dom, frame).sky?;
		let lighting = document.lighting.and_then(|lighting| document.dom.get_by_ref(lighting));
		let global = lighting.and_then(|lighting| Self::from_lighting(&document.dom, lighting).sky);
		Some(Sky { skybox_orientation: global.map_or(Vec3::ZERO, |sky| sky.skybox_orientation), ..sky })
	}

	/// `Atmosphere.StartDistance` within its range, 0 to 100,000 studs (0 for a NaN).
	pub fn atmosphere_start(&self) -> f32 {
		if self.atmosphere_start_distance.is_nan() { 0.0 } else { self.atmosphere_start_distance.clamp(0.0, 100_000.0) }
	}

	/// Applies a Lighting child (Sky, Atmosphere, a post effect); other classes are ignored, and so is
	/// one whose `Enabled` is false (a playback's way to keep a Sky or an Atmosphere, which have no
	/// such property in Roblox, out until an effect brings it).
	pub fn apply_child(&mut self, child: &Instance) {
		if !props::bool(child, "Enabled", true) {
			return;
		}
		match child.class.as_str() {
			"Sky" => self.sky = Some(read_sky(child)),
			"Atmosphere" => {
				self.atmosphere_start_distance = props::f32(child, "StartDistance", 0.0);
				self.atmosphere = Some(Atmosphere {
					density: props::f32(child, "Density", 0.395),
					offset: props::f32(child, "Offset", 0.0),
					color: props::color(child, "Color", Vec3::new(0.7843, 0.6667, 0.4235)),
					decay: props::color(child, "Decay", Vec3::new(0.3608, 0.2353, 0.0549)),
					glare: props::f32(child, "Glare", 0.0),
					haze: props::f32(child, "Haze", 0.0),
				})
			}
			class => {
				let effect = match class {
					"BloomEffect" => PostEffect::Bloom {
						intensity: props::f32(child, "Intensity", 0.4),
						size: props::f32(child, "Size", 24.0),
						threshold: props::f32(child, "Threshold", 0.95),
					},
					"ColorCorrectionEffect" => PostEffect::ColorCorrection {
						brightness: props::f32(child, "Brightness", 0.0),
						contrast: props::f32(child, "Contrast", 0.0),
						saturation: props::f32(child, "Saturation", 0.0),
						tint: props::color(child, "TintColor", Vec3::ONE),
					},
					"ColorGradingEffect" => PostEffect::ColorGrading { tonemapper: props::enum_value(child, "TonemapperPreset", 0) },
					"SunRaysEffect" => PostEffect::SunRays {
						intensity: props::f32(child, "Intensity", 0.25),
						spread: props::f32(child, "Spread", 1.0),
					},
					"DepthOfFieldEffect" => PostEffect::DepthOfField {
						far_intensity: props::f32(child, "FarIntensity", 0.75),
						focus_distance: props::f32(child, "FocusDistance", 0.05),
						in_focus_radius: props::f32(child, "InFocusRadius", 10.0),
						near_intensity: props::f32(child, "NearIntensity", 0.75),
					},
					"BlurEffect" => PostEffect::Blur { size: props::f32(child, "Size", 24.0) },
					_ => return,
				};
				self.effects.push(effect);
			}
		}
	}
}

/// `ClockTime` if stored, else parsed from `TimeOfDay` ("14:30:00").
fn clock_time(lighting: &Instance) -> Option<f32> {
	if lighting.properties.contains_key(&rbx_dom_weak::ustr("ClockTime")) {
		return Some(props::f32(lighting, "ClockTime", 14.0));
	}
	Some(time_of_day(&props::string(lighting, "TimeOfDay")?).unwrap_or(0.0))
}

/// The ClockTime a `TimeOfDay` gives, as Studio (0.751) reads it: whole hours, minutes and seconds, the last ones left out or
/// not, brought into the day ("26:00:00" is 2, "-1:00:00" 23). None for text it refuses.
pub(super) fn time_of_day(text: &str) -> Option<f32> {
	let parts: Result<Vec<i32>, _> = text.split(['-', ':', ',', '.']).filter(|part| !part.is_empty()).map(str::parse).collect();
	let parts = parts.ok().filter(|parts| !parts.is_empty())?;
	let part = |index: usize| parts.get(index).map_or(0, |&part| i64::from(part));
	let (mut hours, mut minutes, mut seconds) = (part(0), part(1), part(2));
	let time = hours * 3600 + minutes * 60 + seconds;
	let time = if text.starts_with('-') { -time } else { time };
	if !(0..86_400).contains(&time) {
		let time = time.rem_euclid(86_400);
		(hours, minutes, seconds) = (time / 3600, time / 60 % 60, time % 60);
	}
	Some(hours as f32 + minutes as f32 / 60.0 + seconds as f32 / 3600.0)
}

fn read_sky(sky: &Instance) -> Sky {
	let fallback = Sky::default();
	let face = |names: &[&str], index: usize| props::content(sky, names).unwrap_or_else(|| fallback.skybox[index].clone());
	Sky {
		skybox: [
			face(&["SkyboxBackContent", "SkyboxBk"], 0),
			face(&["SkyboxDownContent", "SkyboxDn"], 1),
			face(&["SkyboxFrontContent", "SkyboxFt"], 2),
			face(&["SkyboxLeftContent", "SkyboxLf"], 3),
			face(&["SkyboxRightContent", "SkyboxRt"], 4),
			face(&["SkyboxUpContent", "SkyboxUp"], 5),
		],
		skybox_orientation: props::vec3(sky, "SkyboxOrientation", Vec3::ZERO),
		celestial_bodies_shown: props::bool(sky, "CelestialBodiesShown", true),
		sun_texture: props::content(sky, &["SunTextureContent", "SunTextureId"]).unwrap_or(fallback.sun_texture),
		sun_angular_size: props::f32(sky, "SunAngularSize", 21.0),
		moon_texture: props::content(sky, &["MoonTextureContent", "MoonTextureId"]).unwrap_or(fallback.moon_texture),
		moon_angular_size: props::f32(sky, "MoonAngularSize", 11.0),
		star_count: props::i32(sky, "StarCount", 3000),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_viewport_frame_lights_its_parts_alone() {
		let lighting = ViewportLighting { ambient: Vec3::ONE, light_color: Vec3::ONE, light_direction: Vec3::new(1.0, 1.0, 0.5), sky: None };
		let mut scene = crate::scene::Scene { kept_glass: vec![0], ..Default::default() };
		assert!(scene.has_more_than_parts());
		scene.in_viewport_frame(lighting.clone());
		assert!(!scene.has_more_than_parts(), "what a ViewportFrame does not draw is left out");
		let environment = &scene.environment;
		assert_eq!((environment.environment_diffuse_scale, environment.environment_specular_scale, environment.global_shadows), (0.0, 0.0, false));
		assert_eq!((environment.ambient, environment.outdoor_ambient, environment.brightness), (Vec3::ONE, Vec3::ZERO, 1.0));
		assert!(environment.viewport.is_some() && environment.sky.is_none() && environment.atmosphere.is_none() && environment.effects.is_empty() && environment.clouds.is_none());
		let with_sky = Environment::viewport_frame(ViewportLighting { sky: Some(Sky::default()), ..lighting });
		// (the docs' ui/viewport-frames: with a Sky, lighting "acts similarly to when Lighting.EnvironmentSpecularScale and
		// Lighting.EnvironmentDiffuseScale are both set to 1")
		assert_eq!((with_sky.environment_diffuse_scale, with_sky.environment_specular_scale), (1.0, 1.0));
		assert!(with_sky.sky.is_some());
	}

	#[test]
	fn an_atmosphere_is_drawn_only_with_a_sky() {
		let atmosphere = Atmosphere { density: 0.5, offset: 0.0, color: Vec3::ONE, decay: Vec3::ONE, glare: 0.0, haze: 1.0 };
		let bare = Environment { atmosphere: Some(atmosphere), ..Environment::default() };
		assert_eq!(bare.drawn_atmosphere(), None, "no Sky in Lighting: the client draws no Atmosphere");
		let with_sky = Environment { sky: Some(Sky::default()), ..bare };
		assert_eq!(with_sky.drawn_atmosphere(), Some(atmosphere));
	}
}
