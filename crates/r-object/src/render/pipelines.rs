//! Bind group layouts, made with a device's first renderer, and render pipelines, each made the first
//! time something draws with it ([`Key`]).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use super::geometry::Vertex;

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// The sun's blurred shadow moments (shadow_blur.wgsl), read with textureLoad. 16-bit floats, as the client's: their last bits are the fine grain in
/// its shadows' edges (render::SUN_WARP)
pub const SUN_MOMENTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Point and spot lights' shadow moments (shadow_blur.wgsl `fs_point_shadow_cols`): E[w], E[w²]
pub const POINT_MOMENTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[doc(hidden)]
pub const COMMON: &str = include_str!("../../shaders/common.wgsl");
const MESH_BOUND: &str = include_str!("../../shaders/mesh_bound.wgsl");
const MESH_BINDLESS: &str = include_str!("../../shaders/mesh_bindless.wgsl");
const MESH: &str = include_str!("../../shaders/mesh.wgsl");
/// The lights' voxels read from the view's field (render::voxel_field), for particles, beams and trails,
/// and surfaces under LightingStyle Soft
#[doc(hidden)]
pub const VOXEL_READ: &str = include_str!("../../shaders/voxel_read.wgsl");
#[doc(hidden)]
pub const SHADOW: &str = include_str!("../../shaders/shadow.wgsl");
#[doc(hidden)]
pub const LIGHTS: &str = include_str!("../../shaders/lights.wgsl");
#[doc(hidden)]
pub const SHADOW_BLUR: &str = include_str!("../../shaders/shadow_blur.wgsl");
#[doc(hidden)]
pub const POINT_SHADOW_MOMENTS: &str = include_str!("../../shaders/point_shadow_moments.wgsl");
#[doc(hidden)]
pub const FULLSCREEN: &str = include_str!("../../shaders/fullscreen.wgsl");
const SKY: &str = include_str!("../../shaders/sky.wgsl");
/// Terrain Clouds' generic model, which the sky pass draws (render::clouds)
const CLOUDS: &str = include_str!("../../shaders/clouds.wgsl");
const RESOLVE: &str = include_str!("../../shaders/resolve.wgsl");
const BLOOM: &str = include_str!("../../shaders/bloom.wgsl");
const AO: &str = include_str!("../../shaders/ao.wgsl");
const OPAQUE_SHARE: &str = include_str!("../../shaders/opaque_share.wgsl");
const FIELD_DEPTH: &str = include_str!("../../shaders/field_depth.wgsl");
/// A window's world's opaque share (`ViewImage::opaque_share`)
pub const OPAQUE_SHARE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Load a WGSL shader from `$R_OBJECT_SHADER_DIR/<name>` when set, falling back to `embedded`.
/// Lets WGSL edits take effect without rebuilding the binary; the folder is checked against the build's shaders before
/// a device starts (render::shader_dir).
#[doc(hidden)]
pub fn shader_source(name: &str, embedded: &'static str) -> std::borrow::Cow<'static, str> {
	if let Some(dir) = super::shader_dir::dir() {
		let path = dir.join(name);
		match std::fs::read_to_string(&path) {
			Ok(text) => return std::borrow::Cow::Owned(text),
			Err(err) => eprintln!("r-object: R_OBJECT_SHADER_DIR could not read {}: {err}", path.display()),
		}
	}
	std::borrow::Cow::Borrowed(embedded)
}

/// The ambient occlusion's inputs: the opaque surfaces' depth (ao.wgsl `surface` makes their world positions
/// from it) and normal.
pub const AO_SURFACE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
pub const AO_NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The occlusion, its results at half resolution included (their depth is an AO_SURFACE_FORMAT)
pub const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// The ambient occlusion's multisampled prepass (render::ao, `samples` in R_OBJECT_TUNE_AO)
pub const AO_SAMPLES: u32 = 4;

/// Whose shadow pass casting decals are drawn into ([`Pipelines::decal_shadow`]): the sun's or a local light's
/// (drawn about it, [`Pipelines::point_shadow`]), each one depth sample a texel.
#[derive(Clone, Copy)]
pub enum DecalShadowPass {
	Sun,
	Light,
}

/// One of the renderer's own render pipelines, made the first time something draws with it
/// ([`Pipelines::get`]). A device's first renderer made every one of them, and the effects' beside
/// (82 in all: 3.7-5.1 s of a GPU driver's compiles on a new pipeline cache, minutes of a software
/// adapter's on a new one), where two views of fixtures/shapes.rbxmx draw with 17.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
	/// The sun's cascades: depth from the sun (no bias; both faces of double-sided casters, the faces
	/// turned towards the sun of the rest: `SunDepthFront`), its warped moments blurred along rows,
	/// then along columns into the atlas (shadow_blur.wgsl)
	SunDepth,
	SunDepthFront,
	SunMoments,
	SunMomentsArray,
	SunBlur,
	/// The ambient occlusion after its prepass (render::ao): the multisampled prepass resolved to one
	/// sample per pixel, the half-resolution depth and normals, the disk over them, the blur of its results
	/// and each pixel's of those
	AoResolve,
	AoHalf,
	Ao,
	AoBlur,
	AoUp,
	BloomExtract,
	BloomExtractFast,
	BloomDown,
	BloomUp,
	Resolve,
	ResolveOpaque,
	/// The opaque parts' depth from the camera, single-sampled, for ForceField's contact glow and soft
	/// particles (double-sided parts'?)
	SceneDepth(bool),
	/// The same for parts that write depth where their texels are opaque (`fs_cutout_prepass`)
	SceneDepthCutout(bool),
	/// The same for parts drawn by coverage, where they cover at least half the samples (`fs_coverage_prepass`)
	SceneDepthCoverage(bool),
	/// The ambient occlusion's inputs drawn from the opaque parts (double-sided parts'?)
	AoPrepass(bool),
	/// The same for the parts drawn by coverage, where they cover every sample
	/// (`fs_ao_prepass_coverage`)
	AoPrepassCoverage(bool),
	/// The same into multisampled targets (normals and depth; `fs_ao_prepass_samples`), resolved by
	/// `AoResolve`
	AoPrepassSamples(bool),
	AoPrepassCoverageSamples(bool),
	/// A window's world (ViewRequest::opaque_share): the share of each pixel's samples an opaque
	/// surface covers, from its depth (a multisampled depth's?)
	OpaqueShare(bool),
	/// The depth DepthOfFieldEffect blurs each pixel by: the farthest of its samples, or for the near blur the nearest
	/// (field_depth.wgsl)
	FieldDepth(bool),
	/// The parts, per MSAA sample count: (samples, double-sided parts'?)
	Opaque(u32, bool),
	/// Lean opaque PBR + Neon pipeline for mobile GPUs (`fs_opaque_simple`).
	OpaqueSimple(u32, bool),
	Transparent(u32, bool),
	/// As Transparent, over the world without a depth test.
	OnTop(u32, bool),
	/// As Transparent, a SelectionSphere's outline: each pixel against the ball inside its mesh, at that ball's depth
	/// (`fs_ball_outline`), by sample count.
	BallOutline(u32),
	/// Transparent Glass (`fs_glass`, replacing what is behind it, writing its depth)
	Glass(u32, bool),
	/// The terrain's water, which no other entry shades: see-through (`fs_water`, as Glass over a copy of the opaque scene)
	Water(u32, bool),
	/// and at a WaterTransparency of 0 (`fs_water_opaque`, with the opaque parts)
	WaterOpaque(u32, bool),
	/// Depth alone where a transparent part is opaque (`fs_cutout_depth`), after its colour
	CutoutDepth(u32, bool),
	/// A part at Transparency 0 whose SurfaceAppearance is in AlphaMode Transparency covering its
	/// alpha's share of the samples (`fs_coverage`, multisampled targets)
	Coverage(u32, bool),
	/// Decals over their (already drawn) part: equal-or-nearer depth, blended, no depth writes;
	/// (samples, on a posed skinned mesh, projected from its bind pose: a second vertex buffer, the bind
	/// mesh's, `vs_decal_bind`?)
	Decal(u32, bool),
	Sky(u32),
	/// Lean sky pipeline for mobile GPUs without stars, clouds or atmosphere (`fs_sky_simple`).
	SkySimple(u32),
	/// A decal of an adornment drawn on top of everything (HandleAdornment.AlwaysOnTop), by sample count.
	DecalOnTop(u32),
}

impl Key {
	/// How many there are ([`Key::index`]).
	#[doc(hidden)]
	pub const COUNT: usize = 106;

	/// With a sample count the pipelines are made for: one [`SAMPLE_COUNTS`] lacks draws with the
	/// first's.
	#[doc(hidden)]
	pub fn listed(self) -> Self {
		let listed = |samples: u32| if SAMPLE_COUNTS.contains(&samples) { samples } else { SAMPLE_COUNTS[0] };
		match self {
			Key::Opaque(samples, double_sided) => Key::Opaque(listed(samples), double_sided),
			Key::OpaqueSimple(samples, double_sided) => Key::OpaqueSimple(listed(samples), double_sided),
			Key::Transparent(samples, double_sided) => Key::Transparent(listed(samples), double_sided),
			Key::OnTop(samples, double_sided) => Key::OnTop(listed(samples), double_sided),
			Key::Glass(samples, double_sided) => Key::Glass(listed(samples), double_sided),
			Key::Water(samples, double_sided) => Key::Water(listed(samples), double_sided),
			Key::WaterOpaque(samples, double_sided) => Key::WaterOpaque(listed(samples), double_sided),
			Key::CutoutDepth(samples, double_sided) => Key::CutoutDepth(listed(samples), double_sided),
			Key::Coverage(samples, double_sided) => Key::Coverage(listed(samples), double_sided),
			Key::Decal(samples, bind_pose) => Key::Decal(listed(samples), bind_pose),
			Key::Sky(samples) => Key::Sky(listed(samples)),
			Key::SkySimple(samples) => Key::SkySimple(listed(samples)),
			Key::DecalOnTop(samples) => Key::DecalOnTop(listed(samples)),
			Key::BallOutline(samples) => Key::BallOutline(listed(samples)),
			other => other,
		}
	}

	/// Its place among the pipelines kept (a [`Key::listed`] one's).
	#[doc(hidden)]
	pub fn index(self) -> usize {
		let sample = |samples: u32| SAMPLE_COUNTS.iter().position(|&count| count == samples).unwrap_or(0);
		// 1 and 4 samples where they always were, 2 (graphics quality level 17) after the rest
		let family = |first: usize, two: usize, samples: u32, flag: bool| match sample(samples) {
			2 => two + flag as usize,
			index => first + index * 2 + flag as usize,
		};
		match self {
			Key::FieldDepth(nearest) => nearest as usize,
			Key::SunDepth => 2,
			Key::SunDepthFront => 3,
			Key::SunMoments => 4,
			Key::SunBlur => 5,
			Key::AoResolve => 6,
			Key::Ao => 7,
			Key::AoBlur => 8,
			Key::AoUp => 9,
			Key::BloomExtract => 10,
			Key::BloomDown => 11,
			Key::BloomUp => 12,
			Key::Resolve => 13,
			Key::ResolveOpaque => 58,
			Key::SceneDepth(double_sided) => 14 + double_sided as usize,
			Key::SceneDepthCutout(double_sided) => 16 + double_sided as usize,
			Key::SceneDepthCoverage(double_sided) => 18 + double_sided as usize,
			Key::AoPrepass(double_sided) => 20 + double_sided as usize,
			Key::AoPrepassCoverage(double_sided) => 22 + double_sided as usize,
			Key::AoPrepassSamples(double_sided) => 24 + double_sided as usize,
			Key::AoPrepassCoverageSamples(double_sided) => 26 + double_sided as usize,
			Key::OpaqueShare(multisampled) => 28 + multisampled as usize,
			Key::Opaque(samples, double_sided) => family(30, 62, samples, double_sided),
			Key::Transparent(samples, double_sided) => family(34, 64, samples, double_sided),
			Key::OnTop(samples, double_sided) => family(76, 80, samples, double_sided),
			Key::Glass(samples, double_sided) => family(38, 66, samples, double_sided),
			Key::Water(samples, double_sided) => family(94, 98, samples, double_sided),
			Key::WaterOpaque(samples, double_sided) => family(100, 104, samples, double_sided),
			Key::CutoutDepth(samples, double_sided) => family(42, 68, samples, double_sided),
			Key::Coverage(samples, double_sided) => family(46, 70, samples, double_sided),
			Key::Decal(samples, bind_pose) => family(50, 72, samples, bind_pose),
			Key::Sky(samples) => match sample(samples) {
				2 => 74,
				index => 54 + index,
			},
			Key::AoHalf => 56,
			Key::DecalOnTop(samples) => match sample(samples) {
				2 => 61,
				index => 82 + index,
			},
			Key::OpaqueSimple(samples, double_sided) => 84 + sample(samples) * 2 + double_sided as usize,
			Key::SkySimple(samples) => 90 + sample(samples),
			Key::BloomExtractFast => 93,
			Key::SunMomentsArray => 57,
			Key::BallOutline(samples) => [59, 60, 75][sample(samples)],
		}
	}

	/// Every key.
	#[doc(hidden)]
	pub fn all() -> Vec<Key> {
		let mut keys = vec![
			Key::SunDepth,
			Key::SunDepthFront,
			Key::SunMoments,
			Key::SunMomentsArray,
			Key::SunBlur,
			Key::AoResolve,
			Key::AoHalf,
			Key::Ao,
			Key::AoBlur,
			Key::AoUp,
			Key::BloomExtract,
			Key::BloomExtractFast,
			Key::BloomDown,
			Key::BloomUp,
			Key::Resolve,
			Key::ResolveOpaque,
		];
		for flag in [false, true] {
			keys.extend([Key::FieldDepth(flag), Key::SceneDepth(flag), Key::SceneDepthCutout(flag), Key::SceneDepthCoverage(flag), Key::AoPrepass(flag), Key::AoPrepassCoverage(flag), Key::AoPrepassSamples(flag), Key::AoPrepassCoverageSamples(flag), Key::OpaqueShare(flag)]);
			for samples in SAMPLE_COUNTS {
				keys.extend([Key::Opaque(samples, flag), Key::OpaqueSimple(samples, flag), Key::Transparent(samples, flag), Key::OnTop(samples, flag), Key::Glass(samples, flag), Key::Water(samples, flag), Key::WaterOpaque(samples, flag), Key::CutoutDepth(samples, flag), Key::Coverage(samples, flag), Key::Decal(samples, flag)]);
			}
		}
		keys.extend(SAMPLE_COUNTS.map(Key::Sky));
		keys.extend(SAMPLE_COUNTS.map(Key::SkySimple));
		keys.extend(SAMPLE_COUNTS.map(Key::DecalOnTop));
		keys.extend(SAMPLE_COUNTS.map(Key::BallOutline));
		keys
	}
}

/// A shader module, made with the first pipeline of its.
#[derive(Clone, Copy)]
enum Module {
	Mesh,
	MeshBindless,
	Sky,
	Resolve,
	Bloom,
	Ao,
	SunBlur,
	OpaqueShare,
	FieldDepth,
}

/// What the effects make their pipelines with (render::post, beams, particles, guis): each the first
/// time something draws with it, counted with the device's ([`Pipelines::get`]).
#[derive(Clone)]
pub struct Maker {
	pub device: wgpu::Device,
	pub cache: Option<wgpu::PipelineCache>,
	made: Arc<AtomicU64>,
}

impl Maker {
	pub fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>, made: &Arc<AtomicU64>) -> Self {
		Self { device: device.clone(), cache: cache.cloned(), made: made.clone() }
	}

	/// The pipeline kept in `slot`, made by `make` when nothing drew with it yet (`label`: its name in
	/// a profile, [`making`]).
	pub fn once<'a, T>(&self, slot: &'a OnceLock<T>, label: &dyn std::fmt::Debug, make: impl FnOnce() -> T) -> &'a T {
		slot.get_or_init(|| {
			let _making = making(&self.made, label);
			make()
		})
	}
}

/// A pipeline (or a pass's few) being made on its device: counted as made ([`Maker`]) once the returned
/// value is dropped, after the driver has it (a count that ran ahead had the views that ended meanwhile
/// save the driver's cache without it, and its own views find nothing new to save). `R_OBJECT_PROFILE`:
/// says then which it was and what its making took, so a run shows the pipelines it makes and what
/// each costs (a software adapter's, and DX12's on any GPU, compile their shaders in every process).
#[doc(hidden)]
pub fn making<'a>(made: &'a AtomicU64, label: &'a dyn std::fmt::Debug) -> Making<'a> {
	Making { made, profile: std::env::var_os("R_OBJECT_PROFILE").is_some().then(|| (label, std::time::Instant::now())) }
}

#[doc(hidden)]
pub struct Making<'a> {
	made: &'a AtomicU64,
	profile: Option<(&'a dyn std::fmt::Debug, std::time::Instant)>,
}

impl Drop for Making<'_> {
	fn drop(&mut self) {
		if let Some((label, start)) = self.profile {
			eprintln!("profile: pipeline {label:?} made in {:.1} ms", start.elapsed().as_secs_f64() * 1000.0);
		}
		self.made.fetch_add(1, Ordering::Release);
	}
}

/// The pipelines of one kind of effect (the post effects', beams' and trails', particles', GUIs'): their
/// layouts and their shader module made the first time a view draws one of the kind, each pipeline the
/// first time something draws with it.
pub struct Lazy<T> {
	made: OnceLock<T>,
	make: Box<dyn Fn() -> T + Send + Sync>,
}

impl<T> Lazy<T> {
	pub fn new(make: impl Fn() -> T + Send + Sync + 'static) -> Self {
		Self { made: OnceLock::new(), make: Box::new(make) }
	}

	/// Whether a view drew one of the kind already.
	#[doc(hidden)]
	pub fn is_made(&self) -> bool {
		self.made.get().is_some()
	}
}

impl<T> std::ops::Deref for Lazy<T> {
	type Target = T;

	fn deref(&self) -> &T {
		self.made.get_or_init(|| (self.make)())
	}
}

pub struct Pipelines {
	device: wgpu::Device,
	cache: Option<wgpu::PipelineCache>,
	/// Counts the pipelines made on the device (render::gpu::Gpu::save_pipeline_cache)
	made: Arc<AtomicU64>,
	pub frame_layout: wgpu::BindGroupLayout,
	pub material_layout: wgpu::BindGroupLayout,
	pub sky_layout: wgpu::BindGroupLayout,
	pub resolve_layout: wgpu::BindGroupLayout,
	pub bloom_layout: wgpu::BindGroupLayout,
	/// The ambient occlusion: its inputs drawn from the opaque parts, the occlusion and its blur
	/// (render::ao)
	pub ao_layout: wgpu::BindGroupLayout,
	/// Nearest, clamped to the edge (the occlusion's gathers of the half-resolution depth)
	pub nearest: wgpu::Sampler,
	pub ao_resolve_layout: wgpu::BindGroupLayout,
	pub sun_moments_layout: wgpu::BindGroupLayout,
	pub sun_blur_layout: wgpu::BindGroupLayout,
	/// A blur's uniform and an array of depth layers: the sun's cascades', the local lights' faces'
	pub depth_layers_layout: wgpu::BindGroupLayout,
	/// Texture residency's feedback (render::residency): a material's sampler and maps' sizes and
	/// slots, and the buffer the fragments record into
	pub residency_material_layout: wgpu::BindGroupLayout,
	pub residency_layout: wgpu::BindGroupLayout,
	/// A window's world's opaque share (`Key::OpaqueShare`): its depth, single-sampled and multisampled
	opaque_share_layouts: [wgpu::BindGroupLayout; 2],
	/// The depth of field's depth (`Key::FieldDepth`): the samples' and the single-sampled one
	field_depth_layout: wgpu::BindGroupLayout,
	/// The frame's bind group alone (the shadow passes' layout)
	shadow_pipeline_layout: wgpu::PipelineLayout,
	/// The frame's and a material's bind groups
	mesh_pipeline_layout: wgpu::PipelineLayout,
	/// Bindless material layout & pipeline layout for GPU-driven indirect draws (`None` when unsupported).
	bindless_material_layout: Option<wgpu::BindGroupLayout>,
	bindless_mesh_pipeline_layout: Option<wgpu::PipelineLayout>,
	/// The sky's layout, Terrain Clouds' passes' too (`clouds`)
	sky_pipeline_layout: wgpu::PipelineLayout,
	residency_pipeline_layout: wgpu::PipelineLayout,
	resolve_pipeline_layout: wgpu::PipelineLayout,
	bloom_pipeline_layout: wgpu::PipelineLayout,
	ao_resolve_pipeline_layout: wgpu::PipelineLayout,
	ao_pipeline_layout: wgpu::PipelineLayout,
	modules: [OnceLock<wgpu::ShaderModule>; 9],
	pipelines: [OnceLock<wgpu::RenderPipeline>; Key::COUNT],
	/// Lazy bindless mesh pipelines (indexed by `sample_index * 2 + double_sided`).
	opaque_bindless: [OnceLock<wgpu::RenderPipeline>; SAMPLE_COUNTS.len() * 2],
	coverage_bindless: [OnceLock<wgpu::RenderPipeline>; SAMPLE_COUNTS.len() * 2],
	/// `[single_1x, double_1x, single_msaa, double_msaa]`
	ao_prepass_coverage_bindless: [OnceLock<wgpu::RenderPipeline>; 4],
	/// `[cutout_single, cutout_double, coverage_single, coverage_double]`
	scene_depth_cutout_bindless: [OnceLock<wgpu::RenderPipeline>; 4],
	/// Sun shadow cutout bindless `[single, double]`.
	shadow_cutout_bindless: [OnceLock<wgpu::RenderPipeline>; 2],
	/// A clip's occlusion kept between frames (render::ao::AoHistory), made the first time one is kept
	ao_history: OnceLock<AoHistoryPipelines>,
	/// The local lights' shadow passes, writing each fragment's own depth with no bias (`fs_point_shadow`,
	/// `fs_point_shadow_cutout`), made the first time one casts
	point_shadow: OnceLock<[wgpu::RenderPipeline; 4]>,
	/// Fallback fragment passes for the local lights' shadow moments when storage-texture compute is
	/// unavailable (`fs_point_shadow_rows`, `fs_point_shadow_cols`, `fs_point_shadow_empty`)
	point_shadow_blur: OnceLock<[wgpu::RenderPipeline; 3]>,
	/// Fused compute passes for the local lights' shadow moments (`cs_point_shadow_moments`,
	/// `cs_point_shadow_empty`), made the first time one casts on an adapter supporting `Rgba16Float` storage
	point_shadow_moments: OnceLock<PointMomentsPipelines>,
	/// A live view's kept local-light faces: their depth put back from the static casters' and cleared
	/// under a scissor (render::kept_shadows)
	kept_light_depth: OnceLock<[wgpu::RenderPipeline; 2]>,
	/// The sun's shadow passes for parts whose colour map's alpha cuts their shadow (`fs_shadow_cutout`), made the
	/// first time one casts: single- and double-sided
	shadow_cutout: OnceLock<[wgpu::RenderPipeline; 2]>,
	/// The shadow passes for a Decal or Texture on a part that casts none of its own, by [`DecalShadowPass`],
	/// each made the first time one casts in it
	decal_shadow: [OnceLock<wgpu::RenderPipeline>; 2],
	/// Terrain Clouds' march into their reduced buffer and its blur (sky.wgsl `fs_clouds`,
	/// `fs_cloud_blur`), made the first time a view draws them
	clouds: OnceLock<[wgpu::RenderPipeline; 2]>,
	/// Residency's pipelines per sample count (`SAMPLE_COUNTS`), made the first time a view reads levels:
	/// surfaces, decals, decals on posed skinned meshes (`fs_residency`, `fs_residency_decal`)
	residency: [OnceLock<[wgpu::RenderPipeline; 3]>; SAMPLE_COUNTS.len()],
}

// WebGPU guarantees 1 and 4 for every render format; 2 (a client's anti-aliasing at graphics quality level 17,
// crate::quality::Quality::msaa) and 8 are adapter-specific: a view draws 2 only where the device has them for its
// targets (render::two_samples)
pub const SAMPLE_COUNTS: [u32; 3] = [1, 4, 2];

fn texture_entry(binding: u32, view_dimension: wgpu::TextureViewDimension, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
	wgpu::BindGroupLayoutEntry {
		binding,
		visibility: wgpu::ShaderStages::FRAGMENT,
		ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false },
		count: None,
	}
}

fn sampler_entry(binding: u32, kind: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
	wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(kind), count: None }
}

fn buffer_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
	wgpu::BindGroupLayoutEntry {
		binding,
		visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
		ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
		count: None,
	}
}

impl Pipelines {
	/// The layouts the passes bind by: no pipeline yet and no shader module ([`Pipelines::get`]). `made`
	/// counts the pipelines made on the device. `bindless_capacity` is the bindless sampled-texture
	/// array size (`0` when bindless GPU-driven rendering is unavailable on this adapter).
	pub fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>, made: Arc<AtomicU64>, bindless_capacity: u32) -> Self {
		let float = wgpu::TextureSampleType::Float { filterable: true };
		let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("frame"),
			entries: &[
				buffer_entry(0, wgpu::BufferBindingType::Uniform),
				buffer_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
				// the sun's blurred shadow moments (shadow.wgsl)
				texture_entry(2, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: false }),
				texture_entry(4, wgpu::TextureViewDimension::Cube, float),
				sampler_entry(5, wgpu::SamplerBindingType::Filtering),
				texture_entry(6, wgpu::TextureViewDimension::D2, float),
				buffer_entry(7, wgpu::BufferBindingType::Storage { read_only: true }),
				// the opaque scene's depth (ForceField contact glow)
				texture_entry(8, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Depth),
				// the Organic pattern's noise
				texture_entry(9, wgpu::TextureViewDimension::D2, float),
				// the surface atlas (Studs, Inlet, ...): albedo and normal
				texture_entry(10, wgpu::TextureViewDimension::D2, float),
				texture_entry(11, wgpu::TextureViewDimension::D2, float),
				// Studio's wang index (pre-2022 Wang-tiled materials)
				texture_entry(12, wgpu::TextureViewDimension::D2, float),
				// local lights' shadow faces' view-projections (six per light with Shadows)
				buffer_entry(14, wgpu::BufferBindingType::Storage { read_only: true }),
				// the light grid's sky visibility (notes/render.md "Light grid")
				texture_entry(15, wgpu::TextureViewDimension::D3, float),
				// the ambient occlusion (notes/render.md "Ambient occlusion")
				texture_entry(16, wgpu::TextureViewDimension::D2, float),
				// the opaque scene's colour that Glass shows through it
				texture_entry(17, wgpu::TextureViewDimension::D2, float),
				// the lights' voxels baked for the view (render::voxel_field)
				texture_entry(18, wgpu::TextureViewDimension::D3, float),
				// the sky chain distant surfaces fade into through the Atmosphere (common.wgsl `atmosphere_fog`)
				texture_entry(19, wgpu::TextureViewDimension::Cube, float),
				// the view's lights by cluster (render::light_clusters)
				buffer_entry(20, wgpu::BufferBindingType::Storage { read_only: true }),
				// and their warped shadow moments (shadow_blur.wgsl `fs_point_shadow_cols`)
				texture_entry(22, wgpu::TextureViewDimension::D2Array, wgpu::TextureSampleType::Float { filterable: false }),
				// the pre-2022 materials' detail normal maps, a layer each (render::detail)
				texture_entry(23, wgpu::TextureViewDimension::D2Array, float),
			],
		});
		let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("material"),
			entries: &[
				texture_entry(0, wgpu::TextureViewDimension::D2, float),
				texture_entry(1, wgpu::TextureViewDimension::D2, float),
				texture_entry(2, wgpu::TextureViewDimension::D2, float),
				texture_entry(3, wgpu::TextureViewDimension::D2, float),
				sampler_entry(4, wgpu::SamplerBindingType::Filtering),
				texture_entry(5, wgpu::TextureViewDimension::D2, float),
				// each map's full size (mesh.wgsl MaterialInfo)
				buffer_entry(6, wgpu::BufferBindingType::Uniform),
				// a part's own texture's, without anisotropy
				sampler_entry(7, wgpu::SamplerBindingType::Filtering),
			],
		});
		let sky_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("sky"),
			entries: &[
				buffer_entry(0, wgpu::BufferBindingType::Uniform),
				texture_entry(1, wgpu::TextureViewDimension::Cube, float),
				sampler_entry(2, wgpu::SamplerBindingType::Filtering),
				buffer_entry(3, wgpu::BufferBindingType::Uniform),
				// the sun's and the moon's textures
				texture_entry(4, wgpu::TextureViewDimension::D2, float),
				texture_entry(5, wgpu::TextureViewDimension::D2, float),
				// the skybox's six images
				texture_entry(6, wgpu::TextureViewDimension::D2Array, float),
				// Terrain Clouds' shape volume and detail volume (render::clouds)
				texture_entry(7, wgpu::TextureViewDimension::D3, float),
				sampler_entry(8, wgpu::SamplerBindingType::Filtering),
				texture_entry(9, wgpu::TextureViewDimension::D3, float),
				// their buffer at a reduced size (render::clouds::buffer_size): the march's for the blur,
				// the blurred one for the sky
				texture_entry(10, wgpu::TextureViewDimension::D2, float),
			],
		});
		let unfiltered = wgpu::TextureSampleType::Float { filterable: false };
		let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("resolve"),
			entries: &[
				texture_entry(0, wgpu::TextureViewDimension::D2, unfiltered),
				buffer_entry(1, wgpu::BufferBindingType::Uniform),
				// the bloom at half the picture's resolution, sampled bilinearly
				texture_entry(2, wgpu::TextureViewDimension::D2, float),
				sampler_entry(4, wgpu::SamplerBindingType::Filtering),
				// SunRaysEffect's rays, a quarter of the resolution
				texture_entry(6, wgpu::TextureViewDimension::D2, float),
			],
		});
		let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("bloom"),
			entries: &[
				texture_entry(0, wgpu::TextureViewDimension::D2, float),
				buffer_entry(1, wgpu::BufferBindingType::Uniform),
				// fs_up: the level the coarser one is added to
				texture_entry(2, wgpu::TextureViewDimension::D2, unfiltered),
				sampler_entry(3, wgpu::SamplerBindingType::Filtering),
			],
		});

		let ao_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("ao"),
			entries: &[
				texture_entry(0, wgpu::TextureViewDimension::D2, unfiltered),
				texture_entry(1, wgpu::TextureViewDimension::D2, unfiltered),
				buffer_entry(2, wgpu::BufferBindingType::Uniform),
				texture_entry(3, wgpu::TextureViewDimension::D2, unfiltered),
				texture_entry(7, wgpu::TextureViewDimension::D2, unfiltered),
				sampler_entry(8, wgpu::SamplerBindingType::NonFiltering),
			],
		});
		let multisampled = |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
			binding,
			visibility: wgpu::ShaderStages::FRAGMENT,
			ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: true },
			count: None,
		};
		let ao_resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("ao resolve"),
			entries: &[buffer_entry(2, wgpu::BufferBindingType::Uniform), multisampled(5, unfiltered), multisampled(6, unfiltered)],
		});

		let sun_moments_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("sun moments"),
			entries: &[buffer_entry(0, wgpu::BufferBindingType::Uniform), texture_entry(1, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Depth)],
		});
		let sun_blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("sun blur"),
			entries: &[buffer_entry(0, wgpu::BufferBindingType::Uniform), texture_entry(2, wgpu::TextureViewDimension::D2, unfiltered)],
		});
		let depth_layers_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("depth layers"),
			entries: &[buffer_entry(0, wgpu::BufferBindingType::Uniform), texture_entry(3, wgpu::TextureViewDimension::D2Array, wgpu::TextureSampleType::Depth)],
		});
		let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
			label: Some("mesh"),
			bind_group_layouts: &[&frame_layout, &material_layout],
			push_constant_ranges: &[],
		});
		let (bindless_material_layout, bindless_mesh_pipeline_layout) = if let Some(count) = std::num::NonZeroU32::new(bindless_capacity) {
			let b_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
				label: Some("bindless material"),
				entries: &[
					wgpu::BindGroupLayoutEntry {
						binding: 0,
						visibility: wgpu::ShaderStages::FRAGMENT,
						ty: wgpu::BindingType::Texture { sample_type: float, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
						count: Some(count),
					},
					wgpu::BindGroupLayoutEntry {
						binding: 1,
						visibility: wgpu::ShaderStages::FRAGMENT,
						ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
						count: None,
					},
					wgpu::BindGroupLayoutEntry {
						binding: 2,
						visibility: wgpu::ShaderStages::FRAGMENT,
						ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
						count: None,
					},
					sampler_entry(3, wgpu::SamplerBindingType::Filtering),
					sampler_entry(4, wgpu::SamplerBindingType::Filtering),
					sampler_entry(5, wgpu::SamplerBindingType::Filtering),
					sampler_entry(6, wgpu::SamplerBindingType::Filtering),
				],
			});
			let b_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
				label: Some("mesh bindless"),
				bind_group_layouts: &[&frame_layout, &b_layout],
				push_constant_ranges: &[],
			});
			(Some(b_layout), Some(b_pl))
		} else {
			(None, None)
		};
		let residency_material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("residency material"),
			entries: &[sampler_entry(4, wgpu::SamplerBindingType::Filtering), buffer_entry(6, wgpu::BufferBindingType::Uniform)],
		});
		let residency_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("residency"),
			entries: &[wgpu::BindGroupLayoutEntry {
				binding: 0,
				visibility: wgpu::ShaderStages::FRAGMENT,
				ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
				count: None,
			}],
		});
		let residency_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
			label: Some("residency"),
			bind_group_layouts: &[&frame_layout, &residency_material_layout, &residency_layout],
			push_constant_ranges: &[],
		});
		let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
			label: Some("shadow"),
			bind_group_layouts: &[&frame_layout],
			push_constant_ranges: &[],
		});
		let sky_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
			label: Some("sky"),
			bind_group_layouts: &[&sky_layout],
			push_constant_ranges: &[],
		});
		let resolve_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
			label: Some("resolve"),
			bind_group_layouts: &[&resolve_layout],
			push_constant_ranges: &[],
		});

		let opaque_share_layouts = [false, true].map(|multisampled| {
			device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
				label: Some("opaque share"),
				entries: &[wgpu::BindGroupLayoutEntry {
					binding: multisampled as u32,
					visibility: wgpu::ShaderStages::FRAGMENT,
					// a multisampled depth read as a float texture (ao.wgsl's depth_samples)
					ty: wgpu::BindingType::Texture { sample_type: if multisampled { unfiltered } else { wgpu::TextureSampleType::Depth }, view_dimension: wgpu::TextureViewDimension::D2, multisampled },
					count: None,
				}],
			})
		});
		let field_depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("field depth"),
			entries: &[(unfiltered, true), (wgpu::TextureSampleType::Depth, false)].map(|(sample_type, multisampled)| wgpu::BindGroupLayoutEntry {
				binding: !multisampled as u32,
				visibility: wgpu::ShaderStages::FRAGMENT,
				ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled },
				count: None,
			}),
		});
		let bloom_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
			label: Some("bloom"),
			bind_group_layouts: &[&bloom_layout],
			push_constant_ranges: &[],
		});
		let ao_resolve_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ao resolve"), bind_group_layouts: &[&ao_resolve_layout], push_constant_ranges: &[] });
		let ao_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ao"), bind_group_layouts: &[&ao_layout], push_constant_ranges: &[] });
		Self {
			device: device.clone(),
			cache: cache.cloned(),
			made,
			frame_layout,
			material_layout,
			sky_layout,
			resolve_layout,
			bloom_layout,
			ao_layout,
			nearest: device.create_sampler(&wgpu::SamplerDescriptor { label: Some("nearest"), ..Default::default() }),
			ao_resolve_layout,
			sun_moments_layout,
			sun_blur_layout,
			depth_layers_layout,
			residency_material_layout,
			residency_layout,
			opaque_share_layouts,
			field_depth_layout,
			shadow_pipeline_layout: shadow_layout,
			mesh_pipeline_layout: mesh_layout,
			bindless_material_layout,
			bindless_mesh_pipeline_layout,
			sky_pipeline_layout,
			residency_pipeline_layout,
			resolve_pipeline_layout,
			bloom_pipeline_layout,
			ao_resolve_pipeline_layout,
			ao_pipeline_layout,
			modules: Default::default(),
			pipelines: std::array::from_fn(|_| OnceLock::new()),
			opaque_bindless: std::array::from_fn(|_| OnceLock::new()),
			coverage_bindless: std::array::from_fn(|_| OnceLock::new()),
			ao_prepass_coverage_bindless: std::array::from_fn(|_| OnceLock::new()),
			scene_depth_cutout_bindless: std::array::from_fn(|_| OnceLock::new()),
			shadow_cutout_bindless: std::array::from_fn(|_| OnceLock::new()),
			ao_history: OnceLock::new(),
			point_shadow: OnceLock::new(),
			point_shadow_blur: OnceLock::new(),
			point_shadow_moments: OnceLock::new(),
			kept_light_depth: OnceLock::new(),
			shadow_cutout: OnceLock::new(),
			decal_shadow: Default::default(),
			clouds: OnceLock::new(),
			residency: Default::default(),
		}
	}

	/// A shader module, its source read (naga) the first time a pipeline of its is made.
	fn module(&self, module: Module) -> &wgpu::ShaderModule {
		self.modules[module as usize].get_or_init(|| {
			let common = || shader_source("common.wgsl", COMMON);
			let fullscreen = || shader_source("fullscreen.wgsl", FULLSCREEN);
			let (label, source) = match module {
				Module::Mesh => (
					"mesh",
					format!(
						"{}\n{}\n{}\n{}\n{}\n{}",
						common(),
						shader_source("shadow.wgsl", SHADOW),
						shader_source("lights.wgsl", LIGHTS),
						shader_source("mesh_bound.wgsl", MESH_BOUND),
						shader_source("mesh.wgsl", MESH),
						shader_source("voxel_read.wgsl", VOXEL_READ)
					),
				),
				Module::MeshBindless => (
					"mesh bindless",
					format!(
						"{}\n{}\n{}\n{}\n{}\n{}",
						common(),
						shader_source("shadow.wgsl", SHADOW),
						shader_source("lights.wgsl", LIGHTS),
						shader_source("mesh_bindless.wgsl", MESH_BINDLESS),
						shader_source("mesh.wgsl", MESH),
						shader_source("voxel_read.wgsl", VOXEL_READ)
					),
				),
				Module::Sky => ("sky", format!("{}\n{}\n{}\n{}", common(), fullscreen(), shader_source("clouds.wgsl", CLOUDS), shader_source("sky.wgsl", SKY))),
				Module::Resolve => ("resolve", format!("{}\n{}\n{}", common(), fullscreen(), shader_source("resolve.wgsl", RESOLVE))),
				Module::Bloom => ("bloom", format!("{}\n{}\n{}", common(), fullscreen(), shader_source("bloom.wgsl", BLOOM))),
				Module::Ao => ("ao", format!("{}\n{}\n{}", common(), fullscreen(), shader_source("ao.wgsl", AO))),
				Module::SunBlur => ("sun blur", format!("{}\n{}", fullscreen(), shader_source("shadow_blur.wgsl", SHADOW_BLUR))),
				Module::OpaqueShare => ("opaque share", format!("{}\n{}", fullscreen(), shader_source("opaque_share.wgsl", OPAQUE_SHARE))),
				Module::FieldDepth => ("field depth", format!("{}\n{}", fullscreen(), shader_source("field_depth.wgsl", FIELD_DEPTH))),
			};
			self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) })
		})
	}

	/// The pipeline `key` names, made now if nothing drew with it yet: its entry points translated
	/// (naga) and the driver's compile, or its pipeline cache's copy.
	pub fn get(&self, key: Key) -> &wgpu::RenderPipeline {
		let key = key.listed();
		self.pipelines[key.index()].get_or_init(|| {
			let _making = making(&self.made, &key);
			self.make(key)
		})
	}

	/// Whether something drew with `key` already.
	pub fn is_made(&self, key: Key) -> bool {
		self.pipelines[key.listed().index()].get().is_some()
	}

	/// Whether everything `wanted` names is made: [`Pipelines::ensure`] would make nothing.
	pub fn all_made(&self, wanted: &[Key]) -> bool {
		wanted.iter().all(|key| self.is_made(*key))
	}

	/// The keys something drew with already.
	#[doc(hidden)]
	pub fn made_keys(&self) -> Vec<Key> {
		Key::all().into_iter().filter(|key| self.is_made(*key)).collect()
	}

	/// Makes what of `wanted` is not made yet side by side, on up to four threads (a pool's, where
	/// that is fewer: [`crate::worker_threads`]): what is about to draw names its pipelines, and waits
	/// once for all of them instead of once for each, one after the other, as it comes to them. The
	/// driver keeps its cache thread-safe.
	pub fn ensure(&self, wanted: &[Key]) {
		let mut missing: Vec<Key> = Vec::new();
		for key in wanted.iter().map(|key| key.listed()) {
			if self.pipelines[key.index()].get().is_none() && !missing.contains(&key) {
				missing.push(key);
			}
		}
		let threads = crate::worker_threads().min(4).min(missing.len());
		let next = AtomicUsize::new(0);
		let work = || {
			while let Some(key) = missing.get(next.fetch_add(1, Ordering::Relaxed)) {
				self.get(*key);
			}
		};
		if threads < 2 {
			work();
			return;
		}
		std::thread::scope(|scope| {
			for _ in 1..threads {
				scope.spawn(work);
			}
			work();
		});
	}

	fn make(&self, key: Key) -> wgpu::RenderPipeline {
		let back = Some(wgpu::Face::Back);
		// a single-sided part's back faces are culled
		let cull = |double_sided: bool| if double_sided { None } else { back };
		let all = wgpu::ColorWrites::ALL;
		let premultiplied = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
		let ao_target = |format: wgpu::TextureFormat| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL });
		match key {
			// a single-sided caster shadows from the faces turned towards the sun, as local lights' do:
			// an inside-out sphere does not darken its own inside (glass-zero sphere-t0-shadow,
			// sphere-plastic-shadow: an effect's bubble, Glass and SmoothPlastic, lit whole); local
			// lights' shadows come from the faces turned towards the light: a part around the light
			// (its own or another) does not darken the room (light-shadows "own-ball", "other-ball")
			Key::SunDepth => self.sun_depth_pipeline(None),
			Key::SunDepthFront => self.sun_depth_pipeline(back),
			Key::SunMoments => self.sun_pass("sun moments", &self.sun_moments_layout, "fs_sun_moments"),
			Key::SunMomentsArray => self.sun_pass("sun moments array", &self.depth_layers_layout, "fs_sun_moments_array"),
			Key::SunBlur => self.sun_pass("sun blur", &self.sun_blur_layout, "fs_sun_blur"),
			Key::AoResolve => self.ao_resolve_pipeline(),
			Key::AoHalf => self.ao_pipeline("fs_ao_half", &[ao_target(AO_SURFACE_FORMAT), ao_target(AO_NORMAL_FORMAT)]),
			Key::Ao => self.ao_pipeline("fs_ao", &[ao_target(AO_FORMAT)]),
			Key::AoBlur => self.ao_pipeline("fs_ao_blur", &[ao_target(AO_FORMAT)]),
			Key::AoUp => self.ao_pipeline("fs_ao_up", &[ao_target(AO_FORMAT)]),
			Key::BloomExtract => self.bloom_pipeline("fs_extract", &self.bloom_pipeline_layout),
			Key::BloomExtractFast => self.bloom_pipeline("fs_extract_fast", &self.bloom_pipeline_layout),
			Key::BloomDown => self.bloom_pipeline("fs_down", &self.bloom_pipeline_layout),
			Key::BloomUp => self.bloom_pipeline("fs_up", &self.bloom_pipeline_layout),
			Key::Resolve => self.resolve_pipeline("fs_resolve"),
			Key::ResolveOpaque => self.resolve_pipeline("fs_resolve_opaque"),
			Key::SceneDepth(double_sided) => self.scene_depth_pipeline(cull(double_sided)),
			Key::SceneDepthCutout(double_sided) => self.scene_depth_cutout_pipeline(cull(double_sided), "fs_cutout_prepass"),
			Key::SceneDepthCoverage(double_sided) => self.scene_depth_cutout_pipeline(cull(double_sided), "fs_coverage_prepass"),
			// the ambient occlusion: depths and normals of the opaque parts
			Key::AoPrepass(double_sided) => self.ao_prepass_pipeline(cull(double_sided), &self.shadow_pipeline_layout, "fs_ao_prepass", 1),
			Key::AoPrepassCoverage(double_sided) => self.ao_prepass_pipeline(cull(double_sided), &self.mesh_pipeline_layout, "fs_ao_prepass_coverage", 1),
			Key::AoPrepassSamples(double_sided) => self.ao_prepass_pipeline(cull(double_sided), &self.shadow_pipeline_layout, "fs_ao_prepass_samples", AO_SAMPLES),
			Key::AoPrepassCoverageSamples(double_sided) => self.ao_prepass_pipeline(cull(double_sided), &self.mesh_pipeline_layout, "fs_ao_prepass_coverage_samples", AO_SAMPLES),
			Key::OpaqueShare(multisampled) => self.opaque_share_pipeline(multisampled),
			Key::FieldDepth(nearest) => self.field_depth_pipeline(nearest),
			Key::Opaque(samples, double_sided) => self.mesh_pipeline(samples, "fs_opaque", cull(double_sided), None, true, all),
			Key::OpaqueSimple(samples, double_sided) => self.mesh_pipeline(samples, "fs_opaque_simple", cull(double_sided), None, true, all),
			Key::OnTop(samples, double_sided) => self.mesh_pipeline_compare("vs_main", &[Vertex::layout()], samples, "fs_transparent", cull(double_sided), Some(premultiplied), false, all, wgpu::CompareFunction::Always),
			Key::Transparent(samples, double_sided) => self.mesh_pipeline(samples, "fs_transparent", cull(double_sided), Some(premultiplied), false, all),
			Key::BallOutline(samples) => self.mesh_pipeline(samples, "fs_ball_outline", back, Some(premultiplied), false, all),
			Key::Glass(samples, double_sided) => self.mesh_pipeline(samples, "fs_glass", cull(double_sided), None, true, all),
			Key::Water(samples, double_sided) => self.mesh_pipeline(samples, "fs_water", cull(double_sided), None, true, all),
			Key::WaterOpaque(samples, double_sided) => self.mesh_pipeline(samples, "fs_water_opaque", cull(double_sided), None, true, all),
			Key::CutoutDepth(samples, double_sided) => self.mesh_pipeline(samples, "fs_cutout_depth", cull(double_sided), None, true, wgpu::ColorWrites::empty()),
			Key::Coverage(samples, double_sided) => self.mesh_pipeline(samples, "fs_coverage", cull(double_sided), None, true, all),
			Key::Decal(samples, false) => self.mesh_pipeline(samples, "fs_decal", back, Some(premultiplied), false, all),
			Key::Decal(samples, true) => self.mesh_pipeline_from("vs_decal_bind", &[Vertex::layout(), Vertex::bind_layout()], samples, "fs_decal", back, Some(premultiplied), false, all),
			Key::Sky(samples) => self.sky_pipeline(samples, "fs_sky"),
			Key::SkySimple(samples) => self.sky_pipeline(samples, "fs_sky_simple"),
			Key::DecalOnTop(samples) => self.mesh_pipeline_compare("vs_main", &[Vertex::layout()], samples, "fs_decal", back, Some(premultiplied), false, all, wgpu::CompareFunction::Always),
		}
	}

	fn sun_depth_pipeline(&self, cull: Option<wgpu::Face>) -> wgpu::RenderPipeline {
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some("sun depth"),
			layout: Some(&self.shadow_pipeline_layout),
			vertex: wgpu::VertexState { module: self.module(Module::Mesh), entry_point: Some("vs_shadow"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
			primitive: wgpu::PrimitiveState { cull_mode: cull, ..Default::default() },
			depth_stencil: Some(wgpu::DepthStencilState {
				format: SHADOW_FORMAT,
				depth_write_enabled: true,
				depth_compare: wgpu::CompareFunction::LessEqual,
				stencil: Default::default(),
				bias: Default::default(),
			}),
			multisample: Default::default(),
			fragment: None,
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	fn sun_pass(&self, label: &str, layout: &wgpu::BindGroupLayout, entry: &str) -> wgpu::RenderPipeline {
		self.blur_pass(label, layout, entry, SUN_MOMENTS_FORMAT)
	}

	fn blur_pass(&self, label: &str, layout: &wgpu::BindGroupLayout, entry: &str, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
		let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[layout], push_constant_ranges: &[] });
		let module = self.module(Module::SunBlur);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some(label),
			layout: Some(&pipeline_layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
			primitive: wgpu::PrimitiveState::default(),
			depth_stencil: None,
			multisample: Default::default(),
			fragment: Some(wgpu::FragmentState {
				module,
				entry_point: Some(entry),
				targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
				compilation_options: Default::default(),
			}),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	fn scene_depth_pipeline(&self, cull: Option<wgpu::Face>) -> wgpu::RenderPipeline {
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some("scene depth"),
			layout: Some(&self.shadow_pipeline_layout),
			vertex: wgpu::VertexState { module: self.module(Module::Mesh), entry_point: Some("vs_main"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
			primitive: wgpu::PrimitiveState { cull_mode: cull, ..Default::default() },
			depth_stencil: Some(wgpu::DepthStencilState {
				format: DEPTH_FORMAT,
				depth_write_enabled: true,
				depth_compare: wgpu::CompareFunction::GreaterEqual,
				stencil: Default::default(),
				bias: Default::default(),
			}),
			multisample: Default::default(),
			fragment: None,
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	fn scene_depth_cutout_pipeline(&self, cull: Option<wgpu::Face>, entry: &str) -> wgpu::RenderPipeline {
		let module = self.module(Module::Mesh);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some("scene depth cutout"),
			layout: Some(&self.mesh_pipeline_layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_main"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
			primitive: wgpu::PrimitiveState { cull_mode: cull, ..Default::default() },
			depth_stencil: Some(wgpu::DepthStencilState {
				format: DEPTH_FORMAT,
				depth_write_enabled: true,
				depth_compare: wgpu::CompareFunction::GreaterEqual,
				stencil: Default::default(),
				bias: Default::default(),
			}),
			multisample: Default::default(),
			fragment: Some(wgpu::FragmentState { module, entry_point: Some(entry), targets: &[], compilation_options: Default::default() }),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	#[allow(clippy::too_many_arguments)]
	fn mesh_pipeline_from(&self, vertex: &str, buffers: &[wgpu::VertexBufferLayout], samples: u32, entry: &str, cull: Option<wgpu::Face>, blend: Option<wgpu::BlendState>, write_depth: bool, write_mask: wgpu::ColorWrites) -> wgpu::RenderPipeline {
		self.mesh_pipeline_compare(vertex, buffers, samples, entry, cull, blend, write_depth, write_mask, wgpu::CompareFunction::GreaterEqual)
	}

	#[allow(clippy::too_many_arguments)]
	fn mesh_pipeline_compare(&self, vertex: &str, buffers: &[wgpu::VertexBufferLayout], samples: u32, entry: &str, cull: Option<wgpu::Face>, blend: Option<wgpu::BlendState>, write_depth: bool, write_mask: wgpu::ColorWrites, depth_compare: wgpu::CompareFunction) -> wgpu::RenderPipeline {
		let module = self.module(Module::Mesh);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some(entry),
			layout: Some(&self.mesh_pipeline_layout),
			vertex: wgpu::VertexState { module, entry_point: Some(vertex), buffers, compilation_options: Default::default() },
			primitive: wgpu::PrimitiveState { cull_mode: cull, ..Default::default() },
			depth_stencil: Some(wgpu::DepthStencilState {
				format: DEPTH_FORMAT,
				depth_write_enabled: write_depth,
				depth_compare,
				stencil: Default::default(),
				bias: Default::default(),
			}),
			multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
			fragment: Some(wgpu::FragmentState {
				module,
				entry_point: Some(entry),
				targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend, write_mask })],
				compilation_options: Default::default(),
			}),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	#[doc(hidden)]
	pub fn ao_depth_check(&self) -> wgpu::RenderPipeline {
		self.mesh_pipeline_compare("vs_main", &[Vertex::layout()], AO_SAMPLES, "fs_cutout_depth", None, None, false, wgpu::ColorWrites::ALL, wgpu::CompareFunction::Equal)
	}

	fn mesh_pipeline(&self, samples: u32, entry: &str, cull: Option<wgpu::Face>, blend: Option<wgpu::BlendState>, write_depth: bool, write_mask: wgpu::ColorWrites) -> wgpu::RenderPipeline {
		self.mesh_pipeline_from("vs_main", &[Vertex::layout()], samples, entry, cull, blend, write_depth, write_mask)
	}

	fn sky_pipeline(&self, samples: u32, entry: &str) -> wgpu::RenderPipeline {
		let module = self.module(Module::Sky);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some(entry),
			layout: Some(&self.sky_pipeline_layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
			primitive: Default::default(),
			depth_stencil: Some(wgpu::DepthStencilState {
				format: DEPTH_FORMAT,
				depth_write_enabled: false,
				depth_compare: wgpu::CompareFunction::Equal,
				stencil: Default::default(),
				bias: Default::default(),
			}),
			multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
			fragment: Some(wgpu::FragmentState {
				module,
				entry_point: Some(entry),
				targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
				compilation_options: Default::default(),
			}),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	fn resolve_pipeline(&self, entry: &str) -> wgpu::RenderPipeline {
		let module = self.module(Module::Resolve);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some("resolve"),
			layout: Some(&self.resolve_pipeline_layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
			primitive: Default::default(),
			depth_stencil: None,
			multisample: Default::default(),
			fragment: Some(wgpu::FragmentState {
				module,
				entry_point: Some(entry),
				targets: &[Some(wgpu::ColorTargetState { format: OUTPUT_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
				compilation_options: Default::default(),
			}),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	fn opaque_share_pipeline(&self, multisampled: bool) -> wgpu::RenderPipeline {
		let entry = if multisampled { "fs_opaque_share_samples" } else { "fs_opaque_share" };
		let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("opaque share"), bind_group_layouts: &[&self.opaque_share_layouts[multisampled as usize]], push_constant_ranges: &[] });
		let module = self.module(Module::OpaqueShare);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some(entry),
			layout: Some(&pipeline_layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
			primitive: Default::default(),
			depth_stencil: None,
			multisample: Default::default(),
			fragment: Some(wgpu::FragmentState {
				module,
				entry_point: Some(entry),
				targets: &[Some(wgpu::ColorTargetState { format: OPAQUE_SHARE_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
				compilation_options: Default::default(),
			}),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	fn bloom_pipeline(&self, entry: &str, layout: &wgpu::PipelineLayout) -> wgpu::RenderPipeline {
		let module = self.module(Module::Bloom);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some(entry),
			layout: Some(layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
			primitive: Default::default(),
			depth_stencil: None,
			multisample: Default::default(),
			fragment: Some(wgpu::FragmentState {
				module,
				entry_point: Some(entry),
				targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
				compilation_options: Default::default(),
			}),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	fn ao_prepass_pipeline(&self, cull: Option<wgpu::Face>, layout: &wgpu::PipelineLayout, entry: &str, samples: u32) -> wgpu::RenderPipeline {
		let both = [
			Some(wgpu::ColorTargetState { format: AO_SURFACE_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
			Some(wgpu::ColorTargetState { format: AO_NORMAL_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
		];
		let normal = [Some(wgpu::ColorTargetState { format: AO_NORMAL_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })];
		let module = self.module(Module::Mesh);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some(entry),
			layout: Some(layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_ao_prepass"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
			primitive: wgpu::PrimitiveState { cull_mode: cull, ..Default::default() },
			depth_stencil: Some(wgpu::DepthStencilState {
				format: DEPTH_FORMAT,
				depth_write_enabled: true,
				depth_compare: wgpu::CompareFunction::GreaterEqual,
				stencil: Default::default(),
				bias: Default::default(),
			}),
			multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
			fragment: Some(wgpu::FragmentState {
				module,
				entry_point: Some(entry),
				targets: if samples > 1 { &normal[..] } else { &both[..] },
				compilation_options: Default::default(),
			}),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	fn ao_resolve_pipeline(&self) -> wgpu::RenderPipeline {
		let module = self.module(Module::Ao);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some("fs_ao_resolve"),
			layout: Some(&self.ao_resolve_pipeline_layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
			primitive: Default::default(),
			depth_stencil: None,
			multisample: Default::default(),
			fragment: Some(wgpu::FragmentState {
				module,
				entry_point: Some("fs_ao_resolve"),
				targets: &[
					Some(wgpu::ColorTargetState { format: AO_SURFACE_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
					Some(wgpu::ColorTargetState { format: AO_NORMAL_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
				],
				compilation_options: Default::default(),
			}),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	/// Depth alone, every pixel written whatever it held (`fs_field_depth`)
	fn field_depth_pipeline(&self, nearest: bool) -> wgpu::RenderPipeline {
		let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("field depth"), bind_group_layouts: &[&self.field_depth_layout], push_constant_ranges: &[] });
		self.depth_copy_pipeline(self.module(Module::FieldDepth), if nearest { "fs_field_near_depth" } else { "fs_field_depth" }, &layout)
	}

	fn depth_copy_pipeline(&self, module: &wgpu::ShaderModule, entry: &str, layout: &wgpu::PipelineLayout) -> wgpu::RenderPipeline {
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some(entry),
			layout: Some(layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
			primitive: Default::default(),
			depth_stencil: Some(wgpu::DepthStencilState {
				format: DEPTH_FORMAT,
				depth_write_enabled: true,
				depth_compare: wgpu::CompareFunction::Always,
				stencil: Default::default(),
				bias: Default::default(),
			}),
			multisample: Default::default(),
			fragment: Some(wgpu::FragmentState { module, entry_point: Some(entry), targets: &[], compilation_options: Default::default() }),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	fn ao_pipeline(&self, entry: &str, targets: &[Option<wgpu::ColorTargetState>]) -> wgpu::RenderPipeline {
		let module = self.module(Module::Ao);
		self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
			label: Some(entry),
			layout: Some(&self.ao_pipeline_layout),
			vertex: wgpu::VertexState { module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
			primitive: Default::default(),
			depth_stencil: None,
			multisample: Default::default(),
			fragment: Some(wgpu::FragmentState {
				module,
				entry_point: Some(entry),
				targets,
				compilation_options: Default::default(),
			}),
			multiview: None,
			cache: self.cache.as_ref(),
		})
	}

	/// The depth of field's depth, or its near blur's: its bindings' layout and its pipeline.
	pub fn field_depth(&self, nearest: bool) -> (&wgpu::BindGroupLayout, &wgpu::RenderPipeline) {
		(&self.field_depth_layout, self.get(Key::FieldDepth(nearest)))
	}

	/// A window's world's opaque share: its depth's layout and its pipeline, for a single-sampled depth
	/// or a multisampled one.
	pub fn opaque_share(&self, multisampled: bool) -> (&wgpu::BindGroupLayout, &wgpu::RenderPipeline) {
		(&self.opaque_share_layouts[multisampled as usize], self.get(Key::OpaqueShare(multisampled)))
	}

	/// The pipelines of a clip's occlusion kept between frames (render::ao::AoHistory, ao.wgsl
	/// `cs_ao_changed` ...): made the first time a clip keeps one.
	pub fn ao_history(&self, device: &wgpu::Device) -> &AoHistoryPipelines {
		self.ao_history.get_or_init(|| {
			let _making = making(&self.made, &"ao history");
			AoHistoryPipelines::new(device, self.module(Module::Ao), self.cache.as_ref())
		})
	}

	/// The residency feedback's pipelines for `samples` (render::residency): surfaces, decals, decals
	/// on posed skinned meshes. Every fragment of every face (no culling), whatever is in front (no
	/// depth test): a superset of what the view's passes sample.
	pub fn residency(&self, device: &wgpu::Device, samples: u32) -> &[wgpu::RenderPipeline; 3] {
		let index = SAMPLE_COUNTS.iter().position(|&count| count == samples).unwrap_or(0);
		self.residency[index].get_or_init(|| {
			let _making = making(&self.made, &"residency");
			let bind_buffers = [Vertex::layout(), Vertex::bind_layout()];
			let pipeline = |vertex: &str, buffers: &[wgpu::VertexBufferLayout], entry: &str| {
				device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
					label: Some(entry),
					layout: Some(&self.residency_pipeline_layout),
					vertex: wgpu::VertexState { module: self.module(Module::Mesh), entry_point: Some(vertex), buffers, compilation_options: Default::default() },
					primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
					depth_stencil: Some(wgpu::DepthStencilState {
						format: DEPTH_FORMAT,
						depth_write_enabled: false,
						depth_compare: wgpu::CompareFunction::Always,
						stencil: Default::default(),
						bias: Default::default(),
					}),
					multisample: wgpu::MultisampleState { count: SAMPLE_COUNTS[index], mask: !0, alpha_to_coverage_enabled: false },
					fragment: Some(wgpu::FragmentState { module: self.module(Module::Mesh), entry_point: Some(entry), targets: &[], compilation_options: Default::default() }),
					multiview: None,
					cache: self.cache.as_ref(),
				})
			};
			[
				pipeline("vs_main", &bind_buffers[..1], "fs_residency"),
				pipeline("vs_main", &bind_buffers[..1], "fs_residency_decal"),
				pipeline("vs_decal_bind", &bind_buffers, "fs_residency_decal"),
			]
		})
	}

	/// The sun's shadow passes for parts whose colour map's alpha cuts their shadow (`vs_shadow_cutout`,
	/// `fs_shadow_cutout`), as `Key::SunDepthFront` and `Key::SunDepth` draw the rest: [single-sided, double-sided].
	pub fn shadow_cutout(&self, device: &wgpu::Device) -> &[wgpu::RenderPipeline; 2] {
		self.shadow_cutout.get_or_init(|| {
			let _making = making(&self.made, &"shadow cutout");
			let pipeline = |cull: Option<wgpu::Face>| {
				device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
					label: Some("shadow cutout"),
					layout: Some(&self.mesh_pipeline_layout),
					vertex: wgpu::VertexState { module: self.module(Module::Mesh), entry_point: Some("vs_shadow_cutout"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
					primitive: wgpu::PrimitiveState { cull_mode: cull, ..Default::default() },
					depth_stencil: Some(wgpu::DepthStencilState {
						format: SHADOW_FORMAT,
						depth_write_enabled: true,
						depth_compare: wgpu::CompareFunction::LessEqual,
						stencil: Default::default(),
						bias: Default::default(),
					}),
					multisample: Default::default(),
					fragment: Some(wgpu::FragmentState { module: self.module(Module::Mesh), entry_point: Some("fs_shadow_cutout"), targets: &[], compilation_options: Default::default() }),
					multiview: None,
					cache: self.cache.as_ref(),
				})
			};
			[pipeline(Some(wgpu::Face::Back)), pipeline(None)]
		})
	}

	/// A shadow pass for decals (render::DrawItem::decal with casts_shadow): single-sided as `sun_depth_front` draws
	/// the rest, only the faces turned towards the light casting, as a client's: a Decal or Texture on a hidden part's
	/// Bottom casts nothing (the scene board's tricks/caster-hidden-*-bottom).
	pub fn decal_shadow(&self, device: &wgpu::Device, of: DecalShadowPass) -> &wgpu::RenderPipeline {
		let (label, vertex, fragment) = match of {
			DecalShadowPass::Sun => ("decal shadow", "vs_decal_shadow", "fs_decal_shadow"),
			DecalShadowPass::Light => ("local light decal shadow", "vs_point_decal_shadow", "fs_point_decal_shadow"),
		};
		self.decal_shadow[of as usize].get_or_init(|| {
			let _making = making(&self.made, &label);
			device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
				label: Some(label),
				layout: Some(&self.mesh_pipeline_layout),
				vertex: wgpu::VertexState { module: self.module(Module::Mesh), entry_point: Some(vertex), buffers: &[Vertex::layout()], compilation_options: Default::default() },
				primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
				depth_stencil: Some(wgpu::DepthStencilState {
					format: SHADOW_FORMAT,
					depth_write_enabled: true,
					depth_compare: wgpu::CompareFunction::LessEqual,
					stencil: Default::default(),
					bias: Default::default(),
				}),
				multisample: Default::default(),
				fragment: Some(wgpu::FragmentState { module: self.module(Module::Mesh), entry_point: Some(fragment), targets: &[], compilation_options: Default::default() }),
				multiview: None,
				cache: self.cache.as_ref(),
			})
		})
	}

	/// The local lights' shadow passes (`vs_point_shadow`, `vs_point_shadow_cutout` with `fs_point_shadow`,
	/// `fs_point_shadow_cutout`), drawn about the light: each fragment writes the depth its own interpolated
	/// position gives and no bias moves it (the rasterised depth of a floor's triangles clipped at the 0.05-stud
	/// near plane lay in steps of ~2.6e-4, 4.7 studs of floor wide 30 studs out, and world positions 12,000
	/// studs out interpolated over them were off by a tenth of a stud, which the warped moments read as
	/// shadow: a floor 6 studs under the light 0.64-0.85 of the light 10-22 studs out against 1.00), leaving out what is
	/// behind the face of a SurfaceLight of six (`behind_light_face`):
	/// [single-sided, double-sided, cut-out single-sided, cut-out double-sided].
	pub fn point_shadow(&self, device: &wgpu::Device) -> &[wgpu::RenderPipeline; 4] {
		self.point_shadow.get_or_init(|| {
			let _making = making(&self.made, &"point light shadow");
			let pipeline = |cull: Option<wgpu::Face>, cutout: bool| {
				device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
					label: Some("point light shadow"),
					layout: Some(if cutout { &self.mesh_pipeline_layout } else { &self.shadow_pipeline_layout }),
					vertex: wgpu::VertexState { module: self.module(Module::Mesh), entry_point: Some(if cutout { "vs_point_shadow_cutout" } else { "vs_point_shadow" }), buffers: &[Vertex::layout()], compilation_options: Default::default() },
					primitive: wgpu::PrimitiveState { cull_mode: cull, ..Default::default() },
					depth_stencil: Some(wgpu::DepthStencilState { format: SHADOW_FORMAT, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::LessEqual, stencil: Default::default(), bias: Default::default() }),
					multisample: Default::default(),
					fragment: Some(wgpu::FragmentState { module: self.module(Module::Mesh), entry_point: Some(if cutout { "fs_point_shadow_cutout" } else { "fs_point_shadow" }), targets: &[], compilation_options: Default::default() }),
					multiview: None,
					cache: self.cache.as_ref(),
				})
			};
			[
				pipeline(Some(wgpu::Face::Back), false),
				pipeline(None, false),
				pipeline(Some(wgpu::Face::Back), true),
				pipeline(None, true),
			]
		})
	}

	/// Fallback fragment passes for the local lights' shadow moments when `POINT_MOMENTS_FORMAT` cannot
	/// be bound as a storage texture: [rows, columns, empty].
	#[doc(hidden)]
	pub fn point_shadow_blur(&self, _device: &wgpu::Device) -> &[wgpu::RenderPipeline; 3] {
		self.point_shadow_blur.get_or_init(|| {
			let _making = making(&self.made, &"point shadow blur");
			[
				self.blur_pass("point shadow rows", &self.depth_layers_layout, "fs_point_shadow_rows", POINT_MOMENTS_FORMAT),
				self.blur_pass("point shadow cols", &self.sun_blur_layout, "fs_point_shadow_cols", POINT_MOMENTS_FORMAT),
				self.blur_pass("point shadow empty", &self.sun_blur_layout, "fs_point_shadow_empty", POINT_MOMENTS_FORMAT),
			]
		})
	}

	/// A live view's kept local-light faces (render::kept_shadows): [a face's depth put back from its static
	/// casters' (`fs_kept_depth`, the bind group of `depth_layers_layout` binding those as its depth
	/// array), the face cleared to depth 1 (binding nothing)], each over whatever the face held, under the pass's scissor.
	#[doc(hidden)]
	pub fn kept_light_depth(&self, device: &wgpu::Device) -> &[wgpu::RenderPipeline; 2] {
		self.kept_light_depth.get_or_init(|| {
			let _making = making(&self.made, &"kept light depth");
			let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("kept light depth"), bind_group_layouts: &[&self.depth_layers_layout], push_constant_ranges: &[] });
			// (the clear binds nothing: its pass draws into a layer of the array the other reads)
			let bare = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("kept light depth clear"), bind_group_layouts: &[], push_constant_ranges: &[] });
			let module = self.module(Module::SunBlur);
			let pipeline = |fragment: Option<&str>| {
				device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
					label: Some("kept light depth"),
					layout: Some(if fragment.is_some() { &layout } else { &bare }),
					vertex: wgpu::VertexState { module, entry_point: Some("vs_kept_depth"), buffers: &[], compilation_options: Default::default() },
					primitive: wgpu::PrimitiveState::default(),
					depth_stencil: Some(wgpu::DepthStencilState { format: SHADOW_FORMAT, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::Always, stencil: Default::default(), bias: Default::default() }),
					multisample: Default::default(),
					fragment: fragment.map(|entry| wgpu::FragmentState { module, entry_point: Some(entry), targets: &[], compilation_options: Default::default() }),
					multiview: None,
					cache: self.cache.as_ref(),
				})
			};
			[pipeline(Some("fs_kept_depth")), pipeline(None)]
		})
	}

	/// Fused compute passes for the local lights' shadow moments (`point_shadow_moments.wgsl`).
	#[doc(hidden)]
	pub fn point_shadow_moments(&self, device: &wgpu::Device) -> &PointMomentsPipelines {
		self.point_shadow_moments.get_or_init(|| {
			let _making = making(&self.made, &"point shadow moments");
			let source = shader_source("point_shadow_moments.wgsl", POINT_SHADOW_MOMENTS);
			let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
				label: Some("point shadow moments"),
				source: wgpu::ShaderSource::Wgsl(source),
			});
			PointMomentsPipelines::new(device, &module, self.cache.as_ref())
		})
	}

	pub fn bindless_material_layout(&self) -> Option<&wgpu::BindGroupLayout> {
		self.bindless_material_layout.as_ref()
	}

	pub fn opaque_bindless(&self, samples: u32, double_sided: bool) -> &wgpu::RenderPipeline {
		let s_idx = SAMPLE_COUNTS.iter().position(|&c| c == samples).unwrap_or(0);
		let idx = s_idx * 2 + double_sided as usize;
		self.opaque_bindless[idx].get_or_init(|| {
			let label = ("opaque bindless", SAMPLE_COUNTS[s_idx], double_sided);
			let _making = making(&self.made, &label);
			let module = self.module(Module::MeshBindless);
			let layout = self.bindless_mesh_pipeline_layout.as_ref().expect("bindless layout");
			self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
				label: Some("fs_opaque bindless"),
				layout: Some(layout),
				vertex: wgpu::VertexState { module, entry_point: Some("vs_main"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
				primitive: wgpu::PrimitiveState { cull_mode: (!double_sided).then_some(wgpu::Face::Back), ..Default::default() },
				depth_stencil: Some(wgpu::DepthStencilState {
					format: DEPTH_FORMAT,
					depth_write_enabled: true,
					depth_compare: wgpu::CompareFunction::GreaterEqual,
					stencil: Default::default(),
					bias: Default::default(),
				}),
				multisample: wgpu::MultisampleState { count: SAMPLE_COUNTS[s_idx], mask: !0, alpha_to_coverage_enabled: false },
				fragment: Some(wgpu::FragmentState {
					module,
					entry_point: Some("fs_opaque"),
					targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
					compilation_options: Default::default(),
				}),
				multiview: None,
				cache: self.cache.as_ref(),
			})
		})
	}

	pub fn coverage_bindless(&self, samples: u32, double_sided: bool) -> &wgpu::RenderPipeline {
		let s_idx = SAMPLE_COUNTS.iter().position(|&c| c == samples).unwrap_or(0);
		let idx = s_idx * 2 + double_sided as usize;
		self.coverage_bindless[idx].get_or_init(|| {
			let label = ("coverage bindless", SAMPLE_COUNTS[s_idx], double_sided);
			let _making = making(&self.made, &label);
			let module = self.module(Module::MeshBindless);
			let layout = self.bindless_mesh_pipeline_layout.as_ref().expect("bindless layout");
			self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
				label: Some("fs_coverage bindless"),
				layout: Some(layout),
				vertex: wgpu::VertexState { module, entry_point: Some("vs_main"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
				primitive: wgpu::PrimitiveState { cull_mode: (!double_sided).then_some(wgpu::Face::Back), ..Default::default() },
				depth_stencil: Some(wgpu::DepthStencilState {
					format: DEPTH_FORMAT,
					depth_write_enabled: true,
					depth_compare: wgpu::CompareFunction::GreaterEqual,
					stencil: Default::default(),
					bias: Default::default(),
				}),
				multisample: wgpu::MultisampleState { count: SAMPLE_COUNTS[s_idx], mask: !0, alpha_to_coverage_enabled: false },
				fragment: Some(wgpu::FragmentState {
					module,
					entry_point: Some("fs_coverage"),
					targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
					compilation_options: Default::default(),
				}),
				multiview: None,
				cache: self.cache.as_ref(),
			})
		})
	}

	pub fn ao_prepass_coverage_bindless(&self, multisampled: bool, double_sided: bool) -> &wgpu::RenderPipeline {
		let idx = (multisampled as usize) * 2 + double_sided as usize;
		self.ao_prepass_coverage_bindless[idx].get_or_init(|| {
			let label = ("ao prepass coverage bindless", multisampled, double_sided);
			let _making = making(&self.made, &label);
			let module = self.module(Module::MeshBindless);
			let layout = self.bindless_mesh_pipeline_layout.as_ref().expect("bindless layout");
			let samples = if multisampled { AO_SAMPLES } else { 1 };
			let entry = if multisampled { "fs_ao_prepass_coverage_samples" } else { "fs_ao_prepass_coverage" };
			let both = [
				Some(wgpu::ColorTargetState { format: AO_SURFACE_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
				Some(wgpu::ColorTargetState { format: AO_NORMAL_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
			];
			let normal = [Some(wgpu::ColorTargetState { format: AO_NORMAL_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })];
			self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
				label: Some(entry),
				layout: Some(layout),
				vertex: wgpu::VertexState { module, entry_point: Some("vs_ao_prepass"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
				primitive: wgpu::PrimitiveState { cull_mode: (!double_sided).then_some(wgpu::Face::Back), ..Default::default() },
				depth_stencil: Some(wgpu::DepthStencilState {
					format: DEPTH_FORMAT,
					depth_write_enabled: true,
					depth_compare: wgpu::CompareFunction::GreaterEqual,
					stencil: Default::default(),
					bias: Default::default(),
				}),
				multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
				fragment: Some(wgpu::FragmentState {
					module,
					entry_point: Some(entry),
					targets: if samples > 1 { &normal[..] } else { &both[..] },
					compilation_options: Default::default(),
				}),
				multiview: None,
				cache: self.cache.as_ref(),
			})
		})
	}

	pub fn scene_depth_cutout_bindless(&self, coverage: bool, double_sided: bool) -> &wgpu::RenderPipeline {
		let idx = (coverage as usize) * 2 + double_sided as usize;
		self.scene_depth_cutout_bindless[idx].get_or_init(|| {
			let label = ("scene depth cutout bindless", coverage, double_sided);
			let _making = making(&self.made, &label);
			let module = self.module(Module::MeshBindless);
			let layout = self.bindless_mesh_pipeline_layout.as_ref().expect("bindless layout");
			let entry = if coverage { "fs_coverage_prepass" } else { "fs_cutout_prepass" };
			self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
				label: Some(entry),
				layout: Some(layout),
				vertex: wgpu::VertexState { module, entry_point: Some("vs_main"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
				primitive: wgpu::PrimitiveState { cull_mode: (!double_sided).then_some(wgpu::Face::Back), ..Default::default() },
				depth_stencil: Some(wgpu::DepthStencilState {
					format: DEPTH_FORMAT,
					depth_write_enabled: true,
					depth_compare: wgpu::CompareFunction::GreaterEqual,
					stencil: Default::default(),
					bias: Default::default(),
				}),
				multisample: Default::default(),
				fragment: Some(wgpu::FragmentState { module, entry_point: Some(entry), targets: &[], compilation_options: Default::default() }),
				multiview: None,
				cache: self.cache.as_ref(),
			})
		})
	}

	pub fn shadow_cutout_bindless(&self, double_sided: bool) -> &wgpu::RenderPipeline {
		let idx = double_sided as usize;
		self.shadow_cutout_bindless[idx].get_or_init(|| {
			let label = ("shadow cutout bindless", double_sided);
			let _making = making(&self.made, &label);
			let module = self.module(Module::MeshBindless);
			let layout = self.bindless_mesh_pipeline_layout.as_ref().expect("bindless layout");
			self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
				label: Some("sun shadow cutout bindless"),
				layout: Some(layout),
				vertex: wgpu::VertexState { module, entry_point: Some("vs_shadow_cutout"), buffers: &[Vertex::layout()], compilation_options: Default::default() },
				primitive: wgpu::PrimitiveState { cull_mode: (!double_sided).then_some(wgpu::Face::Back), ..Default::default() },
				depth_stencil: Some(wgpu::DepthStencilState {
					format: SHADOW_FORMAT,
					depth_write_enabled: true,
					depth_compare: wgpu::CompareFunction::LessEqual,
					stencil: Default::default(),
					bias: Default::default(),
				}),
				multisample: Default::default(),
				fragment: Some(wgpu::FragmentState { module, entry_point: Some("fs_shadow_cutout"), targets: &[], compilation_options: Default::default() }),
				multiview: None,
				cache: self.cache.as_ref(),
			})
		})
	}

	/// Terrain Clouds' passes (render::clouds::buffer_size): the march into their reduced buffer and its blur,
	/// each a full-screen triangle into an HDR target, no depth, one sample.
	pub fn clouds(&self, device: &wgpu::Device) -> &[wgpu::RenderPipeline; 2] {
		self.clouds.get_or_init(|| {
			let _making = making(&self.made, &"clouds");
			let pipeline = |entry: &str| {
				device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
					label: Some(entry),
					layout: Some(&self.sky_pipeline_layout),
					vertex: wgpu::VertexState { module: self.module(Module::Sky), entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
					primitive: Default::default(),
					depth_stencil: None,
					multisample: Default::default(),
					fragment: Some(wgpu::FragmentState {
						module: self.module(Module::Sky),
						entry_point: Some(entry),
						targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
						compilation_options: Default::default(),
					}),
					multiview: None,
					cache: self.cache.as_ref(),
				})
			};
			[pipeline("fs_clouds"), pipeline("fs_cloud_blur")]
		})
	}
}

/// The passes of a clip's occlusion kept between frames (render::ao::AoHistory; ao.wgsl).
pub struct AoHistoryPipelines {
	/// Which tiles' depths or normals changed (`cs_ao_changed`)
	pub changed_layout: wgpu::BindGroupLayout,
	pub changed: wgpu::ComputePipeline,
	/// This frame's depths and normals kept for the next (`cs_ao_keep`)
	pub keep_layout: wgpu::BindGroupLayout,
	pub keep: wgpu::ComputePipeline,
	/// The lists of tiles the passes run on, and their indirect arguments (`cs_ao_tiles`)
	pub tiles_layout: wgpu::BindGroupLayout,
	pub tiles: wgpu::ComputePipeline,
	/// `fs_ao` and `fs_ao_blur` over the listed tiles (`vs_ao_tile_half`), `fs_ao_up` over its own
	/// (`vs_ao_tile`)
	pub tile_layout: wgpu::BindGroupLayout,
	pub disk: wgpu::RenderPipeline,
	pub blur: wgpu::RenderPipeline,
	pub up: wgpu::RenderPipeline,
}

impl AoHistoryPipelines {
	fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
		let unfiltered = wgpu::TextureSampleType::Float { filterable: false };
		let entry = |binding: u32, visibility: wgpu::ShaderStages, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
		let texture = |binding: u32, visibility: wgpu::ShaderStages| entry(binding, visibility, wgpu::BindingType::Texture { sample_type: unfiltered, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false });
		let storage = |binding: u32, read_only: bool| entry(binding, wgpu::ShaderStages::COMPUTE, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None });
		let uniform = |binding: u32, visibility: wgpu::ShaderStages| entry(binding, visibility, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None });
		let written = |binding: u32, format: wgpu::TextureFormat| entry(binding, wgpu::ShaderStages::COMPUTE, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 });
		let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
		let compute = wgpu::ShaderStages::COMPUTE;
		let fragment = wgpu::ShaderStages::FRAGMENT;
		let changed_layout = layout("ao changed", &[texture(0, compute), texture(1, compute), texture(9, compute), texture(10, compute), storage(11, false)]);
		let keep_layout = layout("ao keep", &[texture(0, compute), texture(1, compute), uniform(12, compute), written(13, AO_SURFACE_FORMAT), written(14, AO_NORMAL_FORMAT), storage(15, true)]);
		let tiles_layout = layout("ao tiles", &[uniform(12, compute), storage(15, true), storage(16, false)]);
		// ao_layout's, the history's sizes for the tiles' quads besides
		let tile_layout = layout(
			"ao tile",
			&[
				texture(0, fragment),
				texture(1, fragment),
				uniform(2, wgpu::ShaderStages::VERTEX | fragment),
				texture(3, fragment),
				texture(7, fragment),
				sampler_entry(8, wgpu::SamplerBindingType::NonFiltering),
				uniform(12, wgpu::ShaderStages::VERTEX),
			],
		);
		let compute_pipeline = |label: &str, layout: &wgpu::BindGroupLayout| {
			let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[layout], push_constant_ranges: &[] });
			device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(&pipeline_layout), module, entry_point: Some(label), compilation_options: Default::default(), cache })
		};
		let tile_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ao tile"), bind_group_layouts: &[&tile_layout], push_constant_ranges: &[] });
		// one u32 a tile, an instance each
		let tile_buffer = wgpu::VertexBufferLayout { array_stride: 4, step_mode: wgpu::VertexStepMode::Instance, attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 0, shader_location: 0 }] };
		let target = |format: wgpu::TextureFormat| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL });
		let tile_pipeline = |vertex: &str, entry: &str, targets: &[Option<wgpu::ColorTargetState>]| {
			device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
				label: Some(entry),
				layout: Some(&tile_pipeline_layout),
				vertex: wgpu::VertexState { module, entry_point: Some(vertex), buffers: std::slice::from_ref(&tile_buffer), compilation_options: Default::default() },
				primitive: Default::default(),
				depth_stencil: None,
				multisample: Default::default(),
				fragment: Some(wgpu::FragmentState { module, entry_point: Some(entry), targets, compilation_options: Default::default() }),
				multiview: None,
				cache,
			})
		};
		Self {
			changed: compute_pipeline("cs_ao_changed", &changed_layout),
			keep: compute_pipeline("cs_ao_keep", &keep_layout),
			tiles: compute_pipeline("cs_ao_tiles", &tiles_layout),
			disk: tile_pipeline("vs_ao_tile_half", "fs_ao", &[target(AO_FORMAT)]),
			blur: tile_pipeline("vs_ao_tile_half", "fs_ao_blur", &[target(AO_FORMAT)]),
			up: tile_pipeline("vs_ao_tile", "fs_ao_up", &[target(AO_FORMAT)]),
			changed_layout,
			keep_layout,
			tiles_layout,
			tile_layout,
		}
	}
}

/// Compute pipelines for the local lights' shadow moments (`point_shadow_moments.wgsl`).
#[doc(hidden)]
pub struct PointMomentsPipelines {
	pub layout: wgpu::BindGroupLayout,
	pub moments: wgpu::ComputePipeline,
	pub empty: wgpu::ComputePipeline,
}

impl PointMomentsPipelines {
	fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>) -> Self {
		let compute = wgpu::ShaderStages::COMPUTE;
		let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
			label: Some("point shadow moments"),
			entries: &[
				wgpu::BindGroupLayoutEntry {
					binding: 0,
					visibility: compute,
					ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
					count: None,
				},
				wgpu::BindGroupLayoutEntry {
					binding: 1,
					visibility: compute,
					ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
					count: None,
				},
				wgpu::BindGroupLayoutEntry {
					binding: 2,
					visibility: compute,
					ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: POINT_MOMENTS_FORMAT, view_dimension: wgpu::TextureViewDimension::D2Array },
					count: None,
				},
			],
		});
		let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
			label: Some("point shadow moments"),
			bind_group_layouts: &[&layout],
			push_constant_ranges: &[],
		});
		let make = |entry: &str| {
			device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
				label: Some(entry),
				layout: Some(&pipeline_layout),
				module,
				entry_point: Some(entry),
				compilation_options: Default::default(),
				cache,
			})
		};
		Self { moments: make("cs_point_shadow_moments"), empty: make("cs_point_shadow_empty"), layout }
	}
}

