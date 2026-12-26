//! GPU-driven indirect culling, exact-parity GPU 256xH compute effect occlusion with zero-readback
//! indirect gating, and cached camera-independent beam geometry.
//!
//! All pipelines are lazily constructed on first use (`OnceLock`) and gated on runtime adapter
//! capabilities (`Gpu::supports_gpu_driven()`) plus environment kill switches:
//! - `R_OBJECT_GPU_DRIVEN=0`: disables GPU-driven indirect culling and bindless drawing.
//! - `R_OBJECT_GPU_OCCLUDE=0`: disables GPU 256xH effect occlusion (falls back to AVX2 SIMD CPU).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use foldhash::fast::RandomState as FastHash;
use glam::{Affine3A, Mat4, Vec3};
use parking_lot::Mutex;

use super::camera::Camera;
use super::gpu::Gpu;
use super::megabuffer::{BindlessTable, GeometryMegabuffer, MeshSlice};
use super::pipelines::Maker;
use super::profile::Profile;
use super::{DrawItem, Prepared};
use crate::cost::cull::BUFFER_WIDTH;
use crate::scene::{Geometry, Part, Scene};

const CULL_WGSL: &str = include_str!("../../shaders/cull_indirect.wgsl");
const OCCLUDE_WGSL: &str = include_str!("../../shaders/effect_occlude.wgsl");

/// Number of indirect draw buckets produced by `cull_indirect.wgsl`.
pub const NUM_BUCKETS: usize = 24;
/// Maximum draws handled by the single-level 256x256 workgroup scan in `cull_indirect.wgsl`.
pub const MAX_GPU_DRAWS: usize = 256 * 256;
/// Size in bytes of one `wgpu::util::DrawIndexedIndirectArgs` (5 x u32).
pub const INDIRECT_INDEXED_STRIDE: u64 = 20;
/// Size in bytes of one `wgpu::util::DrawIndirectArgs` (4 x u32).
pub const INDIRECT_NON_INDEXED_STRIDE: u64 = 16;
/// Size in bytes of one gated effect indirect slot (`GateDrawOut`: 5 x u32 = 20 bytes,
/// compatible with both `draw_indexed_indirect` and 4-byte-aligned `draw_indirect`).
pub const GATE_STRIDE: u64 = 20;
/// Bit flag in `EffectGateIn::occ_slot_flags` selecting indexed indirect output.
pub const GATE_INDEXED_FLAG: u32 = 0x8000_0000;
/// Maximum clean gap coalesced into a single `queue.write_buffer` upload.
const COALESCE_GAP: usize = 8;

// Bucket indices matching `cull_indirect.wgsl`.
pub const BUCKET_OPAQUE_SINGLE: usize = 0;
pub const BUCKET_OPAQUE_DOUBLE: usize = 1;
pub const BUCKET_AO_SINGLE: usize = 2;
pub const BUCKET_AO_DOUBLE: usize = 3;
pub const BUCKET_COVERAGE_SINGLE: usize = 4;
pub const BUCKET_COVERAGE_DOUBLE: usize = 5;
pub const BUCKET_DEPTH_CUTOUT_SINGLE: usize = 6;
pub const BUCKET_DEPTH_CUTOUT_DOUBLE: usize = 7;

pub const fn bucket_sun_depth(cascade: usize, double_sided: bool) -> usize {
	8 + cascade * 2 + double_sided as usize
}

pub const fn bucket_sun_cutout(cascade: usize, double_sided: bool) -> usize {
	16 + cascade * 2 + double_sided as usize
}

/// Kill switch: `R_OBJECT_GPU_DRIVEN=0` restores legacy per-draw CPU culling and bound materials.
pub fn gpu_driven_enabled() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();
	*ON.get_or_init(|| !std::env::var("R_OBJECT_GPU_DRIVEN").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("off")))
}

/// Kill switch: `R_OBJECT_GPU_OCCLUDE=0` disables GPU 256xH effect occlusion (uses AVX2 SIMD CPU).
pub fn gpu_occlude_enabled() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();
	*ON.get_or_init(|| !std::env::var("R_OBJECT_GPU_OCCLUDE").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("off")))
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CullUniforms {
	pub view_planes: [[f32; 4]; 6],
	pub sun_planes: [[f32; 4]; 24],
	pub sun_spheres: [[f32; 4]; 4],
	pub sun_dir_mask: [f32; 4],
	pub counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuDrawMeta {
	pub drawn_center_bound_r: [f32; 4],
	pub drawn_extent_pad: [f32; 4],
	pub bound_center_pad: [f32; 4],
	pub mesh_args: [u32; 4],
	pub caster_args: [u32; 4],
	pub flags_buckets: [u32; 4],
}

// Both a culled draw and a visible fallback have zero indirect indices. Bit 5 makes a
// change in fallback membership invalidate the side lists. The shader reads bits 0–3.
#[doc(hidden)]
pub const VIEW_FALLBACK: u32 = 1 << 5;

impl GpuDrawMeta {
	/// For an unchanged part the full-detail caster anchors the mesh's index offset.
	#[doc(hidden)]
	pub fn matches_view(&self, indices: &Range<u32>, runs: bool, caster_start: u32) -> bool {
		let count = if runs { 0 } else { indices.end.saturating_sub(indices.start) };
		if self.mesh_args[0] != count {
			return false;
		}
		if count == 0 {
			return self.flags_buckets[1] & VIEW_FALLBACK == 0;
		}
		self.caster_args[0] != 0
			&& self.mesh_args[1].wrapping_sub(indices.start) == self.caster_args[1].wrapping_sub(caster_start)
	}
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct OccludeUniforms {
	pub cull_proj: [[f32; 4]; 4],
	pub view_row0: [f32; 4],
	pub view_row1: [f32; 4],
	pub view_row2: [f32; 4],
	pub planes: [[f32; 4]; 6],
	pub eye_near: [f32; 4],
	pub forward_far: [f32; 4],
	pub dims_counts: [u32; 4],
	pub extra_counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuOccluder {
	pub model: [[f32; 4]; 4],
	pub inv_row0: [f32; 4],
	pub inv_row1: [f32; 4],
	pub inv_row2: [f32; 4],
	pub box_min_hx: [f32; 4],
	pub box_max_hy: [f32; 4],
	pub mesh_pos: [u32; 4],
	pub half_z_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct EffectBox {
	pub box_min: [f32; 4],
	pub box_max: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct EffectGateIn {
	pub first_or_base: u32,
	pub count: u32,
	pub occ_slot_flags: u32,
	pub cap_slot: u32,
}

/// Camera-independent cached beam curve row (exact bit-for-bit match to `beams::triangles`).
#[derive(Clone, Copy)]
pub struct CachedBeamRow {
	pub point: Vec3,
	pub tangent: Vec3,
	pub half_width: f32,
	pub u_base: f32,
	pub color: [f32; 4],
	pub q: f32,
}

/// Camera-independent cached beam curve (keyed by beam geometry hash + `segs`, excluding `texture_offset`/`z_offset`).
pub struct CachedBeamCurve {
	pub empty: bool,
	pub y0: Vec3,
	pub params: [f32; 4],
	pub rows: Vec<CachedBeamRow>,
	/// Pre-built indexed ribbon vertices (`2 * rows.len()`, `z_shift = 0`, `tex_off = 0`) for `!face_camera`.
	pub base_verts: Vec<super::beams::BeamVertex>,
	/// Exact min/max of `pos_a_base`/`pos_b_base` for `!face_camera` (for fast `lit` union).
	pub lit_bounds: Option<(Vec3, Vec3)>,
	/// Cached `(view_proj_bits, z_offset_bits, screen, screen_behind)` for `!face_camera` static screen rect.
	pub screen_cache: Option<([u32; 16], u32, [f32; 4], bool)>,
}

/// Lazily-created compute pipelines for GPU-driven culling and exact-parity effect occlusion.
pub struct IndirectPipelines {
	maker: Maker,
	cull: OnceLock<CullPipelines>,
	occlude: OnceLock<OccludePipelines>,
}

pub struct CullPipelines {
	pub layout: wgpu::BindGroupLayout,
	pub cull: wgpu::ComputePipeline,
	pub scan: wgpu::ComputePipeline,
	pub scatter: wgpu::ComputePipeline,
}

pub struct OccludePipelines {
	pub group0_layout: wgpu::BindGroupLayout,
	pub cull_layout: wgpu::BindGroupLayout,
	pub test_layout: wgpu::BindGroupLayout,
	pub gate_layout: wgpu::BindGroupLayout,
	pub cs_init: wgpu::ComputePipeline,
	pub cs_mark_effects: wgpu::ComputePipeline,
	pub cs_cull: wgpu::ComputePipeline,
	pub depth_render: wgpu::RenderPipeline,
	pub cs_test: wgpu::ComputePipeline,
	pub cs_gate: wgpu::ComputePipeline,
}

fn storage_entry(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
	wgpu::BindGroupLayoutEntry {
		binding,
		visibility,
		ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
		count: None,
	}
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
	wgpu::BindGroupLayoutEntry {
		binding,
		visibility,
		ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
		count: None,
	}
}

impl IndirectPipelines {
	pub fn new(maker: Maker) -> Self {
		Self { maker, cull: OnceLock::new(), occlude: OnceLock::new() }
	}

	pub fn cull(&self) -> &CullPipelines {
		self.maker.once(&self.cull, &"cull indirect", || {
			let device = &self.maker.device;
			let cs = wgpu::ShaderStages::COMPUTE;
			let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
				label: Some("cull indirect"),
				entries: &[
					uniform_entry(0, cs),
					storage_entry(1, cs, true),
					storage_entry(2, cs, false),
					storage_entry(3, cs, false),
					storage_entry(4, cs, false),
					storage_entry(5, cs, false),
					storage_entry(6, cs, false),
				],
			});
			let src = super::pipelines::shader_source("cull_indirect.wgsl", CULL_WGSL);
			let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("cull indirect"), source: wgpu::ShaderSource::Wgsl(src) });
			let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("cull indirect"), bind_group_layouts: &[&layout], push_constant_ranges: &[] });
			let make = |entry: &str| {
				device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
					label: Some(entry),
					layout: Some(&pl),
					module: &module,
					entry_point: Some(entry),
					compilation_options: Default::default(),
					cache: self.maker.cache.as_ref(),
				})
			};
			CullPipelines { layout, cull: make("cs_cull"), scan: make("cs_scan_wgs"), scatter: make("cs_scatter") }
		})
	}

	pub fn occlude(&self) -> &OccludePipelines {
		self.maker.once(&self.occlude, &"effect occlude", || {
			let device = &self.maker.device;
			let cs = wgpu::ShaderStages::COMPUTE;
			let cs_vs = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX;
			let group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
				label: Some("effect occlude group0"),
				entries: &[
					uniform_entry(0, cs_vs),
					storage_entry(1, cs_vs, true),
					storage_entry(2, cs, true),
				],
			});
			let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
				label: Some("effect occlude cull group1"),
				entries: &[
					storage_entry(0, cs, false),
					storage_entry(1, cs, false),
					storage_entry(2, cs, false),
				],
			});
			let test_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
				label: Some("effect occlude test group1"),
				entries: &[
					wgpu::BindGroupLayoutEntry {
						binding: 3,
						visibility: cs,
						ty: wgpu::BindingType::Texture {
							sample_type: wgpu::TextureSampleType::Depth,
							view_dimension: wgpu::TextureViewDimension::D2,
							multisampled: false,
						},
						count: None,
					},
					storage_entry(4, cs, false),
				],
			});
			let gate_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
				label: Some("effect occlude gate group1"),
				entries: &[
					storage_entry(6, cs, true),
					storage_entry(7, cs, true),
					storage_entry(8, cs, false),
					storage_entry(9, cs, false),
				],
			});
			let src = super::pipelines::shader_source("effect_occlude.wgsl", OCCLUDE_WGSL);
			let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("effect occlude"), source: wgpu::ShaderSource::Wgsl(src) });
			let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
				label: Some("effect occlude cull"),
				bind_group_layouts: &[&group0_layout, &cull_layout],
				push_constant_ranges: &[],
			});
			let depth_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
				label: Some("effect occlude depth"),
				bind_group_layouts: &[&group0_layout],
				push_constant_ranges: &[],
			});
			let test_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
				label: Some("effect occlude test"),
				bind_group_layouts: &[&group0_layout, &test_layout],
				push_constant_ranges: &[],
			});
			let gate_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
				label: Some("effect occlude gate"),
				bind_group_layouts: &[&group0_layout, &gate_layout],
				push_constant_ranges: &[],
			});
			const POS_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
			let vb_layout = wgpu::VertexBufferLayout {
				array_stride: std::mem::size_of::<super::geometry::Vertex>() as u64,
				step_mode: wgpu::VertexStepMode::Vertex,
				attributes: &POS_ATTR,
			};
			let depth_render = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
				label: Some("vs_occlude_depth"),
				layout: Some(&depth_pl),
				vertex: wgpu::VertexState {
					module: &module,
					entry_point: Some("vs_occlude_depth"),
					compilation_options: Default::default(),
					buffers: &[vb_layout],
				},
				primitive: wgpu::PrimitiveState {
					topology: wgpu::PrimitiveTopology::TriangleList,
					strip_index_format: None,
					front_face: wgpu::FrontFace::Ccw,
					cull_mode: Some(wgpu::Face::Back),
					unclipped_depth: false,
					polygon_mode: wgpu::PolygonMode::Fill,
					conservative: false,
				},
				depth_stencil: Some(wgpu::DepthStencilState {
					format: wgpu::TextureFormat::Depth32Float,
					depth_write_enabled: true,
					depth_compare: wgpu::CompareFunction::Greater,
					stencil: wgpu::StencilState::default(),
					bias: wgpu::DepthBiasState::default(),
				}),
				multisample: wgpu::MultisampleState::default(),
				fragment: None,
				multiview: None,
				cache: self.maker.cache.as_ref(),
			});
			let make = |pl: &wgpu::PipelineLayout, entry: &str| {
				device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
					label: Some(entry),
					layout: Some(pl),
					module: &module,
					entry_point: Some(entry),
					compilation_options: Default::default(),
					cache: self.maker.cache.as_ref(),
				})
			};
			OccludePipelines {
				group0_layout,
				cull_layout,
				test_layout,
				gate_layout,
				cs_init: make(&cull_pl, "cs_init_occlude"),
				cs_mark_effects: make(&cull_pl, "cs_mark_effects"),
				cs_cull: make(&cull_pl, "cs_cull_occluders"),
				depth_render,
				cs_test: make(&test_pl, "cs_test_effects"),
				cs_gate: make(&gate_pl, "cs_gate_effects"),
			}
		})
	}
}

/// Extracts frustum planes matching `super::culling::Frustum::new(projection)`.
pub fn frustum_planes(projection: Mat4) -> [[f32; 4]; 6] {
	let [x, y, z, w] = std::array::from_fn(|i| projection.row(i));
	[w + x, w - x, w + y, w - y, z, w - z].map(|v| v.to_array())
}

/// Extracts `cost::cull::Culler::planes` from a camera & aspect (normalized inward normals).
pub fn occlude_frustum_planes(camera: &Camera, aspect: f32) -> (Affine3A, Mat4, [[f32; 4]; 6]) {
	let view = camera.world.inverse();
	let near = camera.near.max(0.01);
	let proj = Mat4::perspective_rh(camera.fov.to_radians(), aspect, near, 100_000.0 + 2.0 * camera.pull);
	let clip = proj * Mat4::from(view);
	let rows = [clip.row(0), clip.row(1), clip.row(2), clip.row(3)];
	let planes = [rows[3] + rows[0], rows[3] - rows[0], rows[3] + rows[1], rows[3] - rows[1], rows[3] + rows[2], rows[3] - rows[2]]
		.map(|p| (p / p.truncate().length().max(1e-12)).to_array());
	(view, proj, planes)
}

/// World-space bounding box of all sun-shadow casters, for O(1) `SunPlace` computation.
#[derive(Clone, Copy, Debug, Default)]
pub enum CasterBounds {
	#[default]
	Empty,
	Box(Vec3, Vec3),
	Unbounded,
}

/// Immutable side-lists of non-indirect / fallback draws, shared cheaply via `Arc` across frames.
#[derive(Default)]
pub struct SideLists {
	pub transparent_draws: Vec<u32>,
	pub opaque_decal_draws: Vec<u32>,
	pub glass_draws: Vec<u32>,
	pub forcefield_draws: Vec<u32>,
	pub fallback_opaque: Vec<u32>,
	pub fallback_coverage: Vec<u32>,
	pub fallback_depth_cutout: Vec<u32>,
	pub fallback_sun_casters: Vec<u32>,
	pub all_sun_caster_draws: Vec<u32>,
	pub caster_bounds: CasterBounds,
	pub has_opaque_or_coverage: bool,
	pub has_coverage: bool,
	pub has_depth_cutout: bool,
	pub has_sun_cutouts: bool,
	pub has_opaque: [bool; 2],
	pub has_ao: [bool; 2],
	pub has_coverage_sided: [bool; 2],
	pub has_depth_cutout_sided: [bool; 2],
	pub has_sun_depth: [bool; 2],
	pub has_sun_cutout_sided: [bool; 2],
}

/// Cached per-draw metadata for an immutable `PreparedPart::id` so part additions/removals never
/// re-lock `BindlessTable` or `GeometryMegabuffer` for unchanged parts.
#[derive(Clone, Copy)]
struct CachedDraw {
	/// (its material ids: `flags_buckets[2]` the main table's, `[3]` the cutout table's)
	meta: GpuDrawMeta,
	indices_start: u32,
	indices_end: u32,
	caster_indices_start: u32,
	caster_indices_end: u32,
}

/// Persistent GPU-driven scene cache kept across frames (stored on `ClipKept` for live views, or
/// built transiently for one-off renders).
#[derive(Default)]
pub struct IndirectScene {
	#[doc(hidden)]
	pub inner: Mutex<IndirectSceneInner>,
}

/// Only shared preparations have a reusable address. Temporary view copies can be allocated
/// at the same address for different selections of ranges.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[doc(hidden)]
pub enum UploadedDraws {
	#[default]
	Incomplete,
	Shared(usize),
	View,
}

impl UploadedDraws {
	/// Until all writes have been issued an early return must force a full upload next time.
	#[doc(hidden)]
	pub fn begin_update(&mut self) -> bool {
		std::mem::take(self) != Self::Incomplete
	}

	#[doc(hidden)]
	pub fn check_ranges(self, next: Self) -> bool {
		self == Self::View || next == Self::View
	}
}

#[derive(Default)]
#[doc(hidden)]
pub struct IndirectSceneInner {
	uploaded: UploadedDraws,
	last_levels_version: u64,
	#[doc(hidden)]
	pub part_ids: Vec<u64>,
	/// `[start, end)` draw range per part index (monotone within a shape).
	part_draw_ranges: Vec<(u32, u32)>,
	coverage: bool,
	#[doc(hidden)]
	pub draw_meta: Vec<GpuDrawMeta>,
	#[doc(hidden)]
	pub instance_materials: Vec<u32>,
	cutout_instance_materials: Vec<u32>,
	/// Cached per-(part_id, sub_draw_index) records (monotone part IDs: zero ABA).
	draw_cache: HashMap<(u64, u16), CachedDraw, FastHash>,
	draws_buf: Option<wgpu::Buffer>,
	draws_cap: usize,
	instance_materials_buf: Option<wgpu::Buffer>,
	cutout_instance_materials_buf: Option<wgpu::Buffer>,
	instance_materials_cap: usize,
	vis_masks_buf: Option<wgpu::Buffer>,
	wg_counts_buf: Option<wgpu::Buffer>,
	wg_offsets_buf: Option<wgpu::Buffer>,
	draw_counts_buf: Option<wgpu::Buffer>,
	indirect_args_buf: Option<wgpu::Buffer>,
	indirect_cap: usize,
	#[doc(hidden)]
	pub side_lists: Arc<SideLists>,

	// Cached GPU cull uniform buffer + bind group (zero per-frame allocations).
	cull_u_buf: Option<wgpu::Buffer>,
	cull_bg: Option<(wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)>,

	// Persistent GPU occluder & hardware 256xH Depth32Float occlusion resources (keyed by monotone PreparedPart::id).
	occ_part_ids: Vec<u64>,
	occ_cache: HashMap<u64, GpuOccluder, FastHash>,
	occ_data: Vec<GpuOccluder>,
	occ_buf: Option<wgpu::Buffer>,
	occ_draw_indirect_buf: Option<wgpu::Buffer>,
	occ_draw_count_buf: Option<wgpu::Buffer>,
	occ_meta_buf: Option<wgpu::Buffer>,
	occ_depth_view: Option<((u32, u32), wgpu::TextureView)>,
	occ_cap: usize,

	// Cached occlusion pass buffers & bind groups (zero per-frame allocations).
	occ_u_buf: Option<wgpu::Buffer>,
	occ_boxes_buf: Option<wgpu::Buffer>,
	occ_boxes_cap: usize,
	occ_vis_buf: Option<wgpu::Buffer>,
	occ_vis_cap: usize,
	gate_in_buf: Option<wgpu::Buffer>,
	gate_in_cap: usize,
	gate_draw_ind_buf: Option<wgpu::Buffer>,
	gate_draw_ind_cap: usize,
	gate_cap_ind_buf: Option<wgpu::Buffer>,
	gate_cap_ind_cap: usize,
	gate_cap_vb: Option<wgpu::Buffer>,
	gate_cap_vb_cap: usize,
	occ_bg0: Option<(wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)>,
	occ_bg_cull: Option<(wgpu::Buffer, wgpu::BindGroup)>,
	occ_bg_test: Option<((u32, u32), wgpu::Buffer, wgpu::BindGroup)>,
	occ_bg_gate: Option<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)>,

	// Reusable scratch for coalesced dirty-range uploads.
	dirty_ranges: Vec<Range<usize>>,

	// Cached camera-independent beam curves + persistent beam/particle vertex buffers & scratch Vecs.
	beam_curves: HashMap<u64, CachedBeamCurve, FastHash>,
	beam_scratch: Vec<super::beams::BeamVertex>,
	beam_vb: Option<wgpu::Buffer>,
	beam_vb_cap: usize,
	particle_scratch: Vec<super::particles::ParticleVertex>,
	particle_vb: Option<wgpu::Buffer>,
	particle_vb_cap: usize,

	// Persistent uniform buffers for batched sun shadows & frame uniform.
	sun_frame_bufs: [Option<wgpu::Buffer>; 4],
	sun_blur_bufs: [Option<wgpu::Buffer>; 4],
	frame_u_buf: Option<wgpu::Buffer>,
}

impl IndirectSceneInner {
	/// Its buffers and side lists for a frame of `draw_count` draws, once [`IndirectScene::sync`] has made them.
	fn synced(&self, draw_count: usize) -> SyncedIndirect {
		SyncedIndirect {
			draw_count: draw_count as u32,
			bucket_stride: self.indirect_cap as u32,
			draws_buf: self.draws_buf.as_ref().unwrap().clone(),
			instance_materials_buf: self.instance_materials_buf.as_ref().unwrap().clone(),
			cutout_instance_materials_buf: self.cutout_instance_materials_buf.as_ref().unwrap().clone(),
			vis_masks_buf: self.vis_masks_buf.as_ref().unwrap().clone(),
			wg_counts_buf: self.wg_counts_buf.as_ref().unwrap().clone(),
			wg_offsets_buf: self.wg_offsets_buf.as_ref().unwrap().clone(),
			draw_counts_buf: self.draw_counts_buf.as_ref().unwrap().clone(),
			indirect_args_buf: self.indirect_args_buf.as_ref().unwrap().clone(),
			side: self.side_lists.clone(),
		}
	}
}

/// Snapshot of persistent GPU buffers for one frame's GPU-driven rendering.
pub struct SyncedIndirect {
	pub draw_count: u32,
	pub bucket_stride: u32,
	pub draws_buf: wgpu::Buffer,
	pub instance_materials_buf: wgpu::Buffer,
	pub cutout_instance_materials_buf: wgpu::Buffer,
	pub vis_masks_buf: wgpu::Buffer,
	pub wg_counts_buf: wgpu::Buffer,
	pub wg_offsets_buf: wgpu::Buffer,
	pub draw_counts_buf: wgpu::Buffer,
	pub indirect_args_buf: wgpu::Buffer,
	pub side: Arc<SideLists>,
}

/// Persistent GPU buffers for hardware-rasterized 256xH effect occlusion.
pub struct SyncedOccluders {
	pub occ_buf: wgpu::Buffer,
	pub draw_indirect_buf: wgpu::Buffer,
	pub draw_count_buf: wgpu::Buffer,
	pub meta_buf: wgpu::Buffer,
	pub count: u32,
}

/// Adds `idx` to the ranges to upload, joining the last range when it lies within [`COALESCE_GAP`] after its start. Parts'
/// draws are not in part order (prepared::draw_order), so an index can come before the last range's start: it then starts
/// a range of its own.
fn push_dirty(ranges: &mut Vec<Range<usize>>, idx: usize) {
	if let Some(last) = ranges.last_mut()
		&& idx >= last.start
		&& idx <= last.end + COALESCE_GAP
	{
		last.end = last.end.max(idx + 1);
	} else {
		ranges.push(idx..idx + 1);
	}
}

fn upload_ranges<T: Pod>(gpu: &Gpu, buf: &wgpu::Buffer, slice: &[T], ranges: &[Range<usize>]) {
	let stride = std::mem::size_of::<T>() as u64;
	for range in ranges {
		gpu.write_buffer(buf, range.start as u64 * stride, bytemuck::cast_slice(&slice[range.clone()]));
	}
}

/// Writes `bytes` into the uniform buffer kept in `slot`, made the first time.
fn write_kept_uniform(gpu: &Gpu, slot: &mut Option<wgpu::Buffer>, label: &str, bytes: &[u8]) -> wgpu::Buffer {
	let buf = slot.get_or_insert_with(|| {
		gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: bytes.len() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
	});
	gpu.write_buffer(buf, 0, bytes);
	buf.clone()
}

impl IndirectScene {
	pub fn new() -> Self {
		Self::default()
	}

	/// The cached draw records and occluders it holds (tests).
	#[doc(hidden)]
	pub fn cache_lens(&self) -> (usize, usize) {
		let st = self.inner.lock();
		(st.draw_cache.len(), st.occ_cache.len())
	}

	/// Runs a beam-building closure holding the cache lock ONCE per frame, with a reusable
	/// scratch vertex Vec and persistent grow-only GPU vertex buffer upload.
	pub fn build_beams<R>(
		&self,
		gpu: &Gpu,
		f: impl FnOnce(&mut HashMap<u64, CachedBeamCurve, FastHash>, &mut Vec<super::beams::BeamVertex>) -> R,
	) -> (R, Option<wgpu::Buffer>) {
		let mut st = self.inner.lock();
		let IndirectSceneInner { beam_curves, beam_scratch, beam_vb, beam_vb_cap, .. } = &mut *st;
		if beam_curves.len() > 2048 {
			beam_curves.clear();
		}
		beam_scratch.clear();
		let ret = f(beam_curves, beam_scratch);
		let buf = if beam_scratch.is_empty() {
			None
		} else {
			let needed = beam_scratch.len();
			if beam_vb.is_none() || needed > *beam_vb_cap {
				let cap = needed.next_power_of_two().max(1024);
				*beam_vb = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
					label: Some("beams"),
					size: (cap * std::mem::size_of::<super::beams::BeamVertex>()) as u64,
					usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
					mapped_at_creation: false,
				}));
				*beam_vb_cap = cap;
			}
			let b = beam_vb.as_ref().unwrap();
			gpu.write_buffer(b, 0, bytemuck::cast_slice(beam_scratch));
			Some(b.clone())
		};
		(ret, buf)
	}

	/// Runs a particle-building closure with a reusable scratch vertex Vec and persistent grow-only GPU vertex buffer.
	pub fn build_particles<R>(
		&self,
		gpu: &Gpu,
		f: impl FnOnce(&mut Vec<super::particles::ParticleVertex>) -> R,
	) -> (R, Option<wgpu::Buffer>) {
		let mut st = self.inner.lock();
		let IndirectSceneInner { particle_scratch, particle_vb, particle_vb_cap, .. } = &mut *st;
		particle_scratch.clear();
		let ret = f(particle_scratch);
		let buf = if particle_scratch.is_empty() {
			None
		} else {
			let needed = particle_scratch.len();
			if particle_vb.is_none() || needed > *particle_vb_cap {
				let cap = needed.next_power_of_two().max(1024);
				*particle_vb = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
					label: Some("particles"),
					size: (cap * std::mem::size_of::<super::particles::ParticleVertex>()) as u64,
					usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
					mapped_at_creation: false,
				}));
				*particle_vb_cap = cap;
			}
			let b = particle_vb.as_ref().unwrap();
			gpu.write_buffer(b, 0, bytemuck::cast_slice(particle_scratch));
			Some(b.clone())
		};
		(ret, buf)
	}

	/// Writes `bytes` into a persistent frame uniform buffer on `IndirectScene`.
	pub fn write_frame_uniform(&self, gpu: &Gpu, bytes: &[u8]) -> wgpu::Buffer {
		write_kept_uniform(gpu, &mut self.inner.lock().frame_u_buf, "frame", bytes)
	}

	/// Writes a cascade's sun depth frame uniform into its persistent slot buffer.
	pub fn write_sun_frame_uniform(&self, gpu: &Gpu, cascade: usize, bytes: &[u8]) -> wgpu::Buffer {
		write_kept_uniform(gpu, &mut self.inner.lock().sun_frame_bufs[cascade], "sun depth frame", bytes)
	}

	/// Writes a cascade's sun blur uniform into its persistent slot buffer.
	pub fn write_sun_blur_uniform(&self, gpu: &Gpu, cascade: usize, bytes: &[u8]) -> wgpu::Buffer {
		write_kept_uniform(gpu, &mut self.inner.lock().sun_blur_bufs[cascade], "sun blur", bytes)
	}

	/// Records the GPU frustum culling & compaction compute pass using persistent cached uniform buffer & bind group.
	pub fn encode_cull_cached(
		&self,
		gpu: &Gpu,
		encoder: &mut wgpu::CommandEncoder,
		pipelines: &CullPipelines,
		synced: &SyncedIndirect,
		uniforms: &CullUniforms,
		profile: &Profile,
	) {
		let bg = {
			let mut st = self.inner.lock();
			let u_buf = write_kept_uniform(gpu, &mut st.cull_u_buf, "cull uniforms", bytemuck::bytes_of(uniforms));
			let hit = st
				.cull_bg
				.as_ref()
				.is_some_and(|(d, ind, _)| *d == synced.draws_buf && *ind == synced.indirect_args_buf);
			if !hit {
				let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
					label: Some("cull indirect"),
					layout: &pipelines.layout,
					entries: &[
						wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 1, resource: synced.draws_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 2, resource: synced.vis_masks_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 3, resource: synced.wg_counts_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 4, resource: synced.wg_offsets_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 5, resource: synced.draw_counts_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 6, resource: synced.indirect_args_buf.as_entire_binding() },
					],
				});
				st.cull_bg = Some((synced.draws_buf.clone(), synced.indirect_args_buf.clone(), bg));
			}
			st.cull_bg.as_ref().unwrap().2.clone()
		};
		let num_wgs = synced.draw_count.div_ceil(256);
		let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
			label: Some("cull indirect"),
			timestamp_writes: profile.compute_pass("cull indirect"),
		});
		pass.set_bind_group(0, &bg, &[]);
		pass.set_pipeline(&pipelines.cull);
		pass.dispatch_workgroups(num_wgs, 1, 1);
		pass.set_pipeline(&pipelines.scan);
		pass.dispatch_workgroups(NUM_BUCKETS as u32, 1, 1);
		pass.set_pipeline(&pipelines.scatter);
		pass.dispatch_workgroups(num_wgs, 1, 1);
	}

	/// Records the exact-parity GPU 256xH effect occlusion & indirect gating pass using persistent
	/// grow-only buffers and cached bind groups (zero per-frame buffer or bind-group allocations).
	#[allow(clippy::too_many_arguments)]
	pub fn encode_effect_occlusion_and_gate_cached(
		&self,
		gpu: &Gpu,
		encoder: &mut wgpu::CommandEncoder,
		pipelines: &OccludePipelines,
		mega_vb: &wgpu::Buffer,
		mega_ib: &wgpu::Buffer,
		occs: &SyncedOccluders,
		camera: &Camera,
		aspect: f32,
		effect_boxes: &[EffectBox],
		farthest_depth: f32,
		gates: &[EffectGateIn],
		cap_verts: &[[f32; 2]],
		cap_count: u32,
		profile: &Profile,
	) -> (wgpu::Buffer, Option<GatedEffectsGpu>) {
		let width = BUFFER_WIDTH;
		let height = ((BUFFER_WIDTH as f32 / aspect.max(0.01)).round() as u32).clamp(16, 4096);
		let (view, proj, planes) = occlude_frustum_planes(camera, aspect);
		let view_mat = Mat4::from(view);
		let forward = -Vec3::from(camera.world.matrix3.z_axis);
		let near = camera.near.max(0.01);
		let uniforms = OccludeUniforms {
			cull_proj: proj.to_cols_array_2d(),
			view_row0: view_mat.row(0).to_array(),
			view_row1: view_mat.row(1).to_array(),
			view_row2: view_mat.row(2).to_array(),
			planes,
			eye_near: [camera.eye.x, camera.eye.y, camera.eye.z, near],
			forward_far: [forward.x, forward.y, forward.z, farthest_depth],
			dims_counts: [width, height, occs.count, effect_boxes.len() as u32],
			extra_counts: [gates.len() as u32, 0, 0, 0],
		};
		let (vis_buf, depth_view, bg0, bg_cull, bg_test, gate_bundle) = {
			let mut st = self.inner.lock();
			let u_buf = write_kept_uniform(gpu, &mut st.occ_u_buf, "occlude uniforms", bytemuck::bytes_of(&uniforms));

			let boxes_need = effect_boxes.len().max(1);
			if st.occ_boxes_buf.is_none() || boxes_need > st.occ_boxes_cap {
				let cap = boxes_need.next_power_of_two().max(64);
				st.occ_boxes_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
					label: Some("occlude effect boxes"),
					size: (cap * std::mem::size_of::<EffectBox>()) as u64,
					usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
					mapped_at_creation: false,
				}));
				st.occ_boxes_cap = cap;
			}
			let boxes_buf = st.occ_boxes_buf.as_ref().unwrap().clone();
			if !effect_boxes.is_empty() {
				gpu.write_buffer(&boxes_buf, 0, bytemuck::cast_slice(effect_boxes));
			}

			if st.occ_vis_buf.is_none() || boxes_need > st.occ_vis_cap {
				let cap = boxes_need.next_power_of_two().max(64);
				st.occ_vis_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
					label: Some("occlude effect visible"),
					size: (cap * 4) as u64,
					usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
					mapped_at_creation: false,
				}));
				st.occ_vis_cap = cap;
			}
			let vis_buf = st.occ_vis_buf.as_ref().unwrap().clone();

			let dims = (width, height);
			if st.occ_depth_view.as_ref().is_none_or(|(d, _)| *d != dims) {
				let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
					label: Some("gpu occlude depth"),
					size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
					mip_level_count: 1,
					sample_count: 1,
					dimension: wgpu::TextureDimension::D2,
					format: wgpu::TextureFormat::Depth32Float,
					usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
					view_formats: &[],
				});
				let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
				st.occ_depth_view = Some((dims, view));
				st.occ_bg_test = None;
			}
			let depth_view = st.occ_depth_view.as_ref().unwrap().1.clone();

			let bg0_hit = st.occ_bg0.as_ref().is_some_and(|(o, b, _)| *o == occs.occ_buf && *b == boxes_buf);
			if !bg0_hit {
				let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
					label: Some("effect occlude group0"),
					layout: &pipelines.group0_layout,
					entries: &[
						wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 1, resource: occs.occ_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 2, resource: boxes_buf.as_entire_binding() },
					],
				});
				st.occ_bg0 = Some((occs.occ_buf.clone(), boxes_buf, bg));
			}
			let bg0 = st.occ_bg0.as_ref().unwrap().2.clone();

			let cull_hit = st.occ_bg_cull.as_ref().is_some_and(|(d, _)| *d == occs.draw_indirect_buf);
			if !cull_hit {
				let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
					label: Some("effect occlude cull group1"),
					layout: &pipelines.cull_layout,
					entries: &[
						wgpu::BindGroupEntry { binding: 0, resource: occs.draw_count_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 1, resource: occs.draw_indirect_buf.as_entire_binding() },
						wgpu::BindGroupEntry { binding: 2, resource: occs.meta_buf.as_entire_binding() },
					],
				});
				st.occ_bg_cull = Some((occs.draw_indirect_buf.clone(), bg));
			}
			let bg_cull = st.occ_bg_cull.as_ref().unwrap().1.clone();

			let test_hit = st.occ_bg_test.as_ref().is_some_and(|(d, ev, _)| *d == dims && *ev == vis_buf);
			if !test_hit {
				let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
					label: Some("effect occlude test group1"),
					layout: &pipelines.test_layout,
					entries: &[
						wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&depth_view) },
						wgpu::BindGroupEntry { binding: 4, resource: vis_buf.as_entire_binding() },
					],
				});
				st.occ_bg_test = Some((dims, vis_buf.clone(), bg));
			}
			let bg_test = st.occ_bg_test.as_ref().unwrap().2.clone();

			let gate_bundle = if !gates.is_empty() {
				let g_need = gates.len();
				if st.gate_in_buf.is_none() || g_need > st.gate_in_cap {
					let cap = g_need.next_power_of_two().max(64);
					st.gate_in_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
						label: Some("effect gate in"),
						size: (cap * std::mem::size_of::<EffectGateIn>()) as u64,
						usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
						mapped_at_creation: false,
					}));
					st.gate_in_cap = cap;
				}
				let gate_in_buf = st.gate_in_buf.as_ref().unwrap().clone();
				gpu.write_buffer(&gate_in_buf, 0, bytemuck::cast_slice(gates));

				if st.gate_draw_ind_buf.is_none() || g_need > st.gate_draw_ind_cap {
					let cap = g_need.next_power_of_two().max(64);
					st.gate_draw_ind_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
						label: Some("effect draw indirect"),
						size: cap as u64 * GATE_STRIDE,
						usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
						mapped_at_creation: false,
					}));
					st.gate_draw_ind_cap = cap;
				}
				let draw_indirect = st.gate_draw_ind_buf.as_ref().unwrap().clone();

				let c_need = (cap_count as usize).max(1);
				if st.gate_cap_ind_buf.is_none() || c_need > st.gate_cap_ind_cap {
					let cap = c_need.next_power_of_two().max(64);
					st.gate_cap_ind_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
						label: Some("effect cap indirect"),
						size: cap as u64 * INDIRECT_NON_INDEXED_STRIDE,
						usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
						mapped_at_creation: false,
					}));
					st.gate_cap_ind_cap = cap;
				}
				let cap_indirect = st.gate_cap_ind_buf.as_ref().unwrap().clone();

				let cap_vb = if cap_count > 0 && !cap_verts.is_empty() {
					let v_need = cap_verts.len();
					if st.gate_cap_vb.is_none() || v_need > st.gate_cap_vb_cap {
						let cap = v_need.next_power_of_two().max(384);
						st.gate_cap_vb = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
							label: Some("effect cap vb"),
							size: (cap * std::mem::size_of::<[f32; 2]>()) as u64,
							usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
							mapped_at_creation: false,
						}));
						st.gate_cap_vb_cap = cap;
					}
					let vb = st.gate_cap_vb.as_ref().unwrap().clone();
					gpu.write_buffer(&vb, 0, bytemuck::cast_slice(cap_verts));
					Some(vb)
				} else {
					None
				};

				let gate_hit = st.occ_bg_gate.as_ref().is_some_and(|(gi, ev, di, ci, _)| *gi == gate_in_buf && *ev == vis_buf && *di == draw_indirect && *ci == cap_indirect);
				if !gate_hit {
					let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
						label: Some("effect occlude gate group1"),
						layout: &pipelines.gate_layout,
						entries: &[
							wgpu::BindGroupEntry { binding: 6, resource: gate_in_buf.as_entire_binding() },
							wgpu::BindGroupEntry { binding: 7, resource: vis_buf.as_entire_binding() },
							wgpu::BindGroupEntry { binding: 8, resource: draw_indirect.as_entire_binding() },
							wgpu::BindGroupEntry { binding: 9, resource: cap_indirect.as_entire_binding() },
						],
					});
					st.occ_bg_gate = Some((gate_in_buf, vis_buf.clone(), draw_indirect.clone(), cap_indirect.clone(), bg));
				}
				let bg_gate = st.occ_bg_gate.as_ref().unwrap().4.clone();
				Some((bg_gate, GatedEffectsGpu { draw_indirect, cap_vb, cap_indirect: (cap_count > 0).then_some(cap_indirect) }))
			} else {
				None
			};

			(vis_buf, depth_view, bg0, bg_cull, bg_test, gate_bundle)
		};

		{
			let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
				label: Some("effect occlude cull"),
				timestamp_writes: profile.compute_pass("effect occlude"),
			});
			pass.set_bind_group(0, &bg0, &[]);
			pass.set_bind_group(1, &bg_cull, &[]);
			pass.set_pipeline(&pipelines.cs_init);
			pass.dispatch_workgroups(1, 1, 1);
			pass.set_pipeline(&pipelines.cs_mark_effects);
			pass.dispatch_workgroups((effect_boxes.len() as u32).div_ceil(64), 1, 1);
			pass.set_pipeline(&pipelines.cs_cull);
			pass.dispatch_workgroups(occs.count.div_ceil(64), 1, 1);
		}
		{
			let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
				label: Some("effect occlude depth"),
				color_attachments: &[],
				depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
					view: &depth_view,
					depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
					stencil_ops: None,
				}),
				timestamp_writes: profile.pass("effect occlude"),
				occlusion_query_set: None,
			});
			pass.set_pipeline(&pipelines.depth_render);
			pass.set_bind_group(0, &bg0, &[]);
			pass.set_vertex_buffer(0, mega_vb.slice(..));
			pass.set_index_buffer(mega_ib.slice(..), wgpu::IndexFormat::Uint32);
			pass.multi_draw_indexed_indirect_count(&occs.draw_indirect_buf, 0, &occs.draw_count_buf, 0, occs.count);
		}
		{
			let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
				label: Some("effect occlude test"),
				timestamp_writes: profile.compute_pass("effect occlude"),
			});
			pass.set_bind_group(0, &bg0, &[]);
			pass.set_bind_group(1, &bg_test, &[]);
			pass.set_pipeline(&pipelines.cs_test);
			let n_eff = effect_boxes.len() as u32;
			if n_eff > 0 {
				let gx = n_eff.min(65_535);
				pass.dispatch_workgroups(gx, n_eff.div_ceil(gx), 1);
			}
			if let Some((bg_gate, _)) = &gate_bundle {
				pass.set_bind_group(1, bg_gate, &[]);
				pass.set_pipeline(&pipelines.cs_gate);
				pass.dispatch_workgroups((gates.len() as u32).div_ceil(64), 1, 1);
			}
		}
		(vis_buf, gate_bundle.map(|(_, g)| g))
	}

	/// Synchronizes `prepared.draws` + `prepared.casters` into persistent GPU draw/material buffers.
	/// Only registers MDI-rendered materials in `bindless` (excluding decals & normal transparents),
	/// and registers cutout/coverage materials into the tiny `cutout_bindless` table so shadow/AO/depth
	/// passes never bind the full opaque texture array.
	#[allow(clippy::too_many_arguments)]
	pub fn sync(
		&self,
		gpu: &Gpu,
		prepared: &Prepared,
		megabuffer: &GeometryMegabuffer,
		bindless: &BindlessTable,
		cutout_bindless: &BindlessTable,
		coverage: bool,
		residency_updated: bool,
	) -> Option<SyncedIndirect> {
		let draws = &prepared.draws;
		let casters = &prepared.casters().draws;
		let draw_count = draws.len();
		if draw_count == 0 || draw_count > MAX_GPU_DRAWS || casters.len() != draw_count {
			return None;
		}
		let inst_count = prepared.instance_count.max(1);
		let next = if prepared.casters.is_some() { UploadedDraws::View } else { UploadedDraws::Shared(draws.as_ptr() as usize) };
		let levels_ver = super::resources::levels_version();

		let mut st = self.inner.lock();
		let maps_changed = residency_updated || st.last_levels_version != levels_ver;
		if maps_changed {
			if !bindless.refresh_materials() || !cutout_bindless.refresh_materials() {
				return None;
			}
			st.last_levels_version = levels_ver;
		}
		if maps_changed || st.coverage != coverage {
			st.draw_cache.clear();
		}

		// A fresh layout sorts by X. Even with the same counts, a moving part can
		// trade slots with a stationary one. Only patch the old ranges if every
		// draw still belongs to the part that owned its slot last frame.
		let same_layout = st.draw_meta.len() == draw_count
			&& st.part_draw_ranges.len() == prepared.parts.len()
			&& prepared.draw_parts.iter().enumerate().all(|(slot, &part)| {
				let (start, end) = st.part_draw_ranges[part as usize];
				(start..end).contains(&(slot as u32))
			});

		// Also compare ranges on the first frame back at full detail.
		let check_lods = st.uploaded.check_ranges(next);
		if !check_lods
			&& !maps_changed
			&& st.coverage == coverage
			&& st.uploaded == next
			&& same_layout
			&& st.part_ids.len() == prepared.parts.len()
			&& st.draws_buf.is_some()
			&& st.indirect_args_buf.is_some()
			&& st.part_ids.iter().zip(&prepared.parts).all(|(&id, p)| id == p.id)
		{
			return Some(st.synced(draw_count));
		}

		let build_fresh = |draw: &DrawItem, caster: &DrawItem| -> Option<CachedDraw> {
			let slice = megabuffer.get(&draw.mesh);
			let (index_count, first_index, base_vertex) = match slice {
				// (the opaque buckets draw with `fs_opaque`; opaque water, with an entry of its own, goes with the fallbacks)
				Some(s) if draw.runs.is_none() && (draw.transparent || !draw.water) => s.draw_args(&draw.indices),
				_ => (0, 0, 0),
			};
			let (caster_index_count, caster_first_index, caster_base_vertex) = match slice {
				Some(s) if caster.runs.is_none() => s.draw_args(&caster.indices),
				_ => (0, 0, 0),
			};
			let ds = draw.double_sided as u32;
			let mut view_buckets = 0u32;
			if index_count > 0 {
				if !draw.transparent && !draw.decal {
					view_buckets |= 1u32 << (BUCKET_OPAQUE_SINGLE as u32 + ds);
					if draw.occludes {
						view_buckets |= 1u32 << (BUCKET_AO_SINGLE as u32 + ds);
					}
				}
				if coverage && draw.write_depth && !draw.highlight_only {
					view_buckets |= 1u32 << (BUCKET_COVERAGE_SINGLE as u32 + ds);
				}
				if draw.write_depth {
					view_buckets |= 1u32 << (BUCKET_DEPTH_CUTOUT_SINGLE as u32 + ds);
				}
			}
			let casts_shadow = caster_index_count > 0 && caster.casts_shadow && !caster.decal;
			let shadow_cutout = casts_shadow && caster.shadow_cutout;

			// Only register materials that actually execute bindless shaders.
			let needs_main_bindless = index_count > 0 && ((!draw.transparent && !draw.decal) || (coverage && draw.write_depth && !draw.highlight_only));
			let needs_cutout_bindless = (index_count > 0 && draw.write_depth) || shadow_cutout;

			let mat_id = if needs_main_bindless { bindless.register_material(&draw.material)? } else { 0 };
			let cutout_mat_id = if needs_cutout_bindless { cutout_bindless.register_material(&draw.material)? } else { 0 };

			let (center, _) = draw.drawn_bounds.sphere();
			let extent = draw.drawn_bounds.corners()[7] - center;
			let bounded = u32::from(draw.bounded());
			// Bit 4 tracks sun casters outside the shader's buckets. A posed mesh can
			// start or stop casting without changing either of its zero indirect counts.
			let fallback_caster = caster.casts_shadow && !casts_shadow;
			let fallback = if index_count == 0 && !draw.decal && !draw.indices.is_empty() { VIEW_FALLBACK } else { 0 };
			// A changed part can move between CPU passes with identical indirect
			// counts and buckets. Keep build_side_lists' other inputs above bit 5.
			let side_flags = (u32::from(draw.transparent) << 6)
				| (u32::from(draw.decal) << 7)
				| (u32::from(draw.glass) << 8)
				| (u32::from(draw.forcefield) << 9)
				| (u32::from(draw.write_depth) << 10)
				| (u32::from(draw.highlight_only) << 11)
				| (u32::from(draw.occludes) << 12)
				| (u32::from(caster.shadow_cutout) << 13)
				| (u32::from(caster.indices.is_empty()) << 14);
			let cull_flags = bounded | (u32::from(casts_shadow) << 1) | (u32::from(shadow_cutout) << 2) | (ds << 3) | (u32::from(fallback_caster) << 4) | fallback | side_flags;
			let meta = GpuDrawMeta {
				drawn_center_bound_r: [center.x, center.y, center.z, draw.bound.1],
				drawn_extent_pad: [extent.x, extent.y, extent.z, 0.0],
				bound_center_pad: [draw.bound.0.x, draw.bound.0.y, draw.bound.0.z, 0.0],
				mesh_args: [index_count, first_index, base_vertex as u32, draw.instance],
				caster_args: [caster_index_count, caster_first_index, caster_base_vertex as u32, caster.instance],
				flags_buckets: [view_buckets, cull_flags, mat_id, cutout_mat_id],
			};
			Some(CachedDraw {
				meta,
				indices_start: draw.indices.start,
				indices_end: draw.indices.end,
				caster_indices_start: caster.indices.start,
				caster_indices_end: caster.indices.end,
			})
		};

		// Material registration can fail after earlier slots have changed on the CPU but before
		// their upload. On retry rewrite all active slots, including zero material IDs.
		let complete = st.uploaded.begin_update();
		let fast_same_shape = complete
			&& st.coverage == coverage
			&& st.part_ids.len() == prepared.parts.len()
			&& same_layout
			&& st.instance_materials.len() == inst_count
			&& st.draws_buf.is_some()
			&& st.instance_materials_buf.is_some()
			&& st.cutout_instance_materials_buf.is_some();

		// A cell crossing can exchange draw ranges without changing the part count.
		// Forget superseded records while the previous ranges are still available.
		let mut changed_list = Vec::new();
		if st.part_ids.len() == prepared.parts.len() {
			for (i, part) in prepared.parts.iter().enumerate() {
				if st.part_ids[i] != part.id {
					// (a part prepared again has a new id and never its old one: the old id's draws are looked up no more)
					let old = st.part_ids[i];
					if old != 0 {
						let (start, end) = st.part_draw_ranges[i];
						for sub in 0..end.saturating_sub(start) {
							st.draw_cache.remove(&(old, sub as u16));
						}
					}
					st.part_ids[i] = part.id;
					if fast_same_shape {
						changed_list.push(i);
					}
				}
			}
		} else {
			st.part_ids.clear();
			st.part_ids.extend(prepared.parts.iter().map(|p| p.id));
		}

		if fast_same_shape {
			if !changed_list.is_empty() || check_lods {
				let mut dirty_draws = std::mem::take(&mut st.dirty_ranges);
				dirty_draws.clear();
				let mut dirty_insts: Vec<Range<usize>> = Vec::new();
				let mut dirty_cutout_insts: Vec<Range<usize>> = Vec::new();
				let mut side_dirty = false;

				let caster_bounds_touched = |old: &GpuDrawMeta, caster: &DrawItem, cur: CasterBounds| -> bool {
					// (a decal casts on a part that casts no shadow of its own: render::Renderer::draw_decal_shadows)
					if !caster.casts_shadow {
						return false;
					}
					match cur {
						CasterBounds::Unbounded => false,
						CasterBounds::Empty => true,
						CasterBounds::Box(a, b) => {
							if !caster.bounded() {
								return true;
							}
							let old_c = Vec3::new(old.drawn_center_bound_r[0], old.drawn_center_bound_r[1], old.drawn_center_bound_r[2]);
							let old_e = Vec3::new(old.drawn_extent_pad[0], old.drawn_extent_pad[1], old.drawn_extent_pad[2]);
							let (old_min, old_max) = (old_c - old_e, old_c + old_e);
							let corners = caster.drawn_bounds.corners();
							let (new_min, new_max) = (corners[0], corners[7]);
							new_min.x < a.x
								|| new_min.y < a.y
								|| new_min.z < a.z
								|| new_max.x > b.x
								|| new_max.y > b.y
								|| new_max.z > b.z
								|| old_min.x <= a.x + 1e-3
								|| old_min.y <= a.y + 1e-3
								|| old_min.z <= a.z + 1e-3
								|| old_max.x >= b.x - 1e-3
								|| old_max.y >= b.y - 1e-3
								|| old_max.z >= b.z - 1e-3
						}
					}
				};
				let cur_caster_bounds = st.side_lists.caster_bounds;

				if !check_lods {
					for &p_idx in &changed_list {
						let (d_start, d_end) = st.part_draw_ranges[p_idx];
						let part_id = prepared.parts[p_idx].id;
						for (sub_offset, d_idx) in (d_start as usize..d_end as usize).enumerate() {
							let sub_idx = sub_offset as u16;
							let draw = &draws[d_idx];
							let caster = &casters[d_idx];
							let fresh = build_fresh(draw, caster)?;
							if part_id != 0 {
								st.draw_cache.insert((part_id, sub_idx), fresh);
							}
							let old = st.draw_meta[d_idx];
							if old != fresh.meta {
								if old.flags_buckets[0] != fresh.meta.flags_buckets[0]
									|| old.flags_buckets[1] != fresh.meta.flags_buckets[1]
									|| (old.mesh_args[0] == 0) != (fresh.meta.mesh_args[0] == 0)
									|| (old.caster_args[0] == 0) != (fresh.meta.caster_args[0] == 0)
									|| (!side_dirty && caster_bounds_touched(&old, caster, cur_caster_bounds))
								{
									side_dirty = true;
								}
								st.draw_meta[d_idx] = fresh.meta;
								push_dirty(&mut dirty_draws, d_idx);
							}
							let inst = draw.instance as usize;
							if inst < st.instance_materials.len() {
								if st.instance_materials[inst] != fresh.meta.flags_buckets[2] {
									st.instance_materials[inst] = fresh.meta.flags_buckets[2];
									push_dirty(&mut dirty_insts, inst);
								}
								if st.cutout_instance_materials[inst] != fresh.meta.flags_buckets[3] {
									st.cutout_instance_materials[inst] = fresh.meta.flags_buckets[3];
									push_dirty(&mut dirty_cutout_insts, inst);
								}
							}
						}
					}
				} else {
					let mut changed_mask = Vec::new();
					if !changed_list.is_empty() {
						changed_mask.resize(prepared.parts.len(), false);
						for &p in &changed_list {
							changed_mask[p] = true;
						}
					}
					let mut last_part = usize::MAX;
					let mut sub_idx = 0u16;
					for (d_idx, (draw, caster)) in draws.iter().zip(casters).enumerate() {
						let p_idx = prepared.draw_parts[d_idx] as usize;
						if p_idx == last_part {
							sub_idx = sub_idx.saturating_add(1);
						} else {
							last_part = p_idx;
							sub_idx = 0;
						}
						let part_changed = !changed_mask.is_empty() && changed_mask.get(p_idx).copied().unwrap_or(true);
						if !part_changed && st.draw_meta[d_idx].matches_view(&draw.indices, draw.runs.is_some(), caster.indices.start) {
							continue;
						}
						let part_id = prepared.parts.get(p_idx).map_or(0, |p| p.id);
						let entry = match st.draw_cache.get(&(part_id, sub_idx)).copied() {
							Some(cached)
								if !part_changed
									&& cached.indices_start == draw.indices.start
									&& cached.indices_end == draw.indices.end
									&& cached.caster_indices_start == caster.indices.start
									&& cached.caster_indices_end == caster.indices.end
									&& cached.meta.mesh_args[3] == draw.instance
									&& cached.meta.caster_args[3] == caster.instance =>
							{
								cached
							}
							_ => {
								let fresh = build_fresh(draw, caster)?;
								if part_id != 0 {
									st.draw_cache.insert((part_id, sub_idx), fresh);
								}
								fresh
							}
						};
						let old = st.draw_meta[d_idx];
						if old != entry.meta {
							if old.flags_buckets[0] != entry.meta.flags_buckets[0]
								|| old.flags_buckets[1] != entry.meta.flags_buckets[1]
								|| (old.mesh_args[0] == 0) != (entry.meta.mesh_args[0] == 0)
								|| (old.caster_args[0] == 0) != (entry.meta.caster_args[0] == 0)
								|| (!side_dirty && caster_bounds_touched(&old, caster, cur_caster_bounds))
							{
								side_dirty = true;
							}
							st.draw_meta[d_idx] = entry.meta;
							push_dirty(&mut dirty_draws, d_idx);
						}
						let inst = draw.instance as usize;
						if inst < st.instance_materials.len() {
							if st.instance_materials[inst] != entry.meta.flags_buckets[2] {
								st.instance_materials[inst] = entry.meta.flags_buckets[2];
								push_dirty(&mut dirty_insts, inst);
							}
							if st.cutout_instance_materials[inst] != entry.meta.flags_buckets[3] {
								st.cutout_instance_materials[inst] = entry.meta.flags_buckets[3];
								push_dirty(&mut dirty_cutout_insts, inst);
							}
						}
					}
				}
				if !dirty_draws.is_empty() {
					let buf = st.draws_buf.as_ref().unwrap().clone();
					upload_ranges(gpu, &buf, &st.draw_meta, &dirty_draws);
				}
				if !dirty_insts.is_empty() {
					let buf = st.instance_materials_buf.as_ref().unwrap().clone();
					upload_ranges(gpu, &buf, &st.instance_materials, &dirty_insts);
				}
				if !dirty_cutout_insts.is_empty() {
					let buf = st.cutout_instance_materials_buf.as_ref().unwrap().clone();
					upload_ranges(gpu, &buf, &st.cutout_instance_materials, &dirty_cutout_insts);
				}
				if side_dirty {
					st.side_lists = Arc::new(Self::build_side_lists(&st.draw_meta, draws, casters, coverage));
				}
				st.dirty_ranges = dirty_draws;
			}
		} else {
			// Layout or counts changed: reuse `st.draw_cache` in-place (zero HashMap reallocation!)
			// for the ~98% of parts whose ID didn't change, and rebuild `part_draw_ranges`.
			st.coverage = coverage;
			st.part_draw_ranges.clear();
			st.part_draw_ranges.resize(prepared.parts.len(), (0, 0));

			let prev_len = st.draw_meta.len();
			// A slot exposed again by resize is zero on the CPU but can still hold an
			// older material on the GPU. Zero itself is a valid bindless material.
			let prev_instances = st.instance_materials.len();
			let can_diff_draws = st.draws_buf.is_some() && draw_count <= st.draws_cap;
			let can_diff_insts = st.instance_materials_buf.is_some()
				&& st.cutout_instance_materials_buf.is_some()
				&& inst_count <= st.instance_materials_cap;

			if st.draw_cache.len() > draw_count * 2 + 2048 {
				st.draw_cache.clear();
			}
			let mut dirty_draws: Vec<Range<usize>> = Vec::new();
			let mut dirty_insts: Vec<Range<usize>> = Vec::new();
			let mut dirty_cutout_insts: Vec<Range<usize>> = Vec::new();

			st.draw_meta.resize(draw_count, GpuDrawMeta::zeroed());
			st.instance_materials.resize(inst_count, 0);
			st.cutout_instance_materials.resize(inst_count, 0);

			let mut last_part = usize::MAX;
			let mut sub_idx = 0u16;
			for (d_idx, (draw, caster)) in draws.iter().zip(casters).enumerate() {
				let p_idx = prepared.draw_parts[d_idx] as usize;
				if p_idx == last_part {
					sub_idx = sub_idx.saturating_add(1);
					if p_idx < st.part_draw_ranges.len() {
						st.part_draw_ranges[p_idx].1 = (d_idx + 1) as u32;
					}
				} else {
					last_part = p_idx;
					sub_idx = 0;
					if p_idx < st.part_draw_ranges.len() {
						st.part_draw_ranges[p_idx] = (d_idx as u32, (d_idx + 1) as u32);
					}
				}
				let part_id = prepared.parts.get(p_idx).map_or(0, |p| p.id);
				let entry = if let Some(mut cached) = st.draw_cache.get(&(part_id, sub_idx)).copied()
					&& part_id != 0
					&& cached.indices_start == draw.indices.start
					&& cached.indices_end == draw.indices.end
					&& cached.caster_indices_start == caster.indices.start
					&& cached.caster_indices_end == caster.indices.end
				{
					// (the part may have moved to another instance index)
					cached.meta.mesh_args[3] = draw.instance;
					cached.meta.caster_args[3] = caster.instance;
					cached
				} else {
					let fresh = build_fresh(draw, caster)?;
					if part_id != 0 {
						st.draw_cache.insert((part_id, sub_idx), fresh);
					}
					fresh
				};
				if !complete || !can_diff_draws || d_idx >= prev_len || st.draw_meta[d_idx] != entry.meta {
					st.draw_meta[d_idx] = entry.meta;
					if can_diff_draws {
						push_dirty(&mut dirty_draws, d_idx);
					}
				}
				let inst = draw.instance as usize;
				if inst < inst_count {
					if !complete || !can_diff_insts || inst >= prev_instances || st.instance_materials[inst] != entry.meta.flags_buckets[2] {
						st.instance_materials[inst] = entry.meta.flags_buckets[2];
						if can_diff_insts {
							push_dirty(&mut dirty_insts, inst);
						}
					}
					if !complete || !can_diff_insts || inst >= prev_instances || st.cutout_instance_materials[inst] != entry.meta.flags_buckets[3] {
						st.cutout_instance_materials[inst] = entry.meta.flags_buckets[3];
						if can_diff_insts {
							push_dirty(&mut dirty_cutout_insts, inst);
						}
					}
				}
			}
			st.side_lists = Arc::new(Self::build_side_lists(&st.draw_meta, draws, casters, coverage));

			if !can_diff_draws {
				let cap = draw_count.next_power_of_two().max(256);
				st.draws_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
					label: Some("gpu draw meta"),
					size: (cap * std::mem::size_of::<GpuDrawMeta>()) as u64,
					usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
					mapped_at_creation: false,
				}));
				st.draws_cap = cap;
				gpu.write_buffer(st.draws_buf.as_ref().unwrap(), 0, bytemuck::cast_slice(&st.draw_meta));
			} else if !dirty_draws.is_empty() {
				let buf = st.draws_buf.as_ref().unwrap().clone();
				upload_ranges(gpu, &buf, &st.draw_meta, &dirty_draws);
			}

			if !can_diff_insts {
				let cap = inst_count.next_power_of_two().max(256);
				st.instance_materials_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
					label: Some("gpu instance materials"),
					size: (cap * 4) as u64,
					usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
					mapped_at_creation: false,
				}));
				st.cutout_instance_materials_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
					label: Some("gpu cutout instance materials"),
					size: (cap * 4) as u64,
					usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
					mapped_at_creation: false,
				}));
				st.instance_materials_cap = cap;
				gpu.write_buffer(st.instance_materials_buf.as_ref().unwrap(), 0, bytemuck::cast_slice(&st.instance_materials));
				gpu.write_buffer(st.cutout_instance_materials_buf.as_ref().unwrap(), 0, bytemuck::cast_slice(&st.cutout_instance_materials));
			} else {
				if !dirty_insts.is_empty() {
					let buf = st.instance_materials_buf.as_ref().unwrap().clone();
					upload_ranges(gpu, &buf, &st.instance_materials, &dirty_insts);
				}
				if !dirty_cutout_insts.is_empty() {
					let buf = st.cutout_instance_materials_buf.as_ref().unwrap().clone();
					upload_ranges(gpu, &buf, &st.cutout_instance_materials, &dirty_cutout_insts);
				}
			}
		}

		let stride = draw_count.next_power_of_two().max(256);
		if st.indirect_args_buf.is_none() || stride > st.indirect_cap {
			let num_wgs = stride.div_ceil(256);
			st.vis_masks_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
				label: Some("cull vis masks"),
				size: (stride * 4) as u64,
				usage: wgpu::BufferUsages::STORAGE,
				mapped_at_creation: false,
			}));
			st.wg_counts_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
				label: Some("cull wg counts"),
				size: (NUM_BUCKETS * num_wgs * 4) as u64,
				usage: wgpu::BufferUsages::STORAGE,
				mapped_at_creation: false,
			}));
			st.wg_offsets_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
				label: Some("cull wg offsets"),
				size: (NUM_BUCKETS * num_wgs * 4) as u64,
				usage: wgpu::BufferUsages::STORAGE,
				mapped_at_creation: false,
			}));
			st.draw_counts_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
				label: Some("cull draw counts"),
				size: (NUM_BUCKETS * 4) as u64,
				usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
				mapped_at_creation: false,
			}));
			st.indirect_args_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
				label: Some("cull indirect args"),
				size: (NUM_BUCKETS * stride) as u64 * INDIRECT_INDEXED_STRIDE,
				usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
				mapped_at_creation: false,
			}));
			st.indirect_cap = stride;
		}

		st.uploaded = next;

		Some(st.synced(draw_count))
	}

	#[doc(hidden)]
	pub fn build_side_lists(draw_meta: &[GpuDrawMeta], draws: &[DrawItem], casters: &[DrawItem], coverage: bool) -> SideLists {
		let mut side = SideLists::default();
		for (i, (draw, caster)) in draws.iter().zip(casters).enumerate() {
			let idx = i as u32;
			let in_mega = draw_meta[i].mesh_args[0] > 0;
			// Match the shader's sun gate. Even a decal with a full index range draws
			// through draw_decal_shadows, never through an indirect sun bucket.
			let caster_in_mega = draw_meta[i].flags_buckets[1] & 2 != 0;
			if draw.glass {
				side.glass_draws.push(idx);
			}
			if draw.forcefield {
				side.forcefield_draws.push(idx);
			}
			if draw.decal {
				if draw.transparent {
					side.transparent_draws.push(idx);
				} else {
					side.opaque_decal_draws.push(idx);
				}
			} else if !draw.transparent {
				side.has_opaque_or_coverage = true;
				if in_mega {
					let ds = draw.double_sided as usize;
					side.has_opaque[ds] = true;
					if draw.occludes {
						side.has_ao[ds] = true;
					}
				} else if !draw.indices.is_empty() {
					side.fallback_opaque.push(idx);
				}
			} else if coverage && draw.write_depth && !draw.highlight_only {
				side.has_opaque_or_coverage = true;
				side.has_coverage = true;
				if in_mega {
					side.has_coverage_sided[draw.double_sided as usize] = true;
				} else if !draw.indices.is_empty() {
					side.fallback_coverage.push(idx);
				}
			} else if !draw.highlight_only || draw.glass {
				side.transparent_draws.push(idx);
			}
			if draw.write_depth {
				side.has_depth_cutout = true;
				if in_mega {
					side.has_depth_cutout_sided[draw.double_sided as usize] = true;
				} else if !draw.indices.is_empty() {
					side.fallback_depth_cutout.push(idx);
				}
			}
			// (a decal casting, on a part that casts no shadow of its own, never in the megabuffer: a fallback caster,
			// render::Renderer::draw_decal_shadows)
			if caster.casts_shadow {
				side.all_sun_caster_draws.push(idx);
				if caster.shadow_cutout {
					side.has_sun_cutouts = true;
				}
				if caster_in_mega {
					let ds = caster.double_sided as usize;
					if caster.shadow_cutout {
						side.has_sun_cutout_sided[ds] = true;
					} else {
						side.has_sun_depth[ds] = true;
					}
				} else if !caster.indices.is_empty() {
					side.fallback_sun_casters.push(idx);
				}
				if !caster.bounded() {
					side.caster_bounds = CasterBounds::Unbounded;
				} else if !matches!(side.caster_bounds, CasterBounds::Unbounded) {
					let corners = caster.drawn_bounds.corners();
					let (cmin, cmax) = (corners[0], corners[7]);
					side.caster_bounds = match side.caster_bounds {
						CasterBounds::Empty => CasterBounds::Box(cmin, cmax),
						CasterBounds::Box(a, b) => CasterBounds::Box(a.min(cmin), b.max(cmax)),
						CasterBounds::Unbounded => CasterBounds::Unbounded,
					};
				}
			}
		}
		side
	}

	/// Incrementally syncs eligible scene occluders into persistent GPU buffers using monotone
	/// `PreparedPart::id` (1 slot per part; non-occluders have `mesh_pos[0] == 0` and are skipped
	/// in 1 GPU instruction by `cs_cull_occluders`). Zero `HashMap` / `Weak` churn on steady-state frames.
	pub fn sync_occluders(
		&self,
		gpu: &Gpu,
		scene: &Scene,
		prepared: &Prepared,
		megabuffer: &GeometryMegabuffer,
		cube_slice: MeshSlice,
	) -> Option<SyncedOccluders> {
		let part_count = scene.parts.len();
		if part_count == 0 {
			return None;
		}
		let mut st = self.inner.lock();
		let has_ids = prepared.parts.len() == part_count;
		let (cube_ic, cube_fi, cube_bv) = cube_slice.draw_args(&(0..cube_slice.index_count));
		let empty_occ = GpuOccluder::zeroed();

		let same_shape = has_ids && st.occ_part_ids.len() == part_count && st.occ_data.len() == part_count && st.occ_buf.is_some();
		if same_shape {
			let mut dirty = std::mem::take(&mut st.dirty_ranges);
			dirty.clear();
			for i in 0..part_count {
				let pid = prepared.parts[i].id;
				if st.occ_part_ids[i] != pid {
					// (the old id is looked up no more: [`IndirectScene::sync`]'s draws)
					let old = st.occ_part_ids[i];
					if old != 0 {
						st.occ_cache.remove(&old);
					}
					st.occ_part_ids[i] = pid;
					let occ = Self::build_occluder(&scene.parts[i], scene.materials.cuts_out(&scene.parts[i]), i, prepared, megabuffer, (cube_ic, cube_fi, cube_bv)).unwrap_or(empty_occ);
					if pid != 0 {
						st.occ_cache.insert(pid, occ);
					}
					if st.occ_data[i] != occ {
						st.occ_data[i] = occ;
						push_dirty(&mut dirty, i);
					}
				}
			}
			if !dirty.is_empty() {
				let buf = st.occ_buf.as_ref().unwrap().clone();
				upload_ranges(gpu, &buf, &st.occ_data, &dirty);
			}
			st.dirty_ranges = dirty;
		} else {
			if st.occ_cache.len() > part_count * 2 + 2048 {
				st.occ_cache.clear();
			}
			let can_diff = st.occ_buf.is_some() && part_count <= st.occ_cap;
			let mut dirty = std::mem::take(&mut st.dirty_ranges);
			dirty.clear();
			st.occ_part_ids.clear();
			if has_ids {
				st.occ_part_ids.extend(prepared.parts.iter().map(|p| p.id));
			}
			if !can_diff {
				st.occ_data.clear();
				st.occ_data.reserve(part_count);
			}
			let prev_len = st.occ_data.len();
			for i in 0..part_count {
				let pid = if has_ids { prepared.parts[i].id } else { 0 };
				let occ = if pid != 0
					&& let Some(&cached) = st.occ_cache.get(&pid)
				{
					cached
				} else {
					let built = Self::build_occluder(&scene.parts[i], scene.materials.cuts_out(&scene.parts[i]), i, prepared, megabuffer, (cube_ic, cube_fi, cube_bv)).unwrap_or(empty_occ);
					if pid != 0 {
						st.occ_cache.insert(pid, built);
					}
					built
				};
				if can_diff {
					if i < prev_len {
						if st.occ_data[i] != occ {
							st.occ_data[i] = occ;
							push_dirty(&mut dirty, i);
						}
					} else {
						st.occ_data.push(occ);
						push_dirty(&mut dirty, i);
					}
				} else {
					st.occ_data.push(occ);
				}
			}
			st.occ_data.truncate(part_count);

			if !can_diff {
				let cap = part_count.next_power_of_two().max(256);
				st.occ_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
					label: Some("gpu occluders"),
					size: (cap * std::mem::size_of::<GpuOccluder>()) as u64,
					usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
					mapped_at_creation: false,
				}));
				st.occ_draw_indirect_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
					label: Some("gpu occluder draw indirect"),
					size: cap as u64 * INDIRECT_INDEXED_STRIDE,
					usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
					mapped_at_creation: false,
				}));
				if st.occ_draw_count_buf.is_none() {
					st.occ_draw_count_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
						label: Some("gpu occluder draw count"),
						size: 4,
						usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
						mapped_at_creation: false,
					}));
				}
				if st.occ_meta_buf.is_none() {
					st.occ_meta_buf = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
						label: Some("gpu occluder meta"),
						size: 32,
						usage: wgpu::BufferUsages::STORAGE,
						mapped_at_creation: false,
					}));
				}
				st.occ_cap = cap;
				gpu.write_buffer(st.occ_buf.as_ref().unwrap(), 0, bytemuck::cast_slice(&st.occ_data));
			} else if !dirty.is_empty() {
				let buf = st.occ_buf.as_ref().unwrap().clone();
				upload_ranges(gpu, &buf, &st.occ_data, &dirty);
			}
			st.dirty_ranges = dirty;
		}

		let count = st.occ_data.len() as u32;
		if count == 0 {
			return None;
		}
		Some(SyncedOccluders {
			occ_buf: st.occ_buf.as_ref()?.clone(),
			draw_indirect_buf: st.occ_draw_indirect_buf.as_ref()?.clone(),
			draw_count_buf: st.occ_draw_count_buf.as_ref()?.clone(),
			meta_buf: st.occ_meta_buf.as_ref()?.clone(),
			count,
		})
	}

	fn build_occluder(
		part: &Part,
		cutout: bool,
		part_idx: usize,
		prepared: &Prepared,
		megabuffer: &GeometryMegabuffer,
		(cube_ic, cube_fi, cube_bv): (u32, u32, i32),
	) -> Option<GpuOccluder> {
		if part.transparency > 0.0 || cutout || part.material == crate::cost::FORCEFIELD || part.skeleton.is_some() || part.body_part.is_some() || crate::scene::adornments::is_piece(part) {
			return None;
		}
		let (model, ic, fi, bv, positions) = match &part.geometry {
			Geometry::Block | Geometry::Wedge | Geometry::CornerWedge => {
				let m = part.cframe * Affine3A::from_scale(part.size);
				(Mat4::from(m), cube_ic, cube_fi, cube_bv, 0u32)
			}
			Geometry::Ball => {
				let side = part.size.min_element() / 3f32.sqrt();
				let m = part.cframe * Affine3A::from_scale(Vec3::splat(side));
				(Mat4::from(m), cube_ic, cube_fi, cube_bv, 0u32)
			}
			Geometry::Cylinder => {
				let side = part.size.y.min(part.size.z) / 2f32.sqrt();
				let m = part.cframe * Affine3A::from_scale(Vec3::new(part.size.x, side, side));
				(Mat4::from(m), cube_ic, cube_fi, cube_bv, 0u32)
			}
			Geometry::Special { mesh_type: crate::scene::extract::mesh_type::BRICK | crate::scene::extract::mesh_type::BLOCK_MESH, scale, offset, .. } => {
				let m = part.cframe * Affine3A::from_translation(*offset) * Affine3A::from_scale(part.size * scale.abs());
				(Mat4::from(m), cube_ic, cube_fi, cube_bv, 0u32)
			}
			Geometry::MeshPart { .. } => {
				let &Some((_, draw_idx)) = prepared.part_draws.get(part_idx)? else { return None };
				let draw = &prepared.draws[draw_idx];
				let slice = megabuffer.get(&draw.mesh)?;
				if slice.lod0_positions == 0 || slice.lod0_positions > crate::cost::meshes::OCCLUDER_POSITIONS {
					return None;
				}
				let lod0 = draw.mesh.lods.first().cloned().unwrap_or(0..slice.index_count);
				let (ic, fi, bv) = slice.draw_args(&lod0);
				let (low, high) = draw.mesh.bounds;
				let extent = (high - low).max(Vec3::splat(1e-4));
				let middle = (low + high) * 0.5;
				let scale = part.size / extent;
				let local = Affine3A::from_scale(scale) * Affine3A::from_translation(-middle);
				let m = part.cframe * local;
				(Mat4::from(m), ic, fi, bv, slice.lod0_positions)
			}
			_ => return None,
		};
		let (bmin, bmax) = crate::cost::cull::world_box(&part.cframe, part.size);
		let inv = Mat4::from(part.cframe.inverse());
		let half = part.size * 0.5;
		Some(GpuOccluder {
			model: model.to_cols_array_2d(),
			inv_row0: inv.row(0).to_array(),
			inv_row1: inv.row(1).to_array(),
			inv_row2: inv.row(2).to_array(),
			box_min_hx: [bmin.x, bmin.y, bmin.z, half.x],
			box_max_hy: [bmax.x, bmax.y, bmax.z, half.y],
			mesh_pos: [ic, fi, bv as u32, positions],
			half_z_pad: [half.z, 0.0, 0.0, 0.0],
		})
	}
}

/// Zero-readback GPU indirect draw buffers for `z_offset > 0` particles & beams gated by `effect_occlude.wgsl`.
pub struct GatedEffectsGpu {
	pub draw_indirect: wgpu::Buffer,
	pub cap_vb: Option<wgpu::Buffer>,
	pub cap_indirect: Option<wgpu::Buffer>,
}

