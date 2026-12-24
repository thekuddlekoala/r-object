//! Zero-VRAM CPU pre-warming for fast GPU wake from a standby process.
//!
//! [`CpuPrewarm::build`] runs purely on the CPU without creating a `wgpu::Device` or touching VRAM:
//! it pre-decodes remote meshes (and their decal faces, hollow spheres, shadow clusters, and LOD0
//! vertex counts), parses remote `TexturePack` XMLs, opens persisted `.tex` files and warms their
//! OS page-cache pages, computes the CPU [`lightgrid::GridState`], builds the CPU environment
//! cubemaps + specular prefilter chain + skybox mips, and prepares the BRDF LUT / Wang index.
//!
//! Kill switch: `R_OBJECT_CPU_PREWARM=0` disables pre-warming and restores the cold path byte-for-byte.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use parking_lot::Mutex;
use rayon::prelude::*;

use crate::scene::{Geometry, Scene};

use super::environment::{self, CubeImage};
use super::geometry::{self, CpuMesh};
use super::lightgrid;
use super::materials;
use super::resources::{DecalFaces, GpuTexture, TextureUse};
use super::texture_files;
use super::texture_pack::{self, TexturePack};
use super::texels;
use super::{MeshVariant, SKY_CUBE_TEXELS, SKY_LIGHT_TEXELS, ViewRequest, WANG_INDEX};

/// Cap on pre-opened `.tex` file handles retained in a standby [`CpuPrewarm`].
const MAX_PREWARMED_TEXTURES: usize = 1024;

/// Whether zero-VRAM CPU pre-warming is enabled (`R_OBJECT_CPU_PREWARM=0` disables).
pub fn enabled() -> bool {
	std::env::var("R_OBJECT_CPU_PREWARM").as_deref() != Ok("0")
}

/// Whether `CpuPrewarm::build` repacks parallel-decoded meshes, environment buffers, and light grid
/// data onto the calling thread so Rayon / `inner_pool` worker allocator pages are not pinned while
/// parked (`R_OBJECT_PREWARM_COMPACT=0` disables).
pub fn compact_enabled() -> bool {
	std::env::var("R_OBJECT_PREWARM_COMPACT").as_deref() != Ok("0")
}

/// Whether `CpuPrewarm::build` omits incremental update `Detail` buffers from the prewarmed light
/// grid, relying on key-based reuse and lazy rebuild on first filler change
/// (`R_OBJECT_PREWARM_LIGHT_GRID_NO_DETAIL=0` disables).
pub fn light_grid_no_detail() -> bool {
	std::env::var("R_OBJECT_PREWARM_LIGHT_GRID_NO_DETAIL").as_deref() != Ok("0")
}

/// Whether `CpuPrewarm::build` LZ4-compresses prewarmed mesh vertex/index buffers and RGBA skybox
/// mip chains while parked, decompressing on wake (`R_OBJECT_PREWARM_COMPRESS=0` disables).
pub fn compress_enabled() -> bool {
	std::env::var("R_OBJECT_PREWARM_COMPRESS").as_deref() != Ok("0")
}

/// Summary of what [`CpuPrewarm::build`] prepared without creating a GPU device.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuPrewarmStats {
	pub meshes: usize,
	pub packs: usize,
	pub textures: usize,
	pub has_light_grid: bool,
	pub has_environment: bool,
	pub build_ms: f64,
}

pub(super) enum PrewarmedMeshData {
	Raw(CpuMesh),
	Compressed {
		vertex_count: usize,
		vertices_zstd: Vec<u8>,
		index_count: usize,
		indices_zstd: Vec<u8>,
		lods: Vec<std::ops::Range<u32>>,
		bounds: (Vec3, Vec3),
		high_quality: u8,
	},
}

impl PrewarmedMeshData {
	fn bounds(&self) -> (Vec3, Vec3) {
		match self {
			Self::Raw(cpu) => cpu.bounds,
			Self::Compressed { bounds, .. } => *bounds,
		}
	}

	fn into_cpu(self) -> CpuMesh {
		match self {
			Self::Raw(cpu) => cpu,
			Self::Compressed {
				vertex_count,
				vertices_zstd,
				index_count,
				indices_zstd,
				lods,
				bounds,
				high_quality,
			} => {
				let mut vertices = vec![geometry::Vertex::default(); vertex_count];
				if !vertices.is_empty() {
					let written = zstd::bulk::decompress_to_buffer(&vertices_zstd, bytemuck::cast_slice_mut(&mut vertices))
						.expect("prewarm mesh vertices zstd");
					debug_assert_eq!(written, std::mem::size_of_val(vertices.as_slice()));
				}
				let mut indices = vec![0u32; index_count];
				if !indices.is_empty() {
					let written = zstd::bulk::decompress_to_buffer(&indices_zstd, bytemuck::cast_slice_mut(&mut indices))
						.expect("prewarm mesh indices zstd");
					debug_assert_eq!(written, std::mem::size_of_val(indices.as_slice()));
				}
				CpuMesh {
					vertices,
					indices,
					lods,
					bounds,
					high_quality,
				}
			}
		}
	}
}

pub(super) struct StoredPrewarmedMesh {
	pub data: PrewarmedMeshData,
	pub hollow: (Vec3, f32),
	pub shadow_clusters: Arc<[(Vec3, Vec3)]>,
	pub decal_faces: Option<Arc<DecalFaces>>,
	pub vertex_alpha: bool,
	pub lod0_distinct: u32,
}

#[doc(hidden)]
pub struct PrewarmedMesh {
	pub cpu: CpuMesh,
	pub hollow: (Vec3, f32),
	pub shadow_clusters: Arc<[(Vec3, Vec3)]>,
	pub decal_faces: Option<Arc<DecalFaces>>,
	pub vertex_alpha: bool,
	pub lod0_distinct: u32,
}

#[doc(hidden)]
pub enum PrewarmedSkyImages {
	Blocks {
		blocks: Vec<Vec<Vec<u8>>>,
		size: u32,
		/// the default sky's own images (SkyImages::seamless)
		seamless: bool,
	},
	CompressedBlocks {
		blocks: Vec<Vec<(usize, Vec<u8>)>>,
		size: u32,
		/// the default sky's own images (SkyImages::seamless)
		seamless: bool,
	},
	Rgba {
		levels: Vec<Vec<Vec<u8>>>,
		width: u32,
		height: u32,
		/// the default sky's own images (SkyImages::seamless)
		seamless: bool,
	},
	CompressedRgba {
		levels: Vec<Vec<(usize, Vec<u8>)>>,
		width: u32,
		height: u32,
		/// the default sky's own images (SkyImages::seamless)
		seamless: bool,
	},
}

#[doc(hidden)]
pub enum PrewarmedHalves {
	Raw(Vec<u16>),
	Compressed {
		len: usize,
		bytes: Vec<u8>,
	},
}

impl PrewarmedHalves {
	fn from_raw(raw: Vec<u16>, compress: bool) -> Self {
		if compress && !raw.is_empty()
			&& let Ok(bytes) = zstd::bulk::compress(bytemuck::cast_slice(&raw), 3)
			&& bytes.len() < raw.len() * 2
		{
			return Self::Compressed { len: raw.len(), bytes };
		}
		Self::Raw(raw)
	}

	#[doc(hidden)]
	pub fn into_raw(self) -> Vec<u16> {
		match self {
			Self::Raw(v) => v,
			Self::Compressed { len, bytes } => {
				let mut out = vec![0u16; len];
				let written = zstd::bulk::decompress_to_buffer(&bytes, bytemuck::cast_slice_mut(&mut out))
					.expect("prewarm env halves zstd");
				debug_assert_eq!(written, len * 2);
				out
			}
		}
	}

	fn decompress_in_place(&mut self) {
		if matches!(self, Self::Compressed { .. }) {
			let owned = std::mem::replace(self, Self::Raw(Vec::new()));
			*self = Self::Raw(owned.into_raw());
		}
	}

	fn repack(self) -> Self {
		match self {
			Self::Raw(v) => Self::Raw(copy_vec(&v)),
			Self::Compressed { len, bytes } => Self::Compressed { len, bytes: copy_vec(&bytes) },
		}
	}
}

#[doc(hidden)]
pub struct PrewarmedEnvironment {
	pub sky_size: u32,
	pub sky_halves: PrewarmedHalves,
	pub specular_size: u32,
	pub specular_levels: Vec<(u32, PrewarmedHalves)>,
	pub faded: Option<(u32, Vec<(u32, PrewarmedHalves)>)>,
	pub images: Option<PrewarmedSkyImages>,
	pub rotation: glam::Mat3,
	pub tint: Option<(Vec3, Vec3)>,
	pub atmosphere: Option<environment::AtmosphereParams>,
	pub cube: [Vec3; 6],
	pub haze: Option<[Vec3; 6]>,
}

impl PrewarmedEnvironment {
	#[doc(hidden)]
	pub fn decompress_in_place(&mut self) {
		self.sky_halves.decompress_in_place();
		for (_, h) in &mut self.specular_levels {
			h.decompress_in_place();
		}
		if let Some((_, lvls)) = &mut self.faded {
			for (_, h) in lvls {
				h.decompress_in_place();
			}
		}
		if let Some(img) = self.images.take() {
			let decoded = match img {
				PrewarmedSkyImages::CompressedRgba { levels, width, height, seamless } => {
					let raw: Vec<Vec<Vec<u8>>> = levels
						.par_iter()
						.map(|face| {
							face.iter()
								.map(|(len, compressed)| {
									let mut out = vec![0u8; *len];
									let written = zstd::bulk::decompress_to_buffer(compressed, &mut out)
										.expect("prewarm skybox rgba zstd");
									debug_assert_eq!(written, *len);
									out
								})
								.collect()
						})
						.collect();
					PrewarmedSkyImages::Rgba { levels: raw, width, height, seamless }
				}
				PrewarmedSkyImages::CompressedBlocks { blocks, size, seamless } => {
					let raw: Vec<Vec<Vec<u8>>> = blocks
						.par_iter()
						.map(|face| {
							face.iter()
								.map(|(len, compressed)| {
									let mut out = vec![0u8; *len];
									let written = zstd::bulk::decompress_to_buffer(compressed, &mut out)
										.expect("prewarm skybox blocks zstd");
									debug_assert_eq!(written, *len);
									out
								})
								.collect()
						})
						.collect();
					PrewarmedSkyImages::Blocks { blocks: raw, size, seamless }
				}
				other => other,
			};
			self.images = Some(decoded);
		}
	}
}

/// CPU-only resources prepared ahead of [`super::gpu::Gpu`] creation and consumed on wake by
/// [`super::Renderer::new_with_prewarm`]. Holds zero `wgpu` objects and zero VRAM.
pub struct CpuPrewarm {
	#[doc(hidden)]
	pub supports_bc: bool,
	#[doc(hidden)]
	pub wang_index: Option<r_object_image::Image>,
	#[doc(hidden)]
	pub packs: Mutex<HashMap<String, TexturePack>>,
	#[doc(hidden)]
	pub textures: Mutex<HashMap<(String, TextureUse), GpuTexture>>,
	pub(super) meshes: Mutex<HashMap<String, StoredPrewarmedMesh>>,
	#[doc(hidden)]
	pub light_grid: Mutex<Option<(Vec<u8>, lightgrid::GridState)>>,
	pub(super) environment: Mutex<Option<(String, PrewarmedEnvironment)>>,
	pub(super) stats: CpuPrewarmStats,
}

impl CpuPrewarm {
	/// An empty prewarm container (zero work, zero entries).
	pub fn empty() -> Self {
		Self {
			supports_bc: false,
			wang_index: None,
			packs: Mutex::new(HashMap::new()),
			textures: Mutex::new(HashMap::new()),
			meshes: Mutex::new(HashMap::new()),
			light_grid: Mutex::new(None),
			environment: Mutex::new(None),
			stats: CpuPrewarmStats::default(),
		}
	}

	/// Summary counts and timing for this prewarm payload.
	pub fn stats(&self) -> CpuPrewarmStats {
		self.stats
	}

	/// Pre-computes CPU-only assets for `scene` and `views` without creating a `wgpu::Device`.
	///
	/// Local files are skipped so file-stamp invalidation stays strictly on the live render path.
	pub fn build(scene: &Scene, views: &[ViewRequest], assets: &r_object_assets::Assets, supports_bc: bool) -> Self {
		r_object_assets::set_stand_ins(super::own_art::file);
		if !enabled() {
			return Self::empty();
		}
		let start = Instant::now();
		let config = assets.config();

		// 1. BRDF LUT + Wang index (used in Renderer::new)
		environment::brdf_table();
		let wang_index = assets
			.fetch(WANG_INDEX)
			.ok()
			.and_then(|fetched| r_object_image::decode(&fetched.bytes).ok())
			.map(|image| r_object_image::to_rgba8(&image));

		// 2. Collect unique remote mesh / union descriptors.
		let mut mesh_uris: HashSet<String> = HashSet::new();
		// (by their keys in the cache, each with its SmoothingAngle)
		let mut union_uris: HashMap<String, (String, f32)> = HashMap::new();
		let mut union_data: HashMap<String, (Arc<Vec<u8>>, f32)> = HashMap::new();
		for part in &scene.parts {
			match &part.geometry {
				Geometry::MeshPart { mesh, .. } => {
					let source = mesh.rsplit_once("#lod=").map_or(mesh.as_str(), |(s, _)| s);
					if !mesh.is_empty() && !super::names_local_file(source) {
						mesh_uris.insert(mesh.clone());
					}
				}
				Geometry::Special { mesh_type: crate::scene::extract::mesh_type::FILE_MESH, mesh: Some(uri), .. } => {
					let source = uri.rsplit_once("#lod=").map_or(uri.as_str(), |(s, _)| s);
					if !uri.is_empty() && !super::names_local_file(source) {
						mesh_uris.insert(uri.clone());
					}
				}
				Geometry::Special { mesh_type: crate::scene::extract::mesh_type::HEAD, scale, .. } => {
					mesh_uris.insert(super::head_mesh(part, *scale).0.into_owned());
				}
				Geometry::Union { asset, mesh_data, smoothing, .. } => {
					if let Some(data) = mesh_data {
						let key = super::smoothed_key(format!("union-data:{:016x}", super::fnv1a(data)), *smoothing);
						union_data.entry(key).or_insert_with(|| (data.clone(), *smoothing));
					} else if let Some(uri) = asset
						&& !uri.is_empty()
						&& !super::names_local_file(uri)
					{
						union_uris.insert(super::smoothed_key(format!("union:{}", super::content_key(uri)), *smoothing), (uri.clone(), *smoothing));
					}
				}
				_ => {}
			}
		}

		// 3. Collect unique remote TexturePack URIs.
		let mut pack_uris: HashSet<String> = HashSet::new();
		for part in &scene.parts {
			if let Some(sa) = &part.surface_appearance
				&& let Some(pack) = &sa.texture_pack
				&& !super::names_local_file(pack)
			{
				pack_uris.insert(pack.clone());
			}
			if let Some(variant) = scene.materials.variant(part.material, &part.material_variant)
				&& let Some(pack) = &variant.texture_pack
				&& !super::names_local_file(pack)
			{
				pack_uris.insert(pack.clone());
			}
		}

		// 4. Decode meshes + unions, parse TexturePacks, build light grid, and build CPU environment.
		let mesh_list: Vec<String> = mesh_uris.into_iter().collect();
		let union_uri_list: Vec<(String, (String, f32))> = union_uris.into_iter().collect();
		let union_data_list: Vec<(String, (Arc<Vec<u8>>, f32))> = union_data.into_iter().collect();
		let pack_list: Vec<String> = pack_uris.into_iter().collect();

		let compress = compress_enabled();
		let compact = compact_enabled();
		let decoded_meshes: HashMap<String, StoredPrewarmedMesh> = mesh_list
			.par_iter()
			.filter_map(|uri| decode_remote_mesh(assets, uri, compress))
			.chain(union_uri_list.par_iter().filter_map(|(key, (uri, smoothing))| decode_union(key, &assets.fetch(uri).ok()?.bytes, *smoothing, compress)))
			.chain(union_data_list.par_iter().filter_map(|(key, (data, smoothing))| decode_union(key, data, *smoothing, compress)))
			.collect();

		let parsed_packs: HashMap<String, TexturePack> = pack_list
			.par_iter()
			.filter_map(|uri| {
				let fetched = assets.fetch(uri).ok()?;
				let pack = texture_pack::parse(&fetched.bytes).ok()?;
				Some((super::content_key(uri), pack))
			})
			.collect();

		// 5. Collect unique remote (cache_key, TextureUse) pairs and pre-open + OS-cache their `.tex` files.
		let mut tex_keys: HashSet<(String, TextureUse)> = HashSet::new();
		let push_tex = |set: &mut HashSet<(String, TextureUse)>, uri: String, usage: TextureUse| {
			if !uri.is_empty() && !super::names_local_file(&uri) && texture_files::cacheable(&uri) {
				set.insert((uri, usage));
			}
		};
		for pack_xml in parsed_packs.values() {
			let [c, n, m, r, e] = super::pack_maps(pack_xml);
			for (opt, usage) in [(c, TextureUse::Color), (n, TextureUse::Normal), (m, TextureUse::Scalar), (r, TextureUse::Scalar), (e, TextureUse::Color)] {
				if let Some(uri) = opt {
					push_tex(&mut tex_keys, uri.to_string(), usage);
				}
			}
		}
		for part in &scene.parts {
			if let Some(sa) = &part.surface_appearance {
				for (opt, usage) in [
					(&sa.color_map, TextureUse::Color),
					(&sa.normal_map, TextureUse::Normal),
					(&sa.metalness_map, TextureUse::Scalar),
					(&sa.roughness_map, TextureUse::Scalar),
				] {
					if let Some(uri) = opt {
						push_tex(&mut tex_keys, uri.to_string(), usage);
					}
				}
				if let Some(mask) = &sa.emissive_mask {
					push_tex(&mut tex_keys, texels::mask_key(mask), TextureUse::Color);
				}
			}
			if let Some(at) = part.ripples {
				for uri in crate::scene::terrain::ripple_maps(at) {
					push_tex(&mut tex_keys, uri, TextureUse::Color);
				}
			}
			if let Some(tex) = &part.texture {
				push_tex(&mut tex_keys, tex.to_string(), TextureUse::Color);
			}
			if let Some(textures) = materials::built_in_textures(part.material, scene.materials.use_2022) {
				for (map, usage) in textures.maps.into_iter().zip([TextureUse::Color, TextureUse::Normal, TextureUse::Scalar, TextureUse::Scalar]) {
					if let Some(id) = map {
						let uri = format!("rbxassetid://{id}");
						push_tex(&mut tex_keys, if usage == TextureUse::Color { texels::material_key(&uri) } else { uri }, usage);
					}
				}
			}
			for decal in &part.decals {
				if !decal.texture.is_empty() {
					push_tex(&mut tex_keys, decal.texture.to_string(), TextureUse::Color);
				}
			}
			if let Some(variant) = scene.materials.variant(part.material, &part.material_variant) {
				if let Some(uri) = &variant.color_map {
					push_tex(&mut tex_keys, texels::material_key(uri), TextureUse::Color);
				}
				for (opt, usage) in [
					(&variant.normal_map, TextureUse::Normal),
					(&variant.metalness_map, TextureUse::Scalar),
					(&variant.roughness_map, TextureUse::Scalar),
					(&variant.emissive_mask, TextureUse::Color),
				] {
					if let Some(uri) = opt {
						push_tex(&mut tex_keys, uri.to_string(), usage);
					}
				}
			}
		}
		for emitter in &scene.particles {
			if let Some(uri) = emitter.texture.clone() {
				push_tex(&mut tex_keys, uri, TextureUse::Color);
			}
			let (detail, warp) = emitter.layer_textures();
			if let Some(uri) = detail {
				push_tex(&mut tex_keys, uri.to_string(), TextureUse::Color);
			}
			if let Some(uri) = warp {
				push_tex(&mut tex_keys, uri.to_string(), TextureUse::Data);
			}
		}
		for beam in &scene.beams {
			if let Some(uri) = &beam.texture {
				push_tex(&mut tex_keys, uri.to_string(), TextureUse::Color);
			}
		}
		for trail in &scene.trails {
			if let Some(uri) = &trail.texture {
				push_tex(&mut tex_keys, uri.to_string(), TextureUse::Color);
			}
		}

		let mut tex_list: Vec<(String, TextureUse)> = tex_keys.into_iter().collect();
		tex_list.truncate(MAX_PREWARMED_TEXTURES);
		let opened_textures: HashMap<(String, TextureUse), GpuTexture> = tex_list
			.par_iter()
			.filter_map(|(uri, usage)| {
				let tex = texture_files::open_prewarmed_remote(uri, *usage, supports_bc, config)?;
				Some(((super::content_key(uri), *usage), tex))
			})
			.collect();

		// 6. Warm PART_KEYS interning table for the boot scene.
		let _ = super::prepared::key(scene, 1.0, scene.environment.global_shadows && super::light_grid_enabled());

		// 7. Build CPU LightGrid state (skipped on wake when key matches).
		let keep_detail = !light_grid_no_detail();
		let mut light_grid = if scene.environment.global_shadows && super::light_grid_enabled() {
			let drawn: Vec<Option<(Vec3, Vec3)>> = scene
				.parts
				.iter()
				.map(|part| part_drawn_bounds(part, &decoded_meshes))
				.collect();
			let bounds = scene.framing_bounds_drawn(&drawn);
			let sun = super::grid_sun_for(scene, views, bounds);
			let light_box = super::light_box::first(scene, views, bounds, None);
			let key = lightgrid::key(scene, sun, light_box);
			lightgrid::build_in(scene, None, keep_detail, sun, light_box).map(|state| (key, state))
		} else {
			None
		};

		// 8. Build CPU Environment (sky decode + mip chain + atmosphere + specular prefilter).
		let mut prewarmed_env = build_prewarmed_environment(scene, assets, supports_bc, compress);

		// 9. Repack parallel-built payloads onto the calling thread so Rayon / `inner_pool` worker
		// allocator pages are not pinned while parked.
		let decoded_meshes = if compact {
			repack_meshes(decoded_meshes)
		} else {
			decoded_meshes
		};
		let parsed_packs = if compact {
			repack_packs(parsed_packs)
		} else {
			parsed_packs
		};
		let opened_textures = if compact {
			repack_textures(opened_textures)
		} else {
			opened_textures
		};
		if compact && let Some((ek, e)) = prewarmed_env.take() {
			prewarmed_env = Some((ek.as_str().to_owned(), repack_environment(e)));
		}
		if compact && let Some((_, state)) = light_grid.as_mut() {
			let mut values = Vec::with_capacity(state.values.len());
			values.extend_from_slice(&state.values);
			state.values = values;
			if let Some(sun) = state.sun.take() {
				let mut copied = Vec::with_capacity(sun.len());
				copied.extend_from_slice(&sun);
				state.sun = Some(copied);
			}
		}

		let stats = CpuPrewarmStats {
			meshes: decoded_meshes.len(),
			packs: parsed_packs.len(),
			textures: opened_textures.len(),
			has_light_grid: light_grid.is_some(),
			has_environment: prewarmed_env.is_some(),
			build_ms: start.elapsed().as_secs_f64() * 1000.0,
		};
		Self {
			supports_bc,
			wang_index,
			packs: Mutex::new(parsed_packs),
			textures: Mutex::new(opened_textures),
			meshes: Mutex::new(decoded_meshes),
			light_grid: Mutex::new(light_grid),
			environment: Mutex::new(prewarmed_env),
			stats,
		}
	}

	#[doc(hidden)]
	pub fn take_mesh(&self, key: &str) -> Option<PrewarmedMesh> {
		self.meshes.lock().remove(key).map(|stored| PrewarmedMesh {
			cpu: stored.data.into_cpu(),
			hollow: stored.hollow,
			shadow_clusters: stored.shadow_clusters,
			decal_faces: stored.decal_faces,
			vertex_alpha: stored.vertex_alpha,
			lod0_distinct: stored.lod0_distinct,
		})
	}

	#[doc(hidden)]
	pub fn take_light_grid(&self, key: &[u8]) -> Option<lightgrid::GridState> {
		let mut guard = self.light_grid.lock();
		if guard.as_ref().is_some_and(|(k, _)| k.as_slice() == key) {
			guard.take().map(|(_, state)| state)
		} else {
			None
		}
	}

	#[doc(hidden)]
	pub fn take_environment(&self, key: &str) -> Option<PrewarmedEnvironment> {
		let mut guard = self.environment.lock();
		if guard.as_ref().is_some_and(|(k, _)| k == key) {
			guard.take().map(|(_, env)| env)
		} else {
			None
		}
	}
}

fn copy_vec<T: Copy>(src: &[T]) -> Vec<T> {
	let mut dst = Vec::with_capacity(src.len());
	dst.extend_from_slice(src);
	dst
}

fn repack_meshes(decoded: HashMap<String, StoredPrewarmedMesh>) -> HashMap<String, StoredPrewarmedMesh> {
	let mut packed = HashMap::with_capacity(decoded.len());
	for (k, pm) in decoded {
		let k2 = k.as_str().to_owned();
		let data = match pm.data {
			PrewarmedMeshData::Raw(cpu) => PrewarmedMeshData::Raw(CpuMesh {
				vertices: copy_vec(&cpu.vertices),
				indices: copy_vec(&cpu.indices),
				lods: cpu.lods.to_vec(),
				bounds: cpu.bounds,
				high_quality: cpu.high_quality,
			}),
			PrewarmedMeshData::Compressed {
				vertex_count,
				vertices_zstd,
				index_count,
				indices_zstd,
				lods,
				bounds,
				high_quality,
			} => PrewarmedMeshData::Compressed {
				vertex_count,
				vertices_zstd: copy_vec(&vertices_zstd),
				index_count,
				indices_zstd: copy_vec(&indices_zstd),
				lods: lods.to_vec(),
				bounds,
				high_quality,
			},
		};
		let shadow_clusters: Arc<[(Vec3, Vec3)]> = Arc::from(&*pm.shadow_clusters);
		let decal_faces = pm.decal_faces.map(|d| {
			Arc::new(DecalFaces {
				normal: std::array::from_fn(|j| Arc::from(&*d.normal[j])),
				code: std::array::from_fn(|j| Arc::from(&*d.code[j])),
			})
		});
		packed.insert(
			k2,
			StoredPrewarmedMesh {
				data,
				hollow: pm.hollow,
				shadow_clusters,
				decal_faces,
				vertex_alpha: pm.vertex_alpha,
				lod0_distinct: pm.lod0_distinct,
			},
		);
	}
	packed
}

fn repack_packs(parsed: HashMap<String, TexturePack>) -> HashMap<String, TexturePack> {
	let mut packed = HashMap::with_capacity(parsed.len());
	for (k, p) in parsed {
		let copy_opt = |opt: Option<String>| opt.map(|s| s.as_str().to_owned());
		packed.insert(
			k.as_str().to_owned(),
			TexturePack {
				color: copy_opt(p.color),
				normal: copy_opt(p.normal),
				metalness: copy_opt(p.metalness),
				roughness: copy_opt(p.roughness),
				emissive: copy_opt(p.emissive),
				alpha_mode: p.alpha_mode,
				tiling: p.tiling,
				usage: p.usage,
				proof: match p.proof {
					super::resources::StampProof::Proven(s) => super::resources::StampProof::Proven(s.as_str().to_owned()),
					other => other,
				},
			},
		);
	}
	packed
}

fn repack_textures(opened: HashMap<(String, TextureUse), GpuTexture>) -> HashMap<(String, TextureUse), GpuTexture> {
	let mut packed = HashMap::with_capacity(opened.len());
	for ((k, usage), mut tex) in opened {
		tex.repack_strings();
		packed.insert((k.as_str().to_owned(), usage), tex);
	}
	packed
}

fn repack_environment(e: PrewarmedEnvironment) -> PrewarmedEnvironment {
	let copy_spec = |lvls: Vec<(u32, PrewarmedHalves)>| -> Vec<(u32, PrewarmedHalves)> {
		lvls.into_iter().map(|(s, v)| (s, v.repack())).collect()
	};
	let copy_vvv = |vvv: Vec<Vec<Vec<u8>>>| -> Vec<Vec<Vec<u8>>> {
		vvv.into_iter().map(|vv| vv.into_iter().map(|v| copy_vec(&v)).collect()).collect()
	};
	let copy_comp = |vvv: Vec<Vec<(usize, Vec<u8>)>>| -> Vec<Vec<(usize, Vec<u8>)>> {
		vvv.into_iter().map(|face| face.into_iter().map(|(len, bytes)| (len, copy_vec(&bytes))).collect()).collect()
	};
	let images = e.images.map(|im| match im {
		PrewarmedSkyImages::Blocks { blocks, size, seamless } => PrewarmedSkyImages::Blocks { blocks: copy_vvv(blocks), size, seamless },
		PrewarmedSkyImages::CompressedBlocks { blocks, size, seamless } => PrewarmedSkyImages::CompressedBlocks { blocks: copy_comp(blocks), size, seamless },
		PrewarmedSkyImages::Rgba { levels, width, height, seamless } => PrewarmedSkyImages::Rgba { levels: copy_vvv(levels), width, height, seamless },
		PrewarmedSkyImages::CompressedRgba { levels, width, height, seamless } => PrewarmedSkyImages::CompressedRgba {
			levels: copy_comp(levels),
			width,
			height,
			seamless,
		},
	});
	PrewarmedEnvironment {
		sky_size: e.sky_size,
		sky_halves: e.sky_halves.repack(),
		specular_size: e.specular_size,
		specular_levels: copy_spec(e.specular_levels),
		faded: e.faded.map(|(s, lvls)| (s, copy_spec(lvls))),
		images,
		rotation: e.rotation,
		tint: e.tint,
		atmosphere: e.atmosphere,
		cube: e.cube,
		haze: e.haze,
	}
}

fn finish_cpu_mesh(cpu: CpuMesh, compute_lod0_pos: bool, compress: bool) -> StoredPrewarmedMesh {
	let hollow = cpu.hollow();
	let shadow_clusters = cpu.shadow_clusters();
	let decal_faces = DecalFaces::of(&cpu);
	let vertex_alpha = cpu.vertices.iter().any(|vertex| vertex.color[3] < 255);
	let lod0_distinct = if compute_lod0_pos { super::lod0_distinct_positions(&cpu) } else { 0 };
	let data = if compress {
		let vertices_zstd = if cpu.vertices.is_empty() {
			Vec::new()
		} else {
			zstd::bulk::compress(bytemuck::cast_slice(&cpu.vertices), 3).unwrap_or_default()
		};
		let indices_zstd = if cpu.indices.is_empty() {
			Vec::new()
		} else {
			zstd::bulk::compress(bytemuck::cast_slice(&cpu.indices), 3).unwrap_or_default()
		};
		if (cpu.vertices.is_empty() || !vertices_zstd.is_empty()) && (cpu.indices.is_empty() || !indices_zstd.is_empty()) {
			PrewarmedMeshData::Compressed {
				vertex_count: cpu.vertices.len(),
				vertices_zstd,
				index_count: cpu.indices.len(),
				indices_zstd,
				lods: cpu.lods,
				bounds: cpu.bounds,
				high_quality: cpu.high_quality,
			}
		} else {
			PrewarmedMeshData::Raw(cpu)
		}
	} else {
		PrewarmedMeshData::Raw(cpu)
	};
	StoredPrewarmedMesh {
		data,
		hollow,
		shadow_clusters,
		decal_faces,
		vertex_alpha,
		lod0_distinct,
	}
}

fn decode_remote_mesh(assets: &r_object_assets::Assets, uri: &str, compress: bool) -> Option<(String, StoredPrewarmedMesh)> {
	let (source, variant) = MeshVariant::source(uri).ok()?;
	let fetched = assets.fetch(source).ok()?;
	let mesh = r_object_mesh::decode_mesh(&fetched.bytes).ok()?;
	let cpu = variant.geometry(mesh);
	let key = format!("mesh:{}", super::content_key(uri));
	Some((key, finish_cpu_mesh(cpu, true, compress)))
}

fn decode_union(key: &str, data: &[u8], smoothing: f32, compress: bool) -> Option<(String, StoredPrewarmedMesh)> {
	let mut mesh = r_object_mesh::decode_union(data).ok()?;
	mesh.smooth(smoothing);
	let cpu = geometry::from_mesh(&mesh);
	Some((key.to_string(), finish_cpu_mesh(cpu, false, compress)))
}

fn part_drawn_bounds(part: &crate::scene::Part, meshes: &HashMap<String, StoredPrewarmedMesh>) -> Option<(Vec3, Vec3)> {
	match &part.geometry {
		Geometry::MeshPart { mesh, initial_size, .. } => {
			let key = format!("mesh:{}", super::content_key(mesh));
			let pm = meshes.get(&key)?;
			let reference = Vec3::select(initial_size.cmpgt(Vec3::splat(super::MESH_FLAT_EXTENT)), *initial_size, Vec3::ONE);
			let local = glam::Affine3A::from_scale(part.size / reference);
			Some(super::transformed_bounds(&local, pm.data.bounds()))
		}
		Geometry::Union { asset, mesh_data, initial_size, smoothing, .. } => {
			let key = match (mesh_data, asset.as_deref()) {
				(Some(data), _) => format!("union-data:{:016x}", super::fnv1a(data)),
				(None, Some(uri)) => format!("union:{}", super::content_key(uri)),
				(None, None) => return None,
			};
			let key = super::smoothed_key(key, *smoothing);
			let pm = meshes.get(&key)?;
			let (min, max) = pm.data.bounds();
			let extent = (max - min).max(Vec3::splat(1e-6));
			let reference = if initial_size.min_element() > 1e-6 { *initial_size } else { extent };
			let center = (min + max) * 0.5;
			let local = glam::Affine3A::from_scale(part.size / reference) * glam::Affine3A::from_translation(-center);
			Some(super::transformed_bounds(&local, pm.data.bounds()))
		}
		_ => None,
	}
}

fn build_prewarmed_environment(scene: &Scene, assets: &r_object_assets::Assets, supports_bc: bool, compress: bool) -> Option<(String, PrewarmedEnvironment)> {
	let sky = scene.environment.sky.clone().unwrap_or_default();
	if sky.skybox.iter().any(|uri| super::names_local_file(uri)) {
		return None;
	}
	let snaps: [Option<(std::path::PathBuf, r_object_assets::FileSnapshot)>; 6] = Default::default();
	let (_sky_key, key, tint, surface_tint, atmosphere, glare_light, glare_tint) = super::environment_cache_key(scene, &snaps);
	let lighting = &scene.environment;
	let built = super::inner_pool().install(|| -> Option<PrewarmedEnvironment> {
		let faces_res: Vec<anyhow::Result<super::SkyFaceImages>> = sky.skybox.par_iter().map(|uri| super::decode_sky_face(assets, uri, None)).collect();
		if !faces_res.iter().all(Result::is_ok) {
			return None;
		}
		let mut cubes = Vec::with_capacity(6);
		let mut lights = Vec::with_capacity(6);
		let mut sizes = Vec::with_capacity(6);
		let mut blocks = Vec::with_capacity(6);
		let mut below = Vec::with_capacity(6);
		for face in faces_res.into_iter().flatten() {
			cubes.push(face.radiance);
			lights.push(face.light);
			sizes.push((face.width, face.height));
			blocks.push(face.blocks);
			below.push(face.below);
		}
		let faces: [environment::SkyFace; 6] = cubes.try_into().ok()?;
		let lights: [environment::SkyFace; 6] = lights.try_into().ok()?;
		let size = sizes[0].0;
		let square = sizes.iter().all(|(w, h)| *w == size && *h == size);
		let seamless = sky.skybox == crate::scene::environment::Sky::default().skybox;
		let levels = blocks.first().and_then(|first| first.as_ref()).map(Vec::len);
		let sky_images = if square && supports_bc && levels.is_some() && blocks.iter().all(|face| face.as_ref().map(Vec::len) == levels) {
			let blocks: Vec<Vec<Vec<u8>>> = blocks.into_iter().flatten().collect();
			if compress {
				let compressed: Vec<Vec<(usize, Vec<u8>)>> = blocks
					.par_iter()
					.map(|face| face.iter().map(|level| (level.len(), zstd::bulk::compress(level, 3).expect("prewarm sky blocks zstd"))).collect())
					.collect();
				Some(PrewarmedSkyImages::CompressedBlocks { blocks: compressed, size, seamless })
			} else {
				Some(PrewarmedSkyImages::Blocks { blocks, size, seamless })
			}
		} else {
			let width = sizes.iter().map(|(w, _)| *w).max().unwrap_or(1);
			let height = sizes.iter().map(|(_, h)| *h).max().unwrap_or(1);
			let resampled: Vec<std::borrow::Cow<'_, [u8]>> = faces.iter().map(|face| super::stretched_texels(face, width, height)).collect();
			let texels: Vec<&[u8]> = resampled.iter().map(std::borrow::Cow::as_ref).collect();
			let (out_w, out_h, mips) = super::sky_texel_levels(&texels, below, &sizes, width, height);
			if compress {
				let compressed: Vec<Vec<(usize, Vec<u8>)>> = mips
					.par_iter()
					.map(|face| face.iter().map(|level| (level.len(), zstd::bulk::compress(level, 3).expect("prewarm sky rgba zstd"))).collect())
					.collect();
				Some(PrewarmedSkyImages::CompressedRgba { levels: compressed, width: out_w, height: out_h, seamless })
			} else {
				Some(PrewarmedSkyImages::Rgba { levels: mips, width: out_w, height: out_h, seamless })
			}
		};
		let cube = environment::sky_cube(&faces, SKY_CUBE_TEXELS, sky.skybox_orientation);
		let light = environment::sky_cube(&lights, SKY_LIGHT_TEXELS, sky.skybox_orientation);
		let upright = (sky.skybox_orientation != Vec3::ZERO).then(|| (environment::sky_cube(&faces, SKY_CUBE_TEXELS, Vec3::ZERO), environment::sky_cube(&lights, SKY_LIGHT_TEXELS, Vec3::ZERO)));

		fn tinted(cube: &CubeImage, tint: Option<(Vec3, Vec3)>) -> std::borrow::Cow<'_, CubeImage> {
			match tint {
				Some(tint) => std::borrow::Cow::Owned(cube.tinted(tint)),
				None => std::borrow::Cow::Borrowed(cube),
			}
		}
		let light_ref = upright.as_ref().map_or(&light, |(_, light)| light);
		let ambient_cube = |tint: Option<(Vec3, Vec3)>| match tint {
			Some(tint) => light_ref.tinted_by_halves(tint).ambient_cube(),
			None => light_ref.ambient_cube(),
		};
		let ambient = ambient_cube(surface_tint);
		// the sky drawn has a tint of its own (environment::SURFACE_TINT)
		let drawn_sky = tinted(&cube, tint);
		let cube_tinted = tinted(&cube, surface_tint);
		let cube_ref = cube_tinted.as_ref();
		let upright_tinted = upright.as_ref().map(|(u, _)| tinted(u, surface_tint));
		let hazed = atmosphere.map(|atm| environment::AtmosphereSky::new(&atm, ambient, glare_light, lighting.brightness, glare_tint));
		let mirrored = tint.map(|tint| cube.mirrored(tint));
		let mirrored = mirrored.as_ref().unwrap_or(cube_ref);
		let shown = hazed.as_ref().map(|h| environment::atmosphere_cube(mirrored, h));
		let drawn = match (tint, atmosphere) {
			(Some(_), Some(atm)) => Some(environment::AtmosphereSky::new(&atm, ambient_cube(None), glare_light, lighting.brightness, glare_tint)),
			_ => None,
		};
		let drawn_cube = drawn.as_ref().map(|d| environment::atmosphere_cube(&drawn_sky, d));
		let haze = hazed.as_ref().zip(drawn.as_ref()).map(|(h, d)| (h.light_over(d), *h));
		let drawn_params = drawn.as_ref().or(hazed.as_ref()).map(environment::AtmosphereSky::shader_params);
		let reflected = shown.as_ref().unwrap_or(mirrored);
		let faded_cube = upright_tinted.as_deref().or(tint.map(|_| cube_ref)).map(|drawn| match &hazed {
			Some(h) => environment::atmosphere_cube(drawn, h),
			None => drawn.clone(),
		});
		let drawn_final = drawn_cube.as_ref().unwrap_or(if tint.is_some() { &drawn_sky } else { reflected });

		let sky_halves = PrewarmedHalves::from_raw(super::cube_to_halves(drawn_final, None), compress);
		let haze_sky = haze.as_ref().map(|(_, h)| h);
		let (specular_size, specular_raw) = super::build_specular_chain(reflected, haze_sky, 6);
		let specular_levels = specular_raw.into_iter().map(|(s, v)| (s, PrewarmedHalves::from_raw(v, compress))).collect();
		let faded = faded_cube.as_ref().map(|f| {
			let (s, lvls) = super::build_specular_chain(f, haze_sky, 6);
			(s, lvls.into_iter().map(|(sz, v)| (sz, PrewarmedHalves::from_raw(v, compress))).collect())
		});
		Some(PrewarmedEnvironment {
			sky_size: drawn_final.size,
			sky_halves,
			specular_size,
			specular_levels,
			faded,
			images: sky_images,
			rotation: environment::sky_rotation(sky.skybox_orientation),
			tint,
			atmosphere: drawn_params,
			cube: ambient,
			haze: haze.map(|(h, _)| h),
		})
	});
	built.map(|env| (key, env))
}

