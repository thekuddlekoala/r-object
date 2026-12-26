// The forward pass for parts: PBR shading with the sun (shadow-mapped), sky ambient (six colours) and
// specular (prefiltered cube), local lights, and Roblox's material shading models.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
// bindings 2 and 3, the sun's shadow map: shadow.wgsl
@group(0) @binding(4) var environment_map: texture_cube<f32>;
// the sky chain the Atmosphere's fog fades into (the skybox unturned by SkyboxOrientation)
@group(0) @binding(19) var faded_map: texture_cube<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var brdf_lut: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> lights: array<Light>;
// the opaque parts' depth (ForceField's contact glow; a 1x1 placeholder without ForceField)
@group(0) @binding(8) var scene_depth: texture_depth_2d;
@group(0) @binding(9) var organic_noise: texture_2d<f32>;
// Roblox's surface atlas (Studs, Inlet, ...): albedo (DXT1) and normal (DXT5nm) tiles
@group(0) @binding(10) var surface_albedo: texture_2d<f32>;
@group(0) @binding(11) var surface_normal: texture_2d<f32>;
// Studio's wang index (pre-2022 Wang-tiled materials)
@group(0) @binding(12) var wang_index: texture_2d<f32>;
// the pre-2022 materials' detail normal maps, x in red and y in green, a layer each (render::detail)
@group(0) @binding(23) var detail_maps: texture_2d_array<f32>;
// bindings 13, 14 and 20, the local lights' shadows and clusters: lights.wgsl
// binding 15, the light grid: shadow.wgsl
// the screen-space ambient occlusion of the opaque surfaces (render::ao; 1 x 1 white without)
@group(0) @binding(16) var ambient_occlusion: texture_2d<f32>;

// the share of the flat ambient and the sky's light that the ambient occlusion leaves a pixel: the square of what its texture holds
fn kept_light(pixel: vec2<f32>) -> f32 {
	let held = textureSampleLevel(ambient_occlusion, linear_sampler, pixel * frame.viewport.zw, 0.0).r;
	return held * held;
}

// the opaque scene (√x) before the transparent parts, single-sampled: what Glass shows through it
// (1 x 1 black without Glass)
@group(0) @binding(17) var scene_color: texture_2d<f32>;

// Glass's shading normal (its normal map in), n·v, the sky it reflects (the prefiltered sky at the
// sky specular's level, without its Fresnel, tinted by its colour), the sun's and local lights' glint,
// the sky's diffuse light on its surface, its sky specular, the share of the sky it reflects when opaque
// and its Reflectance's mirror image, left by shade_surface for fs_glass
var<private> glass_normal: vec3<f32>;
var<private> glass_facing: f32;
var<private> glass_sky: vec3<f32>;
var<private> glass_glint: vec3<f32>;
var<private> glass_sky_diffuse: vec3<f32>;
var<private> glass_specular: vec3<f32>;
var<private> glass_reflected: vec3<f32>;
var<private> glass_mirror: vec3<f32>;

// what of the open sky's specular the grid's share takes from 0 (lg-terms: 0.13 under a roof; Studio's own reading
// under the roof changed between capture sessions, lg-sky)
const LIGHT_GRID_SPECULAR_FLOOR: f32 = 0.12;

// What a surface reflects where the grid is closed: a room of its own, whatever the sky, with a bright patch overhead, two at eye
// height towards +Z and two wide ones towards -Z over a dark floor, blurred by the surface's roughness as the sky is.
// Fitted on the black Glass, Ice, SmoothPlastic, Plastic and Rubber balls and the white Metal one of a studio-automation recording in a
// closed black box (Studio 0.751, 3d-light/lane-indoor-reflection-materials), one room for all six, and checked on another of
// bigger balls elsewhere in the box (lane-indoor-reflection-night-ev4): the light within 5 % rms on the SmoothPlastic
// balls and 7 % on the Metal one. SmoothPlastic and Plastic took the blur of their own roughness as it is. Averaged over the half
// a face looks into, the room is 0.78 to 0.95 of the grey the face takes as diffuse light (LIGHT_GRID_SKY_CLOSED_XPOS and on). A metal shows
// CLOSED_ROOM_METAL of it, blurred CLOSED_ROOM_METAL_BLUR levels more.
const CLOSED_ROOM_METAL: f32 = 0.6;
const CLOSED_ROOM_METAL_BLUR: f32 = 0.66;

// A round patch of light, its mean cosine about `towards` `narrow`, as seen in the direction `r` once a blur of the mean cosine
// `spread` has widened it (the two multiply): a von Mises-Fisher lobe, 1 on average over all directions
fn closed_room_patch(r: vec3<f32>, spread: f32, towards: vec3<f32>, narrow: f32) -> f32 {
	let cosine = narrow * spread;
	let sharpness = cosine * (3.0 - cosine * cosine) / (1.0 - cosine * cosine);
	return 2.0 * sharpness / (1.0 - exp(-2.0 * sharpness)) * exp(sharpness * (dot(r, towards) - 1.0));
}

fn closed_room(r: vec3<f32>, sky_lod: f32, metalness: f32) -> vec3<f32> {
	let lod = sky_lod + CLOSED_ROOM_METAL_BLUR * metalness;
	// the mean cosine of the blur down to that level of the sky's chain (render::environment::prefilter_specular), 1 at level 0 to
	// 0.36 at 5, within 0.009
	let spread = 0.9849 + lod * (0.0357 + lod * (-0.0325 + lod * (-0.0060 + lod * 0.0012)));
	var room = vec3<f32>(0.0385, 0.0346, 0.0277) + vec3<f32>(0.0106, 0.0107, 0.0081) * (spread * r.y);
	room += vec3<f32>(0.0076, 0.0079, 0.0079) * closed_room_patch(r, spread, vec3<f32>(-0.0591, 0.9680, 0.2441), 0.919);
	room += vec3<f32>(0.0040, 0.0039, 0.0040) * closed_room_patch(r, spread, vec3<f32>(0.4848, 0.1862, 0.8546), 0.970);
	room += vec3<f32>(0.0029, 0.0027, 0.0028) * closed_room_patch(r, spread, vec3<f32>(-0.4548, 0.0372, 0.8898), 0.976);
	room += vec3<f32>(0.0142, 0.0141, 0.0138) * closed_room_patch(r, spread, vec3<f32>(0.4479, 0.1491, -0.8816), 0.744);
	room += vec3<f32>(0.0086, 0.0088, 0.0086) * closed_room_patch(r, spread, vec3<f32>(-0.3642, 0.1181, -0.9238), 0.872);
	room += vec3<f32>(0.0016, 0.0015, 0.0016) * closed_room_patch(r, spread, vec3<f32>(0.7823, -0.2971, 0.5475), 0.881);
	return room * mix(1.0, CLOSED_ROOM_METAL, metalness);
}
// LightingStyle Soft's ambient occlusion acts on all the light a surface shows, the sun's, the sky's reflection and Neon's glow with the ambient and
// sky light, where Realistic's takes the last two alone; and the more light there is, the less of it goes, channel by channel: of a light L
// where Realistic leaves the plain light `seen`, Soft leaves L seen^(1 - SOFT_OCCLUSION_LIGHT L^SOFT_OCCLUSION_POWER). Nearly all of the
// darkening on a dark surface, two thirds on a white one under an Ambient of 0.8. The two constants are fitted on four greys behind black bars that
// Studio drew under both styles, lit by a flat Ambient; that the sun and the reflection go with it was found on a block on a floor in fourteen
// lights, nothing fitted there (notes/render.md)
const SOFT_OCCLUSION_LIGHT: f32 = 0.298;
const SOFT_OCCLUSION_POWER: f32 = 0.609;
fn soft_occlusion(seen: f32, light: vec3<f32>) -> vec3<f32> {
	let share = vec3<f32>(1.0) - SOFT_OCCLUSION_LIGHT * pow(max(light, vec3<f32>(0.0)), vec3<f32>(SOFT_OCCLUSION_POWER));
	return pow(vec3<f32>(max(seen, 1e-4)), max(share, vec3<f32>(0.0)));
}

// @group(1) material bindings and `mat_*` helpers are prepended by `render::pipelines`
// (`mesh_bound.wgsl` for per-draw materials, `mesh_bindless.wgsl` for bindless GPU-driven draws).

const MAT_COLOR: u32 = 0u;
const MAT_NORMAL: u32 = 1u;
const MAT_METALNESS: u32 = 2u;
const MAT_ROUGHNESS: u32 = 3u;
const MAT_EMISSIVE: u32 = 4u;

struct VertexInput {
	@location(0) position: vec3<f32>,
	@location(1) normal: vec3<f32>,
	@location(2) uv: vec2<f32>,
	@location(3) tangent: vec4<f32>,
	@location(4) color: vec4<f32>,
}

struct VertexOutput {
	@builtin(position) clip: vec4<f32>,
	@location(0) world_position: vec3<f32>,
	@location(1) world_normal: vec3<f32>,
	@location(2) uv: vec2<f32>,
	@location(3) world_tangent: vec4<f32>,
	@location(4) color: vec4<f32>,
	@location(5) object_position: vec3<f32>,
	@location(6) object_normal: vec3<f32>,
	@location(7) @interpolate(flat) instance: u32,
	// Vertex lighting (the lowest shading's glint or a joint's light). The AO prepass
	// needs no lighting, so it uses this slot for camera-relative world position.
	@location(8) light_or_ao_position: vec3<f32>,
	// The world position inside what the triangle covers of the pixel, which local lights are measured from: a lit floor shows its two
	// triangles' shared edge in Roblox, up to 6 levels where the light changes fast (the scene board's crowds/lights-64 and lights-144).
	@location(9) @interpolate(perspective, centroid) covered_position: vec3<f32>,
}

// What a joint takes of the closed grid's grey per EnvironmentDiffuseScale (SHADING_JOINT; fixtures/joint-surfaces.luau
// "ambsky", "halfsky", "eastsky", "easthalfsky", "outdoorsky": half of it at 0.5, the same at 8 and 14.5 o'clock)
const JOINT_SKY_SHARE: f32 = 0.84;

// The sun's glint lit by vertex at the lowest shading (`sun_glint`): the part of it the surface's
// reflectance multiplies, per unit of radiance and of n·l. The microfacet model of the open literature: GGX of width
// α = r² (Walter et al. 2007) seen through Smith's masking in Schlick's form with k = (r + 1)² / 8 (Karis, "Real Shading
// in Unreal Engine 4", 2013), the roughness kept from 0 by ROUGHNESS_FLOOR.
fn direct_lobe(n_dot_h: f32, n_dot_l: f32, n_dot_v: f32, roughness: f32) -> f32 {
	let r = max(roughness, ROUGHNESS_FLOOR);
	let k = (r + 1.0) * (r + 1.0) / 8.0;
	return distribution_ggx(n_dot_h, r * r) * 0.25 / ((n_dot_l * (1.0 - k) + k) * (n_dot_v * (1.0 - k) + k));
}

// The highlight of the sun and of every local light, on every surface: GGX at a width of its own, r' = mix(HIGHLIGHT_LEAST, 1, r),
// masked by the mean of n·l and n·v, HIGHLIGHT_STRENGTH (1 + HIGHLIGHT_ROUGH r'⁴) times as strong (render::materials
// HIGHLIGHT_LEAST, where the recordings are named)
const HIGHLIGHT_LEAST: f32 = 0.0884;
const HIGHLIGHT_MASK: f32 = 0.145;
const HIGHLIGHT_STRENGTH: f32 = 1.128;
const HIGHLIGHT_ROUGH: f32 = 0.82;
fn highlight_lobe(n_dot_h: f32, n_dot_l: f32, n_dot_v: f32, roughness: f32) -> f32 {
	let r = mix(HIGHLIGHT_LEAST, 1.0, roughness);
	let alpha = r * r;
	let strength = HIGHLIGHT_STRENGTH * (1.0 + HIGHLIGHT_ROUGH * alpha * alpha);
	return strength * distribution_ggx(n_dot_h, alpha) * 0.25 / mix(HIGHLIGHT_MASK, 1.0, 0.5 * (n_dot_l + n_dot_v));
}

// The highlight on a SurfaceLight's own face, which its light reaches from straight behind (lights.wgsl `LightShare.behind`): as strong
// from everywhere, masked by v·h, the sine of half the angle of view (studio-automation 3d-light/lane-own-faces and -s1: black, grey
// and white plates of 0.3 to 6 studs under Brightness 0.5 to 4, seen 0 to 29 degrees from straight ahead, at EnvironmentSpecularScale
// 0 and 1). On SmoothPlastic; how it goes with the roughness was not recorded
const BEHIND_HIGHLIGHT: f32 = 0.2;
fn behind_lobe(v_dot_h: f32) -> f32 {
	return BEHIND_HIGHLIGHT / PI * 0.25 / mix(HIGHLIGHT_MASK, 1.0, v_dot_h);
}

// Schlick's rise, (1 - v·h)⁵
fn schlick_rise(v_dot_h: f32) -> f32 {
	let m = 1.0 - v_dot_h;
	let m2 = m * m;
	return m2 * m2 * m;
}

// The sun's direct specular on a dielectric at one point, as the lowest shading has it
fn sun_glint(n: vec3<f32>, v: vec3<f32>, roughness: f32, f0: f32) -> vec3<f32> {
	let l = frame.sun_direction.xyz;
	let n_dot_l = dot(n, l);
	if (n_dot_l <= 0.0) {
		return vec3<f32>(0.0);
	}
	let h = normalize(v + l);
	let v_dot_h = max(dot(v, h), 0.0);
	let f = f0 + (1.0 - f0) * schlick_rise(v_dot_h);
	return vec3<f32>(direct_lobe(max(dot(n, h), 0.0), n_dot_l, max(dot(n, v), 1e-4), clamp(roughness, 0.0, 1.0)) * f * n_dot_l) * frame.sun_color.rgb;
}

// The lowest shading lights by vertex (notes/render.md "Graphics quality levels": a client's floor shows no sun glare
// at levels 1-4 where small plates on it do, a plate 4 studs wide 0.95 of the glare lit per pixel at its middle and
// one 8 wide 0.92): the sun's glint at this vertex, unshadowed (the fragment takes the sun's shade at its own point),
// for parts that take that shading (`shading_tier`, frame.quality_shading bit 256); metals' share does not glint
// (a Metal plate in the glare 119 of 255 by vertex, 212 per pixel)
fn vertex_glint(world: vec3<f32>, normal: vec3<f32>, instance: Instance) -> vec3<f32> {
	if (frame.quality_shading.z > 1e8 || (u32(frame.quality_shading.w) & 256u) == 0u || instance.flags.x != SHADING_STANDARD) {
		return vec3<f32>(0.0);
	}
	if (shading_tier(world, instance).y < 0.5) {
		return vec3<f32>(0.0);
	}
	let v = normalize(frame.camera_position.xyz - world);
	return sun_glint(normal, v, instance.params.x, instance.specular.x) * (1.0 - saturate(instance.params.y));
}

// The light a Hinge's or Motor's pin and disc (render::Renderer::push_joints) take, by vertex, at a vertex's normal: the
// light a part's albedo takes, Ambient's (not OutdoorAmbient's), JOINT_SKY_SHARE of the closed grid's grey for the
// sky's, the sun's or the moon's by n·l, and by -n·l its back light without ColorShift_Top's tint; no specular, sky
// reflection, shadow, occlusion or local light (fixtures/joint-surfaces.luau in a 0.747 client). The pixel shows their
// colour as shown, √albedo, times it (SHADING_JOINT).
fn joint_light(normal: vec3<f32>) -> vec3<f32> {
	let towards = dot(normal, frame.sun_direction.xyz);
	let sun = (frame.sun_color.rgb * max(towards, 0.0) + frame.sun_untinted.rgb * sun_back_share(towards) + frame.color_shift_bottom.rgb * max(-towards, 0.0)) / PI;
	return frame.ambient.rgb + LIGHT_GRID_SKY_CLOSED * (JOINT_SKY_SHARE * frame.environment.x) + sun;
}

// The tube clips the edge fade. In line-widths and audit-adornments the fade spans one
// logical pixel along X and the squared inverse aspect along Y, in the projected normal.
// Cross the homogeneous centre and direction to keep the axis valid across the near plane.
fn line_opacity(pixel: vec2<f32>, instance: Instance) -> f32 {
	let center = frame.view_proj * instance.model[3];
	let axis = frame.view_proj * instance.model[2];
	let line = cross(center.xyw, axis.xyw);
	let ndc = pixel * frame.viewport.zw * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
	let ratio = frame.viewport.y * frame.viewport.z;
	let normal = line.xy * frame.viewport.zw * vec2<f32>(1.0, ratio * ratio);
	let distance_to_axis = abs(dot(line, vec3<f32>(ndc, 1.0))) / max(2.0 * frame.line_scale * length(normal), 1e-12);
	let edge = saturate(distance_to_axis - (instance.texture.x - 1.0) * 0.5);
	return 1.0 - pow(edge, 1.0 / 2.2);
}

fn vertex_output(input: VertexInput, instance_index: u32) -> VertexOutput {
	let instance = instances[instance_index];
	var world = instance.model * vec4<f32>(input.position, 1.0);
	if (instance.flags.x == SHADING_UNLIT && instance.texture.x > 0.0) {
		// a line, instance.texture.x pixels wide along its Z
		world = vec4<f32>(line_position(frame, instance, input.position), 1.0);
	}
	var output: VertexOutput;
	output.clip = frame.view_proj * world;
	output.world_position = world.xyz;
	output.covered_position = world.xyz;
	output.world_normal = normalize((instance.normal_matrix * vec4<f32>(input.normal, 0.0)).xyz);
	output.world_tangent = vec4<f32>(normalize((instance.model * vec4<f32>(input.tangent.xyz, 0.0)).xyz), input.tangent.w);
	output.uv = input.uv;
	output.color = input.color;
	output.object_position = input.position;
	output.object_normal = input.normal;
	output.instance = instance_index;
	output.light_or_ao_position = vertex_glint(world.xyz, output.world_normal, instance);
	if (instance.flags.x == SHADING_JOINT) {
		output.light_or_ao_position = joint_light(output.world_normal);
	}
	return output;
}

@vertex
fn vs_main(input: VertexInput, @builtin(instance_index) instance_index: u32) -> VertexOutput {
	var output = vertex_output(input, instance_index);
	// The underside of a ForceField resting on a floor shows through the field (audit-materials).
	// It draws after the floor and wins equal depth, but the two triangles can round apart on Metal.
	// Allow four f32 epsilons of view depth on the far face, at most 0.00003 studs.
	// Clip w is view depth: take only the normal's share along it so the allowance
	// vanishes edge on. Reversed Z puts the nearer face at the greater depth.
	if (instances[instance_index].flags.x == SHADING_FORCEFIELD && dot(output.world_normal, output.world_position - frame.camera_position.xyz) > 0.0) {
		let tie = min(4.0 / 8388608.0, 0.00003 / max(output.clip.w, 1.0));
		let facing = (frame.view_proj * vec4<f32>(output.world_normal, 0.0)).w;
		output.clip.z += output.clip.z * tie * max(facing, 0.0);
	}
	return output;
}

@vertex
fn vs_ao_prepass(input: VertexInput, @builtin(instance_index) instance_index: u32) -> VertexOutput {
	// Keep the main pass's clip position and all of surface_alpha's material coordinates.
	var output = vertex_output(input, instance_index);
	output.light_or_ao_position = output.world_position - frame.camera_position.xyz;
	return output;
}

// A posed skinned mesh's bind pose: the same vertex of its unposed copy (render::skinning)
struct BindInput {
	@location(5) position: vec3<f32>,
	@location(6) normal: vec3<f32>,
}

// A decal on a posed skinned mesh (TEX_DECAL_BIND): drawn on the posed surface, projected from where
// the bind pose puts it, on the faces whose bind-pose normal points most nearly the decal's way in
// the part, so it sticks to the surface as the bones move it (notes/render.md "Decals": skin-pose's
// posed character with a glow and blockUpperLeft as Front, Right, Left and Back decals, orange pixels'
// IoU 0.55 / 0.44 projected as posed, 0.52 / 0.49 from the bind pose on every face turned that way,
// 0.83 / 0.86 so)
@vertex
fn vs_decal_bind(input: VertexInput, bind: BindInput, @builtin(instance_index) instance_index: u32) -> VertexOutput {
	var output = vertex_output(input, instance_index);
	output.object_position = bind.position;
	output.object_normal = bind.normal;
	return output;
}

struct Surface {
	albedo: vec3<f32>,
	roughness: f32,
	metalness: f32,
	// dielectric F0 (instance.specular.x)
	f0: f32,
	// the specular's F0: the dielectric's mixed into the surface's own colour by the metalness
	specular_f0: vec3<f32>,
	// the share of the diffuse light a unit of Fresnel takes (EnvironmentSpecularScale times the fade)
	sky_share: f32,
	// how much of the albedo light that asks no half vector keeps (the lights' voxels, faces turned from the sun)
	diffuse_weight: vec3<f32>,
	// 1, or 0 where the lights give no specular (SHADING_ADORN)
	glossy: f32,
}

// Image-based lighting (notes/render.md "Sky", "Metals"; ibl-spheres, ibl-scale): the sky specular is
// its Fresnel times the prefiltered sky (whose levels lose what Studio's storage cuts,
// render::environment::stored), metalness and the sky specular both fading with the view depth
// (`specular_fade`), and the prefiltered sky's level for a roughness (ibl-spheres)
const SPECULAR_LOD_BIAS: f32 = 0.36;
const SPECULAR_LOD_SCALE: f32 = 4.5;
// the sky specular's Fresnel table is read 0.14 levels past the prefiltered level, at roughness
// (lod + 0.14) / 5 = 0.1 + 0.9 roughness
const SKY_FRESNEL_LOD_OFFSET: f32 = 0.14;
// What a dielectric mirrors of the sky by view angle, over the table's Fresnel (the scene board's Studio 0.751 recordings, dark
// SmoothPlastic faces the contact shading leaves alone; two halves of the scenes agree): less on a face seen at a low angle, by
// about 2 % at n·v 0.04 to 0.06, 0.9 % at 0.08, 0.3 % at 0.1 and up to 0.5 % at 0.14, and about 1 % more at 0.25 to 0.45. With this,
// the faces are within 0.3 % at 0.2 to 0.9. A 2022 Metal floor seen at a low angle fits without it, so metals don't get it. Still unsure:
// where the rise comes from. It doesn't follow the sun, and a ball mirroring the same part of the sky at a steeper angle lacks it.
fn sky_fresnel_by_angle(n_dot_v: f32) -> f32 {
	let rise = saturate((n_dot_v - 0.2) / 0.12) - saturate((n_dot_v - 0.4) / 0.1);
	return 1.0 - 0.3 * max(0.12 - n_dot_v, 0.0) + 0.011 * rise;
}
// The faint light a surface mirrors besides its sky, at every hour: F (sky + MIRROR_GLOW), F the share of the sky it mirrors
// (`sky_fresnel`) and the sky as render::environment::CubeImage::mirrored dims it. Measured on a white Metal and a black
// SmoothPlastic ball under a black skybox, recorded with our own automation tool (studio-automation,
// 3d-light/lane-sky-black-balls-*): the same at 0:00 and 12:00, and at ExposureCompensation 3 and 5. Face-on the metal shows 3 of
// 255 at 3 and 12.1 at 5, the plastic 1 and 3.8; with the glow r-object draws 3 and 11.9, 1 and 3, without it 1 and 3 on both. The
// recordings also have a part that is the same whatever F (1 of 255 at 3): r-object's surfaces show that much already, so none is
// added here.
// Still unsure:
// - On metal the glow changes with the angle more than F does: at 5 it is 3.8 of 255 too dark at the ball's edge and 2.4 too bright
//   half-way in.
// - The even part was seen with EnvironmentDiffuseScale at 1 only: whether it goes away at 0 wasn't tested.
// - The dimming's power: 2.012 fits the held-out metal 0.2 of 255 better than 2, too close to call.
// - The dimming was checked from 22 degrees under the horizon to 16 over it, under the default skybox only, and between 6:00 and 6:30
//   and 17:30 and 18:00 on one hour each (6:15 and 17:45).
const MIRROR_GLOW: f32 = 0.0009;

// The smoothest a surface shades in the direct light: what the open literature clamps a roughness to for the precision
// of the lobe's width squared (Filament's documentation)
const ROUGHNESS_FLOOR: f32 = 0.089;

// Material texture coordinates in studs (notes/materials.md "Mapping"). Every face counts from its
// top-left corner as seen from outside, u to the right and v down.
struct MaterialFrame {
	studs: vec2<f32>,
	// the material face (box faces in NormalId order, 6 the wedge's slope, 7 / 8 the corner wedge's)
	face: u32,
	// part-space directions of +u and of up the texture (-v) for normal mapping; zero: the vertex
	// tangent frame follows the uv already
	u_axis: vec3<f32>,
	up_axis: vec3<f32>,
}

// The box face (NormalId order) of a direction's dominant axis.
fn box_face(direction: vec3<f32>) -> u32 {
	let a = abs(direction);
	if (a.x >= a.y && a.x >= a.z) {
		return select(3u, 0u, direction.x > 0.0);
	}
	if (a.y >= a.z) {
		return select(4u, 1u, direction.y > 0.0);
	}
	return select(5u, 2u, direction.z > 0.0);
}

fn material_frame(input: VertexOutput, instance: Instance) -> MaterialFrame {
	let size = instance.size.xyz;
	var frame: MaterialFrame;
	let mode = instance.flags.w;
	if (mode == UV_PLANAR) {
		let code = min(u32(round(input.color.a * 255.0)), 8u);
		frame.face = code;
		let u_edge = MATERIAL_FACE_U[code] * size;
		let v_edge = MATERIAL_FACE_V[code] * size;
		frame.studs = input.uv * vec2<f32>(length(u_edge), length(v_edge));
		if ((instance.flags.y & TEX_ORGANIC) != 0u && code >= 6u) {
			// Organic slopes count v along the box axes: 0.99 (|y| + |z|) of the edge, not its length
			// (organic-slopes: 0.9897-0.9900 on four wedges, from the top edge)
			frame.studs.y = input.uv.y * ORGANIC_SLOPE_SCALE * dot(abs(v_edge), vec3<f32>(1.0));
		}
		return frame;
	}
	// a part-space point relative to the box centre (studs) and the face it projects onto
	var p: vec3<f32>;
	var face: u32;
	if (mode == UV_TERRAIN) {
		// Editing another cell can change the mesh bounds. Keep both the tile and its Organic noise in world space.
		p = input.world_position;
		face = box_face(input.world_normal);
	} else {
		p = (instance.part_inverse * vec4<f32>(input.world_position, 1.0)).xyz * size;
		let n = (instance.part_inverse * vec4<f32>(normalize(input.world_normal), 0.0)).xyz * size;
		face = box_face(n);
	}
	frame.face = face;
	let u_axis = MATERIAL_FACE_U[face];
	let v_axis = MATERIAL_FACE_V[face];
	// box faces count from their top-left corner, meshes from the face's centre (meshpart-relief:
	// R15's torso mesh at 4x and 1x, NCC 0.93-0.98 from the centre against -0.01 from the corner)
	let corner = select(0.5 * vec2<f32>(abs(dot(size, u_axis)), abs(dot(size, v_axis))), vec2<f32>(0.0), mode == UV_BOX || mode == UV_TERRAIN);
	frame.studs = vec2<f32>(dot(p, u_axis), dot(p, v_axis)) + corner;
	frame.u_axis = u_axis;
	frame.up_axis = -v_axis;
	return frame;
}

// The Organic pattern (notes/materials.md "Organic pattern"): Roblox's noise texture, read at 0.03
// noise uv per tile on MaterialVariants (per material on built-in ones), gives k; level
// i = floor(8 k) picks two copies of the maps, shifted by sin(3 i, 7 i) and sin(3 (i + 1), 7 (i + 1))
// tiles, cross-faded linearly by fract(8 k) (organic-variant).
struct OrganicLayers {
	on: bool,
	a: vec2<f32>,
	b: vec2<f32>,
	fade: f32,
	// derivatives of the unshifted coordinate (the shifts jump where the level changes)
	dx: vec2<f32>,
	dy: vec2<f32>,
}

// `uv` already carries the part's texture offset (instance.tiling.xy); the noise reads the face's own
// tiles, shifted by the part's noise offset (instance.tiling.zw; both random per part on built-in
// materials, none on MaterialVariants).
fn organic_layers(uv: vec2<f32>, tiles: vec2<f32>, instance: Instance, inst: u32) -> OrganicLayers {
	var layers: OrganicLayers;
	layers.dx = dpdx(uv);
	layers.dy = dpdy(uv);
	layers.on = (instance.flags.y & TEX_ORGANIC) != 0u;
	if (layers.on) {
		let k = mat_sample_organic(inst, tiles * instance.material.w + instance.tiling.zw);
		let level = k * ORGANIC_LEVELS;
		let i = floor(level);
		layers.fade = level - i;
		layers.a = uv + sin(vec2<f32>(3.0, 7.0) * i);
		layers.b = uv + sin(vec2<f32>(3.0, 7.0) * (i + 1.0));
	}
	return layers;
}

// A pre-2022 Wang-tiled material's texture coordinate: the texture is a 4 x 4 atlas of quarter-tile
// cells, and the wang index (128 x 128, wrapping) names the atlas cell of every quarter-tile cell of
// the surface: column in red, row in alpha, 0..3 stored as multiples of 64 (material-swatches:
// Brick 280 of 280 indices, Cobblestone 68 of 70; whole-frame NCC 0.83-0.97).
fn wang_uv(uv: vec2<f32>) -> vec2<f32> {
	let cells = uv * 4.0;
	let cell = floor(cells);
	let texel = vec2<i32>(cell - 128.0 * floor(cell / 128.0));
	let index = textureLoad(wang_index, texel, 0);
	let atlas = round(vec2<f32>(index.r, index.a) * (255.0 / 64.0));
	return (atlas + cells - cell) * 0.25;
}

// The LOD of a read of a map of `size` texels with the derivatives `dx`, `dy`: the pixel's footprint is the
// ellipse they span. A read along its long axis (anisotropic) takes its short axis' LOD, unless the long one
// is more than ANISOTROPY times it (the sampler's clamp; render::ANISOTROPY); an `isotropic` one (a
// MeshPart's or SpecialMesh's own texture, `own_texture`) the longer derivative's. The derivatives' own
// lengths are that ellipse's axes only where they stand square to each other, on surfaces turned away along
// the screen's axes (fixtures/oblique-textures.luau).
const ANISOTROPY: f32 = 8.0;
fn sampled_lod(size: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, isotropic: bool) -> f32 {
	let x = dx * size;
	let y = dy * size;
	let sum = dot(x, x) + dot(y, y);
	if (isotropic) {
		return 0.5 * log2(max(max(dot(x, x), dot(y, y)), 1e-16));
	}
	let area = abs(x.x * y.y - x.y * y.x);
	let long = sqrt(max(0.5 * (sum + sqrt(max(sum * sum - 4.0 * area * area, 0.0))), 1e-16));
	let short = max(area / long, 1e-8);
	return log2(max(long / min(long / short, ANISOTROPY), 1e-8));
}

// A client reads the textures on its parts with the graphics card's own filtering, trilinear and anisotropic, a quarter of a level
// finer than the level the card would pick. Six textured floors and cubes of the scene board seen at a slant (studio-automation
// sim-53d9d2c, grazing/texture-floor-*, texture-cube-*) differ from it in 107 pixels so, in 8,164, 995, 1,024 and 7,131 at a bias of
// -0.20, -0.23, -0.27 and -0.30, and in 14,000 with the two levels round the LOD mixed by hand, as they were. The sky's images,
// particles and beams are read without it (each far off with it); a MeshPart's own texture (`own_texture`) wasn't measured.
const LEVEL_BIAS: f32 = -0.25;

// A material map at a `uv` that runs on smoothly over the surface: the card takes the footprint itself.
fn smooth_mips(inst: u32, slot: u32, uv: vec2<f32>) -> vec4<f32> {
	return mat_sample_bias(inst, slot, uv, LEVEL_BIAS);
}

// What a footprint (`dx`, `dy`) is shortened by where a read has to be told it (WGSL's textureSampleGrad takes no bias): by
// LEVEL_BIAS, less as its LOD nears level 0, which the bias can't go below. On the same six scenes it leaves 2,919 pixels, most of
// them between levels 0 and 0.25.
fn footprint_scale(size: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> f32 {
	return exp2(-clamp(sampled_lod(size, dx, dy, false), 0.0, -LEVEL_BIAS));
}

// A material map at a `uv` that jumps (Organic shifts, Wang cells, pixelated and shadow reads), with the footprint of the one that
// doesn't.
fn studio_mips(inst: u32, slot: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
	let scale = footprint_scale(mat_size(inst, slot), dx, dy);
	return mat_sample_grad(inst, slot, uv, dx * scale, dy * scale);
}

// The two levels round the LOD, the upper weighted by its fraction (Instance.specular.z): each read at its whole LOD (gradients
// scaled to it, anisotropic filtering kept) and mixed by hand.
fn linear_mips(inst: u32, slot: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
	let lod = sampled_lod(mat_size(inst, slot), dx, dy, false);
	if (lod <= 0.0) {
		return mat_sample_grad(inst, slot, uv, dx, dy);
	}
	let level = floor(lod);
	let scale = exp2(level - lod);
	let lower = mat_sample_grad(inst, slot, uv, dx * scale, dy * scale);
	let upper = mat_sample_grad(inst, slot, uv, dx * scale * 2.0, dy * scale * 2.0);
	return mix(lower, upper, lod - level);
}

// A MeshPart's or SpecialMesh's own texture (TEX_ISOTROPIC) at `uv`: the sampler's own trilinear read, without
// anisotropy (fixtures/oblique-textures.luau as SpecialMeshes: 91.6 % of a client's pixels within 2 of 255 so,
// 69 % with the levels and weights material maps took then). Its colour map alone, so the other maps' reads carry none of it.
fn own_texture(inst: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
	return mat_sample_own(inst, uv, dx, dy);
}

// The texels an R6 head takes of its character's composited texture (render::R6_FACE, which names the recordings).
const R6_HEAD_TEXELS: vec2<f32> = vec2<f32>(116.0, 112.0);

// A face on a head (TEX_ALPHA_OVERLAY with no colour map of the part's own), at its finest level however small it is on the
// screen: a client keeps no smaller levels of a composited texture (render::composite `composite_texture_verified`). The scene
// board's crowd-ten (studio-automation sim-53d9d2c) reads 31.4 of 255 off (RMS over the faces) with the levels its distance asks
// for, 15.1 one finer and 4.5 three finer. An R6 face (TEX_DECAL_UV, `place` its image's place on the head) is first drawn into
// the head's texels, each blended with the skin, and read from those.
fn face_texel(inst: u32, uv: vec2<f32>, place: vec4<f32>, texels: bool) -> vec4<f32> {
	if (!texels) {
		return mat_sample_grad(inst, MAT_COLOR, uv, vec2<f32>(0.0), vec2<f32>(0.0));
	}
	let at = (uv - place.zw) / place.xy * R6_HEAD_TEXELS - 0.5;
	let low = floor(at);
	let f = at - low;
	let step = place.xy / R6_HEAD_TEXELS;
	var sum = vec4<f32>(0.0);
	for (var i = 0; i < 4; i++) {
		let corner = vec2<f32>(f32(i & 1), f32(i >> 1));
		let share = mix(1.0 - f, f, corner);
		let texel = studio_mips(inst, MAT_COLOR, (low + corner + 0.5) * step + place.zw, vec2<f32>(step.x, 0.0), vec2<f32>(0.0, step.y));
		sum += share.x * share.y * vec4<f32>(texel.rgb * texel.a, texel.a);
	}
	return vec4<f32>(sum.rgb / max(sum.a, 1e-4), sum.a);
}

// A material map at `uv` (through the Wang atlas on Wang-tiled materials), or its two Organic layers
// cross-faded, filtered with the gradients of the unshifted coordinate: the Organic shifts and the
// Wang cells jump.
fn material_texel(inst: u32, slot: u32, uv: vec2<f32>, layers: OrganicLayers, wang: bool) -> vec4<f32> {
	return mixed_texel(inst, slot, uv, layers, wang, false);
}

// One read of `mixed_texel`.
fn mips(inst: u32, slot: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, linear: bool) -> vec4<f32> {
	if (linear) {
		return linear_mips(inst, slot, uv, dx, dy);
	}
	return studio_mips(inst, slot, uv, dx, dy);
}

// `material_texel`, its levels mixed linearly where `linear` (`linear_mips`).
fn mixed_texel(inst: u32, slot: u32, uv: vec2<f32>, layers: OrganicLayers, wang: bool, linear: bool) -> vec4<f32> {
	if (!layers.on) {
		if (!wang && !linear && (instances[inst].flags.y & TEX_PIXELATED) == 0u) {
			return smooth_mips(inst, slot, uv);
		}
		// the Wang index is read only for a Wang-tiled material
		var at = uv;
		if (wang) {
			at = wang_uv(uv);
		}
		return mips(inst, slot, at, layers.dx, layers.dy, linear);
	}
	let a = mips(inst, slot, layers.a, layers.dx, layers.dy, linear);
	let b = mips(inst, slot, layers.b, layers.dx, layers.dy, linear);
	return mix(a, b, layers.fade);
}

// A detail normal map's slopes at `uv` (render::materials::DetailNormal): layer `layer` of `detail_maps`, the two levels
// round the LOD mixed linearly by its fraction. A client reads them so, not as it reads a material map (`smooth_mips`):
// fitted against Plastic's grain from 1.5 to 12 studs, the strength it takes is 0.41-0.50 so, and 0.37-0.74 through
// a material map's narrower blend (at 9 and 12 studs, LOD 3.2 and 3.6, where level 4 is all but flat; 0.37-4.3 through the
// GPU's own mix). Plastic's grain (layer 0, the install's file) without anisotropy, at the longer footprint's LOD, as a
// MeshPart's own texture (`own_texture`); the packs' with it, as material maps: a slab 45 degrees off at 8 studs,
// client / r-object in the finest band, Plastic 0.82-0.84 with anisotropy and 0.97-0.99 without, Slate 1.01 and 1.16,
// Concrete 1.03 and 1.18 (two sessions).
fn detail_slopes(inst: u32, uv: vec2<f32>, layer: i32, dx: vec2<f32>, dy: vec2<f32>) -> vec2<f32> {
	let size = vec2<f32>(textureDimensions(detail_maps).xy);
	let isotropic = layer == 0;
	let lod = max(sampled_lod(size, dx, dy, isotropic), 0.0);
	let level = floor(lod);
	var lower: vec2<f32>;
	var upper: vec2<f32>;
	if (isotropic) {
		lower = mat_sample_detail_iso(inst, uv, layer, level);
		upper = mat_sample_detail_iso(inst, uv, layer, level + 1.0);
	} else {
		let scale = select(exp2(level - lod), 1.0, lod <= 0.0);
		lower = mat_sample_detail_aniso(inst, uv, layer, dx * scale, dy * scale);
		upper = mat_sample_detail_aniso(inst, uv, layer, dx * scale * 2.0, dy * scale * 2.0);
	}
	return mix(lower, upper, lod - level) * 2.0 - 1.0;
}

// GGX of width α
fn distribution_ggx(n_dot_h: f32, alpha: f32) -> f32 {
	let a2 = alpha * alpha;
	let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
	return a2 / (PI * d * d);
}


// What is left of a surface's sky specular (x) and metalness (y) at its view depth (notes/render.md
// "Specular fade"): Studio fades both linearly to none, at 1 / frame.specular_fade.x and .y studs
// (render::materials SPECULAR_FADE; ibl-fade: spheres as large on screen from 10 to 1000 studs, a
// white metal 1.26 x its 150-stud reflection at 10 studs, 0.09 x at 1000; ibl-distance; ibl-fade's row
// 40 deep across a 100-degree view reads as 40 at its ends, 72 studs away). The direct specular does
// not fade (sa-sun: black spheres alike from 60 and 150 studs).
fn specular_fade(world_position: vec3<f32>) -> vec2<f32> {
	let depth = (frame.view_proj * vec4<f32>(world_position, 1.0)).w;
	return saturate(vec2<f32>(1.0) - depth * frame.specular_fade.xy) * frame.specular_fade.zw;
}

// The direct light, the sun's and local lights': the diffuse light Lambert's, (1 - m)(1 - s F) of the albedo; the
// specular D V F (`highlight_lobe`) with Schlick's F = F0 + (1 - F0)(1 - v·h)⁵, F0 = mix(0.04, albedo, m): one lobe for
// dielectrics and metals, m the metalness and s EnvironmentSpecularScale, both times the fade with the view depth.
// `wrap` raises the n·l both terms take (at most 1; a SurfaceLight's face, `local_lights`: its specular takes the
// size term as its diffuse does, notes/render.md "Local lights"), but not the one its masking goes by (`highlight_lobe`).
// With `bare` the same light on the surface with a black albedo comes beside it (`glint`: no diffuse, a
// metal's share rising from black; what Part.Reflectance and Glass keep on top of their mirror image,
// shade_surface).
// `behind` is a SurfaceLight on its own face (`behind_lobe`).
struct Lit {
	light: vec3<f32>,
	glint: vec3<f32>,
	// the channels a local light blacks out here (lights.wgsl `LightShare.blackout`); only `local_lights` sets it
	blackout: vec3<f32>,
}

fn direct_light(surface: Surface, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>, wrap: f32, bare: bool, behind: bool) -> Lit {
	var lit: Lit;
	lit.light = vec3<f32>(0.0);
	lit.glint = vec3<f32>(0.0);
	let diffuse_cos = min(dot(n, l) + wrap, 1.0);
	// no light (in the sun's shadow, outside a cone): its terms times 0
	if (diffuse_cos <= 0.0 || all(radiance == vec3<f32>(0.0))) {
		return lit;
	}
	let between = v + l;
	let h = between / max(length(between), 1e-4);
	let v_dot_h = max(dot(v, h), 0.0);
	let rise = schlick_rise(v_dot_h);
	let f = surface.specular_f0 + (vec3<f32>(1.0) - surface.specular_f0) * rise;
	let diffuse = (1.0 - surface.metalness) * (vec3<f32>(1.0) - surface.sky_share * f) * surface.albedo / PI * diffuse_cos;
	var lobe = 0.0;
	if (behind) {
		lobe = behind_lobe(v_dot_h) * diffuse_cos;
	} else {
		lobe = highlight_lobe(max(dot(n, h), 0.0), max(dot(n, l), 0.0), max(dot(n, v), 1e-4), surface.roughness) * diffuse_cos;
	}
	lit.light = (diffuse + lobe * f * surface.glossy) * radiance;
	if (bare) {
		let bare_f0 = surface.f0 * (1.0 - surface.metalness);
		lit.glint = (lobe * (bare_f0 + (1.0 - bare_f0) * rise)) * radiance;
	}
	return lit;
}

// What one light adds at a surface point, into the light's own share (`sum`: its light, and with `bare` its
// glint, `direct_light`) and the far surfaces' voxels (`voxels`); nothing at all beyond its Range and its
// voxels' reach (lights.wgsl `local_light_share`)
fn local_light(index: u32, surface: Surface, world_position: vec3<f32>, n: vec3<f32>, v: vec3<f32>, geometric_normal: vec3<f32>, far: f32, distant: f32, read_at: vec3<f32>, bare: bool, sum: ptr<function, Lit>, voxels: ptr<function, vec3<f32>>) {
	let share = local_light_share(index, world_position, geometric_normal, far, distant, read_at);
	*voxels += share.voxels;
	let lit = direct_light(surface, n, v, share.l, share.radiance, share.wrap, bare, share.behind);
	(*sum).light += lit.light;
	(*sum).glint += lit.glint;
	(*sum).blackout = max((*sum).blackout, share.blackout);
}

// How much of the lights' voxels a surface takes of its albedo. Under LightingStyle Soft all of it, a metal too (common.wgsl
// VOXEL_LIGHT_SURFACES_SOFT; the scene board's red Metal ball beside a PointLight, technology/Compatibility-*, takes 1.01 to
// 1.03 times that on its sides). Else, for the far surfaces, its diffuse's share and a metal's metalness, so a metal takes them
// as a surface of its colour that is not metal does (not measured on a metal)
fn surface_voxel_weight(surface: Surface) -> vec3<f32> {
	return select(surface.diffuse_weight + surface.metalness, vec3<f32>(1.0), soft_style());
}

// The local lights' light on a surface, and with `bare` their glint (`direct_light`: the lights' voxels give a
// black albedo nothing)
fn local_lights(surface: Surface, world_position: vec3<f32>, n: vec3<f32>, v: vec3<f32>, geometric_normal: vec3<f32>, pixel: vec2<f32>, bare: bool) -> Lit {
	var sum: Lit;
	sum.light = vec3<f32>(0.0);
	sum.glint = vec3<f32>(0.0);
	sum.blackout = vec3<f32>(0.0);
	// a view with no local light: nothing, without the reach, the cluster and the voxels (no field is baked
	// without lights, and the lights' own voxels are none)
	if (frame.counts.x == 0u) {
		return sum;
	}
	// far from the camera the lights' voxels light surfaces instead, read 6 studs out along the
	// geometric normal whichever way the surface faces, no shadows, the diffuse alone (light-far: walls
	// and a ball lit by PointLights of Range 8-60 1,000-2,400 studs off, rms 0.015 of full strength;
	// SurfaceLights from their face's nearest point), taking over linearly from 580 to 600 studs from
	// the camera (light-far switch, straddle: halfway at 590 whatever the light's own distance). A
	// light placed with a playback never gets there (light-latency: a wall 1,000 studs off stays dark
	// 0.1-4 s after its light is placed, while particles near the camera take theirs at once; the
	// benchmark's sky dome as drawn with no light). Under LightingStyle Soft (frame.counts.w 1) every
	// surface takes them the same way, whatever its distance (fixtures/lighting-style.luau: the engine's
	// frames of Point-, Spot- and SurfaceLights over floors, walls and a ball 40 studs from the camera,
	// with Shadows or not, 89-98 % of the lit pixels within 2 of 255 and 99.8-100 % within 8 where
	// nothing stands near the light; no shadow maps, no n·l, no specular). A metal takes them as a surface of its colour
	// that is not metal does (`surface_voxel_weight`)
	let reach = local_light_reach(world_position);
	let far = reach.x;
	let distant = reach.y;
	let read_at = world_position + geometric_normal * 6.0;
	// from the voxels, short of the far surfaces' distance (where a light placed with a playback still
	// counts in full), the view's baked field holds them all in one sample (render::voxel_field;
	// voxel_read.wgsl) where it holds the point; the lights' own voxels below otherwise
	if (lights_from_voxels() && far <= 0.0) {
		let field = voxel_field_light(read_at);
		if (field.w > 0.0) {
			sum.light = surface_voxel_weight(surface) * surface.albedo * field.rgb * select(VOXEL_LIGHT_SURFACES, VOXEL_LIGHT_SURFACES_SOFT, soft_style());
			return sum;
		}
	}
	var voxels = vec3<f32>(0.0);
	// the cluster's lights, lowest first: the view's own order; a view without clusters walks every
	// light the same way (one copy of the light's code in the shader)
	let count = frame.counts.x;
	let clustered = frame.light_clusters.w > 0.0;
	let words = select((count + 31u) / 32u, u32(frame.light_clusters.w), clustered);
	let first = select(0u, light_cluster(world_position, pixel) * words, clustered);
	for (var word = 0u; word < words; word++) {
		let left = count - word * 32u;
		var bits = select(select(0xffffffffu, (1u << left) - 1u, left < 32u), light_clusters[first + word], clustered);
		while (bits != 0u) {
			let i = word * 32u + firstTrailingBit(bits);
			bits &= bits - 1u;
			local_light(i, surface, world_position, n, v, geometric_normal, far, distant, read_at, bare, &sum, &voxels);
		}
	}
	sum.light = sum.light * (1.0 - far) + surface_voxel_weight(surface) * surface.albedo * voxels * (select(VOXEL_LIGHT_SURFACES, VOXEL_LIGHT_SURFACES_SOFT, soft_style()) * select(far, 1.0, lights_from_voxels()));
	sum.glint = sum.glint * (1.0 - far);
	return sum;
}

// ForceField (notes/render.md "ForceField"): unlit, radiance `radiance` · c² (albedo is c²), blended
// like other transparency in Roblox's gamma-2 space with an alpha of (1 - Transparency) times a glow,
// capped at 1. The squared rim falls to the interior opacity of 0.05 by n·v 0.39. Using the
// contact curve for it made the sides of ForceField-Cylinder-t0 and ForceField-Block-t0 too
// bright over the dark stripes and ForceField-floor-grazing too dark over the sky (scene board,
// Studio 0.751). The contact glow goes the rim's way, squared and down to the same 0.05, and is gone a third of a
// stud in view depth before the opaque surface behind: so drawn, a grey slab 0.1, 0.2 and 0.28 studs before a black wall reads
// 72, 11 and 3 of 255, as in both recorded sessions of ff-contact (studio-automation, 2026-12-19). A reach of 0.339 reads 73, 12 and 3.
// Its mesh's texture shows where `forcefield_band` has come to.
const FORCEFIELD_ALPHA: f32 = 0.05;
const FORCEFIELD_CONTACT_REACH: f32 = 1.0 / 3.0;
// The contact glow takes the depth behind at the first of the pixel's four samples: 3/8 of a pixel up and 1/8 to the left of its
// middle. On 242 rows of faces flush with a floor in four of the scene board's recordings (4 to 14 studs off, 2 to 10 of the
// steps below a row; Studio 0.751) that height, with FORCEFIELD_DEPTH_POINT, gives the step Studio takes in all but 10, and no
// other height as many (0.4 of a row, fitted before, with the middle between two steps: all but 51). The rows don't show the 1/8.
// At the pixel's middle the glow read 2 to 9 of 255 high over a floor, the more the flatter the view
// (3d-surface/ff-floor-realistic-40 and -65), and before slabs leaning back and forward 50 degrees (ff-slab-slopes) 4 to 5 high
// and 6 to 8 low.
const FORCEFIELD_DEPTH_PLACE: vec2<f32> = vec2<f32>(0.125, 0.375);
// The depth behind, at that place, is read in steps of 1/65,535 of 500 studs (0.0076 studs), to the nearest, and from
// 499 studs on nothing is. So a ForceField flush with a face stops a few of 255 short of solid, by its distance alone, and one
// farther off has no contact glow. Studio 0.752.400, black ForceField blocks 0, 0.004 and 0.02 studs before white Neon at 32
// distances from 4 to 240 studs: the gaps their glow stands for are within 0.0004 studs rms of these steps' (but for 50 studs,
// half way between two), and 0.0021 from the true ones; flush blocks glow at 498.8 studs and not at 499. Studio takes the nearer
// step up to 0.05 of a step past the middle (FORCEFIELD_DEPTH_POINT): on those blocks, and on the rows of the flush faces alike.
const FORCEFIELD_DEPTH_STEP: f32 = 500.0 / 65535.0;
const FORCEFIELD_DEPTH_POINT: f32 = 0.55;
// (the step 499 studs fall on, 65,403.93 steps off: in whole steps, so that the rounding of the stored depth, which goes by the near
// plane, does not decide on which side of the end a surface lies)
const FORCEFIELD_DEPTH_END: f32 = 65404.0;
// How long the band takes through a texture's values and how far to either side of its middle it reaches. The docs give
// neither: both are r-object's own choice until a Studio recording shows them.
const FORCEFIELD_SWEEP_SECONDS: f32 = 2.0;
const FORCEFIELD_BAND_REACH: f32 = 0.15;

// How much of a ForceField its mesh's texture makes visible at this texel: "the material displays the range from dark/black
// to light/white values" (docs https://create.roblox.com/docs/reference/engine/enums/Material), the red channel against "a
// sliding window of currently 'visible' range of values" and the alpha "how visible the texture pattern is"
// (https://devforum.roblox.com/t/297785). At time 0 the window lies before black: nothing of the texture shows.
fn forcefield_band(texel: vec4<f32>) -> f32 {
	let middle = fract(frame.cloud_sun.w / FORCEFIELD_SWEEP_SECONDS) * (1.0 + 2.0 * FORCEFIELD_BAND_REACH) - FORCEFIELD_BAND_REACH;
	return saturate(1.0 - abs(texel.r - middle) / FORCEFIELD_BAND_REACH) * texel.a;
}

fn forcefield(albedo: vec3<f32>, radiance: f32, opacity: f32, n_dot_v: f32, gap: f32, band: f32) -> vec4<f32> {
	let rim = saturate(1.0 - 2.0 * n_dot_v);
	let contact = saturate(1.0 - gap / FORCEFIELD_CONTACT_REACH);
	let glow = max(contact * contact, mix(FORCEFIELD_ALPHA, 1.0, band));
	let alpha = min(opacity * max(rim * rim, glow), 1.0);
	return vec4<f32>(albedo * radiance, max(alpha, 0.0));
}

// A distance along the view (studs) as ForceField's contact glow reads it (FORCEFIELD_DEPTH_STEP); past the last it reads, nothing
// is behind
fn stepped_depth(depth: f32) -> f32 {
	let step = floor(depth / FORCEFIELD_DEPTH_STEP + 1.0 - FORCEFIELD_DEPTH_POINT);
	return select(step * FORCEFIELD_DEPTH_STEP, 1e9, step >= FORCEFIELD_DEPTH_END);
}

// The view-depth distance (studs) from a fragment to the opaque surface behind it: the projection is
// reversed-Z infinite, depth = near / view depth (camera_position.w is near; nothing behind reads 0)
fn depth_gap(position: vec4<f32>) -> f32 {
	let pixel = vec2<i32>(position.xy);
	let near = frame.camera_position.w;
	// Before an orthographic camera (frame.fog.w > 0, render::camera PULL) Studio's glow is whole before anything opaque, however far
	// behind: gaps of 0 to 300 studs, 8 to 510 studs off, read 3 to 9 of 255 over white Neon (0.752.400, its beta feature Orthographic Camera)
	if (frame.fog.w > 0.0) {
		return select(1e9, 0.0, textureLoad(scene_depth, pixel, 0) > 0.0);
	}
	// (on a flat surface the stored depth changes evenly over the picture. At its edge one of the pixels to either side shows another
	// surface: the one whose depth is nearer this one's gives the slope)
	let middle = textureLoad(scene_depth, pixel, 0);
	let last = vec2<i32>(textureDimensions(scene_depth)) - vec2<i32>(1);
	let before = vec2<f32>(textureLoad(scene_depth, max(pixel - vec2<i32>(1, 0), vec2<i32>(0)), 0), textureLoad(scene_depth, max(pixel - vec2<i32>(0, 1), vec2<i32>(0)), 0)) - middle;
	let after = middle - vec2<f32>(textureLoad(scene_depth, min(pixel + vec2<i32>(1, 0), last), 0), textureLoad(scene_depth, min(pixel + vec2<i32>(0, 1), last), 0));
	let slope = select(after, before, abs(before) <= abs(after));
	return stepped_depth(near / max(middle + dot(FORCEFIELD_DEPTH_PLACE, slope), 1e-9)) - near / max(position.z, 1e-9);
}

// A Decal's Rotation: the UV coordinates turned clockwise about the image's middle, as v goes down
fn turned_uv(uv: vec2<f32>, angle: f32) -> vec2<f32> {
	let p = uv - 0.5;
	return vec2<f32>(p.x * cos(angle) - p.y * sin(angle), p.x * sin(angle) + p.y * cos(angle)) + 0.5;
}

// ResampleMode Pixelated: the middle of the nearest pixel, and across each edge between two a step as wide as one pixel of the
// screen, so that linear filtering smooths it. Where a screen pixel holds a whole one it is the plain coordinate, for the mipmaps.
fn pixel_uv(uv: vec2<f32>, size: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec2<f32> {
	let at = uv * size;
	let width = clamp((abs(dx) + abs(dy)) * size, vec2<f32>(1e-5), vec2<f32>(1.0));
	let edge = floor(at + 0.5);
	return (edge + clamp((at - edge) / width, vec2<f32>(-0.5), vec2<f32>(0.5))) / size;
}

// Where a surface reads its material maps (shade_surface; the residency feedback, fs_residency): its
// material frame, the coordinate with its Organic layers (and their derivatives) and whether it goes
// through the Wang atlas, and a decal's face and own coordinate on it.
struct MaterialCoordinates {
	material: MaterialFrame,
	uv: vec2<f32>,
	organic: OrganicLayers,
	wang: bool,
	face: u32,
	bind_pose: bool,
	mesh_uv_decal: bool,
	face_only: bool,
	decal_uv: vec2<f32>,
}

fn material_coordinates(input: VertexOutput, instance: Instance, is_decal: bool) -> MaterialCoordinates {
	let flags = instance.flags.y;
	let material = material_frame(input, instance);
	let tiles = material.studs / max(instance.size.w, 1e-3);
	// plus the material's per-part offset (instance.tiling.xy on parts)
	let projected = tiles + select(vec2<f32>(0.0), instance.tiling.xy, (flags & TEX_DECAL) == 0u);
	var uv = select(input.uv, projected, (flags & TEX_MATERIAL) != 0u);
	// decals: project the part's box face onto the surface (a posed skinned mesh's from its bind pose:
	// `vs_decal_bind`)
	let face = min(instance.flags.z, 5u);
	let bind_pose = (flags & TEX_DECAL_BIND) != 0u;
	let decal_point = select(input.world_position, (instance.model * vec4<f32>(input.object_position, 1.0)).xyz, bind_pose);
	// Preserve sub-stud detail far from the origin when the box and object transforms coincide.
	let projected_position = (instance.part_inverse * vec4<f32>(decal_point, 1.0)).xyz;
	let box_position = select(projected_position, input.object_position, instance.flags.w == UV_DECAL_LOCAL);
	let face_u = dot(box_position, FACE_RIGHT[face]) + 0.5;
	let face_v = dot(box_position, FACE_DOWN[face]) + 0.5;
	let mesh_uv_decal = (flags & TEX_DECAL_MESH_UV) != 0u;
	let face_only = (flags & TEX_DECAL_FACE_ONLY) != 0u;
	var decal_uv = select(vec2<f32>(face_u, face_v), input.uv, mesh_uv_decal);
	if ((flags & TEX_DECAL_TILED) != 0u) {
		// studs across the face from its top-left corner (a MeshPart's: from its centre; a classic
		// head's: uv units) plus the offsets, per tile (decal-meshes: the offsets move the image up and
		// to the left)
		let width = abs(dot(instance.size.xyz, FACE_RIGHT[face]));
		let height = abs(dot(instance.size.xyz, FACE_DOWN[face]));
		var position = select(vec2<f32>(face_u * width, face_v * height), input.uv, mesh_uv_decal);
		if (face_only) {
			// a Ball's or Cylinder's face counts its studs before the push onto the round shape
			// (decal-shapes: 1-stud tiles 0.5 studs a square across a ball's middle, 0.3 at its face's rim)
			position = input.uv * vec2<f32>(width, height);
		}
		if ((flags & TEX_DECAL_CENTERED) != 0u) {
			position -= vec2<f32>(width, height) * 0.5;
		}
		decal_uv = (position + instance.tiling.zw) / max(instance.tiling.xy, vec2<f32>(1e-3));
	}
	// a Decal's UVOffset and UVScale map the face's uv to its image's: uv * UVScale + UVOffset (decals on
	// 4-stud blocks: at scale 2 the image shows at half size in the face's top-left quarter, at offset
	// 0.25 it moves left by a quarter of the face); the face's own extent still bounds it, the image's
	// edges held past its own
	var image_uv = decal_uv;
	let transformed = (flags & TEX_DECAL_UV) != 0u;
	if (transformed) {
		image_uv = decal_uv * instance.tiling.xy + instance.tiling.zw;
	}
	if (is_decal && instance.texture.y != 0.0) {
		image_uv = turned_uv(image_uv, instance.texture.y);
	}
	// A composited face can use the decal UV transform in the head's own draw.
	uv = select(uv, image_uv, is_decal || transformed);
	let organic = organic_layers(uv, tiles, instance, input.instance);
	let wang = (flags & TEX_WANG) != 0u;
	var coordinates: MaterialCoordinates;
	coordinates.material = material;
	coordinates.uv = uv;
	if ((flags & TEX_PIXELATED) != 0u) {
		coordinates.uv = pixel_uv(uv, mat_size(input.instance, MAT_COLOR), organic.dx, organic.dy);
	}
	coordinates.organic = organic;
	coordinates.wang = wang;
	coordinates.face = face;
	coordinates.bind_pose = bind_pose;
	coordinates.mesh_uv_decal = mesh_uv_decal;
	coordinates.face_only = face_only;
	coordinates.decal_uv = decal_uv;
	return coordinates;
}

// Whether a decal leaves out this fragment of its part's surface (it draws nothing there): on a
// Ball's or Cylinder's face only where the shape's face is its own; else only where the surface
// faces the decal's side (the box face itself on blocks), and inside the face for a Decal; on a
// MeshPart only where its normal points most nearly that way in the part (its bind pose's on a posed
// skinned mesh: `vs_decal_bind`). Its image's texels decide none of it.
fn decal_left_out(input: VertexOutput, instance: Instance, coordinates: MaterialCoordinates) -> bool {
	let flags = instance.flags.y;
	let face = coordinates.face;
	if (coordinates.face_only && min(u32(round(input.color.a * 255.0)), 8u) != face) {
		return true;
	}
	if (!coordinates.mesh_uv_decal) {
		let part_normal = normalize((instance.part_inverse * vec4<f32>(normalize(input.world_normal), 0.0)).xyz);
		// The part's own box face ends the decal itself: a pixel its edge crosses still takes the image where its middle lies
		// past the face, as the client's does (decals/decal-grazing: the slanted sides of a face seen 0.5 studs above it)
		let outside = (flags & TEX_DECAL_TILED) == 0u && instance.flags.w != UV_DECAL_LOCAL && (any(coordinates.decal_uv < vec2<f32>(0.0)) || any(coordinates.decal_uv > vec2<f32>(1.0)));
		var turned_away = dot(part_normal, FACE_NORMAL[face]) <= 1e-3;
		if ((flags & TEX_DECAL_DOMINANT) != 0u) {
			let surface_normal = select(normalize(input.world_normal), (instance.normal_matrix * vec4<f32>(input.object_normal, 0.0)).xyz, coordinates.bind_pose);
			// the box's inverse divides each axis by the box's size: times it, the part's own axes
			turned_away = box_face((instance.part_inverse * vec4<f32>(surface_normal, 0.0)).xyz * instance.size.xyz) != face;
		}
		return turned_away || outside;
	}
	return false;
}

// How far the camera is from the box round the part's cluster (render::cluster_boxes; the view's focus without shading term
// 1024, render::EYE_TIERS): a Roblox client decides how a part is lit by its cluster, the parts whose middles share a
// 128 x 64 x 128-stud cell of the world (fixtures/quality-levels.luau `kinds` focus sweeps at levels 5-21: the clusters'
// boxes separate every plate, top and side lit per pixel or by vertex, the parts' own boxes 2-32 of 75-165 of them;
// `chunk`, `cluster`)
fn cluster_distance(instance: Instance) -> f32 {
	let focus = select(frame.quality_focus.xyz, frame.camera_position.xyz, shading_term(1024u));
	return length(max(instance.cluster_low.xyz - focus, vec3<f32>(0.0)) + max(focus - instance.cluster_high.xyz, vec3<f32>(0.0)));
}

// The view's graphics quality shading at a surface (notes/render.md "Graphics quality levels", frame.quality_shading):
// x the share of the high-quality shading (1 within 3/4 of the level's radius from the camera, 0 past 5/4 of it), y 1
// where the surface's cluster is farther from the focus than the level lights per pixel, so it takes the lowest shading
// (no specular, the sky's light the same from every side)
fn shading_tier(world_position: vec3<f32>, instance: Instance) -> vec2<f32> {
	let q = frame.quality_shading;
	let distance = camera_distance(frame, world_position);
	let high = saturate((q.y - distance) / max(q.y - q.x, 1e-3));
	var lowest = 0.0;
	if (q.z < 1e8) {
		lowest = select(0.0, 1.0, cluster_distance(instance) >= q.z);
	}
	return vec2<f32>(select(high, 0.0, lowest > 0.5), lowest);
}

// Whether a part takes the sun as the parts round the view's focus do, faces turned away from it unlit: its cluster within
// frame.quality_focus.w of the focus (crate::quality::Quality::back_light_radius; notes/render.md "Graphics quality
// levels", "Faces turned from the sun")
fn near_sun(instance: Instance) -> bool {
	return cluster_distance(instance) < frame.quality_focus.w;
}

// The sun's share on a face turned away from it, past the near sun's radius: shadow.wgsl `sun_back_share` through the light
// grid's voxel sun as the face reads it (a client's wall facing away from the sun on a floor reads darker near the floor's
// voxels, and evenly without GlobalShadows)
fn back_sun(position: vec3<f32>, geometric_normal: vec3<f32>, n: vec3<f32>, instance: Instance) -> f32 {
	let share = sun_back_share(dot(n, frame.sun_direction.xyz));
	if (share <= 0.0 || near_sun(instance)) {
		return 0.0;
	}
	return share * light_grid_sun(position, geometric_normal) * cloud_sun(position);
}

fn shading_term(bit: u32) -> bool {
	return (u32(frame.quality_shading.w) & bit) != 0u;
}

// A normal map's bytes go from -1 at 0 through exactly 0 at 127
const NORMAL_RANGE: f32 = 255.0 / 127.0;

// The channels a local light blacks out at the fragment (LightShare.blackout): `shade_surface` leaves them for `shade`
var<private> blacked_out: vec3<f32> = vec3<f32>(0.0);

// `occluded`: opaque surfaces take the ambient occlusion (render::ao); transparent ones are not in it.
// The entry point fixes `is_decal`, so ordinary surfaces have no decal discard path and can
// reject hidden fragments before material sampling and lighting.
fn shade_surface(input: VertexOutput, front_facing: bool, occluded: bool, is_decal: bool) -> vec4<f32> {
	let instance = instances[input.instance];
	// the level's shading here: how much of the high-quality shading, and whether the lowest
	let tier = shading_tier(input.world_position, instance);
	let high = tier.x;
	let lowest = tier.y > 0.5;
	let flags = instance.flags.y;
	let shading = instance.flags.x;
	var surface: Surface;
	var base = instance.color.rgb;
	var alpha = instance.color.a;
	// in a ViewportFrame a MeshPart's vertex alpha is the image's (fs_opaque)
	if ((flags & TEX_VERTEX_ALPHA) != 0u) {
		alpha *= input.color.a;
	}
	// a MeshPart's FileMesh vertex colours multiply its colour before the decode, so its albedo by
	// their square (mesh-vertex-colors: gray 117 vertices darken lit Plastic to 0.21-0.23, Neon to
	// 0.044-0.054 = 0.21²); its own colour map's too, which replaces that colour (instance.color white)
	let vertex_tint = input.color.rgb * input.color.rgb;
	if ((flags & TEX_VERTEX_TINT) != 0u) {
		base *= vertex_tint;
	}
	// Keep the coordinate derivatives above the material branches; maps whose values are unused
	// need no reads, even though their bind slots still hold the defaults.
	let coordinates = material_coordinates(input, instance, is_decal);
	let material = coordinates.material;
	let uv = coordinates.uv;
	let organic = coordinates.organic;
	let wang = coordinates.wang;
	// A face overlay samples the colour slot without giving the skin a textured sun highlight.
	let has_colour_map = (flags & (TEX_COLOR | TEX_ALPHA_OVERLAY)) != 0u;
	var raw_texel = vec4<f32>(1.0);
	if ((flags & TEX_ISOTROPIC) != 0u) {
		raw_texel = own_texture(input.instance, uv, organic.dx, organic.dy);
	} else if ((flags & (TEX_COLOR | TEX_ALPHA_OVERLAY)) == TEX_ALPHA_OVERLAY) {
		raw_texel = face_texel(input.instance, uv, instance.tiling, (flags & TEX_DECAL_UV) != 0u);
	} else if (has_colour_map) {
		raw_texel = material_texel(input.instance, MAT_COLOR, uv, organic, wang);
	}
	// far tiling (pre-2022 Slate, Concrete, Granite, CorrodedMetal, Salt; 2022 Granite, Fabric, Salt,
	// Cobblestone): the colour map blends into larger tiles linearly with view depth (material-far: the
	// same weight through 15, 30 and 60 degree fields of view and across the frame), in
	// stored values before decoding (it darkens the swatches as measured: Granite 0.932, predicted 0.945;
	// CorrodedMetal 0.977 / 0.975)
	let far = select(0.0, instance.texture.x, (flags & TEX_MATERIAL) != 0u);
	let view_depth = (frame.view_proj * vec4<f32>(input.world_position, 1.0)).w;
	if (far > 0.0 && (flags & TEX_COLOR) != 0u) {
		let far_texel = smooth_mips(input.instance, MAT_COLOR, uv * far);
		// the alpha too, which masks where the part's colour tints the map: the near tile's kept under the far one's colours drew
		// pre-2022 CorrodedMetal twice as contrasty as Studio from 108 studs on, and 2022 Cobblestone up to 1.38 times (Studio
		// 0.751.0.7511587, far-tiles/far-corrodedmetal-off-wide*, far-cobblestone-on-wide*; 1.00-1.04 and 1.02-1.11 so)
		raw_texel = mix(raw_texel, far_texel, saturate(view_depth * instance.texture.y));
	}
	// colour textures are stored raw; Roblox decodes them with a square (gamma 2.0), material colour
	// maps with the sRGB curve (material-swatches: flat-lit swatches against their packs)
	// and every colour texture lands 2.3 % darker than its decode, a map 2.9 % (common.wgsl)
	// (the sRGB curve's powers only for a map that takes it)
	var decoded = raw_texel.rgb * raw_texel.rgb;
	var albedo_scale = TEXTURE_ALBEDO_SCALE;
	if ((flags & TEX_SRGB) != 0u) {
		decoded = srgb_to_linear(raw_texel.rgb);
		albedo_scale = MAP_ALBEDO_SCALE;
	}
	let texel = vec4<f32>(decoded * albedo_scale, raw_texel.a);
	var normal_sample = vec4<f32>(0.5, 0.5, 1.0, 1.0);
	if ((flags & TEX_NORMAL) != 0u) {
		normal_sample = mixed_texel(input.instance, MAT_NORMAL, uv, organic, wang, instance.specular.z > 0.5);
		// Foil's normal map blends into its far tiling (a negative instance.texture.x) linearly with view depth, as the
		// colour maps above (render::materials FOIL_FAR: crumples 4 x as large past a few hundred studs)
		if (far < 0.0) {
			let far_normal = smooth_mips(input.instance, MAT_NORMAL, uv * -far);
			normal_sample = mix(normal_sample, far_normal, saturate(view_depth * instance.texture.y));
		}
	}
	var normal_vector = normal_sample.xyz * NORMAL_RANGE - 1.0;
	if ((flags & (TEX_NORMAL_DXT5NM | TEX_NORMAL_RG)) != 0u) {
		let xy = select(normal_sample.rg, vec2<f32>(normal_sample.a, normal_sample.g), (flags & TEX_NORMAL_DXT5NM) != 0u) * NORMAL_RANGE - 1.0;
		normal_vector = vec3<f32>(xy, sqrt(saturate(1.0 - dot(xy, xy))));
	}
	// surface types (Plastic primitives): the face's group of the atlas, a tile per 2 x 2 studs from
	// the face's top-left corner (surfaces: map-odd2, map-rotated), a Ball's cube face's too (Studio Edit 0.751,
	// surfaces/Studs-on-ball and Inlet-on-ball)
	let surface_group = select((instance.flags.z >> (4u * SURFACE_FACE[min(material.face, 8u)])) & 15u, 0u, (flags & TEX_DECAL) != 0u);
	var surface_studs = material.studs;
	if (surface_group != 0u && material.face >= 6u) {
		// Studs and Inlet on slopes count the rise and run from the top edge, as Organic does.
		// Studio Edit 0.751, surfaces/Inlet-on-cornerwedge and fuzz-17: 5.94 rows over
		// 3 by 3 studs and 3.49 over 1.53 by 2. Only the surface atlas takes this spacing.
		let v_edge = MATERIAL_FACE_V[material.face] * instance.size.xyz;
		surface_studs.y = input.uv.y * ORGANIC_SLOPE_SCALE * dot(abs(v_edge), vec3<f32>(1.0));
	}
	let surface_tiles = surface_studs * 0.5;
	// Down the face the coordinate runs through the group's four copies and jumps back every 8 studs, and the card takes the footprint
	// across the jump too, as a client's does: the two rows of pixels round it show no studs (studio-automation sim-53d9d2c,
	// surfaces/studs-baseplate: at z -8, -16, -24, -48 and -56, wherever the jump falls inside the card's blocks of 2 x 2 pixels), and far
	// off, where a pixel is taller than the jump is apart, the studs stay faintly in sight (surfaces/studs-plate-at-150)
	let surface_uv = vec2<f32>(surface_tiles.x, (f32(max(surface_group, 1u) - 1u) + fract(surface_tiles.y * 0.25)) * 4.0 / SURFACE_ATLAS_TILES);
	var surface_albedo_texel = 1.0;
	var surface_normal_texel = vec4<f32>(0.5);
	if (surface_group != 0u) {
		surface_albedo_texel = mat_sample_surface_albedo(input.instance, surface_uv, LEVEL_BIAS);
		surface_normal_texel = mat_sample_surface_normal(input.instance, surface_uv, LEVEL_BIAS);
	}
	var metalness_texel = 0.0;
	if ((flags & TEX_METALNESS) != 0u) {
		metalness_texel = material_texel(input.instance, MAT_METALNESS, uv, organic, wang).r;
	}
	var roughness_sample = vec4<f32>(1.0);
	if ((flags & TEX_ROUGHNESS) != 0u) {
		roughness_sample = material_texel(input.instance, MAT_ROUGHNESS, uv, organic, wang);
	}
	let roughness_texel = roughness_sample.r;
	var emissive_sample = vec4<f32>(0.0);
	if ((flags & TEX_EMISSIVE) != 0u) {
		emissive_sample = material_texel(input.instance, MAT_EMISSIVE, uv, organic, wang);
	}
	// where a decal leaves its part's surface out, after the maps are read: the card takes a read's footprint from the fragments
	// beside it, so none of them may be gone before
	if (is_decal && decal_left_out(input, instance, coordinates)) {
		discard;
	}
	var emissive_texel = emissive_sample.rgb;
	if ((flags & TEX_EMISSIVE_RED) != 0u) {
		emissive_texel = emissive_sample.rrr;
	}
	// a union with UsePartColor off shows its source parts' colours, decoded with a square, instead of
	// the part's (union-sources "chair-partcolor-off-red", "suntemple")
	if ((flags & TEX_VERTEX_COLOR) != 0u) {
		base = input.color.rgb * input.color.rgb;
	}
	// the colour map as decoded, before the textures' loss; under a SurfaceAppearance's TintMask
	// with its Color mixed in (the glow takes it)
	var colour_map = texel.rgb / albedo_scale;
	if (has_colour_map && shading != SHADING_FORCEFIELD) {
		if ((flags & TEX_ALPHA_OVERLAY) != 0u) {
			// a SurfaceAppearance in AlphaMode Overlay (and a body part's composite): the part colour and
			// the tinted map mixed by the map's alpha in Roblox's gamma-2 colour space, then squared
			// (particle-sa-blend neon-overlay: a dark gray part under the cones' orange-tinted map, every
			// tenth of alpha within 1 of 255 of Studio's, where the linear mix read up to 15 over;
			// overlay-light: a light gray part under it tinted dark blue). The vertex colours tint only the
			// part colour the map reveals (fixtures/vertex-colour-maps.luau in a Roblox 0.747 client: an
			// Overlay map at alpha 0.5 as the gamma-2 mix of Color x colour and the map, within 3 %)
			let map = texel.rgb * instance.tint.rgb;
			// tint.w is the face decal's opacity, 1 for other overlays.
			let mixed = mix(sqrt(base), sqrt(map), texel.a * instance.tint.w);
			base = mixed * mixed;
		} else if ((flags & TEX_ALPHA_TINTMASK) != 0u && (flags & TEX_MATERIAL) != 0u) {
			// built-in packs: the part colour mixed towards white by the alpha in Roblox's gamma-2
			// colour space, then squared (material-tint: black, gray and blue Brick, CeramicTiles,
			// Carpet and WoodPlanks per pixel, rms 0.0095 against 0.071 for a linear mix)
			let tint = mix(vec3<f32>(1.0), sqrt(base), texel.a);
			base = texel.rgb * tint * tint;
		} else if ((flags & TEX_ALPHA_TINTMASK) != 0u) {
			// a SurfaceAppearance: the stored texel times Color mixed from white by the alpha, both as
			// stored, then decoded as the map is (tintmask-ramp: an 8-step alpha ramp of (0.8, 0.5, 0.3)
			// under Color (0.3, 0.6, 0.9) within 2.1 of 255 of that mix on average, the gamma-2 mix 3.4,
			// the linear mix 6.8)
			let stored = raw_texel.rgb * mix(vec3<f32>(1.0), sqrt(instance.color.rgb), texel.a);
			colour_map = stored * stored;
			if ((flags & TEX_SRGB) != 0u) {
				colour_map = srgb_to_linear(stored);
			}
			base = colour_map * albedo_scale;
		} else {
			// a MeshPart's or SpecialMesh's own texture replaces its colour (a MeshPart's vertex colours tint
			// it as they tint the colour: fixtures/vertex-colour-maps.luau in a Roblox 0.747 client, quads of
			// four vertex colours under white and (204, 153, 102) EditableImages and a white built-in
			// TextureID within 1 of 255 of texel² x 0.97 to 0.98 x colour², whatever the part's Color); a
			// SurfaceAppearance's map in AlphaMode Transparency multiplies the appearance's Color
			base *= texel.rgb;
			// a built-in pack's alpha is never coverage (Glass's colour map is 0.002 on average, and
			// Studio's glass panes show at every Transparency; material-glass), nor a part's own texture's up
			// to OPAQUE_TRANSPARENCY (TEX_ALPHA_IGNORED); a MaterialVariant's is in AlphaMode Transparency
			alpha *= select(1.0, texel.a, alpha_is_coverage(flags));
		}
	}
	if (surface_group != 0u) {
		// decoded with a square, relative to the tile's flat background (128): stud tops 1.14x,
		// outlines 0.69x, Inlet floors 0.41x, whatever the part colour (surfaces: flat runs)
		let tile = surface_albedo_texel * (255.0 / 128.0);
		base *= tile * tile;
	}
	surface.albedo = base;
	surface.roughness = instance.params.x;
	surface.metalness = instance.params.y;
	if ((flags & TEX_ROUGHNESS) != 0u) {
		surface.roughness = roughness_texel;
	}
	if ((flags & TEX_METALNESS) != 0u) {
		surface.metalness = metalness_texel;
	}
	// 2022 Foil's lobe widens with the view depth: α = roughness² grows from instance.lobe.y² by instance.lobe.x a
	// stud (render::materials FOIL_LOBE: sharp glints off its crumples up close, a wide sheen far away)
	if (instance.lobe.x > 0.0 && (flags & TEX_ROUGHNESS) == 0u) {
		surface.roughness = sqrt(instance.lobe.y * instance.lobe.y + instance.lobe.x * view_depth);
	}
	surface.roughness = clamp(surface.roughness, 0.0, 1.0);
	surface.f0 = instance.specular.x;
	// EnvironmentSpecularScale s makes metals metallic: a surface is metalness · s metallic times the
	// fade, for the sun's and the sky's specular and for its diffuse (ibl-scale at 150 studs, where the
	// fade leaves 0.88: a white metal's sky specular grows as s (0.04 + 0.96 · 0.88 s), metals keep 12 %
	// of their diffuse at s = 1; ibl-fade: none at 10 studs, 45 % at 700)
	// a constraint's pieces (SHADING_ADORN) show none of the sky's specular nor the lights' (constraint-visuals in a 0.747
	// client: Really red pieces read 216, 2, 2 where SmoothPlastic's specular gave r-object's 217, 16, 20 before the sky), and
	// take no occlusion
	let adorn = shading == SHADING_ADORN;
	let specular_scale = select(frame.environment.y, 0.0, adorn);
	surface.glossy = select(1.0, 0.0, adorn);
	let fade = specular_fade(input.world_position);
	var map_metalness = surface.metalness;
	// below the high-quality shading metals are drawn as any surface, their colour maps alone (each lower shading's
	// change in a branch of its own: the high-quality shading's arithmetic stays as it is, to the bit)
	if (shading_term(64u) && high < 1.0) {
		map_metalness *= high;
	}
	surface.metalness = fade.y * map_metalness * specular_scale;
	// the sky specular's level: s and the fade
	let sky_specular = fade.x * specular_scale;
	let f0 = mix(vec3<f32>(surface.f0), surface.albedo, surface.metalness);
	surface.specular_f0 = f0;
	// the sun's and local lights' diffuse gives up what the surface reflects of them (`direct_light`), s and the fade
	// of it; where there is no half vector what the sky specular reflects head-on
	surface.sky_share = sky_specular;
	surface.diffuse_weight = (1.0 - surface.metalness) * (vec3<f32>(1.0) - sky_specular * f0);
	// below the high-quality shading, which leaves the sky specular out (shading term 1), the diffuse keeps what it would
	// reflect (shading term 512: a client's open floor reads the same at levels 5 and 8 to 18, 2 of 255 above the loss)
	if (shading_term(512u) && shading_term(1u) && high < 1.0) {
		surface.sky_share = sky_specular * high;
		surface.diffuse_weight = (1.0 - surface.metalness) * (vec3<f32>(1.0) - surface.sky_share * f0);
	}

	var n = normalize(input.world_normal);
	if (!front_facing) {
		n = -n;
	}
	// a pre-2022 material's detail normal map, instance.lobe.z studs a tile in the material's face frame from its texture
	// offset (render::materials::DetailNormal)
	let detail = instance.lobe.z > 0.0 && !is_decal;
	if ((flags & TEX_NORMAL) != 0u || surface_group != 0u || detail) {
		var t = normalize(input.world_tangent.xyz - n * dot(n, input.world_tangent.xyz));
		var b = cross(n, t) * input.world_tangent.w;
		if (((flags & TEX_MATERIAL) != 0u || surface_group != 0u) && dot(material.u_axis, material.u_axis) > 0.5) {
			// projected material textures and surface tiles (laid in the same face frame, also on a Plastic
			// without textures): the projection face's axes, onto the surface
			let u_world = (instance.model * vec4<f32>(material.u_axis, 0.0)).xyz;
			let up_world = (instance.model * vec4<f32>(material.up_axis, 0.0)).xyz;
			t = normalize(u_world - n * dot(n, u_world) + vec3<f32>(1e-6, 0.0, 0.0));
			b = cross(n, t) * select(-1.0, 1.0, dot(cross(n, t), up_world) >= 0.0);
		}
		if (is_decal) {
			// a decal's image goes along its face, turned by its Rotation, where it isn't laid on the mesh's own UVs
			var up = b;
			if (!coordinates.mesh_uv_decal) {
				let right = FACE_RIGHT[coordinates.face] * mat3x3<f32>(instance.part_inverse[0].xyz, instance.part_inverse[1].xyz, instance.part_inverse[2].xyz);
				let down = FACE_DOWN[coordinates.face] * mat3x3<f32>(instance.part_inverse[0].xyz, instance.part_inverse[1].xyz, instance.part_inverse[2].xyz);
				t = normalize(right - n * dot(n, right));
				up = normalize(-down + n * dot(n, down));
			}
			let angle = instance.texture.y;
			let along = t * cos(angle) + up * sin(angle);
			b = up * cos(angle) - t * sin(angle);
			t = along;
		}
		var sample = select(vec3<f32>(0.0, 0.0, 1.0), normal_vector, (flags & TEX_NORMAL) != 0u);
		// texture detail only in the high-quality shading
		if (shading_term(2u) && high < 1.0) {
			sample = vec3<f32>(sample.xy * high, sample.z);
		}
		if ((flags & TEX_MATERIAL) != 0u) {
			// a built-in pack's strength from the view depth instance.tint.w on; nearer, Foil's grows as (depth / that
			// depth) to the power instance.texture.w (render::materials::BuiltInTextures::normal_falloff)
			var strength = instance.specular.w;
			if (instance.texture.w != 0.0) {
				strength *= pow(clamp(view_depth, 1.0, instance.tint.w) / instance.tint.w, instance.texture.w);
			}
			sample = vec3<f32>(sample.xy * strength, sample.z);
		}
		if (detail) {
			// its slopes, times instance.lobe.w, over the material's relief (whiteout blend), texture detail as the rest
			let per_tile = instance.size.w / instance.lobe.z;
			var slopes = detail_slopes(input.instance, material.studs / instance.lobe.z + instance.tiling.xy, i32(instance.specular.y), organic.dx * per_tile, organic.dy * per_tile) * instance.lobe.w;
			if (shading_term(2u) && high < 1.0) {
				slopes *= high;
			}
			sample = vec3<f32>(sample.xy + slopes, sample.z * sqrt(saturate(1.0 - dot(slopes, slopes))));
		}
		if (surface_group != 0u) {
			// the tile's relief over the material's (whiteout blend)
			let relief = vec2<f32>(surface_normal_texel.a, surface_normal_texel.g) * 2.0 - 1.0;
			sample = vec3<f32>(sample.xy + relief, sample.z * sqrt(saturate(1.0 - dot(relief, relief))));
		}
		n = normalize(t * sample.x + b * sample.y + n * sample.z);
	}

	if (shading == SHADING_NEON) {
		// 25 · c⁴ per channel (albedo is c²; neon-colors), capped with every surface in `shade`; in a ViewportFrame's
		// world a share of it and the little light every surface there shows (frame.ambient.w; render::environment::viewport_floor)
		// under LightingStyle Soft (frame.counts.w bit 2) the occlusion takes its glow as any light (soft_occlusion)
		var glow = surface.albedo * surface.albedo * instance.params.w;
		if (occluded && !adorn && (frame.counts.w & 2u) != 0u) {
			let seen = kept_light(input.clip.xy);
			glow *= mix(vec3<f32>(1.0), soft_occlusion(seen, glow), frame.outdoor_ambient.w);
		}
		return vec4<f32>(glow + frame.ambient.w, alpha);
	}
	if (shading == SHADING_UNLIT) {
		if (instance.texture.y < 0.0) {
			alpha *= line_opacity(input.clip.xy, instance);
		}
		// an adornment's piece: its colour² at its emission, no light (render::materials::SHADING_UNLIT)
		return vec4<f32>(surface.albedo * instance.params.w, alpha);
	}
	if (shading == SHADING_FACING) {
		// a SurfaceSelection's bar: its colour as shown times 0.5 + 0.5 n·v, under any light (the scene board's
		// tricks/surfacesel-*, by day, under another sun and at night, in two Studio Edit sessions and a client: each face within
		// 2 of 255)
		let facing = 0.5 + 0.5 * abs(dot(normalize(input.world_normal), normalize(frame.camera_position.xyz - input.world_position)));
		return vec4<f32>(surface.albedo * instance.params.w * facing * facing, alpha);
	}
	if (shading == SHADING_FORCEFIELD) {
		// both faces draw; the interpolated normal against the view ray (instance.color.a holds 1 -
		// Transparency unclamped)
		let view = normalize(frame.camera_position.xyz - input.world_position);
		var band = 0.0;
		if ((flags & TEX_COLOR) != 0u) {
			band = forcefield_band(raw_texel);
		}
		return forcefield(surface.albedo, instance.params.w, alpha, abs(dot(normalize(input.world_normal), view)), depth_gap(input.clip), band);
	}
	if (shading == SHADING_JOINT) {
		// a Hinge's or Motor's pin and disc: their colour as shown times their light by vertex (`joint_light`)
		let shown = sqrt(surface.albedo) * input.light_or_ao_position;
		return vec4<f32>(shown * shown, alpha);
	}

	// Part.Reflectance (reflectance): a mirror image of the sky lit by half the diffuse light there,
	// blended over the diffuse shading (direct and sky specular stay on top); metals show none
	// Both custom metalness map properties specify no effect at EnvironmentSpecularScale zero.
	// Keep the existing mirror mask at positive scales until its response has been measured.
	let mirror_mask = select(map_metalness, 0.0, specular_scale == 0.0 && (flags & TEX_CUSTOM_METAL_MASK) != 0u);
	var reflectance = instance.params.z * (1.0 - mirror_mask);
	if (shading_term(8u) && high < 1.0) {
		reflectance *= high;
	}
	// it and Glass keep the sun's and the local lights' specular on top: the lights give it beside their light
	// A see-through part blends its mirror as it blends the rest of its colour, by its opacity: what is behind shows as much as it would
	// without Reflectance. Unmodified Studio in Edit mode (two takes each, the side set see_reflect): an orange SmoothPlastic pane before
	// a wall half black and half white reads 36 / 52 / 65 of 255 over the black and 203 / 220 / 230 over the white at Transparency 0.8 and
	// Reflectance 0.6, and 11 / 21 / 28 and 209 / 226 / 234 at 0.99 and 1; blended so r-object draws each within 1. Covering as an opaque
	// part's mirror would, as the page's "not affected by Transparency" was read before, drew 107 / 159 / 186 and 144 / 207 / 227 over the
	// black: a sky-blue pane where Studio shows the wall.
	let bare = reflectance > 0.0 || shading == SHADING_GLASS;
	let v = normalize(frame.camera_position.xyz - input.world_position);
	// the geometric normal of the side drawn (double-sided meshes show both)
	let geometric_normal = normalize(input.world_normal) * select(-1.0, 1.0, front_facing);
	// OutdoorAmbient only as far as the light grid sees the sky (Ambient everywhere: lightgrid)
	// The grid is read along the vertices' normals as they interpolate, which are shorter than 1 between two that differ: the bottom
	// bevel of a character's R6 limbs reads 183 182 181 181 177 165 151 138 going down where normalised it drew 183 182 182 176 161 150
	// 142 140, and read this way 183 182 181 181 176 165 151 138 (studio-automation board/sim-53d9d2c characters/R6-plain)
	let light_grid_sky_sample = light_grid_sky(input.world_position, input.world_normal * select(-1.0, 1.0, front_facing));
	let sky_open = light_grid_sky_sample.x;
	// past the sun's shadow maps the sun reaches as far as the grid lets it through
	let shadow = sun_shade(input.world_position, geometric_normal) * cloud_sun(input.world_position);
	let sun = direct_light(surface, n, v, frame.sun_direction.xyz, frame.sun_color.rgb * shadow, 0.0, bare, false);
	var color = sun.light;
	if (lowest && shading_term(32u)) {
		// the lowest shading: diffuse light, and its glint lit by vertex, shaded here
		color = surface.diffuse_weight * surface.albedo / PI * max(dot(n, frame.sun_direction.xyz), 0.0) * frame.sun_color.rgb * shadow;
		color += input.light_or_ao_position * shadow;
	}
	// faces turned from the sun, past the near sun's radius of the focus
	let back = back_sun(input.world_position, geometric_normal, n, instance);
	if (back > 0.0) {
		// (untinted: ColorShift_Top is for the surfaces towards the sun)
		color += surface.diffuse_weight * surface.albedo / PI * back * frame.sun_untinted.rgb;
	}
	let away = -dot(n, frame.sun_direction.xyz);
	if (away > 0.0) {
		color += surface.diffuse_weight * surface.albedo / PI * away * frame.color_shift_bottom.rgb;
	}
	let local = local_lights(surface, input.covered_position, n, v, geometric_normal, input.clip.xy, bare);
	color += local.light;
	let lit = color;

	// ambient: the flat Ambient / OutdoorAmbient terms plus the sky's irradiance
	let n_dot_v = max(dot(n, v), 1e-4);
	// flat ambient: no Fresnel or view dependence (ambient-cubes), the full albedo on metals whatever
	// the sky specular (material-swatches; ibl-scale: what it adds is the same at every s).
	let flat_ambient = flat_ambient_light(light_grid_sky_sample);
	// Studio's screen-space ambient occlusion darkens the flat ambient and the sky's diffuse light,
	// not the sun or local lights (ao-gap: identical profiles under Ambient, OutdoorAmbient and the
	// sky's light, none under the sun or a PointLight), nor Glass, which occludes what is behind it at
	// Transparency 0 but takes none itself (ao-sees: a bar half a stud in front of a Glass tile leaves
	// it at 1.01 of its unoccluded light where r-object's halo dimmed it to 0.76)
	var occlusion = 1.0;
	// what LightingStyle Soft's occlusion sees here, for all the light at the end
	var soft_seen = 1.0;
	// (under LightingStyle Soft, frame.counts.w bit 2, on Glass and on Decals and Textures as on any surface: the same block's foot in Studio with each on its front)
	let soft = (frame.counts.w & 2u) != 0u;
	if ((occluded || (is_decal && soft)) && (soft || shading != SHADING_GLASS) && !adorn) {
		occlusion = kept_light(input.clip.xy);
		// (frame.counts.w bit 2: LightingStyle Soft, soft_occlusion)
		if ((frame.counts.w & 2u) != 0u) {
			soft_seen = occlusion;
			occlusion = 1.0;
		}
		// (outdoor_ambient.w: AmbientOcclusionIntensity)
		occlusion = mix(1.0, occlusion, frame.outdoor_ambient.w);
	}
	// (in a ViewportFrame's world never less than frame.ambient.w in each channel, whatever the colour, as a Roblox client
	// shows a frame's surfaces: render::environment::viewport_floor; 0 elsewhere)
	color += max(surface.albedo * flat_ambient * occlusion, vec3<f32>(frame.ambient.w));
	// the sky specular keeps 0.12 of itself where the grid is closed; with GlobalShadows on the open grid
	// leaves it what it leaves OutdoorAmbient (ibl-near: spheres of every kind from 3 and 150 studs read
	// 0.989 of their sky specular with GlobalShadows on, with and without a Sky; 0.12 + 0.88 · 0.986 =
	// 0.988)
	let sky_reach = LIGHT_GRID_SPECULAR_FLOOR + (1.0 - LIGHT_GRID_SPECULAR_FLOOR) * sky_open * frame.light_grid_scale.w;
	// the sky specular's Fresnel (ibl-spheres): the split sum's table normalised by its
	// own energy, (F0 A + B) / (A + B): no loss with roughness (a white metal reflects the same at every
	// n·v and roughness), the Fresnel rise of dielectrics fading with roughness. The table is read at
	// 0.1 + 0.9 roughness, a little past the prefiltered level's roughness lod / 5 (ibl-spheres' white
	// dielectric spheres by n·v)
	let lod = min(SPECULAR_LOD_BIAS + SPECULAR_LOD_SCALE * surface.roughness, frame.environment.w);
	let brdf = textureSampleLevel(brdf_lut, linear_sampler, vec2<f32>((lod + SKY_FRESNEL_LOD_OFFSET) / frame.environment.w, n_dot_v), 0.0).rg;
	let sky_fresnel = mix(sky_fresnel_by_angle(n_dot_v), 1.0, surface.metalness)
		* (f0 * brdf.x + brdf.y) / max(brdf.x + brdf.y, 1e-4);
	// sky light: the sky's ambient cube (common.wgsl `sky_light`), giving up what the sky specular
	// reflects (sky-light; ibl-scale, per n·v); towards the closed grid's grey (shadow.wgsl `light_grid_sky_light`)
	var sky_seen = sky_light(frame, n);
	if (lowest && shading_term(16u)) {
		// the same from every side: the mean of the six directions
		sky_seen = even_sky_light(frame);
	}
	let sky_irradiance = light_grid_sky_light(n, sky_seen, sky_open);
	// the share of the sky specular this shading draws: none below the high-quality shading
	let sky_drawn = select(1.0, high, shading_term(1u));
	var sky_loss = select(sky_drawn, 1.0, shading_term(4u));
	if (lowest && shading_term(128u)) {
		sky_loss = 0.0;
	}
	var sky_kd = (1.0 - surface.metalness) * (vec3<f32>(1.0) - sky_specular * sky_fresnel);
	if (sky_loss < 1.0) {
		sky_kd = (1.0 - surface.metalness) * (vec3<f32>(1.0) - sky_specular * sky_fresnel * sky_loss);
	}
	let sky_diffuse = sky_kd * surface.albedo * sky_irradiance * (frame.environment.x * occlusion);
	color += sky_diffuse;

	let r = reflect(-v, n);
	// Part.Reflectance's and Glass's direct specular (`bare`, above the lights)
	var direct_spec = vec3<f32>(0.0);
	if (bare) {
		direct_spec = sun.glint + local.glint;
	}
	// Glass reflects the sky by a Fresnel of its own (glass_reflection) whatever EnvironmentSpecularScale,
	// tinted by its colour, mix(GLASS_TINT_FLOOR, 1, albedo), giving up that share of the ambient and sky
	// light on it and GLASS_DIRECT_FRESNEL (1 - n·v)² of the sun's and local lights' (glass-client
	// "fresnel": black and white Glass Balls over a black wall at EnvironmentSpecularScale 0, 0.5 and 1
	// reflect the same, black 0.48 of white; "light": an opaque Glass floor beside a PointLight's mirror
	// image keeps 0.52 / 0.42 / 0.35 of a SmoothPlastic floor's light where it is seen at grazing angles,
	// the sun-lit slab 0.95)
	var glass_tint = vec3<f32>(1.0);
	var glass_env = vec3<f32>(0.0);
	var glass_share = 0.0;
	if (shading == SHADING_GLASS) {
		glass_tint = mix(vec3<f32>(GLASS_TINT_FLOOR), vec3<f32>(1.0), surface.albedo);
		glass_env = textureSampleLevel(environment_map, linear_sampler, r, lod).rgb * sky_reach * glass_tint;
		let grazing = (1.0 - n_dot_v) * (1.0 - n_dot_v);
		glass_share = glass_reflection(0.0) * grazing;
		color = (1.0 - glass_share) * (color - lit) + (1.0 - GLASS_DIRECT_FRESNEL * grazing) * max(lit - direct_spec, vec3<f32>(0.0)) + direct_spec + glass_share * glass_env;
	}
	// the sky it mirrors, by its roughness (render::environment::prefilter_specular); at any Reflectance above 0 the sharpest
	// level, for the sky specular as for the mirror image: on the scene board's balls (color/SmoothPlastic-reflectance-0.1,
	// -0.5, -0.9 and -1) a blurred sky specular misses the same amount of the clouds' light at each Reflectance.
	// Glass's stays as blurred as its roughness makes it (the scene board's Glass balls at Reflectance 0.1 to 1 show the sky's
	// clouds blurred: color/Glass-reflectance-*, studio-automation sim-53d9d2c)
	let prefiltered = textureSampleLevel(environment_map, linear_sampler, r, select(lod, 0.0, reflectance > 0.0 && shading != SHADING_GLASS)).rgb;
	if (reflectance > 0.0) {
		var image = prefiltered;
		if (shading == SHADING_GLASS) {
			// Glass's mirror is the sky itself tinted as its Fresnel's is, whatever the light on it
			// (glass-client "reflectance": white, black and lavender Glass cubes read the same at every
			// Reflectance under flat light, the sun alone, the sky alone and the default lighting, the
			// rest (1 - Reflectance) of the cube without; white's the sky's own light, black's 0.5 of it)
			image = prefiltered * glass_tint;
		} else {
			let sun_light = frame.sun_color.rgb * shadow * max(dot(n, frame.sun_direction.xyz), 0.0) / PI;
			// (the ambient and the sky's light as the ambient occlusion leaves them: a ball and a block of Reflectance 0.5 in Studio keep, beside a floor, the same share of
			// the mirrored sky as of the ambient light, 0.48-1.00 within 0.01)
			// the mirrored sky is lit as the part's own colour is: its sky light gives up what the sky specular on top reflects (color/SmoothPlastic-reflectance-*'s
			// balls at Reflectance 0.5, 0.9 and 1 were 1.3-2.1 % too bright in red, 1.4-2.7 % in green and 3.0-3.8 % in blue without it)
			let image_kd = vec3<f32>(1.0) - sky_specular * sky_fresnel * sky_loss;
			image = prefiltered * 0.5 * (flat_ambient * occlusion + image_kd * sky_irradiance * (frame.environment.x * occlusion) + sun_light);
		}
		color = mix(color - direct_spec, image, reflectance) + direct_spec;
		if (shading == SHADING_GLASS) {
			glass_mirror = reflectance * image;
		}
	}
	// the sky specular: the prefiltered sky times its Fresnel,
	// s and the fade (ibl-spheres at 150 studs: a white mirror metal shows the default sky at 0.76, a
	// dielectric head-on at 0.034) in the sky's colour (frame.sky_specular_colour, for fits); the
	// closed grid leaves 0.12 of it (lg-terms)
	var specular = (prefiltered * frame.sky_specular_colour.rgb + MIRROR_GLOW) * sky_fresnel * sky_specular * sky_reach;
	// where the grid is closed the surface reflects a room of its own (`closed_room`) in place of the closed grid's share of the
	// sky: linear in v from the open sky's share above (nothing changes where the grid is open)
	if (sky_open < 1.0) {
		specular += (closed_room(r, lod, surface.metalness) - LIGHT_GRID_SPECULAR_FLOOR * prefiltered * frame.sky_specular_colour.rgb) * (sky_fresnel * sky_specular * (1.0 - sky_open));
	}
	// none of it below the high-quality shading (in a branch: the high-quality arithmetic as it is)
	if (sky_drawn < 1.0) {
		specular *= sky_drawn;
	}
	color += specular;
	if (shading == SHADING_GLASS) {
		glass_normal = n;
		glass_facing = n_dot_v;
		glass_sky = glass_env;
		glass_sky_diffuse = sky_diffuse * (1.0 - glass_share) * (1.0 - reflectance);
		glass_glint = direct_spec;
		glass_specular = specular;
		glass_reflected = glass_share * (1.0 - reflectance) * glass_env;
	}
	color += surface.albedo * instance.params.w;
	if ((flags & TEX_EMISSIVE) != 0u) {
		// an emissive mask glows in the part colour (instance.material, with the strength) times the
		// colour map (as decoded, before the textures' loss) times the mask as stored
		// (variant-emission: uniform masks of 76, 130 and 255 emit 0.299, 0.506 and 1 of the full mask; a
		// colour map of 130 cuts it to 0.223; CrackedLava's glow in material-glass); in AlphaMode
		// Transparency the map's alpha fades it with the surface (sa-emission-sweep); in TintMask it takes
		// the tinted colour, Color mixed in by the alpha as the surface's own colour is (tintmask-emission:
		// a texel O / C at alpha 1 under Color C glows as O at alpha 0 within 2 of 255 at strengths 0-4)
		colour_map = select(vec3<f32>(1.0), colour_map, (flags & TEX_COLOR) != 0u);
		// in AlphaMode Overlay the glow takes the overlaid colour: the part colour mixed with the map
		// in Color by the map's alpha (sa-emission-sweep: the portal atlas over black, gray and white
		// parts glows 12 / 42 / 67 of 255 in red, where r-object's map alone read 18-21)
		if ((flags & (TEX_COLOR | TEX_ALPHA_OVERLAY)) == (TEX_COLOR | TEX_ALPHA_OVERLAY)) {
			let overlaid = mix(sqrt(instance.color.rgb), sqrt(colour_map * instance.tint.rgb), texel.a);
			colour_map = overlaid * overlaid;
		}
		color += instance.material.rgb * colour_map * emissive_texel;
	}
	if (soft_seen < 1.0) {
		color *= mix(vec3<f32>(1.0), soft_occlusion(soft_seen, color), frame.outdoor_ambient.w);
	}
	blacked_out = local.blackout;
	return vec4<f32>(color, alpha);
}

// The terrain's water is drawn by entries of its own, `fs_water` and `fs_water_opaque`: no other entry reaches any of it, so no other
// surface's shader carries it (render::pipelines, shared_entries_leave_the_water_out).
// From Studio 0.751 (flat pools under one light at a time, without waves). Its colour, WaterColor squared,
// takes the sun's light whatever the angle it comes from, about as a surface facing it: grey water shows 131 of 255 at Brightness 2
// at 12:00, 15:00 and 16:30, where a plate of its colour shows 142, 101 and 63. The ambient and the sky's light reach it as any
// surface. What is behind it shows by WaterTransparency in linear light (`water_opacity`). Of the two, WaterReflectance times a share gives way to the
// sky it reflects: 0.308 seen from above, more from where n·v is 0.315 down, all of it at the horizon.
const WATER_SUN: f32 = 0.97;
const WATER_AMBIENT: f32 = 0.977;
const WATER_REFLECTED: f32 = 0.308;
const WATER_GRAZING: vec2<f32> = vec2<f32>(1.07, 2.42);
// Its ripples are a loop of normal maps in the user's Studio install (scene::terrain::ripple_maps; the two they are between in the
// colour and emissive slots, instance.tiling.x of the way, .y 0 without an install). Studio lays them 20 studs a tile, upside down
// along X and Z, moved by some tenths of a tile at each corner of the 4-stud grid and mixed between a triangle's three corners. Which
// tenths a corner gets is Studio's own draw, fixed by the place (the same after the cells are filled again); ours is a hash of the
// corner, so that here too the same place always looks the same. Found by
// matching the maps to how the water shifts a striped floor under it: 0.94 correlation over 200 x 200 studs with Studio's draw read
// off the picture, 0.52 with the corners elsewhere on the grid.
// The lean bends what is behind the water by WATER_BEND of the picture's width and height, whatever the depth, distance or view. The
// sky's reflection takes WATER_MIRROR of it (96 % of the pixels of a sky white above and black around fall on the right side), and the
// sun's glint all of it: GGX of width 0.08, on top of the water whatever its colour, WaterTransparency and WaterReflectance.
// The glint fades linearly with the view depth, to none at the level's per-pixel radius (crate::quality::Quality::lit_radius, counted
// from the camera here): a black sea under the sun alone at levels 1 to 21 fades to none at 72 studs at 7, 241 at 10, 590 at 14, 1,064
// at 18 and about 1,200 from 19, and under PrioritizeLightingQuality false at 57 at 11, 237 at 14 and 912 at 18.
const WATER_TILE: f32 = 20.0;
const WATER_GRID: f32 = 4.0;
const WATER_BEND: f32 = 0.05;
const WATER_MIRROR: f32 = 0.25;
const WATER_GLINT: f32 = 0.46;
const WATER_GLINT_ROUGHNESS: f32 = 0.28;

// a corner's move, in tiles: up to nine tenths each way
fn water_corner(corner: vec2<i32>) -> vec2<f32> {
	// (PCG's output step, O'Neill 2014)
	var h = bitcast<u32>(corner.x) * 747796405u + bitcast<u32>(corner.y) * 2891336453u;
	h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
	h = (h >> 22u) ^ h;
	return vec2<f32>(f32(h % 10u), f32((h / 10u) % 10u)) * 0.1;
}

fn water_ripple(instance: u32, at: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec2<f32> {
	let cell = floor(at / WATER_GRID);
	let part = at / WATER_GRID - cell;
	let near = part.x + part.y < 1.0;
	let weights = select(vec3<f32>(part.x + part.y - 1.0, 1.0 - part.y, 1.0 - part.x), vec3<f32>(1.0 - part.x - part.y, part.x, part.y), near);
	var corners = array<vec2<i32>, 3>(vec2<i32>(cell) + select(1, 0, near), vec2<i32>(cell) + vec2<i32>(1, 0), vec2<i32>(cell) + vec2<i32>(0, 1));
	let between = instances[instance].tiling.x;
	var lean = vec2<f32>(0.0);
	for (var i = 0u; i < 3u; i++) {
		let uv = water_corner(corners[i]) - at / WATER_TILE;
		let first = mat_sample_grad(instance, MAT_COLOR, uv, dx, dy).ag;
		let second = mat_sample_grad(instance, MAT_EMISSIVE, uv, dx, dy).ag;
		lean += weights[i] * (mix(first, second, between) * NORMAL_RANGE - 1.0);
	}
	return lean;
}

// The glint's lobe at WATER_GLINT_ROUGHNESS r: GGX of width r² (Walter et al. 2007) under Smith's masking in Schlick's form with
// k = (r + 1)² / 8 (Karis, "Real Shading in Unreal Engine 4", 2013)
fn water_lobe(n_dot_h: f32, n_dot_l: f32, n_dot_v: f32) -> f32 {
	let r = WATER_GLINT_ROUGHNESS;
	let k = (r + 1.0) * (r + 1.0) / 8.0;
	return distribution_ggx(n_dot_h, r * r) * 0.25 / ((n_dot_l * (1.0 - k) + k) * (n_dot_v * (1.0 - k) + k));
}

// Where a point of the water lies in its maps' plane: the ground's, or a side's of the water (own there)
struct WaterPlane {
	// the surface's normal, towards the camera
	n: vec3<f32>,
	at: vec2<f32>,
	// the directions the maps' lean counts along
	right: vec3<f32>,
	up: vec3<f32>,
}
fn water_plane(input: VertexOutput, front_facing: bool) -> WaterPlane {
	var plane: WaterPlane;
	plane.n = normalize(input.world_normal);
	if (!front_facing) {
		plane.n = -plane.n;
	}
	let facing = abs(plane.n);
	let level = facing.y >= max(facing.x, facing.z);
	let across = facing.x > facing.z;
	plane.at = select(select(input.world_position.xy, input.world_position.zy, across), input.world_position.xz, level);
	plane.right = select(select(vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), across), vec3<f32>(-1.0, 0.0, 0.0), level);
	plane.up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), level);
	return plane;
}

struct Water {
	// its own colour, lit
	body: vec3<f32>,
	// the sky it reflects, and the share of the light that gives way to it
	sky: vec3<f32>,
	share: f32,
	glint: vec3<f32>,
	// the ripple's lean along the picture's right and up, as its maps hold it
	lean: vec2<f32>,
}

// `dx`, `dy`: how the place in the maps, in tiles, changes from pixel to pixel
fn shade_water(input: VertexOutput, plane: WaterPlane, dx: vec2<f32>, dy: vec2<f32>) -> Water {
	let instance = instances[input.instance];
	let n = plane.n;
	// (WaterColor is in the vertices, a colour of the part's own in the instance)
	let albedo = select(instance.color.rgb, input.color.rgb * input.color.rgb, (instance.flags.y & TEX_VERTEX_COLOR) != 0u);
	var water: Water;
	let v = normalize(frame.camera_position.xyz - input.world_position);
	let reach = light_grid_sky(input.world_position, n);
	let shadow = sun_shade(input.world_position, n) * cloud_sun(input.world_position);
	let ambient = flat_ambient_light(reach) + light_grid_sky_light(n, sky_light(frame, n), reach.x) * frame.environment.x;
	water.body = albedo * (WATER_AMBIENT * ambient + WATER_SUN / PI * frame.sun_color.rgb * shadow);
	if (instance.tiling.y > 0.0) {
		water.lean = water_ripple(input.instance, plane.at, dx, dy);
	}
	let lean = water.lean.x * plane.right + water.lean.y * plane.up;
	let straight = sqrt(max(1.0 - dot(water.lean, water.lean), 0.0)) * n;
	let mirror = normalize(straight + WATER_MIRROR * lean);
	water.share = instance.params.z * clamp(WATER_GRAZING.x - WATER_GRAZING.y * abs(dot(mirror, v)), WATER_REFLECTED, 1.0);
	water.sky = textureSampleLevel(environment_map, linear_sampler, reflect(-v, mirror), 0.0).rgb;
	let glossy = normalize(straight + lean);
	let l = frame.sun_direction.xyz;
	let h = normalize(l + v);
	let n_dot_l = saturate(dot(glossy, l));
	let fresnel = F0_WATER + (1.0 - F0_WATER) * schlick_rise(saturate(dot(v, h)));
	// (none on water left smooth: the ripples break it up in Studio, where it would be one bright spot)
	let near = saturate(1.0 - (frame.view_proj * vec4<f32>(input.world_position, 1.0)).w / max(frame.quality_shading.z, 1e-3));
	water.glint = instance.tiling.y * near * WATER_GLINT * fresnel * n_dot_l * water_lobe(saturate(dot(glossy, h)), n_dot_l, max(dot(glossy, v), 1e-3)) * shadow * frame.sun_color.rgb;
	return water;
}
const F0_WATER: f32 = 0.04;

// How much of what is behind the water at `position`, seen at the pixel `seen`, it hides, from 1 - WaterTransparency (`opacity`). By depth into the view, in
// studs: every stud from the water to what is behind it takes 0.00048 of the light away, as far as 500 studs from the camera (so the
// sky shows less than a floor near under the water), and from 250 studs off the water itself closes, to nothing seen through it at 500
// (black water over white floors and the sky at 33 distances and depths, Studio 0.751). Not measured before an orthographic camera.
const WATER_DEPTH_LOSS: f32 = 0.00048;
const WATER_CLOSES: vec2<f32> = vec2<f32>(250.0, 500.0);
fn water_opacity(opacity: f32, position: vec4<f32>, seen: vec2<i32>) -> f32 {
	if (frame.fog.w > 0.0) {
		return opacity;
	}
	let near = frame.camera_position.w;
	let own = near / max(position.z, 1e-9);
	let behind = near / max(textureLoad(scene_depth, seen, 0), 1e-9);
	let under = max(min(behind, WATER_CLOSES.y) - own, 0.0);
	return saturate(opacity + WATER_DEPTH_LOSS * under + saturate((own - WATER_CLOSES.x) / (WATER_CLOSES.y - WATER_CLOSES.x)));
}

// The water at `opacity` over the light behind it
fn water_light(water: Water, opacity: f32, behind: vec3<f32>) -> vec3<f32> {
	return mix(mix(behind, water.body, opacity), water.sky, water.share) + water.glint;
}

// Water that shows what is behind it, in the see-through pass over the copy of the opaque scene as Glass is
@fragment
fn fs_water(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
	let plane = water_plane(input, front_facing);
	let dx = dpdx(plane.at) / WATER_TILE;
	let dy = dpdy(plane.at) / WATER_TILE;
	let water = shade_water(input, plane, dx, dy);
	// what the ripple bends into view, held at the picture's edge; nothing nearer than the water, and nothing at all where Glass
	// bends nothing either (frame.counts.w bit 3, below quality level 16: recorded at every level from 1 to 21, Studio's ripples bend
	// from 16 on, and at 15 what little shows through the water stands straight)
	let extent = vec2<f32>(textureDimensions(scene_color));
	var at = clamp(input.clip.xy + WATER_BEND * extent * vec2<f32>(-water.lean.x, water.lean.y), vec2<f32>(0.5), extent - 0.5);
	if ((frame.counts.w & 4u) != 0u || textureLoad(scene_depth, vec2<i32>(at), 0) > input.clip.z) {
		at = input.clip.xy;
	}
	let through = textureSampleLevel(scene_color, linear_sampler, at / extent, 0.0);
	let opacity = water_opacity(instances[input.instance].color.a, input.clip, vec2<i32>(at));
	let shown = fade(input, vec4<f32>(water_light(water, opacity, through.rgb * through.rgb), 1.0));
	return vec4<f32>(sqrt(max(shown.rgb, vec3<f32>(0.0))), max(through.a, opacity));
}

// Water at a WaterTransparency of 0, in the opaque pass: nothing behind it is read
@fragment
fn fs_water_opaque(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
	let plane = water_plane(input, front_facing);
	let dx = dpdx(plane.at) / WATER_TILE;
	let dy = dpdy(plane.at) / WATER_TILE;
	let water = shade_water(input, plane, dx, dy);
	let shown = fade(input, vec4<f32>(water_light(water, 1.0, vec3<f32>(0.0)), 1.0));
	return vec4<f32>(sqrt(max(shown.rgb, vec3<f32>(0.0))), 1.0);
}

// Whether the alpha of a part's colour map (not overlaid, nor a TintMask's) is its coverage: not a built-in pack's, nor
// where it is ignored (TEX_ALPHA_IGNORED); a MaterialVariant's, tiled as a material is, in AlphaMode Transparency alone.
fn alpha_is_coverage(flags: u32) -> bool {
	return (flags & TEX_ALPHA_IGNORED) == 0u && (flags & (TEX_MATERIAL | TEX_ALPHA_TRANSPARENCY)) != TEX_MATERIAL;
}

// A surface's alpha alone, as `shade_surface` leaves it, for the passes that keep or drop a fragment by it and
// draw no colour (the depth, coverage and occlusion prepasses): the part's, its vertices' in a ViewportFrame,
// and its own colour map's where that map is coverage (not under a built-in pack, a TintMask, an Overlay or
// TEX_ALPHA_IGNORED), read at the same coordinate with the same gradients; ForceField's with its glow. None of
// the maps, lights, sky or fog those passes shaded before, for an alpha that is the same to the bit.
fn surface_alpha(input: VertexOutput) -> f32 {
	let instance = instances[input.instance];
	let flags = instance.flags.y;
	var alpha = instance.color.a;
	if ((flags & TEX_VERTEX_ALPHA) != 0u) {
		alpha *= input.color.a;
	}
	// the coordinate's derivatives above the branch, as in shade_surface
	let coordinates = material_coordinates(input, instance, false);
	if (instance.flags.x == SHADING_FORCEFIELD) {
		let view = normalize(frame.camera_position.xyz - input.world_position);
		var band = 0.0;
		if ((flags & TEX_COLOR) != 0u) {
			band = forcefield_band(material_texel(input.instance, MAT_COLOR, coordinates.uv, coordinates.organic, coordinates.wang));
		}
		return forcefield(vec3<f32>(0.0), 0.0, alpha, abs(dot(normalize(input.world_normal), view)), depth_gap(input.clip), band).a;
	}
	if ((flags & TEX_COLOR) != 0u && (flags & (TEX_ALPHA_OVERLAY | TEX_ALPHA_TINTMASK)) == 0u && alpha_is_coverage(flags)) {
		if ((flags & TEX_ISOTROPIC) != 0u) {
			alpha *= own_texture(input.instance, coordinates.uv, coordinates.organic.dx, coordinates.organic.dy).a;
		} else {
			alpha *= material_texel(input.instance, MAT_COLOR, coordinates.uv, coordinates.organic, coordinates.wang).a;
		}
	}
	return alpha;
}

// A surface's colour as seen through the Atmosphere or the fog (Neon and unlit surfaces too:
// atmosphere-explore's Neon tiles fade like any part), at most EXPOSED_CAP once exposed, before it
// blends or the MSAA resolve averages it (transparent Neon at 7.84: neon-transparency)
fn shade(input: VertexOutput, front_facing: bool, occluded: bool, is_decal: bool) -> vec4<f32> {
	return fade(input, shade_surface(input, front_facing, occluded, is_decal));
}

fn fade(input: VertexOutput, surface: vec4<f32>) -> vec4<f32> {
	var shaded = surface;
	if (frame.atmosphere.w > 0.0) {
		shaded = vec4<f32>(atmosphere_fog(frame, faded_map, linear_sampler, input.world_position, shaded.rgb, 0.0), shaded.a);
	} else if (frame.fog.z > 0.5) {
		shaded = vec4<f32>(linear_fog(frame, input.world_position, shaded.rgb, 0.0), shaded.a);
	}
	// a local light's Color channel it cannot light with leaves that channel black, whatever else lights the point and
	// however much haze lies before it
	let shown = select(shaded.rgb, vec3<f32>(0.0), blacked_out > vec3<f32>(0.5));
	return vec4<f32>(min(shown, vec3<f32>(EXPOSED_CAP / frame.environment.z)), shaded.a);
}

// The fixed noise a Roblox client gives a surface, up to half a step of its scene target either way in √light (render::SCENE_STEP):
// interleaved gradient noise (Jorge Jimenez's talk on the post processing of Call of Duty: Advanced Warfare, SIGGRAPH 2014) at the
// pixel's centre in the window, the same in all three channels and in every picture. Parts have it in every material but Glass and
// ForceField, Neon too, and so do Decals and Textures; a see-through one has its own share of it. Terrain and its water, particles,
// beams, GUIs and the sky have none.
fn grain(input: VertexOutput) -> f32 {
	let instance = instances[input.instance];
	let shading = instance.flags.x;
	if (!(shading == SHADING_STANDARD || shading == SHADING_NEON || shading == SHADING_JOINT) || instance.flags.w == UV_TERRAIN) {
		return 0.0;
	}
	return (fract(52.9829189 * fract(dot(input.clip.xy, vec2<f32>(0.06711056, 0.00583715)))) - 0.5) * frame.fog_color.w;
}

// What a surface writes: its √light with the noise
fn grained(root: vec3<f32>, input: VertexOutput) -> vec3<f32> {
	return max(root + grain(input), vec3<f32>(0.0));
}

// The scene target holds √x (Roblox blends in its gamma-2 space: a transparent surface over a
// background gives (a·√src + (1-a)·√dst)², neon-transparency); the resolve squares it back.
// In a ViewportFrame a MeshPart's FileMesh vertex alpha is the image's, premultiplied (render::guis
// windows; an effect's masks, Studio captures of its rift: geometry of vertex alpha 0 is a
// hole through the frame's own background that still hides what lies behind it there, its decals
// drawn over it).
@fragment
fn fs_opaque(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
	let surface = shade_surface(input, front_facing, true, false);
	let shaded = fade(input, vec4<f32>(settled_glass(input, surface.rgb), surface.a));
	let alpha = select(1.0, input.color.a, (instances[input.instance].flags.y & TEX_VERTEX_ALPHA) != 0u);
	let root = sqrt(max(glass_left_sky(input, shaded.rgb), vec3<f32>(0.0)));
	return vec4<f32>(grained(root, input) * alpha, alpha);
}

// fs_opaque for the mobile path (render::mobile_fast_from_env; Mali-G71 spills registers on the full shader): the
// draws render::is_simple_opaque lets through, in views render::lean_opaque_view lets through (no local lights,
// Atmosphere or ViewportFrame; every part at the high quality, per pixel). Anything else draws with fs_opaque, so
// this reads no surface atlas, TintMask or Neon map. Material maps are read as fs_opaque reads them (smooth_mips);
// render::mobile_tests bounds the difference.
@fragment
fn fs_opaque_simple(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
	let instance = instances[input.instance];
	let flags = instance.flags.y;
	let shading = instance.flags.x;
	var base = instance.color.rgb;
	if ((flags & TEX_VERTEX_TINT) != 0u) {
		base *= input.color.rgb * input.color.rgb;
	}
	if ((flags & TEX_VERTEX_COLOR) != 0u) {
		base = input.color.rgb * input.color.rgb;
	}
	if (shading == SHADING_NEON) {
		// (under LightingStyle Soft the occlusion takes its glow as any light, as shade_surface's: soft_occlusion)
		var glow = base * base * instance.params.w;
		if ((frame.counts.w & 2u) != 0u) {
			let seen = kept_light(input.clip.xy);
			glow *= mix(vec3<f32>(1.0), soft_occlusion(seen, glow), frame.outdoor_ambient.w);
		}
		var c = glow + frame.ambient.w;
		if (frame.fog.z > 0.5) {
			c = linear_fog(frame, input.world_position, c, 0.0);
		}
		c = min(c, vec3<f32>(EXPOSED_CAP / frame.environment.z));
		return vec4<f32>(grained(sqrt(max(c, vec3<f32>(0.0))), input), 1.0);
	}
	var roughness = clamp(instance.params.x, 0.0, 1.0);
	var metalness = instance.params.y;
	let gn = normalize(input.world_normal) * select(-1.0, 1.0, front_facing);
	var n = gn;

	if ((flags & (TEX_COLOR | TEX_NORMAL | TEX_METALNESS | TEX_ROUGHNESS)) != 0u) {
		let mf = material_frame(input, instance);
		let tiles = mf.studs / max(instance.size.w, 1e-3);
		let uv = select(input.uv, tiles + instance.tiling.xy, (flags & TEX_MATERIAL) != 0u);
		if ((flags & TEX_COLOR) != 0u) {
			let raw = smooth_mips(input.instance, MAT_COLOR, uv);
			var tex = raw.rgb * raw.rgb * TEXTURE_ALBEDO_SCALE;
			if ((flags & TEX_SRGB) != 0u) {
				tex = srgb_to_linear(raw.rgb) * MAP_ALBEDO_SCALE;
			}
			base *= tex;
		}
		if ((flags & TEX_ROUGHNESS) != 0u) {
			roughness = clamp(smooth_mips(input.instance, MAT_ROUGHNESS, uv).r, 0.0, 1.0);
		}
		if ((flags & TEX_METALNESS) != 0u) {
			metalness = smooth_mips(input.instance, MAT_METALNESS, uv).r;
		}
		if ((flags & TEX_NORMAL) != 0u) {
			let ns = smooth_mips(input.instance, MAT_NORMAL, uv);
			var nv = ns.xyz * NORMAL_RANGE - 1.0;
			if ((flags & (TEX_NORMAL_DXT5NM | TEX_NORMAL_RG)) != 0u) {
				let xy = select(ns.rg, vec2<f32>(ns.a, ns.g), (flags & TEX_NORMAL_DXT5NM) != 0u) * NORMAL_RANGE - 1.0;
				nv = vec3<f32>(xy, sqrt(saturate(1.0 - dot(xy, xy))));
			}
			if ((flags & TEX_MATERIAL) != 0u) {
				nv = vec3<f32>(nv.xy * instance.specular.w, nv.z);
			}
			var t = normalize(input.world_tangent.xyz - n * dot(n, input.world_tangent.xyz));
			var b = cross(n, t) * input.world_tangent.w;
			if ((flags & TEX_MATERIAL) != 0u && dot(mf.u_axis, mf.u_axis) > 0.5) {
				let u_w = (instance.model * vec4<f32>(mf.u_axis, 0.0)).xyz;
				let up_w = (instance.model * vec4<f32>(mf.up_axis, 0.0)).xyz;
				t = normalize(u_w - n * dot(n, u_w) + vec3<f32>(1e-6, 0.0, 0.0));
				b = cross(n, t) * select(-1.0, 1.0, dot(cross(n, t), up_w) >= 0.0);
			}
			n = normalize(t * nv.x + b * nv.y + n * nv.z);
		}
	}

	let fade = specular_fade(input.world_position);
	let spec_scale = frame.environment.y;
	let eff_metal = fade.y * metalness * spec_scale;
	let sky_spec = fade.x * spec_scale;
	let f0 = mix(vec3<f32>(instance.specular.x), base, eff_metal);

	var surface: Surface;
	surface.albedo = base;
	surface.roughness = roughness;
	surface.metalness = eff_metal;
	surface.f0 = instance.specular.x;
	surface.specular_f0 = f0;
	surface.sky_share = sky_spec;
	surface.diffuse_weight = (1.0 - eff_metal) * (vec3<f32>(1.0) - sky_spec * f0);
	surface.glossy = 1.0;

	let v = normalize(frame.camera_position.xyz - input.world_position);
	let lg = light_grid_sky(input.world_position, gn);
	let sky_open = lg.x;
	let shadow = sun_shade(input.world_position, gn) * cloud_sun(input.world_position);
	var color = direct_light(surface, n, v, frame.sun_direction.xyz, frame.sun_color.rgb * shadow, 0.0, false, false).light;
	let away = -dot(n, frame.sun_direction.xyz);
	if (away > 0.0) {
		color += surface.diffuse_weight * base / PI * away * frame.color_shift_bottom.rgb;
	}
	let n_dot_v = max(dot(n, v), 1e-4);
	let flat_amb = flat_ambient_light(lg);
	var occ = kept_light(input.clip.xy);
	// under LightingStyle Soft the occlusion acts on all the light at the end instead (soft_occlusion, as shade_surface's)
	let soft_seen = occ;
	let soft = (frame.counts.w & 2u) != 0u;
	if (soft) {
		occ = 1.0;
	}
	occ = mix(1.0, occ, frame.outdoor_ambient.w);
	color += max(base * flat_amb * occ, vec3<f32>(frame.ambient.w));

	let sky_reach = LIGHT_GRID_SPECULAR_FLOOR + (1.0 - LIGHT_GRID_SPECULAR_FLOOR) * sky_open * frame.light_grid_scale.w;
	let lod = min(SPECULAR_LOD_BIAS + SPECULAR_LOD_SCALE * roughness, frame.environment.w);
	let brdf = textureSampleLevel(brdf_lut, linear_sampler, vec2<f32>((lod + SKY_FRESNEL_LOD_OFFSET) / frame.environment.w, n_dot_v), 0.0).rg;
	let sky_fresnel = mix(sky_fresnel_by_angle(n_dot_v), 1.0, eff_metal)
		* (f0 * brdf.x + brdf.y) / max(brdf.x + brdf.y, 1e-4);
	let sky_irr = light_grid_sky_light(n, sky_light(frame, n), sky_open);
	let sky_kd = (1.0 - eff_metal) * (vec3<f32>(1.0) - sky_spec * sky_fresnel);
	color += sky_kd * base * sky_irr * (frame.environment.x * occ);

	let r = reflect(-v, n);
	let pref = textureSampleLevel(environment_map, linear_sampler, r, lod).rgb;
	var spec = pref * frame.sky_specular_colour.rgb * sky_fresnel * sky_spec * sky_reach;
	if (sky_open < 1.0) {
		spec += (closed_room(r, lod, eff_metal) - LIGHT_GRID_SPECULAR_FLOOR * pref * frame.sky_specular_colour.rgb) * (sky_fresnel * sky_spec * (1.0 - sky_open));
	}
	color += spec + base * instance.params.w;
	if (soft && soft_seen < 1.0) {
		color *= mix(vec3<f32>(1.0), soft_occlusion(soft_seen, color), frame.outdoor_ambient.w);
	}
	if (frame.fog.z > 0.5) {
		color = linear_fog(frame, input.world_position, color, 0.0);
	}
	color = min(color, vec3<f32>(EXPOSED_CAP / frame.environment.z));
	return vec4<f32>(grained(sqrt(max(color, vec3<f32>(0.0))), input), 1.0);
}

// A Glass MeshPart in the world at Transparency 0 under a FileMesh vertex alpha a is Glass of Transparency 1 - a drawn with
// the opaque parts, behind it nothing but its own last picture: it settles where that picture, tinted, and its own light make
// it again (glass-order in Studio 0.751: green Glass at a 0.1 and 0.35 reads 5 / 12 / 5 and 2 / 5 / 2 before a wall and before
// the sky alike, the light it adds the same in all three channels; white Glass, which passes all of it, keeps a grey that
// depends on how long it has been drawn, so no more than GLASS_SETTLED is passed here)
const GLASS_SETTLED: f32 = 0.97;
fn settled_glass(input: VertexOutput, surface: vec3<f32>) -> vec3<f32> {
	if ((instances[input.instance].flags.y & TEX_GLASS_VERTEX) == 0u || input.color.a >= 1.0) {
		return surface;
	}
	let light = glass_light(1.0 - input.color.a, surface, glass_colour(input));
	return light.own / (vec3<f32>(1.0) - min(light.passed, vec3<f32>(GLASS_SETTLED)));
}

// At a 0 it adds no light and passes all: it keeps whatever its place showed before, which a still cannot know; r-object shows the sky
fn glass_left_sky(input: VertexOutput, color: vec3<f32>) -> vec3<f32> {
	if ((instances[input.instance].flags.y & TEX_GLASS_VERTEX) == 0u || input.color.a > 0.0) {
		return color;
	}
	let view = normalize(input.world_position - frame.camera_position.xyz);
	var sky = textureSampleLevel(environment_map, linear_sampler, view, 0.0).rgb;
	// (the sky that lights surfaces, not the dimmer one they mirror: the chain distant ones fade into holds it at these hours)
	if (frame.sky_specular_colour.w > 0.5) {
		sky = textureSampleLevel(faded_map, linear_sampler, view, 0.0).rgb;
	}
	return sky;
}

// a decal's opacity, 1 - Transparency times its texel's alpha, stops at 1 (vfx-decal-negative)
@fragment
fn fs_decal(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
	// drawn with the transparent surfaces: under LightingStyle Realistic the occlusion of the part under it is not on it (a client's Decals stay
	// flat through contacts where their parts darken, fixtures/oblique-textures.luau)
	let shaded = shade(input, front_facing, false, true);
	let alpha = saturate(shaded.a);
	return vec4<f32>(grained(sqrt(max(shaded.rgb, vec3<f32>(0.0))), input) * alpha, alpha);
}

@fragment
fn fs_transparent(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
	let shaded = shade(input, front_facing, false, false);
	// premultiplied alpha, in √x
	return vec4<f32>(grained(sqrt(max(shaded.rgb, vec3<f32>(0.0))), input) * shaded.a, shaded.a);
}

struct BallOutline {
	@location(0) color: vec4<f32>,
	@builtin(frag_depth) depth: f32,
}

// A SelectionSphere's outline: its mesh covers a pixel's samples, and the ray through the pixel's centre decides whether it shows and
// how deep, against the true ball inside the mesh, less the rays that pass its middle nearer than instance.texture.y of its radius
// (scene::adornments::outline, where the recordings are named)
@fragment
fn fs_ball_outline(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> BallOutline {
	let instance = instances[input.instance];
	// from the pixel, not from the mesh's world position: that one runs off on a triangle seen edge on
	let ndc = input.clip.xy * frame.viewport.zw * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
	let to_x = vec3<f32>(frame.view_proj[0].x, frame.view_proj[1].x, frame.view_proj[2].x);
	let to_y = vec3<f32>(frame.view_proj[0].y, frame.view_proj[1].y, frame.view_proj[2].y);
	let forward = vec3<f32>(frame.view_proj[0].w, frame.view_proj[1].w, frame.view_proj[2].w);
	var ray = normalize(cross(to_x - ndc.x * forward, to_y - ndc.y * forward));
	ray *= sign(dot(ray, forward));
	let middle = instance.model[3].xyz - frame.camera_position.xyz;
	let radius = 0.5 * length(instance.model[0].xyz);
	let along = dot(ray, middle);
	let aside = middle - ray * along;
	let near = dot(aside, aside);
	let within = radius * radius - near;
	let hit = ray * (along - sqrt(max(within, 0.0)));
	let hole = instance.texture.y * radius;
	if (within <= 0.0 || dot(hit, ray) <= 0.0 || near < hole * hole) {
		discard;
	}
	let shaded = shade(input, front_facing, false, false);
	let clip = frame.view_proj * vec4<f32>(frame.camera_position.xyz + hit, 1.0);
	var output: BallOutline;
	output.color = vec4<f32>(sqrt(max(shaded.rgb, vec3<f32>(0.0))) * shaded.a, shaded.a);
	output.depth = clip.z / clip.w;
	return output;
}

// Glass shows the opaque scene through it, bent. Up to Transparency 1 the pixel shows what lies GLASS_DEPTH studs past the
// surface along the view's ray, the ray first turned against the normal: the point P + GLASS_DEPTH (v - b (n + (n·v) v)), v the ray's
// direction from the camera and n + (n·v) v the shading normal's part across it, projected onto the screen. How far it turns goes by the
// Transparency, b = GLASS_BEND (1 - T'²), and the Glass clears towards its silhouette: T' = mix(T, 1, GLASS_RIM (1 - n·v)²). Each screen
// coordinate of the move is then taken times 1 - |x|³ of the pixel's own place x (-1 to 1) on that axis (glass-client "offaxis": 3-stud panes
// facing the camera 5 to 15 studs aside). The depth being fixed, a near pane moves more on the screen than a far one, in the measure the
// recordings show from 7 to 23 studs. (Studio-automation, sim-53d9d2c: the four numbers are the closest of a scan over 38 scene board cases with
// Glass at T 0.19 to 0.99, Balls, Blocks and Cylinders. Against the law before it, a push of 0.81 (1 - T²) (z / 10)^0.35 cos^0.25 studs at the
// Glass's own depth z, 50 of the 58 board pictures it changes come closer and 7 go further, their mean error 12.1 -> 7.5 levels where the two
// differ; among the 47 cases the scan did not use, 20 closer and 4 further, 10.9 -> 7.1.) Below graphics quality level 16 nothing moves. Past
// Transparency 1 (a Highlight keeps such Glass drawn, scene::extract) it pushes what is behind
// outward, k = -2.36 (T - 1) min(1 + 0.32 (T - 1), sqrt(1 + 0.95 (T - 1))), p = 0.3 + 0.3 (T - 1)
// up to T 4 and 0.15 more per unit of T beyond, at most 3.5, θ then the normal's angle to the
// direction to the camera (glass-highlight: k -0.59 / -1.30 / -3.03 / -7.74 / -21, p 0.35 / 0.40 /
// 0.55 / 0.95 / 1.5 at T 1.25 / 1.5 / 2 / 3 / 5; glass-bubble-law, -mesh, -geometry and -scale,
// Balls and an inside-out bubble sphere before coded stripes: k 6.8 / 20 / 43 / 58 / 200 / 370 /
// 930 at T 3 / 5 / 7 / 10 / 15 / 30 / 55, a 6- and a 26-stud sphere's centres magnifying -20 and
// -4.1 times at T 10, k 65 both; the 26-stud one's push still falls past 90 degrees from the axis,
// to nothing at its silhouette, 17.6 / 13.0 / 7.7 / 2.5 studs at n·v 0.51 / 0.36 / 0.23 / 0.07).
// Each screen coordinate of the sample on its own: one off the screen takes the pixel's own; under
// the bubbles' law (past T 4) one on it is held within GLASS_REACH of the point GLASS_REACH_CENTRE
// of the way from the screen's centre to the pixel (glass-bubble-law and -mesh: the runs across
// fall back where those up and down do, turned by 90 degrees; glass-quirks' balls at T 3 closer
// without it; the inside-out sphere at T 5 lands 75 px of its middle on the one stripe 248-293 px
// out, 158-203 up and down; glass-bubble-scale's 26-stud sphere at T 10 at most 238-279 px out at
// 240 px from the centre, 279-320 at 140): so such bubbles show Studio's rings, the held samples
// sweeping to the window's edge between the rim and the middle, whose samples leave the screen. A
// sample on an opaque surface in front of the glass takes the pixel's own (glass-sides: the black
// ball inside an inside-out sphere never shows through its far half; the bubble attacks: the floor
// nearer than the far half where its samples pushed down land). Transparent parts, particles, beams
// and other Glass behind it do not show (glass-compose: each hidden on the half behind the pane, an
// opaque Neon block seen whole), so it replaces what is behind it.
const GLASS_DEPTH: f32 = 4.5;
const GLASS_BEND: f32 = 0.25;
const GLASS_RIM: f32 = 0.8;
// What is close behind the Glass moves less: the push grows with the gap between the Glass and what it samples there, whole from this many
// studs on (coplanar/decal-under-flush-Glass, a block 0.2 studs behind a pane's face, shows about a quarter of it, and a Neon block 1 stud inside a
// Glass ball most of it). The gap at the pixel's own place is the wrong one: the floor a pane stands on would hold back the push above it.
// The share of the push recordings show: 0.24 at a gap of 0.2 studs (the flush pane), 0.54 at 0.6 (a Neon ball at the middle of a Glass one, unmodified
// Studio in Edit mode), 0.85 and 0.94 at 0.85 (cross/neon-behind-glass-t0.3, -t0.7), all of it from 1.2. Of ramps to 0.8, 1.0, 1.1 and 1.2 studs the one to
// 1.0 is the closest on six scene board cases (studio-automation sim-53d9d2c): 17.5, 15.2, 15.4 and 16.1 % of their pixels past the recordings' spread, summed.
const GLASS_REFRACTION_GAP: f32 = 1.0;
const GLASS_PAST: f32 = 2.36;
const GLASS_PAST_LOW_GROWTH: f32 = 0.32;
const GLASS_PAST_GROWTH: f32 = 0.95;
const GLASS_PAST_FALLOFF_FROM: f32 = 0.3;
const GLASS_PAST_LOW_FALLOFF: f32 = 0.3;
const GLASS_PAST_JOIN: f32 = 3.0;
const GLASS_PAST_FALLOFF: f32 = 0.15;
const GLASS_PAST_FALLOFF_MAX: f32 = 3.5;
const GLASS_REACH: f32 = 0.18;
const GLASS_REACH_CENTRE: f32 = 0.25;

// From T = 0.5 up Glass multiplies the radiance behind by mix(c, 1, 2T - 1) per channel, c its
// colour (0..1 as stored), and adds no surface (material-glass: 5-stud panes over coloured stripes,
// the stripes seen through each pane against the same stripes beside it; white 0.99 x at 0.5, 0.7
// and 0.9; red's green 0.00 / 0.39 / 0.78 x; blue (13, 105, 172) at 0.5 0.05 / 0.40 / 0.66 x), and
// passes 1 - F of it, F = (1 - T²) 0.97 (1 - n·v)², none head-on (glass-fresnel: balls over a gray
// Neon panel pass 0.96 / 0.91 / 0.83 / 0.72 / 0.59 of it at r / R 0.6 / 0.75 / 0.85 / 0.925 / 0.97 at
// T 0.5, losses 1 - T² scales to T 0.8, fit rms 0.005 over T 0.5-0.9), reflecting the sky by
// glass_reflection (below), with the sun's and local lights' glint at full strength whatever T (the
// glint the same size at T 0.5 to 1; an effect's rings are a PointLight's glint on eight nested
// spheres). Below 0.5 it blends linearly: out = (1 - 2T)² s + (1 - 2T) spec + 2T (1 - F) c d + R sky +
// glint, s the surface as if opaque with the sky's diffuse light on it cut by a further 1 - 2T, spec its
// sky specular, R glass_reflection's share, d what is behind (glass-low: facing panes
// over gray Neon and black pass 0.200 / 0.407 / 0.604 / 0.806 / 0.903 of what is behind at T 0.1 /
// 0.2 / 0.3 / 0.4 / 0.45, 2T, balls 2T (1 - F) ring by ring, reflecting 0.4-1.2 F of the sky at
// their rims; glass-low-light: the opaque pane's light shows by 0.641 / 0.360 / 0.161 / 0.040 /
// 0.012 under flat Ambient, the sun or OutdoorAmbient alone, (1 - 2T)², and by 0.513 / 0.217 /
// 0.064 / 0.007 / 0.003 under the sky's diffuse light alone, (1 - 2T)³; material-glass's stripes
// through its T 0.3 pane in flat light 0.597 behind + 0.161 s, rms 0.0006 over six stripe colours,
// linear and not in √ space). Past Transparency 1 the tint stays white and the sky's reflection off
// (glass-quirks: balls at T 1 / 1.5 / 3 with disabled Highlights show only the glint over a black
// wall). The target holds √x.
const GLASS_FRESNEL: f32 = 0.97;
// The sky Glass reflects, by its own Fresnel, (1 - n·v)² times GLASS_REFLECTION (1 - T) from Transparency
// 0.5 and GLASS_REFLECTION / 2 below, opaque Glass too, whatever EnvironmentSpecularScale (glass-client
// "fresnel": white Glass Balls over a black wall from T 0.5 to 0.9 reflect 1.21 / 1.14 / 1.07 / 1.03 / 0.98
// times the old (1 - T²) law's sky, (1 - T) / (1 - T²) to 2 %; black ones' rims from T 0 to 0.4 as at 0.5;
// glass-fresnel and glass-low in Studio 1.07-1.14 times the old law at T 0.3-0.6), tinted by
// mix(GLASS_TINT_FLOOR, 1, albedo); what it passes still loses GLASS_FRESNEL (1 - T²) (1 - n·v)²
// (glass-fresnel). Nothing past 1.
const GLASS_REFLECTION: f32 = 1.6;
// Black Glass reflects 0.48 of what white does (glass-client "fresnel" reads the same). 0.5, 0.48, 0.46 and 0.44 were tried on the scene
// board's color/Glass-reflectance-0.1, -0.5, -0.9 and -1 (studio-automation sim-53d9d2c): 71.7, 57.3, 61.2 and 76.3 % of their pixels past the
// recordings' spread, summed; on 184 other cases with Glass whose two recordings agree 0.48 is closer in 22 and further in 7
const GLASS_TINT_FLOOR: f32 = 0.48;
const GLASS_DIRECT_FRESNEL: f32 = 0.8;
const GLASS_MIRROR_FADE: f32 = 0.8;
fn glass_reflection(t: f32) -> f32 {
	return GLASS_REFLECTION * min(0.5, max(1.0 - t, 0.0));
}

// Glass's own light at Transparency `t` (its lit `surface`, as shading it just left it, its reflection and highlight), and
// the share of what is behind it that it passes, `c` its tint
struct GlassLight {
	own: vec3<f32>,
	passed: vec3<f32>,
}

fn glass_light(t: f32, surface: vec3<f32>, c: vec3<f32>) -> GlassLight {
	let grazing = (1.0 - glass_facing) * (1.0 - glass_facing);
	// what it passes loses F = GLASS_FRESNEL (1 - T²) (1 - n·v)²; the sky it reflects is glass_reflection(T) (1 - n·v)²
	let fresnel = GLASS_FRESNEL * grazing * max(1.0 - t * t, 0.0);
	let reflected = glass_reflection(t) * grazing;
	var light: GlassLight;
	if (t >= 0.5) {
		let tint = mix(c, vec3<f32>(1.0), saturate(2.0 * t - 1.0));
		light.own = reflected * glass_sky + glass_glint;
		light.passed = (1.0 - fresnel) * tint;
	} else {
		// the surface's light by (1 - 2T)², the sky's diffuse light on it by a further 1 - 2T, its sky
		// specular by 1 - 2T, its Reflectance's mirror image by (1 - 2T)^GLASS_MIRROR_FADE (glass-client
		// "fresnel": the sky specular a black Ball's middle shows at EnvironmentSpecularScale 1 falls as
		// 1 - 2T, a white one's light under flat Ambient as (1 - 2T)²; "reflectance": lavender cubes at
		// Transparency 0.1 and 0.3 keep 0.89 and 0.43 of the mirror image at 0)
		let cover = (1.0 - 2.0 * t) * (1.0 - 2.0 * t);
		let body = surface - glass_glint - glass_specular - glass_mirror - glass_reflected;
		let shown = cover * max(body - 2.0 * t * glass_sky_diffuse, vec3<f32>(0.0));
		light.own = shown + (1.0 - 2.0 * t) * glass_specular + pow(1.0 - 2.0 * t, GLASS_MIRROR_FADE) * glass_mirror + reflected * glass_sky + glass_glint;
		light.passed = 2.0 * t * (1.0 - fresnel) * c;
	}
	return light;
}

// What Glass tints the scene behind it by: its colour, and on a MeshPart its FileMesh's vertex colour as stored
// (glass-order in Studio 0.751: 28 panels before a wall miss by 1.8 of 255 on average so, by 4.0 with it squared)
fn glass_colour(input: VertexOutput) -> vec3<f32> {
	let instance = instances[input.instance];
	return sqrt(instance.color.rgb) * select(vec3<f32>(1.0), input.color.rgb, (instance.flags.y & TEX_VERTEX_TINT) != 0u);
}

@fragment
fn fs_glass(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
	let instance = instances[input.instance];
	var t = 1.0 - instance.color.a;
	if (t < 1.0 && (instance.flags.y & TEX_GLASS_VERTEX) != 0u) {
		// a MeshPart's FileMesh vertex alpha scales its opacity (glass-order in Studio 0.751: at alpha 0 the wall behind it as it is)
		t = 1.0 - instance.color.a * input.color.a;
	}
	// shading the surface leaves its normal, reflection and glint (glass_normal and the rest)
	// (unfogged: the finished colour takes the fog below)
	let surface = shade_surface(input, front_facing, false, false);
	// the view's axis: the w row of the view-projection
	let forward = normalize(vec3<f32>(frame.view_proj[0].w, frame.view_proj[1].w, frame.view_proj[2].w));
	let past = max(t - 1.0, 0.0);
	// (frame.fog.w: how far behind its place an orthographic camera is drawn from)
	let depth = max(abs(dot(input.world_position - frame.camera_position.xyz, forward)) - frame.fog.w, 0.1);
	let size = vec2<f32>(textureDimensions(scene_color));
	let own = input.clip.xy / size;
	// what the pixel shows, a point of the world, and how much of the way to it each screen coordinate goes
	var seen = input.world_position;
	var share = vec2<f32>(1.0);
	if (t <= 1.0) {
		let ray = normalize(input.world_position - frame.camera_position.xyz);
		let rim = 1.0 - saturate(glass_facing);
		let clear = mix(t, 1.0, GLASS_RIM * rim * rim);
		seen += GLASS_DEPTH * (ray - GLASS_BEND * (1.0 - clear * clear) * (glass_normal + ray * glass_facing));
		let place = abs(own * 2.0 - vec2<f32>(1.0));
		share -= place * place * place;
	} else {
		// glass-highlight's law up to T 4, where the bubbles' meets it; the falloff follows n·v, the normal against the direction to
		// the camera
		let strength = GLASS_PAST * past * min(1.0 + GLASS_PAST_LOW_GROWTH * past, sqrt(1.0 + GLASS_PAST_GROWTH * past));
		let low = GLASS_PAST_FALLOFF_FROM + GLASS_PAST_LOW_FALLOFF * min(past, GLASS_PAST_JOIN);
		let falloff = min(low + GLASS_PAST_FALLOFF * max(past - GLASS_PAST_JOIN, 0.0), GLASS_PAST_FALLOFF_MAX);
		seen += (glass_normal - forward * dot(glass_normal, forward)) * (strength * pow(max(glass_facing, 1e-4), falloff));
	}
	let moved = frame.view_proj * vec4<f32>(seen, 1.0);
	var uv = own + share * (vec2<f32>(0.5, -0.5) * (moved.xy / max(moved.w, 1e-6)) + vec2<f32>(0.5) - own);
	// each screen coordinate that leaves the screen takes the pixel's own, the other kept; under the
	// bubbles' law (past T 4) one on it is held within GLASS_REACH of the point a quarter of the way
	// from the screen's centre to the pixel
	let off = (uv < vec2<f32>(0.0)) | (uv > vec2<f32>(1.0));
	if (past > GLASS_PAST_JOIN) {
		let centre = vec2<f32>(0.5) + GLASS_REACH_CENTRE * (own - vec2<f32>(0.5));
		uv = clamp(uv, centre - vec2<f32>(GLASS_REACH), centre + vec2<f32>(GLASS_REACH));
	}
	uv = select(uv, own, off);
	// below graphics quality level 16 nothing moves (frame.counts.w bit 3; render::quality::Quality::glass_refraction)
	if ((frame.counts.w & 4u) != 0u) {
		uv = own;
	}
	if (moved.w <= 0.0 || textureLoad(scene_depth, vec2<i32>(min(uv * size, size - 1.0)), 0) > input.clip.z) {
		uv = own;
	}
	if (t < 1.0) {
		// (depth is near / z, reversed: the sky's is 0)
		// The nearest of the sampled point and its four neighbours: at the smoothed outline of what is close the colour is partly its own where the
		// depth is already the far wall's, and the whole push there drew its edge a second time as a thin ring outside it
		let sampled = vec2<i32>(clamp(uv * size, vec2<f32>(0.0), size - 1.0));
		let last = vec2<i32>(size) - 1;
		var scene_z = textureLoad(scene_depth, sampled, 0);
		scene_z = max(scene_z, textureLoad(scene_depth, clamp(sampled + vec2<i32>(1, 0), vec2<i32>(0), last), 0));
		scene_z = max(scene_z, textureLoad(scene_depth, clamp(sampled - vec2<i32>(1, 0), vec2<i32>(0), last), 0));
		scene_z = max(scene_z, textureLoad(scene_depth, clamp(sampled + vec2<i32>(0, 1), vec2<i32>(0), last), 0));
		scene_z = max(scene_z, textureLoad(scene_depth, clamp(sampled - vec2<i32>(0, 1), vec2<i32>(0), last), 0));
		let gap = max(depth * (input.clip.z / max(scene_z, 1e-7) - 1.0), 0.0);
		uv = mix(own, uv, saturate(gap / GLASS_REFRACTION_GAP));
	}
	let behind = textureSampleLevel(scene_color, linear_sampler, uv, 0.0);
	let d = behind.rgb * behind.rgb;
	let c = glass_colour(input);
	if ((frame.counts.w & 8u) != 0u) {
		// a ViewportFrame's world (frame.counts.w bit 4), whose Glass Roblox draws at its lowest quality: nothing
		// moves (bit 3), and in display values its lit surface at 1 - 2T, premultiplied before the square root
		// and with the little light every surface in a frame shows (frame.ambient.w), over what is behind it at 2T,
		// tinted by its colour mixed towards white from T 0.5 (fixtures/screen-guis.luau "vp-glass-grid" in a
		// 0.747 client: white, pale blue and red Glass at T 0 to 1 over black, grey, white, red and green, under
		// the frame's ambient alone and with its light: notes/render.md "ViewportFrames")
		// (its Transparency as a byte, cut down: T 0.5 is 127/255 there, a sliver of its surface still drawn)
		let byte = floor(t * 255.0 + 1e-3) / 255.0;
		let cover = saturate(1.0 - 2.0 * byte);
		let tint = mix(c, vec3<f32>(1.0), saturate(2.0 * byte - 1.0));
		return vec4<f32>(sqrt(cover * max(surface.rgb, vec3<f32>(0.0)) + frame.ambient.w) + (1.0 - cover) * tint * behind.rgb, max(behind.a, cover));
	}
	let light = glass_light(t, surface.rgb, c);
	var color = light.own + light.passed * d;
	// Glass fades into the Atmosphere or the fog as any part does, with its tint, reflection and highlight (a Glass Ball at T 0.8 in
	// a fog from 0.8 to 18 studs all but vanishes: pairs/row31, studio-automation sim-53d9d2c)
	if (frame.atmosphere.w > 0.0) {
		color = atmosphere_fog(frame, faded_map, linear_sampler, input.world_position, color, 0.0);
	} else if (frame.fog.z > 0.5) {
		color = linear_fog(frame, input.world_position, color, 0.0);
	}
	// at most EXPOSED_CAP once exposed, as every surface (`shade`)
	color = clamp(color, vec3<f32>(0.0), vec3<f32>(EXPOSED_CAP / frame.environment.z));
	return vec4<f32>(sqrt(color), max(behind.a, saturate(1.0 - 2.0 * t)));
}

// A part at Transparency 0 whose SurfaceAppearance is in AlphaMode Transparency covers round(n a) of
// a pixel's n samples at texel alpha a, opaque and writing depth there, so what
// lies behind shows in the other samples whatever the order it is drawn in (particle-sa-coverage: the
// light through such a quad at 4 samples steps at alpha 0.125, 0.375, 0.625 and 0.875 and is flat in between, no
// dither as the hardware's alpha to coverage gives)
struct CoverageOutput {
	@location(0) color: vec4<f32>,
	@builtin(sample_mask) mask: u32,
}

fn coverage_samples(alpha: f32, count: u32) -> u32 {
	return u32(floor(saturate(alpha) * f32(count) + 0.5));
}

@fragment
fn fs_coverage(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> CoverageOutput {
	let shaded = shade(input, front_facing, false, false);
	let samples = coverage_samples(shaded.a, frame.scene_samples);
	if (samples == 0u) {
		discard;
	}
	var output: CoverageOutput;
	output.color = vec4<f32>(grained(sqrt(max(shaded.rgb, vec3<f32>(0.0))), input), 1.0);
	output.mask = (1u << samples) - 1u;
	return output;
}

// The scene depth prepass for those parts, where soft particles fade: where they cover at least half
// the samples (particle-sa-coverage at 4 samples: behind a quad's texels on 1 sample a particle fades by the
// panel behind it as it does alone, on 2 or 3 by its distance to the quad)
@fragment
fn fs_coverage_prepass(input: VertexOutput) {
	if (coverage_samples(surface_alpha(input), frame.scene_samples) * 2u < frame.scene_samples) {
		discard;
	}
}

// The scene depth prepass for parts that write depth only where their texels are opaque
@fragment
fn fs_cutout_prepass(input: VertexOutput) {
	if (surface_alpha(input) < 0.5) {
		discard;
	}
}

// Depth alone (no colour) where a transparent part is mostly opaque, drawn right after its colour:
// what is drawn after it stays behind those texels (notes/render.md "Particles", occlusion)
@fragment
fn fs_cutout_depth(input: VertexOutput) -> @location(0) vec4<f32> {
	if (surface_alpha(input) < 0.5) {
		discard;
	}
	return vec4<f32>(0.0);
}

// the surface's depth (ao.wgsl makes its position from it) and normal
struct AoPrepassOutput {
	@location(0) depth: vec4<f32>,
	@location(1) normal: vec4<f32>,
}

fn ao_prepass_output(input: VertexOutput) -> AoPrepassOutput {
	var output: AoPrepassOutput;
	output.depth = vec4<f32>(input.clip.z, 0.0, 0.0, 0.0);
	// Subtract the eye before interpolation: far from the origin, rounding world
	// position per pixel can tilt the face enough to occlude a flat surface.
	let relative = input.light_or_ao_position;
	let face = normalize(cross(dpdx(relative), dpdy(relative)));
	let normal = face * select(-1.0, 1.0, dot(face, -relative) > 0.0);
	output.normal = vec4<f32>(normal, 1.0);
	return output;
}

@fragment
fn fs_ao_prepass(input: VertexOutput) -> AoPrepassOutput {
	return ao_prepass_output(input);
}

// The same into multisampled targets: the normal (the positions come from the depth, ao.wgsl
// `fs_ao_resolve`)
@fragment
fn fs_ao_prepass_samples(input: VertexOutput) -> @location(0) vec4<f32> {
	return ao_prepass_output(input).normal;
}

@fragment
fn fs_ao_prepass_coverage_samples(input: VertexOutput) -> @location(0) vec4<f32> {
	let output = ao_prepass_output(input);
	if (coverage_samples(surface_alpha(input), 4u) < 4u) {
		discard;
	}
	return output.normal;
}

// The parts drawn by coverage, where they cover all 4 samples: Studio's occlusion leaves out texels
// covering 3 or fewer (particle-sa-coverage cover-white: around the cone map's blobs of alpha 0.44-0.51,
// none of it above 0.875, the panel 3 studs behind darkens 0.0-0.2 of 255 beyond Studio's panel offset,
// where taking the texels on 3 samples darkens it 3-5; r-object's rings beside the dome map's opaque blobs
// then darken 10-14 against Studio's 13-18)
@fragment
fn fs_ao_prepass_coverage(input: VertexOutput) -> AoPrepassOutput {
	let output = ao_prepass_output(input);
	if (coverage_samples(surface_alpha(input), 4u) < 4u) {
		discard;
	}
	return output;
}

// Texture residency (render::residency): before a view draws, its surfaces drawn once more as its
// passes rasterise them, each fragment keeping per material map the finest whole level smooth_mips and
// studio_mips read there (the floor of its LOD with LEVEL_BIAS, 0 at or below 0), as 32 minus it, the most of all fragments (0: no
// fragment samples the map), at the map's slot in this buffer (MaterialInfo.ids; 0: a map always held
// whole)
@group(2) @binding(0) var<storage, read_write> residency: array<atomic<u32>>;

fn record_level(slot: u32, size: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, isotropic: bool) {
	if (slot == 0u) {
		return;
	}
	let lod = sampled_lod(size, dx, dy, isotropic) + select(LEVEL_BIAS, 0.0, isotropic);
	// level 0 too where the LOD is no number
	let level = select(0u, u32(min(floor(lod), 31.0)), lod > 0.0);
	let code = 32u - level;
	if (atomicLoad(&residency[slot]) < code) {
		atomicMax(&residency[slot], code);
	}
}

// What shade_surface reads of each map, under the same flags: the five maps through material_texel
// with the unshifted coordinate's derivatives, the colour map (or Foil's normal map) also at its far tiling; none where a
// decal leaves its part's surface out (what it reads there is discarded)
fn record_surface(input: VertexOutput, is_decal: bool) {
	let instance = instances[input.instance];
	let flags = instance.flags.y;
	if (instance.flags.x == SHADING_WATER) {
		// (the ripples' maps, which `water_ripple` reads)
		let dx = dpdx(input.world_position.xz) / WATER_TILE;
		let dy = dpdy(input.world_position.xz) / WATER_TILE;
		record_level(mat_id(input.instance, MAT_COLOR), mat_size(input.instance, MAT_COLOR), dx, dy, false);
		record_level(mat_id(input.instance, MAT_EMISSIVE), mat_size(input.instance, MAT_EMISSIVE), dx, dy, false);
		return;
	}
	let coordinates = material_coordinates(input, instance, is_decal);
	if (is_decal && decal_left_out(input, instance, coordinates)) {
		return;
	}
	let dx = coordinates.organic.dx;
	let dy = coordinates.organic.dy;
	let isotropic = (flags & TEX_ISOTROPIC) != 0u;
	if ((flags & TEX_COLOR) != 0u) {
		record_level(mat_id(input.instance, MAT_COLOR), mat_size(input.instance, MAT_COLOR), dx, dy, isotropic);
		let far = select(0.0, instance.texture.x, (flags & TEX_MATERIAL) != 0u);
		if (far > 0.0) {
			record_level(mat_id(input.instance, MAT_COLOR), mat_size(input.instance, MAT_COLOR), dx * far, dy * far, isotropic);
		}
	}
	if ((flags & TEX_NORMAL) != 0u) {
		record_level(mat_id(input.instance, MAT_NORMAL), mat_size(input.instance, MAT_NORMAL), dx, dy, isotropic);
		// Foil's far tiling (a negative instance.texture.x)
		let far = select(0.0, instance.texture.x, (flags & TEX_MATERIAL) != 0u);
		if (far < 0.0) {
			record_level(mat_id(input.instance, MAT_NORMAL), mat_size(input.instance, MAT_NORMAL), dx * -far, dy * -far, isotropic);
		}
	}
	if ((flags & TEX_METALNESS) != 0u) {
		record_level(mat_id(input.instance, MAT_METALNESS), mat_size(input.instance, MAT_METALNESS), dx, dy, isotropic);
	}
	if ((flags & TEX_ROUGHNESS) != 0u) {
		record_level(mat_id(input.instance, MAT_ROUGHNESS), mat_size(input.instance, MAT_ROUGHNESS), dx, dy, isotropic);
	}
	if ((flags & TEX_EMISSIVE) != 0u) {
		record_level(mat_id(input.instance, MAT_EMISSIVE), mat_size(input.instance, MAT_EMISSIVE), dx, dy, isotropic);
	}
}

@fragment
fn fs_residency(input: VertexOutput) {
	record_surface(input, false);
}

@fragment
fn fs_residency_decal(input: VertexOutput) {
	record_surface(input, true);
}

// Shadow map pass: depth only, from the sun.
@vertex
fn vs_shadow(input: VertexInput, @builtin(instance_index) instance_index: u32) -> @builtin(position) vec4<f32> {
	let instance = instances[instance_index];
	let world = instance.model * vec4<f32>(input.position, 1.0);
	return frame.shadow_view_proj * world;
}

// The same for a part whose colour map's alpha cuts its shadow (render::DrawItem::shadow_cutout): its
// texture coordinate and its place too
struct ShadowCutoutOutput {
	@builtin(position) clip: vec4<f32>,
	@location(0) uv: vec2<f32>,
	@location(1) @interpolate(flat) instance: u32,
	@location(2) world: vec3<f32>,
	@location(3) vertex_alpha: f32,
}

@vertex
fn vs_shadow_cutout(input: VertexInput, @builtin(instance_index) instance_index: u32) -> ShadowCutoutOutput {
	var output: ShadowCutoutOutput;
	let world = instances[instance_index].model * vec4<f32>(input.position, 1.0);
	output.clip = frame.shadow_view_proj * world;
	output.uv = input.uv;
	output.instance = instance_index;
	output.world = world.xyz;
	output.vertex_alpha = input.color.a;
	return output;
}

// A part shadows where its opacity is over 1 - scene::SHADOW_CUT_TRANSPARENCY: under a SurfaceAppearance
// in AlphaMode Transparency, its colour map's alpha times 1 - Transparency (instance.texture.z), texel by
// texel, from the sun and from local lights. Recorded on a MeshPart's own texture, 256 blocks of alpha
// (Studio 0.751.0.7511587 Edit, cut-audit/cut-audit-t30 and -t60, and our own automation tool, small/take-1
// and take-2, 2026-12-20): opacity 64.0/255 casts no shadow and 64.4/255 a whole one, at Transparency 0.02,
// 0.3 and 0.6, from the sun, a PointLight and a SpotLight, with nothing in between: one cut, 0.2510 to 0.2525;
// a MeshPart's or SpecialMesh's own texture the same past scene::OPAQUE_TRANSPARENCY, and there a MeshPart's
// vertex alpha multiplies in (TEX_VERTEX_ALPHA), its material pack's alpha never (fixtures/texture-alpha.luau).
// Under a SurfaceAppearance in AlphaMode Transparency the vertex alpha multiplies in at any Transparency, 0
// included, though its colour takes it only past the opaque Transparency (fixtures/character-transparency.luau
// "vs" in a 0.747 client: the quad's cells at alpha 255 / 128 / 64 / 0 under an opaque map cast the first two
// alone at 0 and 0.005, where they all draw opaque; in Overlay, and untextured, all four cast there)
const SHADOW_CUT_OPACITY: f32 = 0.252;

// The cut reads the colour map's alpha two levels finer than the shadow map's texels pick (as far as level
// 0; render::residency holds them): checkerboards of alpha 0 and 255 on cards 3 studs over a floor
// (fixtures/sun-shadows.luau "patterns", a Roblox 0.747 client) shadow the floor as the same pattern built
// from Parts does, holes 134.5 of 153 against 135 under 1.5-stud squares in the cascade 150 studs out;
// r-object's alpha at the texels' own level closed the holes to 121 (its Parts 132.5), now 133.5
const SHADOW_CUT_SHARPEN: f32 = 0.25;

// Whether a cut-out part's texel casts no shadow (its opacity at or under SHADOW_CUT_OPACITY)
fn shadow_cut(input: ShadowCutoutOutput) -> bool {
	let dx = dpdx(input.uv) * SHADOW_CUT_SHARPEN;
	let dy = dpdy(input.uv) * SHADOW_CUT_SHARPEN;
	let flags = instances[input.instance].flags.y;
	let map = select(studio_mips(input.instance, MAT_COLOR, input.uv, dx, dy).a, 1.0, (flags & TEX_MATERIAL) != 0u);
	let alpha = map * select(1.0, input.vertex_alpha, (flags & (TEX_VERTEX_ALPHA | TEX_ALPHA_TRANSPARENCY)) != 0u);
	return alpha * instances[input.instance].texture.z <= SHADOW_CUT_OPACITY;
}

@fragment
fn fs_shadow_cutout(input: ShadowCutoutOutput) {
	if (shadow_cut(input)) {
		discard;
	}
}

// A Decal's or Texture's shadow from the sun, on a part that casts none of its own (render::DrawItem::decal with casts_shadow): the
// part's face triangles drawn from the sun, kept where the decal draws (decal_left_out) and its colour map's alpha times
// 1 - the decal's Transparency (instance.color.a) is over SHADOW_CUT_OPACITY, at the decal's own image coordinate
// (material_coordinates). Two Studio Edit takes of a floating block at Transparency 1: a Top Texture of an opaque image
// casts a full square, a face Decal faint shadows of its strokes, a Decal at Transparency 1 nothing. The cut is the
// SurfaceAppearance's: an opaque Texture at Transparency 0.5 casts its whole shadow and at 0.9 none, a disc on a part at
// Transparency 0.8 casts the disc alone and at 0.5 the part's own shadow covers it, and with CastShadow off nothing casts
// (the scene board's tricks/caster-hidden-*; where between 0.5 and 0.9 a decal stops is not measured).
@vertex
fn vs_decal_shadow(input: VertexInput, @builtin(instance_index) instance_index: u32) -> VertexOutput {
	var output = vertex_output(input, instance_index);
	output.clip = frame.shadow_view_proj * vec4<f32>(output.world_position, 1.0);
	return output;
}

// Whether a casting decal's fragment casts nothing
fn decal_shadow_cut(input: VertexOutput) -> bool {
	let instance = instances[input.instance];
	// (the coordinate's derivatives before the discard, as in shade_surface)
	let coordinates = material_coordinates(input, instance, true);
	let dx = coordinates.organic.dx * SHADOW_CUT_SHARPEN;
	let dy = coordinates.organic.dy * SHADOW_CUT_SHARPEN;
	let alpha = studio_mips(input.instance, MAT_COLOR, coordinates.uv, dx, dy).a;
	return decal_left_out(input, instance, coordinates) || alpha * instance.color.a <= SHADOW_CUT_OPACITY;
}

@fragment
fn fs_decal_shadow(input: VertexOutput) {
	if (decal_shadow_cut(input)) {
		discard;
	}
}

// A light's shadow faces are drawn about the light (render::Pipelines::point_shadow: frame.camera_position its
// origin, a SurfaceLight's the point behind its face, frame.shadow_view_proj its face's view-projection from there), and hold
// the depth each fragment's own position gives: what the rasteriser interpolates over a floor's triangles
// clipped at the face's near plane lay in steps, and world positions thousands of studs out interpolated over
// them were off by a tenth of a stud, both of which the warped moments (lights.wgsl `point_light_shadow`) read
// as shadow
fn point_shadow_depth(relative: vec3<f32>) -> f32 {
	let clip = frame.shadow_view_proj * vec4<f32>(relative, 1.0);
	return clip.z / clip.w;
}

// Whether `relative` lies behind the face of a SurfaceLight of six shadow faces, where nothing casts: frame.sun_direction
// holds the face's plane in these passes (xyz its normal, w how far from the light's origin; render::ShadowLight::clip_plane;
// all 0 for other lights). fixtures/local-lights.luau "carriers" in a Roblox client: an opaque carrier, at Angle 30 to 180,
// and a plate between the face and that point light the floor as an invisible carrier does, where r-object had shadowed it
// whole. (A SurfaceLight of Angle up to 120 draws its one aimed face with its near plane at the face instead.)
fn behind_light_face(relative: vec3<f32>) -> bool {
	return dot(relative, frame.sun_direction.xyz) < frame.sun_direction.w;
}

struct PointShadowOutput {
	@builtin(position) clip: vec4<f32>,
	// its place from the light's origin
	@location(0) relative: vec3<f32>,
}

@vertex
fn vs_point_shadow(input: VertexInput, @builtin(instance_index) instance_index: u32) -> PointShadowOutput {
	let relative = (instances[instance_index].model * vec4<f32>(input.position, 1.0)).xyz - frame.camera_position.xyz;
	var output: PointShadowOutput;
	output.clip = frame.shadow_view_proj * vec4<f32>(relative, 1.0);
	output.relative = relative;
	return output;
}

@vertex
fn vs_point_shadow_cutout(input: VertexInput, @builtin(instance_index) instance_index: u32) -> ShadowCutoutOutput {
	var output: ShadowCutoutOutput;
	let relative = (instances[instance_index].model * vec4<f32>(input.position, 1.0)).xyz - frame.camera_position.xyz;
	output.clip = frame.shadow_view_proj * vec4<f32>(relative, 1.0);
	output.uv = input.uv;
	output.instance = instance_index;
	output.world = relative;
	output.vertex_alpha = input.color.a;
	return output;
}

// The same for a casting decal (vs_decal_shadow). Two takes each of the scene board's pairs/row09 and row25, see-through parts
// at Transparency 0.8 under a PointLight and a SurfaceLight: the face Decal's eyes and mouth alone shade the floor
@vertex
fn vs_point_decal_shadow(input: VertexInput, @builtin(instance_index) instance_index: u32) -> VertexOutput {
	var output = vertex_output(input, instance_index);
	output.clip = frame.shadow_view_proj * vec4<f32>(output.world_position - frame.camera_position.xyz, 1.0);
	return output;
}

@fragment
fn fs_point_decal_shadow(input: VertexOutput) -> @builtin(frag_depth) f32 {
	let relative = input.world_position - frame.camera_position.xyz;
	let cut = decal_shadow_cut(input);
	if (cut || behind_light_face(relative)) {
		discard;
	}
	return point_shadow_depth(relative);
}

@fragment
fn fs_point_shadow(input: PointShadowOutput) -> @builtin(frag_depth) f32 {
	if (behind_light_face(input.relative)) {
		discard;
	}
	return point_shadow_depth(input.relative);
}

@fragment
fn fs_point_shadow_cutout(input: ShadowCutoutOutput) -> @builtin(frag_depth) f32 {
	let cut = shadow_cut(input);
	if (cut || behind_light_face(input.world)) {
		discard;
	}
	return point_shadow_depth(input.world);
}
