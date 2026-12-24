//! The collisions-only view (`render --collision`): every part drawn as what Roblox's physics collides
//! with instead of what it shows. A MeshPart or union is its saved collision data (PhysicalConfigData /
//! PhysicsData) decoded into its convex hulls, each in its own colour, or its box at Box fidelity; a Part
//! is its shape (a SpecialMesh changes what a part draws, not what it collides with; a truss collides as
//! its box). Invisible parts draw too: they often are the collision (its scene is extracted keeping
//! them, `load::Document::keep_invisible`). Effects, lights in the model and textures are left out.
//!
//! Decoding the saved data needs a decoder that is not part of this repository: an r-object built without it
//! refuses the view ([`require`]).

use std::collections::HashMap;
use std::sync::Arc;

use glam::Vec3;
use rbx_dom_weak::Instance;
use rbx_dom_weak::types::{SharedString, Variant};
use serde::{Deserialize, Serialize};

use super::{Geometry, Part, Scene, props};

#[derive(Clone, Debug, PartialEq)]
pub struct PartCollision {
	/// PhysicalConfigData (MeshParts) or PhysicsData (unions), hashed once when it is read; None for other parts
	pub data: Option<SharedString>,
	/// A part's own shape when a SpecialMesh / BlockMesh / CylinderMesh changes what it draws
	pub shape: Option<Geometry>,
	pub can_collide: bool,
	pub can_query: bool,
	pub can_touch: bool,
	/// A MeshPart or union that collides as its box at CollisionFidelity Box: its saved data is [`BOX_DATA`], or, for a MeshPart
	/// without saved data (made by a script, a model written without it), its CollisionFidelity is Box
	pub box_fidelity: bool,
	/// A MeshPart without saved data whose CollisionFidelity says other than Box
	pub told_solid: bool,
}

/// What a MeshPart or union fills the sky's light grid with (render::lightgrid): the shape it collides with
#[derive(Clone, Debug)]
pub enum Solid {
	/// Nothing: CollisionFidelity Box, or neither a fidelity nor saved data
	Open,
	/// One piece, the part's box: no saved data to say more, or data this r-object does not decode
	Whole,
	/// The convex pieces of its saved data
	Pieces(Arc<Pieces>),
}

/// The convex pieces of saved collision data
#[derive(Debug)]
pub struct Pieces {
	/// Each piece's box (its low and high corner), in the mesh's unscaled space centred on its box: a part's Size over its InitialSize
	/// scales it
	pub boxes: Vec<(Vec3, Vec3)>,
}

impl PartCollision {
	/// Whether it fills the sky's light grid at all ([`Solid`]), its data not looked into
	pub fn is_solid(&self) -> bool {
		!self.box_fidelity && (self.data.is_some() || self.told_solid)
	}

	pub fn solid(&self) -> Solid {
		match &self.data {
			_ if !self.is_solid() => Solid::Open,
			Some(data) => kept_pieces(data).map_or(Solid::Whole, Solid::Pieces),
			None => Solid::Whole,
		}
	}

	/// Tells one shape from another, as [`PartCollision::solid`] gives them
	pub fn solid_key(&self) -> u64 {
		self.data.as_ref().filter(|_| self.is_solid()).map_or(self.is_solid() as u64, data_key)
	}
}

/// Tells one shape's data from another's
fn data_key(data: &SharedString) -> u64 {
	u64::from_le_bytes(std::array::from_fn(|at| data.hash().as_bytes()[at]))
}

/// The pieces of saved data, decoded once each; none without a decoder ([`AVAILABLE`]) or for data it does not read
fn kept_pieces(data: &SharedString) -> Option<Arc<Pieces>> {
	static KEPT: std::sync::LazyLock<parking_lot::Mutex<HashMap<u64, Option<Arc<Pieces>>>>> = std::sync::LazyLock::new(Default::default);
	let key = data_key(data);
	if let Some(pieces) = KEPT.lock().get(&key) {
		return pieces.clone();
	}
	let pieces = decode_pieces(data.data()).filter(|boxes| !boxes.is_empty()).map(|boxes| Arc::new(Pieces { boxes }));
	let mut kept = KEPT.lock();
	// (a place's edits leave old shapes behind)
	if kept.len() >= 1 << 16 {
		kept.clear();
	}
	kept.entry(key).or_insert(pieces).clone()
}

/// The collision data Studio saves for every MeshPart or union at CollisionFidelity Box (one shared string)
pub const BOX_DATA: &[u8] = b"CSGPHS\0\0\0\0BLOCK";

/// `Enum.CollisionFidelity.Box`
const FIDELITY_BOX: u32 = 2;

/// A part's collision properties from its instance; `shape` is its geometry before mesh modifiers
pub fn of(instance: &Instance, shape: Option<Geometry>) -> PartCollision {
	let data = ["PhysicalConfigData", "PhysicsData"].iter().find_map(|name| match instance.properties.get(&rbx_dom_weak::ustr(name))? {
		Variant::SharedString(shared) if !shared.data().is_empty() => Some(shared.clone()),
		Variant::BinaryString(bytes) if !AsRef::<[u8]>::as_ref(bytes).is_empty() => Some(SharedString::new(AsRef::<[u8]>::as_ref(bytes).to_vec())),
		_ => None,
	});
	let box_fidelity = data.as_ref().map_or_else(|| instance.class == "MeshPart" && props::enum_value(instance, "CollisionFidelity", 0) == FIDELITY_BOX, |data| data.data() == BOX_DATA);
	let told_solid = instance.class == "MeshPart" && data.is_none() && matches!(instance.properties.get(&rbx_dom_weak::ustr("CollisionFidelity")), Some(Variant::Enum(fidelity)) if fidelity.to_u32() != FIDELITY_BOX);
	PartCollision {
		data,
		shape,
		can_collide: props::bool(instance, "CanCollide", true),
		can_query: props::bool(instance, "CanQuery", true),
		can_touch: props::bool(instance, "CanTouch", true),
		box_fidelity,
		told_solid,
	}
}

/// Decoded collision triangles with a colour per hull, in the mesh's unscaled space centred on its box
#[derive(Clone, Debug, PartialEq)]
#[derive(Default)]
pub struct Triangles {
	pub positions: Vec<[f32; 3]>,
	pub normals: Vec<[f32; 3]>,
	pub colors: Vec<[u8; 4]>,
	pub indices: Vec<u32>,
	pub hulls: u32,
}

/// Which parts the view draws: those that collide (the default), are queried, are touched, or all
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Filter {
	#[default]
	Collide,
	Query,
	Touch,
	All,
}

impl Filter {
	pub fn parse(text: &str) -> Option<Filter> {
		match text {
			"collide" => Some(Filter::Collide),
			"query" => Some(Filter::Query),
			"touch" => Some(Filter::Touch),
			"all" => Some(Filter::All),
			_ => None,
		}
	}

	fn keeps(self, collision: &PartCollision) -> bool {
		match self {
			Filter::Collide => collision.can_collide,
			Filter::Query => collision.can_query,
			Filter::Touch => collision.can_touch,
			Filter::All => true,
		}
	}
}

/// SmoothPlastic: an even surface the hulls' colours show on
const SMOOTH_PLASTIC: u32 = 272;
/// Parts that collide as a box or their shape: a neutral grey
const SHAPE_COLOR: Vec3 = Vec3::new(0.72, 0.72, 0.74);
/// MeshParts and unions at Box fidelity: a warmer grey, to tell them from Parts
const BOX_COLOR: Vec3 = Vec3::new(0.80, 0.74, 0.62);


/// Whether this r-object can draw the collisions-only view (it decodes saved collision data).
pub const AVAILABLE: bool = false;

/// Fails unless this r-object can draw the collisions-only view ([`AVAILABLE`]).
pub fn require() -> anyhow::Result<()> {
	if !AVAILABLE {
		anyhow::bail!("--collision: this r-object is built without collision support (decoding saved collision data needs a decoder that is not part of this repository)");
	}
	Ok(())
}

/// The box of each convex piece in saved collision data: without a decoder, none
fn decode_pieces(_bytes: &[u8]) -> Option<Vec<(Vec3, Vec3)>> {
	None
}

/// Saved collision data decoded: without a decoder, never ([`require`] refuses the view first)
fn decode(_bytes: &[u8], _initial_size: Vec3) -> Result<(String, Option<Triangles>), String> {
	Err("this r-object is built without collision support".into())
}

/// Counts of what a view drew
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Summary {
	pub parts: usize,
	pub hulls: u64,
	/// MeshParts and unions per fidelity (as their data says)
	pub fidelities: std::collections::BTreeMap<String, usize>,
	/// Parts the filter left out
	pub filtered: usize,
}

/// The collisions-only scene of `scene`, and what it drew
pub fn view(scene: &Scene, filter: Filter) -> (Scene, Summary) {
	let mut summary = Summary::default();
	let mut warnings = Vec::new();
	// per blob: its fidelity's name and, unless it is Box, its triangles
	let mut decoded: HashMap<u64, (String, Option<Arc<Triangles>>)> = HashMap::new();
	let mut parts = Vec::with_capacity(scene.parts.len());
	for part in &scene.parts {
		let Some(collision) = &part.collision else { continue };
		if !filter.keeps(collision) {
			summary.filtered += 1;
			continue;
		}
		let mut color = SHAPE_COLOR;
		let geometry = match &part.geometry {
			Geometry::MeshPart { initial_size, .. } | Geometry::Union { initial_size, .. } => match &collision.data {
				Some(data) => {
					let bytes = data.data();
					let key = data_key(data);
					let (fidelity, mesh) = decoded.entry(key).or_insert_with(|| match decode(bytes, *initial_size) {
						Ok((fidelity, None)) => (fidelity, None),
						Ok((fidelity, Some(triangles))) => (fidelity, Some(Arc::new(triangles))),
						Err(error) => {
							warnings.push(format!("{}: collision data not decoded ({error}); drawn as its box", part.path));
							("undecoded".into(), None)
						}
					});
					*summary.fidelities.entry(fidelity.clone()).or_default() += 1;
					match mesh {
						Some(mesh) => {
							summary.hulls += mesh.hulls as u64;
							Geometry::Collision { mesh: mesh.clone(), key, initial_size: *initial_size }
						}
						None => {
							color = BOX_COLOR;
							Geometry::Block
						}
					}
				}
				None => {
					warnings.push(format!("{}: no saved collision data; drawn as its box", part.path));
					color = BOX_COLOR;
					Geometry::Block
				}
			},
			Geometry::Truss { .. } => Geometry::Block,
			Geometry::Special { .. } => collision.shape.clone().unwrap_or(Geometry::Block),
			other => other.clone(),
		};
		summary.parts += 1;
		parts.push(Arc::new(Part {
			geometry,
			color,
			material: SMOOTH_PLASTIC,
			own_material: None,
			material_variant: String::new(),
			transparency: 0.0,
			reflectance: 0.0,
			cast_shadow: true,
			shadow_only: false,
			double_sided: true,
			texture: None,
			vertex_color: Vec3::ONE,
			surface_appearance: None,
			decals: Vec::new(),
			surfaces: [0; 6],
			skeleton: None,
			body_part: None,
			in_character: false,
			ripples: None,
			composite: None,
			..Part::clone(part)
		}));
	}
	warnings.push(format!(
		"collision view ({filter:?}): {} parts, {} hulls, {} left out by the filter",
		summary.parts, summary.hulls, summary.filtered
	));
	let view = Scene { parts, environment: scene.environment.clone(), materials: scene.materials.clone(), warnings, ..Default::default() };
	(view, summary)
}

