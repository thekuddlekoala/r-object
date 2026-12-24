//! What a Roblox client draws of a Visible constraint, as parts made in code: pieces on its attachments, or
//! a rod, rope or spring between them, in its Color, lit as a part is without its specular ([`is_piece`]) and casting
//! no shadow
//! (telephoto captures of every class on a 0.747 client, the same in Studio 0.749's edit view;
//! notes/render.md "Constraints"). A disabled constraint, one without both attachments, and the classes
//! a client draws nothing of (Universal, TorsionSpring, SlidingBall, Plane, NoCollision and the movers)
//! draw nothing.

use glam::{Affine3A, Quat, Vec3};
use rbx_dom_weak::Instance;
use rbx_dom_weak::types::Ref;

use super::load::Document;
use super::{Geometry, Part, props};

/// `Enum.Material.SmoothPlastic`
const SMOOTH_PLASTIC: u32 = 272;
/// Tube segments along a rope, and per turn of a spring (at most [`MAX_SEGMENTS`] in one spring)
const ROPE_SEGMENTS: usize = 40;
const SPRING_SEGMENTS_PER_COIL: f32 = 24.0;
const MAX_SEGMENTS: usize = 2048;
/// A tube bends over a ball where its segments turn more than this (radians), so it shows no notch
const BEND_BALL: f32 = 0.1;
/// A RigidConstraint's link from each attachment to its part: a ball at each end, a rod between
const RIGID_BALL: f32 = 0.2;
const RIGID_ROD: f32 = 0.1;

/// The classes a client draws pieces of
const DRAWN: [&str; 8] = ["RopeConstraint", "RodConstraint", "SpringConstraint", "HingeConstraint", "BallSocketConstraint", "PrismaticConstraint", "CylindricalConstraint", "RigidConstraint"];

/// Whether `class` is a constraint subclass a Roblox client can ever draw pieces for.
#[doc(hidden)]
pub fn is_drawn_class(class: &str) -> bool {
	DRAWN.contains(&class)
}

/// Whether `part` is a constraint's piece ([`parts`]: its class the constraint's). A client lights them as
/// SmoothPlastic without its specular, and they neither cast nor take ambient occlusion
/// (render::Renderer::prepare_part, mesh.wgsl SHADING_ADORN).
#[doc(hidden)]
pub fn is_piece(part: &Part) -> bool {
	DRAWN.contains(&part.class.as_str())
}

/// The pieces a client draws of the constraint `instance` (none when it draws none).
#[doc(hidden)]
pub fn parts(document: &Document, referent: Ref, instance: &Instance) -> Vec<Part> {
	let class = instance.class.as_str();
	if !DRAWN.contains(&class) || !props::bool(instance, "Visible", false) || !props::bool(instance, "Enabled", true) {
		return Vec::new();
	}
	let attachment = |name: &str| props::reference(instance, name).and_then(|target| Some((target, super::beams::world_cframe(document, target)?)));
	let (Some((ref0, a0)), Some((ref1, a1))) = (attachment("Attachment0"), attachment("Attachment1")) else {
		return Vec::new();
	};
	let path = document.path_of(referent);
	let mut pieces = Pieces { path: &path, class, color: props::color(instance, "Color", Vec3::ONE), parts: Vec::new() };
	let (p0, p1) = (Vec3::from(a0.translation), Vec3::from(a1.translation));
	match class {
		"RopeConstraint" => pieces.tube(&rope(p0, p1, props::f32(instance, "Length", 5.0)), props::f32(instance, "Thickness", 0.1)),
		"RodConstraint" => pieces.rod(p0, p1, props::f32(instance, "Thickness", 0.1)),
		"SpringConstraint" => {
			let coil = spring(a0, p1, props::f32(instance, "Radius", 0.4), props::f32(instance, "Coils", 3.0));
			pieces.tube(&coil, props::f32(instance, "Thickness", 0.1));
		}
		// a cylinder along each attachment's X axis: attachment 0's of radius Radius and four long,
		// attachment 1's 0.8 of that
		"HingeConstraint" => {
			let radius = props::f32(instance, "Radius", 0.15);
			pieces.on(a0, Geometry::Cylinder, Vec3::new(4.0, 2.0, 2.0) * radius);
			pieces.on(a1, Geometry::Cylinder, Vec3::new(4.0, 2.0, 2.0) * radius * 0.8);
		}
		// a ball of radius Radius on attachment 0, of 0.75 of that on attachment 1
		"BallSocketConstraint" => {
			let radius = props::f32(instance, "Radius", 0.15);
			pieces.on(a0, Geometry::Ball, Vec3::splat(2.0 * radius));
			pieces.on(a1, Geometry::Ball, Vec3::splat(1.5 * radius));
		}
		// a bar along each attachment's X axis, in its frame: attachment 0's ten Size long and two across,
		// attachment 1's 0.8 of that
		"PrismaticConstraint" => {
			let size = props::f32(instance, "Size", 0.15);
			pieces.on(a0, Geometry::Block, Vec3::new(10.0, 2.0, 2.0) * size);
			pieces.on(a1, Geometry::Block, Vec3::new(10.0, 2.0, 2.0) * size * 0.8);
		}
		// a rod of diameter Size from attachment 0 along its X axis, as far as attachment 1 lies along it
		"CylindricalConstraint" => {
			let axis = Vec3::from(a0.matrix3.x_axis).normalize_or_zero();
			pieces.rod(p0, p0 + axis * (p1 - p0).dot(axis), props::f32(instance, "Size", 0.15));
		}
		// from each attachment to its part's origin
		"RigidConstraint" => {
			for (target, world) in [(ref0, a0), (ref1, a1)] {
				let Some(origin) = document.dom.get_by_ref(target).and_then(|attachment| super::beams::parent_frame(document, attachment.parent())) else {
					continue;
				};
				let (from, to) = (Vec3::from(world.translation), Vec3::from(origin.translation));
				pieces.rod(from, to, RIGID_ROD);
				pieces.ball(from, RIGID_BALL);
				pieces.ball(to, RIGID_BALL);
			}
		}
		_ => {}
	}
	pieces.parts
}

/// A rope's curve from `p0` to `p1`: when `length` is longer than the distance between them, the catenary of
/// that length hanging under gravity (-Y) in the upright plane through them, evenly along it; else the
/// straight line (a client draws a rope shorter than the distance straight too).
#[doc(hidden)]
pub fn rope(p0: Vec3, p1: Vec3, length: f32) -> Vec<Vec3> {
	let d = p1 - p0;
	if length.is_nan() || length <= d.length() * 1.0001 {
		return vec![p0, p1];
	}
	let across = Vec3::new(d.x, 0.0, d.z);
	let (h, v, l) = (across.length() as f64, d.y as f64, length as f64);
	if h < 1e-4 {
		// straight up and down: it folds below the lower end
		let bottom = Vec3::new(p0.x, p0.y.min(p1.y) - ((l - v.abs()) * 0.5) as f32, p0.z);
		return vec![p0, bottom, p1];
	}
	// y = c cosh((x - x0) / c) + k through (0, 0) and (h, v), of arc length l: 2c sinh(h / 2c) = sqrt(l² - v²),
	// which falls as c grows
	let chord = (l * l - v * v).sqrt();
	let (mut low, mut high) = (h * 1e-6, h * 1e6);
	for _ in 0..200 {
		let c = (low * high).sqrt();
		if 2.0 * c * (h / (2.0 * c)).min(700.0).sinh() > chord {
			low = c;
		} else {
			high = c;
		}
	}
	let c = (low * high).sqrt();
	let x0 = h / 2.0 - c * (v / l).atanh();
	let k = -c * (-x0 / c).cosh();
	let start = (-x0 / c).sinh();
	let toward = across / h as f32;
	(0..=ROPE_SEGMENTS)
		.map(|i| {
			// the arc length from p0 is c (sinh((x - x0) / c) - sinh(-x0 / c))
			let s = l * i as f64 / ROPE_SEGMENTS as f64;
			let x = (x0 + c * (s / c + start).asinh()).clamp(0.0, h);
			let y = c * ((x - x0) / c).cosh() + k;
			p0 + toward * x as f32 + Vec3::Y * y as f32
		})
		.collect()
}

/// A spring's coil: `coils` turns of `radius` about the line from attachment 0 (`a0`, its world CFrame) to
/// `p1`, starting on the side of attachment 0's up axis (its X axis when the up axis lies along the line)
/// and turning from there toward up × along.
#[doc(hidden)]
pub fn spring(a0: Affine3A, p1: Vec3, radius: f32, coils: f32) -> Vec<Vec3> {
	let p0 = Vec3::from(a0.translation);
	let along = p1 - p0;
	let length = along.length();
	if length < 1e-5 || !coils.is_finite() {
		return Vec::new();
	}
	let axis = along / length;
	let across = |v: Vec3| (v - axis * v.dot(axis)).try_normalize().filter(|_| (v - axis * v.dot(axis)).length() > 1e-4);
	let up = across(a0.matrix3.y_axis.into()).or_else(|| across(a0.matrix3.x_axis.into())).unwrap_or_else(|| axis.any_orthonormal_vector());
	let side = up.cross(axis);
	let coils = coils.max(0.0);
	let segments = ((coils * SPRING_SEGMENTS_PER_COIL).ceil() as usize).clamp(8, MAX_SEGMENTS);
	(0..=segments)
		.map(|i| {
			let t = i as f32 / segments as f32;
			let angle = std::f32::consts::TAU * coils * t;
			p0 + along * t + radius * (angle.cos() * up + angle.sin() * side)
		})
		.collect()
}

#[doc(hidden)]
pub struct Pieces<'a> {
	#[doc(hidden)]
	pub path: &'a str,
	#[doc(hidden)]
	pub class: &'a str,
	#[doc(hidden)]
	pub color: Vec3,
	#[doc(hidden)]
	pub parts: Vec<Part>,
}

impl Pieces<'_> {
	fn piece(&mut self, cframe: Affine3A, size: Vec3, geometry: Geometry) {
		if !size.is_finite() || size.min_element() <= 0.0 || !cframe.is_finite() {
			return;
		}
		self.parts.push(Part {
			path: self.path.to_string(),
			class: self.class.to_string(),
			cframe,
			size,
			geometry,
			color: self.color,
			material: SMOOTH_PLASTIC,
			own_material: None,
			material_variant: String::new(),
			transparency: 0.0,
			reflectance: 0.0,
			cast_shadow: false,
			shadow_only: false,
			double_sided: false,
			texture: None,
			vertex_color: Vec3::ONE,
			surface_appearance: None,
			decals: Vec::new(),
			surfaces: [0; 6],
			skeleton: None,
			body_part: None,
			composite: None,
			in_character: false,
			ripples: None,
			seed: super::part_seed(Vec3::from(cframe.translation), size),
			collision: None,
			adorned: None,
			referent: None,
		});
	}

	/// A piece centred on an attachment, in its frame (a cylinder along its X axis).
	fn on(&mut self, attachment: Affine3A, geometry: Geometry, size: Vec3) {
		self.piece(Affine3A { matrix3: attachment.matrix3, translation: attachment.translation }, size, geometry);
	}

	fn ball(&mut self, at: Vec3, diameter: f32) {
		self.piece(Affine3A::from_translation(at), Vec3::splat(diameter), Geometry::Ball);
	}

	/// A cylinder from `a` to `b`, its ends flat.
	fn rod(&mut self, a: Vec3, b: Vec3, diameter: f32) {
		let Some(direction) = (b - a).try_normalize() else {
			return;
		};
		let turn = Quat::from_rotation_arc(Vec3::X, direction);
		self.piece(Affine3A::from_rotation_translation(turn, (a + b) * 0.5), Vec3::new((b - a).length(), diameter, diameter), Geometry::Cylinder);
	}

	/// A tube through `points`: a rod between each two, its ends flat, a ball where it bends sharply. Where it bends
	/// gently each rod reaches past the bend by r tan(turn / 2), so the two rods' outer edges meet on the bend's
	/// outside (flush, they left a hairline wedge there that showed the wall through a thick rope; inside the bend
	/// the longer end stays within its neighbour).
	#[doc(hidden)]
	pub fn tube(&mut self, points: &[Vec3], diameter: f32) {
		let turn = |i: usize| {
			let into = i.checked_sub(1).and_then(|before| (points[i] - points[before]).try_normalize());
			let out = points.get(i + 1).and_then(|after| (*after - points[i]).try_normalize());
			into.zip(out).map_or(0.0, |(into, out)| into.dot(out).clamp(-1.0, 1.0).acos())
		};
		let reach = |i: usize| 0.5 * diameter * (0.5 * turn(i).min(BEND_BALL)).tan();
		for i in 1..points.len() {
			let (a, b) = (points[i - 1], points[i]);
			let Some(along) = (b - a).try_normalize() else {
				continue;
			};
			self.rod(a - along * reach(i - 1), b + along * reach(i), diameter);
		}
		for (i, &point) in points.iter().enumerate().take(points.len().saturating_sub(1)).skip(1) {
			if turn(i) > BEND_BALL {
				self.ball(point, diameter);
			}
		}
	}
}

