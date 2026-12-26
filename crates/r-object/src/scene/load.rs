//! Reading Roblox model and place files (binary and XML, alone or inside a Roblox archive) into a DOM.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, bail};
use rbx_dom_weak::types::{ContentType, Ref, Variant, VariantType};
use rbx_dom_weak::{InstanceBuilder, Ustr, WeakDom};
use rbx_reflection::{ClassDescriptor, DataType, PropertyDescriptor, PropertyKind, PropertyMigration, PropertySerialization, ReflectionDatabase};

/// A loaded file: the DOM and the instances to draw.
pub struct Document {
	pub dom: WeakDom,
	/// [`super::playback::Playback::salt`] of the playback this document is drawn for.
	pub salt: String,
	/// True for place files (`.rbxl` / `.rbxlx`): the root's children are services.
	pub is_place: bool,
	/// The instances whose subtrees are drawn: a model's top-level instances, a place's Workspace
	/// children (without Terrain and the Camera), or the `select`ed instance.
	pub roots: Vec<Ref>,
	/// Where each root not at the file's root stood when read or selected (a place's Workspace children and
	/// adornments, a selection), for [`Document::holds_root`].
	homes: Arc<HashMap<Ref, Ref>>,
	/// A place's StarterGui LayerCollectors, which a client copies into its player's PlayerGui once its
	/// character spawns and draws as its ScreenGuis ([`Document::starter_guis`]); none for a model, a
	/// `select`ed instance, or a place whose Players do not load characters.
	starter_guis: Vec<Ref>,
	/// The place's Lighting service, if any.
	pub lighting: Option<Ref>,
	/// The place's MaterialService, if any.
	pub material_service: Option<Ref>,
	/// The name of the Folder holding another file's world drawn around this one's (`--map`,
	/// [`Document::add_setting`]): framing leaves out what is under it.
	pub setting: Option<String>,
	/// The setting's root and whether it is a model carrying its variants outside a service.
	setting_variants: Option<(Ref, bool)>,
	/// The seeds ([`super::Part::seed`]) of the parts a playback has moved or resized, as loaded; they
	/// stay when it puts them back.
	seeds: HashMap<Ref, u64>,
	/// Drawn as a running game draws it, a recording of play (the playback's `play`): see
	/// [`super::Scene::play`].
	pub play: bool,
	/// Its world was made by a script r-object ran, not read from the file ([`super::Scene::scripted`]).
	pub scripted: bool,
	/// The folder its content's relative local paths are read from ([`Document::read_relative_to`]);
	/// `None`: the process's working directory.
	pub relative_to: Option<PathBuf>,
	/// Drawn as the collisions-only view ([`super::collision`]): its scene keeps the parts that draw
	/// nothing (Transparency 1 or more, no decals) among its parts, since they often are the collision.
	pub keep_invisible: bool,
	/// What reading the file left out: the values a Roblox archive keeps in a form this reader has no
	/// decoder for (docs/archives.md). A scene of the whole document lists them among its warnings.
	pub notes: Vec<String>,
}

/// A place's Lighting and what is in it, and its Terrain's Clouds, copied out of the place to give to
/// the models a playback changes them for ([`Document::give_lighting`]).
pub struct LightingCopy {
	dom: WeakDom,
	lighting: Ref,
	clouds: Option<Ref>,
}

impl LightingCopy {
	pub fn of(document: &Document) -> Option<Self> {
		let lighting = document.lighting?;
		let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
		let copy = document.dom.clone_into_external(lighting, &mut dom);
		dom.transfer_within(copy, dom.root_ref());
		let clouds = document.clouds().map(|clouds| document.dom.clone_into_external(clouds, &mut dom));
		if let Some(clouds) = clouds {
			dom.transfer_within(clouds, dom.root_ref());
		}
		Some(Self { dom, lighting: copy, clouds })
	}
}

/// Where a playback finds the Terrain's Clouds: their path in a place (a recording's target).
/// The services besides the Workspace from which a Highlight lights its Adornee.
const ADORNING_SERVICES: [&str; 6] = ["StarterPlayer", "StarterGui", "StarterPack", "ReplicatedStorage", "PlayerGui", "Players"];
/// Whether a 3D adornment sits where GUI objects are drawn from, besides the Workspace.
fn drawn_from_gui(dom: &WeakDom, instance: &rbx_dom_weak::Instance) -> bool {
	let mut current = dom.get_by_ref(instance.parent());
	while let Some(above) = current {
		if matches!(above.class.as_str(), "StarterGui" | "PlayerGui") {
			return true;
		}
		current = dom.get_by_ref(above.parent());
	}
	false
}

pub const CLOUDS_PATH: [&str; 3] = ["Workspace", "Terrain", "Clouds"];

/// The first child of `parent` of class `class`.
fn child_of_class(dom: &WeakDom, parent: Ref, class: &str) -> Option<Ref> {
	dom.get_by_ref(parent)?.children().iter().copied().find(|&child| dom.get_by_ref(child).is_some_and(|instance| instance.class == class))
}

pub fn read_file(path: &Path) -> Result<Document> {
	let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
	read_bytes(&bytes).with_context(|| format!("parsing {}", path.display()))
}

pub fn read_bytes(bytes: &[u8]) -> Result<Document> {
	// within the machine's free memory (crate::budget); a caller holding a reservation for the whole load adds none
	let _budget = crate::budget::reserve(bytes.len() as u64);
	// a Roblox archive (`.rbx`) is read as the place or model it holds, with the values it keeps in
	// objects of their own put back: the parsers below would read such a scene without them and
	// without an error (docs/archives.md)
	let scene = match r_object_archive::unwrap(bytes) {
		Ok(scene) => scene,
		Err(r_object_archive::Error::NotArchive) => bail!("not a Roblox model, place or archive (expected a <roblox! or <roblox ...> header, or a .rbx archive)"),
		Err(error) => bail!("Roblox archive: {error}"),
	};
	let notes = archive_notes(&scene.report);
	let bytes: &[u8] = &scene.bytes;
	let reading = reading();
	let mut dom = match scene.format {
		r_object_archive::SceneFormat::Binary => {
			whole_chunks(bytes)?;
			// (the reader panics on damage it doesn't check for, e.g. a parent that no chunk holds)
			let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rbx_binary::Deserializer::new().reflection_database(&reading.database).deserialize(bytes)));
			read.map_err(|_| anyhow::anyhow!("binary model: the file is damaged"))?.map_err(|error| anyhow::anyhow!("binary model: {error}"))?
		}
		r_object_archive::SceneFormat::Xml => {
			rbx_xml::from_reader(bytes, rbx_xml::DecodeOptions::new().reflection_database(&reading.database)).map_err(|error| anyhow::anyhow!("XML model: {error}"))?
		}
	};
	fold_content_ids(&mut dom, reading);
	let mut document = Document::new(dom);
	document.notes = notes;
	if document.is_place
		&& let Some(referent) = document.lighting
		&& let Some(lighting) = document.dom.get_by_ref_mut(referent)
		&& super::environment::migrate_lighting_style(lighting) == Some(super::environment::TECHNOLOGY_COMPATIBILITY)
	{
		super::environment::migrate_compatibility(&mut document.dom, referent);
	}
	Ok(document)
}

/// Refuses a binary model that ends within a chunk (a download cut short) or whose chunk headers are damaged: rbx_binary
/// panics on some of these. The layout is the one its own src/chunk.rs reads.
fn whole_chunks(bytes: &[u8]) -> Result<()> {
	const FILE_HEADER: usize = 32;
	const CHUNK_HEADER: usize = 16;
	let mut rest = bytes.get(FILE_HEADER..).unwrap_or_default();
	loop {
		let Some((header, data)) = rest.split_at_checked(CHUNK_HEADER) else {
			bail!("binary model: the file is cut short");
		};
		let number = |at: usize| u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]]) as usize;
		let (compressed, len, reserved) = (number(4), number(8), number(12));
		if reserved != 0 {
			bail!("binary model: the file is damaged");
		}
		let Some((_, next)) = data.split_at_checked(if compressed == 0 { len } else { compressed }) else {
			bail!("binary model: the file is cut short");
		};
		if header.starts_with(b"END\0") {
			return Ok(());
		}
		rest = next;
	}
}

/// What an archive's reader reports, as a document's notes: content kept as opaque objects reads as
/// empty (nothing documents the objects' layout), and whatever else it could not check.
#[doc(hidden)]
pub fn archive_notes(report: &r_object_archive::Report) -> Vec<String> {
	let mut notes: Vec<String> = report
		.embedded_content
		.iter()
		.map(|content| {
			format!(
				"{}.{}: {} value{} kept in the archive as content objects ({} bytes) that have no documented layout; read as empty",
				content.class,
				content.property,
				content.values,
				if content.values == 1 { "" } else { "s" },
				content.bytes
			)
		})
		.collect();
	notes.extend(report.warnings.iter().map(|warning| format!("Roblox archive: {warning}")));
	notes
}

/// How files are read: the reflection database, with the content IDs Roblox replaced by Content
/// properties (ParticleEmitter.Texture by TextureContent, MeshPart.MeshId by MeshContent, ...) read
/// under their own names, and per class those properties with the migration that moves each.
struct Reading {
	database: ReflectionDatabase<'static>,
	content_ids: HashMap<&'static str, Vec<(Ustr, PropertyMigration<'static>)>>,
	/// Per class, canonical properties whose `rbx_binary` serialization converts `Color3` to `Color3uint8` (e.g. `BasePart.Color`).
	color3uint8_props: HashMap<&'static str, Vec<Ustr>>,
	/// Per class, `(serialized_alias, canonical_name)` pairs from `PropertySerialization::SerializesAs`.
	serializes_as: HashMap<&'static str, Vec<(Ustr, Ustr)>>,
}

fn reading() -> &'static Reading {
	static READING: OnceLock<Reading> = OnceLock::new();
	READING.get_or_init(|| {
		let shipped = rbx_reflection_database::get().unwrap_or_else(|_| rbx_reflection_database::get_bundled());
		let is_content = |class: &ClassDescriptor<'static>, name: &str| {
			shipped.superclasses_iter(class).find_map(|class| class.properties.get(name)).is_some_and(|property| matches!(property.data_type, DataType::Value(VariantType::Content)))
		};
		let mut own: Vec<(&'static str, &'static str, PropertyMigration<'static>)> = Vec::new();
		for (&class_name, class) in &shipped.classes {
			for (&name, property) in &class.properties {
				if let PropertyKind::Canonical { serialization: PropertySerialization::Migrate(migration) } = &property.kind
					&& migration.new_property_names().iter().all(|new| is_content(class, new))
				{
					own.push((class_name, name, migration.clone()));
				}
			}
		}
		let mut database = shipped.clone();
		for &(class_name, name, _) in &own {
			if let Some(property) = database.classes.get_mut(class_name).and_then(|class| class.properties.get_mut(name)) {
				property.kind = PropertyKind::Canonical { serialization: PropertySerialization::Serializes };
			}
		}
		// each class with its superclasses' (a Texture's Decal.Texture, a Tool's BackpackItem.TextureId)
		// documented properties newer than the database: an XML file's would be dropped
		for (class_name, name) in [("Lighting", "AmbientOcclusionIntensity"), ("Atmosphere", "StartDistance")] {
			if let Some(class) = database.classes.get_mut(class_name) {
				class.properties.entry(name).or_insert_with(|| PropertyDescriptor::new(name, DataType::Value(VariantType::Float32)));
			}
		}
		let mut content_ids: HashMap<&'static str, Vec<(Ustr, PropertyMigration<'static>)>> = HashMap::new();
		let mut color3uint8_props: HashMap<&'static str, Vec<Ustr>> = HashMap::new();
		let mut serializes_as: HashMap<&'static str, Vec<(Ustr, Ustr)>> = HashMap::new();
		for (&class_name, class) in &shipped.classes {
			let ancestry: Vec<&str> = shipped.superclasses_iter(class).map(|class| class.name).collect();
			let migrations: Vec<_> = own.iter().filter(|(owner, ..)| ancestry.contains(owner)).map(|(_, name, migration)| (rbx_dom_weak::ustr(name), migration.clone())).collect();
			if !migrations.is_empty() {
				content_ids.insert(class_name, migrations);
			}
			let mut c3u8: Vec<Ustr> = Vec::new();
			let mut aliases: Vec<(Ustr, Ustr)> = Vec::new();
			for super_class in shipped.superclasses_iter(class) {
				for (&name, property) in &super_class.properties {
					if let PropertyKind::Canonical { serialization: PropertySerialization::SerializesAs(alias) } = &property.kind {
						let canon_ustr = rbx_dom_weak::ustr(name);
						let alias_ustr = rbx_dom_weak::ustr(alias);
						if !aliases.iter().any(|&(a, _)| a == alias_ustr) {
							aliases.push((alias_ustr, canon_ustr));
						}
						if super_class.properties.get(alias).is_some_and(|p| matches!(p.data_type, DataType::Value(VariantType::Color3uint8))) && !c3u8.contains(&canon_ustr) {
							c3u8.push(canon_ustr);
						}
					}
				}
			}
			if !c3u8.is_empty() {
				color3uint8_props.insert(class_name, c3u8);
			}
			if !aliases.is_empty() {
				serializes_as.insert(class_name, aliases);
			}
		}
		Reading { database, content_ids, color3uint8_props, serializes_as }
	})
}

/// Moves each content ID read under its old name into its Content property, as rbx_binary and
/// rbx_xml migrate one, except that an empty Content does not hide it. A binary file holds a property
/// for every instance of a class or for none, so a writer that knows only the old names (Lune
/// 0.10.2), saving script-made instances beside Studio-saved ones, gives each both: its own and the
/// other generation's empty default. The readers keep the new property whenever it is there, so a
/// script-made emitter's Texture was lost under that empty TextureContent and drew nothing. Where
/// both hold content the new one stays, as there.
fn fold_content_ids(dom: &mut WeakDom, reading: &Reading) {
	let holders: Vec<Ref> = dom.descendants().filter(|instance| reading.content_ids.contains_key(instance.class.as_str())).map(|instance| instance.referent()).collect();
	for referent in holders {
		let Some(instance) = dom.get_by_ref_mut(referent) else {
			continue;
		};
		fold_instance_content_ids_with(instance, reading);
	}
}

/// Normalizes one newly inserted typed-delta instance to match `rbx_binary::to_writer` + [`read_bytes`]
/// bit-for-bit without `.rbxm` serialization: renames serialized aliases to canonical names, folds legacy
/// `ContentId` properties into `Content`, quantizes `Color3uint8`-backed properties (`BasePart.Color`) to
/// `Color3uint8`, and snaps axis-aligned `CFrame` orientations via `Matrix3::to_basic_rotation_id`.
#[doc(hidden)]
pub fn normalize_typed_instance(instance: &mut rbx_dom_weak::Instance) {
	let reading = reading();
	if let Some(aliases) = reading.serializes_as.get(instance.class.as_str()) {
		for &(alias, canonical) in aliases {
			if let Some(val) = instance.properties.remove(&alias) {
				instance.properties.entry(canonical).or_insert(val);
			}
		}
	}
	fold_instance_content_ids_with(instance, reading);
	if let Some(props) = reading.color3uint8_props.get(instance.class.as_str()) {
		for prop in props {
			if let Some(Variant::Color3(c)) = instance.properties.get(prop) {
				let quantized: rbx_dom_weak::types::Color3uint8 = (*c).into();
				instance.properties.insert(*prop, Variant::Color3uint8(quantized));
			}
		}
	}
	for value in instance.properties.values_mut() {
		match value {
			Variant::CFrame(cf) | Variant::OptionalCFrame(Some(cf)) => {
				if let Some(id) = cf.orientation.to_basic_rotation_id()
					&& let Ok(snapped) = rbx_dom_weak::types::Matrix3::from_basic_rotation_id(id)
				{
					cf.orientation = snapped;
				}
			}
			_ => {}
		}
	}
}

fn fold_instance_content_ids_with(instance: &mut rbx_dom_weak::Instance, reading: &Reading) {
	let Some(migrations) = reading.content_ids.get(instance.class.as_str()) else {
		return;
	};
	for (old, migration) in migrations {
		let Some(value) = instance.properties.remove(old) else {
			continue;
		};
		let Ok(migrated) = migration.perform(&value) else {
			continue;
		};
		for &new in migration.new_property_names() {
			let new = rbx_dom_weak::ustr(new);
			let replace = match instance.properties.get(&new) {
				None => true,
				Some(current) => !holds_content(current) && holds_content(&migrated),
			};
			if replace {
				instance.properties.insert(new, migrated.clone());
			}
		}
	}
}

/// The two names of one content value: the Content property and the content ID it replaced
/// (ImageLabel: ImageContent and Image; ShirtGraphic: TextureContent and Graphic).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentNames {
	pub content: &'static str,
	pub legacy: &'static str,
}

/// Either name of a content value on `class` or a superclass (a Texture's Decal.Texture). Files
/// read here hold the Content name alone for IDs migrated by reflection ([`fold_content_ids`]).
/// CharacterMesh also has three integer IDs, which can still be present under their own names.
pub fn content_names(class: &str, name: &str) -> Option<ContentNames> {
	if class == "CharacterMesh" {
		return super::character::asset_names(name);
	}
	reading().content_ids.get(class)?.iter().find_map(|(legacy, migration)| {
		let content = *migration.new_property_names().first()?;
		(legacy.as_str() == name || content == name).then_some(ContentNames { content, legacy: legacy.as_str() })
	})
}

/// A Content or content ID naming a relative local path, as `file://` and that path in `folder`;
/// None for anything else (an asset, an absolute path, another type).
fn local_variant(value: &Variant, folder: &Path) -> Option<Variant> {
	match value {
		Variant::Content(content) => match content.value() {
			ContentType::Uri(uri) => relative_file(uri, folder).map(|uri| rbx_dom_weak::types::Content::from_uri(uri).into()),
			_ => None,
		},
		Variant::ContentId(id) => relative_file(id.as_str(), folder).map(|uri| rbx_dom_weak::types::ContentId::from(uri).into()),
		Variant::Font(font) => {
			let family = relative_file(&font.family, folder);
			let cached = font.cached_face_id.as_deref().and_then(|uri| relative_file(uri, folder));
			if family.is_none() && cached.is_none() {
				return None;
			}
			let mut resolved = font.clone();
			if let Some(uri) = family {
				resolved.family = uri;
			}
			if let Some(uri) = cached {
				resolved.cached_face_id = Some(uri);
			}
			Some(Variant::Font(resolved))
		}
		_ => None,
	}
}

/// `uri` as `file://` and its absolute path when it names a relative local file (r_object_assets'
/// [`r_object_assets::ContentId::File`], or a bare name `folder` holds), its `#` fragment kept (a mesh's
/// `#lod=N`); `%` is escaped as the file URIs' readers decode it.
fn relative_file(uri: &str, folder: &Path) -> Option<String> {
	let text = uri.trim();
	// most content is an asset: no parse, no look on disk
	let starts = |prefix: &str| text.as_bytes().get(..prefix.len()).is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()));
	if text.is_empty() || starts("rbxasset") || starts("rbxthumb://") || starts("http") {
		return None;
	}
	let (path, fragment) = match text.split_once('#') {
		Some((path, fragment)) => (path, Some(fragment)),
		None => (text, None),
	};
	let relative = match r_object_assets::ContentId::parse(path) {
		Ok(r_object_assets::ContentId::File(file)) => file,
		Err(_) if !path.contains("://") && folder.join(path).is_file() => PathBuf::from(path),
		_ => return None,
	};
	if relative.is_absolute() {
		return None;
	}
	let joined = folder.join(relative);
	let joined = std::path::absolute(&joined).unwrap_or(joined);
	let mut resolved = format!("file://{}", joined.display().to_string().replace('%', "%25"));
	if let Some(fragment) = fragment {
		resolved.push('#');
		resolved.push_str(fragment);
	}
	Some(resolved)
}

/// A Content that names something: an asset URI that is not blank, or an object.
fn holds_content(value: &Variant) -> bool {
	match value {
		Variant::Content(content) => match content.value() {
			ContentType::None => false,
			ContentType::Uri(uri) => !uri.trim().is_empty(),
			_ => true,
		},
		_ => true,
	}
}

impl Document {
	pub fn new(dom: WeakDom) -> Self {
		let root = dom.root();
		let mut workspace = None;
		let mut lighting = None;
		let mut material_service = None;
		let mut starter_gui = None;
		let mut loads_characters = true;
		for &child in root.children() {
			let Some(instance) = dom.get_by_ref(child) else {
				continue;
			};
			match instance.class.as_str() {
				"Workspace" => workspace = Some(child),
				"Lighting" => lighting = Some(child),
				"MaterialService" => material_service = Some(child),
				"StarterGui" => starter_gui = Some(child),
				"Players" => loads_characters = super::props::bool(instance, "CharacterAutoLoads", true),
				// a recording's own PlayerGui holds what the player saw
				"PlayerGui" => loads_characters = false,
				_ => {}
			}
		}
		// what a client shows of StarterGui once its character spawns: every LayerCollector in it, copied
		// into PlayerGui (fixtures/screen-guis.luau's places in a Roblox client, 0.747: the ScreenGuis drawn
		// whatever ShowDevelopmentGui says, a disabled one not; with CharacterAutoLoads off nothing is
		// copied until a script loads a character)
		let starter_guis = match starter_gui.and_then(|service| dom.get_by_ref(service)) {
			Some(service) if workspace.is_some() && loads_characters => {
				service.children().iter().copied().filter(|&child| dom.get_by_ref(child).is_some_and(|child| super::props::class_is_a(child.class.as_str(), "LayerCollector"))).collect()
			}
			_ => Vec::new(),
		};
		let is_place = workspace.is_some();
		let roots = match workspace {
			Some(workspace) => dom
				.get_by_ref(workspace)
				.map(|workspace| {
					workspace
						.children()
						.iter()
						.copied()
						.filter(|&child| dom.get_by_ref(child).is_some_and(|instance| !matches!(instance.class.as_str(), "Terrain" | "Camera")))
						.collect()
				})
				.unwrap_or_default(),
			None => root.children().to_vec(),
		};
		let mut roots: Vec<Ref> = roots;
		let mut homes: HashMap<Ref, Ref> = workspace.map(|workspace| roots.iter().map(|&root| (root, workspace)).collect()).unwrap_or_default();
		if is_place {
			let services = dom.root().children().iter().copied().filter(|&child| dom.get_by_ref(child).is_some_and(|service| ADORNING_SERVICES.contains(&service.class.as_str())));
			let mut stack: Vec<Ref> = services.collect();
			while let Some(instance) = stack.pop().and_then(|referent| dom.get_by_ref(referent)) {
				let adorns = instance.class == "Highlight" || super::adornments::is_drawn_class(instance.class.as_str()) && drawn_from_gui(&dom, instance);
				if adorns && super::props::reference(instance, "Adornee").is_some() {
					roots.push(instance.referent());
					homes.insert(instance.referent(), instance.parent());
				} else {
					stack.extend(instance.children().iter().rev().copied());
				}
			}
		}
		Self { dom, salt: String::new(), is_place, roots, homes: Arc::new(homes), starter_guis, lighting, material_service, setting: None, setting_variants: None, seeds: HashMap::new(), play: false, scripted: false, relative_to: None, keep_invisible: false, notes: Vec::new() }
	}

	/// The place's StarterGui ScreenGuis a client shows once its character spawns (its PlayerGui's
	/// copies of them), drawn over the view as a PlayerGui's are (notes/render.md "ScreenGuis").
	pub fn starter_guis(&self) -> &[Ref] {
		&self.starter_guis
	}

	/// Reads its content's relative local paths from `folder` (a job's caller's working directory: a
	/// service runs in its state dir): every Content and content ID naming one (`output/x.mesh`,
	/// `file://output/x.mesh`, as a game's asset table may hold a file not uploaded yet) becomes `file://` and the
	/// absolute path, and so does what a playback sets later ([`Document::local_content`]). Returns
	/// how many it changed. A map added after keeps its own.
	pub fn read_relative_to(&mut self, folder: &Path) -> usize {
		let folder = std::path::absolute(folder).unwrap_or_else(|_| folder.to_path_buf());
		let mut changed = 0;
		let referents: Vec<Ref> = self.dom.descendants().map(|instance| instance.referent()).collect();
		for referent in referents {
			let Some(instance) = self.dom.get_by_ref_mut(referent) else {
				continue;
			};
			for value in instance.properties.values_mut() {
				if let Some(resolved) = local_variant(value, &folder) {
					*value = resolved;
					changed += 1;
				}
			}
		}
		self.relative_to = Some(folder);
		changed
	}

	/// `value` with a relative local path read from [`Document::relative_to`] (a playback's set of a
	/// Content or content ID); other values as they are.
	#[doc(hidden)]
	pub fn local_content(&self, value: Variant) -> Variant {
		match &self.relative_to {
			Some(folder) => local_variant(&value, folder).unwrap_or(value),
			None => value,
		}
	}

	/// Draws another file's world around this one's, as the setting it sits in (`--map`: a game map):
	/// a copy of what `map` draws (a place's Workspace children, a model's top-level instances) in a
	/// Folder at the root named `Map` (`Map (setting)` when the root has a `Map`: a recording's
	/// mounted map), drawn after this document's own. `origin` (x, y, z, yaw in degrees) is the point
	/// of the map that lands on this document's origin, the map turned by the yaw about it. Returns
	/// the Folder's name, which [`Document::setting`] keeps.
	pub fn add_setting(&mut self, map: &Document, origin: Option<[f32; 4]>) -> String {
		let root = self.dom.root_ref();
		let taken = |name: &str| self.dom.root().children().iter().any(|&child| self.dom.get_by_ref(child).is_some_and(|instance| instance.name == name));
		let name = if taken("Map") { "Map (setting)" } else { "Map" }.to_string();
		let holder = self.dom.insert(root, InstanceBuilder::new("Folder").with_name(name.clone()));
		for &child in &map.roots {
			let copy = map.dom.clone_into_external(child, &mut self.dom);
			self.dom.transfer_within(copy, holder);
		}
		if let Some([x, y, z, yaw]) = origin {
			let shift = glam::Affine3A::from_rotation_y(-yaw.to_radians()) * glam::Affine3A::from_translation(glam::Vec3::new(-x, -y, -z));
			let parts: Vec<Ref> = self.dom.descendants_of(holder).filter(|instance| super::props::is_a(instance, "BasePart")).map(|instance| instance.referent()).collect();
			for referent in parts {
				let Some(instance) = self.dom.get_by_ref_mut(referent) else {
					continue;
				};
				if let Some(Variant::CFrame(cframe)) = instance.properties.get(&rbx_dom_weak::ustr("CFrame")) {
					let moved = super::build::cframe(shift * super::props::to_affine(cframe));
					instance.properties.insert(rbx_dom_weak::ustr("CFrame"), Variant::CFrame(moved));
				}
			}
		}
		self.roots.push(holder);
		self.setting = Some(name.clone());
		self.setting_variants = Some((holder, map.allows_exported_variants()));
		name
	}

	/// Studio exports a model with its variants beside it. A place or a recording with a MaterialService
	/// takes variants only from that service, which the scene reads separately.
	fn allows_exported_variants(&self) -> bool {
		!self.is_place && self.material_service.is_none()
	}

	/// A model drawn as a setting can bring its own variants without making a place's loose ones work.
	#[doc(hidden)]
	pub fn exported_variant(&self, instance: &rbx_dom_weak::Instance) -> bool {
		if let Some((folder, exported)) = self.setting_variants {
			let mut parent = instance.parent();
			while let Some(holder) = self.dom.get_by_ref(parent) {
				if parent == folder {
					return exported;
				}
				parent = holder.parent();
			}
		}
		self.allows_exported_variants()
	}

	/// The seed ([`super::Part::seed`]) of a part a playback has moved or resized, from its position and
	/// size as loaded; `None` for one it has not (its seed is that of where it is).
	pub fn loaded_seed(&self, referent: Ref) -> Option<u64> {
		self.seeds.get(&referent).copied()
	}

	/// Keeps a part's seed from its CFrame and Size as they are, before a playback first changes
	/// either: a lerp's rounding, let alone a motion, then leaves its random draws as they were.
	#[doc(hidden)]
	pub fn keep_seed(&mut self, referent: Ref) {
		if self.seeds.contains_key(&referent) {
			return;
		}
		let seed = self.dom.get_by_ref(referent).filter(|instance| super::props::is_a(instance, "BasePart")).and_then(super::extract::current_seed);
		if let Some(seed) = seed {
			self.seeds.insert(referent, seed);
		}
	}

	/// Swaps the loaded-seed map with `other` (used by [`super::playback::FileOverlay`] when
	/// toggling a single live [`Document`] between file and applied states).
	#[doc(hidden)]
	pub fn swap_seeds(&mut self, other: &mut HashMap<Ref, u64>) {
		std::mem::swap(&mut self.seeds, other);
	}

	/// A copy of the document with the same referents, so a scene extracted from this one names the
	/// copy's instances too (a clip's threads each change a copy of the document its scene came
	/// from; a file read again gets new referents).
	pub fn copy(&self) -> Document {
		let builder = |instance: &rbx_dom_weak::Instance| {
			InstanceBuilder::new(instance.class)
				.with_referent(instance.referent())
				.with_name(instance.name.clone())
				.with_properties(instance.properties.iter().map(|(name, value)| (*name, value.clone())))
		};
		let root = self.dom.root();
		let mut dom = WeakDom::new(builder(root));
		// parents before their children, children in their order
		let mut queue: std::collections::VecDeque<Ref> = root.children().iter().copied().collect();
		while let Some(referent) = queue.pop_front() {
			if let Some(instance) = self.dom.get_by_ref(referent) {
				dom.insert(instance.parent(), builder(instance));
				queue.extend(instance.children().iter().copied());
			}
		}
		Document { dom, salt: self.salt.clone(), is_place: self.is_place, roots: self.roots.clone(), homes: self.homes.clone(), starter_guis: self.starter_guis.clone(), lighting: self.lighting, material_service: self.material_service, setting: self.setting.clone(), setting_variants: self.setting_variants, seeds: self.seeds.clone(), play: self.play, scripted: self.scripted, relative_to: self.relative_to.clone(), keep_invisible: self.keep_invisible, notes: self.notes.clone() }
	}

	/// Gives the document a Lighting for a playback to change, in place of its own: a copy of
	/// `place`'s (a model drawn in that place's light, `--lighting-from`), else, when it has none, one
	/// holding r-object's default environment, the light a model is drawn in. It is not drawn. The Terrain's
	/// Clouds go with it, at [`CLOUDS_PATH`]: a copy of `place`'s, else the document's own, and a
	/// disabled Clouds (no clouds, as r-object's default environment and a place without any draw) when there
	/// are none.
	pub fn give_lighting(&mut self, place: Option<&LightingCopy>) {
		let lighting = match place {
			Some(place) => {
				if let Some(own) = self.lighting {
					self.dom.transfer_within(own, Ref::none());
					self.roots.retain(|&root| root != own);
				}
				let copy = place.dom.clone_into_external(place.lighting, &mut self.dom);
				self.dom.transfer_within(copy, self.dom.root_ref());
				Some(copy)
			}
			None if self.lighting.is_none() => {
				let properties = super::Environment::default().lighting_properties();
				Some(self.dom.insert(self.dom.root_ref(), InstanceBuilder::new("Lighting").with_properties(properties)))
			}
			None => None,
		};
		if lighting.is_some() {
			self.lighting = lighting;
		}
		let own = self.clouds();
		if place.is_none() && own.is_some() {
			return;
		}
		if let Some(own) = own {
			self.dom.transfer_within(own, Ref::none());
		}
		let terrain = self.terrain();
		let clouds = match place.and_then(|place| place.clouds.map(|clouds| (place, clouds))) {
			Some((place, clouds)) => {
				let copy = place.dom.clone_into_external(clouds, &mut self.dom);
				self.dom.transfer_within(copy, terrain);
				copy
			}
			None => {
				// (the values a new Clouds holds in Roblox, as Clouds::read reads one without them)
				let off = InstanceBuilder::new("Clouds")
					.with_property("Enabled", false)
					.with_property("Cover", 0.5f32)
					.with_property("Density", 0.7f32)
					.with_property("Color", rbx_dom_weak::types::Color3::new(1.0, 1.0, 1.0));
				self.dom.insert(terrain, off)
			}
		};
		if let Some(instance) = self.dom.get_by_ref_mut(clouds) {
			instance.name = CLOUDS_PATH[2].into();
		}
	}

	/// Puts `fragment`'s top-level instances under the instances `parents` names, in order (a dotted path; empty: this file's
	/// root), as if this file had held them: what a recording made as it is drawn hands over ([`super::live`]). They keep
	/// their referents; one put at the root is drawn as the file's own roots are.
	pub fn graft(&mut self, mut fragment: Document, parents: &[String]) -> Result<()> {
		let tops: Vec<Ref> = fragment.dom.root().children().to_vec();
		if tops.len() != parents.len() {
			bail!("a fragment of {} top-level instances came with {} parents", tops.len(), parents.len());
		}
		let root = self.dom.root_ref();
		for (top, path) in tops.into_iter().zip(parents) {
			let parent = if path.trim().is_empty() {
				root
			} else {
				super::playback::resolve(self, path)?.first().copied().with_context(|| format!("no instance {path:?} to put a fragment under"))?
			};
			let class = fragment.dom.get_by_ref(top).map(|instance| instance.class.to_string()).unwrap_or_default();
			fragment.dom.transfer(top, &mut self.dom, parent);
			if parent == root {
				self.roots.push(top);
				match class.as_str() {
					"Lighting" => self.lighting = Some(top),
					"MaterialService" => self.material_service = Some(top),
					_ => {}
				}
			}
		}
		self.notes.append(&mut fragment.notes);
		Ok(())
	}

	/// The Terrain's Clouds it draws: a Clouds in its Workspace's Terrain.
	pub fn clouds(&self) -> Option<Ref> {
		let dom = &self.dom;
		let terrain = child_of_class(dom, dom.root_ref(), "Workspace").and_then(|workspace| child_of_class(dom, workspace, "Terrain"))?;
		let on = dom.get_by_ref(terrain)?.children().iter().copied().find(|&child| dom.get_by_ref(child).is_some_and(|child| child.class == "Clouds" && super::props::bool(child, "Enabled", true)));
		on.or_else(|| child_of_class(dom, terrain, "Clouds"))
	}

	/// The Workspace's CurrentCamera, or its first Camera where the file names none.
	pub fn current_camera(&self) -> Option<Ref> {
		let dom = &self.dom;
		let workspace = child_of_class(dom, dom.root_ref(), "Workspace")?;
		let named = super::props::reference(dom.get_by_ref(workspace)?, "CurrentCamera").filter(|&camera| dom.get_by_ref(camera).is_some_and(|camera| camera.class == "Camera"));
		named.or_else(|| child_of_class(dom, workspace, "Camera"))
	}

	/// Its Workspace's Terrain, made (and a Workspace for a model, which is not drawn) when there is none.
	fn terrain(&mut self) -> Ref {
		let root = self.dom.root_ref();
		let workspace = match child_of_class(&self.dom, root, "Workspace") {
			Some(workspace) => workspace,
			None => self.dom.insert(root, InstanceBuilder::new("Workspace").with_name(CLOUDS_PATH[0])),
		};
		match child_of_class(&self.dom, workspace, "Terrain") {
			Some(terrain) => terrain,
			None => self.dom.insert(workspace, InstanceBuilder::new("Terrain").with_name(CLOUDS_PATH[1])),
		}
	}

	/// Whether root `referent` is walked from the roots where it stands now. A playback can take a root out of
	/// the world (a place's Workspace child parented away, any root parented to nil), park it under a GUI, which
	/// draws nothing in the world (a game hides its map in a ViewportFrame), or move it under another root, whose
	/// walk then meets it.
	#[doc(hidden)]
	pub fn holds_root(&self, referent: Ref) -> bool {
		self.root_stands(referent, |referent| self.dom.get_by_ref(referent).map_or_else(Ref::none, |instance| instance.parent()))
	}

	/// [`Document::holds_root`], with each instance's parent from `parent_of` (a moment of a playback).
	#[doc(hidden)]
	pub fn root_stands(&self, referent: Ref, parent_of: impl Fn(Ref) -> Ref) -> bool {
		let home = self.homes.get(&referent).copied().unwrap_or_else(|| self.dom.root_ref());
		let mut current = parent_of(referent);
		if current == home {
			return true;
		}
		let workspace_child = self.is_place && self.dom.get_by_ref(home).is_some_and(|home| home.class == "Workspace");
		for _ in 0..4096 {
			// (nil: out of the world)
			let Some(holder) = self.dom.get_by_ref(current) else {
				return false;
			};
			if current == home {
				return true;
			}
			if current == self.dom.root_ref() {
				return !workspace_child;
			}
			if self.roots.contains(&current) || super::extract::walk_stops(self, current, holder.class.as_str()) {
				return false;
			}
			current = parent_of(current);
		}
		false
	}

	/// The roots walked now ([`Document::holds_root`]).
	#[doc(hidden)]
	pub fn held_roots(&self) -> Vec<Ref> {
		self.roots.iter().copied().filter(|&root| self.holds_root(root)).collect()
	}

	/// Restricts drawing to one instance, found by a dotted path of names from the file's root
	/// (`Workspace.Map.House`, or `House.Door` in a model). A segment holding dots can be quoted:
	/// `Folder["Item.Name"]`.
	pub fn select(&mut self, path: &str) -> Result<()> {
		let segments = split_path(path)?;
		let mut current = self.dom.root_ref();
		for segment in &segments {
			let instance = self.dom.get_by_ref(current).context("broken DOM")?;
			let next = instance.children().iter().copied().find(|&child| self.dom.get_by_ref(child).is_some_and(|child| &child.name == segment));
			match next {
				Some(next) => current = next,
				None => {
					let names: Vec<_> = instance.children().iter().filter_map(|&child| self.dom.get_by_ref(child)).map(|child| child.name.as_str()).take(20).collect();
					bail!("no instance {segment:?} under {:?} (children: {})", instance.name, names.join(", "));
				}
			}
		}
		self.roots = vec![current];
		let parent = self.dom.get_by_ref(current).map_or_else(Ref::none, |instance| instance.parent());
		self.homes = Arc::new(HashMap::from([(current, parent)]));
		self.starter_guis.clear();
		Ok(())
	}

	/// Sets TextureSpeed to 0 on every drawn Beam that scrolls (TextureSpeed defaults to 1) and returns
	/// how many: Studio scrolls a beam's texture from when it enters the world, so its frames never
	/// settle, while a still render draws the texture at rest (notes/render.md "Beams").
	pub fn hold_beams(&mut self) -> usize {
		let mut scrolling = Vec::new();
		let mut stack = self.roots.clone();
		while let Some(referent) = stack.pop() {
			let Some(instance) = self.dom.get_by_ref(referent) else {
				continue;
			};
			stack.extend(instance.children().iter().copied());
			let speed = match instance.properties.get(&rbx_dom_weak::ustr("TextureSpeed")) {
				Some(rbx_dom_weak::types::Variant::Float32(speed)) => *speed,
				_ => 1.0,
			};
			if instance.class == "Beam" && speed != 0.0 {
				scrolling.push(referent);
			}
		}
		for &referent in &scrolling {
			if let Some(instance) = self.dom.get_by_ref_mut(referent) {
				instance.properties.insert(rbx_dom_weak::ustr("TextureSpeed"), rbx_dom_weak::types::Variant::Float32(0.0));
			}
		}
		scrolling.len()
	}

	/// The dotted path of an instance from the file's root (services included for places).
	pub fn path_of(&self, referent: Ref) -> String {
		let mut path = String::new();
		for instance in self.instances_to(referent) {
			push_segment(&mut path, &instance.name);
		}
		path
	}

	/// The paths of an instance and its ancestors, the file's topmost first and its own last, each as
	/// [`Document::path_of`] writes it: what holds a path, known from the instances rather than by
	/// reading the path back.
	pub fn lineage(&self, referent: Ref) -> Vec<String> {
		let mut path = String::new();
		self.instances_to(referent).into_iter().map(|instance| push_segment(&mut path, &instance.name).clone()).collect()
	}

	/// The instances from the file's topmost instance down to `referent`.
	#[doc(hidden)]
	pub fn instances_to(&self, referent: Ref) -> Vec<&rbx_dom_weak::Instance> {
		let mut instances = Vec::new();
		let mut current = referent;
		while let Some(instance) = self.dom.get_by_ref(current) {
			if current == self.dom.root_ref() {
				break;
			}
			instances.push(instance);
			current = instance.parent();
		}
		instances.reverse();
		instances
	}
}

/// A name as one step of a dotted path, as [`split_path`] reads it back: quoted (`["a.b"]`, or with
/// single quotes when it holds a double one) when a dot or bracket would split it, edge spaces would
/// be trimmed, or it is empty, as r-engine writes a playback's paths (r-engine's record::segment). One game's assets
/// hold such names: `Exp4 [5]`.
pub fn path_segment(name: &str) -> String {
	if name.is_empty() || name.contains(['.', '[', ']']) || name.starts_with(char::is_whitespace) || name.ends_with(char::is_whitespace) {
		let quote = if name.contains('"') { '\'' } else { '"' };
		format!("[{quote}{name}{quote}]")
	} else {
		name.to_string()
	}
}

/// `path` with `name` as its next step.
pub fn push_segment<'a>(path: &'a mut String, name: &str) -> &'a String {
	let segment = path_segment(name);
	if !path.is_empty() && !segment.starts_with('[') {
		path.push('.');
	}
	path.push_str(&segment);
	path
}

#[doc(hidden)]
pub fn split_path(path: &str) -> Result<Vec<String>> {
	let mut segments = Vec::new();
	let mut rest = path.trim();
	while !rest.is_empty() {
		if let Some(after) = rest.strip_prefix('[') {
			let quote = after.chars().next().filter(|c| *c == '"' || *c == '\'').context("expected a quoted name after [")?;
			let end = after[1..].find(quote).context("unterminated quoted name")? + 1;
			segments.push(after[1..end].to_string());
			rest = after[end + 1..].strip_prefix(']').context("expected ] after a quoted name")?;
		} else {
			let end = rest.find(['.', '[']).unwrap_or(rest.len());
			if end > 0 {
				segments.push(rest[..end].to_string());
			}
			rest = &rest[end..];
		}
		rest = rest.strip_prefix('.').unwrap_or(rest);
	}
	if segments.first().is_some_and(|first| first == "game") {
		segments.remove(0);
	}
	Ok(segments)
}

