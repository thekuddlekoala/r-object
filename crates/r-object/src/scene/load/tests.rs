	use super::split_path;

	/// A binary model with any byte changed is refused or read, and one cut short at any byte is refused: never a panic.
	#[test]
	fn a_damaged_binary_model_is_refused() {
		use rbx_dom_weak::{InstanceBuilder, WeakDom};
		let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
		let model = dom.insert(dom.root_ref(), InstanceBuilder::new("Model").with_child(InstanceBuilder::new("Part").with_child(InstanceBuilder::new("Decal"))));
		let mut whole = Vec::new();
		rbx_binary::to_writer(&mut whole, &dom, &[model]).unwrap();
		assert!(super::read_bytes(&whole).is_ok());
		for at in 32..whole.len() {
			let mut damaged = whole.clone();
			damaged[at] ^= 1;
			let _ = super::read_bytes(&damaged);
		}
		// (within the last chunk's `</roblox>` too)
		for end in 14..whole.len() {
			let error = format!("{:#}", super::read_bytes(&whole[..end]).err().unwrap());
			assert_eq!(error, "binary model: the file is cut short", "{end} of {} bytes", whole.len());
		}
	}

	/// A file whose ParticleEmitters mix the two generations of their texture: a writer that knows only
	/// the old Texture (Lune 0.10.2's) saving a script-made emitter beside ones Studio saved with
	/// TextureContent. The binary format holds a property for every instance of a class, so each emitter
	/// gets the other generation's empty default; every emitter keeps its own texture, and one saved
	/// without any stays without.
	#[test]
	fn mixed_content_generations_keep_each_instances_texture() {
		use rbx_dom_weak::types::{Content, ContentId};
		use rbx_dom_weak::{InstanceBuilder, WeakDom};
		use rbx_reflection::{PropertyKind, PropertySerialization};

		let mut writer = rbx_reflection_database::get_bundled().clone();
		let emitter = writer.classes.get_mut("ParticleEmitter").unwrap();
		emitter.properties.get_mut("Texture").unwrap().kind = PropertyKind::Canonical { serialization: PropertySerialization::Serializes };
		emitter.default_properties.remove("Texture");
		emitter.default_properties.remove("TextureContent");
		let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
		let root = dom.root_ref();
		let model = dom.insert(root, InstanceBuilder::new("Model").with_name("Effect"));
		let part = dom.insert(model, InstanceBuilder::new("Part").with_name("Rock"));
		dom.insert(part, InstanceBuilder::new("ParticleEmitter").with_name("Scripted").with_property("Texture", ContentId::from("rbxassetid://1")));
		dom.insert(part, InstanceBuilder::new("ParticleEmitter").with_name("Saved").with_property("TextureContent", Content::from_uri("rbxassetid://2")));
		dom.insert(part, InstanceBuilder::new("ParticleEmitter").with_name("Bare").with_property("TextureContent", Content::none()));
		let mut bytes = Vec::new();
		rbx_binary::Serializer::new().reflection_database(&writer).serialize(&mut bytes, &dom, &[model]).unwrap();

		let document = super::read_bytes(&bytes).unwrap();
		let scene = crate::scene::extract::extract(&document);
		let texture = |name: &str| scene.particles.iter().find(|emitter| emitter.path.ends_with(name)).unwrap().texture.clone();
		assert_eq!(texture("Scripted").as_deref(), Some("rbxassetid://1"));
		assert_eq!(texture("Saved").as_deref(), Some("rbxassetid://2"));
		assert_eq!(texture("Bare"), None);
		// the old property folds into the new one, as the readers' own migration leaves a file
		assert!(document.dom.descendants().all(|instance| !instance.properties.contains_key(&rbx_dom_weak::ustr("Texture"))));
	}

	/// A content ID's old name and its Content property name one value, either way round, on the class
	/// that has it and the classes inheriting it; other properties are none.
	#[test]
	fn content_ids_and_their_content_properties() {
		use super::{ContentNames, content_names};
		let names = |content, legacy| Some(ContentNames { content, legacy });
		for class in ["ImageLabel", "ImageButton", "ImageHandleAdornment"] {
			assert_eq!(content_names(class, "Image"), names("ImageContent", "Image"), "{class}");
			assert_eq!(content_names(class, "ImageContent"), names("ImageContent", "Image"), "{class}");
		}
		assert_eq!(content_names("ImageButton", "HoverImage"), names("HoverImageContent", "HoverImage"));
		assert_eq!(content_names("ImageButton", "PressedImage"), names("PressedImageContent", "PressedImage"));
		for class in ["Decal", "Texture", "ParticleEmitter", "Beam", "Trail"] {
			assert_eq!(content_names(class, "Texture"), names("TextureContent", "Texture"), "{class}");
			assert_eq!(content_names(class, "TextureContent"), names("TextureContent", "Texture"), "{class}");
		}
		assert_eq!(content_names("MeshPart", "TextureID"), names("TextureContent", "TextureID"));
		assert_eq!(content_names("MeshPart", "MeshId"), names("MeshContent", "MeshId"));
		assert_eq!(content_names("MeshPart", "MeshContent"), names("MeshContent", "MeshId"));
		assert_eq!(content_names("SpecialMesh", "TextureId"), names("TextureContent", "TextureId"));
		assert_eq!(content_names("SpecialMesh", "MeshId"), names("MeshContent", "MeshId"));
		assert_eq!(content_names("ShirtGraphic", "Graphic"), names("TextureContent", "Graphic"));
		assert_eq!(content_names("Sky", "SkyboxBk"), names("SkyboxBackContent", "SkyboxBk"));
		assert_eq!(content_names("SurfaceAppearance", "ColorMap"), names("ColorMapContent", "ColorMap"));
		assert_eq!(content_names("UnionOperation", "AssetId"), names("Content", "AssetId"));
		// a class's own content IDs only, and only content IDs
		assert_eq!(content_names("Part", "Texture"), None);
		assert_eq!(content_names("MeshPart", "Texture"), None);
		assert_eq!(content_names("ParticleEmitter", "Rate"), None);
		assert_eq!(content_names("NotAClass", "Image"), None);
	}

	/// `--map`: another file's world drawn around the model, moved so its origin point lands on the
	/// model's origin, in a Folder named apart from a root `Map` the model has (a recording's mounted
	/// map); what an orbit frames, and the lint's emitters, are the model's alone.
	#[test]
	fn a_map_is_drawn_around_the_model_and_never_framed() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use glam::{Affine3A, Vec3};

		let mut map = ModelBuilder::new("Bridge");
		map.part(&PartSpec { name: "Deck".into(), cframe: Affine3A::from_translation(Vec3::new(100.0, 20.0, 50.0)), size: Vec3::new(60.0, 2.0, 20.0), ..Default::default() });
		let tower = map.part(&PartSpec { name: "Tower".into(), cframe: Affine3A::from_translation(Vec3::new(130.0, 40.0, 50.0)), size: Vec3::new(4.0, 40.0, 4.0), ..Default::default() });
		map.child(tower, rbx_dom_weak::InstanceBuilder::new("ParticleEmitter").with_name("Smoke"));
		let map = map.into_document();

		let mut model = ModelBuilder::new("Map");
		model.part(&PartSpec { name: "Unit".into(), size: Vec3::new(2.0, 5.0, 1.0), ..Default::default() });
		let mut document = model.into_document();
		let name = document.add_setting(&map, Some([100.0, 21.0, 50.0, 90.0]));
		assert_eq!(name, "Map (setting)", "the model's own root is named Map");

		let scene = crate::scene::extract::extract(&document);
		assert_eq!(scene.parts.len(), 3);
		let deck = scene.parts.iter().find(|part| part.path.ends_with("Deck")).unwrap();
		assert!(Vec3::from(deck.cframe.translation).abs_diff_eq(Vec3::new(0.0, -1.0, 0.0), 1e-3), "the deck's middle lands under the origin: {:?}", deck.cframe.translation);
		// turned 90 degrees about the origin point: the tower, 30 studs along +X, is 30 studs along +Z
		let tower = scene.parts.iter().find(|part| part.path.ends_with("Tower")).unwrap();
		assert!(Vec3::from(tower.cframe.translation).abs_diff_eq(Vec3::new(0.0, 19.0, 30.0), 1e-3), "{:?}", tower.cframe.translation);

		let subject = scene.framing_subject().expect("a scene with a map has a subject");
		assert_eq!(subject.parts.iter().map(|part| part.path.as_str()).collect::<Vec<_>>(), ["Map.Unit"]);
		assert!(subject.particles.is_empty(), "the map's emitters are not the model's");
		let (min, max) = subject.bounds().unwrap();
		assert!(min.abs_diff_eq(Vec3::new(-1.0, -2.5, -0.5), 1e-3) && max.abs_diff_eq(Vec3::new(1.0, 2.5, 0.5), 1e-3));
		assert!(crate::scene::extract::extract(&map).framing_subject().is_none(), "no map, no subject");
	}

	#[test]
	fn paths() {
		assert_eq!(split_path("Workspace.Map.House").unwrap(), ["Workspace", "Map", "House"]);
		assert_eq!(split_path("game.Workspace[\"A.B\"].C").unwrap(), ["Workspace", "A.B", "C"]);
		assert_eq!(split_path("['x.y']").unwrap(), ["x.y"]);
	}

	#[test]
	fn a_model_is_given_the_light_it_is_drawn_in() {
		use crate::scene::Environment;
		use crate::scene::build::{ModelBuilder, PartSpec};
		let mut model = ModelBuilder::new("M");
		model.part(&PartSpec::default());
		let mut document = model.into_document();
		document.give_lighting(None);
		let lit = crate::scene::extract::environment(&document).unwrap();
		let default = Environment::default();
		assert_eq!((lit.ambient, lit.outdoor_ambient, lit.brightness, lit.clock_time, lit.exposure_compensation), (default.ambient, default.outdoor_ambient, default.brightness, default.clock_time, default.exposure_compensation));
		assert_eq!((lit.technology, lit.global_shadows, lit.fog_end, lit.environment_specular_scale), (default.technology, default.global_shadows, default.fog_end, default.environment_specular_scale));
		assert!(lit.sky.is_none() && lit.atmosphere.is_none() && lit.effects.is_empty());
		assert!(!document.roots.contains(&document.lighting.unwrap()), "not drawn");
		// a copy keeps every referent, name, parent and property
		let copy = document.copy();
		assert_eq!((copy.lighting, &copy.roots), (document.lighting, &document.roots));
		for instance in document.dom.descendants() {
			let other = copy.dom.get_by_ref(instance.referent()).unwrap();
			assert_eq!((&other.name, other.parent(), other.children(), other.properties.len()), (&instance.name, instance.parent(), instance.children(), instance.properties.len()));
		}
	}
	/// A place and a model as Roblox archives: read as what they hold, the values the archive keeps in
	/// objects of their own back in their properties.
	#[test]
	fn an_archive_reads_as_the_place_or_model_it_holds() {
		use rbx_dom_weak::{InstanceBuilder, WeakDom};

		let source = "-- long enough to be kept apart\n".repeat(8);
		let dom = WeakDom::new(InstanceBuilder::new("DataModel").with_children([
			InstanceBuilder::new("Workspace").with_children([InstanceBuilder::new("Part").with_name("Rock")]),
			InstanceBuilder::new("ServerScriptService").with_children([InstanceBuilder::new("Script").with_name("Main").with_property("Source", source.as_str())]),
		]));
		let mut place = Vec::new();
		rbx_binary::to_writer(&mut place, &dom, dom.root().children()).unwrap();
		let source_of = |document: &super::Document| {
			let script = document.dom.descendants().find(|instance| instance.name == "Main").unwrap();
			match script.properties.get(&rbx_dom_weak::ustr("Source")) {
				Some(rbx_dom_weak::types::Variant::String(text)) => Some(text.clone()),
				_ => None,
			}
		};

		// the place alone, wrapped, and wrapped with its source moved out
		for bytes in [place.clone(), r_object_archive::Builder::place(place.clone()).build().unwrap(), r_object_archive::Builder::place(place.clone()).externalize(16).build().unwrap()] {
			let document = super::read_bytes(&bytes).unwrap();
			assert!(document.is_place);
			assert_eq!(document.roots.len(), 1, "the Workspace's part");
			assert_eq!(source_of(&document).as_deref(), Some(source.as_str()));
			assert!(document.notes.is_empty(), "{:?}", document.notes);
		}
		// the scene as the archive stores it has no source for a reader that does not know archives:
		// what reading the archive first prevents
		let archived = r_object_archive::Builder::place(place.clone()).externalize(16).build().unwrap();
		let stored = r_object_archive::Archive::open(&archived).unwrap().root().unwrap().bytes.to_vec();
		let misread = rbx_binary::from_reader(stored.as_slice()).unwrap();
		assert!(!misread.descendants().find(|instance| instance.name == "Main").unwrap().properties.contains_key(&rbx_dom_weak::ustr("Source")));

		let model = WeakDom::new(InstanceBuilder::new("DataModel").with_children([InstanceBuilder::new("Model").with_name("Rig").with_children([InstanceBuilder::new("Part").with_name("Torso")])]));
		let mut bytes = Vec::new();
		rbx_binary::to_writer(&mut bytes, &model, model.root().children()).unwrap();
		let document = super::read_bytes(&r_object_archive::Builder::model(bytes).build().unwrap()).unwrap();
		assert!(!document.is_place);
		assert_eq!(document.roots.len(), 1);

		// a ZIP that is no archive, and an archive cut short, say what they are
		let zip = b"PK\x05\x06\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
		let error = super::read_bytes(zip).err().unwrap().to_string();
		assert!(error.starts_with("Roblox archive: "), "{error}");
		let error = super::read_bytes(&archived[..archived.len() / 2]).err().unwrap().to_string();
		assert!(error.starts_with("Roblox archive: "), "{error}");
		let error = super::read_bytes(b"version 4.00\n").err().unwrap().to_string();
		assert!(error.starts_with("not a Roblox model, place or archive"), "{error}");
	}

	/// A place file's Lighting is drawn in the LightingStyle and PrioritizeLightingQuality that Studio and a client have of it:
	/// what its Technology becomes when it lacks the engine's migration marker, whatever it saves of the two, and the file's
	/// with the marker, which the places Studio saves have. A model file's Lighting (a recording's scene states the one its
	/// client had) keeps its values, marker or not.
	#[test]
	fn a_place_without_the_migration_marker_is_lit_by_its_technology() {
		use rbx_dom_weak::types::{Attributes, Enum, Variant};
		use rbx_dom_weak::{InstanceBuilder, WeakDom};

		let read = |place: bool, technology: Option<u32>, (soft, prioritize): (u32, bool), marker: Option<bool>| -> (u32, bool) {
			let mut lighting = InstanceBuilder::new("Lighting").with_property("LightingStyle", Variant::Enum(Enum::from_u32(soft))).with_property("PrioritizeLightingQuality", prioritize);
			if let Some(technology) = technology {
				lighting = lighting.with_property("Technology", Variant::Enum(Enum::from_u32(technology)));
			}
			if let Some(marker) = marker {
				lighting = lighting.with_property("Attributes", Attributes::new().with("RBX_LightingTechnologyUnifiedMigration", marker));
			}
			let mut root = InstanceBuilder::new("DataModel").with_child(lighting);
			if place {
				root = root.with_child(InstanceBuilder::new("Workspace"));
			}
			let dom = WeakDom::new(root);
			let mut bytes = Vec::new();
			rbx_binary::to_writer(&mut bytes, &dom, dom.root().children()).unwrap();
			let document = super::read_bytes(&bytes).unwrap();
			assert_eq!(document.is_place, place);
			let environment = crate::scene::extract::environment(&document).unwrap();
			(environment.lighting_style, environment.prioritize_lighting_quality)
		};
		const REALISTIC: u32 = 0;
		const SOFT: u32 = crate::scene::environment::LIGHTING_STYLE_SOFT;
		for saved in [(SOFT, true), (REALISTIC, false)] {
			for (technology, drawn) in [
				(None, (SOFT, false)),
				(Some(0), (SOFT, false)),
				(Some(1), (SOFT, false)),
				(Some(2), (SOFT, false)),
				(Some(3), (SOFT, true)),
				(Some(4), (REALISTIC, true)),
				(Some(5), (SOFT, false)),
			] {
				assert_eq!(read(true, technology, saved, None), drawn, "Technology {technology:?}, saved {saved:?}");
				assert_eq!(read(true, technology, saved, Some(false)), drawn, "Technology {technology:?}, saved {saved:?}, the marker false");
				assert_eq!(read(true, technology, saved, Some(true)), saved, "Technology {technology:?}, the marker");
				assert_eq!(read(false, technology, saved, None), saved, "Technology {technology:?}, a model file");
			}
		}
	}

	/// A Compatibility place opened without the migration marker gets what Studio does to its Lighting
	/// (environment::migrate_compatibility): a saved ColorGradingEffect enabled and made Retro, else a "ColorGrading" (Retro) added;
	/// a "Bloom" (Intensity 0, Size 24, Threshold 0.95) added unless an enabled BloomEffect is saved; a ColorCorrectionEffect
	/// counting for neither; Brightness 1 at exposure 0 (unsaved too) 1.98125. Not with the marker, not for another Technology,
	/// not in a model file.
	#[test]
	fn a_compatibility_place_gets_studios_color_grading_and_bloom() {
		use crate::scene::environment::PostEffect;
		use rbx_dom_weak::types::{Attributes, Enum, Variant};
		use rbx_dom_weak::{InstanceBuilder, WeakDom};

		let read_with = |place: bool, technology: Option<u32>, marker: bool, saved: Vec<InstanceBuilder>| {
			let mut lighting = InstanceBuilder::new("Lighting").with_property("LightingStyle", Variant::Enum(Enum::from_u32(0))).with_property("PrioritizeLightingQuality", true);
			if let Some(technology) = technology {
				lighting = lighting.with_property("Technology", Variant::Enum(Enum::from_u32(technology)));
			}
			if marker {
				lighting = lighting.with_property("Attributes", Attributes::new().with("RBX_LightingTechnologyUnifiedMigration", true));
			}
			for child in saved {
				lighting = lighting.with_child(child);
			}
			let mut root = InstanceBuilder::new("DataModel").with_child(lighting);
			if place {
				root = root.with_child(InstanceBuilder::new("Workspace"));
			}
			let dom = WeakDom::new(root);
			let mut bytes = Vec::new();
			rbx_binary::to_writer(&mut bytes, &dom, dom.root().children()).unwrap();
			let document = super::read_bytes(&bytes).unwrap();
			let lighting = document.dom.get_by_ref(document.lighting.unwrap()).unwrap();
			let mut children: Vec<String> = lighting.children().iter().map(|&child| document.dom.get_by_ref(child).unwrap().name.clone()).collect();
			children.sort();
			let environment = crate::scene::extract::environment(&document).unwrap();
			(children, environment.effects, environment.brightness)
		};
		// a Compatibility place whose Lighting saves `lighting`'s properties beside Technology 2: its Brightness as drawn
		let read_with_lighting = |lighting: InstanceBuilder| -> (f32, f32) {
			let lighting = lighting.with_property("Technology", Variant::Enum(Enum::from_u32(2)));
			let dom = WeakDom::new(InstanceBuilder::new("DataModel").with_child(lighting).with_child(InstanceBuilder::new("Workspace")));
			let mut bytes = Vec::new();
			rbx_binary::to_writer(&mut bytes, &dom, dom.root().children()).unwrap();
			let environment = crate::scene::extract::environment(&super::read_bytes(&bytes).unwrap()).unwrap();
			(environment.brightness, environment.exposure_compensation)
		};
		let disabled_bloom = || InstanceBuilder::new("BloomEffect").with_name("SavedBloom").with_property("Enabled", false).with_property("Intensity", 0.4f32);
		let read = |place: bool, technology: Option<u32>, marker: bool, saved_bloom: bool| {
			let (children, effects, _) = read_with(place, technology, marker, if saved_bloom { vec![disabled_bloom()] } else { Vec::new() });
			(children, effects)
		};
		let added = vec![PostEffect::ColorGrading { tonemapper: 1 }, PostEffect::Bloom { intensity: 0.0, size: 24.0, threshold: 0.95 }];
		let (children, effects) = read(true, Some(2), false, false);
		assert_eq!(children, ["Bloom", "ColorGrading"]);
		assert_eq!(effects, added);
		// a Lighting that saves no Technology, migrated as Compatibility
		assert_eq!(read(true, None, false, false), (vec!["Bloom".to_string(), "ColorGrading".to_string()], added.clone()));
		// a saved BloomEffect kept, disabled (so not drawn), and the pair added beside it
		let (children, effects) = read(true, Some(2), false, true);
		assert_eq!(children, ["Bloom", "ColorGrading", "SavedBloom"]);
		assert_eq!(effects, added);
		assert_eq!(read(true, Some(2), true, false).0, Vec::<String>::new(), "with the marker");
		assert_eq!(read(false, Some(2), false, false).0, Vec::<String>::new(), "a model file");
		for technology in [0, 1, 3, 4, 5] {
			assert_eq!(read(true, Some(technology), false, false).0, Vec::<String>::new(), "Technology {technology}");
		}
		// a saved enabled BloomEffect and ColorGradingEffect: both kept, no pair, the ColorGradingEffect's preset 0 read as Retro
		let saved = vec![
			InstanceBuilder::new("BloomEffect").with_name("SavedBloom").with_property("Intensity", 0.25f32).with_property("Size", 12.0f32).with_property("Threshold", 1.5f32),
			InstanceBuilder::new("ColorGradingEffect").with_name("SavedGrading").with_property("TonemapperPreset", Enum::from_u32(0)),
		];
		let (children, effects, _) = read_with(true, Some(2), false, saved);
		assert_eq!(children, ["SavedBloom", "SavedGrading"]);
		assert_eq!(effects, vec![PostEffect::Bloom { intensity: 0.25, size: 12.0, threshold: 1.5 }, PostEffect::ColorGrading { tonemapper: 1 }]);
		// each of Studio's single-effect places: what is kept, made Retro and added
		let grading = |enabled: bool| InstanceBuilder::new("ColorGradingEffect").with_name("SavedGrading").with_property("Enabled", enabled).with_property("TonemapperPreset", Enum::from_u32(0));
		let enabled_bloom = || InstanceBuilder::new("BloomEffect").with_name("SavedBloom").with_property("Intensity", 0.25f32).with_property("Size", 12.0f32).with_property("Threshold", 1.5f32);
		let correction = || InstanceBuilder::new("ColorCorrectionEffect").with_name("SavedCorrection").with_property("Brightness", 0.1f32);
		let bloom_added = PostEffect::Bloom { intensity: 0.0, size: 24.0, threshold: 0.95 };
		for (label, saved, children, effects) in [
			("an enabled ColorGrading", vec![grading(true)], vec!["Bloom", "SavedGrading"], vec![PostEffect::ColorGrading { tonemapper: 1 }, bloom_added.clone()]),
			("a disabled ColorGrading", vec![grading(false)], vec!["Bloom", "SavedGrading"], vec![PostEffect::ColorGrading { tonemapper: 1 }, bloom_added.clone()]),
			("an enabled Bloom", vec![enabled_bloom()], vec!["ColorGrading", "SavedBloom"], vec![PostEffect::Bloom { intensity: 0.25, size: 12.0, threshold: 1.5 }, PostEffect::ColorGrading { tonemapper: 1 }]),
		] {
			let (got, drawn, _) = read_with(true, Some(2), false, saved);
			assert_eq!(got, children, "{label}");
			assert_eq!(drawn, effects, "{label}");
		}
		let (got, _, _) = read_with(true, Some(2), false, vec![correction()]);
		assert_eq!(got, ["Bloom", "ColorGrading", "SavedCorrection"], "a ColorCorrection counts for neither");
		// Brightness: unsaved (1 in such a file) and 1 saved become 1.98125; another Technology's and the marker's keep theirs
		assert!((read_with(true, Some(2), false, Vec::new()).2 - 1.98125).abs() < 1e-5);
		assert!((read_with(true, None, false, Vec::new()).2 - 1.98125).abs() < 1e-5);
		// the published conversion at every point of Studio's grid, at every exposure, and the exposure made 0
		let at = |brightness: f32, exposure: f32| {
			let lighting = InstanceBuilder::new("Lighting").with_property("Brightness", brightness).with_property("ExposureCompensation", exposure);
			read_with_lighting(lighting)
		};
		for (saved, read) in [(0.5, 0.560_574_3), (1.0, 1.981_249_2), (2.0, 3.133_386_4), (2.5, 3.135_266), (3.0, 3.135_266)] {
			assert!((crate::scene::environment::compatibility_brightness(saved) - read).abs() < 1e-6, "{saved}");
			for exposure in [-1.0, 0.0, 0.5] {
				assert!((at(saved, exposure).0 - read).abs() < 1e-6, "{saved} at {exposure}");
				assert_eq!(at(saved, exposure).1, 0.0, "{saved} at {exposure}");
			}
		}
		// (a place with the marker, and a Voxel place, saving no Brightness read the class's default unconverted)
		let unsaved = match crate::scene::props::default(rbx_dom_weak::ustr("Lighting"), rbx_dom_weak::ustr("Brightness")) {
			Some(Variant::Float32(value)) => *value,
			other => panic!("Lighting's Brightness default: {other:?}"),
		};
		assert_eq!(read_with(true, Some(2), true, Vec::new()).2, unsaved);
		assert_eq!(read_with(true, Some(1), false, Vec::new()).2, unsaved);
	}

	/// The attributes Studio leaves on a Lighting it migrates (environment::migrate_lighting_style, migrate_compatibility): the
	/// marker and the file's Technology on every place (Legacy recorded as 1, none saved as 2), and on a Compatibility place the
	/// Brightness and ExposureCompensation it had and RBX_LightingCompatibilityMigrated. A Voxel place gets no backups; a place
	/// with the marker keeps its attributes as saved.
	#[test]
	fn a_migrated_lighting_gets_studios_attributes() {
		use rbx_dom_weak::types::{Attributes, Enum, Variant};
		use rbx_dom_weak::{InstanceBuilder, WeakDom};

		let attributes = |technology: Option<u32>, saved: &[(&str, f32)], marker: bool| -> Vec<(String, String)> {
			let mut lighting = InstanceBuilder::new("Lighting");
			if let Some(technology) = technology {
				lighting = lighting.with_property("Technology", Variant::Enum(Enum::from_u32(technology)));
			}
			for &(name, value) in saved {
				lighting = lighting.with_property(name, value);
			}
			if marker {
				lighting = lighting.with_property("Attributes", Attributes::new().with("RBX_LightingTechnologyUnifiedMigration", true));
			}
			let dom = WeakDom::new(InstanceBuilder::new("DataModel").with_child(lighting).with_child(InstanceBuilder::new("Workspace")));
			let mut bytes = Vec::new();
			rbx_binary::to_writer(&mut bytes, &dom, dom.root().children()).unwrap();
			let document = super::read_bytes(&bytes).unwrap();
			let lighting = document.dom.get_by_ref(document.lighting.unwrap()).unwrap();
			let mut out: Vec<(String, String)> = match lighting.properties.get(&rbx_dom_weak::ustr("Attributes")) {
				Some(Variant::Attributes(attributes)) => attributes.iter().map(|(name, value)| (name.clone(), format!("{value:?}"))).collect(),
				_ => Vec::new(),
			};
			out.sort();
			out
		};
		let pairs = |items: &[(&str, &str)]| -> Vec<(String, String)> {
			let mut out: Vec<(String, String)> = items.iter().map(|(name, value)| (name.to_string(), value.to_string())).collect();
			out.sort();
			out
		};
		let compatibility = |brightness: &str, exposure: &str, original: &str| {
			pairs(&[
				("RBX_BackupBrightness", brightness),
				("RBX_BackupExposureCompensation", exposure),
				("RBX_LightingCompatibilityMigrated", "Bool(true)"),
				("RBX_LightingTechnologyUnifiedMigration", "Bool(true)"),
				("RBX_OriginalTechnologyOnFileLoad", original),
			])
		};
		assert_eq!(attributes(Some(2), &[], false), compatibility("Float64(1.0)", "Float64(0.0)", "Float64(2.0)"));
		assert_eq!(attributes(None, &[], false), compatibility("Float64(1.0)", "Float64(0.0)", "Float64(2.0)"));
		assert_eq!(attributes(Some(2), &[("Brightness", 2.5), ("ExposureCompensation", 0.5)], false), compatibility("Float64(2.5)", "Float64(0.5)", "Float64(2.0)"));
		let plain = |original: &str| pairs(&[("RBX_LightingTechnologyUnifiedMigration", "Bool(true)"), ("RBX_OriginalTechnologyOnFileLoad", original)]);
		assert_eq!(attributes(Some(1), &[("Brightness", 3.0), ("ExposureCompensation", 0.5)], false), plain("Float64(1.0)"));
		assert_eq!(attributes(Some(0), &[], false), plain("Float64(1.0)"), "Legacy recorded as Voxel");
		assert_eq!(attributes(Some(3), &[], false), plain("Float64(3.0)"));
		assert_eq!(attributes(Some(4), &[], false), plain("Float64(4.0)"));
		assert_eq!(attributes(Some(5), &[], false), plain("Float64(5.0)"));
		assert_eq!(attributes(Some(2), &[], true), pairs(&[("RBX_LightingTechnologyUnifiedMigration", "Bool(true)")]), "the marker");
	}

	/// What an archive's reader could not give back is a note on the document and the first of its
	/// scene's warnings.
	#[test]
	fn what_an_archive_keeps_apart_is_noted() {
		use crate::scene::build::{ModelBuilder, PartSpec};

		let report = r_object_archive::Report {
			embedded_content: vec![
				r_object_archive::EmbeddedContent { class: "MeshPart".into(), property: "MeshContent".into(), values: 2, bytes: 4096 },
				r_object_archive::EmbeddedContent { class: "Decal".into(), property: "TextureContent".into(), values: 1, bytes: 12 },
			],
			warnings: vec!["objects/00ff is in no content record".into()],
			..Default::default()
		};
		let notes = super::archive_notes(&report);
		assert_eq!(
			notes,
			[
				"MeshPart.MeshContent: 2 values kept in the archive as content objects (4096 bytes) that have no documented layout; read as empty",
				"Decal.TextureContent: 1 value kept in the archive as content objects (12 bytes) that have no documented layout; read as empty",
				"Roblox archive: objects/00ff is in no content record",
			]
		);
		let mut model = ModelBuilder::new("M");
		model.part(&PartSpec::default());
		let mut document = model.into_document();
		document.notes = notes.clone();
		assert_eq!(document.copy().notes, notes);
		let scene = crate::scene::extract::extract(&document);
		assert_eq!(scene.warnings[..3], notes[..]);
	}
