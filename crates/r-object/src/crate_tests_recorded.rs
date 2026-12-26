//! The crate r-object-tests-recorded, a part of r-object's library. Its modules are the files beside this one, and the modules of the
//! crates below it stand here under the same paths, so `crate::a::b` in a file means what it always meant. A new module inside
//! one of these goes into its parent's file, a new one beside them goes here and, for other crates, into theirs (lib.rs: the package's).
#![cfg(test)]
#![allow(unexpected_cfgs)]

#[cfg(test)]
pub use r_object_base::apng;
#[cfg(test)]
pub use r_object_base::budget;
#[cfg(test)]
pub use r_object_base::clean;
pub mod cost {
    #[cfg(test)]
    pub use r_object_scene::cost::in_scene;
}
#[cfg(test)]
pub use r_object_base::in_base;
pub mod job {
    #[cfg(test)]
    pub use r_object_scene::job::in_scene;
}
#[cfg(test)]
pub use r_object_base::lod;
#[cfg(test)]
pub use r_object_base::mixer_rules;
#[cfg(test)]
pub use r_object_base::mp4;
#[cfg(test)]
pub use r_object_base::nvenc;
#[cfg(test)]
pub use r_object_base::output;
#[cfg(test)]
pub use r_object_base::par;
#[cfg(test)]
pub use r_object_scene::quality;
pub mod render {
    #[cfg(test)]
    pub use r_object_render::render::*;
    pub mod beams {
        #[cfg(test)]
        pub use r_object_render::render::beams::in_render;
    }
    pub mod composite {
        #[cfg(test)]
        pub use r_object_render::render::composite::in_render;
    }
    #[cfg(test)]
    pub use r_object_test_kit::render::docs_light_tests;
    #[cfg(test)]
    pub use r_object_test_kit::render::docs_meshes_tests;
    #[cfg(test)]
    pub use r_object_test_kit::render::docs_parts_tests;
    #[cfg(test)]
    pub use r_object_test_kit::render::documented_tests;
    pub mod environment {
        #[cfg(test)]
        pub use r_object_scene::render::environment::in_scene;
    }
    #[cfg(test)]
    pub use r_object_test_kit::render::fixture_state;
    pub mod guis {
        #[cfg(test)]
        pub use r_object_render::render::guis::in_render;
        pub use r_object_render::render::guis::in_render::FrameGuis;
    }
    pub mod kept_shadows {
        #[cfg(test)]
        pub use r_object_render::render::kept_shadows::in_render;
    }
    pub mod live_gpu {
        #[cfg(test)]
        pub(crate) use r_object_scene::render::live_gpu::in_scene::{PartDiff, classify_part_diff};
    }
    pub mod lightgrid {
        #[cfg(test)]
        pub use r_object_light::render::lightgrid::*;
        #[cfg(test)]
        pub mod tests {
            #[cfg(test)]
            pub use r_object_test_kit::render::lightgrid::tests::in_test_kit;
        }
    }
    pub mod particles {
        #[cfg(test)]
        pub use r_object_light::render::particles::in_light;
        #[cfg(test)]
        pub use r_object_render::render::particles::in_render;
        #[cfg(test)]
        pub use r_object_scene::render::particles::in_scene;
    }
    #[cfg(test)]
    pub use r_object_test_kit::render::plain_frames;
    #[cfg(test)]
    mod recorded_adornments_tests;
    #[cfg(test)]
    mod recorded_beams_tests;
    #[cfg(test)]
    mod recorded_blur_tests;
    #[cfg(test)]
    mod recorded_camera_tests;
    #[cfg(test)]
    mod recorded_clothing_tests;
    #[cfg(test)]
    mod recorded_decals_tests;
    #[cfg(test)]
    mod recorded_effects_tests;
    #[cfg(test)]
    mod recorded_faces;
    #[cfg(test)]
    mod recorded_far_tile_tests;
    #[cfg(test)]
    mod recorded_finish_tests;
    #[cfg(test)]
    mod recorded_forcefield_depth_tests;
    #[cfg(test)]
    mod recorded_gui_tests;
    #[cfg(test)]
    mod recorded_light_sources_tests;
    #[cfg(test)]
    mod recorded_light_tests;
    #[cfg(test)]
    mod recorded_lighting_tests;
    #[cfg(test)]
    mod recorded_materials_tests;
    #[cfg(test)]
    mod recorded_mesh_cull_tests;
    #[cfg(test)]
    pub mod recorded_mesh_sort_tests {
        #[cfg(test)]
        pub use r_object_test_kit::render::recorded_mesh_sort_tests::in_test_kit;
    }
    #[cfg(test)]
    mod recorded_mesh_uv_tests;
    #[cfg(test)]
    mod recorded_meshes_tests;
    #[cfg(test)]
    mod recorded_mirror_tests;
    #[cfg(test)]
    mod recorded_mixed_lights_tests;
    #[cfg(test)]
    mod recorded_name_tag_tests;
    #[cfg(test)]
    mod recorded_parts_tests;
    #[cfg(test)]
    pub use r_object_test_kit::render::recorded_pictures;
    #[cfg(test)]
    mod recorded_post_tests;
    #[cfg(test)]
    pub mod recorded_scenes {
        #[cfg(test)]
        pub use r_object_test_kit::render::recorded_scenes::*;
        #[cfg(test)]
        #[allow(unused_imports)]
        pub(crate) use r_object_test_kit::render::recorded_pictures::Picture;
    }
    #[cfg(test)]
    mod recorded_sky_tests;
    #[cfg(test)]
    mod recorded_statement_tests;
    #[cfg(test)]
    mod recorded_sun_tests;
    #[cfg(test)]
    mod recorded_terrain_tests;
    #[cfg(test)]
    mod recorded_tricks_faces_tests;
    #[cfg(test)]
    mod recorded_tricks_tests;
    #[cfg(test)]
    mod recorded_truss_tests;
    #[cfg(test)]
    mod recorded_water_tests;
    #[cfg(test)]
    mod recorded_world_tests;
    pub mod skinning {
        #[cfg(test)]
        pub use r_object_render::render::skinning::in_render;
        #[cfg(test)]
        pub use r_object_scene::render::skinning::in_scene;
    }
    pub mod texels {
        #[cfg(test)]
        pub use r_object_render::render::texels::in_render;
    }
    pub mod texture_files {
        #[cfg(test)]
        pub use r_object_render::render::texture_files::in_render;
    }
    #[cfg(test)]
    pub mod tint_mask_tests {
        #[cfg(test)]
        pub use r_object_test_kit::render::tint_mask_tests::in_test_kit;
    }
    pub mod trails {
        #[cfg(test)]
        pub use r_object_render::render::trails::in_render;
    }
    #[cfg(test)]
    pub use r_object_test_kit::render::vertex_colour_tests;
    #[cfg(test)]
    pub mod vfx_docs_tests {
        #[cfg(test)]
        pub use r_object_test_kit::render::vfx_docs_tests::in_test_kit;
    }
    #[allow(unused_imports)]
    pub(crate) use glam::{Affine3A, Vec2, Vec3, Vec4};
    #[cfg(test)]
    #[allow(unused_imports)]
    pub(crate) use r_object_scene::render::camera::CameraSpec;
    #[cfg(test)]
    #[allow(unused_imports)]
    pub(crate) use r_object_scene::scene::Scene;
}
pub mod scene {
    #[cfg(test)]
    pub use r_object_scene::scene::*;
    pub mod extract {
        #[cfg(test)]
        pub use r_object_extract::scene::extract::*;
    }
    pub mod guis {
        #[cfg(test)]
        pub use r_object_extract::scene::guis::*;
    }
    pub mod legacy {
        #[cfg(test)]
        pub use r_object_extract::scene::legacy::*;
    }
    #[cfg(test)]
    pub use r_object_extract::scene::live;
    pub mod playback {
        #[cfg(test)]
        pub use r_object_scene::scene::playback::in_scene;
    }
    #[cfg(test)]
    pub use r_object_extract::scene::typed_delta;
}
#[cfg(test)]
pub use r_object_base::script;
pub mod service {
    #[cfg(test)]
    pub use r_object_base::service::http;
    #[cfg(test)]
    pub use r_object_base::service::in_base;
    #[cfg(test)]
    pub use r_object_base::service::token;
}
#[cfg(test)]
pub use r_object_base::testing;
pub mod video {
    #[cfg(test)]
    pub use r_object_render::video::in_render;
}
#[cfg(r_object_x264)]
#[cfg(test)]
pub use r_object_base::x264;

/// Marks a unit-test process before `main` (testing.rs)
#[cfg(test)]
mod unit_test_mark {
	extern "C" fn mark() {
		crate::testing::mark();
	}
	// SAFETY: each section is the platform's list of `extern "C" fn()` run before `main`; `mark` only stores to an atomic
	#[used]
	#[cfg_attr(windows, unsafe(link_section = ".CRT$XCU"))]
	#[cfg_attr(target_vendor = "apple", unsafe(link_section = "__DATA,__mod_init_func"))]
	#[cfg_attr(not(any(windows, target_vendor = "apple")), unsafe(link_section = ".init_array"))]
	static MARK: extern "C" fn() = mark;
}
