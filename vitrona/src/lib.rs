//! # Vitrona
//!
//! A compact Vulkan 2D/3D game rendering library for Rust, inspired by
//! [vulkano](https://github.com/vulkano-rs/vulkano) (a local copy used as reference lives in
//! `reference/vulkano`).
//!
//! Vitrona provides:
//! * a windowed renderer with a swapchain, or a headless offscreen renderer for tests / JNI,
//! * a 3D pipeline with meshes, textures, a sun/ambient light model and exponential fog,
//! * a 2D overlay pipeline (pixel coordinates, top-left origin) for GUI rectangles, images and
//!   anti-aliased text using the bundled DejaVu Sans Mono font.
//!
//! ## Quick start
//!
//! ```no_run
//! use vitrona::{Camera, FrameParams, MeshDraw, MeshId, Renderer, glam::Mat4};
//!
//! # fn main() -> vitrona::Result<()> {
//! let mut renderer = Renderer::new_offscreen(640, 360)?;
//! renderer.begin_frame(FrameParams {
//!     camera: Camera::new(vitrona::glam::Vec3::new(2.0, 2.0, 3.0), vitrona::glam::Vec3::ZERO, vitrona::glam::Vec3::Y),
//!     ..Default::default()
//! })?;
//! renderer.draw_mesh(MeshDraw::new(MeshId::CUBE, Mat4::IDENTITY))?;
//! renderer.draw_rect(16.0, 16.0, 160.0, 40.0, [0.0, 0.0, 0.0, 0.7])?;
//! renderer.draw_text(24.0, 24.0, "Hello Vitrona", 18.0, [1.0, 1.0, 1.0, 1.0])?;
//! renderer.end_frame()?;
//! let rgba = renderer.pixels().unwrap();
//! # Ok(()) }
//! ```

mod buffer;
mod camera;
mod device;
mod error;
mod image;
mod instance;
mod mesh;
mod pipeline;
mod renderer;
mod text;

pub use camera::{ortho_pixels, Camera};
pub use error::{RendererError, Result};
pub use glam;
pub use mesh::{cube_mesh, plane_mesh, sphere_mesh, MeshId, Vertex3D};
pub use renderer::{
    FilterMode, FrameOutcome, FrameParams, FrameStats, GpuBatch, GpuGrassParams, GpuObject,
    MeshDraw, Renderer, RendererInfo, RendererOptions, TextureFormat, TextureId, TextureOptions,
    WrapMode, MAX_GPU_OBJECTS, MAX_GRASS_BLADES,
};

// Re-export raw-window-handle traits so users of `Renderer::new_windowed` do not need to depend
// on the exact same version directly.
pub use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
