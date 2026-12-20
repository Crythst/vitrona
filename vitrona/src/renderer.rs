//! High-level game renderer: windowed swapchain or offscreen target, 3D scene pipeline and 2D
//! overlay pipeline in a single render pass.
//!
//! The resource model follows vulkano's ideas (owned device handles behind `Arc`, one render pass
//! with subpass dependencies, descriptor sets bound per texture, push constants for per-draw
//! data), but is implemented directly on top of `ash` and is much smaller.

use crate::buffer::{uniform_buffer, upload_buffer, Buffer};
use crate::camera::Camera;
use crate::device::DeviceContext;
use crate::error::{RendererError, Result};
use crate::image::{create_image_view, upload_image_rgba_like, GpuImage};
use crate::instance::{required_surface_extensions, InstanceContext};
use crate::mesh::{cube_mesh, plane_mesh, sphere_mesh, Mesh, MeshId, Vertex3D};
use crate::pipeline::{
    create_compute_pipeline, create_compute_pipeline_layout, create_pipeline_2d,
    create_pipeline_3d, create_pipeline_3d_gpu, create_pipeline_shadow_gpu, create_render_pass,
    create_shadow_pipeline, create_shadow_pipeline_layout, create_shadow_render_pass,
    create_sky_pipeline, shader_cull_objects, shader_grass_finalize, shader_grass_generate,
    PUSH_2D_SIZE, PUSH_3D_SIZE, PUSH_CULL_SIZE, PUSH_GRASS_SIZE,
};
use crate::text::{TextRenderer, BASE_FONT_SIZE};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;

const MAX_FRAMES_IN_FLIGHT: usize = 2;
const MAX_DESCRIPTOR_SETS: u32 = 1024;
const GUI_INITIAL_VERTICES: u32 = 4096;
const OFFSCREEN_FORMAT: vk::Format = vk::Format::R8G8B8A8_SRGB;
const SHADOW_MAP_SIZE: u32 = 2048;
/// Maximum number of objects in a single GPU-driven submission.
pub const MAX_GPU_OBJECTS: usize = 1024;
/// Default per-region grass capacity (`RendererOptions::max_grass_blades`).
pub const MAX_GRASS_BLADES: u32 = 32768;
const INDIRECT_COMMAND_SIZE: u64 = 20; // VkDrawIndexedIndirectCommand
const GRASS_VERTICES_PER_BLADE: u64 = 10; // 4 segments, 5 rings
const GRASS_INDICES_PER_BLADE: usize = 24; // 8 triangles per blade
const GRASS_SEGMENTS: u32 = 4;

// ---------------------------------------------------------------------------------------------
// Public data types
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct RendererOptions {
    /// Request the Khronos validation layer (and debug utils messenger) when available.
    pub validation: bool,
    /// Prefer FIFO presentation (vsync). When false, MAILBOX/IMMEDIATE are preferred.
    pub vsync: bool,
    /// Maximum number of grass blades visible in each GPU-driven region (camera and shadow).
    /// Determines the size of the per-frame grass vertex buffers (roughly
    /// `max_grass_blades * 1.5 KiB` per frame-in-flight slot).
    pub max_grass_blades: u32,
}

impl Default for RendererOptions {
    fn default() -> Self {
        Self {
            validation: cfg!(debug_assertions),
            vsync: true,
            max_grass_blades: MAX_GRASS_BLADES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureId(pub u32);

impl TextureId {
    /// 1x1 opaque white texture, used for untextured draws.
    pub const WHITE: TextureId = TextureId(0);
    /// Internal font atlas (created automatically by every renderer).
    pub const FONT_ATLAS: TextureId = TextureId(1);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterMode {
    Nearest,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrapMode {
    ClampToEdge,
    Repeat,
    MirroredRepeat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    /// 4 bytes per pixel, sRGB encoded (the usual choice for colour textures).
    Rgba8Srgb,
    /// 4 bytes per pixel, linear UNORM.
    Rgba8Unorm,
    /// 1 byte per pixel coverage mask (used for the font atlas).
    R8Unorm,
}

impl TextureFormat {
    fn vulkan_format(self) -> vk::Format {
        match self {
            TextureFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
            TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
            TextureFormat::R8Unorm => vk::Format::R8_UNORM,
        }
    }

    fn bytes_per_pixel(self) -> usize {
        match self {
            TextureFormat::Rgba8Srgb | TextureFormat::Rgba8Unorm => 4,
            TextureFormat::R8Unorm => 1,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TextureOptions {
    pub format: TextureFormat,
    pub filter: FilterMode,
    pub wrap: WrapMode,
    /// Generate a full mip chain with linear blits (recommended for textures viewed at distance,
    /// such as terrain and floor textures).
    pub generate_mipmaps: bool,
}

impl Default for TextureOptions {
    fn default() -> Self {
        Self {
            format: TextureFormat::Rgba8Srgb,
            filter: FilterMode::Linear,
            wrap: WrapMode::ClampToEdge,
            generate_mipmaps: false,
        }
    }
}

/// Parameters for the 3D pass of a frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameParams {
    /// Linear RGBA clear colour (the target is sRGB, so the encoded result is brighter).
    pub clear_color: [f32; 4],
    pub camera: Camera,
    /// Direction *towards* the sun.
    pub sun_direction: Vec3,
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub ambient: [f32; 3],
    pub fog_color: [f32; 3],
    /// Exponential fog density; 0 disables fog.
    pub fog_density: f32,
    pub time: f32,
    /// Draw the procedural sky (gradient + sun glow/disc) instead of the plain clear colour.
    pub sky_enabled: bool,
    /// Linear RGB colour at the horizon when the sky is enabled.
    pub sky_horizon_color: [f32; 3],
    /// Linear RGB colour of the mid sky (between horizon glow and zenith) when enabled.
    pub sky_mid_color: [f32; 3],
    /// Linear RGB colour at the zenith when the sky is enabled.
    pub sky_zenith_color: [f32; 3],
    /// Exposure applied before tone mapping (and to the sky).
    pub exposure: f32,
    /// Apply ACES filmic tone mapping to the 3D scene and sky.
    pub tone_map: bool,
    /// Centre of the orthographic shadow volume in world space.
    pub shadow_center: Vec3,
    /// Half-extent (radius) of the shadow volume in world units.
    pub shadow_extent: f32,
    /// Enable directional shadow mapping for this frame.
    pub shadows_enabled: bool,
}

impl Default for FrameParams {
    fn default() -> Self {
        Self {
            clear_color: [0.08, 0.16, 0.35, 1.0],
            camera: Camera::default(),
            sun_direction: Vec3::new(0.45, 1.0, 0.35),
            sun_color: [1.0, 0.94, 0.82],
            sun_intensity: 0.9,
            ambient: [0.28, 0.3, 0.36],
            fog_color: [0.5, 0.62, 0.8],
            fog_density: 0.0,
            time: 0.0,
            sky_enabled: false,
            sky_horizon_color: [0.45, 0.55, 0.70],
            sky_mid_color: [0.30, 0.42, 0.65],
            sky_zenith_color: [0.08, 0.16, 0.38],
            exposure: 1.0,
            tone_map: false,
            shadow_center: Vec3::ZERO,
            shadow_extent: 20.0,
            shadows_enabled: true,
        }
    }
}

/// One 3D mesh draw call. Tint values are linear RGBA multipliers.
#[derive(Debug, Clone)]
pub struct MeshDraw {
    pub mesh: MeshId,
    pub model: Mat4,
    pub tint: [f32; 4],
    pub texture: Option<TextureId>,
    pub unlit: bool,
    /// Multiplier applied to unlit colours (defaults to 1).
    pub emissive: f32,
    /// Multiplier for mesh UVs; useful to tile a texture without changing vertices.
    pub uv_scale: f32,
    /// Wind displacement strength for foliage meshes. Wind meshes should be authored in world
    /// space (identity model matrix) so the vertex and shadow shaders agree on the phase; uv.y is
    /// used as the bend weight (0 at the root, 1 at the tip).
    pub wind: f32,
    /// Blinn-Phong specular strength (0 disables specular highlights).
    pub specular: f32,
    /// Strength of sun light transmitted through thin foliage (grass/leaves).
    pub translucency: f32,
    /// Render with back-face culling disabled (two-sided geometry such as grass blades).
    pub double_sided: bool,
    /// Whether the mesh casts shadows in the directional shadow map.
    pub cast_shadows: bool,
}

impl MeshDraw {
    pub fn new(mesh: MeshId, model: Mat4) -> Self {
        Self {
            mesh,
            model,
            tint: [1.0; 4],
            texture: None,
            unlit: false,
            emissive: 1.0,
            uv_scale: 1.0,
            wind: 0.0,
            specular: 0.04,
            translucency: 0.0,
            double_sided: false,
            cast_shadows: true,
        }
    }

    pub fn texture(mut self, texture: TextureId) -> Self {
        self.texture = Some(texture);
        self
    }

    pub fn tint(mut self, tint: [f32; 4]) -> Self {
        self.tint = tint;
        self
    }

    pub fn unlit(mut self) -> Self {
        self.unlit = true;
        self
    }

    pub fn uv_scale(mut self, uv_scale: f32) -> Self {
        self.uv_scale = uv_scale;
        self
    }

    pub fn wind(mut self, wind: f32) -> Self {
        self.wind = wind;
        self
    }

    pub fn specular(mut self, specular: f32) -> Self {
        self.specular = specular;
        self
    }

    pub fn translucency(mut self, translucency: f32) -> Self {
        self.translucency = translucency;
        self
    }

    pub fn double_sided(mut self) -> Self {
        self.double_sided = true;
        self
    }

    pub fn no_shadow_cast(mut self) -> Self {
        self.cast_shadows = false;
        self
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FrameStats {
    /// Traditional (CPU-submitted) 3D mesh draws.
    pub draw_calls_3d: u32,
    pub draw_calls_2d: u32,
    /// Indirect multi-draw commands issued for GPU-driven batches and grass in the main pass.
    pub gpu_indirect_draws: u32,
    /// Number of objects in the GPU-driven buffer (before GPU frustum culling).
    pub gpu_objects: u32,
    /// Upper-bound triangle count submitted to the GPU-driven path (before GPU culling).
    pub gpu_triangles: u32,
    /// Exact triangles of CPU-submitted 3D meshes.
    pub triangles_3d: u32,
    pub gui_quads: u32,
    pub gui_vertices: u32,
}

impl FrameStats {
    pub fn total_draw_calls(&self) -> u32 {
        self.draw_calls_3d + self.gpu_indirect_draws + self.draw_calls_2d
    }
}

/// Per-object data for the GPU-driven path. The object list is uploaded once per frame into a
/// storage buffer; a compute shader performs frustum culling for the camera and the shadow light
/// and writes indexed-indirect draw commands (`firstInstance` = object index).
///
/// `draw[0..3]` (index count / first index / vertex offset) are filled in by
/// [`Renderer::draw_scene_gpu`] from the batch mesh; `draw[3]` is a flag bitfield (bit 0 = cast
/// shadows) and is preserved.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuObject {
    pub model: [[f32; 4]; 4],
    pub tint: [f32; 4],
    /// x: unlit, y: emissive, z: uv scale, w: reserved
    pub params: [f32; 4],
    /// x: specular, y: translucency, z/w reserved
    pub extra: [f32; 4],
    /// World-space bounding sphere used for GPU frustum culling: xyz centre, w radius.
    pub bounds_center_radius: [f32; 4],
    /// x: indexCount, y: firstIndex, z: vertexOffset, w: flags (bit 0 = cast shadows).
    pub draw: [u32; 4],
}

impl GpuObject {
    pub fn new(model: Mat4, bounds_center: Vec3, bounds_radius: f32) -> Self {
        Self {
            model: model.to_cols_array_2d(),
            tint: [1.0; 4],
            params: [0.0, 1.0, 1.0, 0.0],
            extra: [0.04, 0.0, 0.0, 0.0],
            bounds_center_radius: [
                bounds_center.x,
                bounds_center.y,
                bounds_center.z,
                bounds_radius,
            ],
            draw: [0, 0, 0, 1],
        }
    }

    pub fn tint(mut self, tint: [f32; 4]) -> Self {
        self.tint = tint;
        self
    }

    pub fn unlit(mut self) -> Self {
        self.params[0] = 1.0;
        self
    }

    pub fn emissive(mut self, emissive: f32) -> Self {
        self.params[1] = emissive;
        self
    }

    pub fn uv_scale(mut self, uv_scale: f32) -> Self {
        self.params[2] = uv_scale;
        self
    }

    pub fn specular(mut self, specular: f32) -> Self {
        self.extra[0] = specular;
        self
    }

    pub fn translucency(mut self, translucency: f32) -> Self {
        self.extra[1] = translucency;
        self
    }

    pub fn no_shadow_cast(mut self) -> Self {
        self.draw[3] = 0;
        self
    }
}

/// A homogeneous batch of GPU-driven objects sharing a mesh and texture. Objects must occupy
/// contiguous indices `[first_object, first_object + object_count)` in the submitted object slice.
#[derive(Debug, Clone, Copy)]
pub struct GpuBatch {
    pub mesh: MeshId,
    pub texture: Option<TextureId>,
    pub first_object: u32,
    pub object_count: u32,
}

/// Parameters for the GPU-generated, compute-animated grass field.
#[derive(Debug, Clone, Copy)]
pub struct GpuGrassParams {
    /// Number of blades to generate each frame (clamped to `RendererOptions::max_grass_blades`,
    /// which defaults to [`MAX_GRASS_BLADES`]).
    pub blade_count: u32,
    /// Disc radius (metres) in which blade roots are scattered around the world origin.
    pub radius: f32,
    /// Wind bend strength (metres at the blade tip).
    pub wind: f32,
    /// Optional detail texture multiplied with the per-vertex blade colour. UV.x runs across the
    /// blade (0 = left edge, 1 = right edge), UV.y runs from root (0) to tip (1).
    pub texture: Option<TextureId>,
    /// Use a vibrant, slightly chunkier "wilds" art style (bright saturated greens and lime tips,
    /// wider blades, almost no dry straw) instead of the naturalistic meadow palette.
    pub stylized: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum FrameOutcome {
    Presented { stats: FrameStats },
    Offscreen { stats: FrameStats },
    SwapchainOutOfDate,
    Skipped,
}

#[derive(Debug, Clone)]
pub struct RendererInfo {
    pub device_name: String,
    pub api_version: String,
    pub offscreen: bool,
    pub width: u32,
    pub height: u32,
    pub color_format: String,
}

// ---------------------------------------------------------------------------------------------
// Internal GPU data
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SceneUbo {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos_time: [f32; 4],
    sun_dir_intensity: [f32; 4],
    sun_color: [f32; 4],
    ambient: [f32; 4],
    fog_color_density: [f32; 4],
    post_params: [f32; 4],
    sky_horizon_color: [f32; 4],
    sky_mid_color: [f32; 4],
    sky_zenith_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Push3D {
    model: [[f32; 4]; 4],
    tint: [f32; 4],
    params: [f32; 4],
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Push2D {
    viewport: [f32; 2],
    mask_mode: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GuiVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
}

#[derive(Clone, Copy)]
struct GuiBatch {
    texture: TextureId,
    mask: bool,
    first_vertex: u32,
    vertex_count: u32,
}

#[derive(Default)]
struct GuiBuilder {
    vertices: Vec<GuiVertex>,
    batches: Vec<GuiBatch>,
    quads: u32,
}

impl GuiBuilder {
    #[allow(clippy::too_many_arguments)]
    fn push_quad(
        &mut self,
        texture: TextureId,
        mask: bool,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        uv: [f32; 4],
        color: [f32; 4],
    ) {
        if w <= 0.0 || h <= 0.0 || color[3] <= 0.0 {
            return;
        }
        let first = self.vertices.len() as u32;
        let [u0, v0, u1, v1] = uv;
        let x1 = x + w;
        let y1 = y + h;
        self.vertices.extend_from_slice(&[
            GuiVertex {
                pos: [x, y],
                uv: [u0, v0],
                color,
            },
            GuiVertex {
                pos: [x1, y],
                uv: [u1, v0],
                color,
            },
            GuiVertex {
                pos: [x, y1],
                uv: [u0, v1],
                color,
            },
            GuiVertex {
                pos: [x1, y],
                uv: [u1, v0],
                color,
            },
            GuiVertex {
                pos: [x1, y1],
                uv: [u1, v1],
                color,
            },
            GuiVertex {
                pos: [x, y1],
                uv: [u0, v1],
                color,
            },
        ]);
        self.quads += 1;
        if let Some(last) = self.batches.last_mut() {
            if last.texture == texture
                && last.mask == mask
                && last.first_vertex + last.vertex_count == first
            {
                last.vertex_count += 6;
                return;
            }
        }
        self.batches.push(GuiBatch {
            texture,
            mask,
            first_vertex: first,
            vertex_count: 6,
        });
    }
}

struct Texture {
    _ctx: Arc<DeviceContext>,
    _image: GpuImage,
    sampler: vk::Sampler,
    desc_3d: vk::DescriptorSet,
    desc_2d: vk::DescriptorSet,
}

impl Drop for Texture {
    fn drop(&mut self) {
        unsafe {
            self._ctx.device.destroy_sampler(self.sampler, None);
        }
    }
}

enum GuiCommand {
    Quad {
        texture: TextureId,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        uv: [f32; 4],
        color: [f32; 4],
    },
    Text {
        x: f32,
        y: f32,
        text: String,
        size: f32,
        color: [f32; 4],
    },
}

struct PendingGpu {
    objects: Vec<GpuObject>,
    batches: Vec<GpuBatch>,
    grass: Option<GpuGrassParams>,
}

struct PendingFrame {
    params: FrameParams,
    meshes: Vec<MeshDraw>,
    gui: Vec<GuiCommand>,
    gpu: Option<PendingGpu>,
}

/// Per-frame-in-flight resources for the GPU-driven path (double buffered so compute/graphics work
/// from consecutive frames never alias).
struct GpuDrivenSlot {
    object_buffer: Buffer,
    object_commands_main: Buffer,
    object_commands_shadow: Buffer,
    grass_vertices: Buffer,
    grass_counters: Buffer,
    grass_cmd_main: Buffer,
    grass_cmd_shadow: Buffer,
    cull_set: vk::DescriptorSet,
    grass_set: vk::DescriptorSet,
    shadow_set: vk::DescriptorSet,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PushGrass {
    info: [u32; 4],
    params: [f32; 4],
    style: [f32; 4],
}

// ---------------------------------------------------------------------------------------------
// Targets
// ---------------------------------------------------------------------------------------------

struct SwapchainBundle {
    swapchain: vk::SwapchainKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
}

fn choose_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    preferred: Option<vk::Format>,
) -> Option<vk::SurfaceFormatKHR> {
    let srgb = vk::ColorSpaceKHR::SRGB_NONLINEAR;
    if let Some(pref) = preferred {
        if let Some(f) = formats
            .iter()
            .find(|f| f.format == pref && f.color_space == srgb)
        {
            return Some(*f);
        }
    }
    for want in [
        vk::Format::R8G8B8A8_SRGB,
        vk::Format::B8G8R8A8_SRGB,
        vk::Format::A2B10G10R10_UNORM_PACK32,
    ] {
        if let Some(f) = formats
            .iter()
            .find(|f| f.format == want && f.color_space == srgb)
        {
            return Some(*f);
        }
    }
    formats
        .iter()
        .find(|f| f.color_space == srgb)
        .or_else(|| formats.first())
        .copied()
}

unsafe fn create_swapchain_handle(
    ctx: &DeviceContext,
    surface: vk::SurfaceKHR,
    old_swapchain: vk::SwapchainKHR,
    requested: vk::Extent2D,
    vsync: bool,
    preferred_format: Option<vk::Format>,
) -> Result<SwapchainBundle> {
    let instance = &ctx.instance_ctx.instance;
    let caps = ctx
        .surface_loader
        .get_physical_device_surface_capabilities(ctx.physical_device, surface)?;
    let formats = ctx
        .surface_loader
        .get_physical_device_surface_formats(ctx.physical_device, surface)?;
    let present_modes = ctx
        .surface_loader
        .get_physical_device_surface_present_modes(ctx.physical_device, surface)?;

    let format = choose_surface_format(&formats, preferred_format)
        .ok_or_else(|| RendererError::Surface("surface reports no formats".into()))?;

    let present_mode = if vsync {
        vk::PresentModeKHR::FIFO
    } else if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else if present_modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
        vk::PresentModeKHR::IMMEDIATE
    } else {
        vk::PresentModeKHR::FIFO
    };

    let extent = if caps.current_extent.width != u32::MAX && caps.current_extent.height != u32::MAX
    {
        caps.current_extent
    } else {
        let min = caps.min_image_extent;
        let max = caps.max_image_extent;
        if max.width == 0 || max.height == 0 || min.width > max.width || min.height > max.height {
            return Err(RendererError::Surface(
                "surface reported an invalid extent range".into(),
            ));
        }
        vk::Extent2D {
            width: requested.width.clamp(min.width, max.width),
            height: requested.height.clamp(min.height, max.height),
        }
    };

    let mut composite_alpha = vk::CompositeAlphaFlagsKHR::OPAQUE;
    if !caps.supported_composite_alpha.contains(composite_alpha) {
        composite_alpha = if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED)
        {
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
        } else if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED)
        {
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED
        } else {
            vk::CompositeAlphaFlagsKHR::INHERIT
        };
    }

    let mut image_count = caps.min_image_count.saturating_add(1);
    if caps.max_image_count > 0 {
        image_count = image_count.min(caps.max_image_count);
    }

    let queue_families: [u32; 0] = [];
    let create_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .queue_family_indices(&queue_families)
        .pre_transform(caps.current_transform)
        .composite_alpha(composite_alpha)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let loader = ctx
        .swapchain_loader
        .as_ref()
        .ok_or_else(|| RendererError::Message("swapchain loader unavailable".into()))?;
    let _ = instance;
    let swapchain = loader.create_swapchain(&create_info, None)?;
    let images = match loader.get_swapchain_images(swapchain) {
        Ok(images) => images,
        Err(error) => {
            loader.destroy_swapchain(swapchain, None);
            return Err(error.into());
        }
    };
    Ok(SwapchainBundle {
        swapchain,
        format: format.format,
        extent,
        images,
    })
}

struct WindowedTarget {
    ctx: Arc<DeviceContext>,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    depth_images: Vec<GpuImage>,
    framebuffers: Vec<vk::Framebuffer>,
    image_available: Vec<vk::Semaphore>,
    render_finished: Vec<vk::Semaphore>,
    in_flight_fences: Vec<vk::Fence>,
    command_pool: vk::CommandPool,
    command_buffers: Vec<vk::CommandBuffer>,
    current_frame: usize,
    requested_extent: vk::Extent2D,
    needs_recreate: bool,
    vsync: bool,
}

impl WindowedTarget {
    fn new(
        ctx: &Arc<DeviceContext>,
        surface: vk::SurfaceKHR,
        render_pass: vk::RenderPass,
        depth_format: vk::Format,
        preferred_format: vk::Format,
        width: u32,
        height: u32,
        vsync: bool,
    ) -> Result<Self> {
        let mut target = Self {
            ctx: Arc::clone(ctx),
            surface,
            swapchain: vk::SwapchainKHR::null(),
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D::default(),
            images: Vec::new(),
            views: Vec::new(),
            depth_images: Vec::new(),
            framebuffers: Vec::new(),
            image_available: Vec::new(),
            render_finished: Vec::new(),
            in_flight_fences: Vec::new(),
            command_pool: vk::CommandPool::null(),
            command_buffers: Vec::new(),
            current_frame: 0,
            requested_extent: vk::Extent2D {
                width: width.max(1),
                height: height.max(1),
            },
            needs_recreate: false,
            vsync,
        };
        target.initialize(render_pass, depth_format, preferred_format)?;
        Ok(target)
    }

    fn initialize(
        &mut self,
        render_pass: vk::RenderPass,
        depth_format: vk::Format,
        preferred_format: vk::Format,
    ) -> Result<()> {
        let device = &self.ctx.device;
        unsafe {
            let bundle = create_swapchain_handle(
                &self.ctx,
                self.surface,
                vk::SwapchainKHR::null(),
                self.requested_extent,
                self.vsync,
                Some(preferred_format),
            )?;
            self.swapchain = bundle.swapchain;
            self.format = bundle.format;
            self.extent = bundle.extent;
            self.images = bundle.images;

            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(self.ctx.queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            self.command_pool = device.create_command_pool(&pool_info, None)?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
            self.command_buffers = device.allocate_command_buffers(&alloc)?;

            for _ in 0..MAX_FRAMES_IN_FLIGHT {
                self.image_available
                    .push(device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?);
                self.in_flight_fences.push(device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )?);
            }
            self.create_image_resources(render_pass, depth_format)?;
        }
        Ok(())
    }

    unsafe fn create_image_resources(
        &mut self,
        render_pass: vk::RenderPass,
        depth_format: vk::Format,
    ) -> Result<()> {
        let device = &self.ctx.device;
        let mut views = Vec::with_capacity(self.images.len());
        for &image in &self.images {
            views.push(create_image_view(
                &self.ctx,
                image,
                self.format,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
            )?);
        }
        self.views = views;

        for view in &self.views {
            let depth = GpuImage::new(
                &self.ctx,
                self.extent.width,
                self.extent.height,
                depth_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::DEPTH,
            )?;
            let attachments = [*view, depth.view];
            let fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&attachments)
                .width(self.extent.width)
                .height(self.extent.height)
                .layers(1);
            let framebuffer = device.create_framebuffer(&fb_info, None)?;
            self.depth_images.push(depth);
            self.framebuffers.push(framebuffer);
        }

        for _ in 0..self.images.len() {
            self.render_finished
                .push(device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?);
        }
        Ok(())
    }

    unsafe fn destroy_image_resources(&mut self) {
        let device = &self.ctx.device;
        for framebuffer in self.framebuffers.drain(..) {
            device.destroy_framebuffer(framebuffer, None);
        }
        self.depth_images.clear();
        for view in self.views.drain(..) {
            device.destroy_image_view(view, None);
        }
        for semaphore in self.render_finished.drain(..) {
            device.destroy_semaphore(semaphore, None);
        }
    }
}

impl Drop for WindowedTarget {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.destroy_image_resources();
            let device = &self.ctx.device;
            if self.swapchain != vk::SwapchainKHR::null() {
                if let Some(loader) = &self.ctx.swapchain_loader {
                    loader.destroy_swapchain(self.swapchain, None);
                }
            }
            for semaphore in self.image_available.drain(..) {
                device.destroy_semaphore(semaphore, None);
            }
            for fence in self.in_flight_fences.drain(..) {
                device.destroy_fence(fence, None);
            }
            if self.command_pool != vk::CommandPool::null() {
                device.destroy_command_pool(self.command_pool, None);
            }
            if self.surface != vk::SurfaceKHR::null() {
                self.ctx.surface_loader.destroy_surface(self.surface, None);
            }
        }
    }
}

struct OffscreenTarget {
    ctx: Arc<DeviceContext>,
    color: GpuImage,
    depth: GpuImage,
    framebuffer: vk::Framebuffer,
    readback: Buffer,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
}

impl OffscreenTarget {
    fn new(
        ctx: &Arc<DeviceContext>,
        render_pass: vk::RenderPass,
        color_format: vk::Format,
        depth_format: vk::Format,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let width = width.max(1);
        let height = height.max(1);
        unsafe {
            let color = GpuImage::new(
                ctx,
                width,
                height,
                color_format,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageAspectFlags::COLOR,
            )?;
            let depth = GpuImage::new(
                ctx,
                width,
                height,
                depth_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::DEPTH,
            )?;
            let readback = Buffer::new_host(
                ctx,
                width as u64 * height as u64 * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(ctx.queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = match ctx.device.create_command_pool(&pool_info, None) {
                Ok(pool) => pool,
                Err(e) => return Err(e.into()),
            };
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command_buffer = match ctx.device.allocate_command_buffers(&alloc) {
                Ok(mut cbs) => cbs.remove(0),
                Err(e) => {
                    ctx.device.destroy_command_pool(command_pool, None);
                    return Err(e.into());
                }
            };
            let framebuffer = match create_framebuffer(ctx, render_pass, &color, &depth) {
                Ok(fb) => fb,
                Err(e) => {
                    ctx.device.destroy_command_pool(command_pool, None);
                    return Err(e);
                }
            };
            Ok(Self {
                ctx: Arc::clone(ctx),
                color,
                depth,
                framebuffer,
                readback,
                command_pool,
                command_buffer,
            })
        }
    }

    fn width(&self) -> u32 {
        self.color.extent.width
    }

    fn height(&self) -> u32 {
        self.color.extent.height
    }

    fn resize(&mut self, render_pass: vk::RenderPass, width: u32, height: u32) -> Result<()> {
        let width = width.max(1);
        let height = height.max(1);
        if width == self.width() && height == self.height() {
            return Ok(());
        }
        let ctx = Arc::clone(&self.ctx);
        unsafe {
            let _ = ctx.device.device_wait_idle();
            let color = GpuImage::new(
                &ctx,
                width,
                height,
                self.color.format,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageAspectFlags::COLOR,
            )?;
            let depth = GpuImage::new(
                &ctx,
                width,
                height,
                self.depth.format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::DEPTH,
            )?;
            let readback = Buffer::new_host(
                &ctx,
                width as u64 * height as u64 * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            let framebuffer = create_framebuffer(&ctx, render_pass, &color, &depth)?;
            ctx.device.destroy_framebuffer(self.framebuffer, None);
            self.framebuffer = framebuffer;
            self.color = color;
            self.depth = depth;
            self.readback = readback;
            Ok(())
        }
    }
}

unsafe fn create_framebuffer(
    ctx: &DeviceContext,
    render_pass: vk::RenderPass,
    color: &GpuImage,
    depth: &GpuImage,
) -> Result<vk::Framebuffer> {
    let attachments = [color.view, depth.view];
    let info = vk::FramebufferCreateInfo::default()
        .render_pass(render_pass)
        .attachments(&attachments)
        .width(color.extent.width)
        .height(color.extent.height)
        .layers(1);
    Ok(ctx.device.create_framebuffer(&info, None)?)
}

impl Drop for OffscreenTarget {
    fn drop(&mut self) {
        unsafe {
            let device = &self.ctx.device;
            let _ = device.device_wait_idle();
            device.destroy_framebuffer(self.framebuffer, None);
            device.destroy_command_pool(self.command_pool, None);
        }
    }
}

enum Target {
    Windowed(WindowedTarget),
    Offscreen(OffscreenTarget),
}

// ---------------------------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------------------------

pub struct Renderer {
    ctx: Arc<DeviceContext>,
    options: RendererOptions,
    target: Target,

    color_format: vk::Format,
    depth_format: vk::Format,
    render_pass: vk::RenderPass,

    dsl_3d: vk::DescriptorSetLayout,
    dsl_2d: vk::DescriptorSetLayout,
    pipeline_layout_3d: vk::PipelineLayout,
    pipeline_layout_2d: vk::PipelineLayout,
    pipeline_3d: vk::Pipeline,
    pipeline_3d_double: vk::Pipeline,
    pipeline_2d: vk::Pipeline,
    pipeline_sky: vk::Pipeline,
    pool_3d: vk::DescriptorPool,
    pool_2d: vk::DescriptorPool,
    scene_ubo: Option<Buffer>,

    shadow_render_pass: vk::RenderPass,
    shadow_framebuffer: vk::Framebuffer,
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,
    shadow_image: Option<GpuImage>,
    shadow_sampler: vk::Sampler,
    shadow_size: u32,
    sky_desc_set: vk::DescriptorSet,

    // GPU-driven rendering.
    pipeline_3d_gpu: vk::Pipeline,
    pipeline_shadow_gpu: vk::Pipeline,
    pipeline_cull_objects: vk::Pipeline,
    pipeline_grass_generate: vk::Pipeline,
    pipeline_grass_finalize: vk::Pipeline,
    dsl_cull: vk::DescriptorSetLayout,
    dsl_grass_compute: vk::DescriptorSetLayout,
    pipeline_layout_cull: vk::PipelineLayout,
    pipeline_layout_grass: vk::PipelineLayout,
    pool_gpu: vk::DescriptorPool,
    compute_pool: vk::DescriptorPool,
    gpu_grass_index_buffer: Option<Buffer>,
    gpu_slots: Option<[GpuDrivenSlot; 2]>,
    gpu_texture_sets: [HashMap<u32, vk::DescriptorSet>; 2],

    gui_vertex_buffer: Buffer,
    gui_vertex_capacity: u32,

    textures: Vec<Option<Texture>>,
    free_textures: Vec<u32>,
    meshes: Vec<Option<Mesh>>,
    free_meshes: Vec<u32>,

    text: Option<TextRenderer>,
    text_atlas: TextureId,

    pending: Option<PendingFrame>,
    last_stats: FrameStats,
    offscreen_capture_valid: bool,
}

impl Renderer {
    pub fn new_offscreen(width: u32, height: u32) -> Result<Self> {
        Self::new_offscreen_with(width, height, RendererOptions::default())
    }

    pub fn new_offscreen_with(width: u32, height: u32, options: RendererOptions) -> Result<Self> {
        let width = width.max(1);
        let height = height.max(1);
        let instance = InstanceContext::new(&[], options.validation)?;
        let ctx = DeviceContext::new(instance, None)?;
        let depth_format = pick_depth_format(&ctx)?;
        let color_format = OFFSCREEN_FORMAT;
        let render_pass = create_render_pass(
            &ctx,
            color_format,
            depth_format,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            true,
        )?;
        let target =
            OffscreenTarget::new(&ctx, render_pass, color_format, depth_format, width, height)?;
        Self::finish(
            ctx,
            Target::Offscreen(target),
            color_format,
            depth_format,
            render_pass,
            options,
        )
    }

    pub fn new_windowed<W>(window: &W, width: u32, height: u32) -> Result<Self>
    where
        W: HasDisplayHandle + HasWindowHandle,
    {
        Self::new_windowed_with(window, width, height, RendererOptions::default())
    }

    pub fn new_windowed_with<W>(
        window: &W,
        width: u32,
        height: u32,
        options: RendererOptions,
    ) -> Result<Self>
    where
        W: HasDisplayHandle + HasWindowHandle,
    {
        let display = window
            .display_handle()
            .map_err(|e| RendererError::Surface(format!("no display handle: {e}")))?
            .as_raw();
        let window_handle = window
            .window_handle()
            .map_err(|e| RendererError::Surface(format!("no window handle: {e}")))?
            .as_raw();
        let required_extensions = required_surface_extensions(display)?;
        let instance = InstanceContext::new(required_extensions, options.validation)?;
        let surface = unsafe { instance.create_surface(display, window_handle)? };

        // From here on, if anything fails before `WindowedTarget` takes ownership we must destroy
        // the surface manually.
        let ctx = match DeviceContext::new(Arc::clone(&instance), Some(surface)) {
            Ok(ctx) => ctx,
            Err(error) => {
                unsafe {
                    ash::khr::surface::Instance::new(&instance.entry, &instance.instance)
                        .destroy_surface(surface, None);
                }
                return Err(error);
            }
        };
        // `WindowedTarget` takes ownership of the surface below. If any of these preparatory
        // steps fail we have to destroy the surface ourselves.
        let prepared = (|| -> Result<(vk::Format, vk::Format, vk::RenderPass)> {
            let depth_format = pick_depth_format(&ctx)?;
            let formats = unsafe {
                ctx.surface_loader
                    .get_physical_device_surface_formats(ctx.physical_device, surface)?
            };
            let color_format = choose_surface_format(&formats, None)
                .map(|f| f.format)
                .ok_or_else(|| RendererError::Surface("surface reports no formats".into()))?;
            let render_pass = create_render_pass(
                &ctx,
                color_format,
                depth_format,
                vk::ImageLayout::PRESENT_SRC_KHR,
                false,
            )?;
            Ok((depth_format, color_format, render_pass))
        })();
        let (depth_format, color_format, render_pass) = match prepared {
            Ok(values) => values,
            Err(error) => {
                unsafe {
                    ctx.surface_loader.destroy_surface(surface, None);
                }
                return Err(error);
            }
        };
        let target = WindowedTarget::new(
            &ctx,
            surface,
            render_pass,
            depth_format,
            color_format,
            width,
            height,
            options.vsync,
        )?;
        Self::finish(
            ctx,
            Target::Windowed(target),
            color_format,
            depth_format,
            render_pass,
            options,
        )
    }

    fn finish(
        ctx: Arc<DeviceContext>,
        target: Target,
        color_format: vk::Format,
        depth_format: vk::Format,
        render_pass: vk::RenderPass,
        options: RendererOptions,
    ) -> Result<Self> {
        let gui_vertex_buffer = Buffer::new_host(
            &ctx,
            GUI_INITIAL_VERTICES as u64 * size_of::<GuiVertex>() as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let options = RendererOptions {
            max_grass_blades: options.max_grass_blades.clamp(1, 1_048_576),
            ..options
        };
        let mut renderer = Self {
            ctx,
            options,
            target,
            color_format,
            depth_format,
            render_pass,
            dsl_3d: vk::DescriptorSetLayout::null(),
            dsl_2d: vk::DescriptorSetLayout::null(),
            pipeline_layout_3d: vk::PipelineLayout::null(),
            pipeline_layout_2d: vk::PipelineLayout::null(),
            pipeline_3d: vk::Pipeline::null(),
            pipeline_3d_double: vk::Pipeline::null(),
            pipeline_2d: vk::Pipeline::null(),
            pipeline_sky: vk::Pipeline::null(),
            pool_3d: vk::DescriptorPool::null(),
            pool_2d: vk::DescriptorPool::null(),
            scene_ubo: None,
            shadow_render_pass: vk::RenderPass::null(),
            shadow_framebuffer: vk::Framebuffer::null(),
            shadow_pipeline_layout: vk::PipelineLayout::null(),
            shadow_pipeline: vk::Pipeline::null(),
            shadow_image: None,
            shadow_sampler: vk::Sampler::null(),
            shadow_size: 0,
            sky_desc_set: vk::DescriptorSet::null(),
            pipeline_3d_gpu: vk::Pipeline::null(),
            pipeline_shadow_gpu: vk::Pipeline::null(),
            pipeline_cull_objects: vk::Pipeline::null(),
            pipeline_grass_generate: vk::Pipeline::null(),
            pipeline_grass_finalize: vk::Pipeline::null(),
            dsl_cull: vk::DescriptorSetLayout::null(),
            dsl_grass_compute: vk::DescriptorSetLayout::null(),
            pipeline_layout_cull: vk::PipelineLayout::null(),
            pipeline_layout_grass: vk::PipelineLayout::null(),
            pool_gpu: vk::DescriptorPool::null(),
            compute_pool: vk::DescriptorPool::null(),
            gpu_grass_index_buffer: None,
            gpu_slots: None,
            gpu_texture_sets: [HashMap::new(), HashMap::new()],
            gui_vertex_buffer,
            gui_vertex_capacity: GUI_INITIAL_VERTICES,
            textures: Vec::new(),
            free_textures: Vec::new(),
            meshes: Vec::new(),
            free_meshes: Vec::new(),
            text: None,
            text_atlas: TextureId::FONT_ATLAS,
            pending: None,
            last_stats: FrameStats::default(),
            offscreen_capture_valid: false,
        };
        renderer.init_shared()?;
        Ok(renderer)
    }

    fn init_shared(&mut self) -> Result<()> {
        let device = &self.ctx.device;
        let shadow_format = pick_depth_format(&self.ctx)?;
        let shadow_size = SHADOW_MAP_SIZE
            .min(self.ctx.properties.limits.max_image_dimension2_d)
            .max(256);
        unsafe {
            // Descriptor set layouts.
            let bindings_3d = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            ];
            self.dsl_3d = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings_3d),
                None,
            )?;

            let bindings_2d = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            self.dsl_2d = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings_2d),
                None,
            )?;

            // Pipeline layouts.
            let push_3d = vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
                .offset(0)
                .size(PUSH_3D_SIZE);
            let layouts_3d = [self.dsl_3d];
            self.pipeline_layout_3d = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts_3d)
                    .push_constant_ranges(std::slice::from_ref(&push_3d)),
                None,
            )?;

            let push_2d = vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .offset(0)
                .size(PUSH_2D_SIZE);
            let layouts_2d = [self.dsl_2d];
            self.pipeline_layout_2d = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts_2d)
                    .push_constant_ranges(std::slice::from_ref(&push_2d)),
                None,
            )?;

            // Descriptor pools (freeing individual sets is allowed so textures can be destroyed).
            // Each 3D set consumes 1 uniform buffer and 2 samplers (texture + shadow map).
            let pool_3d_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(MAX_DESCRIPTOR_SETS + 8),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(MAX_DESCRIPTOR_SETS * 2 + 8),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(MAX_DESCRIPTOR_SETS + 8),
            ];
            self.pool_3d = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(MAX_DESCRIPTOR_SETS)
                    .pool_sizes(&pool_3d_sizes),
                None,
            )?;
            let pool_2d_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_DESCRIPTOR_SETS)];
            self.pool_2d = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(MAX_DESCRIPTOR_SETS)
                    .pool_sizes(&pool_2d_sizes),
                None,
            )?;

            self.scene_ubo = Some(uniform_buffer(&self.ctx, size_of::<SceneUbo>() as u64)?);

            // ---- Shadow map resources -----------------------------------------------------
            self.shadow_size = shadow_size;
            self.shadow_pipeline_layout = create_shadow_pipeline_layout(&self.ctx)?;
            self.shadow_render_pass = create_shadow_render_pass(&self.ctx, shadow_format)?;
            self.shadow_pipeline = create_shadow_pipeline(
                &self.ctx,
                self.shadow_render_pass,
                self.shadow_pipeline_layout,
            )?;
            let shadow_image = GpuImage::new(
                &self.ctx,
                shadow_size,
                shadow_size,
                shadow_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::DEPTH,
            )?;
            let shadow_attachments = [shadow_image.view];
            let shadow_fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(self.shadow_render_pass)
                .attachments(&shadow_attachments)
                .width(shadow_size)
                .height(shadow_size)
                .layers(1);
            self.shadow_framebuffer = device.create_framebuffer(&shadow_fb_info, None)?;
            self.shadow_image = Some(shadow_image);

            let shadow_sampler_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
                .anisotropy_enable(false)
                .max_anisotropy(1.0)
                .compare_enable(false)
                .min_lod(0.0)
                .max_lod(0.0)
                .unnormalized_coordinates(false);
            self.shadow_sampler = device.create_sampler(&shadow_sampler_info, None)?;

            // Descriptor set used by the sky pipeline: only the scene UBO is written; the sky
            // shader never samples the texture or shadow bindings.
            let dsls = [self.dsl_3d];
            let sky_alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.pool_3d)
                .set_layouts(&dsls);
            let sky_set = device.allocate_descriptor_sets(&sky_alloc)?.remove(0);
            let ubo = self
                .scene_ubo
                .as_ref()
                .expect("scene UBO created in init_shared");
            let buffer_info = [vk::DescriptorBufferInfo::default()
                .buffer(ubo.handle)
                .offset(0)
                .range(size_of::<SceneUbo>() as u64)];
            let sky_write = vk::WriteDescriptorSet::default()
                .dst_set(sky_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .buffer_info(&buffer_info);
            device.update_descriptor_sets(&[sky_write], &[]);
            self.sky_desc_set = sky_set;

            // ---- Pipelines ------------------------------------------------------------------
            self.pipeline_3d =
                create_pipeline_3d(&self.ctx, self.render_pass, self.pipeline_layout_3d, false)?;
            self.pipeline_3d_double =
                create_pipeline_3d(&self.ctx, self.render_pass, self.pipeline_layout_3d, true)?;
            self.pipeline_2d =
                create_pipeline_2d(&self.ctx, self.render_pass, self.pipeline_layout_2d)?;
            self.pipeline_sky =
                create_sky_pipeline(&self.ctx, self.render_pass, self.pipeline_layout_3d)?;
        }

        // Built-in textures: index 0 is the white texture, index 1 is the font atlas.
        let white =
            self.create_texture_internal(1, 1, &[255, 255, 255, 255], TextureOptions::default())?;
        debug_assert_eq!(white, TextureId::WHITE);

        let (text, atlas, atlas_width, atlas_height) = TextRenderer::build()?;
        let atlas_id = self.create_texture_internal(
            atlas_width,
            atlas_height,
            &atlas,
            TextureOptions {
                format: TextureFormat::R8Unorm,
                filter: FilterMode::Linear,
                wrap: WrapMode::ClampToEdge,
                generate_mipmaps: false,
            },
        )?;
        self.text_atlas = atlas_id;
        self.text = Some(text);

        // Built-in meshes: 0 cube, 1 plane, 2 sphere.
        let (vertices, indices) = cube_mesh();
        let cube = self.create_mesh(&vertices, &indices)?;
        debug_assert_eq!(cube, MeshId::CUBE);
        let (vertices, indices) = plane_mesh();
        let plane = self.create_mesh(&vertices, &indices)?;
        debug_assert_eq!(plane, MeshId::PLANE);
        let (vertices, indices) = sphere_mesh(18, 28);
        let sphere = self.create_mesh(&vertices, &indices)?;
        debug_assert_eq!(sphere, MeshId::SPHERE);
        self.init_gpu_driven()?;
        Ok(())
    }

    /// Initialises the GPU-driven rendering resources: compute layouts/pipelines, per-frame SSBO
    /// slots, indirect command buffers, the shared grass index buffer and GPU-driven graphics
    /// pipelines.
    fn init_gpu_driven(&mut self) -> Result<()> {
        let device = &self.ctx.device;
        unsafe {
            let compute = vk::ShaderStageFlags::COMPUTE;
            let cull_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(compute),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(compute),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(compute),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(compute),
            ];
            self.dsl_cull = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&cull_bindings),
                None,
            )?;
            let grass_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(compute),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(compute),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(compute),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(compute),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(compute),
            ];
            self.dsl_grass_compute = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&grass_bindings),
                None,
            )?;
            self.pipeline_layout_cull =
                create_compute_pipeline_layout(&self.ctx, self.dsl_cull, PUSH_CULL_SIZE)?;
            self.pipeline_layout_grass =
                create_compute_pipeline_layout(&self.ctx, self.dsl_grass_compute, PUSH_GRASS_SIZE)?;

            // Pool for GPU-driven graphics descriptor sets (per slot per texture + shadow sets).
            let pool_gpu_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(256),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(512),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(256),
            ];
            self.pool_gpu = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(256)
                    .pool_sizes(&pool_gpu_sizes),
                None,
            )?;
            let compute_pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(16),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(64),
            ];
            self.compute_pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(16)
                    .pool_sizes(&compute_pool_sizes),
                None,
            )?;

            self.pipeline_cull_objects = create_compute_pipeline(
                &self.ctx,
                self.pipeline_layout_cull,
                shader_cull_objects(),
            )?;
            self.pipeline_grass_generate = create_compute_pipeline(
                &self.ctx,
                self.pipeline_layout_grass,
                shader_grass_generate(),
            )?;
            self.pipeline_grass_finalize = create_compute_pipeline(
                &self.ctx,
                self.pipeline_layout_grass,
                shader_grass_finalize(),
            )?;

            self.pipeline_3d_gpu =
                create_pipeline_3d_gpu(&self.ctx, self.render_pass, self.pipeline_layout_3d)?;
            self.pipeline_shadow_gpu = create_pipeline_shadow_gpu(
                &self.ctx,
                self.shadow_render_pass,
                self.pipeline_layout_3d,
            )?;
        }

        // Shared grass index buffer: 24 indices per blade slot referencing `slot * 10 + local`.
        let grass_capacity = self.options.max_grass_blades;
        let mut blade_indices =
            Vec::with_capacity(grass_capacity as usize * GRASS_INDICES_PER_BLADE);
        for slot in 0..grass_capacity {
            let base = slot * GRASS_VERTICES_PER_BLADE as u32;
            for segment in 0..GRASS_SEGMENTS {
                let i0 = base + segment * 2;
                let i1 = i0 + 2;
                blade_indices.extend_from_slice(&[i0, i0 + 1, i1 + 1, i0, i1 + 1, i1]);
            }
        }
        let index_bytes: &[u8] = bytemuck::cast_slice(&blade_indices);
        let index_buffer = Buffer::new_device_local(
            &self.ctx,
            index_bytes.len() as u64,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        unsafe {
            upload_buffer(
                &self.ctx,
                &index_buffer,
                index_bytes,
                vk::AccessFlags::INDEX_READ,
                vk::PipelineStageFlags::VERTEX_INPUT,
            )?;
        }
        self.gpu_grass_index_buffer = Some(index_buffer);

        let ubo_handle = self
            .scene_ubo
            .as_ref()
            .expect("scene UBO created in init_shared")
            .handle;
        let slot0 = create_gpu_slot(
            &self.ctx,
            ubo_handle,
            self.dsl_cull,
            self.dsl_grass_compute,
            self.dsl_3d,
            self.compute_pool,
            self.pool_gpu,
            grass_capacity,
        )?;
        let slot1 = create_gpu_slot(
            &self.ctx,
            ubo_handle,
            self.dsl_cull,
            self.dsl_grass_compute,
            self.dsl_3d,
            self.compute_pool,
            self.pool_gpu,
            grass_capacity,
        )?;
        self.gpu_slots = Some([slot0, slot1]);
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // Info / configuration
    // -----------------------------------------------------------------------------------------

    pub fn info(&self) -> RendererInfo {
        let (width, height) = self.size();
        RendererInfo {
            device_name: self.ctx.device_name(),
            api_version: self.ctx.api_version_string(),
            offscreen: self.is_offscreen(),
            width,
            height,
            color_format: format!("{:?}", self.color_format),
        }
    }

    pub fn is_offscreen(&self) -> bool {
        matches!(self.target, Target::Offscreen(_))
    }

    pub fn size(&self) -> (u32, u32) {
        match &self.target {
            Target::Windowed(t) => (t.extent.width, t.extent.height),
            Target::Offscreen(t) => (t.width(), t.height()),
        }
    }

    pub fn last_stats(&self) -> FrameStats {
        self.last_stats
    }

    /// Offscreen targets only: RGBA8 sRGB pixels of the most recent completed frame, tightly
    /// packed (row length = width * 4). Valid until the next `begin_frame`/`resize`.
    pub fn pixels(&self) -> Option<&[u8]> {
        match &self.target {
            Target::Offscreen(t) if self.offscreen_capture_valid => {
                let len = t.width() as usize * t.height() as usize * 4;
                Some(&t.readback.mapped_slice()[..len])
            }
            _ => None,
        }
    }

    /// Resizes the render target. For windowed renderers the swapchain is recreated lazily at the
    /// start of the next `end_frame`. Passing zero width or height (minimized window) skips
    /// rendering until a non-zero size is supplied.
    pub fn resize(&mut self, width: u32, height: u32) {
        match &mut self.target {
            Target::Windowed(t) => {
                t.requested_extent = vk::Extent2D { width, height };
                t.needs_recreate = true;
            }
            Target::Offscreen(t) => {
                let render_pass = self.render_pass;
                if let Err(error) = t.resize(render_pass, width, height) {
                    log::error!("offscreen resize failed: {error}");
                }
                self.offscreen_capture_valid = false;
            }
        }
    }

    // -----------------------------------------------------------------------------------------
    // Textures and meshes
    // -----------------------------------------------------------------------------------------

    pub fn create_texture_rgba(
        &mut self,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<TextureId> {
        self.create_texture_internal(width, height, pixels, TextureOptions::default())
    }

    pub fn create_texture(
        &mut self,
        width: u32,
        height: u32,
        pixels: &[u8],
        options: TextureOptions,
    ) -> Result<TextureId> {
        self.create_texture_internal(width, height, pixels, options)
    }

    fn create_sampler(
        &self,
        filter: FilterMode,
        wrap: WrapMode,
        max_lod: f32,
    ) -> Result<vk::Sampler> {
        let vk_filter = match filter {
            FilterMode::Nearest => vk::Filter::NEAREST,
            FilterMode::Linear => vk::Filter::LINEAR,
        };
        let vk_wrap = match wrap {
            WrapMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            WrapMode::Repeat => vk::SamplerAddressMode::REPEAT,
            WrapMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        };
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(vk_filter)
            .min_filter(vk_filter)
            .mipmap_mode(if max_lod > 0.0 {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(vk_wrap)
            .address_mode_v(vk_wrap)
            .address_mode_w(vk_wrap)
            .anisotropy_enable(false)
            .max_anisotropy(1.0)
            .compare_enable(false)
            .min_lod(0.0)
            .max_lod(max_lod)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_BLACK)
            .unnormalized_coordinates(false);
        unsafe { Ok(self.ctx.device.create_sampler(&info, None)?) }
    }

    fn create_texture_internal(
        &mut self,
        width: u32,
        height: u32,
        pixels: &[u8],
        options: TextureOptions,
    ) -> Result<TextureId> {
        if width == 0 || height == 0 {
            return Err(RendererError::InvalidArgument(
                "texture dimensions must be non-zero".into(),
            ));
        }
        let device = &self.ctx.device;
        let mip_levels = if options.generate_mipmaps {
            32 - width.max(height).leading_zeros()
        } else {
            1
        };
        let mut usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        if mip_levels > 1 {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let image = GpuImage::new_with_mips(
            &self.ctx,
            width,
            height,
            options.format.vulkan_format(),
            usage,
            vk::ImageAspectFlags::COLOR,
            mip_levels,
        )?;
        unsafe {
            upload_image_rgba_like(&self.ctx, &image, pixels, options.format.bytes_per_pixel())?;
        }
        let sampler = self.create_sampler(options.filter, options.wrap, (mip_levels - 1) as f32)?;

        let shadow_view = self
            .shadow_image
            .as_ref()
            .expect("shadow image created in init_shared")
            .view;
        let shadow_sampler = self.shadow_sampler;
        let (desc_3d, desc_2d) = unsafe {
            let layouts_3d = [self.dsl_3d];
            let alloc_3d = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.pool_3d)
                .set_layouts(&layouts_3d);
            let desc_3d = match device.allocate_descriptor_sets(&alloc_3d) {
                Ok(mut sets) => sets.remove(0),
                Err(error) => {
                    device.destroy_sampler(sampler, None);
                    return Err(error.into());
                }
            };
            let layouts_2d = [self.dsl_2d];
            let alloc_2d = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.pool_2d)
                .set_layouts(&layouts_2d);
            let desc_2d = match device.allocate_descriptor_sets(&alloc_2d) {
                Ok(mut sets) => sets.remove(0),
                Err(error) => {
                    let _ = device.free_descriptor_sets(self.pool_3d, &[desc_3d]);
                    device.destroy_sampler(sampler, None);
                    return Err(error.into());
                }
            };

            let ubo = self
                .scene_ubo
                .as_ref()
                .expect("scene UBO created in init_shared");
            let buffer_info = [vk::DescriptorBufferInfo::default()
                .buffer(ubo.handle)
                .offset(0)
                .range(size_of::<SceneUbo>() as u64)];
            let image_info = [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(image.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let shadow_info = [vk::DescriptorImageInfo::default()
                .sampler(shadow_sampler)
                .image_view(shadow_view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_3d)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .buffer_info(&buffer_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_3d)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .image_info(&image_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_3d)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .image_info(&shadow_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_2d)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .image_info(&image_info),
            ];
            device.update_descriptor_sets(&writes, &[]);
            (desc_3d, desc_2d)
        };

        let texture = Texture {
            _ctx: Arc::clone(&self.ctx),
            _image: image,
            sampler,
            desc_3d,
            desc_2d,
        };
        let id = if let Some(id) = self.free_textures.pop() {
            self.textures[id as usize] = Some(texture);
            id
        } else {
            self.textures.push(Some(texture));
            (self.textures.len() - 1) as u32
        };
        Ok(TextureId(id))
    }

    /// Destroys a user-created texture. Built-in textures (white and font atlas) are ignored.
    pub fn destroy_texture(&mut self, id: TextureId) {
        if id == TextureId::WHITE || id == self.text_atlas {
            return;
        }
        let Some(slot) = self.textures.get_mut(id.0 as usize) else {
            return;
        };
        let Some(texture) = slot.take() else {
            return;
        };
        for slot in 0..2 {
            if let Some(set) = self.gpu_texture_sets[slot].remove(&id.0) {
                if self.pool_gpu != vk::DescriptorPool::null() {
                    unsafe {
                        let _ = self.ctx.device.free_descriptor_sets(self.pool_gpu, &[set]);
                    }
                }
            }
        }
        unsafe {
            let _ = self
                .ctx
                .device
                .free_descriptor_sets(self.pool_3d, &[texture.desc_3d]);
            let _ = self
                .ctx
                .device
                .free_descriptor_sets(self.pool_2d, &[texture.desc_2d]);
        }
        drop(texture);
        self.free_textures.push(id.0);
    }

    pub fn create_mesh(&mut self, vertices: &[Vertex3D], indices: &[u32]) -> Result<MeshId> {
        if vertices.is_empty() || indices.is_empty() {
            return Err(RendererError::InvalidArgument(
                "mesh requires at least one vertex and one index".into(),
            ));
        }
        let vertex_bytes: &[u8] = bytemuck::cast_slice(vertices);
        let index_bytes: &[u8] = bytemuck::cast_slice(indices);
        let vertex_buffer = Buffer::new_device_local(
            &self.ctx,
            vertex_bytes.len() as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        unsafe {
            upload_buffer(
                &self.ctx,
                &vertex_buffer,
                vertex_bytes,
                vk::AccessFlags::VERTEX_ATTRIBUTE_READ,
                vk::PipelineStageFlags::VERTEX_INPUT,
            )?;
        }
        let index_buffer = Buffer::new_device_local(
            &self.ctx,
            index_bytes.len() as u64,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        unsafe {
            upload_buffer(
                &self.ctx,
                &index_buffer,
                index_bytes,
                vk::AccessFlags::INDEX_READ,
                vk::PipelineStageFlags::VERTEX_INPUT,
            )?;
        }
        let mesh = Mesh {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
        };
        let id = if let Some(id) = self.free_meshes.pop() {
            self.meshes[id as usize] = Some(mesh);
            id
        } else {
            self.meshes.push(Some(mesh));
            (self.meshes.len() - 1) as u32
        };
        Ok(MeshId(id))
    }

    /// Destroys a user-created mesh. Built-in meshes (ids 0..=2) are ignored.
    pub fn destroy_mesh(&mut self, id: MeshId) {
        if id.0 <= MeshId::SPHERE.0 {
            return;
        }
        let Some(slot) = self.meshes.get_mut(id.0 as usize) else {
            return;
        };
        if slot.take().is_some() {
            self.free_meshes.push(id.0);
        }
    }

    fn resolve_texture(&self, id: Option<TextureId>) -> Result<&Texture> {
        let id = id.unwrap_or(TextureId::WHITE);
        self.textures
            .get(id.0 as usize)
            .and_then(|slot| slot.as_ref())
            .ok_or_else(|| RendererError::InvalidArgument(format!("unknown texture id {}", id.0)))
    }

    // -----------------------------------------------------------------------------------------
    // Frame recording API
    // -----------------------------------------------------------------------------------------

    pub fn begin_frame(&mut self, params: FrameParams) -> Result<()> {
        if self.pending.is_some() {
            return Err(RendererError::InvalidArgument(
                "begin_frame called twice without end_frame".into(),
            ));
        }
        self.offscreen_capture_valid = false;
        self.pending = Some(PendingFrame {
            params,
            meshes: Vec::new(),
            gui: Vec::new(),
            gpu: None,
        });
        Ok(())
    }

    fn pending_mut(&mut self) -> Result<&mut PendingFrame> {
        self.pending.as_mut().ok_or_else(|| {
            RendererError::InvalidArgument("draw call issued outside begin_frame/end_frame".into())
        })
    }

    /// Queues a 3D mesh draw for the current frame.
    pub fn draw_mesh(&mut self, draw: MeshDraw) -> Result<()> {
        if self
            .meshes
            .get(draw.mesh.0 as usize)
            .and_then(|m| m.as_ref())
            .is_none()
        {
            return Err(RendererError::InvalidArgument(format!(
                "unknown mesh id {}",
                draw.mesh.0
            )));
        }
        self.resolve_texture(draw.texture)?;
        self.pending_mut()?.meshes.push(draw);
        Ok(())
    }

    /// Queues a GPU-driven scene submission for the current frame.
    ///
    /// * `objects` is uploaded into a storage buffer (per frame-in-flight slot). A compute shader
    ///   culls every object against the camera and shadow frusta and writes indirect draw commands.
    /// * `batches` groups contiguous object ranges that share a mesh and texture. Each batch
    ///   becomes a single `vkCmdDrawIndexedIndirect` call in the main pass (and one in the shadow
    ///   pass); per-object data is fetched from the storage buffer by `gl_InstanceIndex`.
    /// * `grass`, when present, procedurally generates, wind-animates and culls grass blades on the
    ///   GPU into a compacted vertex buffer, drawn with one indirect call per pass.
    ///
    /// Objects not covered by any batch are uploaded but never drawn. Requires the device feature
    /// `drawIndirectFirstInstance`.
    pub fn draw_scene_gpu(
        &mut self,
        objects: &[GpuObject],
        batches: &[GpuBatch],
        grass: Option<GpuGrassParams>,
    ) -> Result<()> {
        if self.pending.is_none() {
            return Err(RendererError::InvalidArgument(
                "draw_scene_gpu issued outside begin_frame/end_frame".into(),
            ));
        }
        if !self.ctx.draw_indirect_first_instance {
            return Err(RendererError::Message(
                "GPU-driven rendering requires the Vulkan drawIndirectFirstInstance feature".into(),
            ));
        }
        if objects.len() > MAX_GPU_OBJECTS {
            return Err(RendererError::InvalidArgument(format!(
                "GPU-driven scene supports at most {MAX_GPU_OBJECTS} objects, got {}",
                objects.len()
            )));
        }

        let mut prepared = objects.to_vec();
        let mut covered = vec![false; prepared.len()];
        for batch in batches {
            if batch.object_count == 0 {
                continue;
            }
            let start = batch.first_object as usize;
            let end = start
                .checked_add(batch.object_count as usize)
                .ok_or_else(|| RendererError::InvalidArgument("GpuBatch range overflow".into()))?;
            if end > prepared.len() {
                return Err(RendererError::InvalidArgument(format!(
                    "GpuBatch range {start}..{end} exceeds object count {}",
                    prepared.len()
                )));
            }
            let index_count = self
                .meshes
                .get(batch.mesh.0 as usize)
                .and_then(|m| m.as_ref())
                .ok_or_else(|| {
                    RendererError::InvalidArgument(format!("unknown mesh id {}", batch.mesh.0))
                })?
                .index_count;
            self.resolve_texture(batch.texture)?;
            for slot in covered.iter_mut().take(end).skip(start) {
                if *slot {
                    return Err(RendererError::InvalidArgument(
                        "GpuBatch ranges must not overlap".into(),
                    ));
                }
                *slot = true;
            }
            for object in &mut prepared[start..end] {
                object.draw[0] = index_count;
                object.draw[1] = 0;
                object.draw[2] = 0;
            }
        }

        let grass = grass
            .map(|mut g| {
                g.blade_count = g.blade_count.min(self.options.max_grass_blades);
                if g.radius <= 0.0 {
                    g.radius = 1.0;
                }
                g
            })
            .filter(|g| g.blade_count > 0);
        if let Some(g) = &grass {
            self.resolve_texture(g.texture)?;
        }

        let pending = self.pending.as_mut().expect("checked above");
        if pending.gpu.is_some() {
            return Err(RendererError::InvalidArgument(
                "draw_scene_gpu called more than once in a frame".into(),
            ));
        }
        pending.gpu = Some(PendingGpu {
            objects: prepared,
            batches: batches.to_vec(),
            grass,
        });
        Ok(())
    }

    /// Writes the object list into the per-slot host-visible storage buffer. Must be called after
    /// the slot's previous frame has completed (fence waited) and before command submission.
    fn upload_gpu_objects(&self, slot: usize, objects: &[GpuObject]) -> Result<()> {
        if objects.is_empty() {
            return Ok(());
        }
        let slots = self
            .gpu_slots
            .as_ref()
            .ok_or_else(|| RendererError::Message("GPU-driven resources not initialised".into()))?;
        slots[slot]
            .object_buffer
            .write_bytes(0, bytemuck::cast_slice(objects));
        Ok(())
    }

    /// Allocates (and caches) the per-slot, per-texture descriptor sets used by GPU-driven batches.
    fn prepare_gpu_texture_sets(&mut self, slot: usize, batches: &[GpuBatch]) -> Result<()> {
        let shadow_view = self
            .shadow_image
            .as_ref()
            .ok_or_else(|| RendererError::Message("shadow map not initialised".into()))?
            .view;
        let shadow_sampler = self.shadow_sampler;
        let ubo = self
            .scene_ubo
            .as_ref()
            .ok_or_else(|| RendererError::Message("scene UBO not initialised".into()))?
            .handle;
        let object_buffer =
            self.gpu_slots.as_ref().ok_or_else(|| {
                RendererError::Message("GPU-driven resources not initialised".into())
            })?[slot]
                .object_buffer
                .handle;
        let object_bytes = MAX_GPU_OBJECTS as u64 * size_of::<GpuObject>() as u64;

        for batch in batches {
            if batch.object_count == 0 {
                continue;
            }
            let texture_id = batch.texture.unwrap_or(TextureId::WHITE);
            if self.gpu_texture_sets[slot].contains_key(&texture_id.0) {
                continue;
            }
            let (view, sampler) = {
                let texture = self.resolve_texture(Some(texture_id))?;
                (texture._image.view, texture.sampler)
            };
            let set = unsafe {
                let layouts = [self.dsl_3d];
                let alloc = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool_gpu)
                    .set_layouts(&layouts);
                let set = self.ctx.device.allocate_descriptor_sets(&alloc)?.remove(0);
                let buffer_infos = [
                    vk::DescriptorBufferInfo::default()
                        .buffer(ubo)
                        .offset(0)
                        .range(size_of::<SceneUbo>() as u64),
                    vk::DescriptorBufferInfo::default()
                        .buffer(object_buffer)
                        .offset(0)
                        .range(object_bytes),
                ];
                let image_infos = [
                    vk::DescriptorImageInfo::default()
                        .sampler(sampler)
                        .image_view(view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    vk::DescriptorImageInfo::default()
                        .sampler(shadow_sampler)
                        .image_view(shadow_view)
                        .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                ];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .descriptor_count(1)
                        .buffer_info(&buffer_infos[..1]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .image_info(&image_infos[..1]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .image_info(&image_infos[1..2]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .buffer_info(&buffer_infos[1..2]),
                ];
                self.ctx.device.update_descriptor_sets(&writes, &[]);
                set
            };
            self.gpu_texture_sets[slot].insert(texture_id.0, set);
        }
        Ok(())
    }

    /// Queues a solid-colour rectangle. Coordinates are in pixels with the origin at the top-left.
    /// `color` is sRGB RGBA.
    pub fn draw_rect(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        color: [f32; 4],
    ) -> Result<()> {
        self.pending_mut()?.gui.push(GuiCommand::Quad {
            texture: TextureId::WHITE,
            x,
            y,
            w: width,
            h: height,
            uv: [0.0, 0.0, 1.0, 1.0],
            color,
        });
        Ok(())
    }

    /// Draws a one-pixel-style outline around a rectangle.
    pub fn draw_rect_outline(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        thickness: f32,
        color: [f32; 4],
    ) -> Result<()> {
        let t = thickness;
        self.draw_rect(x, y, width, t, color)?;
        self.draw_rect(x, y + height - t, width, t, color)?;
        self.draw_rect(x, y + t, t, (height - 2.0 * t).max(0.0), color)?;
        self.draw_rect(x + width - t, y + t, t, (height - 2.0 * t).max(0.0), color)?;
        Ok(())
    }

    /// Draws a textured rectangle with a tint.
    pub fn draw_image(
        &mut self,
        texture: TextureId,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        tint: [f32; 4],
    ) -> Result<()> {
        self.draw_image_region(texture, x, y, width, height, [0.0, 0.0, 1.0, 1.0], tint)
    }

    /// Draws a sub-region of a texture. `uv` is `[u0, v0, u1, v1]` with `v = 0` at the top.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_image_region(
        &mut self,
        texture: TextureId,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        uv: [f32; 4],
        tint: [f32; 4],
    ) -> Result<()> {
        self.resolve_texture(Some(texture))?;
        self.pending_mut()?.gui.push(GuiCommand::Quad {
            texture,
            x,
            y,
            w: width,
            h: height,
            uv,
            color: tint,
        });
        Ok(())
    }

    /// Queues text using the built-in font. Returns the measured width in pixels.
    /// `color` is sRGB RGBA. Supports `\n` for multiple lines.
    pub fn draw_text(
        &mut self,
        x: f32,
        y: f32,
        text: &str,
        size: f32,
        color: [f32; 4],
    ) -> Result<f32> {
        let width = self.measure_text(text, size);
        self.pending_mut()?.gui.push(GuiCommand::Text {
            x,
            y,
            text: text.to_owned(),
            size,
            color,
        });
        Ok(width)
    }

    pub fn measure_text(&self, text: &str, size: f32) -> f32 {
        self.text
            .as_ref()
            .map(|t| t.measure_text(text, size))
            .unwrap_or(0.0)
    }

    // -----------------------------------------------------------------------------------------
    // Frame submission
    // -----------------------------------------------------------------------------------------

    pub fn end_frame(&mut self) -> Result<FrameOutcome> {
        let pending = self.pending.take().ok_or_else(|| {
            RendererError::InvalidArgument("end_frame called without begin_frame".into())
        })?;
        let outcome = self.render_pending(pending);
        if let Ok(outcome) = &outcome {
            let stats = match outcome {
                FrameOutcome::Presented { stats } | FrameOutcome::Offscreen { stats } => {
                    Some(*stats)
                }
                _ => None,
            };
            if let Some(stats) = stats {
                self.last_stats = stats;
            }
        }
        outcome
    }

    fn render_pending(&mut self, pending: PendingFrame) -> Result<FrameOutcome> {
        // Windowed targets may need a swapchain rebuild before anything else.
        if let Target::Windowed(t) = &self.target {
            if t.needs_recreate {
                if t.requested_extent.width == 0 || t.requested_extent.height == 0 {
                    return Ok(FrameOutcome::Skipped);
                }
                self.recreate_windowed()?;
            }
        }

        // Expand the queued 2D commands into a triangle stream grouped by texture.
        let mut gui = GuiBuilder::default();
        for command in &pending.gui {
            match command {
                GuiCommand::Quad {
                    texture,
                    x,
                    y,
                    w,
                    h,
                    uv,
                    color,
                } => gui.push_quad(*texture, false, *x, *y, *w, *h, *uv, *color),
                GuiCommand::Text {
                    x,
                    y,
                    text,
                    size,
                    color,
                } => {
                    if let Some(text_renderer) = &self.text {
                        push_text(
                            &mut gui,
                            text_renderer,
                            self.text_atlas,
                            *x,
                            *y,
                            text,
                            *size,
                            *color,
                        );
                    }
                }
            }
        }

        if gui.vertices.len() > self.gui_vertex_capacity as usize {
            let new_capacity = (gui.vertices.len() as u32)
                .next_power_of_two()
                .max(GUI_INITIAL_VERTICES);
            let new_buffer = Buffer::new_host(
                &self.ctx,
                new_capacity as u64 * size_of::<GuiVertex>() as u64,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            self.gui_vertex_buffer = new_buffer;
            self.gui_vertex_capacity = new_capacity;
        }
        if !gui.vertices.is_empty() {
            self.gui_vertex_buffer
                .write_bytes(0, bytemuck::cast_slice(&gui.vertices));
        }

        // Validate referenced resources and gather statistics before recording.
        let mut stats = FrameStats {
            draw_calls_3d: pending.meshes.len() as u32,
            draw_calls_2d: gui.batches.len() as u32,
            gui_quads: gui.quads,
            gui_vertices: gui.vertices.len() as u32,
            ..FrameStats::default()
        };
        for draw in &pending.meshes {
            let mesh = self
                .meshes
                .get(draw.mesh.0 as usize)
                .and_then(|m| m.as_ref())
                .ok_or_else(|| {
                    RendererError::InvalidArgument(format!("unknown mesh id {}", draw.mesh.0))
                })?;
            stats.triangles_3d += mesh.index_count / 3;
            self.resolve_texture(draw.texture)?;
        }
        for batch in &gui.batches {
            self.resolve_texture(Some(batch.texture))?;
        }
        if let Some(gpu) = &pending.gpu {
            let mut indirect_draws = 0u32;
            let mut triangles = 0u32;
            for batch in &gpu.batches {
                if batch.object_count == 0 {
                    continue;
                }
                let mesh = self
                    .meshes
                    .get(batch.mesh.0 as usize)
                    .and_then(|m| m.as_ref())
                    .ok_or_else(|| {
                        RendererError::InvalidArgument(format!("unknown mesh id {}", batch.mesh.0))
                    })?;
                indirect_draws += 1;
                triangles += (mesh.index_count / 3) * batch.object_count;
                self.resolve_texture(batch.texture)?;
            }
            if let Some(grass) = &gpu.grass {
                indirect_draws += 1;
                triangles += grass.blade_count * (GRASS_INDICES_PER_BLADE as u32 / 3);
            }
            stats.gpu_indirect_draws = indirect_draws;
            stats.gpu_objects = gpu.objects.len() as u32;
            stats.gpu_triangles = triangles;
        }

        match &self.target {
            Target::Windowed(_) => self.render_windowed(&pending, &gui, stats),
            Target::Offscreen(_) => self.render_offscreen(&pending, &gui, stats),
        }
    }

    fn render_windowed(
        &mut self,
        pending: &PendingFrame,
        gui: &GuiBuilder,
        stats: FrameStats,
    ) -> Result<FrameOutcome> {
        let (extent, frame, cmd, framebuffer, image_index) = {
            let device = &self.ctx.device;
            let t = match &mut self.target {
                Target::Windowed(t) => t,
                _ => unreachable!(),
            };
            let frame = t.current_frame;
            unsafe {
                device.wait_for_fences(&[t.in_flight_fences[frame]], true, u64::MAX)?;
                let acquire = self
                    .ctx
                    .swapchain_loader
                    .as_ref()
                    .expect("swapchain loader")
                    .acquire_next_image(
                        t.swapchain,
                        u64::MAX,
                        t.image_available[frame],
                        vk::Fence::null(),
                    );
                let (image_index, suboptimal) = match acquire {
                    Ok(result) => result,
                    Err(vk::Result::ERROR_OUT_OF_DATE_KHR)
                    | Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                        t.needs_recreate = true;
                        return Ok(FrameOutcome::SwapchainOutOfDate);
                    }
                    Err(error) => return Err(error.into()),
                };
                if suboptimal {
                    t.needs_recreate = true;
                }
                device.reset_fences(&[t.in_flight_fences[frame]])?;
                device.reset_command_buffer(
                    t.command_buffers[frame],
                    vk::CommandBufferResetFlags::empty(),
                )?;
                (
                    t.extent,
                    frame,
                    t.command_buffers[frame],
                    t.framebuffers[image_index as usize],
                    image_index,
                )
            }
        };

        let gpu_slot = frame;
        let gpu_arg = pending.gpu.as_ref().map(|gpu| (gpu, gpu_slot));
        if let Some(gpu) = &pending.gpu {
            self.upload_gpu_objects(gpu_slot, &gpu.objects)?;
            self.prepare_gpu_texture_sets(gpu_slot, &gpu.batches)?;
        }
        self.update_scene_ubo(extent, &pending.params)?;
        let device = &self.ctx.device;

        unsafe {
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            if let Some(gpu) = &pending.gpu {
                self.record_gpu_compute(cmd, gpu_slot, gpu, &pending.params)?;
            }
            self.record_shadow_pass(cmd, &pending.meshes, &pending.params, gpu_arg)?;
            let record_result = self.record_frame(
                cmd,
                framebuffer,
                extent,
                &pending.meshes,
                gui,
                &pending.params,
                None,
                gpu_arg,
            );
            if let Err(error) = record_result {
                return Err(error);
            }
            device.end_command_buffer(cmd)?;
        }

        let t = match &mut self.target {
            Target::Windowed(t) => t,
            _ => unreachable!(),
        };
        unsafe {
            let wait_semaphores = [t.image_available[frame]];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let command_buffers = [cmd];
            let signal_semaphores = [t.render_finished[image_index as usize]];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&command_buffers)
                .signal_semaphores(&signal_semaphores);
            device.queue_submit(self.ctx.queue, &[submit], t.in_flight_fences[frame])?;

            let present_wait = [t.render_finished[image_index as usize]];
            let swapchains = [t.swapchain];
            let image_indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&present_wait)
                .swapchains(&swapchains)
                .image_indices(&image_indices);
            let loader = self
                .ctx
                .swapchain_loader
                .as_ref()
                .expect("swapchain loader");
            match loader.queue_present(self.ctx.queue, &present_info) {
                Ok(true) => t.needs_recreate = true,
                Ok(false) => {}
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR)
                | Err(vk::Result::ERROR_SURFACE_LOST_KHR) => t.needs_recreate = true,
                Err(error) => return Err(error.into()),
            }
            t.current_frame = (t.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
        }
        let _ = frame;
        Ok(FrameOutcome::Presented { stats })
    }

    fn render_offscreen(
        &mut self,
        pending: &PendingFrame,
        gui: &GuiBuilder,
        stats: FrameStats,
    ) -> Result<FrameOutcome> {
        let (extent, cmd, framebuffer, color_image, readback_buffer) = match &self.target {
            Target::Offscreen(t) => (
                t.color.extent,
                t.command_buffer,
                t.framebuffer,
                t.color.handle,
                t.readback.handle,
            ),
            _ => unreachable!(),
        };
        let gpu_slot = 0usize;
        let gpu_arg = pending.gpu.as_ref().map(|gpu| (gpu, gpu_slot));
        if let Some(gpu) = &pending.gpu {
            self.upload_gpu_objects(gpu_slot, &gpu.objects)?;
            self.prepare_gpu_texture_sets(gpu_slot, &gpu.batches)?;
        }
        self.update_scene_ubo(extent, &pending.params)?;
        let device = &self.ctx.device;
        unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            if let Some(gpu) = &pending.gpu {
                self.record_gpu_compute(cmd, gpu_slot, gpu, &pending.params)?;
            }
            self.record_shadow_pass(cmd, &pending.meshes, &pending.params, gpu_arg)?;
            self.record_frame(
                cmd,
                framebuffer,
                extent,
                &pending.meshes,
                gui,
                &pending.params,
                Some((color_image, readback_buffer)),
                gpu_arg,
            )?;
            device.end_command_buffer(cmd)?;
            let command_buffers = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
            device.queue_submit(self.ctx.queue, &[submit], vk::Fence::null())?;
            device.queue_wait_idle(self.ctx.queue)?;
        }
        self.offscreen_capture_valid = true;
        Ok(FrameOutcome::Offscreen { stats })
    }

    fn update_scene_ubo(&self, extent: vk::Extent2D, params: &FrameParams) -> Result<()> {
        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let view = params.camera.view_matrix();
        let view_proj = params.camera.projection_matrix(aspect) * view;
        let inv_view_proj = view_proj.inverse();
        let light_view_proj = compute_light_view_proj(params);
        let sun = params.sun_direction.normalize_or_zero();
        let clear_rgb = [
            params.clear_color[0],
            params.clear_color[1],
            params.clear_color[2],
        ];
        let (horizon, mid, zenith) = if params.sky_enabled {
            (
                params.sky_horizon_color,
                params.sky_mid_color,
                params.sky_zenith_color,
            )
        } else {
            (clear_rgb, clear_rgb, clear_rgb)
        };
        let ubo = SceneUbo {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos_time: [
                params.camera.eye.x,
                params.camera.eye.y,
                params.camera.eye.z,
                params.time,
            ],
            sun_dir_intensity: [sun.x, sun.y, sun.z, params.sun_intensity],
            sun_color: [
                params.sun_color[0],
                params.sun_color[1],
                params.sun_color[2],
                1.0,
            ],
            ambient: [params.ambient[0], params.ambient[1], params.ambient[2], 1.0],
            fog_color_density: [
                params.fog_color[0],
                params.fog_color[1],
                params.fog_color[2],
                params.fog_density,
            ],
            post_params: [
                params.exposure,
                if params.tone_map { 1.0 } else { 0.0 },
                if params.shadows_enabled { 1.0 } else { 0.0 },
                if params.sky_enabled { 1.0 } else { 0.0 },
            ],
            sky_horizon_color: [horizon[0], horizon[1], horizon[2], 1.0],
            sky_mid_color: [mid[0], mid[1], mid[2], 1.0],
            sky_zenith_color: [zenith[0], zenith[1], zenith[2], 1.0],
        };
        if let Some(ubo_buffer) = &self.scene_ubo {
            ubo_buffer.write_bytes(0, bytemuck::bytes_of(&ubo));
        }
        Ok(())
    }

    /// Records the GPU-driven compute prelude: object culling and grass generation/finalisation.
    unsafe fn record_gpu_compute(
        &self,
        cmd: vk::CommandBuffer,
        slot: usize,
        gpu: &PendingGpu,
        params: &FrameParams,
    ) -> Result<()> {
        if gpu.objects.is_empty() && gpu.grass.is_none() {
            return Ok(());
        }
        let device = &self.ctx.device;
        let slots = self
            .gpu_slots
            .as_ref()
            .ok_or_else(|| RendererError::Message("GPU-driven resources not initialised".into()))?;
        let slot_data = &slots[slot];

        if gpu.grass.is_some() {
            device.cmd_fill_buffer(cmd, slot_data.grass_counters.handle, 0, 16, 0);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }

        if !gpu.objects.is_empty() {
            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_cull_objects,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout_cull,
                0,
                &[slot_data.cull_set],
                &[],
            );
            let count = gpu.objects.len() as u32;
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout_cull,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&count),
            );
            device.cmd_dispatch(cmd, count.div_ceil(64), 1, 1);
        }

        if let Some(grass) = &gpu.grass {
            let push = PushGrass {
                info: [grass.blade_count, self.options.max_grass_blades, 0, 0],
                params: [grass.radius, grass.wind, params.time, 0.0],
                style: [if grass.stylized { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            };
            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_grass_generate,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout_grass,
                0,
                &[slot_data.grass_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout_grass,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_dispatch(cmd, grass.blade_count.div_ceil(64), 1, 1);

            // Counters must be visible to the finalize dispatch (single thread).
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );

            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_grass_finalize,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout_grass,
                0,
                &[slot_data.grass_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout_grass,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_dispatch(cmd, 1, 1, 1);
        }

        // Make compute writes (compacted grass vertices, indirect commands) visible to vertex
        // fetch and indirect draw in the following render passes.
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::VERTEX_ATTRIBUTE_READ | vk::AccessFlags::INDIRECT_COMMAND_READ,
            );
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::VERTEX_INPUT | vk::PipelineStageFlags::DRAW_INDIRECT,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
        Ok(())
    }

    /// Records the directional shadow depth pass into the persistent shadow map.
    #[allow(clippy::too_many_arguments)]
    unsafe fn record_shadow_pass(
        &self,
        cmd: vk::CommandBuffer,
        meshes: &[MeshDraw],
        params: &FrameParams,
        gpu: Option<(&PendingGpu, usize)>,
    ) -> Result<()> {
        if !params.shadows_enabled {
            return Ok(());
        }
        let device = &self.ctx.device;
        let light_view_proj = compute_light_view_proj(params);
        let clear_values = [vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        }];
        let render_area = vk::Rect2D::default()
            .offset(vk::Offset2D::default())
            .extent(vk::Extent2D {
                width: self.shadow_size,
                height: self.shadow_size,
            });
        let render_pass_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.shadow_render_pass)
            .framebuffer(self.shadow_framebuffer)
            .render_area(render_area)
            .clear_values(&clear_values);
        device.cmd_begin_render_pass(cmd, &render_pass_begin, vk::SubpassContents::INLINE);
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.shadow_pipeline);
        let viewport = vk::Viewport::default()
            .x(0.0)
            .y(0.0)
            .width(self.shadow_size as f32)
            .height(self.shadow_size as f32)
            .min_depth(0.0)
            .max_depth(1.0);
        device.cmd_set_viewport(cmd, 0, &[viewport]);
        device.cmd_set_scissor(cmd, 0, &[render_area]);

        for draw in meshes {
            if !draw.cast_shadows {
                continue;
            }
            let mesh = self
                .meshes
                .get(draw.mesh.0 as usize)
                .and_then(|m| m.as_ref())
                .ok_or_else(|| {
                    RendererError::InvalidArgument(format!("unknown mesh id {}", draw.mesh.0))
                })?;
            let light_model = light_view_proj * draw.model;
            let push = Push3D {
                model: light_model.to_cols_array_2d(),
                tint: draw.tint,
                params: [
                    if draw.unlit { 1.0 } else { 0.0 },
                    draw.emissive,
                    draw.uv_scale,
                    draw.wind,
                ],
                extra: [draw.specular, draw.translucency, params.time, 0.0],
            };
            device.cmd_bind_vertex_buffers(cmd, 0, &[mesh.vertex_buffer.handle], &[0]);
            device.cmd_bind_index_buffer(cmd, mesh.index_buffer.handle, 0, vk::IndexType::UINT32);
            device.cmd_push_constants(
                cmd,
                self.shadow_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_draw_indexed(cmd, mesh.index_count, 1, 0, 0, 0);
        }

        if let Some((gpu, slot)) = gpu {
            if let Some(slots) = &self.gpu_slots {
                let slot_data = &slots[slot];
                if !gpu.batches.is_empty() {
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_shadow_gpu,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout_3d,
                        0,
                        &[slot_data.shadow_set],
                        &[],
                    );
                    for batch in &gpu.batches {
                        if batch.object_count == 0 {
                            continue;
                        }
                        let mesh = self
                            .meshes
                            .get(batch.mesh.0 as usize)
                            .and_then(|m| m.as_ref())
                            .ok_or_else(|| {
                                RendererError::InvalidArgument(format!(
                                    "unknown mesh id {}",
                                    batch.mesh.0
                                ))
                            })?;
                        device.cmd_bind_vertex_buffers(cmd, 0, &[mesh.vertex_buffer.handle], &[0]);
                        device.cmd_bind_index_buffer(
                            cmd,
                            mesh.index_buffer.handle,
                            0,
                            vk::IndexType::UINT32,
                        );
                        device.cmd_draw_indexed_indirect(
                            cmd,
                            slot_data.object_commands_shadow.handle,
                            batch.first_object as u64 * INDIRECT_COMMAND_SIZE,
                            batch.object_count,
                            INDIRECT_COMMAND_SIZE as u32,
                        );
                    }
                }
                if gpu.grass.is_some() {
                    if let Some(index_buffer) = &self.gpu_grass_index_buffer {
                        let push = Push3D {
                            model: light_view_proj.to_cols_array_2d(),
                            tint: [1.0; 4],
                            params: [0.0, 1.0, 1.0, 0.0],
                            extra: [0.0, 0.0, params.time, 0.0],
                        };
                        device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.shadow_pipeline,
                        );
                        device.cmd_bind_vertex_buffers(
                            cmd,
                            0,
                            &[slot_data.grass_vertices.handle],
                            &[0],
                        );
                        device.cmd_bind_index_buffer(
                            cmd,
                            index_buffer.handle,
                            0,
                            vk::IndexType::UINT32,
                        );
                        device.cmd_push_constants(
                            cmd,
                            self.shadow_pipeline_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        device.cmd_draw_indexed_indirect(
                            cmd,
                            slot_data.grass_cmd_shadow.handle,
                            0,
                            1,
                            INDIRECT_COMMAND_SIZE as u32,
                        );
                    }
                }
            }
        }
        device.cmd_end_render_pass(cmd);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn record_frame(
        &self,
        cmd: vk::CommandBuffer,
        framebuffer: vk::Framebuffer,
        extent: vk::Extent2D,
        meshes: &[MeshDraw],
        gui: &GuiBuilder,
        params: &FrameParams,
        offscreen_copy: Option<(vk::Image, vk::Buffer)>,
        gpu: Option<(&PendingGpu, usize)>,
    ) -> Result<()> {
        let device = &self.ctx.device;
        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: params.clear_color,
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let render_area = vk::Rect2D::default()
            .offset(vk::Offset2D::default())
            .extent(extent);
        let render_pass_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(framebuffer)
            .render_area(render_area)
            .clear_values(&clear_values);
        device.cmd_begin_render_pass(cmd, &render_pass_begin, vk::SubpassContents::INLINE);

        let viewport = vk::Viewport::default()
            .x(0.0)
            .y(0.0)
            .width(extent.width as f32)
            .height(extent.height as f32)
            .min_depth(0.0)
            .max_depth(1.0);
        let scissor = render_area;

        // Procedural sky (optional) is drawn first; it does not touch depth.
        if params.sky_enabled {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_sky);
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout_3d,
                0,
                &[self.sky_desc_set],
                &[],
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
        }

        if !meshes.is_empty() {
            let mut current_pipeline = vk::Pipeline::null();
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);

            for draw in meshes {
                let mesh = self
                    .meshes
                    .get(draw.mesh.0 as usize)
                    .and_then(|m| m.as_ref())
                    .ok_or_else(|| {
                        RendererError::InvalidArgument(format!("unknown mesh id {}", draw.mesh.0))
                    })?;
                let texture = self.resolve_texture(draw.texture)?;
                let desired_pipeline = if draw.double_sided {
                    self.pipeline_3d_double
                } else {
                    self.pipeline_3d
                };
                if desired_pipeline != current_pipeline {
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        desired_pipeline,
                    );
                    current_pipeline = desired_pipeline;
                }
                let push = Push3D {
                    model: draw.model.to_cols_array_2d(),
                    tint: draw.tint,
                    params: [
                        if draw.unlit { 1.0 } else { 0.0 },
                        draw.emissive,
                        draw.uv_scale,
                        draw.wind,
                    ],
                    extra: [draw.specular, draw.translucency, params.time, 0.0],
                };
                device.cmd_bind_vertex_buffers(cmd, 0, &[mesh.vertex_buffer.handle], &[0]);
                device.cmd_bind_index_buffer(
                    cmd,
                    mesh.index_buffer.handle,
                    0,
                    vk::IndexType::UINT32,
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline_layout_3d,
                    0,
                    &[texture.desc_3d],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.pipeline_layout_3d,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_draw_indexed(cmd, mesh.index_count, 1, 0, 0, 0);
            }
        }

        // GPU-driven objects: one indirect draw per batch, object data fetched in the shaders.
        if let Some((gpu, slot)) = gpu {
            if let Some(slots) = &self.gpu_slots {
                let slot_data = &slots[slot];
                if !gpu.batches.is_empty() {
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_3d_gpu,
                    );
                    device.cmd_set_viewport(cmd, 0, &[viewport]);
                    device.cmd_set_scissor(cmd, 0, &[scissor]);
                    for batch in &gpu.batches {
                        if batch.object_count == 0 {
                            continue;
                        }
                        let mesh = self
                            .meshes
                            .get(batch.mesh.0 as usize)
                            .and_then(|m| m.as_ref())
                            .ok_or_else(|| {
                                RendererError::InvalidArgument(format!(
                                    "unknown mesh id {}",
                                    batch.mesh.0
                                ))
                            })?;
                        let texture_id = batch.texture.unwrap_or(TextureId::WHITE);
                        let set =
                            *self.gpu_texture_sets[slot]
                                .get(&texture_id.0)
                                .ok_or_else(|| {
                                    RendererError::InvalidArgument(format!(
                                        "missing GPU descriptor set for texture {}",
                                        texture_id.0
                                    ))
                                })?;
                        device.cmd_bind_vertex_buffers(cmd, 0, &[mesh.vertex_buffer.handle], &[0]);
                        device.cmd_bind_index_buffer(
                            cmd,
                            mesh.index_buffer.handle,
                            0,
                            vk::IndexType::UINT32,
                        );
                        device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.pipeline_layout_3d,
                            0,
                            &[set],
                            &[],
                        );
                        device.cmd_draw_indexed_indirect(
                            cmd,
                            slot_data.object_commands_main.handle,
                            batch.first_object as u64 * INDIRECT_COMMAND_SIZE,
                            batch.object_count,
                            INDIRECT_COMMAND_SIZE as u32,
                        );
                    }
                }
                if gpu.grass.is_some() {
                    if let Some(index_buffer) = &self.gpu_grass_index_buffer {
                        let grass_texture = gpu
                            .grass
                            .as_ref()
                            .and_then(|g| g.texture)
                            .unwrap_or(TextureId::WHITE);
                        let white_set = self.resolve_texture(Some(grass_texture))?.desc_3d;
                        let push = Push3D {
                            model: Mat4::IDENTITY.to_cols_array_2d(),
                            tint: [1.0; 4],
                            params: [0.0, 1.0, 1.0, 0.0],
                            extra: [0.07, 0.90, params.time, 0.0],
                        };
                        device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.pipeline_3d_double,
                        );
                        device.cmd_set_viewport(cmd, 0, &[viewport]);
                        device.cmd_set_scissor(cmd, 0, &[scissor]);
                        device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.pipeline_layout_3d,
                            0,
                            &[white_set],
                            &[],
                        );
                        device.cmd_push_constants(
                            cmd,
                            self.pipeline_layout_3d,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        device.cmd_bind_vertex_buffers(
                            cmd,
                            0,
                            &[slot_data.grass_vertices.handle],
                            &[0],
                        );
                        device.cmd_bind_index_buffer(
                            cmd,
                            index_buffer.handle,
                            0,
                            vk::IndexType::UINT32,
                        );
                        device.cmd_draw_indexed_indirect(
                            cmd,
                            slot_data.grass_cmd_main.handle,
                            0,
                            1,
                            INDIRECT_COMMAND_SIZE as u32,
                        );
                    }
                }
            }
        }

        if !gui.batches.is_empty() {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_2d);
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);
            device.cmd_bind_vertex_buffers(cmd, 0, &[self.gui_vertex_buffer.handle], &[0]);
            for batch in &gui.batches {
                let texture = self.resolve_texture(Some(batch.texture))?;
                let push = Push2D {
                    viewport: [extent.width as f32, extent.height as f32],
                    mask_mode: if batch.mask { 1.0 } else { 0.0 },
                };
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline_layout_2d,
                    0,
                    &[texture.desc_2d],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.pipeline_layout_2d,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_draw(cmd, batch.vertex_count, 1, batch.first_vertex, 0);
            }
        }

        device.cmd_end_render_pass(cmd);

        if let Some((image, buffer)) = offscreen_copy {
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D::default())
                .image_extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                });
            device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
        }
        Ok(())
    }

    /// Rebuilds render pass + pipelines (not descriptor layouts) after a format change.
    fn rebuild_format_dependent(
        &mut self,
        color_format: vk::Format,
        offscreen: bool,
    ) -> Result<()> {
        unsafe {
            self.ctx.device.device_wait_idle()?;
            let device = &self.ctx.device;
            for pipeline in [
                &mut self.pipeline_3d,
                &mut self.pipeline_3d_double,
                &mut self.pipeline_2d,
                &mut self.pipeline_sky,
                &mut self.pipeline_3d_gpu,
            ] {
                if *pipeline != vk::Pipeline::null() {
                    device.destroy_pipeline(*pipeline, None);
                    *pipeline = vk::Pipeline::null();
                }
            }
            if self.render_pass != vk::RenderPass::null() {
                device.destroy_render_pass(self.render_pass, None);
                self.render_pass = vk::RenderPass::null();
            }
        }
        let final_layout = if offscreen {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        } else {
            vk::ImageLayout::PRESENT_SRC_KHR
        };
        self.render_pass = create_render_pass(
            &self.ctx,
            color_format,
            self.depth_format,
            final_layout,
            offscreen,
        )?;
        self.pipeline_3d =
            create_pipeline_3d(&self.ctx, self.render_pass, self.pipeline_layout_3d, false)?;
        self.pipeline_3d_double =
            create_pipeline_3d(&self.ctx, self.render_pass, self.pipeline_layout_3d, true)?;
        self.pipeline_2d =
            create_pipeline_2d(&self.ctx, self.render_pass, self.pipeline_layout_2d)?;
        self.pipeline_sky =
            create_sky_pipeline(&self.ctx, self.render_pass, self.pipeline_layout_3d)?;
        self.pipeline_3d_gpu =
            create_pipeline_3d_gpu(&self.ctx, self.render_pass, self.pipeline_layout_3d)?;
        self.color_format = color_format;
        Ok(())
    }

    fn recreate_windowed(&mut self) -> Result<()> {
        let device = &self.ctx.device;
        unsafe {
            device.device_wait_idle()?;
        }
        let (surface, old_swapchain, old_format, requested) = match &self.target {
            Target::Windowed(t) => (t.surface, t.swapchain, t.format, t.requested_extent),
            _ => return Ok(()),
        };
        let _ = old_format;
        let bundle = unsafe {
            create_swapchain_handle(
                &self.ctx,
                surface,
                old_swapchain,
                requested,
                self.options.vsync,
                Some(self.color_format),
            )?
        };

        // New swapchain exists, so the old one is retired. Tear down everything referencing it.
        let t = match &mut self.target {
            Target::Windowed(t) => t,
            _ => unreachable!(),
        };
        unsafe {
            t.destroy_image_resources();
            if let Some(loader) = &self.ctx.swapchain_loader {
                loader.destroy_swapchain(old_swapchain, None);
            }
        }
        t.swapchain = bundle.swapchain;
        t.format = bundle.format;
        t.extent = bundle.extent;
        t.images = bundle.images;
        t.needs_recreate = false;
        t.current_frame = 0;

        if bundle.format != self.color_format {
            self.rebuild_format_dependent(bundle.format, false)?;
        }

        let render_pass = self.render_pass;
        let depth_format = self.depth_format;
        let t = match &mut self.target {
            Target::Windowed(t) => t,
            _ => unreachable!(),
        };
        unsafe {
            t.create_image_resources(render_pass, depth_format)?;
        }
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            let device = &self.ctx.device;
            let _ = device.device_wait_idle();
            for pipeline in [
                self.pipeline_3d,
                self.pipeline_3d_double,
                self.pipeline_2d,
                self.pipeline_sky,
                self.shadow_pipeline,
                self.pipeline_3d_gpu,
                self.pipeline_shadow_gpu,
                self.pipeline_cull_objects,
                self.pipeline_grass_generate,
                self.pipeline_grass_finalize,
            ] {
                if pipeline != vk::Pipeline::null() {
                    device.destroy_pipeline(pipeline, None);
                }
            }
            if self.shadow_framebuffer != vk::Framebuffer::null() {
                device.destroy_framebuffer(self.shadow_framebuffer, None);
            }
            if self.pipeline_layout_3d != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout_3d, None);
            }
            if self.pipeline_layout_2d != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout_2d, None);
            }
            if self.shadow_pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            }
            if self.pipeline_layout_cull != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout_cull, None);
            }
            if self.pipeline_layout_grass != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout_grass, None);
            }
            if self.dsl_3d != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.dsl_3d, None);
            }
            if self.dsl_2d != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.dsl_2d, None);
            }
            if self.dsl_cull != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.dsl_cull, None);
            }
            if self.dsl_grass_compute != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.dsl_grass_compute, None);
            }
            // Pools must go before the shadow sampler/image they reference are destroyed.
            if self.pool_3d != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.pool_3d, None);
            }
            if self.pool_2d != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.pool_2d, None);
            }
            if self.pool_gpu != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.pool_gpu, None);
            }
            if self.compute_pool != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.compute_pool, None);
            }
            if self.render_pass != vk::RenderPass::null() {
                device.destroy_render_pass(self.render_pass, None);
            }
            if self.shadow_render_pass != vk::RenderPass::null() {
                device.destroy_render_pass(self.shadow_render_pass, None);
            }
            if self.shadow_sampler != vk::Sampler::null() {
                device.destroy_sampler(self.shadow_sampler, None);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn create_gpu_slot(
    ctx: &Arc<DeviceContext>,
    ubo_handle: vk::Buffer,
    dsl_cull: vk::DescriptorSetLayout,
    dsl_grass_compute: vk::DescriptorSetLayout,
    dsl_3d: vk::DescriptorSetLayout,
    compute_pool: vk::DescriptorPool,
    pool_gpu: vk::DescriptorPool,
    max_grass_blades: u32,
) -> Result<GpuDrivenSlot> {
    let device = &ctx.device;
    unsafe {
        let object_bytes = MAX_GPU_OBJECTS as u64 * size_of::<GpuObject>() as u64;
        let command_bytes = MAX_GPU_OBJECTS as u64 * INDIRECT_COMMAND_SIZE;
        let grass_vertex_bytes =
            2 * max_grass_blades as u64 * GRASS_VERTICES_PER_BLADE * size_of::<Vertex3D>() as u64;

        let object_buffer =
            Buffer::new_host(ctx, object_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let object_commands_main = Buffer::new_device_local(
            ctx,
            command_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
        )?;
        let object_commands_shadow = Buffer::new_device_local(
            ctx,
            command_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
        )?;
        let grass_vertices = Buffer::new_device_local(
            ctx,
            grass_vertex_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let grass_counters = Buffer::new_device_local(
            ctx,
            16,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let grass_cmd_main = Buffer::new_device_local(
            ctx,
            INDIRECT_COMMAND_SIZE,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
        )?;
        let grass_cmd_shadow = Buffer::new_device_local(
            ctx,
            INDIRECT_COMMAND_SIZE,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
        )?;

        let alloc = |pool: vk::DescriptorPool,
                     layout: vk::DescriptorSetLayout|
         -> Result<vk::DescriptorSet> {
            let layouts = [layout];
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            let mut sets = device.allocate_descriptor_sets(&info)?;
            Ok(sets.remove(0))
        };
        let cull_set = alloc(compute_pool, dsl_cull)?;
        let grass_set = alloc(compute_pool, dsl_grass_compute)?;
        let shadow_set = alloc(pool_gpu, dsl_3d)?;

        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(ubo_handle)
            .offset(0)
            .range(size_of::<SceneUbo>() as u64)];
        let objects_info = [vk::DescriptorBufferInfo::default()
            .buffer(object_buffer.handle)
            .offset(0)
            .range(object_bytes)];
        let main_cmd_info = [vk::DescriptorBufferInfo::default()
            .buffer(object_commands_main.handle)
            .offset(0)
            .range(command_bytes)];
        let shadow_cmd_info = [vk::DescriptorBufferInfo::default()
            .buffer(object_commands_shadow.handle)
            .offset(0)
            .range(command_bytes)];
        let grass_vertices_info = [vk::DescriptorBufferInfo::default()
            .buffer(grass_vertices.handle)
            .offset(0)
            .range(grass_vertex_bytes)];
        let counters_info = [vk::DescriptorBufferInfo::default()
            .buffer(grass_counters.handle)
            .offset(0)
            .range(16)];
        let grass_cmd_main_info = [vk::DescriptorBufferInfo::default()
            .buffer(grass_cmd_main.handle)
            .offset(0)
            .range(INDIRECT_COMMAND_SIZE)];
        let grass_cmd_shadow_info = [vk::DescriptorBufferInfo::default()
            .buffer(grass_cmd_shadow.handle)
            .offset(0)
            .range(INDIRECT_COMMAND_SIZE)];

        fn storage_write<'a>(
            set: vk::DescriptorSet,
            binding: u32,
            info: &'a [vk::DescriptorBufferInfo],
        ) -> vk::WriteDescriptorSet<'a> {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .buffer_info(info)
        }

        let cull_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(cull_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .buffer_info(&ubo_info),
            storage_write(cull_set, 1, &objects_info),
            storage_write(cull_set, 2, &main_cmd_info),
            storage_write(cull_set, 3, &shadow_cmd_info),
        ];
        device.update_descriptor_sets(&cull_writes, &[]);

        let grass_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(grass_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .buffer_info(&ubo_info),
            storage_write(grass_set, 1, &grass_vertices_info),
            storage_write(grass_set, 2, &counters_info),
            storage_write(grass_set, 3, &grass_cmd_main_info),
            storage_write(grass_set, 4, &grass_cmd_shadow_info),
        ];
        device.update_descriptor_sets(&grass_writes, &[]);

        // Shadow pass set: binding 0 = scene UBO (light matrix), binding 3 = object SSBO.
        let shadow_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(shadow_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .buffer_info(&ubo_info),
            storage_write(shadow_set, 3, &objects_info),
        ];
        device.update_descriptor_sets(&shadow_writes, &[]);

        Ok(GpuDrivenSlot {
            object_buffer,
            object_commands_main,
            object_commands_shadow,
            grass_vertices,
            grass_counters,
            grass_cmd_main,
            grass_cmd_shadow,
            cull_set,
            grass_set,
            shadow_set,
        })
    }
}

/// Builds the directional light's view-projection matrix for the shadow pass.
pub(crate) fn compute_light_view_proj(params: &FrameParams) -> Mat4 {
    let mut sun = params.sun_direction.normalize_or_zero();
    if sun.length_squared() < 1e-6 {
        sun = Vec3::Y;
    }
    let up = if sun.y.abs() > 0.985 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let extent = params.shadow_extent.max(0.5);
    let center = params.shadow_center;
    let distance = extent * 2.0;
    let eye = center + sun * distance;
    let view = Mat4::look_at_rh(eye, center, up);
    let mut projection = Mat4::orthographic_rh(
        -extent,
        extent,
        -extent,
        extent,
        0.05,
        distance + extent * 3.0,
    );
    // Match the main camera convention: flip Y for Vulkan's top-left framebuffer origin.
    projection.y_axis.y *= -1.0;
    projection * view
}

fn pick_depth_format(ctx: &DeviceContext) -> Result<vk::Format> {
    for format in [
        vk::Format::D32_SFLOAT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D16_UNORM,
    ] {
        if ctx
            .format_properties(format)
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            return Ok(format);
        }
    }
    Err(RendererError::Message(
        "device supports no usable depth format".into(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn push_text(
    builder: &mut GuiBuilder,
    text_renderer: &TextRenderer,
    atlas: TextureId,
    x: f32,
    y: f32,
    text: &str,
    size: f32,
    color: [f32; 4],
) {
    let scale = size / BASE_FONT_SIZE;
    let line_height = text_renderer.line_height(size);
    let mut pen_x = x;
    let mut baseline = y + text_renderer.ascent(size);
    for ch in text.chars() {
        match ch {
            '\n' => {
                pen_x = x;
                baseline += line_height;
            }
            '\r' => {}
            _ => {
                let glyph = text_renderer.glyph(ch);
                if glyph.width > 0.0 && glyph.height > 0.0 {
                    let gx = pen_x + glyph.xmin * scale;
                    let gy = baseline - (glyph.ymin + glyph.height) * scale;
                    builder.push_quad(
                        atlas,
                        true,
                        gx,
                        gy,
                        glyph.width * scale,
                        glyph.height * scale,
                        glyph.uv,
                        color,
                    );
                }
                pen_x += glyph.advance * scale;
            }
        }
    }
}
