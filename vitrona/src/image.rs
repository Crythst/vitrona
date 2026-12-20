//! Owned Vulkan images (`VkImage` + memory + default `VkImageView`).

use crate::buffer::Buffer;
use crate::device::DeviceContext;
use crate::error::Result;
use ash::vk;
use std::sync::Arc;

pub struct GpuImage {
    ctx: Arc<DeviceContext>,
    pub(crate) handle: vk::Image,
    memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub mip_levels: u32,
}

impl GpuImage {
    /// Creates a single-mip, single-layer 2D image in device-local memory and a matching view.
    pub fn new(
        ctx: &Arc<DeviceContext>,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Self> {
        Self::new_with_mips(ctx, width, height, format, usage, aspect, 1)
    }

    /// Creates a 2D image with `mip_levels` mip levels (all subresources in one view).
    pub fn new_with_mips(
        ctx: &Arc<DeviceContext>,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        mip_levels: u32,
    ) -> Result<Self> {
        let mip_levels = mip_levels.max(1);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        unsafe {
            let handle = ctx.device.create_image(&info, None)?;
            let memory =
                match ctx.allocate_image_memory(handle, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                    Ok(memory) => memory,
                    Err(error) => {
                        ctx.device.destroy_image(handle, None);
                        return Err(error);
                    }
                };
            let view = match create_image_view(ctx, handle, format, aspect, 0, mip_levels) {
                Ok(view) => view,
                Err(error) => {
                    ctx.device.destroy_image(handle, None);
                    ctx.device.free_memory(memory, None);
                    return Err(error);
                }
            };
            Ok(Self {
                ctx: Arc::clone(ctx),
                handle,
                memory,
                view,
                format,
                extent: vk::Extent2D { width, height },
                mip_levels,
            })
        }
    }
}

impl Drop for GpuImage {
    fn drop(&mut self) {
        unsafe {
            self.ctx.device.destroy_image_view(self.view, None);
            self.ctx.device.destroy_image(self.handle, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

pub(crate) unsafe fn create_image_view(
    ctx: &DeviceContext,
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    base_mip_level: u32,
    level_count: u32,
) -> Result<vk::ImageView> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level,
            level_count,
            base_array_layer: 0,
            layer_count: 1,
        });
    Ok(ctx.device.create_image_view(&info, None)?)
}

/// Inserts a full-image layout transition barrier.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn cmd_image_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_stage: vk::PipelineStageFlags,
    dst_access: vk::AccessFlags,
    aspect: vk::ImageAspectFlags,
) {
    cmd_image_barrier_levels(
        device, cmd, image, old_layout, new_layout, src_stage, src_access, dst_stage, dst_access,
        aspect, 0, 1,
    );
}

/// Inserts a layout transition barrier for a contiguous range of mip levels.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn cmd_image_barrier_levels(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_stage: vk::PipelineStageFlags,
    dst_access: vk::AccessFlags,
    aspect: vk::ImageAspectFlags,
    base_mip_level: u32,
    level_count: u32,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level,
            level_count,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_access_mask(src_access)
        .dst_access_mask(dst_access);
    device.cmd_pipeline_barrier(
        cmd,
        src_stage,
        dst_stage,
        vk::DependencyFlags::empty(),
        &[],
        &[],
        &[barrier],
    );
}

/// Uploads tightly-packed pixel data to mip level 0 and leaves all mip levels in
/// `SHADER_READ_ONLY_OPTIMAL`. When `image.mip_levels > 1`, lower levels are generated with
/// linear blits.
///
/// `bytes_per_pixel` is used only to validate `data.len()`.
pub(crate) unsafe fn upload_image_rgba_like(
    ctx: &Arc<DeviceContext>,
    image: &GpuImage,
    data: &[u8],
    bytes_per_pixel: usize,
) -> Result<()> {
    let width = image.extent.width;
    let height = image.extent.height;
    let expected = width as usize * height as usize * bytes_per_pixel;
    if data.len() != expected {
        return Err(crate::error::RendererError::InvalidArgument(format!(
            "texture upload expects {expected} bytes for {width}x{height}, got {}",
            data.len()
        )));
    }
    let staging = Buffer::new_host(ctx, data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
    staging.write_bytes(0, data);
    let device = &ctx.device;
    let mips = image.mip_levels;

    ctx.submit_immediate(|cmd| {
        cmd_image_barrier_levels(
            device,
            cmd,
            image.handle,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::AccessFlags::empty(),
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
        );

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
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        device.cmd_copy_buffer_to_image(
            cmd,
            staging.handle,
            image.handle,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );

        if mips <= 1 {
            cmd_image_barrier(
                device,
                cmd,
                image.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ,
                vk::ImageAspectFlags::COLOR,
            );
            return;
        }

        // Mip 0 becomes a blit source.
        cmd_image_barrier_levels(
            device,
            cmd,
            image.handle,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
        );

        for level in 1..mips {
            let src_width = (width >> (level - 1)).max(1);
            let src_height = (height >> (level - 1)).max(1);
            let dst_width = (width >> level).max(1);
            let dst_height = (height >> level).max(1);

            cmd_image_barrier_levels(
                device,
                cmd,
                image.handle,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::AccessFlags::empty(),
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageAspectFlags::COLOR,
                level,
                1,
            );

            let src_subresource = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: level - 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let dst_subresource = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: level,
                base_array_layer: 0,
                layer_count: 1,
            };
            let blit = vk::ImageBlit::default()
                .src_subresource(src_subresource)
                .src_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: src_width as i32,
                        y: src_height as i32,
                        z: 1,
                    },
                ])
                .dst_subresource(dst_subresource)
                .dst_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: dst_width as i32,
                        y: dst_height as i32,
                        z: 1,
                    },
                ]);
            device.cmd_blit_image(
                cmd,
                image.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );

            if level + 1 < mips {
                cmd_image_barrier_levels(
                    device,
                    cmd,
                    image.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageAspectFlags::COLOR,
                    level,
                    1,
                );
            }
        }

        // Levels 0..mips-1 are in TRANSFER_SRC_OPTIMAL; the last level is in TRANSFER_DST_OPTIMAL.
        if mips > 2 {
            cmd_image_barrier_levels(
                device,
                cmd,
                image.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ,
                vk::ImageAspectFlags::COLOR,
                0,
                mips - 2,
            );
            cmd_image_barrier_levels(
                device,
                cmd,
                image.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ,
                vk::ImageAspectFlags::COLOR,
                mips - 2,
                1,
            );
        } else {
            // mips == 2: level 0 is TRANSFER_SRC, level 1 is TRANSFER_DST.
            cmd_image_barrier_levels(
                device,
                cmd,
                image.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
            );
        }
        cmd_image_barrier_levels(
            device,
            cmd,
            image.handle,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::SHADER_READ,
            vk::ImageAspectFlags::COLOR,
            mips - 1,
            1,
        );
    })?;
    Ok(())
}
