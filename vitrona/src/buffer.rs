//! GPU buffers with RAII cleanup.
//!
//! Buffers are allocated from dedicated `VkDeviceMemory` blocks chosen through
//! [`DeviceContext::find_memory_type`]. This is intentionally simple (no sub-allocation) and
//! enough for the asset counts a small game renderer works with.

use crate::device::DeviceContext;
use crate::error::Result;
use ash::vk;
use std::sync::Arc;

pub struct Buffer {
    ctx: Arc<DeviceContext>,
    pub(crate) handle: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    mapped: *mut u8,
    host_visible: bool,
}

// The mapped pointer is only dereferenced through `&self`/`&mut` methods of the owning Renderer,
// which is synchronised by the caller (for example with a `Mutex` in the JNI bridge).
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    fn create(
        ctx: &Arc<DeviceContext>,
        size: u64,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        let size = size.max(1);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        unsafe {
            let handle = ctx.device.create_buffer(&info, None)?;
            let memory = match ctx.allocate_buffer_memory(handle, properties) {
                Ok(memory) => memory,
                Err(error) => {
                    ctx.device.destroy_buffer(handle, None);
                    return Err(error);
                }
            };
            let host_visible = properties.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
            let mapped = if host_visible {
                ctx.device
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())?
                    as *mut u8
            } else {
                std::ptr::null_mut()
            };
            Ok(Self {
                ctx: Arc::clone(ctx),
                handle,
                memory,
                size,
                mapped,
                host_visible,
            })
        }
    }

    /// Creates a host-visible, coherent buffer that is persistently mapped.
    pub fn new_host(
        ctx: &Arc<DeviceContext>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::create(
            ctx,
            size,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }

    /// Creates a device-local buffer. Use [`upload_buffer`] to fill it.
    pub fn new_device_local(
        ctx: &Arc<DeviceContext>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::create(ctx, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    /// Copies `data` into the mapped memory at `offset` bytes. Only valid for host-visible buffers.
    pub fn write_bytes(&self, offset: u64, data: &[u8]) {
        assert!(self.host_visible, "buffer is not host visible");
        let end = offset as usize + data.len();
        assert!(
            end <= self.size as usize,
            "write of {} bytes at offset {} exceeds buffer size {}",
            data.len(),
            offset,
            self.size
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.mapped.add(offset as usize),
                data.len(),
            );
        }
    }

    /// Copies raw bytes out of a host-visible buffer.
    #[allow(dead_code)]
    pub fn read_bytes(&self, offset: u64, out: &mut [u8]) {
        assert!(self.host_visible, "buffer is not host visible");
        let end = offset as usize + out.len();
        assert!(
            end <= self.size as usize,
            "read of {} bytes at offset {} exceeds buffer size {}",
            out.len(),
            offset,
            self.size
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.mapped.add(offset as usize),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }

    /// Returns a typed slice view over mapped memory (host-visible buffers only).
    pub fn mapped_slice(&self) -> &[u8] {
        assert!(self.host_visible, "buffer is not host visible");
        unsafe { std::slice::from_raw_parts(self.mapped, self.size as usize) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if self.host_visible && !self.mapped.is_null() {
                self.ctx.device.unmap_memory(self.memory);
            }
            self.ctx.device.destroy_buffer(self.handle, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

/// Uploads `data` to the start of `dst` through a staging buffer and makes the writes visible to
/// the given destination access mask.
///
/// # Safety
/// No GPU work may currently be reading from `dst`; callers upload between frames.
pub unsafe fn upload_buffer(
    ctx: &Arc<DeviceContext>,
    dst: &Buffer,
    data: &[u8],
    dst_access: vk::AccessFlags,
    dst_stages: vk::PipelineStageFlags,
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    assert!(
        data.len() as u64 <= dst.size,
        "upload data ({} bytes) does not fit in buffer ({} bytes)",
        data.len(),
        dst.size
    );
    let staging = Buffer::new_host(ctx, data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
    staging.write_bytes(0, data);

    ctx.submit_immediate(|cmd| {
        let region = vk::BufferCopy::default()
            .src_offset(0)
            .dst_offset(0)
            .size(data.len() as u64);
        ctx.device
            .cmd_copy_buffer(cmd, staging.handle, dst.handle, &[region]);

        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(dst_access);
        ctx.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            dst_stages,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    })?;
    Ok(())
}

/// Helper to build a host-visible uniform buffer.
pub fn uniform_buffer(ctx: &Arc<DeviceContext>, size: u64) -> Result<Buffer> {
    Buffer::new_host(ctx, size, vk::BufferUsageFlags::UNIFORM_BUFFER)
}
