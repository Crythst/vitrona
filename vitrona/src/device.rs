//! Physical/logical device selection and small helpers around `vk::Device`.

use crate::error::{RendererError, Result};
use crate::instance::InstanceContext;
use ash::khr;
use ash::vk;
use ash::Device;
use std::sync::Arc;

/// Owns the Vulkan logical device, its single graphics queue, and the upload command pool.
///
/// Resources keep an `Arc<DeviceContext>` alive, so raw handles are always destroyed before the
/// logical device goes away (similar to vulkano's `Arc<Device>` ownership model).
pub struct DeviceContext {
    pub instance_ctx: Arc<InstanceContext>,
    pub physical_device: vk::PhysicalDevice,
    pub device: Device,
    pub queue: vk::Queue,
    pub queue_family_index: u32,
    pub properties: vk::PhysicalDeviceProperties,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub surface_loader: khr::surface::Instance,
    pub swapchain_loader: Option<khr::swapchain::Device>,
    /// Whether `drawIndirectFirstInstance` was enabled (required by the GPU-driven path).
    pub draw_indirect_first_instance: bool,
    upload_pool: vk::CommandPool,
}

impl DeviceContext {
    pub fn new(
        instance_ctx: Arc<InstanceContext>,
        surface: Option<vk::SurfaceKHR>,
    ) -> Result<Arc<Self>> {
        let instance = &instance_ctx.instance;
        let surface_loader = khr::surface::Instance::new(&instance_ctx.entry, instance);

        let physical_devices = unsafe { instance.enumerate_physical_devices()? };
        if physical_devices.is_empty() {
            return Err(RendererError::NoSuitableDevice);
        }

        let mut best: Option<(i32, vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties)> = None;
        for physical_device in physical_devices {
            let properties = unsafe { instance.get_physical_device_properties(physical_device) };
            let queue_families =
                unsafe { instance.get_physical_device_queue_family_properties(physical_device) };

            let mut chosen_family = None;
            for (index, family) in queue_families.iter().enumerate() {
                if !family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                    continue;
                }
                if let Some(surface) = surface {
                    let supported = unsafe {
                        surface_loader.get_physical_device_surface_support(
                            physical_device,
                            index as u32,
                            surface,
                        )?
                    };
                    if !supported {
                        continue;
                    }
                }
                chosen_family = Some(index as u32);
                break;
            }
            let Some(queue_family) = chosen_family else {
                continue;
            };

            let mut score = match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 200,
                _ => 100,
            };

            if surface.is_some() {
                let has_swapchain = unsafe {
                    instance
                        .enumerate_device_extension_properties(physical_device)?
                        .iter()
                        .any(|ext| {
                            std::ffi::CStr::from_ptr(ext.extension_name.as_ptr())
                                == khr::swapchain::NAME
                        })
                };
                if !has_swapchain {
                    continue;
                }
                score += 50;
            }

            if best.as_ref().map_or(true, |(s, ..)| score > *s) {
                best = Some((score, physical_device, queue_family, properties));
            }
        }

        let Some((_, physical_device, queue_family_index, properties)) = best else {
            return Err(RendererError::NoSuitableDevice);
        };

        let mut extensions: Vec<*const std::ffi::c_char> = Vec::new();
        if surface.is_some() {
            extensions.push(khr::swapchain::NAME.as_ptr());
        }
        let priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];
        let supported_features = unsafe { instance.get_physical_device_features(physical_device) };
        let mut features = vk::PhysicalDeviceFeatures::default();
        let draw_indirect_first_instance =
            supported_features.draw_indirect_first_instance == vk::TRUE;
        if draw_indirect_first_instance {
            features.draw_indirect_first_instance = vk::TRUE;
        }
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&extensions)
            .enabled_features(&features);
        let device = unsafe { instance.create_device(physical_device, &device_info, None)? };
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let upload_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };

        let swapchain_loader = if surface.is_some() {
            Some(khr::swapchain::Device::new(instance, &device))
        } else {
            None
        };

        Ok(Arc::new(Self {
            instance_ctx,
            physical_device,
            device,
            queue,
            queue_family_index,
            properties,
            memory_properties,
            surface_loader,
            swapchain_loader,
            draw_indirect_first_instance,
            upload_pool,
        }))
    }

    pub fn device_name(&self) -> String {
        let name = &self.properties.device_name;
        let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
        let bytes: Vec<u8> = name[..end].iter().map(|&c| c as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn api_version_string(&self) -> String {
        let v = self.properties.api_version;
        format!(
            "{}.{}.{}",
            vk::api_version_major(v),
            vk::api_version_minor(v),
            vk::api_version_patch(v)
        )
    }

    pub fn find_memory_type(
        &self,
        type_filter: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<u32> {
        for (index, memory_type) in self
            .memory_properties
            .memory_types
            .iter()
            .enumerate()
            .take(self.memory_properties.memory_type_count as usize)
        {
            if type_filter & (1 << index) != 0 && memory_type.property_flags.contains(properties) {
                return Ok(index as u32);
            }
        }
        Err(RendererError::Message(format!(
            "no Vulkan memory type matching {properties:?}"
        )))
    }

    pub fn format_properties(&self, format: vk::Format) -> vk::FormatProperties {
        unsafe {
            self.instance_ctx
                .instance
                .get_physical_device_format_properties(self.physical_device, format)
        }
    }

    /// Allocates and binds device memory for `image`, returning the memory handle.
    pub unsafe fn allocate_image_memory(
        &self,
        image: vk::Image,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory> {
        let requirements = self.device.get_image_memory_requirements(image);
        let memory_type_index = self.find_memory_type(requirements.memory_type_bits, properties)?;
        let allocation = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index);
        let memory = self.device.allocate_memory(&allocation, None)?;
        self.device.bind_image_memory(image, memory, 0)?;
        Ok(memory)
    }

    /// Allocates and binds device memory for `buffer`, returning the memory handle.
    pub unsafe fn allocate_buffer_memory(
        &self,
        buffer: vk::Buffer,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory> {
        let requirements = self.device.get_buffer_memory_requirements(buffer);
        let memory_type_index = self.find_memory_type(requirements.memory_type_bits, properties)?;
        let allocation = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index);
        let memory = self.device.allocate_memory(&allocation, None)?;
        self.device.bind_buffer_memory(buffer, memory, 0)?;
        Ok(memory)
    }

    /// Records a one-time command buffer, submits it to the graphics queue and waits for it.
    ///
    /// Used for asset uploads and readbacks outside the per-frame render loop.
    pub unsafe fn submit_immediate<F>(&self, record: F) -> Result<()>
    where
        F: FnOnce(vk::CommandBuffer),
    {
        self.device
            .reset_command_pool(self.upload_pool, vk::CommandPoolResetFlags::empty())?;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.upload_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = self.device.allocate_command_buffers(&alloc)?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        self.device.begin_command_buffer(cmd, &begin)?;
        record(cmd);
        self.device.end_command_buffer(cmd)?;

        let fence = self
            .device
            .create_fence(&vk::FenceCreateInfo::default(), None)?;
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        let result = (|| -> Result<()> {
            self.device.queue_submit(self.queue, &[submit], fence)?;
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            Ok(())
        })();
        self.device.destroy_fence(fence, None);
        result
    }
}

impl Drop for DeviceContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.upload_pool, None);
            self.device.destroy_device(None);
        }
    }
}
