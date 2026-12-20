//! Vulkan instance and debug-messenger management.
//!
//! Conceptually this mirrors vulkano's `Instance` / `VulkanLibrary` split: `Entry` owns the
//! dynamically loaded Vulkan library, while `InstanceContext` owns an application instance and
//! (optionally) a debug utils messenger.

use crate::error::{RendererError, Result};
use ash::ext::debug_utils;
use ash::vk;
use ash::{Entry, Instance};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use std::ffi::{c_char, CStr, CString};
use std::sync::Arc;

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";
const DEBUG_UTILS_EXTENSION: &CStr = c"VK_EXT_debug_utils";

pub struct DebugMessenger {
    loader: debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
}

pub struct InstanceContext {
    pub entry: Entry,
    debug_messenger: Option<DebugMessenger>,
    pub instance: Instance,
}

impl InstanceContext {
    /// Creates a Vulkan instance.
    ///
    /// `extra_extensions` contains the NUL-terminated extension names required by the caller
    /// (for example the surface extensions returned by `ash_window::enumerate_required_extensions`).
    pub fn new(extra_extensions: &[*const c_char], validation: bool) -> Result<Arc<Self>> {
        let entry = unsafe { Entry::load()? };

        let available_layers = unsafe { entry.enumerate_instance_layer_properties()? };
        let validation_layer_available = available_layers.iter().any(|layer| {
            (unsafe { CStr::from_ptr(layer.layer_name.as_ptr()) }) == VALIDATION_LAYER
        });

        let use_validation = validation && validation_layer_available;
        if validation && !validation_layer_available {
            log::warn!(
                "Vulkan validation requested, but {} is not installed; continuing without it",
                VALIDATION_LAYER.to_string_lossy()
            );
        }

        let available_extensions = unsafe { entry.enumerate_instance_extension_properties(None)? };
        let debug_utils_available = available_extensions.iter().any(|ext| {
            (unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) }) == DEBUG_UTILS_EXTENSION
        });

        let mut extensions: Vec<*const c_char> = extra_extensions.to_vec();
        if use_validation && debug_utils_available {
            extensions.push(DEBUG_UTILS_EXTENSION.as_ptr());
        }

        let layers: Vec<*const c_char> = if use_validation {
            vec![VALIDATION_LAYER.as_ptr()]
        } else {
            Vec::new()
        };

        // Vulkan 1.1 is the baseline: it gives us core features without requiring modern devices.
        let api_version = vk::make_api_version(0, 1, 1, 0);
        let application_info = vk::ApplicationInfo::default()
            .application_name(c"Vitrona")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"Vitrona")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(api_version);

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&application_info)
            .enabled_extension_names(&extensions)
            .enabled_layer_names(&layers);

        let instance = unsafe { entry.create_instance(&create_info, None)? };

        let debug_messenger = if use_validation && debug_utils_available {
            let loader = debug_utils::Instance::new(&entry, &instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(vulkan_debug_callback));
            let messenger = unsafe { loader.create_debug_utils_messenger(&info, None)? };
            Some(DebugMessenger { loader, messenger })
        } else {
            None
        };

        Ok(Arc::new(Self {
            entry,
            debug_messenger,
            instance,
        }))
    }

    /// Creates a presentable surface for a raw window/display handle pair.
    ///
    /// # Safety
    /// The handles must stay valid for as long as the returned surface exists.
    pub unsafe fn create_surface(
        &self,
        display_handle: RawDisplayHandle,
        window_handle: RawWindowHandle,
    ) -> Result<vk::SurfaceKHR> {
        ash_window::create_surface(
            &self.entry,
            &self.instance,
            display_handle,
            window_handle,
            None,
        )
        .map_err(|e| RendererError::Surface(format!("vkCreate*Surface failed: {e:?}")))
    }
}

impl Drop for InstanceContext {
    fn drop(&mut self) {
        unsafe {
            if let Some(debug) = self.debug_messenger.take() {
                debug
                    .loader
                    .destroy_debug_utils_messenger(debug.messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

unsafe extern "system" fn vulkan_debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if data.is_null() {
        return vk::FALSE;
    }
    let data = &*data;
    let message = if data.p_message.is_null() {
        std::borrow::Cow::Borrowed("<no message>")
    } else {
        CStr::from_ptr(data.p_message).to_string_lossy()
    };
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        log::error!(target: "vitrona::validation", "[{kind:?}] {message}");
    } else {
        log::warn!(target: "vitrona::validation", "[{kind:?}] {message}");
    }
    vk::FALSE
}

/// Returns the NUL-terminated instance extensions required for a display handle.
pub fn required_surface_extensions(
    display_handle: RawDisplayHandle,
) -> Result<&'static [*const c_char]> {
    ash_window::enumerate_required_extensions(display_handle)
        .map_err(|e| RendererError::Surface(format!("unsupported window handle: {e:?}")))
}

/// Convenience helper to build a NUL-terminated `CString` for extension lists.
#[allow(dead_code)]
pub fn cstring(name: &str) -> CString {
    CString::new(name).expect("extension name contains NUL")
}
