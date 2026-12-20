//! Error types for the Vitrona renderer.

use thiserror::Error;

/// Every fallible operation in Vitrona returns this error type.
#[derive(Debug, Error)]
pub enum RendererError {
    #[error("failed to load the Vulkan loader: {0}")]
    Load(#[from] ash::LoadingError),
    #[error("Vulkan error: {0:?}")]
    Vulkan(#[from] ash::vk::Result),
    #[error("Vulkan error: {0:?}")]
    VulkanDetailed(ash::vk::Result, &'static str),
    #[error("no suitable Vulkan physical device was found")]
    NoSuitableDevice,
    #[error("surface error: {0}")]
    Surface(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("{0}")]
    Message(String),
}

pub type Result<T> = std::result::Result<T, RendererError>;
