//! Perspective camera helpers.

use glam::{Mat4, Vec3};

/// Right-handed perspective camera looking at `target` from `eye`.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    pub z_near: f32,
    pub z_far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(3.0, 3.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 60f32.to_radians(),
            z_near: 0.05,
            z_far: 1000.0,
        }
    }
}

impl Camera {
    pub fn new(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        Self {
            eye,
            target,
            up,
            ..Self::default()
        }
    }

    pub fn with_fov_y(mut self, fov_y: f32) -> Self {
        self.fov_y = fov_y;
        self
    }

    pub fn with_clip(mut self, z_near: f32, z_far: f32) -> Self {
        self.z_near = z_near;
        self.z_far = z_far;
        self
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye, self.target, self.up)
    }

    /// Vulkan clip-space perspective projection (depth in `[0, 1]`).
    ///
    /// The Y axis is flipped so the image is upright with Vulkan's top-left framebuffer origin.
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        let mut projection =
            Mat4::perspective_rh(self.fov_y, aspect.max(0.0001), self.z_near, self.z_far);
        projection.y_axis.y *= -1.0;
        projection
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect) * self.view_matrix()
    }
}

/// An orthographic projection for GUI-space coordinates (pixels, origin top-left) expressed in
/// normalized device coordinates. Mostly useful to users who want to write their own 2D shaders.
pub fn ortho_pixels(width: f32, height: f32) -> Mat4 {
    Mat4::from_scale(glam::Vec3::new(
        2.0 / width.max(1.0),
        2.0 / height.max(1.0),
        1.0,
    )) * Mat4::from_translation(glam::Vec3::new(-1.0, 1.0, 0.0))
        * Mat4::from_scale(glam::Vec3::new(1.0, -1.0, 1.0))
}
