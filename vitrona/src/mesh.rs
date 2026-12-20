//! 3D vertex format, built-in meshes and mesh handles.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::buffer::Buffer;

/// Interleaved vertex layout used by the 3D scene pipeline (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Vertex3D {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex3D {
    pub const fn new(position: [f32; 3], normal: [f32; 3], uv: [f32; 2], color: [f32; 4]) -> Self {
        Self {
            position,
            normal,
            uv,
            color,
        }
    }

    pub const fn with_pos_normal(position: [f32; 3], normal: [f32; 3]) -> Self {
        Self::new(position, normal, [0.0, 0.0], [1.0, 1.0, 1.0, 1.0])
    }
}

/// Stable identifier of a mesh inside a [`Renderer`](crate::Renderer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshId(pub u32);

impl MeshId {
    /// Unit cube centered at the origin (24 vertices, 36 indices).
    pub const CUBE: MeshId = MeshId(0);
    /// Unit horizontal plane at y = 0, facing +Y (4 vertices, 6 indices).
    pub const PLANE: MeshId = MeshId(1);
    /// UV sphere of radius 0.5 centered at the origin.
    pub const SPHERE: MeshId = MeshId(2);
}

pub(crate) struct Mesh {
    pub vertex_buffer: Buffer,
    pub index_buffer: Buffer,
    pub index_count: u32,
}

/// Generates the unit cube mesh (see [`MeshId::CUBE`]).
pub fn cube_mesh() -> (Vec<Vertex3D>, Vec<u32>) {
    let h = 0.5f32;
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    let mut face = |corners: [[f32; 3]; 4], normal: [f32; 3]| {
        let base = vertices.len() as u32;
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        for (corner, uv) in corners.iter().zip(uvs) {
            vertices.push(Vertex3D::new(*corner, normal, uv, [1.0; 4]));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    // +X
    face(
        [[h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]],
        [1.0, 0.0, 0.0],
    );
    // -X
    face(
        [[-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]],
        [-1.0, 0.0, 0.0],
    );
    // +Y (top)
    face(
        [[-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]],
        [0.0, 1.0, 0.0],
    );
    // -Y (bottom)
    face(
        [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]],
        [0.0, -1.0, 0.0],
    );
    // +Z (front)
    face(
        [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],
        [0.0, 0.0, 1.0],
    );
    // -Z (back)
    face(
        [[h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]],
        [0.0, 0.0, -1.0],
    );

    (vertices, indices)
}

/// Generates the unit ground plane mesh (see [`MeshId::PLANE`]).
pub fn plane_mesh() -> (Vec<Vertex3D>, Vec<u32>) {
    let h = 0.5f32;
    let corners = [[-h, 0.0, h], [h, 0.0, h], [h, 0.0, -h], [-h, 0.0, -h]];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let vertices = corners
        .iter()
        .zip(uvs)
        .map(|(c, uv)| Vertex3D::new(*c, [0.0, 1.0, 0.0], uv, [1.0; 4]))
        .collect();
    (vertices, vec![0, 1, 2, 0, 2, 3])
}

/// Generates a UV sphere mesh (see [`MeshId::SPHERE`]).
pub fn sphere_mesh(stacks: u32, sectors: u32) -> (Vec<Vertex3D>, Vec<u32>) {
    let radius = 0.5f32;
    let stacks = stacks.max(2);
    let sectors = sectors.max(3);
    let mut vertices = Vec::new();
    for i in 0..=stacks {
        let theta = std::f32::consts::PI * i as f32 / stacks as f32;
        let (sin_t, cos_t) = theta.sin_cos();
        for j in 0..=sectors {
            let phi = std::f32::consts::TAU * j as f32 / sectors as f32;
            let (sin_p, cos_p) = phi.sin_cos();
            let normal = Vec3::new(sin_t * cos_p, cos_t, sin_t * sin_p);
            let position = normal * radius;
            vertices.push(Vertex3D::new(
                position.to_array(),
                normal.to_array(),
                [j as f32 / sectors as f32, i as f32 / stacks as f32],
                [1.0; 4],
            ));
        }
    }
    let mut indices = Vec::new();
    let row = sectors + 1;
    for i in 0..stacks {
        for j in 0..sectors {
            let a = i * row + j;
            let b = (i + 1) * row + j;
            let c = b + 1;
            let d = a + 1;
            indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }
    (vertices, indices)
}
