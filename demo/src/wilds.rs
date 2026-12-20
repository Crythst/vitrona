//! Stylized "wildlands" meadow inspired by bright, playful ranch/adventure games: a vibrant
//! GPU-driven grass field with lush rounded trees (green, pink blossom and golden canopies).
//!
//! The focus is deliberately only on **grass and trees**: procedural chunky grass tufts with wind,
//! painted ground, stylized sky/clouds, and custom-generated tree meshes (flared tapered trunks +
//! lumpy merged canopy puffs).

use glam::{Mat4, Vec3};
use std::f32::consts::TAU;
use vitrona::{
    Camera, FilterMode, FrameParams, FrameStats, GpuBatch, GpuGrassParams, GpuObject, MeshId,
    Renderer, RendererInfo, TextureFormat, TextureId, TextureOptions, Vertex3D, WrapMode,
};

use crate::grass::{
    build_blade_texture, fbm, hash_u32, periodic_fbm, periodic_noise, put_rgba, smoothstep,
    terrain_height, terrain_normal, value_noise,
};

const TERRAIN_HALF: f32 = 50.0;
const TERRAIN_CELLS: u32 = 112;
const GROUND_TEXTURE_SIZE: u32 = 512;
const GRASS_BLADES: u32 = 131_072;

// ---------------------------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct WildsPreset {
    pub name: &'static str,
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub ambient: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub sky_mid: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub fog_color: [f32; 3],
    pub fog_density: f32,
}

fn srgb_channel(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_channel(rgb[0]),
        srgb_channel(rgb[1]),
        srgb_channel(rgb[2]),
    ]
}

pub fn wilds_presets() -> [WildsPreset; 3] {
    [
        WildsPreset {
            name: "Sunny Wilds",
            sun_dir: [0.42, 0.78, 0.46],
            sun_color: srgb([1.0, 0.95, 0.82]),
            sun_intensity: 1.65,
            ambient: [0.38, 0.48, 0.40],
            sky_horizon: srgb([0.80, 0.94, 1.0]),
            sky_mid: srgb([0.30, 0.66, 0.98]),
            sky_zenith: srgb([0.07, 0.38, 0.92]),
            fog_color: srgb([0.74, 0.90, 1.0]),
            fog_density: 0.007,
        },
        WildsPreset {
            name: "Golden Wilds",
            sun_dir: [0.62, 0.38, 0.42],
            sun_color: srgb([1.0, 0.80, 0.52]),
            sun_intensity: 1.55,
            ambient: [0.44, 0.40, 0.55],
            sky_horizon: srgb([1.0, 0.78, 0.55]),
            sky_mid: srgb([0.90, 0.60, 0.72]),
            sky_zenith: srgb([0.30, 0.34, 0.80]),
            fog_color: srgb([0.95, 0.74, 0.66]),
            fog_density: 0.012,
        },
        WildsPreset {
            name: "Dreamy Dusk",
            sun_dir: [0.66, 0.24, 0.36],
            sun_color: srgb([1.0, 0.56, 0.66]),
            sun_intensity: 1.10,
            ambient: [0.36, 0.34, 0.62],
            sky_horizon: srgb([0.98, 0.55, 0.78]),
            sky_mid: srgb([0.46, 0.34, 0.80]),
            sky_zenith: srgb([0.06, 0.10, 0.42]),
            fog_color: srgb([0.45, 0.34, 0.66]),
            fog_density: 0.015,
        },
    ]
}

// ---------------------------------------------------------------------------------------------
// Procedural textures (painterly / vibrant)
// ---------------------------------------------------------------------------------------------

fn build_ground_texture() -> Vec<u8> {
    let size = GROUND_TEXTURE_SIZE;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    let deep = [44.0, 122.0, 54.0];
    let mid = [84.0, 176.0, 64.0];
    let light = [160.0, 216.0, 90.0];
    let warm = [198.0, 222.0, 104.0];
    for y in 0..size {
        for x in 0..size {
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;
            let broad = periodic_fbm(u, v, 3, 4, 11);
            let tuft = periodic_fbm(u + 0.31, v + 0.17, 12, 4, 47);
            let fine = periodic_fbm(u, v, 48, 3, 73);
            let grain = hash_u32(x * 131 + y * 977 + 3);

            let t1 = smoothstep(0.25, 0.75, tuft * 0.65 + broad * 0.35);
            let mut rgb = [0.0f32; 3];
            for c in 0..3 {
                rgb[c] = deep[c] + (mid[c] - deep[c]) * t1;
            }
            let t2 = smoothstep(0.50, 0.88, tuft * 0.55 + broad * 0.45);
            for c in 0..3 {
                rgb[c] += (light[c] - rgb[c]) * t2 * 0.62;
            }
            let t3 = smoothstep(0.68, 0.95, broad) * 0.36;
            for c in 0..3 {
                rgb[c] += (warm[c] - rgb[c]) * t3;
            }
            let shade = 0.88 + fine * 0.24 + (grain - 0.5) * 0.08;
            put_rgba(
                &mut pixels,
                size,
                x,
                y,
                [rgb[0] * shade, rgb[1] * shade, rgb[2] * shade],
            );
        }
    }
    pixels
}

/// Painterly chunk-leaf canopy texture generated from a three-colour palette.
fn build_leaf_texture(deep: [f32; 3], bright: [f32; 3], sunlit: [f32; 3]) -> Vec<u8> {
    let size = 128u32;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let n = fbm(x as f32 * 0.075, y as f32 * 0.075, 4, 301);
            let clump = value_noise(x as f32 * 0.2, y as f32 * 0.2, 401);
            let cleft = smoothstep(
                0.66,
                0.32,
                fbm(x as f32 * 0.11 + 9.0, y as f32 * 0.11, 3, 507),
            );
            let t = (0.5 + (n - 0.5) * 1.7 + (clump - 0.5) * 0.45).clamp(0.0, 1.0);
            let mut rgb = [0.0f32; 3];
            for c in 0..3 {
                rgb[c] = deep[c] + (bright[c] - deep[c]) * t;
            }
            let hl = smoothstep(0.62, 0.9, t * 0.7 + clump * 0.3);
            for c in 0..3 {
                rgb[c] += (sunlit[c] - rgb[c]) * hl * 0.55;
            }
            let shade = 0.72 + 0.28 * cleft;
            put_rgba(
                &mut pixels,
                size,
                x,
                y,
                [rgb[0] * shade, rgb[1] * shade, rgb[2] * shade],
            );
        }
    }
    pixels
}

fn build_bark_texture() -> Vec<u8> {
    let size = 128u32;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;
            let fibers =
                periodic_noise(u, v * 0.25, 40, 5) * 0.6 + periodic_noise(u, v * 0.5, 20, 9) * 0.4;
            let cracks = smoothstep(0.36, 0.52, periodic_noise(u, v * 0.3, 12, 21));
            let grain = hash_u32(x * 53 + y * 211 + 7);
            let value = (0.58 + fibers * 0.52) * (0.62 + cracks * 0.38) * (0.92 + grain * 0.16);
            let rgb = [176.0 * value, 118.0 * value, 86.0 * value];
            put_rgba(&mut pixels, size, x, y, rgb);
        }
    }
    pixels
}

// ---------------------------------------------------------------------------------------------
// Meshes
// ---------------------------------------------------------------------------------------------

fn build_terrain_mesh() -> (Vec<Vertex3D>, Vec<u32>) {
    let cells = TERRAIN_CELLS;
    let row = cells + 1;
    let mut vertices = Vec::with_capacity((row * row) as usize);
    for iz in 0..=cells {
        for ix in 0..=cells {
            let x = -TERRAIN_HALF + 2.0 * TERRAIN_HALF * ix as f32 / cells as f32;
            let z = -TERRAIN_HALF + 2.0 * TERRAIN_HALF * iz as f32 / cells as f32;
            let y = terrain_height(x, z);
            let normal = terrain_normal(x, z);
            let variation = 0.93 + fbm(x * 0.2, z * 0.2, 2, 131) * 0.12;
            vertices.push(Vertex3D::new(
                [x, y, z],
                normal.to_array(),
                [x * 0.20, z * 0.20],
                [variation, variation, variation, 1.0],
            ));
        }
    }
    let mut indices = Vec::with_capacity((cells * cells * 6) as usize);
    for iz in 0..cells {
        for ix in 0..cells {
            let a = iz * row + ix;
            let b = a + 1;
            let c = a + row;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, d, a, d, b]);
        }
    }
    (vertices, indices)
}

/// Unit tree trunk (y in 0..1): tapered cylinder with a flared, slightly curved base.
fn build_trunk_mesh() -> (Vec<Vertex3D>, Vec<u32>) {
    let sides = 10u32;
    let rings = 8u32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for r in 0..=rings {
        let t = r as f32 / rings as f32;
        let top_r = 0.24;
        let base_r = 0.46;
        let mut radius = top_r + (base_r - top_r) * (1.0 - t).powf(1.4);
        radius += 0.30 * (1.0 - t).powf(6.0); // root flare
        let bend_x = 0.09 * (t * std::f32::consts::PI).sin();
        let bend_z = 0.05 * (t * 5.0).sin() * (1.0 - t);
        for s in 0..=sides {
            let angle = s as f32 / sides as f32 * TAU + t * 0.35;
            let (sin_a, cos_a) = angle.sin_cos();
            let position = [bend_x + cos_a * radius, t, bend_z + sin_a * radius];
            let normal = Vec3::new(cos_a, 0.18, sin_a).normalize();
            vertices.push(Vertex3D::new(
                position,
                normal.to_array(),
                [s as f32 / sides as f32 * 2.0, t * 2.0],
                [1.0; 4],
            ));
        }
    }
    let row = sides + 1;
    for r in 0..rings {
        for s in 0..sides {
            let a = r * row + s;
            let b = a + 1;
            let c = a + row;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    (vertices, indices)
}

/// Unit lumpy tree crown built from merged, displaced sphere puffs (radius ~1.1, y in -0.68..1.3).
/// Vertex colour darkens the lower/inside parts for soft cel-like ambient occlusion.
fn build_canopy_mesh() -> (Vec<Vertex3D>, Vec<u32>) {
    let puffs: [(Vec3, f32); 9] = [
        (Vec3::new(0.0, 0.42, 0.0), 0.62),
        (Vec3::new(0.56, 0.18, 0.16), 0.52),
        (Vec3::new(-0.55, 0.16, -0.10), 0.54),
        (Vec3::new(0.10, 0.16, 0.58), 0.50),
        (Vec3::new(-0.12, 0.12, -0.56), 0.52),
        (Vec3::new(0.05, 0.84, 0.02), 0.44),
        (Vec3::new(0.32, -0.22, 0.30), 0.44),
        (Vec3::new(-0.34, -0.20, 0.12), 0.46),
        (Vec3::new(0.02, -0.12, -0.32), 0.44),
    ];
    let stacks = 9u32;
    let sectors = 14u32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (puff_index, (center, radius)) in puffs.iter().enumerate() {
        let base = vertices.len() as u32;
        let row = sectors + 1;
        let puff_shade = 0.90 + 0.05 * ((puff_index as f32 * 2.3).sin() * 0.5 + 0.5);
        for i in 0..=stacks {
            let theta = std::f32::consts::PI * i as f32 / stacks as f32;
            let (sin_t, cos_t) = theta.sin_cos();
            for j in 0..=sectors {
                let phi = TAU * j as f32 / sectors as f32;
                let (sin_p, cos_p) = phi.sin_cos();
                let dir = Vec3::new(sin_t * cos_p, cos_t, sin_t * sin_p);
                let pi = puff_index as f32;
                // Organic bumps so the puffs read as leafy clumps rather than perfect spheres.
                let bump = 0.08 * (dir.x * 7.0 + pi).sin() * (dir.y * 6.0 + pi * 1.7).sin()
                    + 0.055 * (dir.z * 8.0 + pi * 0.7).sin()
                    + 0.04 * (dir.x * 3.0 - dir.z * 4.0 + pi).cos();
                let position = *center + dir * (*radius * (1.0 + bump));
                let normal = (dir + Vec3::new(0.0, 0.18, 0.0)).normalize();
                // Soft ambient occlusion: darker at the bottom of every puff and of the crown.
                let local = 0.74 + 0.30 * ((dir.y + 1.0) * 0.5);
                let crown = (0.74 + 0.32 * smoothstep(-0.6, 0.9, position.y)).clamp(0.0, 1.2);
                let shade = (local * crown * puff_shade).clamp(0.45, 1.18);
                vertices.push(Vertex3D::new(
                    position.to_array(),
                    normal.to_array(),
                    [j as f32 / sectors as f32, i as f32 / stacks as f32],
                    [shade, shade, shade, 1.0],
                ));
            }
        }
        for i in 0..stacks {
            for j in 0..sectors {
                let a = base + i * row + j;
                let b = a + row;
                let c = b + 1;
                let d = a + 1;
                indices.extend_from_slice(&[a, d, c, a, c, b]);
            }
        }
    }
    (vertices, indices)
}

// ---------------------------------------------------------------------------------------------
// View
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WildsView {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub auto_orbit: bool,
    pub preset_index: usize,
}

impl Default for WildsView {
    fn default() -> Self {
        Self {
            yaw: 0.66,
            pitch: 0.28,
            distance: 17.5,
            target: Vec3::new(0.0, 1.35, 0.0),
            auto_orbit: true,
            preset_index: 0,
        }
    }
}

impl WildsView {
    pub fn reset(&mut self) {
        let preset = self.preset_index;
        let auto = self.auto_orbit;
        *self = Self {
            preset_index: preset,
            auto_orbit: auto,
            ..Self::default()
        };
    }

    pub fn preset(&self) -> WildsPreset {
        let presets = wilds_presets();
        presets[self.preset_index.min(presets.len() - 1)]
    }

    pub fn camera(&self) -> Camera {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let eye = self.target
            + Vec3::new(
                self.distance * cp * sy,
                self.distance * sp,
                self.distance * cp * cy,
            );
        let min_y = terrain_height(eye.x, eye.z) + 0.8;
        let eye = Vec3::new(eye.x, eye.y.max(min_y), eye.z);
        Camera::new(eye, self.target, Vec3::Y)
            .with_fov_y(48f32.to_radians())
            .with_clip(0.05, 300.0)
    }

    pub fn pan(&mut self, forward: f32, right: f32, dt: f32) {
        let (sy, cy) = self.yaw.sin_cos();
        let forward_dir = Vec3::new(-sy, 0.0, -cy);
        let right_dir = Vec3::new(cy, 0.0, -sy);
        self.target += (forward_dir * forward + right_dir * right) * (dt * 6.0);
        self.target.x = self.target.x.clamp(-15.0, 15.0);
        self.target.z = self.target.z.clamp(-15.0, 15.0);
    }

    pub fn orbit_drag(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.006;
        self.pitch = (self.pitch + dy * 0.004).clamp(0.05, 1.25);
    }

    pub fn zoom(&mut self, scroll: f32) {
        self.distance = (self.distance * (-scroll * 0.12).exp()).clamp(4.5, 34.0);
    }
}

// ---------------------------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------------------------

struct Tree {
    x: f32,
    z: f32,
    trunk_h: f32,
    trunk_w: f32,
    crown_scale: f32,
    /// 0 = green canopy, 1 = pink blossom canopy, 2 = golden canopy.
    kind: usize,
}

// (x, z, trunk height, trunk width, crown scale, canopy kind)
const TREES: [(f32, f32, f32, f32, f32, usize); 9] = [
    (3.6, -3.6, 3.0, 0.46, 1.95, 0),
    (-5.8, -4.6, 2.8, 0.42, 1.85, 0),
    (-9.4, 2.8, 2.6, 0.40, 1.75, 0),
    (9.6, -1.6, 2.7, 0.42, 1.72, 0),
    (12.8, -6.2, 2.5, 0.38, 1.65, 0),
    (-2.8, -8.8, 2.9, 0.42, 1.92, 1),
    (9.4, -8.8, 2.6, 0.40, 1.78, 1),
    (-12.2, -8.4, 2.6, 0.40, 1.78, 2),
    (-6.4, 7.4, 2.4, 0.36, 1.60, 2),
];

pub struct WildsScene {
    ground_texture: TextureId,
    blade_texture: TextureId,
    bark_texture: TextureId,
    leaf_green: TextureId,
    leaf_blossom: TextureId,
    leaf_gold: TextureId,
    terrain_mesh: MeshId,
    trunk_mesh: MeshId,
    canopy_mesh: MeshId,
    trees: Vec<Tree>,
    info: RendererInfo,
}

impl WildsScene {
    pub fn new(renderer: &mut Renderer) -> vitrona::Result<Self> {
        let ground_texture = renderer.create_texture(
            GROUND_TEXTURE_SIZE,
            GROUND_TEXTURE_SIZE,
            &build_ground_texture(),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::Repeat,
                generate_mipmaps: true,
            },
        )?;
        let blade_texture = renderer.create_texture(
            64,
            256,
            &build_blade_texture(),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::ClampToEdge,
                generate_mipmaps: true,
            },
        )?;
        let bark_texture = renderer.create_texture(
            128,
            128,
            &build_bark_texture(),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::Repeat,
                generate_mipmaps: true,
            },
        )?;
        let leaf_green = renderer.create_texture(
            128,
            128,
            &build_leaf_texture(
                [46.0, 132.0, 60.0],
                [148.0, 216.0, 88.0],
                [208.0, 240.0, 120.0],
            ),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::ClampToEdge,
                generate_mipmaps: true,
            },
        )?;
        let leaf_blossom = renderer.create_texture(
            128,
            128,
            &build_leaf_texture(
                [186.0, 78.0, 124.0],
                [246.0, 146.0, 184.0],
                [255.0, 222.0, 232.0],
            ),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::ClampToEdge,
                generate_mipmaps: true,
            },
        )?;
        let leaf_gold = renderer.create_texture(
            128,
            128,
            &build_leaf_texture(
                [178.0, 110.0, 38.0],
                [244.0, 190.0, 80.0],
                [255.0, 234.0, 156.0],
            ),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::ClampToEdge,
                generate_mipmaps: true,
            },
        )?;

        let (vertices, indices) = build_terrain_mesh();
        let terrain_mesh = renderer.create_mesh(&vertices, &indices)?;
        let (vertices, indices) = build_trunk_mesh();
        let trunk_mesh = renderer.create_mesh(&vertices, &indices)?;
        let (vertices, indices) = build_canopy_mesh();
        let canopy_mesh = renderer.create_mesh(&vertices, &indices)?;

        let trees = TREES
            .iter()
            .map(|&(x, z, trunk_h, trunk_w, crown_scale, kind)| Tree {
                x,
                z,
                trunk_h,
                trunk_w,
                crown_scale,
                kind,
            })
            .collect();
        let info = renderer.info();
        Ok(Self {
            ground_texture,
            blade_texture,
            bark_texture,
            leaf_green,
            leaf_blossom,
            leaf_gold,
            terrain_mesh,
            trunk_mesh,
            canopy_mesh,
            trees,
            info,
        })
    }

    pub fn frame_params(&self, view: &WildsView, time: f32) -> FrameParams {
        let preset = view.preset();
        let sun = Vec3::from_array(preset.sun_dir).normalize_or_zero();
        FrameParams {
            clear_color: [
                preset.fog_color[0],
                preset.fog_color[1],
                preset.fog_color[2],
                1.0,
            ],
            camera: view.camera(),
            sun_direction: sun,
            sun_color: preset.sun_color,
            sun_intensity: preset.sun_intensity,
            ambient: preset.ambient,
            fog_color: preset.fog_color,
            fog_density: preset.fog_density,
            time,
            sky_enabled: true,
            sky_horizon_color: preset.sky_horizon,
            sky_mid_color: preset.sky_mid,
            sky_zenith_color: preset.sky_zenith,
            exposure: 1.0,
            tone_map: false,
            shadow_center: Vec3::ZERO,
            shadow_extent: 22.0,
            shadows_enabled: true,
        }
    }

    fn tree_top(tree: &Tree) -> (f32, Vec3) {
        let base_y = terrain_height(tree.x, tree.z);
        let top = Vec3::new(
            tree.x,
            base_y + tree.trunk_h * 0.95 + tree.crown_scale * 0.62,
            tree.z,
        );
        (base_y, top)
    }

    pub fn draw_world(&self, renderer: &mut Renderer, time: f32) -> vitrona::Result<()> {
        let mut objects: Vec<GpuObject> = Vec::with_capacity(32);
        let mut batches: Vec<GpuBatch> = Vec::with_capacity(6);

        // Batch 0: terrain.
        let start = objects.len() as u32;
        objects.push(GpuObject::new(Mat4::IDENTITY, Vec3::ZERO, 78.0).specular(0.0));
        batches.push(GpuBatch {
            mesh: self.terrain_mesh,
            texture: Some(self.ground_texture),
            first_object: start,
            object_count: objects.len() as u32 - start,
        });

        // Batch 1: all tree trunks (tapered flared mesh + bark texture).
        let start = objects.len() as u32;
        for (index, tree) in self.trees.iter().enumerate() {
            let base_y = terrain_height(tree.x, tree.z);
            let center = Vec3::new(tree.x, base_y + tree.trunk_h * 0.5, tree.z);
            let model = Mat4::from_translation(Vec3::new(tree.x, base_y - 0.04, tree.z))
                * Mat4::from_rotation_y(index as f32 * 0.83 + 0.3)
                * Mat4::from_scale(Vec3::new(tree.trunk_w, tree.trunk_h * 1.04, tree.trunk_w));
            let radius = (tree.trunk_w * 0.9 + tree.trunk_h * 0.55).max(0.6);
            objects.push(
                GpuObject::new(model, center, radius)
                    .tint([0.94, 0.86, 0.78, 1.0])
                    .specular(0.0),
            );
        }
        batches.push(GpuBatch {
            mesh: self.trunk_mesh,
            texture: Some(self.bark_texture),
            first_object: start,
            object_count: objects.len() as u32 - start,
        });

        // Batches 2..4: canopies grouped by leaf texture (green / blossom / golden).
        let canopy_textures = [self.leaf_green, self.leaf_blossom, self.leaf_gold];
        for (kind, texture) in canopy_textures.iter().enumerate() {
            let start = objects.len() as u32;
            for (index, tree) in self.trees.iter().enumerate() {
                if tree.kind != kind {
                    continue;
                }
                let (_, top) = Self::tree_top(tree);
                let sway = 0.035 * (time * 1.1 + index as f32 * 1.3).sin();
                let center = top + Vec3::new(sway, 0.0, sway * 0.55);
                let model = Mat4::from_translation(center)
                    * Mat4::from_rotation_y(index as f32 * 1.17 + 0.5)
                    * Mat4::from_scale(Vec3::new(
                        tree.crown_scale,
                        tree.crown_scale * 0.95,
                        tree.crown_scale,
                    ));
                let tint = match kind {
                    0 => [0.95, 0.98, 0.88, 1.0],
                    1 => [1.0, 0.95, 0.98, 1.0],
                    _ => [1.0, 0.97, 0.90, 1.0],
                };
                objects.push(
                    GpuObject::new(model, center, tree.crown_scale * 1.22)
                        .tint(tint)
                        .translucency(0.28)
                        .specular(0.04),
                );
            }
            if objects.len() as u32 > start {
                batches.push(GpuBatch {
                    mesh: self.canopy_mesh,
                    texture: Some(*texture),
                    first_object: start,
                    object_count: objects.len() as u32 - start,
                });
            }
        }

        renderer.draw_scene_gpu(
            &objects,
            &batches,
            Some(GpuGrassParams {
                blade_count: GRASS_BLADES,
                radius: 28.0,
                wind: 0.30,
                texture: Some(self.blade_texture),
                stylized: true,
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_gui(
        &self,
        renderer: &mut Renderer,
        view: &WildsView,
        width: f32,
        height: f32,
        fps: f32,
        frame_ms: f32,
        history: &[f32],
        stats: FrameStats,
        offscreen: bool,
    ) -> vitrona::Result<()> {
        let s = (width / 1280.0).min(height / 720.0).clamp(0.62, 1.75);
        let presets = wilds_presets();

        // Top-left info panel.
        let panel_x = 20.0 * s;
        let panel_y = 20.0 * s;
        let panel_w = 390.0 * s;
        let panel_h = 130.0 * s;
        panel(renderer, panel_x, panel_y, panel_w, panel_h, s)?;
        renderer.draw_rect(panel_x, panel_y, panel_w, 4.0 * s, ACCENT_LIME)?;
        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 13.0 * s,
            "VITRONA // WILDLANDS",
            21.0 * s,
            TEXT_WHITE,
        )?;
        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 42.0 * s,
            "GPU-driven grass & trees | stylized meadow",
            11.5 * s,
            TEXT_DIM,
        )?;
        renderer.draw_rect(
            panel_x + 16.0 * s,
            panel_y + 66.0 * s,
            panel_w - 32.0 * s,
            1.0 * s,
            [1.0, 1.0, 1.0, 0.14],
        )?;
        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 78.0 * s,
            &format!(
                "FPS {:5.1}   FRAME {:4.1} ms   {:>4}",
                fps,
                frame_ms,
                if offscreen { "OFF" } else { "WIN" }
            ),
            13.5 * s,
            ACCENT_LIME,
        )?;
        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 101.0 * s,
            &format!(
                "GPU {} indirect | {} objects | max {} tris",
                stats.gpu_indirect_draws, stats.gpu_objects, stats.gpu_triangles
            ),
            12.0 * s,
            TEXT_SOFT,
        )?;

        // Frame-time graph.
        let graph_x = 20.0 * s;
        let graph_y = panel_y + panel_h + 12.0 * s;
        let graph_w = panel_w;
        let graph_h = 84.0 * s;
        panel(renderer, graph_x, graph_y, graph_w, graph_h, s)?;
        renderer.draw_text(
            graph_x + 16.0 * s,
            graph_y + 10.0 * s,
            "FRAME TIME  |  LAST 60 FRAMES (33 ms full scale)",
            11.5 * s,
            TEXT_DIM,
        )?;
        let area_x = graph_x + 16.0 * s;
        let area_y = graph_y + 32.0 * s;
        let area_w = graph_w - 32.0 * s;
        let area_h = graph_h - 46.0 * s;
        renderer.draw_rect(area_x, area_y, area_w, area_h, [0.02, 0.03, 0.05, 0.72])?;
        let guide_y = area_y + area_h * (1.0 - 16.7 / 33.3);
        renderer.draw_rect(area_x, guide_y, area_w, 1.0 * s, [1.0, 1.0, 1.0, 0.18])?;
        let samples = 60usize;
        let gap = 1.0 * s;
        let bar_w = ((area_w - gap * (samples as f32 - 1.0)) / samples as f32).max(1.0);
        for i in 0..samples {
            let ms = history
                .get(history.len().saturating_sub(samples) + i)
                .copied()
                .unwrap_or(16.7);
            let t = (ms / 33.3).clamp(0.02, 1.0);
            let bar_h = area_h * t;
            let bx = area_x + i as f32 * (bar_w + gap);
            let by = area_y + area_h - bar_h;
            let color = if t < 0.55 {
                lerp_color([0.35, 0.88, 0.55, 0.95], [0.45, 0.95, 0.80, 0.95], t / 0.55)
            } else {
                lerp_color(
                    [0.98, 0.80, 0.30, 0.95],
                    [0.97, 0.36, 0.32, 0.95],
                    (t - 0.55) / 0.45,
                )
            };
            renderer.draw_rect(bx, by, bar_w, bar_h, color)?;
        }

        // Top-right renderer info.
        let info_w = 300.0 * s;
        let info_h = 86.0 * s;
        let info_x = width - 20.0 * s - info_w;
        let info_y = 20.0 * s;
        panel(renderer, info_x, info_y, info_w, info_h, s)?;
        renderer.draw_rect(info_x, info_y, 4.0 * s, info_h, ACCENT_PINK)?;
        let gpu = truncate_chars(&self.info.device_name, 34);
        renderer.draw_text(
            info_x + 16.0 * s,
            info_y + 11.0 * s,
            &gpu,
            12.5 * s,
            TEXT_WHITE,
        )?;
        renderer.draw_text(
            info_x + 16.0 * s,
            info_y + 32.0 * s,
            &format!(
                "Vulkan {}  |  {}",
                self.info.api_version, self.info.color_format
            ),
            11.5 * s,
            TEXT_DIM,
        )?;
        renderer.draw_text(
            info_x + 16.0 * s,
            info_y + 50.0 * s,
            &format!(
                "{} x {}  |  {}",
                width as u32,
                height as u32,
                if self.info.offscreen {
                    "offscreen target"
                } else {
                    "swapchain"
                }
            ),
            11.5 * s,
            TEXT_DIM,
        )?;
        renderer.draw_text(
            info_x + 16.0 * s,
            info_y + 67.0 * s,
            &format!(
                "yaw {:5.2}  pitch {:4.2}  dist {:4.1}",
                view.yaw, view.pitch, view.distance
            ),
            11.0 * s,
            TEXT_SOFT,
        )?;

        // Top-centre controls pill.
        let controls = "WASD pan | Drag orbit | Wheel zoom | Space | R reset";
        let controls_size = 11.5 * s;
        let controls_w = renderer.measure_text(controls, controls_size) + 26.0 * s;
        let pill_x = (width - controls_w) * 0.5;
        if pill_x > panel_x + panel_w + 6.0 * s && pill_x + controls_w < info_x - 6.0 * s {
            let pill_y = 20.0 * s;
            renderer.draw_rect(
                pill_x,
                pill_y,
                controls_w,
                28.0 * s,
                [0.04, 0.06, 0.12, 0.62],
            )?;
            renderer.draw_rect(
                pill_x,
                pill_y + 27.0 * s,
                controls_w,
                1.0 * s,
                [1.0, 1.0, 1.0, 0.12],
            )?;
            renderer.draw_text(
                pill_x + 13.0 * s,
                pill_y + 7.0 * s,
                controls,
                controls_size,
                [0.90, 0.93, 0.97, 1.0],
            )?;
        }

        // Bottom mood bar (3 presets).
        let slot_w = 156.0 * s;
        let slot_h = 50.0 * s;
        let gap_slot = 4.0 * s;
        let pad = 10.0 * s;
        let bar_w = 3.0 * slot_w + 2.0 * gap_slot + 2.0 * pad;
        let bar_h = slot_h + 2.0 * pad;
        let bar_x = (width - bar_w) * 0.5;
        let bar_y = height - bar_h - 22.0 * s;
        panel(renderer, bar_x, bar_y, bar_w, bar_h, s)?;
        let selected_index = view.preset_index.min(presets.len() - 1);
        for (i, preset) in presets.iter().enumerate() {
            let sx = bar_x + pad + i as f32 * (slot_w + gap_slot);
            let sy = bar_y + pad;
            let selected = i == selected_index;
            let bg = if selected {
                [0.16, 0.24, 0.18, 0.95]
            } else {
                [0.07, 0.09, 0.14, 0.88]
            };
            renderer.draw_rect(sx, sy, slot_w, slot_h, bg)?;
            if selected {
                renderer.draw_rect(
                    sx - 4.0 * s,
                    sy - 4.0 * s,
                    slot_w + 8.0 * s,
                    slot_h + 8.0 * s,
                    [0.70, 0.95, 0.42, 0.24],
                )?;
                renderer.draw_rect_outline(sx, sy, slot_w, slot_h, 2.5 * s, ACCENT_LIME)?;
            } else {
                renderer.draw_rect_outline(
                    sx,
                    sy,
                    slot_w,
                    slot_h,
                    1.5 * s,
                    [0.4, 0.45, 0.55, 0.65],
                )?;
            }
            let sky = linear_to_srgb3(preset.sky_mid);
            let horizon = linear_to_srgb3(preset.sky_horizon);
            let sun = linear_to_srgb3(preset.sun_color);
            renderer.draw_rect(
                sx + 2.0 * s,
                sy + 2.0 * s,
                (slot_w - 4.0 * s) * 0.5,
                17.0 * s,
                [horizon[0], horizon[1], horizon[2], 1.0],
            )?;
            renderer.draw_rect(
                sx + 2.0 * s + (slot_w - 4.0 * s) * 0.5,
                sy + 2.0 * s,
                (slot_w - 4.0 * s) * 0.5,
                17.0 * s,
                [sky[0], sky[1], sky[2], 1.0],
            )?;
            renderer.draw_rect(
                sx + 2.0 * s,
                sy + 19.0 * s,
                slot_w - 4.0 * s,
                5.0 * s,
                [sun[0], sun[1], sun[2], 1.0],
            )?;
            renderer.draw_text(
                sx + 9.0 * s,
                sy + 29.0 * s,
                &format!("{}  {}", i + 1, preset.name),
                12.5 * s,
                if selected { TEXT_WHITE } else { TEXT_SOFT },
            )?;
        }
        let label = format!("MOOD: {}", presets[selected_index].name.to_uppercase());
        let label_size = 13.0 * s;
        let label_w = renderer.measure_text(&label, label_size);
        let label_box_w = label_w + 26.0 * s;
        let label_box_h = 25.0 * s;
        let label_x = (width - label_box_w) * 0.5;
        let label_y = bar_y - label_box_h - 8.0 * s;
        renderer.draw_rect(
            label_x,
            label_y,
            label_box_w,
            label_box_h,
            [0.04, 0.06, 0.12, 0.68],
        )?;
        renderer.draw_text(
            label_x + 13.0 * s,
            label_y + 4.0 * s,
            &label,
            label_size,
            ACCENT_LIME,
        )?;

        // Watermark.
        let watermark = "vitrona 0.1.0  |  MIT / Apache-2.0  |  Esc quits";
        let wm_size = 11.5 * s;
        let wm_w = renderer.measure_text(watermark, wm_size);
        renderer.draw_text(
            width - 20.0 * s - wm_w,
            height - 20.0 * s,
            watermark,
            wm_size,
            [1.0, 1.0, 1.0, 0.6],
        )?;
        Ok(())
    }
}

const ACCENT_LIME: [f32; 4] = [0.72, 0.96, 0.42, 1.0];
const ACCENT_PINK: [f32; 4] = [0.98, 0.48, 0.72, 1.0];
const TEXT_WHITE: [f32; 4] = [0.97, 0.98, 1.0, 1.0];
const TEXT_SOFT: [f32; 4] = [0.84, 0.88, 0.94, 1.0];
const TEXT_DIM: [f32; 4] = [0.66, 0.72, 0.82, 1.0];

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn linear_to_srgb3(c: [f32; 3]) -> [f32; 3] {
    [
        linear_to_srgb(c[0]),
        linear_to_srgb(c[1]),
        linear_to_srgb(c[2]),
    ]
}

fn panel(renderer: &mut Renderer, x: f32, y: f32, w: f32, h: f32, s: f32) -> vitrona::Result<()> {
    renderer.draw_rect(x + 3.0 * s, y + 4.0 * s, w, h, [0.0, 0.0, 0.0, 0.25])?;
    renderer.draw_rect(x, y, w, h, [0.05, 0.07, 0.11, 0.74])?;
    renderer.draw_rect_outline(x, y, w, h, 1.0 * s, [1.0, 1.0, 1.0, 0.12])?;
    Ok(())
}

fn lerp_color(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(2)).collect();
        out.push_str("..");
        out
    }
}
