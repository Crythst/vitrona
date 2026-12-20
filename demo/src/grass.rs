//! Realistic grass field demo scene: undulating terrain, ~30k animated grass blades, trees,
//! boulders, wild flowers, a procedural sky and directional sun shadows with PCF + ACES tone
//! mapping. Everything is generated procedurally and authored in linear colour space.

use glam::{Mat4, Vec3};
use std::f32::consts::TAU;
use vitrona::{
    sphere_mesh, Camera, FilterMode, FrameParams, FrameStats, GpuBatch, GpuGrassParams, GpuObject,
    MeshId, Renderer, RendererInfo, TextureFormat, TextureId, TextureOptions, Vertex3D, WrapMode,
};

const GROUND_TEXTURE_SIZE: u32 = 512;
const DETAIL_TEXTURE_SIZE: u32 = 128;
const GRASS_BLADES: usize = 131_072;
const TERRAIN_HALF: f32 = 50.0;
const TERRAIN_CELLS: u32 = 112;

// ---------------------------------------------------------------------------------------------
// Lighting presets
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct GrassPreset {
    pub name: &'static str,
    pub sun_direction: [f32; 3],
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub ambient: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub sky_mid: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub exposure: f32,
}

pub const GRASS_PRESETS: [GrassPreset; 4] = [
    GrassPreset {
        name: "Golden Hour",
        sun_direction: [0.62, 0.42, 0.38],
        sun_color: [1.0, 0.78, 0.52],
        sun_intensity: 3.6,
        ambient: [0.17, 0.22, 0.33],
        sky_horizon: [0.95, 0.48, 0.24],
        sky_mid: [0.22, 0.36, 0.66],
        sky_zenith: [0.025, 0.095, 0.42],
        fog_color: [0.34, 0.34, 0.40],
        fog_density: 0.014,
        exposure: 0.82,
    },
    GrassPreset {
        name: "Noon",
        sun_direction: [0.35, 0.85, 0.30],
        sun_color: [1.0, 0.96, 0.88],
        sun_intensity: 3.3,
        ambient: [0.23, 0.29, 0.39],
        sky_horizon: [0.62, 0.76, 0.92],
        sky_mid: [0.30, 0.52, 0.88],
        sky_zenith: [0.04, 0.15, 0.55],
        fog_color: [0.52, 0.64, 0.80],
        fog_density: 0.012,
        exposure: 0.72,
    },
    GrassPreset {
        name: "Overcast",
        sun_direction: [0.25, 0.90, 0.35],
        sun_color: [0.88, 0.90, 0.94],
        sun_intensity: 0.9,
        ambient: [0.42, 0.46, 0.52],
        sky_horizon: [0.58, 0.60, 0.63],
        sky_mid: [0.46, 0.49, 0.53],
        sky_zenith: [0.32, 0.35, 0.40],
        fog_color: [0.50, 0.52, 0.55],
        fog_density: 0.020,
        exposure: 0.90,
    },
    GrassPreset {
        name: "Sunset",
        sun_direction: [0.80, 0.24, 0.30],
        sun_color: [1.0, 0.42, 0.18],
        sun_intensity: 4.0,
        ambient: [0.15, 0.16, 0.28],
        sky_horizon: [1.0, 0.36, 0.14],
        sky_mid: [0.38, 0.24, 0.42],
        sky_zenith: [0.035, 0.05, 0.22],
        fog_color: [0.36, 0.24, 0.28],
        fog_density: 0.016,
        exposure: 0.85,
    },
];

// ---------------------------------------------------------------------------------------------
// Deterministic noise helpers
// ---------------------------------------------------------------------------------------------

pub(crate) fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn hash2(x: i32, y: i32, seed: i32) -> f32 {
    let h = (x as u32).wrapping_mul(374_761_393)
        ^ (y as u32).wrapping_mul(668_265_263)
        ^ (seed as u32).wrapping_mul(2_246_822_519);
    hash_u32(h)
}

pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn value_noise(x: f32, y: f32, seed: i32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(xi, yi, seed);
    let b = hash2(xi + 1, yi, seed);
    let c = hash2(xi, yi + 1, seed);
    let d = hash2(xi + 1, yi + 1, seed);
    let top = a + (b - a) * ux;
    let bottom = c + (d - c) * ux;
    top + (bottom - top) * uy
}

/// Tileable value noise with integer `period` cells over the unit square.
pub(crate) fn periodic_noise(u: f32, v: f32, period: i32, seed: i32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let wrap = |n: i32| n.rem_euclid(period);
    let a = hash2(wrap(xi), wrap(yi), seed);
    let b = hash2(wrap(xi + 1), wrap(yi), seed);
    let c = hash2(wrap(xi), wrap(yi + 1), seed);
    let d = hash2(wrap(xi + 1), wrap(yi + 1), seed);
    let top = a + (b - a) * ux;
    let bottom = c + (d - c) * ux;
    top + (bottom - top) * uy
}

/// Periodic fbm over the unit square (returns roughly 0..1).
pub(crate) fn periodic_fbm(u: f32, v: f32, base_period: i32, octaves: u32, seed: i32) -> f32 {
    let mut sum = 0.0;
    let mut amplitude = 0.5;
    let mut total = 0.0;
    for octave in 0..octaves {
        sum += amplitude * periodic_noise(u, v, base_period << octave, seed + octave as i32 * 17);
        total += amplitude;
        amplitude *= 0.5;
    }
    sum / total
}

/// Non-periodic fbm used for geometry variation.
pub(crate) fn fbm(x: f32, y: f32, octaves: u32, seed: i32) -> f32 {
    let mut sum = 0.0;
    let mut amplitude = 0.5;
    let mut frequency = 1.0;
    let mut total = 0.0;
    for octave in 0..octaves {
        sum += amplitude * value_noise(x * frequency, y * frequency, seed + octave as i32 * 31);
        total += amplitude;
        amplitude *= 0.5;
        frequency *= 2.03;
    }
    sum / total
}

// ---------------------------------------------------------------------------------------------
// Terrain
// ---------------------------------------------------------------------------------------------

/// Smooth meadow height field (metres).
pub(crate) fn terrain_height(x: f32, z: f32) -> f32 {
    let rolling = 0.65 * (x * 0.16).sin() * (z * 0.13).cos()
        + 0.32 * (x * 0.31 + 1.3).sin() * (z * 0.27 - 0.7).cos();
    let bumps = 0.10 * (x * 0.72 - z * 0.55).sin() + 0.06 * (x * 1.15 + z * 0.93).cos();
    let detail = (fbm(x * 0.9, z * 0.9, 3, 91) - 0.5) * 0.22;
    rolling + bumps + detail
}

pub(crate) fn terrain_normal(x: f32, z: f32) -> Vec3 {
    let eps = 0.12;
    let dx = terrain_height(x + eps, z) - terrain_height(x - eps, z);
    let dz = terrain_height(x, z + eps) - terrain_height(x, z - eps);
    Vec3::new(-dx, 2.0 * eps, -dz).normalize()
}

// ---------------------------------------------------------------------------------------------
// Procedural textures
// ---------------------------------------------------------------------------------------------

pub(crate) fn to_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0) as u8
}

pub(crate) fn put_rgba(pixels: &mut [u8], size: u32, x: u32, y: u32, rgb: [f32; 3]) {
    let i = ((y * size + x) * 4) as usize;
    pixels[i] = to_u8(rgb[0]);
    pixels[i + 1] = to_u8(rgb[1]);
    pixels[i + 2] = to_u8(rgb[2]);
    pixels[i + 3] = 255;
}

/// Tileable top-down meadow ground albedo: dark humus soil, moss/lush grass patches, dry straw
/// and scattered thatch fibres. (sRGB bytes, 512x512)
fn build_ground_texture() -> Vec<u8> {
    let size = GROUND_TEXTURE_SIZE;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    let soil = [44.0, 35.0, 26.0];
    let moss = [44.0, 68.0, 30.0];
    let lush = [58.0, 88.0, 36.0];
    let straw = [122.0, 106.0, 64.0];
    for y in 0..size {
        for x in 0..size {
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;
            let broad = periodic_fbm(u, v, 3, 4, 11);
            let tuft = periodic_fbm(u + 0.31, v + 0.17, 10, 4, 47);
            let fine = periodic_fbm(u, v, 64, 3, 73);
            let fibers = periodic_noise(u, v, 160, 137) * 0.6 + periodic_noise(u, v, 96, 173) * 0.4;
            let grain = hash_u32(x * 131 + y * 977 + 3);

            let green = smoothstep(0.26, 0.60, broad * 0.60 + tuft * 0.40);
            let mut rgb = [0.0f32; 3];
            for c in 0..3 {
                rgb[c] = soil[c] + (moss[c] - soil[c]) * green;
            }
            let lush_mix = smoothstep(0.42, 0.82, tuft) * green;
            for c in 0..3 {
                rgb[c] += (lush[c] - rgb[c]) * lush_mix * 0.75;
            }
            let dry_mix = (smoothstep(0.62, 0.88, broad) * 0.55
                + smoothstep(0.70, 0.95, tuft) * 0.25)
                * (0.35 + 0.65 * green);
            for c in 0..3 {
                rgb[c] += (straw[c] - rgb[c]) * dry_mix * 0.55;
            }
            let shade = 0.66 + fine * 0.46 + (grain - 0.5) * 0.22;
            rgb = [rgb[0] * shade, rgb[1] * shade, rgb[2] * shade];
            if fibers > 0.80 {
                let t = smoothstep(0.80, 0.95, fibers) * 0.35;
                rgb[0] += 30.0 * t;
                rgb[1] += 26.0 * t;
                rgb[2] += 12.0 * t;
            }
            if green < 0.35 && grain > 0.965 {
                rgb = [132.0, 126.0, 116.0];
            }
            put_rgba(&mut pixels, size, x, y, rgb);
        }
    }
    pixels
}

/// Grayscale detail texture for a single grass blade (u across the blade, v root -> tip):
/// a lighter central vein, fine longitudinal striations, slightly darker edges and subtle grain.
/// Multiplied with the per-blade vertex colour in the shader.
pub(crate) fn build_blade_texture() -> Vec<u8> {
    let width = 64u32;
    let height = 256u32;
    let mut pixels = vec![0u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let v = (y as f32 + 0.5) / height as f32;
            let vein = (-((u - 0.5) / 0.085).powi(2)).exp() * 0.13;
            let edge = smoothstep(0.0, 0.20, u) * smoothstep(0.0, 0.20, 1.0 - u);
            let edge_shade = 0.82 + 0.18 * edge;
            let stripes = ((u * 38.0 + 0.6 * (v * 9.0).sin()).sin() * 0.5 + 0.5) * 0.05;
            let grain = (hash_u32(x * 977 + y * 131 + 17) - 0.5) * 0.07;
            let tip_bleach = 1.0 - 0.10 * (1.0 - v);
            let g = (0.86 + vein + stripes + grain) * edge_shade * tip_bleach;
            let i = ((y * width + x) * 4) as usize;
            let value = to_u8(g * 255.0);
            pixels[i] = value;
            pixels[i + 1] = value;
            pixels[i + 2] = value;
            pixels[i + 3] = 255;
        }
    }
    pixels
}

/// Tileable bark texture with vertical fibres.
fn build_bark_texture() -> Vec<u8> {
    let size = DETAIL_TEXTURE_SIZE;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;
            // Stretch along v (trunk direction) for fibrous bark.
            let fibers =
                periodic_noise(u, v * 0.25, 48, 5) * 0.6 + periodic_noise(u, v * 0.5, 24, 9) * 0.4;
            let cracks = smoothstep(0.36, 0.5, periodic_noise(u, v * 0.3, 16, 21));
            let grain = hash_u32(x * 53 + y * 211 + 7);
            let value = (0.45 + fibers * 0.65) * (0.55 + cracks * 0.45) * (0.9 + grain * 0.2);
            let rgb = [118.0 * value, 84.0 * value, 56.0 * value];
            put_rgba(&mut pixels, size, x, y, rgb);
        }
    }
    pixels
}

/// Mottled leaf texture (clamp wrapping on sphere canopies).
fn build_leaf_texture() -> Vec<u8> {
    let size = DETAIL_TEXTURE_SIZE;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let n = fbm(x as f32 * 0.09, y as f32 * 0.09, 4, 301);
            let fine = value_noise(x as f32 * 0.45, y as f32 * 0.45, 401);
            let hole = smoothstep(
                0.62,
                0.30,
                fbm(x as f32 * 0.13 + 9.0, y as f32 * 0.13, 3, 507),
            );
            let value = (0.48 + n * 0.75) * (0.8 + fine * 0.35) * (0.35 + hole * 0.65);
            let rgb = [
                56.0 * value + 8.0 * n,
                112.0 * value + 12.0 * n,
                40.0 * value,
            ];
            put_rgba(&mut pixels, size, x, y, rgb);
        }
    }
    pixels
}

/// Grey stone texture with cracks and mossy patches.
fn build_rock_texture() -> Vec<u8> {
    let size = DETAIL_TEXTURE_SIZE;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let base = fbm(x as f32 * 0.06, y as f32 * 0.06, 4, 601);
            let fine = fbm(x as f32 * 0.25, y as f32 * 0.25, 3, 701);
            let grain = value_noise(x as f32 * 0.8, y as f32 * 0.8, 801);
            let crack = smoothstep(
                0.57,
                0.60,
                value_noise(x as f32 * 0.07, y as f32 * 0.12, 901),
            );
            let moss = smoothstep(
                0.58,
                0.78,
                fbm(x as f32 * 0.05 + 3.0, y as f32 * 0.05, 3, 951),
            );
            let value =
                (0.55 + base * 0.5 + fine * 0.25) * (0.88 + grain * 0.22) * (0.62 + crack * 0.38);
            let mut rgb = [128.0 * value, 126.0 * value, 122.0 * value];
            rgb[1] += moss * 22.0;
            rgb[0] -= moss * 12.0;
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
            let variation = 0.86 + fbm(x * 0.22, z * 0.22, 2, 131) * 0.24;
            // One texture tile every ~4 metres.
            vertices.push(Vertex3D::new(
                [x, y, z],
                normal.to_array(),
                [x * 0.28, z * 0.28],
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

pub(crate) struct BladeRng(pub(crate) u32);

impl BladeRng {
    pub(crate) fn next(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        (x & 0x00ff_ffff) as f32 / 16_777_216.0
    }
}

// ---------------------------------------------------------------------------------------------
// View state
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct GrassView {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub auto_orbit: bool,
    pub preset_index: usize,
}

impl Default for GrassView {
    fn default() -> Self {
        Self {
            yaw: 0.62,
            pitch: 0.20,
            distance: 9.2,
            target: Vec3::new(0.0, 0.68, 0.0),
            auto_orbit: true,
            preset_index: 0, // Golden Hour
        }
    }
}

impl GrassView {
    pub fn reset(&mut self) {
        let preset = self.preset_index;
        let auto = self.auto_orbit;
        *self = Self {
            preset_index: preset,
            auto_orbit: auto,
            ..Self::default()
        };
    }

    pub fn preset(&self) -> &'static GrassPreset {
        &GRASS_PRESETS[self.preset_index.min(GRASS_PRESETS.len() - 1)]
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
        // Keep the camera above the local terrain.
        let min_y = terrain_height(eye.x, eye.z) + 0.35;
        let eye = Vec3::new(eye.x, eye.y.max(min_y), eye.z);
        Camera::new(eye, self.target, Vec3::Y)
            .with_fov_y(46f32.to_radians())
            .with_clip(0.05, 300.0)
    }

    pub fn pan(&mut self, forward: f32, right: f32, dt: f32) {
        let (sy, cy) = self.yaw.sin_cos();
        let forward_dir = Vec3::new(-sy, 0.0, -cy);
        let right_dir = Vec3::new(cy, 0.0, -sy);
        self.target += (forward_dir * forward + right_dir * right) * (dt * 5.0);
        self.target.x = self.target.x.clamp(-12.0, 12.0);
        self.target.z = self.target.z.clamp(-12.0, 12.0);
    }

    pub fn orbit_drag(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.006;
        self.pitch = (self.pitch + dy * 0.004).clamp(0.05, 1.2);
    }

    pub fn zoom(&mut self, scroll: f32) {
        self.distance = (self.distance * (-scroll * 0.12).exp()).clamp(3.5, 28.0);
    }
}

// ---------------------------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------------------------

struct Tree {
    x: f32,
    z: f32,
    trunk_height: f32,
    trunk_width: f32,
    blobs: Vec<(Vec3, f32)>, // (offset from trunk top, radius scale)
}

pub struct GrassScene {
    ground_texture: TextureId,
    grass_texture: TextureId,
    bark_texture: TextureId,
    leaf_texture: TextureId,
    rock_texture: TextureId,
    terrain_mesh: MeshId,
    rock_mesh: MeshId,
    flower_mesh: MeshId,
    trees: Vec<Tree>,
    rocks: Vec<(Vec3, Vec3)>, // (position, scale)
    flowers: Vec<(Vec3, f32, [f32; 4])>,
    pub info: RendererInfo,
}

impl GrassScene {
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
        let grass_texture = renderer.create_texture(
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
            DETAIL_TEXTURE_SIZE,
            DETAIL_TEXTURE_SIZE,
            &build_bark_texture(),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::Repeat,
                generate_mipmaps: true,
            },
        )?;
        let leaf_texture = renderer.create_texture(
            DETAIL_TEXTURE_SIZE,
            DETAIL_TEXTURE_SIZE,
            &build_leaf_texture(),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::ClampToEdge,
                generate_mipmaps: true,
            },
        )?;
        let rock_texture = renderer.create_texture(
            DETAIL_TEXTURE_SIZE,
            DETAIL_TEXTURE_SIZE,
            &build_rock_texture(),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::ClampToEdge,
                generate_mipmaps: true,
            },
        )?;

        let (vertices, indices) = build_terrain_mesh();
        let terrain_mesh = renderer.create_mesh(&vertices, &indices)?;
        let (vertices, indices) = sphere_mesh(12, 16);
        let rock_mesh = renderer.create_mesh(&vertices, &indices)?;
        let (vertices, indices) = sphere_mesh(5, 7);
        let flower_mesh = renderer.create_mesh(&vertices, &indices)?;

        let trees = vec![
            Tree {
                x: 4.2,
                z: -1.8,
                trunk_height: 3.3,
                trunk_width: 0.38,
                blobs: vec![
                    (Vec3::new(0.0, 0.40, 0.0), 1.95),
                    (Vec3::new(-0.95, 0.05, 0.20), 1.30),
                    (Vec3::new(0.90, 0.08, -0.30), 1.38),
                    (Vec3::new(0.12, -0.08, 0.92), 1.22),
                    (Vec3::new(-0.20, 0.20, -0.88), 1.26),
                    (Vec3::new(0.30, 1.05, 0.12), 1.18),
                ],
            },
            Tree {
                x: -6.2,
                z: -4.6,
                trunk_height: 2.7,
                trunk_width: 0.32,
                blobs: vec![
                    (Vec3::new(0.0, 0.40, 0.0), 1.85),
                    (Vec3::new(-0.85, 0.05, 0.20), 1.25),
                    (Vec3::new(0.80, 0.05, -0.25), 1.30),
                    (Vec3::new(0.05, 1.05, 0.10), 1.10),
                ],
            },
            Tree {
                x: -9.8,
                z: -9.2,
                trunk_height: 2.4,
                trunk_width: 0.30,
                blobs: vec![
                    (Vec3::new(0.0, 0.36, 0.0), 1.70),
                    (Vec3::new(-0.78, 0.04, 0.18), 1.15),
                    (Vec3::new(0.74, 0.05, -0.22), 1.20),
                    (Vec3::new(0.04, 0.95, 0.10), 1.02),
                ],
            },
        ];

        let rocks = vec![
            (Vec3::new(-2.7, 0.0, 2.3), Vec3::new(1.25, 0.85, 1.0)),
            (Vec3::new(5.2, 0.0, -2.4), Vec3::new(1.5, 0.95, 1.2)),
            (Vec3::new(-5.0, 0.0, -1.2), Vec3::new(0.8, 0.55, 0.7)),
            (Vec3::new(1.6, 0.0, -4.8), Vec3::new(0.9, 0.6, 0.8)),
            (Vec3::new(7.0, 0.0, 3.2), Vec3::new(1.1, 0.7, 0.9)),
            (Vec3::new(-8.6, 0.0, 5.4), Vec3::new(1.0, 0.65, 0.85)),
            (Vec3::new(6.8, 0.0, 8.4), Vec3::new(1.2, 0.75, 1.0)),
            (Vec3::new(-3.8, 0.0, -11.5), Vec3::new(1.3, 0.8, 1.1)),
        ];

        // Wild flowers scattered through the grass.
        let flower_colors: [[f32; 4]; 4] = [
            [0.95, 0.80, 0.22, 1.0], // buttercup yellow
            [0.90, 0.88, 0.82, 1.0], // white
            [0.55, 0.36, 0.92, 1.0], // violet
            [0.95, 0.42, 0.30, 1.0], // poppy red
        ];
        let mut flowers = Vec::new();
        let mut rng = BladeRng(0x9e37_79b9);
        for i in 0..90 {
            let radius = 1.0 + rng.next().sqrt() * 15.0;
            let angle = rng.next() * TAU;
            let x = radius * angle.cos();
            let z = radius * angle.sin();
            let y = terrain_height(x, z) + 0.26 + rng.next() * 0.16;
            let color = flower_colors[i % flower_colors.len()];
            flowers.push((Vec3::new(x, y, z), 0.045 + rng.next() * 0.025, color));
        }

        let info = renderer.info();
        Ok(Self {
            ground_texture,
            grass_texture,
            bark_texture,
            leaf_texture,
            rock_texture,
            terrain_mesh,
            rock_mesh,
            flower_mesh,
            trees,
            rocks,
            flowers,
            info,
        })
    }

    pub fn frame_params(&self, view: &GrassView, time: f32) -> FrameParams {
        let preset = view.preset();
        let sun = Vec3::from_array(preset.sun_direction).normalize_or_zero();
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
            exposure: preset.exposure,
            tone_map: true,
            shadow_center: Vec3::ZERO,
            shadow_extent: 19.0,
            shadows_enabled: true,
        }
    }

    pub fn draw_world(&self, renderer: &mut Renderer, time: f32) -> vitrona::Result<()> {
        // The whole scene is submitted as one GPU-driven command: compute culls every object and
        // generates/culls the grass, then the CPU records one indirect draw per batch + grass.
        let mut objects: Vec<GpuObject> = Vec::with_capacity(120);
        let mut batches: Vec<GpuBatch> = Vec::with_capacity(5);

        // Batch 1: terrain.
        let first = objects.len() as u32;
        objects.push(GpuObject::new(Mat4::IDENTITY, Vec3::ZERO, 72.0).specular(0.015));
        batches.push(GpuBatch {
            mesh: self.terrain_mesh,
            texture: Some(self.ground_texture),
            first_object: first,
            object_count: 1,
        });

        // Batch 2: tree trunks.
        let trunk_first = objects.len() as u32;
        for (tree_index, tree) in self.trees.iter().enumerate() {
            let base_y = terrain_height(tree.x, tree.z);
            let trunk_center = Vec3::new(tree.x, base_y + tree.trunk_height * 0.5 - 0.05, tree.z);
            let model = Mat4::from_translation(trunk_center)
                * Mat4::from_rotation_y(tree_index as f32 * 0.7)
                * Mat4::from_scale(Vec3::new(
                    tree.trunk_width,
                    tree.trunk_height,
                    tree.trunk_width,
                ));
            let radius = (tree.trunk_width * 0.5 + tree.trunk_height * 0.5) * 1.05;
            objects.push(
                GpuObject::new(model, trunk_center, radius)
                    .tint([0.72, 0.66, 0.60, 1.0])
                    .specular(0.03),
            );
        }
        batches.push(GpuBatch {
            mesh: MeshId::CUBE,
            texture: Some(self.bark_texture),
            first_object: trunk_first,
            object_count: objects.len() as u32 - trunk_first,
        });

        // Batch 3: leaf canopy blobs (with a subtle CPU-side sway).
        let canopy_first = objects.len() as u32;
        for (tree_index, tree) in self.trees.iter().enumerate() {
            let base_y = terrain_height(tree.x, tree.z);
            let top = Vec3::new(tree.x, base_y + tree.trunk_height * 0.94, tree.z);
            for (blob_index, (offset, radius_scale)) in tree.blobs.iter().enumerate() {
                let sway = 0.015 * (time * 1.4 + blob_index as f32 + tree_index as f32).sin();
                let center = top + *offset + Vec3::new(sway, 0.0, sway * 0.6);
                let model = Mat4::from_translation(center)
                    * Mat4::from_rotation_y(tree_index as f32 * 1.1 + blob_index as f32 * 0.8)
                    * Mat4::from_scale(Vec3::new(
                        radius_scale * 1.08,
                        radius_scale * 0.86,
                        *radius_scale,
                    ));
                let shade = 0.82 + 0.18 * ((blob_index as f32 * 1.7).sin() * 0.5 + 0.5);
                objects.push(
                    GpuObject::new(model, center, radius_scale * 1.25)
                        .tint([0.62 * shade, 0.72 * shade, 0.50 * shade, 1.0])
                        .translucency(0.55)
                        .specular(0.04),
                );
            }
        }
        batches.push(GpuBatch {
            mesh: self.rock_mesh,
            texture: Some(self.leaf_texture),
            first_object: canopy_first,
            object_count: objects.len() as u32 - canopy_first,
        });

        // Batch 4: boulders.
        let rock_first = objects.len() as u32;
        for (index, (position, scale)) in self.rocks.iter().enumerate() {
            let ground = terrain_height(position.x, position.z);
            let center = Vec3::new(position.x, ground + scale.y * 0.32, position.z);
            let model = Mat4::from_translation(center)
                * Mat4::from_rotation_y(index as f32 * 0.9 + 0.4)
                * Mat4::from_scale(*scale * 1.2);
            let radius = scale.length() * 0.5 * 1.2 * 1.05;
            objects.push(
                GpuObject::new(model, center, radius)
                    .tint([0.74, 0.72, 0.68, 1.0])
                    .specular(0.06),
            );
        }
        batches.push(GpuBatch {
            mesh: self.rock_mesh,
            texture: Some(self.rock_texture),
            first_object: rock_first,
            object_count: objects.len() as u32 - rock_first,
        });

        // Batch 5: wild flowers (lit, no shadow casting).
        let flower_first = objects.len() as u32;
        for (position, size, color) in &self.flowers {
            let model = Mat4::from_translation(*position) * Mat4::from_scale(Vec3::splat(*size));
            objects.push(
                GpuObject::new(model, *position, size * 0.7 + 0.02)
                    .tint(*color)
                    .specular(0.0)
                    .no_shadow_cast(),
            );
        }
        batches.push(GpuBatch {
            mesh: self.flower_mesh,
            texture: None,
            first_object: flower_first,
            object_count: objects.len() as u32 - flower_first,
        });

        renderer.draw_scene_gpu(
            &objects,
            &batches,
            Some(GpuGrassParams {
                blade_count: GRASS_BLADES as u32,
                radius: 30.0,
                wind: 0.26,
                texture: Some(self.grass_texture),
                stylized: false,
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_gui(
        &self,
        renderer: &mut Renderer,
        view: &GrassView,
        width: f32,
        height: f32,
        fps: f32,
        frame_ms: f32,
        history: &[f32],
        stats: FrameStats,
        offscreen: bool,
    ) -> vitrona::Result<()> {
        let s = (width / 1280.0).min(height / 720.0).clamp(0.62, 1.75);

        // ---------------------------------------------------------------- top-left info panel
        let panel_x = 20.0 * s;
        let panel_y = 20.0 * s;
        let panel_w = 420.0 * s;
        let panel_h = 140.0 * s;
        panel(renderer, panel_x, panel_y, panel_w, panel_h, s)?;
        renderer.draw_rect(panel_x, panel_y, panel_w, 4.0 * s, ACCENT_GREEN)?;

        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 13.0 * s,
            "VITRONA // MEADOW",
            21.0 * s,
            TEXT_WHITE,
        )?;
        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 42.0 * s,
            "GPU-driven compute grass | PCF sun shadows | ACES",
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
            ACCENT_GREEN,
        )?;
        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 101.0 * s,
            &format!(
                "GPU {} indirect | {} objects | max {} tris",
                stats.gpu_indirect_draws, stats.gpu_objects, stats.gpu_triangles
            ),
            12.5 * s,
            TEXT_SOFT,
        )?;
        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 118.0 * s,
            &format!(
                "TOTAL DRAWS {}  (3D {} + GPU {} + 2D {})",
                stats.total_draw_calls(),
                stats.draw_calls_3d,
                stats.gpu_indirect_draws,
                stats.draw_calls_2d
            ),
            11.0 * s,
            TEXT_DIM,
        )?;

        // ---------------------------------------------------------------- frame-time graph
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
        renderer.draw_rect(area_x, area_y, area_w, area_h, [0.02, 0.03, 0.05, 0.75])?;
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
                lerp_color([0.24, 0.82, 0.55, 0.95], [0.35, 0.88, 0.95, 0.95], t / 0.55)
            } else {
                lerp_color(
                    [0.95, 0.78, 0.30, 0.95],
                    [0.95, 0.32, 0.30, 0.95],
                    (t - 0.55) / 0.45,
                )
            };
            renderer.draw_rect(bx, by, bar_w, bar_h, color)?;
        }

        // ---------------------------------------------------------------- top-right renderer info
        let info_w = 300.0 * s;
        let info_h = 86.0 * s;
        let info_x = width - 20.0 * s - info_w;
        let info_y = 20.0 * s;
        panel(renderer, info_x, info_y, info_w, info_h, s)?;
        renderer.draw_rect(info_x, info_y, 4.0 * s, info_h, ACCENT_AMBER)?;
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

        // ---------------------------------------------------------------- top-center controls pill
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
                [0.04, 0.05, 0.08, 0.62],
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
                [0.86, 0.89, 0.94, 1.0],
            )?;
        }

        // ---------------------------------------------------------------- lighting preset bar
        let slot_w = 132.0 * s;
        let slot_h = 50.0 * s;
        let gap_slot = 4.0 * s;
        let pad = 10.0 * s;
        let bar_w = 4.0 * slot_w + 3.0 * gap_slot + 2.0 * pad;
        let bar_h = slot_h + 2.0 * pad;
        let bar_x = (width - bar_w) * 0.5;
        let bar_y = height - bar_h - 22.0 * s;
        panel(renderer, bar_x, bar_y, bar_w, bar_h, s)?;

        for (i, preset) in GRASS_PRESETS.iter().enumerate() {
            let sx = bar_x + pad + i as f32 * (slot_w + gap_slot);
            let sy = bar_y + pad;
            let selected = i == view.preset_index;
            let bg = if selected {
                [0.14, 0.20, 0.16, 0.95]
            } else {
                [0.07, 0.08, 0.10, 0.88]
            };
            renderer.draw_rect(sx, sy, slot_w, slot_h, bg)?;
            if selected {
                renderer.draw_rect(
                    sx - 4.0 * s,
                    sy - 4.0 * s,
                    slot_w + 8.0 * s,
                    slot_h + 8.0 * s,
                    [0.55, 0.85, 0.42, 0.22],
                )?;
                renderer.draw_rect_outline(sx, sy, slot_w, slot_h, 2.5 * s, ACCENT_GREEN)?;
            } else {
                renderer.draw_rect_outline(
                    sx,
                    sy,
                    slot_w,
                    slot_h,
                    1.5 * s,
                    [0.4, 0.43, 0.50, 0.65],
                )?;
            }
            let sky = linear_to_srgb3(preset.sky_horizon);
            let sun = linear_to_srgb3(preset.sun_color);
            renderer.draw_rect(
                sx + 2.0 * s,
                sy + 2.0 * s,
                slot_w - 4.0 * s,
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
                11.5 * s,
                if selected { TEXT_WHITE } else { TEXT_SOFT },
            )?;
        }

        let preset = view.preset();
        let label = format!("LIGHTING: {}", preset.name.to_uppercase());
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
            [0.04, 0.05, 0.08, 0.68],
        )?;
        renderer.draw_text(
            label_x + 13.0 * s,
            label_y + 4.0 * s,
            &label,
            label_size,
            ACCENT_GREEN,
        )?;

        // ---------------------------------------------------------------- watermark
        let watermark = "vitrona 0.1.0  |  MIT / Apache-2.0  |  Esc quits";
        let wm_size = 11.5 * s;
        let wm_w = renderer.measure_text(watermark, wm_size);
        renderer.draw_text(
            width - 20.0 * s - wm_w,
            height - 20.0 * s,
            watermark,
            wm_size,
            [1.0, 1.0, 1.0, 0.55],
        )?;

        Ok(())
    }
}

const ACCENT_GREEN: [f32; 4] = [0.64, 0.90, 0.50, 1.0];
const ACCENT_AMBER: [f32; 4] = [0.98, 0.70, 0.28, 1.0];
const TEXT_WHITE: [f32; 4] = [0.96, 0.97, 0.99, 1.0];
const TEXT_SOFT: [f32; 4] = [0.80, 0.84, 0.91, 1.0];
const TEXT_DIM: [f32; 4] = [0.58, 0.64, 0.74, 1.0];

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
    renderer.draw_rect(x + 3.0 * s, y + 4.0 * s, w, h, [0.0, 0.0, 0.0, 0.28])?;
    renderer.draw_rect(x, y, w, h, [0.045, 0.055, 0.075, 0.74])?;
    renderer.draw_rect_outline(x, y, w, h, 1.0 * s, [1.0, 1.0, 1.0, 0.10])?;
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
