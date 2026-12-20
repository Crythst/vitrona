//! Demo scene: a generic 3D showcase (grid floor, torus rings, rotating core, pillars, orbiting
//! spheres and sparks) plus a 2D HUD and lighting preset bar.
//!
//! Everything is generated procedurally so the demo has no asset dependencies beyond the font
//! bundled with the renderer. It intentionally avoids any voxel/block-game styling: Vitrona is a
//! general-purpose 2D/3D renderer.

use glam::{Mat4, Vec3};
use std::f32::consts::{PI, TAU};
use vitrona::{
    sphere_mesh, Camera, FilterMode, FrameParams, FrameStats, MeshDraw, MeshId, Renderer,
    RendererInfo, TextureFormat, TextureId, TextureOptions, Vertex3D, WrapMode,
};

const ATLAS_SIZE: u32 = 64;
const LOGO_SIZE: u32 = 48;

// ---------------------------------------------------------------------------------------------
// Lighting presets
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct LightingPreset {
    pub name: &'static str,
    pub clear_color: [f32; 4],
    pub sun_direction: [f32; 3],
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub ambient: [f32; 3],
    pub fog_density: f32,
}

pub const LIGHTING_PRESETS: [LightingPreset; 5] = [
    LightingPreset {
        name: "Dawn",
        clear_color: [0.18, 0.10, 0.17, 1.0],
        sun_direction: [0.85, 0.38, 0.30],
        sun_color: [1.0, 0.55, 0.32],
        sun_intensity: 1.05,
        ambient: [0.24, 0.20, 0.32],
        fog_density: 0.020,
    },
    LightingPreset {
        name: "Noon",
        clear_color: [0.07, 0.17, 0.36, 1.0],
        sun_direction: [0.45, 0.85, 0.32],
        sun_color: [1.0, 0.96, 0.88],
        sun_intensity: 1.10,
        ambient: [0.28, 0.32, 0.42],
        fog_density: 0.018,
    },
    LightingPreset {
        name: "Dusk",
        clear_color: [0.10, 0.045, 0.11, 1.0],
        sun_direction: [0.72, 0.36, 0.55],
        sun_color: [1.0, 0.46, 0.22],
        sun_intensity: 1.15,
        ambient: [0.22, 0.20, 0.34],
        fog_density: 0.024,
    },
    LightingPreset {
        name: "Neon",
        clear_color: [0.022, 0.018, 0.07, 1.0],
        sun_direction: [0.35, 0.70, 0.60],
        sun_color: [0.55, 0.28, 1.0],
        sun_intensity: 1.10,
        ambient: [0.13, 0.12, 0.30],
        fog_density: 0.030,
    },
    LightingPreset {
        name: "Arctic",
        clear_color: [0.12, 0.20, 0.28, 1.0],
        sun_direction: [0.40, 0.80, 0.45],
        sun_color: [0.78, 0.92, 1.0],
        sun_intensity: 1.05,
        ambient: [0.32, 0.38, 0.44],
        fog_density: 0.020,
    },
];

// ---------------------------------------------------------------------------------------------
// Procedural textures
// ---------------------------------------------------------------------------------------------

fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn clamp_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0) as u8
}

/// Tiled sci-fi floor panel with grid lines at the tile border and a dim sub-grid.
fn build_floor_texture() -> Vec<u8> {
    let n = ATLAS_SIZE as usize;
    let mut pixels = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let noise = hash_u32(x as u32 * 131 + y as u32 * 977 + 7) - 0.5;
            let mut rgb = [31.0 + noise * 8.0, 38.0 + noise * 9.0, 58.0 + noise * 12.0];
            let major_line = x < 2 || y < 2;
            let sub_line = x == 32 || y == 32;
            if major_line {
                rgb = [88.0, 140.0, 196.0];
            } else if sub_line {
                rgb = [50.0, 68.0, 102.0];
            } else if (x == 8 || x == 56) && (y == 8 || y == 56) {
                rgb = [66.0, 92.0, 132.0];
            }
            let i = (y * n + x) * 4;
            pixels[i] = clamp_u8(rgb[0]);
            pixels[i + 1] = clamp_u8(rgb[1]);
            pixels[i + 2] = clamp_u8(rgb[2]);
            pixels[i + 3] = 255;
        }
    }
    pixels
}

/// Brushed-metal panel texture used on the torus rings (tiles around both torus axes).
fn build_torus_texture() -> Vec<u8> {
    let n = ATLAS_SIZE as usize;
    let mut pixels = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let noise = hash_u32(x as u32 * 419 + y as u32 * 733 + 31) - 0.5;
            let mut value = 188.0 + noise * 26.0;
            // Panel seams along the major (u) direction.
            if x < 3 || (29..=33).contains(&x) || x > n - 4 {
                value = 92.0 + noise * 14.0;
            }
            // Bright ridge band around the minor (v) direction.
            if (29..=34).contains(&y) {
                value = 236.0 - ((y as f32 - 31.5).abs() * 18.0);
            }
            // Rivets on the panels.
            let rivet = matches!((x % 16, y % 16), (8, 8 | 9 | 10 | 11 | 12));
            if rivet {
                value = 70.0;
            }
            let mut tint = [1.0f32, 1.0, 1.0];
            if (29..=34).contains(&y) {
                tint = [0.92, 0.96, 1.0];
            }
            let i = (y * n + x) * 4;
            pixels[i] = clamp_u8(value * tint[0]);
            pixels[i + 1] = clamp_u8(value * tint[1]);
            pixels[i + 2] = clamp_u8(value * tint[2]);
            pixels[i + 3] = 255;
        }
    }
    pixels
}

fn distance_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (abx, aby) = (bx - ax, by - ay);
    let t = (((px - ax) * abx + (py - ay) * aby) / (abx * abx + aby * aby)).clamp(0.0, 1.0);
    let (cx, cy) = (ax + abx * t, ay + aby * t);
    ((px - cx).powi(2) + (py - cy).powi(2)).sqrt()
}

/// RGBA logo (transparent rounded square, cyan-to-violet gradient, white "V" chevron).
fn build_logo_pixels() -> Vec<u8> {
    let n = LOGO_SIZE as usize;
    let mut pixels = vec![0u8; n * n * 4];
    let half = LOGO_SIZE as f32 * 0.5;
    let radius = 10.0f32;
    for y in 0..n {
        for x in 0..n {
            let px = x as f32 + 0.5 - half;
            let py = y as f32 + 0.5 - half;
            // Signed distance to a rounded square of half-extent (half - 2).
            let bx = half - 2.0 - radius;
            let qx = px.abs() - bx;
            let qy = py.abs() - bx;
            let outside = ((qx.max(0.0)).powi(2) + (qy.max(0.0)).powi(2)).sqrt();
            let dist = outside + qx.max(qy).min(0.0) - radius;
            let coverage = (0.5 - dist).clamp(0.0, 1.0);
            if coverage <= 0.0 {
                continue;
            }
            let t = ((x + y) as f32 / (2.0 * n as f32)).clamp(0.0, 1.0);
            let mut rgb = [
                0.20 + (0.52 - 0.20) * t,
                0.80 + (0.30 - 0.80) * t,
                0.95 + (0.98 - 0.95) * t,
            ];
            // White chevron "V".
            let d1 = distance_to_segment(x as f32 + 0.5, y as f32 + 0.5, 13.0, 12.0, 24.0, 36.0);
            let d2 = distance_to_segment(x as f32 + 0.5, y as f32 + 0.5, 24.0, 36.0, 35.0, 12.0);
            let d = d1.min(d2);
            let v_coverage = (3.0 - d).clamp(0.0, 1.0);
            if v_coverage > 0.0 {
                for c in 0..3 {
                    rgb[c] = rgb[c] + (0.98 - rgb[c]) * v_coverage;
                }
            }
            let i = (y * n + x) * 4;
            pixels[i] = clamp_u8(rgb[0] * 255.0);
            pixels[i + 1] = clamp_u8(rgb[1] * 255.0);
            pixels[i + 2] = clamp_u8(rgb[2] * 255.0);
            pixels[i + 3] = clamp_u8(coverage * 255.0);
        }
    }
    pixels
}

// ---------------------------------------------------------------------------------------------
// Generated meshes
// ---------------------------------------------------------------------------------------------

/// Torus in the XZ plane (hole along +Y), with smooth normals and tiling UVs.
fn torus_mesh(
    major_radius: f32,
    minor_radius: f32,
    major_segments: u32,
    minor_segments: u32,
) -> (Vec<Vertex3D>, Vec<u32>) {
    let mut vertices = Vec::new();
    let cols = minor_segments + 1;
    for i in 0..=major_segments {
        let u = TAU * i as f32 / major_segments as f32;
        let (su, cu) = u.sin_cos();
        for j in 0..=minor_segments {
            let v = TAU * j as f32 / minor_segments as f32;
            let (sv, cv) = v.sin_cos();
            let normal = Vec3::new(cv * cu, sv, cv * su);
            let position = Vec3::new(
                (major_radius + minor_radius * cv) * cu,
                minor_radius * sv,
                (major_radius + minor_radius * cv) * su,
            );
            vertices.push(Vertex3D::new(
                position.to_array(),
                normal.to_array(),
                [
                    i as f32 / major_segments as f32,
                    j as f32 / minor_segments as f32,
                ],
                [1.0; 4],
            ));
        }
    }
    let mut indices = Vec::new();
    for i in 0..major_segments {
        for j in 0..minor_segments {
            let a = i * cols + j;
            let b = (i + 1) * cols + j;
            let c = b + 1;
            let d = a + 1;
            indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }
    (vertices, indices)
}

/// Octahedron with flat-shaded faces (used as the glowing core inside the rings).
fn octahedron_mesh(height: f32, radius: f32) -> (Vec<Vertex3D>, Vec<u32>) {
    let top = Vec3::new(0.0, height, 0.0);
    let bottom = Vec3::new(0.0, -height, 0.0);
    let ring = [
        Vec3::new(radius, 0.0, 0.0),
        Vec3::new(0.0, 0.0, radius),
        Vec3::new(-radius, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -radius),
    ];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut push_triangle = |a: Vec3, b: Vec3, c: Vec3| {
        let normal = (b - a).cross(c - a).normalize_or_zero();
        let base = vertices.len() as u32;
        for p in [a, b, c] {
            vertices.push(Vertex3D::new(
                p.to_array(),
                normal.to_array(),
                [0.0, 0.0],
                [1.0; 4],
            ));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };
    for i in 0..4 {
        let e0 = ring[i];
        let e1 = ring[(i + 1) % 4];
        // Top cap (outward CCW): top, e1, e0.
        push_triangle(top, e1, e0);
        // Bottom cap (outward CCW): bottom, e0, e1.
        push_triangle(bottom, e0, e1);
    }
    (vertices, indices)
}

// ---------------------------------------------------------------------------------------------
// View state
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct DemoView {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub auto_orbit: bool,
    pub preset_index: usize,
}

impl Default for DemoView {
    fn default() -> Self {
        Self {
            yaw: 0.72,
            pitch: 0.40,
            distance: 18.5,
            target: Vec3::new(0.0, 2.3, 0.0),
            auto_orbit: true,
            preset_index: 2, // Dusk
        }
    }
}

impl DemoView {
    pub fn reset(&mut self) {
        let preset = self.preset_index;
        let auto = self.auto_orbit;
        *self = Self {
            preset_index: preset,
            auto_orbit: auto,
            ..Self::default()
        };
    }

    pub fn preset(&self) -> &'static LightingPreset {
        &LIGHTING_PRESETS[self.preset_index.min(LIGHTING_PRESETS.len() - 1)]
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
        Camera::new(eye, self.target, Vec3::Y)
            .with_fov_y(46f32.to_radians())
            .with_clip(0.1, 300.0)
    }

    /// Moves the orbit target in the horizontal plane relative to the camera yaw.
    pub fn pan(&mut self, forward: f32, right: f32, dt: f32) {
        let (sy, cy) = self.yaw.sin_cos();
        let forward_dir = Vec3::new(-sy, 0.0, -cy);
        let right_dir = Vec3::new(cy, 0.0, -sy);
        self.target += (forward_dir * forward + right_dir * right) * (dt * 6.0);
        self.target.x = self.target.x.clamp(-9.0, 9.0);
        self.target.z = self.target.z.clamp(-9.0, 9.0);
        self.target.y = self.target.y.clamp(0.8, 6.0);
    }

    pub fn orbit_drag(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.006;
        self.pitch = (self.pitch + dy * 0.004).clamp(0.06, 1.35);
    }

    pub fn zoom(&mut self, scroll: f32) {
        self.distance = (self.distance * (-scroll * 0.12).exp()).clamp(5.0, 42.0);
    }
}

// ---------------------------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------------------------

pub struct DemoScene {
    floor_texture: TextureId,
    torus_texture: TextureId,
    logo_texture: TextureId,
    torus_mesh: MeshId,
    octa_mesh: MeshId,
    orb_mesh: MeshId,
    spark_mesh: MeshId,
    pub info: RendererInfo,
}

impl DemoScene {
    pub fn new(renderer: &mut Renderer) -> vitrona::Result<Self> {
        let floor_texture = renderer.create_texture(
            ATLAS_SIZE,
            ATLAS_SIZE,
            &build_floor_texture(),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::Repeat,
                generate_mipmaps: true,
            },
        )?;
        let torus_texture = renderer.create_texture(
            ATLAS_SIZE,
            ATLAS_SIZE,
            &build_torus_texture(),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::Repeat,
                generate_mipmaps: true,
            },
        )?;
        let logo_texture = renderer.create_texture(
            LOGO_SIZE,
            LOGO_SIZE,
            &build_logo_pixels(),
            TextureOptions {
                format: TextureFormat::Rgba8Srgb,
                filter: FilterMode::Linear,
                wrap: WrapMode::ClampToEdge,
                generate_mipmaps: false,
            },
        )?;

        let (vertices, indices) = torus_mesh(2.3, 0.52, 56, 28);
        let torus_mesh_id = renderer.create_mesh(&vertices, &indices)?;
        let (vertices, indices) = octahedron_mesh(1.25, 0.72);
        let octa_mesh_id = renderer.create_mesh(&vertices, &indices)?;
        let (vertices, indices) = sphere_mesh(14, 20);
        let orb_mesh_id = renderer.create_mesh(&vertices, &indices)?;
        let (vertices, indices) = sphere_mesh(4, 6);
        let spark_mesh_id = renderer.create_mesh(&vertices, &indices)?;

        let info = renderer.info();
        Ok(Self {
            floor_texture,
            torus_texture,
            logo_texture,
            torus_mesh: torus_mesh_id,
            octa_mesh: octa_mesh_id,
            orb_mesh: orb_mesh_id,
            spark_mesh: spark_mesh_id,
            info,
        })
    }

    pub fn frame_params(&self, view: &DemoView, time: f32) -> FrameParams {
        let preset = view.preset();
        let dir = Vec3::from_array(preset.sun_direction).normalize_or_zero();
        FrameParams {
            clear_color: preset.clear_color,
            camera: view.camera(),
            sun_direction: dir,
            sun_color: preset.sun_color,
            sun_intensity: preset.sun_intensity,
            ambient: preset.ambient,
            fog_color: [
                preset.clear_color[0],
                preset.clear_color[1],
                preset.clear_color[2],
            ],
            fog_density: preset.fog_density,
            time,
            shadow_center: Vec3::ZERO,
            shadow_extent: 16.0,
            shadows_enabled: true,
            ..Default::default()
        }
    }

    /// Queues all 3D draws of the scene.
    pub fn draw_world(&self, renderer: &mut Renderer, time: f32) -> vitrona::Result<()> {
        // Tiled floor.
        renderer.draw_mesh(
            MeshDraw::new(
                MeshId::PLANE,
                Mat4::from_translation(Vec3::new(0.0, -0.01, 0.0))
                    * Mat4::from_scale(Vec3::new(44.0, 1.0, 44.0)),
            )
            .texture(self.floor_texture)
            .uv_scale(22.0)
            .tint([0.85, 0.92, 1.0, 1.0]),
        )?;

        // Centerpiece: two nested torus rings around a glowing octahedron core.
        let center = Vec3::new(0.0, 3.5, 0.0);
        let outer = Mat4::from_translation(center)
            * Mat4::from_rotation_y(time * 0.35)
            * Mat4::from_rotation_x(0.95 + 0.12 * (time * 0.27).sin())
            * Mat4::from_rotation_z(0.22);
        renderer.draw_mesh(
            MeshDraw::new(self.torus_mesh, outer)
                .texture(self.torus_texture)
                .tint([1.0, 0.60, 0.27, 1.0]),
        )?;

        let inner = Mat4::from_translation(center)
            * Mat4::from_rotation_y(-time * 0.55 + 0.5)
            * Mat4::from_rotation_x(1.25 + 0.15 * (time * 0.4).cos())
            * Mat4::from_rotation_z(-0.35)
            * Mat4::from_scale(Vec3::splat(0.64));
        let glow = 0.82 + 0.18 * (time * 2.0).sin();
        renderer.draw_mesh(
            MeshDraw::new(self.torus_mesh, inner)
                .texture(self.torus_texture)
                .tint([0.18 * glow, 0.78 * glow, 1.0 * glow, 1.0])
                .unlit(),
        )?;

        let pulse = 1.0 + 0.07 * (time * 3.2).sin();
        let core = Mat4::from_translation(center)
            * Mat4::from_rotation_y(time * 0.9)
            * Mat4::from_scale(Vec3::splat(pulse));
        renderer.draw_mesh(
            MeshDraw::new(self.octa_mesh, core)
                .tint([0.55, 0.95, 1.0, 1.0])
                .unlit(),
        )?;

        // Ring of monolith pillars with glowing caps.
        let pillar_count = 10;
        for i in 0..pillar_count {
            let fi = i as f32;
            let angle = fi * TAU / pillar_count as f32 + 0.31;
            let radius = 6.6;
            let x = radius * angle.cos();
            let z = radius * angle.sin();
            let wobble = 0.5 + 0.5 * (time * 0.6 + fi * 1.1).sin();
            let height = 1.5 + 1.6 * wobble;
            let model = Mat4::from_translation(Vec3::new(x, height * 0.5, z))
                * Mat4::from_rotation_y(angle)
                * Mat4::from_scale(Vec3::new(0.72, height, 0.72));
            let mix = 0.5 + 0.5 * (fi * TAU / pillar_count as f32).sin();
            let tint = [
                0.14 + 0.16 * mix,
                0.19 + 0.05 * mix,
                0.42 + 0.18 * (1.0 - mix),
                1.0,
            ];
            renderer.draw_mesh(MeshDraw::new(MeshId::CUBE, model).tint(tint))?;

            let cap_glow = 0.55 + 0.45 * (time * 2.2 + fi * 0.8).sin();
            let cap = Mat4::from_translation(Vec3::new(x, height + 0.07, z))
                * Mat4::from_rotation_y(angle)
                * Mat4::from_scale(Vec3::new(0.80, 0.14, 0.80));
            let cap_color = if i % 2 == 0 {
                [0.25 * cap_glow, 0.85 * cap_glow, 1.0 * cap_glow, 1.0]
            } else {
                [1.0 * cap_glow, 0.55 * cap_glow, 0.22 * cap_glow, 1.0]
            };
            renderer.draw_mesh(MeshDraw::new(MeshId::CUBE, cap).tint(cap_color).unlit())?;
        }

        // Orbiting spheres with distinct colours.
        let orb_colors = [
            [0.20, 0.72, 1.0, 1.0],
            [1.0, 0.38, 0.25, 1.0],
            [0.95, 0.78, 0.30, 1.0],
            [0.72, 0.42, 1.0, 1.0],
            [0.30, 0.90, 0.62, 1.0],
        ];
        for (i, color) in orb_colors.iter().enumerate() {
            let fi = i as f32;
            let angle = time * (0.42 + fi * 0.06) + fi * TAU / 5.0;
            let radius = 3.3 + fi * 0.32;
            let y = 3.3 + (time * 0.9 + fi * 1.5).sin() * 1.15;
            let size = 0.55 + 0.14 * (time * 1.7 + fi).sin();
            let model =
                Mat4::from_translation(Vec3::new(radius * angle.cos(), y, radius * angle.sin()))
                    * Mat4::from_scale(Vec3::splat(size));
            renderer.draw_mesh(MeshDraw::new(self.orb_mesh, model).tint(*color))?;
        }

        // Rising light motes (unlit mini spheres) for depth and motion.
        let mote_colors = [
            [0.35, 0.85, 1.0, 1.0],
            [1.0, 0.62, 0.30, 1.0],
            [0.80, 0.50, 1.0, 1.0],
        ];
        for i in 0..26 {
            let fi = i as f32;
            let phase = (time * 0.13 + fi * 0.381).fract();
            let angle = fi * 2.399 + time * 0.12;
            let radius = 2.6 + (fi * 1.73).sin().abs() * 7.0;
            let x = radius * angle.cos();
            let z = radius * angle.sin();
            let y = 0.25 + phase * 7.0;
            let size = 0.11 * (PI * phase).sin().max(0.0) + 0.02;
            let model =
                Mat4::from_translation(Vec3::new(x, y, z)) * Mat4::from_scale(Vec3::splat(size));
            let color = mote_colors[i % mote_colors.len()];
            renderer.draw_mesh(MeshDraw::new(self.spark_mesh, model).tint(color).unlit())?;
        }
        Ok(())
    }

    /// Queues the entire 2D HUD.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_gui(
        &self,
        renderer: &mut Renderer,
        view: &DemoView,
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
        let panel_h = 130.0 * s;
        panel(renderer, panel_x, panel_y, panel_w, panel_h, s)?;
        renderer.draw_rect(panel_x, panel_y, panel_w, 4.0 * s, ACCENT_CYAN)?;

        let logo_size = 46.0 * s;
        renderer.draw_image(
            self.logo_texture,
            panel_x + 14.0 * s,
            panel_y + 15.0 * s,
            logo_size,
            logo_size,
            [1.0, 1.0, 1.0, 1.0],
        )?;
        let text_x = panel_x + 72.0 * s;
        renderer.draw_text(
            text_x,
            panel_y + 12.0 * s,
            "VITRONA // SHOWCASE",
            20.0 * s,
            TEXT_WHITE,
        )?;
        renderer.draw_text(
            text_x,
            panel_y + 40.0 * s,
            "Rust + Vulkan 1.1  |  3D + 2D renderer",
            12.0 * s,
            TEXT_DIM,
        )?;
        renderer.draw_rect(
            panel_x + 16.0 * s,
            panel_y + 72.0 * s,
            panel_w - 32.0 * s,
            1.0 * s,
            [1.0, 1.0, 1.0, 0.14],
        )?;
        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 82.0 * s,
            &format!(
                "FPS {:5.1}   FRAME {:4.1} ms   {:>4}",
                fps,
                frame_ms,
                if offscreen { "OFF" } else { "WIN" }
            ),
            13.5 * s,
            ACCENT_CYAN,
        )?;
        renderer.draw_text(
            panel_x + 16.0 * s,
            panel_y + 104.0 * s,
            &format!(
                "DRAWS {}   TRIS {}   GUI {} quads",
                stats.total_draw_calls(),
                stats.triangles_3d,
                stats.gui_quads
            ),
            13.0 * s,
            TEXT_SOFT,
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
                [0.04, 0.05, 0.08, 0.68],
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

        // ---------------------------------------------------------------- crosshair
        let cx = width * 0.5;
        let cy = height * 0.5;
        let cross = 11.0 * s;
        let thick = 2.0 * s;
        renderer.draw_rect(
            cx - cross - 2.0 * s,
            cy - thick * 0.5 - 2.0 * s,
            (cross + 2.0 * s) * 2.0,
            thick + 4.0 * s,
            [0.0, 0.0, 0.0, 0.35],
        )?;
        renderer.draw_rect(
            cx - thick * 0.5 - 2.0 * s,
            cy - cross - 2.0 * s,
            thick + 4.0 * s,
            (cross + 2.0 * s) * 2.0,
            [0.0, 0.0, 0.0, 0.35],
        )?;
        renderer.draw_rect(
            cx - cross,
            cy - thick * 0.5,
            cross * 2.0,
            thick,
            [1.0, 1.0, 1.0, 0.9],
        )?;
        renderer.draw_rect(
            cx - thick * 0.5,
            cy - cross,
            thick,
            cross * 2.0,
            [1.0, 1.0, 1.0, 0.9],
        )?;

        // ---------------------------------------------------------------- lighting preset bar
        let slot_w = 108.0 * s;
        let slot_h = 50.0 * s;
        let gap_slot = 4.0 * s;
        let pad = 10.0 * s;
        let bar_w = 5.0 * slot_w + 4.0 * gap_slot + 2.0 * pad;
        let bar_h = slot_h + 2.0 * pad;
        let bar_x = (width - bar_w) * 0.5;
        let bar_y = height - bar_h - 22.0 * s;
        panel(renderer, bar_x, bar_y, bar_w, bar_h, s)?;

        for (i, preset) in LIGHTING_PRESETS.iter().enumerate() {
            let sx = bar_x + pad + i as f32 * (slot_w + gap_slot);
            let sy = bar_y + pad;
            let selected = i == view.preset_index;
            let bg = if selected {
                [0.14, 0.20, 0.28, 0.95]
            } else {
                [0.07, 0.08, 0.12, 0.88]
            };
            renderer.draw_rect(sx, sy, slot_w, slot_h, bg)?;
            if selected {
                renderer.draw_rect(
                    sx - 4.0 * s,
                    sy - 4.0 * s,
                    slot_w + 8.0 * s,
                    slot_h + 8.0 * s,
                    [0.25, 0.85, 0.95, 0.22],
                )?;
                renderer.draw_rect_outline(sx, sy, slot_w, slot_h, 2.5 * s, ACCENT_CYAN)?;
            } else {
                renderer.draw_rect_outline(
                    sx,
                    sy,
                    slot_w,
                    slot_h,
                    1.5 * s,
                    [0.4, 0.43, 0.55, 0.65],
                )?;
            }
            let sky = linear_to_srgb3([
                preset.clear_color[0],
                preset.clear_color[1],
                preset.clear_color[2],
            ]);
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
                12.0 * s,
                if selected { TEXT_WHITE } else { TEXT_SOFT },
            )?;
        }

        let preset = view.preset();
        let label = format!("LIGHTING PRESET: {}", preset.name.to_uppercase());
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
            [0.04, 0.05, 0.08, 0.75],
        )?;
        renderer.draw_text(
            label_x + 13.0 * s,
            label_y + 4.0 * s,
            &label,
            label_size,
            ACCENT_CYAN,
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

const ACCENT_CYAN: [f32; 4] = [0.36, 0.88, 0.96, 1.0];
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
    renderer.draw_rect(x, y, w, h, [0.045, 0.055, 0.085, 0.80])?;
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
