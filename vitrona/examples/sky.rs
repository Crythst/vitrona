//! Renders the procedural sky (gradient + sun glow + clouds) without any geometry.
//! Usage: cargo run -p vitrona --example sky -- [out.ppm]

use glam::Vec3;
use vitrona::{Camera, FrameParams, Renderer, RendererOptions};

fn main() -> vitrona::Result<()> {
    let out = std::env::args().nth(1).unwrap_or_else(|| "sky.ppm".into());
    let (w, h) = (960u32, 540u32);
    let mut renderer = Renderer::new_offscreen_with(
        w,
        h,
        RendererOptions {
            validation: false,
            vsync: true,
            ..RendererOptions::default()
        },
    )?;
    renderer.begin_frame(FrameParams {
        clear_color: [0.0, 0.0, 0.0, 1.0],
        camera: Camera::new(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.25, 2.6, 3.0), Vec3::Y)
            .with_fov_y(58f32.to_radians()),
        sun_direction: Vec3::new(0.62, 0.42, 0.38),
        sun_color: [1.0, 0.78, 0.52],
        sun_intensity: 3.6,
        ambient: [0.17, 0.22, 0.33],
        fog_color: [0.34, 0.34, 0.40],
        fog_density: 0.0,
        time: 2.0,
        sky_enabled: true,
        sky_horizon_color: [0.95, 0.48, 0.24],
        sky_mid_color: [0.22, 0.36, 0.66],
        sky_zenith_color: [0.025, 0.095, 0.42],
        exposure: 0.82,
        tone_map: true,
        shadow_center: Vec3::ZERO,
        shadow_extent: 10.0,
        shadows_enabled: false,
    })?;
    renderer.end_frame()?;
    let pixels = renderer.pixels().unwrap();
    use std::io::Write;
    let mut f = std::fs::File::create(&out)?;
    write!(f, "P6\n{w} {h}\n255\n")?;
    for px in pixels.chunks_exact(4) {
        f.write_all(&px[..3])?;
    }
    Ok(())
}
