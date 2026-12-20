//! Minimal headless example: renders a lit cube with a 2D overlay and writes a PNG.
//!
//! Run with: `cargo run -p vitrona --example hello -- /tmp/hello.png`

use glam::{Mat4, Vec3};
use vitrona::{Camera, FrameParams, MeshDraw, MeshId, Renderer, RendererOptions};

fn main() -> vitrona::Result<()> {
    env_logger::init();
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "hello.ppm".into());
    let (width, height) = (640u32, 360u32);
    let mut renderer = Renderer::new_offscreen_with(
        width,
        height,
        RendererOptions {
            validation: true,
            vsync: true,
            ..RendererOptions::default()
        },
    )?;
    println!("{:#?}", renderer.info());

    renderer.begin_frame(FrameParams {
        clear_color: [0.05, 0.12, 0.3, 1.0],
        camera: Camera::new(Vec3::new(2.2, 1.8, 3.0), Vec3::ZERO, Vec3::Y),
        ambient: [0.25, 0.28, 0.35],
        ..Default::default()
    })?;
    renderer.draw_mesh(MeshDraw::new(MeshId::CUBE, Mat4::IDENTITY))?;
    renderer.draw_mesh(
        MeshDraw::new(
            MeshId::SPHERE,
            Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)) * Mat4::from_scale(Vec3::splat(0.8)),
        )
        .tint([1.0, 0.5, 0.2, 1.0]),
    )?;
    renderer.draw_mesh(
        MeshDraw::new(
            MeshId::PLANE,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(8.0, 1.0, 8.0)),
        )
        .tint([0.35, 0.3, 0.28, 1.0]),
    )?;
    renderer.draw_rect(12.0, 12.0, 220.0, 52.0, [0.05, 0.06, 0.1, 0.75])?;
    renderer.draw_text(22.0, 18.0, "Hello Vitrona!", 24.0, [1.0, 1.0, 1.0, 1.0])?;
    let outcome = renderer.end_frame()?;
    println!("outcome: {outcome:?}");
    let pixels = renderer.pixels().expect("offscreen pixels");
    write_ppm(&out, width, height, pixels)?;
    println!("wrote {out}");
    Ok(())
}

fn write_ppm(path: &str, width: u32, height: u32, rgba: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)?;
    write!(file, "P6\n{width} {height}\n255\n")?;
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for px in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
    }
    file.write_all(&rgb)
}
