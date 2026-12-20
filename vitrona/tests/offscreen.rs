//! Headless integration tests. They need a working Vulkan device; if none is available the tests
//! return early so that the suite can still run on GPU-less CI machines.

use glam::{Mat4, Vec3};
use vitrona::{
    Camera, FrameParams, MeshDraw, MeshId, Renderer, RendererError, RendererOptions, TextureOptions,
};

fn offscreen(width: u32, height: u32) -> Option<Renderer> {
    match Renderer::new_offscreen_with(
        width,
        height,
        RendererOptions {
            validation: false,
            vsync: true,
            ..RendererOptions::default()
        },
    ) {
        Ok(renderer) => Some(renderer),
        Err(RendererError::NoSuitableDevice) => {
            eprintln!("skipping: no suitable Vulkan device");
            None
        }
        Err(error) => panic!("failed to create offscreen renderer: {error}"),
    }
}

#[test]
fn clear_color_and_pixel_layout() {
    let Some(mut renderer) = offscreen(32, 24) else {
        return;
    };
    assert_eq!(renderer.size(), (32, 24));
    assert!(renderer.is_offscreen());
    assert!(renderer.pixels().is_none(), "no frame rendered yet");

    renderer
        .begin_frame(FrameParams {
            clear_color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        })
        .unwrap();
    renderer.end_frame().unwrap();
    let pixels = renderer.pixels().unwrap();
    assert_eq!(pixels.len(), 32 * 24 * 4);
    assert!(pixels.iter().all(|&b| b == 0 || b == 255));
    // Alpha is preserved as 255 from the clear.
    assert!(pixels.chunks_exact(4).all(|px| px[3] == 255));
}

#[test]
fn draw_mesh_texture_and_gui() {
    let Some(mut renderer) = offscreen(160, 120) else {
        return;
    };

    // Solid red 2x2 texture.
    let texture = renderer
        .create_texture(2, 2, &[255, 0, 0, 255].repeat(4), TextureOptions::default())
        .unwrap();

    // Custom triangle mesh.
    use vitrona::Vertex3D;
    let vertices = [
        Vertex3D::new([0.0, 0.5, 0.0], [0.0, 0.0, 1.0], [0.5, 0.0], [1.0; 4]),
        Vertex3D::new([-0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0], [1.0; 4]),
        Vertex3D::new([0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0], [1.0; 4]),
    ];
    let custom = renderer.create_mesh(&vertices, &[0, 1, 2]).unwrap();
    assert!(custom.0 > MeshId::SPHERE.0);

    renderer
        .begin_frame(FrameParams {
            clear_color: [0.0, 0.0, 0.0, 1.0],
            camera: Camera::new(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y),
            ambient: [1.0, 1.0, 1.0],
            sun_intensity: 0.0,
            ..Default::default()
        })
        .unwrap();
    // Untextured GUI rectangle on the left side.
    renderer
        .draw_rect(4.0, 4.0, 40.0, 40.0, [0.0, 1.0, 0.0, 1.0])
        .unwrap();
    // Textured mesh in the middle.
    renderer
        .draw_mesh(
            MeshDraw::new(custom, Mat4::IDENTITY)
                .texture(texture)
                .unlit(),
        )
        .unwrap();
    renderer
        .draw_text(8.0, 70.0, "Vitrona", 16.0, [1.0, 1.0, 1.0, 1.0])
        .unwrap();
    let outcome = renderer.end_frame().unwrap();
    match outcome {
        vitrona::FrameOutcome::Offscreen { stats } => {
            assert_eq!(stats.draw_calls_3d, 1);
            assert_eq!(stats.triangles_3d, 1);
            assert!(stats.gui_quads > 1);
        }
        other => panic!("unexpected outcome {other:?}"),
    }

    let pixels = renderer.pixels().unwrap();
    let at = |x: u32, y: u32| -> [u8; 4] {
        let i = ((y * 160 + x) * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    // GUI rect should be green (sRGB 0,1,0 -> 0,255,0).
    let gui_pixel = at(20, 20);
    assert!(
        gui_pixel[1] > 200 && gui_pixel[0] < 40 && gui_pixel[2] < 40,
        "gui pixel {gui_pixel:?}"
    );
    // Center of the screen is covered by the red unlit triangle.
    let center = at(80, 60);
    assert!(
        center[0] > 200 && center[1] < 40 && center[2] < 40,
        "center pixel {center:?}"
    );
    // Top-left corner stays black (clear colour).
    let corner = at(0, 0);
    assert_eq!(corner, [0, 0, 0, 255]);

    renderer.destroy_texture(texture);
    renderer.destroy_mesh(custom);
}

#[test]
fn resize_updates_offscreen_size() {
    let Some(mut renderer) = offscreen(16, 16) else {
        return;
    };
    renderer.resize(48, 32);
    assert_eq!(renderer.size(), (48, 32));
    renderer.begin_frame(FrameParams::default()).unwrap();
    renderer.end_frame().unwrap();
    assert_eq!(renderer.pixels().unwrap().len(), 48 * 32 * 4);
}

#[test]
fn draw_calls_outside_frame_fail() {
    let Some(mut renderer) = offscreen(16, 16) else {
        return;
    };
    assert!(renderer.draw_rect(0.0, 0.0, 1.0, 1.0, [1.0; 4]).is_err());
    assert!(renderer.end_frame().is_err());
    renderer.begin_frame(FrameParams::default()).unwrap();
    assert!(renderer.begin_frame(FrameParams::default()).is_err());
    // Finish the open frame cleanly.
    renderer.end_frame().unwrap();
}

#[test]
fn sky_shadow_and_mipmapped_texture_frame() {
    let Some(mut renderer) = offscreen(96, 64) else {
        return;
    };
    // 16x16 texture with a full mip chain.
    let pixels = vec![140u8; 16 * 16 * 4];
    let texture = renderer
        .create_texture(
            16,
            16,
            &pixels,
            TextureOptions {
                format: vitrona::TextureFormat::Rgba8Srgb,
                filter: vitrona::FilterMode::Linear,
                wrap: vitrona::WrapMode::Repeat,
                generate_mipmaps: true,
            },
        )
        .unwrap();

    renderer
        .begin_frame(FrameParams {
            clear_color: [0.0, 0.0, 0.0, 1.0],
            camera: Camera::new(Vec3::new(1.6, 1.8, 3.6), Vec3::new(0.0, 0.2, 0.0), Vec3::Y),
            sun_direction: Vec3::new(0.5, 0.9, 0.4),
            sun_color: [1.0, 0.9, 0.75],
            sun_intensity: 3.0,
            ambient: [0.2, 0.24, 0.3],
            fog_density: 0.0,
            sky_enabled: true,
            sky_horizon_color: [0.8, 0.55, 0.35],
            sky_mid_color: [0.3, 0.45, 0.7],
            sky_zenith_color: [0.05, 0.15, 0.45],
            exposure: 0.9,
            tone_map: true,
            shadow_center: Vec3::ZERO,
            shadow_extent: 5.0,
            shadows_enabled: true,
            ..Default::default()
        })
        .unwrap();
    renderer
        .draw_mesh(
            MeshDraw::new(
                MeshId::PLANE,
                Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                    * Mat4::from_scale(Vec3::new(10.0, 1.0, 10.0)),
            )
            .texture(texture),
        )
        .unwrap();
    renderer
        .draw_mesh(MeshDraw::new(
            MeshId::CUBE,
            Mat4::from_translation(Vec3::new(0.0, 0.2, 0.0)),
        ))
        .unwrap();
    renderer
        .draw_mesh(
            MeshDraw::new(
                MeshId::PLANE,
                Mat4::from_translation(Vec3::new(0.0, 0.0, 1.5))
                    * Mat4::from_scale(Vec3::new(2.0, 1.0, 2.0)),
            )
            .wind(0.2)
            .translucency(0.8)
            .double_sided(),
        )
        .unwrap();
    let outcome = renderer.end_frame().unwrap();
    assert!(matches!(outcome, vitrona::FrameOutcome::Offscreen { .. }));
    let pixels = renderer.pixels().unwrap();
    assert_eq!(pixels.len(), 96 * 64 * 4);
    // The sky is drawn (top-left pixel is not black even though clear_color is black).
    let top_left = [pixels[0], pixels[1], pixels[2]];
    assert!(top_left.iter().any(|&c| c > 10), "sky pixel {top_left:?}");
    // The ground plane is lit (bottom centre pixel is not black).
    let bottom = ((63 * 96 + 48) * 4) as usize;
    let ground = [pixels[bottom], pixels[bottom + 1], pixels[bottom + 2]];
    assert!(ground.iter().any(|&c| c > 10), "ground pixel {ground:?}");

    renderer.destroy_texture(texture);
}

#[test]
fn gpu_driven_scene_and_grass() {
    use vitrona::{GpuBatch, GpuGrassParams, GpuObject};
    let Some(mut renderer) = offscreen(128, 96) else {
        return;
    };
    let objects = [
        // Visible cube in front of the camera.
        GpuObject::new(
            Mat4::from_translation(Vec3::new(0.0, 0.4, 0.0)),
            Vec3::new(0.0, 0.4, 0.0),
            1.2,
        )
        .tint([0.8, 0.4, 0.2, 1.0]),
        // Object far behind the camera (culled by the compute shader).
        GpuObject::new(
            Mat4::from_translation(Vec3::new(0.0, 0.0, -60.0)),
            Vec3::new(0.0, 0.0, -60.0),
            1.0,
        ),
    ];
    let batches = [GpuBatch {
        mesh: MeshId::CUBE,
        texture: None,
        first_object: 0,
        object_count: 2,
    }];
    let result = renderer.draw_scene_gpu(
        &objects,
        &batches,
        Some(GpuGrassParams {
            blade_count: 2000,
            radius: 4.0,
            wind: 0.2,
            texture: None,
            stylized: false,
        }),
    );
    // The call above is outside a frame, so queue the real submission inside begin_frame.
    assert!(result.is_err());
    let _ = result;

    renderer
        .begin_frame(FrameParams {
            clear_color: [0.0, 0.0, 0.0, 1.0],
            camera: Camera::new(Vec3::new(0.0, 1.5, 4.0), Vec3::new(0.0, 0.3, 0.0), Vec3::Y),
            sun_direction: Vec3::new(0.4, 0.9, 0.3),
            sun_intensity: 3.0,
            ambient: [0.2, 0.25, 0.3],
            sky_enabled: true,
            tone_map: true,
            exposure: 0.9,
            shadow_center: Vec3::ZERO,
            shadow_extent: 8.0,
            shadows_enabled: true,
            time: 1.5,
            ..Default::default()
        })
        .unwrap();
    match renderer.draw_scene_gpu(
        &objects,
        &batches,
        Some(GpuGrassParams {
            blade_count: 2000,
            radius: 4.0,
            wind: 0.2,
            texture: None,
            stylized: false,
        }),
    ) {
        Ok(()) => {}
        Err(vitrona::RendererError::Message(message))
            if message.contains("drawIndirectFirstInstance") =>
        {
            eprintln!("skipping GPU-driven test: {message}");
            renderer.end_frame().unwrap();
            return;
        }
        Err(error) => panic!("draw_scene_gpu failed: {error}"),
    }
    let outcome = renderer.end_frame().unwrap();
    match outcome {
        vitrona::FrameOutcome::Offscreen { stats } => {
            assert_eq!(stats.draw_calls_3d, 0);
            assert_eq!(stats.gpu_indirect_draws, 2); // one batch + grass
            assert_eq!(stats.gpu_objects, 2);
            assert_eq!(stats.gpu_triangles, 24 + 2000 * 8);
        }
        other => panic!("unexpected outcome {other:?}"),
    }
    let pixels = renderer.pixels().unwrap();
    assert!(pixels.chunks_exact(4).any(|px| px[0] > 60 && px[1] > 20));
}
