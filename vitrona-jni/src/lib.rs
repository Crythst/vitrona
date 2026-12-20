//! JNI bridge exposing the Vitrona renderer to JVM languages (Java/Kotlin/Scala).
//!
//! The Java class `org.vitrona.VitronaNative` declares the matching `native` methods. The main
//! use case is embedding the renderer in a Java application (for example a Minecraft mod) by
//! rendering 3D/2D content offscreen and copying the resulting RGBA frame into a Java byte array.
//!
//! Each native renderer instance is owned by a boxed [`JniState`] whose pointer is handed to Java
//! as a `long` handle. All calls lock a `Mutex<Renderer>`, so Java-side synchronisation is not
//! required, but the handle must not be used after `nativeDestroy`.

use jni::objects::{JByteArray, JClass, JFloatArray, JIntArray, JString};
use jni::sys::{jboolean, jbyteArray, jfloat, jint, jlong, jsize};
use jni::JNIEnv;
use std::sync::Mutex;
use vitrona::glam::{Mat4, Vec3};
use vitrona::{
    FilterMode, FrameOutcome, FrameParams, MeshDraw, MeshId, Renderer, RendererOptions,
    TextureFormat, TextureId, TextureOptions, Vertex3D, WrapMode,
};

const FRAME_PARAM_FLOATS: usize = 30;
const VERTEX_FLOATS: usize = 12;

struct JniState {
    renderer: Mutex<Renderer>,
}

fn jni_call<T>(
    env: &mut JNIEnv<'_>,
    default: T,
    f: impl FnOnce(&mut JNIEnv<'_>) -> Result<T, String>,
) -> T {
    match f(env) {
        Ok(value) => value,
        Err(message) => {
            let _ = env.throw_new("java/lang/RuntimeException", message);
            default
        }
    }
}

fn with_state<T>(
    handle: jlong,
    f: impl FnOnce(&mut Renderer) -> Result<T, String>,
) -> Result<T, String> {
    if handle == 0 {
        return Err("VitronaNative handle is closed".into());
    }
    let state = unsafe { &*(handle as *const JniState) };
    let mut guard = state
        .renderer
        .lock()
        .map_err(|_| "renderer state is poisoned".to_string())?;
    f(&mut guard)
}

fn read_floats(env: &mut JNIEnv<'_>, array: &JFloatArray<'_>) -> Result<Vec<f32>, String> {
    let len = env
        .get_array_length(array)
        .map_err(|e| format!("get_array_length failed: {e}"))? as usize;
    let mut buf = vec![0.0f32; len];
    if len > 0 {
        env.get_float_array_region(array, 0, &mut buf)
            .map_err(|e| format!("get_float_array_region failed: {e}"))?;
    }
    Ok(buf)
}

fn read_ints(env: &mut JNIEnv<'_>, array: &JIntArray<'_>) -> Result<Vec<i32>, String> {
    let len = env
        .get_array_length(array)
        .map_err(|e| format!("get_array_length failed: {e}"))? as usize;
    let mut buf = vec![0i32; len];
    if len > 0 {
        env.get_int_array_region(array, 0, &mut buf)
            .map_err(|e| format!("get_int_array_region failed: {e}"))?;
    }
    Ok(buf)
}

fn read_string(env: &mut JNIEnv<'_>, string: &JString<'_>) -> Result<String, String> {
    let java_str = env
        .get_string(string)
        .map_err(|e| format!("get_string failed: {e}"))?;
    Ok(java_str.into())
}

fn as_jbytes(bytes: &[u8]) -> &[i8] {
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) }
}

/// Sentinel returned by `nativeEndFrame`: the frame was rendered to the offscreen target.
pub const OUTCOME_OFFSCREEN: jint = 0;
pub const OUTCOME_PRESENTED: jint = 1;
pub const OUTCOME_OUT_OF_DATE: jint = 2;
pub const OUTCOME_SKIPPED: jint = 3;

// ---------------------------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------------------------

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeCreateOffscreen(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    width: jint,
    height: jint,
    validation: jboolean,
) -> jlong {
    jni_call(&mut env, 0, |_env| {
        if width <= 0 || height <= 0 {
            return Err(format!("invalid offscreen size {width}x{height}"));
        }
        let renderer = Renderer::new_offscreen_with(
            width as u32,
            height as u32,
            RendererOptions {
                validation: validation != 0,
                vsync: true,
                ..RendererOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let state = Box::new(JniState {
            renderer: Mutex::new(renderer),
        });
        Ok(Box::into_raw(state) as jlong)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeDestroy(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    if handle == 0 {
        let _ = env.throw_new(
            "java/lang/RuntimeException",
            "VitronaNative handle is closed",
        );
        return;
    }
    unsafe {
        drop(Box::from_raw(handle as *mut JniState));
    }
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeResize(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    width: jint,
    height: jint,
) {
    jni_call(&mut env, (), |_env| {
        if width <= 0 || height <= 0 {
            return Err(format!("invalid resize {width}x{height}"));
        }
        with_state(handle, |r| {
            r.resize(width as u32, height as u32);
            Ok(())
        })
    });
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeInfo(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jni::sys::jstring {
    jni_call(&mut env, std::ptr::null_mut(), |env| {
        let text = with_state(handle, |r| {
            let info = r.info();
            Ok(format!(
                "{} | Vulkan {} | {} | {}x{} | {}",
                info.device_name,
                info.api_version,
                info.color_format,
                info.width,
                info.height,
                if info.offscreen {
                    "offscreen"
                } else {
                    "windowed"
                }
            ))
        })?;
        let string = env
            .new_string(text)
            .map_err(|e| format!("new_string failed: {e}"))?;
        Ok(string.into_raw())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeWidth(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    jni_call(&mut env, 0, |_env| {
        with_state(handle, |r| Ok(r.size().0 as jint))
    })
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeHeight(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    jni_call(&mut env, 0, |_env| {
        with_state(handle, |r| Ok(r.size().1 as jint))
    })
}

// ---------------------------------------------------------------------------------------------
// Frame commands
// ---------------------------------------------------------------------------------------------

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeBeginFrame(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    params: JFloatArray<'_>,
) {
    jni_call(&mut env, (), |env| {
        let values = read_floats(env, &params)?;
        if values.len() < FRAME_PARAM_FLOATS {
            return Err(format!(
                "beginFrame expects {FRAME_PARAM_FLOATS} floats, got {}",
                values.len()
            ));
        }
        let up = Vec3::new(values[10], values[11], values[12]);
        let up = if up.length_squared() < 1e-8 {
            Vec3::Y
        } else {
            up
        };
        let mut camera = vitrona::Camera::new(
            Vec3::new(values[4], values[5], values[6]),
            Vec3::new(values[7], values[8], values[9]),
            up,
        );
        camera.fov_y = values[13].to_radians();
        camera.z_near = values[14].max(1e-4);
        camera.z_far = values[15].max(camera.z_near + 1e-3);
        // Experimental Crythst-shader integration: enable the procedural sky,
        // ACES tone mapping, shadows and a soft horizon blend. The 30-float
        // frame layout is kept unchanged; clear colour acts as the zenith,
        // fog colour as the horizon, and the mid sky is interpolated between.
        let clear = [values[0], values[1], values[2]];
        let horizon = [values[27], values[28], values[29]];
        let mid = [
            horizon[0] * 0.55 + clear[0] * 0.45,
            horizon[1] * 0.55 + clear[1] * 0.45,
            horizon[2] * 0.55 + clear[2] * 0.45,
        ];
        let frame_params = FrameParams {
            clear_color: [values[0], values[1], values[2], values[3]],
            camera,
            sun_direction: Vec3::new(values[16], values[17], values[18]),
            sun_intensity: values[19],
            sun_color: [values[20], values[21], values[22]],
            ambient: [values[23], values[24], values[25]],
            fog_density: values[26],
            fog_color: [values[27], values[28], values[29]],
            time: 0.0,
            sky_enabled: true,
            sky_horizon_color: horizon,
            sky_mid_color: mid,
            sky_zenith_color: clear,
            exposure: 1.0,
            tone_map: true,
            shadow_center: Vec3::ZERO,
            shadow_extent: 36.0,
            shadows_enabled: true,
        };
        with_state(handle, |r| {
            r.begin_frame(frame_params).map_err(|e| e.to_string())
        })
    });
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeDrawMesh(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    mesh_id: jint,
    model: JFloatArray<'_>,
    r: jfloat,
    g: jfloat,
    b: jfloat,
    a: jfloat,
    texture_id: jint,
    unlit: jboolean,
    emissive: jfloat,
    uv_scale: jfloat,
) {
    jni_call(&mut env, (), |env| {
        let matrix = read_floats(env, &model)?;
        if matrix.len() != 16 {
            return Err(format!(
                "drawMesh expects a 16-float matrix, got {}",
                matrix.len()
            ));
        }
        if mesh_id < 0 {
            return Err(format!("invalid mesh id {mesh_id}"));
        }
        let mut draw = MeshDraw::new(
            MeshId(mesh_id as u32),
            Mat4::from_cols_array(&[
                matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], matrix[5], matrix[6],
                matrix[7], matrix[8], matrix[9], matrix[10], matrix[11], matrix[12], matrix[13],
                matrix[14], matrix[15],
            ]),
        )
        .tint([r, g, b, a])
        .uv_scale(uv_scale);
        if texture_id >= 0 {
            draw = draw.texture(TextureId(texture_id as u32));
        }
        if unlit != 0 {
            draw = draw.unlit();
        }
        draw.emissive = emissive;
        with_state(handle, |r| r.draw_mesh(draw).map_err(|e| e.to_string()))
    });
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeCreateMesh(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    vertices: JFloatArray<'_>,
    indices: JIntArray<'_>,
) -> jint {
    jni_call(&mut env, -1, |env| {
        let vertex_data = read_floats(env, &vertices)?;
        if vertex_data.len() % VERTEX_FLOATS != 0 {
            return Err(format!(
                "vertex array length must be a multiple of {VERTEX_FLOATS}, got {}",
                vertex_data.len()
            ));
        }
        let mut parsed = Vec::with_capacity(vertex_data.len() / VERTEX_FLOATS);
        for chunk in vertex_data.chunks_exact(VERTEX_FLOATS) {
            parsed.push(Vertex3D::new(
                [chunk[0], chunk[1], chunk[2]],
                [chunk[3], chunk[4], chunk[5]],
                [chunk[6], chunk[7]],
                [chunk[8], chunk[9], chunk[10], chunk[11]],
            ));
        }
        let index_data = read_ints(env, &indices)?;
        if index_data.iter().any(|&i| i < 0) {
            return Err("index buffer contains negative indices".into());
        }
        let indices_u32: Vec<u32> = index_data.into_iter().map(|i| i as u32).collect();
        with_state(handle, |r| {
            r.create_mesh(&parsed, &indices_u32)
                .map(|id| id.0 as jint)
                .map_err(|e| e.to_string())
        })
    })
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeDestroyMesh(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    mesh_id: jint,
) {
    jni_call(&mut env, (), |_env| {
        if mesh_id < 0 {
            return Err(format!("invalid mesh id {mesh_id}"));
        }
        with_state(handle, |r| {
            r.destroy_mesh(MeshId(mesh_id as u32));
            Ok(())
        })
    });
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeCreateTexture(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    pixels: JByteArray<'_>,
    width: jint,
    height: jint,
    filter_mode: jint,
    wrap_mode: jint,
    format: jint,
) -> jint {
    jni_call(&mut env, -1, |env| {
        let data = env
            .convert_byte_array(&pixels)
            .map_err(|e| format!("convert_byte_array failed: {e}"))?;
        let filter = match filter_mode {
            0 => FilterMode::Linear,
            1 => FilterMode::Nearest,
            other => return Err(format!("unknown filter mode {other} (0=linear, 1=nearest)")),
        };
        let wrap = match wrap_mode {
            0 => WrapMode::ClampToEdge,
            1 => WrapMode::Repeat,
            2 => WrapMode::MirroredRepeat,
            other => {
                return Err(format!(
                    "unknown wrap mode {other} (0=clamp, 1=repeat, 2=mirror)"
                ))
            }
        };
        let format = match format {
            0 => TextureFormat::Rgba8Srgb,
            1 => TextureFormat::Rgba8Unorm,
            2 => TextureFormat::R8Unorm,
            other => {
                return Err(format!(
                    "unknown texture format {other} (0=RGBA8 sRGB, 1=RGBA8 unorm, 2=R8 unorm)"
                ))
            }
        };
        with_state(handle, |r| {
            r.create_texture(
                width.max(0) as u32,
                height.max(0) as u32,
                &data,
                TextureOptions {
                    format,
                    filter,
                    wrap,
                    generate_mipmaps: false,
                },
            )
            .map(|id| id.0 as jint)
            .map_err(|e| e.to_string())
        })
    })
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeDestroyTexture(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    texture_id: jint,
) {
    jni_call(&mut env, (), |_env| {
        if texture_id < 0 {
            return Err(format!("invalid texture id {texture_id}"));
        }
        with_state(handle, |r| {
            r.destroy_texture(TextureId(texture_id as u32));
            Ok(())
        })
    });
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeGuiRect(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    x: jfloat,
    y: jfloat,
    width: jfloat,
    height: jfloat,
    r: jfloat,
    g: jfloat,
    b: jfloat,
    a: jfloat,
) {
    jni_call(&mut env, (), |_env| {
        with_state(handle, |renderer| {
            renderer
                .draw_rect(x, y, width, height, [r, g, b, a])
                .map_err(|e| e.to_string())
        })
    });
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeGuiImage(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    texture_id: jint,
    x: jfloat,
    y: jfloat,
    width: jfloat,
    height: jfloat,
    u0: jfloat,
    v0: jfloat,
    u1: jfloat,
    v1: jfloat,
    r: jfloat,
    g: jfloat,
    b: jfloat,
    a: jfloat,
) {
    jni_call(&mut env, (), |_env| {
        if texture_id < 0 {
            return Err(format!("invalid texture id {texture_id}"));
        }
        with_state(handle, |renderer| {
            renderer
                .draw_image_region(
                    TextureId(texture_id as u32),
                    x,
                    y,
                    width,
                    height,
                    [u0, v0, u1, v1],
                    [r, g, b, a],
                )
                .map_err(|e| e.to_string())
        })
    });
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeGuiText(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    x: jfloat,
    y: jfloat,
    text: JString<'_>,
    size: jfloat,
    r: jfloat,
    g: jfloat,
    b: jfloat,
    a: jfloat,
) -> jfloat {
    jni_call(&mut env, 0.0, |env| {
        let text = read_string(env, &text)?;
        with_state(handle, |renderer| {
            renderer
                .draw_text(x, y, &text, size, [r, g, b, a])
                .map_err(|e| e.to_string())
        })
    })
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeMeasureText(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    text: JString<'_>,
    size: jfloat,
) -> jfloat {
    jni_call(&mut env, 0.0, |env| {
        let text = read_string(env, &text)?;
        with_state(handle, |r| Ok(r.measure_text(&text, size)))
    })
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeEndFrame(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    jni_call(&mut env, -1, |_env| {
        with_state(handle, |r| {
            let outcome = r.end_frame().map_err(|e| e.to_string())?;
            Ok(match outcome {
                FrameOutcome::Offscreen { .. } => OUTCOME_OFFSCREEN,
                FrameOutcome::Presented { .. } => OUTCOME_PRESENTED,
                FrameOutcome::SwapchainOutOfDate => OUTCOME_OUT_OF_DATE,
                FrameOutcome::Skipped => OUTCOME_SKIPPED,
            })
        })
    })
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativeCopyPixels(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    dst: JByteArray<'_>,
) -> jint {
    jni_call(&mut env, -1, |env| {
        let pixels = with_state(handle, |r| {
            r.pixels()
                .map(|p| p.to_vec())
                .ok_or_else(|| "no offscreen frame has been rendered yet".to_string())
        })?;
        let dst_len = env
            .get_array_length(&dst)
            .map_err(|e| format!("get_array_length failed: {e}"))? as usize;
        if dst_len < pixels.len() {
            return Err(format!(
                "destination byte array is too small: {} < {}",
                dst_len,
                pixels.len()
            ));
        }
        env.set_byte_array_region(&dst, 0, as_jbytes(&pixels))
            .map_err(|e| format!("set_byte_array_region failed: {e}"))?;
        Ok(pixels.len() as jint)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_vitrona_VitronaNative_nativePixels(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jbyteArray {
    jni_call(&mut env, std::ptr::null_mut(), |env| {
        let pixels = with_state(handle, |r| {
            r.pixels()
                .map(|p| p.to_vec())
                .ok_or_else(|| "no offscreen frame has been rendered yet".to_string())
        })?;
        let array = env
            .new_byte_array(pixels.len() as jsize)
            .map_err(|e| format!("new_byte_array failed: {e}"))?;
        if !pixels.is_empty() {
            env.set_byte_array_region(&array, 0, as_jbytes(&pixels))
                .map_err(|e| format!("set_byte_array_region failed: {e}"))?;
        }
        Ok(array.into_raw())
    })
}
