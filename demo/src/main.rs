//! Vitrona demo hub.
//!
//! Three scenes are available:
//! * `wilds` (default): a bright stylized wildlands meadow (vibrant chunky GPU grass, giant
//!   spotted mushrooms, round trees, a blossom tree, glowing crystals, oversized flowers, drifting
//!   spores and puffy clouds) inspired by the mood of playful ranch/adventure games.
//! * `grass`: realistic grass meadow with tufted blades, wind, trees, boulders, procedural sky,
//!   directional PCF shadows and ACES tone mapping.
//! * `showcase`: procedural 3D showcase (grid floor, torus rings, glowing core, pillars, orbs).
//!
//! * Interactive (default): opens a window with `winit`.
//! * Headless: `vitrona-demo --headless out.png --scene grass [--size WxH] [--time T]` renders
//!   one frame to a PNG using the offscreen renderer (works without a display server).

mod grass;
mod scene;
mod wilds;

use grass::{GrassScene, GrassView, GRASS_PRESETS};
use scene::{DemoScene, DemoView, LIGHTING_PRESETS};
use std::collections::VecDeque;
use std::error::Error;
use std::io::BufWriter;
use std::sync::Arc;
use std::time::Instant;
use vitrona::{FrameOutcome, Renderer, RendererOptions};
use wilds::{wilds_presets, WildsScene, WildsView};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SceneKind {
    Wilds,
    Grass,
    Showcase,
}

// -------------------------------------------------------------------------------------------
// Command line
// -------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Args {
    scene: SceneKind,
    headless: bool,
    output: String,
    width: u32,
    height: u32,
    time: f32,
    preset: Option<usize>,
    validation: bool,
    vsync: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            scene: SceneKind::Wilds,
            headless: false,
            output: "vitrona_demo.png".into(),
            width: 1280,
            height: 720,
            time: 4.0,
            preset: None,
            validation: cfg!(debug_assertions),
            vsync: true,
        }
    }
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut args = Args::default();
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--scene" => {
                    let value = it.next().ok_or("--scene requires grass or showcase")?;
                    args.set_scene(&value)?;
                }
                "--wilds" | "--wild" => args.scene = SceneKind::Wilds,
                "--grass" => args.scene = SceneKind::Grass,
                "--showcase" => args.scene = SceneKind::Showcase,
                "--headless" => {
                    args.headless = true;
                    if let Some(next) = it.next() {
                        if next.starts_with("--") {
                            if let Some(v) = next.strip_prefix("--size=") {
                                args.set_size(v)?;
                            } else if let Some(v) = next.strip_prefix("--time=") {
                                args.time = v.parse().map_err(|_| "invalid --time value")?;
                            } else if let Some(v) = next.strip_prefix("--preset=") {
                                args.preset =
                                    Some(v.parse().map_err(|_| "invalid --preset value")?);
                            } else if let Some(v) = next.strip_prefix("--scene=") {
                                args.set_scene(v)?;
                            }
                        } else {
                            args.output = next;
                        }
                    }
                }
                "--size" | "-s" => {
                    let value = it.next().ok_or("--size requires WxH")?;
                    args.set_size(&value)?;
                }
                "--time" | "-t" => {
                    let value = it.next().ok_or("--time requires seconds")?;
                    args.time = value.parse().map_err(|_| "invalid --time value")?;
                }
                "--preset" | "-p" => {
                    let value = it.next().ok_or("--preset requires an index")?;
                    args.preset = Some(value.parse().map_err(|_| "invalid --preset value")?);
                }
                "--validation" => args.validation = true,
                "--no-validation" => args.validation = false,
                "--no-vsync" => args.vsync = false,
                "--help" | "-h" => {
                    println!(
                        "vitrona-demo [--scene wilds|grass|showcase] [--headless [OUTPUT.png]] [--size WxH] [--time SECONDS] [--preset N] [--no-validation] [--no-vsync]\n  wilds moods:      0 Sunny Wilds, 1 Golden Wilds, 2 Dreamy Dusk (default 0)\n  grass presets:    0 Golden Hour, 1 Noon, 2 Overcast, 3 Sunset (default 0)\n  showcase presets: 0 Dawn, 1 Noon, 2 Dusk, 3 Neon, 4 Arctic (default 2)"
                    );
                    std::process::exit(0);
                }
                other => {
                    if let Some(v) = other.strip_prefix("--size=") {
                        args.set_size(v)?;
                    } else if let Some(v) = other.strip_prefix("--time=") {
                        args.time = v.parse().map_err(|_| "invalid --time value")?;
                    } else if let Some(v) = other.strip_prefix("--preset=") {
                        args.preset = Some(v.parse().map_err(|_| "invalid --preset value")?);
                    } else if let Some(v) = other.strip_prefix("--scene=") {
                        args.set_scene(v)?;
                    } else if other.starts_with("--") {
                        return Err(format!("unknown option: {other}"));
                    } else {
                        args.headless = true;
                        args.output = other.to_string();
                    }
                }
            }
        }
        Ok(args)
    }

    fn set_scene(&mut self, value: &str) -> Result<(), String> {
        self.scene = match value.to_ascii_lowercase().as_str() {
            "wilds" | "wild" | "wildlands" | "slime" => SceneKind::Wilds,
            "grass" | "meadow" => SceneKind::Grass,
            "showcase" => SceneKind::Showcase,
            other => {
                return Err(format!(
                    "unknown scene '{other}' (expected wilds, grass or showcase)"
                ))
            }
        };
        Ok(())
    }

    fn set_size(&mut self, value: &str) -> Result<(), String> {
        let (w, h) = value
            .split_once(['x', 'X'])
            .ok_or("size must look like 1280x720")?;
        self.width = w.parse().map_err(|_| "invalid width")?;
        self.height = h.parse().map_err(|_| "invalid height")?;
        Ok(())
    }

    fn options(&self) -> RendererOptions {
        RendererOptions {
            validation: self.validation,
            vsync: self.vsync,
            // The meadow demo generates 120k blades; other scenes keep the compact default.
            max_grass_blades: if matches!(self.scene, SceneKind::Grass | SceneKind::Wilds) {
                131_072
            } else {
                vitrona::MAX_GRASS_BLADES
            },
        }
    }
}

// -------------------------------------------------------------------------------------------
// PNG helper
// -------------------------------------------------------------------------------------------

fn write_png(path: &str, width: u32, height: u32, rgba: &[u8]) -> Result<(), Box<dyn Error>> {
    let file = std::fs::File::create(path)?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder.write_header()?;
    png_writer.write_image_data(rgba)?;
    Ok(())
}

// -------------------------------------------------------------------------------------------
// Headless mode
// -------------------------------------------------------------------------------------------

fn run_headless(args: &Args) -> Result<(), Box<dyn Error>> {
    let (width, height) = (args.width.max(1), args.height.max(1));
    let mut renderer = Renderer::new_offscreen_with(width, height, args.options())?;
    println!("{}", renderer_info_line(&renderer));

    // A plausible frame-time history for the HUD graph in offline captures.
    let history: Vec<f32> = (0..60)
        .map(|i| 16.7 + (i as f32 * 0.73).sin() * 1.1 + (i as f32 * 0.21).cos() * 2.2)
        .collect();

    let outcome = match args.scene {
        SceneKind::Wilds => {
            let scene = WildsScene::new(&mut renderer)?;
            let mut view = WildsView::default();
            if let Some(preset) = args.preset {
                view.preset_index = preset.min(wilds_presets().len() - 1);
            }
            let mut outcome = None;
            for _ in 0..2 {
                let previous_stats = renderer.last_stats();
                let params = scene.frame_params(&view, args.time);
                renderer.begin_frame(params)?;
                scene.draw_world(&mut renderer, args.time)?;
                scene.draw_gui(
                    &mut renderer,
                    &view,
                    width as f32,
                    height as f32,
                    60.0,
                    16.7,
                    &history,
                    previous_stats,
                    true,
                )?;
                outcome = Some(renderer.end_frame()?);
            }
            outcome
        }
        SceneKind::Grass => {
            let scene = GrassScene::new(&mut renderer)?;
            let mut view = GrassView::default();
            if let Some(preset) = args.preset {
                view.preset_index = preset.min(GRASS_PRESETS.len() - 1);
            }
            let mut outcome = None;
            // Render twice: the second frame's HUD displays the first frame's real statistics.
            for _ in 0..2 {
                let previous_stats = renderer.last_stats();
                let params = scene.frame_params(&view, args.time);
                renderer.begin_frame(params)?;
                scene.draw_world(&mut renderer, args.time)?;
                scene.draw_gui(
                    &mut renderer,
                    &view,
                    width as f32,
                    height as f32,
                    60.0,
                    16.7,
                    &history,
                    previous_stats,
                    true,
                )?;
                outcome = Some(renderer.end_frame()?);
            }
            outcome
        }
        SceneKind::Showcase => {
            let scene = DemoScene::new(&mut renderer)?;
            let mut view = DemoView::default();
            if let Some(preset) = args.preset {
                view.preset_index = preset.min(LIGHTING_PRESETS.len() - 1);
            }
            let mut outcome = None;
            for _ in 0..2 {
                let previous_stats = renderer.last_stats();
                let params = scene.frame_params(&view, args.time);
                renderer.begin_frame(params)?;
                scene.draw_world(&mut renderer, args.time)?;
                scene.draw_gui(
                    &mut renderer,
                    &view,
                    width as f32,
                    height as f32,
                    60.0,
                    16.7,
                    &history,
                    previous_stats,
                    true,
                )?;
                outcome = Some(renderer.end_frame()?);
            }
            outcome
        }
    };
    println!("frame outcome: {outcome:?}");
    let pixels = renderer
        .pixels()
        .ok_or("renderer did not produce offscreen pixels")?;
    write_png(&args.output, width, height, pixels)?;
    println!("wrote {} ({width}x{height})", args.output);
    Ok(())
}

fn renderer_info_line(renderer: &Renderer) -> String {
    let info = renderer.info();
    format!(
        "Vitrona on {} (Vulkan {}), format {}",
        info.device_name, info.api_version, info.color_format
    )
}

// -------------------------------------------------------------------------------------------
// Interactive mode
// -------------------------------------------------------------------------------------------

#[derive(Default)]
struct HeldKeys {
    w: bool,
    a: bool,
    s: bool,
    d: bool,
}

enum SceneState {
    Showcase { scene: DemoScene, view: DemoView },
    Grass { scene: GrassScene, view: GrassView },
    Wilds { scene: WildsScene, view: WildsView },
}

impl SceneState {
    fn window_title(&self) -> &'static str {
        match self {
            SceneState::Showcase { .. } => "Vitrona Demo - Renderer Showcase",
            SceneState::Grass { .. } => "Vitrona Demo - Meadow",
            SceneState::Wilds { .. } => "Vitrona Demo - Wildlands",
        }
    }

    fn auto_orbit(&self) -> bool {
        match self {
            SceneState::Showcase { view, .. } => view.auto_orbit,
            SceneState::Grass { view, .. } => view.auto_orbit,
            SceneState::Wilds { view, .. } => view.auto_orbit,
        }
    }

    fn advance_orbit(&mut self, delta: f32) {
        match self {
            SceneState::Showcase { view, .. } => view.yaw += delta * 0.12,
            SceneState::Grass { view, .. } => view.yaw += delta * 0.055,
            SceneState::Wilds { view, .. } => view.yaw += delta * 0.050,
        }
    }

    fn pan(&mut self, forward: f32, right: f32, dt: f32) {
        match self {
            SceneState::Showcase { view, .. } => view.pan(forward, right, dt),
            SceneState::Grass { view, .. } => view.pan(forward, right, dt),
            SceneState::Wilds { view, .. } => view.pan(forward, right, dt),
        }
    }

    fn orbit_drag(&mut self, dx: f32, dy: f32) {
        match self {
            SceneState::Showcase { view, .. } => view.orbit_drag(dx, dy),
            SceneState::Grass { view, .. } => view.orbit_drag(dx, dy),
            SceneState::Wilds { view, .. } => view.orbit_drag(dx, dy),
        }
    }

    fn zoom(&mut self, scroll: f32) {
        match self {
            SceneState::Showcase { view, .. } => view.zoom(scroll),
            SceneState::Grass { view, .. } => view.zoom(scroll),
            SceneState::Wilds { view, .. } => view.zoom(scroll),
        }
    }

    fn toggle_auto_orbit(&mut self) {
        match self {
            SceneState::Showcase { view, .. } => view.auto_orbit = !view.auto_orbit,
            SceneState::Grass { view, .. } => view.auto_orbit = !view.auto_orbit,
            SceneState::Wilds { view, .. } => view.auto_orbit = !view.auto_orbit,
        }
    }

    fn reset_view(&mut self) {
        match self {
            SceneState::Showcase { view, .. } => view.reset(),
            SceneState::Grass { view, .. } => view.reset(),
            SceneState::Wilds { view, .. } => view.reset(),
        }
    }

    fn set_preset(&mut self, index: usize) {
        match self {
            SceneState::Showcase { view, .. } => {
                view.preset_index = index.min(LIGHTING_PRESETS.len() - 1);
            }
            SceneState::Grass { view, .. } => {
                view.preset_index = index.min(GRASS_PRESETS.len() - 1);
            }
            SceneState::Wilds { view, .. } => {
                view.preset_index = index.min(wilds_presets().len() - 1);
            }
        }
    }
}

struct App {
    args: Args,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    scene: Option<SceneState>,
    keys: HeldKeys,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    start: Instant,
    last_frame: Instant,
    smoothed_ms: f32,
    fps: f32,
    history: VecDeque<f32>,
}

impl App {
    fn new(args: Args) -> Self {
        Self {
            args,
            window: None,
            renderer: None,
            scene: None,
            keys: HeldKeys::default(),
            dragging: false,
            last_cursor: None,
            start: Instant::now(),
            last_frame: Instant::now(),
            smoothed_ms: 16.7,
            fps: 60.0,
            history: VecDeque::from(vec![16.7f32; 60]),
        }
    }

    fn render(&mut self) {
        let Some(window) = self.window.as_ref().map(Arc::clone) else {
            return;
        };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }

        let now = Instant::now();
        let dt = (now.duration_since(self.last_frame).as_secs_f32()).clamp(0.0001, 0.1);
        self.last_frame = now;
        let time = now.duration_since(self.start).as_secs_f32();

        // Frame timing (exponential moving average).
        let frame_ms = dt * 1000.0;
        self.history.push_back(frame_ms);
        if self.history.len() > 60 {
            self.history.pop_front();
        }
        self.smoothed_ms = self.smoothed_ms * 0.9 + frame_ms * 0.1;
        self.fps = 1000.0 / self.smoothed_ms.max(0.001);

        let forward = (self.keys.w as i32 - self.keys.s as i32) as f32;
        let right = (self.keys.d as i32 - self.keys.a as i32) as f32;
        let dragging = self.dragging;
        let fps = self.fps;
        let smoothed_ms = self.smoothed_ms;
        let history: Vec<f32> = self.history.iter().copied().collect();

        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        let Some(scene_state) = self.scene.as_mut() else {
            return;
        };

        if scene_state.auto_orbit() && !dragging {
            scene_state.advance_orbit(dt);
        }
        if forward != 0.0 || right != 0.0 {
            scene_state.pan(forward, right, dt);
        }

        let previous_stats = renderer.last_stats();
        let width = size.width as f32;
        let height = size.height as f32;
        let draw_result = match scene_state {
            SceneState::Showcase { scene, view } => {
                let params = scene.frame_params(view, time);
                renderer
                    .begin_frame(params)
                    .map_err(|e| e.to_string())
                    .and_then(|_| {
                        scene
                            .draw_world(renderer, time)
                            .map_err(|e| e.to_string())?;
                        scene
                            .draw_gui(
                                renderer,
                                view,
                                width,
                                height,
                                fps,
                                smoothed_ms,
                                &history,
                                previous_stats,
                                false,
                            )
                            .map_err(|e| e.to_string())
                    })
            }
            SceneState::Grass { scene, view } => {
                let params = scene.frame_params(view, time);
                renderer
                    .begin_frame(params)
                    .map_err(|e| e.to_string())
                    .and_then(|_| {
                        scene
                            .draw_world(renderer, time)
                            .map_err(|e| e.to_string())?;
                        scene
                            .draw_gui(
                                renderer,
                                view,
                                width,
                                height,
                                fps,
                                smoothed_ms,
                                &history,
                                previous_stats,
                                false,
                            )
                            .map_err(|e| e.to_string())
                    })
            }
            SceneState::Wilds { scene, view } => {
                let params = scene.frame_params(view, time);
                renderer
                    .begin_frame(params)
                    .map_err(|e| e.to_string())
                    .and_then(|_| {
                        scene
                            .draw_world(renderer, time)
                            .map_err(|e| e.to_string())?;
                        scene
                            .draw_gui(
                                renderer,
                                view,
                                width,
                                height,
                                fps,
                                smoothed_ms,
                                &history,
                                previous_stats,
                                false,
                            )
                            .map_err(|e| e.to_string())
                    })
            }
        };
        if let Err(error) = draw_result {
            log::error!("draw error: {error}");
            return;
        }
        match renderer.end_frame() {
            Ok(FrameOutcome::Presented { .. }) => {}
            Ok(FrameOutcome::Skipped) => {}
            Ok(FrameOutcome::SwapchainOutOfDate) => {}
            Ok(other) => log::debug!("unexpected outcome: {other:?}"),
            Err(error) => log::error!("end_frame failed: {error}"),
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title("Vitrona Demo")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                log::error!("failed to create window: {error}");
                event_loop.exit();
                return;
            }
        };
        let size = window.inner_size();
        let mut renderer = match Renderer::new_windowed_with(
            window.as_ref(),
            size.width.max(1),
            size.height.max(1),
            self.args.options(),
        ) {
            Ok(renderer) => renderer,
            Err(error) => {
                eprintln!("failed to create Vitrona renderer: {error}");
                event_loop.exit();
                return;
            }
        };
        println!("{}", renderer_info_line(&renderer));
        let scene_state = match self.args.scene {
            SceneKind::Wilds => {
                let scene = match WildsScene::new(&mut renderer) {
                    Ok(scene) => scene,
                    Err(error) => {
                        eprintln!("failed to create wilds scene: {error}");
                        event_loop.exit();
                        return;
                    }
                };
                let mut view = WildsView::default();
                if let Some(preset) = self.args.preset {
                    view.preset_index = preset.min(wilds_presets().len() - 1);
                }
                SceneState::Wilds { scene, view }
            }
            SceneKind::Grass => {
                let scene = match GrassScene::new(&mut renderer) {
                    Ok(scene) => scene,
                    Err(error) => {
                        eprintln!("failed to create grass scene: {error}");
                        event_loop.exit();
                        return;
                    }
                };
                let mut view = GrassView::default();
                if let Some(preset) = self.args.preset {
                    view.preset_index = preset.min(GRASS_PRESETS.len() - 1);
                }
                SceneState::Grass { scene, view }
            }
            SceneKind::Showcase => {
                let scene = match DemoScene::new(&mut renderer) {
                    Ok(scene) => scene,
                    Err(error) => {
                        eprintln!("failed to create showcase scene: {error}");
                        event_loop.exit();
                        return;
                    }
                };
                let mut view = DemoView::default();
                if let Some(preset) = self.args.preset {
                    view.preset_index = preset.min(LIGHTING_PRESETS.len() - 1);
                }
                SceneState::Showcase { scene, view }
            }
        };
        let _ = window.set_title(scene_state.window_title());
        self.renderer = Some(renderer);
        self.scene = Some(scene_state);
        self.window = Some(window);
        let now = Instant::now();
        self.start = now;
        self.last_frame = now;
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                self.render();
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.dragging = state == ElementState::Pressed;
                self.last_cursor = None;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging {
                    if let Some((lx, ly)) = self.last_cursor {
                        if let Some(scene) = self.scene.as_mut() {
                            scene.orbit_drag((position.x - lx) as f32, (position.y - ly) as f32);
                        }
                    }
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.04,
                };
                if let Some(scene) = self.scene.as_mut() {
                    scene.zoom(scroll);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyW => self.keys.w = pressed,
                        KeyCode::KeyA => self.keys.a = pressed,
                        KeyCode::KeyS => self.keys.s = pressed,
                        KeyCode::KeyD => self.keys.d = pressed,
                        _ => {}
                    }
                    if pressed && !event.repeat {
                        match code {
                            KeyCode::Escape => event_loop.exit(),
                            KeyCode::Space => {
                                if let Some(scene) = self.scene.as_mut() {
                                    scene.toggle_auto_orbit();
                                }
                            }
                            KeyCode::KeyR => {
                                if let Some(scene) = self.scene.as_mut() {
                                    scene.reset_view();
                                }
                            }
                            KeyCode::Digit1
                            | KeyCode::Digit2
                            | KeyCode::Digit3
                            | KeyCode::Digit4
                            | KeyCode::Digit5
                            | KeyCode::Digit6
                            | KeyCode::Digit7
                            | KeyCode::Digit8
                            | KeyCode::Digit9 => {
                                if let Some(scene) = self.scene.as_mut() {
                                    let index = match code {
                                        KeyCode::Digit1 => 0,
                                        KeyCode::Digit2 => 1,
                                        KeyCode::Digit3 => 2,
                                        KeyCode::Digit4 => 3,
                                        KeyCode::Digit5 => 4,
                                        KeyCode::Digit6 => 5,
                                        KeyCode::Digit7 => 6,
                                        KeyCode::Digit8 => 7,
                                        _ => 8,
                                    };
                                    scene.set_preset(index);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::Focused(false) => {
                self.keys = HeldKeys::default();
                self.dragging = false;
                self.last_cursor = None;
            }
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let args = match Args::parse() {
        Ok(args) => args,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(2);
        }
    };
    if args.headless {
        return run_headless(&args);
    }

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(args);
    event_loop.run_app(&mut app)?;
    Ok(())
}
