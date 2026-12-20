# Vitrona

一个受 [vulkano](https://github.com/vulkano-rs/vulkano) 启发的轻量级 Rust Vulkan 游戏渲染库，包含：

- **3D 渲染**：网格、纹理、方向光阴影贴图（PCF 软阴影）、程序化天空与云层、指数雾、ACES 色调映射、镜面/半透明植被光照、风动画、mipmap；
- **Full GPU-driven 渲染**：场景对象放入 SSBO，compute shader 做相机/阴影视锥剔除并生成 `vkCmdDrawIndexedIndirect` 命令；草地完全由 compute shader 逐帧程序化生成（131,072 根草叶、丛簇结构、风动画、原子压缩、可见性剔除），CPU 每帧对 3D 只提交 6 次间接绘制调用（0 次逐对象绘制）；
- **2D GUI 渲染**：像素坐标（左上角原点）矩形、图片/子区域、抗锯齿文字（内置字体图集）；
- **两种目标**：窗口（swapchain，`winit` 可选）或无窗口离屏渲染（RGBA8 回读，适合测试 / CI / JNI）；
- **JNI 桥**：`vitrona-jni` + `org.vitrona.VitronaNative`，方便后续接入 Minecraft 等 Java 项目；
- **Demo**：默认是**风格化荒野草地**（明亮高饱和草地 + 9 棵圆润的绿/粉花/金色树，GPU-driven，3 套氛围预设）；另有写实草地 `--scene grass` 与通用 Showcase `--scene showcase`。

![wildlands headless](docs/wilds_headless.png)

> Wildlands 交互窗口（KDE Wayland + XWayland，1920×1080，约 84 FPS）：`docs/wilds_window.png`
>
> 其他氛围：`docs/wilds_golden.png`、`docs/wilds_dusk.png`；写实草地：`docs/demo_grass_headless.png`、`docs/demo_grass_window.png`；Showcase：`docs/demo_headless.png`、`docs/demo_window.png`；程序化天空：`docs/sky_example.png`

---

## 1. 参考的开源库（已拉取到本地）

| 项目 | 地址 | 协议 | 本地位置 | 版本 |
|------|------|------|----------|------|
| **vulkano** | <https://github.com/vulkano-rs/vulkano> | MIT / Apache-2.0 | `reference/vulkano/`（不纳入本仓库，克隆命令见 `reference/README.md`） | commit `eefd3cb50e67e8ca2fa4780aa62a6ef7f5f593f8`（2026-12-15，master，Cargo 版本 0.35） |

vulkano 的 MIT 协议副本保留在 `reference/vulkano/LICENSE-MIT`（另见 `reference/vulkano/LICENSE-APACHE`）。

### 从 vulkano 模仿/借鉴了什么

| vulkano 概念 | Vitrona 对应实现 |
|--------------|------------------|
| `VulkanLibrary` / `Instance` | `InstanceContext`（`Entry` + `Instance` + 可选 debug utils messenger） |
| `Arc<Device>` + `Queue` | `Arc<DeviceContext>`（物理/逻辑设备、队列、内存类型选择、上传命令池） |
| `Buffer` / `Subbuffer` | `buffer::Buffer`（RAII，host-visible 持久映射 / device-local + staging 上传） |
| `Image` / `ImageView` | `image::GpuImage`（RAII + 默认 view + layout barrier + mipmap blit 链） |
| `single_pass_renderpass!` | `pipeline::create_render_pass`（1 个 color + 1 个 depth 附件，显式 subpass dependency）；另有阴影 pass `create_shadow_render_pass` |
| `GraphicsPipeline` builder | `pipeline::create_pipeline_3d / create_pipeline_2d / create_shadow_pipeline / create_sky_pipeline` |
| `PipelineLayout` + push constants | 3D/阴影：128 字节 push constants（model + tint + params + extra）；2D：12 字节 |
| `DescriptorSet` + pool | 每个纹理分配 3D/2D 两套 set；3D set 含 UBO、纹理、阴影贴图三个绑定；pool 支持 `FREE_DESCRIPTOR_SET` |
| `acquire_next_image` + `GpuFuture` 同步 | 每帧 fence + `image_available` 信号量 + 每 swapchain 图像 `render_finished` 信号量；out-of-date 自动重建 |
| `Vertex` trait | `Vertex3D`（`bytemuck::Pod`，48 字节交错布局） |

**和 vulkano 的差异**：Vitrona 直接基于 `ash`（原始 Vulkan 绑定）实现，体量小得多，没有自动生成层/宏/着色器反射；它更高层、更聚焦游戏所需的 3D 场景 + 2D HUD + 阴影/天空 + 离屏回读 + JNI。核心库不依赖 `winit`（窗口通过 `raw-window-handle` 传入）。

### 1.1 草地开源项目与 Slime Rancher 渲染调研

- 调研了 GodotGrass、grass-flow、gaia、GarrettGunnell/Grass、bevy_procedural_grass、HiZ_grass_culling 等开源草地项目（大多数为 MIT），借鉴了丛簇结构、视线方向加粗、法线圆化、多物种配色、种穗、背光透射、阵风+抖动等思路；详见 `docs/RESEARCH.md`。
- 关于 **Slime Rancher**：它是 Monomi Park 的闭源 Unity 游戏（初代 Unity 2019.4 内置管线，续作转向 Unity HDRP），无法直接读到源码或复用其资源。公开的逆向/Mod 文档（如 `JaxsonYorke/SlimeRancherVR` 的调研笔记）显示初代相机 FOV 75、远裁剪 2000，并在相机上使用 `SENaturalBloomAndDirtyLens`（Bloom + 脏镜头）、`SSAOPro`（屏幕空间 AO）、`StylizedFog`（风格化雾）等后处理。由此把本项目的 Wildlands 场景定位为：**明亮高饱和草地 + 圆润且有体积感的树**，关闭 ACES 以保留鲜艳色彩、加入大朵白云与明亮环境光；按你的要求只保留草和树，不加入其它生物/道具。

---

## 2. 目录结构

```
vitrona/                 核心库（crate: vitrona）
  src/
    lib.rs               公开 API / 预导出
    instance.rs          Instance、debug messenger、surface 扩展
    device.rs            物理/逻辑设备选择、queue、memory type、一次性提交
    buffer.rs            GPU buffer RAII + staging 上传
    image.rs             GPU image RAII + layout transition + 上传 + mipmap 生成
    pipeline.rs          render pass（主 pass + 阴影 pass）+ 3D/双面 3D/GPU 3D/2D/阴影/GPU 阴影/天空管线 + 3 条 compute 管线
    renderer.rs          Renderer：目标管理、GPU-driven 槽位/剔除/草叶 compute 录制、阴影/天空/3D/2D 录制、swapchain 重建
    mesh.rs              Vertex3D、内置 cube/plane/sphere
    camera.rs            透视相机（Vulkan 0..1 深度、Y 翻转）
    text.rs              DejaVuSansMono 图集（ASCII 32..126）
    error.rs             错误类型
  shaders/src/*.glsl     GLSL：scene、gui、shadow、sky、scene_gpu、shadow_gpu，
                         cull_objects、grass_generate、grass_finalize（comp）
  shaders/bin/*.spv      已编译 SPIR-V（已提交，构建时不需要 glslc）
  assets/fonts/          DejaVuSansMono.ttf + 许可证
  examples/hello.rs      最小离屏示例
  tests/offscreen.rs     离屏集成测试
vitrona-jni/             JNI 动态库（libvitrona_jni.so）
demo/                    Demo（草地场景 + Showcase；窗口交互 + headless PNG）
  src/grass.rs           写实草地场景（程序化贴图/地形/草叶/树/石头/野花/光照预设）
  src/scene.rs           通用 Showcase 场景
  src/main.rs            场景切换、CLI、winit 交互、HUD
java/                    Java 封装 VitronaNative + JNI Demo + 说明
reference/vulkano/       拉取到本地的 vulkano 参考源码
docs/                    截图、架构文档、开源草地项目调研 RESEARCH.md
scripts/                 辅助脚本（headless/Showcase/JNI/着色器编译）
```

---

## 3. 构建与运行

环境要求：Rust（已在 1.95 测试）、Vulkan 1.1+ 驱动（已在 AMD RADV / Mesa 26.3 测试）、JDK 21+（JNI 用，已在 OpenJDK 27 测试）。若本机 cargo 缓存已有依赖可加 `--offline`，无需网络。

```bash
# 构建整个 workspace
cargo build --workspace --offline

# 默认场景 = 风格化荒野草地（草 + 树）；无窗口渲染一张 PNG
cargo run -p vitrona-demo --offline -- --scene wilds --headless docs/wilds_headless.png --size 1280x720 --time 2.0 --preset 0
./scripts/run_demo_headless.sh

# 写实草地场景（GPU-driven 131k 草叶）
cargo run -p vitrona-demo --offline -- --scene grass --headless docs/demo_grass_headless.png --size 1280x720 --time 2.0 --preset 0
./scripts/run_grass_headless.sh

# 通用 Showcase 场景
./scripts/run_showcase_headless.sh

# 交互窗口 Demo（默认 wilds 场景；需要 X11 / Wayland）
cargo run -p vitrona-demo --offline
# 强制走 X11 示例 / 其它场景：
# WAYLAND_DISPLAY= DISPLAY=:1 cargo run -p vitrona-demo --offline
# cargo run -p vitrona-demo --offline -- --scene grass
# cargo run -p vitrona-demo --offline -- --scene showcase
# 关闭垂直同步：
# cargo run -p vitrona-demo --offline -- --no-vsync

# 运行测试（离屏渲染 / GUI / 资源创建销毁 / GPU-driven）
cargo test -p vitrona --offline
```

Demo 参数：

```
vitrona-demo [--scene wilds|grass|showcase] [--headless [OUTPUT.png]] [--size WxH] [--time SECONDS] [--preset N] [--no-validation] [--no-vsync]
  wilds moods:      0 Sunny Wilds, 1 Golden Wilds, 2 Dreamy Dusk (default 0)
  grass presets:    0 Golden Hour, 1 Noon, 2 Overcast, 3 Sunset (default 0)
  showcase presets: 0 Dawn, 1 Noon, 2 Dusk, 3 Neon, 4 Arctic (default 2)
```

交互操作：

| 输入 | 作用 |
|------|------|
| `W A S D` | 平移观察目标 |
| 鼠标左键拖动 | 旋转轨道相机 |
| 滚轮 | 缩放 |
| `1`-`3`（Wildlands）/ `1`-`4`（写实草地）/ `1`-`5`（Showcase） | 切换光照/氛围预设 |
| `Space` | 暂停/恢复自动环绕 |
| `R` | 重置视角（保留当前预设） |
| `Esc` | 退出 |

### Wildlands 场景（默认，风格化草地 + 树）

- **GPU 草地**：131,072 根草叶（4 段、10 顶点、8 三角形），复用 GPU-driven 管线；`grass_generate.comp` 在 `stylized` 模式下使用明亮高饱和的黄绿/青柠/翡翠/金色干草配色、更宽更高的叶片与更饱满的密度（fbm 裸土斑块保留率下限提高到 0.55）；5 叶一丛（tuft）向外扇出，带披针形轮廓、拱形弯垂、扭转、法线圆化、视线方向加粗、根部 AO、种穗与沿风向传播的阵风 + 叶尖抖动。
- **只保留草和树**：场景共 **19 个 GPU 对象**（地形 1 + 9 棵树 = 9 个树干 + 9 个树冠），5 个对象批次（地形 / 树干 / 绿冠 / 粉花冠 / 金冠）+ 1 次草叶绘制 = **6 次间接绘制**，0 次 CPU 逐对象绘制。
- **树**：CPU 生成一次自定义网格，GPU-driven 实例化绘制：
  - 树干 `build_trunk_mesh`：10 边 × 8 环的锥形圆柱，带根部外扩（root flare）、轻微弯曲和扭转，使用程序化树皮贴图；
  - 树冠 `build_canopy_mesh`：9 个位移球团合并成一个网格（每个球团带正弦凹凸 + 顶点色 AO 自上而下渐暗），在 GPU 上整棵树一次绘制，叶团相交处因深度测试形成蓬松轮廓；树冠随风轻微摇摆（CPU 更新模型矩阵）。
  - 三种树冠贴图：绿色、粉色花冠、金色；共 9 棵树（6 绿 + 2 粉 + 1 金）分布在 ±13 m 草甸上，投下实时阴影。
- **地面与天空**：512² 明亮手绘风地表贴图（Repeat + mipmap）、112×112 起伏地形（±50 m）；程序化三段渐变天空 + 5 层 fbm 大朵云（`smoothstep(0.38, 0.60)`）、太阳光晕/圆盘与抖动去条带。
- **光照**：关闭 ACES（`tone_map=false`）保留高饱和色彩；`Sunny Wilds`（默认阳光）、`Golden Wilds`、`Dreamy Dusk` 三套氛围预设改变太阳/环境光/天空/雾色。
- **HUD**：`GPU 6 indirect | 19 objects | max 1095516 tris`、FPS/帧时间/帧时间图、3 个氛围预设色卡。

### 写实草地场景（`--scene grass`）

保持写实方向：131,072 根草叶、5 叶丛簇、5 种物种配色（含花青素红褐与干草）、裸土斑块、树/岩石/野花共 116 个 GPU 对象、512² 腐殖土地表贴图、64×256 草叶细节贴图、ACES + 曝光、Golden Hour / Noon / Overcast / Sunset 四套光照；详见 `docs/RESEARCH.md` 与截图 `docs/demo_grass_headless.png`、`docs/demo_grass_window.png`。

### Showcase 场景（`--scene showcase`）

- 3D：44×44 平铺网格地面、两层金属圆环、发光八面体核心、10 根立柱、5 个轨道球体、26 个上升光点。
- 2D HUD：5 个光照预设（Dawn / Noon / Dusk / Neon / Arctic）。

---

## 4. 作为库使用

```toml
[dependencies]
vitrona = { path = "vitrona" }
```

### 4.1 离屏渲染（测试 / JNI / 截图）

```rust
use vitrona::{Camera, FrameParams, MeshDraw, MeshId, Renderer};
use vitrona::glam::{Mat4, Vec3};

fn main() -> vitrona::Result<()> {
    let mut renderer = Renderer::new_offscreen(640, 360)?;
    let texture = renderer.create_texture_rgba(2, 2, &[255; 16])?;

    let params = FrameParams {
        clear_color: [0.05, 0.08, 0.2, 1.0],
        camera: Camera::new(Vec3::new(3.0, 2.5, 4.0), Vec3::ZERO, Vec3::Y),
        sky_enabled: true,                       // 程序化天空 + 太阳光晕
        tone_map: true,
        exposure: 1.0,
        shadow_center: Vec3::ZERO,
        shadow_extent: 12.0,
        ..Default::default()
    };
    renderer.begin_frame(params)?;
    renderer.draw_mesh(
        MeshDraw::new(MeshId::CUBE, Mat4::IDENTITY)
            .texture(texture)
            .tint([0.9, 0.6, 0.3, 1.0]),
    )?;
    renderer.draw_mesh(MeshDraw::new(
        MeshId::PLANE,
        Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)) * Mat4::from_scale(Vec3::splat(8.0)),
    ))?;
    renderer.draw_rect(12.0, 12.0, 180.0, 40.0, [0.05, 0.06, 0.1, 0.8])?;
    renderer.draw_text(20.0, 20.0, "Hello Vitrona", 20.0, [1.0, 1.0, 1.0, 1.0])?;
    renderer.end_frame()?;

    let rgba: &[u8] = renderer.pixels().unwrap(); // width * height * 4, sRGB RGBA8
    println!("{} bytes", rgba.len());
    Ok(())
}
```

### 4.2 窗口渲染（winit 或任何实现 `HasDisplayHandle + HasWindowHandle` 的类型）

```rust
let mut renderer = vitrona::Renderer::new_windowed(&window, width, height)?;
// 窗口大小变化时：
renderer.resize(new_width, new_height);
// 每帧：
let stats = renderer.last_stats(); // 上一帧统计，可显示在 HUD 上
renderer.begin_frame(params)?;
renderer.draw_mesh(/* ... */)?;
renderer.draw_rect(/* ... */)?;
renderer.end_frame()?;
```

`Renderer::new_windowed_with(window, w, h, RendererOptions { validation, vsync })` 可配置是否请求 Khronos validation layer 以及是否 vsync（FIFO；关闭后优先 MAILBOX/IMMEDIATE）。

### 4.3 主要 API 速览

| API | 说明 |
|-----|------|
| `Renderer::new_offscreen(w, h)` / `new_windowed(&window, w, h)` | 创建渲染器（`*_with` 接受 `RendererOptions`） |
| `begin_frame(FrameParams)` / `end_frame() -> FrameOutcome` | 开始/提交一帧。帧内绘制调用必须先 `begin_frame` |
| `draw_mesh(MeshDraw)` | CPU 提交的 3D 绘制；`MeshDraw::new(mesh, model)` 支持 `.texture(id)` `.tint(rgba)` `.unlit()` `.uv_scale(s)` `.wind(strength)` `.specular(s)` `.translucency(s)` `.double_sided()` `.no_shadow_cast()`，另有 `emissive` 字段 |
| `draw_scene_gpu(&objects, &batches, grass)` | Full GPU-driven 整场景提交（见 4.4）：GPU 剔除 + 间接绘制 + 可选 GPU 程序化草地 |
| `draw_rect / draw_rect_outline` | 2D 纯色矩形（像素坐标，左上角原点；颜色 sRGB） |
| `draw_image / draw_image_region` | 2D 纹理 / 子区域绘制（uv `[u0,v0,u1,v1]`，v=0 在顶部） |
| `draw_text(x, y, text, size, color) -> width` | 2D 文本（`\n` 换行；ASCII 32..126，其它字符回退为 `?`） |
| `measure_text(text, size)` | 测量文本像素宽度（用于居中/布局） |
| `create_texture / create_texture_rgba / destroy_texture` | 创建/销毁纹理；`TextureOptions` 支持 `Rgba8Srgb` / `Rgba8Unorm` / `R8Unorm`、`Nearest`/`Linear`、Clamp/Repeat/Mirror、`generate_mipmaps`（线性 blit 生成完整 mip 链） |
| `create_mesh / destroy_mesh` | 自定义 `Vertex3D` 网格（position/normal/uv/color） |
| `MeshId::{CUBE, PLANE, SPHERE}` | 启动时自动创建的内置网格（ID 0/1/2） |
| `TextureId::{WHITE, FONT_ATLAS}` | 内置白色纹理（ID 0）与字体图集（ID 1） |
| `resize(w, h)` | 窗口：标记下一帧重建 swapchain（宽高为 0 时跳过渲染）；离屏：立即重建附件 |
| `pixels() -> Option<&[u8]>` | 离屏最近一帧 RGBA8 sRGB 像素（行紧凑，宽*4） |
| `info()`, `size()`, `is_offscreen()`, `last_stats()` | 设备/格式/尺寸/统计查询 |

`FrameParams` 关键字段：
- 基础：`clear_color`、`camera`、`sun_direction`、`sun_color`、`sun_intensity`、`ambient`、`fog_color`、`fog_density`、`time`（线性颜色空间）。
- 阴影：`shadows_enabled`、`shadow_center`（世界空间阴影体中心）、`shadow_extent`（正交阴影体半边长）。所有 `cast_shadows=true` 的 3D 网格都会写入阴影贴图，受光表面自动采样 PCF 阴影。
- 天空与色调映射：`sky_enabled`、`sky_horizon_color`、`sky_mid_color`、`sky_zenith_color`、`exposure`、`tone_map`（ACES filmic）。

颜色约定：
- 3D `clear_color`、`sun_color`、`ambient`、`fog_color`、天空三色、`MeshDraw.tint` 以及光照均为**线性空间**；渲染目标是 sRGB（swapchain 优先选 `*_SRGB`，离屏固定 `R8G8B8A8_SRGB`），写入时由硬件做线性→sRGB 编码。
- RGBA 纹理按 sRGB 存储（`Rgba8Srgb`）时采样自动解码到线性；2D GUI API 的颜色是 **sRGB**（着色器内转换到线性后再输出）。
- 离屏回读得到的字节就是可直接写入 PNG 的 sRGB RGBA8。

### 4.4 Full GPU-driven 渲染 API

除了逐网格的 `draw_mesh`（CPU 提交），Vitrona 提供整场景 GPU-driven 提交：

```rust
use vitrona::{GpuObject, GpuBatch, GpuGrassParams, MeshId, FrameParams, Renderer};
use vitrona::glam::{Mat4, Vec3};

renderer.begin_frame(params)?;
renderer.draw_scene_gpu(
    &[
        GpuObject::new(Mat4::IDENTITY, Vec3::ZERO, 40.0),                       // terrain
        GpuObject::new(Mat4::from_translation(Vec3::new(3.0, 1.0, 0.0)),       // cube 1
                       Vec3::new(3.0, 1.0, 0.0), 1.8)
            .tint([0.9, 0.4, 0.2, 1.0]),
        GpuObject::new(Mat4::from_translation(Vec3::new(-3.0, 1.0, 0.0)),       // cube 2
                       Vec3::new(-3.0, 1.0, 0.0), 1.8)
            .translucency(0.0)
            .no_shadow_cast(),
    ],
    &[
        GpuBatch { mesh: MeshId::PLANE, texture: Some(ground_tex), first_object: 0, object_count: 1 },
        GpuBatch { mesh: MeshId::CUBE,  texture: None,            first_object: 1, object_count: 2 },
    ],
    Some(GpuGrassParams {
        blade_count: 131_072,
        radius: 30.0,
        wind: 0.26,
        texture: Some(grass_detail_tex), // 可选草叶细节贴图（UV.x 横向、UV.y 根→尖）
        stylized: false,                 // true = 明亮高饱和的 Wildlands 风格调色板/更宽叶片
    }),
)?;
renderer.end_frame()?;
```

执行流程：
1. `GpuObject`（144 字节 POD：`model`、`tint`、`params`、`extra`、`bounds_center_radius`、`draw`）在 CPU 写入每帧槽位的持久映射 SSBO；`GpuBatch` 声明共享网格/贴图的连续对象区间，`draw[0..3]`（indexCount/firstIndex/vertexOffset）由 `draw_scene_gpu` 自动从网格填入，`draw[3]` 保留阴影投射标志。
2. 命令缓冲开头依次录制 compute：`cull_objects.comp`（每对象 1 线程，Gribb-Hartmann 六平面球体测试相机与阴影视锥，直接写出主/阴影两份间接命令，不可见对象 `instanceCount = 0`，`firstInstance = 对象下标`）；若提供草地，`cmd_fill_buffer` 清零计数器 → `grass_generate.comp`（程序化生成 + 风动画 + 双视锥剔除 + 原子压缩写入草叶顶点 SSBO 主/阴影区域）→ compute→compute 屏障 → `grass_finalize.comp`（1 线程把计数器转成两条间接命令）。
3. 屏障 `COMPUTE_SHADER/SHADER_WRITE → VERTEX_INPUT|DRAW_INDIRECT / VERTEX_ATTRIBUTE_READ|INDIRECT_COMMAND_READ`。
4. 阴影 pass：GPU 对象用 `shadow_gpu.vert`（从 SSBO 读模型矩阵、从 UBO 读光照矩阵）按批次 `vkCmdDrawIndexedIndirect`；草叶用阴影管线 + `light_view_proj` 一次间接绘制。
5. 主 pass：天空 → CPU 网格（如有）→ `scene_gpu.vert/frag` 按批次间接绘制对象（顶点着色器把 `gl_InstanceIndex` 以 flat varying 传给片元读取同一对象参数）→ 双面管线一次间接绘制草叶 → 2D GUI。
6. 每帧槽位资源在等待该槽位 fence 后才复用；间接命令与草叶顶点均由 GPU 写入，CPU 不读回、不逐对象提交。

约束与说明：
- 需要设备支持并启用 `VkPhysicalDeviceFeatures::drawIndirectFirstInstance`（AMD RADV / 主流桌面 GPU 均支持；不支持时 `draw_scene_gpu` 返回错误，仍可使用 CPU `draw_mesh` 路径）。
- 同一帧只能调用一次 `draw_scene_gpu`；`objects.len() <= MAX_GPU_OBJECTS (1024)`；草叶数会被 clamp 到 `RendererOptions::max_grass_blades`（默认 `MAX_GRASS_BLADES = 32768`，草地 Demo 设为 `131072` 以容纳 131,072 根草叶）；批次区间不得重叠。
- `GpuObject` 片元着色不参与草叶风动画（草叶风动画由 compute 生成顶点时烘焙）；对象使用包围球做剔除（偏保守，不会漏画）。
- `FrameStats` 新增 `gpu_indirect_draws`（主 pass 间接绘制次数）、`gpu_objects`、`gpu_triangles`（剔除前的上限三角形数）；`draw_calls_3d` 只统计 CPU 网格，`total_draw_calls()` 包含 GPU 间接绘制。

---

## 5. JNI 桥（为 Minecraft / JVM 集成准备）

JNI 目前提供**离屏渲染器**：Java 端构造每帧的 3D/2D 绘制指令，`endFrame()` 在原生 Vulkan 上渲染，`copyPixels(byte[])` 把 RGBA8 像素拷回 Java，之后可上传到 OpenGL 纹理 / `NativeImage` 等。Java API 在 `java/org/vitrona/VitronaNative.java`，原生实现位于 `vitrona-jni/src/lib.rs`。

```bash
cargo build -p vitrona-jni --offline
javac -d java/build java/org/vitrona/*.java
java -Djava.library.path=target/debug -cp java/build org.vitrona.JniDemo docs/jni_demo.png 960 540
# JDK 22+ 会提示 restricted method 警告，可加 --enable-native-access=ALL-UNNAMED
# 或直接：./scripts/test_jni.sh
```

输出示例（`docs/jni_demo.png`，由 Java 经 JNI 驱动 Vulkan 离屏渲染：棋盘格地面、立方体、橙球、自定义金字塔网格、阴影、纹理预览、2D 面板与文字）：

![jni demo](docs/jni_demo.png)

关键点：
- 句柄：`nativeCreateOffscreen` 返回 `long` 指针，后续所有调用带该句柄；原生侧用 `Mutex<Renderer>` 串行化，`close()` 后不可再用。
- `beginFrame(float[30])` 布局保持不变：`clear rgba(4) | eye(3) | target(3) | up(3) | fovDeg | near | far | sunDir(3) | sunIntensity | sunColor(3) | ambient(3) | fogDensity | fogColor(3)`（颜色线性；`up` 传 0 表示 +Y）。阴影默认开启（以原点为中心、半径 20 m），其它新字段（天空/色调映射/曝光）使用 Rust 侧默认值。
- `drawMesh(meshId, model16列主序, r,g,b,a, textureId(-1=白纹理), unlit, emissive, uvScale)`。JNI 绘制调用默认 `cast_shadows=true`，因此立方体/球/自定义网格会投下实时阴影。
- `createMesh(float[] vertices, int[] indices)`：每顶点 12 个 float：position3 + normal3 + uv2 + color4。
- `createTexture(byte[], w, h, filter, wrap, format)`（JNI 侧暂不生成 mipmap）；`guiRect / guiImage / guiImageRegion / guiText / measureText`；`resize`；`pixels()` / `copyPixels(byte[])`。
- 线程：原生调用可放在独立渲染线程，Java 渲染线程只做“取最新帧 → 上传 GL 纹理”。后续可升级为 Vulkan/GL 外部内存共享或直接给 GLFW 窗口句柄创建 swapchain，避免 CPU 回读。更详细的 Minecraft 接入思路见 `java/README.md`。

---

## 6. 测试与验证情况

- `cargo test -p vitrona --offline`：6 个离屏集成测试 + 1 个文档测试全部通过（`gpu_driven_scene_and_grass` 覆盖 GPU 对象剔除、间接绘制、GPU 草地生成、天空/阴影/色调映射）。
- Wildlands 场景离屏（GPU-driven）：AMD Radeon Graphics (RADV REMBRANDT, Vulkan 1.4.363) 渲染 1280×720 PNG；`FrameStats`：`draw_calls_3d = 0`、`gpu_indirect_draws = 6`、`gpu_objects = 19`、`gpu_triangles = 1,095,516`（上限，实际由 GPU 剔除）、`draw_calls_2d = 18`（见 `docs/wilds_headless.png`）。
- Wildlands 交互窗口：KDE Plasma Wayland + XWayland（X11）、`B8G8R8A8_SRGB` swapchain、1280×720 逻辑窗口（1.5 倍缩放 → 1920×1080），实测 **约 83.6 FPS（12.0 ms/帧，vsync 开启，AMD Rembrandt 集显）**（见 `docs/wilds_window.png`）。
- 写实草地离屏（GPU-driven）：`gpu_indirect_draws = 6`、`gpu_objects = 116`、`gpu_triangles = 1,088,448`、`draw_calls_2d = 20`（`docs/demo_grass_headless.png`）；交互窗口 1920×1080 约 96 FPS（`docs/demo_grass_window.png`）。
- Showcase 场景（CPU 路径）：55 次 3D 绘制 + 23 次 2D 绘制、10,570 个三角形（`docs/demo_headless.png`）。
- JNI：`org.vitrona.JniDemo` 通过（CPU 路径 + 实时阴影），校验离屏帧、`pixels()`、`resize()`、自定义网格/纹理与文字绘制（`docs/jni_demo.png`）。
- 验证层：本机未安装 `VK_LAYER_KHRONOS_validation`，代码在可用时会自动启用（debug 构建默认请求）；实际运行未启用 Khronos 验证层。

---

## 7. 已知限制与后续计划

当前限制（有意保持核心小而清晰）：
- 无 MSAA、各向异性过滤；纹理过滤仅 Nearest/Linear，mipmap 通过线性 blit 生成（需要显式开启 `generate_mipmaps`）。
- 单张方向光阴影贴图（单级正交阴影体，2048²，3×3 旋转 PCF）；没有级联阴影/PCSS/点光阴影；场景范围超出 `shadow_extent` 时不接收阴影。
- 3D 管线不混合（仅做 `alpha < 0.05` 裁剪）；半透明物体排序未实现；草叶通过双面管线渲染，没有真正的半透明草地。
- 风动画按世界坐标相位计算，要求带 `wind` 的网格直接在世界空间生成（模型矩阵为单位阵），否则主 pass 与阴影 pass 的风相位会不一致。
- GPU-driven 剔除是对象级包围球视锥剔除 + 草叶级视锥剔除，没有 Hi-Z 遮挡剔除、meshlet 聚类或 LOD；草叶目前用径向密度分布兼顾近景密度与远景范围，但还没有按距离减少段数/宽度或分环 LOD；131k 草叶在 1080p 下约 84–96 FPS（AMD Rembrandt 集显），可按机器性能调整 `blade_count`、`radius` 与 `max_grass_blades`。
- 单一图形队列、单线程录制；未实现 instancing（传统实例化 API）、骨骼动画；JNI 暂未暴露 GPU-driven 接口。
- 离屏回读为同步 `queue_wait_idle`，高分辨率下每帧回读有开销。
- 字体图集仅 ASCII 32..126，无 UTF-8/中文排版支持。
- 描述符池最大 1024 个 set；超过需扩容。
- JNI 暂只支持离屏目标；窗口/共享纹理与天空/曝光参数暂未暴露到 Java 的 30-float 帧参数中。

后续可做：
1. GPU 草地的分环 LOD/距离淡出与 Hi-Z 遮挡剔除（当前已由 compute 剔除视锥外草叶并原子压缩）；
2. 级联阴影（CSM）、接触阴影/SSAO、后处理（bloom、抗锯齿）；
3. 异步 PBO 回读与双缓冲，降低 JNI 路径延迟；
4. 将 GPU-driven 场景与 GPU 草地暴露到 JNI（新增 native 方法：上传对象批次/草叶参数），并支持 Vulkan↔OpenGL 外部内存/外部纹理互操作或直接通过 GLFW 窗口句柄创建 swapchain（Minecraft 场景）；
5. Android NDK 构建（`ANativeWindow` surface、`cargo-ndk`、`jniLibs/<abi>`）；
6. 动态字体图集（支持中文与自定义 TTF）。

---

## 8. 协议与第三方

- 本项目代码：MIT OR Apache-2.0（见 `LICENSE-MIT`、`LICENSE-APACHE`）。
- 参考库 vulkano：MIT / Apache-2.0（`reference/vulkano/LICENSE-*`）。本项目未复制 vulkano 源码，仅借鉴其架构思想并用 `ash` 独立实现。
- 字体：DejaVu Sans Mono（Bitstream Vera / DejaVu 许可），文件 `vitrona/assets/fonts/DejaVuSansMono.ttf`，许可证 `vitrona/assets/fonts/DejaVuSansMono-LICENSE.txt`。
- 草地渲染调研参考的开源项目（GodotGrass、grass-flow、gaia、GarrettGunnell/Grass、bevy_procedural_grass、HiZ_grass_culling 等，均未复制源码，仅借鉴公开思路，详见 `docs/RESEARCH.md`）。Slime Rancher 是 Monomi Park 的闭源游戏，本项目未使用其任何代码、Shader 或美术资源。
- Rust 依赖：`ash`、`ash-window`、`raw-window-handle`、`glam`、`bytemuck`、`fontdue`、`log`、`thiserror`、`jni`、`winit`、`png`、`env_logger`。

更多设计细节见 `docs/ARCHITECTURE.md`，JNI 接入说明见 `java/README.md`。
