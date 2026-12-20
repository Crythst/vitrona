# Vitrona 架构说明

## 1. 总览

Vitrona 的核心是一个 **单主 render pass（天空 + 3D + 2D）+ 独立阴影深度 pass** 的 Vulkan 渲染器；3D 既支持逐网格 CPU 提交，也支持 **full GPU-driven 路径**（对象 SSBO + compute 剔除 + 间接绘制 + GPU 程序化草叶）。资源对象用 `Arc<DeviceContext>` 维持设备存活，并在 `Drop` 中自动销毁对应的 Vulkan 句柄（思路与 vulkano 的 `Arc<Device>` + 资源对象一致）。

```
                  ┌───────────────────────────── Renderer ─────────────────────────────┐
  用户 / JNI ──►  │  begin_frame(FrameParams) → 队列化 MeshDraw / GUI 命令 → end_frame() │
                  │                                                                    │
                  │  record_shadow_pass(): 2048² D32 阴影贴图（光照正交投影）              │
                  │  record_frame():                                                   │
                  │    ├─ sky pipeline      (全屏三角形，三段渐变 + 太阳光晕/圆盘)        │
                  │    ├─ pipeline_3d / pipeline_3d_double (lit/unlit/风/透光/镜面/PCF阴影) │
                  │    ├─ pipeline_2d       (alpha blend + 字体覆盖率图集)               │
                  │    └─ offscreen copy (可选)                                         │
                  │  Target: Windowed(WindowedTarget) | Offscreen(OffscreenTarget)      │
                  │  scene_ubo  gui_vertex_buffer  descriptor pools  textures  meshes  │
                  └────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
              InstanceContext (Entry/Instance/debug) → DeviceContext (PD/Device/Queue)
                                        │
             Buffer / GpuImage / Texture / Mesh（RAII，持有 Arc<DeviceContext>）
```

模块职责：

| 文件 | 职责 |
|------|------|
| `instance.rs` | 加载 Vulkan、按需启用 validation layer + `VK_EXT_debug_utils`、创建 instance 与 surface |
| `device.rs` | 枚举物理设备（独显优先、需要图形队列、窗口模式还需 present + swapchain 扩展）、创建逻辑设备与队列（启用 `drawIndirectFirstInstance`）、内存类型查找、一次性命令提交 `submit_immediate` |
| `buffer.rs` | `Buffer::new_host`（HOST_VISIBLE + HOST_COHERENT，持久映射）与 `new_device_local`；`upload_buffer` 通过 staging + `TRANSFER_WRITE → *_READ` 屏障上传 |
| `image.rs` | `GpuImage::new/new_with_mips`（2D、device-local、自动创建 view）；`cmd_image_barrier(_levels)`；`upload_image_rgba_like`（UNDEFINED→TRANSFER_DST→SHADER_READ_ONLY，开启 mipmap 时逐级 `vkCmdBlitImage` 生成并最终统一到 SHADER_READ_ONLY） |
| `pipeline.rs` | 主 render pass + 阴影 render pass；3D（背面剔除/双面）、GPU 3D、GPU 阴影、2D、阴影（深度偏移、无彩色附件）、天空（全屏三角形）图形管线，以及对象剔除 / 草叶生成 / 草叶命令终结三条 compute 管线；SPIR-V 内嵌到库里 |
| `mesh.rs` | `Vertex3D`、`MeshId`、内置 cube/plane/sphere 生成函数 |
| `camera.rs` | 透视相机：`Mat4::perspective_rh`（Vulkan 深度 0..1）+ Y 翻转 + `look_at_rh` |
| `text.rs` | 用 `fontdue` 将内嵌 DejaVuSansMono 在 48px 光栅化成 ASCII 图集（R8 覆盖率），shelf 打包 |
| `renderer.rs` | 高层状态机：目标、资源注册表、帧命令队列、阴影/主 pass 录制、光照矩阵、GPU-driven 资源槽位与 compute 录制、呈现/回读、swapchain 重建 |
| `error.rs` | `RendererError`（Vulkan / 设备缺失 / surface / 参数 / IO 等） |

## 2. 资源与所有权

- `InstanceContext`、`DeviceContext` 各自被 `Arc` 包裹。所有子资源（`Buffer`、`GpuImage`、`Texture`、`WindowedTarget`、`OffscreenTarget`）都持有 `Arc<DeviceContext>`，因此即使 `Renderer` 字段析构顺序变化，`vkDevice` 也一定晚于所有子资源销毁。
- `Renderer::drop` 先 `device_wait_idle`，再手动销毁直接持有的 raw 句柄（主/阴影管线、pipeline layout、descriptor set layout、descriptor pool、阴影 framebuffer、主/阴影 render pass、阴影 sampler）。之后字段按声明顺序析构：`shadow_image: Option<GpuImage>`、`target`（framebuffer / image view / depth / swapchain / semaphore / fence / command pool / surface）→ `textures`（sampler + image）→ `meshes` → `scene_ubo` / `gui_vertex_buffer` → `ctx: Arc<DeviceContext>`。
- **注意**：descriptor pool 在 `Renderer::drop` 中先于 `shadow_sampler` 和 `shadow_image` 销毁，因为每个 3D descriptor set 都引用了阴影贴图的 view 与 sampler。运行时 `destroy_texture` 先 `free_descriptor_sets` 再释放槽位。
- 目标不是运行时多线程安全：`Renderer` 的绘制/提交接口需要 `&mut self`；JNI 侧用 `Mutex<Renderer>` 保证串行。

## 3. 内存、布局与 mipmap

- **Buffer**：每个 buffer 单独 `vkAllocateMemory`（无子分配）。host-visible buffer 持久 map；写入直接 `copy_nonoverlapping`（依赖 `HOST_COHERENT`）。
- **纹理上传**：staging buffer（host visible, TRANSFER_SRC）→ `cmd_copy_buffer_to_image`（tightly packed）→ 若无 mipmap 直接转 `SHADER_READ_ONLY_OPTIMAL`。若 `TextureOptions::generate_mipmaps = true`：
  - 图像以 `mip_levels = floor(log2(max(w,h))) + 1` 创建，usage 增加 `TRANSFER_SRC`；
  - level 0 上传后转到 `TRANSFER_SRC_OPTIMAL`；对每个 level i：level i 从 `UNDEFINED → TRANSFER_DST_OPTIMAL`，用 `vkCmdBlitImage(LINEAR)` 从 level i-1 降采样，前一级在需要时转为 `TRANSFER_SRC_OPTIMAL`；
  - 最后把全部 mip 级别转到 `SHADER_READ_ONLY_OPTIMAL`；
  - sampler 的 `mipmap_mode = LINEAR`、`max_lod = mip_levels - 1`；view 的 `level_count = mip_levels`。
- **网格上传**：顶点/索引 buffer 用 `DEVICE_LOCAL` + `TRANSFER_DST`，staging 拷贝后插入全局 memory barrier（`TRANSFER_WRITE → VERTEX_ATTRIBUTE_READ / INDEX_READ`，stage `TRANSFER → VERTEX_INPUT`）。
- **离屏颜色附件**：`R8G8B8A8_SRGB`，usage `COLOR_ATTACHMENT | TRANSFER_SRC`，render pass finalLayout = `TRANSFER_SRC_OPTIMAL`；同一命令缓冲在 render pass 后直接 `vkCmdCopyImageToBuffer` 到持久映射的 readback buffer，提交后 `queue_wait_idle`，`pixels()` 返回紧凑 RGBA8 切片。
- **深度**：主 pass 优先 `D32_SFLOAT`，否则 `D24_UNORM_S8_UINT` / `D16_UNORM`；每个 framebuffer 一个 depth image。
- **阴影贴图**：2048×2048（受 `maxImageDimension2D` 限制），`D32_SFLOAT`（或可用深度格式），usage `DEPTH_STENCIL_ATTACHMENT | SAMPLED`，独立 `GpuImage` + framebuffer + sampler（NEAREST、CLAMP_TO_BORDER、边框白色）。

## 4. Render pass 与管线

### 4.1 主 render pass（颜色 + 深度）

| 附件 | 格式 | loadOp | storeOp | initial | final |
|------|------|--------|---------|---------|-------|
| 0 color | swapchain 选定（优先 sRGB）/ 离屏 `R8G8B8A8_SRGB` | CLEAR | STORE | UNDEFINED | `PRESENT_SRC_KHR` 或 `TRANSFER_SRC_OPTIMAL` |
| 1 depth | `D32_SFLOAT` 等 | CLEAR | DONT_CARE | UNDEFINED | `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` |

- dependency 1：`EXTERNAL → 0`，`COLOR_ATTACHMENT_OUTPUT | EARLY_FRAGMENT_TESTS → COLOR_ATTACHMENT_OUTPUT | EARLY/LATE_FRAGMENT_TESTS`，写访问 `COLOR_ATTACHMENT_WRITE | DEPTH_STENCIL_ATTACHMENT_WRITE`。
- dependency 2：`0 → EXTERNAL`；离屏时 dst stage `TRANSFER`、dst access `TRANSFER_READ`（保证 copy 可见）；窗口时 dst stage `BOTTOM_OF_PIPE`。

### 4.2 阴影 render pass

- 单深度附件（与阴影图像同格式）：loadOp CLEAR（深度 1.0）、storeOp STORE、initial `UNDEFINED`、final `DEPTH_STENCIL_READ_ONLY_OPTIMAL`。
- 无颜色附件；子 pass 仅引用深度附件。
- dependency in：`EXTERNAL → 0`，`srcStage = FRAGMENT_SHADER`，`srcAccess = SHADER_READ`（上一帧主 pass 对阴影贴图的采样），`dstStage = EARLY/LATE_FRAGMENT_TESTS`，`dstAccess = DEPTH_STENCIL_ATTACHMENT_WRITE`——同时解决跨提交的 WAR 冒险。
- dependency out：`0 → EXTERNAL`，`srcStage = LATE_FRAGMENT_TESTS`，`srcAccess = DEPTH_STENCIL_ATTACHMENT_WRITE`，`dstStage = FRAGMENT_SHADER`，`dstAccess = SHADER_READ`。
- 每帧在主 pass 之前录制：绑定 `shadow_pipeline`，viewport/scissor 为阴影贴图尺寸，对每个 `cast_shadows == true` 的 MeshDraw 绑定顶点/索引并推送 `Push3D`（其中 `model = light_view_proj * draw.model`），`cmd_draw_indexed`。
- 光照矩阵由 CPU 计算（`compute_light_view_proj`）：光源方向 `L`（指向太阳）归一化，`eye = center + L * (2*extent)`，`look_at_rh(eye, center, up)`（`up` 在光照方向接近竖直时改用 Z 轴）；正交投影 `[-extent, extent]²`、`near=0.05`、`far=2*extent + 3*extent`，再翻转 Y 轴以匹配 Vulkan 顶左原点。片元中用 `light_vp * world` → NDC → `uv = ndc.xy*0.5+0.5` 采样。

### 4.3 UBO（SceneUbo，320 字节，`set 0 binding 0`）

| 字段 | 说明 |
|------|------|
| `view_proj` (mat4) | 主相机投影×视图（已 Y 翻转） |
| `inv_view_proj` (mat4) | `view_proj.inverse()`，用于天空片元重建世界射线 |
| `light_view_proj` (mat4) | 阴影光照矩阵 |
| `camera_pos_time` | xyz 相机位置，w 时间 |
| `sun_dir_intensity` | xyz 指向太阳的方向，w 强度 |
| `sun_color`, `ambient` | 线性光色 |
| `fog_color_density` | xyz 雾色，w 雾密度 |
| `post_params` | x 曝光，y 是否 ACES 色调映射，z 是否启用阴影，w 是否启用天空 |
| `sky_horizon_color` / `sky_mid_color` / `sky_zenith_color` | 天空三段线性颜色 |

### 4.4 3D 管线（`pipeline_3d` + `pipeline_3d_double`）

- 顶点输入：`Vertex3D`（pos vec3 @0, normal vec3 @12, uv vec2 @24, color vec4 @32，stride 48）。
- 固定状态：triangle list、填充、深度测试 `LESS_OR_EQUAL` 且写深度、无混合、无 MSAA；`pipeline_3d` 背面剔除 BACK + 逆时针为正面，`pipeline_3d_double` 不剔除（用于草叶等双面网格）。动态状态：viewport + scissor。
- `set 0`：binding 0 `SceneUbo`，binding 1 纹理 `combined image sampler`，binding 2 阴影贴图 `combined image sampler`（均为 fragment 阶段采样）。
- push constants（128 字节，Vulkan 最小保证值）：`mat4 model` + `vec4 tint` + `vec4 params`（x unlit, y emissive, z uv_scale, w wind）+ `vec4 extra`（x specular, y translucency, z time, w 保留）。
- 顶点着色器风动画（`params.w > 0`）：`t = extra.z`；世界坐标相位 `x*0.55 + z*0.37`，叠加两个正弦摆动与慢速阵风；`bend = uv.y² * wind`，世界坐标 x/z 产生位移并略带 y 下沉。`shadow.vert` 使用完全相同的公式（假定带风网格直接生成于世界空间、模型矩阵为单位阵），从而草叶阴影与摆动同步。
- 片元着色器：
  - `texel = texture(tex, uv * uv_scale)`（纹理为 sRGB 时采样自动解码到线性）；`alpha < 0.05` 丢弃。
  - `base = texel.rgb * vertexColor * tint`；unlit 时 `color = base * emissive`。
  - 受光时：`hemi = 0.5+0.5*N.y`；环境光 `ambient*(0.62+0.38*hemi)`；太阳直射 `sunColor*intensity*ndl*shadow`（无 shadow map 时 shadow=1）；Blinn-Phong 镜面 `pow(max(dot(N,H),0),64)*specular*shadow`；植被透射 `base*sun*translucency*back*(0.35+0.65*ndl)*shadow`，其中 `back = pow(clamp(dot(V,-L),0,1),3)*0.85+0.15`。
  - 阴影采样（`sample_shadow`）：法线偏移 `N*0.045`，斜率偏移 `max(0.0018*(1-ndl), 0.00045)`；超出光照体或超出深度范围返回 1.0；3×3 旋转 PCF（每像素按 `gl_FragCoord` 哈希旋转采样偏移，步长 1.35 texel）。
  - 距离指数雾 `1 - exp(-dist*density)` 混入 `fog_color`；开启 `tone_map` 时做 `ACESFilmic(color * exposure)`。
- 注意法线按 `mat3(model)` 变换，因此网格应使用均匀缩放（草地场景的网格均在世界空间生成，树/石头为均匀或近均匀缩放）。

### 4.5 天空管线（`pipeline_sky`）

- 无顶点缓冲，顶点着色器以 `gl_VertexIndex` 生成覆盖整个屏幕的三角形（(-1,-1), (3,-1), (-1,3)），输出 NDC 坐标。
- 复用 `pipeline_layout_3d` 的 set 0，但只绑定 `sky_desc_set`（只写了 UBO，纹理/阴影绑定未被 shader 静态使用）；不写深度、关闭深度测试/剔除/混合。
- 片元：`far = inv_view_proj * vec4(ndc, 1, 1)`，`dir = normalize(far.xyz/far.w - cameraPos)`；三段渐变 `color = mix(mid, zenith, smoothstep(0, 0.58, up))`，再按 `exp(-up*13)` 混入 horizon；地平线以下渐隐；在 `dir.y > 0.01` 时把方向投影到虚拟云层平面 `dir.xz/(dir.y+0.14)`，用 5 层旋转 fbm 得到云覆盖率（`smoothstep(0.47, 0.70, field)`，近地平线淡出），用朝向太阳方向偏移的云覆盖差近似自阴影，混合冷色云影与暖色受光面并在太阳附近加银边；随后叠加太阳光晕 `pow(sd,5)*0.07 + pow(sd,42)*0.30` 与太阳圆盘；同样经过曝光 + ACES，并在输出前加 ±0.5/255 抖动去条带。
- 在主 pass 中先于 3D 绘制（不使用深度，不影响后续几何）。

### 4.6 2D 管线（`pipeline_2d`）

- 顶点格式 `GuiVertex`：pos vec2、uv vec2、color vec4（stride 32）。位置是像素坐标，左上角原点。
- 固定状态：triangle list、不剔除、无深度测试/写入、alpha 混合（`SRC_ALPHA / ONE_MINUS_SRC_ALPHA`，alpha 通道 `ONE / ONE_MINUS_SRC_ALPHA`）。
- push constants（12 字节）：`vec2 viewport` + `float mask_mode`（0=RGBA 纹理，1=单通道覆盖率图集）。
- 片元：`rgb = vColor.rgb * mix(t.rgb, 1, mask)`，`alpha = vColor.a * mix(t.a, t.r, mask)`；颜色在顶点着色器从 sRGB 转到线性。
- 顶点着色器把像素坐标映射到 NDC：`x = px/w*2-1`，`y = py/h*2-1`（Vulkan 正 viewport 下 y=0 在顶部）。

### 4.7 2D 命令到绘制

1. `draw_rect` / `draw_image*` 记录 `GuiCommand::Quad`；`draw_text` 记录 `GuiCommand::Text`（含字符串）。
2. `end_frame` 把命令展开为 6 顶点/四边形的 `GuiVertex` 流：矩形使用白色纹理；图片直接使用纹理与 uv；文本按 `fontdue` 48px 指标 × `size/48` 计算四边形位置/宽高，使用字体图集并置 `mask=true`。
3. 相同 `(texture, mask)` 的连续四边形合并进同一个 `GuiBatch`；切换时只绑定新的 2D descriptor set 并 push 常量。批次按命令顺序提交，保证层叠顺序。
4. GUI 顶点写入持久映射的 host vertex buffer（容量不足时按 2 的幂扩容）。

### 4.8 纹理与描述符

- 每个 `Texture` 创建时分配两套 set：
  - 3D set：binding 0 全局 `scene_ubo`，binding 1 该纹理 view/sampler，binding 2 阴影贴图 view/sampler；
  - 2D set：binding 0 该纹理 view/sampler。
- pool_3d：`max_sets = 1024`，UBO 描述符约 1032 个，combined sampler 描述符约 2056 个（每个 3D set 消耗 2 个）；pool_2d：1024 个 sampler 描述符。均开启 `FREE_DESCRIPTOR_SET`。sky 专用 set 占用 pool_3d 一个 set 名额。

## 5. 帧同步与 swapchain

窗口目标（`WindowedTarget`）：
- `MAX_FRAMES_IN_FLIGHT = 2`；每帧 slot 一个 command buffer、一个 `image_available` 信号量、一个 `in_flight_fence`（创建时 signaled）。
- 每个 swapchain 图像一个 `render_finished` 信号量。
- 每帧流程：
  1. 若 `needs_recreate`（resize 标记或上次 acquire/present 返回 out-of-date/suboptimal），先重建 swapchain；
  2. `wait_for_fences(in_flight_fences[frame])`；
  3. `acquire_next_image(swapchain, u64::MAX, image_available[frame])`；out-of-date/surface-lost → 标记重建并返回 `FrameOutcome::SwapchainOutOfDate`（此时不 reset fence）；
  4. reset fence + command buffer，更新 UBO/上传 GUI 顶点，录制（阴影 pass → 主 pass）；
  5. `queue_submit`：等待 `image_available[frame]`（`COLOR_ATTACHMENT_OUTPUT`），信号 `render_finished[image_index]`，fence 为 `in_flight_fences[frame]`；
  6. `queue_present` 等待 `render_finished[image_index]`；返回 suboptimal 时标记 `needs_recreate`，下一帧开始前重建。
- `recreate_windowed`：`device_wait_idle` → 用旧 swapchain 句柄作为 `oldSwapchain` 创建新 swapchain（尽量保持原格式）→ 销毁旧 framebuffer/depth/view/render_finished/旧 swapchain →（若格式被迫变化则重建主 render pass 与 3D/双面/2D/天空管线；阴影 pass 不依赖颜色格式）→ 重新创建 view/depth/framebuffer/render_finished。
- 阴影贴图在主 pass 中被采样、在下一帧的阴影 pass 中被写入，跨提交的读写冒险由阴影 render pass 的 `EXTERNAL` 入口依赖（`FRAGMENT_SHADER/SHADER_READ → EARLY/LATE_FRAGMENT_TESTS/DEPTH_STENCIL_ATTACHMENT_WRITE`）和同一队列的提交顺序保证。
- 选择 surface 格式：优先 `R8G8B8A8_SRGB` / `B8G8R8A8_SRGB`（`SRGB_NONLINEAR`），present mode 默认 FIFO（vsync=false 时优先 MAILBOX→IMMEDIATE→FIFO），`currentExtent` 有效时直接使用，否则按 `min/max_image_extent` clamp 请求尺寸。

离屏目标（`OffscreenTarget`）：
- 单 command buffer；每帧 reset → 录制阴影 pass + 主 pass + copy（阴影贴图可用于离屏帧）→ 提交并 `queue_wait_idle` → `offscreen_capture_valid = true`。
- `resize` 时先创建新 color/depth/readback/framebuffer，再替换并销毁旧的 framebuffer。

## 6. 文本

- `TextRenderer::build()` 用 `fontdue::Font`（内嵌 343 KB DejaVuSansMono.ttf，`FontSettings.scale = 48`）光栅化 ASCII 32..126。
- shelf 打包到宽 512、高度按需向上取 2 的幂的 R8 图集（2px 间距），`create_texture` 以 `R8Unorm` 上传，线性过滤。
- `Glyph` 保存图集 uv、宽高、`xmin`、`ymin`（基线上方偏移）、`advance`（均为 48px 基准单位）。
- 绘制文本时：基线 `y + ascent*scale`；字形左上角 `(pen_x + xmin*scale, baseline - (ymin + height)*scale)`；逐字前进 `advance*scale`；`\n` 换行；缺失字符使用 `?`。

## 7. Full GPU-driven 渲染（草地场景）

### 7.1 总体数据流

```
CPU 每帧:
  begin_frame(params)
  draw_scene_gpu(objects[116], batches[5], grass{131072, radius=30, wind, texture=blade_detail})
      ├─ 校验并填充每个对象的 draw[0..3] (indexCount / firstIndex / vertexOffset)
      └─ 存入 PendingFrame.gpu
  end_frame():
      ├─ upload_gpu_objects(slot): 116 × 144B 写入该槽位 host-visible 对象 SSBO
      ├─ prepare_gpu_texture_sets(slot): 为用到的纹理分配/缓存该槽位的 GPU descriptor set
      └─ record:
            cmd_fill_buffer(grass_counters = 0)
            barrier TRANSFER_WRITE → COMPUTE SHADER_READ|WRITE
            dispatch cull_objects.comp        (ceil(objects/64), 每对象 1 线程 → 写 2×对象数条间接命令)
            dispatch grass_generate.comp      (ceil(blades/64), 写压缩后的草叶顶点 + 原子计数)
            barrier COMPUTE → COMPUTE
            dispatch grass_finalize.comp      (1 线程, 计数器 → 2 条间接命令)
            barrier SHADER_WRITE → VERTEX_INPUT|DRAW_INDIRECT (VERTEX_ATTRIBUTE_READ|INDIRECT_COMMAND_READ)
            shadow pass:
                CPU 网格（若有）
                GPU 对象: pipeline_shadow_gpu + shadow_set, 每批次 1 次 cmd_draw_indexed_indirect(shadow commands)
                草叶: shadow pipeline + push(light_view_proj, wind=0), 1 次间接绘制(grass_cmd_shadow)
            main pass:
                sky → CPU 网格（若有）
                GPU 对象: pipeline_3d_gpu + 该槽位纹理 set, 每批次 1 次间接绘制(main commands)
                草叶: pipeline_3d_double + 白纹理 set + push(identity, translucency=1), 1 次间接绘制(grass_cmd_main)
                GUI (2D)
```

草地场景每帧对 3D 只记录 6 次间接绘制（5 个批次 + 草叶），CPU 侧 0 次逐对象 `draw_mesh`。

### 7.2 GPU 数据结构

`GpuObject`（`#[repr(C)]`，144 字节，Rust 与 GLSL std430 布局一致，所有成员 16 字节对齐）：

| 字段 | 大小 | 说明 |
|------|------|------|
| `model: [[f32;4];4]` | 64 | 对象世界矩阵（列主序） |
| `tint: [f32;4]` | 16 | 线性颜色/乘数 |
| `params: [f32;4]` | 16 | x unlit, y emissive, z uv_scale, w 保留 |
| `extra: [f32;4]` | 16 | x specular, y translucency, z/w 保留 |
| `bounds_center_radius: [f32;4]` | 16 | 世界空间包围球（xyz 中心，w 半径） |
| `draw: [u32;4]` | 16 | x indexCount, y firstIndex, z vertexOffset, w flags（bit0 投射阴影） |

- `GpuObject::new(model, center, radius)` 设置默认 tint/params/extra 与 flags=1；builder：`.tint() .unlit() .emissive() .uv_scale() .specular() .translucency() .no_shadow_cast()`。
- `draw_scene_gpu` 会用批次对应网格的 `index_count` 覆写 `draw[0..3]`，保留 `draw[3]` 标志。
- 中间缓冲（每 frame-in-flight 槽位一份，共 2 份）：

| 缓冲 | 内存 | usage | 大小 |
|------|------|-------|------|
| `object_buffer` | host-visible + coherent（持久映射） | STORAGE_BUFFER | 1024 × 144 B |
| `object_commands_main` / `_shadow` | device-local | STORAGE_BUFFER \| INDIRECT_BUFFER | 1024 × 20 B |
| `grass_vertices` | device-local | STORAGE_BUFFER \| VERTEX_BUFFER | 2 × capacity × 10 × 48 B（两区域：主视锥 + 阴影视锥；capacity = `RendererOptions.max_grass_blades`，默认 32768，Demo 为 131072，两槽位共约 240 MiB） |
| `grass_counters` | device-local | STORAGE_BUFFER \| TRANSFER_DST | 16 B（`main_count`, `shadow_count` + padding） |
| `grass_cmd_main` / `_shadow` | device-local | STORAGE_BUFFER \| INDIRECT_BUFFER | 20 B × 2 |
| `cull_set` / `grass_set` | compute descriptor sets | — | 每槽位 1 份，由 `compute_pool` 分配 |
| `shadow_set` | graphics descriptor set（dsl_3d：binding 0 UBO + binding 3 对象 SSBO） | — | 每槽位 1 份，由 `pool_gpu` 分配 |

- 共享静态资源：`gpu_grass_index_buffer`（device-local INDEX_BUFFER，capacity × 24 个 u32）：第 s 个草叶槽位对应 24 个索引（4 段 × 6 个三角形），引用顶点 `s*10 + local_vertex`；主区域命令 `vertexOffset=0`，阴影区域命令 `vertexOffset=capacity*10`，从而同一索引缓冲可直接服务两个区域。
- `gpu_texture_sets[slot]: HashMap<TextureId, DescriptorSet>` 缓存每个槽位、每个被 GPU 批次使用的纹理对应的 3D set（binding 0 UBO、1 纹理、2 阴影贴图、3 该槽位的对象 SSBO）；`destroy_texture` 会同时释放两个槽位里缓存的 set。该 set 从独立的 `pool_gpu`（maxSets=256，开启 FREE_DESCRIPTOR_SET）分配，避免与 CPU 路径的 `pool_3d` 争用 set id。
- 需要启用设备特性 `VkPhysicalDeviceFeatures::drawIndirectFirstInstance`（`DeviceContext::draw_indirect_first_instance`），因为 GPU 写入的间接命令使用 `firstInstance = 对象下标`，顶点/片元着色器通过 `gl_InstanceIndex` 索引对象 SSBO；不支持时 `draw_scene_gpu` 返回明确错误。

### 7.3 Compute 着色器

**`cull_objects.comp`**（local_size 64，push constant：`uint object_count`）：
- 读取 `SceneUbo` 的 `view_proj` 与 `light_view_proj`。
- Gribb-Hartmann 视锥平面提取（注意 GLSL 列主序：`row(m,i) = vec4(m[0][i], m[1][i], m[2][i], m[3][i])`）：`
  left = r3+r0, right = r3-r0, bottom = r3+r1, top = r3-r1, near = r2, far = r3-r2`；对正交（阴影）与透视矩阵同样有效；球体 `dot(normalize(p.xyz), center) + normalize(p).w < -radius` 判定外部。
- 每对象写两条 `DrawCmd { indexCount, instanceCount, firstIndex, vertexOffset, firstInstance }`（std430 20 字节，布局与 `VkDrawIndexedIndirectCommand` 相同）：主命令 `instanceCount = 相机可见 ? 1 : 0`；阴影命令 `instanceCount = ((flags & 1) && 阴影视锥可见) ? 1 : 0`；`firstInstance = idx`。无需原子操作（每线程独占命令槽）。

**`grass_generate.comp`**（local_size 64，push constant：`uvec4 info{blade_count, max_blades,0,0}`, `vec4 params{radius, wind, time, 0}`）：
- 输入绑定：0 `SceneUbo`、1 草叶顶点 SSBO（writeonly float 数组）、2 计数器 SSBO（`main_count`, `shadow_count`）。绑定 3/4（间接命令）由 finalize 使用，generate 不声明。
- **丛簇（tuft）结构**：每 5 根草叶组成一丛（`tuft_id = idx / 5`，`local_id = idx % 5`）。丛级随机序列（同一丛的各线程结果一致）决定丛心（径向采样 `r = R * pow(u, 1/1.45)`、角度）、密度掩码、丛高、丛倾斜/下垂、物种、是否带种穗与扇出相位。世界空间 fbm 密度场 `smoothstep(0.28,0.62,fbm((x,z)*0.085+seed))` 决定保留概率 `keep_min + (1-keep_min)*density`（写实 `keep_min=0.30` 形成稀疏/裸土斑块；风格化 `keep_min=0.55` 更饱满）。
- 每根草叶在丛心周围 1.8–7.8 cm 抖动取根点，朝向大致沿径向扇出，外圈更倾斜；`rnd(state)` 生成高度、宽度（风格化 ×1.34 宽、×1.18 高，种穗 ×1.0）、下垂、侧弯、扭转、每叶风相位与亮度变化。`terrain_height(vec2(bx,bz))` 在 GLSL 端逐位复刻 CPU 的 hash/value_noise/fbm 与地形公式，保证根点贴在起伏地形上。
- 约 5% 的丛带一根种穗（`local_id == 1`，写实风格 `rnd>0.95`；风格化 `rnd>0.975`）：更高、细茎（7–11 mm）、t=0.5→0.75 膨大到 1.75× 宽度后收尖，金色/枯草色渐变。
- 写实物种：花青素红褐 6%、干草 10%、橄榄 20%、鲜黄绿 20%、茂盛绿 44%，带每根亮度变化、16% 概率枯黄叶尖（t>0.72 混入棕色）与根部 AO（`c *= 1-ao + ao*smoothstep(0, 0.24, t)`，`ao=0.58`）。风格化物种（`style.x > 0.5`）：浓绿 34%、青柠 46%、翡翠 14%、金色干草 6%，更浅的根部 AO（0.24），不混入枯尖。
- 对 4 段（k=0..4，5 个环）计算 10 个顶点：
  - 拱形曲线：`arch = lean*t²*(0.55+0.45t) + droop*t³`，`vertical = t - (0.26*lean² + 0.42*droop)*t³`，再加上侧向 `curl` 弯曲；
  - 披针形宽度轮廓：`t<0.28` 从 0.45 平滑增至 1.0，之后按 `pow((t-0.28)/0.72, 0.85)` 收到 0.025；种穗则细茎 → 膨大穗头 → 收尖；
  - **视线方向加粗**（借鉴 GodotGrass / Ghost of Tsushima）：`edge_on = abs(dot(side_t, normalize(camera - center)))`，`half_width *= min(2.3, inversesqrt(max(0.19, 1 - edge_on²)))`，叶片正对相机时横向拉伸，草甸不会因侧视而变稀；
  - **法线圆化**：左右顶点法线分别为 `normalize(blade_normal ± side_t*0.26)`，模拟圆柱截面；
  - 扭转：侧向量按 `twist*t` 绕竖直轴旋转（`side*cos(tw)+facing*sin(tw)`），高光沿叶片移动；
  - 风：沿风向 `(0.86,0.38)` 传播的阵风（两段低频阵风相乘）+ 高频叶尖抖动 `flutter` + 每叶相位，位移权重 `pow(t,1.8)`，根部不动；高大种穗摆幅更大；
  - 颜色按根→中→尖分段平滑插值，根部 AO、枯尖与物种配色见上。
- **顶点布局注意**：GLSL `struct { vec3; vec3; vec2; vec4; }` 在 std430 中有 16 字节对齐填充，并不等于 Rust 端紧凑的 48 字节 `Vertex3D`。因此 compute 输出缓冲区声明为 `float verts[]`，每个顶点写 12 个连续 float（pos3, normal3, uv2, color4），每根草叶共 10×12 = 120 个 float，与 `Vertex3D` 逐字节一致。
- 可见性：以草叶底部 + 0.5×高度为中点、`0.8×高度 + 0.1` 为半径的包围球分别测试 `view_proj` 与 `light_view_proj`；可见则 `atomicAdd` 计数器获得压缩槽位 `slot`，主区域写入 `slot*120 .. +120` floats，阴影区域写入 `(max_blades + slot)*120 ..`。超过容量时丢弃写入（finalize 也会 clamp 计数）。

**`grass_finalize.comp`**（local_size 1，同一 push constant）：
- 绑定 2 计数器（只读）、3 主命令（写）、4 阴影命令（写）。
- `m = min(main_count, max_blades)`，`s = min(shadow_count, max_blades)`；
  - 主命令：`indexCount = m*24`，`instanceCount = m>0?1:0`，`firstIndex=0`，`vertexOffset=0`，`firstInstance=0`；
  - 阴影命令：`indexCount = s*24`，`instanceCount = s>0?1:0`，`vertexOffset = max_blades*10`。

### 7.4 同步（单命令缓冲内）

1. `cmd_fill_buffer(grass_counters, 0, 16, 0)` 后：`TRANSFER_WRITE → COMPUTE SHADER_READ|SHADER_WRITE`（stage `TRANSFER → COMPUTE_SHADER`）。
2. `grass_generate` 与 `grass_finalize` 之间：`SHADER_WRITE → SHADER_READ|SHADER_WRITE`（stage `COMPUTE → COMPUTE`）。
3. 所有 compute 之后：`SHADER_WRITE → VERTEX_ATTRIBUTE_READ|INDIRECT_COMMAND_READ`（stage `COMPUTE_SHADER → VERTEX_INPUT|DRAW_INDIRECT`），覆盖对象命令（cull）、草叶顶点与两条草叶命令。
4. 跨帧：每槽位的 SSBO/命令/顶点缓冲在 GPU 上被读或写；窗口模式每帧先 `wait_for_fences(in_flight_fences[frame])`，所以第 N 帧复用的槽位之前的工作已完成；离屏模式每帧 `queue_wait_idle`。对象 SSBO 的 host 写入在 `vkQueueSubmit` 之前完成（coherent 持久映射），提交保证对 GPU 可见。
5. 阴影 pass 与主 pass 在同一个 render pass 外部/内部顺序执行：阴影 pass 读取 compute 生成的阴影命令与阴影草叶区域（经步骤 3 屏障可见），随后主 pass 读取主命令与主草叶区域。

### 7.5 GPU 着色器

- `scene_gpu.vert`：读取 `objects[gl_InstanceIndex]`，`world = model * pos`，`vNormal = mat3(model) * normal`，`vUv = inUv * params.z`，`vColor = inColor * tint`；将 `gl_InstanceIndex` 以 `flat out uint vObjectIndex` 传给片元（片元阶段默认不能直接使用 `gl_InstanceIndex`，因此不在片元里重复计算）。
- `scene_gpu.frag`：用 `objects[vObjectIndex]` 取 unlit/emissive/specular/translucency，其余光照、阴影 PCF、雾、ACES 与 `scene.frag` 相同。
- `shadow_gpu.vert`：`gl_Position = light_view_proj * objects[gl_InstanceIndex].model * pos`；`shadow_gpu.frag` 为空。阴影管线复用 `pipeline_layout_3d`（set 0 = `dsl_3d`），`shadow_set` 只写 binding 0（UBO）和 binding 3（对象 SSBO），binding 1/2 未被该着色器静态使用。
- 草叶绘制直接复用现有管线：主 pass 用 `pipeline_3d_double`（`scene.vert/frag`，push `params.w=0` 关闭顶点着色器风摆，`extra=[0.07, 0.90, time, 0]` 提供高光与透光，`uv_scale=1`，`tint=1`）；绑定 `GpuGrassParams.texture` 指定的草叶细节贴图（64×256：中脉亮线、纵向细纹、叶缘压暗、细微颗粒，默认白色纹理），描述符使用该纹理 CPU 路径的 `desc_3d`；阴影 pass 用 `shadow_pipeline`（push `model=light_view_proj`，`params.w=0`）。草叶顶点中的 uv/颜色/法线/风摆均已由 compute 烘焙完成。

### 7.6 场景内容与预算

- 地形：112×112 网格覆盖 ±50 m，高度函数 `0.65 sin(0.16x)cos(0.13z) + 0.32 sin(0.31x+1.3)cos(0.27z-0.7) + 0.10 sin(0.72x-0.55z) + 0.06 cos(1.15x+0.93z) + 0.22*(fbm(x*0.9,z*0.9)-0.5)`；法线由中心差分得到；UV = (x,z)×0.28。
- 纹理：地面 512² 可平铺贴图（深色腐殖土、苔藓/茂盛草绿、枯草、草茎纤维、小石子；sRGB、Repeat、完整 mipmap 链）、草叶细节 64×256、树皮 128²（纵向纤维+裂纹）、树叶 128²（斑驳+空隙）、岩石 128²（裂纹+苔藓）；均程序化生成并开启 mipmap。
- GPU 对象批次：地形（1 个，`terrain_mesh` + ground）、树干（3 个，`CUBE` + bark）、叶团（6+4+4 = 14 个，`rock_mesh` 低模球体 + leaf，带透光与轻微 CPU 摆动）、岩石（8 个，`rock_mesh` + rock）、野花（90 个，`flower_mesh` + 白纹理，颜色 tint，不投射阴影）→ 共 116 个对象、5 个批次。
- 草叶：131,072 根（`GpuGrassParams { blade_count: 131072, radius: 30.0, wind: 0.26, texture: Some(blade_detail) }`，`RendererOptions::max_grass_blades = 131072`），每根 10 顶点 / 8 三角形 → 上限 1,048,576 三角形；加上对象后 `gpu_triangles = 1,088,448`。
- 光照预设：Golden Hour（默认）、Noon、Overcast、Sunset；阴影体以原点为中心、半边长 19 m。天空在 4.5 的三段渐变和太阳光晕之外，还叠加 5 层 fbm 程序化云层（朝阳面受光、背阳面偏冷、薄云银边）与抖动去条带。

### 7.7 风格化 Wildlands 场景（`demo/src/wilds.rs`，默认）

- 与写实草地共用同一 GPU-driven 管线与 GPU 草地 compute；通过 `GpuGrassParams.stylized = true` 切换到明亮高饱和的黄绿/青柠/翡翠/金色配色、更宽更高的叶片与更饱满的密度，地形高度公式与写实场景相同，地面使用 512² 明亮手绘风贴图。
- 只保留草和树：19 个 GPU 对象 = 地形 1 + 9 棵树 ×（树干 + 树冠），5 个批次（地形 / 树干 / 绿冠 / 粉花冠 / 金冠）+ 1 次草叶绘制 = 6 次间接绘制；`gpu_triangles = 1,095,516`（草叶 1,048,576 + 对象 46,940）。
- 自定义树网格（CPU 启动时生成一次）：
  - `build_trunk_mesh`：10 边 × 8 环，`r(t) = 0.24 + 0.22(1-t)^1.4 + 0.30(1-t)^6` 的根部外扩 + 顶部收细，带正弦弯曲与扭转；树皮 128² 程序化贴图。
  - `build_canopy_mesh`：9 个球团（经纬 9×14）以 `p = center + dir*r*(1+bump)` 位移成凹凸叶团后合并为一个网格，顶点法线偏上、顶点色按球团下暗上亮 + 整冠下暗上亮做 AO；每棵树冠随风轻微摆动。
  - 3 套 128² 手绘叶冠贴图（绿 / 粉花 / 金），9 棵树分布在 ±13 m 草甸上并投射实时阴影。
- 关闭 ACES（`tone_map=false`）保留高饱和色彩；3 个氛围预设：Sunny Wilds / Golden Wilds / Dreamy Dusk。

## 8. JNI 设计

- `vitrona-jni` 产出 `libvitrona_jni.so`（cdylib）。每个 `Renderer` 放在 `Box<JniState { renderer: Mutex<Renderer> }>` 中，指针转成 `jlong` 交给 Java；`nativeDestroy` 用 `Box::from_raw` 回收。
- 每个导出函数遵循 `Java_org_vitrona_VitronaNative_<method>` 命名；内部用 `jni_call` 将 `Err(String)` 转成 `RuntimeException`，错误时返回默认值。
- `nativeBeginFrame` 仍读取 30 个 float；其余新增 `FrameParams` 字段使用 `..Default::default()`（阴影默认开启：中心原点、半径 20 m；天空/ACES 默认关闭）。`nativeDrawMesh` 的 `MeshDraw` 使用默认 `cast_shadows = true`，因此 JNI 场景自动带实时阴影。
- 数组读取使用 `get_float_array_region` / `get_int_array_region` / `convert_byte_array`；回写使用 `set_byte_array_region`，避免逐元素 JNI 调用。
- Java 封装见 `java/org/vitrona/VitronaNative.java`，Demo 见 `JniDemo.java`，接入建议见 `java/README.md`。

## 9. 与 vulkano 的映射对照

| vulkano 文件/类型 | Vitrona 对应 |
|-------------------|--------------|
| `vulkano/src/instance/mod.rs` (`Instance`, `VulkanLibrary`) | `vitrona/src/instance.rs` (`InstanceContext`) |
| `vulkano/src/device/mod.rs` (`Device`, `Queue`) | `vitrona/src/device.rs` (`DeviceContext`) |
| `vulkano/src/buffer/mod.rs` + `memory/allocator` | `vitrona/src/buffer.rs` |
| `vulkano/src/image/mod.rs` | `vitrona/src/image.rs` (`GpuImage`, mipmap blit 链) |
| `vulkano/src/render_pass/mod.rs` + `single_pass_renderpass!` | `vitrona/src/pipeline.rs::create_render_pass` / `create_shadow_render_pass` |
| `vulkano/src/pipeline/graphics/*` | `vitrona/src/pipeline.rs::create_pipeline_3d/2d/shadow/sky` |
| `vulkano/src/descriptor_set/*` | `renderer.rs` 中 `dsl_* / pool_* / desc_* / sky_desc_set` |
| `vulkano/src/swapchain/*` + `sync::GpuFuture` | `renderer.rs` 中 `WindowedTarget` + 信号量/fence 逻辑 |
| `examples/instancing/main.rs` 的窗口 + swapchain 循环 | `demo/src/main.rs`（winit 0.30 `ApplicationHandler`） |

参考源码位于 `reference/vulkano/`，commit `eefd3cb50e67e8ca2fa4780aa62a6ef7f5f593f8`。
