# Vitrona JNI 接入说明（Java / Minecraft 方向）

## 1. 快速开始

```bash
# 1) 编译原生库（生成 target/debug/libvitrona_jni.so）
cargo build -p vitrona-jni --offline

# 2) 编译 Java 封装与 Demo
javac -d java/build java/org/vitrona/VitronaNative.java java/org/vitrona/JniDemo.java

# 3) 运行离屏 Demo，输出 PNG
java -Djava.library.path=target/debug -cp java/build org.vitrona.JniDemo docs/jni_demo.png 960 540
# JDK 22+ 建议加 --enable-native-access=ALL-UNNAMED 以消除 native access 警告
```

或者运行 `scripts/test_jni.sh` 一键完成以上步骤。

## 2. Java API（`org.vitrona.VitronaNative`）

- 工厂：`VitronaNative.createOffscreen(width, height[, validation])`
- 生命周期：`close()`（实现 `AutoCloseable`）
- 查询：`info()`、`width()`、`height()`、`measureText(text, size)`
- 帧：
  - `beginFrame(float[30] params)`
  - `drawMesh(meshId, model16, r, g, b, a, textureId, unlit, emissive, uvScale)`
  - `guiRect(x, y, w, h, r, g, b, a)`、`guiImage(...)`、`guiImageRegion(..., u0, v0, u1, v1, ...)`
  - `guiText(x, y, text, size, r, g, b, a) -> float width`
  - `endFrame() -> int outcome`（0 = offscreen 已渲染）
  - `copyPixels(byte[] dst) -> int` / `pixels() -> byte[]`（RGBA8，`width*height*4`）
- 资源：
  - 内置网格 ID：`MESH_CUBE = 0`、`MESH_PLANE = 1`、`MESH_SPHERE = 2`
  - 内置纹理 ID：`TEXTURE_WHITE = 0`、`TEXTURE_FONT_ATLAS = 1`
  - `createMesh(float[] vertices, int[] indices)`：每顶点 12 个 float（pos3, normal3, uv2, color4）
  - `createTexture(pixels, w, h[, filter, wrap, format])`：`FORMAT_RGBA8_SRGB=0`、`FORMAT_RGBA8_UNORM=1`、`FORMAT_R8_UNORM=2`；`FILTER_LINEAR=0/NEAREST=1`；`WRAP_CLAMP_TO_EDGE=0/REPEAT=1/MIRRORED_REPEAT=2`
  - `destroyMesh(id)`、`destroyTexture(id)`、`resize(w, h)`

### `beginFrame` 参数（30 个 float）

| 下标 | 含义 |
|------|------|
| 0..4 | clear color r,g,b,a（**线性**） |
| 4..7 | camera eye x,y,z |
| 7..10 | camera target x,y,z |
| 10..13 | camera up x,y,z（传 0 表示 +Y） |
| 13 | 垂直 FOV（度） |
| 14 | near |
| 15 | far |
| 16..19 | sun direction x,y,z（指向太阳）+ intensity |
| 20..23 | sun color r,g,b（线性） |
| 23..26 | ambient r,g,b（线性） |
| 26 | fog density（0 关闭） |
| 27..30 | fog color r,g,b（线性） |

Java 里若手上是 sRGB 颜色，可先按 `srgb_to_linear(c) = c<=0.04045 ? c/12.92 : ((c+0.055)/1.055)^2.4` 转换（见 `JniDemo.srgb`）。
2D GUI 的 `guiRect/guiText` 颜色是 **sRGB**，无需转换。模型矩阵为 4×4 列主序（与 OpenGL / glam / JOML 默认列主序一致）。

> 原生渲染器在 JNI 路径下默认启用方向光阴影（以世界原点为中心、半径 20 m 的正交阴影体），`drawMesh` 的网格默认都会投射/接收阴影；`JniDemo` 的立方体、球体和自定义金字塔会在地面上形成软阴影。天空渐变、ACES 色调映射、曝光、风/透光/双面/反射参数目前尚未加入 30-float 帧参数或 `drawMesh` 签名（Rust API 已支持），如需要可扩展 JNI 参数布局。
>
> Rust 核心库还提供 **full GPU-driven** 路径（`Renderer::draw_scene_gpu`：对象 SSBO + compute 剔除 + 间接绘制 + GPU 程序化草叶），但 JNI 目前只暴露传统的逐网格 `drawMesh`（CPU 提交）路径；后续可在 `VitronaNative` 中增加 `drawSceneGpu` / 草叶参数等 native 方法，让 Java 侧同样使用 GPU-driven 渲染。

## 3. 接入 Minecraft（Java 版）的思路

Minecraft Java 版的渲染线程是 OpenGL 上下文，因此推荐「**Vulkan 离屏渲染 → RGBA 帧 → GL 纹理上传**」：

1. **加载原生库**：把对应平台的 `libvitrona_jni.so` / `vitrona_jni.dll` / `libvitrona_jni.dylib` 放进 mod 的 natives 目录（或从 jar 解压到临时目录），在 Java 中调用 `System.load(path)`（`VitronaNative` 默认用 `System.loadLibrary("vitrona_jni")`，也可以改成可配置的加载方式）。
2. **独立渲染线程**：在模组初始化时创建 `VitronaNative.createOffscreen(w, h)` 并启动专用线程，按目标帧率（如 30/60 FPS）执行 `beginFrame → drawMesh / gui* → endFrame → copyPixels(frame)`，把最新一帧放进双缓冲队列。
3. **GL 上传（渲染线程）**：每帧从队列取最新 `byte[]`，用 LWJGL 的 `GL11.glTexSubImage2D(GL_RGBA8, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, ByteBuffer.wrap(frame))` 更新到一张 `GL_TEXTURE_2D`（注意 `GL_UNPACK_ALIGNMENT=1`、`GL_UNPACK_ROW_LENGTH` 等状态保存/恢复），或在 GUI 层用 `GuiGraphics.blit(...)` 绘制该纹理。
4. **绘制到游戏画面**：
   - 3D 世界覆盖层：在全屏/指定屏幕区域用一个 quad 画该纹理（可配合深度或作为 HUD 叠加层）；
   - 2D GUI：把 `Vitrona` 的 2D 输出作为一张“离屏面板”贴到界面里，尺寸按 GUI scale 换算。
5. **尺寸/缩放**：监听窗口尺寸变化，按物理像素（或渲染目标像素）调用 `resize`；`copyPixels` 目标数组大小需 ≥ `w*h*4`。
6. **线程安全**：不要在 GL 渲染线程里执行昂贵的 Vulkan 提交；原生侧已有 `Mutex`，但建议保持“渲染线程写最新帧 + 渲染线程 GL 上传”的单生产者/单消费者模式。
7. **性能升级路径**（后续可加）：
   - Vulkan ↔ OpenGL 外部内存共享（`VK_KHR_external_memory` + `GL_EXT_memory_object_fd` / `EXT_external_objects`），零 CPU 回读；
   - 直接用 GLFW 的 X11/Wayland/Win32 窗口句柄创建 Vulkan swapchain 或 `VK_KHR_external_...` 呈现；
   - 异步回读（PBO / 双 readback buffer）降低同步等待。
8. **Android / 移动端**：可用 `cargo-ndk` 交叉编译 `vitrona-jni` 为 `aarch64-linux-android` 等，把 `.so` 放到 `jniLibs/<abi>/libvitrona_jni.so`；`ash` 通过 `libloading` 加载系统 `libvulkan.so`（Android 7+ / API 24+）。窗口目标需要 `ANativeWindow` surface 扩展，目前 JNI 仅暴露离屏目标，需后续补充 `ANativeWindow*` 创建入口。

## 4. 注意

- `nativeDestroy` 之后旧句柄不可再用；`close()` 已做保护。
- 当前字体仅支持 ASCII 32..126；中文文本会显示为 `?`。如需中文可在后续引入动态/多语言字体图集。
- `createTexture` 通过 JNI 创建纹理时不生成 mipmap（`generate_mipmaps: false`）；若贴图会被远距离观察，可后续在 JNI 接口中加一个 mipmap 开关。
- 离屏渲染的像素是 sRGB RGBA8，行顺序自上而下，与 PNG / Java `BufferedImage` / OpenGL `glTexSubImage2D` 的行顺序一致（`glTexImage2D` 的纹理坐标原点在左下角，采样时需要 `v` 翻转或使用对应 UV）。
