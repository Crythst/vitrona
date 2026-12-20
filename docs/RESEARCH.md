# 开源草地渲染项目调研（2026-12）

为了把 Vitrona 的草地做得更真实、也更有风格，调研并克隆了一批开源草地/植被渲染项目到本地临时目录（不随仓库分发）。下表记录项目、协议、关注的实现要点，以及我们借鉴/落地到 Vitrona 的内容。**没有复制任何项目源码**，所有借鉴的算法/思路都用 Rust + GLSL 在 Vitrona 中重新实现。

| 项目 | 协议 | 关注点 / 源码位置 | 借鉴到 Vitrona 的技术 |
|------|------|-------------------|------------------------|
| [2Retr0/GodotGrass](https://github.com/2Retr0/GodotGrass)（commit `3785bec`） | MIT | `assets/shaders/spatial/grass.gdshader`、`README.md`；Godot 中按叶片 GPU instancing，灵感来自 Ghost of Tsushima | **视线方向加粗**：叶片侧向与视线平行时在视图空间横向拉伸，避免草叶正对相机时变细消失（`grass_generate.comp` 中 `widen = inversesqrt(max(0.19, 1 - edge_on²))`，上限 2.3）；**法线圆化**：左右顶点法线沿叶片侧向偏转，模拟圆柱截面；**根部 AO 与叶尖渐变**；**参数化丛簇噪声**（clump 高度/朝向）；fragment 中用 `pow(4, NdotL)/4` 抬升背光面（我们在 GrassFlow/自研中采用类似的环境光+透射组合）。 |
| [chenjd/Realistic-Real-Time-Grass-Rendering-With-Unity](https://github.com/chenjd/Realistic-Real-Time-Grass-Rendering-With-Unity) | MIT | 以 Edward Lee / Ghost of Tsushima GDC 为参考的几何着色器草地方案 | 设计方向参考：弯曲叶片 + 视角相关加粗 + 风格化/写实双配色。 |
| [Mithzzx/grass-flow](https://github.com/Mithzzx/grass-flow)（commit `dd876ce`） | MIT | `Grass/Documentation/Feature_Wind_and_Shading.md`、`Feature_LOD_and_Density.md`、`Grass/Assets/Shaders/*` | **GPU-driven 管线**：compute 生成 + 间接绘制 + Append/原子压缩；**多频风**：大尺度阵风波 + 每叶相位 + 高频叶尖抖动；**三段渐变** root/mid/tip + 枯黄；**顶点 AO**；**背光透射** `Translucency`；**假法线/圆化法线**；密度掩码决定保留率（我们用世界空间 fbm 做裸土/稀疏斑块）。尚未采用：Hi-Z 遮挡剔除、距离稀疏 + 宽度补偿、LOD0/1/2（5/3/1 段）分级。 |
| [owenyuwono/gaia](https://github.com/owenyuwono/gaia)（commit `f23a32d`） | MIT | `src/bladeMesh.js`、`src/windGlsl.js`、`src/skeleton.js`、`README.md` | **分丛（tuft/tiller）结构**：5 根草叶共享根心、扇出方向、高度范围与物种，外圈更倾斜；**丝带形态**：披针形宽度轮廓（约 28% 高度最宽、叶尖收窄）、拱形弯垂 + 侧弯 + 扭转；**种穗**（穗轴细茎 + 膨大穗头）；**根部 AO / 每叶独立摆动相位**；**多物种配色**（茂盛绿/鲜黄绿/深绿/枯草/花青素红褐）；**风格化预设**（明亮饱和的 wilds 调色板通过 `GpuGrassParams.stylized` 在 compute 中切换）。尚未采用：几何中脉折痕（3 顶点/环）、跨截面卷曲、HDRI IBL、Bloom/SMAA 后处理。 |
| [GarrettGunnell/Grass](https://github.com/GarrettGunnell/Grass)（commit `6de5844`） | MIT | `Assets/Shaders/{BillboardGrass,GeometryGrass,ModelGrass}.shader` | GPU instancing / GPU frustum culling / 分块缓冲 / LOD / 滚动噪声风等思路对照；我们的对象与草叶剔除均已在 compute 中实现，LOD 尚未实现。 |
| [jadedbay/bevy_procedural_grass](https://github.com/jadedbay/bevy_procedural_grass)（commit `83dadd2`） | Apache-2.0 | `src/grass/{mesh,wind}.rs`、`src/render/*` | Rust/Bevy 侧参考：通过 `sqrt(y)` 分布环的叶片网格（根密尖疏）、风场贴图、GPU 实例化 + 视锥/距离剔除 + LOD。我们的环形 `t` 分段与草叶网格共享索引模板与此思路相近。 |
| [jackie2009/HiZ_grass_culling](https://github.com/jackie2009/HiZ_grass_culling)（commit `d03d44b`） | 未声明 | `Hi-Z_Demo/Assets/HzbInstance.shader`、`HZBBuild.shader` | Hi-Z 遮挡剔除参考（深度金字塔 + compute 剔除），列为后续计划。 |
| [spacejack/poaceae](https://github.com/spacejack/poaceae)（commit `3b34ef4`） | 未声明 | WebGL 顶点着色器草地方案 | 顶点着色器风摆/相机朝向思路参考。 |

## Slime Rancher 渲染调研（公开资料）

Slime Rancher 是 Monomi Park 的闭源商业游戏，**无法直接查看其渲染器源码、Shader 或美术资源**，也不应复制/反编译其资产。我们只查阅了公开的技术信息与 Mod 社区文档：

- 初代 Slime Rancher 基于 **Unity 2019.4（内置渲染管线 / Mono）**。公开的 VR Mod [JaxsonYorke/SlimeRancherVR](https://github.com/JaxsonYorke/SlimeRancherVR) 的 `docs/NEXT_STEPS_PLAN.md` 记录：主相机 `FPSCamera` FOV 75、near 0.15、far 2000、skybox 清除；相机上挂的 `OnRenderImage` 图像效果包括 **`SENaturalBloomAndDirtyLens`**（Sonic Ether 的自然泛光 + 脏镜头）、**`SSAOPro`**（屏幕空间环境光遮蔽）、**`StylizedFog`**（风格化雾）、`Pixelize` 等。
- 续作 Slime Rancher 2 转向 **Unity HDRP**（高清晰渲染管线），使用 HDRP 的物理光照/体积雾/天空，并配合自定义 Shader Graph 的卡通风格材质。
- 视觉语言：高饱和、明亮、偏玩具感的色彩；圆润厚实的轮廓（树冠、岩石、蘑菇、地形都是“软”的体块）；手绘/笔触化的贴图；强环境光 + 明亮天光，阴影偏彩色而非死黑；Bloom/发光让发光体（水晶、史莱姆、植物）成为焦点；较窄的 FOV 与平缓的镜头让世界显得亲近。

对 Vitrona 的启发与取舍：

1. **鲜艳高饱和 + 明亮环境光**：Wildlands 场景关闭 ACES（`tone_map=false`），直接输出高饱和 sRGB 色彩，环境光带绿色草地反弹与天光色调。
2. **圆润造型**：树冠用多个位移球团合并成蓬松大冠（而非简单球体堆叠），树干为带根部外扩与轻微弯曲的锥形柱；草叶更宽更高、颜色更亮，呈现“玩具草地”质感。
3. **后处理**：初代的 Bloom / SSAO / StylizedFog 说明后处理对该风格很关键。目前 Vitrona 已内置程序化云层、太阳光晕、雾与 ACES（写实场景）；SSAO 与真正的高清 Bloom 后处理尚未实现，是下一步提升方向。
4. **聚焦草与树**：按照你的要求，Wildlands 场景只保留草地与树（19 个 GPU 对象：地形 + 9 棵树），不再放置蘑菇、水晶、花、孢子或史莱姆等其它元素，把预算和调校集中在草的密度/颜色/风动与树的造型上。

## 落地结果概览

**写实草地 `--scene grass`**

- 131,072 根草叶 / 4 段（10 顶点、8 三角形）；5 叶一丛（tuft），共享根心、物种、高度并按外圈扇出；外侧更倾斜。
- 披针形宽度轮廓、拱形弯垂 + 侧弯 + 扭转；法线圆化；视线方向加粗（edge-on thickening）。
- 物种：茂盛绿 44%、鲜黄绿 20%、橄榄 20%、干草 10%、花青素红褐 6%；16% 叶尖枯黄；约 5% 丛产生一根金色种穗（每丛 1 根）。
- 世界空间 fbm 密度场产生裸土/稀疏斑块；根部 AO；背光透射（translucency=0.90）+ 镜面（specular=0.07）；沿风向传播的阵风 + 高频叶尖抖动 + 每叶相位。
- 512² 可平铺地表贴图（腐殖土/苔藓/枯草/纤维/小石子）、64×256 草叶细节贴图（中脉、细纹、叶缘压暗）、mipmap。
- 程序化三段渐变天空 + 5 层 fbm 云层（朝阳受光、银边）+ 太阳光晕/圆盘 + 抖动去条带；ACES tone mapping + 曝光；地面反弹环境光。
- 1920×1080 实测约 96 FPS（AMD Rembrandt 集显）。

**风格化荒野 `--scene wilds`（默认，默认预设 Sunny Wilds）**

- 只保留草和树：19 个 GPU 对象（地形 1 + 9 棵树 = 9 树干 + 9 树冠）、5 个对象批次 + GPU 草地 = 6 次间接绘制；131,072 根 GPU 草叶（`stylized` 调色板：浓绿/青柠/翡翠/金色干草，更宽更高、密度下限提高到 0.55）。
- 自定义树网格：`build_trunk_mesh`（10 边 × 8 环，根部外扩 + 弯曲扭转）、`build_canopy_mesh`（9 个带正弦凹凸的球团合并 + 顶点色 AO），三种树冠贴图（绿 / 粉花 / 金），9 棵树在草甸上投下实时阴影并随风轻摆。
- 关闭 ACES 保持鲜艳色彩；程序化天空 + 大朵云；3 个氛围预设：Sunny Wilds / Golden Wilds / Dreamy Dusk。
- 1920×1080 实测约 84 FPS（AMD Rembrandt 集显）。

## 后续可继续借鉴的方向

1. **Hi-Z / 遮挡剔除**（grass-flow、HiZ_grass_culling）：把对象与草叶包围球投影后采样深度金字塔，剔除被地形/树木遮挡的草丛。
2. **分环 LOD + 距离稀疏 + 宽度补偿**（grass-flow、GodotGrass、bevy_procedural_grass）：LOD0 5 段近景、LOD1 3 段、LOD2 1 段/公告板；远处按概率减叶并用更宽叶片补密度。
3. **几何细节**（gaia）：中脉折痕、跨截面卷曲、叶片锯齿边缘、穗粒实例化；视差/叶脉法线贴图。
4. **后处理**：Bloom + SMAA/FXAA、景深、色调分离/LUT 调色（写实与风格化各一套）。
5. **HDRI 环境光**（gaia）：为草地提供更真实的天空/地面颜色反射与间接光。
6. **交互**：角色/物体压草（GodotGrass、bevy 的 TODO、grass-flow 的 painter），风场噪声贴图与可绘制密度图。
