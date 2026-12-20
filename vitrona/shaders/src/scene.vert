#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in vec4 inColor;

layout(set = 0, binding = 0) uniform SceneUbo {
    mat4 view_proj;
    mat4 inv_view_proj;
    mat4 light_view_proj;
    vec4 camera_pos_time;
    vec4 sun_dir_intensity;
    vec4 sun_color;
    vec4 ambient;
    vec4 fog_color_density;
    vec4 post_params;       // x exposure, y tonemap, z shadows enabled, w reserved
    vec4 sky_horizon_color;
    vec4 sky_mid_color;
    vec4 sky_zenith_color;
} scene;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 tint;
    vec4 params; // x: unlit, y: emissive multiplier, z: uv scale, w: wind strength
    vec4 extra;  // x: specular, y: translucency, z: time, w: reserved
} pc;

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vUv;
layout(location = 3) out vec4 vColor;

void main() {
    vec4 world = pc.model * vec4(inPos, 1.0);

    // Wind animation for foliage: uv.y = 0 at the root, 1 at the tip.
    if (pc.params.w > 0.0) {
        float t = pc.extra.z;
        float phase = world.x * 0.55 + world.z * 0.37;
        float gust = 0.55 + 0.45 * sin(t * 0.7 + world.x * 0.08 + world.z * 0.05);
        float sway = sin(t * 2.1 + phase) * 0.6 + sin(t * 3.3 + phase * 1.7) * 0.4;
        float bend = inUv.y * inUv.y * pc.params.w;
        world.x += sway * gust * bend;
        world.z += cos(t * 1.7 + phase) * 0.35 * gust * bend;
        world.y -= abs(sway) * bend * 0.12;
    }

    vWorldPos = world.xyz;
    // Meshes are expected to use uniform scale; rotation and translation are handled correctly.
    vNormal = mat3(pc.model) * inNormal;
    vUv = inUv * pc.params.z;
    vColor = inColor * pc.tint;
    gl_Position = scene.view_proj * world;
}
