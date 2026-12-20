#version 450

// GPU-driven variant of scene.vert: per-object data (model matrix, tint, material parameters)
// comes from a storage buffer indexed by gl_InstanceIndex (the indirect command's firstInstance).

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
    vec4 post_params;
    vec4 sky_horizon_color;
    vec4 sky_mid_color;
    vec4 sky_zenith_color;
} scene;

struct GpuObject {
    mat4 model;
    vec4 tint;
    vec4 params; // x: unlit, y: emissive, z: uv scale, w: reserved
    vec4 extra;  // x: specular, y: translucency, z: reserved, w: reserved
    vec4 bounds; // xyz: world-space sphere centre, w: radius
    uvec4 draw;  // x: indexCount, y: firstIndex, z: vertexOffset, w: flags (bit0 cast shadows)
};

layout(std430, set = 0, binding = 3) readonly buffer Objects {
    GpuObject objects[];
};

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vUv;
layout(location = 3) out vec4 vColor;
layout(location = 4) flat out uint vObjectIndex;

void main() {
    vObjectIndex = gl_InstanceIndex;
    GpuObject obj = objects[gl_InstanceIndex];
    vec4 world = obj.model * vec4(inPos, 1.0);
    vWorldPos = world.xyz;
    vNormal = mat3(obj.model) * inNormal;
    vUv = inUv * obj.params.z;
    vColor = inColor * obj.tint;
    gl_Position = scene.view_proj * world;
}
