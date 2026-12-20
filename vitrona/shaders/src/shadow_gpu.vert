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
    vec4 post_params;
    vec4 sky_horizon_color;
    vec4 sky_mid_color;
    vec4 sky_zenith_color;
} scene;

struct GpuObject {
    mat4 model;
    vec4 tint;
    vec4 params;
    vec4 extra;
    vec4 bounds;
    uvec4 draw;
};

layout(std430, set = 0, binding = 3) readonly buffer Objects {
    GpuObject objects[];
};

void main() {
    GpuObject obj = objects[gl_InstanceIndex];
    gl_Position = scene.light_view_proj * obj.model * vec4(inPos, 1.0);
}
