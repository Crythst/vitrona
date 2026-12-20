#version 450

// Depth-only shadow pass vertex shader. It mirrors the wind displacement of scene.vert so that
// animated foliage casts matching shadows. The model matrix in pc.model is pre-multiplied by the
// light view-projection on the CPU.

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in vec4 inColor;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 tint;
    vec4 params; // w: wind strength
    vec4 extra;  // z: time
} pc;

void main() {
    vec3 local = inPos;
    if (pc.params.w > 0.0) {
        // Estimate the world-space phase from the un-rotated position. For grass blades this is
        // close enough (the blade mesh is generated in world space, so pc.model is the light VP).
        float t = pc.extra.z;
        float phase = local.x * 0.55 + local.z * 0.37;
        float gust = 0.55 + 0.45 * sin(t * 0.7 + local.x * 0.08 + local.z * 0.05);
        float sway = sin(t * 2.1 + phase) * 0.6 + sin(t * 3.3 + phase * 1.7) * 0.4;
        float bend = inUv.y * inUv.y * pc.params.w;
        local.x += sway * gust * bend;
        local.z += cos(t * 1.7 + phase) * 0.35 * gust * bend;
        local.y -= abs(sway) * bend * 0.12;
    }
    gl_Position = pc.model * vec4(local, 1.0);
}
