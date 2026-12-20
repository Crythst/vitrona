#version 450

layout(location = 0) in vec2 inPos;   // pixels, origin at the top-left
layout(location = 1) in vec2 inUv;
layout(location = 2) in vec4 inColor; // sRGB RGBA

layout(push_constant) uniform Push {
    vec2 viewport;
    float mask_mode; // 0 = RGBA texture, 1 = single-channel coverage mask (font atlas)
} pc;

layout(location = 0) out vec2 vUv;
layout(location = 1) out vec4 vColor;
layout(location = 2) out float vMask;

vec3 srgb_to_linear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), c));
}

void main() {
    vec2 ndc = vec2(
        inPos.x / pc.viewport.x * 2.0 - 1.0,
        inPos.y / pc.viewport.y * 2.0 - 1.0
    );
    gl_Position = vec4(ndc, 0.0, 1.0);
    vUv = inUv;
    vColor = vec4(srgb_to_linear(inColor.rgb), inColor.a);
    vMask = pc.mask_mode;
}
