#version 450

layout(set = 0, binding = 0) uniform sampler2D texSampler;

layout(location = 0) in vec2 vUv;
layout(location = 1) in vec4 vColor;
layout(location = 2) in float vMask;

layout(location = 0) out vec4 outColor;

void main() {
    vec4 t = texture(texSampler, vUv);
    float mask = step(0.5, vMask);
    vec3 rgb = vColor.rgb * mix(t.rgb, vec3(1.0), mask);
    float alpha = mix(t.a, t.r, mask);
    outColor = vec4(rgb, vColor.a * alpha);
}
