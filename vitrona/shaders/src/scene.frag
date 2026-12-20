#version 450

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

layout(set = 0, binding = 1) uniform sampler2D texSampler;
layout(set = 0, binding = 2) uniform sampler2D shadowMap;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 tint;
    vec4 params; // x: unlit, y: emissive multiplier, z: uv scale, w: wind strength
    vec4 extra;  // x: specular, y: translucency, z: time, w: reserved
} pc;

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUv;
layout(location = 3) in vec4 vColor;

layout(location = 0) out vec4 outColor;

vec3 aces_filmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float sample_shadow(vec3 world_pos, vec3 n, float ndl) {
    // Normal offset + slope-scaled bias reduce acne without heavy peter-panning.
    float ndotl = clamp(ndl, 0.0, 1.0);
    float bias = max(0.0018 * (1.0 - ndotl), 0.00045);
    vec3 pos = world_pos + n * 0.045;
    vec4 light_space = scene.light_view_proj * vec4(pos, 1.0);
    vec3 proj = light_space.xyz / light_space.w;
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }

    vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
    float sum = 0.0;
    // 3x3 PCF; offsets slightly rotated per pixel to hide banding.
    float angle = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
    float cs = cos(angle);
    float sn = sin(angle);
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            vec2 offset = vec2(float(x), float(y));
            offset = vec2(offset.x * cs - offset.y * sn, offset.x * sn + offset.y * cs);
            float depth = texture(shadowMap, uv + offset * texel * 1.35).r;
            sum += (proj.z - bias > depth) ? 0.0 : 1.0;
        }
    }
    return sum / 9.0;
}

void main() {
    vec4 texel = texture(texSampler, vUv);
    if (texel.a < 0.05) {
        discard;
    }

    vec3 base = texel.rgb * vColor.rgb;
    vec3 color;
    if (pc.params.x > 0.5) {
        color = base * pc.params.y;
    } else {
        vec3 n = normalize(vNormal);
        vec3 l = normalize(scene.sun_dir_intensity.xyz);
        vec3 v = normalize(scene.camera_pos_time.xyz - vWorldPos);
        vec3 sun = scene.sun_color.rgb * scene.sun_dir_intensity.w;

        float ndl = max(dot(n, l), 0.0);
        float shadow = 1.0;
        if (scene.post_params.z > 0.5) {
            shadow = sample_shadow(vWorldPos, n, ndl);
        }

        float hemi = 0.5 + 0.5 * n.y;
        vec3 ambient_light = scene.ambient.rgb * (0.62 + 0.38 * hemi)
            + vec3(0.018, 0.030, 0.014) * (1.0 - hemi); // subtle warm-green ground bounce
        vec3 direct = sun * ndl * shadow;
        vec3 diffuse = base * (ambient_light + direct);

        // Blinn-Phong specular for slightly glossy surfaces (rocks, metal, waxed leaves).
        vec3 h = normalize(l + v);
        float spec_power = 64.0;
        float spec = pow(max(dot(n, h), 0.0), spec_power) * pc.extra.x * shadow * step(0.0001, ndl);
        vec3 specular = sun * spec;

        // Light transmitted through thin foliage when the sun is behind it.
        float back = pow(clamp(dot(v, -l), 0.0, 1.0), 3.0) * 0.85 + 0.15;
        vec3 transmitted = base * sun * pc.extra.y * back * (0.35 + 0.65 * ndl) * shadow;

        color = diffuse + specular + transmitted;
    }

    float dist = length(vWorldPos - scene.camera_pos_time.xyz);
    float fog = 1.0 - exp(-dist * scene.fog_color_density.w);
    color = mix(color, scene.fog_color_density.rgb, clamp(fog, 0.0, 1.0));

    if (scene.post_params.y > 0.5) {
        color = aces_filmic(color * scene.post_params.x);
    }
    // Triangular-PDF dither to hide 8-bit banding in smooth gradients.
    float dither = (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
    outColor = vec4(color + dither, vColor.a);
}
