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

layout(location = 0) in vec2 vNdc;
layout(location = 0) out vec4 outColor;

vec3 aces_filmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float fbm_clouds(vec2 p) {
    float value = 0.0;
    float amplitude = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 5; i++) {
        value += amplitude * noise2(p);
        p = rot * p * 2.03 + vec2(1.7, 9.2);
        amplitude *= 0.5;
    }
    return value;
}

void main() {
    vec4 far_point = scene.inv_view_proj * vec4(vNdc, 1.0, 1.0);
    vec3 dir = normalize(far_point.xyz / far_point.w - scene.camera_pos_time.xyz);
    float time = scene.camera_pos_time.w;

    float up = clamp(dir.y, 0.0, 1.0);
    // Three-stop gradient: a narrow horizon band, a pale mid sky and a saturated zenith.
    float high_blend = smoothstep(0.0, 0.58, up);
    float horizon_glow = exp(-up * 13.0);
    vec3 color = mix(scene.sky_mid_color.rgb, scene.sky_zenith_color.rgb, high_blend);
    color = mix(color, scene.sky_horizon_color.rgb, horizon_glow);

    vec3 sun_dir = normalize(scene.sun_dir_intensity.xyz);
    float sd = max(dot(dir, sun_dir), 0.0);
    vec3 sun_tint = scene.sun_color.rgb * scene.sun_dir_intensity.w;
    float sun_above = smoothstep(-0.03, 0.06, sun_dir.y);

    // Layered procedural clouds (projected onto a virtual plane above the camera).
    if (dir.y > 0.01) {
        vec2 cuv = dir.xz / (dir.y + 0.12) * 0.28;
        vec2 cloud_wind = vec2(time * 0.007, time * 0.003);
        float base_shape = fbm_clouds(cuv + cloud_wind);
        float detail = fbm_clouds(cuv * 2.4 - cloud_wind * 1.6 + vec2(4.3, 1.9));
        float field = base_shape * 0.74 + detail * 0.26;
        float density = smoothstep(0.38, 0.60, field);
        density *= smoothstep(0.005, 0.10, dir.y);

        if (density > 0.001) {
            vec2 sun_flat = normalize(sun_dir.xz + vec2(1e-4));
            vec2 dir_flat = normalize(dir.xz + vec2(1e-4));
            float facing_sun = clamp(dot(dir_flat, sun_flat) * 0.5 + 0.5, 0.0, 1.0);
            // Approximate self-shadowing: compare the cloud coverage a little toward the sun.
            float toward_sun = fbm_clouds(cuv + sun_flat * 0.22 + cloud_wind);
            float lit = clamp(0.50 + (base_shape - toward_sun) * 2.8, 0.0, 1.0);
            lit = mix(lit, 1.0, facing_sun * 0.30);

            vec3 shadow_col = mix(scene.sky_mid_color.rgb * 0.78, scene.sky_zenith_color.rgb, 0.35);
            vec3 lit_col = mix(vec3(0.82, 0.84, 0.90), sun_tint * 0.62 + vec3(0.38), 0.55);
            vec3 cloud_col = mix(shadow_col, lit_col, lit);

            // Bright rim where thin cloud passes near the sun (silver lining).
            cloud_col += sun_tint * sun_above * pow(sd, 10.0) * (1.0 - density) * 1.4;
            cloud_col += sun_tint * sun_above * pow(sd, 64.0) * 0.25;

            color = mix(color, cloud_col, density * 0.88);
        }
    }

    // Warm glow around the sun (mie-like forward scattering) and a bright solar disc.
    color += sun_tint * sun_above * (pow(sd, 5.0) * 0.07 + pow(sd, 42.0) * 0.30);
    // Thin horizon haze, matching the scene fog colour.
    color = mix(color, scene.fog_color_density.rgb, horizon_glow * 0.22);

    if (dir.y < 0.0) {
        float down = clamp(-dir.y * 5.0, 0.0, 1.0);
        vec3 below = mix(scene.sky_horizon_color.rgb, scene.sky_mid_color.rgb, 0.35);
        color = mix(below, below * 0.55, down);
    }

    if (scene.post_params.y > 0.5) {
        color = aces_filmic(color * scene.post_params.x);
    }
    // Dither to avoid visible banding in the smooth sky gradient.
    float dither = (hash21(gl_FragCoord.xy + 0.37) - 0.5) / 255.0;
    outColor = vec4(color + dither, 1.0);
}
