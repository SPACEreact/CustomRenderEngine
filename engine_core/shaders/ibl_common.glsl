// Image-based lighting helpers shared by the IBL bake passes and lighting.comp.
// The sky is an equirect RGBM texture (rgb * a * range, BC7) rotated about +Y.
#ifndef IBL_COMMON_GLSL
#define IBL_COMMON_GLSL
const float IBL_PI = 3.14159265359;

vec2 equirectUV(vec3 d, float rotation) {
    float u = atan(d.z, d.x) / (2.0 * IBL_PI) + 0.5 - rotation / (2.0 * IBL_PI);
    float v = acos(clamp(d.y, -1.0, 1.0)) / IBL_PI;
    return vec2(u, v);
}

vec3 decodeRGBM(vec4 s, float range) { return s.rgb * s.rgb * s.a * range; }   // sqrt-encoded rgb, block multiplier

// face 0..5 = +X -X +Y -Y +Z -Z, uv in [0,1] (Vulkan cube conventions)
vec3 cubeDir(int face, vec2 uv) {
    vec2 p = uv * 2.0 - 1.0;
    vec3 d;
    if (face == 0) d = vec3(1.0, -p.y, -p.x);
    else if (face == 1) d = vec3(-1.0, -p.y, p.x);
    else if (face == 2) d = vec3(p.x, 1.0, p.y);
    else if (face == 3) d = vec3(p.x, -1.0, -p.y);
    else if (face == 4) d = vec3(p.x, -p.y, 1.0);
    else d = vec3(-p.x, -p.y, -1.0);
    return normalize(d);
}

vec2 hammersley(uint i, uint n) {
    uint b = i;
    b = (b << 16u) | (b >> 16u);
    b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
    b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
    b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
    b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
    return vec2(float(i) / float(n), float(b) * 2.3283064365386963e-10);
}

vec3 importanceGGX(vec2 xi, vec3 N, float a) {
    float phi = 2.0 * IBL_PI * xi.x;
    float cosT = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    float sinT = sqrt(1.0 - cosT * cosT);
    vec3 H = vec3(sinT * cos(phi), sinT * sin(phi), cosT);
    vec3 up = abs(N.z) < 0.999 ? vec3(0, 0, 1) : vec3(1, 0, 0);
    vec3 T = normalize(cross(up, N)), B = cross(N, T);
    return normalize(T * H.x + B * H.y + N * H.z);
}
#endif
