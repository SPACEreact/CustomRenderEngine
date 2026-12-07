#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(set = 1, binding = 1) uniform sampler2D normalTex;  // normal xyz, foam
layout(set = 1, binding = 2) uniform sampler2D rippleTex;  // capillary ripples (tileable BC7 normal map)

// hull foam around each ship at the waterline + V-shaped Kelvin wake (19.5 deg half-angle) and a turbulent centre
float wakeFoam(vec2 p) {
    float foam = 0.0;
    for (int i = 0; i < F.wakeCount.x; ++i) {
        vec2 d = p - F.wakeA[i].xy, hd = F.wakeA[i].zw, side = vec2(hd.y, -hd.x);
        float along = dot(d, hd), across = dot(d, side);
        float hl = F.wakeB[i].x, hb = F.wakeB[i].y, speed = F.wakeB[i].z;
        float e = (along * along) / (hl * hl) + (across * across) / (hb * hb);
        foam = max(foam, smoothstep(1.9, 1.05, e) * smoothstep(0.75, 1.0, e) * 0.9);       // ring hugging the hull
        float behind = -(along + hl * 0.85);
        if (behind > 0.0) {
            float fade = exp(-behind / (13.0 * speed));
            float arm = abs(abs(across) - behind * 0.354 - hb * 0.6);
            float kelvin = exp(-arm * arm / (1.5 + behind * 0.08)) * fade;
            float centre = exp(-across * across / (hb * hb * (1.0 + behind * 0.06))) * exp(-behind / (7.0 * speed));
            foam = max(foam, max(kelvin * 0.75, centre * 0.85));
        }
        float bow = along - hl * 0.8;   // bow wave
        if (bow > -6.0 && bow < 3.0) foam = max(foam, exp(-bow * bow / 6.0) * smoothstep(hb * 2.2, hb * 0.8, abs(across)) * 0.7);
    }
    return foam;
}

layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec2 vUV;
layout(location = 2) in vec4 vCurClip;
layout(location = 3) in vec4 vPrevClip;

layout(location = 0) out vec4 gAlbedo;
layout(location = 1) out vec4 gNormal;
layout(location = 2) out vec4 gEmissive;
layout(location = 3) out vec4 gMotion;

void main() {
    float L = F.oceanParams.x;
    vec4 n0 = texture(normalTex, vUV / L);
    vec4 n1 = texture(normalTex, vUV / (L * 0.37) + vec2(0.31, 0.77));
    float dist = length(vWorld - F.camPos.xyz);
    float detail = 1.0 - smoothstep(60.0, 400.0, dist);
    vec3 N = normalize(n0.xyz + vec3(n1.x, 0.0, n1.z) * 0.45 * detail);
    // capillary ripples: 3 scales scrolled along the wind, faded with distance
    float t = F.camPos.w;
    vec2 wind = vec2(0.8, 0.6);
    vec3 r0 = texture(rippleTex, vUV / 7.0 + wind * t * 0.045).xyz * 2.0 - 1.0;
    vec3 r1 = texture(rippleTex, vUV / 3.1 + vec2(0.37, 0.11) + wind * t * 0.08).xyz * 2.0 - 1.0;
    vec3 r2 = texture(rippleTex, vUV / 1.3 + vec2(0.71, 0.53) + wind * t * 0.13).xyz * 2.0 - 1.0;
    float rip = 1.0 - smoothstep(15.0, 180.0, dist);
    N = normalize(N + vec3(r0.x + r1.x * 0.7 + r2.x * 0.5, 0.0, r0.z + r1.z * 0.7 + r2.z * 0.5) * 0.35 * rip);
    N = normalize(mix(N, vec3(0, 1, 0), smoothstep(300.0, 1200.0, dist)));
    float foam = clamp(n0.w + n1.w * 0.3 * detail, 0.0, 1.0);
    // streaky foam texture
    float streak = fbm3(vec3(vUV * 0.35, F.camPos.w * 0.1));
    foam *= smoothstep(0.25, 0.75, streak + foam * 0.5);
    float wf = wakeFoam(vWorld.xz);
    foam = max(foam, wf * smoothstep(0.2, 0.7, fbm3(vec3(vWorld.xz * 0.45, t * 0.3)) + wf * 0.4));
    vec2 cur = vCurClip.xy / vCurClip.w, prev = vPrevClip.xy / vPrevClip.w;
    gAlbedo = vec4(F.oceanDeep.rgb, 1.0);
    gNormal = vec4(N, 0.04 + foam * 0.5);
    gEmissive = vec4(0.0, 0.0, 0.0, 0.0);
    gMotion = vec4((cur - prev) * 0.5, 1.0, foam);
}
