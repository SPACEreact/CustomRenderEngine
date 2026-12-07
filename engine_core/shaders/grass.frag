#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// Tsushima Module 2: Stylized Backlit Pampas Grass G-Buffer Fragment Shader.
// Writes rich root-to-plume biome colors + rolling wind-wave sheen + vertical self-AO + high backlit SSS
// into the existing deferred G-buffer so lighting.comp, GTAO, 1-bounce SSGI, god rays & 8x DoF apply automatically.

layout(push_constant) uniform PC {
    vec4 baseColorHMin;   // rgb = baseColor, w = heightMin
    vec4 tipColorHMax;    // rgb = tipColor, w = heightMax
    vec4 sssColorWidth;   // rgb = sssColor, w = baseWidth
    vec4 timeParams;      // x = curTime, y = prevTime, z = gustBoost, w = 0
} pc;

layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec4 vCurClip;
layout(location = 3) in vec4 vPrevClip;
layout(location = 4) in vec4 vBladeInfo; // x = heightFrac, y = side, z = tintSeed, w = gust

layout(location = 0) out vec4 gAlbedo;    // albedo rgb, root-to-tip self-AO a
layout(location = 1) out vec4 gNormal;    // world normal xyz, roughness w
layout(location = 2) out vec4 gEmissive;  // emissive rgb, metallic w
layout(location = 3) out vec4 gMotion;    // velocity xy, backlit subsurface z [0..1], wetness w

void main() {
    float h = clamp(vBladeInfo.x, 0.0, 1.0);
    float tintSeed = vBladeInfo.z;
    float gust = clamp(vBladeInfo.w, 0.0, 1.0);

    // 3-stop painterly pampas gradient: deep earth-olive root -> warm ochre stalk -> luminous feathery silver-gold plume tip
    vec3 baseCol = pc.baseColorHMin.rgb;
    vec3 tipCol = pc.tipColorHMax.rgb;
    vec3 midCol = mix(baseCol, tipCol, 0.46) * vec3(1.06, 0.96, 0.80);

    vec3 albedo = (h < 0.52)
        ? mix(baseCol, midCol, smoothstep(0.0, 0.52, h))
        : mix(midCol, tipCol, smoothstep(0.45, 0.96, h));

    // Coherent clump-scale hue/value breakup + rolling silver-gold wind-wave sheen on bent sunlit plumes!
    float clumpNoise = vnoise3(vec3(vWorld.xz * 0.16, 1.3));
    albedo *= mix(0.84, 1.18, clamp(tintSeed * 0.45 + clumpNoise * 0.55, 0.0, 1.0));
    float waveSheen = gust * smoothstep(0.32, 1.0, h) * pc.timeParams.z;
    albedo = mix(albedo, tipCol * 1.24, clamp(waveSheen * 0.52, 0.0, 0.64));

    // View-dependent backlit solar sheen biasing feathery tips toward warm translucent gold/silver
    vec3 V = normalize(F.camPos.xyz - vWorld);
    vec3 Lk = length(F.keyDir.xyz) > 0.5 ? normalize(F.keyDir.xyz) : normalize(F.sunDir.xyz);
    float backSun = pow(max(dot(V, -Lk), 0.0), 4.0) * smoothstep(0.28, 1.0, h);
    albedo = mix(albedo, pc.sssColorWidth.rgb, backSun * 0.44);

    // Grounded root-to-tip self-AO + silky plume roughness
    float ao = mix(0.26, 1.0, smoothstep(0.0, 0.68, h));
    float rough = mix(0.72, 0.38, smoothstep(0.25, 1.0, h));

    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;

    vec2 vel = vec2(0.0);
    if (vCurClip.w > 1e-4 && vPrevClip.w > 0.05) {
        vec2 cur = vCurClip.xy / vCurClip.w;
        vec2 prev = vPrevClip.xy / vPrevClip.w;
        vel = (cur - prev) * 0.5;
        float vLen = length(vel);
        if (vLen > 0.25) vel *= 0.25 / vLen;
    }

    // High subsurface transmission in gMotion.z (0.35 base -> 0.94 feathery tips) drives lighting.comp backlit SSS!
    float sss = mix(0.35, 0.94, smoothstep(0.15, 0.95, h));
    gAlbedo = vec4(max(albedo, vec3(0.0)), ao);
    gNormal = vec4(N, rough);
    gEmissive = vec4(0.0);
    gMotion = vec4(vel, sss, 0.0);
}
