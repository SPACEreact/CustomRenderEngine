#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// Multi-Species Foliage G-Buffer Fragment Shader:
//   species 0: Tall Pampas Grass (root->ochre->silver-gold plume + backlit SSS)
//   species 1: Wild Ferns & Clover (deep mossy-emerald fronds with midrib)
//   species 2: Scattered Mossy Pebbles (basalt stone speckled with green moss)
//   species 3: Fallen Crimson Maple Leaf Litter (star-cutout autumn crimson leaves carpeting paths)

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
layout(location = 4) in vec4 vBladeInfo; // x = hFrac, y = side, z = tintSeed, w = gust
layout(location = 5) flat in int vSpecies;

layout(location = 0) out vec4 gAlbedo;    // albedo rgb, AO a
layout(location = 1) out vec4 gNormal;    // world normal xyz, roughness w
layout(location = 2) out vec4 gEmissive;  // emissive rgb, metallic w
layout(location = 3) out vec4 gMotion;    // velocity xy, subsurface z, wetness w

void main() {
    float h = clamp(vBladeInfo.x, 0.0, 1.0);
    float side = vBladeInfo.y;
    float tintSeed = vBladeInfo.z;
    float gust = clamp(vBladeInfo.w, 0.0, 1.0);

    vec3 albedo;
    float ao = 1.0;
    float rough = 0.65;
    float sss = 0.35;

    if (vSpecies == 1) {
        // Short Wild Ferns & Clover
        float midrib = exp(-abs(side) * 5.0);
        vec3 fBase = vec3(0.055, 0.125, 0.038);
        vec3 fTip = vec3(0.165, 0.285, 0.075);
        albedo = mix(fBase, fTip, smoothstep(0.0, 0.9, h));
        albedo *= (1.0 - 0.14 * midrib);
        albedo *= mix(0.82, 1.22, tintSeed);
        ao = mix(0.32, 0.95, smoothstep(0.0, 0.7, h));
        rough = mix(0.68, 0.44, h);
        sss = mix(0.28, 0.72, h);
    } else if (vSpecies == 2) {
        // Scattered Mossy Pebbles
        float mossNoise = vnoise3(vWorld * 8.5);
        vec3 stone = vec3(0.11, 0.11, 0.12) * mix(0.75, 1.25, tintSeed);
        vec3 moss = vec3(0.09, 0.18, 0.05);
        float mossMask = smoothstep(0.38, 0.68, mossNoise * 0.65 + h * 0.45);
        albedo = mix(stone, moss, mossMask);
        ao = mix(0.45, 0.95, h);
        rough = mix(0.62, 0.85, mossMask);
        sss = 0.0;
    } else if (vSpecies == 3) {
        // Fallen Crimson Maple Leaf Litter: star-lobe silhouette cutout on path floor
        vec2 p = vec2(side, (h - 0.5) * 2.0);
        float r = length(p);
        float ang = atan(p.x, p.y);
        float maxR = 0.58 + 0.32 * cos(ang * 5.0);
        if (r > maxR) discard;
        vec3 cDark = vec3(0.46, 0.035, 0.018);
        vec3 cBright = vec3(0.82, 0.165, 0.028);
        albedo = mix(cDark, cBright, fract(tintSeed * 2.37 + vnoise3(vWorld * 2.4) * 0.4));
        ao = mix(0.45, 0.88, r / max(maxR, 0.1));
        rough = 0.58;
        sss = 0.32;
    } else {
        // Tall Pampas Grass
        vec3 baseCol = pc.baseColorHMin.rgb;
        vec3 tipCol = pc.tipColorHMax.rgb;
        vec3 midCol = mix(baseCol, tipCol, 0.46) * vec3(1.06, 0.96, 0.80);

        albedo = (h < 0.52)
            ? mix(baseCol, midCol, smoothstep(0.0, 0.52, h))
            : mix(midCol, tipCol, smoothstep(0.45, 0.96, h));

        float clumpNoise = vnoise3(vec3(vWorld.xz * 0.16, 1.3));
        albedo *= mix(0.84, 1.18, clamp(tintSeed * 0.45 + clumpNoise * 0.55, 0.0, 1.0));
        float waveSheen = gust * smoothstep(0.32, 1.0, h) * pc.timeParams.z;
        albedo = mix(albedo, tipCol * 1.24, clamp(waveSheen * 0.52, 0.0, 0.64));

        vec3 V = normalize(F.camPos.xyz - vWorld);
        vec3 Lk = length(F.keyDir.xyz) > 0.5 ? normalize(F.keyDir.xyz) : normalize(F.sunDir.xyz);
        float backSun = pow(max(dot(V, -Lk), 0.0), 4.0) * smoothstep(0.28, 1.0, h);
        albedo = mix(albedo, pc.sssColorWidth.rgb, backSun * 0.44);

        ao = mix(0.26, 1.0, smoothstep(0.0, 0.68, h));
        rough = mix(0.72, 0.38, smoothstep(0.25, 1.0, h));
        sss = mix(0.35, 0.94, smoothstep(0.15, 0.95, h));
    }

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

    gAlbedo = vec4(max(albedo, vec3(0.0)), ao);
    gNormal = vec4(N, rough);
    gEmissive = vec4(0.0);
    gMotion = vec4(vel, sss, 0.0);
}
