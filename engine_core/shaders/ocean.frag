#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(set = 1, binding = 1) uniform sampler2D normalTex;  // normal xyz, foam
layout(set = 1, binding = 2) uniform sampler2D rippleTex;  // capillary ripples (tileable BC7 normal map)

// Hull/pier shoreline surf ring (works even when speed == 0) + V-shaped Kelvin wake & stern churn when moving.
// Returns vec2(surfaceFoam, submergedAeratedFoam).
vec2 wakeFoam(vec2 p) {
    float surf = 0.0;
    float sub = 0.0;
    for (int i = 0; i < F.wakeCount.x; ++i) {
        vec2 d = p - F.wakeA[i].xy;
        vec2 hd = F.wakeA[i].zw;
        vec2 side = vec2(hd.y, -hd.x);
        float along = dot(d, hd);
        float across = dot(d, side);
        float hl = max(F.wakeB[i].x, 0.5);
        float hb = max(F.wakeB[i].y, 0.5);
        float speed = F.wakeB[i].z;

        // Waterline contact surf ring hugging hulls, rocks, and bridge piers (stationary or moving)
        float e = (along * along) / (hl * hl) + (across * across) / (hb * hb);
        float ring = smoothstep(2.05, 1.08, e) * smoothstep(0.72, 1.02, e);
        surf = max(surf, ring * (speed > 0.25 ? 0.92 : 0.72));
        sub = max(sub, smoothstep(2.5, 1.0, e) * smoothstep(0.65, 1.0, e) * 0.65);

        if (speed > 0.25) {
            float behind = -(along + hl * 0.82);
            if (behind > 0.0) {
                float fade = exp(-behind / (14.0 * speed));
                float arm = abs(abs(across) - behind * 0.354 - hb * 0.58);
                float kelvin = exp(-arm * arm / (1.4 + behind * 0.085)) * fade;
                float centre = exp(-across * across / (hb * hb * (0.95 + behind * 0.065))) * exp(-behind / (7.5 * speed));
                surf = max(surf, max(kelvin * 0.78, centre * 0.85));
                sub = max(sub, max(kelvin * 0.65, centre * 0.92));
            }
            float bow = along - hl * 0.82;
            if (bow > -6.0 && bow < 3.5) {
                float bw = exp(-bow * bow / 5.5) * smoothstep(hb * 2.3, hb * 0.75, abs(across));
                surf = max(surf, bw * 0.80);
                sub = max(sub, bw * 0.70);
            }
        }
    }
    return vec2(surf, sub);
}

layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec2 vUV;
layout(location = 2) in vec4 vCurClip;
layout(location = 3) in vec4 vPrevClip;
layout(location = 4) in float vJacobian;

layout(location = 0) out vec4 gAlbedo;    // deep color rgb, wave-crest SSS thinness a
layout(location = 1) out vec4 gNormal;    // world normal xyz, roughness w
layout(location = 2) out vec4 gEmissive;  // submerged aerated foam r, wake mask g, jacobian b, 0 a
layout(location = 3) out vec4 gMotion;    // velocity xy, 2.0 (ocean tag!), surface foam w

void main() {
    float L = max(F.oceanParams.x, 10.0);
    const mat2 R2 = mat2(0.8660254, -0.5, 0.5, 0.8660254);
    vec4 n0 = texture(normalTex, vUV / L);
    vec4 n1 = texture(normalTex, (R2 * vUV) / (L * 0.43) + vec2(0.37, 0.61));
    float dist = length(vWorld - F.camPos.xyz);
    float detail = 1.0 - smoothstep(55.0, 420.0, dist);
    vec3 N = normalize(n0.xyz + vec3(n1.x, 0.0, n1.z) * 0.48 * detail);

    // 3-scale capillary ripples scrolled along true F.oceanWind.xy
    float t = F.camPos.w;
    vec2 wind = length(F.oceanWind.xy) > 1e-3 ? normalize(F.oceanWind.xy) : vec2(0.8, 0.6);
    vec2 windPerp = vec2(-wind.y, wind.x);
    vec3 r0 = texture(rippleTex, vUV / 7.5 + wind * t * 0.05).xyz * 2.0 - 1.0;
    vec3 r1 = texture(rippleTex, (R2 * vUV) / 3.2 + vec2(0.37, 0.11) + wind * t * 0.09).xyz * 2.0 - 1.0;
    vec3 r2 = texture(rippleTex, vUV / 1.35 + vec2(0.71, 0.53) + wind * t * 0.14).xyz * 2.0 - 1.0;
    float rip = 1.0 - smoothstep(18.0, 200.0, dist);
    N = normalize(N + vec3(r0.x + r1.x * 0.72 + r2.x * 0.52, 0.0, r0.z + r1.z * 0.72 + r2.z * 0.52) * 0.42 * rip);
    N = normalize(mix(N, vec3(0.0, 1.0, 0.0), smoothstep(320.0, 1250.0, dist)));

    // Wave-crest SSS thinness: strictly concentrated on steep, folded crests (fixes mint-green trough washout!)
    float amp = max(F.oceanDeep.w, 0.4);
    float crestNorm = clamp(vWorld.y / (amp * 0.85), 0.0, 1.0);
    float foldThin = clamp((0.95 - vJacobian) * 1.45, 0.0, 1.0);
    float steepness = clamp(1.0 - N.y, 0.0, 1.0);
    float thinness = clamp((foldThin * 0.7 + steepness * 1.1) * smoothstep(0.18, 0.92, crestNorm), 0.0, 1.0);

    // Lacy 2-stage foam: anisotropic Langmuir windrows + cellular breakup + hull/Kelvin wakes
    float foamBase = clamp((n0.w + n1.w * 0.35 * detail) * F.oceanParams.z, 0.0, 1.0);
    vec2 windUV = vec2(dot(vUV, wind) * 0.14, dot(vUV, windPerp) * 0.52);
    float windrow = fbm3(vec3(windUV - vec2(t * 0.12, 0.0), t * 0.05));
    float lace = fbm3(vec3(vUV * 0.72 - wind * t * 0.25, t * 0.15));
    float cellMask = smoothstep(0.32, 0.78, lace * 0.65 + windrow * 0.35 + foamBase * 0.45);
    float surfFoam = clamp(foamBase * cellMask * 1.25, 0.0, 1.0);
    float subFoam = clamp(foamBase * smoothstep(0.15, 0.65, windrow + 0.25) * 0.85, 0.0, 1.0);

    // Subtle wind-driven foam streaks on heavy storm seas
    float stormStreaks = smoothstep(0.68, 0.92, windrow) * clamp((F.oceanWind.z - 12.0) / 20.0, 0.0, 0.32) * F.oceanParams.z;
    subFoam = max(subFoam, stormStreaks * 0.7);
    surfFoam = max(surfFoam, stormStreaks * smoothstep(0.45, 0.82, lace));

    vec2 wf = wakeFoam(vWorld.xz);
    float wakeLace = smoothstep(0.22, 0.74, lace + wf.x * 0.45);
    surfFoam = max(surfFoam, clamp(wf.x * wakeLace, 0.0, 1.0));
    subFoam = max(subFoam, clamp(wf.y * (0.55 + 0.45 * windrow), 0.0, 1.0));

    // Distance-AA normal variance -> water roughness (suppresses distant horizon sparkle noise)
    vec3 dndu = dFdx(N);
    vec3 dndv = dFdy(N);
    float slopeVar = clamp(0.25 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.20);
    float waterRough = clamp(sqrt(0.035 * 0.035 + slopeVar * 1.8) + surfFoam * 0.62, 0.035, 0.88);

    vec2 vel = vec2(0.0);
    if (vCurClip.w > 1e-4 && vPrevClip.w > 0.05) {
        vec2 cur = vCurClip.xy / vCurClip.w;
        vec2 prev = vPrevClip.xy / vPrevClip.w;
        vel = (cur - prev) * 0.5;
        float vLen = length(vel);
        if (vLen > 0.25) vel *= 0.25 / vLen;
    }
    gAlbedo = vec4(F.oceanDeep.rgb, thinness);
    gNormal = vec4(N, waterRough);
    gEmissive = vec4(subFoam, wf.x, clamp(vJacobian, 0.0, 2.0), 0.0);
    gMotion = vec4(vel, 2.0, surfFoam);   // gMotion.z = 2.0 LOCKED ocean tag
}
