#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// Module 5: Dual-Cascade FFT Ocean Fragment Shader
// Dedicated 5-binding oceanSetLayout: dispA(0), normalA(1), dispB(2), normalB(3), rippleTex(4).
// Features true 120m + 18m dual-cascade normals/Jacobian, 2-octave Worley/cellular (F2-F1) foam webbing,
// and vivid turquoise backlit wave-crest subsurface scattering.

layout(set = 1, binding = 1) uniform sampler2D normalTexA; // Cascade A: 120m swell normal xyz, persistent foam w
layout(set = 1, binding = 3) uniform sampler2D normalTexB; // Cascade B: 18m wind-chop normal xyz, persistent foam w
layout(set = 1, binding = 4) uniform sampler2D rippleTex;  // capillary micro-ripples (tileable BC7 normal map)

vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

// Fast 2D Worley cellular edge webbing (F2 - F1 -> crisp spiderweb sea-foam bubbles)
float worleyWeb(vec2 p) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float f1 = 8.0, f2 = 8.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = hash22(n + g);
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < f1) { f2 = f1; f1 = d; }
            else if (d < f2) { f2 = d; }
        }
    }
    float edge = sqrt(f2) - sqrt(f1);
    return 1.0 - smoothstep(0.02, 0.34, edge);
}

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
        surf = max(surf, ring * (speed > 0.25 ? 0.94 : 0.76));
        sub = max(sub, smoothstep(2.5, 1.0, e) * smoothstep(0.65, 1.0, e) * 0.68);

        if (speed > 0.25) {
            float behind = -(along + hl * 0.82);
            if (behind > 0.0) {
                float fade = exp(-behind / (14.5 * speed));
                float arm = abs(abs(across) - behind * 0.354 - hb * 0.58);
                float kelvin = exp(-arm * arm / (1.45 + behind * 0.085)) * fade;
                float centre = exp(-across * across / (hb * hb * (0.95 + behind * 0.065))) * exp(-behind / (7.8 * speed));
                surf = max(surf, max(kelvin * 0.82, centre * 0.88));
                sub = max(sub, max(kelvin * 0.68, centre * 0.94));
            }
            float bow = along - hl * 0.82;
            if (bow > -6.0 && bow < 3.5) {
                float bw = exp(-bow * bow / 5.5) * smoothstep(hb * 2.3, hb * 0.75, abs(across));
                surf = max(surf, bw * 0.84);
                sub = max(sub, bw * 0.72);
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
    float LA = max(F.oceanParams.x, 10.0);
    const float LB = 18.0;
    const mat2 R2 = mat2(0.8660254, -0.5, 0.5, 0.8660254);

    float dist = length(vWorld - F.camPos.xyz);
    float rippleFade = 1.0 - smoothstep(80.0, 260.0, dist);   // Cascade B 18m wind-chop band-limit

    vec4 nA = texture(normalTexA, vUV / LA);
    vec4 nB = texture(normalTexB, vUV / LB);
    // Blend true dual-cascade normals (120m swells + 18m wind ripples)
    vec3 N = normalize(nA.xyz + vec3(nB.x, 0.0, nB.z) * (0.85 * rippleFade));

    // 3-scale capillary micro-ripples scrolled along true F.oceanWind.xy
    float t = F.camPos.w;
    vec2 wind = length(F.oceanWind.xy) > 1e-3 ? normalize(F.oceanWind.xy) : vec2(0.8, 0.6);
    vec2 windPerp = vec2(-wind.y, wind.x);
    vec3 r0 = texture(rippleTex, vUV / 6.2 + wind * t * 0.055).xyz * 2.0 - 1.0;
    vec3 r1 = texture(rippleTex, (R2 * vUV) / 2.7 + vec2(0.37, 0.11) + wind * t * 0.095).xyz * 2.0 - 1.0;
    vec3 r2 = texture(rippleTex, vUV / 1.15 + vec2(0.71, 0.53) + wind * t * 0.15).xyz * 2.0 - 1.0;
    float rip = 1.0 - smoothstep(18.0, 190.0, dist);
    N = normalize(N + vec3(r0.x + r1.x * 0.72 + r2.x * 0.50, 0.0, r0.z + r1.z * 0.72 + r2.z * 0.50) * 0.38 * rip);
    N = normalize(mix(N, vec3(0.0, 1.0, 0.0), smoothstep(320.0, 1250.0, dist)));

    // Vivid turquoise wave-crest SSS thinness: concentrated on steep, folded dual-cascade storm peaks
    float amp = max(F.oceanDeep.w, 0.4);
    float crestNorm = clamp((vWorld.y + amp * 0.12) / (amp * 0.78), 0.0, 1.0);
    float foldThin = clamp((0.98 - vJacobian) * 1.65, 0.0, 1.0);
    float steepness = clamp(1.0 - N.y, 0.0, 1.0);
    float thinness = clamp((foldThin * 0.75 + steepness * 1.25) * smoothstep(0.12, 0.85, crestNorm) * 1.25, 0.0, 1.0);

    // Module 5: 2-Octave Worley/Cellular (F2-F1) foam webbing + Langmuir windrows over dual-cascade Jacobian whitecaps
    float foamBase = clamp(max(nA.w, nB.w * 0.72 * rippleFade) * F.oceanParams.z, 0.0, 1.0);
    float worleyFade = 1.0 - smoothstep(45.0, 240.0, dist);
    float webA = worleyWeb(vUV * 0.52 - wind * t * 0.16);
    float webB = worleyWeb((R2 * vUV) * 1.38 - wind * t * 0.28 + vec2(3.1, 7.4));
    float cellular = mix(0.55, clamp(webA * 0.65 + webB * 0.55, 0.0, 1.0), worleyFade);
    vec2 windUV = vec2(dot(vUV, wind) * 0.14, dot(vUV, windPerp) * 0.52);
    float windrow = fbm3(vec3(windUV - vec2(t * 0.12, 0.0), t * 0.05));
    float lace = fbm3(vec3(vUV * 0.70 - wind * t * 0.24, t * 0.14));

    float cellMask = smoothstep(0.24, 0.82, cellular * 0.55 + lace * 0.30 + windrow * 0.25 + foamBase * 0.40);
    float surfFoam = clamp(foamBase * cellMask * 1.35, 0.0, 1.0);
    float subFoam = clamp(foamBase * smoothstep(0.14, 0.65, windrow * 0.65 + cellular * 0.45 + 0.18) * 0.90, 0.0, 1.0);

    // Wind-driven foam streaks on heavy storm seas broken up by cellular lace
    float stormStreaks = smoothstep(0.65, 0.90, windrow) * clamp((F.oceanWind.z - 12.0) / 20.0, 0.0, 0.34) * F.oceanParams.z;
    subFoam = max(subFoam, stormStreaks * 0.72);
    surfFoam = max(surfFoam, stormStreaks * smoothstep(0.32, 0.80, cellular * 0.6 + lace * 0.4));

    // Break up hull & Kelvin wakes with cellular Worley bubble webbing
    vec2 wf = wakeFoam(vWorld.xz);
    float wakeWeb = smoothstep(0.16, 0.76, cellular * 0.58 + lace * 0.32 + wf.x * 0.45);
    surfFoam = max(surfFoam, clamp(wf.x * wakeWeb * 1.15, 0.0, 1.0));
    subFoam = max(subFoam, clamp(wf.y * (0.50 + 0.50 * (windrow * 0.55 + cellular * 0.45)), 0.0, 1.0));

    // Distance-AA normal variance -> water roughness (suppresses distant horizon sparkle noise)
    vec3 dndu = dFdx(N);
    vec3 dndv = dFdy(N);
    float slopeVar = clamp(0.25 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.20);
    float waterRough = clamp(sqrt(0.032 * 0.032 + slopeVar * 1.8) + surfFoam * 0.64, 0.032, 0.88);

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
