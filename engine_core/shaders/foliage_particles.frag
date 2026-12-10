#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// 4-Layer Analytical-SDF Particle Fragment Shader:
//   kind 0: 5-Lobed Crimson Maple / Fan Ginkgo Leaves with backlit SSS
//   kind 1: Sunbeam-Modulated God-Ray Dust Motes & Pollen
//   kind 2: Ground-Skimming Mist Ribbons
//   kind 3: Wind-Whipped Grass Seeds & Micro-Flecks

layout(set = 1, binding = 1) uniform sampler2DShadow shadowMap;
layout(set = 1, binding = 2) uniform samplerCube envIrradianceTex;

layout(push_constant) uniform PC {
    vec4 colorAType;   // rgb = colorA, w = leafType (0=maple, 1=ginkgo, 2=ash)
    vec4 colorBPad;    // rgb = colorB, w = 0
    vec4 sssColorPad;  // rgb = sssColor, w = 0
    vec4 extra;        // x = time, y = 0, z = 0, w = 0
} pc;

layout(location = 0) in vec2 vUV;
layout(location = 1) in vec3 vWorld;
layout(location = 2) in vec3 vNormal;
layout(location = 3) in vec4 vMeta; // x = kind, y = seed, z = nearFade, w = glowOrGust

layout(location = 0) out vec4 outColor;

float sampleCSM(vec3 wp, vec3 Lk) {
    float dist = length(wp - F.camPos.xyz);
    if (dist > F.csmSplits.w) return 1.0;
    int c = 3;
    if (dist < F.csmSplits.x) c = 0;
    else if (dist < F.csmSplits.y) c = 1;
    else if (dist < F.csmSplits.z) c = 2;
    vec4 lp = F.csm[c] * vec4(wp + Lk * 0.08, 1.0);
    vec3 ndc = lp.xyz / lp.w;
    vec2 luv = ndc.xy * 0.5 + 0.5;
    if (any(lessThan(luv, vec2(0.01))) || any(greaterThan(luv, vec2(0.99))) || ndc.z >= 1.0) return 1.0;
    float tiles = max(F.csmParams.x, 1.0);
    vec2 tileOff = vec2(float(c % int(tiles)), float(c / int(tiles))) / tiles;
    vec2 atlasUV = tileOff + luv / tiles;
    return texture(shadowMap, vec3(atlasUV, ndc.z - 0.0012));
}

vec2 mapleLeafSDF(vec2 p) {
    vec2 q = p - vec2(0.0, -0.18);
    float r = length(q);
    float a = atan(q.x, q.y);
    float l0 = exp(-pow(a / 0.24, 2.0)) * 0.92;
    float l1 = exp(-pow((abs(a) - 0.72) / 0.23, 2.0)) * 0.78;
    float l2 = exp(-pow((abs(a) - 1.44) / 0.22, 2.0)) * 0.52;
    float body = 0.22 * smoothstep(2.35, 1.55, abs(a));
    float maxR = max(body, max(l0, max(l1, l2)));
    float stem = step(abs(p.x), 0.032) * step(-0.88, p.y) * step(p.y, -0.16);
    float mask = max(1.0 - smoothstep(maxR - 0.06, maxR + 0.03, r), stem);
    float vein = exp(-abs(a) * 18.0) + exp(-abs(abs(a) - 0.72) * 16.0);
    return vec2(clamp(mask, 0.0, 1.0), clamp(vein * smoothstep(0.85, 0.1, r), 0.0, 1.0));
}

vec2 ginkgoLeafSDF(vec2 p) {
    vec2 q = p - vec2(0.0, -0.45);
    float r = length(q);
    float a = atan(q.x, q.y);
    float notch = 0.16 * exp(-pow(a / 0.14, 2.0));
    float fan = smoothstep(0.92, 0.78, abs(a)) * (1.0 - smoothstep(1.12 - notch, 1.18 - notch, r)) * smoothstep(0.10, 0.18, r);
    float stem = step(abs(p.x), 0.028) * step(-0.90, p.y) * step(p.y, -0.35);
    float vein = 0.5 + 0.5 * cos(a * 28.0);
    return vec2(clamp(max(fan, stem), 0.0, 1.0), vein * 0.35);
}

void main() {
    int kind = int(vMeta.x + 0.5);
    float seed = vMeta.y;
    float fade = vMeta.z;
    float extraScalar = vMeta.w;
    if (fade < 0.01) discard;

    vec3 ro = F.camPos.xyz;
    vec3 rd = normalize(vWorld - ro);
    vec3 V = -rd;
    float dist = length(vWorld - ro);
    vec3 Lk = length(F.keyDir.xyz) > 0.5 ? normalize(F.keyDir.xyz) : normalize(F.sunDir.xyz);
    vec3 keyRad = (F.rimDir.w > 0.0) ? (F.rimColor.rgb * F.rimDir.w) : (F.sunColor.rgb * F.sunDir.w);
    float sh = sampleCSM(vWorld, Lk);
    vec3 amb = texture(envIrradianceTex, normalize(vNormal)).rgb * F.hdriParams.y;

    if (kind == 0) {
        int leafType = int(pc.colorAType.w + 0.5);
        vec2 lv = (leafType == 1) ? ginkgoLeafSDF(vUV) : mapleLeafSDF(vUV);
        if (lv.x < 0.45) discard;

        vec3 baseCol = mix(pc.colorAType.rgb, pc.colorBPad.rgb, seed * 0.72);
        baseCol *= (1.0 - 0.16 * lv.y);
        vec3 N = normalize(vNormal);
        float NoL = abs(dot(N, Lk)) * 0.72 + 0.28;
        float backSun = pow(clamp(dot(V, -Lk), 0.0, 1.0), 3.0) * 0.85 + 0.25 * max(dot(-N, Lk), 0.0);

        vec3 lit = baseCol * (amb * 0.68 + keyRad * (NoL * 0.42 * sh))
                 + pc.sssColorPad.rgb * keyRad * (backSun * (0.20 + 0.92 * sh));
        lit = applyFog(lit, ro, rd, dist);
        outColor = vec4(clamp(lit, vec3(0.0), vec3(28.0)), fade);
    } else if (kind == 1) {
        // Layer 2: Sunbeam-modulated dust motes / pollen (sparkle inside sunlit beam)
        float r2 = dot(vUV, vUV);
        float mask = exp(-r2 * 5.8);
        if (mask < 0.02) discard;
        int leafType = int(pc.colorAType.w + 0.5);
        float shGate = (leafType == 3) ? smoothstep(0.28, 0.88, sh) : (0.25 + 0.95 * sh);
        if (leafType == 3 && shGate < 0.02) discard;
        float beamBoost = clamp(extraScalar, 0.12, 2.2) * shGate;
        float fwdScatter = 0.35 + 1.95 * pow(clamp(dot(V, -Lk), 0.0, 1.0), 3.5);
        vec3 col = mix(vec3(1.0, 0.82, 0.46), pc.sssColorPad.rgb, 0.25)
                 * (keyRad * (beamBoost * fwdScatter) + amb * 0.12);
        col = applyFog(col, ro, rd, dist);
        float opScale = (leafType == 3) ? 0.30 : 0.56;
        outColor = vec4(clamp(col, vec3(0.0), vec3(12.0)), mask * fade * opScale * clamp(beamBoost, 0.2, 1.35));
    } else if (kind == 2) {
        // Layer 3: Ground-skimming translucent mist curls
        float radial = exp(-dot(vUV * vec2(0.85, 1.35), vUV * vec2(0.85, 1.35)) * 2.2);
        float curlTex = 0.62 + 0.38 * sin(vUV.x * 4.2 + seed * 6.28 + pc.extra.x * 0.45);
        float mask = radial * curlTex;
        if (mask < 0.015) discard;
        vec3 mistCol = mix(F.fogColor.rgb, F.skyHorizon.rgb + keyRad * 0.15, 0.28 + 0.45 * sh);
        mistCol = applyFog(mistCol, ro, rd, dist);
        outColor = vec4(clamp(mistCol, vec3(0.0), vec3(6.0)), mask * fade * 0.11);
    } else {
        // Layer 4: Wind-whipped grass seeds / micro-flecks
        float along = sin(clamp(vUV.x * 0.5 + 0.5, 0.0, 1.0) * PI);
        float across = exp(-vUV.y * vUV.y * 4.5);
        float mask = along * along * across;
        if (mask < 0.02) discard;
        float gustVis = smoothstep(0.18, 0.72, extraScalar);
        vec3 sCol = mix(vec3(0.92, 0.86, 0.62), pc.colorBPad.rgb, seed * 0.45)
                  * (amb * 0.55 + keyRad * (0.28 + 0.75 * sh));
        sCol = applyFog(sCol, ro, rd, dist);
        outColor = vec4(clamp(sCol, vec3(0.0), vec3(12.0)), mask * fade * (0.22 + 0.36 * gustVis));
    }
}
