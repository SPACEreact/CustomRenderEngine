#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// Tsushima Module 3: Analytical-SDF 5-Lobed Crimson Maple / Fan Ginkgo Leaves + Sunlit Pollen + Wind Streaks.
// Depth-tested alpha-blended directly into hdrA (pre-SSGI/Accum) with 4-cascade CSM shadow lookup and
// blazing backlit solar SSS so leaves crossing volumetric god rays ignite with crimson-gold translucency!

layout(set = 1, binding = 1) uniform sampler2DShadow shadowMap;
layout(set = 1, binding = 2) uniform samplerCube envIrradianceTex;

layout(push_constant) uniform PC {
    vec4 colorAType;   // rgb = colorA, w = leafType (0=maple, 1=ginkgo, 2=ash)
    vec4 colorBPad;    // rgb = colorB, w = 0
    vec4 sssColorPad;  // rgb = sssColor, w = 0
    vec4 extra;        // x = time, y = 0, z = 0, w = 0
} pc;

layout(location = 0) in vec2 vUV;       // [-1..1]
layout(location = 1) in vec3 vWorld;
layout(location = 2) in vec3 vNormal;
layout(location = 3) in vec4 vMeta;     // x = kind, y = seed, z = nearFade, w = speed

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

// Analytical 5-lobed Japanese maple leaf silhouette mask in [0..1] (+ vein factor in y)
vec2 mapleLeafSDF(vec2 p) {
    // Shift origin slightly down toward stem attachment
    vec2 q = p - vec2(0.0, -0.18);
    float r = length(q);
    float a = atan(q.x, q.y); // 0 = top central lobe, +/- = side lobes
    // 5 crisp pointed lobes at 0, +/-0.70, +/-1.42 rad
    float l0 = exp(-pow(a / 0.24, 2.0)) * 0.92;
    float l1 = exp(-pow((abs(a) - 0.72) / 0.23, 2.0)) * 0.78;
    float l2 = exp(-pow((abs(a) - 1.44) / 0.22, 2.0)) * 0.52;
    float body = 0.22 * smoothstep(2.35, 1.55, abs(a));
    float maxR = max(body, max(l0, max(l1, l2)));
    // Delicate stem petiole extending downward
    float stem = step(abs(p.x), 0.032) * step(-0.88, p.y) * step(p.y, -0.16);
    float mask = max(1.0 - smoothstep(maxR - 0.06, maxR + 0.03, r), stem);
    // Subtle central lobe veins
    float vein = exp(-abs(a) * 18.0) + exp(-abs(abs(a) - 0.72) * 16.0);
    return vec2(clamp(mask, 0.0, 1.0), clamp(vein * smoothstep(0.85, 0.1, r), 0.0, 1.0));
}

// Analytical fan-shaped golden ginkgo leaf silhouette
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
        baseCol *= (1.0 - 0.16 * lv.y); // subtle darker midrib vein

        vec3 N = normalize(vNormal);
        float NoL = abs(dot(N, Lk)) * 0.72 + 0.28;
        float backSun = pow(clamp(dot(V, -Lk), 0.0, 1.0), 3.0) * 0.85 + 0.25 * max(dot(-N, Lk), 0.0);

        // Rich deep vermilion-crimson body + glowing backlit translucency when crossing sunlit god-ray shafts!
        vec3 lit = baseCol * (amb * 0.68 + keyRad * (NoL * 0.42 * sh))
                 + pc.sssColorPad.rgb * keyRad * (backSun * (0.20 + 0.92 * sh));
        lit = applyFog(lit, ro, rd, dist);
        outColor = vec4(clamp(lit, vec3(0.0), vec3(28.0)), fade);
    } else if (kind == 1) {
        // Sunlit floating pollen mote catching golden shafts
        float r2 = dot(vUV, vUV);
        float mask = exp(-r2 * 5.2);
        if (mask < 0.02) discard;
        float fwdScatter = 0.35 + 1.85 * pow(clamp(dot(V, -Lk), 0.0, 1.0), 3.5);
        vec3 col = mix(vec3(1.0, 0.88, 0.62), pc.sssColorPad.rgb, 0.28)
                 * (keyRad * (0.12 + 0.88 * sh) * fwdScatter + amb * 0.25);
        col = applyFog(col, ro, rd, dist);
        outColor = vec4(clamp(col, vec3(0.0), vec3(18.0)), mask * fade * 0.48);
    } else {
        // Graceful S-curved Tsushima guiding wind-stream wisp (ethereal silk ribbon, never straight lines)
        float along = sin(clamp(vUV.x * 0.5 + 0.5, 0.0, 1.0) * PI);
        float wave = 0.34 * sin(vUV.x * PI + seed * 6.2831853);
        float across = exp(-pow((vUV.y - wave) * 2.9, 2.0));
        float mask = along * along * across;
        if (mask < 0.01) discard;
        vec3 wCol = mix(vec3(0.84, 0.88, 0.94), vec3(1.0, 0.90, 0.74), 0.35 + 0.35 * sh)
                  * (amb * 0.55 + keyRad * (0.14 + 0.28 * sh));
        wCol = applyFog(wCol, ro, rd, dist);
        outColor = vec4(clamp(wCol, vec3(0.0), vec3(8.0)), mask * fade * 0.16);
    }
}
