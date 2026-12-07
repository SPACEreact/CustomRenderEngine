#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "particle_common.glsl"
// Lit flipbook sprite: motion-vector frame blending, normal-mapped volume shading,
// soft depth fade, CSM key-light shadowing (binding 11), IBL ambient, and HG rim forward scattering.
layout(set = 1, binding = 1) uniform sampler2D gDepth;
layout(set = 1, binding = 2) uniform sampler2D smokeColor;
layout(set = 1, binding = 3) uniform sampler2D smokeNormal;
layout(set = 1, binding = 4) uniform sampler2D smokeMotion;
layout(set = 1, binding = 5) uniform sampler2D fireColor;
layout(set = 1, binding = 6) uniform sampler2D fireNormal;
layout(set = 1, binding = 7) uniform sampler2D fireMotion;
layout(set = 1, binding = 8) uniform sampler2D fireEmissive;
layout(set = 1, binding = 9) uniform samplerCube iblIrradiance;
layout(set = 1, binding = 11) uniform sampler2DShadow shadowMap;

layout(location = 0) in vec2 vUV;
layout(location = 1) flat in int vId;
layout(location = 2) in vec3 vWorld;
layout(location = 3) in vec3 vRight;
layout(location = 4) in vec3 vUp;
layout(location = 5) in vec3 vFwd;
layout(location = 0) out vec4 outColor;

const float GRID = 8.0, CELL_PX = 256.0;

vec2 cellUV(float f, vec2 uv) {
    uv = clamp(uv, vec2(1.5 / CELL_PX), vec2(1.0 - 1.5 / CELL_PX));
    return (vec2(mod(f, GRID), floor(f / GRID)) + uv) / GRID;
}

vec3 iblDirP(vec3 d) {
    if (F.hdriParams.z < 0.5 || F.hdriParams.z > 1.5) return d;
    float c = cos(F.hdriParams.x), s = sin(F.hdriParams.x);
    return vec3(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}

float particleShadow(vec3 wp, float dist) {
    if (dist >= F.csmSplits.w) return 1.0;
    int c = dist < F.csmSplits.x ? 0 : (dist < F.csmSplits.y ? 1 : (dist < F.csmSplits.z ? 2 : 3));
    vec4 lp = F.csm[c] * vec4(wp, 1.0);
    vec3 p = lp.xyz / lp.w;
    vec2 uv = p.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || p.z > 1.0) return 1.0;
    float tiles = F.csmParams.x, tileSize = F.csmParams.y;
    vec2 atlas = vec2(textureSize(shadowMap, 0));
    vec2 origin = vec2(float(c % int(tiles)), float(c / int(tiles))) * tileSize;
    vec2 sampleUV = (origin + clamp(uv, vec2(0.002), vec2(0.998)) * tileSize) / atlas;
    // Soft shadow blend (smoke is translucent, never pitch black)
    return mix(0.32, 1.0, texture(shadowMap, vec3(sampleUV, p.z - 0.0006)));
}

void main() {
    Particle p = P[vId];
    bool fire = p.params.z > 0.5;
    float fr = clamp(p.params.x, 0.0, 63.0);
    float f0 = floor(fr), f1 = min(f0 + 1.0, 63.0), w = fr - f0;
    float flow = p.emis.w;
    vec2 mv = ((fire ? texture(fireMotion, cellUV(f0, vUV)) : texture(smokeMotion, cellUV(f0, vUV))).rg * 2.0 - 1.0) * flow;
    vec2 uv0 = cellUV(f0, vUV - mv * w), uv1 = cellUV(f1, vUV + mv * (1.0 - w));
    vec4 c = fire ? mix(texture(fireColor, uv0), texture(fireColor, uv1), w) : mix(texture(smokeColor, uv0), texture(smokeColor, uv1), w);
    vec3 nt = fire ? mix(texture(fireNormal, uv0).xyz, texture(fireNormal, uv1).xyz, w)
                   : mix(texture(smokeNormal, uv0).xyz, texture(smokeNormal, uv1).xyz, w);
    nt = nt * 2.0 - 1.0;
    float a = c.a * p.params.w;

    // Soft particles: fade smoothly against opaque depth and right in front of the lens
    vec2 suv = gl_FragCoord.xy * F.screen.zw;
    float depth = texture(gDepth, suv).r;
    float dist = length(vWorld - F.camPos.xyz);
    if (depth < 1.0) {
        vec4 wp = F.invViewProj * vec4(suv * 2.0 - 1.0, depth, 1.0);
        float sceneDist = length(wp.xyz / wp.w - F.camPos.xyz);
        a *= clamp((sceneDist - dist) / max(p.posSize.w * 0.35, 0.5), 0.0, 1.0);
    }
    a *= smoothstep(0.8, 4.8, dist);
    if (a < 0.002) discard;

    vec3 N = normalize(vRight * nt.x + vUp * nt.y - vFwd * max(nt.z, 0.05));
    float baked = c.r;
    vec3 Ls = normalize(F.sunDir.xyz);
    // Module 2: 2-octave Beer-Lambert multi-scattering (sculptural dark soot cores + luminous translucent edges)
    float tau = (1.0 - baked) * 2.5 + c.a * 0.95;
    float msTrans = beerLambert2Oct(tau);
    float occl = clamp(msTrans * 0.82, 0.14, 1.15);
    float sh = particleShadow(vWorld, dist);
    float shSun = F.rimDir.w > 0.0 ? 1.0 : sh;

    float phaseSun = dualHG(dot(vFwd, Ls)) * 4.0 * PI;
    float thin = (1.0 - c.a) * (1.0 - c.a);
    vec3 lit = F.sunColor.rgb * F.sunDir.w * ((max(dot(N, Ls), 0.0) * 0.58 + 0.22) * occl + phaseSun * thin * 0.16 * msTrans) * 0.34 * shSun;
    if (F.hdriParams.z > 0.5) {
        lit += textureLod(iblIrradiance, iblDirP(N), 0.0).rgb * F.hdriParams.y * occl * 0.46;
    } else {
        lit += mix(F.skyHorizon.rgb, F.skyZenith.rgb, 0.5) * occl * 0.52;
    }
    lit += vec3(0.55, 0.62, 0.85) * F.sunColor.w * occl;

    if (F.rimDir.w > 0.0) {
        vec3 Lr = normalize(F.rimDir.xyz);
        float phaseRim = dualHG(dot(vFwd, Lr)) * 4.0 * PI;
        lit += F.rimColor.rgb * F.rimDir.w * (phaseRim * 0.28 * (0.25 + 0.75 * thin) * msTrans + max(dot(N, Lr), 0.0) * 0.06 * occl) * sh;
    }
    // Internal explosion & fire point-light multi-scatter bounce lighting smoke plumes from within
    for (int k = 0; k < F.counts.x; ++k) {
        vec3 lv = F.lightPos[k].xyz - vWorld;
        float dd = length(lv);
        float fall = clamp(1.0 - pow(dd / max(F.lightPos[k].w, 0.1), 4.0), 0.0, 1.0);
        float pPhase = 0.55 + 0.45 * max(dot(N, lv / max(dd, 1e-4)), 0.0);
        lit += F.lightColor[k].rgb * (fall * fall / (dd * dd + 6.0) * pPhase * beerLambert2Oct(tau * 0.55) * 0.14);
    }

    vec3 col = p.tint.rgb * lit;
    if (fire) {
        vec3 eTex = mix(texture(fireEmissive, uv0).rgb, texture(fireEmissive, uv1).rgb, w);
        float eLum = dot(eTex, vec3(0.2126, 0.7152, 0.0722));
        float normAge = clamp(fr / 63.0, 0.0, 1.0);
        // Physical Kelvin blackbody curve: 6200K white-yellow ignition -> 2500K orange -> 1100K crimson -> <800K dark soot
        float ageCool = mix(1.0, 0.14, smoothstep(0.0, 0.90, normAge));
        float tempK = 700.0 + 5700.0 * clamp(eLum * 1.45 * ageCool, 0.0, 1.0);
        vec3 bb = blackbodyKelvin(tempK);
        // Preserve dark soot absorption on cool outer fire wisps (<800K) while hot cores blaze physically
        col = mix(vec3(0.04, 0.038, 0.036) * lit, col, smoothstep(760.0, 1400.0, tempK));
        col += bb * clamp(p.tint.w * 0.48, 0.15, 2.2);
    }
    col = applyFog(col, F.camPos.xyz, vFwd, dist);
    outColor = vec4(max(col, vec3(0.0)) * a, a);
}
