#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "particle_common.glsl"
// Lit flipbook sprite. Two neighbouring frames are blended along the baked motion vectors (no ghosting between
// frames), the normal map gives the puff a rounded volume for sun / rim / point lights, soft depth fades the
// sprite where it meets geometry. Output is premultiplied for the back-to-front "over" blend.
layout(set = 1, binding = 1) uniform sampler2D gDepth;
layout(set = 1, binding = 2) uniform sampler2D smokeColor;
layout(set = 1, binding = 3) uniform sampler2D smokeNormal;
layout(set = 1, binding = 4) uniform sampler2D smokeMotion;
layout(set = 1, binding = 5) uniform sampler2D fireColor;
layout(set = 1, binding = 6) uniform sampler2D fireNormal;
layout(set = 1, binding = 7) uniform sampler2D fireMotion;
layout(set = 1, binding = 8) uniform sampler2D fireEmissive;
layout(set = 1, binding = 9) uniform samplerCube iblIrradiance;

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
    float c = cos(F.hdriParams.x), s = sin(F.hdriParams.x);
    return vec3(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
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
    // soft particles: fade against the opaque depth and right in front of the lens
    vec2 suv = gl_FragCoord.xy * F.screen.zw;
    float depth = texture(gDepth, suv).r;
    float dist = length(vWorld - F.camPos.xyz);
    if (depth < 1.0) {
        vec4 wp = F.invViewProj * vec4(suv * 2.0 - 1.0, depth, 1.0);
        float sceneDist = length(wp.xyz / wp.w - F.camPos.xyz);
        a *= clamp((sceneDist - dist) / max(p.posSize.w * 0.35, 0.5), 0.0, 1.0);
    }
    a *= clamp((dist - 1.0) / 4.0, 0.0, 1.0);
    if (a < 0.002) discard;

    vec3 N = normalize(vRight * nt.x + vUp * nt.y - vFwd * max(nt.z, 0.05));
    vec3 V = -vFwd;
    float baked = c.r;   // baked self-shadowing of the puff (grey sheet)
    vec3 Ls = normalize(F.sunDir.xyz);
    float occl = mix(0.2, 1.0, baked * baked);
    vec3 lit = F.sunColor.rgb * F.sunDir.w * (max(dot(N, Ls), 0.0) * 0.8 + 0.2) * occl * 0.3;
    lit += textureLod(iblIrradiance, iblDirP(N), 0.0).rgb * F.hdriParams.y * occl * 0.45 * (F.hdriParams.z > 0.5 ? 1.0 : 0.0);
    lit += mix(F.skyHorizon.rgb, F.skyZenith.rgb, 0.5) * (F.hdriParams.z > 0.5 ? 0.0 : 1.0) + vec3(0.6, 0.65, 0.85) * F.sunColor.w;
    if (F.rimDir.w > 0.0) {   // storm-break rim: forward scattering through thin edges (Henyey-Greenstein, g = 0.6)
        vec3 Lr = normalize(F.rimDir.xyz);
        const float g = 0.6;
        float ct = dot(vFwd, Lr);
        float hg = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * ct, 1.5));
        float thin = (1.0 - c.a) * (1.0 - c.a);   // only wispy edges let the backlight through
        lit += F.rimColor.rgb * F.rimDir.w * (hg * 4.0 * PI * 0.25 * thin + max(dot(N, Lr), 0.0) * 0.05) * occl;
    }
    for (int k = 0; k < F.counts.x; ++k) {
        vec3 lv = F.lightPos[k].xyz - vWorld;
        float dd = length(lv);
        float fall = clamp(1.0 - pow(dd / F.lightPos[k].w, 4.0), 0.0, 1.0);
        lit += F.lightColor[k].rgb * fall * fall / (dd * dd + 9.0) * (max(dot(N, lv / dd), 0.0) * 0.6 + 0.4) * 0.05;
    }
    vec3 col = p.tint.rgb * lit;
    if (fire) {
        vec3 e = mix(texture(fireEmissive, uv0).rgb, texture(fireEmissive, uv1).rgb, w);
        col += e * p.emis.rgb * p.tint.w;
    }
    col = applyFog(col, F.camPos.xyz, vFwd, dist);
    outColor = vec4(col * a, a);
}
