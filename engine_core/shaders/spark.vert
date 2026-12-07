#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// Module 4 Tier-3 velocity-stretched HDR sparks vertex shader:
// Builds screen-aligned streak quads directly from Spark SSBO without a vertex buffer.
struct Spark {
    vec4 posLife;   // xyz = world pos, w = remaining life (s)
    vec4 velStart;  // xyz = world vel, w = startTime (s)
    vec4 prevTemp;  // xyz = prev world pos, w = initial Kelvin temp
    vec4 meta;      // x = maxLife (s), y = world width (m), z = seed, w = aliveFlag
};

layout(set = 1, binding = 0, std430) readonly buffer Sparks { Spark S[]; };

layout(location = 0) out vec2 vUV;      // x along streak (0=tail, 1=hot head), y across (-1..1)
layout(location = 1) out float vTemp;   // cooling Kelvin temperature
layout(location = 2) out float vEnergy; // HDR radiance multiplier (>15.0 at core)

void main() {
    Spark sp = S[gl_InstanceIndex];
    if (sp.meta.w < 0.5 || sp.posLife.w <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vUV = vec2(0.0);
        vTemp = 0.0;
        vEnergy = 0.0;
        return;
    }

    vec3 headW = sp.posLife.xyz;
    float dCam = length(headW - F.camPos.xyz);
    if (dCam < 0.55) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vUV = vec2(0.0);
        vTemp = 0.0;
        vEnergy = 0.0;
        return;
    }

    // Velocity-stretched glowing trail: blends instantaneous velocity streak so streaks read cleanly at 1.0x and slow-mo
    float spd = length(sp.velStart.xyz);
    vec3 velStreak = sp.velStart.xyz * clamp(0.028, 0.015, 0.045);
    float sLen = length(velStreak);
    if (sLen > 1.8) velStreak *= (1.8 / sLen);
    vec3 tailW = headW - velStreak;

    vec4 headC = F.viewProj * vec4(headW, 1.0);
    vec4 tailC = F.viewProj * vec4(tailW, 1.0);
    if (headC.w <= 0.12 || tailC.w <= 0.12) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vUV = vec2(0.0);
        vTemp = 0.0;
        vEnergy = 0.0;
        return;
    }

    vec2 headNDC = headC.xy / headC.w;
    vec2 tailNDC = tailC.xy / tailC.w;
    vec2 diffPx = (headNDC - tailNDC) * (0.5 * F.screen.xy);
    float lenPx = length(diffPx);
    vec2 dirPx = lenPx > 0.25 ? (diffPx / lenPx) : vec2(0.0, 1.0);
    vec2 perpPx = vec2(-dirPx.y, dirPx.x);

    // Guarantee crisp visible sub-pixel-safe spark streak length & width
    float targetLenPx = clamp(max(lenPx, 2.6 + spd * 0.14), 2.6, 56.0);
    float widthPx = clamp(sp.meta.y * F.screen.y / max(headC.w, 0.5), 1.25, 4.8);

    const vec2 corners[6] = vec2[](
        vec2(0.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(0.0, -1.0), vec2(1.0,  1.0), vec2(0.0, 1.0)
    );
    vec2 uv = corners[gl_VertexIndex];
    vec2 baseNDC = mix(headNDC - dirPx * (targetLenPx * 2.0 * F.screen.zw), headNDC, uv.x);
    vec2 offsetNDC = perpPx * (uv.y * widthPx * F.screen.zw);
    float z = mix(tailC.z / tailC.w, headC.z / headC.w, uv.x);
    gl_Position = vec4(baseNDC + offsetNDC, clamp(z, 0.0, 0.99999), 1.0);

    float lifeFrac = clamp(sp.posLife.w / max(sp.meta.x, 0.05), 0.0, 1.0);
    float flicker = 0.72 + 0.28 * sin(F.camPos.w * 42.0 + sp.meta.z * 61.3);
    float nearFade = smoothstep(0.55, 1.45, dCam);
    vUV = uv;
    vTemp = mix(1150.0, sp.prevTemp.w, pow(lifeFrac, 0.52));
    // Strong HDR radiance (>15.0 at core) so sparks trigger SSR reflections, SSGI bounce, bloom & halation
    vEnergy = smoothstep(0.0, 0.18, lifeFrac) * flicker * nearFade * (1.15 + 0.85 * lifeFrac);
}
