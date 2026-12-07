#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "impostor_common.glsl"
#include "impostor_runtime.glsl"
// every baked surface point lies behind the quad (front tangent plane): keeps early depth rejection
layout(depth_greater) out float gl_FragDepth;
// Octahedral impostor G-buffer pass: 3-frame blend with parallax depth offset, alpha test, per-pixel
// depth, and the engine's deferred G-buffer layout (albedo+AO, normal+roughness, emissive+metal, motion).
layout(location = 0) out vec4 gAlbedo;
layout(location = 1) out vec4 gNormal;
layout(location = 2) out vec4 gEmissive;
layout(location = 3) out vec4 gMotion;

void main() {
    ImpostorHit h;
    if (!traceImpostor(normalize(vWorld - F.camPos.xyz), h)) discard;
    vec4 cur = F.viewProj * vec4(h.worldPos, 1.0);
    vec4 prev = F.prevViewProj * vec4(h.worldPos, 1.0);   // impostor instances are static
    gl_FragDepth = clamp(cur.z / cur.w, 0.0, 1.0);
    float wet = F.skyHorizon.w * smoothstep(0.15, 0.85, h.normal.y);
    // Foliage impostors (roughness >= 0.75) receive backlit leaf subsurface transmission in gMotion.z
    float foliageSSS = pc.params.y >= 0.72 ? 0.55 : 0.0;
    vec2 vel = vec2(0.0);
    if (cur.w > 1e-4 && prev.w > 0.05) {
        vel = (cur.xy / cur.w - prev.xy / prev.w) * 0.5;
        float vLen = length(vel);
        if (vLen > 0.25) vel *= 0.25 / vLen;
    }
    gAlbedo = vec4(h.albedo * mix(1.0, 0.50, wet), 1.0);
    gNormal = vec4(h.normal, mix(pc.params.y, min(pc.params.y, 0.16), wet * 0.85));
    gEmissive = vec4(0.0);
    gMotion = vec4(vel, foliageSSS, wet);
}
