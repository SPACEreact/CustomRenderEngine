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
    float wet = F.skyHorizon.w * smoothstep(0.2, 0.9, h.normal.y);
    gAlbedo = vec4(h.albedo * mix(1.0, 0.55, wet), 1.0);
    gNormal = vec4(h.normal, mix(pc.params.y, pc.params.y * 0.35, wet));
    gEmissive = vec4(0.0);
    gMotion = vec4((cur.xy / cur.w - prev.xy / prev.w) * 0.5, 0.0, 0.0);
}
