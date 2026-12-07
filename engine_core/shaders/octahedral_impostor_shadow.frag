#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "impostor_common.glsl"
#include "impostor_runtime.glsl"
// every baked surface point lies behind the quad (front tangent plane): keeps early depth rejection
layout(depth_greater) out float gl_FragDepth;
// Alpha-tested, depth-only impostor variant for the sun shadow map (quads face the sun).
void main() {
    ImpostorHit h;
    vec3 rd = -normalize(F.keyDir.xyz);
    if (!traceImpostor(rd, h)) discard;
    vec4 c = F.lightViewProj * vec4(h.worldPos + rd * 0.2 * vScaleLod.x, 1.0);   // constant bias away from the sun
    gl_FragDepth = clamp(c.z / c.w, 0.0, 1.0);
}
