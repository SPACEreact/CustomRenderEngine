#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "deform.glsl"
#include "wind_field.glsl"
// Tsushima Module 4: Alpha-tested foliage shadow vertex stage (passes vUV + lockstep wind sway)
// so dappled sunbeams and volumetric god rays slice cleanly through individual maple leaf clusters.
layout(location = 0) in vec3 inPos;
layout(location = 2) in vec2 inUV;

struct Instance { mat4 model; mat4 prevModel; };
layout(set = 2, binding = 0, std430) readonly buffer Instances { Instance inst[]; };

layout(push_constant) uniform PC {
    vec4 tint;       // rgb = albedo tint, w = windSway
    vec4 emissive;
    vec4 pbrParams;
    vec4 pomParams;
    vec4 procParams;
} pc;

layout(location = 0) out vec2 vUV;

void main() {
    vec3 p = applyDeformPos(inPos, uint(gl_InstanceIndex));
    vec4 world = inst[gl_InstanceIndex].model * vec4(p, 1.0);
    if (pc.tint.w > 0.001) {
        world.xyz += evalFoliageWindOffset(world.xyz, inPos.y, F.camPos.w, pc.tint.w);
    }
    vUV = inUV;
    gl_Position = F.lightViewProj * world;
}
