#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "deform.glsl"

layout(location = 0) in vec3 inPos;
struct Instance { mat4 model; mat4 prevModel; };
layout(set = 2, binding = 0, std430) readonly buffer Instances { Instance inst[]; };

void main() {
    vec3 p = applyDeformPos(inPos, uint(gl_InstanceIndex));
    gl_Position = F.lightViewProj * (inst[gl_InstanceIndex].model * vec4(p, 1.0));
}
