#version 450
// Meshlet LOD vertex stage: same outputs as gbuffer.vert. The instance comes from the indirect
// command's firstInstance (written by cluster_cull.comp), so gl_InstanceIndex addresses the hero transform.
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inTangent;

struct Instance { mat4 model; mat4 prevModel; };
layout(set = 2, binding = 0, std430) readonly buffer Instances { Instance inst[]; };

layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec4 vTangent;
layout(location = 3) out vec2 vUV;
layout(location = 4) out vec4 vCurClip;
layout(location = 5) out vec4 vPrevClip;

void main() {
    Instance I = inst[gl_InstanceIndex];
    vec4 world = I.model * vec4(inPos, 1.0);
    vec4 prevWorld = I.prevModel * vec4(inPos, 1.0);
    mat3 nm = transpose(inverse(mat3(I.model)));
    vWorld = world.xyz;
    vNormal = normalize(nm * inNormal);
    vTangent = vec4(normalize(mat3(I.model) * inTangent.xyz), inTangent.w);
    vUV = inUV;
    vCurClip = F.viewProj * world;
    vPrevClip = F.prevViewProj * prevWorld;
    gl_Position = vCurClip;
}
