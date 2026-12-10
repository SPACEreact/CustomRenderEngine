#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "deform.glsl"
#include "wind_field.glsl"

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inTangent;

layout(push_constant) uniform PC {
    vec4 tint;       // rgb = albedo tint, w = windSway
    vec4 emissive;   // rgb = emissive radiance, w = reserved
    vec4 pbrParams;  // x = roughnessScale, y = metallicScale, z = normalStrength, w = subsurface
    vec4 pomParams;  // x = pomScale, y = minLayers, z = maxLayers, w = reserved
    vec4 procParams; // x = procId (0..3), y = scale, z = weathering, w = strength
} pc;

struct Instance { mat4 model; mat4 prevModel; };
layout(set = 2, binding = 0, std430) readonly buffer Instances { Instance inst[]; };

layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec4 vTangent;
layout(location = 3) out vec2 vUV;
layout(location = 4) out vec4 vCurClip;
layout(location = 5) out vec4 vPrevClip;
layout(location = 6) out vec2 vDamage;

void main() {
    Instance I = inst[gl_InstanceIndex];
    vec3 curPos, prevPos, defNormal;
    applyDeform(inPos, inNormal, uint(gl_InstanceIndex), curPos, prevPos, defNormal, vDamage);
    vec4 world = I.model * vec4(curPos, 1.0);
    vec4 prevWorld = I.prevModel * vec4(prevPos, 1.0);
    if (pc.tint.w > 0.001) {
        world.xyz += evalFoliageWindOffset(world.xyz, inPos.y, F.camPos.w, pc.tint.w);
        prevWorld.xyz += evalFoliageWindOffset(prevWorld.xyz, inPos.y, F.camPos.w - F.mbParams.w, pc.tint.w);
    }
    mat3 nm = transpose(inverse(mat3(I.model)));
    vWorld = world.xyz;
    vNormal = normalize(nm * defNormal);
    vec3 tw = mat3(I.model) * inTangent.xyz;
    float tl = length(tw);
    vTangent = vec4(tl > 1e-5 ? (tw / tl) : vec3(1.0, 0.0, 0.0), inTangent.w);
    vUV = inUV;
    vCurClip = F.viewProj * world;
    vPrevClip = F.prevViewProj * prevWorld;
    gl_Position = vCurClip;
}
