#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 inPos;

layout(set = 1, binding = 0) uniform sampler2D dispTex;    // dx, h, dz, jacobian

layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec2 vUV;
layout(location = 2) out vec4 vCurClip;
layout(location = 3) out vec4 vPrevClip;

void main() {
    vec2 xz = inPos.xz;
    float dist = length(xz - F.camPos.xz);
    float fade = 1.0 - smoothstep(250.0, 650.0, dist);   // band-limit displacement towards the horizon
    vec3 d = textureLod(dispTex, xz / F.oceanParams.x, 0.0).xyz;
    vec3 world = vec3(xz.x + d.x * fade, d.y * fade, xz.y + d.z * fade);
    vWorld = world;
    vUV = xz;
    vCurClip = F.viewProj * vec4(world, 1.0);
    vPrevClip = F.prevViewProj * vec4(world, 1.0);
    gl_Position = vCurClip;
}
