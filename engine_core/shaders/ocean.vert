#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// Module 5: Dual-Cascade FFT Ocean Vertex Shader
// Cascade A (binding 0): 120m rolling storm swells
// Cascade B (binding 2): 18m sharp wind ripples (incommensurate ratio 6.67 -> zero tiling, distance-faded 80-260m)

layout(location = 0) in vec3 inPos;

layout(set = 1, binding = 0) uniform sampler2D dispTexA;    // Cascade A: dx, h, dz, jacobian (120m swells)
layout(set = 1, binding = 2) uniform sampler2D dispTexB;    // Cascade B: dx, h, dz, jacobian (18m wind ripples)

layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec2 vUV;
layout(location = 2) out vec4 vCurClip;
layout(location = 3) out vec4 vPrevClip;
layout(location = 4) out float vJacobian;

void main() {
    // Snap radial ocean grid to camera XZ in discrete steps so dense triangles always surround the camera
    float LA = max(F.oceanParams.x, 10.0);
    const float LB = 18.0;
    float snap = max(LA * 0.25, 25.0);
    vec2 camSnap = floor(F.camPos.xz / snap) * snap;
    vec2 xz = inPos.xz + camSnap;

    float dist = length(xz - F.camPos.xz);
    float swellFade = 1.0 - smoothstep(260.0, 680.0, dist);
    float rippleFade = 1.0 - smoothstep(80.0, 260.0, dist);   // Module 5: Cascade B distance fade 80..260m

    vec4 dA = textureLod(dispTexA, xz / LA, 0.0);
    vec4 dB = textureLod(dispTexB, xz / LB, 0.0);

    vec3 disp = (dA.xyz + dB.xyz * rippleFade) * swellFade;
    vec3 world = vec3(xz.x + disp.x, disp.y, xz.y + disp.z);
    vWorld = world;
    vUV = xz;
    vJacobian = mix(1.0, min(dA.w, mix(1.0, dB.w, rippleFade)), swellFade);
    vCurClip = F.viewProj * vec4(world, 1.0);
    vPrevClip = F.prevViewProj * vec4(world, 1.0);
    gl_Position = vCurClip;
}
