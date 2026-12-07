#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 inPos;

layout(set = 1, binding = 0) uniform sampler2D dispTex;    // dx, h, dz, jacobian

layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec2 vUV;
layout(location = 2) out vec4 vCurClip;
layout(location = 3) out vec4 vPrevClip;
layout(location = 4) out float vJacobian;

void main() {
    // Snap radial ocean grid to camera XZ in discrete steps so dense triangles always surround the camera
    float L = max(F.oceanParams.x, 10.0);
    float snap = max(L * 0.25, 25.0);
    vec2 camSnap = floor(F.camPos.xz / snap) * snap;
    vec2 xz = inPos.xz + camSnap;

    float dist = length(xz - F.camPos.xz);
    float fade = 1.0 - smoothstep(260.0, 680.0, dist);   // band-limit displacement towards the horizon
    float detailFade = 1.0 - smoothstep(100.0, 380.0, dist);

    // Primary swell + rotated incommensurate secondary octave to eliminate periodic grid tiling
    vec4 d0 = textureLod(dispTex, xz / L, 0.0);
    const mat2 R2 = mat2(0.8660254, -0.5, 0.5, 0.8660254);
    vec2 uv1 = (R2 * xz) / (L * 0.43) + vec2(0.37, 0.61);
    vec4 d1 = textureLod(dispTex, uv1, 0.0);

    vec3 disp = (d0.xyz + d1.xyz * 0.22 * detailFade) * fade;
    vec3 world = vec3(xz.x + disp.x, disp.y, xz.y + disp.z);
    vWorld = world;
    vUV = xz;
    vJacobian = mix(1.0, min(d0.w, mix(1.0, d1.w, 0.45 * detailFade)), fade);
    vCurClip = F.viewProj * vec4(world, 1.0);
    vPrevClip = F.prevViewProj * vec4(world, 1.0);
    gl_Position = vCurClip;
}
