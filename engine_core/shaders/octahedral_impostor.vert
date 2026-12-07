#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "impostor_common.glsl"
// Instanced octahedral impostor quads (no vertex buffer). Each instance of the draw is a batch of
// QUADS_PER_INSTANCE quads (6 vertices each, pulled from gl_VertexIndex), which keeps per-instance
// overhead low on every rasterizer, including CPU implementations.
// Per instance it builds a view-facing quad that covers the bounding sphere and picks the 3 nearest
// hemi-octahedral grid frames (the grid triangle that contains the view direction) with barycentric weights.
layout(set = 2, binding = 0, std430) readonly buffer Instances { vec4 inst[]; };   // xyz, packHalf2x16(yaw, scale)

layout(push_constant) uniform PC {
    vec4 centerRadius;
    vec4 params;         // grid N, roughness, mode (0 camera, 1 sun shadow), max lod
    vec4 extra;          // pixel angle, frame size px, alpha cutoff, parallax steps
    vec4 tint;
} pc;

layout(location = 0) out vec3 vWorld;
layout(location = 1) flat out vec4 vInst;
layout(location = 2) flat out vec4 vScaleLod;
layout(location = 3) flat out vec4 vCells01;
layout(location = 4) flat out vec4 vCell2W;

mat3 rotY(float a) { float c = cos(a), s = sin(a); return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c); }

const uint QUADS_PER_INSTANCE = 64u;
const float SHADOW_CAST_DISTANCE = 160.0;
const vec2 CORNERS[6] = vec2[6](vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, -1), vec2(1, 1), vec2(-1, 1));

void main() {
    uint id = uint(gl_InstanceIndex) * QUADS_PER_INSTANCE + uint(gl_VertexIndex) / 6u;
    if (id >= uint(pc.tint.w)) { gl_Position = vec4(0.0, 0.0, -1.0, 1.0); return; }   // past the last instance
    vec4 I = inst[id];
    vec2 ys = unpackHalf2x16(floatBitsToUint(I.w));
    float yaw = ys.x, scale = ys.y;
    mat3 Ry = rotY(yaw);
    float R = pc.centerRadius.w * scale;
    vec3 C = I.xyz + Ry * (pc.centerRadius.xyz * scale);
    bool shadow = pc.params.z > 0.5;
    float D = length(C - F.camPos.xyz);
    // the sun shadow map only covers the area around the camera's focus: far impostors cast no shadow there
    if (shadow && length(C.xz - F.camPos.xz) > SHADOW_CAST_DISTANCE) { gl_Position = vec4(0.0, 0.0, -1.0, 1.0); return; }
    vec3 v = shadow ? -normalize(F.keyDir.xyz) : (C - F.camPos.xyz) / max(D, 1e-4);
    // The quad sits on the sphere's front tangent plane, so every baked surface point lies behind it:
    // the fragment shader can then declare depth_greater and keep early depth rejection.
    // Half size = silhouette radius of the sphere on that plane (perspective) or R (orthographic sun).
    float planeDist = max(D - R, 0.05 * R);
    float halfSize = shadow ? R : min(R * planeDist / sqrt(max(D * D - R * R, 1e-4)), 4.0 * R);
    if (!shadow && D <= R * 1.05) halfSize = 4.0 * R;
    vec3 up0 = abs(v.y) > 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    vec3 qr = normalize(cross(up0, v)), qu = cross(v, qr);
    vec2 c = CORNERS[uint(gl_VertexIndex) % 6u];
    vWorld = C - v * R + (qr * c.x + qu * c.y) * halfSize;
    gl_Position = (shadow ? F.lightViewProj : F.viewProj) * vec4(vWorld, 1.0);

    // nearest 3 grid frames for the direction from the impostor towards the viewer (object space)
    float N = pc.params.x;
    vec3 dl = normalize(transpose(Ry) * -v);
    vec2 g = (hemiOctEncode(dl) * 0.5 + 0.5) * (N - 1.0);
    vec2 b = clamp(floor(g), vec2(0.0), vec2(N - 2.0));
    vec2 f = clamp(g - b, 0.0, 1.0);
    vec2 c0, c1 = b + vec2(1, 0), c2 = b + vec2(0, 1);
    vec3 w;
    if (f.x + f.y < 1.0) { c0 = b; w = vec3(1.0 - f.x - f.y, f.x, f.y); }
    else { c0 = b + vec2(1, 1); w = vec3(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x); }

    // mip: atlas texels per screen pixel at this distance
    float texelWorld = 2.0 * R / pc.extra.y;
    float lod = shadow ? 1.0 : clamp(log2(max(D * pc.extra.x / texelWorld, 1e-3)), 0.0, pc.params.w);

    // Distant impostors (small on screen) use only the dominant frame with a single parallax step.
    float screenRadiusPx = R / max(D * pc.extra.x, 1e-6);
    float fast = 0.0;
    if (shadow || screenRadiusPx < 40.0) {   // shadows only need the coverage of the dominant frame
        fast = 1.0;
        if (w.y > w.x && w.y >= w.z) { c0 = c1; }
        else if (w.z > w.x && w.z > w.y) { c0 = c2; }
        w = vec3(1.0, 0.0, 0.0);
    }

    vInst = vec4(I.xyz, yaw);
    vScaleLod = vec4(scale, lod, fast, 0.0);
    vCells01 = vec4(c0, c1);
    vCell2W = vec4(c2, w.x, w.y);
}
