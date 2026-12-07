#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "particle_common.glsl"
layout(location = 0) out vec2 vUV;
layout(location = 1) flat out int vId;
layout(location = 2) out vec3 vWorld;
layout(location = 3) out vec3 vRight;
layout(location = 4) out vec3 vUp;
layout(location = 5) out vec3 vFwd;

const vec2 C[6] = vec2[](vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, -1), vec2(1, 1), vec2(-1, 1));

void main() {
    int id = int(floatBitsToUint(ORD[gl_InstanceIndex].y));   // back-to-front order from particle_sort.comp
    Particle p = P[id];
    vec2 c = C[gl_VertexIndex];
    vec3 f = normalize(p.posSize.xyz - F.camPos.xyz);
    vec3 r = normalize(cross(f, vec3(0, 1, 0)));
    vec3 u = cross(r, f);
    float cr = cos(p.params.y), sr = sin(p.params.y);
    vec3 rr = r * cr + u * sr, uu = -r * sr + u * cr;   // in-plane rotation of the sprite
    vec3 w = p.posSize.xyz + (rr * c.x + uu * c.y) * p.posSize.w;
    vUV = vec2(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);       // v runs down, like the baked sheet
    vId = id;
    vWorld = w;
    vRight = rr;
    vUp = uu;
    vFwd = f;
    gl_Position = F.viewProj * vec4(w, 1.0);
}
