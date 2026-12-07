#version 450
// Impostor bake pass: orthographic render of the asset for one hemi-octahedral grid frame.
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 dirRadius;    // frame direction (towards camera), sphere radius
    vec4 center;       // sphere center, unused
    vec4 baseColor;    // material factor
    vec4 alpha;        // x: alpha test on, y: cutoff
} pc;

layout(location = 0) out vec3 vPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vUV;

void main() {
    vPos = inPos;
    vNormal = inNormal;
    vUV = inUV;
    gl_Position = pc.viewProj * vec4(inPos, 1.0);
}
