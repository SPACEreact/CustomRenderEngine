#version 450
// Writes the three impostor atlases: albedo_alpha (sRGB target), world_normal (n * 0.5 + 0.5) and
// depth (distance along the frame's view ray from the bounding sphere's front, normalized to its diameter).
layout(set = 0, binding = 0) uniform sampler2D baseColorTex;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 dirRadius;
    vec4 center;
    vec4 baseColor;
    vec4 alpha;
} pc;

layout(location = 0) in vec3 vPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUV;

layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outDepth;

void main() {
    vec4 c = texture(baseColorTex, vUV) * pc.baseColor;
    if (pc.alpha.x > 0.5 && c.a < pc.alpha.y) discard;
    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) n = -n;
    float R = pc.dirRadius.w;
    float d = clamp((R - dot(vPos - pc.center.xyz, pc.dirRadius.xyz)) / (2.0 * R), 0.0, 1.0);
    outAlbedo = vec4(c.rgb, 1.0);
    outNormal = vec4(n * 0.5 + 0.5, 1.0);
    outDepth = vec4(d, d, d, 1.0);
}
