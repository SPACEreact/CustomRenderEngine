#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(set = 1, binding = 0) uniform sampler2D texAlbedo;
layout(set = 1, binding = 1) uniform sampler2D texNormal;
layout(set = 1, binding = 2) uniform sampler2D texORM;   // roughness, metallic, ao

layout(push_constant) uniform PC { vec4 tint; vec4 emissive; } pc;

layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec4 vTangent;
layout(location = 3) in vec2 vUV;
layout(location = 4) in vec4 vCurClip;
layout(location = 5) in vec4 vPrevClip;

layout(location = 0) out vec4 gAlbedo;    // albedo, ao
layout(location = 1) out vec4 gNormal;    // world normal, roughness
layout(location = 2) out vec4 gEmissive;  // emissive, metallic
layout(location = 3) out vec4 gMotion;    // velocity (uv), material id, extra

void main() {
    vec3 albedo = texture(texAlbedo, vUV).rgb * pc.tint.rgb;
    vec3 orm = texture(texORM, vUV).rgb;
    vec3 nt = texture(texNormal, vUV).xyz * 2.0 - 1.0;
    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 T = normalize(vTangent.xyz - N * dot(N, vTangent.xyz));
    vec3 B = cross(N, T) * vTangent.w;
    N = normalize(mat3(T, B, N) * nt);
    // wetness in rain: darker albedo, lower roughness on up-facing surfaces
    float wet = F.skyHorizon.w * smoothstep(0.2, 0.9, N.y);
    albedo *= mix(1.0, 0.55, wet);
    float rough = mix(orm.r, orm.r * 0.35, wet);

    vec2 cur = vCurClip.xy / vCurClip.w, prev = vPrevClip.xy / vPrevClip.w;
    gAlbedo = vec4(albedo, orm.b);
    gNormal = vec4(N, rough);
    gEmissive = vec4(pc.emissive.rgb, orm.g);
    gMotion = vec4((cur - prev) * 0.5, pc.tint.w, 0.0);
}
