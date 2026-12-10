#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// 4-Layer Particle Vertex Puller (reads indirect visible index list VIdx[] -> Particles P[]):
//   kind 0: 3D tumbling crimson maple / ginkgo leaf
//   kind 1: Sunbeam-modulated dust mote / pollen
//   kind 2: Ground-skimming translucent mist ribbon
//   kind 3: Wind-whipped grass seed / micro-fleck

struct FoliageParticle {
    vec4 posKind;   // xyz = world pos, w = kind (0..3)
    vec4 velPhase;  // xyz = world vel, w = phase
    vec4 rotSize;   // xyz = Euler (kind 0) OR (x, y, glow/gust, -); w = size (m)
    vec4 angSeed;   // xyz = angular vel, w = seed [0..1]
};

layout(set = 1, binding = 0, std430) readonly buffer Particles { FoliageParticle P[]; };
layout(set = 1, binding = 3, std430) readonly buffer VisibleIdx { uint VIdx[]; };

layout(push_constant) uniform PC {
    vec4 colorAType;   // rgb = colorA, w = leafType (0=maple, 1=ginkgo, 2=ash)
    vec4 colorBPad;    // rgb = colorB, w = 0
    vec4 sssColorPad;  // rgb = sssColor, w = 0
    vec4 extra;        // x = time, y = 0, z = 0, w = 0
} pc;

layout(location = 0) out vec2 vUV;       // [-1..1] local quad coordinates
layout(location = 1) out vec3 vWorld;
layout(location = 2) out vec3 vNormal;
layout(location = 3) out vec4 vMeta;     // x = kind, y = seed, z = nearFade, w = glowOrGust

mat3 eulerRot(vec3 r) {
    float cx = cos(r.x), sx = sin(r.x);
    float cy = cos(r.y), sy = sin(r.y);
    float cz = cos(r.z), sz = sin(r.z);
    mat3 Rx = mat3(1, 0, 0, 0, cx, sx, 0, -sx, cx);
    mat3 Ry = mat3(cy, 0, -sy, 0, 1, 0, sy, 0, cy);
    mat3 Rz = mat3(cz, sz, 0, -sz, cz, 0, 0, 0, 1);
    return Ry * Rx * Rz;
}

void main() {
    uint pidx = VIdx[gl_InstanceIndex];
    FoliageParticle fp = P[pidx];
    vec3 center = fp.posKind.xyz;
    int kind = int(fp.posKind.w + 0.5);
    vec3 vel = fp.velPhase.xyz;
    float size = fp.rotSize.w;
    float seed = fp.angSeed.w;
    float extraScalar = fp.rotSize.z;

    vec3 toCam = F.camPos.xyz - center;
    float dCam = length(toCam);
    float nearMin = (kind == 0) ? 0.65 : ((kind == 2) ? 1.8 : 0.85);
    if (dCam < nearMin || dCam > 92.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vUV = vec2(0.0); vWorld = center; vNormal = vec3(0, 1, 0); vMeta = vec4(0.0);
        return;
    }

    const vec2 CORNERS[6] = vec2[](
        vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
        vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
    );
    vec2 c = CORNERS[gl_VertexIndex];
    vec3 viewDir = toCam / max(dCam, 1e-4);
    vec3 upRef = abs(viewDir.y) > 0.96 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    vec3 camRight = normalize(cross(upRef, viewDir));
    vec3 camUp = cross(viewDir, camRight);

    vec3 worldPos = center;
    vec3 normal = viewDir;
    float spd = length(vel);

    if (kind == 0) {
        mat3 R = eulerRot(fp.rotSize.xyz);
        vec3 ax = R[0];
        vec3 ay = R[1];
        vec3 az = R[2];
        float face = abs(dot(az, viewDir));
        ax = normalize(mix(camRight, ax, 0.25 + 0.75 * face));
        ay = normalize(mix(camUp, ay, 0.25 + 0.75 * face));
        float effSz = size * (1.0 + smoothstep(14.0, 42.0, dCam) * 0.15);
        worldPos = center + (ax * c.x + ay * c.y) * effSz;
        normal = normalize(cross(ax, ay));
        if (dot(normal, viewDir) < 0.0) normal = -normal;
    } else if (kind == 1) {
        float effSz = size * (1.0 + smoothstep(12.0, 40.0, dCam) * 0.35);
        worldPos = center + (camRight * c.x + camUp * c.y) * effSz;
        normal = viewDir;
    } else if (kind == 2) {
        // Horizontal ground-skimming translucent mist ribbon
        vec3 wDir = spd > 0.1 ? vec3(vel.x, 0.0, vel.z) / max(length(vec2(vel.x, vel.z)), 1e-3)
                              : normalize(vec3(F.windParamsA.x, 0.0, F.windParamsA.z) + vec3(1e-4));
        vec3 side = normalize(cross(wDir, vec3(0.0, 1.0, 0.0)));
        float halfLen = size * 2.2;
        float halfW = size * 0.75;
        worldPos = center + wDir * (c.x * halfLen) + mix(side, camUp * 0.35, 0.4) * (c.y * halfW);
        normal = vec3(0.0, 1.0, 0.0);
    } else {
        // Wind-whipped grass seed / micro-fleck stretched gently along breeze
        vec3 dir = spd > 0.15 ? (vel / spd) : normalize(F.windParamsA.xyz + vec3(1e-4));
        vec3 side = cross(dir, viewDir);
        float sLen = length(side);
        side = sLen > 1e-4 ? (side / sLen) : camUp;
        float halfLen = clamp(spd * 0.045, 0.055, 0.28);
        float halfW = size * 0.85 * (1.0 + smoothstep(15.0, 48.0, dCam) * 0.35);
        worldPos = center + dir * (c.x * halfLen) + side * (c.y * halfW);
        normal = viewDir;
    }

    vec4 clip = F.viewProj * vec4(worldPos, 1.0);
    if (clip.w <= 0.1) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vUV = vec2(0.0); vWorld = worldPos; vNormal = normal; vMeta = vec4(0.0);
        return;
    }

    float farFade = (kind == 2) ? (1.0 - smoothstep(40.0, 75.0, dCam)) : (1.0 - smoothstep(28.0, 56.0, dCam));
    float nearFade = smoothstep(nearMin, nearMin + 1.15, dCam) * farFade;
    vUV = c;
    vWorld = worldPos;
    vNormal = normal;
    vMeta = vec4(float(kind), seed, nearFade, extraScalar);
    gl_Position = clip;
}
