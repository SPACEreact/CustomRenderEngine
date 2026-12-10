#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "wind_field.glsl"
// Multi-Species Foliage Vertex Puller (up to 2M culled instances, zero VBO/IBO):
//   species 0: Tall Pampas Grass blade
//   species 1: Short Wild Fern / Clover frond
//   species 2: Low-poly rounded Mossy Pebble on path border / bank
//   species 3: Ground-lying Fallen Crimson Maple Leaf Litter carpeting the path

layout(set = 1, binding = 0, std430) readonly buffer Visible { vec4 V[]; }; // xyz = rootPos, w = uintBitsToFloat(meta)

layout(push_constant) uniform PC {
    vec4 baseColorHMin;   // rgb = baseColor, w = heightMin
    vec4 tipColorHMax;    // rgb = tipColor, w = heightMax
    vec4 sssColorWidth;   // rgb = sssColor, w = baseWidth
    vec4 timeParams;      // x = curTime, y = prevTime, z = gustBoost, w = 0
} pc;

layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec4 vCurClip;
layout(location = 3) out vec4 vPrevClip;
layout(location = 4) out vec4 vBladeInfo;    // x = hFrac, y = side, z = tintSeed, w = gust
layout(location = 5) flat out int vSpecies;  // 0..3

void evalBlade(vec3 root, float yaw, float bladeH, float stiff, float restLean, float hFrac, float side,
               float halfW, vec3 camRight, int species, float t, out vec3 outPos, out vec3 outNrm, out float outGust) {
    vec2 fwdXZ = vec2(cos(yaw), sin(yaw));
    vec2 rightXZ = vec2(-fwdXZ.y, fwdXZ.x);

    vec3 wind = sampleGlobalWind(root, t);
    float gust = sampleWindGust(root, t);
    outGust = gust;

    if (species == 2) {
        // Mossy Pebble: low rounded rock dome anchored statically on ground
        vec3 center = root + vec3(0.0, bladeH * 0.35, 0.0);
        float rx = side * halfW * 1.45 * sin(clamp(hFrac, 0.05, 0.95) * PI);
        float ry = hFrac * bladeH * 0.65;
        vec3 off = rightXZ.x * rx * vec3(1.0, 0.0, 0.0) + rightXZ.y * rx * vec3(0.0, 0.0, 1.0)
                 + fwdXZ.x * (hFrac - 0.5) * halfW * 2.2 * vec3(1.0, 0.0, 0.0)
                 + fwdXZ.y * (hFrac - 0.5) * halfW * 2.2 * vec3(0.0, 0.0, 1.0)
                 + vec3(0.0, ry, 0.0);
        outPos = center + off;
        outNrm = normalize(vec3(off.x, bladeH * 0.9 + 0.05, off.z));
        outGust = 0.0;
        return;
    }

    if (species == 3) {
        // Fallen Crimson Maple Leaf Litter lying flat along the terrain with gentle gust flutter
        float flutter = sin(t * 2.4 + yaw * 3.1 + dot(root.xz, vec2(1.7, 2.3))) * 0.008 * (0.3 + gust);
        float ly = 0.014 + 0.016 * stiff + max(flutter, 0.0);
        float u = side * halfW * (1.0 - 0.15 * hFrac);
        float v = (hFrac - 0.5) * halfW * 2.1;
        outPos = root + vec3(fwdXZ.x * v + rightXZ.x * u, ly, fwdXZ.y * v + rightXZ.y * u);
        outNrm = normalize(vec3(fwdXZ.x * 0.12, 1.0, fwdXZ.y * 0.12));
        return;
    }

    float flutter = sin(t * (3.8 + stiff * 2.6) + dot(root.xz, vec2(0.73, 0.59)) + yaw * 2.1);
    vec2 windXZ = wind.xz + vec2(-wind.z, wind.x) * (0.11 * flutter);

    float archScale = (species == 1) ? 0.68 : 0.34;
    float windScale = (species == 1) ? 0.035 : 0.068;
    float flex = (0.72 + 0.56 * (1.0 - stiff)) * (hFrac * hFrac);
    vec2 restXZ = fwdXZ * (restLean * archScale * bladeH * hFrac * hFrac);
    vec2 bendXZ = restXZ + windXZ * (windScale * bladeH * flex);

    float maxEx = bladeH * hFrac * 0.88;
    float bLen = length(bendXZ);
    if (bLen > maxEx && bLen > 1e-4) {
        bendXZ *= (maxEx / bLen);
        bLen = maxEx;
    }
    float yArc = sqrt(max(0.015, (bladeH * hFrac) * (bladeH * hFrac) - bLen * bLen));
    vec3 spinePos = root + vec3(bendXZ.x, yArc, bendXZ.y);

    vec3 toCam = F.camPos.xyz - spinePos;
    float dist = max(length(toCam), 0.1);
    vec3 viewDir = toCam / dist;
    vec3 bladeFwd = normalize(vec3(fwdXZ.x, 0.0, fwdXZ.y));
    vec3 bladeRight = vec3(rightXZ.x, 0.0, rightXZ.y);
    float face = abs(dot(bladeFwd, normalize(vec3(viewDir.x, 0.0, viewDir.z) + vec3(1e-5))));
    vec3 ribbonRight = normalize(mix(camRight, bladeRight, 0.45 + 0.55 * face));

    float distWiden = 1.0 + smoothstep(10.0, 55.0, dist) * 1.45;
    float taper = (hFrac > 0.95) ? 0.0 : mix(1.0, (species == 1) ? 0.38 : 0.56, hFrac);
    outPos = spinePos + ribbonRight * (side * halfW * taper * distWiden);

    vec3 stalkDir = normalize(vec3(bendXZ.x * 1.65, max(yArc, 0.12), bendXZ.y * 1.65));
    vec3 nFace = normalize(cross(ribbonRight, stalkDir));
    if (dot(nFace, viewDir) < 0.0) nFace = -nFace;
    vec3 roundedN = normalize(nFace + ribbonRight * (side * 0.32));
    outNrm = normalize(mix(vec3(0.0, 1.0, 0.0), roundedN, mix(0.32, 0.78, hFrac)));
}

void main() {
    vec4 inst = V[gl_InstanceIndex];
    vec3 root = inst.xyz;
    uint meta = floatBitsToUint(inst.w);

    float yaw = float(meta & 255u) * (6.2831853 / 255.0);
    float hNorm = float((meta >> 8u) & 255u) / 255.0;
    int species = int((meta >> 16u) & 3u);
    float tintSeed = float((meta >> 18u) & 63u) / 63.0;
    float leanWidth = float((meta >> 24u) & 255u) / 255.0;

    float stiff = fract(tintSeed * 3.71);
    float restLean = 0.25 + 0.75 * fract(leanWidth * 2.93);
    float widthScale = 0.78 + 0.48 * leanWidth;

    float bladeH = mix(pc.baseColorHMin.w, pc.tipColorHMax.w, hNorm);
    float halfW = pc.sssColorWidth.w * 0.5 * widthScale;

    if (species == 1) {
        bladeH *= 0.34;
        halfW *= 1.85;
    } else if (species == 2) {
        bladeH = 0.06 + 0.08 * hNorm;
        halfW = 0.045 + 0.055 * widthScale;
    } else if (species == 3) {
        bladeH = 0.02;
        halfW = 0.065 + 0.06 * widthScale;
    }

    const vec2 RIBBON[9] = vec2[](
        vec2(-1.0, 0.00), vec2( 1.0, 0.00), vec2(-1.0, 0.52),
        vec2(-1.0, 0.52), vec2( 1.0, 0.00), vec2( 1.0, 0.52),
        vec2(-1.0, 0.52), vec2( 1.0, 0.52), vec2( 0.0, 1.00)
    );
    vec2 rv = RIBBON[gl_VertexIndex];
    float side = rv.x;
    float hFrac = rv.y;

    vec3 toCamXZ = F.camPos.xyz - root;
    vec3 camRight = normalize(cross(vec3(0.0, 1.0, 0.0), vec3(toCamXZ.x, 0.0, toCamXZ.z) + vec3(0.0, 0.0, 1e-4)));

    vec3 curPos, curNrm, prevPos, prevNrm;
    float gust, prevGust;
    evalBlade(root, yaw, bladeH, stiff, restLean, hFrac, side, halfW, camRight, species, pc.timeParams.x, curPos, curNrm, gust);
    evalBlade(root, yaw, bladeH, stiff, restLean, hFrac, side, halfW, camRight, species, pc.timeParams.y, prevPos, prevNrm, prevGust);

    vWorld = curPos;
    vNormal = curNrm;
    vCurClip = F.viewProj * vec4(curPos, 1.0);
    vPrevClip = F.prevViewProj * vec4(prevPos, 1.0);
    vBladeInfo = vec4(hFrac, side, tintSeed, gust);
    vSpecies = species;
    gl_Position = vCurClip;
}
