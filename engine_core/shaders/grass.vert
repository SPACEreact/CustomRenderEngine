#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "wind_field.glsl"
// Tsushima Module 2: Vertex-Pulled 5-Vertex Tapered Curved Pampas Grass Blade (3 tris = 9 verts/blade).
// Anchored strictly on terrainMap.r, bent along sampleGlobalWind(root, t) with arc-length preservation,
// grazing-angle width thickening (zero shimmer at 8x), and exact prevWorld at t - dt for gMotion.xy.

layout(set = 1, binding = 0, std430) readonly buffer Visible { vec4 V[]; }; // xyz = rootPos, w = uintBitsToFloat(packedMeta)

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
layout(location = 4) out vec4 vBladeInfo; // x = heightFrac [0..1], y = side [-1..1], z = tintSeed [0..1], w = gust [0..1]

void evalBlade(vec3 root, float yaw, float bladeH, float stiff, float restLean, float hFrac, float side,
               float halfW, vec3 camRight, float t, out vec3 outPos, out vec3 outNrm, out float outGust) {
    vec2 fwdXZ = vec2(cos(yaw), sin(yaw));
    vec2 rightXZ = vec2(-fwdXZ.y, fwdXZ.x);

    // Sample global 3D wind vector + rolling gust crest at blade root
    vec3 wind = sampleGlobalWind(root, t);
    float gust = sampleWindGust(root, t);
    outGust = gust;

    // Gentle high-frequency reed flutter on upper stalk
    float flutter = sin(t * (3.8 + stiff * 2.6) + dot(root.xz, vec2(0.73, 0.59)) + yaw * 2.1);
    vec2 windXZ = wind.xz + vec2(-wind.z, wind.x) * (0.11 * flutter);

    // Quadratic cantilever bend (anchored at h=0, sweeping strongly at tips h=1)
    float flex = (0.72 + 0.56 * (1.0 - stiff)) * (hFrac * hFrac);
    vec2 restXZ = fwdXZ * (restLean * 0.34 * bladeH * hFrac * hFrac);
    vec2 bendXZ = restXZ + windXZ * (0.068 * bladeH * flex);

    // Arc-length preservation: cap horizontal excursion so blades curve gracefully instead of stretching
    float maxEx = bladeH * hFrac * 0.86;
    float bLen = length(bendXZ);
    if (bLen > maxEx && bLen > 1e-4) {
        bendXZ *= (maxEx / bLen);
        bLen = maxEx;
    }
    float yArc = sqrt(max(0.015, (bladeH * hFrac) * (bladeH * hFrac) - bLen * bLen));
    vec3 spinePos = root + vec3(bendXZ.x, yArc, bendXZ.y);

    // Grazing-angle view widening + gentle distance fattening so distant hills stay lush without aliasing
    vec3 toCam = F.camPos.xyz - spinePos;
    float dist = max(length(toCam), 0.1);
    vec3 viewDir = toCam / dist;
    vec3 bladeFwd = normalize(vec3(fwdXZ.x, 0.0, fwdXZ.y));
    vec3 bladeRight = vec3(rightXZ.x, 0.0, rightXZ.y);
    float face = abs(dot(bladeFwd, normalize(vec3(viewDir.x, 0.0, viewDir.z) + vec3(1e-5))));
    vec3 ribbonRight = normalize(mix(camRight, bladeRight, 0.45 + 0.55 * face));

    float distWiden = 1.0 + smoothstep(10.0, 55.0, dist) * 1.45;
    float taper = (hFrac > 0.95) ? 0.0 : mix(1.0, 0.56, hFrac);
    outPos = spinePos + ribbonRight * (side * halfW * taper * distWiden);

    // Analytical stalk tangent -> rounded curved normal blended slightly skyward for painterly hill planes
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
    float tintStiff = float((meta >> 16u) & 255u) / 255.0;
    float leanWidth = float((meta >> 24u) & 255u) / 255.0;

    float stiff = fract(tintStiff * 3.71);
    float tintSeed = tintStiff;
    float restLean = 0.25 + 0.75 * fract(leanWidth * 2.93);
    float widthScale = 0.78 + 0.48 * leanWidth;

    float bladeH = mix(pc.baseColorHMin.w, pc.tipColorHMax.w, hNorm);
    float halfW = pc.sssColorWidth.w * 0.5 * widthScale;

    // 5-vertex tapered curved ribbon (3 tris = 9 vertices):
    //   v0=(-1,0), v1=(+1,0), v2=(-1,0.52), v3=(+1,0.52), v4=(0,1.0)
    const vec2 RIBBON[9] = vec2[](
        vec2(-1.0, 0.00), vec2( 1.0, 0.00), vec2(-1.0, 0.52),
        vec2(-1.0, 0.52), vec2( 1.0, 0.00), vec2( 1.0, 0.52),
        vec2(-1.0, 0.52), vec2( 1.0, 0.52), vec2( 0.0, 1.00)
    );
    vec2 rv = RIBBON[gl_VertexIndex];
    float side = rv.x;
    float hFrac = rv.y;

    // Exact view-perpendicular horizontal right vector per blade (immune to DoF skew & Dutch roll)
    vec3 toCamXZ = F.camPos.xyz - root;
    vec3 camRight = normalize(cross(vec3(0.0, 1.0, 0.0), vec3(toCamXZ.x, 0.0, toCamXZ.z) + vec3(0.0, 0.0, 1e-4)));

    vec3 curPos, curNrm, prevPos, prevNrm;
    float gust, prevGust;
    evalBlade(root, yaw, bladeH, stiff, restLean, hFrac, side, halfW, camRight, pc.timeParams.x, curPos, curNrm, gust);
    evalBlade(root, yaw, bladeH, stiff, restLean, hFrac, side, halfW, camRight, pc.timeParams.y, prevPos, prevNrm, prevGust);

    vWorld = curPos;
    vNormal = curNrm;
    vCurClip = F.viewProj * vec4(curPos, 1.0);
    vPrevClip = F.prevViewProj * vec4(prevPos, 1.0);
    vBladeInfo = vec4(hFrac, side, tintSeed, gust);
    gl_Position = vCurClip;
}
