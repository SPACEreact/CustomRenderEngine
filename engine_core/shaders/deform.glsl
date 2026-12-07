// GPU plastic deformation, impact buckling & char/ember mask helper.
// Included immediately after "common.glsl" by gbuffer.vert, meshlet.vert, and shadow.vert.
// Matches C++ DeformBufferHeader (4112 B) + glm::vec4 instanceDeformMeta[] at set = 2, binding = 1.
#ifndef ENGINE_DEFORM_GLSL
#define ENGINE_DEFORM_GLSL

#define MAX_DEFORM_ZONES 64u

struct DeformZone {
    vec4 localCenterRadius; // xyz = center in asset rest space, w = radius (m)
    vec4 localDirDepth;     // xyz = inward plastic dir (unit, rest space), w = max depth (m)
    vec4 params;            // x = progress (0..1), y = charIntensity (0..1), z = buckleFreq, w = emberGlow (0..1)
    vec4 prevParams;        // x = prevProgress (0..1), y = lipHeight (m), z = style (0=wood,1=metal,2=stone), w = groupId (-1=all)
};

layout(set = 2, binding = 1, std430) readonly buffer DeformBuffer {
    uvec4 deformHeader;                       // offset 0:    x = activeZoneCount (<=64), y = metaCount, z = 0, w = 0
    DeformZone deformZones[MAX_DEFORM_ZONES]; // offset 16:   4096 bytes
    vec4 instanceDeformMeta[];                // offset 4112: xyz = chunkRestCOM, w = float(groupId) (-1.0 = skip)
};

// Deterministic displacement vector for one zone (depends ONLY on restPos + zone, NOT inNormal,
// so shadow.vert, gbuffer.vert, and meshlet.vert compute bit-identical deformed positions).
vec3 _deformZoneDisp(DeformZone z, vec3 restPos, out vec3 outRadialTan, out float outSlope, out float outCore,
                     out float outNoiseA, out float outNoiseB, out float outR) {
    vec3 rel = restPos - z.localCenterRadius.xyz;
    float R = max(z.localCenterRadius.w, 1e-3);
    float dist = length(rel);
    float r = dist / R;
    outR = r;
    if (r >= 1.25) {
        outRadialTan = vec3(0.0);
        outSlope = 0.0;
        outCore = 0.0;
        outNoiseA = 0.0;
        outNoiseB = 0.0;
        return vec3(0.0);
    }

    float s = smoothstep(1.0, 0.0, r);
    float core = s * s;
    float dCoreDr = (r > 0.001 && r < 0.999) ? (-12.0 * s * r * (1.0 - r)) : 0.0;

    float style = z.prevParams.z;
    float lipScale = (style > 0.5 && style < 1.5) ? 1.35 : (style >= 1.5 ? 0.55 : 0.95);
    float lipArg = (r - 0.82) / 0.18;
    float lip = exp(-lipArg * lipArg) * z.prevParams.y * lipScale;
    float dLipDr = lip * (-2.0 * lipArg / 0.18);

    vec3 nCoord = restPos * max(z.params.z, 0.25);
    if (style < 0.5) {
        // Wood: anisotropic splinter ridges stretched along grain (Z)
        nCoord *= vec3(1.6, 1.4, 0.45);
    } else if (style < 1.5) {
        // Metal: smoother folded plate ripples
        nCoord *= vec3(0.85);
    } else {
        // Stone / concrete: sharper craggy fracture ledges
        nCoord *= vec3(1.35);
    }
    float bNoise = (vnoise3(nCoord) - 0.5) * 2.0;
    float bDetail = (vnoise3(nCoord * 2.3 + vec3(7.1, 3.4, 11.9)) - 0.5) * 2.0;
    float roughAmp = (style < 0.5) ? 0.24 : ((style < 1.5) ? 0.12 : 0.28);
    float roughDisp = (bNoise * 0.7 + bDetail * 0.3) * z.localDirDepth.w * roughAmp * core;

    vec3 dir = z.localDirDepth.xyz;
    float dirLen = length(dir);
    dir = dirLen > 1e-4 ? (dir / dirLen) : vec3(0.0, -1.0, 0.0);
    vec3 radDir = dist > 1e-4 ? (rel / dist) : vec3(0.0, 1.0, 0.0);

    vec3 radialTan = rel - dir * dot(rel, dir);
    float rtLen = length(radialTan);
    outRadialTan = rtLen > 1e-4 ? (radialTan / rtLen) : vec3(0.0);
    outSlope = (z.localDirDepth.w * dCoreDr - dLipDr) / R;
    outCore = core;
    outNoiseA = bNoise;
    outNoiseB = bDetail;

    return dir * (z.localDirDepth.w * core - lip + roughDisp) + radDir * (lip * 0.35);
}

void applyDeform(vec3 inPos, vec3 inNormal, uint instanceIndex,
                 out vec3 outCurPos, out vec3 outPrevPos, out vec3 outNormal, out vec2 outDamage) {
    outCurPos = inPos;
    outPrevPos = inPos;
    outNormal = inNormal;
    outDamage = vec2(0.0);

    uint zoneCount = min(deformHeader.x, MAX_DEFORM_ZONES);
    if (zoneCount == 0u || instanceIndex >= deformHeader.y) return;

    vec4 meta = instanceDeformMeta[instanceIndex];
    if (meta.w < -0.5) return;

    vec3 restPos = inPos + meta.xyz;
    vec3 nAccum = inNormal;
    bool touched = false;

    for (uint i = 0u; i < zoneCount; ++i) {
        DeformZone z = deformZones[i];
        float zg = z.prevParams.w;
        if (zg >= -0.5 && abs(zg - meta.w) > 0.5) continue;

        float prog = z.params.x;
        float prevProg = z.prevParams.x;
        if (prog <= 1e-4 && prevProg <= 1e-4) continue;

        vec3 radialTan;
        float slope, core, nA, nB, r;
        vec3 disp = _deformZoneDisp(z, restPos, radialTan, slope, core, nA, nB, r);
        if (r >= 1.25) continue;

        outCurPos += disp * prog;
        outPrevPos += disp * prevProg;
        if (prog > 1e-4) {
            touched = true;
            nAccum -= radialTan * (slope * prog * 0.75);
            nAccum += radialTan * (nB * 0.22 * core * prog);
            float charMask = clamp(core * z.params.y * prog * (0.72 + 0.45 * abs(nA)), 0.0, 1.0);
            float ember = clamp(smoothstep(0.95, 0.15, r) * z.params.w * prog * (0.65 + 0.55 * (nB * 0.5 + 0.5)), 0.0, 1.0);
            outDamage.x = max(outDamage.x, charMask);
            outDamage.y = max(outDamage.y, ember);
        }
    }

    if (touched) {
        float nl = length(nAccum);
        outNormal = nl > 1e-4 ? (nAccum / nl) : inNormal;
    }
}

vec3 applyDeformPos(vec3 inPos, uint instanceIndex) {
    uint zoneCount = min(deformHeader.x, MAX_DEFORM_ZONES);
    if (zoneCount == 0u || instanceIndex >= deformHeader.y) return inPos;

    vec4 meta = instanceDeformMeta[instanceIndex];
    if (meta.w < -0.5) return inPos;

    vec3 restPos = inPos + meta.xyz;
    vec3 outPos = inPos;
    for (uint i = 0u; i < zoneCount; ++i) {
        DeformZone z = deformZones[i];
        float zg = z.prevParams.w;
        if (zg >= -0.5 && abs(zg - meta.w) > 0.5) continue;
        float prog = z.params.x;
        if (prog <= 1e-4) continue;
        vec3 radialTan;
        float slope, core, nA, nB, r;
        vec3 disp = _deformZoneDisp(z, restPos, radialTan, slope, core, nA, nB, r);
        if (r < 1.25) outPos += disp * prog;
    }
    return outPos;
}

vec3 applyDeformPrev(vec3 inPos, uint instanceIndex) {
    uint zoneCount = min(deformHeader.x, MAX_DEFORM_ZONES);
    if (zoneCount == 0u || instanceIndex >= deformHeader.y) return inPos;

    vec4 meta = instanceDeformMeta[instanceIndex];
    if (meta.w < -0.5) return inPos;

    vec3 restPos = inPos + meta.xyz;
    vec3 outPos = inPos;
    for (uint i = 0u; i < zoneCount; ++i) {
        DeformZone z = deformZones[i];
        float zg = z.prevParams.w;
        if (zg >= -0.5 && abs(zg - meta.w) > 0.5) continue;
        float prevProg = z.prevParams.x;
        if (prevProg <= 1e-4) continue;
        vec3 radialTan;
        float slope, core, nA, nB, r;
        vec3 disp = _deformZoneDisp(z, restPos, radialTan, slope, core, nA, nB, r);
        if (r < 1.25) outPos += disp * prevProg;
    }
    return outPos;
}

#endif // ENGINE_DEFORM_GLSL
