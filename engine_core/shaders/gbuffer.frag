#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "procedural_materials.glsl"

// Shared tileable micro-detail normal (RG) + roughness variation (B) on frameLayout (set=0, binding=1)
layout(set = 0, binding = 1) uniform sampler2D texMicroDetail;

layout(set = 1, binding = 0) uniform sampler2D texAlbedo;
layout(set = 1, binding = 1) uniform sampler2D texNormal;
layout(set = 1, binding = 2) uniform sampler2D texORM;   // R = roughness, G = metallic, B = ao

// 80-byte push constants (matches GfxMaterialPC in renderer.cpp)
layout(push_constant) uniform PC {
    vec4 tint;       // rgb = albedo tint, w = windSway
    vec4 emissive;   // rgb = emissive radiance, w = reserved
    vec4 pbrParams;  // x = roughnessScale, y = metallicScale, z = normalStrength, w = subsurface [0..1]
    vec4 pomParams;  // x = pomScale, y = minLayers, z = maxLayers, w = reserved
    vec4 procParams; // x = procId (0..3), y = scale, z = weathering, w = strength
} pc;

layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec4 vTangent;
layout(location = 3) in vec2 vUV;
layout(location = 4) in vec4 vCurClip;
layout(location = 5) in vec4 vPrevClip;
layout(location = 6) in vec2 vDamage;

layout(location = 0) out vec4 gAlbedo;    // sRGB-encoded hardware target: albedo rgb, linear ao
layout(location = 1) out vec4 gNormal;    // world normal xyz, roughness w
layout(location = 2) out vec4 gEmissive;  // emissive rgb, metallic w
layout(location = 3) out vec4 gMotion;    // velocity xy (uv), subsurface z ([0..1]; ocean writes 2.0), wetness w

// Reoriented Normal Mapping (RNM) blend of base tangent normal + micro-detail normal
vec3 blendRNM(vec3 n1, vec3 n2) {
    vec3 t = n1 + vec3(0.0, 0.0, 1.0);
    vec3 u = n2 * vec3(-1.0, -1.0, 1.0);
    return normalize(t * dot(t, u) - u * t.z);
}

float sampleReliefHeight(vec2 puv, int procId, vec3 wp, vec3 geomN) {
    vec3 o = textureLod(texORM, puv, 0.0).rgb;
    vec4 md = textureLod(texMicroDetail, puv * max(F.lookMat.y, 1.0), 0.0);
    float texH = clamp(mix(1.0 - o.r, o.b, 0.55) * 0.65 + md.z * 0.35, 0.0, 1.0);
    if (procId > 0) {
        float procH = evalProcHeight(procId, pc.procParams.y, pc.procParams.z, wp, geomN, puv);
        return mix(texH, procH, clamp(pc.procParams.w, 0.0, 1.0));
    }
    return texH;
}

void main() {
    // Safe orthonormal TBN first so Parallax Occlusion Mapping can raymarch in tangent space
    vec3 geomN = normalize(vNormal);
    if (!gl_FrontFacing) geomN = -geomN;
    vec3 tRaw = vTangent.xyz - geomN * dot(geomN, vTangent.xyz);
    float tLen2 = dot(tRaw, tRaw);
    vec3 T = tLen2 > 1e-6 ? (tRaw * inversesqrt(tLen2))
                          : normalize(cross(abs(geomN.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), geomN));
    vec3 B = cross(geomN, T) * (vTangent.w < 0.0 ? -1.0 : 1.0);

    int procId = int(pc.procParams.x + 0.5);
    float camDist = length(vWorld - F.camPos.xyz);
    vec2 uv = vUV;
    vec3 evalWorld = vWorld;
    float pomFade = pc.pomParams.x > 0.001 ? (1.0 - smoothstep(10.0, 26.0, camDist)) : 0.0;
    if (pomFade > 0.01) {
        vec3 Vw = normalize(F.camPos.xyz - vWorld);
        vec3 Vts = vec3(dot(Vw, T), dot(Vw, B), max(abs(dot(Vw, geomN)), 0.18));
        float minL = max(pc.pomParams.y, 6.0);
        float maxL = max(pc.pomParams.z, 18.0);
        float numLayers = round(mix(maxL, minL, clamp(Vts.z, 0.0, 1.0)));
        float layerDepth = 1.0 / numLayers;
        vec2 P = (Vts.xy / Vts.z) * (pc.pomParams.x * pomFade);
        vec2 deltaUV = P / numLayers;

        vec2 curUV = vUV;
        float curLayer = 0.0;
        vec2 dUV0 = curUV - vUV;
        float curH = 1.0 - sampleReliefHeight(curUV, procId, vWorld + (T * dUV0.x + B * dUV0.y) * 2.0, geomN);
        for (int s = 0; s < 24; ++s) {
            if (curLayer >= curH || float(s) >= numLayers) break;
            curUV -= deltaUV;
            vec2 dUV = curUV - vUV;
            curH = 1.0 - sampleReliefHeight(curUV, procId, vWorld + (T * dUV.x + B * dUV.y) * 2.0, geomN);
            curLayer += layerDepth;
        }
        vec2 prevUV = curUV + deltaUV;
        vec2 dUVp = prevUV - vUV;
        float afterD = curH - curLayer;
        float beforeD = (1.0 - sampleReliefHeight(prevUV, procId, vWorld + (T * dUVp.x + B * dUVp.y) * 2.0, geomN)) - (curLayer - layerDepth);
        float w = clamp(afterD / max(afterD - beforeD, 1e-4), 0.0, 1.0);
        uv = mix(curUV, prevUV, w);
        vec2 finalDUV = uv - vUV;
        evalWorld = vWorld + (T * finalDUV.x + B * finalDUV.y) * 2.0;
    }

    // Tsushima Module 5: Always test alpha at LOD 0 so foliage/maple silhouettes stay razor-sharp,
    // while optionally simplifying interior texture frequency via subtle mip bias in Tsushima style.
    bool isTsushima = F.tsushimaStyle.x > 0.5;
    float alpha0 = textureLod(texAlbedo, uv, 0.0).a;
    vec4 albedoTex = isTsushima ? vec4(texture(texAlbedo, uv, clamp(F.tsushimaStyle.y, 0.0, 1.0) * 0.65).rgb, alpha0)
                                : texture(texAlbedo, uv);
    if (albedoTex.a < 0.5) discard;   // supports glTF alphaMode: MASK (torn sails, foliage, rigging)

    vec3 albedo = albedoTex.rgb * pc.tint.rgb;
    vec3 orm = texture(texORM, uv).rgb;
    vec3 nt = texture(texNormal, uv).xyz * 2.0 - 1.0;
    float painterly = isTsushima ? clamp(F.tsushimaStyle.y, 0.0, 1.0) : 0.0;
    nt.xy *= pc.pbrParams.z * mix(1.0, 0.72, painterly);
    if (pomFade > 0.01) {
        // Reinforce tangent micro-relief along POM slope
        float dHx = sampleReliefHeight(uv + vec2(0.002, 0.0), procId, evalWorld + T * 0.004, geomN)
                  - sampleReliefHeight(uv - vec2(0.002, 0.0), procId, evalWorld - T * 0.004, geomN);
        float dHy = sampleReliefHeight(uv + vec2(0.0, 0.002), procId, evalWorld + B * 0.004, geomN)
                  - sampleReliefHeight(uv - vec2(0.0, 0.002), procId, evalWorld - B * 0.004, geomN);
        nt.xy += vec2(-dHx, -dHy) * (pc.pomParams.x * 38.0 * pomFade);
    }
    nt = normalize(vec3(nt.xy, max(nt.z, 0.05)));

    // Procedural GLSL Surface Library evaluation (0 extra VRAM, triplanar + UV weave)
    float procRough = orm.r * pc.pbrParams.x;
    float procRoughMix = 0.0;
    if (procId > 0) {
        ProcSurfResult ps = evalProceduralMaterial(
            procId, pc.procParams.y, pc.procParams.z, pc.procParams.w,
            evalWorld, geomN, uv, T, B
        );
        albedo *= ps.albedoMul;
        albedo = mix(albedo, ps.albedoTarget * pc.tint.rgb, ps.albedoMix);
        nt = blendRNM(nt, ps.tangentNormal);
        procRough = ps.roughness;
        procRoughMix = ps.roughnessMix;
    }

    // Distance-faded micro-detail normal & roughness breakup (crisp close-up tactile grain)
    float detailFade = (1.0 - smoothstep(10.0, 55.0, camDist)) * F.lookMat.x;
    float microRoughMod = 0.0;
    if (detailFade > 0.01) {
        vec4 md = texture(texMicroDetail, uv * F.lookMat.y);
        vec3 dn = vec3((md.xy * 2.0 - 1.0) * (0.45 * detailFade), 1.0);
        nt = blendRNM(nt, normalize(dn));
        microRoughMod = (md.z - 0.5) * 0.16 * detailFade;
        albedo *= 1.0 + (md.w - 0.5) * 0.10 * detailFade;
    }

    vec3 N = normalize(mat3(T, B, geomN) * nt);

    float rough = clamp(mix(orm.r * pc.pbrParams.x, procRough, procRoughMix) + microRoughMod, 0.045, 1.0);
    float metal = clamp(orm.g * pc.pbrParams.y, 0.0, 1.0);
    float ao = orm.b;
    vec3 emissive = pc.emissive.rgb;

    // Wetness: rain (top + grazing sides with animated streaks) + ocean waterline splash zone
    float wet = 0.0;
    float rain = F.skyHorizon.w;
    if (rain > 0.001) {
        float topWet = smoothstep(0.05, 0.85, N.y);
        float streak = smoothstep(0.42, 0.78, vnoise3(vec3(vWorld.xz * 2.5, vWorld.y * 0.65 + F.camPos.w * 2.2)));
        wet = max(wet, rain * mix(0.28 + 0.42 * streak, 1.0, topWet));
    }
    if (F.oceanParams.y > 0.5 && F.lookMat.z > 0.001) {
        float splashNoise = (vnoise3(vWorld * 0.45 + vec3(0.0, 0.0, F.camPos.w * 0.15)) - 0.5) * 1.3;
        float splashBand = max(F.oceanDeep.w * 0.75, 0.65) + 0.9;
        float waterWet = (1.0 - smoothstep(-0.3, splashBand, vWorld.y + splashNoise)) * F.lookMat.z;
        // Subtle sea-spray mist dampening higher on storm hulls (excluding sails/high canvas)
        float sprayWet = (1.0 - smoothstep(splashBand, splashBand + 4.5, vWorld.y)) *
                         clamp(F.oceanDeep.w * 0.16, 0.0, 0.38) * F.lookMat.z * (1.0 - pc.pbrParams.w);
        wet = max(wet, clamp(max(waterWet, sprayWet), 0.0, 1.0));
    }
    // Porous dielectric darkening when soaked (metals darken much less)
    float porous = 1.0 - metal * 0.85;
    albedo *= mix(1.0, 0.48, wet * porous);
    rough = mix(rough, min(rough, 0.14), wet * 0.85);
    // Tsushima Module 5: Damp noisy micro-specular grit on dry bark/stone for broad painterly planes
    if (painterly > 0.01) {
        rough = max(rough, mix(0.045, 0.16, painterly * (1.0 - wet)));
    }

    // Plastic impact char & hot ember damage hook (#15 deform.glsl; exact no-op when vDamage == 0)
    if (vDamage.x > 0.001 || vDamage.y > 0.001) {
        float cMask = clamp(vDamage.x, 0.0, 1.0);
        albedo = mix(albedo, vec3(0.018, 0.014, 0.012), cMask * 0.92);
        rough = mix(rough, 0.92, cMask * 0.85);
        metal *= (1.0 - cMask * 0.7);
        ao *= mix(1.0, 0.35, cMask);
        wet *= (1.0 - cMask);
        float emb = clamp(vDamage.y, 0.0, 1.0);
        emissive += mix(vec3(1.0, 0.16, 0.02), vec3(1.0, 0.72, 0.28), emb) * (emb * emb * 14.0);
    }

    // Kaplanyan-Hill geometric specular anti-aliasing (suppresses distant normal-map fireflies)
    if (F.lookMat2.x > 0.001) {
        vec3 dndu = dFdx(N);
        vec3 dndv = dFdy(N);
        float variance = clamp(0.25 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.18) * F.lookMat2.x;
        float kernelRough2 = min(2.0 * variance, 0.22);
        rough = sqrt(clamp(rough * rough + kernelRough2, 0.002025, 1.0));
    }

    vec2 vel = vec2(0.0);
    if (vCurClip.w > 1e-4 && vPrevClip.w > 0.05) {
        vec2 cur = vCurClip.xy / vCurClip.w;
        vec2 prev = vPrevClip.xy / vPrevClip.w;
        vel = (cur - prev) * 0.5;
        float vLen = length(vel);
        if (vLen > 0.25) vel *= 0.25 / vLen;
    }
    gAlbedo = vec4(max(albedo, vec3(0.0)), clamp(ao, 0.0, 1.0));
    gNormal = vec4(N, rough);
    gEmissive = vec4(max(emissive, vec3(0.0)), metal);
    bool isChar = pc.emissive.w < -0.5;
    float motionW = isChar ? -(1.0 + clamp(wet, 0.0, 1.0)) : clamp(wet, 0.0, 1.0);
    gMotion = vec4(vel, clamp(pc.pbrParams.w, 0.0, 1.0), motionW);
}
