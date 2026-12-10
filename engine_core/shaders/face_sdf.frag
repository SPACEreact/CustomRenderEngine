#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

// Module 2: Pure-Math 2D SDF Anime / Painterly Facial Emotion Engine (0 MB face texture VRAM).
// Writes directly to the 4-target deferred G-buffer so the face inherits CSM shadows, GTAO,
// 1-bounce SSGI, skin backlit SSS, 8x physical shutter blur, shallow DoF, and Tsushima grading.
// Uses normalized face UV space: u = 0.5 midline, v = 0.56 eye line, v = 0.28 mouth line.

layout(set = 0, binding = 1) uniform sampler2D texMicroDetail;
layout(set = 1, binding = 0) uniform sampler2D texAlbedo;
layout(set = 1, binding = 1) uniform sampler2D texNormal;
layout(set = 1, binding = 2) uniform sampler2D texORM;

layout(push_constant) uniform PC {
    vec4 tint;       // rgb = base skin tint, w = windSway
    vec4 emissive;   // rgb = emissive radiance, w = faceSlot + 1 (>0 enables face SDF)
    vec4 pbrParams;  // x = roughnessScale, y = metallicScale, z = normalStrength, w = subsurface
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

layout(location = 0) out vec4 gAlbedo;
layout(location = 1) out vec4 gNormal;
layout(location = 2) out vec4 gEmissive;
layout(location = 3) out vec4 gMotion;

float sdSegment(vec2 p, vec2 a, vec2 b, out float tOut) {
    vec2 pa = p - a, ba = b - a;
    float denom = max(dot(ba, ba), 1e-8);
    tOut = clamp(dot(pa, ba) / denom, 0.0, 1.0);
    return length(pa - ba * tOut);
}

// Smooth tapered quadratic Bezier SDF (8-segment exact polyline for clean analytical derivatives)
float sdQuadBezier(vec2 p, vec2 a, vec2 b, vec2 c, out float tBest) {
    float minD = 1e9;
    tBest = 0.0;
    vec2 prev = a;
    const int N = 8;
    for (int i = 1; i <= N; ++i) {
        float t = float(i) / float(N);
        float it = 1.0 - t;
        vec2 cur = it * it * a + 2.0 * it * t * b + t * t * c;
        float segT = 0.0;
        float d = sdSegment(p, prev, cur, segT);
        if (d < minD) {
            minD = d;
            tBest = (float(i - 1) + segT) / float(N);
        }
        prev = cur;
    }
    return minD;
}

float aaStroke(float dist, float halfWidth, float pxUV) {
    float fw = max(pxUV, 0.0009);
    return 1.0 - smoothstep(halfWidth - fw * 0.85, halfWidth + fw * 0.85, dist);
}

float aaFill(float signedDist, float pxUV) {
    float fw = max(pxUV, 0.0009);
    return 1.0 - smoothstep(-fw * 0.85, fw * 0.85, signedDist);
}

void main() {
    vec2 uv = vUV;
    // Uniform-quad UV footprint computed unconditionally so divergent branches have zero derivative seams
    float pxUV = max(length(vec2(dFdx(uv.x), dFdy(uv.x))), length(vec2(dFdx(uv.y), dFdy(uv.y))));
    int slot = clamp(int(round(pc.emissive.w)) - 1, 0, 3);
    vec4 fp0 = F.faceParams[slot][0]; // eye_open, squint_lower, pupil_scale, brow_height
    vec4 fp1 = F.faceParams[slot][1]; // gaze_x, gaze_y, brow_tilt, brow_furrow
    vec4 fp2 = F.faceParams[slot][2]; // mouth_curve, mouth_open, mouth_width, brow_shadow
    vec4 fp3 = F.faceParams[slot][3]; // tear_level, blush_intensity, micro_tremor, anim_time

    float eyeOpen        = clamp(fp0.x, 0.0, 1.3);
    float squintLower    = clamp(fp0.y, 0.0, 1.0);
    float pupilScale     = clamp(fp0.z, 0.25, 1.35);
    float browHeight     = clamp(fp0.w, -1.0, 1.0);
    vec2  gazeXY         = clamp(fp1.xy, vec2(-1.0), vec2(1.0));
    float browTilt       = clamp(fp1.z, -1.0, 1.0);
    float browFurrow     = clamp(fp1.w, 0.0, 1.0);
    float mouthCurve     = clamp(fp2.x, -1.0, 1.0);
    float mouthOpen      = clamp(fp2.y, 0.0, 1.0);
    float mouthWidth     = clamp(fp2.z, 0.15, 1.0);
    float browShadow     = clamp(fp2.w, 0.0, 1.0);
    float tearLevel      = clamp(fp3.x, 0.0, 1.0);
    float blushIntensity = clamp(fp3.y, 0.0, 1.0);
    float microTremor    = clamp(fp3.z, 0.0, 1.0);
    float animTime       = fp3.w;

    // Linear Rec.709 warm sumi-ink (#1C1310 in sRGB -> ~0.0117, 0.0067, 0.0053 linear)
    const vec3 INK = vec3(0.012, 0.007, 0.005);

    // High-frequency organic adrenaline/dread tremor for eyelids & pupils
    float tremA = sin(animTime * 47.0 + cos(animTime * 29.0) * 1.7) * microTremor;
    float tremB = sin(animTime * 63.0 + 1.3) * microTremor;

    // ------------------------------------------------------------------ 1. Base painterly skin
    vec4 albedoTex = texture(texAlbedo, uv);
    vec3 skinBase = albedoTex.rgb * pc.tint.rgb;
    // Fallback warm porcelain-amber anime skin if untextured white
    if (dot(skinBase, skinBase) > 2.8) {
        skinBase = vec3(0.76, 0.51, 0.37);
    }
    vec3 albedo = skinBase;
    float rough = clamp(pc.pbrParams.x * 0.62, 0.38, 0.78);
    float ao = 1.0;
    vec3 emissive = pc.emissive.rgb;
    float inkMask = 0.0;
    float skinSSS = max(pc.pbrParams.w, 0.32);

    // Precompute safe orthonormal face tangent basis (T = +U right across face, B = +V up across face)
    // so directional nose shadow and cheek sculpting track the actual 3D golden-hour key light!
    vec3 geomN = normalize(vNormal);
    if (!gl_FrontFacing) geomN = -geomN;
    vec3 tRaw = vTangent.xyz - geomN * dot(geomN, vTangent.xyz);
    float tLen2 = dot(tRaw, tRaw);
    vec3 T = tLen2 > 1e-6 ? (tRaw * inversesqrt(tLen2))
                          : normalize(cross(abs(geomN.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), geomN));
    vec3 B = -cross(geomN, T) * (vTangent.w < 0.0 ? -1.0 : 1.0);
    // T = +dP/du (across face), B = +dP/dv (up along face, since GltfLoader/OBJ compute w against -bit)
    vec3 Lk = normalize(length(F.keyDir.xyz) > 0.5 ? F.keyDir.xyz : F.sunDir.xyz);
    float keyRight = clamp(dot(Lk, T), -1.0, 1.0);
    float keyUp    = clamp(dot(Lk, B), -1.0, 1.0);

    // Subtle painterly facial planes (feathered to 1.0 at patch perimeter so char_face_sdf blends seamlessly into char_skin)
    float xSym = abs(uv.x - 0.5);
    float borderFade = smoothstep(0.49, 0.36, xSym) * smoothstep(0.02, 0.14, uv.y) * smoothstep(0.98, 0.84, uv.y);
    float noseBridgeGlow = exp(-pow((uv.x - 0.5) / 0.048, 2.0) - pow((uv.y - 0.47) / 0.095, 2.0));
    albedo *= (1.0 + vec3(0.07, 0.045, 0.02) * noseBridgeGlow * borderFade);

    // Subtle sculptural cheekbone & chin contour soft shadow (painterly anime portrait dimensionality)
    float cheekContour = exp(-pow((xSym - 0.31) / 0.095, 2.0) - pow((uv.y - 0.36) / 0.12, 2.0)) * borderFade;
    float chinCup = exp(-pow((uv.x - 0.5) / 0.11, 2.0) - pow((uv.y - 0.185) / 0.045, 2.0)) * borderFade;
    albedo *= mix(vec3(1.0), vec3(0.84, 0.82, 0.88), clamp(cheekContour * 0.45 + chinCup * 0.35, 0.0, 0.55));

    // Warm rosy cheek blush (under eyes/cheekbones)
    if (blushIntensity > 0.005) {
        vec2 bp = vec2((xSym - 0.245) / 0.115, (uv.y - 0.435) / 0.058);
        float blushG = exp(-dot(bp, bp) * 1.35) * borderFade;
        vec3 blushCol = vec3(0.68, 0.16, 0.14);
        albedo = mix(albedo, mix(albedo, blushCol, 0.48), blushG * blushIntensity);
    }

    // ------------------------------------------------------------------ 2. Expressive Almond Eyes
    // Mirror horizontally around u = 0.5; eye centers at u = 0.5 +/- 0.205, v = 0.56
    float side = (uv.x >= 0.5) ? 1.0 : -1.0;
    const float EYE_CX = 0.205;
    const float EYE_CY = 0.560;
    const float EYE_HW = 0.118;

    // ep.x in [-EYE_HW..+EYE_HW]: negative = inner canthus (towards nose), positive = outer corner
    vec2 ep = vec2(xSym - EYE_CX, uv.y - EYE_CY);
    float nx = clamp(ep.x / EYE_HW, -1.0, 1.0);
    float arch = max(0.0, 1.0 - nx * nx);

    // Lid profile modulated by eye_open, squint_lower, brow_tilt (angry outer lift), and micro_tremor
    float effOpen = clamp(eyeOpen + tremA * 0.042, 0.0, 1.30);
    float angryNarrow = clamp(-browTilt, 0.0, 1.0) * 0.010;
    float cornerTilt = (-browTilt * 0.012) * nx;
    float topPeak = mix(-0.005, 0.064, clamp(effOpen, 0.0, 1.25)) - angryNarrow;
    // Slight asymmetry: almond arch peaks gently toward center-outer
    float topShape = pow(arch, 0.72) * (1.0 + 0.14 * nx);
    float yTop = topPeak * topShape + cornerTilt;

    float botDepth = mix(-0.038, 0.010, squintLower) * clamp(effOpen * 1.6, 0.12, 1.0);
    float yBot = botDepth * pow(arch, 0.85) + cornerTilt * 0.55;
    // When blinking shut, both lids meet cleanly into a graceful downward-curved lash arc
    float lidGap = max(0.0, yTop - yBot);
    float yCenterClosed = -0.008 * arch + cornerTilt * 0.45;
    float blinkBlend = smoothstep(0.02, 0.16, effOpen);
    yTop = mix(yCenterClosed, max(yTop, yBot), blinkBlend);
    yBot = mix(yCenterClosed, min(yBot, yTop), blinkBlend);

    // Signed distance to open eye aperture (negative inside eye)
    float insideX = abs(ep.x) - EYE_HW;
    float dTop = ep.y - yTop;
    float dBot = yBot - ep.y;
    float dEye = max(insideX, max(dTop, dBot));

    // Soft orbital socket shading just around eye
    float orbitalAO = exp(-pow(ep.x / 0.165, 2.0) - pow((ep.y - 0.012) / 0.085, 2.0));
    ao *= (1.0 - 0.16 * orbitalAO);

    float eyeFill = aaFill(dEye, pxUV) * smoothstep(0.03, 0.12, effOpen);
    if (eyeFill > 0.001) {
        // Warm ivory sclera with subtle upper-lid cast shadow & inner/outer corner tint
        vec3 sclera = vec3(0.84, 0.82, 0.78);
        float upperLidShadow = smoothstep(0.0, 0.032, yTop - ep.y);
        sclera *= mix(vec3(0.54, 0.55, 0.64), vec3(1.0), upperLidShadow);
        sclera *= mix(vec3(0.88, 0.78, 0.76), vec3(1.0), smoothstep(0.0, 0.35, 1.0 - abs(nx)));

        // Non-mirrored pupil position so +gazeXY shifts BOTH eyes together!
        vec2 gazeOff = gazeXY * vec2(0.042, 0.022) + vec2(tremB, tremA) * 0.0048;
        vec2 irisCenter = vec2(0.5 + side * EYE_CX, EYE_CY + 0.004) + gazeOff;
        vec2 ip = uv - irisCenter;
        // Slightly tall stylized almond iris
        vec2 ipScaled = vec2(ip.x * 1.10, ip.y);
        float rDist = length(ipScaled);

        // Dread shrinks pupil_scale dramatically -> haunting small pinprick pupil + taut iris
        float rIris = 0.052 * mix(0.64, 1.08, clamp(pupilScale, 0.25, 1.35));
        float rPupil = rIris * mix(0.24, 0.54, clamp(pupilScale, 0.25, 1.30));

        float irisMask = aaFill(rDist - rIris, pxUV);
        float pupilMask = aaFill(rDist - rPupil, pxUV);
        float limbalRing = aaStroke(abs(rDist - rIris), 0.0052, pxUV) * irisMask;

        // Expressive dark umber-amber samurai iris with rich warm lower sunlit crescent
        float irisGrad = clamp((ipScaled.y / max(rIris, 1e-4)) * 0.5 + 0.5, 0.0, 1.0);
        vec3 irisUpper = vec3(0.028, 0.014, 0.010);
        vec3 irisLower = vec3(0.26, 0.085, 0.028);
        float ang = atan(ipScaled.y, ipScaled.x);
        float fiber = 0.88 + 0.12 * sin(ang * 18.0);
        vec3 irisCol = mix(irisLower, irisUpper, smoothstep(0.15, 0.85, irisGrad)) * fiber;
        irisCol = mix(irisCol, INK, limbalRing * 0.90);
        irisCol = mix(irisCol, vec3(0.004, 0.003, 0.004), pupilMask);

        vec3 eyeCol = mix(sclera, irisCol, irisMask);

        // Dual specular catchlights (dimmed smoothly under heavy dread browShadow)
        float catchVis = mix(1.0, 0.30, browShadow);
        vec2 c1Pos = irisCenter + vec2(-0.016, 0.017) * mix(0.72, 1.0, pupilScale);
        vec2 c2Pos = irisCenter + vec2(0.015, -0.016) * mix(0.72, 1.0, pupilScale);
        float c1 = aaFill(length(uv - c1Pos) - 0.0108 * mix(0.68, 1.0, pupilScale), pxUV);
        float c2 = aaFill(length(uv - c2Pos) - 0.0052 * mix(0.68, 1.0, pupilScale), pxUV);
        float catchMask = clamp(c1 + c2 * 0.78, 0.0, 1.0) * catchVis;
        eyeCol = mix(eyeCol, vec3(1.0, 0.97, 0.92), catchMask);
        emissive += vec3(0.65, 0.56, 0.44) * catchMask * eyeFill;

        albedo = mix(albedo, eyeCol, eyeFill);
        rough = mix(rough, 0.08, eyeFill);
        skinSSS = mix(skinSSS, 0.05, eyeFill);
        inkMask = max(inkMask, (limbalRing + pupilMask * 0.6) * eyeFill);
    }

    // Calligraphic upper eyelash stroke (thickest at upper-outer arch, crisp winged tail!)
    if (abs(ep.x) < EYE_HW + 0.032 && abs(ep.y) < 0.105) {
        float nxExt = clamp(ep.x / (EYE_HW + 0.016), -1.0, 1.0);
        float dUpperLash = abs(ep.y - yTop);
        float lashThick = mix(0.0038, 0.0120, smoothstep(-0.95, 0.35, nxExt)) *
                          smoothstep(1.05, 0.70, abs(nxExt)) *
                          mix(0.85, 1.18, clamp(-browTilt * 0.5 + 0.5, 0.0, 1.0));
        vec2 wingA = vec2(EYE_HW * 0.82, yTop);
        vec2 wingB = vec2(EYE_HW + 0.020, cornerTilt + 0.011 * blinkBlend);
        float wt = 0.0;
        float dWing = sdSegment(ep, wingA, wingB, wt);
        float upperStroke = max(aaStroke(dUpperLash, lashThick, pxUV) * step(abs(ep.x), EYE_HW + 0.005),
                                aaStroke(dWing, mix(0.0085, 0.0018, wt), pxUV));

        float dLowerLash = abs(ep.y - yBot);
        float lowerThick = mix(0.0015, 0.0040, arch) * blinkBlend * (1.0 + squintLower * 0.48);
        float lowerStroke = aaStroke(dLowerLash, lowerThick, pxUV) * step(abs(ep.x), EYE_HW * 0.90);

        float yCrease = yTop + 0.018 + 0.006 * (1.0 - effOpen);
        float dCrease = abs(ep.y - yCrease);
        float creaseStroke = aaStroke(dCrease, 0.0022 * arch, pxUV) * step(abs(ep.x), EYE_HW * 0.85) * 0.58 * blinkBlend;

        float eyeInk = clamp(max(max(upperStroke, lowerStroke), creaseStroke), 0.0, 1.0);
        albedo = mix(albedo, INK, eyeInk);
        rough = mix(rough, 0.88, eyeInk);
        inkMask = max(inkMask, eyeInk);
    }

    // ------------------------------------------------------------------ 3. Glistening Tears (tear_level > 0.2)
    if (tearLevel > 0.15) {
        float tAmt = smoothstep(0.15, 1.0, tearLevel);
        // Translucent watery meniscus pooling cleanly along the lower lid rim
        float dMeniscus = abs(ep.y - (yBot + 0.0040));
        float meniscus = aaStroke(dMeniscus, 0.0052 * arch, pxUV) * step(abs(ep.x), EYE_HW * 0.88) * blinkBlend;
        // Swollen glistening tear bead gathering at outer-lower lid corner
        vec2 dropP = ep - vec2(EYE_HW * 0.52, yBot - 0.005 - tAmt * 0.011);
        float drop = aaFill(length(vec2(dropP.x * 1.35, dropP.y)) - (0.0085 + 0.0055 * tAmt), pxUV);
        // Delicate shimmering anime tear trail rolling down the cheek with a teardrop bead at the tip
        float trailAmt = smoothstep(0.45, 0.95, tearLevel);
        vec2 trailEnd = vec2(EYE_HW * 0.36, yBot - 0.105 * trailAmt - 0.010);
        float tt = 0.0;
        float dTrail = sdQuadBezier(ep,
                                    vec2(EYE_HW * 0.48, yBot - 0.005),
                                    vec2(EYE_HW * 0.43, yBot - 0.052),
                                    trailEnd, tt);
        float trail = aaStroke(dTrail, mix(0.0022, 0.0042, pow(tt, 1.35)), pxUV) * trailAmt * smoothstep(0.0, 0.20, tt);
        vec2 tipP = ep - trailEnd;
        float tipBead = aaFill(length(vec2(tipP.x * 1.35, tipP.y)) - 0.0072, pxUV) * trailAmt;
        float shimmer = 0.82 + 0.18 * sin(animTime * 9.0 + uv.x * 40.0 + uv.y * 25.0);
        float tearMask = clamp(meniscus * 0.85 + drop * 0.92 + trail * 0.56 + tipBead * 0.95, 0.0, 1.0) * tAmt;
        if (tearMask > 0.005) {
            albedo = mix(albedo, vec3(0.84, 0.92, 1.00), tearMask * 0.46);
            emissive += vec3(0.48, 0.58, 0.74) * tearMask * shimmer;
            rough = mix(rough, 0.04, tearMask);
        }
    }

    // ------------------------------------------------------------------ 4. Expressive Eyebrows & Furrow Creases
    float browYBase = 0.672 + browHeight * 0.044 - browFurrow * 0.018;
    float innerPull = browFurrow * 0.028;
    vec2 bA = vec2(0.095 - innerPull, browYBase + browTilt * 0.036);
    vec2 bB = vec2(0.215 - innerPull * 0.4, browYBase + 0.026 + browTilt * 0.008 - browFurrow * 0.010);
    vec2 bC = vec2(0.355, browYBase - 0.006 - browTilt * 0.032);
    float bt = 0.0;
    float dBrow = sdQuadBezier(vec2(xSym, uv.y), bA, bB, bC, bt);
    float browHalfW = mix(0.0135, 0.0028, pow(bt, 1.25)) * (1.0 + browFurrow * 0.18);
    float browInk = aaStroke(dBrow, browHalfW, pxUV);
    albedo = mix(albedo, INK, browInk);
    rough = mix(rough, 0.88, browInk);
    inkMask = max(inkMask, browInk);

    // Forehead / glabella furrow creases when brow_furrow > 0.35 (intense dread / rage!)
    if (browFurrow > 0.35) {
        float fAmt = smoothstep(0.35, 1.0, browFurrow);
        float ft1 = 0.0, ft2 = 0.0, ft3 = 0.0;
        float dF1 = sdQuadBezier(vec2(xSym, uv.y),
                                 vec2(0.030, browYBase - 0.024),
                                 vec2(0.022, browYBase + 0.006),
                                 vec2(0.032, browYBase + 0.038), ft1);
        float f1 = aaStroke(dF1, mix(0.0040, 0.0012, abs(ft1 * 2.0 - 1.0)), pxUV);
        float dF2 = sdQuadBezier(vec2(xSym, uv.y),
                                 vec2(0.060, browYBase - 0.014),
                                 vec2(0.052, browYBase + 0.014),
                                 vec2(0.064, browYBase + 0.036), ft2);
        float f2 = aaStroke(dF2, mix(0.0028, 0.0010, abs(ft2 * 2.0 - 1.0)), pxUV) * 0.72;
        float dF3 = sdSegment(vec2(xSym, uv.y), vec2(0.0, browYBase - 0.030), vec2(0.044, browYBase - 0.034), ft3);
        float f3 = aaStroke(dF3, mix(0.0030, 0.0010, ft3), pxUV) * 0.68;

        float furrowInk = clamp(max(max(f1, f2), f3), 0.0, 1.0) * fAmt;
        albedo = mix(albedo, mix(skinBase * 0.45, INK, 0.78), furrowInk);
        inkMask = max(inkMask, furrowInk * 0.85);
    }

    // ------------------------------------------------------------------ 5. Stylized Anime/Painterly Nose + Directional Shadow
    {
        // Directional triangular/teardrop nose shadow cast opposite F.keyDir in face local space
        float shDir = (abs(keyRight) > 0.06) ? -sign(keyRight) : 1.0;
        float shLen = mix(0.018, 0.044, clamp(abs(keyRight), 0.0, 1.0));
        float shDrop = clamp(-keyUp * 0.010, -0.006, 0.012);
        vec2 nTop  = vec2(0.500, 0.492);
        vec2 nTip  = vec2(0.500, 0.398);
        vec2 nCast = vec2(0.500 + shDir * shLen, 0.402 - shDrop);
        // Signed triangle / tapered wedge shadow along the side of the nose bridge
        vec2 np = uv - nTip;
        float tBridge = clamp((uv.y - nTip.y) / (nTop.y - nTip.y), 0.0, 1.0);
        float wedgeW = mix(shLen, shLen * 0.22, pow(tBridge, 0.75)) * smoothstep(1.0, 0.82, tBridge);
        float sideX = (uv.x - 0.500) * shDir;
        float noseShadow = smoothstep(-0.004, 0.006, sideX) *
                           (1.0 - smoothstep(wedgeW * 0.55, wedgeW + 0.012, sideX)) *
                           smoothstep(-0.014, 0.006, np.y) *
                           (1.0 - smoothstep(0.078, 0.102, np.y));
        // Soft underside nose-tip shadow crescent
        float tipUnder = exp(-pow((uv.x - (0.500 + shDir * 0.006)) / 0.022, 2.0) - pow((uv.y - 0.388) / 0.010, 2.0));
        float nShMask = clamp(noseShadow * 0.72 + tipUnder * 0.55, 0.0, 0.85);
        albedo = mix(albedo, albedo * vec3(0.68, 0.62, 0.68), nShMask * 0.58);
        ao *= (1.0 - 0.16 * nShMask);

        // Clean minimal calligraphic vertical nose-bridge & tip accent (at u = 0.5, v = 0.42)
        float nt1 = 0.0, nt2 = 0.0;
        float dBridge = sdQuadBezier(uv,
                                     vec2(0.500 - shDir * 0.003, 0.468),
                                     vec2(0.500 + shDir * 0.006, 0.424),
                                     vec2(0.500 - shDir * 0.002, 0.396), nt1);
        float noseInk = aaStroke(dBridge, mix(0.0008, 0.0034, sin(nt1 * PI)), pxUV) * 0.78;
        float dNostril = sdSegment(uv,
                                   vec2(0.500 - shDir * 0.018, 0.394),
                                   vec2(0.500 - shDir * 0.009, 0.392), nt2);
        noseInk = max(noseInk, aaStroke(dNostril, 0.0020, pxUV) * 0.52);
        albedo = mix(albedo, mix(skinBase * 0.38, INK, 0.80), noseInk);
        inkMask = max(inkMask, noseInk * 0.75);
    }

    // ------------------------------------------------------------------ 6. Expressive Mouth (v = 0.28)
    {
        const float MOUTH_CY = 0.275;
        float mw = mix(0.062, 0.155, mouthWidth);
        float mTrem = tremB * 0.0030;
        vec2 mp = vec2(uv.x - 0.5, uv.y - MOUTH_CY + mTrem);
        float mx = clamp(mp.x / mw, -1.0, 1.0);
        float mArch = max(0.0, 1.0 - mx * mx);

        float curveLift = mouthCurve * 0.036 * (mx * mx);
        float openH = mouthOpen * 0.084;

        float snarlArch = clamp(-mouthCurve, 0.0, 1.0) * mouthOpen * 0.018 * mArch;
        float yMouthTop = curveLift + (openH * 0.40 + snarlArch) * pow(mArch, 0.78) - 0.004 * exp(-mx * mx * 18.0);
        float yMouthBot = curveLift - (openH * 0.74) * pow(mArch, 0.72);

        if (mouthOpen > 0.05) {
            float openVis = smoothstep(0.05, 0.16, mouthOpen);
            float dMouthFill = max(abs(mp.x) - mw, max(mp.y - yMouthTop, yMouthBot - mp.y));
            float mFill = aaFill(dMouthFill, pxUV) * openVis;
            if (mFill > 0.001) {
                vec3 cavity = vec3(0.038, 0.008, 0.009);
                float teethBand = smoothstep(0.0, 0.005, yMouthTop - mp.y) *
                                  (1.0 - smoothstep(0.014, 0.022, yMouthTop - mp.y)) *
                                  smoothstep(0.95, 0.52, abs(mx));
                float lowerTeeth = smoothstep(0.0, 0.005, mp.y - yMouthBot) *
                                   (1.0 - smoothstep(0.011, 0.018, mp.y - yMouthBot)) *
                                   smoothstep(0.85, 0.45, abs(mx)) * clamp(-mouthCurve, 0.0, 1.0);
                float tongueMask = aaFill(length(vec2(mp.x / (mw * 0.75), (mp.y - (yMouthBot + 0.010)) / 0.026)) - 1.0, pxUV) *
                                   smoothstep(0.25, 0.65, mouthOpen);
                vec3 mCol = mix(cavity, vec3(0.22, 0.045, 0.042), tongueMask * 0.85);
                mCol = mix(mCol, vec3(0.88, 0.84, 0.78), clamp(teethBand + lowerTeeth * 0.85, 0.0, 1.0));
                albedo = mix(albedo, mCol, mFill);
                rough = mix(rough, 0.26, mFill);
                skinSSS = mix(skinSSS, 0.05, mFill);
            }
            float topStroke = aaStroke(abs(mp.y - yMouthTop), mix(0.0028, 0.0054, mArch), pxUV) * step(abs(mp.x), mw);
            float botStroke = aaStroke(abs(mp.y - yMouthBot), mix(0.0022, 0.0046, mArch), pxUV) * step(abs(mp.x), mw);
            float mInk = clamp(max(topStroke, botStroke), 0.0, 1.0);
            albedo = mix(albedo, INK, mInk);
            rough = mix(rough, 0.88, mInk);
            inkMask = max(inkMask, mInk);
        } else {
            float yLine = curveLift - 0.0030 * exp(-mx * mx * 16.0);
            float dLine = abs(mp.y - yLine);
            float lineW = mix(0.0020, 0.0052, mArch) * (1.0 - 0.22 * exp(-mx * mx * 24.0));
            float mInk = aaStroke(dLine, lineW, pxUV) * step(abs(mp.x), mw);
            albedo = mix(albedo, INK, mInk);
            rough = mix(rough, 0.88, mInk);
            inkMask = max(inkMask, mInk);
        }

        float lipShY = (mouthOpen > 0.05 ? yMouthBot : curveLift) - 0.022;
        float lipSh = exp(-pow(mp.x / (mw * 0.55), 2.0) - pow((mp.y - lipShY) / 0.010, 2.0));
        albedo *= (1.0 - 0.16 * lipSh);
    }

    // ------------------------------------------------------------------ 7. Upper-Face Dread Brow Shadow
    if (browShadow > 0.005) {
        // Cinematic anime shadow veil falling smoothly from the upper hairline down across brows & upper eyes
        float vSweep = smoothstep(0.42 - browShadow * 0.06, 0.78, uv.y) *
                       smoothstep(0.50, 0.28, xSym);
        float hatch = 0.88 + 0.12 * sin(uv.x * 240.0 + sin(uv.y * 20.0) * 1.5);
        float veil = clamp(vSweep * browShadow * 0.78, 0.0, 0.78);
        vec3 shadowTint = vec3(0.24, 0.25, 0.38) * mix(1.0, hatch, smoothstep(0.35, 0.95, browShadow));
        float eyePierce = eyeFill * 0.55;
        albedo *= mix(vec3(1.0), shadowTint, veil * (1.0 - eyePierce));
        ao *= mix(1.0, 0.48, veil);
        skinSSS *= mix(1.0, 0.30, veil);
    }

    // ------------------------------------------------------------------ 8. World Normal + Kuwahara Ink Edge Protection
    vec3 N = geomN;

    // Subtle ink-groove normal bevel along SDF ink strokes (derivatives computed unconditionally across 2x2 quad):
    // Automatically triggers post_tsushima.comp's normJump edge-protection (smoothstep(0.18, 0.52, 1-dot))
    // so 1-2px SDF eye/brow/mouth ink lines stay 100% razor-sharp while skin cheeks get painterly brushwork!
    vec2 ig = vec2(dFdx(inkMask), dFdy(inkMask));
    if (inkMask > 0.04) {
        float igLen = length(ig);
        vec2 dir = (igLen > 1e-4) ? (ig / igLen) : vec2(0.0, 1.0);
        vec3 bevelN = normalize(geomN * 0.72 + (T * dir.x + B * dir.y) * 0.69);
        N = normalize(mix(geomN, bevelN, smoothstep(0.04, 0.35, inkMask)));
    }

    // Motion vector for G-buffer
    vec2 vel = vec2(0.0);
    if (vCurClip.w > 1e-4 && vPrevClip.w > 0.05) {
        vec2 cur = vCurClip.xy / vCurClip.w;
        vec2 prev = vPrevClip.xy / vPrevClip.w;
        vel = (cur - prev) * 0.5;
        float vLen = length(vel);
        if (vLen > 0.25) vel *= 0.25 / vLen;
    }

    gAlbedo   = vec4(max(albedo, vec3(0.0)), clamp(ao, 0.0, 1.0));
    gNormal   = vec4(N, clamp(rough, 0.045, 1.0));
    gEmissive = vec4(max(emissive, vec3(0.0)), 0.0);
    // gMotion.w = -1.0 flags unified Tsushima character painterly shading + golden Fresnel rim in lighting.comp
    gMotion   = vec4(vel, clamp(skinSSS, 0.0, 1.0), -1.0);
}
