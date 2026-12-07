// Shared NeuralSpecOcean-derived coastal bathymetry, cnoidal-Stokes shoaling/breaking/swash driver,
// and Sigg-Hadwiger C^2 cubic B-spline swash-state reconstruction.
// MIT License attribution: bgbg108555 / NeuralSpecOcean (see assets/attribution_log.txt).
#ifndef COASTAL_COMMON_GLSL
#define COASTAL_COMMON_GLSL

vec2 coastalHash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

// Smooth 32-bit C^2 quintic value noise (replaces 8-bit detail texture with zero extra VRAM)
float coastalNoise(vec2 x) {
    vec2 i = floor(x);
    vec2 f = fract(x);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = coastalHash22(i).x;
    float b = coastalHash22(i + vec2(1.0, 0.0)).x;
    float c = coastalHash22(i + vec2(0.0, 1.0)).x;
    float d = coastalHash22(i + vec2(1.0, 1.0)).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

vec2 coastalWorldToUV(vec2 p) {
    return (p - F.coastalParamsB.xy) * F.coastalParamsB.zw;
}

float coastalDomainFade(vec2 uv) {
    return smoothstep(0.0, 0.045, uv.x) * (1.0 - smoothstep(0.955, 1.0, uv.x)) *
           smoothstep(0.0, 0.060, uv.y) * (1.0 - smoothstep(0.940, 1.0, uv.y));
}

// Samples unified 512x256 RGBA16F bathymetry map:
//   R = bed elevation relative to seaLevel (m, <0 underwater, >0 dry beach)
//   G = 2D Eikonal refracted wave travel time tau(x,z) (s)
//   B = smooth rock obstacle proximity (0..1)
//   A = leeward rock V-wake & lateral shear field (0..1)
vec4 sampleCoastalBathy(sampler2D bathyTex, vec2 p) {
    vec2 uv = coastalWorldToUV(p);
    float inside = coastalDomainFade(uv);
    if (inside <= 1e-4) return vec4(-16.0, 0.0, 0.0, 0.0);
    vec4 s = textureLod(bathyTex, clamp(uv, vec2(0.001), vec2(0.999)), 0.0);
    return vec4(mix(-16.0, s.r, inside), s.g * inside, s.b * inside, s.a * inside);
}

// Nonlinear cnoidal-Stokes shoaling waveform + asymmetric long-tail roller lip
vec2 coastalSkewedBreaker(float phase, float skew) {
    float warped = phase + skew * sin(phase) + 0.34 * skew * skew * sin(2.0 * phase);
    float s = sin(warped);
    float cnoidalSharp = 0.33 * skew * (s * s - 0.5) + 0.12 * skew * skew * (s * s * s - 0.75 * s);
    float elev = s + cnoidalSharp;
    float uCyc = fract(warped / 6.2831853);
    float frontRamp = smoothstep(0.03, 0.22, uCyc);
    float wakeTail  = pow(1.0 - smoothstep(0.21, 0.84, uCyc), 1.75);
    float crestLip  = frontRamp * wakeTail * (0.45 + 0.55 * smoothstep(-0.18, 0.58, elev));
    return vec2(elev, crestLip);
}

// C^1-periodic swash run-up bore pulse + gravity backwash velocity
vec2 coastalSwashEnvelope(float ph) {
    float u = fract((ph - 0.16) / 6.2831853);
    float rise = smoothstep(0.0, 0.19, u);
    float drain = pow(1.0 - smoothstep(0.17, 0.99, u), 1.58);
    float level = rise * drain;
    float upPulse = smoothstep(0.0, 0.055, u) * (1.0 - smoothstep(0.065, 0.215, u));
    float backPulse = smoothstep(0.20, 0.52, u) * (1.0 - smoothstep(0.76, 1.0, u));
    return vec2(level, 2.65 * upPulse - 1.28 * backPulse);
}

// Evaluates short-crested directional coastal shoaling, Miche-McCowan breaking, swash run-up & cross-shore velocity.
// Returns vec4(etaRelSeaLevel, breakerCrestLip, swashEdgeLip, crossShoreVelSigned).
vec4 evaluateCoastalHydro(sampler2D bathyTex, vec2 p, float t, float ampScale, float shoreSign) {
    vec2 uv = coastalWorldToUV(p);
    float inside = coastalDomainFade(uv);
    if (inside <= 1e-4) return vec4(0.0);

    vec4 bathy = textureLod(bathyTex, clamp(uv, vec2(0.001), vec2(0.999)), 0.0);
    float bed = bathy.r;
    float tau = bathy.g;
    float rockProx = bathy.b;
    float rockWake = bathy.a;
    float d0 = max(0.0, -bed);

    float coastZone = smoothstep(-7.5, -2.0, bed) * inside;
    if (coastZone <= 1e-4) return vec4(0.0);

    float amp = clamp(ampScale / 0.65, 0.25, 2.2);
    float shoalGain = clamp(pow(1.98 / max(d0, 0.24), 0.28), 1.0, 1.90);
    float depthLimit = clamp(d0 / 0.42, 0.0, 1.0);
    float skew = mix(0.24, 0.88, 1.0 - smoothstep(0.16, 2.45, d0));
    float refractOblique = mix(0.42, 1.0, smoothstep(0.08, 2.20, d0));

    // Dalrymple quasi-steady rip-current channels break up uniform line-breaking
    float ripField = 0.52 * sin(p.x * 0.078 + 0.045 * t + 0.9) + 0.48 * cos(p.x * 0.145 - 0.038 * t - 0.6);
    float ripChannel = smoothstep(0.38, 0.88, ripField);

    // 3 short-crested crossing cnoidal-Stokes wave packets
    float tWave = t + 3.05;
    float w1a = 6.2831853 / 7.10;
    float w1b = 6.2831853 / 6.55;
    float w2  = 6.2831853 / 4.75;
    float bend1 = 0.75 * sin(p.x * 0.031 + 0.5) + 0.42 * cos(p.x * 0.074 - 0.3)
                + 0.28 * sin(p.x * 0.165 + 1.1) + 0.18 * cos(p.x * 0.39 - 0.35 * t)
                + 0.11 * sin(p.x * 0.82 + p.y * 0.12 + 0.55 * t);
    float bend2 = 0.62 * cos(p.x * 0.089 - 1.2) + 0.34 * sin(p.x * 0.195 + 0.7);
    float ph1a = w1a * (tWave - tau) + 0.058 * refractOblique * p.x + bend1;
    float ph1b = w1b * (tWave - tau * 0.985) - 0.068 * refractOblique * p.x - bend1 * 0.65 + 1.35;
    float ph2  = w2  * (tWave - tau * 1.045) + 0.094 * refractOblique * p.x + bend2;

    float pktEnv1a = clamp(0.68 + 0.34 * sin(0.21 * tWave - 0.16 * tau + p.x * 0.046 + 0.85)
                         + 0.22 * cos(0.13 * tWave - 0.11 * tau - p.x * 0.082), 0.22, 1.30);
    float pktEnv1b = clamp(0.60 + 0.36 * cos(0.25 * tWave - 0.18 * tau - p.x * 0.058 + 1.55)
                         + 0.20 * sin(0.16 * tWave - 0.09 * tau + p.x * 0.095), 0.18, 1.24);
    float pktEnv2  = clamp(0.56 + 0.44 * sin(0.29 * tWave - 0.21 * tau - p.x * 0.072 - 0.8), 0.15, 1.18);

    vec2 bw1a = coastalSkewedBreaker(ph1a, skew);
    vec2 bw1b = coastalSkewedBreaker(ph1b, skew * 0.94);
    vec2 bw2  = coastalSkewedBreaker(ph2,  skew * 0.88);

    float chopFade = smoothstep(0.14, 1.05, d0);
    float chopTriad = (0.46 * sin((6.2831853 / 3.45) * (t - tau * 1.06) + 0.145 * p.x + 0.45 * sin(p.y * 0.18))
                     + 0.36 * sin((6.2831853 / 2.85) * (t - tau * 1.09) - 0.185 * p.x + 0.38 * cos(p.x * 0.22 + p.y * 0.14))
                     + 0.18 * sin((6.2831853 / 2.30) * t + dot(p, vec2(0.24, -0.31)) + 1.7)) * chopFade;

    float surfElev = ((0.245 * pktEnv1a * bw1a.x + 0.175 * pktEnv1b * bw1b.x + 0.145 * pktEnv2 * bw2.x) * shoalGain * depthLimit
                    + 0.052 * chopTriad) * amp * (1.0 - 0.26 * rockWake) * (1.0 - 0.18 * ripChannel);
    float surfEta = max(surfElev, -0.44 * d0);

    // Irregular multi-cusp beach swash sheet (Guza & Inman edge waves)
    float cusp1 = 0.52 * sin(p.x * 0.125 + 0.6) + 0.31 * sin(p.x * 0.26 - 1.1) + 0.18 * cos(p.x * 0.44 + 0.3);
    float cusp2 = 0.46 * cos(p.x * 0.155 - 0.8) + 0.28 * sin(p.x * 0.31 + 1.5);
    float lobeReach = 1.0 + 0.16 * sin(p.x * 0.125 + 0.6) + 0.10 * cos(p.x * 0.26 - 1.05) - 0.14 * ripChannel;
    float rockShadow = 1.0 - 0.30 * rockWake;

    vec2 sw1a = coastalSwashEnvelope(ph1a + cusp1);
    vec2 sw1b = coastalSwashEnvelope(ph1b - cusp1 * 0.7);
    vec2 sw2  = coastalSwashEnvelope(ph2 + cusp2);
    float swLevel = 0.235 * sw1a.x * pktEnv1a + 0.165 * sw1b.x * pktEnv1b + 0.135 * sw2.x * pktEnv2;
    float runupLevel = (-0.028 + swLevel * 0.96 * lobeReach * rockShadow) * amp;

    float rawSwashDepth = runupLevel - bed;
    float uSwash = 0.48 * sw1a.y + 0.32 * sw1b.y + 0.20 * sw2.y;
    float uprushPos = clamp(uSwash, 0.0, 2.4);
    float uprushRatio = smoothstep(-0.38, 0.36, uSwash);
    float beachFade = smoothstep(-0.24, 0.02, bed);
    float slopeSheetFactor = mix(1.0, mix(0.54, 1.0, uprushRatio), beachFade);
    float posBlend = smoothstep(-0.055, 0.075, rawSwashDepth);
    float shapedSwashDepth = rawSwashDepth * mix(1.0, slopeSheetFactor, posBlend);
    float boreNose = 0.026 * amp * uprushPos * smoothstep(-0.025, 0.085, rawSwashDepth) * (1.0 - smoothstep(0.09, 0.42, rawSwashDepth));
    float swashEta = bed + shapedSwashDepth + boreNose;

    float landBlend = smoothstep(-0.68, 0.04, bed);
    float combinedEta = mix(surfEta, swashEta, landBlend);
    if (bed < -0.035) {
        combinedEta = max(combinedEta, bed + 0.028 * (1.0 - smoothstep(-0.14, -0.035, bed)));
    }

    // Dynamic windward hydraulic wave run-up collar around coastal boulders
    float waveCrest = max(0.0, 0.58 * bw1a.x * pktEnv1a + 0.44 * bw1b.x * pktEnv1b + 0.36 * bw2.x * pktEnv2);
    float rockSurgePulse = 0.26 + 0.74 * waveCrest * waveCrest;
    float wetHere = smoothstep(0.02, 0.22, combinedEta - bed);
    float dynamicRockRunup = rockProx * (0.34 * amp * rockSurgePulse) * smoothstep(-4.20, -2.20, bed) * (1.0 - smoothstep(0.24, 0.68, bed));
    combinedEta += dynamicRockRunup * wetHere;

    // Miche-McCowan wave-breaking criterion + crescentic spilling-lobe modulation
    float dEffBreak = max(0.26, d0 + 0.35 * max(0.0, surfElev));
    float localWaveH = max(0.0, surfElev * 2.15) + 0.14 * amp * (pktEnv1a * max(0.0, bw1a.y) + pktEnv1b * max(0.0, bw1b.y));
    float energySteepGate = smoothstep(0.32, 1.08, localWaveH / (0.64 * dEffBreak));

    float crestFocus = max(0.0, pktEnv1a * bw1a.y * 0.76 + pktEnv1b * bw1b.y * 0.62 + pktEnv2 * bw2.y * 0.56);
    float packetSuperpos = clamp((pktEnv1a * 0.55 + pktEnv1b * 0.45) * (1.0 - 0.58 * ripChannel), 0.0, 1.35);
    float dWarp = d0 * max(0.0, 1.0 + 0.32 * sin(p.x * 0.19 + 0.38 * t) + 0.24 * cos(p.x * 0.49 - 0.52 * t) + 0.16 * sin(p.x * 1.08 + p.y * 0.26));
    float surfOuterD = mix(0.42, 1.48, smoothstep(0.34, 1.12, packetSuperpos));
    float surfZoneBreak = smoothstep(0.03, 0.24, dWarp) * (1.0 - smoothstep(surfOuterD * 0.42, surfOuterD * 1.35, dWarp));
    float crescentMod = clamp(0.76 + 0.28 * sin(p.x * 0.15 + 0.44 * t) + 0.22 * cos(p.x * 0.36 - 0.62 * t) + 0.16 * sin(p.x * 0.83 + 0.85 * t), 0.24, 1.32);
    float rollerDrive = crestFocus * crescentMod * surfZoneBreak * (0.42 + 0.78 * energySteepGate) * (0.72 + 0.58 * packetSuperpos);
    float breakerLip = clamp(smoothstep(0.03, 0.78, rollerDrive) * (0.28 + 0.72 * crestFocus) * (0.65 + 0.55 * energySteepGate) * amp * 1.72 * (1.0 - 0.52 * ripChannel), 0.0, 1.35);

    // Lobe-scalloped shallow swash edge lip
    float localDepth = combinedEta - bed;
    float swashTongueWarp = 0.055 * sin(p.x * 0.38 + p.y * 0.18 + 0.65 * t)
                          + 0.038 * cos(p.x * 0.94 - p.y * 0.31 - 0.92 * t)
                          + 0.024 * sin(p.x * 2.05 + p.y * 0.62 + 0.4 * t);
    float warpedSwashD = localDepth + swashTongueWarp * smoothstep(0.0, 0.08, localDepth);
    float swashBand = smoothstep(-0.95, -0.18, bed) * (1.0 - smoothstep(0.42, 0.85, bed));
    float swashKinetic = smoothstep(0.02, 0.95, uprushPos * uprushPos * (0.45 + 0.55 * packetSuperpos));
    float cuspPockets = clamp(0.54 + 0.34 * sin(p.x * 0.27 - 0.35 * t + 1.2) + 0.24 * cos(p.x * 0.68 + 0.48 * t), 0.12, 1.15);
    float swashEdge = smoothstep(0.002, 0.065, warpedSwashD) * pow(1.0 - smoothstep(0.035, 0.52, warpedSwashD), 1.85)
                    * swashBand * swashKinetic * cuspPockets * 0.82;

    float uSurf = (1.32 * bw1a.x * pktEnv1a + 0.96 * bw1b.x * pktEnv1b + 0.82 * bw2.x * pktEnv2 - 0.38 * ripChannel)
                * smoothstep(0.02, 0.42, d0);
    float crossVel = mix(uSurf, uSwash, landBlend) * shoreSign;

    return vec4(combinedEta * coastZone, breakerLip * coastZone, swashEdge * coastZone, crossVel * coastZone);
}

// Sigg & Hadwiger (2005) 4-tap hardware-bilinear C^2 cubic B-spline reconstruction of 512x256 swashStateMap
vec4 sampleSwashStateBicubic(sampler2D swashTex, vec2 p) {
    vec2 uv = coastalWorldToUV(p);
    float inside = coastalDomainFade(uv);
    if (inside <= 1e-4) return vec4(0.0);
    const vec2 texSize = vec2(512.0, 256.0);
    const vec2 invTex = 1.0 / texSize;
    vec2 clampedUv = clamp(uv, invTex * 0.5, vec2(1.0) - invTex * 0.5);
    vec2 tc = clampedUv * texSize - 0.5;
    vec2 base = floor(tc);
    vec2 f = tc - base;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 omf = 1.0 - f;
    vec2 w0 = (omf * omf * omf) * (1.0 / 6.0);
    vec2 w1 = (3.0 * f3 - 6.0 * f2 + 4.0) * (1.0 / 6.0);
    vec2 w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) * (1.0 / 6.0);
    vec2 w3 = f3 * (1.0 / 6.0);
    vec2 g0 = w0 + w1;
    vec2 g1 = w2 + w3;
    vec2 h0 = clamp((base - 0.5 + w1 / max(g0, vec2(1e-5))) * invTex, invTex * 0.5, vec2(1.0) - invTex * 0.5);
    vec2 h1 = clamp((base + 1.5 + w3 / max(g1, vec2(1e-5))) * invTex, invTex * 0.5, vec2(1.0) - invTex * 0.5);
    vec4 s00 = textureLod(swashTex, vec2(h0.x, h0.y), 0.0);
    vec4 s10 = textureLod(swashTex, vec2(h1.x, h0.y), 0.0);
    vec4 s01 = textureLod(swashTex, vec2(h0.x, h1.y), 0.0);
    vec4 s11 = textureLod(swashTex, vec2(h1.x, h1.y), 0.0);
    vec4 bicubic = (s00 * g0.x + s10 * g1.x) * g0.y + (s01 * g0.x + s11 * g1.x) * g1.y;
    return clamp(bicubic, vec4(0.0), vec4(1.0)) * inside;
}

// Subtractive fractal percolation erosion for lacy foam tendrils
float coastalErodePercolation(float density, float signal, float feather) {
    float d = clamp(density, 0.0, 1.0);
    float thresh = mix(1.05, 0.10, pow(d, 0.79));
    return smoothstep(thresh - feather, thresh + feather, signal) * smoothstep(0.015, 0.22, d);
}

#endif
