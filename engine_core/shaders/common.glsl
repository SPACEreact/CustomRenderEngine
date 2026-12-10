// Shared frame constants (std140). Must match FrameUBO in renderer.cpp bit-for-bit.
#define MAX_LIGHTS 32
#define MAX_VOLUMES 12
#define CSM_CASCADES 4
layout(set = 0, binding = 0, std140) uniform Frame {
    mat4 viewProj;
    mat4 prevViewProj;
    mat4 invViewProj;
    mat4 lightViewProj;
    vec4 camPos;       // xyz, time
    vec4 sunDir;       // xyz (towards sun), intensity (scaled by sunIntensityMul)
    vec4 sunColor;     // rgb, lightning flash
    vec4 skyZenith;    // rgb, cloudiness
    vec4 skyHorizon;   // rgb, rain
    vec4 fogColor;     // rgb, density (scaled by fogDensityMul)
    vec4 fogParams;    // height falloff, exposure (with exposureEv), bloom strength, bloom threshold
    vec4 screen;       // w, h, 1/w, 1/h
    vec4 oceanParams;  // patch size, enabled, foam (scaled), choppiness
    vec4 oceanDeep;    // rgb (tinted), amplitude
    vec4 oceanSSS;     // rgb (scaled), glintSharpness
    vec4 mbParams;     // strength, samples, enabled, dt
    ivec4 counts;      // point lights, frame index, volume count, flags
    vec4 lightPos[MAX_LIGHTS];    // xyz, radius
    vec4 lightColor[MAX_LIGHTS];  // rgb * intensity, beacon flag
    vec4 volA[MAX_VOLUMES];       // bounds min xyz, density
    vec4 volB[MAX_VOLUMES];       // bounds max xyz, kind (0 grid plume, 1 burst, 2 spray)
    vec4 volC[MAX_VOLUMES];       // albedo rgb, emission strength
    vec4 volD[MAX_VOLUMES];       // emission rgb, age since start
    vec4 volE[MAX_VOLUMES];       // seed, rise speed, -, -
    vec4 hdriParams;   // rotation (rad), intensity (scaled), iblMode (0=none,1=hdri,2=procSky), prefiltered mip count
    vec4 rimDir;       // xyz towards the storm-break rim light, intensity (0 = off, scaled)
    vec4 rimColor;     // rgb, RGBM range of the HDRI
    vec4 keyDir;       // xyz towards the shadow-casting light (rim when enabled, else sun), -
    mat4 csm[CSM_CASCADES]; // 4 cascaded shadow maps in 2x2 atlas
    vec4 csmSplits;         // far distance of cascades 0..3 (w = max shadow distance)
    vec4 csmParams;         // tiles per row (2), tile size (px), blend band, shadowSoftness
    vec4 csmTexelWorld;     // exact world size of 1 shadow texel per cascade 0..3
    vec4 wakeA[16];         // ships/piers on the water: position xz, heading xz (unit)
    vec4 wakeB[16];         // half length, half beam, speed (m/s; 0=stationary contact foam), -
    ivec4 wakeCount;        // ships, -, -, -
    vec4 postParams;        // vignette, grain, bloom levels, bloomKnee
    vec4 oceanWind;         // windDir.x, windDir.y, windSpeed, ssrStrength
    // ---- Reusable Look Preset parameters (from LookDesc / render_scene.json["look"])
    vec4 lookLight;         // contactShadowStrength, contactShadowLength, gtaoStrength, gtaoRadius
    vec4 lookAtmo;          // mieG, mieIntensity, godRaysStrength, godRaysDensity
    vec4 lookMat;           // microDetailStrength, microDetailScale, waterlineWetness, wetClearcoatStrength
    vec4 lookMat2;          // specularAaStrength, subsurfaceStrength, haloStrength, autoExposureWeight
    vec4 lookColorA;        // tonemapMode (0=aces,1=agx_punchy,2=agx), lutStrength, temperature, tint
    vec4 lookColorB;        // contrast, saturation, vibrance, halationStrength
    vec4 lookLift;          // lift.rgb, chromaticAberration
    vec4 lookGamma;         // gamma.rgb, sharpen
    vec4 lookGain;          // gain.rgb, 0
    vec4 lookShadowTint;    // shadowTint.rgb, 0
    vec4 lookHighTint;      // highlightTint.rgb, 0
    // ---- Module 1: offline sub-frame accumulation & temporal convergence
    vec4 subframeParams;    // x = subIdx, y = subCount, z = dofApertureR (m), w = focalDist (m)
    ivec4 sampleInfo;       // x = monotonic sampleIndex (frame*subCount + subIdx), y..w = reserved
    // ---- Module 3/6: SSGI + Vision3 Halation + Anamorphic Bloom
    vec4 cinemaParams;      // x = ssgiStrength, y = halationThreshold, z = anamorphicBloom, w = reserved
    // ---- Tsushima Module 1/4/5: Global Wind Field & Stylized Atmosphere/Post (+64 B)
    vec4 windParamsA;       // xyz = unit prevailing wind dir, w = base wind speed (m/s)
    vec4 windParamsB;       // x = gustSpeed (m/s), y = gustFreq (1/m), z = gustStrength, w = foliageSwayScale
    vec4 tsushimaStyle;     // x = renderStyle (0=default, 1=tsushima), y = painterlyStrength, z = godraySteps, w = fogMidDist
    vec4 tsushimaFog;       // rgb = distantSilhouetteColor, w = distantSilhouetteStrength
    // ---- Character Module 2: SDF Facial Emotion Engine (+256 B, up to 4 characters)
    // [slot][0]: (eye_open, squint_lower, pupil_scale, brow_height)
    // [slot][1]: (gaze_x, gaze_y, brow_tilt, brow_furrow)
    // [slot][2]: (mouth_curve, mouth_open, mouth_width, brow_shadow)
    // [slot][3]: (tear_level, blush_intensity, micro_tremor, anim_time)
    vec4 faceParams[4][4];
    // ---- Phase 2: 2.5D Far Parallax Matte Backdrop (+32 B)
    vec4 bgMatteParamsA;    // x = enabled (0/1), y = yawOffset (rad), z = pitchMin (rad), w = pitchMax (rad)
    vec4 bgMatteParamsB;    // x = intensity, y = fogBlend, z = horizontalSpanRad, w = reserved
    // ---- Stage A: NeuralSpecOcean Coastal Shoreline & Bio-Optical Attenuation (+80 B, strictly opt-in)
    vec4 coastalParamsA;    // x = enabled (0/1), y = seaLevel (m), z = foamBoost, w = depthScale
    vec4 coastalParamsB;    // x = minX (m), y = minZ (m), z = invSpanX (1/m), w = invSpanZ (1/m)
    vec4 coastalAbsorption; // rgb = Pope-Fry/Morel RGB absorption (m^-1), w = clarity
    vec4 coastalScatter;    // rgb = shallow aquamarine-emerald scatter color, w = shoreSign (+1 = +Z, -1 = -Z)
    vec4 coastalSeabed;     // rgb = sandy/rocky seabed base albedo, w = waveAmplitude
    // ---- Overdrive Modules (Radiance Cascades + 4K PCSS + 3D Froxels + Volumetric Clouds + Paint) (+96 B)
    vec4 rcParamsA;         // x = rcEnabled (0/1), y = rcStrength, z = cascades, w = bounceFeedback
    vec4 rcVolMin;          // xyz = world volume min, w = pcssEnabled (0/1)
    vec4 rcVolMax;          // xyz = world volume max, w = paintMode (0=off, 1=gouache, 2=impasto)
    vec4 froxelParams;      // x = froxelEnabled (0/1), y = maxDist (m), z = gridZ, w = nearPlane (m)
    vec4 cloudParamsA;      // x = cloudsEnabled (0/1), y = coverage [0..1], z = baseAlt (m), w = topAlt (m)
    vec4 cloudParamsB;      // x = steps, y = density, z = silverLining, w = shadowStrength
} F;

const float PI = 3.14159265359;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float hash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}
float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}
// Temporal-converging IGN seeded by monotonic sampleIndex using Martin Roberts' R2 sequence
float ignT(vec2 p) {
    float s = float(F.sampleInfo.x & 4095);
    return ign(p + fract(s * vec2(0.75487767, 0.56984029)) * 64.0);
}
float vnoise3(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash13(i), hash13(i + vec3(1, 0, 0)), f.x), mix(hash13(i + vec3(0, 1, 0)), hash13(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash13(i + vec3(0, 0, 1)), hash13(i + vec3(1, 0, 1)), f.x), mix(hash13(i + vec3(0, 1, 1)), hash13(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float fbm3(vec3 p) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 5; ++i) { s += a * vnoise3(p); p = p * 2.03 + vec3(1.7, 9.2, 3.1); a *= 0.5; }
    return s;
}

// Henyey-Greenstein scattering phase function (normalized so integral over sphere = 1).
float hgPhase(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5));
}

// Module 2: Dual-lobe Henyey-Greenstein phase (strong backlit silver-lining rim g=+0.75 + backscatter g=-0.20)
float dualHG(float cosTheta) {
    return mix(hgPhase(cosTheta, 0.75), hgPhase(cosTheta, -0.20), 0.25);
}

// Module 2: 2-octave Beer-Lambert multi-scattering transmittance (Wrenninge / Frostbite approximation)
float beerLambert2Oct(float tau) {
    return exp(-tau) + 0.25 * exp(-tau * 0.25);
}

// Module 2: Physically-based Kelvin blackbody emission in linear Rec.709 HDR radiance:
//   5500-6500K -> blinding white-yellow ignition core
//   2500K      -> intense pyrotechnic golden-orange
//   1100K      -> deep glowing crimson ember
//   <800K      -> smooth fade to 0.0 (dark carbonaceous soot)
vec3 blackbodyKelvin(float T) {
    if (T <= 760.0) return vec3(0.0);
    float t = clamp(T, 800.0, 7000.0) * 0.01;
    float r = (t <= 66.0) ? 1.0 : clamp(1.292936 * pow(t - 60.0, -0.13320476), 0.0, 1.0);
    float g = (t <= 66.0) ? clamp(0.39008158 * log(max(t, 1.0)) - 0.63184144, 0.0, 1.0)
                          : clamp(1.129891 * pow(t - 60.0, -0.07551485), 0.0, 1.0);
    float b = (t >= 66.0) ? 1.0
                          : ((t <= 19.0) ? 0.0 : clamp(0.54320679 * log(max(t - 10.0, 1.0)) - 1.19625408, 0.0, 1.0));
    vec3 lin = pow(vec3(r, g, b), vec3(2.2));
    float u = clamp((T - 780.0) / 5720.0, 0.0, 1.2);
    float rad = smoothstep(760.0, 980.0, T) * (0.75 + 22.0 * pow(u, 1.65) + 36.0 * pow(u, 3.0));
    return lin * rad;
}

// Module 2: Fast divergence-free 3D curl noise (tetrahedral finite difference, 4 samples)
vec3 potential3(vec3 p) {
    return vec3(
        vnoise3(p),
        vnoise3(p + vec3(31.7, 17.3, 11.9)),
        vnoise3(p + vec3(59.1, 43.7, 23.3))
    );
}
vec3 curlNoise3(vec3 p) {
    const float e = 0.12;
    const vec3 k0 = vec3( 1.0, -1.0, -1.0);
    const vec3 k1 = vec3(-1.0, -1.0,  1.0);
    const vec3 k2 = vec3(-1.0,  1.0, -1.0);
    const vec3 k3 = vec3( 1.0,  1.0,  1.0);
    vec3 f0 = potential3(p + k0 * e);
    vec3 f1 = potential3(p + k1 * e);
    vec3 f2 = potential3(p + k2 * e);
    vec3 f3 = potential3(p + k3 * e);
    // Analytical tetrahedral Jacobian gradients for divergence-free curl = (dFz/dy - dFy/dz, dFx/dz - dFz/dx, dFy/dx - dFx/dy)
    vec3 dFx = (k0 * f0.x + k1 * f1.x + k2 * f2.x + k3 * f3.x) / (4.0 * e);
    vec3 dFy = (k0 * f0.y + k1 * f1.y + k2 * f2.y + k3 * f3.y) / (4.0 * e);
    vec3 dFz = (k0 * f0.z + k1 * f1.z + k2 * f2.z + k3 * f3.z) / (4.0 * e);
    return vec3(dFz.y - dFy.z, dFx.z - dFz.x, dFy.x - dFx.y);
}

// Upgraded procedural atmospheric sky: Rayleigh horizon-to-zenith gradient, Mie solar aura,
// 2-layer domain-warped clouds with directional sun-side silver lining & lightning illumination.
vec3 skyColor(vec3 dir, bool withSun) {
    vec3 d = normalize(dir);
    float y = clamp(d.y, -0.25, 1.0);
    vec3 sunD = normalize(F.sunDir.xyz);
    float mu = max(dot(d, sunD), 0.0);

    // Smooth atmospheric zenith-horizon blend with subtle Mie forward horizon glow
    float hGrad = pow(clamp(y, 0.0, 1.0), 0.45);
    vec3 col = mix(F.skyHorizon.rgb, F.skyZenith.rgb, hGrad);
    float horizonBand = exp(-abs(d.y) * 9.0);
    col += F.sunColor.rgb * F.sunDir.w * (0.04 * pow(mu, 4.0) + 0.08 * pow(mu, 20.0)) * (0.35 + 0.65 * horizonBand);

    float cloudiness = F.skyZenith.w;
    float t = F.camPos.w;
    if (d.y > 0.002) {
        vec2 uv = d.xz / (d.y + 0.11);
        vec2 wind = F.oceanWind.xy * 0.028 * t;
        // Domain-warped billows for organic storm decks
        vec2 warp = vec2(fbm3(vec3(uv * 0.55 + wind * 0.5, t * 0.01)),
                         fbm3(vec3(uv * 0.55 + vec2(5.2, 1.3) + wind * 0.5, t * 0.01)));
        vec3 cp = vec3(uv * 1.15 + (warp - 0.5) * 0.85 + wind, t * 0.02);
        float c = fbm3(cp);
        // Second offset sample toward sun for directional cloud self-shadowing & silver lining
        vec2 sunOff = sunD.xz / (max(sunD.y, 0.12) + 0.25) * 0.28;
        float cSun = fbm3(vec3(cp.xy + sunOff, cp.z));
        float cov = smoothstep(1.0 - cloudiness, 1.0 - cloudiness + 0.36, c);

        float thickness = clamp((c - (1.0 - cloudiness)) * 2.2, 0.0, 1.0);
        float litSide = clamp(1.0 - (cSun - c) * 2.8 - thickness * 0.45, 0.08, 1.0);
        float silverLining = pow(mu, 6.0) * (1.0 - thickness * 0.7) * smoothstep(0.05, 0.5, cov);

        vec3 shadowCol = mix(F.skyZenith.rgb * 0.42, F.skyHorizon.rgb * 0.38, 0.35);
        vec3 litCol = mix(F.skyHorizon.rgb * 0.85, F.skyHorizon.rgb + F.sunColor.rgb * F.sunDir.w * 0.35, 0.55);
        vec3 cloudCol = mix(shadowCol, litCol, litSide);
        cloudCol += F.sunColor.rgb * F.sunDir.w * silverLining * 0.65;

        float flash = F.sunColor.w;
        cloudCol += vec3(0.55, 0.62, 0.85) * flash * (0.25 + 0.75 * c);
        float horizonFade = smoothstep(0.0, 0.10, d.y);
        col = mix(col, cloudCol, cov * horizonFade);

        if (withSun) {
            float disc = pow(mu, 1100.0) * 32.0 + pow(mu, 28.0) * 0.22;
            col += F.sunColor.rgb * F.sunDir.w * disc * (1.0 - cov * 0.88);
        }
    } else if (d.y < 0.0) {
        // Darkened sea/ground lower hemisphere bounce for procedural IBL baking
        vec3 bounce = F.oceanParams.y > 0.5 ? F.oceanDeep.rgb * 2.2 : F.fogColor.rgb * 0.22;
        col = mix(F.skyHorizon.rgb * 0.55, bounce, smoothstep(0.0, -0.35, d.y));
    }
    col += vec3(0.45, 0.52, 0.75) * F.sunColor.w * 0.22;
    return max(col, vec3(0.0));
}

// Exponential height fog along a view ray (camera at ro, ray dir rd, length dist).
// (1 - e^-x) / x, stable through x = 0 and for negative x
float fogIntegralG(float x) {
    if (abs(x) < 1e-3) return 1.0 - 0.5 * x + x * x / 6.0;
    return (1.0 - exp(-x)) / x;
}

vec3 applyFog(vec3 col, vec3 ro, vec3 rd, float dist) {
    float dens = F.fogColor.w, k = F.fogParams.x;
    float fogAmt = dens * exp(-k * max(ro.y, 0.0)) * dist * fogIntegralG(k * rd.y * dist);
    fogAmt = 1.0 - exp(-max(fogAmt, 0.0));

    // Directional Mie forward scattering from BOTH sun and storm-break rim key light
    float g = clamp(F.lookAtmo.x, -0.9, 0.94);
    float mieScale = F.lookAtmo.y;
    vec3 sunIn = F.sunColor.rgb * F.sunDir.w * hgPhase(dot(rd, normalize(F.sunDir.xyz)), g) * 0.22;
    vec3 rimIn = vec3(0.0);
    if (F.rimDir.w > 0.0) {
        rimIn = F.rimColor.rgb * F.rimDir.w * hgPhase(dot(rd, normalize(F.rimDir.xyz)), g) * 0.18;
    }
    // Subtle altitude gradient in fog color so upper masts/rigging keep aerial contrast
    vec3 baseFog = mix(F.fogColor.rgb, mix(F.fogColor.rgb, F.skyZenith.rgb, 0.35), clamp(rd.y * 2.0, 0.0, 1.0));
    vec3 fc = baseFog + (sunIn + rimIn) * mieScale + vec3(0.4, 0.45, 0.6) * F.sunColor.w * 0.28;

    // Tsushima Module 4: Strict 3-plane atmospheric separation (crisp foreground -> sunlit midground valley mist
    // -> cool slate-indigo distant ridge silhouette wash; preserves luminous sky/clouds above horizon)
    if (F.tsushimaStyle.x > 0.5) {
        float fgFactor = mix(0.15, 1.0, smoothstep(4.0, 24.0, dist));
        float midFogAmt = 1.0 - exp(-max(dens * exp(-k * max(ro.y, 0.0)) * dist * fogIntegralG(k * rd.y * dist) * fgFactor, 0.0));
        vec3 warmMistCol = fc + (sunIn + rimIn) * (mieScale * 0.35);
        vec3 midCol = mix(col, warmMistCol, midFogAmt * 0.82);

        float silStr = clamp(F.tsushimaFog.w, 0.0, 1.0);
        if (silStr > 0.001) {
            float midDist = max(F.tsushimaStyle.w, 25.0);
            float farW = smoothstep(midDist * 0.72, midDist * 2.65, dist) * silStr;
            float isGeom = 1.0 - smoothstep(1000.0, 1800.0, dist);
            float elevFade = 1.0 - smoothstep(0.04, 0.36, rd.y);
            // Distant geometry pulls strongly into cool slate-indigo silhouette wash; sky gets only soft horizon band
            float geomSil = clamp(farW * (0.68 + 0.32 * elevFade), 0.0, 0.92);
            float skyHorizonSil = exp(-max(rd.y, 0.0) * 14.0) * silStr * 0.42;
            float silAmt = mix(skyHorizonSil, geomSil, isGeom);
            vec3 silCol = F.tsushimaFog.rgb + (sunIn + rimIn) * (mieScale * 0.20);
            return mix(midCol, silCol, silAmt);
        }
        return midCol;
    }

    return mix(col, fc, fogAmt);
}
