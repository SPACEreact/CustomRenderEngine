// Shared frame constants (std140). Must match FrameUBO in renderer.cpp.
#define MAX_LIGHTS 32
#define MAX_VOLUMES 12
layout(set = 0, binding = 0, std140) uniform Frame {
    mat4 viewProj;
    mat4 prevViewProj;
    mat4 invViewProj;
    mat4 lightViewProj;
    vec4 camPos;       // xyz, time
    vec4 sunDir;       // xyz (towards sun), intensity
    vec4 sunColor;     // rgb, lightning flash
    vec4 skyZenith;    // rgb, cloudiness
    vec4 skyHorizon;   // rgb, rain
    vec4 fogColor;     // rgb, density
    vec4 fogParams;    // height falloff, exposure, bloom strength, bloom threshold
    vec4 screen;       // w, h, 1/w, 1/h
    vec4 oceanParams;  // patch size, enabled, foam, choppiness
    vec4 oceanDeep;    // rgb, amplitude
    vec4 oceanSSS;     // rgb, unused
    vec4 mbParams;     // strength, samples, enabled, dt
    ivec4 counts;      // point lights, frame index, volume count, -
    vec4 lightPos[MAX_LIGHTS];    // xyz, radius
    vec4 lightColor[MAX_LIGHTS];  // rgb * intensity, beacon flag
    vec4 volA[MAX_VOLUMES];       // bounds min xyz, density
    vec4 volB[MAX_VOLUMES];       // bounds max xyz, kind (0 grid plume, 1 burst, 2 spray)
    vec4 volC[MAX_VOLUMES];       // albedo rgb, emission strength
    vec4 volD[MAX_VOLUMES];       // emission rgb, age since start
    vec4 volE[MAX_VOLUMES];       // seed, rise speed, -, -
    vec4 hdriParams;   // rotation (rad), intensity, enabled, prefiltered mip count
    vec4 rimDir;       // xyz towards the storm-break rim light, intensity (0 = off)
    vec4 rimColor;     // rgb, RGBM range of the HDRI
    vec4 keyDir;       // xyz towards the shadow-casting light (rim when enabled, else sun), -
    mat4 csm[3];       // cascaded shadow maps: light view-projection per cascade
    vec4 csmSplits;    // far distance of cascades 0..2, max shadow distance
    vec4 csmParams;    // tiles per row, tile size (px), blend band, -
    vec4 wakeA[16];    // ships on the water: position xz, heading xz (unit)
    vec4 wakeB[16];    // half length, half beam, speed (m/s), -
    ivec4 wakeCount;   // ships, -, -, -
    vec4 postParams;   // vignette, grain, bloom levels, -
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

// Procedural sky: gradient, storm clouds lit by lightning, sun / moon disc.
vec3 skyColor(vec3 dir, bool withSun) {
    float y = clamp(dir.y, -0.2, 1.0);
    vec3 col = mix(F.skyHorizon.rgb, F.skyZenith.rgb, pow(clamp(y, 0.0, 1.0), 0.5));
    float cloudiness = F.skyZenith.w;
    float t = F.camPos.w;
    if (dir.y > 0.0) {
        vec2 uv = dir.xz / (dir.y + 0.08);
        float c = fbm3(vec3(uv * 1.3 + vec2(t * 0.04, t * 0.015), t * 0.03));
        float cov = smoothstep(1.0 - cloudiness, 1.0 - cloudiness + 0.35, c);
        vec3 cloudCol = mix(F.skyHorizon.rgb, F.skyZenith.rgb, 0.4) * 0.65;
        float flash = F.sunColor.w;
        cloudCol += vec3(0.55, 0.6, 0.8) * flash * (0.3 + 0.7 * c);
        col = mix(col, cloudCol, cov * smoothstep(0.0, 0.08, dir.y));
        if (withSun) {
            float sd = max(dot(dir, normalize(F.sunDir.xyz)), 0.0);
            col += F.sunColor.rgb * F.sunDir.w * (pow(sd, 900.0) * 30.0 + pow(sd, 12.0) * 0.15) * (1.0 - cov * 0.85);
        }
    }
    col += vec3(0.5, 0.55, 0.75) * F.sunColor.w * 0.25;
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
    // exact integral of dens * exp(-k * y) along the ray; continuous across rd.y = 0
    float fogAmt = dens * exp(-k * max(ro.y, 0.0)) * dist * fogIntegralG(k * rd.y * dist);
    fogAmt = 1.0 - exp(-max(fogAmt, 0.0));
    float sunAmt = pow(max(dot(rd, normalize(F.sunDir.xyz)), 0.0), 8.0);
    vec3 fc = F.fogColor.rgb + F.sunColor.rgb * F.sunDir.w * sunAmt * 0.08 + vec3(0.4, 0.45, 0.6) * F.sunColor.w * 0.3;
    return mix(col, fc, fogAmt);
}
