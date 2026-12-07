// Tsushima Module 1: Shared Global 3D Wind Vector Field Library.
// Included immediately after "common.glsl" by vertex (gbuffer, shadow, grass), fragment (grass),
// and compute (grass_cull, foliage_particles, volumetric_godrays) shaders.
// Combines a uniform prevailing wind stream, a traveling coherent gust_wave front, and
// divergence-free 3D curl-noise eddies so grass waves, swaying canopies, drifting maple leaves,
// and volumetric mist shafts move in complete visual synchrony.
#ifndef ENGINE_WIND_FIELD_GLSL
#define ENGINE_WIND_FIELD_GLSL

// Traveling coherent gust-wave crest factor in [0..1] along F.windParamsA.xz.
// Drives both wind surge amplitude and silver-gold wind-wave highlights across pampas meadows.
float sampleWindGust(vec3 worldPos, float time) {
    vec2 dirXZ = F.windParamsA.xz;
    float dl = length(dirXZ);
    dirXZ = dl > 1e-4 ? (dirXZ / dl) : vec2(0.85, 0.52);

    float freq = max(F.windParamsB.y, 1e-4);
    float gSpeed = F.windParamsB.x;
    float along = dot(worldPos.xz, dirXZ) * freq - time * gSpeed * freq;
    float across = dot(worldPos.xz, vec2(-dirXZ.y, dirXZ.x)) * (freq * 0.45);
    float waveWarp = (vnoise3(vec3(worldPos.xz * (freq * 0.55), time * 0.18)) - 0.5) * 2.4;

    float primary = 0.5 + 0.5 * sin(along * 6.2831853 + waveWarp);
    float secondary = 0.5 + 0.5 * sin(along * 11.31 + across * 3.1 - time * 0.85 + waveWarp * 0.6);
    float gust = pow(clamp(primary * 0.72 + secondary * 0.28, 0.0, 1.0), 1.65);
    return clamp(gust, 0.0, 1.0);
}

// Instantaneous 3D wind velocity vector (m/s) at worldPos & time.
vec3 sampleGlobalWind(vec3 worldPos, float time) {
    vec3 baseDir = F.windParamsA.xyz;
    float dl = length(baseDir);
    baseDir = dl > 1e-4 ? (baseDir / dl) : vec3(0.85, 0.0, 0.52);

    float baseSpeed = max(F.windParamsA.w, 0.0);
    if (baseSpeed <= 1e-5) return vec3(0.0);

    float gustStr = max(F.windParamsB.z, 0.0);
    float freq = max(F.windParamsB.y, 1e-4);
    float gSpeed = F.windParamsB.x;

    float gust = sampleWindGust(worldPos, time);
    vec3 curlCoord = worldPos * (freq * 2.15) - baseDir * (time * gSpeed * freq * 0.72);
    vec3 eddy = curlNoise3(curlCoord);
    eddy.y *= 0.55;

    float streamSpeed = baseSpeed * (0.55 + 0.90 * gust);
    return baseDir * streamSpeed + eddy * (baseSpeed * 0.28 * gustStr * (0.45 + 0.55 * gust));
}

// Shared canopy/bough wind displacement for gbuffer.vert & shadow.vert (exact no-op when windSway <= 0.001).
// Uses coherent branch-scale spatial frequency so leaf cards sway intact without shearing individual triangles.
vec3 evalFoliageWindOffset(vec3 worldPos, float localY, float time, float windSway) {
    if (windSway <= 0.001) return vec3(0.0);
    float hWeight = smoothstep(1.5, 5.0, localY);
    if (hWeight <= 1e-4) return vec3(0.0);
    vec3 w = sampleGlobalWind(worldPos * 0.45, time);
    float scale = windSway * F.windParamsB.w * hWeight * 0.026;
    float flutter = sin(time * 4.2 + dot(worldPos, vec3(0.45, 0.35, 0.55))) * 0.14;
    return w * scale * (1.0 + flutter);
}

#endif // ENGINE_WIND_FIELD_GLSL
