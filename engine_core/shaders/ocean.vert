#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "coastal_common.glsl"
// Module 5: Dual-Cascade FFT Ocean Vertex Shader (+ Stage A Opt-In NeuralSpecOcean Coastal Shoaling)
// Cascade A (binding 0): 120m rolling storm swells
// Cascade B (binding 2): 18m sharp wind ripples (incommensurate ratio 6.67 -> zero tiling, distance-faded 80-260m)
// Binding 5: coastalBathyTex (512x256 RGBA16F when coastal_shoreline=true; 1x1 dummy when false)

layout(location = 0) in vec3 inPos;

layout(set = 1, binding = 0) uniform sampler2D dispTexA;        // Cascade A: dx, h, dz, jacobian (120m swells)
layout(set = 1, binding = 2) uniform sampler2D dispTexB;        // Cascade B: dx, h, dz, jacobian (18m wind ripples)
layout(set = 1, binding = 5) uniform sampler2D coastalBathyTex; // Coastal: bedRel, tau, rockProx, rockWake

layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec2 vUV;
layout(location = 2) out vec4 vCurClip;
layout(location = 3) out vec4 vPrevClip;
layout(location = 4) out float vJacobian;

void main() {
    // Snap radial ocean grid to camera XZ in discrete steps so dense triangles always surround the camera
    float LA = max(F.oceanParams.x, 10.0);
    const float LB = 18.0;
    float snap = max(LA * 0.25, 25.0);
    vec2 camSnap = floor(F.camPos.xz / snap) * snap;
    vec2 xz = inPos.xz + camSnap;

    float dist = length(xz - F.camPos.xz);
    float swellFade = 1.0 - smoothstep(260.0, 680.0, dist);
    float rippleFade = 1.0 - smoothstep(80.0, 260.0, dist);   // Module 5: Cascade B distance fade 80..260m

    vec4 dA = textureLod(dispTexA, xz / LA, 0.0);
    vec4 dB = textureLod(dispTexB, xz / LB, 0.0);

    vec3 disp = (dA.xyz + dB.xyz * rippleFade) * swellFade;
    vec3 world = vec3(xz.x + disp.x, disp.y, xz.y + disp.z);
    float jac = mix(1.0, min(dA.w, mix(1.0, dB.w, rippleFade)), swellFade);

    if (F.coastalParamsA.x > 0.5) {
        vec4 bathy = sampleCoastalBathy(coastalBathyTex, xz);
        float bed = bathy.r;
        float seaLevel = F.coastalParamsA.y;
        if (bed > 0.72) {
            // Dry backshore sand: sink slightly beneath terrain so hardware Early-Z skips 100% of fragments
            world = vec3(xz.x, seaLevel + bed - 0.18, xz.y);
            jac = 1.0;
        } else {
            float d0 = max(0.0, -bed);
            float offshoreAtten = smoothstep(0.02, 0.88, d0);
            float chopAtten = smoothstep(0.04, 0.68, d0);
            vec2 coastXZ = xz + vec2(disp.x, disp.z) * chopAtten;
            vec4 hydro = evaluateCoastalHydro(coastalBathyTex, coastXZ, F.camPos.w, F.coastalSeabed.w, F.coastalScatter.w);
            float shoreSign = F.coastalScatter.w;
            coastXZ.y += 0.22 * hydro.y * smoothstep(0.08, 0.80, d0) * shoreSign;
            float rockProx = sampleCoastalBathy(coastalBathyTex, coastXZ).b;
            float rockMeniscusLift = rockProx * (0.026 + 0.036 * smoothstep(0.05, 0.85, abs(hydro.w) * 0.52 + hydro.y))
                                   * smoothstep(0.01, 0.30, d0);
            float y = seaLevel + disp.y * offshoreAtten + hydro.x + rockMeniscusLift;
            world = vec3(coastXZ.x, y, coastXZ.y);
            jac = mix(1.0, jac, offshoreAtten) - hydro.y * 0.38;
        }
    }

    vWorld = world;
    vUV = xz;
    vJacobian = jac;
    vCurClip = F.viewProj * vec4(world, 1.0);
    vPrevClip = F.prevViewProj * vec4(world, 1.0);
    gl_Position = vCurClip;
}
