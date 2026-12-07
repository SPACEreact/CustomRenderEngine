#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// Module 4 Tier-3 incandescent HDR sparks fragment shader (additive blend into hdrA):
// Outputs physical Kelvin blackbody radiance >15.0 (hot leading tip -> tapering ember tail).
layout(location = 0) in vec2 vUV;
layout(location = 1) in float vTemp;
layout(location = 2) in float vEnergy;

layout(location = 0) out vec4 outColor;

void main() {
    float across = exp(-vUV.y * vUV.y * 4.8);
    float along = smoothstep(0.0, 0.42, vUV.x) * smoothstep(1.0, 0.84, vUV.x);
    float hotTip = exp(-pow((vUV.x - 0.82) * 5.2, 2.0)) * exp(-vUV.y * vUV.y * 3.0);
    float mask = clamp(along * across * 0.85 + hotTip * 1.15, 0.0, 2.0);
    if (mask * vEnergy < 0.005) discard;

    // Slightly cooler along trailing wake, blazing white-gold at leading tip (>15..45 HDR luminance)
    float localTemp = vTemp * mix(0.68, 1.08, vUV.x);
    vec3 rad = blackbodyKelvin(localTemp) * (mask * vEnergy * 0.92);
    rad = clamp(rad, vec3(0.0), vec3(65.0));
    outColor = vec4(rad, 1.0);
}
