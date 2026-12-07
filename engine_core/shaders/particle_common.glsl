// Flipbook smoke / fire billboards (overhaul Task 5). One instance per particle, sorted back to front on the CPU.
struct Particle {
    vec4 posSize;   // world xyz, half size (m)
    vec4 params;    // flipbook frame (0..63, fractional), rotation (rad), kind (0 smoke, 1 fire), opacity
    vec4 tint;      // albedo rgb, emission strength
    vec4 emis;      // emission rgb, flow scale
};
layout(set = 1, binding = 0, std430) readonly buffer Particles { Particle P[]; };
layout(set = 1, binding = 10, std430) readonly buffer Order { vec2 ORD[]; };   // GPU-sorted (key, index)
