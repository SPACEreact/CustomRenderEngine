// Offline mesh pre-fracturing tool: slices any .obj / .glb / .gltf mesh into rigid Voronoi/BSP chunks
// with watertight ear-clipped interior cross-section caps, COM-centered chunk nodes (single chunks.glb),
// <=32-point Jolt convex hulls, anchor classification, and structural connectivity graph (chunks.json).
#pragma once
#include <string>

struct FractureOptions {
    std::string input;          // source .obj, .glb, or .gltf
    std::string outputDir;      // cache directory (writes chunks.glb + chunks.json atomically)
    int pieces = 28;            // target chunk count (clamped 2..96)
    std::string style = "auto"; // auto | wood | ship | stone | masonry | bridge | metal
    int seed = 1;               // deterministic RNG seed
    float maxEdge = 1.2f;       // subdivide edges longer than this (<=0 disables; skipped >60k tris)
};

int runFractureTool(const FractureOptions& opt);
