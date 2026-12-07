// Offline headless impostor bake: renders a .glb from an N x N hemi-octahedral grid of orthographic
// views into three atlases (albedo_alpha, world_normal, depth), compresses them to BC7 / KTX2 and
// writes meta.json. Standard Vulkan rasterization only.
#pragma once
#include "vk_core.hpp"

#include <string>

struct ImpostorBakeOptions {
    std::string input;         // .glb / .gltf
    std::string outDir;        // receives albedo_alpha.ktx2, world_normal.ktx2, depth.ktx2, meta.json
    std::string shaderDir;
    int grid = 8;
    int size = 2048;           // atlas size, capped at 2048
    float roughness = 0.8f;
};

void bakeImpostor(VkCore& vk, const ImpostorBakeOptions& opt);
