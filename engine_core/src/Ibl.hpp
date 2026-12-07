// Image-based lighting (overhaul Task 3): the HDRI sky (equirect RGBM in BC7/KTX2) is turned into a 32^2 diffuse
// irradiance cube, a 128^2 GGX-prefiltered specular cube (6 mips) and a 256^2 split-sum BRDF table at scene load.
#pragma once
#include "vk_core.hpp"

#include <string>

struct CubeImage {
    Image img;                       // 6-layer, cube-compatible; img.view is the samplerCube view
    std::vector<VkImageView> mipViews;   // 2D-array storage views, one per mip
};

class Ibl {
public:
    bool enabled = false;
    float range = 64.f;
    uint32_t prefilterMips = 6;
    Image hdri, brdfLut;
    CubeImage irradiance, prefiltered;
    VkSampler hdriSampler = VK_NULL_HANDLE, cubeSampler = VK_NULL_HANDLE, lutSampler = VK_NULL_HANDLE;

    // path empty -> 1x1 neutral placeholders so descriptor sets stay valid
    void init(VkCore& vk, const std::string& path, float rgbmRange, float rotation, const std::string& shaderDir);
    void destroy(VkCore& vk);
};
