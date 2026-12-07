// Image-based lighting: turns an equirect RGBM BC7/KTX2 HDRI sky OR the procedural atmospheric sky
// into a 32^2 diffuse irradiance cube, a 128^2 GGX-prefiltered specular cube (6 mips), and a 256^2 BRDF LUT.
// All outputs are cleanly transitioned to VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL after baking.
#pragma once
#include "vk_core.hpp"

#include <string>

struct CubeImage {
    Image img;                           // 6-layer, cube-compatible; img.view is the samplerCube view
    std::vector<VkImageView> mipViews;   // 2D-array storage views, one per mip
};

class Ibl {
public:
    bool enabled = false;      // external HDRI sky loaded
    bool procBaked = false;    // true when cubemaps currently hold baked procedural sky
    float range = 64.f;
    float baseRotation = 0.f;
    uint32_t prefilterMips = 6;
    Image hdri, brdfLut;
    CubeImage irradiance, prefiltered;
    VkSampler hdriSampler = VK_NULL_HANDLE, cubeSampler = VK_NULL_HANDLE, lutSampler = VK_NULL_HANDLE;

    float mode() const { return (enabled && !procBaked) ? 1.f : (procBaked ? 2.f : 0.f); }

    // path empty -> allocates full 32^2 / 128^2 cubes + BRDF LUT ready for bakeProcedural()
    void init(VkCore& vk, const std::string& path, float rgbmRange, float rotation, const std::string& shaderDir);
    // Bakes the current shot's procedural atmospheric skyColor() into irradiance & prefiltered cubes (~2 ms)
    void bakeProcedural(VkCore& vk, VkBuffer frameUbo, const std::string& shaderDir);
    // Re-bakes the loaded external HDRI into irradiance & prefiltered cubes (when transitioning night -> day shot)
    void bakeHdri(VkCore& vk, const std::string& shaderDir);
    void destroy(VkCore& vk);
};
