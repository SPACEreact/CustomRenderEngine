// Flipbook smoke and fire (overhaul Task 5): every explosion burst (volume kind 1) becomes a particle emitter.
// The simulation is closed-form and seeded, so any frame can be rendered on its own (frame ranges, re-renders).
// Sprites are sorted back to front on the GPU (bitonic sort in compute), drawn as instanced billboards into an RGBA16F layer with premultiplied
// "over" blending, then composited onto the lit HDR frame before motion blur and bloom.
#pragma once
#include "DebrisPhysics.hpp"
#include "scene.hpp"
#include "vk_core.hpp"

#include <map>
#include <string>
#include <vector>

class SmokeParticles {
public:
    struct Inputs {
        const Image* gDepth;
        const Image* hdr;
        const Image* irradiance;
        const Image* shadowMap;
        VkSampler nearestClamp, linearClamp, cubeSampler, shadowSampler;
        VkBuffer ubo;
        VkDescriptorSetLayout frameLayout;
        VkDescriptorSet frameSet;
        uint32_t width, height;
    };
    bool enabled() const { return ok; }
    void init(VkCore& vk, const std::string& root, const std::map<std::string, std::string>& flipbooks,
              const std::string& shaderDir, const Inputs& in);
    // fills the sprite buffer for time t of the shot (fireballs, smoke, and ballistic water-impact spray plumes)
    uint32_t update(const ShotDesc& shot, float t, const glm::vec3& camPos,
                    const std::vector<SplashEvent>& splashes = {});
    void record(VkCommandBuffer cb);
    void destroy(VkCore& vk);
    size_t textureBytes() const { return texBytes; }

private:
    bool ok = false;
    uint32_t W = 0, H = 0, count = 0, capacity = 8192;
    float flowSmoke = 0.05f, flowFire = 0.05f;
    size_t texBytes = 0;
    Image rt;
    Image tex[7];   // smoke colour/normal/motion, fire colour/normal/motion/emissive
    Buffer sprites, keys;
    uint32_t padded = 1;
    VkSampler sheetSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE, frameSet = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    ComputePass blend, sort;
};
