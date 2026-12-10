// Tsushima Module 3: 16,384+ GPU Drifting Crimson Maple / Golden Ginkgo Leaves + Wind Motes & Streaks.
// Stepped deterministically inside Renderer::stepSim() (prewarm, pre-roll, sub-frames, shutter-closed)
// for bit-exact --workers 2 boundary splits, and drawn depth-tested into hdrA pre-SSGI/Accum.
#pragma once
#include "scene.hpp"
#include "vk_core.hpp"

#include <string>

class FoliageParticles {
public:
    struct InitInfo {
        const FoliageParticlesDesc* desc = nullptr;
        VkFormat hdrFormat = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;
        VkDescriptorSetLayout frameLayout = VK_NULL_HANDLE;
        VkDescriptorSet frameSet = VK_NULL_HANDLE;
        VkBuffer uboBuffer = VK_NULL_HANDLE;
        VkImageView terrainView = VK_NULL_HANDLE;
        VkSampler linearClamp = VK_NULL_HANDLE;
        VkImageView shadowView = VK_NULL_HANDLE;
        VkSampler shadowSampler = VK_NULL_HANDLE;
        VkImageView irradianceView = VK_NULL_HANDLE;
        VkSampler cubeSampler = VK_NULL_HANDLE;
        VkImageView gDepthView = VK_NULL_HANDLE;
        VkImageView gNormalView = VK_NULL_HANDLE;
        VkImageView froxelView = VK_NULL_HANDLE;
        VkSampler nearestClamp = VK_NULL_HANDLE;
        glm::vec4 terrainParams{0.f, 0.f, 360.f, 0.f};
        std::string shaderDir;
    };

    void init(VkCore& vk, const InitInfo& info);
    void destroy(VkCore& vk);
    bool enabled() const { return active && count > 0u; }

    // Deterministic per-shot seed reset (called in setupShot so --workers 2 matches frame 60 identically).
    void reset(VkCore& vk, const glm::vec3& camPos, const glm::vec3& camFwd, uint32_t seed = 0x54535533u);

    // Records compute advection step (foliage_particles.comp).
    void step(VkCommandBuffer cb, float tSim, float dtSim, const glm::vec3& camPos, const glm::vec3& camFwd,
              bool allowDepthCollide = false) const;

    // Records depth-tested alpha-blended draw directly into hdrA (before SSGI + SSR + Accum).
    void draw(VkCommandBuffer cb, VkImageView hdrView, VkImageView depthView, uint32_t W, uint32_t H, float tSim) const;

private:
    bool active = false;
    uint32_t count = 0;
    uint32_t leafTypeId = 0; // 0 = maple, 1 = ginkgo, 2 = ash
    FoliageParticlesDesc cfg{};
    glm::vec4 terrainParams{0.f, 0.f, 360.f, 0.f};

    Buffer particleBuf, visibleIdxBuf, indirectBuf;
    ComputePass simPass;
    VkDescriptorSetLayout drawSetLayout = VK_NULL_HANDLE;
    VkDescriptorSet drawSet = VK_NULL_HANDLE, frameSet = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};
