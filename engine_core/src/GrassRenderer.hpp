// Tsushima Module 2: GPU Compute-Culled Instanced Pampas Grass System (150,000-200,000+ blades).
// Compacts frustum-visible blades via grass_cull.comp and renders 5-vertex tapered curved ribbons
// in a single vkCmdDrawIndirect call into the deferred G-buffer.
#pragma once
#include "scene.hpp"
#include "vk_core.hpp"

#include <string>

class GrassRenderer {
public:
    struct InitInfo {
        const GrassDesc* desc = nullptr;
        const VkFormat* gbufferFormats = nullptr; // 4 G-buffer color attachment formats
        VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;
        VkDescriptorSetLayout frameLayout = VK_NULL_HANDLE;
        VkDescriptorSet frameSet = VK_NULL_HANDLE;
        VkBuffer uboBuffer = VK_NULL_HANDLE;
        VkImageView terrainView = VK_NULL_HANDLE;
        VkSampler linearClamp = VK_NULL_HANDLE;
        glm::vec4 terrainParams{0.f, 0.f, 360.f, 0.f};
        std::string shaderDir;
    };

    void init(VkCore& vk, const InitInfo& info);
    void destroy(VkCore& vk);
    bool enabled() const { return active && totalCount > 0u; }

    // Dispatches grass_cull.comp BEFORE G-buffer rendering (writes indirectBuf + visibleBuf).
    void cull(VkCommandBuffer cb) const;
    // Records 1 indirect draw inside the active G-buffer dynamic rendering pass (shadowPass == false).
    void draw(VkCommandBuffer cb, float curTime, float prevTime) const;

private:
    bool active = false;
    uint32_t totalCount = 0;
    GrassDesc cfg{};
    glm::vec4 terrainParams{0.f, 0.f, 360.f, 0.f};

    Buffer seedBuf, visibleBuf, indirectBuf;
    ComputePass cullPass;
    VkDescriptorSetLayout drawSetLayout = VK_NULL_HANDLE;
    VkDescriptorSet drawSet = VK_NULL_HANDLE, frameSet = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};
