// Runtime side of the octahedral impostors: loads baked BC7/KTX2 atlases + instance files and records
// one instanced draw (6 vertices x N instances, no vertex buffer) per impostor asset into the
// G-buffer and shadow passes.
#pragma once
#include "scene.hpp"
#include "vk_core.hpp"

#include <string>
#include <vector>

struct ImpostorPC {
    glm::vec4 centerRadius, params, extra, tint;
};

struct ImpostorAsset {
    std::string id;
    Image albedo, normal, depth;
    Buffer instances;
    uint32_t count = 0;
    glm::vec3 center{0.f};
    float radius = 1.f, roughness = 0.8f;
    int grid = 8, size = 2048, levels = 1;
    glm::vec3 tint{1.f};
    VkDescriptorSet atlasSet = VK_NULL_HANDLE, instanceSet = VK_NULL_HANDLE;
    std::vector<glm::vec4> cpuInstances;     // for visibility statistics
};

class ImpostorRenderer {
public:
    void load(VkCore& vk, const std::vector<ImpostorDesc>& descs, const std::string& root, VkDescriptorSetLayout atlasLayout,
              VkDescriptorSetLayout instanceLayout, VkSampler sampler);
    void destroy(VkCore& vk);
    bool empty() const { return assets.empty(); }
    // Records draws; the caller binds the impostor pipeline + frame set (set 0) first.
    void record(VkCommandBuffer cb, VkPipelineLayout layout, bool shadowPass, float pixelAngle) const;
    // Instances whose bounding sphere intersects the frustum (statistics only).
    uint32_t countVisible(const glm::mat4& viewProj) const;
    uint32_t totalInstances() const;

    std::vector<ImpostorAsset> assets;
};
