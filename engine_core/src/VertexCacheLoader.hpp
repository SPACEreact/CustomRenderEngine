// Offline vertex-cache (.vcache / "VCAC") loader & race-free Vulkan streaming VBO ring.
// Streams pre-baked character rig / NeDO / Verlet cloth animations with sub-frame linear
// interpolation and smooth area-weighted normal + UV tangent recomputation for 8x shutter blur.
#pragma once
#include "scene.hpp"
#include "vk_core.hpp"

#include <cstdint>
#include <string>
#include <vector>

struct VcacheHeader {
    char magic[4];       // "VCAC"
    uint32_t version;    // 1
    uint32_t vertCount;
    uint32_t frameCount;
    float fps;
    uint32_t flags;      // 0
};
static_assert(sizeof(VcacheHeader) == 24, "VcacheHeader must be 24 bytes");

struct VcachePart {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
};

class VertexCacheMesh {
public:
    static constexpr uint32_t RING_SLOTS = 5; // 4 in-flight FrameWriter slots + 1 sub-frame scratch slot

    VertexCacheMesh() = default;
    ~VertexCacheMesh() = default;

    // Load a VCAC binary cache matching `baseMesh` (asserts vertCount == baseMesh.vertices.size()).
    // Allocates a 5-slot HostUpload VBO ring + static DeviceLocal IBO.
    bool load(VkCore& vk, const std::string& vcachePath, const MeshData& baseMesh,
              const std::vector<VcachePart>& parts = {});

    // Linearly interpolate positions at exact simulation time (seconds), recompute smooth
    // area-weighted normals & UV tangents, and stream into vboRing[slot % RING_SLOTS].
    void update(float timeSec, uint32_t slot);

    void bind(VkCommandBuffer cb, uint32_t slot) const;
    void destroy(VkCore& vk);

    bool valid() const { return vertCount_ > 0 && frameCount_ > 0 && ibo_.buffer != VK_NULL_HANDLE; }
    uint32_t vertCount() const { return vertCount_; }
    uint32_t frameCount() const { return frameCount_; }
    uint32_t indexCount() const { return indexCount_; }
    float fps() const { return fps_; }
    const std::vector<VcachePart>& parts() const { return parts_; }
    VkBuffer currentVbo(uint32_t slot) const { return vboRing_[slot % RING_SLOTS].buffer; }
    VkBuffer ibo() const { return ibo_.buffer; }

private:
    uint32_t vertCount_ = 0;
    uint32_t frameCount_ = 0;
    uint32_t indexCount_ = 0;
    float fps_ = 24.f;
    float lastTime_ = -1e30f;
    uint32_t lastSlot_ = ~0u;

    std::vector<Vertex> baseVerts_;
    std::vector<uint32_t> indices_;
    std::vector<VcachePart> parts_;
    std::vector<float> frames_;       // frameCount * vertCount * 3 tightly packed xyz
    std::vector<Vertex> workVerts_;   // scratch CPU buffer for normal/tangent recomputation
    std::vector<glm::vec3> tanAcc_, bitAcc_;

    Buffer vboRing_[RING_SLOTS]{};
    Buffer ibo_{};
};
