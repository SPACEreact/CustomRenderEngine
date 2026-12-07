// GPU resource & runtime bridge for pre-fractured rigid chunks and rest-space plastic deformation.
// Implements the locked Phase 2 4-hook contract (#15) with zero dependency on renderer.hpp:
//   1. loadFracturedAssets() - loads chunks.glb (1 VBO+IBO per asset) + chunks.json
//   2. setupDestructibles()  - reserves chunk slots, resets instanceDeformMeta[] per shot (#28), registers Jolt bodies
//   3. stepDestruction()     - advances ocean/static parents, Jolt fracture simulation, and DeformBuffer SSBO
//   4. drawDestructibles()   - draws fractured chunks using Renderer's bindMaterial callback (48 B push constants)
#pragma once
#include "DebrisPhysics.hpp"
#include "scene.hpp"
#include "vk_core.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

static constexpr uint32_t MAX_DEFORM_ZONES = 64u;

struct DeformZoneGPU {
    glm::vec4 localCenterRadius; // xyz = rest-space impact center, w = radius (m)
    glm::vec4 localDirDepth;     // xyz = inward plastic dir (unit), w = max depth (m)
    glm::vec4 params;            // x = progress (0..1), y = charIntensity, z = buckleFreq, w = emberGlow
    glm::vec4 prevParams;        // x = prevProgress (0..1), y = lipHeight, z = style (0/1/2), w = groupId (-1=all)
};

struct DeformBufferHeader {
    glm::uvec4 header;                     // x = activeZoneCount, y = metaCount, z = 0, w = 0
    DeformZoneGPU zones[MAX_DEFORM_ZONES]; // 4096 bytes
    // immediately followed at byte offset 4112 by glm::vec4 instanceDeformMeta[metaCount]
};
static_assert(sizeof(DeformBufferHeader) == 4112, "DeformBufferHeader must match deform.glsl std430 offset 4112");

struct DeformableDrawRef {
    uint32_t firstInstance = 0;
    uint32_t instanceCount = 0;
    int deformGroup = -1;
};

struct WakeShipInfo {
    glm::vec2 posXZ{0.f}, headingXZ{0.f, 1.f};
    float halfLen = 10.f, halfBeam = 3.f, speed = 0.f;
};

class DestructionRenderer {
public:
    // Computes max chunk instance slots required across all shots (used before instances/deformBuffer allocation).
    uint32_t maxChunkInstances(const SceneDesc& scene, const std::string& root) const;

    // Allocates host-upload DeformBuffer SSBO covering draws + chunks + debris + heroMeshes (all default w = -1.f).
    void initDeformBuffer(VkCore& vk, uint32_t totalInstanceCapacity);
    VkBuffer deformVkBuffer() const { return deformBuffer.buffer; }

    // Hook 1: Load all fractured assets referenced by scene.fracturedAssets (1 VBO + 1 IBO per asset).
    void loadFracturedAssets(VkCore& vk, const SceneDesc& scene, const std::string& root);

    // Hook 2: Prepare active shot's destructibles, reset instanceDeformMeta[0..metaCapacity).w = -1.f (#28),
    // populate chunk slots + regular deformable draws, and initialize Jolt unified physics.
    // Returns the updated instance offset (debrisOffset) immediately following chunk slots.
    uint32_t setupDestructibles(const ShotDesc& shot, const std::vector<DeformableDrawRef>& draws,
                                uint32_t chunkInstanceOffset, DebrisPhysics& physics, glm::mat4* inst2,
                                const std::vector<HullCollider>& staticHulls, glm::vec3 debrisMin, glm::vec3 debrisMax);

    // Hook 3: Advance destructible parents (ocean heave/pitch + velocity), step unified Jolt physics,
    // write chunk & debris transforms, update DeformBuffer zones for t and t-dt, and log frame stats.
    void stepDestruction(const ShotDesc& shot, int frame, float t, float dt, DebrisPhysics& physics, glm::mat4* inst2,
                         uint32_t debrisOffset, const std::vector<HullCollider>& staticHulls,
                         const std::function<float(float, float)>& water, bool recordStats = true,
                         bool isPrewarm = false, glm::vec3 camPos = glm::vec3(1e6f),
                         glm::vec3 camFwd = glm::vec3(0.f, 0.f, 1.f));

    // Sync prev = model on physics + GPU instance slots right after shot prewarm completes.
    void syncPrevTransforms(const ShotDesc& shot, DebrisPhysics& physics, glm::mat4* inst2, uint32_t debrisOffset);

    // Hook 4: Draw all destructible chunks for the active shot (shadowPass or G-buffer with Renderer's bindMaterial).
    void drawDestructibles(VkCommandBuffer cb, bool shadowPass,
                           const std::function<void(const std::string&)>& bindMaterial) const;

    // Append floating destructible hulls & stationary ocean piers/bridges into Renderer's wake list.
    void collectWakes(std::vector<WakeShipInfo>& out) const;

    // Write <reportDir>/destruction_stats.json if any shot used destructibles or deformations.
    void writeStats(const std::string& reportDir) const;

    bool hasActiveShotDestructibles() const { return !activeBodies.empty(); }
    void destroy(VkCore& vk);

private:
    struct ChunkSubPart {
        uint32_t firstIndex = 0, indexCount = 0;
        int materialIndex = 0;
    };
    struct ChunkDrawRange {
        uint32_t firstIndex = 0, totalIndexCount = 0;
        std::vector<ChunkSubPart> parts;
    };
    struct FracturedGpuAsset {
        FracturedAssetDesc desc;
        FracturedAssetMeta meta;
        Buffer vbo, ibo;
        std::vector<ChunkDrawRange> chunks;
    };
    struct ActiveBody {
        DestructibleInstanceDesc desc;
        const FracturedGpuAsset* asset = nullptr;
        uint32_t instanceOffset = 0;
        glm::mat4 curParent{1.f};
        BuoyancyState buoyancy;
    };
    struct ShotStats {
        std::string shotId;
        bool floatOnOcean = false;
        std::vector<DestructionFrameMetrics> frames;
    };

    Buffer deformBuffer;
    uint32_t metaCapacity = 0;
    std::map<std::string, FracturedGpuAsset> assets;
    std::vector<ActiveBody> activeBodies;
    std::vector<ShotStats> allShotStats;
    int activeShotStatsIdx = -1;
};
