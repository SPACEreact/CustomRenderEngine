// Meshlet LOD (Task 2): hero meshes over 50k triangles are split into meshlets (<= 64 vertices,
// <= 124 triangles) at LOD0 + 3 simplified tiers, cached as one binary .meshlet file and drawn through
// GPU culling (cluster_cull.comp) + vkCmdDrawIndexedIndirect.
#pragma once
#include "scene.hpp"
#include "vk_core.hpp"

#include <string>
#include <vector>

constexpr uint32_t MESHLET_MAX_VERTICES = 64;
constexpr uint32_t MESHLET_MAX_TRIANGLES = 124;
constexpr uint32_t MESHLET_TIERS = 4;              // LOD0 + 3 simplified tiers
constexpr size_t MESHLET_MIN_TRIANGLES = 50000;    // below this a hero mesh is drawn as a plain mesh

struct MeshletGPU {                 // std430, 64 bytes
    glm::vec4 sphere;               // object-space center, radius
    glm::vec4 cone;                 // axis xyz, cutoff
    glm::vec4 apex;                 // apex xyz, tier
    glm::uvec4 range;               // firstIndex, indexCount, vertexCount, triangleCount
};

struct MeshletTier {
    uint32_t firstMeshlet = 0, meshletCount = 0, triangles = 0;
    float error = 0.f;              // object-space simplification error
};

struct MeshletMesh {
    std::string id, sourceHash;
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;  // every meshlet's triangles, contiguous per meshlet
    std::vector<MeshletGPU> meshlets;
    std::vector<MeshletTier> tiers;
    glm::vec4 sphere{0.f};          // whole-mesh bounding sphere
    size_t sourceTriangles = 0;
    uint32_t maxTierMeshlets() const;
};

struct MeshletGpuMesh {
    Buffer vbo, ibo, meshlets, tiers;
    uint32_t slots = 0;             // indirect slots per instance (largest tier)
    MeshletMesh cpu;                // kept for stats / plain fallback
};

class MeshletManager {
public:
    // Loads the cache if it matches the .glb hash, otherwise builds it and writes the cache.
    // Returns false (and fills `plain`) when the mesh is below MESHLET_MIN_TRIANGLES.
    static bool loadOrBuild(const std::string& glbPath, const std::string& cachePath, MeshletMesh& out, MeshData& plain);
    static MeshletMesh build(const MeshData& mesh, const std::string& sourceHash);
    static void write(const std::string& path, const MeshletMesh& m);
    static bool read(const std::string& path, MeshletMesh& m);
    static MeshletGpuMesh upload(VkCore& vk, MeshletMesh&& m);
    static void destroy(VkCore& vk, MeshletGpuMesh& g);
};
