// fastgltf-based .glb / .gltf loader shared by the impostor baker (Task 1) and meshlet LOD (Task 2).
// Node transforms are flattened into world space; one primitive list entry per glTF primitive.
#pragma once
#include "scene.hpp"

#include <string>
#include <vector>

struct GltfMaterial {
    glm::vec4 baseColor{1.f};
    float roughness = 1.f, metallic = 0.f, alphaCutoff = 0.5f;
    bool alphaMask = false, doubleSided = false;
    int width = 0, height = 0;          // base-color image (RGBA8), empty when untextured or not decoded
    std::vector<uint8_t> rgba;
    std::string name;
    std::string albedoFile, normalFile, ormFile;   // external image paths ("" when embedded or absent)
};

struct GltfPrimitive {
    MeshData mesh;
    int material = -1;
};

struct GltfModel {
    std::vector<GltfPrimitive> primitives;
    std::vector<GltfMaterial> materials;
    glm::vec3 bmin{1e30f}, bmax{-1e30f};
    size_t triangles = 0;
    MeshData merged() const;            // all primitives in one vertex/index buffer
};

struct GltfNodeMesh {
    std::string name;
    std::vector<GltfPrimitive> primitives;
    glm::vec3 bmin{1e30f}, bmax{-1e30f};
};

struct GltfSceneNodes {
    std::vector<GltfNodeMesh> nodes;
    std::vector<GltfMaterial> materials;
    glm::vec3 bmin{1e30f}, bmax{-1e30f};
    size_t triangles = 0;
};

GltfModel loadGltf(const std::string& path, bool decodeBaseColor = true);
GltfSceneNodes loadGltfNodes(const std::string& path);
std::string hashFile(const std::string& path);   // 16-hex FNV-1a 64 of the file bytes (cache keys)
