// Unified Jolt Physics v5.2.0 rigid-body debris & structural fracture simulation.
// Supports 4 collision layers (STATIC_WORLD, HULL, CHUNK, DEBRIS), kinematic intact destructible
// structures, bond-graph stress attenuation + anchor BFS detachment, breakable compound rigid
// islands (Secondary impact shattering via ContactListener), Archimedes buoyancy & water drag
// against the live FFT ocean, and static ground collision for land scenes.
#pragma once
#include "scene.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct SplashEvent {
    glm::vec3 pos{0.f};
    float speed = 6.f;
    float radius = 1.5f;
    float startTime = 0.f;
    uint32_t seed = 1u;
};

struct HullCollider {   // one ship this frame: world transform + hull box in mesh space
    glm::mat4 model;
    glm::vec3 bmin, bmax;
};

struct ChunkMeta {
    int id = 0;
    int nodeIndex = 0;
    glm::vec3 restCom{0.f};
    glm::vec3 bmin{0.f}, bmax{0.f};
    float volume = 0.2f;
    bool anchored = false;
    std::string role = "body";
    std::vector<glm::vec3> hullPoints;
};

struct BondMeta {
    int a = 0, b = 0;
    glm::vec3 contactPoint{0.f};
    glm::vec3 contactNormal{0, 1, 0};
    float area = 1.f;
    float strength = 1.f;
};

struct FracturedAssetMeta {
    std::string id, style;
    glm::vec3 bmin{0.f}, bmax{0.f};
    int exteriorMaterialCount = 1;
    int interiorMaterialIndex = 1;
    std::vector<ChunkMeta> chunks;
    std::vector<BondMeta> bonds;
};

struct DestructibleBodySpec {
    DestructibleInstanceDesc desc;
    const FracturedAssetMeta* meta = nullptr;
    uint32_t instanceOffset = 0;   // first chunk slot in InstanceGPU[]
};

struct DestructionFrameMetrics {
    int frame = 0;
    float time = 0.f;
    uint32_t totalChunks = 0;
    uint32_t detachedChunks = 0;
    uint32_t totalBonds = 0;
    uint32_t brokenBonds = 0;
    uint32_t activeIslands = 0;
    uint32_t activeDeformZones = 0;
    float maxChunkDisplacement = 0.f;
    float maxAnchorDrift = 0.f;
};

class DebrisPhysics {
public:
    DebrisPhysics();
    ~DebrisPhysics();

    // Legacy entry point preserved 100% for non-destructible shots.
    void reset(const DebrisDesc& d, glm::vec3 meshMin, glm::vec3 meshMax, size_t hullCount);

    // Unified entry point with structural destructible bodies, impacts, and optional static ground.
    void resetWithDestruction(const DebrisDesc& d, glm::vec3 debrisMin, glm::vec3 debrisMax, size_t hullCount,
                              bool addGroundPlane, float groundY, const std::vector<DestructibleBodySpec>& bodies,
                              const std::vector<FractureImpactDesc>& impacts);

    // Legacy step preserved 100% for non-destructible shots.
    void step(float t, float dt, const std::vector<HullCollider>& hulls, const std::function<float(float, float)>& water);

    // Unified step simulating hulls, destructible structures, fracture impacts, islands, buoyancy, and debris.
    void stepAll(float t, float dt, const std::vector<HullCollider>& hulls,
                 const std::vector<glm::mat4>& destructibleParents, const std::function<float(float, float)>& water,
                 bool oceanEnabled, bool isPrewarm = false, glm::vec3 camPos = glm::vec3(1e6f),
                 glm::vec3 camFwd = glm::vec3(0.f, 0.f, 1.f));

    // Optional camera fly-through corridor for prewarm debris clearing and near-lens guard.
    void setCameraCorridor(const std::vector<glm::vec3>& corridorPts, float clearanceRadius);

    // Sync prev = model on all pieces & chunks (called once right after shot prewarm ends).
    void syncPrevTransforms();

    // Writes debris model + prevModel (2 x mat4 per instance).
    void write(glm::mat4* inst2) const;

    // Writes all destructible chunk model + prevModel matrices at each body's instanceOffset.
    void writeDestructibles(glm::mat4* inst2) const;

    size_t count() const;
    size_t active() const;
    bool hasDestructibles() const;
    const std::vector<SplashEvent>& splashEvents() const;
    DestructionFrameMetrics metrics(int frame, float t, uint32_t activeDeformZones) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};
