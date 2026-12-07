#include "DebrisPhysics.hpp"

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <queue>
#include <random>
#include <thread>
#include <unordered_map>

using namespace JPH;

namespace {

namespace Layers {
constexpr ObjectLayer STATIC_WORLD = 0, HULL = 1, CHUNK = 2, DEBRIS = 3, COUNT = 4;
}
namespace BPLayers {
constexpr BroadPhaseLayer STATIC_WORLD(0), HULL(1), CHUNK(2), DEBRIS(3);
constexpr uint COUNT = 4;
}

class BPInterface final : public BroadPhaseLayerInterface {
public:
    uint GetNumBroadPhaseLayers() const override { return BPLayers::COUNT; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override {
        switch (l) {
            case Layers::STATIC_WORLD: return BPLayers::STATIC_WORLD;
            case Layers::HULL: return BPLayers::HULL;
            case Layers::CHUNK: return BPLayers::CHUNK;
            default: return BPLayers::DEBRIS;
        }
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(BroadPhaseLayer l) const override {
        switch ((BroadPhaseLayer::Type)l) {
            case 0: return "STATIC_WORLD";
            case 1: return "HULL";
            case 2: return "CHUNK";
            default: return "DEBRIS";
        }
    }
#endif
};

static bool layerPairCollides(ObjectLayer a, ObjectLayer b) {
    if (a > b) std::swap(a, b);
    if (a == Layers::STATIC_WORLD) return b == Layers::CHUNK || b == Layers::DEBRIS;
    if (a == Layers::HULL) return b == Layers::CHUNK || b == Layers::DEBRIS;
    if (a == Layers::CHUNK) return b == Layers::CHUNK || b == Layers::DEBRIS;
    return false; // DEBRIS vs DEBRIS skipped for performance on 3000+ splinters
}

class ObjVsBP final : public ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(ObjectLayer a, BroadPhaseLayer b) const override {
        return layerPairCollides(a, (ObjectLayer)(BroadPhaseLayer::Type)b);
    }
};

class ObjPair final : public ObjectLayerPairFilter {
public:
    bool ShouldCollide(ObjectLayer a, ObjectLayer b) const override { return layerPairCollides(a, b); }
};

struct SecondaryHit {
    BodyID id;
    float speed = 0.f;
};

class IslandContactListener final : public ContactListener {
public:
    std::mutex mtx;
    std::vector<SecondaryHit> hits;

    void OnContactAdded(const Body& b1, const Body& b2, const ContactManifold& manifold, ContactSettings&) override {
        Vec3 relV = b1.GetLinearVelocity() - b2.GetLinearVelocity();
        float vn = std::abs(relV.Dot(manifold.mWorldSpaceNormal));
        if (vn > 6.5f) {
            std::lock_guard<std::mutex> lk(mtx);
            hits.push_back({b1.GetID(), vn});
            hits.push_back({b2.GetID(), vn});
        }
    }
};

std::once_flag joltOnce;
void joltInit() {
    std::call_once(joltOnce, [] {
        RegisterDefaultAllocator();
        Factory::sInstance = new Factory();
        RegisterTypes();
    });
}

inline Vec3 toJ(glm::vec3 v) { return Vec3(v.x, v.y, v.z); }
inline glm::vec3 toG(Vec3 v) { return {v.GetX(), v.GetY(), v.GetZ()}; }

static void decomposeRigid(const glm::mat4& M, glm::vec3& pos, glm::quat& rot, glm::vec3& scale) {
    pos = glm::vec3(M[3]);
    scale = glm::vec3(glm::length(glm::vec3(M[0])), glm::length(glm::vec3(M[1])), glm::length(glm::vec3(M[2])));
    scale = glm::max(scale, glm::vec3(1e-4f));
    glm::mat3 R(glm::vec3(M[0]) / scale.x, glm::vec3(M[1]) / scale.y, glm::vec3(M[2]) / scale.z);
    rot = glm::normalize(glm::quat_cast(R));
}

struct Piece {
    glm::vec3 pos, vel, angVel;
    glm::quat rot;
    float scale, start;
    BodyID id;
    bool added = false;
    float lastY = 1e6f;
    glm::mat4 model{0.f}, prev{0.f};
};

struct ChunkRuntime {
    int id = 0;
    glm::vec3 restCom{0.f};
    glm::vec3 localBmin{0.f}, localBmax{0.f};
    float volume = 0.2f;
    float mass = 100.f;
    float radius = 0.5f;
    bool initialAnchored = false;
    bool anchored = false;
    bool detached = false;
    int islandIdx = -1;            // >=0 when currently part of a dynamic compound island
    glm::vec3 islandLocalOffset{0.f};
    std::string role = "body";
    RefConst<Shape> shape;
    BodyID bodyId;
    bool inWorld = false;
    float lastY = 1e6f;
    glm::mat4 model{1.f}, prev{1.f};
    glm::vec3 initialAnchorWorldPos{0.f};
};

struct BondRuntime {
    int a = 0, b = 0;
    glm::vec3 contactPoint{0.f};
    glm::vec3 contactNormal{0, 1, 0};
    float hp = 1.f;
    bool broken = false;
};

struct IslandRuntime {
    bool active = false;
    BodyID bodyId;
    std::vector<int> chunks;
    glm::vec3 localCom{0.f};
    float radius = 1.f;
    float spawnTime = 0.f;
    float buoyancy = 1.f;
    bool floodedShip = false;
    float lastY = 1e6f;
};

struct DestructibleBodyRuntime {
    DestructibleBodySpec spec;
    glm::mat4 curParent{1.f}, prevParent{1.f};
    bool hasPrevParent = false;
    std::vector<ChunkRuntime> chunks;
    std::vector<BondRuntime> bonds;
    std::vector<IslandRuntime> islands;
};

struct ImpactRuntime {
    FractureImpactDesc desc;
    bool fired = false;
};

static RefConst<Shape> makeChunkShape(const ChunkMeta& cm, glm::vec3 scale) {
    glm::vec3 ext = glm::max((cm.bmax - cm.bmin) * scale, glm::vec3(0.08f));
    if (cm.hullPoints.size() >= 4) {
        Array<Vec3> pts;
        pts.reserve(cm.hullPoints.size());
        for (const glm::vec3& p : cm.hullPoints) pts.push_back(toJ(p * scale));
        ConvexHullShapeSettings chs(pts, 0.02f);
        auto res = chs.Create();
        if (res.IsValid()) return res.Get();
    }
    Vec3 he = Vec3::sMax(toJ(ext * 0.5f), Vec3::sReplicate(0.04f));
    return new BoxShape(he, 0.01f);
}

}  // namespace

struct DebrisPhysics::Impl {
    BPInterface bp;
    ObjVsBP ovb;
    ObjPair op;
    IslandContactListener listener;
    std::unique_ptr<PhysicsSystem> sys;
    std::unique_ptr<TempAllocatorImpl> temp;
    std::unique_ptr<JobSystemThreadPool> jobs;
    std::vector<Piece> pieces;
    std::vector<BodyID> hulls;
    std::vector<glm::vec3> hullLastHalf;
    BodyID groundId;
    bool hasGround = false;
    std::map<int, RefConst<Shape>> shapes;   // quantised scale -> shared box
    glm::vec3 meshMin{0.f}, meshMax{0.f};
    size_t nActive = 0;
    float gravity = -9.81f;
    std::vector<DestructibleBodyRuntime> bodies;
    std::vector<ImpactRuntime> impacts;
    std::mt19937 fracRng{1337u};
    std::vector<glm::vec3> camCorridor;
    float camClearance = 0.f;
    std::vector<SplashEvent> splashes;
    uint32_t splashSeq = 1u;

    ~Impl() {
        if (sys) sys->SetContactListener(nullptr);
    }
};

static glm::vec3 closestOnPolyline(const glm::vec3& pt, const std::vector<glm::vec3>& poly) {
    if (poly.empty()) return glm::vec3(1e6f);
    if (poly.size() == 1) return poly[0];
    glm::vec3 best = poly[0];
    float bestD2 = 1e30f;
    for (size_t i = 0; i + 1 < poly.size(); ++i) {
        glm::vec3 a = poly[i], ab = poly[i + 1] - a;
        float len2 = glm::dot(ab, ab);
        float u = len2 > 1e-8f ? std::clamp(glm::dot(pt - a, ab) / len2, 0.f, 1.f) : 0.f;
        glm::vec3 q = a + ab * u;
        glm::vec3 d = pt - q;
        float d2 = glm::dot(d, d);
        if (d2 < bestD2) { bestD2 = d2; best = q; }
    }
    return best;
}

static float smooth01(float x) {
    float u = std::clamp(x, 0.f, 1.f);
    return u * u * (3.f - 2.f * u);
}

DebrisPhysics::DebrisPhysics() : m(std::make_unique<Impl>()) { joltInit(); }
DebrisPhysics::~DebrisPhysics() = default;
size_t DebrisPhysics::count() const { return m->pieces.size(); }
size_t DebrisPhysics::active() const { return m->nActive; }
bool DebrisPhysics::hasDestructibles() const { return !m->bodies.empty(); }
const std::vector<SplashEvent>& DebrisPhysics::splashEvents() const { return m->splashes; }

void DebrisPhysics::reset(const DebrisDesc& d, glm::vec3 meshMin, glm::vec3 meshMax, size_t hullCount) {
    resetWithDestruction(d, meshMin, meshMax, hullCount, false, 0.f, {}, {});
}

void DebrisPhysics::resetWithDestruction(const DebrisDesc& d, glm::vec3 debrisMin, glm::vec3 debrisMax,
                                         size_t hullCount, bool addGroundPlane, float groundY,
                                         const std::vector<DestructibleBodySpec>& bodies,
                                         const std::vector<FractureImpactDesc>& impacts) {
    if (m->sys) m->sys->SetContactListener(nullptr);
    m->pieces.clear();
    m->hulls.clear();
    m->hullLastHalf.clear();
    m->shapes.clear();
    m->bodies.clear();
    m->impacts.clear();
    m->camCorridor.clear();
    m->camClearance = 0.f;
    m->splashes.clear();
    m->splashSeq = 1u;
    m->hasGround = false;
    m->nActive = 0;
    m->meshMin = debrisMin;
    m->meshMax = debrisMax;
    m->gravity = d.enabled ? d.gravity : -9.81f;
    m->fracRng.seed((uint32_t)(d.seed * 7919 + 1337));

    size_t totalChunks = 0;
    for (const auto& b : bodies)
        if (b.meta) totalChunks += b.meta->chunks.size();

    const uint maxBodies = (uint)std::max<size_t>(256, (d.enabled ? (size_t)d.count : 0) + hullCount + totalChunks * 3 + 128);
    m->sys = std::make_unique<PhysicsSystem>();
    m->sys->Init(maxBodies, 0, 65536, 20480, m->bp, m->ovb, m->op);
    m->sys->SetGravity(Vec3(0, m->gravity, 0));
    m->sys->SetContactListener(&m->listener);
    if (!m->temp) m->temp = std::make_unique<TempAllocatorImpl>(64 * 1024 * 1024);
    if (!m->jobs)
        m->jobs = std::make_unique<JobSystemThreadPool>(cMaxPhysicsJobs, cMaxPhysicsBarriers,
                                                        (int)std::max(1u, std::thread::hardware_concurrency()) - 1);

    BodyInterface& bi = m->sys->GetBodyInterfaceNoLock();

    // Optional static ground collider for land destruction scenes (bridges/walls/monuments)
    if (addGroundPlane) {
        BodyCreationSettings gbs(new BoxShape(Vec3(600.f, 2.f, 600.f)), RVec3(0.f, groundY - 2.f, 0.f), Quat::sIdentity(),
                                 EMotionType::Static, Layers::STATIC_WORLD);
        gbs.mFriction = 0.75f;
        gbs.mRestitution = 0.15f;
        Body* gb = bi.CreateBody(gbs);
        bi.AddBody(gb->GetID(), EActivation::DontActivate);
        m->groundId = gb->GetID();
        m->hasGround = true;
    }

    // Legacy / secondary splinter debris particles
    if (d.enabled && d.count > 0) {
        std::mt19937 rng((uint32_t)d.seed);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        for (const DebrisEmitter& e : d.emitters)
            for (int n = 0; n < e.count; ++n) {
                Piece p;
                glm::vec3 dir = glm::normalize(glm::vec3(u(rng) * 2 - 1, u(rng) * 0.9f + 0.25f, u(rng) * 2 - 1));
                float sc = d.scale * (0.35f + std::pow(u(rng), 3.f) * 2.2f);
                if (d.explode) {
                    p.pos = e.origin + glm::vec3(u(rng) - 0.5f, u(rng), u(rng) - 0.5f) * 3.f;
                    p.scale = sc;
                    p.vel = dir * e.speed * (0.25f + u(rng) * 0.9f) / std::sqrt(sc);
                    p.start = e.startTime + u(rng) * 0.08f;
                } else {
                    float a = u(rng) * 6.2831853f, r = 6.f + std::sqrt(u(rng)) * d.spread;
                    p.pos = glm::vec3(e.origin.x + std::cos(a) * r, -0.2f, e.origin.z + std::sin(a) * r);
                    p.scale = sc * 1.4f;
                    p.vel = glm::vec3(0.f);
                    p.start = e.startTime;
                }
                glm::vec3 ax = glm::normalize(glm::vec3(u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f) + 1e-4f);
                p.rot = glm::angleAxis(u(rng) * 6.28f, ax);
                p.angVel = glm::normalize(glm::vec3(u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f) + 1e-4f) *
                           (d.explode ? 4.f + u(rng) * 10.f : 0.3f);
                (void)u(rng);
                m->pieces.push_back(p);
            }
        glm::vec3 c = (debrisMin + debrisMax) * 0.5f;
        glm::vec3 h = glm::max((debrisMax - debrisMin) * 0.5f, glm::vec3(0.02f));
        for (Piece& p : m->pieces) {
            int key = (int)std::lround(p.scale * 20.f);
            auto it = m->shapes.find(key);
            if (it == m->shapes.end()) {
                float s = std::max(0.05f, key / 20.f);
                Vec3 he = Vec3::sMax(toJ(h * s), Vec3::sReplicate(0.03f));
                RotatedTranslatedShapeSettings rts(toJ(c * s), Quat::sIdentity(), new BoxShapeSettings(he, 0.01f));
                it = m->shapes.emplace(key, rts.Create().Get()).first;
            }
            BodyCreationSettings bs(it->second, RVec3(p.pos.x, p.pos.y, p.pos.z), Quat(p.rot.x, p.rot.y, p.rot.z, p.rot.w),
                                    EMotionType::Dynamic, Layers::DEBRIS);
            bs.mLinearVelocity = toJ(p.vel);
            bs.mAngularVelocity = toJ(p.angVel);
            bs.mLinearDamping = 0.12f;
            bs.mAngularDamping = 0.05f;
            bs.mFriction = 0.6f;
            bs.mRestitution = 0.25f;
            bs.mAllowSleeping = false;
            bs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
            bs.mMassPropertiesOverride.mMass = 450.f * 8.f * h.x * h.y * h.z * p.scale * p.scale * p.scale + 0.05f;
            p.id = bi.CreateBody(bs)->GetID();
        }
    }

    // Kinematic hull boxes (cached half-extents to avoid per-frame reallocations)
    for (size_t i = 0; i < hullCount; ++i) {
        BodyCreationSettings bs(new BoxShape(Vec3(1, 1, 1)), RVec3(0, -1000.f - 10.f * i, 0), Quat::sIdentity(),
                                EMotionType::Kinematic, Layers::HULL);
        Body* b = bi.CreateBody(bs);
        bi.AddBody(b->GetID(), EActivation::Activate);
        m->hulls.push_back(b->GetID());
        m->hullLastHalf.push_back(glm::vec3(1.f));
    }

    // Destructible rigid-chunk bodies (initially intact Kinematic on Layers::HULL)
    for (const auto& spec : bodies) {
        if (!spec.meta || spec.meta->chunks.empty()) continue;
        DestructibleBodyRuntime br;
        br.spec = spec;
        br.curParent = spec.desc.transform;
        br.prevParent = spec.desc.transform;
        glm::vec3 pPos, pScale;
        glm::quat pRot;
        decomposeRigid(spec.desc.transform, pPos, pRot, pScale);

        br.chunks.reserve(spec.meta->chunks.size());
        for (const ChunkMeta& cm : spec.meta->chunks) {
            ChunkRuntime cr;
            cr.id = cm.id;
            cr.restCom = cm.restCom;
            cr.localBmin = cm.bmin;
            cr.localBmax = cm.bmax;
            cr.volume = std::max(0.02f, cm.volume);
            cr.mass = std::clamp(cr.volume * spec.desc.density, 8.f, 25000.f);
            cr.radius = std::max(0.15f, 0.5f * glm::length((cm.bmax - cm.bmin) * pScale));
            cr.initialAnchored = cm.anchored;
            cr.anchored = cm.anchored;
            cr.role = cm.role;
            cr.shape = makeChunkShape(cm, pScale);

            glm::mat4 M = spec.desc.transform * glm::translate(glm::mat4(1.f), cm.restCom);
            cr.model = M;
            cr.prev = M;
            glm::vec3 wPos = glm::vec3(M[3]);
            cr.initialAnchorWorldPos = wPos;

            BodyCreationSettings bs(cr.shape, RVec3(wPos.x, wPos.y, wPos.z), Quat(pRot.x, pRot.y, pRot.z, pRot.w),
                                    EMotionType::Kinematic, Layers::HULL);
            bs.mFriction = 0.65f;
            bs.mRestitution = 0.2f;
            Body* b = bi.CreateBody(bs);
            bi.AddBody(b->GetID(), EActivation::DontActivate);
            cr.bodyId = b->GetID();
            cr.inWorld = true;
            br.chunks.push_back(std::move(cr));
        }

        br.bonds.reserve(spec.meta->bonds.size());
        for (const BondMeta& bm : spec.meta->bonds) {
            BondRuntime bdr;
            bdr.a = bm.a;
            bdr.b = bm.b;
            bdr.contactPoint = bm.contactPoint;
            bdr.contactNormal = bm.contactNormal;
            bdr.hp = std::max(0.1f, bm.strength * spec.desc.bondStrength);
            br.bonds.push_back(bdr);
        }
        m->bodies.push_back(std::move(br));
    }

    for (const auto& imp : impacts) m->impacts.push_back({imp, false});
    if (totalChunks > 0 || m->hasGround) m->sys->OptimizeBroadPhase();
}

void DebrisPhysics::setCameraCorridor(const std::vector<glm::vec3>& corridorPts, float clearanceRadius) {
    m->camCorridor = corridorPts;
    m->camClearance = std::max(0.f, clearanceRadius);
}

void DebrisPhysics::syncPrevTransforms() {
    for (Piece& p : m->pieces) p.prev = p.model;
    for (DestructibleBodyRuntime& br : m->bodies) {
        br.prevParent = br.curParent;
        for (ChunkRuntime& cr : br.chunks) cr.prev = cr.model;
    }
}

void DebrisPhysics::step(float t, float dt, const std::vector<HullCollider>& hulls,
                         const std::function<float(float, float)>& water) {
    stepAll(t, dt, hulls, {}, water, true, false);
}

void DebrisPhysics::stepAll(float t, float dt, const std::vector<HullCollider>& hulls,
                            const std::vector<glm::mat4>& destructibleParents,
                            const std::function<float(float, float)>& water, bool oceanEnabled,
                            bool isPrewarm, glm::vec3 camPos, glm::vec3 camFwd) {
    if (!m->sys) return;
    dt = std::max(dt, 1e-5f);
    BodyInterface& bi = m->sys->GetBodyInterface();

    // 1. Move legacy kinematic ship hull colliders (only rebuild BoxShape if extents actually changed)
    for (size_t i = 0; i < hulls.size() && i < m->hulls.size(); ++i) {
        const HullCollider& hc = hulls[i];
        glm::vec3 lo = hc.bmin, hi = hc.bmax;
        hi.y = lo.y + (hi.y - lo.y) * 0.32f;
        glm::vec3 half = (hi - lo) * 0.5f * glm::vec3(0.8f, 1.f, 0.92f);
        glm::vec3 pPos, scale;
        glm::quat q;
        decomposeRigid(hc.model, pPos, q, scale);
        glm::vec3 centre = glm::vec3(hc.model * glm::vec4((lo + hi) * 0.5f, 1.f));
        glm::vec3 he = glm::max(half * scale, glm::vec3(0.1f));
        if (glm::length(he - m->hullLastHalf[i]) > 0.02f) {
            bi.SetShape(m->hulls[i], new BoxShape(toJ(he)), false, EActivation::Activate);
            m->hullLastHalf[i] = he;
        }
        bi.MoveKinematic(m->hulls[i], RVec3(centre.x, centre.y, centre.z), Quat(q.x, q.y, q.z, q.w), dt);
    }

    // 2. Update intact kinematic chunks along each destructible body's parent transform
    for (size_t biIdx = 0; biIdx < m->bodies.size(); ++biIdx) {
        DestructibleBodyRuntime& br = m->bodies[biIdx];
        br.prevParent = br.hasPrevParent ? br.curParent : (biIdx < destructibleParents.size() ? destructibleParents[biIdx] : br.spec.desc.transform);
        br.curParent = (biIdx < destructibleParents.size()) ? destructibleParents[biIdx] : br.spec.desc.transform;
        br.hasPrevParent = true;

        glm::vec3 pPos, pScale;
        glm::quat pRot;
        decomposeRigid(br.curParent, pPos, pRot, pScale);
        for (ChunkRuntime& cr : br.chunks) {
            if (cr.detached || !cr.inWorld) continue;
            glm::vec3 wp = glm::vec3(br.curParent * glm::vec4(cr.restCom, 1.f));
            bi.MoveKinematic(cr.bodyId, RVec3(wp.x, wp.y, wp.z), Quat(pRot.x, pRot.y, pRot.z, pRot.w), dt);
        }
    }

    // Helper: spawn a single chunk as a dynamic Jolt rigid body on Layers::CHUNK
    auto spawnDynamicChunk = [&](DestructibleBodyRuntime& br, ChunkRuntime& cr, glm::vec3 wPos, glm::quat wRot,
                                 glm::vec3 linVel, glm::vec3 angVel) {
        if (cr.inWorld) {
            bi.RemoveBody(cr.bodyId);
            bi.DestroyBody(cr.bodyId);
            cr.inWorld = false;
        }
        BodyCreationSettings bs(cr.shape, RVec3(wPos.x, wPos.y, wPos.z), Quat(wRot.x, wRot.y, wRot.z, wRot.w),
                                EMotionType::Dynamic, Layers::CHUNK);
        bs.mLinearVelocity = toJ(linVel);
        bs.mAngularVelocity = toJ(angVel);
        bs.mLinearDamping = 0.08f;
        bs.mAngularDamping = 0.06f;
        bs.mFriction = 0.65f;
        bs.mRestitution = 0.22f;
        bs.mAllowSleeping = false;
        bs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        bs.mMassPropertiesOverride.mMass = cr.mass;
        Body* b = bi.CreateBody(bs);
        if (b) {
            bi.AddBody(b->GetID(), EActivation::Activate);
            cr.bodyId = b->GetID();
            cr.inWorld = true;
            cr.detached = true;
            cr.islandIdx = -1;
            ++m->nActive;
        }
    };

    // 3. Process secondary high-energy impacts on compound islands -> shatter into individual chunks
    {
        std::vector<SecondaryHit> hits;
        {
            std::lock_guard<std::mutex> lk(m->listener.mtx);
            hits.swap(m->listener.hits);
        }
        for (const SecondaryHit& sh : hits) {
            for (DestructibleBodyRuntime& br : m->bodies) {
                for (IslandRuntime& isl : br.islands) {
                    if (!isl.active || isl.bodyId != sh.id || (t - isl.spawnTime) < 0.16f) continue;
                    RVec3 iPos;
                    Quat iQ;
                    bi.GetPositionAndRotation(isl.bodyId, iPos, iQ);
                    glm::vec3 wp((float)iPos.GetX(), (float)iPos.GetY(), (float)iPos.GetZ());
                    glm::quat wq(iQ.GetW(), iQ.GetX(), iQ.GetY(), iQ.GetZ());
                    glm::vec3 lv = toG(bi.GetLinearVelocity(isl.bodyId));
                    glm::vec3 av = toG(bi.GetAngularVelocity(isl.bodyId));
                    bi.RemoveBody(isl.bodyId);
                    bi.DestroyBody(isl.bodyId);
                    isl.active = false;
                    std::uniform_real_distribution<float> uu(-1.f, 1.f);
                    for (int cid : isl.chunks) {
                        ChunkRuntime& cr = br.chunks[(size_t)cid];
                        glm::vec3 offW = wq * cr.islandLocalOffset;
                        glm::vec3 cVel = lv + glm::cross(av, offW) + glm::vec3(uu(m->fracRng), std::abs(uu(m->fracRng)), uu(m->fracRng)) * 2.2f;
                        glm::vec3 cAng = av + glm::vec3(uu(m->fracRng), uu(m->fracRng), uu(m->fracRng)) * 2.5f;
                        spawnDynamicChunk(br, cr, wp + offW, wq, cVel, cAng);
                    }
                    // Break internal bonds of shattered island
                    for (BondRuntime& bd : br.bonds) {
                        bool aIn = std::find(isl.chunks.begin(), isl.chunks.end(), bd.a) != isl.chunks.end();
                        bool bIn = std::find(isl.chunks.begin(), isl.chunks.end(), bd.b) != isl.chunks.end();
                        if (aIn && bIn) bd.broken = true;
                    }
                }
            }
        }
    }

    // 4. Fire scheduled FractureImpacts whose time <= t
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    for (ImpactRuntime& ir : m->impacts) {
        if (ir.fired || t < ir.desc.time) continue;
        ir.fired = true;
        const FractureImpactDesc& imp = ir.desc;

        for (DestructibleBodyRuntime& br : m->bodies) {
            if (br.spec.desc.id != imp.targetId) continue;
            const std::string& kind = imp.kind;
            glm::vec3 dir = glm::dot(imp.localDir, imp.localDir) > 1e-6f ? glm::normalize(imp.localDir) : glm::vec3(0, -1, 0);
            glm::vec3 splitNormal = (br.spec.meta && br.spec.meta->style == "ship") ? glm::vec3(0, 0, 1)
                                  : (std::abs(dir.y) < 0.7f ? glm::normalize(glm::cross(dir, glm::vec3(0, 1, 0))) : glm::vec3(1, 0, 0));

            // 4a. Attenuate stress across structural bond graph
            for (BondRuntime& bd : br.bonds) {
                if (bd.broken) continue;
                const ChunkRuntime& ca = br.chunks[(size_t)bd.a];
                const ChunkRuntime& cb = br.chunks[(size_t)bd.b];
                float dist = glm::length(bd.contactPoint - imp.localOrigin);
                float stress = 0.f;

                if (kind == "split") {
                    float planeDist = std::abs(glm::dot(bd.contactPoint - imp.localOrigin, splitNormal));
                    if (planeDist < imp.radius * 0.55f)
                        stress = imp.damage * 2.4f * (1.f - planeDist / (imp.radius * 0.65f));
                    if (dist < imp.radius * 1.15f)
                        stress = std::max(stress, imp.damage * 1.8f * (1.f - dist / (imp.radius * 1.25f)));
                } else if (kind == "dismast") {
                    if (ca.role == "mast" || cb.role == "mast" || bd.contactPoint.y > imp.localOrigin.y - 2.5f) {
                        if (dist < imp.radius * 2.2f || (ca.role == "mast" && cb.role != "mast") || (cb.role == "mast" && ca.role != "mast"))
                            stress = imp.damage * 3.0f;
                    }
                } else if (kind == "collapse") {
                    // Preserve anchored pier-to-pier bonds; sever center span & span-to-pier joints
                    if (!(ca.initialAnchored && cb.initialAnchored)) {
                        if (dist < imp.radius * 1.65f)
                            stress = imp.damage * 2.2f * std::max(0.25f, 1.f - dist / (imp.radius * 1.9f));
                    }
                } else { // shatter / breach / crush
                    if (dist < imp.radius * 1.3f)
                        stress = imp.damage * 2.0f * (1.f - dist / (imp.radius * 1.35f));
                }
                if (stress > 0.f) {
                    bd.hp -= stress;
                    if (bd.hp <= 0.f) bd.broken = true;
                }
            }

            // 4b. Un-anchor keel/core chunks directly inside a hull split or shatter blast (NEVER un-anchor bridge piers on collapse!)
            if (kind == "split" || kind == "shatter") {
                for (ChunkRuntime& cr : br.chunks) {
                    if (cr.detached || !cr.anchored) continue;
                    if (cr.role == "pier") continue;
                    float planeDist = std::abs(glm::dot(cr.restCom - imp.localOrigin, splitNormal));
                    float dist = glm::length(cr.restCom - imp.localOrigin);
                    // On ship split: detach stern/aft half + midships blast zone so the ship visibly splits in two!
                    if (kind == "split" && (dist < imp.radius * 0.85f || glm::dot(cr.restCom - imp.localOrigin, splitNormal) < -imp.radius * 0.25f || planeDist < imp.radius * 0.35f)) {
                        cr.anchored = false;
                    } else if (kind == "shatter" && dist < imp.radius * 0.75f) {
                        cr.anchored = false;
                    }
                }
            }

            // 4c. Connectivity BFS from surviving anchored chunks across unbroken bonds
            const size_t nC = br.chunks.size();
            std::vector<std::vector<int>> adj(nC);
            for (const BondRuntime& bd : br.bonds) {
                if (bd.broken) continue;
                if (br.chunks[(size_t)bd.a].detached || br.chunks[(size_t)bd.b].detached) continue;
                adj[(size_t)bd.a].push_back(bd.b);
                adj[(size_t)bd.b].push_back(bd.a);
            }
            std::vector<uint8_t> supported(nC, 0);
            std::queue<int> q;
            for (size_t i = 0; i < nC; ++i) {
                if (!br.chunks[i].detached && br.chunks[i].anchored) {
                    supported[i] = 1;
                    q.push((int)i);
                }
            }
            while (!q.empty()) {
                int u = q.front();
                q.pop();
                for (int v : adj[(size_t)u]) {
                    if (!supported[(size_t)v]) {
                        supported[(size_t)v] = 1;
                        q.push(v);
                    }
                }
            }

            // Compute parent linear & angular velocity so detached chunks inherit exact ship motion
            glm::vec3 pPos, pPrevPos, pScale, pPrevScale;
            glm::quat pRot, pPrevRot;
            decomposeRigid(br.curParent, pPos, pRot, pScale);
            decomposeRigid(br.prevParent, pPrevPos, pPrevRot, pPrevScale);
            glm::vec3 vParent = (pPos - pPrevPos) / dt;
            glm::quat dq = pRot * glm::inverse(pPrevRot);
            if (dq.w < 0.f) dq = -dq;
            float ang = 2.f * std::acos(std::clamp(dq.w, -1.f, 1.f));
            glm::vec3 wParent = ang > 1e-4f ? (glm::normalize(glm::vec3(dq.x, dq.y, dq.z)) * (ang / dt)) : glm::vec3(0.f);
            glm::mat3 Rparent = glm::mat3_cast(pRot);

            // 4d. Partition unsupported intact chunks into connected components
            std::vector<uint8_t> visited(nC, 0);
            for (size_t i = 0; i < nC; ++i) {
                if (br.chunks[i].detached || supported[i] || visited[i]) continue;
                std::vector<int> comp;
                std::queue<int> cq;
                visited[i] = 1;
                cq.push((int)i);
                float minDist = 1e30f;
                while (!cq.empty()) {
                    int u = cq.front();
                    cq.pop();
                    comp.push_back(u);
                    minDist = std::min(minDist, glm::length(br.chunks[(size_t)u].restCom - imp.localOrigin));
                    for (int v : adj[(size_t)u]) {
                        if (!supported[(size_t)v] && !visited[(size_t)v]) {
                            visited[(size_t)v] = 1;
                            cq.push(v);
                        }
                    }
                }

                // Compute velocity kick from impact
                auto computeKick = [&](glm::vec3 restPt, float& outSpin) -> glm::vec3 {
                    glm::vec3 rel = restPt - imp.localOrigin;
                    float dist = glm::length(rel);
                    glm::vec3 rad = dist > 1e-3f ? (rel / dist) : glm::vec3(0, 1, 0);
                    float atten = std::clamp(1.25f - dist / std::max(imp.radius * 1.8f, 1.f), 0.18f, 1.f);
                    glm::vec3 kickL(0.f);
                    if (kind == "collapse") {
                        kickL = glm::vec3(rad.x * 0.25f, -0.55f, rad.z * 0.35f) * (imp.impulse * 0.28f * atten);
                        outSpin = 2.4f * atten;
                    } else if (kind == "dismast") {
                        kickL = (dir * 0.65f + glm::vec3(0.25f, 0.22f, 0.15f)) * (imp.impulse * 0.42f * atten);
                        outSpin = 3.6f * atten;
                    } else if (kind == "split") {
                        float side = glm::dot(rel, splitNormal) >= 0.f ? 1.f : -1.f;
                        kickL = (rad * 0.55f + splitNormal * (side * 0.45f) + glm::vec3(0.f, 0.42f, 0.f)) * (imp.impulse * 0.55f * atten);
                        outSpin = 4.8f * atten;
                    } else {
                        kickL = (rad * 0.72f + dir * 0.35f + glm::vec3(0.f, 0.35f, 0.f)) * (imp.impulse * 0.65f * atten);
                        outSpin = 5.6f * atten;
                    }
                    return Rparent * kickL;
                };

                bool makeIsland = br.spec.desc.clusterIslands && comp.size() >= 2 && comp.size() <= 16 && minDist > imp.radius * 0.45f;
                if (makeIsland) {
                    // Create ONE breakable Jolt StaticCompoundShape island for intact multi-chunk section
                    glm::vec3 sumPos(0.f);
                    float sumMass = 0.f;
                    for (int cid : comp) {
                        sumPos += br.chunks[(size_t)cid].restCom * br.chunks[(size_t)cid].mass;
                        sumMass += br.chunks[(size_t)cid].mass;
                    }
                    glm::vec3 islandLocalCom = sumPos / std::max(sumMass, 1e-3f);
                    StaticCompoundShapeSettings scs;
                    float maxR = 0.5f;
                    for (int cid : comp) {
                        ChunkRuntime& cr = br.chunks[(size_t)cid];
                        glm::vec3 off = (cr.restCom - islandLocalCom) * pScale;
                        cr.islandLocalOffset = off;
                        scs.AddShape(toJ(off), Quat::sIdentity(), cr.shape);
                        maxR = std::max(maxR, glm::length(off) + cr.radius);
                    }
                    auto res = scs.Create();
                    if (res.IsValid()) {
                        glm::vec3 wPos = glm::vec3(br.curParent * glm::vec4(islandLocalCom, 1.f));
                        float spin = 1.5f;
                        glm::vec3 kickW = computeKick(islandLocalCom, spin) * 0.55f;
                        glm::vec3 linVel = vParent + glm::cross(wParent, wPos - pPos) + kickW;
                        glm::vec3 angVel = wParent + glm::vec3(U(m->fracRng), U(m->fracRng), U(m->fracRng)) * (spin * 0.45f);
                        BodyCreationSettings bs(res.Get(), RVec3(wPos.x, wPos.y, wPos.z), Quat(pRot.x, pRot.y, pRot.z, pRot.w),
                                                EMotionType::Dynamic, Layers::CHUNK);
                        bs.mLinearVelocity = toJ(linVel);
                        bs.mAngularVelocity = toJ(angVel);
                        bs.mLinearDamping = 0.08f;
                        bs.mAngularDamping = 0.08f;
                        bs.mFriction = 0.65f;
                        bs.mRestitution = 0.18f;
                        bs.mAllowSleeping = false;
                        bs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
                        bs.mMassPropertiesOverride.mMass = std::clamp(sumMass, 20.f, 80000.f);
                        Body* ib = bi.CreateBody(bs);
                        if (ib) {
                            bi.AddBody(ib->GetID(), EActivation::Activate);
                            int islIdx = (int)br.islands.size();
                            IslandRuntime isl;
                            isl.active = true;
                            isl.bodyId = ib->GetID();
                            isl.chunks = comp;
                            isl.localCom = islandLocalCom;
                            isl.radius = maxR;
                            isl.spawnTime = t;
                            isl.buoyancy = br.spec.desc.buoyancy;
                            isl.floodedShip = br.spec.meta && br.spec.meta->style == "ship" && comp.size() >= 3;
                            br.islands.push_back(std::move(isl));
                            for (int cid : comp) {
                                ChunkRuntime& cr = br.chunks[(size_t)cid];
                                if (cr.inWorld) {
                                    bi.RemoveBody(cr.bodyId);
                                    bi.DestroyBody(cr.bodyId);
                                    cr.inWorld = false;
                                }
                                cr.detached = true;
                                cr.islandIdx = islIdx;
                            }
                            ++m->nActive;
                            continue;
                        }
                    }
                }

                // Individual dynamic convex chunks
                for (int cid : comp) {
                    ChunkRuntime& cr = br.chunks[(size_t)cid];
                    glm::vec3 wPos = glm::vec3(br.curParent * glm::vec4(cr.restCom, 1.f));
                    float spin = 2.5f;
                    glm::vec3 kickW = computeKick(cr.restCom, spin);
                    glm::vec3 linVel = vParent + glm::cross(wParent, wPos - pPos) + kickW +
                                       glm::vec3(U(m->fracRng), std::abs(U(m->fracRng)) * 0.5f, U(m->fracRng)) * 1.8f;
                    glm::vec3 angVel = wParent + glm::vec3(U(m->fracRng), U(m->fracRng), U(m->fracRng)) * spin;
                    spawnDynamicChunk(br, cr, wPos, pRot, linVel, angVel);
                }
            }
        }
    }

    // 5. Spawn timed small splinters/debris (pushing out of legacy hull boxes)
    struct Box { glm::vec3 c; glm::mat3 R; glm::vec3 h; };
    std::vector<Box> boxes;
    for (size_t i = 0; i < hulls.size() && i < m->hulls.size(); ++i) {
        RVec3 c = bi.GetPosition(m->hulls[i]);
        Quat q = bi.GetRotation(m->hulls[i]);
        Vec3 he = static_cast<const BoxShape*>(bi.GetShape(m->hulls[i]).GetPtr())->GetHalfExtent();
        boxes.push_back({glm::vec3((float)c.GetX(), (float)c.GetY(), (float)c.GetZ()),
                         glm::mat3_cast(glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ())), toG(he)});
    }
    for (Piece& p : m->pieces) {
        if (!p.added && t >= p.start) {
            RVec3 sp = bi.GetPosition(p.id);
            glm::vec3 wp((float)sp.GetX(), (float)sp.GetY(), (float)sp.GetZ());
            for (const Box& b : boxes) {
                glm::vec3 l = glm::transpose(b.R) * (wp - b.c);
                if (glm::any(glm::greaterThan(glm::abs(l), b.h + glm::vec3(0.5f)))) continue;
                float side = l.x >= 0.f ? 1.f : -1.f;
                l.x = side * (b.h.x + 0.6f + 0.5f * p.scale);
                wp = b.c + b.R * l;
                glm::vec3 v = toG(bi.GetLinearVelocity(p.id));
                glm::vec3 lv = glm::transpose(b.R) * v;
                lv.x = side * std::max(std::abs(lv.x), glm::length(v) * 0.6f);
                bi.SetPositionAndRotation(p.id, RVec3(wp.x, wp.y, wp.z), bi.GetRotation(p.id), EActivation::DontActivate);
                bi.SetLinearVelocity(p.id, toJ(b.R * lv));
                break;
            }
            bi.AddBody(p.id, EActivation::Activate);
            p.added = true;
            ++m->nActive;
        }
    }

    // 6. Archimedes buoyancy + water drag + ballistic water-crossing splash detector
    const Vec3 g(0, m->gravity, 0);
    if (oceanEnabled) {
        auto emitSplash = [&](glm::vec3 pos, float impactSpeed, float radius) {
            if (m->splashes.size() >= 96) {
                // Evict oldest expired splash if full
                auto it = std::min_element(m->splashes.begin(), m->splashes.end(),
                                           [](const SplashEvent& a, const SplashEvent& b) { return a.startTime < b.startTime; });
                if (it != m->splashes.end() && (t - it->startTime) > 1.8f) m->splashes.erase(it);
                else return;
            }
            for (const SplashEvent& ex : m->splashes) {
                if (std::fabs(t - ex.startTime) < 0.14f && glm::length(glm::vec2(pos.x - ex.pos.x, pos.z - ex.pos.z)) < 2.2f)
                    return;
            }
            SplashEvent ev;
            ev.pos = pos;
            ev.speed = std::clamp(impactSpeed, 3.5f, 24.f);
            ev.radius = std::clamp(radius, 0.9f, 5.2f);
            ev.startTime = t;
            ev.seed = m->splashSeq++ * 2654435761u;
            m->splashes.push_back(ev);
        };
        auto checkSplash = [&](BodyID id, float& lastY, float rad, float minScaleWeight) {
            RVec3 pos = bi.GetCenterOfMassPosition(id);
            float curY = (float)pos.GetY();
            float x = (float)pos.GetX(), z = (float)pos.GetZ();
            float wh = water(x, z);
            if (lastY < 1e5f && lastY >= wh + 0.05f && curY < wh + 0.05f) {
                float vy = (float)bi.GetLinearVelocity(id).GetY();
                if (vy < -2.5f) emitSplash(glm::vec3(x, wh, z), -vy * minScaleWeight, rad * 1.45f);
            }
            lastY = curY;
        };
        auto applyWater = [&](BodyID id, float radius, float buoyancy, float linDrag, float angDrag) {
            RVec3 pos = bi.GetCenterOfMassPosition(id);
            float x = (float)pos.GetX(), z = (float)pos.GetZ();
            float h = water(x, z);
            if ((float)pos.GetY() - radius > h) return;
            const float e = 0.6f;
            glm::vec3 n = glm::normalize(glm::vec3(-(water(x + e, z) - water(x - e, z)), 2.f * e,
                                                   -(water(x, z + e) - water(x, z - e))));
            bi.ApplyBuoyancyImpulse(id, RVec3(x, h, z), toJ(n), buoyancy, linDrag, angDrag, Vec3::sZero(), g, dt);
        };
        for (Piece& p : m->pieces)
            if (p.added) {
                if (p.scale >= 0.72f) checkSplash(p.id, p.lastY, p.scale * 1.3f, 0.85f);
                applyWater(p.id, 2.5f * p.scale, 1.9f, 1.4f, 0.8f);
            }
        for (DestructibleBodyRuntime& br : m->bodies) {
            for (ChunkRuntime& cr : br.chunks)
                if (cr.detached && cr.inWorld && cr.islandIdx < 0) {
                    checkSplash(cr.bodyId, cr.lastY, cr.radius * 1.35f, 1.15f);
                    applyWater(cr.bodyId, cr.radius * 1.4f, br.spec.desc.buoyancy, 1.35f, 0.9f);
                }
            for (IslandRuntime& isl : br.islands) {
                if (!isl.active) continue;
                checkSplash(isl.bodyId, isl.lastY, isl.radius * 1.6f, 1.25f);
                float buoy = isl.buoyancy;
                if (isl.floodedShip) {
                    // Flooded broken hull section gradually loses buoyancy so it lists and sinks dramatically
                    float age = std::max(0.f, t - isl.spawnTime);
                    buoy = glm::mix(buoy, 0.72f, std::clamp(age / 2.2f, 0.f, 1.f));
                }
                applyWater(isl.bodyId, isl.radius * 1.3f, buoy, 1.5f, 1.1f);
            }
        }
    }

    // 6b. Prewarm camera-corridor carving: steer airborne chunks & splinters radially out of the fly-through tunnel
    //     BEFORE slow-mo opens, so debris hovers thrillingly around the lens without popping or clipping.
    if (isPrewarm && m->camClearance > 0.f && !m->camCorridor.empty()) {
        auto steerClear = [&](BodyID id, float bodyRadius, float idxSeed) {
            RVec3 rp = bi.GetPosition(id);
            glm::vec3 wp((float)rp.GetX(), (float)rp.GetY(), (float)rp.GetZ());
            glm::vec3 q = closestOnPolyline(wp, m->camCorridor);
            glm::vec3 diff = wp - q;
            float dist = glm::length(diff);
            float req = m->camClearance + bodyRadius * 0.55f;
            if (dist >= req) return;
            glm::vec3 dir = dist > 1e-3f ? (diff / dist)
                                         : glm::normalize(glm::vec3(std::cos(idxSeed), 0.35f, std::sin(idxSeed)));
            float push = (req - dist) * 0.35f;
            glm::vec3 np = wp + dir * push;
            bi.SetPositionAndRotation(id, RVec3(np.x, np.y, np.z), bi.GetRotation(id), EActivation::Activate);
            glm::vec3 v = toG(bi.GetLinearVelocity(id));
            float vn = glm::dot(v, dir);
            if (vn < 3.5f) bi.SetLinearVelocity(id, toJ(v + dir * (3.5f - vn) * 0.65f));
        };
        for (size_t i = 0; i < m->pieces.size(); ++i)
            if (m->pieces[i].added) steerClear(m->pieces[i].id, 0.35f * m->pieces[i].scale, (float)i * 1.618f);
        for (const DestructibleBodyRuntime& br : m->bodies) {
            for (size_t i = 0; i < br.chunks.size(); ++i)
                if (br.chunks[i].detached && br.chunks[i].inWorld && br.chunks[i].islandIdx < 0)
                    steerClear(br.chunks[i].bodyId, br.chunks[i].radius, (float)i * 2.399f);
            for (size_t i = 0; i < br.islands.size(); ++i)
                if (br.islands[i].active)
                    steerClear(br.islands[i].bodyId, br.islands[i].radius, (float)i * 3.141f);
        }
    }

    // 7. Step Jolt simulation (single substep for ultra-slow-mo dt so chunks glide smoothly with zero jitter)
    int colSteps = dt > 0.015f ? 2 : 1;
    if (m->nActive > 0) m->sys->Update(dt, colSteps, m->temp.get(), m->jobs.get());

    // 7b. Live near-lens safety guard for large dynamic chunks/islands (prevents backface clipping into near-plane)
    if (!isPrewarm && m->camClearance > 0.f && glm::length(camPos) < 1e5f) {
        glm::vec3 fwd = glm::dot(camFwd, camFwd) > 1e-6f ? glm::normalize(camFwd) : glm::vec3(0, 0, 1);
        auto guardBody = [&](BodyID id, float bodyRadius, float idxSeed) {
            RVec3 rp = bi.GetPosition(id);
            glm::vec3 wp((float)rp.GetX(), (float)rp.GetY(), (float)rp.GetZ());
            float minR = std::max(1.1f, bodyRadius * 0.52f + 0.55f);
            glm::vec3 rel = wp - camPos;
            float dist = glm::length(rel);
            if (dist >= minR) return;
            glm::vec3 lat = rel - fwd * glm::dot(rel, fwd);
            glm::vec3 dir = glm::length(lat) > 1e-3f ? glm::normalize(lat)
                                                     : glm::normalize(glm::cross(fwd, glm::vec3(0, 1, 0)) * (std::sin(idxSeed) >= 0.f ? 1.f : -1.f));
            glm::vec3 np = camPos + fwd * glm::dot(rel, fwd) + dir * minR;
            bi.SetPositionAndRotation(id, RVec3(np.x, np.y, np.z), bi.GetRotation(id), EActivation::Activate);
        };
        for (const DestructibleBodyRuntime& br : m->bodies) {
            for (size_t i = 0; i < br.chunks.size(); ++i)
                if (br.chunks[i].detached && br.chunks[i].inWorld && br.chunks[i].islandIdx < 0)
                    guardBody(br.chunks[i].bodyId, br.chunks[i].radius, (float)i * 2.399f);
            for (size_t i = 0; i < br.islands.size(); ++i)
                if (br.islands[i].active)
                    guardBody(br.islands[i].bodyId, br.islands[i].radius, (float)i * 3.141f);
        }
    }

    // 8. Extract render transforms for splinters (with smooth near-lens scale taper when camClearance > 0)
    const bool taperSplinters = !isPrewarm && m->camClearance > 0.f && glm::length(camPos) < 1e5f;
    const float spHi = std::max(0.95f, m->camClearance * 0.78f), spLo = 0.45f;
    for (Piece& p : m->pieces) {
        p.prev = p.model;
        if (!p.added) {
            p.model = glm::mat4(0.f);
            continue;
        }
        RVec3 pos;
        Quat q;
        bi.GetPositionAndRotation(p.id, pos, q);
        glm::vec3 wp((float)pos.GetX(), (float)pos.GetY(), (float)pos.GetZ());
        float visSc = p.scale;
        if (taperSplinters) {
            float d = glm::length(wp - camPos);
            if (d < spHi) visSc *= smooth01((d - spLo) / std::max(spHi - spLo, 0.05f));
        }
        glm::mat4 M = visSc > 1e-4f
                          ? (glm::translate(glm::mat4(1.f), wp) *
                             glm::mat4_cast(glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ())) *
                             glm::scale(glm::mat4(1.f), glm::vec3(visSc)))
                          : glm::mat4(0.f);
        if (p.prev[3][3] == 0.f) p.prev = M;
        p.model = M;
    }

    // 9. Extract render transforms for all destructible chunks (intact, dynamic single, or compound island)
    for (DestructibleBodyRuntime& br : m->bodies) {
        glm::vec3 pPos, pScale;
        glm::quat pRot;
        decomposeRigid(br.curParent, pPos, pRot, pScale);
        glm::mat4 scaleM = glm::scale(glm::mat4(1.f), pScale);

        for (ChunkRuntime& cr : br.chunks) {
            cr.prev = cr.model;
            if (!cr.detached) {
                cr.model = br.curParent * glm::translate(glm::mat4(1.f), cr.restCom);
            } else if (cr.islandIdx >= 0 && br.islands[(size_t)cr.islandIdx].active) {
                const IslandRuntime& isl = br.islands[(size_t)cr.islandIdx];
                RVec3 pos;
                Quat q;
                bi.GetPositionAndRotation(isl.bodyId, pos, q);
                glm::mat4 M = glm::translate(glm::mat4(1.f), glm::vec3((float)pos.GetX(), (float)pos.GetY(), (float)pos.GetZ())) *
                              glm::mat4_cast(glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ())) *
                              glm::translate(glm::mat4(1.f), cr.islandLocalOffset) * scaleM;
                cr.model = M;
            } else if (cr.inWorld) {
                RVec3 pos;
                Quat q;
                bi.GetPositionAndRotation(cr.bodyId, pos, q);
                cr.model = glm::translate(glm::mat4(1.f), glm::vec3((float)pos.GetX(), (float)pos.GetY(), (float)pos.GetZ())) *
                           glm::mat4_cast(glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ())) * scaleM;
            }
            if (cr.prev[3][3] == 0.f) cr.prev = cr.model;
        }
    }
}

void DebrisPhysics::write(glm::mat4* inst2) const {
    for (size_t i = 0; i < m->pieces.size(); ++i) {
        inst2[i * 2 + 0] = m->pieces[i].model;
        inst2[i * 2 + 1] = m->pieces[i].prev;
    }
}

void DebrisPhysics::writeDestructibles(glm::mat4* inst2) const {
    for (const DestructibleBodyRuntime& br : m->bodies) {
        uint32_t base = br.spec.instanceOffset;
        for (size_t i = 0; i < br.chunks.size(); ++i) {
            inst2[(base + i) * 2 + 0] = br.chunks[i].model;
            inst2[(base + i) * 2 + 1] = br.chunks[i].prev;
        }
    }
}

DestructionFrameMetrics DebrisPhysics::metrics(int frame, float t, uint32_t activeDeformZones) const {
    DestructionFrameMetrics out{};
    out.frame = frame;
    out.time = t;
    out.activeDeformZones = activeDeformZones;
    for (const DestructibleBodyRuntime& br : m->bodies) {
        out.totalChunks += (uint32_t)br.chunks.size();
        out.totalBonds += (uint32_t)br.bonds.size();
        for (const BondRuntime& bd : br.bonds)
            if (bd.broken) ++out.brokenBonds;
        for (const IslandRuntime& isl : br.islands)
            if (isl.active) ++out.activeIslands;
        for (const ChunkRuntime& cr : br.chunks) {
            glm::vec3 expectedIntact = glm::vec3(br.curParent * glm::vec4(cr.restCom, 1.f));
            glm::vec3 curPos = glm::vec3(cr.model[3]);
            if (cr.detached) {
                ++out.detachedChunks;
                out.maxChunkDisplacement = std::max(out.maxChunkDisplacement, glm::length(curPos - expectedIntact));
            } else if (cr.anchored && !br.spec.desc.floatOnOcean) {
                out.maxAnchorDrift = std::max(out.maxAnchorDrift, glm::length(curPos - cr.initialAnchorWorldPos));
            }
        }
    }
    return out;
}
