#include "DebrisPhysics.hpp"

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <random>
#include <thread>

using namespace JPH;

namespace {
namespace Layers {
constexpr ObjectLayer HULL = 0, DEBRIS = 1, COUNT = 2;
}
namespace BPLayers {
constexpr BroadPhaseLayer HULL(0), DEBRIS(1);
constexpr uint COUNT = 2;
}
class BPInterface final : public BroadPhaseLayerInterface {
public:
    uint GetNumBroadPhaseLayers() const override { return BPLayers::COUNT; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override { return l == Layers::HULL ? BPLayers::HULL : BPLayers::DEBRIS; }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(BroadPhaseLayer l) const override { return l == BPLayers::HULL ? "HULL" : "DEBRIS"; }
#endif
};
class ObjVsBP final : public ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(ObjectLayer a, BroadPhaseLayer b) const override {
        return (a == Layers::DEBRIS) != (b == BPLayers::DEBRIS);   // debris <-> hull only
    }
};
class ObjPair final : public ObjectLayerPairFilter {
public:
    // splinters hit hulls; piece-vs-piece contacts are skipped (900 pieces leave one 3 m blast volume together)
    bool ShouldCollide(ObjectLayer a, ObjectLayer b) const override { return a != b; }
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

struct Piece {
    glm::vec3 pos, vel, angVel;
    glm::quat rot;
    float scale, start;
    BodyID id;
    bool added = false;
    glm::mat4 model{0.f}, prev{0.f};
};
}  // namespace

struct DebrisPhysics::Impl {
    BPInterface bp;
    ObjVsBP ovb;
    ObjPair op;
    std::unique_ptr<PhysicsSystem> sys;
    std::unique_ptr<TempAllocatorImpl> temp;
    std::unique_ptr<JobSystemThreadPool> jobs;
    std::vector<Piece> pieces;
    std::vector<BodyID> hulls;
    std::map<int, RefConst<Shape>> shapes;   // quantised scale -> shared box
    glm::vec3 meshMin{0.f}, meshMax{0.f};
    size_t nActive = 0;
    float gravity = -9.81f;
    bool ocean = true;
};

DebrisPhysics::DebrisPhysics() : m(std::make_unique<Impl>()) { joltInit(); }
DebrisPhysics::~DebrisPhysics() = default;
size_t DebrisPhysics::count() const { return m->pieces.size(); }
size_t DebrisPhysics::active() const { return m->nActive; }

void DebrisPhysics::reset(const DebrisDesc& d, glm::vec3 meshMin, glm::vec3 meshMax, size_t hullCount) {
    m->pieces.clear();
    m->hulls.clear();
    m->shapes.clear();
    m->nActive = 0;
    m->meshMin = meshMin;
    m->meshMax = meshMax;
    m->gravity = d.gravity;
    const uint maxBodies = (uint)(d.count + hullCount + 64);
    m->sys = std::make_unique<PhysicsSystem>();
    m->sys->Init(maxBodies, 0, 65536, 20480, m->bp, m->ovb, m->op);
    m->sys->SetGravity(Vec3(0, d.gravity, 0));
    if (!m->temp) m->temp = std::make_unique<TempAllocatorImpl>(64 * 1024 * 1024);
    if (!m->jobs)
        m->jobs = std::make_unique<JobSystemThreadPool>(cMaxPhysicsJobs, cMaxPhysicsBarriers,
                                                        (int)std::max(1u, std::thread::hardware_concurrency()) - 1);
    // same spawn distribution as the former GPU emitter, so shots keep their look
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
    // shapes: debris box around the mesh bounds, shared per 5 % scale step
    glm::vec3 c = (meshMin + meshMax) * 0.5f, h = glm::max((meshMax - meshMin) * 0.5f, glm::vec3(0.02f));
    BodyInterface& bi = m->sys->GetBodyInterfaceNoLock();
    for (Piece& p : m->pieces) {
        int key = (int)std::lround(p.scale * 20.f);
        auto it = m->shapes.find(key);
        if (it == m->shapes.end()) {
            float s = key / 20.f;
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
        bs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        bs.mMassPropertiesOverride.mMass = 450.f * 8.f * h.x * h.y * h.z * p.scale * p.scale * p.scale + 0.05f;   // oak-ish
        p.id = bi.CreateBody(bs)->GetID();
    }
    for (size_t i = 0; i < hullCount; ++i) {   // kinematic hull boxes, moved every step
        BodyCreationSettings bs(new BoxShape(Vec3(1, 1, 1)), RVec3(0, -1000.f - 10.f * i, 0), Quat::sIdentity(),
                                EMotionType::Kinematic, Layers::HULL);
        Body* b = bi.CreateBody(bs);
        bi.AddBody(b->GetID(), EActivation::Activate);
        m->hulls.push_back(b->GetID());
    }
}

void DebrisPhysics::step(float t, float dt, const std::vector<HullCollider>& hulls,
                         const std::function<float(float, float)>& water) {
    if (!m->sys) return;
    BodyInterface& bi = m->sys->GetBodyInterface();
    for (size_t i = 0; i < hulls.size() && i < m->hulls.size(); ++i) {
        const HullCollider& hc = hulls[i];
        // hull = lower 32 % of the ship's bounds (below the rail), slightly narrowed
        glm::vec3 lo = hc.bmin, hi = hc.bmax;
        hi.y = lo.y + (hi.y - lo.y) * 0.32f;
        glm::vec3 half = (hi - lo) * 0.5f * glm::vec3(0.8f, 1.f, 0.92f);
        glm::vec3 scale(glm::length(glm::vec3(hc.model[0])), glm::length(glm::vec3(hc.model[1])), glm::length(glm::vec3(hc.model[2])));
        glm::vec3 centre = glm::vec3(hc.model * glm::vec4((lo + hi) * 0.5f, 1.f));
        glm::mat3 R(glm::vec3(hc.model[0]) / scale.x, glm::vec3(hc.model[1]) / scale.y, glm::vec3(hc.model[2]) / scale.z);
        glm::quat q = glm::quat_cast(R);
        bi.SetShape(m->hulls[i], new BoxShape(toJ(glm::max(half * scale, glm::vec3(0.1f)))), false, EActivation::Activate);
        bi.MoveKinematic(m->hulls[i], RVec3(centre.x, centre.y, centre.z), Quat(q.x, q.y, q.z, q.w), dt);
    }
    struct Box { glm::vec3 c; glm::mat3 R; glm::vec3 h; };
    std::vector<Box> boxes;
    for (size_t i = 0; i < hulls.size() && i < m->hulls.size(); ++i) {
        RVec3 c = bi.GetPosition(m->hulls[i]);
        Quat q = bi.GetRotation(m->hulls[i]);
        Vec3 he = static_cast<const BoxShape*>(bi.GetShape(m->hulls[i]).GetPtr())->GetHalfExtent();
        boxes.push_back({glm::vec3((float)c.GetX(), (float)c.GetY(), (float)c.GetZ()),
                         glm::mat3_cast(glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ())), toG(he)});
    }
    for (Piece& p : m->pieces)
        if (!p.added && t >= p.start) {
            // a hit blows splinters out of the hull side: spawn just outside the struck planking, moving outward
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
    // Archimedes buoyancy + water drag against the local ocean surface
    const Vec3 g(0, m->gravity, 0);
    for (Piece& p : m->pieces) {
        if (!p.added) continue;
        RVec3 pos = bi.GetCenterOfMassPosition(p.id);
        float x = (float)pos.GetX(), z = (float)pos.GetZ();
        float h = water(x, z);
        if ((float)pos.GetY() - 2.5f * p.scale > h) continue;
        const float e = 0.6f;
        glm::vec3 n = glm::normalize(glm::vec3(-(water(x + e, z) - water(x - e, z)), 2.f * e, -(water(x, z + e) - water(x, z - e))));
        bi.ApplyBuoyancyImpulse(p.id, RVec3(x, h, z), toJ(n), 1.9f, 1.4f, 0.8f, Vec3::sZero(), g, dt);
    }
    if (m->nActive) {
        const int sub = 2;
        m->sys->Update(dt, sub, m->temp.get(), m->jobs.get());
    }
    for (Piece& p : m->pieces) {
        p.prev = p.model;
        if (!p.added) {
            p.model = glm::mat4(0.f);
            continue;
        }
        RVec3 pos;
        Quat q;
        bi.GetPositionAndRotation(p.id, pos, q);
        glm::mat4 M = glm::translate(glm::mat4(1.f), glm::vec3((float)pos.GetX(), (float)pos.GetY(), (float)pos.GetZ())) *
                      glm::mat4_cast(glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ())) * glm::scale(glm::mat4(1.f), glm::vec3(p.scale));
        if (p.prev[3][3] == 0.f) p.prev = M;
        p.model = M;
    }
}

void DebrisPhysics::write(glm::mat4* inst2) const {
    for (size_t i = 0; i < m->pieces.size(); ++i) {
        inst2[i * 2 + 0] = m->pieces[i].model;
        inst2[i * 2 + 1] = m->pieces[i].prev;
    }
}
