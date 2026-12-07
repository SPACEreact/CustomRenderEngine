// Jolt Physics rigid-body debris: splinters and planks thrown by cannon hits collide with each other and with the
// (moving) ship hulls, fall under gravity and float on the FFT ocean with Archimedes buoyancy and water drag.
// The simulation runs on the CPU job system and writes model / previous-model matrices into the instance buffer.
#pragma once
#include "scene.hpp"

#include <functional>
#include <memory>
#include <vector>

struct HullCollider {   // one ship this frame: world transform + hull box in mesh space
    glm::mat4 model;
    glm::vec3 bmin, bmax;
};

class DebrisPhysics {
public:
    DebrisPhysics();
    ~DebrisPhysics();
    // meshMin/meshMax: debris mesh bounds (mesh space); spawn data mirrors the old GPU emitter distribution
    void reset(const DebrisDesc& d, glm::vec3 meshMin, glm::vec3 meshMax, size_t hullCount);
    void step(float t, float dt, const std::vector<HullCollider>& hulls, const std::function<float(float, float)>& water);
    // writes model + prevModel (2 x mat4 per instance)
    void write(glm::mat4* inst2) const;
    size_t count() const;
    size_t active() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};
