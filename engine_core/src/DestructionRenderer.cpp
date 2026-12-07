#include "DestructionRenderer.hpp"

#include "GltfLoader.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

static glm::vec3 jv3(const json& j, glm::vec3 def = glm::vec3(0.f)) {
    if (!j.is_array() || j.size() < 3) return def;
    return {j[0].get<float>(), j[1].get<float>(), j[2].get<float>()};
}

static fs::path resolvePath(const std::string& root, const std::string& p) {
    fs::path fp(p);
    return fp.is_absolute() ? fp : (fs::path(root) / fp);
}

static FracturedAssetMeta loadChunksJson(const fs::path& path, const std::string& id) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open chunks.json: " + path.string());
    json j = json::parse(f);
    FracturedAssetMeta m;
    m.id = id;
    m.style = j.value("style", "stone");
    m.bmin = jv3(j.value("bmin", json()));
    m.bmax = jv3(j.value("bmax", json()));
    m.exteriorMaterialCount = j.value("exterior_material_count", 1);
    m.interiorMaterialIndex = j.value("interior_material_index", m.exteriorMaterialCount);
    for (const auto& jc : j.value("chunks", json::array())) {
        ChunkMeta cm;
        cm.id = jc.value("id", (int)m.chunks.size());
        cm.nodeIndex = jc.value("node_index", cm.id);
        cm.restCom = jv3(jc.value("rest_com", json()));
        cm.bmin = jv3(jc.value("bmin", json()));
        cm.bmax = jv3(jc.value("bmax", json()));
        cm.volume = jc.value("volume", 0.2f);
        cm.anchored = jc.value("anchored", false);
        cm.role = jc.value("role", "body");
        for (const auto& hp : jc.value("hull_points", json::array())) cm.hullPoints.push_back(jv3(hp));
        m.chunks.push_back(std::move(cm));
    }
    for (const auto& jb : j.value("bonds", json::array())) {
        BondMeta bm;
        bm.a = jb.value("a", 0);
        bm.b = jb.value("b", 0);
        bm.contactPoint = jv3(jb.value("contact_point", json()));
        bm.contactNormal = jv3(jb.value("contact_normal", json()), glm::vec3(0, 1, 0));
        bm.area = jb.value("area", 1.f);
        bm.strength = jb.value("strength", 1.f);
        if (bm.a >= 0 && bm.b >= 0 && bm.a < (int)m.chunks.size() && bm.b < (int)m.chunks.size())
            m.bonds.push_back(bm);
    }
    return m;
}

static float smoothstep01(float x) {
    x = std::clamp(x, 0.f, 1.f);
    return x * x * (3.f - 2.f * x);
}

static glm::mat4 evalOceanTransform(const DestructibleInstanceDesc& d, float t, bool oceanEnabled,
                                    const std::function<float(float, float)>& water) {
    glm::mat4 M = d.transform;
    if (!d.floatOnOcean) {
        if (glm::dot(d.velocity, d.velocity) > 1e-6f) M[3] += glm::vec4(d.velocity * t, 0.f);
        return M;
    }
    glm::vec3 p = glm::vec3(M[3]) + d.velocity * t;
    float h = oceanEnabled ? water(p.x, p.z) : 0.f;
    float e = std::max(0.2f, d.floatSpan);
    float hx = oceanEnabled ? (water(p.x + e, p.z) - water(p.x - e, p.z)) : 0.f;
    float hz = oceanEnabled ? (water(p.x, p.z + e) - water(p.x, p.z - e)) : 0.f;
    glm::vec3 n = glm::normalize(glm::vec3(-hx, 2.f * e, -hz));
    glm::vec3 axis = glm::cross(glm::vec3(0, 1, 0), n);
    float ang = std::asin(std::clamp(glm::length(axis), 0.f, 1.f)) * 0.8f;
    glm::mat4 tilt = glm::length(axis) > 1e-5f ? glm::rotate(glm::mat4(1.f), ang, glm::normalize(axis)) : glm::mat4(1.f);
    glm::mat4 T = glm::translate(glm::mat4(1.f), glm::vec3(p.x, p.y + h, p.z));
    glm::mat4 local = M;
    local[3] = glm::vec4(0, 0, 0, 1);
    return T * tilt * local;
}

}  // namespace

uint32_t DestructionRenderer::maxChunkInstances(const SceneDesc& scene, const std::string& root) const {
    std::map<std::string, uint32_t> countByAsset;
    for (const auto& [id, fa] : scene.fracturedAssets) {
        uint32_t cnt = fa.chunkCount > 0 ? (uint32_t)fa.chunkCount : 0u;
        if (cnt == 0u && !fa.chunksJson.empty()) {
            std::ifstream f(resolvePath(root, fa.chunksJson));
            if (f) {
                json j = json::parse(f);
                cnt = (uint32_t)j.value("total_chunks", (int)j.value("chunks", json::array()).size());
            }
        }
        countByAsset[id] = cnt;
    }
    uint32_t maxChunks = 0;
    for (const ShotDesc& sh : scene.shots) {
        uint32_t n = 0;
        for (const DestructibleInstanceDesc& di : sh.destructibles) {
            auto it = countByAsset.find(di.asset);
            if (it != countByAsset.end()) n += it->second;
        }
        maxChunks = std::max(maxChunks, n);
    }
    return maxChunks;
}

void DestructionRenderer::initDeformBuffer(VkCore& vk, uint32_t totalInstanceCapacity) {
    metaCapacity = std::max(1u, totalInstanceCapacity);
    VkDeviceSize bytes = sizeof(DeformBufferHeader) + (VkDeviceSize)metaCapacity * sizeof(glm::vec4);
    deformBuffer = vk.createBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, BufferMem::HostUpload, "buffers");
    auto* hdr = static_cast<DeformBufferHeader*>(deformBuffer.mapped);
    std::memset(hdr, 0, sizeof(DeformBufferHeader));
    hdr->header = glm::uvec4(0u, metaCapacity, 0u, 0u);
    auto* metas = reinterpret_cast<glm::vec4*>(static_cast<uint8_t*>(deformBuffer.mapped) + sizeof(DeformBufferHeader));
    for (uint32_t i = 0; i < metaCapacity; ++i) metas[i] = glm::vec4(0.f, 0.f, 0.f, -1.f);
}

void DestructionRenderer::loadFracturedAssets(VkCore& vk, const SceneDesc& scene, const std::string& root) {
    for (const auto& [id, fa] : scene.fracturedAssets) {
        fs::path glbPath = resolvePath(root, fa.glb);
        fs::path jsonPath = resolvePath(root, fa.chunksJson);
        FracturedGpuAsset ga;
        ga.desc = fa;
        ga.meta = loadChunksJson(jsonPath, id);

        GltfSceneNodes nodes = loadGltfNodes(glbPath.string());
        std::vector<Vertex> allVerts;
        std::vector<uint32_t> allIndices;
        ga.chunks.resize(ga.meta.chunks.size());

        for (size_t ci = 0; ci < ga.meta.chunks.size(); ++ci) {
            int ni = ga.meta.chunks[ci].nodeIndex;
            if (ni < 0 || ni >= (int)nodes.nodes.size()) continue;
            const GltfNodeMesh& nm = nodes.nodes[(size_t)ni];
            ChunkDrawRange cdr;
            cdr.firstIndex = (uint32_t)allIndices.size();
            for (const GltfPrimitive& prim : nm.primitives) {
                ChunkSubPart sp;
                sp.firstIndex = (uint32_t)allIndices.size();
                sp.indexCount = (uint32_t)prim.mesh.indices.size();
                sp.materialIndex = prim.material >= 0 ? prim.material : 0;
                uint32_t vBase = (uint32_t)allVerts.size();
                allVerts.insert(allVerts.end(), prim.mesh.vertices.begin(), prim.mesh.vertices.end());
                for (uint32_t idx : prim.mesh.indices) allIndices.push_back(vBase + idx);
                cdr.parts.push_back(sp);
            }
            cdr.totalIndexCount = (uint32_t)allIndices.size() - cdr.firstIndex;
            ga.chunks[ci] = std::move(cdr);
        }

        if (allVerts.empty() || allIndices.empty())
            throw std::runtime_error("fractured asset has empty geometry: " + glbPath.string());

        ga.vbo = vk.createBuffer(allVerts.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, BufferMem::DeviceLocal, "buffers");
        ga.ibo = vk.createBuffer(allIndices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, BufferMem::DeviceLocal, "buffers");
        vk.upload(ga.vbo, allVerts.data(), allVerts.size() * sizeof(Vertex));
        vk.upload(ga.ibo, allIndices.data(), allIndices.size() * sizeof(uint32_t));

        std::printf("[engine] fractured %-12s %zu chunks, %zu bonds, %zu tris (1 VBO/IBO)\n", id.c_str(),
                    ga.meta.chunks.size(), ga.meta.bonds.size(), allIndices.size() / 3);
        assets[id] = std::move(ga);
    }
}

uint32_t DestructionRenderer::setupDestructibles(const ShotDesc& shot, const std::vector<DeformableDrawRef>& draws,
                                                 uint32_t chunkInstanceOffset, DebrisPhysics& physics, glm::mat4* inst2,
                                                 const std::vector<HullCollider>& staticHulls, glm::vec3 debrisMin,
                                                 glm::vec3 debrisMax) {
    activeBodies.clear();
    activeShotStatsIdx = -1;

    // Reset DeformBuffer header & EVERY instanceDeformMeta slot on every shot change (#28: no cross-shot leakage!)
    auto* hdr = static_cast<DeformBufferHeader*>(deformBuffer.mapped);
    auto* metas = reinterpret_cast<glm::vec4*>(static_cast<uint8_t*>(deformBuffer.mapped) + sizeof(DeformBufferHeader));
    if (hdr && metas) {
        hdr->header = glm::uvec4(0u, metaCapacity, 0u, 0u);
        for (uint32_t i = 0; i < metaCapacity; ++i) metas[i] = glm::vec4(0.f, 0.f, 0.f, -1.f);
        // Tag any regular draws that opted into GPU plastic deformation
        for (const DeformableDrawRef& dr : draws) {
            if (dr.deformGroup < 0) continue;
            for (uint32_t i = 0; i < dr.instanceCount && dr.firstInstance + i < metaCapacity; ++i)
                metas[dr.firstInstance + i] = glm::vec4(0.f, 0.f, 0.f, (float)dr.deformGroup);
        }
    }

    uint32_t off = chunkInstanceOffset;
    std::vector<DestructibleBodySpec> specs;
    bool anyFloat = false;
    for (const DestructibleInstanceDesc& di : shot.destructibles) {
        auto it = assets.find(di.asset);
        if (it == assets.end()) {
            std::fprintf(stderr, "[engine] warning: fractured asset '%s' not loaded, skipped\n", di.asset.c_str());
            continue;
        }
        const FracturedGpuAsset& ga = it->second;
        ActiveBody ab;
        ab.desc = di;
        ab.asset = &ga;
        ab.instanceOffset = off;
        ab.curParent = di.transform;
        if (di.floatOnOcean) anyFloat = true;

        for (size_t ci = 0; ci < ga.meta.chunks.size(); ++ci) {
            uint32_t slot = off + (uint32_t)ci;
            glm::mat4 M = di.transform * glm::translate(glm::mat4(1.f), ga.meta.chunks[ci].restCom);
            inst2[slot * 2 + 0] = M;
            inst2[slot * 2 + 1] = M;
            if (metas && slot < metaCapacity)
                metas[slot] = glm::vec4(ga.meta.chunks[ci].restCom, (float)di.deformGroup);
        }
        specs.push_back({di, &ga.meta, off});
        off += (uint32_t)ga.meta.chunks.size();
        activeBodies.push_back(std::move(ab));
    }

    if (!activeBodies.empty() || !shot.deformations.empty()) {
        ShotStats ss;
        ss.shotId = shot.id;
        ss.floatOnOcean = anyFloat;
        activeShotStatsIdx = (int)allShotStats.size();
        allShotStats.push_back(std::move(ss));
    }

    if (!specs.empty()) {
        bool addGround = !shot.ocean.enabled;
        physics.resetWithDestruction(shot.debris, debrisMin, debrisMax, staticHulls.size(), addGround, -0.3f, specs,
                                     shot.fractureImpacts);
    }
    return off;
}

void DestructionRenderer::stepDestruction(const ShotDesc& shot, int frame, float t, float dt, DebrisPhysics& physics,
                                          glm::mat4* inst2, uint32_t debrisOffset,
                                          const std::vector<HullCollider>& staticHulls,
                                          const std::function<float(float, float)>& water, bool recordStats,
                                          bool isPrewarm, glm::vec3 camPos, glm::vec3 camFwd) {
    // 1. Evaluate active GPU plastic deformation zones at t and t - dt
    uint32_t activeZones = 0;
    auto* hdr = static_cast<DeformBufferHeader*>(deformBuffer.mapped);
    if (hdr) {
        float tPrev = std::max(0.f, t - dt);
        for (const DeformationDesc& df : shot.deformations) {
            if (activeZones >= MAX_DEFORM_ZONES) break;
            if (t < df.time && tPrev < df.time) continue;
            float ramp = std::max(df.rampDuration, 1e-3f);
            float prog = smoothstep01((t - df.time) / ramp);
            float prevProg = t > 0.f ? smoothstep01((tPrev - df.time) / ramp) : 0.f;
            float age = std::max(0.f, t - df.time);
            float ember = (t >= df.time && df.emberDecay > 0.f) ? std::exp(-age * df.emberDecay) : 0.f;
            glm::vec3 dir = glm::dot(df.localDir, df.localDir) > 1e-6f ? glm::normalize(df.localDir) : glm::vec3(0, -1, 0);

            DeformZoneGPU z{};
            z.localCenterRadius = glm::vec4(df.localCenter, std::max(df.radius, 0.1f));
            z.localDirDepth = glm::vec4(dir, df.depth);
            z.params = glm::vec4(prog, df.charStrength, df.buckleFreq, ember);
            z.prevParams = glm::vec4(prevProg, df.lipHeight, (float)df.style, (float)df.deformGroup);
            hdr->zones[activeZones++] = z;
        }
        hdr->header.x = activeZones;
    }

    if (activeBodies.empty()) {
        if (recordStats && activeShotStatsIdx >= 0) {
            DestructionFrameMetrics fm{};
            fm.frame = frame;
            fm.time = t;
            fm.activeDeformZones = activeZones;
            allShotStats[(size_t)activeShotStatsIdx].frames.push_back(fm);
        }
        return;
    }

    // 2. Compute parent transforms for each destructible body (floating ocean heave/pitch + velocity, or static)
    std::vector<glm::mat4> parents;
    parents.reserve(activeBodies.size());
    for (ActiveBody& ab : activeBodies) {
        ab.curParent = evalOceanTransform(ab.desc, t, shot.ocean.enabled, water);
        parents.push_back(ab.curParent);
    }

    // 3. Step unified Jolt world (destructibles + hulls + debris) and write matrices
    physics.stepAll(t, dt, staticHulls, parents, water, shot.ocean.enabled, isPrewarm, camPos, camFwd);
    physics.writeDestructibles(inst2);
    if (shot.debris.enabled && physics.count() > 0) physics.write(inst2 + (size_t)debrisOffset * 2);

    if (recordStats && activeShotStatsIdx >= 0) {
        allShotStats[(size_t)activeShotStatsIdx].frames.push_back(physics.metrics(frame, t, activeZones));
    }
}

void DestructionRenderer::syncPrevTransforms(const ShotDesc& shot, DebrisPhysics& physics, glm::mat4* inst2,
                                             uint32_t debrisOffset) {
    physics.syncPrevTransforms();
    physics.writeDestructibles(inst2);
    if (shot.debris.enabled && physics.count() > 0) physics.write(inst2 + (size_t)debrisOffset * 2);
}

void DestructionRenderer::drawDestructibles(VkCommandBuffer cb, bool shadowPass,
                                            const std::function<void(const std::string&)>& bindMaterial) const {
    VkDeviceSize zero = 0;
    for (const ActiveBody& ab : activeBodies) {
        const FracturedGpuAsset& ga = *ab.asset;
        vkCmdBindVertexBuffers(cb, 0, 1, &ga.vbo.buffer, &zero);
        vkCmdBindIndexBuffer(cb, ga.ibo.buffer, 0, VK_INDEX_TYPE_UINT32);
        const int intIdx = ga.meta.interiorMaterialIndex;
        for (size_t ci = 0; ci < ga.chunks.size(); ++ci) {
            const ChunkDrawRange& cdr = ga.chunks[ci];
            if (cdr.totalIndexCount == 0) continue;
            uint32_t instIdx = ab.instanceOffset + (uint32_t)ci;
            if (shadowPass) {
                vkCmdDrawIndexed(cb, cdr.totalIndexCount, 1, cdr.firstIndex, 0, instIdx);
                continue;
            }
            for (const ChunkSubPart& sp : cdr.parts) {
                if (sp.indexCount == 0) continue;
                std::string matKey;
                if (sp.materialIndex >= intIdx) {
                    matKey = ga.desc.interiorMaterial;
                } else if (!ga.desc.multiPartPrefix.empty()) {
                    matKey = ga.desc.multiPartPrefix + "#" + std::to_string(sp.materialIndex);
                } else {
                    matKey = ga.desc.exteriorMaterial;
                }
                bindMaterial(matKey);
                vkCmdDrawIndexed(cb, sp.indexCount, 1, sp.firstIndex, 0, instIdx);
            }
        }
    }
}

void DestructionRenderer::collectWakes(std::vector<WakeShipInfo>& out) const {
    for (const ActiveBody& ab : activeBodies) {
        const FracturedGpuAsset& ga = *ab.asset;
        glm::vec3 ext = ga.meta.bmax - ga.meta.bmin;
        if (!ab.desc.floatOnOcean && ga.meta.style != "bridge") continue;
        const glm::mat4& M = ab.curParent;
        glm::vec3 p = glm::vec3(M * glm::vec4((ga.meta.bmin.x + ga.meta.bmax.x) * 0.5f, 0.f,
                                              (ga.meta.bmin.z + ga.meta.bmax.z) * 0.5f, 1.f));
        glm::vec3 h = glm::vec3(M * glm::vec4(0, 0, 1, 0));
        glm::vec2 hd = glm::length(glm::vec2(h.x, h.z)) > 1e-4f ? glm::normalize(glm::vec2(h.x, h.z)) : glm::vec2(0, 1);
        float s = glm::length(glm::vec3(M[2]));
        WakeShipInfo w;
        w.posXZ = {p.x, p.z};
        w.headingXZ = hd;
        w.halfLen = ext.z * 0.5f * s;
        w.halfBeam = ext.x * 0.5f * s * 0.62f;
        w.speed = glm::length(ab.desc.velocity);
        out.push_back(w);
    }
}

void DestructionRenderer::writeStats(const std::string& reportDir) const {
    if (allShotStats.empty()) return;
    fs::path dir(reportDir);
    fs::create_directories(dir);
    json jShots = json::array();
    for (const ShotStats& ss : allShotStats) {
        json jFrames = json::array();
        for (const DestructionFrameMetrics& fm : ss.frames) {
            jFrames.push_back({{"frame", fm.frame},
                               {"time", fm.time},
                               {"total_chunks", fm.totalChunks},
                               {"detached_chunks", fm.detachedChunks},
                               {"total_bonds", fm.totalBonds},
                               {"broken_bonds", fm.brokenBonds},
                               {"active_islands", fm.activeIslands},
                               {"active_deform_zones", fm.activeDeformZones},
                               {"max_chunk_displacement_m", fm.maxChunkDisplacement},
                               {"max_anchor_drift_m", fm.maxAnchorDrift}});
        }
        jShots.push_back({{"shot_id", ss.shotId}, {"float_on_ocean", ss.floatOnOcean}, {"frames", jFrames}});
    }
    json doc = {{"version", 1}, {"shots", jShots}};
    std::ofstream f(dir / "destruction_stats.json");
    if (f) f << doc.dump(2);
}

void DestructionRenderer::destroy(VkCore& vk) {
    for (auto& [id, ga] : assets) {
        vk.destroyBuffer(ga.vbo);
        vk.destroyBuffer(ga.ibo);
    }
    assets.clear();
    activeBodies.clear();
    vk.destroyBuffer(deformBuffer);
    metaCapacity = 0;
}
