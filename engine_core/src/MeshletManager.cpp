#include "MeshletManager.hpp"

#include "GltfLoader.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;

static constexpr char MAGIC[4] = {'M', 'S', 'H', 'L'};
static constexpr uint32_t VERSION = 1;

uint32_t MeshletMesh::maxTierMeshlets() const {
    uint32_t m = 0;
    for (auto& t : tiers) m = std::max(m, t.meshletCount);
    return m;
}

MeshletMesh MeshletManager::build(const MeshData& src, const std::string& sourceHash) {
    auto t0 = std::chrono::steady_clock::now();
    MeshletMesh out;
    out.sourceHash = sourceHash;
    out.sourceTriangles = src.indices.size() / 3;

    // weld duplicate vertices, then optimise LOD0 for vertex cache and fetch
    std::vector<uint32_t> remap(src.vertices.size());
    size_t vcount = meshopt_generateVertexRemap(remap.data(), src.indices.data(), src.indices.size(), src.vertices.data(),
                                                src.vertices.size(), sizeof(Vertex));
    out.vertices.resize(vcount);
    std::vector<uint32_t> lod0(src.indices.size());
    meshopt_remapIndexBuffer(lod0.data(), src.indices.data(), src.indices.size(), remap.data());
    meshopt_remapVertexBuffer(out.vertices.data(), src.vertices.data(), src.vertices.size(), sizeof(Vertex), remap.data());
    meshopt_optimizeVertexCache(lod0.data(), lod0.data(), lod0.size(), vcount);
    meshopt_optimizeVertexFetch(out.vertices.data(), lod0.data(), lod0.size(), out.vertices.data(), vcount, sizeof(Vertex));

    const float* pos = &out.vertices[0].pos.x;
    const float scale = meshopt_simplifyScale(pos, vcount, sizeof(Vertex));
    glm::vec3 bmin(1e30f), bmax(-1e30f);
    for (auto& v : out.vertices) { bmin = glm::min(bmin, v.pos); bmax = glm::max(bmax, v.pos); }
    glm::vec3 c = (bmin + bmax) * 0.5f;
    float r = 0.f;
    for (auto& v : out.vertices) r = std::max(r, glm::length(v.pos - c));
    out.sphere = glm::vec4(c, r);

    std::vector<uint32_t> prev = lod0;
    float accumulatedError = 0.f;
    for (uint32_t tier = 0; tier < MESHLET_TIERS; ++tier) {
        std::vector<uint32_t> idx;
        float err = 0.f;
        if (tier == 0) idx = lod0;
        else {
            // 50%, 25%, 12.5% of LOD0's triangles; each tier simplifies the previous one
            size_t target = (lod0.size() / 3 >> tier) * 3;
            idx.resize(prev.size());
            float resultErr = 0.f;
            size_t n = meshopt_simplify(idx.data(), prev.data(), prev.size(), pos, vcount, sizeof(Vertex), target, 1.f, 0,
                                        &resultErr);
            if (n > target * 11 / 10)   // topology-limited: let it remove more aggressively
                n = meshopt_simplifySloppy(idx.data(), prev.data(), prev.size(), pos, vcount, sizeof(Vertex), target, 1.f,
                                           &resultErr);
            idx.resize(n);
            meshopt_optimizeVertexCache(idx.data(), idx.data(), idx.size(), vcount);
            accumulatedError += resultErr * scale;
            err = accumulatedError;
            prev = idx;
        }
        size_t maxM = meshopt_buildMeshletsBound(idx.size(), MESHLET_MAX_VERTICES, MESHLET_MAX_TRIANGLES);
        std::vector<meshopt_Meshlet> ml(maxM);
        std::vector<uint32_t> mlVerts(maxM * MESHLET_MAX_VERTICES);
        std::vector<uint8_t> mlTris(maxM * MESHLET_MAX_TRIANGLES * 3);
        size_t count = meshopt_buildMeshlets(ml.data(), mlVerts.data(), mlTris.data(), idx.data(), idx.size(), pos, vcount,
                                             sizeof(Vertex), MESHLET_MAX_VERTICES, MESHLET_MAX_TRIANGLES, 0.25f);
        MeshletTier t;
        t.firstMeshlet = (uint32_t)out.meshlets.size();
        t.meshletCount = (uint32_t)count;
        t.triangles = (uint32_t)(idx.size() / 3);
        t.error = err;
        for (size_t i = 0; i < count; ++i) {
            const meshopt_Meshlet& m = ml[i];
            meshopt_Bounds b = meshopt_computeMeshletBounds(&mlVerts[m.vertex_offset], &mlTris[m.triangle_offset],
                                                            m.triangle_count, pos, vcount, sizeof(Vertex));
            MeshletGPU g;
            g.sphere = glm::vec4(b.center[0], b.center[1], b.center[2], b.radius);
            g.cone = glm::vec4(b.cone_axis[0], b.cone_axis[1], b.cone_axis[2], b.cone_cutoff);
            g.apex = glm::vec4(b.cone_apex[0], b.cone_apex[1], b.cone_apex[2], (float)tier);
            g.range = glm::uvec4((uint32_t)out.indices.size(), m.triangle_count * 3, m.vertex_count, m.triangle_count);
            for (uint32_t k = 0; k < m.triangle_count * 3; ++k)
                out.indices.push_back(mlVerts[m.vertex_offset + mlTris[m.triangle_offset + k]]);
            out.meshlets.push_back(g);
        }
        out.tiers.push_back(t);
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[meshlet] built %zu meshlets over %u tiers from %zu tris in %.2f s\n", out.meshlets.size(), MESHLET_TIERS,
                out.sourceTriangles, sec);
    for (uint32_t i = 0; i < out.tiers.size(); ++i)
        std::printf("[meshlet]   tier %u: %7u tris, %5u meshlets, error %.4f\n", i, out.tiers[i].triangles,
                    out.tiers[i].meshletCount, out.tiers[i].error);
    return out;
}

template <class T> static void wr(std::ofstream& f, const T& v) { f.write((const char*)&v, sizeof(T)); }
template <class T> static void wrv(std::ofstream& f, const std::vector<T>& v) {
    uint64_t n = v.size();
    wr(f, n);
    f.write((const char*)v.data(), (std::streamsize)(n * sizeof(T)));
}
template <class T> static bool rd(std::ifstream& f, T& v) { return (bool)f.read((char*)&v, sizeof(T)); }
template <class T> static bool rdv(std::ifstream& f, std::vector<T>& v) {
    uint64_t n;
    if (!rd(f, n) || n > (1ull << 32)) return false;
    v.resize(n);
    return (bool)f.read((char*)v.data(), (std::streamsize)(n * sizeof(T)));
}

void MeshletManager::write(const std::string& path, const MeshletMesh& m) {
    fs::create_directories(fs::path(path).parent_path());
    std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + path);
        f.write(MAGIC, 4);
        wr(f, VERSION);
        char hash[16] = {};
        std::memcpy(hash, m.sourceHash.data(), std::min<size_t>(16, m.sourceHash.size()));
        f.write(hash, 16);
        wr(f, MESHLET_MAX_VERTICES);
        wr(f, MESHLET_MAX_TRIANGLES);
        wr(f, (uint64_t)m.sourceTriangles);
        wr(f, m.sphere);
        wrv(f, m.tiers);
        wrv(f, m.meshlets);
        wrv(f, m.vertices);
        wrv(f, m.indices);
    }
    fs::rename(tmp, path);
}

bool MeshletManager::read(const std::string& path, MeshletMesh& m) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4];
    uint32_t ver, mv, mt;
    char hash[17] = {};
    uint64_t st;
    if (!f.read(magic, 4) || std::memcmp(magic, MAGIC, 4) || !rd(f, ver) || ver != VERSION) return false;
    if (!f.read(hash, 16) || !rd(f, mv) || !rd(f, mt) || !rd(f, st) || !rd(f, m.sphere)) return false;
    if (mv != MESHLET_MAX_VERTICES || mt != MESHLET_MAX_TRIANGLES) return false;
    m.sourceHash = hash;
    m.sourceTriangles = st;
    return rdv(f, m.tiers) && rdv(f, m.meshlets) && rdv(f, m.vertices) && rdv(f, m.indices) && m.tiers.size() == MESHLET_TIERS;
}

bool MeshletManager::loadOrBuild(const std::string& glb, const std::string& cachePath, MeshletMesh& out, MeshData& plain) {
    std::string hash = hashFile(glb);
    if (!cachePath.empty() && read(cachePath, out) && out.sourceHash == hash) {
        std::printf("[meshlet] cache hit %s (%zu meshlets, %zu source tris)\n", cachePath.c_str(), out.meshlets.size(),
                    out.sourceTriangles);
        return true;
    }
    GltfModel model = loadGltf(glb, false);
    MeshData merged = model.merged();
    if (merged.indices.size() / 3 <= MESHLET_MIN_TRIANGLES) {
        plain = std::move(merged);
        return false;
    }
    out = build(merged, hash);
    if (!cachePath.empty()) {
        write(cachePath, out);
        std::printf("[meshlet] cached -> %s\n", cachePath.c_str());
    }
    return true;
}

MeshletGpuMesh MeshletManager::upload(VkCore& vk, MeshletMesh&& m) {
    MeshletGpuMesh g;
    g.vbo = vk.createBuffer(m.vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, false, "meshlet_mesh");
    g.ibo = vk.createBuffer(m.indices.size() * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, false, "meshlet_mesh");
    g.meshlets = vk.createBuffer(m.meshlets.size() * sizeof(MeshletGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, "meshlet_mesh");
    std::vector<glm::vec4> tiers;
    for (auto& t : m.tiers) tiers.push_back(glm::vec4((float)t.firstMeshlet, (float)t.meshletCount, t.error, (float)t.triangles));
    g.tiers = vk.createBuffer(tiers.size() * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, "meshlet_mesh");
    vk.upload(g.vbo, m.vertices.data(), m.vertices.size() * sizeof(Vertex));
    vk.upload(g.ibo, m.indices.data(), m.indices.size() * 4);
    vk.upload(g.meshlets, m.meshlets.data(), m.meshlets.size() * sizeof(MeshletGPU));
    vk.upload(g.tiers, tiers.data(), tiers.size() * sizeof(glm::vec4));
    g.slots = m.maxTierMeshlets();
    g.cpu = std::move(m);
    g.cpu.vertices.clear();
    g.cpu.vertices.shrink_to_fit();
    g.cpu.indices.clear();
    g.cpu.indices.shrink_to_fit();
    return g;
}

void MeshletManager::destroy(VkCore& vk, MeshletGpuMesh& g) {
    for (Buffer* b : {&g.vbo, &g.ibo, &g.meshlets, &g.tiers}) vk.destroyBuffer(*b);
}
