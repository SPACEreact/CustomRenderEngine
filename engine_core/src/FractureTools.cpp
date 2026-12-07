#include "FractureTools.hpp"

#include "GltfLoader.hpp"
#include "scene.hpp"

#include <glm/glm.hpp>
#include <meshoptimizer.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr int FRACTURE_FORMAT_VERSION = 1;
constexpr float PLANE_EPS = 1e-5f;

struct SrcTri {
    Vertex v[3];
    int mat = 0;
    glm::vec3 bmin{1e30f}, bmax{-1e30f};
};

struct Plane {
    glm::vec3 n{0, 1, 0}; // outward unit normal of cell; inside is dot(p, n) <= d
    float d = 0.f;
    int neighbor = -1;
};

struct CutSeg {
    glm::vec3 a, b;
};

struct ChunkResult {
    int siteIndex = -1;
    bool valid = false;
    glm::vec3 restCom{0.f};
    glm::vec3 localBmin{1e30f}, localBmax{-1e30f};
    glm::vec3 worldBmin{1e30f}, worldBmax{-1e30f};
    float volume = 0.f;
    float surfaceArea = 0.f;
    bool anchored = false;
    std::string role = "body";
    // triangles grouped by material index (0..M-1 exterior, M = fracture_interior)
    std::map<int, MeshData> byMat;
    std::vector<glm::vec3> hullPoints;
    // neighbor siteIndex -> accumulated cut area, weighted midpoint sum, weight sum, outward normal
    struct NeighborContact {
        float area = 0.f;
        glm::vec3 ptSum{0.f};
        float ptWeight = 0.f;
        glm::vec3 normal{0, 1, 0};
    };
    std::map<int, NeighborContact> contacts;
};

static std::string toLower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

static std::string inferStyle(const std::string& requested, const std::string& inputPath, glm::vec3 ext) {
    std::string st = toLower(requested);
    if (!st.empty() && st != "auto") return st;
    std::string fn = toLower(fs::path(inputPath).filename().string());
    if (fn.find("galleon") != std::string::npos || fn.find("ship") != std::string::npos || fn.find("frigate") != std::string::npos)
        return "ship";
    if (fn.find("bridge") != std::string::npos || fn.find("viaduct") != std::string::npos) return "bridge";
    if (fn.find("wall") != std::string::npos || fn.find("pillar") != std::string::npos ||
        fn.find("monument") != std::string::npos || fn.find("lighthouse") != std::string::npos)
        return "masonry";
    if (fn.find("crate") != std::string::npos || fn.find("plank") != std::string::npos || fn.find("wood") != std::string::npos)
        return "wood";
    if (fn.find("metal") != std::string::npos || fn.find("iron") != std::string::npos) return "metal";
    if (ext.x > ext.y * 2.2f && ext.x > ext.z * 2.2f) return "bridge";
    return "stone";
}

static Vertex lerpVert(const Vertex& a, const Vertex& b, float t) {
    Vertex o{};
    o.pos = glm::mix(a.pos, b.pos, t);
    glm::vec3 n = glm::mix(a.normal, b.normal, t);
    o.normal = glm::dot(n, n) > 1e-12f ? glm::normalize(n) : a.normal;
    o.uv = glm::mix(a.uv, b.uv, t);
    glm::vec3 tg = glm::mix(glm::vec3(a.tangent), glm::vec3(b.tangent), t);
    o.tangent = glm::vec4(glm::dot(tg, tg) > 1e-12f ? glm::normalize(tg) : glm::vec3(a.tangent), a.tangent.w);
    return o;
}

// Crack-free (zero T-junction) adaptive midpoint subdivision on edges exceeding maxEdge.
static void subdivideMesh(MeshData& mesh, float maxEdge, size_t triCap) {
    if (maxEdge <= 0.05f || mesh.indices.size() / 3 >= triCap) return;
    const float maxEdgeSq = maxEdge * maxEdge;
    for (int pass = 0; pass < 4; ++pass) {
        size_t nTris = mesh.indices.size() / 3;
        if (nTris >= triCap) break;
        std::unordered_map<uint64_t, uint32_t> edgeMid;
        edgeMid.reserve(nTris * 2);
        auto edgeKey = [](uint32_t a, uint32_t b) -> uint64_t {
            if (a > b) std::swap(a, b);
            return ((uint64_t)a << 32) | (uint64_t)b;
        };
        size_t longEdges = 0;
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            uint32_t idx[3] = {mesh.indices[i], mesh.indices[i + 1], mesh.indices[i + 2]};
            for (int e = 0; e < 3; ++e) {
                uint32_t a = idx[e], b = idx[(e + 1) % 3];
                glm::vec3 d = mesh.vertices[b].pos - mesh.vertices[a].pos;
                if (glm::dot(d, d) > maxEdgeSq) {
                    uint64_t k = edgeKey(a, b);
                    if (edgeMid.find(k) == edgeMid.end()) {
                        uint32_t mv = (uint32_t)mesh.vertices.size();
                        mesh.vertices.push_back(lerpVert(mesh.vertices[a], mesh.vertices[b], 0.5f));
                        edgeMid.emplace(k, mv);
                        ++longEdges;
                    }
                }
            }
        }
        if (longEdges == 0) break;

        std::vector<uint32_t> nextIdx;
        nextIdx.reserve(mesh.indices.size() * 2);
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            uint32_t v0 = mesh.indices[i], v1 = mesh.indices[i + 1], v2 = mesh.indices[i + 2];
            auto findMid = [&](uint32_t a, uint32_t b) -> int64_t {
                auto it = edgeMid.find(edgeKey(a, b));
                return it != edgeMid.end() ? (int64_t)it->second : -1;
            };
            int64_t m01 = findMid(v0, v1), m12 = findMid(v1, v2), m20 = findMid(v2, v0);
            int mask = (m01 >= 0 ? 1 : 0) | (m12 >= 0 ? 2 : 0) | (m20 >= 0 ? 4 : 0);
            auto push = [&](uint32_t a, uint32_t b, uint32_t c) {
                nextIdx.push_back(a);
                nextIdx.push_back(b);
                nextIdx.push_back(c);
            };
            if (mask == 0) {
                push(v0, v1, v2);
            } else if (mask == 7) {
                uint32_t a = (uint32_t)m01, b = (uint32_t)m12, c = (uint32_t)m20;
                push(v0, a, c);
                push(a, v1, b);
                push(c, b, v2);
                push(a, b, c);
            } else if (mask == 1 || mask == 2 || mask == 4) {
                // rotate so split edge is (v0, v1)
                uint32_t a = v0, b = v1, c = v2, m = (uint32_t)m01;
                if (mask == 2) { a = v1; b = v2; c = v0; m = (uint32_t)m12; }
                else if (mask == 4) { a = v2; b = v0; c = v1; m = (uint32_t)m20; }
                push(a, m, c);
                push(m, b, c);
            } else {
                // 2 split edges: rotate so unsplit edge is (b, c)
                uint32_t a = v0, b = v1, c = v2, mab = (uint32_t)m01, mca = (uint32_t)m20;
                if (mask == 3) { a = v1; b = v2; c = v0; mab = (uint32_t)m12; mca = (uint32_t)m01; }
                else if (mask == 6) { a = v2; b = v0; c = v1; mab = (uint32_t)m20; mca = (uint32_t)m12; }
                push(a, mab, mca);
                // split quad (mab, b, c, mca) along shorter diagonal
                glm::vec3 d1 = mesh.vertices[b].pos - mesh.vertices[mca].pos;
                glm::vec3 d2 = mesh.vertices[c].pos - mesh.vertices[mab].pos;
                if (glm::dot(d1, d1) <= glm::dot(d2, d2)) {
                    push(mab, b, mca);
                    push(mca, b, c);
                } else {
                    push(mab, b, c);
                    push(mab, c, mca);
                }
            }
        }
        mesh.indices.swap(nextIdx);
        if (mesh.indices.size() / 3 >= triCap) break;
    }
}

// Clip a 3D convex polygon against dot(p, n) <= d; returns true if polygon survives.
static bool clipPoly3D(std::vector<glm::vec3>& poly, const glm::vec3& n, float d) {
    if (poly.size() < 3) return false;
    std::vector<glm::vec3> out;
    out.reserve(poly.size() + 2);
    size_t sz = poly.size();
    for (size_t i = 0; i < sz; ++i) {
        const glm::vec3& a = poly[i];
        const glm::vec3& b = poly[(i + 1) % sz];
        float da = glm::dot(a, n) - d;
        float db = glm::dot(b, n) - d;
        bool ina = da <= PLANE_EPS;
        bool inb = db <= PLANE_EPS;
        if (ina) out.push_back(a);
        if (ina != inb) {
            float denom = da - db;
            float t = std::abs(denom) > 1e-12f ? std::clamp(da / denom, 0.f, 1.f) : 0.5f;
            out.push_back(glm::mix(a, b, t));
        }
    }
    if (out.size() < 3) {
        poly.clear();
        return false;
    }
    poly.swap(out);
    return true;
}

// Exact Voronoi cell polyhedron obtained by clipping the expanded mesh AABB against neighbor bisectors.
// Gives both the exact tight cell AABB and the exact minimal list of active neighbor clipping planes.
struct CellHull {
    std::vector<Plane> activePlanes;
    glm::vec3 bmin{1e30f}, bmax{-1e30f};
};

static CellHull buildVoronoiCellHull(int siteIdx, const std::vector<glm::vec3>& sites, const glm::vec3& metricScale,
                                     glm::vec3 meshMin, glm::vec3 meshMax) {
    glm::vec3 pad = glm::max((meshMax - meshMin) * 0.02f, glm::vec3(0.05f));
    glm::vec3 lo = meshMin - pad, hi = meshMax + pad;

    // 6 faces of the bounding box (CCW viewed from outside)
    struct PolyFace {
        std::vector<glm::vec3> pts;
        Plane plane;
    };
    std::vector<PolyFace> faces = {
        {{{hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z}, {hi.x, hi.y, hi.z}, {hi.x, lo.y, hi.z}}, {{1, 0, 0}, hi.x, -1}},
        {{{lo.x, lo.y, hi.z}, {lo.x, hi.y, hi.z}, {lo.x, hi.y, lo.z}, {lo.x, lo.y, lo.z}}, {{-1, 0, 0}, -lo.x, -1}},
        {{{lo.x, hi.y, lo.z}, {lo.x, hi.y, hi.z}, {hi.x, hi.y, hi.z}, {hi.x, hi.y, lo.z}}, {{0, 1, 0}, hi.y, -1}},
        {{{lo.x, lo.y, hi.z}, {lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, lo.y, hi.z}}, {{0, -1, 0}, -lo.y, -1}},
        {{{lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z}, {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}}, {{0, 0, 1}, hi.z, -1}},
        {{{hi.x, lo.y, lo.z}, {lo.x, lo.y, lo.z}, {lo.x, hi.y, lo.z}, {hi.x, hi.y, lo.z}}, {{0, 0, -1}, -lo.z, -1}},
    };

    const glm::vec3 si = sites[siteIdx];
    const glm::vec3 siS = si * metricScale;

    struct Cand {
        Plane pl;
        float distFromSite;
    };
    std::vector<Cand> cands;
    cands.reserve(sites.size());
    for (int j = 0; j < (int)sites.size(); ++j) {
        if (j == siteIdx) continue;
        glm::vec3 sjS = sites[j] * metricScale;
        glm::vec3 diffS = sjS - siS;
        if (glm::dot(diffS, diffS) < 1e-10f) continue;
        glm::vec3 midS = 0.5f * (siS + sjS);
        // Plane in mesh space: dot(p * metricScale - midS, diffS) <= 0
        glm::vec3 nRaw = diffS * metricScale;
        float nLen = glm::length(nRaw);
        if (nLen < 1e-10f) continue;
        Plane pl;
        pl.n = nRaw / nLen;
        pl.d = glm::dot(midS, diffS) / nLen;
        pl.neighbor = j;
        float dist = pl.d - glm::dot(si, pl.n);
        cands.push_back({pl, dist});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.distFromSite < b.distFromSite; });

    for (const Cand& c : cands) {
        // Quick AABB reject: if the farthest corner of current faces is already inside the plane, skip
        float maxDot = -1e30f;
        for (const auto& f : faces)
            for (const auto& p : f.pts) maxDot = std::max(maxDot, glm::dot(p, c.pl.n) - c.pl.d);
        if (maxDot <= PLANE_EPS) continue;

        // Clip all surviving faces and collect intersection points for the new face on plane c.pl
        std::vector<glm::vec3> newFacePts;
        std::vector<PolyFace> nextFaces;
        nextFaces.reserve(faces.size() + 1);
        for (auto& f : faces) {
            std::vector<glm::vec3> orig = f.pts;
            size_t sz = orig.size();
            for (size_t i = 0; i < sz; ++i) {
                const glm::vec3& a = orig[i];
                const glm::vec3& b = orig[(i + 1) % sz];
                float da = glm::dot(a, c.pl.n) - c.pl.d;
                float db = glm::dot(b, c.pl.n) - c.pl.d;
                if ((da <= PLANE_EPS) != (db <= PLANE_EPS)) {
                    float denom = da - db;
                    float t = std::abs(denom) > 1e-12f ? std::clamp(da / denom, 0.f, 1.f) : 0.5f;
                    newFacePts.push_back(glm::mix(a, b, t));
                } else if (std::abs(da) <= PLANE_EPS) {
                    newFacePts.push_back(a);
                }
            }
            if (clipPoly3D(f.pts, c.pl.n, c.pl.d)) nextFaces.push_back(std::move(f));
        }

        // Deduplicate and radially sort newFacePts on plane c.pl
        std::vector<glm::vec3> uniq;
        for (const auto& p : newFacePts) {
            bool dup = false;
            for (const auto& q : uniq)
                if (glm::dot(p - q, p - q) < 1e-8f) { dup = true; break; }
            if (!dup) uniq.push_back(p);
        }
        if (uniq.size() >= 3) {
            glm::vec3 ctr(0.f);
            for (const auto& p : uniq) ctr += p;
            ctr /= (float)uniq.size();
            glm::vec3 ref = std::abs(c.pl.n.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
            glm::vec3 U = glm::normalize(glm::cross(ref, c.pl.n));
            glm::vec3 V = glm::cross(c.pl.n, U);
            std::sort(uniq.begin(), uniq.end(), [&](const glm::vec3& a, const glm::vec3& b) {
                glm::vec3 da = a - ctr, db = b - ctr;
                return std::atan2(glm::dot(da, V), glm::dot(da, U)) < std::atan2(glm::dot(db, V), glm::dot(db, U));
            });
            nextFaces.push_back({std::move(uniq), c.pl});
        }
        faces.swap(nextFaces);
        if (faces.empty()) break;
    }

    CellHull out;
    for (const auto& f : faces) {
        if (f.plane.neighbor >= 0) out.activePlanes.push_back(f.plane);
        for (const auto& p : f.pts) {
            out.bmin = glm::min(out.bmin, p);
            out.bmax = glm::max(out.bmax, p);
        }
    }
    return out;
}

// Clip a Vertex polygon against dot(v.pos, n) <= d; records directed cut segment (pEnter -> pExit)
// giving exact outward CCW winding on the cap face (+n).
static bool clipVertexPoly(std::vector<Vertex>& poly, const Plane& pl, bool& hadCut, CutSeg& seg) {
    hadCut = false;
    if (poly.size() < 3) return false;
    bool anyIn = false, anyOut = false;
    std::vector<float> dists(poly.size());
    for (size_t i = 0; i < poly.size(); ++i) {
        float d = glm::dot(poly[i].pos, pl.n) - pl.d;
        dists[i] = d;
        if (d <= PLANE_EPS) anyIn = true;
        else anyOut = true;
    }
    if (!anyIn) {
        poly.clear();
        return false;
    }
    if (!anyOut) return true;

    std::vector<Vertex> out;
    out.reserve(poly.size() + 2);
    bool gotExit = false, gotEnter = false;
    glm::vec3 pExit(0.f), pEnter(0.f);
    size_t sz = poly.size();
    for (size_t i = 0; i < sz; ++i) {
        size_t j = (i + 1) % sz;
        float da = dists[i], db = dists[j];
        bool ina = da <= PLANE_EPS, inb = db <= PLANE_EPS;
        if (ina) out.push_back(poly[i]);
        if (ina && !inb) {
            float denom = da - db;
            float t = std::abs(denom) > 1e-12f ? std::clamp(da / denom, 0.f, 1.f) : 0.5f;
            Vertex m = lerpVert(poly[i], poly[j], t);
            out.push_back(m);
            pExit = m.pos;
            gotExit = true;
        } else if (!ina && inb) {
            float denom = da - db;
            float t = std::abs(denom) > 1e-12f ? std::clamp(da / denom, 0.f, 1.f) : 0.5f;
            Vertex m = lerpVert(poly[i], poly[j], t);
            out.push_back(m);
            pEnter = m.pos;
            gotEnter = true;
        }
    }
    if (gotEnter && gotExit && glm::dot(pExit - pEnter, pExit - pEnter) > 1e-10f) {
        hadCut = true;
        seg = {pEnter, pExit};
    }
    if (out.size() < 3) {
        poly.clear();
        return false;
    }
    poly.swap(out);
    return true;
}

static float cross2(glm::vec2 a, glm::vec2 b, glm::vec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

static bool pointInTri2(glm::vec2 p, glm::vec2 a, glm::vec2 b, glm::vec2 c) {
    float c1 = cross2(a, b, p), c2 = cross2(b, c, p), c3 = cross2(c, a, p);
    return c1 >= -1e-6f && c2 >= -1e-6f && c3 >= -1e-6f;
}

static float signedArea2D(const std::vector<glm::vec2>& poly) {
    double a = 0.0;
    size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const glm::vec2& p = poly[i];
        const glm::vec2& q = poly[(i + 1) % n];
        a += (double)p.x * q.y - (double)q.x * p.y;
    }
    return (float)(0.5 * a);
}

static bool pointInPoly2D(glm::vec2 p, const std::vector<glm::vec2>& poly) {
    bool inside = false;
    size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        glm::vec2 a = poly[i], b = poly[j];
        if (((a.y > p.y) != (b.y > p.y)) && (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y + 1e-20f) + a.x))
            inside = !inside;
    }
    return inside;
}

// Merge a CW hole loop into a CCW outer loop using a clean bridge between the rightmost hole vertex
// and the nearest visible outer vertex to its right (or closest valid vertex fallback).
static bool bridgeHoleIntoOuter(std::vector<glm::vec2>& outer, const std::vector<glm::vec2>& hole) {
    if (outer.size() < 3 || hole.size() < 3) return false;
    size_t hIdx = 0;
    for (size_t i = 1; i < hole.size(); ++i)
        if (hole[i].x > hole[hIdx].x) hIdx = i;
    glm::vec2 hp = hole[hIdx];

    // Find closest outer vertex with x >= hp.x (fallback to absolute closest)
    size_t bestO = 0;
    float bestScore = 1e30f;
    for (size_t i = 0; i < outer.size(); ++i) {
        glm::vec2 d = outer[i] - hp;
        float dist = glm::length(d);
        float pen = d.x >= -1e-4f ? 0.f : 1000.f;
        if (dist + pen < bestScore) {
            bestScore = dist + pen;
            bestO = i;
        }
    }
    std::vector<glm::vec2> merged;
    merged.reserve(outer.size() + hole.size() + 2);
    for (size_t i = 0; i <= bestO; ++i) merged.push_back(outer[i]);
    for (size_t k = 0; k <= hole.size(); ++k) merged.push_back(hole[(hIdx + k) % hole.size()]);
    for (size_t i = bestO; i < outer.size(); ++i) merged.push_back(outer[i]);
    outer.swap(merged);
    return true;
}

// Robust 2D ear-clipping triangulator for a simple CCW polygon.
static void earClip2D(const std::vector<glm::vec2>& poly, std::vector<uint32_t>& outTris) {
    size_t n = poly.size();
    if (n < 3) return;
    std::vector<uint32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0u);

    int guard = (int)n * 3 + 16;
    while (idx.size() > 3 && guard-- > 0) {
        size_t m = idx.size();
        bool clipped = false;
        for (size_t i = 0; i < m; ++i) {
            uint32_t ia = idx[(i + m - 1) % m], ib = idx[i], ic = idx[(i + 1) % m];
            glm::vec2 a = poly[ia], b = poly[ib], c = poly[ic];
            if (cross2(a, b, c) <= 1e-7f) continue;
            bool contains = false;
            for (size_t j = 0; j < m; ++j) {
                uint32_t ip = idx[j];
                if (ip == ia || ip == ib || ip == ic) continue;
                glm::vec2 p = poly[ip];
                if (glm::dot(p - a, p - a) < 1e-10f || glm::dot(p - b, p - b) < 1e-10f || glm::dot(p - c, p - c) < 1e-10f)
                    continue;
                if (pointInTri2(p, a, b, c)) {
                    contains = true;
                    break;
                }
            }
            if (!contains) {
                outTris.push_back(ia);
                outTris.push_back(ib);
                outTris.push_back(ic);
                idx.erase(idx.begin() + (ptrdiff_t)i);
                clipped = true;
                break;
            }
        }
        if (!clipped) {
            // Degenerate/collinear vertex fallback: clip best positive-area corner (or drop collinear vertex)
            size_t bestI = 0;
            float bestArea = -1e30f;
            for (size_t i = 0; i < m; ++i) {
                float a = cross2(poly[idx[(i + m - 1) % m]], poly[idx[i]], poly[idx[(i + 1) % m]]);
                if (a > bestArea) {
                    bestArea = a;
                    bestI = i;
                }
            }
            if (bestArea > 1e-9f) {
                outTris.push_back(idx[(bestI + m - 1) % m]);
                outTris.push_back(idx[bestI]);
                outTris.push_back(idx[(bestI + 1) % m]);
            }
            idx.erase(idx.begin() + (ptrdiff_t)bestI);
        }
    }
    if (idx.size() == 3 && cross2(poly[idx[0]], poly[idx[1]], poly[idx[2]]) > 1e-9f) {
        outTris.push_back(idx[0]);
        outTris.push_back(idx[1]);
        outTris.push_back(idx[2]);
    }
}

// Stitch directed cut segments on plane pl into closed loops, triangulate caps with interior material & planar UVs.
// Returns total capped area (or equivalent contact length * 0.35 for thin non-watertight open chains).
static float capCutPlane(const Plane& pl, const std::vector<CutSeg>& segs, MeshData& capMesh, glm::vec3& ptSum,
                         float& ptWeight) {
    if (segs.empty()) return 0.f;
    glm::vec3 ref = std::abs(pl.n.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
    glm::vec3 U = glm::normalize(glm::cross(ref, pl.n));
    glm::vec3 V = glm::cross(pl.n, U); // U x V = +pl.n
    glm::vec3 origin = pl.n * pl.d;

    struct Seg2 {
        glm::vec2 a, b;
        bool used = false;
    };
    std::vector<Seg2> s2;
    s2.reserve(segs.size());
    float openLen = 0.f;
    for (const auto& s : segs) {
        glm::vec2 a(glm::dot(s.a - origin, U), glm::dot(s.a - origin, V));
        glm::vec2 b(glm::dot(s.b - origin, U), glm::dot(s.b - origin, V));
        float len = glm::length(b - a);
        if (len < 1e-5f) continue;
        s2.push_back({a, b, false});
        openLen += len;
        glm::vec3 mid = 0.5f * (s.a + s.b);
        ptSum += mid * len;
        ptWeight += len;
    }
    if (s2.size() < 3) return openLen * 0.35f;

    const float stitchTol = 5e-3f;
    const float stitchTolSq = stitchTol * stitchTol;
    std::vector<std::vector<glm::vec2>> closedLoops;

    for (size_t start = 0; start < s2.size(); ++start) {
        if (s2[start].used) continue;
        s2[start].used = true;
        std::vector<glm::vec2> chain = {s2[start].a, s2[start].b};
        bool closed = false;
        for (size_t iter = 0; iter < s2.size(); ++iter) {
            glm::vec2 tail = chain.back();
            if (chain.size() >= 3 && glm::dot(tail - chain.front(), tail - chain.front()) <= stitchTolSq) {
                chain.pop_back();
                closed = true;
                break;
            }
            size_t best = s2.size();
            float bestD2 = stitchTolSq;
            for (size_t j = 0; j < s2.size(); ++j) {
                if (s2[j].used) continue;
                float d2 = glm::dot(s2[j].a - tail, s2[j].a - tail);
                if (d2 < bestD2) {
                    bestD2 = d2;
                    best = j;
                }
            }
            if (best == s2.size()) break;
            s2[best].used = true;
            chain.push_back(s2[best].b);
        }
        if (!closed && chain.size() >= 3 && glm::dot(chain.back() - chain.front(), chain.back() - chain.front()) <= stitchTolSq * 4.f) {
            chain.pop_back();
            closed = true;
        }
        if (closed && chain.size() >= 3) {
            // Remove nearly-collinear/duplicate vertices
            std::vector<glm::vec2> clean;
            for (size_t i = 0; i < chain.size(); ++i) {
                glm::vec2 prev = chain[(i + chain.size() - 1) % chain.size()];
                glm::vec2 cur = chain[i];
                glm::vec2 nxt = chain[(i + 1) % chain.size()];
                if (glm::dot(cur - prev, cur - prev) < 1e-8f) continue;
                if (std::abs(cross2(prev, cur, nxt)) < 1e-7f && glm::dot(cur - prev, nxt - cur) > 0.f) continue;
                clean.push_back(cur);
            }
            if (clean.size() >= 3 && std::abs(signedArea2D(clean)) > 1e-5f) closedLoops.push_back(std::move(clean));
        }
    }

    if (closedLoops.empty()) return openLen * 0.35f; // thin open shell (e.g. sails/hull sheet): no cap, keep bond

    std::vector<std::vector<glm::vec2>> outers, holes;
    for (auto& lp : closedLoops) {
        if (signedArea2D(lp) > 0.f) outers.push_back(std::move(lp));
        else holes.push_back(std::move(lp));
    }
    // If all loops had CW area (inverted shell winding), flip them to CCW so solid parts still cap
    if (outers.empty() && !holes.empty()) {
        for (auto& h : holes) {
            std::reverse(h.begin(), h.end());
            outers.push_back(std::move(h));
        }
        holes.clear();
    }
    // Bridge each hole into its smallest enclosing outer loop
    for (const auto& hole : holes) {
        int bestOuter = -1;
        float bestArea = 1e30f;
        for (int oi = 0; oi < (int)outers.size(); ++oi) {
            if (pointInPoly2D(hole[0], outers[oi])) {
                float a = signedArea2D(outers[oi]);
                if (a < bestArea) {
                    bestArea = a;
                    bestOuter = oi;
                }
            }
        }
        if (bestOuter >= 0) bridgeHoleIntoOuter(outers[bestOuter], hole);
    }

    float capArea = 0.f;
    const float uvScale = 0.5f; // 2 meters per UV tile on cut faces
    for (const auto& poly : outers) {
        std::vector<uint32_t> tris;
        earClip2D(poly, tris);
        if (tris.empty()) continue;
        uint32_t base = (uint32_t)capMesh.vertices.size();
        for (const glm::vec2& p2 : poly) {
            Vertex v{};
            v.pos = origin + U * p2.x + V * p2.y;
            v.normal = pl.n;
            v.uv = p2 * uvScale;
            v.tangent = glm::vec4(U, 1.f);
            capMesh.vertices.push_back(v);
        }
        for (size_t i = 0; i + 2 < tris.size(); i += 3) {
            uint32_t a = tris[i], b = tris[i + 1], c = tris[i + 2];
            capMesh.indices.push_back(base + a);
            capMesh.indices.push_back(base + b);
            capMesh.indices.push_back(base + c);
            capArea += 0.5f * std::abs(cross2(poly[a], poly[b], poly[c]));
        }
    }
    return std::max(capArea, openLen * 0.15f);
}

// Build <=32 extreme convex-hull support points in chunk-local COM space, guaranteed non-degenerate for Jolt.
static std::vector<glm::vec3> buildChunkHullPoints(const ChunkResult& ch) {
    std::vector<glm::vec3> allPts;
    for (const auto& [m, md] : ch.byMat)
        for (const auto& v : md.vertices) allPts.push_back(v.pos);
    if (allPts.empty()) return {};

    // 26 canonical support directions (6 axis + 12 edge + 8 corner)
    std::vector<glm::vec3> dirs;
    dirs.reserve(26);
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
                if (x || y || z) dirs.push_back(glm::normalize(glm::vec3((float)x, (float)y, (float)z)));

    std::vector<glm::vec3> hull;
    hull.reserve(32);
    auto addUnique = [&](glm::vec3 p) {
        for (const auto& q : hull)
            if (glm::dot(p - q, p - q) < 1e-4f) return;
        hull.push_back(p);
    };
    for (const glm::vec3& d : dirs) {
        float best = -1e30f;
        glm::vec3 bp = allPts[0];
        for (const auto& p : allPts) {
            float v = glm::dot(p, d);
            if (v > best) {
                best = v;
                bp = p;
            }
        }
        addUnique(bp);
    }
    // Pad up to 32 with farthest-point sampling for tighter hulls on curved pieces
    while (hull.size() < 32 && hull.size() < allPts.size()) {
        float bestMinD2 = 0.f;
        glm::vec3 bestP = allPts[0];
        size_t stride = std::max<size_t>(1, allPts.size() / 512);
        for (size_t i = 0; i < allPts.size(); i += stride) {
            float minD2 = 1e30f;
            for (const auto& q : hull) minD2 = std::min(minD2, glm::dot(allPts[i] - q, allPts[i] - q));
            if (minD2 > bestMinD2) {
                bestMinD2 = minD2;
                bestP = allPts[i];
            }
        }
        if (bestMinD2 < 1e-3f) break;
        hull.push_back(bestP);
    }

    // Guarantee non-zero 3D extent on all 3 axes (prevents Jolt ConvexHullShapeSettings failure on flat sheets)
    glm::vec3 ext = ch.localBmax - ch.localBmin;
    if (hull.size() < 4 || ext.x < 0.04f || ext.y < 0.04f || ext.z < 0.04f) {
        glm::vec3 c = 0.5f * (ch.localBmin + ch.localBmax);
        glm::vec3 h = glm::max(ext * 0.5f, glm::vec3(0.04f));
        hull.clear();
        for (int sx : {-1, 1})
            for (int sy : {-1, 1})
                for (int sz : {-1, 1}) hull.push_back(c + glm::vec3(sx * h.x, sy * h.y, sz * h.z));
    }
    return hull;
}

static void appendAligned(std::vector<uint8_t>& bin, const void* data, size_t n) {
    while (bin.size() % 4) bin.push_back(0);
    const auto* p = static_cast<const uint8_t*>(data);
    bin.insert(bin.end(), p, p + n);
}

// Write a single self-contained multi-node chunks.glb (one node per chunk, COM-local vertices,
// exterior + interior material primitives).
static void writeChunksGlb(const fs::path& outPath, const std::vector<ChunkResult>& chunks,
                           const std::vector<GltfMaterial>& materials) {
    std::vector<uint8_t> bin;
    json j;
    j["asset"] = {{"version", "2.0"}, {"generator", "engine_core --fracture-mesh"}};
    j["scene"] = 0;
    j["scenes"] = json::array({{{"nodes", json::array()}}});
    j["nodes"] = json::array();
    j["meshes"] = json::array();
    j["accessors"] = json::array();
    j["bufferViews"] = json::array();
    j["materials"] = json::array();

    for (const auto& m : materials) {
        json pm = {{"baseColorFactor", {m.baseColor.r, m.baseColor.g, m.baseColor.b, m.baseColor.a}},
                   {"roughnessFactor", m.roughness},
                   {"metallicFactor", m.metallic}};
        json jm = {{"name", m.name}, {"pbrMetallicRoughness", pm}, {"doubleSided", m.doubleSided}};
        if (m.alphaMask) {
            jm["alphaMode"] = "MASK";
            jm["alphaCutoff"] = m.alphaCutoff;
        }
        j["materials"].push_back(jm);
    }

    auto addView = [&](const void* data, size_t n, int target) {
        while (bin.size() % 4) bin.push_back(0);
        size_t off = bin.size();
        appendAligned(bin, data, n);
        j["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", off}, {"byteLength", n}, {"target", target}});
        return (int)j["bufferViews"].size() - 1;
    };

    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const ChunkResult& ch = chunks[ci];
        json prims = json::array();
        for (const auto& [matIdx, mdIn] : ch.byMat) {
            if (mdIn.indices.empty() || mdIn.vertices.empty()) continue;
            MeshData md = mdIn;
            meshopt_optimizeVertexCache(md.indices.data(), md.indices.data(), md.indices.size(), md.vertices.size());
            size_t nv = md.vertices.size();
            std::vector<float> pos(nv * 3), nrm(nv * 3), uv(nv * 2), tng(nv * 4);
            glm::vec3 pmin(1e30f), pmax(-1e30f);
            for (size_t v = 0; v < nv; ++v) {
                const Vertex& x = md.vertices[v];
                std::memcpy(&pos[v * 3], &x.pos, 12);
                std::memcpy(&nrm[v * 3], &x.normal, 12);
                std::memcpy(&uv[v * 2], &x.uv, 8);
                std::memcpy(&tng[v * 4], &x.tangent, 16);
                pmin = glm::min(pmin, x.pos);
                pmax = glm::max(pmax, x.pos);
            }
            int acc0 = (int)j["accessors"].size();
            j["accessors"].push_back({{"bufferView", addView(pos.data(), pos.size() * 4, 34962)},
                                      {"componentType", 5126},
                                      {"count", nv},
                                      {"type", "VEC3"},
                                      {"min", {pmin.x, pmin.y, pmin.z}},
                                      {"max", {pmax.x, pmax.y, pmax.z}}});
            j["accessors"].push_back({{"bufferView", addView(nrm.data(), nrm.size() * 4, 34962)},
                                      {"componentType", 5126},
                                      {"count", nv},
                                      {"type", "VEC3"}});
            j["accessors"].push_back({{"bufferView", addView(uv.data(), uv.size() * 4, 34962)},
                                      {"componentType", 5126},
                                      {"count", nv},
                                      {"type", "VEC2"}});
            j["accessors"].push_back({{"bufferView", addView(tng.data(), tng.size() * 4, 34962)},
                                      {"componentType", 5126},
                                      {"count", nv},
                                      {"type", "VEC4"}});
            j["accessors"].push_back({{"bufferView", addView(md.indices.data(), md.indices.size() * 4, 34963)},
                                      {"componentType", 5125},
                                      {"count", md.indices.size()},
                                      {"type", "SCALAR"}});
            prims.push_back({{"attributes", {{"POSITION", acc0}, {"NORMAL", acc0 + 1}, {"TEXCOORD_0", acc0 + 2}, {"TANGENT", acc0 + 3}}},
                             {"indices", acc0 + 4},
                             {"material", matIdx},
                             {"mode", 4}});
        }
        char nameBuf[32];
        std::snprintf(nameBuf, sizeof(nameBuf), "chunk_%03zu", ci);
        int meshIdx = (int)j["meshes"].size();
        j["meshes"].push_back({{"name", nameBuf}, {"primitives", prims}});
        int nodeIdx = (int)j["nodes"].size();
        j["nodes"].push_back({{"name", nameBuf}, {"mesh", meshIdx}});
        j["scenes"][0]["nodes"].push_back(nodeIdx);
    }

    while (bin.size() % 4) bin.push_back(0);
    j["buffers"] = json::array({{{"byteLength", bin.size()}}});
    std::string js = j.dump();
    while (js.size() % 4) js.push_back(' ');

    fs::path tmp = outPath;
    tmp += ".tmp";
    std::ofstream f(tmp, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open for write: " + tmp.string());
    auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    u32(0x46546C67u);
    u32(2u);
    u32((uint32_t)(12 + 8 + js.size() + 8 + bin.size()));
    u32((uint32_t)js.size());
    u32(0x4E4F534Au);
    f.write(js.data(), (std::streamsize)js.size());
    u32((uint32_t)bin.size());
    u32(0x004E4942u);
    f.write(reinterpret_cast<const char*>(bin.data()), (std::streamsize)bin.size());
    f.close();
    if (!f) throw std::runtime_error("failed writing " + tmp.string());
    fs::rename(tmp, outPath);
}

// Generate material-aware anisotropic Voronoi seed points inside occupied 32^3 voxels.
static std::vector<glm::vec3> generateSites(const std::vector<SrcTri>& tris, glm::vec3 bmin, glm::vec3 bmax,
                                            const std::string& style, int pieces, int seed, glm::vec3& metricScale) {
    const int G = 32;
    glm::vec3 ext = glm::max(bmax - bmin, glm::vec3(0.05f));
    std::vector<uint8_t> occ((size_t)G * G * G, 0);
    auto vox = [&](int x, int y, int z) -> uint8_t& { return occ[((size_t)z * G + y) * G + x]; };

    for (const auto& t : tris) {
        glm::ivec3 lo = glm::clamp(glm::ivec3((t.bmin - bmin) / ext * (float)G), glm::ivec3(0), glm::ivec3(G - 1));
        glm::ivec3 hi = glm::clamp(glm::ivec3((t.bmax - bmin) / ext * (float)G), glm::ivec3(0), glm::ivec3(G - 1));
        for (int z = lo.z; z <= hi.z; ++z)
            for (int y = lo.y; y <= hi.y; ++y)
                for (int x = lo.x; x <= hi.x; ++x) vox(x, y, z) = 1;
    }

    std::vector<glm::vec3> candidates;
    candidates.reserve(4096);
    for (int z = 0; z < G; ++z)
        for (int y = 0; y < G; ++y)
            for (int x = 0; x < G; ++x)
                if (vox(x, y, z))
                    candidates.push_back(bmin + (glm::vec3((float)x + 0.5f, (float)y + 0.5f, (float)z + 0.5f) / (float)G) * ext);
    if (candidates.empty()) candidates.push_back(0.5f * (bmin + bmax));

    // Set anisotropic metric per material/structure style
    if (style == "ship") {
        metricScale = glm::vec3(1.0f, 1.25f, 0.42f); // elongated hull plank segments along +Z length
    } else if (style == "wood") {
        if (ext.z >= ext.x && ext.z >= ext.y) metricScale = glm::vec3(1.25f, 1.25f, 0.42f);
        else if (ext.x >= ext.y) metricScale = glm::vec3(0.42f, 1.25f, 1.25f);
        else metricScale = glm::vec3(1.25f, 0.42f, 1.25f);
    } else if (style == "bridge") {
        metricScale = (ext.x >= ext.z) ? glm::vec3(1.15f, 0.90f, 0.72f) : glm::vec3(0.72f, 0.90f, 1.15f);
    } else if (style == "masonry" || style == "stone") {
        metricScale = glm::vec3(0.85f, 1.35f, 0.85f);
    } else {
        metricScale = glm::vec3(1.0f);
    }

    std::mt19937 rng((uint32_t)seed * 2654435761u + 17u);
    std::uniform_real_distribution<float> U(0.f, 1.f);
    glm::vec3 voxSize = ext / (float)G;

    auto pickFromBucket = [&](const std::vector<glm::vec3>& pool, int count, std::vector<glm::vec3>& sites) {
        if (pool.empty() || count <= 0) return;
        float volumeScale = std::cbrt((ext.x * ext.y * ext.z) / std::max(1.f, (float)pieces));
        float minDist = volumeScale * 0.42f;
        for (int attempt = 0; attempt < count * 80 && (int)sites.size() < pieces; ++attempt) {
            if (attempt > count * 30) minDist *= 0.96f;
            glm::vec3 p = pool[rng() % pool.size()] + glm::vec3(U(rng) - 0.5f, U(rng) - 0.5f, U(rng) - 0.5f) * voxSize;
            p = glm::clamp(p, bmin + ext * 0.01f, bmax - ext * 0.01f);
            bool ok = true;
            for (const auto& q : sites) {
                glm::vec3 d = (p - q) * metricScale;
                if (glm::dot(d, d) < minDist * minDist) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                sites.push_back(p);
                if (--count <= 0) break;
            }
        }
    };

    std::vector<glm::vec3> sites;
    sites.reserve((size_t)pieces);

    if (style == "ship") {
        // Split candidates into hull/deck (lower 36%) and masts/rigging (upper 64%) so both hull AND masts break cleanly
        float ySplit = bmin.y + ext.y * 0.36f;
        std::vector<glm::vec3> lower, upper;
        for (const auto& p : candidates) (p.y <= ySplit ? lower : upper).push_back(p);
        int hullTarget = std::max(4, (pieces * 65) / 100);
        pickFromBucket(lower, hullTarget, sites);
        pickFromBucket(upper, pieces - (int)sites.size(), sites);
    } else if (style == "bridge") {
        // Guarantee pier/abutment anchors + dense center-span segmentation
        bool spanX = ext.x >= ext.z;
        float mid = spanX ? 0.5f * (bmin.x + bmax.x) : 0.5f * (bmin.z + bmax.z);
        float halfSpan = 0.5f * (spanX ? ext.x : ext.z);
        std::vector<glm::vec3> piers, centerSpan;
        for (const auto& p : candidates) {
            float along = std::abs((spanX ? p.x : p.z) - mid);
            if (p.y < bmin.y + ext.y * 0.42f || along > halfSpan * 0.68f) piers.push_back(p);
            else centerSpan.push_back(p);
        }
        int pierTarget = std::max(4, (pieces * 32) / 100);
        pickFromBucket(piers, pierTarget, sites);
        pickFromBucket(centerSpan, pieces - (int)sites.size(), sites);
    }

    if ((int)sites.size() < pieces) pickFromBucket(candidates, pieces - (int)sites.size(), sites);

    // Fallback if geometry is tiny/sparse
    while ((int)sites.size() < std::min(pieces, 4)) {
        sites.push_back(bmin + glm::vec3(U(rng), U(rng), U(rng)) * ext);
    }
    return sites;
}

} // namespace

int runFractureTool(const FractureOptions& opt) {
    if (opt.input.empty() || opt.outputDir.empty())
        throw std::runtime_error("--fracture-mesh requires input mesh and output directory");
    const int pieces = std::clamp(opt.pieces, 2, 96);

    fs::path inPath(opt.input);
    std::string extStr = toLower(inPath.extension().string());

    std::vector<GltfMaterial> materials;
    std::vector<GltfPrimitive> prims;
    glm::vec3 bmin(1e30f), bmax(-1e30f);

    if (extStr == ".glb" || extStr == ".gltf") {
        GltfModel model = loadGltf(opt.input, false);
        materials = std::move(model.materials);
        prims = std::move(model.primitives);
        bmin = model.bmin;
        bmax = model.bmax;
    } else {
        MeshData obj = loadObj(opt.input);
        GltfMaterial m;
        m.name = "exterior";
        m.baseColor = glm::vec4(1.f);
        m.roughness = 0.8f;
        m.metallic = 0.f;
        materials.push_back(m);
        GltfPrimitive p;
        p.mesh = std::move(obj);
        p.material = 0;
        bmin = p.mesh.bmin;
        bmax = p.mesh.bmax;
        prims.push_back(std::move(p));
    }

    if (materials.empty()) {
        GltfMaterial m;
        m.name = "exterior";
        materials.push_back(m);
    }
    for (auto& p : prims)
        if (p.material < 0 || p.material >= (int)materials.size()) p.material = 0;

    glm::vec3 ext = glm::max(bmax - bmin, glm::vec3(1e-3f));
    const std::string style = inferStyle(opt.style, opt.input, ext);

    // Add dedicated interior fracture cross-section material as the last material index
    const int exteriorMatCount = (int)materials.size();
    const int interiorMatIdx = exteriorMatCount;
    {
        GltfMaterial im;
        im.name = "fracture_interior";
        if (style == "ship" || style == "wood") {
            im.baseColor = glm::vec4(0.62f, 0.38f, 0.19f, 1.f);
            im.roughness = 0.82f;
            im.metallic = 0.f;
        } else if (style == "metal") {
            im.baseColor = glm::vec4(0.58f, 0.60f, 0.63f, 1.f);
            im.roughness = 0.38f;
            im.metallic = 0.90f;
        } else {
            im.baseColor = glm::vec4(0.48f, 0.46f, 0.43f, 1.f);
            im.roughness = 0.90f;
            im.metallic = 0.f;
        }
        materials.push_back(im);
    }

    // Optional crack-free adaptive subdivision for smooth plastic deformation on low-poly procedural meshes
    size_t srcTrisCount = 0;
    for (const auto& p : prims) srcTrisCount += p.mesh.indices.size() / 3;
    if (opt.maxEdge > 0.05f && srcTrisCount < 60000) {
        for (auto& p : prims) subdivideMesh(p.mesh, opt.maxEdge, 60000);
    }

    std::vector<SrcTri> srcTris;
    srcTris.reserve(srcTrisCount);
    for (const auto& p : prims) {
        const auto& verts = p.mesh.vertices;
        const auto& inds = p.mesh.indices;
        for (size_t i = 0; i + 2 < inds.size(); i += 3) {
            SrcTri t;
            t.v[0] = verts[inds[i]];
            t.v[1] = verts[inds[i + 1]];
            t.v[2] = verts[inds[i + 2]];
            t.mat = p.material;
            t.bmin = glm::min(glm::min(t.v[0].pos, t.v[1].pos), t.v[2].pos);
            t.bmax = glm::max(glm::max(t.v[0].pos, t.v[1].pos), t.v[2].pos);
            srcTris.push_back(t);
        }
    }
    if (srcTris.empty()) throw std::runtime_error("fracture-mesh: source mesh has 0 triangles: " + opt.input);

    glm::vec3 metricScale(1.f);
    std::vector<glm::vec3> sites = generateSites(srcTris, bmin, bmax, style, pieces, opt.seed, metricScale);
    const int numSites = (int)sites.size();

    std::vector<ChunkResult> rawChunks((size_t)numSites);
    std::atomic<int> nextSite{0};

    auto worker = [&]() {
        for (int si; (si = nextSite++) < numSites;) {
            CellHull hull = buildVoronoiCellHull(si, sites, metricScale, bmin, bmax);
            if (hull.activePlanes.empty()) continue;

            ChunkResult ch;
            ch.siteIndex = si;
            std::vector<std::vector<CutSeg>> planeCuts(hull.activePlanes.size());
            std::vector<Vertex> poly;
            poly.reserve(12);

            for (const SrcTri& t : srcTris) {
                if (t.bmax.x < hull.bmin.x - PLANE_EPS || t.bmin.x > hull.bmax.x + PLANE_EPS ||
                    t.bmax.y < hull.bmin.y - PLANE_EPS || t.bmin.y > hull.bmax.y + PLANE_EPS ||
                    t.bmax.z < hull.bmin.z - PLANE_EPS || t.bmin.z > hull.bmax.z + PLANE_EPS)
                    continue;
                poly.assign({t.v[0], t.v[1], t.v[2]});
                bool alive = true;
                for (size_t pk = 0; pk < hull.activePlanes.size(); ++pk) {
                    bool hadCut = false;
                    CutSeg seg{};
                    if (!clipVertexPoly(poly, hull.activePlanes[pk], hadCut, seg)) {
                        alive = false;
                        break;
                    }
                    if (hadCut) planeCuts[pk].push_back(seg);
                }
                if (!alive || poly.size() < 3) continue;

                MeshData& dst = ch.byMat[t.mat];
                uint32_t base = (uint32_t)dst.vertices.size();
                for (const Vertex& v : poly) dst.vertices.push_back(v);
                for (size_t k = 1; k + 1 < poly.size(); ++k) {
                    dst.indices.push_back(base);
                    dst.indices.push_back(base + (uint32_t)k);
                    dst.indices.push_back(base + (uint32_t)k + 1);
                }
            }

            // Cap cut planes with interior fracture cross-section geometry + record neighbor contact areas
            MeshData& capDst = ch.byMat[interiorMatIdx];
            for (size_t pk = 0; pk < hull.activePlanes.size(); ++pk) {
                if (planeCuts[pk].empty()) continue;
                glm::vec3 ptSum(0.f);
                float ptWeight = 0.f;
                float area = capCutPlane(hull.activePlanes[pk], planeCuts[pk], capDst, ptSum, ptWeight);
                int nb = hull.activePlanes[pk].neighbor;
                if (nb >= 0 && (area > 1e-5f || ptWeight > 1e-5f)) {
                    auto& nc = ch.contacts[nb];
                    nc.area += area;
                    nc.ptSum += ptSum;
                    nc.ptWeight += ptWeight;
                    nc.normal = hull.activePlanes[pk].n;
                }
            }
            if (capDst.indices.empty()) ch.byMat.erase(interiorMatIdx);

            // Count triangles and compute signed volume + COM + world bounds
            size_t totalTris = 0;
            double signedVol = 0.0;
            glm::dvec3 volCom(0.0);
            double areaSum = 0.0;
            glm::dvec3 areaCom(0.0);
            for (const auto& [m, md] : ch.byMat) {
                totalTris += md.indices.size() / 3;
                for (size_t i = 0; i + 2 < md.indices.size(); i += 3) {
                    glm::dvec3 a(md.vertices[md.indices[i]].pos);
                    glm::dvec3 b(md.vertices[md.indices[i + 1]].pos);
                    glm::dvec3 c(md.vertices[md.indices[i + 2]].pos);
                    double v6 = glm::dot(a, glm::cross(b, c));
                    signedVol += v6 / 6.0;
                    volCom += (a + b + c) * (v6 / 24.0);
                    double ta = 0.5 * glm::length(glm::cross(b - a, c - a));
                    areaSum += ta;
                    areaCom += (a + b + c) * (ta / 3.0);
                }
                for (const Vertex& v : md.vertices) {
                    ch.worldBmin = glm::min(ch.worldBmin, v.pos);
                    ch.worldBmax = glm::max(ch.worldBmax, v.pos);
                }
            }
            if (totalTris < 4 || areaSum < 1e-5) continue;

            glm::vec3 com;
            if (std::abs(signedVol) > 1e-3 && signedVol > 0.0) {
                com = glm::vec3(volCom / signedVol);
                // Sanity clamp inside chunk AABB in case of partially open shell
                if (glm::any(glm::lessThan(com, ch.worldBmin)) || glm::any(glm::greaterThan(com, ch.worldBmax)))
                    com = glm::vec3(areaCom / std::max(areaSum, 1e-9));
                ch.volume = (float)signedVol;
            } else {
                com = glm::vec3(areaCom / std::max(areaSum, 1e-9));
                ch.volume = std::max(0.02f, (float)areaSum * 0.12f);
            }
            ch.restCom = com;
            ch.surfaceArea = (float)areaSum;

            // Shift all chunk vertices into local COM frame
            for (auto& [m, md] : ch.byMat) {
                md.bmin = glm::vec3(1e30f);
                md.bmax = glm::vec3(-1e30f);
                for (Vertex& v : md.vertices) {
                    v.pos -= com;
                    md.bmin = glm::min(md.bmin, v.pos);
                    md.bmax = glm::max(md.bmax, v.pos);
                }
                ch.localBmin = glm::min(ch.localBmin, md.bmin);
                ch.localBmax = glm::max(ch.localBmax, md.bmax);
            }
            ch.hullPoints = buildChunkHullPoints(ch);
            ch.valid = !ch.hullPoints.empty();
            rawChunks[(size_t)si] = std::move(ch);
        }
    };

    unsigned nt = std::min<unsigned>((unsigned)numSites, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    // Compact valid chunks & map siteIndex -> compact chunkId
    std::vector<ChunkResult> chunks;
    std::unordered_map<int, int> siteToChunk;
    for (auto& rc : rawChunks) {
        if (!rc.valid) continue;
        int cid = (int)chunks.size();
        siteToChunk[rc.siteIndex] = cid;
        chunks.push_back(std::move(rc));
    }
    if (chunks.empty()) throw std::runtime_error("fracture-mesh produced 0 valid chunks for " + opt.input);

    // Anchor & role classification
    bool spanX = ext.x >= ext.z;
    float midX = 0.5f * (bmin.x + bmax.x), midZ = 0.5f * (bmin.z + bmax.z);
    int anchorCount = 0;
    for (auto& ch : chunks) {
        if (style == "bridge") {
            float along = std::abs((spanX ? ch.restCom.x - midX : ch.restCom.z - midZ));
            float halfSpan = 0.5f * (spanX ? ext.x : ext.z);
            bool lowPier = ch.worldBmin.y <= bmin.y + ext.y * 0.22f;
            bool abutment = along >= halfSpan * 0.72f;
            ch.anchored = lowPier || abutment;
            ch.role = ch.anchored ? "pier" : "span";
        } else if (style == "ship") {
            bool isMast = ch.restCom.y > bmin.y + ext.y * 0.38f;
            bool isKeel = ch.restCom.y <= bmin.y + ext.y * 0.24f && std::abs(ch.restCom.z - midZ) < ext.z * 0.34f;
            ch.anchored = isKeel;
            ch.role = isMast ? "mast" : (isKeel ? "keel" : "hull");
        } else {
            ch.anchored = ch.worldBmin.y <= bmin.y + ext.y * 0.16f;
            ch.role = ch.anchored ? "anchor" : "body";
        }
        if (ch.anchored) ++anchorCount;
    }
    if (anchorCount == 0) {
        int lowest = 0;
        for (int i = 1; i < (int)chunks.size(); ++i)
            if (chunks[i].worldBmin.y < chunks[lowest].worldBmin.y) lowest = i;
        chunks[lowest].anchored = true;
        chunks[lowest].role = (style == "ship") ? "keel" : "anchor";
    }

    // Build structural connectivity bond graph (Voronoi contacts + proximity fallback for separate sub-parts)
    struct Bond {
        int a, b;
        glm::vec3 point, normal;
        float area, strength;
    };
    std::vector<Bond> bonds;
    std::map<std::pair<int, int>, size_t> bondIndex;
    auto roleMul = [&](const ChunkResult& A, const ChunkResult& B) -> float {
        if (A.role == "mast" || B.role == "mast") return 0.55f;
        if (A.role == "keel" && B.role == "keel") return 1.45f;
        if (A.role == "pier" && B.role == "pier") return 1.80f;
        return 1.0f;
    };

    for (int ci = 0; ci < (int)chunks.size(); ++ci) {
        for (const auto& [nbSite, nc] : chunks[ci].contacts) {
            auto it = siteToChunk.find(nbSite);
            if (it == siteToChunk.end()) continue;
            int cj = it->second;
            if (ci == cj) continue;
            int a = std::min(ci, cj), b = std::max(ci, cj);
            glm::vec3 pt = nc.ptWeight > 1e-5f ? (nc.ptSum / nc.ptWeight) : 0.5f * (chunks[a].restCom + chunks[b].restCom);
            glm::vec3 n = (ci == a) ? nc.normal : -nc.normal;
            auto bi = bondIndex.find({a, b});
            if (bi == bondIndex.end()) {
                float area = std::max(0.05f, nc.area);
                float str = std::clamp(area, 0.25f, 12.0f) * roleMul(chunks[a], chunks[b]);
                bondIndex[{a, b}] = bonds.size();
                bonds.push_back({a, b, pt, glm::normalize(n), area, str});
            } else {
                Bond& ex = bonds[bi->second];
                ex.area = std::max(ex.area, nc.area);
                ex.strength = std::clamp(ex.area, 0.25f, 12.0f) * roleMul(chunks[a], chunks[b]);
            }
        }
    }

    // Proximity fallback (connects socketed parts like masts on decks or separate box sub-components)
    const float proxPad = std::clamp(glm::length(ext) * 0.015f, 0.12f, 0.65f);
    for (int a = 0; a < (int)chunks.size(); ++a) {
        for (int b = a + 1; b < (int)chunks.size(); ++b) {
            if (bondIndex.count({a, b})) continue;
            const auto& A = chunks[a];
            const auto& B = chunks[b];
            if (A.worldBmax.x + proxPad < B.worldBmin.x || B.worldBmax.x + proxPad < A.worldBmin.x ||
                A.worldBmax.y + proxPad < B.worldBmin.y || B.worldBmax.y + proxPad < A.worldBmin.y ||
                A.worldBmax.z + proxPad < B.worldBmin.z || B.worldBmax.z + proxPad < A.worldBmin.z)
                continue;
            glm::vec3 ovMin = glm::max(A.worldBmin, B.worldBmin);
            glm::vec3 ovMax = glm::min(A.worldBmax, B.worldBmax);
            glm::vec3 pt = 0.5f * (ovMin + ovMax);
            glm::vec3 d = B.restCom - A.restCom;
            glm::vec3 n = glm::dot(d, d) > 1e-8f ? glm::normalize(d) : glm::vec3(0, 1, 0);
            glm::vec3 ovExt = glm::max(ovMax - ovMin, glm::vec3(0.15f));
            float area = std::clamp(std::max({ovExt.x * ovExt.y, ovExt.y * ovExt.z, ovExt.z * ovExt.x}), 0.2f, 6.0f);
            float str = area * roleMul(A, B) * 0.85f;
            bondIndex[{a, b}] = bonds.size();
            bonds.push_back({a, b, pt, n, area, str});
        }
    }

    // Ensure graph connectivity from anchored nodes if an isolated floating fragment exists
    {
        std::vector<std::vector<int>> adj(chunks.size());
        for (const auto& bd : bonds) {
            adj[bd.a].push_back(bd.b);
            adj[bd.b].push_back(bd.a);
        }
        std::vector<uint8_t> vis(chunks.size(), 0);
        std::vector<int> q;
        for (int i = 0; i < (int)chunks.size(); ++i)
            if (chunks[i].anchored) {
                vis[i] = 1;
                q.push_back(i);
            }
        for (size_t qi = 0; qi < q.size(); ++qi)
            for (int nb : adj[q[qi]])
                if (!vis[nb]) {
                    vis[nb] = 1;
                    q.push_back(nb);
                }
        for (int i = 0; i < (int)chunks.size(); ++i) {
            if (vis[i]) continue;
            // Connect to closest already-visited chunk so nothing detaches spuriously before impact
            int best = q.empty() ? 0 : q[0];
            float bestD2 = 1e30f;
            for (int v : q) {
                float d2 = glm::dot(chunks[i].restCom - chunks[v].restCom, chunks[i].restCom - chunks[v].restCom);
                if (d2 < bestD2) {
                    bestD2 = d2;
                    best = v;
                }
            }
            int a = std::min(i, best), b = std::max(i, best);
            glm::vec3 d = chunks[b].restCom - chunks[a].restCom;
            glm::vec3 n = glm::dot(d, d) > 1e-8f ? glm::normalize(d) : glm::vec3(0, 1, 0);
            bonds.push_back({a, b, 0.5f * (chunks[a].restCom + chunks[b].restCom), n, 0.4f, 0.45f * roleMul(chunks[a], chunks[b])});
            vis[i] = 1;
            q.push_back(i);
        }
    }

    fs::path outDir(opt.outputDir);
    fs::create_directories(outDir);
    fs::path glbPath = outDir / "chunks.glb";
    writeChunksGlb(glbPath, chunks, materials);

    // Write chunks.json atomically
    size_t totalOutTris = 0;
    json jChunks = json::array();
    for (int i = 0; i < (int)chunks.size(); ++i) {
        const auto& ch = chunks[i];
        size_t cTris = 0;
        json matIds = json::array();
        for (const auto& [m, md] : ch.byMat) {
            cTris += md.indices.size() / 3;
            matIds.push_back(m);
        }
        totalOutTris += cTris;
        json jHull = json::array();
        for (const auto& p : ch.hullPoints) jHull.push_back({p.x, p.y, p.z});
        jChunks.push_back({{"id", i},
                           {"node_index", i},
                           {"rest_com", {ch.restCom.x, ch.restCom.y, ch.restCom.z}},
                           {"bmin", {ch.localBmin.x, ch.localBmin.y, ch.localBmin.z}},
                           {"bmax", {ch.localBmax.x, ch.localBmax.y, ch.localBmax.z}},
                           {"volume", ch.volume},
                           {"surface_area", ch.surfaceArea},
                           {"triangles", cTris},
                           {"anchored", ch.anchored},
                           {"role", ch.role},
                           {"materials", matIds},
                           {"hull_points", jHull}});
    }
    json jBonds = json::array();
    for (const auto& bd : bonds) {
        jBonds.push_back({{"a", bd.a},
                          {"b", bd.b},
                          {"contact_point", {bd.point.x, bd.point.y, bd.point.z}},
                          {"contact_normal", {bd.normal.x, bd.normal.y, bd.normal.z}},
                          {"area", bd.area},
                          {"strength", bd.strength}});
    }
    json meta = {{"version", FRACTURE_FORMAT_VERSION},
                 {"source", opt.input},
                 {"style", style},
                 {"seed", opt.seed},
                 {"bmin", {bmin.x, bmin.y, bmin.z}},
                 {"bmax", {bmax.x, bmax.y, bmax.z}},
                 {"total_chunks", chunks.size()},
                 {"total_bonds", bonds.size()},
                 {"total_triangles", totalOutTris},
                 {"exterior_material_count", exteriorMatCount},
                 {"interior_material_index", interiorMatIdx},
                 {"chunks", jChunks},
                 {"bonds", jBonds}};
    fs::path metaPath = outDir / "chunks.json";
    fs::path metaTmp = metaPath;
    metaTmp += ".tmp";
    {
        std::ofstream mf(metaTmp);
        if (!mf) throw std::runtime_error("cannot write " + metaTmp.string());
        mf << meta.dump(2);
    }
    fs::rename(metaTmp, metaPath);

    std::printf("[tools] fractured %s -> %s (%zu chunks, %zu bonds, %zu tris, style=%s)\n", opt.input.c_str(),
                outDir.string().c_str(), chunks.size(), bonds.size(), totalOutTris, style.c_str());
    return 0;
}
