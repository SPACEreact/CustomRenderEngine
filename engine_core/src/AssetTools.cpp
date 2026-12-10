#include "AssetTools.hpp"

#include <stb_image_write.h>

#include "FractureTools.hpp"
#include "GltfLoader.hpp"
#include "Ktx2Texture.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <meshoptimizer.h>
#include <nlohmann/json.hpp>
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <atomic>
#include <thread>

namespace fs = std::filesystem;
using json = nlohmann::json;

// ------------------------------------------------------------------------------------------- textures
static float srgbToLinear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
static float linearToSrgb(float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.f / 2.4f) - 0.055f; }

// 2x2 box filter (gamma-correct for sRGB colour channels, unit-vector re-normalization for normal maps); odd sizes clamp.
static RGBA8Level halve(const RGBA8Level& s, bool srgb, bool isNormal = false) {
    RGBA8Level d;
    d.width = std::max(1u, s.width / 2);
    d.height = std::max(1u, s.height / 2);
    d.pixels.resize((size_t)d.width * d.height * 4);
    for (uint32_t y = 0; y < d.height; ++y)
        for (uint32_t x = 0; x < d.width; ++x) {
            if (isNormal) {
                glm::vec3 n(0.f);
                for (uint32_t dy = 0; dy < 2; ++dy)
                    for (uint32_t dx = 0; dx < 2; ++dx) {
                        uint32_t sx = std::min(s.width - 1, x * 2 + dx), sy = std::min(s.height - 1, y * 2 + dy);
                        const uint8_t* p = &s.pixels[((size_t)sy * s.width + sx) * 4];
                        n += glm::vec3(p[0] / 255.f * 2.f - 1.f, p[1] / 255.f * 2.f - 1.f, p[2] / 255.f * 2.f - 1.f);
                    }
                float l = glm::length(n);
                n = l > 1e-5f ? (n / l) : glm::vec3(0.f, 0.f, 1.f);
                uint8_t* dst = &d.pixels[((size_t)y * d.width + x) * 4];
                dst[0] = (uint8_t)std::lround(std::clamp(n.x * 0.5f + 0.5f, 0.f, 1.f) * 255.f);
                dst[1] = (uint8_t)std::lround(std::clamp(n.y * 0.5f + 0.5f, 0.f, 1.f) * 255.f);
                dst[2] = (uint8_t)std::lround(std::clamp(n.z * 0.5f + 0.5f, 0.f, 1.f) * 255.f);
                dst[3] = 255;
            } else {
                for (int c = 0; c < 4; ++c) {
                    float acc = 0.f;
                    for (uint32_t dy = 0; dy < 2; ++dy)
                        for (uint32_t dx = 0; dx < 2; ++dx) {
                            uint32_t sx = std::min(s.width - 1, x * 2 + dx), sy = std::min(s.height - 1, y * 2 + dy);
                            float v = s.pixels[((size_t)sy * s.width + sx) * 4 + c] / 255.f;
                            acc += (srgb && c < 3) ? srgbToLinear(v) : v;
                        }
                    acc *= 0.25f;
                    if (srgb && c < 3) acc = linearToSrgb(acc);
                    d.pixels[((size_t)y * d.width + x) * 4 + c] = (uint8_t)std::lround(std::clamp(acc, 0.f, 1.f) * 255.f);
                }
            }
        }
    return d;
}

static std::vector<RGBA8Level> mipChain(RGBA8Level base, bool srgb, uint32_t maxSize, bool isNormal = false,
                                          uint32_t hardCap = KTX2_MAX_ATLAS_SIZE) {
    maxSize = std::min<uint32_t>(maxSize, hardCap);
    while (base.width > maxSize || base.height > maxSize) base = halve(base, srgb, isNormal);
    std::vector<RGBA8Level> levels{std::move(base)};
    while (levels.back().width > 4 && levels.back().height > 4) levels.push_back(halve(levels.back(), srgb, isNormal));
    return levels;
}

static int encodeTexture(const AssetToolOptions& o) {
    int w, h, c;
    stbi_uc* px = stbi_load(o.input.c_str(), &w, &h, &c, 4);
    if (!px) throw std::runtime_error("cannot decode " + o.input);
    RGBA8Level base;
    base.width = (uint32_t)w;
    base.height = (uint32_t)h;
    base.pixels.assign(px, px + (size_t)w * h * 4);
    stbi_image_free(px);
    bool isNormal = false;
    if (o.swizzle == "arm2orm") {   // glTF/Poly Haven ARM (ao, rough, metal) -> engine ORM (rough, metal, ao)
        for (size_t i = 0; i < base.pixels.size(); i += 4) {
            uint8_t a = base.pixels[i], r = base.pixels[i + 1], m = base.pixels[i + 2];
            base.pixels[i] = r;
            base.pixels[i + 1] = m;
            base.pixels[i + 2] = a;
            base.pixels[i + 3] = 255;
        }
    } else if (o.swizzle == "gltf_mr") {   // glTF metallicRoughness (_, rough, metal) -> ORM with ao = 1
        for (size_t i = 0; i < base.pixels.size(); i += 4) {
            uint8_t r = base.pixels[i + 1], m = base.pixels[i + 2];
            base.pixels[i] = r;
            base.pixels[i + 1] = m;
            base.pixels[i + 2] = 255;
            base.pixels[i + 3] = 255;
        }
    } else if (o.swizzle == "normal") {
        isNormal = true;
    } else if (!o.swizzle.empty()) {
        throw std::runtime_error("unknown --swizzle " + o.swizzle);
    }
    uint32_t cap = std::min<uint32_t>((uint32_t)o.maxSize, KTX2_MAX_COLAB_SIZE);
    auto levels = mipChain(std::move(base), o.srgb, (uint32_t)o.maxSize, isNormal, cap);
    fs::create_directories(fs::path(o.output).parent_path());
    writeKtx2BC7(o.output, levels, o.srgb, o.srgb, 1, cap);
    std::printf("[tools] %s -> %s (%ux%u, %zu mips, BC7 %s%s, u1)\n", o.input.c_str(), o.output.c_str(), levels[0].width,
                levels[0].height, levels.size(), o.srgb ? "sRGB" : "linear", isNormal ? " normal-renorm" : "");
    return 0;
}

// Equirect HDR -> RGBM in BC7. Each level is filtered in linear float, then packed.
static int encodeHdri(const AssetToolOptions& o) {
    int w, h, c;
    float* px = stbi_loadf(o.input.c_str(), &w, &h, &c, 3);
    if (!px) throw std::runtime_error("cannot decode HDR " + o.input);
    std::vector<float> img(px, px + (size_t)w * h * 3);
    stbi_image_free(px);
    uint32_t W = (uint32_t)w, H = (uint32_t)h;
    auto halveF = [&](std::vector<float>& s, uint32_t& sw, uint32_t& sh) {
        uint32_t dw = std::max(1u, sw / 2), dh = std::max(1u, sh / 2);
        std::vector<float> d((size_t)dw * dh * 3);
        for (uint32_t y = 0; y < dh; ++y)
            for (uint32_t x = 0; x < dw; ++x)
                for (int k = 0; k < 3; ++k) {
                    float a = 0.f;
                    for (uint32_t dy = 0; dy < 2; ++dy)
                        for (uint32_t dx = 0; dx < 2; ++dx)
                            a += s[((size_t)std::min(sh - 1, y * 2 + dy) * sw + std::min(sw - 1, x * 2 + dx)) * 3 + k];
                    d[((size_t)y * dw + x) * 3 + k] = a * 0.25f;
                }
        s.swap(d);
        sw = dw;
        sh = dh;
    };
    uint32_t cap = std::min<uint32_t>((uint32_t)o.maxSize, KTX2_MAX_COLAB_SIZE);
    while (W > cap || H > cap) halveF(img, W, H);
    float peak = 0.f, sunU = 0.5f, sunV = 0.5f;
    double mean = 0.0, wsum = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
        float sw = std::sin(3.14159265f * (y + 0.5f) / (float)H);   // equirect solid-angle weight
        for (uint32_t x = 0; x < W; ++x) {
            const float* c = &img[((size_t)y * W + x) * 3];
            float lum = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
            mean += lum * sw;
            wsum += sw;
            if (lum > peak) { peak = lum; sunU = (x + 0.5f) / (float)W; sunV = (y + 0.5f) / (float)H; }
        }
    }
    mean /= std::max(wsum, 1e-9);
    const float range = std::min(o.range, std::max(1.f, peak));
    std::vector<RGBA8Level> levels;
    for (;;) {
        RGBA8Level L;
        L.width = W;
        L.height = H;
        L.pixels.resize((size_t)W * H * 4);
        // One multiplier per 4x4 block: BC7 then stores alpha exactly and the colour endpoints stay coherent,
        // so the decoded rgb * a * range has no blocky multiplier noise. rgb is stored with a sqrt curve for
        // precision in the dark range (decoded as rgb^2).
        for (uint32_t by = 0; by < H; by += 4)
            for (uint32_t bx = 0; bx < W; bx += 4) {
                float mx = 0.f;
                for (uint32_t y = by; y < std::min(H, by + 4); ++y)
                    for (uint32_t x = bx; x < std::min(W, bx + 4); ++x)
                        for (int k = 0; k < 3; ++k) mx = std::max(mx, img[((size_t)y * W + x) * 3 + k] / range);
                // BC7 mode selection drops alpha precision on some blocks, which shows as speckled blocks in a
                // magnified sky. The multiplier is therefore global (a = 1, range = min(64, peak)) and the sqrt
                // curve alone carries the dynamic range: no alpha errors, opaque BC7 modes, ~3% steps at 1.0.
                (void)mx;
                float m = 1.f;
                for (uint32_t y = by; y < std::min(H, by + 4); ++y)
                    for (uint32_t x = bx; x < std::min(W, bx + 4); ++x) {
                        size_t i = (size_t)y * W + x;
                        for (int k = 0; k < 3; ++k)
                            L.pixels[i * 4 + k] = (uint8_t)std::lround(
                                std::sqrt(std::clamp(img[i * 3 + k] / range / m, 0.f, 1.f)) * 255.f);
                        L.pixels[i * 4 + 3] = (uint8_t)std::lround(m * 255.f);
                    }
            }
        levels.push_back(std::move(L));
        if (W <= 4 || H <= 4) break;
        halveF(img, W, H);
    }
    fs::create_directories(fs::path(o.output).parent_path());
    writeKtx2BC7(o.output, levels, false, false, 3, cap);
    json meta = {{"source", fs::path(o.input).filename().string()}, {"encoding", "sqrt-global-u3"}, {"range", range},
                 {"width", levels[0].width}, {"height", levels[0].height}, {"levels", levels.size()}, {"peak", peak},
                 {"mean", mean}, {"sun_uv", {sunU, sunV}}};
    std::ofstream(o.output + ".json") << meta.dump(2);
    std::printf("[tools] %s -> %s (%ux%u RGBM x%.0f, %zu mips, source peak %.1f)\n", o.input.c_str(), o.output.c_str(),
                levels[0].width, levels[0].height, range, levels.size(), peak);
    return 0;
}

// ------------------------------------------------------------------------------------------- meshes
static void appendAligned(std::vector<uint8_t>& bin, const void* data, size_t n) {
    while (bin.size() % 4) bin.push_back(0);
    const uint8_t* p = (const uint8_t*)data;
    bin.insert(bin.end(), p, p + n);
}

// ------------------------------------------------------------------------------------------- warship fit-out
// Broadside batteries fitted to the actual hull: horizontal rays find the planking on both sides, the rail height
// comes from the hull's beam profile, and each gun gets a square port cut (dark recess), a raised red port lid
// and a cast-iron barrel run out through the port along the local hull normal.
namespace {
struct Tri { glm::vec3 a, b, c; };
bool rayTri(const glm::vec3& o, const glm::vec3& d, const Tri& t, float& tt, glm::vec3& n) {
    glm::vec3 e1 = t.b - t.a, e2 = t.c - t.a, p = glm::cross(d, e2);
    float det = glm::dot(e1, p);
    if (std::abs(det) < 1e-9f) return false;
    float inv = 1.f / det;
    glm::vec3 s = o - t.a;
    float u = glm::dot(s, p) * inv;
    if (u < 0.f || u > 1.f) return false;
    glm::vec3 q = glm::cross(s, e1);
    float v = glm::dot(d, q) * inv;
    if (v < 0.f || u + v > 1.f) return false;
    float h = glm::dot(e2, q) * inv;
    if (h <= 0.f || h >= tt) return false;
    tt = h;
    n = glm::normalize(glm::cross(e1, e2));
    return true;
}
struct MeshBuilder {
    MeshData m;
    void quad(glm::vec3 p0, glm::vec3 p1, glm::vec3 p2, glm::vec3 p3, glm::vec3 n) {
        uint32_t b = (uint32_t)m.vertices.size();
        glm::vec3 t = glm::normalize(p1 - p0);
        glm::vec3 ps[4] = {p0, p1, p2, p3};
        glm::vec2 uv[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int i = 0; i < 4; ++i) {
            Vertex v{};
            v.pos = ps[i];
            v.normal = n;
            v.uv = uv[i];
            v.tangent = glm::vec4(t, 1.f);
            m.vertices.push_back(v);
        }
        for (uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) m.indices.push_back(b + i);
    }
    // closed box from centre, axes (unit) and half sizes
    void box(glm::vec3 c, glm::vec3 X, glm::vec3 Y, glm::vec3 Z, glm::vec3 h) {
        glm::vec3 ax[3] = {X * h.x, Y * h.y, Z * h.z};
        for (int f = 0; f < 3; ++f)
            for (int s = -1; s <= 1; s += 2) {
                glm::vec3 n = ax[f] * (float)s, u = ax[(f + 1) % 3], v = ax[(f + 2) % 3];
                glm::vec3 cc = c + n;
                if (s > 0) quad(cc - u - v, cc + u - v, cc + u + v, cc - u + v, glm::normalize(n));
                else quad(cc - u - v, cc - u + v, cc + u + v, cc + u - v, glm::normalize(n));
            }
    }
    // tapered cylinder along A from base c (radius r0) to c + A * len (radius r1)
    void cylinder(glm::vec3 c, glm::vec3 A, float len, float r0, float r1, int seg = 12) {
        glm::vec3 U = glm::normalize(glm::cross(A, std::abs(A.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0)));
        glm::vec3 V = glm::cross(A, U);
        uint32_t b = (uint32_t)m.vertices.size();
        for (int i = 0; i <= seg; ++i) {
            float a = 6.2831853f * i / seg;
            glm::vec3 rd = U * std::cos(a) + V * std::sin(a);
            for (int e = 0; e < 2; ++e) {
                Vertex v{};
                v.pos = c + A * (e ? len : 0.f) + rd * (e ? r1 : r0);
                v.normal = rd;
                v.uv = glm::vec2((float)i / seg, (float)e);
                v.tangent = glm::vec4(A, 1.f);
                m.vertices.push_back(v);
            }
        }
        for (int i = 0; i < seg; ++i) {
            uint32_t k = b + i * 2;
            for (uint32_t x : {k, k + 2, k + 1, k + 1, k + 2, k + 3}) m.indices.push_back(x);
        }
        // muzzle face (dark bore shows as the iron colour at this scale)
        glm::vec3 tip = c + A * len;
        uint32_t ctr = (uint32_t)m.vertices.size();
        Vertex cv{};
        cv.pos = tip;
        cv.normal = A;
        cv.tangent = glm::vec4(U, 1.f);
        m.vertices.push_back(cv);
        for (int i = 0; i <= seg; ++i) {
            float a = 6.2831853f * i / seg;
            Vertex v = cv;
            v.pos = tip + (U * std::cos(a) + V * std::sin(a)) * r1;
            m.vertices.push_back(v);
        }
        for (int i = 0; i < seg; ++i) for (uint32_t x : {ctr, ctr + 1 + i, ctr + 2 + i}) m.indices.push_back((uint32_t)x);
    }
};
}  // namespace

static void fitGunDecks(GltfModel& model, int decks, glm::vec3 bmin, glm::vec3 bmax) {
    std::vector<Tri> tris;
    for (auto& p : model.primitives)
        for (size_t i = 0; i + 2 < p.mesh.indices.size(); i += 3)
            tris.push_back({p.mesh.vertices[p.mesh.indices[i]].pos, p.mesh.vertices[p.mesh.indices[i + 1]].pos,
                            p.mesh.vertices[p.mesh.indices[i + 2]].pos});
    auto cast = [&](float y, float z, float side, glm::vec3& hit, glm::vec3& n) {
        glm::vec3 o(side * (bmax.x - bmin.x + 4.f), y, z), d(-side, 0.f, 0.f);
        float tt = 1e9f;
        bool any = false;
        for (auto& t : tris) any |= rayTri(o, d, t, tt, n);
        if (!any) return false;
        hit = o + d * tt;
        if (glm::dot(n, -d) < 0.f) n = -n;   // face the ray origin (outward)
        return true;
    };
    const float L = bmax.z - bmin.z, zc = (bmin.z + bmax.z) * 0.5f;
    // beam profile at midships: the rail is the highest y where the side is still near full beam
    float maxBeam = 0.f;
    std::vector<std::pair<float, float>> prof;
    for (float y = 0.f; y < bmin.y + (bmax.y - bmin.y) * 0.45f; y += 0.25f) {
        glm::vec3 h, n;
        if (cast(y, zc, 1.f, h, n)) { prof.push_back({y, h.x}); maxBeam = std::max(maxBeam, h.x); }
    }
    if (std::getenv("HULL_PROFILE"))
        for (auto& [y, x] : prof) std::printf("   y %.2f  x %.2f\n", y, x);
    float rail = 0.f;
    for (auto& [y, x] : prof)
        if (x > maxBeam * 0.82f) rail = std::max(rail, y);
    std::printf("[tools]   hull: half-beam %.2f m, rail %.2f m above the waterline\n", maxBeam, rail);
    MeshBuilder port, lid, iron, frame;
    int guns = 0;
    for (int dk = 0; dk < decks; ++dk) {
        float y = rail - 0.85f - dk * 1.45f;   // upper battery under the rail, lower battery ~1 m above the water
        if (y < 0.8f) break;
        const float spacing = 2.5f;
        for (float z = zc - L * 0.30f; z <= zc + L * 0.27f; z += spacing) {
            for (float side : {-1.f, 1.f}) {
                glm::vec3 h, n;
                if (!cast(y, z, side, h, n)) continue;
                if (std::abs(h.x) < maxBeam * 0.6f) continue;   // bow / stern taper: skip
                glm::vec3 N = glm::normalize(glm::vec3(n.x, 0.f, n.z));
                glm::vec3 Up(0, 1, 0), T = glm::normalize(glm::cross(Up, N));
                const float ps = 0.36f;   // half port size
                glm::vec3 c = h + n * 0.03f;
                // dark port opening, framed (frame = 4 thin boxes in lid colour)
                port.quad(c - T * ps - Up * ps, c + T * ps - Up * ps, c + T * ps + Up * ps, c - T * ps + Up * ps, n);
                for (int e = 0; e < 4; ++e) {
                    glm::vec3 off = (e < 2 ? Up : T) * (ps + 0.04f) * (e % 2 ? 1.f : -1.f);
                    glm::vec3 hs = e < 2 ? glm::vec3(ps + 0.08f, 0.05f, 0.05f) : glm::vec3(0.05f, ps + 0.08f, 0.05f);
                    frame.box(c + off + n * 0.03f, T, Up, N, hs);
                }
                // lid hinged at the top of the port, raised ~65 deg outward
                glm::vec3 hinge = c + Up * (ps + 0.06f);
                float a = glm::radians(65.f);
                glm::vec3 dir = glm::normalize(Up * std::cos(a) + N * std::sin(a));
                glm::vec3 lc = hinge + dir * ps;
                glm::vec3 ln = glm::normalize(glm::cross(T, dir));
                lid.box(lc, T, dir, ln, glm::vec3(ps + 0.04f, ps, 0.05f));
                // barrel run out: breech inside the port, muzzle ~1.2 m outboard, slight downward set
                glm::vec3 A = glm::normalize(N - Up * 0.03f);
                iron.cylinder(c - A * 0.5f, A, 1.75f, 0.17f, 0.12f);
                iron.cylinder(c + A * 1.12f, A, 0.13f, 0.155f, 0.155f);   // muzzle swell
                ++guns;
            }
        }
    }
    auto add = [&](MeshBuilder& b, const char* name, glm::vec4 col, float rough, float metal) {
        if (b.m.indices.empty()) return;
        GltfMaterial mat;
        mat.name = name;
        mat.baseColor = col;
        mat.roughness = rough;
        mat.metallic = metal;
        model.materials.push_back(mat);
        GltfPrimitive p;
        p.mesh = std::move(b.m);
        p.mesh.bmin = glm::vec3(1e30f);
        p.mesh.bmax = glm::vec3(-1e30f);
        for (auto& v : p.mesh.vertices) {
            p.mesh.bmin = glm::min(p.mesh.bmin, v.pos);
            p.mesh.bmax = glm::max(p.mesh.bmax, v.pos);
        }
        p.material = (int)model.materials.size() - 1;
        model.primitives.push_back(std::move(p));
    };
    add(port, "gunport_recess", glm::vec4(0.012f, 0.01f, 0.009f, 1.f), 0.95f, 0.f);
    add(lid, "gunport_lid_red", glm::vec4(0.16f, 0.028f, 0.018f, 1.f), 0.75f, 0.f);
    add(frame, "gunport_frame", glm::vec4(0.06f, 0.04f, 0.025f, 1.f), 0.85f, 0.f);
    add(iron, "cannon_iron", glm::vec4(0.05f, 0.05f, 0.055f, 1.f), 0.45f, 0.85f);
    std::printf("[tools]   fitted %d guns on %d deck(s)\n", guns, decks);
}

static int normalizeGlb(const AssetToolOptions& o) {
    GltfModel model = loadGltf(o.input, false);
    size_t srcTris = model.triangles;
    // 1. orientation: rotate about +Y so the hull's length runs along +Z like the engine's ships
    glm::mat4 R = glm::rotate(glm::mat4(1.f), glm::radians(o.rotateY), glm::vec3(0, 1, 0));
    glm::vec3 bmin(1e30f), bmax(-1e30f);
    for (auto& p : model.primitives)
        for (auto& v : p.mesh.vertices) {
            v.pos = glm::vec3(R * glm::vec4(v.pos, 1.f));
            v.normal = glm::normalize(glm::mat3(R) * v.normal);
            v.tangent = glm::vec4(glm::normalize(glm::mat3(R) * glm::vec3(v.tangent)), v.tangent.w);
            bmin = glm::min(bmin, v.pos);
            bmax = glm::max(bmax, v.pos);
        }
    // 2. center on x/z (the waterline y = 0 is kept), 3. scale to the target length in meters
    glm::vec3 ext = bmax - bmin;
    float scale = o.length > 0.f ? o.length / std::max(ext.x, ext.z) : 1.f;
    glm::vec3 shift(-(bmin.x + bmax.x) * 0.5f, 0.f, -(bmin.z + bmax.z) * 0.5f);
    bmin = glm::vec3(1e30f);
    bmax = glm::vec3(-1e30f);
    for (auto& p : model.primitives) {
        p.mesh.bmin = glm::vec3(1e30f);
        p.mesh.bmax = glm::vec3(-1e30f);
        for (auto& v : p.mesh.vertices) {
            v.pos = (v.pos + shift) * scale;
            p.mesh.bmin = glm::min(p.mesh.bmin, v.pos);
            p.mesh.bmax = glm::max(p.mesh.bmax, v.pos);
        }
        bmin = glm::min(bmin, p.mesh.bmin);
        bmax = glm::max(bmax, p.mesh.bmax);
    }
    // 4. decimate proportionally when the model is over budget
    size_t tris = 0;
    for (auto& p : model.primitives) tris += p.mesh.indices.size() / 3;
    if (tris > (size_t)o.maxTris) {
        double ratio = (double)o.maxTris / (double)tris;
        tris = 0;
        for (auto& p : model.primitives) {
            auto& m = p.mesh;
            size_t target = std::max<size_t>(3, (size_t)(m.indices.size() * ratio) / 3 * 3);
            std::vector<uint32_t> out(m.indices.size());
            float err = 0.f;
            size_t n = meshopt_simplify(out.data(), m.indices.data(), m.indices.size(), &m.vertices[0].pos.x, m.vertices.size(),
                                        sizeof(Vertex), target, 0.05f, 0, &err);
            if (n > target * 11 / 10)
                n = meshopt_simplifySloppy(out.data(), m.indices.data(), m.indices.size(), &m.vertices[0].pos.x,
                                           m.vertices.size(), sizeof(Vertex), target, 0.1f, &err);
            out.resize(n);
            m.indices.swap(out);
            tris += n / 3;
        }
    }
    if (o.gunDecks > 0) {   // 4b. warship fit-out (after decimation so the guns keep full detail)
        fitGunDecks(model, o.gunDecks, bmin, bmax);
        for (auto& p : model.primitives) {
            bmin = glm::min(bmin, p.mesh.bmin);
            bmax = glm::max(bmax, p.mesh.bmax);
        }
        tris = 0;
        for (auto& p : model.primitives) tris += p.mesh.indices.size() / 3;
    }
    // 5. write a self-contained .glb (geometry + factors); textures go through --encode-texture
    std::vector<uint8_t> bin;
    json j;
    j["asset"] = {{"version", "2.0"}, {"generator", "engine_core --normalize-glb"}};
    j["scene"] = 0;
    j["scenes"] = json::array({{{"nodes", json::array()}}});
    j["nodes"] = json::array();
    j["meshes"] = json::array();
    j["accessors"] = json::array();
    j["bufferViews"] = json::array();
    j["materials"] = json::array();
    for (auto& m : model.materials) {
        json pm = {{"baseColorFactor", {m.baseColor.r, m.baseColor.g, m.baseColor.b, m.baseColor.a}},
                   {"roughnessFactor", m.roughness},
                   {"metallicFactor", m.metallic}};
        json jm = {{"name", m.name}, {"pbrMetallicRoughness", pm}, {"doubleSided", m.doubleSided}};
        if (m.alphaMask) { jm["alphaMode"] = "MASK"; jm["alphaCutoff"] = m.alphaCutoff; }
        j["materials"].push_back(jm);
    }
    auto addView = [&](const void* data, size_t n, int target) {
        while (bin.size() % 4) bin.push_back(0);
        size_t off = bin.size();
        appendAligned(bin, data, n);
        j["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", off}, {"byteLength", n}, {"target", target}});
        return (int)j["bufferViews"].size() - 1;
    };
    for (size_t pi = 0; pi < model.primitives.size(); ++pi) {
        auto& p = model.primitives[pi];
        auto& m = p.mesh;
        if (m.indices.empty()) continue;
        meshopt_optimizeVertexCache(m.indices.data(), m.indices.data(), m.indices.size(), m.vertices.size());
        size_t nv = m.vertices.size();
        std::vector<float> pos(nv * 3), nrm(nv * 3), uv(nv * 2), tng(nv * 4);
        for (size_t v = 0; v < nv; ++v) {
            const Vertex& x = m.vertices[v];
            std::memcpy(&pos[v * 3], &x.pos, 12);
            std::memcpy(&nrm[v * 3], &x.normal, 12);
            std::memcpy(&uv[v * 2], &x.uv, 8);
            std::memcpy(&tng[v * 4], &x.tangent, 16);
        }
        int acc0 = (int)j["accessors"].size();
        j["accessors"].push_back({{"bufferView", addView(pos.data(), pos.size() * 4, 34962)}, {"componentType", 5126},
                                  {"count", nv}, {"type", "VEC3"},
                                  {"min", {m.bmin.x, m.bmin.y, m.bmin.z}}, {"max", {m.bmax.x, m.bmax.y, m.bmax.z}}});
        j["accessors"].push_back({{"bufferView", addView(nrm.data(), nrm.size() * 4, 34962)}, {"componentType", 5126},
                                  {"count", nv}, {"type", "VEC3"}});
        j["accessors"].push_back({{"bufferView", addView(uv.data(), uv.size() * 4, 34962)}, {"componentType", 5126},
                                  {"count", nv}, {"type", "VEC2"}});
        j["accessors"].push_back({{"bufferView", addView(tng.data(), tng.size() * 4, 34962)}, {"componentType", 5126},
                                  {"count", nv}, {"type", "VEC4"}});
        j["accessors"].push_back({{"bufferView", addView(m.indices.data(), m.indices.size() * 4, 34963)},
                                  {"componentType", 5125}, {"count", m.indices.size()}, {"type", "SCALAR"}});
        json prim = {{"attributes", {{"POSITION", acc0}, {"NORMAL", acc0 + 1}, {"TEXCOORD_0", acc0 + 2}, {"TANGENT", acc0 + 3}}},
                     {"indices", acc0 + 4}, {"mode", 4}};
        if (p.material >= 0) prim["material"] = p.material;
        j["meshes"].push_back({{"primitives", json::array({prim})}});
        j["nodes"].push_back({{"mesh", (int)j["meshes"].size() - 1}});
        j["scenes"][0]["nodes"].push_back((int)j["nodes"].size() - 1);
    }
    while (bin.size() % 4) bin.push_back(0);
    j["buffers"] = json::array({{{"byteLength", bin.size()}}});
    std::string js = j.dump();
    while (js.size() % 4) js.push_back(' ');
    fs::create_directories(fs::path(o.output).parent_path());
    std::ofstream f(o.output, std::ios::binary);
    auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
    u32(0x46546C67);
    u32(2);
    u32((uint32_t)(12 + 8 + js.size() + 8 + bin.size()));
    u32((uint32_t)js.size());
    u32(0x4E4F534A);
    f.write(js.data(), (std::streamsize)js.size());
    u32((uint32_t)bin.size());
    u32(0x004E4942);
    f.write((const char*)bin.data(), (std::streamsize)bin.size());
    f.close();

    json side;
    side["source"] = o.input;
    side["source_triangles"] = srcTris;
    side["triangles"] = tris;
    side["scale"] = scale;
    side["rotate_y_deg"] = o.rotateY;
    side["bmin"] = {bmin.x, bmin.y, bmin.z};
    side["bmax"] = {bmax.x, bmax.y, bmax.z};
    side["materials"] = json::array();
    for (auto& m : model.materials)
        side["materials"].push_back({{"name", m.name}, {"albedo", m.albedoFile}, {"normal", m.normalFile}, {"orm", m.ormFile},
                                     {"base_color", {m.baseColor.r, m.baseColor.g, m.baseColor.b}},
                                     {"roughness", m.roughness}, {"metallic", m.metallic}, {"alpha_mask", m.alphaMask},
                                     {"double_sided", m.doubleSided}});
    std::ofstream(o.output + ".json") << side.dump(2);
    std::printf("[tools] %s -> %s: %zu -> %zu tris, scale %.3f, size %.1f x %.1f x %.1f m\n", o.input.c_str(),
                o.output.c_str(), srcTris, tris, scale, bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z);
    return 0;
}

// ------------------------------------------------------------------------------------------- flipbooks
// Volumetric smoke / fire puffs raymarched on the CPU into an 8 x 8 grid of 256^2 frames (2048^2 sheets):
//   color.ktx2    rgb = self-shadowed scattering (grey, tinted at runtime), a = opacity        (BC7 sRGB)
//   normal.ktx2   screen-space normal from the opacity gradient                               (BC7 linear)
//   motion.ktx2   frame-to-frame flow in uv (rg, 0.5 = still, scale in meta.json)            (BC7 linear)
//   emissive.ktx2 fire only: blackbody-ramped heat of the core                               (BC7 sRGB)
namespace {
float fhash(int x, int y, int z) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + (uint32_t)z * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (float)((h ^ (h >> 16)) & 0xffffff) / 16777215.f;
}
float vnoise(glm::vec3 p) {
    glm::vec3 i = glm::floor(p), f = p - i;
    f = f * f * (3.f - 2.f * f);
    int x = (int)i.x, y = (int)i.y, z = (int)i.z;
    auto L = [](float a, float b, float t) { return a + (b - a) * t; };
    return L(L(L(fhash(x, y, z), fhash(x + 1, y, z), f.x), L(fhash(x, y + 1, z), fhash(x + 1, y + 1, z), f.x), f.y),
             L(L(fhash(x, y, z + 1), fhash(x + 1, y, z + 1), f.x), L(fhash(x, y + 1, z + 1), fhash(x + 1, y + 1, z + 1), f.x), f.y), f.z);
}
float fbm(glm::vec3 p, int oct) {
    float a = 0.5f, s = 0.f;
    for (int i = 0; i < oct; ++i) { s += a * vnoise(p); p = p * 2.03f + glm::vec3(1.7f, 9.2f, 3.1f); a *= 0.5f; }
    return s;
}
}  // namespace

// Storm-break sky (equirect, linear HDR): a low, heavy storm deck with a golden break near the horizon where the sun
// burns through, silver-lit cloud edges around the gap, crepuscular rays and distant rain shafts. 2:1, written as
// Radiance .hdr for --encode-hdri. Sun at azimuth 0 (+X), elevation 7 deg.
static int bakeStormSky(const AssetToolOptions& o) {
    const int W = std::min(o.maxSize, 2048), H = W / 2;
    const float PI = 3.14159265f;
    const float sunEl = glm::radians(7.f);
    const glm::vec3 S = glm::normalize(glm::vec3(std::cos(sunEl), std::sin(sunEl), 0.f));
    std::vector<float> img((size_t)W * H * 3);
    std::atomic<int> next{0};
    auto worker = [&] {
        for (int py; (py = next++) < H;) {
            for (int px = 0; px < W; ++px) {
                float u = (px + 0.5f) / W, v = (py + 0.5f) / H;
                float phi = (u - 0.5f) * 2.f * PI, th = v * PI;
                glm::vec3 d(std::sin(th) * std::cos(phi), std::cos(th), std::sin(th) * std::sin(phi));
                float el = std::asin(glm::clamp(d.y, -1.f, 1.f));
                float az = std::atan2(d.z, d.x);   // 0 at the sun
                float cs = glm::dot(d, S);
                // break: a horizontal tear in the deck, centred on the sun, widest along the horizon
                float brk = std::exp(-std::pow((el - sunEl * 1.0f) / 0.085f, 2.f)) * std::exp(-std::pow(az / 0.7f, 2.f));
                brk = glm::clamp(brk * 1.25f, 0.f, 1.f);
                // clear-sky colour seen through the break: gold at the sun, amber -> pale teal away from it
                glm::vec3 clear = glm::mix(glm::vec3(0.30f, 0.33f, 0.35f), glm::vec3(1.25f, 0.62f, 0.22f), std::pow(glm::max(cs, 0.f), 6.f));
                clear += glm::vec3(2.2f, 1.15f, 0.4f) * std::pow(glm::max(cs, 0.f), 60.f);
                // storm deck: big rolling cells on a plane ~1.2 km up (curved so it reaches the horizon)
                glm::vec3 col;
                if (d.y > -0.02f) {
                    float dy = std::max(d.y, 0.0f) + 0.03f;
                    glm::vec2 cp = glm::vec2(d.x, d.z) / dy;
                    glm::vec3 q(cp.x * 0.8f, 0.f, cp.y * 0.8f);
                    float n = fbm(q + glm::vec3(3.1f, 0.f, 7.7f), 7);
                    float n2 = fbm(q * 2.7f + glm::vec3(11.f, 2.f, 5.f), 5);
                    // ragged tear: the smooth break field is eroded by the cloud noise
                    float gap = glm::smoothstep(0.55f, 0.68f, brk * 1.3f + (n - 0.5f) * 2.4f + (n2 - 0.5f) * 1.0f) *
                                glm::smoothstep(0.08f, 0.35f, brk);
                    float cover = 1.f - gap;
                    // underside: mammatus-like light / dark billows, darkest overhead
                    float bill = glm::smoothstep(0.3f, 0.7f, n * 0.7f + n2 * 0.5f - 0.1f);
                    glm::vec3 dark(0.022f, 0.025f, 0.03f), lit(0.17f, 0.165f, 0.17f);
                    float overhead = std::pow(std::max(d.y, 0.f), 0.6f);
                    glm::vec3 base = glm::mix(lit, dark, glm::clamp(bill * 0.95f + overhead * 0.2f, 0.f, 1.f));
                    float towardSun = std::pow(glm::max(cs, 0.f), 4.f);
                    float edge = glm::smoothstep(0.0f, 0.5f, gap) * (1.f - glm::smoothstep(0.5f, 1.f, gap));
                    float near = glm::smoothstep(0.05f, 0.6f, brk);
                    glm::vec3 lining = glm::vec3(4.f, 2.1f, 0.8f) * edge * near * (0.3f + towardSun * 2.f);
                    glm::vec3 cloud = base * (1.f + towardSun * 2.2f * (1.f - bill)) + lining +
                                      glm::vec3(0.9f, 0.45f, 0.15f) * near * (1.f - bill) * 0.35f;
                    glm::vec3 sky = glm::mix(glm::vec3(0.32f, 0.34f, 0.36f), glm::vec3(0.18f, 0.21f, 0.25f), std::pow(std::max(d.y, 0.f), 0.5f));
                    col = glm::mix(cloud, glm::mix(sky, clear, glm::clamp(brk * 1.6f, 0.f, 1.f)), gap);
                    // crepuscular rays fanning up from the break
                    float ang = std::atan2(d.y - S.y, std::max(1e-3f, std::abs(az)) * (az < 0 ? -1.f : 1.f));
                    float rays = std::pow(fbm(glm::vec3(ang * 9.f, 0.f, 1.f), 3), 3.f) * 1.4f;
                    col += glm::vec3(1.3f, 0.8f, 0.4f) * rays * std::pow(glm::max(cs, 0.f), 4.f) * (1.f - cover * 0.6f) *
                           glm::smoothstep(0.f, 0.1f, d.y - 0.01f) * 0.8f;
                    // rain shafts: dark grey veils hanging under the deck far from the sun
                    float shaft = glm::smoothstep(0.55f, 0.8f, fbm(glm::vec3(az * 6.f, 0.f, 3.f), 3)) *
                                  std::exp(-std::max(d.y, 0.f) * 9.f) * (1.f - brk);
                    col = glm::mix(col, glm::vec3(0.09f, 0.095f, 0.10f), shaft * 0.7f);
                    // horizon haze
                    col = glm::mix(col, glm::mix(glm::vec3(0.2f, 0.19f, 0.18f), glm::vec3(0.95f, 0.48f, 0.18f), brk),
                                   std::exp(-std::max(d.y, 0.f) * 28.f) * 0.65f);
                } else {
                    col = glm::vec3(0.035f, 0.04f, 0.045f) + glm::vec3(0.4f, 0.25f, 0.12f) * brk * 0.3f;   // sea below
                }
                // sun disk (0.55 deg) with a soft bloom, partly veiled by the thin edge of the break
                float sd = std::acos(glm::clamp(cs, -1.f, 1.f));
                if (sd < glm::radians(0.55f)) col += glm::vec3(1.f, 0.78f, 0.5f) * 2600.f;
                col += glm::vec3(1.f, 0.7f, 0.4f) * std::exp(-sd / glm::radians(2.2f)) * 9.f;
                size_t i = ((size_t)py * W + px) * 3;
                img[i] = col.x; img[i + 1] = col.y; img[i + 2] = col.z;
            }
        }
    };
    unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    fs::create_directories(fs::path(o.output).parent_path());
    if (!stbi_write_hdr(o.output.c_str(), W, H, 3, img.data())) throw std::runtime_error("cannot write " + o.output);
    std::printf("[tools] storm sky %dx%d -> %s\n", W, H, o.output.c_str());
    return 0;
}

static int bakeFlipbook(const AssetToolOptions& o) {
    const bool fire = o.input == "fire";
    if (!fire && o.input != "smoke") throw std::runtime_error("--bake-flipbook smoke|fire");
    const int G = 8, FR = 256, S = G * FR, NF = G * G, STEPS = 40;
    const float flowScale = 0.05f;   // uv units per frame at full encode range
    std::vector<uint8_t> col((size_t)S * S * 4), nrm((size_t)S * S * 4), mot((size_t)S * S * 4), emi((size_t)S * S * 4, 0);
    auto radius = [&](float t) { return fire ? 0.40f + 0.36f * (1.f - std::exp(-t * 3.f)) : 0.40f + 0.36f * std::sqrt(t); };
    auto rise = [&](float t) { return (fire ? 0.06f : 0.04f) * t; };
    glm::vec3 Ld = glm::normalize(glm::vec3(0.4f, 0.8f, 0.45f));
    auto density = [&](glm::vec3 p, float t, float& heat) {
        float r = radius(t);
        glm::vec3 q = p - glm::vec3(0.f, -0.06f + rise(t), 0.f);
        float n = fbm(q * 3.2f + glm::vec3(0.f, -t * 1.6f, t * 0.7f) + (fire ? 11.f : 0.f), 4);
        float shape = 1.f - glm::length(q * glm::vec3(1.f, 0.9f, 1.f)) / r + (n - 0.5f) * 1.25f;
        float d = glm::smoothstep(0.f, 0.28f, shape);
        float fade = fire ? std::exp(-t * 2.2f) : (1.f - glm::smoothstep(0.55f, 1.f, t));
        heat = fire ? glm::clamp(std::exp(-t * 3.f) * 1.7f * glm::smoothstep(0.05f, 0.6f, shape), 0.f, 1.f) : 0.f;
        float edge = 1.f - glm::smoothstep(0.82f, 0.98f, glm::length(glm::vec2(p.x, p.y)));   // stay inside the cell
        return d * fade * edge * (fire ? 14.f : 9.f);
    };
    std::vector<float> alpha((size_t)S * S);
    std::atomic<int> next{0};
    auto worker = [&] {
        for (int row; (row = next++) < S;) {
            int fy = row / FR, py = row % FR;
            for (int fx = 0; fx < G; ++fx) {
                int f = fy * G + fx;
                float t = (float)f / (NF - 1);
                for (int px = 0; px < FR; ++px) {
                    glm::vec2 uv((px + 0.5f) / FR, (py + 0.5f) / FR);
                    glm::vec3 ro(uv.x * 2.f - 1.f, 1.f - uv.y * 2.f, 1.f);
                    float T = 1.f, dt = 2.f / STEPS;
                    glm::vec3 L(0.f), E(0.f);
                    for (int s = 0; s < STEPS && T > 0.01f; ++s) {
                        glm::vec3 p = ro - glm::vec3(0, 0, (s + 0.5f) * dt);
                        float heat, d = density(p, t, heat);
                        if (d <= 1e-3f) continue;
                        float od = 0.f, hh;
                        for (int k = 1; k <= 3; ++k) od += density(p + Ld * (k * 0.09f), t, hh) * 0.09f;
                        float a = 1.f - std::exp(-d * dt);
                        float lit = std::exp(-od * 1.4f) * 0.85f + 0.15f;
                        L += glm::vec3(lit) * a * T;
                        if (fire) {
                            glm::vec3 bb = glm::mix(glm::vec3(0.9f, 0.18f, 0.02f), glm::vec3(1.f, 0.85f, 0.45f), heat * heat);
                            E += bb * heat * a * T;
                        }
                        T *= 1.f - a;
                    }
                    size_t i = ((size_t)(fy * FR + py) * S + fx * FR + px);
                    float A = 1.f - T;
                    alpha[i] = A;
                    glm::vec3 c = A > 1e-4f ? L / A : glm::vec3(0.f);   // un-premultiplied colour
                    col[i * 4 + 0] = col[i * 4 + 1] = col[i * 4 + 2] = (uint8_t)std::lround(glm::clamp(c.x, 0.f, 1.f) * 255.f);
                    col[i * 4 + 3] = (uint8_t)std::lround(glm::clamp(A, 0.f, 1.f) * 255.f);
                    if (fire) {
                        glm::vec3 e = A > 1e-4f ? glm::clamp(E / A, 0.f, 1.f) : glm::vec3(0.f);
                        for (int k = 0; k < 3; ++k) emi[i * 4 + k] = (uint8_t)std::lround(e[k] * 255.f);
                        emi[i * 4 + 3] = 255;
                    }
                    // flow to the next frame: radial growth + rise, in uv units of one frame cell
                    float tn = std::min(1.f, t + 1.f / (NF - 1));
                    float gr = radius(tn) / radius(t) - 1.f;
                    glm::vec2 mv = (uv - 0.5f) * gr + glm::vec2(0.f, -(rise(tn) - rise(t)) * 0.5f);
                    mot[i * 4 + 0] = (uint8_t)std::lround(glm::clamp(0.5f + mv.x / flowScale * 0.5f, 0.f, 1.f) * 255.f);
                    mot[i * 4 + 1] = (uint8_t)std::lround(glm::clamp(0.5f + mv.y / flowScale * 0.5f, 0.f, 1.f) * 255.f);
                    mot[i * 4 + 2] = 128;
                    mot[i * 4 + 3] = 255;
                }
            }
        }
    };
    unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    // normals from the opacity gradient inside each frame cell (puff reads as a rounded volume)
    for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x) {
            int cx = x / FR * FR, cy = y / FR * FR;
            auto Aat = [&](int xx, int yy) {
                xx = std::clamp(xx, cx, cx + FR - 1);
                yy = std::clamp(yy, cy, cy + FR - 1);
                return alpha[(size_t)yy * S + xx];
            };
            float dx = Aat(x + 2, y) - Aat(x - 2, y), dy = Aat(x, y + 2) - Aat(x, y - 2);
            glm::vec3 n = glm::normalize(glm::vec3(-dx * 3.f, dy * 3.f, 0.35f + alpha[(size_t)y * S + x] * 0.4f));
            size_t i = (size_t)y * S + x;
            nrm[i * 4 + 0] = (uint8_t)std::lround((n.x * 0.5f + 0.5f) * 255.f);
            nrm[i * 4 + 1] = (uint8_t)std::lround((n.y * 0.5f + 0.5f) * 255.f);
            nrm[i * 4 + 2] = (uint8_t)std::lround((n.z * 0.5f + 0.5f) * 255.f);
            nrm[i * 4 + 3] = 255;
        }
    fs::create_directories(o.output);
    auto save = [&](const std::vector<uint8_t>& px, const char* name, bool srgb) {
        RGBA8Level L0;
        L0.width = L0.height = (uint32_t)S;
        L0.pixels = px;
        // mips stop at one 32 px frame cell so frames never bleed into each other badly
        auto levels = mipChain(std::move(L0), srgb, 2048);
        while (levels.size() > 4) levels.pop_back();
        writeKtx2BC7((fs::path(o.output) / name).string(), levels, srgb, srgb);
    };
    if (std::getenv("FLIPBOOK_PREVIEW")) {   // composited over grey for inspection
        std::vector<uint8_t> pv((size_t)S * S * 3);
        for (size_t i = 0; i < (size_t)S * S; ++i)
            for (int k = 0; k < 3; ++k) {
                float a = col[i * 4 + 3] / 255.f;
                float c = (fire ? std::min(255.f, col[i * 4 + k] * 0.3f + emi[i * 4 + k]) : col[i * 4 + k]) * a + 90.f * (1.f - a);
                pv[i * 3 + k] = (uint8_t)std::lround(std::min(c, 255.f));
            }
        stbi_write_png((fs::path(o.output) / "preview.png").string().c_str(), S, S, 3, pv.data(), S * 3);
    }
    save(col, "color.ktx2", true);
    save(nrm, "normal.ktx2", false);
    save(mot, "motion.ktx2", false);
    if (fire) save(emi, "emissive.ktx2", true);
    json meta = {{"kind", o.input}, {"grid", G}, {"frame_size", FR}, {"size", S}, {"frames", NF},
                 {"flow_scale", flowScale}, {"maps", fire ? json::array({"color", "normal", "motion", "emissive"})
                                                          : json::array({"color", "normal", "motion"})}};
    std::ofstream(fs::path(o.output) / "meta.json") << meta.dump(2);
    std::printf("[tools] flipbook %s -> %s (%dx%d sheets, %d frames of %d^2, BC7 KTX2)\n", o.input.c_str(), o.output.c_str(),
                S, S, NF, FR);
    return 0;
}

int runAssetTool(const AssetToolOptions& o) {
    if ((o.input.empty() && o.mode != "bake-storm-sky") || o.output.empty()) throw std::runtime_error(o.mode + " needs an input and an output path");
    if (o.mode == "normalize-glb") return normalizeGlb(o);
    if (o.mode == "encode-texture") return encodeTexture(o);
    if (o.mode == "encode-hdri") return encodeHdri(o);
    if (o.mode == "bake-flipbook") return bakeFlipbook(o);
    if (o.mode == "bake-storm-sky") return bakeStormSky(o);
    if (o.mode == "fracture-mesh") {
        FractureOptions fo;
        fo.input = o.input;
        fo.outputDir = o.output;
        fo.pieces = o.pieces;
        fo.style = o.style;
        fo.seed = o.seed;
        fo.maxEdge = o.maxEdge;
        return runFractureTool(fo);
    }
    throw std::runtime_error("unknown tool " + o.mode);
}
