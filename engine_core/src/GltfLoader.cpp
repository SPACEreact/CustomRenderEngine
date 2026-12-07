#include "GltfLoader.hpp"

#include <fastgltf/core.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <stb_image.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;

std::string hashFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    uint64_t h = 1469598103934665603ull;
    char buf[1 << 16];
    while (f) {
        f.read(buf, sizeof(buf));
        for (std::streamsize i = 0; i < f.gcount(); ++i) h = (h ^ (uint8_t)buf[i]) * 1099511628211ull;
    }
    char out[17];
    std::snprintf(out, sizeof(out), "%016llx", (unsigned long long)h);
    return out;
}

static void computeTangents(MeshData& m) {
    std::vector<glm::vec3> tan(m.vertices.size(), glm::vec3(0)), bit(m.vertices.size(), glm::vec3(0));
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        uint32_t a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
        const Vertex &A = m.vertices[a], &B = m.vertices[b], &C = m.vertices[c];
        glm::vec3 e1 = B.pos - A.pos, e2 = C.pos - A.pos;
        glm::vec2 d1 = B.uv - A.uv, d2 = C.uv - A.uv;
        float r = d1.x * d2.y - d2.x * d1.y;
        r = std::fabs(r) < 1e-12f ? 1.f : 1.f / r;
        glm::vec3 t = (e1 * d2.y - e2 * d1.y) * r, bt = (e2 * d1.x - e1 * d2.x) * r;
        for (uint32_t v : {a, b, c}) { tan[v] += t; bit[v] += bt; }
    }
    for (size_t v = 0; v < m.vertices.size(); ++v) {
        glm::vec3 n = m.vertices[v].normal, t = tan[v] - n * glm::dot(n, tan[v]);
        if (glm::dot(t, t) < 1e-12f) t = std::fabs(n.x) < 0.9f ? glm::cross(n, glm::vec3(1, 0, 0)) : glm::cross(n, glm::vec3(0, 1, 0));
        t = glm::normalize(t);
        // Vulkan/glTF top-left UVs have +v pointing down; OpenGL normal maps (+G = up) align with -dP/dv.
        float w = glm::dot(glm::cross(n, t), -bit[v]) < 0.f ? -1.f : 1.f;
        m.vertices[v].tangent = glm::vec4(t, w);
    }
}

static const fastgltf::Image* textureImage(const fastgltf::Asset& a, size_t texIndex) {
    if (texIndex >= a.textures.size()) return nullptr;
    const auto& t = a.textures[texIndex];
    if (!t.imageIndex) return nullptr;
    return &a.images[*t.imageIndex];
}

static std::string externalPath(const fastgltf::Image* img, const fs::path& base) {
    if (!img) return {};
    if (auto* u = std::get_if<fastgltf::sources::URI>(&img->data))
        if (u->uri.isLocalPath()) return (base / u->uri.fspath()).lexically_normal().string();
    return {};
}

static bool decodeImage(const fastgltf::Asset& a, const fastgltf::Image* img, const fs::path& base, GltfMaterial& out) {
    if (!img) return false;
    int w, h, c;
    stbi_uc* px = nullptr;
    auto fromMemory = [&](const std::byte* d, size_t n) { px = stbi_load_from_memory((const stbi_uc*)d, (int)n, &w, &h, &c, 4); };
    std::visit(fastgltf::visitor{
                   [&](const fastgltf::sources::URI& u) {
                       if (u.uri.isLocalPath()) px = stbi_load((base / u.uri.fspath()).string().c_str(), &w, &h, &c, 4);
                   },
                   [&](const fastgltf::sources::Array& v) { fromMemory(v.bytes.data(), v.bytes.size()); },
                   [&](const fastgltf::sources::Vector& v) { fromMemory(v.bytes.data(), v.bytes.size()); },
                   [&](const fastgltf::sources::BufferView& bv) {
                       const auto& view = a.bufferViews[bv.bufferViewIndex];
                       const auto& buf = a.buffers[view.bufferIndex];
                       std::visit(fastgltf::visitor{
                                      [&](const fastgltf::sources::Array& v) { fromMemory(v.bytes.data() + view.byteOffset, view.byteLength); },
                                      [&](const fastgltf::sources::Vector& v) { fromMemory(v.bytes.data() + view.byteOffset, view.byteLength); },
                                      [](auto&) {}},
                                  buf.data);
                   },
                   [](auto&) {}},
               img->data);
    if (!px) return false;
    out.width = w;
    out.height = h;
    out.rgba.assign(px, px + (size_t)w * h * 4);
    stbi_image_free(px);
    return true;
}

GltfModel loadGltf(const std::string& path, bool decodeBaseColor) {
    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None) throw std::runtime_error("fastgltf: cannot read " + path);
    fastgltf::Parser parser(fastgltf::Extensions::KHR_texture_transform | fastgltf::Extensions::KHR_materials_emissive_strength);
    fs::path base = fs::path(path).parent_path();
    auto asset = parser.loadGltf(data.get(), base, fastgltf::Options::LoadExternalBuffers | fastgltf::Options::GenerateMeshIndices);
    if (asset.error() != fastgltf::Error::None)
        throw std::runtime_error("fastgltf: cannot parse " + path + ": " + std::string(fastgltf::getErrorMessage(asset.error())));
    fastgltf::Asset& a = asset.get();

    GltfModel model;
    for (size_t i = 0; i < a.materials.size(); ++i) {
        const auto& m = a.materials[i];
        GltfMaterial g;
        g.name = std::string(m.name);
        const auto& f = m.pbrData.baseColorFactor;
        g.baseColor = glm::vec4(f[0], f[1], f[2], f[3]);
        g.roughness = m.pbrData.roughnessFactor;
        g.metallic = m.pbrData.metallicFactor;
        if (m.pbrData.baseColorTexture) {
            const auto* img = textureImage(a, m.pbrData.baseColorTexture->textureIndex);
            g.albedoFile = externalPath(img, base);
            if (decodeBaseColor && !decodeImage(a, img, base, g))
                std::fprintf(stderr, "[gltf] warning: cannot decode base color image of material %zu\n", i);
        }
        if (m.normalTexture) g.normalFile = externalPath(textureImage(a, m.normalTexture->textureIndex), base);
        if (m.pbrData.metallicRoughnessTexture)
            g.ormFile = externalPath(textureImage(a, m.pbrData.metallicRoughnessTexture->textureIndex), base);
        g.alphaMask = m.alphaMode != fastgltf::AlphaMode::Opaque;
        g.alphaCutoff = m.alphaMode == fastgltf::AlphaMode::Mask ? m.alphaCutoff : 0.5f;
        g.doubleSided = m.doubleSided;
        model.materials.push_back(std::move(g));
    }

    size_t sceneIndex = a.defaultScene.value_or(0);
    if (a.scenes.empty()) throw std::runtime_error("no scenes in " + path);
    fastgltf::iterateSceneNodes(a, sceneIndex, fastgltf::math::fmat4x4(), [&](fastgltf::Node& node, fastgltf::math::fmat4x4 wm) {
        if (!node.meshIndex) return;
        glm::mat4 M;
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) M[c][r] = wm[c][r];
        glm::mat3 N = glm::transpose(glm::inverse(glm::mat3(M)));
        for (const auto& prim : a.meshes[*node.meshIndex].primitives) {
            if (prim.type != fastgltf::PrimitiveType::Triangles) continue;
            auto posIt = prim.findAttribute("POSITION");
            if (posIt == prim.attributes.end()) continue;
            auto nrmIt = prim.findAttribute("NORMAL"), uvIt = prim.findAttribute("TEXCOORD_0"), tngIt = prim.findAttribute("TANGENT");
            bool hasN = nrmIt != prim.attributes.end(), hasUV = uvIt != prim.attributes.end(), hasT = tngIt != prim.attributes.end();
            const auto& posAcc = a.accessors[posIt->accessorIndex];
            GltfPrimitive gp;
            gp.material = prim.materialIndex ? (int)*prim.materialIndex : -1;
            MeshData& md = gp.mesh;
            md.vertices.resize(posAcc.count);
            for (auto& vx : md.vertices) {
                vx.normal = glm::vec3(0, 1, 0);
                vx.uv = glm::vec2(0);
                vx.tangent = glm::vec4(1, 0, 0, 1);
            }
            fastgltf::iterateAccessorWithIndex<glm::vec3>(a, posAcc, [&](glm::vec3 p, size_t v) {
                Vertex& vx = md.vertices[v];
                vx.pos = glm::vec3(M * glm::vec4(p, 1.f));
                md.bmin = glm::min(md.bmin, vx.pos);
                md.bmax = glm::max(md.bmax, vx.pos);
            });
            if (hasN)
                fastgltf::iterateAccessorWithIndex<glm::vec3>(a, a.accessors[nrmIt->accessorIndex], [&](glm::vec3 n, size_t v) {
                    md.vertices[v].normal = glm::normalize(N * n);
                });
            if (hasUV)
                fastgltf::iterateAccessorWithIndex<glm::vec2>(a, a.accessors[uvIt->accessorIndex], [&](glm::vec2 t, size_t v) {
                    md.vertices[v].uv = t;
                });
            if (hasT)
                fastgltf::iterateAccessorWithIndex<glm::vec4>(a, a.accessors[tngIt->accessorIndex], [&](glm::vec4 t, size_t v) {
                    md.vertices[v].tangent = glm::vec4(glm::normalize(glm::mat3(M) * glm::vec3(t)), t.w);
                });
            if (prim.indicesAccessor) {
                const auto& ia = a.accessors[*prim.indicesAccessor];
                md.indices.resize(ia.count);
                fastgltf::copyFromAccessor<std::uint32_t>(a, ia, md.indices.data());
            } else {
                md.indices.resize(posAcc.count);
                for (size_t k = 0; k < posAcc.count; ++k) md.indices[k] = (uint32_t)k;
            }
            if (glm::determinant(glm::mat3(M)) < 0.f)   // mirrored node: keep counter-clockwise winding
                for (size_t k = 0; k + 2 < md.indices.size(); k += 3) std::swap(md.indices[k + 1], md.indices[k + 2]);
            if (!hasN) {   // smooth normals from faces
                for (auto& v : md.vertices) v.normal = glm::vec3(0);
                for (size_t k = 0; k + 2 < md.indices.size(); k += 3) {
                    Vertex &x = md.vertices[md.indices[k]], &y = md.vertices[md.indices[k + 1]], &z = md.vertices[md.indices[k + 2]];
                    glm::vec3 fn = glm::cross(y.pos - x.pos, z.pos - x.pos);
                    x.normal += fn; y.normal += fn; z.normal += fn;
                }
                for (auto& v : md.vertices) v.normal = glm::dot(v.normal, v.normal) > 0 ? glm::normalize(v.normal) : glm::vec3(0, 1, 0);
            }
            if (!hasT) computeTangents(md);
            model.bmin = glm::min(model.bmin, md.bmin);
            model.bmax = glm::max(model.bmax, md.bmax);
            model.triangles += md.indices.size() / 3;
            model.primitives.push_back(std::move(gp));
        }
    });
    if (model.primitives.empty()) throw std::runtime_error("no triangle primitives in " + path);
    return model;
}

MeshData GltfModel::merged() const {
    MeshData out;
    for (auto& p : primitives) {
        uint32_t base = (uint32_t)out.vertices.size();
        out.vertices.insert(out.vertices.end(), p.mesh.vertices.begin(), p.mesh.vertices.end());
        for (uint32_t i : p.mesh.indices) out.indices.push_back(base + i);
        out.bmin = glm::min(out.bmin, p.mesh.bmin);
        out.bmax = glm::max(out.bmax, p.mesh.bmax);
    }
    return out;
}

GltfSceneNodes loadGltfNodes(const std::string& path) {
    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None) throw std::runtime_error("fastgltf: cannot read " + path);
    fastgltf::Parser parser(fastgltf::Extensions::KHR_texture_transform | fastgltf::Extensions::KHR_materials_emissive_strength);
    fs::path base = fs::path(path).parent_path();
    auto asset = parser.loadGltf(data.get(), base, fastgltf::Options::LoadExternalBuffers | fastgltf::Options::GenerateMeshIndices);
    if (asset.error() != fastgltf::Error::None)
        throw std::runtime_error("fastgltf: cannot parse " + path + ": " + std::string(fastgltf::getErrorMessage(asset.error())));
    fastgltf::Asset& a = asset.get();

    GltfSceneNodes out;
    for (size_t i = 0; i < a.materials.size(); ++i) {
        const auto& m = a.materials[i];
        GltfMaterial g;
        g.name = std::string(m.name);
        const auto& f = m.pbrData.baseColorFactor;
        g.baseColor = glm::vec4(f[0], f[1], f[2], f[3]);
        g.roughness = m.pbrData.roughnessFactor;
        g.metallic = m.pbrData.metallicFactor;
        if (m.pbrData.baseColorTexture) g.albedoFile = externalPath(textureImage(a, m.pbrData.baseColorTexture->textureIndex), base);
        if (m.normalTexture) g.normalFile = externalPath(textureImage(a, m.normalTexture->textureIndex), base);
        if (m.pbrData.metallicRoughnessTexture)
            g.ormFile = externalPath(textureImage(a, m.pbrData.metallicRoughnessTexture->textureIndex), base);
        g.alphaMask = m.alphaMode != fastgltf::AlphaMode::Opaque;
        g.alphaCutoff = m.alphaMode == fastgltf::AlphaMode::Mask ? m.alphaCutoff : 0.5f;
        g.doubleSided = m.doubleSided;
        out.materials.push_back(std::move(g));
    }

    size_t sceneIndex = a.defaultScene.value_or(0);
    if (a.scenes.empty()) throw std::runtime_error("no scenes in " + path);
    fastgltf::iterateSceneNodes(a, sceneIndex, fastgltf::math::fmat4x4(), [&](fastgltf::Node& node, fastgltf::math::fmat4x4 wm) {
        if (!node.meshIndex) return;
        glm::mat4 M;
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) M[c][r] = wm[c][r];
        glm::mat3 N = glm::transpose(glm::inverse(glm::mat3(M)));
        GltfNodeMesh nm;
        nm.name = std::string(node.name);
        for (const auto& prim : a.meshes[*node.meshIndex].primitives) {
            if (prim.type != fastgltf::PrimitiveType::Triangles) continue;
            auto posIt = prim.findAttribute("POSITION");
            if (posIt == prim.attributes.end()) continue;
            auto nrmIt = prim.findAttribute("NORMAL"), uvIt = prim.findAttribute("TEXCOORD_0"), tngIt = prim.findAttribute("TANGENT");
            bool hasN = nrmIt != prim.attributes.end(), hasUV = uvIt != prim.attributes.end(), hasT = tngIt != prim.attributes.end();
            const auto& posAcc = a.accessors[posIt->accessorIndex];
            GltfPrimitive gp;
            gp.material = prim.materialIndex ? (int)*prim.materialIndex : -1;
            MeshData& md = gp.mesh;
            md.vertices.resize(posAcc.count);
            for (auto& vx : md.vertices) {
                vx.normal = glm::vec3(0, 1, 0);
                vx.uv = glm::vec2(0);
                vx.tangent = glm::vec4(1, 0, 0, 1);
            }
            fastgltf::iterateAccessorWithIndex<glm::vec3>(a, posAcc, [&](glm::vec3 p, size_t v) {
                Vertex& vx = md.vertices[v];
                vx.pos = glm::vec3(M * glm::vec4(p, 1.f));
                md.bmin = glm::min(md.bmin, vx.pos);
                md.bmax = glm::max(md.bmax, vx.pos);
            });
            if (hasN)
                fastgltf::iterateAccessorWithIndex<glm::vec3>(a, a.accessors[nrmIt->accessorIndex], [&](glm::vec3 n, size_t v) {
                    md.vertices[v].normal = glm::normalize(N * n);
                });
            if (hasUV)
                fastgltf::iterateAccessorWithIndex<glm::vec2>(a, a.accessors[uvIt->accessorIndex], [&](glm::vec2 t, size_t v) {
                    md.vertices[v].uv = t;
                });
            if (hasT)
                fastgltf::iterateAccessorWithIndex<glm::vec4>(a, a.accessors[tngIt->accessorIndex], [&](glm::vec4 t, size_t v) {
                    md.vertices[v].tangent = glm::vec4(glm::normalize(glm::mat3(M) * glm::vec3(t)), t.w);
                });
            if (prim.indicesAccessor) {
                const auto& ia = a.accessors[*prim.indicesAccessor];
                md.indices.resize(ia.count);
                fastgltf::copyFromAccessor<std::uint32_t>(a, ia, md.indices.data());
            } else {
                md.indices.resize(posAcc.count);
                for (size_t k = 0; k < posAcc.count; ++k) md.indices[k] = (uint32_t)k;
            }
            if (glm::determinant(glm::mat3(M)) < 0.f)
                for (size_t k = 0; k + 2 < md.indices.size(); k += 3) std::swap(md.indices[k + 1], md.indices[k + 2]);
            if (!hasN) {
                for (auto& v : md.vertices) v.normal = glm::vec3(0);
                for (size_t k = 0; k + 2 < md.indices.size(); k += 3) {
                    Vertex &x = md.vertices[md.indices[k]], &y = md.vertices[md.indices[k + 1]], &z = md.vertices[md.indices[k + 2]];
                    glm::vec3 fn = glm::cross(y.pos - x.pos, z.pos - x.pos);
                    x.normal += fn; y.normal += fn; z.normal += fn;
                }
                for (auto& v : md.vertices) v.normal = glm::dot(v.normal, v.normal) > 0 ? glm::normalize(v.normal) : glm::vec3(0, 1, 0);
            }
            if (!hasT) computeTangents(md);
            nm.bmin = glm::min(nm.bmin, md.bmin);
            nm.bmax = glm::max(nm.bmax, md.bmax);
            out.triangles += md.indices.size() / 3;
            nm.primitives.push_back(std::move(gp));
        }
        if (!nm.primitives.empty()) {
            out.bmin = glm::min(out.bmin, nm.bmin);
            out.bmax = glm::max(out.bmax, nm.bmax);
            out.nodes.push_back(std::move(nm));
        }
    });
    if (out.nodes.empty()) throw std::runtime_error("no triangle nodes in " + path);
    return out;
}
