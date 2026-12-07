#include "VertexCacheLoader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

bool VertexCacheMesh::load(VkCore& vk, const std::string& vcachePath, const MeshData& baseMesh,
                           const std::vector<VcachePart>& parts) {
    destroy(vk);
    std::ifstream f(vcachePath, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[vcache] error: cannot open %s\n", vcachePath.c_str());
        return false;
    }
    VcacheHeader hdr{};
    if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        std::fprintf(stderr, "[vcache] error: truncated header in %s\n", vcachePath.c_str());
        return false;
    }
    if (std::memcmp(hdr.magic, "VCAC", 4) != 0 || hdr.version != 1u) {
        std::fprintf(stderr, "[vcache] error: invalid magic/version in %s (ver=%u)\n",
                     vcachePath.c_str(), hdr.version);
        return false;
    }
    if (hdr.vertCount == 0 || hdr.frameCount == 0 || hdr.fps <= 0.f) {
        std::fprintf(stderr, "[vcache] error: invalid header counts in %s (verts=%u frames=%u fps=%.2f)\n",
                     vcachePath.c_str(), hdr.vertCount, hdr.frameCount, hdr.fps);
        return false;
    }
    if (hdr.vertCount != baseMesh.vertices.size()) {
        throw std::runtime_error("[vcache] vertex count mismatch for " + vcachePath + ": cache has " +
                                 std::to_string(hdr.vertCount) + " verts, base mesh has " +
                                 std::to_string(baseMesh.vertices.size()) + " verts");
    }

    const size_t totalFloats = (size_t)hdr.frameCount * hdr.vertCount * 3u;
    frames_.resize(totalFloats);
    if (!f.read(reinterpret_cast<char*>(frames_.data()), (std::streamsize)(totalFloats * sizeof(float)))) {
        frames_.clear();
        std::fprintf(stderr, "[vcache] error: truncated frame payload in %s (expected %zu bytes)\n",
                     vcachePath.c_str(), totalFloats * sizeof(float));
        return false;
    }

    vertCount_ = hdr.vertCount;
    frameCount_ = hdr.frameCount;
    fps_ = hdr.fps;
    baseVerts_ = baseMesh.vertices;
    indices_ = baseMesh.indices;
    indexCount_ = (uint32_t)indices_.size();
    parts_ = parts;
    workVerts_ = baseVerts_;
    tanAcc_.resize(vertCount_, glm::vec3(0.f));
    bitAcc_.resize(vertCount_, glm::vec3(0.f));

    const VkDeviceSize vboBytes = (VkDeviceSize)vertCount_ * sizeof(Vertex);
    for (uint32_t s = 0; s < RING_SLOTS; ++s) {
        vboRing_[s] = vk.createBuffer(vboBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                      BufferMem::HostUpload, "host_visible");
        std::memcpy(vboRing_[s].mapped, baseVerts_.data(), (size_t)vboBytes);
    }
    ibo_ = vk.createBuffer((VkDeviceSize)indices_.size() * sizeof(uint32_t),
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT, BufferMem::DeviceLocal, "buffers");
    vk.upload(ibo_, indices_.data(), (VkDeviceSize)indices_.size() * sizeof(uint32_t));

    lastTime_ = -1e30f;
    lastSlot_ = ~0u;
    update(0.f, 0u);
    std::printf("[vcache] loaded %s: %u verts, %u tris, %u frames @ %.1f fps (%.2f MB host ring)\n",
                vcachePath.c_str(), vertCount_, indexCount_ / 3u, frameCount_, fps_,
                (double)(vboBytes * RING_SLOTS) / 1048576.0);
    return true;
}

void VertexCacheMesh::update(float timeSec, uint32_t slot) {
    if (!valid()) return;
    const uint32_t ringSlot = slot % RING_SLOTS;
    if (ringSlot == lastSlot_ && std::fabs(timeSec - lastTime_) < 1e-6f) return;

    const float maxF = (float)(frameCount_ - 1u);
    const float fPos = std::clamp(timeSec * fps_, 0.f, maxF);
    const uint32_t f0 = (uint32_t)std::floor(fPos);
    const uint32_t f1 = std::min(f0 + 1u, frameCount_ - 1u);
    const float alpha = fPos - (float)f0;
    const float invAlpha = 1.f - alpha;

    const size_t stride = (size_t)vertCount_ * 3u;
    const float* p0 = frames_.data() + (size_t)f0 * stride;
    const float* p1 = frames_.data() + (size_t)f1 * stride;

    // 1. Sub-frame linear position interpolation + zero normal/tangent accumulators
    for (uint32_t v = 0; v < vertCount_; ++v) {
        const size_t o = (size_t)v * 3u;
        Vertex& dst = workVerts_[v];
        dst.pos.x = p0[o + 0] * invAlpha + p1[o + 0] * alpha;
        dst.pos.y = p0[o + 1] * invAlpha + p1[o + 1] * alpha;
        dst.pos.z = p0[o + 2] * invAlpha + p1[o + 2] * alpha;
        dst.normal = glm::vec3(0.f);
        dst.uv = baseVerts_[v].uv;
        tanAcc_[v] = glm::vec3(0.f);
        bitAcc_[v] = glm::vec3(0.f);
    }

    // 2. Smooth area-weighted face normal + UV tangent accumulation
    const size_t nIdx = indices_.size();
    for (size_t i = 0; i + 2 < nIdx; i += 3) {
        const uint32_t a = indices_[i];
        const uint32_t b = indices_[i + 1];
        const uint32_t c = indices_[i + 2];
        const Vertex& A = workVerts_[a];
        const Vertex& B = workVerts_[b];
        const Vertex& C = workVerts_[c];
        const glm::vec3 e1 = B.pos - A.pos;
        const glm::vec3 e2 = C.pos - A.pos;
        const glm::vec3 fn = glm::cross(e1, e2);
        workVerts_[a].normal += fn;
        workVerts_[b].normal += fn;
        workVerts_[c].normal += fn;

        const glm::vec2 d1 = B.uv - A.uv;
        const glm::vec2 d2 = C.uv - A.uv;
        const float det = d1.x * d2.y - d2.x * d1.y;
        const float invDet = (std::fabs(det) > 1e-10f) ? (1.f / det) : 0.f;
        if (invDet != 0.f) {
            const glm::vec3 t = (e1 * d2.y - e2 * d1.y) * invDet;
            const glm::vec3 bt = (e2 * d1.x - e1 * d2.x) * invDet;
            tanAcc_[a] += t;  tanAcc_[b] += t;  tanAcc_[c] += t;
            bitAcc_[a] += bt; bitAcc_[b] += bt; bitAcc_[c] += bt;
        }
    }

    // 3. Normalize smooth normals & Gram-Schmidt orthonormalized tangents (NaN-proof)
    for (uint32_t v = 0; v < vertCount_; ++v) {
        Vertex& dst = workVerts_[v];
        const float n2 = glm::dot(dst.normal, dst.normal);
        glm::vec3 n = (n2 > 1e-16f) ? (dst.normal / std::sqrt(n2)) : baseVerts_[v].normal;
        if (glm::dot(n, n) < 1e-12f) n = glm::vec3(0.f, 1.f, 0.f);
        dst.normal = n;

        glm::vec3 t = tanAcc_[v] - n * glm::dot(n, tanAcc_[v]);
        const float t2 = glm::dot(t, t);
        if (t2 > 1e-12f) {
            t /= std::sqrt(t2);
            const float w = glm::dot(glm::cross(n, t), -bitAcc_[v]) < 0.f ? -1.f : 1.f;
            dst.tangent = glm::vec4(t, w);
        } else {
            glm::vec3 fb = baseVerts_[v].tangent;
            fb = fb - n * glm::dot(n, fb);
            const float fb2 = glm::dot(fb, fb);
            if (fb2 > 1e-12f) {
                dst.tangent = glm::vec4(fb / std::sqrt(fb2), baseVerts_[v].tangent.w);
            } else {
                glm::vec3 ortho = std::fabs(n.x) < 0.9f ? glm::cross(n, glm::vec3(1.f, 0.f, 0.f))
                                                        : glm::cross(n, glm::vec3(0.f, 1.f, 0.f));
                dst.tangent = glm::vec4(glm::normalize(ortho), 1.f);
            }
        }
    }

    // 4. Stream into mapped HOST_COHERENT VBO slot (zero GPU race with FrameWriter)
    std::memcpy(vboRing_[ringSlot].mapped, workVerts_.data(), (size_t)vertCount_ * sizeof(Vertex));
    lastTime_ = timeSec;
    lastSlot_ = ringSlot;
}

void VertexCacheMesh::bind(VkCommandBuffer cb, uint32_t slot) const {
    if (!valid()) return;
    const VkDeviceSize zero = 0;
    const VkBuffer vb = vboRing_[slot % RING_SLOTS].buffer;
    vkCmdBindVertexBuffers(cb, 0, 1, &vb, &zero);
    vkCmdBindIndexBuffer(cb, ibo_.buffer, 0, VK_INDEX_TYPE_UINT32);
}

void VertexCacheMesh::destroy(VkCore& vk) {
    for (uint32_t s = 0; s < RING_SLOTS; ++s) {
        vk.destroyBuffer(vboRing_[s]);
    }
    vk.destroyBuffer(ibo_);
    baseVerts_.clear();
    indices_.clear();
    parts_.clear();
    frames_.clear();
    workVerts_.clear();
    tanAcc_.clear();
    bitAcc_.clear();
    vertCount_ = 0;
    frameCount_ = 0;
    indexCount_ = 0;
    lastTime_ = -1e30f;
    lastSlot_ = ~0u;
}
