#include "ImpostorRenderer.hpp"

#include "Ktx2Texture.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
using json = nlohmann::json;

static float halfToFloat(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, out;
    if (e == 0) out = s;   // zero / denormals flushed (yaw and scale are never that small)
    else if (e == 31) out = s | 0x7f800000u | (m << 13);
    else out = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

void ImpostorRenderer::load(VkCore& vk, const std::vector<ImpostorDesc>& descs, const std::string& root,
                            VkDescriptorSetLayout atlasLayout, VkDescriptorSetLayout instanceLayout, VkSampler sampler) {
    auto abs = [&](const std::string& p) { return fs::path(p).is_absolute() ? fs::path(p) : fs::path(root) / p; };
    auto alloc = [&](VkDescriptorSetLayout l) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = vk.descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &l;
        VkDescriptorSet s;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &s));
        return s;
    };
    for (const ImpostorDesc& d : descs) {
        if (!vk.hasBC) throw std::runtime_error("impostors need BC7 texture support");
        ImpostorAsset a;
        a.id = d.id;
        a.tint = d.tint;
        std::ifstream mf(abs(d.meta));
        if (!mf) throw std::runtime_error("impostor meta missing: " + abs(d.meta).string());
        json m = json::parse(mf);
        a.grid = m.value("grid", 8);
        a.size = m.value("size", 2048);
        a.levels = m.value("levels", 1);
        a.radius = m.value("radius", 1.f);
        a.roughness = m.value("roughness", 0.8f);
        auto c = m.value("center", json::array({0, 0, 0}));
        a.center = glm::vec3(c[0].get<float>(), c[1].get<float>(), c[2].get<float>());
        a.albedo = uploadKtx2(vk, abs(d.albedo).string(), "impostor_atlases");
        a.normal = uploadKtx2(vk, abs(d.normal).string(), "impostor_atlases");
        a.depth = uploadKtx2(vk, abs(d.depth).string(), "impostor_atlases");

        std::ifstream inf(abs(d.instances), std::ios::binary | std::ios::ate);
        if (!inf) throw std::runtime_error("impostor instances missing: " + abs(d.instances).string());
        size_t bytes = (size_t)inf.tellg();
        a.count = (uint32_t)std::min<size_t>(bytes / 16, d.count > 0 ? (size_t)d.count : bytes / 16);
        a.cpuInstances.resize(a.count);
        inf.seekg(0);
        inf.read((char*)a.cpuInstances.data(), (std::streamsize)a.count * 16);
        a.instances = vk.createBuffer(std::max<size_t>(16, (size_t)a.count * 16), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false,
                                      "impostor_instances");
        vk.upload(a.instances, a.cpuInstances.data(), (size_t)a.count * 16);

        a.atlasSet = alloc(atlasLayout);
        const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        writeDescriptors(vk, a.atlasSet, {{CIS, a.albedo.view, sampler, RO}, {CIS, a.normal.view, sampler, RO},
                                          {CIS, a.depth.view, sampler, RO}});
        a.instanceSet = alloc(instanceLayout);
        writeDescriptors(vk, a.instanceSet, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, 0, {}, a.instances.buffer}});
        std::printf("[engine] impostor %-12s %7u instances, atlas %d px BC7 x3 (%d mips), grid %dx%d\n", a.id.c_str(), a.count,
                    a.size, a.levels, a.grid, a.grid);
        assets.push_back(std::move(a));
    }
}

void ImpostorRenderer::destroy(VkCore& vk) {
    for (auto& a : assets) {
        vk.destroyImage(a.albedo);
        vk.destroyImage(a.normal);
        vk.destroyImage(a.depth);
        vk.destroyBuffer(a.instances);
    }
    assets.clear();
}

void ImpostorRenderer::record(VkCommandBuffer cb, VkPipelineLayout layout, bool shadowPass, float pixelAngle) const {
    for (const auto& a : assets) {
        if (!a.count) continue;
        VkDescriptorSet sets[2] = {a.atlasSet, a.instanceSet};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 2, sets, 0, nullptr);
        ImpostorPC pc{glm::vec4(a.center, a.radius),
                      glm::vec4((float)a.grid, a.roughness, shadowPass ? 1.f : 0.f, (float)(a.levels - 1)),
                      glm::vec4(pixelAngle, (float)(a.size / a.grid), 0.5f, 4.f), glm::vec4(a.tint, (float)a.count)};
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        constexpr uint32_t QUADS_PER_INSTANCE = 64;   // must match octahedral_impostor.vert
        vkCmdDraw(cb, 6 * QUADS_PER_INSTANCE, (a.count + QUADS_PER_INSTANCE - 1) / QUADS_PER_INSTANCE, 0, 0);
    }
}

uint32_t ImpostorRenderer::countVisible(const glm::mat4& vp) const {
    glm::mat4 m = glm::transpose(vp);
    glm::vec4 planes[6] = {m[3] + m[0], m[3] - m[0], m[3] + m[1], m[3] - m[1], m[2], m[3] - m[2]};
    for (auto& p : planes) p /= glm::length(glm::vec3(p));
    uint32_t n = 0;
    for (const auto& a : assets)
        for (const glm::vec4& I : a.cpuInstances) {
            uint32_t bits;
            std::memcpy(&bits, &I.w, 4);
            float yaw = halfToFloat((uint16_t)(bits & 0xffff)), scale = halfToFloat((uint16_t)(bits >> 16));
            float c = std::cos(yaw), s = std::sin(yaw);
            glm::vec3 lc = a.center * scale;
            glm::vec3 C = glm::vec3(I) + glm::vec3(c * lc.x + s * lc.z, lc.y, -s * lc.x + c * lc.z);
            float r = a.radius * scale;
            bool in = true;
            for (auto& p : planes)
                if (glm::dot(glm::vec3(p), C) + p.w < -r) { in = false; break; }
            n += in;
        }
    return n;
}

uint32_t ImpostorRenderer::totalInstances() const {
    uint32_t n = 0;
    for (auto& a : assets) n += a.count;
    return n;
}
