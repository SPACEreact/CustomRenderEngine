#include "SmokeParticles.hpp"

#include "Ktx2Texture.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace {
struct SpriteGPU {
    glm::vec4 posSize, params, tint, emis;
};

struct Rng {   // deterministic per emitter
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed * 747796405u + 2891336453u) {}
    float next() {
        s = s * 747796405u + 2891336453u;
        uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        return (float)((w >> 22u) ^ w) / 4294967296.f;
    }
    float range(float a, float b) { return a + (b - a) * next(); }
};
}  // namespace

void SmokeParticles::init(VkCore& vk, const std::string& root, const std::map<std::string, std::string>& flipbooks,
                          const std::string& shaderDir, const Inputs& in) {
    auto sm = flipbooks.find("smoke"), fi = flipbooks.find("fire");
    if (sm == flipbooks.end() || fi == flipbooks.end()) return;
    auto dir = [&](const std::string& d) { return fs::path(d).is_absolute() ? fs::path(d) : fs::path(root) / d; };
    fs::path ds = dir(sm->second), df = dir(fi->second);
    const char* names[7] = {"color.ktx2", "normal.ktx2", "motion.ktx2", "color.ktx2", "normal.ktx2", "motion.ktx2", "emissive.ktx2"};
    try {
        for (int i = 0; i < 7; ++i) {
            tex[i] = uploadKtx2(vk, ((i < 3 ? ds : df) / names[i]).string(), "flipbooks");
            texBytes += fs::file_size((i < 3 ? ds : df) / names[i]);
        }
        auto flow = [](const fs::path& d) {
            std::ifstream f(d / "meta.json");
            return f ? nlohmann::json::parse(f).value("flow_scale", 0.05f) : 0.05f;
        };
        flowSmoke = flow(ds);
        flowFire = flow(df);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[engine] warning: flipbooks unavailable (%s), bursts stay volumetric\n", e.what());
        for (auto& t : tex) vk.destroyImage(t);
        return;
    }
    W = in.width;
    H = in.height;
    frameSet = in.frameSet;
    rt = vk.createImage({W, H, 1}, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_TYPE_2D, 1, "render_targets");
    {
        VkCommandBuffer cb = vk.beginOneShot();
        VkCore::imageBarrier(cb, rt.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        vk.endOneShot(cb);
    }
    sprites = vk.createBuffer(capacity * sizeof(SpriteGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, "buffers");
    keys = vk.createBuffer(capacity * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, "buffers");
    sheetSampler = vk.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false, 3.f);

    const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    std::vector<VkDescriptorSetLayoutBinding> b(12);
    for (uint32_t i = 0; i < 12; ++i)
        b[i] = {i, (i == 0 || i == 10) ? SB : CIS, 1,
                (VkShaderStageFlags)((i == 0 || i == 10) ? VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT
                                                         : VK_SHADER_STAGE_FRAGMENT_BIT), nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = (uint32_t)b.size();
    li.pBindings = b.data();
    VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &li, nullptr, &setLayout));
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = vk.descPool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &setLayout;
    VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &set));
    const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    std::vector<Binding> wb = {{SB, 0, 0, {}, sprites.buffer}, {CIS, in.gDepth->view, in.nearestClamp}};
    for (int i = 0; i < 7; ++i) wb.push_back({CIS, tex[i].view, sheetSampler, RO});
    wb.push_back({CIS, in.irradiance->view, in.cubeSampler, RO});
    wb.push_back({SB, 0, 0, {}, keys.buffer});
    wb.push_back({CIS, in.shadowMap->view, in.shadowSampler});
    writeDescriptors(vk, set, wb);

    VkDescriptorSetLayout sets[2] = {in.frameLayout, setLayout};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 2;
    pli.pSetLayouts = sets;
    VK_CHECK(vkCreatePipelineLayout(vk.device, &pli, nullptr, &layout));

    VkShaderModule vs = vk.loadShader(shaderDir + "/particle.vert.spv"), fsm = vk.loadShader(shaderDir + "/particle.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fsm, "main"}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;   // premultiplied "over", sprites arrive back to front
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;
    VkFormat fmt = rt.format;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &fmt;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pi.pNext = &ri;
    pi.stageCount = 2;
    pi.pStages = stages;
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &dss;
    pi.pColorBlendState = &cbs;
    pi.pDynamicState = &dy;
    pi.layout = layout;
    VK_CHECK(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe));
    vkDestroyShaderModule(vk.device, vs, nullptr);
    vkDestroyShaderModule(vk.device, fsm, nullptr);

    const auto UB = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sort.create(vk, shaderDir + "/particle_sort.comp.spv", {UB, SB, SB}, 16);
    sort.addSet(vk, {{UB, 0, 0, {}, in.ubo}, {SB, 0, 0, {}, sprites.buffer}, {SB, 0, 0, {}, keys.buffer}});
    blend.create(vk, shaderDir + "/particle_blend.comp.spv", {UB, CIS, SI});
    blend.addSet(vk, {{UB, 0, 0, {}, in.ubo}, {CIS, rt.view, in.nearestClamp}, {SI, in.hdr->view}});
    ok = true;
    std::printf("[engine] flipbook particles: smoke %s, fire %s (%.1f MB BC7)\n", ds.string().c_str(), df.string().c_str(),
                texBytes / 1048576.0);
}

uint32_t SmokeParticles::update(const ShotDesc& shot, float t, const glm::vec3& camPos,
                                const std::vector<SplashEvent>& splashes) {
    count = 0;
    if (!ok) return 0;
    std::vector<SpriteGPU> out;
    const glm::vec3 wind(0.9f, 0.f, 0.35f);
    auto lensFade = [&](const glm::vec3& p, float rad) -> float {
        float d = glm::length(p - camPos);
        float lo = std::max(0.55f, rad * 0.32f);
        float hi = std::max(lo + 0.8f, rad * 0.95f);
        if (d <= lo) return 0.f;
        if (d >= hi) return 1.f;
        float u = (d - lo) / (hi - lo);
        return u * u * (3.f - 2.f * u);
    };
    for (const VolumeDesc& V : shot.volumes) {
        if (V.kind != 1 || t < V.startTime) continue;
        float age = t - V.startTime;
        glm::vec3 ext = (V.bmax - V.bmin) * 0.5f;
        glm::vec3 c((V.bmin.x + V.bmax.x) * 0.5f, V.bmin.y + ext.y * 0.35f, (V.bmin.z + V.bmax.z) * 0.5f);
        float R = std::min(ext.x, ext.z);
        Rng rng((uint32_t)(V.seed * 100003.f) + 17u);
        // fireball: short-lived, fast, self-emissive core
        for (int i = 0; i < 16; ++i) {
            float delay = rng.range(0.f, 0.15f), life = rng.range(0.9f, 1.4f);
            float th = rng.range(0.f, 6.2831853f), ph = std::acos(rng.range(-0.2f, 1.f));
            glm::vec3 dir(std::sin(ph) * std::cos(th), std::cos(ph), std::sin(ph) * std::sin(th));
            float speed = R * rng.range(1.0f, 2.2f), size = R * rng.range(0.45f, 0.75f), rot = rng.range(0.f, 6.2831853f),
                  spin = rng.range(-0.6f, 0.6f);
            float a = age - delay;
            if (a < 0.f || a > life) continue;
            const float k = 3.2f;
            glm::vec3 p = c + dir * speed * (1.f - std::exp(-k * a)) / k + glm::vec3(0, 1, 0) * (V.riseSpeed * 1.6f * a);
            float sz = size * (0.55f + 0.45f * (1.f - std::exp(-a * 4.f)));
            float lf = lensFade(p, sz);
            if (lf <= 0.01f) continue;
            SpriteGPU s;
            s.posSize = glm::vec4(p, sz);
            s.params = glm::vec4(a / life * 63.f, rot + spin * a, 1.f, lf * 0.88f);
            s.tint = glm::vec4(V.albedo * 0.42f, V.emissionStrength * 0.085f * lf);
            s.emis = glm::vec4(V.emission, flowFire);
            out.push_back(s);
        }
        // smoke: rises, spreads and drifts with the wind, lingering for the rest of the shot
        for (int i = 0; i < 56; ++i) {
            float delay = rng.range(0.05f, 0.7f), life = rng.range(6.5f, 9.f);
            float th = rng.range(0.f, 6.2831853f), ph = std::acos(rng.range(0.f, 1.f));
            glm::vec3 dir(std::sin(ph) * std::cos(th), std::cos(ph) * 0.8f + 0.2f, std::sin(ph) * std::sin(th));
            float speed = R * rng.range(0.6f, 1.6f), size = R * rng.range(0.6f, 0.95f), rot = rng.range(0.f, 6.2831853f),
                  spin = rng.range(-0.15f, 0.15f), shade = rng.range(0.75f, 1.1f);
            float a = age - delay;
            if (a < 0.f || a > life) continue;
            const float k = 1.4f;
            glm::vec3 p = c + dir * speed * (1.f - std::exp(-k * a)) / k +
                          glm::vec3(0, 1, 0) * (V.riseSpeed * (1.4f + 1.2f * rng.range(0.f, 1.f)) * a + R * 0.25f) + wind * a * 0.6f;
            float sz = size * (0.8f + 0.35f * std::sqrt(a));
            float lf = lensFade(p, sz);
            if (lf <= 0.01f) continue;
            SpriteGPU s;
            s.posSize = glm::vec4(p, sz);
            s.params = glm::vec4(a / life * 63.f, rot + spin * a, 0.f, std::min(1.f, a * 4.f) * 0.92f * lf);
            s.tint = glm::vec4(V.albedo * shade * 0.78f, 0.f);
            s.emis = glm::vec4(0.f, 0.f, 0.f, flowSmoke);
            out.push_back(s);
        }
    }
    // Module 4: Ballistic water-impact spray plumes (triggered when Tier-1/Tier-2 debris strikes the ocean surface)
    for (const SplashEvent& sp : splashes) {
        if (t < sp.startTime) continue;
        float age = t - sp.startTime;
        if (age > 2.4f) continue;
        Rng rng(sp.seed ^ 0x9e3779b9u);
        float energy = std::clamp(sp.speed / 10.f, 0.55f, 2.2f);
        float baseR = std::clamp(sp.radius, 0.9f, 5.0f);
        // 10 upward ballistic water-jet crown columns under real gravity
        for (int i = 0; i < 10; ++i) {
            float delay = rng.range(0.f, 0.06f);
            float life = rng.range(1.05f, 1.85f);
            float a = age - delay;
            if (a < 0.f || a > life) continue;
            float th = rng.range(0.f, 6.2831853f);
            float cone = rng.range(0.10f, 0.46f);
            float vy = sp.speed * rng.range(0.82f, 1.45f) + 3.2f;
            float vr = baseR * rng.range(1.1f, 2.5f) * energy;
            float drag = (1.f - std::exp(-1.8f * a)) / 1.8f;
            glm::vec3 p = sp.pos + glm::vec3(std::cos(th) * vr * cone * drag,
                                             std::max(-0.35f, vy * a - 4.905f * a * a),
                                             std::sin(th) * vr * cone * drag) + wind * a * 0.35f;
            float sz = baseR * rng.range(0.55f, 1.05f) * (0.45f + 0.95f * std::sqrt(a / life));
            float lf = lensFade(p, sz);
            if (lf <= 0.01f) continue;
            float fadeIn = std::min(1.f, a * 14.f);
            float fadeOut = std::pow(std::clamp(1.f - a / life, 0.f, 1.f), 1.35f);
            SpriteGPU s;
            s.posSize = glm::vec4(p, sz);
            s.params = glm::vec4((a / life) * 63.f, rng.range(0.f, 6.283f) + rng.range(-0.4f, 0.4f) * a,
                                 0.f, fadeIn * fadeOut * 0.82f * lf);
            s.tint = glm::vec4(1.42f, 1.52f, 1.60f, 0.f);
            s.emis = glm::vec4(0.f, 0.f, 0.f, flowSmoke);
            out.push_back(s);
        }
        // 8 radial water-surface spray skirt & lingering sea mist wisps
        for (int i = 0; i < 8; ++i) {
            float delay = rng.range(0.02f, 0.14f);
            float life = rng.range(1.35f, 2.25f);
            float a = age - delay;
            if (a < 0.f || a > life) continue;
            float th = rng.range(0.f, 6.2831853f);
            float vr = baseR * rng.range(1.6f, 3.2f) * energy;
            float drag = (1.f - std::exp(-2.1f * a)) / 2.1f;
            float h = std::max(0.15f, rng.range(1.2f, 3.6f) * energy * a - 2.4f * a * a);
            glm::vec3 p = sp.pos + glm::vec3(std::cos(th) * vr * drag, h, std::sin(th) * vr * drag) + wind * a * 0.55f;
            float sz = baseR * rng.range(0.75f, 1.35f) * (0.6f + 0.85f * std::sqrt(a));
            float lf = lensFade(p, sz);
            if (lf <= 0.01f) continue;
            float fadeIn = std::min(1.f, a * 10.f);
            float fadeOut = std::pow(std::clamp(1.f - a / life, 0.f, 1.f), 1.6f);
            SpriteGPU s;
            s.posSize = glm::vec4(p, sz);
            s.params = glm::vec4((a / life) * 63.f, rng.range(0.f, 6.283f) + rng.range(-0.25f, 0.25f) * a,
                                 0.f, fadeIn * fadeOut * 0.62f * lf);
            s.tint = glm::vec4(1.32f, 1.44f, 1.54f, 0.f);
            s.emis = glm::vec4(0.f, 0.f, 0.f, flowSmoke);
            out.push_back(s);
        }
    }
    count = (uint32_t)std::min<size_t>(out.size(), capacity);
    padded = 1;
    while (padded < count) padded <<= 1;
    std::memcpy(sprites.mapped, out.data(), count * sizeof(SpriteGPU));
    return count;
}

void SmokeParticles::record(VkCommandBuffer cb) {
    if (!ok || !count) return;
    {   // bitonic sort of (distance, index) pairs: far to near
        auto pass = [&](uint32_t k, uint32_t j, uint32_t mode, uint32_t threads) {
            uint32_t pc[4] = {k, j, count, mode};
            vkCmdPushConstants(cb, sort.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, (threads + 63) / 64, 1, 1);
            VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        };
        sort.bind(cb);
        pass(padded, 0, 0, padded);
        for (uint32_t k = 2; k <= padded; k <<= 1)
            for (uint32_t j = k >> 1; j > 0; j >>= 1) pass(k, j, 1, padded);
    }
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView = rt.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color = {{0.f, 0.f, 0.f, 0.f}};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {W, H}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    vkCmdBeginRendering(cb, &ri);
    VkViewport vp{0, 0, (float)W, (float)H, 0, 1};
    VkRect2D sc{{0, 0}, {W, H}};
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDescriptorSet sets[2] = {frameSet, set};
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 2, sets, 0, nullptr);
    vkCmdDraw(cb, 6, count, 0, 0);
    vkCmdEndRendering(cb);
    VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    blend.bind(cb);
    vkCmdDispatch(cb, (W + 7) / 8, (H + 7) / 8, 1);
}

void SmokeParticles::destroy(VkCore& vk) {
    if (!ok) return;
    vkDeviceWaitIdle(vk.device);
    blend.destroy(vk);
    sort.destroy(vk);
    vk.destroyBuffer(keys);
    vkDestroyPipeline(vk.device, pipe, nullptr);
    vkDestroyPipelineLayout(vk.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(vk.device, setLayout, nullptr);
    vkDestroySampler(vk.device, sheetSampler, nullptr);
    vk.destroyBuffer(sprites);
    vk.destroyImage(rt);
    for (auto& t : tex) vk.destroyImage(t);
    ok = false;
}
