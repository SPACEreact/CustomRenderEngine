#include "FoliageParticles.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct FoliageParticleGPU {
    glm::vec4 posKind;   // xyz = world pos, w = kind (0=leaf, 1=pollen mote, 2=wind streak)
    glm::vec4 velPhase;  // xyz = world vel, w = flutter phase
    glm::vec4 rotSize;   // xyz = Euler pitch/yaw/roll, w = world size (m)
    glm::vec4 angSeed;   // xyz = angular vel, w = seed [0..1]
};
static_assert(sizeof(FoliageParticleGPU) == 64, "FoliageParticleGPU must be 64 bytes");

struct FoliageSimPC {
    glm::vec4 volCenterTime;
    glm::vec4 volHalfDt;
    glm::vec4 canopyOriginR;
    glm::vec4 terrainParams;
    glm::uvec4 meta;
};
static_assert(sizeof(FoliageSimPC) == 80, "FoliageSimPC must be 80 bytes");

struct FoliageDrawPC {
    glm::vec4 colorAType;
    glm::vec4 colorBPad;
    glm::vec4 sssColorPad;
    glm::vec4 extra;
};
static_assert(sizeof(FoliageDrawPC) == 64, "FoliageDrawPC must be 64 bytes");

} // namespace

void FoliageParticles::init(VkCore& vk, const InitInfo& info) {
    destroy(vk);
    if (!info.desc || !info.desc->enabled || info.desc->count <= 0) return;

    cfg = *info.desc;
    terrainParams = info.terrainParams;
    frameSet = info.frameSet;
    count = (uint32_t)std::clamp(cfg.count, 512, 65536);
    leafTypeId = (cfg.leafType == "ginkgo") ? 1u : ((cfg.leafType == "ash") ? 2u : 0u);

    const VkDeviceSize bufBytes = (VkDeviceSize)count * sizeof(FoliageParticleGPU);
    particleBuf = vk.createBuffer(bufBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  BufferMem::HostUpload, "buffers");
    std::memset(particleBuf.mapped, 0, (size_t)bufBytes);

    const auto UB = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    const auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const std::string d = info.shaderDir + "/";

    // 1. Compute advection pass (foliage_particles.comp)
    simPass.create(vk, d + "foliage_particles.comp.spv", {UB, SB, CIS}, sizeof(FoliageSimPC));
    simPass.addSet(vk, {{UB, 0, 0, {}, info.uboBuffer},
                        {SB, 0, 0, {}, particleBuf.buffer},
                        {CIS, info.terrainView, info.linearClamp, RO}});

    // 2. Depth-tested alpha-blended graphics pipeline into hdrA (pre-SSGI/SSR/Accum)
    VkDescriptorSetLayoutBinding bindings[3] = {
        {0, SB, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {1, CIS, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, CIS, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 3;
    dli.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &dli, nullptr, &drawSetLayout));

    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = vk.descPool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &drawSetLayout;
    VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &drawSet));
    writeDescriptors(vk, drawSet, {{SB, 0, 0, {}, particleBuf.buffer},
                                   {CIS, info.shadowView, info.shadowSampler, VK_IMAGE_LAYOUT_GENERAL},
                                   {CIS, info.irradianceView, info.cubeSampler, RO}});

    VkDescriptorSetLayout sets[2] = {info.frameLayout, drawSetLayout};
    VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(FoliageDrawPC)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 2;
    pli.pSetLayouts = sets;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pr;
    VK_CHECK(vkCreatePipelineLayout(vk.device, &pli, nullptr, &pipeLayout));

    VkShaderModule vs = vk.loadShader(d + "foliage_particles.vert.spv");
    VkShaderModule fs = vk.loadShader(d + "foliage_particles.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main"}};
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
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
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
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &info.hdrFormat;
    ri.depthAttachmentFormat = info.depthFormat;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pi.pNext = &ri;
    pi.stageCount = 2;
    pi.pStages = stages;
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &ds;
    pi.pColorBlendState = &cbs;
    pi.pDynamicState = &dy;
    pi.layout = pipeLayout;
    VK_CHECK(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe));
    vkDestroyShaderModule(vk.device, vs, nullptr);
    vkDestroyShaderModule(vk.device, fs, nullptr);

    active = true;
    std::printf("[engine] foliage particles: %u (%s leaves + pollen + wind streaks, %.2f MB SSBO)\n",
                count, cfg.leafType.c_str(), (double)bufBytes / 1048576.0);
}

void FoliageParticles::destroy(VkCore& vk) {
    if (pipe) vkDestroyPipeline(vk.device, pipe, nullptr);
    if (pipeLayout) vkDestroyPipelineLayout(vk.device, pipeLayout, nullptr);
    if (drawSetLayout) vkDestroyDescriptorSetLayout(vk.device, drawSetLayout, nullptr);
    pipe = VK_NULL_HANDLE;
    pipeLayout = VK_NULL_HANDLE;
    drawSetLayout = VK_NULL_HANDLE;
    drawSet = VK_NULL_HANDLE;
    simPass.destroy(vk);
    vk.destroyBuffer(particleBuf);
    active = false;
    count = 0;
}

void FoliageParticles::reset(VkCore&, const glm::vec3& camPos, const glm::vec3& camFwd, uint32_t seed) {
    if (!enabled() || !particleBuf.mapped) return;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(0.f, 1.f);

    glm::vec3 volC = camPos + camFwd * 15.f;
    volC.y = camPos.y + 2.4f;
    glm::vec3 halfE = cfg.volumeSize * 0.5f;
    halfE.y = std::min(halfE.y, 9.5f);

    auto* dst = (FoliageParticleGPU*)particleBuf.mapped;
    const uint32_t nLeaves = (count * 78u) / 100u;
    const uint32_t nPollen = (count * 16u) / 100u;

    for (uint32_t i = 0; i < count; ++i) {
        FoliageParticleGPU p{};
        int kind = (i < nLeaves) ? 0 : ((i < nLeaves + nPollen) ? 1 : 2);
        glm::vec3 pos{};
        if (kind == 0 && (i % 8u) < 3u && cfg.canopyRadius > 0.5f) {
            // 37.5% of leaves seed inside & streaming downwind from the hero gnarled maple canopy!
            float a = U(rng) * 6.2831853f;
            float r = std::sqrt(U(rng)) * cfg.canopyRadius * 1.35f;
            float drift = U(rng) * 20.f;
            pos = cfg.canopyOrigin + glm::vec3(std::cos(a) * r + drift * 0.85f,
                                               (U(rng) - 0.58f) * cfg.canopyRadius * 0.9f,
                                               std::sin(a) * r + drift * 0.25f);
        } else {
            pos = volC + glm::vec3((U(rng) * 2.f - 1.f) * halfE.x,
                                   (U(rng) * 2.f - 1.f) * halfE.y,
                                   (U(rng) * 2.f - 1.f) * halfE.z);
        }

        float sz = (kind == 0) ? (0.072f + U(rng) * 0.095f)
                 : ((kind == 1) ? (0.016f + U(rng) * 0.020f) : (0.018f + U(rng) * 0.014f));
        p.posKind = glm::vec4(pos, (float)kind);
        p.velPhase = glm::vec4((U(rng) - 0.5f) * 2.f, -0.4f - U(rng) * 0.5f, (U(rng) - 0.5f) * 2.f, U(rng) * 6.2831853f);
        p.rotSize = glm::vec4(U(rng) * 6.2831853f, U(rng) * 6.2831853f, U(rng) * 6.2831853f, sz);
        p.angSeed = glm::vec4((U(rng) - 0.5f) * 4.f, (U(rng) - 0.5f) * 4.f, (U(rng) - 0.5f) * 4.f, U(rng));
        dst[i] = p;
    }
}

void FoliageParticles::step(VkCommandBuffer cb, float tSim, float dtSim,
                            const glm::vec3& camPos, const glm::vec3& camFwd) const {
    if (!enabled()) return;
    glm::vec3 volC = camPos + camFwd * 15.f;
    volC.y = camPos.y + 2.4f;
    glm::vec3 halfE = cfg.volumeSize * 0.5f;
    halfE.y = std::min(halfE.y, 9.5f);

    FoliageSimPC pc{};
    pc.volCenterTime = glm::vec4(volC, tSim);
    pc.volHalfDt = glm::vec4(halfE, dtSim);
    pc.canopyOriginR = glm::vec4(cfg.canopyOrigin, cfg.canopyRadius);
    pc.terrainParams = terrainParams;
    pc.meta = glm::uvec4(count, leafTypeId, 0u, 0u);

    simPass.bind(cb, 0);
    vkCmdPushConstants(cb, simPass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, (count + 63u) / 64u, 1, 1);
}

void FoliageParticles::draw(VkCommandBuffer cb, VkImageView hdrView, VkImageView depthView,
                            uint32_t W, uint32_t H, float tSim) const {
    if (!enabled()) return;
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView = hdrView;
    ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    da.imageView = depthView;
    da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {W, H}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    vkCmdBeginRendering(cb, &ri);
    VkViewport vp{0.f, 0.f, (float)W, (float)H, 0.f, 1.f};
    VkRect2D sc{{0, 0}, {W, H}};
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDescriptorSet sets[2] = {frameSet, drawSet};
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 2, sets, 0, nullptr);
    FoliageDrawPC pc{};
    pc.colorAType = glm::vec4(cfg.colorA, (float)leafTypeId);
    pc.colorBPad = glm::vec4(cfg.colorB, 0.f);
    pc.sssColorPad = glm::vec4(cfg.sssColor, 0.f);
    pc.extra = glm::vec4(tSim, 0.f, 0.f, 0.f);
    vkCmdPushConstants(cb, pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
    vkCmdDraw(cb, 6, count, 0, 0);
    vkCmdEndRendering(cb);
}
