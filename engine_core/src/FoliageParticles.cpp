#include "FoliageParticles.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct FoliageParticleGPU {
    glm::vec4 posKind;   // xyz = world pos, w = kind (0=leaf, 1=mote, 2=mist ribbon, 3=grass seed/fleck)
    glm::vec4 velPhase;  // xyz = world vel, w = flutter phase
    glm::vec4 rotSize;   // xyz = Euler (kind 0) OR (x, y, sunbeamGlow, -) for kinds 1..3; w = world size (m)
    glm::vec4 angSeed;   // xyz = angular vel, w = seed [0..1]
};
static_assert(sizeof(FoliageParticleGPU) == 64, "FoliageParticleGPU must be 64 bytes");

struct FoliageSimPC {
    glm::vec4 volCenterTime;
    glm::vec4 volHalfDt;
    glm::vec4 canopyOriginR;
    glm::vec4 terrainParams;
    glm::uvec4 meta; // x = count, y = leafType, z = frameSeed, w = allowDepthCollide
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
    count = (uint32_t)std::clamp(cfg.count, 512, 1000000);
    leafTypeId = (cfg.leafType == "ginkgo") ? 1u
               : ((cfg.leafType == "ash") ? 2u
               : ((cfg.leafType == "dust") ? 3u : 0u));

    const VkDeviceSize bufBytes = (VkDeviceSize)count * sizeof(FoliageParticleGPU);
    particleBuf = vk.createBuffer(bufBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  BufferMem::DeviceLocal, "buffers");
    visibleIdxBuf = vk.createBuffer((VkDeviceSize)count * sizeof(uint32_t),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, BufferMem::DeviceLocal, "buffers");
    indirectBuf = vk.createBuffer(sizeof(VkDrawIndirectCommand),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  BufferMem::DeviceLocal, "buffers");

    const auto UB = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    const auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const auto G = VK_IMAGE_LAYOUT_GENERAL;
    const std::string d = info.shaderDir + "/";

    VkImageView depthV = info.gDepthView ? info.gDepthView : info.terrainView;
    VkImageView normV = info.gNormalView ? info.gNormalView : info.terrainView;
    VkImageView froxV = info.froxelView ? info.froxelView : info.terrainView;
    VkSampler nSamp = info.nearestClamp ? info.nearestClamp : info.linearClamp;

    // 1. Compute advection + G-buffer collision + indirect frustum cull pass
    simPass.create(vk, d + "foliage_particles.comp.spv",
                   {UB, SB, SB, SB, CIS, CIS, CIS, CIS}, sizeof(FoliageSimPC));
    simPass.addSet(vk, {{UB, 0, 0, {}, info.uboBuffer},
                        {SB, 0, 0, {}, particleBuf.buffer},
                        {SB, 0, 0, {}, visibleIdxBuf.buffer},
                        {SB, 0, 0, {}, indirectBuf.buffer},
                        {CIS, info.terrainView, info.linearClamp, RO},
                        {CIS, depthV, nSamp, G},
                        {CIS, normV, nSamp, G},
                        {CIS, froxV, info.linearClamp, G}});

    // 2. Depth-tested alpha-blended indirect graphics pipeline into hdrA
    VkDescriptorSetLayoutBinding bindings[4] = {
        {0, SB, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {1, CIS, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, CIS, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, SB, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 4;
    dli.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &dli, nullptr, &drawSetLayout));

    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = vk.descPool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &drawSetLayout;
    VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &drawSet));
    writeDescriptors(vk, drawSet, {{SB, 0, 0, {}, particleBuf.buffer},
                                   {CIS, info.shadowView, info.shadowSampler, G},
                                   {CIS, info.irradianceView, info.cubeSampler, RO},
                                   {SB, 0, 0, {}, visibleIdxBuf.buffer}});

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
    const double totalMB = (double)(bufBytes + (VkDeviceSize)count * 4u) / 1048576.0;
    std::printf("[engine] 4-layer GPU particles: %u (%s leaves + dust motes + mist ribbons + grass seeds, %.2f MB)\n",
                count, cfg.leafType.c_str(), totalMB);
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
    vk.destroyBuffer(visibleIdxBuf);
    vk.destroyBuffer(indirectBuf);
    active = false;
    count = 0;
}

void FoliageParticles::reset(VkCore& vk, const glm::vec3& camPos, const glm::vec3& camFwd, uint32_t seed) {
    if (!enabled()) return;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(0.f, 1.f);

    glm::vec3 volC = camPos + camFwd * 16.f;
    volC.y = camPos.y + 2.4f;
    glm::vec3 halfE = cfg.volumeSize * 0.5f;
    halfE.y = std::min(halfE.y, 10.5f);

    std::vector<FoliageParticleGPU> initData(count);
    // Adaptive 4-layer budget across local_4gb (25K) -> local_overdrive (500K) -> colab_overdrive (1M)
    // Pure "dust" mode spawns 100% Layer 1 sunlit beam motes without autumn leaves or floor mist cards.
    const bool dustOnly = (leafTypeId == 3u);
    const uint32_t nLeaves = dustOnly ? 0u : std::clamp((count * 6u) / 100u, std::min(count / 2u, 12000u), 55000u);
    const uint32_t nMist = dustOnly ? 0u : std::clamp((count * 2u) / 100u, std::min(count / 10u, 1200u), 15000u);
    const uint32_t rem = (count > nLeaves + nMist) ? (count - nLeaves - nMist) : 0u;
    const uint32_t nMotes = dustOnly ? count : ((rem * 62u) / 100u);

    for (uint32_t i = 0; i < count; ++i) {
        FoliageParticleGPU p{};
        int kind = 3;
        if (i < nLeaves) kind = 0;
        else if (i < nLeaves + nMotes) kind = 1;
        else if (i < nLeaves + nMotes + nMist) kind = 2;

        glm::vec3 pos{};
        if (kind == 0 && (i % 8u) < 3u && cfg.canopyRadius > 0.5f) {
            float a = U(rng) * 6.2831853f;
            float r = std::sqrt(U(rng)) * cfg.canopyRadius * 1.35f;
            float drift = U(rng) * 20.f;
            pos = cfg.canopyOrigin + glm::vec3(std::cos(a) * r + drift * 0.85f,
                                               (U(rng) - 0.58f) * cfg.canopyRadius * 0.9f,
                                               std::sin(a) * r + drift * 0.25f);
        } else if (kind == 2) {
            // Ground-skimming mist ribbon distributed around lower volume
            pos = volC + glm::vec3((U(rng) * 2.f - 1.f) * halfE.x,
                                   -halfE.y * 0.5f + U(rng) * 1.8f,
                                   (U(rng) * 2.f - 1.f) * halfE.z);
        } else {
            pos = volC + glm::vec3((U(rng) * 2.f - 1.f) * halfE.x,
                                   (U(rng) * 2.f - 1.f) * halfE.y,
                                   (U(rng) * 2.f - 1.f) * halfE.z);
        }

        float sz = 0.02f;
        if (kind == 0) sz = 0.072f + U(rng) * 0.095f;
        else if (kind == 1) sz = dustOnly ? (0.0055f + U(rng) * 0.0075f) : (0.012f + U(rng) * 0.016f);
        else if (kind == 2) sz = 0.85f + U(rng) * 1.45f; // mist ribbon half-width
        else sz = 0.014f + U(rng) * 0.018f;               // grass seed / wind fleck

        p.posKind = glm::vec4(pos, (float)kind);
        p.velPhase = glm::vec4((U(rng) - 0.5f) * 2.f, -0.35f - U(rng) * 0.45f, (U(rng) - 0.5f) * 2.f, U(rng) * 6.2831853f);
        p.rotSize = glm::vec4(U(rng) * 6.2831853f, U(rng) * 6.2831853f, (kind == 0) ? U(rng) * 6.2831853f : 0.6f, sz);
        p.angSeed = glm::vec4((U(rng) - 0.5f) * 4.f, (U(rng) - 0.5f) * 4.f, (U(rng) - 0.5f) * 4.f, U(rng));
        initData[i] = p;
    }

    vk.upload(particleBuf, initData.data(), (VkDeviceSize)count * sizeof(FoliageParticleGPU));
    VkDrawIndirectCommand cmd{6u, count, 0u, 0u};
    vk.upload(indirectBuf, &cmd, sizeof(cmd));
}

void FoliageParticles::step(VkCommandBuffer cb, float tSim, float dtSim, const glm::vec3& camPos,
                            const glm::vec3& camFwd, bool allowDepthCollide) const {
    if (!enabled()) return;

    VkDrawIndirectCommand zero{6u, 0u, 0u, 0u};
    vkCmdUpdateBuffer(cb, indirectBuf.buffer, 0, sizeof(zero), &zero);
    VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

    glm::vec3 volC = camPos + camFwd * 16.f;
    volC.y = camPos.y + 2.4f;
    glm::vec3 halfE = cfg.volumeSize * 0.5f;
    halfE.y = std::min(halfE.y, 10.5f);

    FoliageSimPC pc{};
    pc.volCenterTime = glm::vec4(volC, tSim);
    pc.volHalfDt = glm::vec4(halfE, dtSim);
    pc.canopyOriginR = glm::vec4(cfg.canopyOrigin, cfg.canopyRadius);
    pc.terrainParams = terrainParams;
    pc.meta = glm::uvec4(count, leafTypeId, 0u, allowDepthCollide ? 1u : 0u);

    simPass.bind(cb, 0);
    vkCmdPushConstants(cb, simPass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, (count + 63u) / 64u, 1, 1);
    VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                          VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);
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
    vkCmdDrawIndirect(cb, indirectBuf.buffer, 0, 1, sizeof(VkDrawIndirectCommand));
    vkCmdEndRendering(cb);
}
