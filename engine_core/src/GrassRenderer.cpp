#include "GrassRenderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

struct GrassSeedGPU {
    float x, z;
    uint32_t packed0; // low 16: yaw, high 16: heightNorm
    uint32_t packed1; // bits 0..7: stiff, 8..15: tint, 16..23: lean, 24..31: width
};
static_assert(sizeof(GrassSeedGPU) == 16, "GrassSeedGPU must be 16 bytes");

struct GrassCullPC {
    glm::vec4 terrainParams;
    glm::vec4 grassParams;
};

struct GrassDrawPC {
    glm::vec4 baseColorHMin;
    glm::vec4 tipColorHMax;
    glm::vec4 sssColorWidth;
    glm::vec4 timeParams;
};
static_assert(sizeof(GrassDrawPC) == 64, "GrassDrawPC must be 64 bytes");

} // namespace

void GrassRenderer::init(VkCore& vk, const InitInfo& info) {
    destroy(vk);
    if (!info.desc || !info.desc->enabled || info.desc->count <= 0) return;

    cfg = *info.desc;
    terrainParams = info.terrainParams;
    frameSet = info.frameSet;
    totalCount = (uint32_t)std::clamp(cfg.count, 1024, 2000000);

    // Deterministic clumped pampas field distribution (natural 2x2 tufts with subtle variation)
    std::mt19937 rng(0x54535532u);
    std::uniform_real_distribution<float> U(0.f, 1.f);

    const uint32_t side = (uint32_t)std::ceil(std::sqrt((double)totalCount));
    const float cell = cfg.area / (float)side;
    const float halfArea = cfg.area * 0.5f;

    // Precompute clump centers every 2x2 cells for authentic feathery pampas tufts
    const uint32_t cSide = (side + 1u) / 2u;
    std::vector<glm::vec2> clumpOff((size_t)cSide * cSide);
    std::vector<float> clumpH((size_t)cSide * cSide);
    for (size_t i = 0; i < clumpOff.size(); ++i) {
        clumpOff[i] = glm::vec2((U(rng) - 0.5f) * cell * 1.15f, (U(rng) - 0.5f) * cell * 1.15f);
        clumpH[i] = U(rng);
    }

    std::vector<GrassSeedGPU> seeds;
    seeds.reserve(totalCount);
    for (uint32_t i = 0; i < totalCount; ++i) {
        uint32_t gx = i % side;
        uint32_t gz = i / side;
        uint32_t ci = (gz / 2u) * cSide + (gx / 2u);

        float baseX = cfg.center.x - halfArea + ((float)gx + 0.5f) * cell;
        float baseZ = cfg.center.y - halfArea + ((float)gz + 0.5f) * cell;
        // Blend individual blade jitter + shared clump pull so pampas grows in organic tufts
        float x = baseX + clumpOff[ci].x * 0.55f + (U(rng) - 0.5f) * cell * 0.92f;
        float z = baseZ + clumpOff[ci].y * 0.55f + (U(rng) - 0.5f) * cell * 0.92f;

        uint32_t yaw16 = (uint32_t)std::clamp((int)std::lround(U(rng) * 65535.f), 0, 65535);
        // Tall feathery pampas profile: correlated per-clump height + per-blade scatter
        float hNorm = std::clamp(0.45f * clumpH[ci] + 0.55f * std::pow(U(rng), 0.78f), 0.f, 1.f);
        uint32_t h16 = (uint32_t)std::clamp((int)std::lround(hNorm * 65535.f), 0, 65535);

        uint32_t stiff6 = (uint32_t)std::clamp((int)std::lround(U(rng) * 63.f), 0, 63);
        // 4 species: 0=Pampas (64%), 1=Wild Fern/Clover (18%), 2=Mossy Pebble (6%), 3=Crimson Leaf Litter (12%)
        float spR = U(rng);
        uint32_t species = (spR < 0.64f) ? 0u : ((spR < 0.82f) ? 1u : ((spR < 0.88f) ? 2u : 3u));
        uint32_t tint8 = (uint32_t)std::clamp((int)std::lround((0.5f * clumpH[ci] + 0.5f * U(rng)) * 255.f), 0, 255);
        uint32_t lean8 = (uint32_t)std::clamp((int)std::lround(U(rng) * 255.f), 0, 255);
        uint32_t width8 = (uint32_t)std::clamp((int)std::lround(U(rng) * 255.f), 0, 255);

        GrassSeedGPU g{};
        g.x = x;
        g.z = z;
        g.packed0 = yaw16 | (h16 << 16u);
        g.packed1 = stiff6 | (species << 6u) | (tint8 << 8u) | (lean8 << 16u) | (width8 << 24u);
        seeds.push_back(g);
    }

    const VkDeviceSize bufBytes = (VkDeviceSize)totalCount * sizeof(GrassSeedGPU);
    seedBuf = vk.createBuffer(bufBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              BufferMem::DeviceLocal, "buffers");
    vk.upload(seedBuf, seeds.data(), bufBytes);
    visibleBuf = vk.createBuffer(bufBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, BufferMem::DeviceLocal, "buffers");
    indirectBuf = vk.createBuffer(sizeof(VkDrawIndirectCommand),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  BufferMem::DeviceLocal, "buffers");

    // 1. Compute cull pass (grass_cull.comp)
    const auto UB = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    const auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const std::string d = info.shaderDir + "/";

    cullPass.create(vk, d + "grass_cull.comp.spv", {UB, SB, SB, SB, CIS}, sizeof(GrassCullPC));
    cullPass.addSet(vk, {{UB, 0, 0, {}, info.uboBuffer},
                         {SB, 0, 0, {}, seedBuf.buffer},
                         {SB, 0, 0, {}, visibleBuf.buffer},
                         {SB, 0, 0, {}, indirectBuf.buffer},
                         {CIS, info.terrainView, info.linearClamp, RO}});

    // 2. Graphics draw pipeline (grass.vert + grass.frag -> 4-target deferred G-buffer, no VBO/IBO)
    VkDescriptorSetLayoutBinding b{0, SB, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 1;
    dli.pBindings = &b;
    VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &dli, nullptr, &drawSetLayout));

    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = vk.descPool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &drawSetLayout;
    VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &drawSet));
    writeDescriptors(vk, drawSet, {{SB, 0, 0, {}, visibleBuf.buffer}});

    VkDescriptorSetLayout sets[2] = {info.frameLayout, drawSetLayout};
    VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(GrassDrawPC)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 2;
    pli.pSetLayouts = sets;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pr;
    VK_CHECK(vkCreatePipelineLayout(vk.device, &pli, nullptr, &pipeLayout));

    VkShaderModule vs = vk.loadShader(d + "grass.vert.spv");
    VkShaderModule fs = vk.loadShader(d + "grass.frag.spv");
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
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState cba[4]{};
    for (auto& c : cba) c.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbs.attachmentCount = 4;
    cbs.pAttachments = cba;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 4;
    ri.pColorAttachmentFormats = info.gbufferFormats;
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
    std::printf("[engine] multi-species foliage: %u instances (pampas + ferns + pebbles + leaf litter, %.2f MB SSBOs)\n",
                totalCount, (double)(bufBytes * 2) / 1048576.0);
}

void GrassRenderer::destroy(VkCore& vk) {
    if (pipe) vkDestroyPipeline(vk.device, pipe, nullptr);
    if (pipeLayout) vkDestroyPipelineLayout(vk.device, pipeLayout, nullptr);
    if (drawSetLayout) vkDestroyDescriptorSetLayout(vk.device, drawSetLayout, nullptr);
    pipe = VK_NULL_HANDLE;
    pipeLayout = VK_NULL_HANDLE;
    drawSetLayout = VK_NULL_HANDLE;
    drawSet = VK_NULL_HANDLE;
    cullPass.destroy(vk);
    vk.destroyBuffer(seedBuf);
    vk.destroyBuffer(visibleBuf);
    vk.destroyBuffer(indirectBuf);
    active = false;
    totalCount = 0;
}

void GrassRenderer::cull(VkCommandBuffer cb) const {
    if (!enabled()) return;
    const uint32_t initCmd[4] = {9u, 0u, 0u, 0u}; // 5-vertex tapered ribbon = 3 tris = 9 vertices
    vkCmdUpdateBuffer(cb, indirectBuf.buffer, 0, sizeof(initCmd), initCmd);
    VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

    GrassCullPC pc{};
    pc.terrainParams = terrainParams;
    pc.grassParams = glm::vec4((float)totalCount, cfg.heightMax, 70.f, 115.f);
    cullPass.bind(cb, 0);
    vkCmdPushConstants(cb, cullPass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, (totalCount + 63u) / 64u, 1, 1);

    VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                          VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);
}

void GrassRenderer::draw(VkCommandBuffer cb, float curTime, float prevTime) const {
    if (!enabled()) return;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDescriptorSet sets[2] = {frameSet, drawSet};
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 2, sets, 0, nullptr);
    GrassDrawPC pc{};
    pc.baseColorHMin = glm::vec4(cfg.baseColor, cfg.heightMin);
    pc.tipColorHMax = glm::vec4(cfg.tipColor, cfg.heightMax);
    pc.sssColorWidth = glm::vec4(cfg.sssColor, 0.058f); // lush 5.8cm base reed width tapering to 0 at plume tip
    pc.timeParams = glm::vec4(curTime, prevTime, 1.0f, 0.f);
    vkCmdPushConstants(cb, pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
    vkCmdDrawIndirect(cb, indirectBuf.buffer, 0, 1, sizeof(VkDrawIndirectCommand));
}
