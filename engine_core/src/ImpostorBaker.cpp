#include "ImpostorBaker.hpp"

#include "GltfLoader.hpp"
#include "Ktx2Texture.hpp"

#include <stb_image_write.h>

#include <glm/gtc/matrix_transform.hpp>

#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace {

struct BakePC {
    glm::mat4 viewProj;
    glm::vec4 dirRadius, center, baseColor, alpha;
};

glm::vec3 hemiOctDecode(glm::vec2 uv) {
    glm::vec2 p = glm::vec2(uv.x + uv.y, uv.x - uv.y) * 0.5f;
    return glm::normalize(glm::vec3(p.x, 1.f - std::fabs(p.x) - std::fabs(p.y), p.y));
}

// Dilates covered texels (alpha > 0) of all three atlases into uncovered ones, cell by cell, so bilinear
// filtering and mips never pull in background colour. Uncovered depth stays at 1 (far).
void dilate(std::vector<uint8_t>& albedo, std::vector<uint8_t>& normal, std::vector<uint8_t>& depth, int size, int cell,
            int passes) {
    std::vector<uint8_t> cov((size_t)size * size);
    for (size_t i = 0; i < cov.size(); ++i) cov[i] = albedo[i * 4 + 3] > 0 ? 1 : 0;
    for (size_t i = 0; i < cov.size(); ++i)
        if (!cov[i]) depth[i * 4] = depth[i * 4 + 1] = depth[i * 4 + 2] = 255;
    std::vector<uint8_t> next = cov;
    for (int p = 0; p < passes; ++p) {
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x) {
                size_t i = (size_t)y * size + x;
                if (cov[i]) continue;
                int cx0 = x / cell * cell, cy0 = y / cell * cell;
                int sum[6] = {0, 0, 0, 0, 0, 0}, n = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = x + dx, ny = y + dy;
                        if (nx < cx0 || ny < cy0 || nx >= cx0 + cell || ny >= cy0 + cell) continue;
                        size_t j = (size_t)ny * size + nx;
                        if (!cov[j]) continue;
                        for (int k = 0; k < 3; ++k) { sum[k] += albedo[j * 4 + k]; sum[3 + k] += normal[j * 4 + k]; }
                        ++n;
                    }
                if (!n) continue;
                for (int k = 0; k < 3; ++k) {
                    albedo[i * 4 + k] = (uint8_t)(sum[k] / n);
                    normal[i * 4 + k] = (uint8_t)(sum[3 + k] / n);
                }
                next[i] = 1;
            }
        cov = next;
    }
}

// 2x2 box mip chain; albedo colour is alpha-weighted so empty texels do not darken edges.
std::vector<RGBA8Level> mipChain(const std::vector<uint8_t>& base, int size, int levels, bool alphaWeighted) {
    std::vector<RGBA8Level> out(1);
    out[0] = {(uint32_t)size, (uint32_t)size, base};
    for (int m = 1; m < levels; ++m) {
        const RGBA8Level& s = out.back();
        RGBA8Level d{s.width / 2, s.height / 2, {}};
        d.pixels.resize((size_t)d.width * d.height * 4);
        for (uint32_t y = 0; y < d.height; ++y)
            for (uint32_t x = 0; x < d.width; ++x) {
                float acc[4] = {0, 0, 0, 0}, wsum = 0;
                for (int k = 0; k < 4; ++k) {
                    const uint8_t* p = &s.pixels[(((size_t)y * 2 + (k >> 1)) * s.width + x * 2 + (k & 1)) * 4];
                    float w = alphaWeighted ? p[3] / 255.f + 1e-3f : 1.f;
                    for (int c = 0; c < 3; ++c) acc[c] += p[c] * w;
                    acc[3] += p[3];
                    wsum += w;
                }
                uint8_t* q = &d.pixels[((size_t)y * d.width + x) * 4];
                for (int c = 0; c < 3; ++c) q[c] = (uint8_t)std::lround(acc[c] / wsum);
                q[3] = (uint8_t)std::lround(acc[3] / 4.f);
            }
        out.push_back(std::move(d));
    }
    return out;
}

}  // namespace

void bakeImpostor(VkCore& vk, const ImpostorBakeOptions& o) {
    auto t0 = std::chrono::steady_clock::now();
    if (!vk.hasBC) throw std::runtime_error("device lacks BC texture compression; cannot bake BC7 impostors");
    const int N = std::max(2, o.grid);
    const uint32_t S = (uint32_t)std::min(o.size, (int)KTX2_MAX_ATLAS_SIZE);
    if (S % N) throw std::runtime_error("atlas size must be divisible by the grid size");
    const uint32_t cell = S / N;
    fs::create_directories(o.outDir);

    GltfModel model = loadGltf(o.input);
    glm::vec3 C = (model.bmin + model.bmax) * 0.5f;
    float R = 1e-4f;
    for (auto& p : model.primitives)
        for (auto& v : p.mesh.vertices) R = std::max(R, glm::length(v.pos - C));
    R *= 1.01f;
    std::printf("[bake] %s: %zu tris, sphere r=%.3f, grid %dx%d, atlas %u px (%u px/frame)\n", o.input.c_str(),
                model.triangles, R, N, N, S, cell);

    // ---- GPU resources
    const VkImageUsageFlags rt = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    Image tAlbedo = vk.createImage({S, S, 1}, VK_FORMAT_R8G8B8A8_SRGB, rt, VK_IMAGE_TYPE_2D, 1, "impostor_bake");
    Image tNormal = vk.createImage({S, S, 1}, VK_FORMAT_R8G8B8A8_UNORM, rt, VK_IMAGE_TYPE_2D, 1, "impostor_bake");
    Image tDepthOut = vk.createImage({S, S, 1}, VK_FORMAT_R8G8B8A8_UNORM, rt, VK_IMAGE_TYPE_2D, 1, "impostor_bake");
    Image tZ = vk.createImage({S, S, 1}, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_TYPE_2D, 1,
                              "impostor_bake");
    Buffer readback = vk.createBuffer((VkDeviceSize)S * S * 4 * 3, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

    struct Prim { Buffer vbo, ibo; uint32_t count; int mat; };
    std::vector<Prim> prims;
    for (auto& p : model.primitives) {
        Prim g;
        g.vbo = vk.createBuffer(p.mesh.vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, false, "impostor_bake");
        g.ibo = vk.createBuffer(p.mesh.indices.size() * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, false, "impostor_bake");
        vk.upload(g.vbo, p.mesh.vertices.data(), p.mesh.vertices.size() * sizeof(Vertex));
        vk.upload(g.ibo, p.mesh.indices.data(), p.mesh.indices.size() * 4);
        g.count = (uint32_t)p.mesh.indices.size();
        g.mat = p.material;
        prims.push_back(g);
    }

    VkSampler sampler = vk.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, false, 16.f);
    VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 1;
    li.pBindings = &b;
    VkDescriptorSetLayout setLayout;
    VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &li, nullptr, &setLayout));
    std::vector<Image> matImages;
    std::vector<VkDescriptorSet> matSets;
    auto makeSet = [&](const Image& img) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = vk.descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &setLayout;
        VkDescriptorSet s;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &s));
        writeDescriptors(vk, s, {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, img.view, sampler,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}});
        return s;
    };
    {
        Image white = vk.createImage({1, 1, 1}, VK_FORMAT_R8G8B8A8_SRGB, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                     VK_IMAGE_TYPE_2D, 1, "impostor_bake");
        uint8_t px[4] = {255, 255, 255, 255};
        vk.uploadImage(white, px, 4, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        matImages.push_back(white);
    }
    VkDescriptorSet whiteSet = makeSet(matImages[0]);
    for (auto& m : model.materials) {
        if (m.rgba.empty()) { matSets.push_back(whiteSet); continue; }
        uint32_t mips = (uint32_t)std::floor(std::log2((double)std::max(m.width, m.height))) + 1;
        Image img = vk.createImage({(uint32_t)m.width, (uint32_t)m.height, 1}, VK_FORMAT_R8G8B8A8_SRGB,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                   VK_IMAGE_TYPE_2D, mips, "impostor_bake");
        vk.uploadImage(img, m.rgba.data(), m.rgba.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        matImages.push_back(img);
        matSets.push_back(makeSet(img));
    }

    VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(BakePC)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &setLayout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pr;
    VkPipelineLayout layout;
    VK_CHECK(vkCreatePipelineLayout(vk.device, &pli, nullptr, &layout));

    VkShaderModule vs = vk.loadShader(o.shaderDir + "/impostor_bake.vert.spv");
    VkShaderModule fs_ = vk.loadShader(o.shaderDir + "/impostor_bake.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs_, "main"}};
    VkVertexInputBindingDescription bind{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[3] = {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
                                                  {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
                                                  {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = 3;
    vi.pVertexAttributeDescriptions = attrs;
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
    ds.depthTestEnable = ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState cba[3]{};
    for (auto& c : cba) c.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 3;
    cb.pAttachments = cba;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;
    VkFormat fmts[3] = {tAlbedo.format, tNormal.format, tDepthOut.format};
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 3;
    ri.pColorAttachmentFormats = fmts;
    ri.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
    VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gp.pNext = &ri;
    gp.stageCount = 2;
    gp.pStages = stages;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cb;
    gp.pDynamicState = &dy;
    gp.layout = layout;
    VkPipeline pipe;
    VK_CHECK(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &gp, nullptr, &pipe));
    vkDestroyShaderModule(vk.device, vs, nullptr);
    vkDestroyShaderModule(vk.device, fs_, nullptr);

    // ---- render all frames in one command buffer
    VkCommandBuffer cmd = vk.beginOneShot();
    for (Image* i : {&tAlbedo, &tNormal, &tDepthOut, &tZ})
        VkCore::imageBarrier(cmd, i->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                             i->aspect);
    VkRenderingAttachmentInfo ca[3]{};
    Image* tg[3] = {&tAlbedo, &tNormal, &tDepthOut};
    for (int i = 0; i < 3; ++i) {
        ca[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca[i].imageView = tg[i]->view;
        ca[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca[i].clearValue.color = {{0.f, 0.f, 0.f, 0.f}};
    }
    ca[2].clearValue.color = {{1.f, 1.f, 1.f, 0.f}};
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    da.imageView = tZ.view;
    da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    da.clearValue.depthStencil = {1.f, 0};
    VkRenderingInfo rinfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rinfo.renderArea = {{0, 0}, {S, S}};
    rinfo.layerCount = 1;
    rinfo.colorAttachmentCount = 3;
    rinfo.pColorAttachments = ca;
    rinfo.pDepthAttachment = &da;
    vkCmdBeginRendering(cmd, &rinfo);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    glm::mat4 proj = glm::ortho(-R, R, -R, R, R, 3.f * R);
    proj[1][1] *= -1.f;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            glm::vec3 d = hemiOctDecode(glm::vec2(i, j) / float(N - 1) * 2.f - 1.f);
            glm::mat4 view = glm::lookAt(C + d * 2.f * R, C, glm::vec3(0, 1, 0));
            VkViewport v{(float)(i * cell), (float)(j * cell), (float)cell, (float)cell, 0.f, 1.f};
            VkRect2D sc{{(int32_t)(i * cell), (int32_t)(j * cell)}, {cell, cell}};
            vkCmdSetViewport(cmd, 0, 1, &v);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            for (auto& p : prims) {
                const GltfMaterial* m = p.mat >= 0 ? &model.materials[p.mat] : nullptr;
                BakePC pc{proj * view, glm::vec4(d, R), glm::vec4(C, 0.f), m ? m->baseColor : glm::vec4(1.f),
                          glm::vec4(m && m->alphaMask ? 1.f : 0.f, m ? m->alphaCutoff : 0.5f, 0, 0)};
                VkDescriptorSet set = p.mat >= 0 ? matSets[p.mat] : whiteSet;
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                VkDeviceSize zero = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &p.vbo.buffer, &zero);
                vkCmdBindIndexBuffer(cmd, p.ibo.buffer, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(cmd, p.count, 1, 0, 0, 0);
            }
        }
    vkCmdEndRendering(cmd);
    VkCore::memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    for (int i = 0; i < 3; ++i) {
        VkBufferImageCopy c{};
        c.bufferOffset = (VkDeviceSize)S * S * 4 * i;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {S, S, 1};
        vkCmdCopyImageToBuffer(cmd, tg[i]->image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &c);
    }
    VkCore::memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                          VK_ACCESS_2_HOST_READ_BIT);
    vk.endOneShot(cmd);

    const size_t bytes = (size_t)S * S * 4;
    const uint8_t* rb = (const uint8_t*)readback.mapped;
    std::vector<uint8_t> albedo(rb, rb + bytes), normal(rb + bytes, rb + 2 * bytes), depth(rb + 2 * bytes, rb + 3 * bytes);
    // depth / normal alpha mirrors coverage so the runtime can test either atlas
    for (size_t i = 0; i < (size_t)S * S; ++i) normal[i * 4 + 3] = depth[i * 4 + 3] = albedo[i * 4 + 3];
    dilate(albedo, normal, depth, (int)S, (int)cell, 8);

    if (std::getenv("ENGINE_BAKE_DEBUG_PNG")) {   // uncompressed previews for inspection
        stbi_write_png((fs::path(o.outDir) / "debug_albedo.png").string().c_str(), (int)S, (int)S, 4, albedo.data(), (int)S * 4);
        stbi_write_png((fs::path(o.outDir) / "debug_normal.png").string().c_str(), (int)S, (int)S, 4, normal.data(), (int)S * 4);
        stbi_write_png((fs::path(o.outDir) / "debug_depth.png").string().c_str(), (int)S, (int)S, 4, depth.data(), (int)S * 4);
    }
    int levels = 1;
    while ((cell >> levels) >= 4) ++levels;   // stop while a frame still spans whole BC7 blocks
    auto t1 = std::chrono::steady_clock::now();
    writeKtx2BC7((fs::path(o.outDir) / "albedo_alpha.ktx2").string(), mipChain(albedo, (int)S, levels, true), true, true);
    writeKtx2BC7((fs::path(o.outDir) / "world_normal.ktx2").string(), mipChain(normal, (int)S, levels, false), false, false);
    writeKtx2BC7((fs::path(o.outDir) / "depth.ktx2").string(), mipChain(depth, (int)S, levels, false), false, false);
    auto t2 = std::chrono::steady_clock::now();

    std::ofstream meta(fs::path(o.outDir) / "meta.json");
    meta << "{\n  \"source\": \"" << fs::path(o.input).filename().string() << "\",\n  \"source_hash\": \"" << hashFile(o.input)
         << "\",\n  \"grid\": " << N << ",\n  \"size\": " << S << ",\n  \"levels\": " << levels
         << ",\n  \"format\": \"BC7\",\n  \"layout\": \"hemi_octahedral\",\n  \"center\": [" << C.x << ", " << C.y << ", " << C.z
         << "],\n  \"radius\": " << R << ",\n  \"roughness\": " << o.roughness << ",\n  \"triangles\": " << model.triangles
         << ",\n  \"atlases\": {\"albedo_alpha\": \"albedo_alpha.ktx2\", \"world_normal\": \"world_normal.ktx2\", \"depth\": "
            "\"depth.ktx2\"}\n}\n";
    std::printf("[bake] rendered %d frames in %.2f s, BC7 + KTX2 in %.2f s -> %s\n", N * N,
                std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count(), o.outDir.c_str());

    vkDestroyPipeline(vk.device, pipe, nullptr);
    vkDestroyPipelineLayout(vk.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(vk.device, setLayout, nullptr);
    vkDestroySampler(vk.device, sampler, nullptr);
    for (auto& i : matImages) vk.destroyImage(i);
    for (auto& p : prims) { vk.destroyBuffer(p.vbo); vk.destroyBuffer(p.ibo); }
    for (Image* i : {&tAlbedo, &tNormal, &tDepthOut, &tZ}) vk.destroyImage(*i);
    vk.destroyBuffer(readback);
}
