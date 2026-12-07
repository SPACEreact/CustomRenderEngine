#include "Ibl.hpp"

#include "Ktx2Texture.hpp"
#include "VramTracker.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

static CubeImage createCube(VkCore& vk, uint32_t size, uint32_t mips, const char* tag) {
    CubeImage c;
    Image& img = c.img;
    img.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    img.extent = {size, size, 1};
    img.mips = mips;
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = img.format;
    ii.extent = img.extent;
    ii.mipLevels = mips;
    ii.arrayLayers = 6;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    VK_CHECK(vkCreateImage(vk.device, &ii, nullptr, &img.image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(vk.device, img.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = vk.memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(VramTracker::get().allocate(vk.device, &ai, &img.memory, tag));
    VK_CHECK(vkBindImageMemory(vk.device, img.image, img.memory, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    vi.format = img.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 6};
    VK_CHECK(vkCreateImageView(vk.device, &vi, nullptr, &img.view));
    for (uint32_t m = 0; m < mips; ++m) {
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 6};
        VkImageView v;
        VK_CHECK(vkCreateImageView(vk.device, &vi, nullptr, &v));
        c.mipViews.push_back(v);
    }
    return c;
}

static void destroyCube(VkCore& vk, CubeImage& c) {
    for (auto v : c.mipViews) vkDestroyImageView(vk.device, v, nullptr);
    c.mipViews.clear();
    vk.destroyImage(c.img);
}

void Ibl::init(VkCore& vk, const std::string& path, float rgbmRange, float rotation, const std::string& shaderDir) {
    auto t0 = std::chrono::steady_clock::now();
    range = rgbmRange;
    enabled = !path.empty();
    const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const auto G = VK_IMAGE_LAYOUT_GENERAL;
    if (enabled) {
        hdri = uploadKtx2(vk, path, "ibl");
    } else {
        hdri = vk.createImage({1, 1, 1}, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              VK_IMAGE_TYPE_2D, 1, "ibl");
        uint8_t px[4] = {0, 0, 0, 255};
        vk.uploadImage(hdri, px, 4, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    hdriSampler = vk.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, false, (float)hdri.mips);
    cubeSampler = vk.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false, (float)prefilterMips);
    lutSampler = vk.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    uint32_t irrSize = enabled ? 32 : 1, preSize = enabled ? 128 : 4;
    if (!enabled) prefilterMips = 1;
    irradiance = createCube(vk, irrSize, 1, "ibl");
    prefiltered = createCube(vk, preSize, prefilterMips, "ibl");
    brdfLut = vk.createImage({256, 256, 1}, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                             VK_IMAGE_TYPE_2D, 1, "ibl");

    ComputePass irr, pre, lut;
    irr.create(vk, shaderDir + "/ibl_irradiance.comp.spv", {CIS, SI}, 16);
    pre.create(vk, shaderDir + "/ibl_prefilter.comp.spv", {CIS, SI}, 32);
    lut.create(vk, shaderDir + "/brdf_lut.comp.spv", {SI});
    const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    irr.addSet(vk, {{CIS, hdri.view, hdriSampler, RO}, {SI, irradiance.mipViews[0], VK_NULL_HANDLE, G}});
    for (uint32_t m = 0; m < prefilterMips; ++m)
        pre.addSet(vk, {{CIS, hdri.view, hdriSampler, RO}, {SI, prefiltered.mipViews[m], VK_NULL_HANDLE, G}});
    lut.addSet(vk, {{SI, brdfLut.view, VK_NULL_HANDLE, G}});

    VkCommandBuffer cb = vk.beginOneShot();
    auto toGeneral = [&](VkImage img, uint32_t mips, uint32_t layers) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, layers};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cb, &di);
    };
    toGeneral(irradiance.img.image, 1, 6);
    toGeneral(prefiltered.img.image, prefilterMips, 6);
    toGeneral(brdfLut.image, 1, 1);
    float srcMips = (float)hdri.mips, srcW = (float)hdri.extent.width;
    // irradiance from a ~64 px wide level of the sky (it is a very low-frequency integral)
    float irrLod = std::max(0.f, std::log2(srcW / 64.f));
    glm::vec4 ipc(rotation, range, std::min(irrLod, srcMips - 1.f), 0.f);
    irr.bind(cb);
    vkCmdPushConstants(cb, irr.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &ipc);
    vkCmdDispatch(cb, (irrSize + 7) / 8, (irrSize + 7) / 8, 6);
    pre.bind(cb, 0);
    for (uint32_t m = 0; m < prefilterMips; ++m) {
        uint32_t s = std::max(1u, preSize >> m);
        glm::vec4 ppc[2] = {glm::vec4(rotation, range, prefilterMips > 1 ? (float)m / (float)(prefilterMips - 1) : 0.f, 0.f),
                            glm::vec4(srcW, srcMips, 0.f, 0.f)};
        pre.bind(cb, m);
        vkCmdPushConstants(cb, pre.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, ppc);
        vkCmdDispatch(cb, (s + 7) / 8, (s + 7) / 8, 6);
    }
    lut.bind(cb);
    vkCmdDispatch(cb, 256 / 8, 256 / 8, 1);
    VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    vk.endOneShot(cb);
    irr.destroy(vk);
    pre.destroy(vk);
    lut.destroy(vk);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (enabled)
        std::printf("[engine] ibl: %s (%ux%u, %u mips) -> irradiance %u^2, specular %u^2 x %u mips, brdf 256^2 in %.0f ms\n",
                    path.c_str(), hdri.extent.width, hdri.extent.height, hdri.mips, irrSize, preSize, prefilterMips, ms);
}

void Ibl::destroy(VkCore& vk) {
    destroyCube(vk, irradiance);
    destroyCube(vk, prefiltered);
    vk.destroyImage(brdfLut);
    vk.destroyImage(hdri);
    for (VkSampler s : {hdriSampler, cubeSampler, lutSampler})
        if (s) vkDestroySampler(vk.device, s, nullptr);
}
