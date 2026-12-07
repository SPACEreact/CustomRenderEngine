#include "vk_core.hpp"
#include "VramTracker.hpp"

#include <cstdio>
#include <cstring>
#include <algorithm>
#include <fstream>

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCb(VkDebugUtilsMessageSeverityFlagBitsEXT sev,
                                              VkDebugUtilsMessageTypeFlagsEXT,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (sev >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) std::fprintf(stderr, "[vk] %s\n", data->pMessage);
    return VK_FALSE;
}

void VkCore::init(bool validation, int deviceIndex) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "engine_core";
    app.pEngineName = "engine_core";
    app.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> layers, exts;
    if (validation) {
        uint32_t n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> lp(n);
        vkEnumerateInstanceLayerProperties(&n, lp.data());
        for (auto& l : lp)
            if (!std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation")) layers.push_back("VK_LAYER_KHRONOS_validation");
        if (layers.empty()) std::fprintf(stderr, "[vk] validation layer not installed, continuing without\n");
        else exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = (uint32_t)layers.size();
    ici.ppEnabledLayerNames = layers.data();
    ici.enabledExtensionCount = (uint32_t)exts.size();
    ici.ppEnabledExtensionNames = exts.data();
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
    if (!layers.empty()) {
        VkDebugUtilsMessengerCreateInfoEXT dci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        dci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dci.pfnUserCallback = debugCb;
        auto fn = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
        if (fn) fn(instance, &dci, nullptr, &messenger);
    }

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    if (!n) throw std::runtime_error("no Vulkan devices");
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance, &n, devs.data());
    // prefer discrete > integrated > others (CPU last), unless an index was forced
    int best = -1, bestScore = -1;
    for (uint32_t i = 0; i < n; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.apiVersion < VK_API_VERSION_1_3) continue;
        int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 4
                  : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 3
                  : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 2 : 1;
        if (deviceIndex == (int)i) score = 100;
        if (score > bestScore) { bestScore = score; best = (int)i; }
    }
    if (best < 0) throw std::runtime_error("no Vulkan 1.3 capable device");
    phys = devs[best];
    vkGetPhysicalDeviceProperties(phys, &props);
    std::printf("[engine] device: %s (Vulkan %u.%u)\n", props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
                VK_API_VERSION_MINOR(props.apiVersion));

    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qf.data());
    queueFamily = UINT32_MAX;
    for (uint32_t i = 0; i < n; ++i)
        if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { queueFamily = i; break; }
    if (queueFamily == UINT32_MAX) throw std::runtime_error("no graphics+compute queue");

    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    // Device extensions: only VK_EXT_memory_budget (VRAM reporting). Ray tracing extensions are never
    // requested: everything runs on standard rasterization + compute.
    std::vector<const char*> devExts;
    {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ep(ne);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, ep.data());
        for (auto& e : ep)
            if (!std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) hasMemoryBudget = true;
        if (hasMemoryBudget) devExts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    }
    for (const char* e : devExts) {
        if (std::strstr(e, "ray_tracing") || std::strstr(e, "acceleration_structure") || std::strstr(e, "ray_query"))
            throw std::runtime_error("ray tracing extensions are not allowed");
        enabledExtensions.push_back(e);
    }

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.pNext = &f13;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f12;
    f2.features.shaderStorageImageExtendedFormats = VK_TRUE;
    VkPhysicalDeviceFeatures avail{};
    vkGetPhysicalDeviceFeatures(phys, &avail);
    f2.features.samplerAnisotropy = avail.samplerAnisotropy;
    f2.features.shaderStorageImageExtendedFormats = avail.shaderStorageImageExtendedFormats;
    if (!avail.multiDrawIndirect || !avail.drawIndirectFirstInstance)
        throw std::runtime_error("device lacks multiDrawIndirect / drawIndirectFirstInstance (needed for meshlet LOD)");
    f2.features.multiDrawIndirect = VK_TRUE;
    f2.features.drawIndirectFirstInstance = VK_TRUE;
    f2.features.textureCompressionBC = avail.textureCompressionBC;
    hasBC = avail.textureCompressionBC;
    if (!hasBC) std::fprintf(stderr, "[engine] warning: device has no BC texture support; impostors disabled\n");

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)devExts.size();
    dci.ppEnabledExtensionNames = devExts.data();
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
    VramTracker::get().init(phys, hasMemoryBudget);
    std::string extList;
    for (auto& e : enabledExtensions) extList += (extList.empty() ? "" : ", ") + e;
    std::printf("[engine] device extensions: %s\n", extList.empty() ? "(none)" : extList.c_str());
    vkGetDeviceQueue(device, queueFamily, 0, &queue);

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = queueFamily;
    VK_CHECK(vkCreateCommandPool(device, &cpi, nullptr, &cmdPool));

    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1024},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 512;
    dpi.poolSizeCount = 4;
    dpi.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(device, &dpi, nullptr, &descPool));
}

void VkCore::destroy() {
    if (!device) return;
    vkDeviceWaitIdle(device);
    vkDestroyDescriptorPool(device, descPool, nullptr);
    vkDestroyCommandPool(device, cmdPool, nullptr);
    vkDestroyDevice(device, nullptr);
    if (messenger) {
        auto fn = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
        if (fn) fn(instance, messenger, nullptr);
    }
    vkDestroyInstance(instance, nullptr);
    device = VK_NULL_HANDLE;
}

uint32_t VkCore::memoryType(uint32_t bits, VkMemoryPropertyFlags flags) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
    throw std::runtime_error("no suitable memory type");
}

Buffer VkCore::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible, const char* tag) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage | (hostVisible ? 0 : VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VK_CHECK(vkCreateBuffer(device, &bi, nullptr, &b.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memoryType(req.memoryTypeBits, hostVisible
                                                            ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(VramTracker::get().allocate(device, &ai, &b.memory, hostVisible ? "host_visible" : tag));
    VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
    if (hostVisible) VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
    return b;
}

void VkCore::destroyBuffer(Buffer& b) {
    if (!b.buffer) return;
    if (b.mapped) vkUnmapMemory(device, b.memory);
    vkDestroyBuffer(device, b.buffer, nullptr);
    VramTracker::get().free(device, b.memory);
    b = Buffer{};
}

void VkCore::upload(Buffer& dst, const void* data, VkDeviceSize size, VkDeviceSize offset) {
    if (!size) return;
    if (dst.mapped) {
        std::memcpy((char*)dst.mapped + offset, data, size);
        return;
    }
    Buffer staging = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    std::memcpy(staging.mapped, data, size);
    VkCommandBuffer cb = beginOneShot();
    VkBufferCopy c{0, offset, size};
    vkCmdCopyBuffer(cb, staging.buffer, dst.buffer, 1, &c);
    endOneShot(cb);
    destroyBuffer(staging);
}

Image VkCore::createImage(VkExtent3D extent, VkFormat format, VkImageUsageFlags usage, VkImageType type, uint32_t mips,
                          const char* tag) {
    Image img;
    img.format = format;
    img.extent = extent;
    img.mips = mips;
    bool depth = format == VK_FORMAT_D32_SFLOAT || format == VK_FORMAT_D24_UNORM_S8_UINT;
    img.aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = type;
    ii.format = format;
    ii.extent = extent;
    ii.mipLevels = mips;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = usage;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(device, &ii, nullptr, &img.image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, img.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(VramTracker::get().allocate(device, &ai, &img.memory, tag));
    VK_CHECK(vkBindImageMemory(device, img.image, img.memory, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {img.aspect, 0, mips, 0, 1};
    VK_CHECK(vkCreateImageView(device, &vi, nullptr, &img.view));
    return img;
}

void VkCore::destroyImage(Image& img) {
    if (!img.image) return;
    vkDestroyImageView(device, img.view, nullptr);
    vkDestroyImage(device, img.image, nullptr);
    VramTracker::get().free(device, img.memory);
    img = Image{};
}

void VkCore::uploadImage(Image& img, const void* pixels, size_t bytes, VkImageLayout finalLayout) {
    Buffer staging = createBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    std::memcpy(staging.mapped, pixels, bytes);
    VkCommandBuffer cb = beginOneShot();
    imageBarrier(cb, img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 img.aspect, img.mips);
    VkBufferImageCopy c{};
    c.imageSubresource = {img.aspect, 0, 0, 1};
    c.imageExtent = img.extent;
    vkCmdCopyBufferToImage(cb, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    // generate mips with blits
    int32_t w = (int32_t)img.extent.width, h = (int32_t)img.extent.height;
    for (uint32_t m = 1; m < img.mips; ++m) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.image = img.image;
        b.subresourceRange = {img.aspect, m - 1, 1, 0, 1};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cb, &di);
        VkImageBlit blit{};
        blit.srcSubresource = {img.aspect, m - 1, 0, 1};
        blit.srcOffsets[1] = {w, h, 1};
        w = w > 1 ? w / 2 : 1;
        h = h > 1 ? h / 2 : 1;
        blit.dstSubresource = {img.aspect, m, 0, 1};
        blit.dstOffsets[1] = {w, h, 1};
        vkCmdBlitImage(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        b.subresourceRange.baseMipLevel = m - 1;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.newLayout = finalLayout;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
        vkCmdPipelineBarrier2(cb, &di);
    }
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = finalLayout;
    b.image = img.image;
    b.subresourceRange = {img.aspect, img.mips - 1, 1, 0, 1};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
    endOneShot(cb);
    destroyBuffer(staging);
}

void VkCore::uploadImageLevels(Image& img, const std::vector<std::vector<uint8_t>>& levels, VkImageLayout finalLayout) {
    size_t total = 0;
    for (auto& l : levels) total += (l.size() + 15) & ~size_t(15);
    Buffer staging = createBuffer(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    std::vector<VkBufferImageCopy> copies;
    size_t off = 0;
    for (uint32_t m = 0; m < levels.size() && m < img.mips; ++m) {
        std::memcpy((char*)staging.mapped + off, levels[m].data(), levels[m].size());
        VkBufferImageCopy c{};
        c.bufferOffset = off;
        c.imageSubresource = {img.aspect, m, 0, 1};
        c.imageExtent = {std::max(1u, img.extent.width >> m), std::max(1u, img.extent.height >> m), 1};
        copies.push_back(c);
        off += (levels[m].size() + 15) & ~size_t(15);
    }
    VkCommandBuffer cb = beginOneShot();
    imageBarrier(cb, img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, img.aspect, img.mips);
    vkCmdCopyBufferToImage(cb, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, (uint32_t)copies.size(),
                           copies.data());
    imageBarrier(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT, img.aspect,
                 img.mips);
    endOneShot(cb);
    destroyBuffer(staging);
}

VkSampler VkCore::createSampler(VkFilter filter, VkSamplerAddressMode mode, bool compare, float maxLod) {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = filter;
    si.mipmapMode = filter == VK_FILTER_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = mode;
    si.maxLod = maxLod;
    si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    if (compare) {
        si.compareEnable = VK_TRUE;
        si.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    }
    VkSampler s;
    VK_CHECK(vkCreateSampler(device, &si, nullptr, &s));
    return s;
}

VkCommandBuffer VkCore::beginOneShot() {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = cmdPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    return cb;
}

void VkCore::submitAndWait(VkCommandBuffer cb) {
    VK_CHECK(vkEndCommandBuffer(cb));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK_CHECK(vkCreateFence(device, &fi, nullptr, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    vkDestroyFence(device, fence, nullptr);
}

void VkCore::endOneShot(VkCommandBuffer cb) {
    submitAndWait(cb);
    vkFreeCommandBuffers(device, cmdPool, 1, &cb);
}

VkShaderModule VkCore::loadShader(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open shader " + path);
    size_t size = (size_t)f.tellg();
    std::vector<char> code(size);
    f.seekg(0);
    f.read(code.data(), (std::streamsize)size);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = size;
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule m;
    VK_CHECK(vkCreateShaderModule(device, &ci, nullptr, &m));
    return m;
}

void VkCore::imageBarrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
                          VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                          VkAccessFlags2 dstAccess, VkImageAspectFlags aspect, uint32_t mips) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {aspect, 0, mips, 0, 1};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
}

void VkCore::memoryBarrier(VkCommandBuffer cb, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                           VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
}

// ---------------------------------------------------------------------------- compute passes
void ComputePass::create(VkCore& vk, const std::string& spv, const std::vector<VkDescriptorType>& types,
                         uint32_t pushBytes) {
    std::vector<VkDescriptorSetLayoutBinding> b(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        b[i].binding = (uint32_t)i;
        b[i].descriptorType = types[i];
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = (uint32_t)b.size();
    li.pBindings = b.data();
    VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &li, nullptr, &setLayout));
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &setLayout;
    pli.pushConstantRangeCount = pushBytes ? 1 : 0;
    pli.pPushConstantRanges = &pr;
    VK_CHECK(vkCreatePipelineLayout(vk.device, &pli, nullptr, &layout));
    VkShaderModule m = vk.loadShader(spv);
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main"};
    ci.layout = layout;
    VK_CHECK(vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline));
    vkDestroyShaderModule(vk.device, m, nullptr);
}

void writeDescriptors(VkCore& vk, VkDescriptorSet set, const std::vector<Binding>& bindings) {
    std::vector<VkWriteDescriptorSet> w(bindings.size());
    std::vector<VkDescriptorImageInfo> ii(bindings.size());
    std::vector<VkDescriptorBufferInfo> bi(bindings.size());
    for (size_t i = 0; i < bindings.size(); ++i) {
        const Binding& b = bindings[i];
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = set;
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = b.type;
        if (b.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || b.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            bi[i] = {b.buffer, 0, b.range};
            w[i].pBufferInfo = &bi[i];
        } else {
            ii[i] = {b.sampler, b.view, b.layout};
            w[i].pImageInfo = &ii[i];
        }
    }
    vkUpdateDescriptorSets(vk.device, (uint32_t)w.size(), w.data(), 0, nullptr);
}

VkDescriptorSet ComputePass::addSet(VkCore& vk, const std::vector<Binding>& bindings) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = vk.descPool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &setLayout;
    VkDescriptorSet s;
    VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &s));
    writeDescriptors(vk, s, bindings);
    sets.push_back(s);
    return s;
}

void ComputePass::bind(VkCommandBuffer cb, size_t setIndex) const {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[setIndex], 0, nullptr);
}

void ComputePass::destroy(VkCore& vk) {
    if (!pipeline) return;
    vkDestroyPipeline(vk.device, pipeline, nullptr);
    vkDestroyPipelineLayout(vk.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(vk.device, setLayout, nullptr);
    pipeline = VK_NULL_HANDLE;
}
