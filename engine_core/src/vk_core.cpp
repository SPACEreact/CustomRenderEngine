#include "vk_core.hpp"
#include "VramTracker.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace {
std::string toLowerCopy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = (char)std::tolower((unsigned char)c);
    return out;
}

const char* deviceTypeName(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "DISCRETE_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "INTEGRATED_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "VIRTUAL_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return "CPU";
        default: return "OTHER";
    }
}

uint64_t deviceLocalHeapBytes(VkPhysicalDevice pd) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint64_t best = 0;
    for (uint32_t h = 0; h < mp.memoryHeapCount; ++h)
        if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) best = std::max(best, mp.memoryHeaps[h].size);
    return best;
}

bool deviceSupportsExt(VkPhysicalDevice pd, const char* name) {
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> ep(ne);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, ep.data());
    for (auto& e : ep)
        if (!std::strcmp(e.extensionName, name)) return true;
    return false;
}

uint64_t deviceLocalBudgetBytes(VkPhysicalDevice pd) {
    if (!deviceSupportsExt(pd, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) return 0;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    p.pNext = &b;
    vkGetPhysicalDeviceMemoryProperties2(pd, &p);
    uint64_t bestSize = 0, bestBudget = 0;
    for (uint32_t h = 0; h < p.memoryProperties.memoryHeapCount; ++h) {
        if ((p.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            p.memoryProperties.memoryHeaps[h].size > bestSize) {
            bestSize = p.memoryProperties.memoryHeaps[h].size;
            bestBudget = b.heapBudget[h];
        }
    }
    return bestBudget;
}

int scorePhysicalDevice(VkPhysicalDevice pd, uint32_t idx, int forcedIndex, const std::string& nameFilterLower) {
    VkPhysicalDeviceProperties p{};
    vkGetPhysicalDeviceProperties(pd, &p);
    if (p.apiVersion < VK_API_VERSION_1_3) return -1;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!f13.dynamicRendering || !f13.synchronization2 || !f2.features.multiDrawIndirect ||
        !f2.features.drawIndirectFirstInstance)
        return -1;
    int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 400
              : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 300
              : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 200 : 100;
    uint64_t vramGB = deviceLocalHeapBytes(pd) / (1024ull * 1024ull * 1024ull);
    score += (int)std::min<uint64_t>(vramGB, 50ull);
    if (forcedIndex == (int)idx) score += 10000;
    if (!nameFilterLower.empty() && toLowerCopy(p.deviceName).find(nameFilterLower) != std::string::npos) score += 5000;
    return score;
}
}  // namespace

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCb(VkDebugUtilsMessageSeverityFlagBitsEXT sev,
                                              VkDebugUtilsMessageTypeFlagsEXT,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data, void* userData) {
    auto* vk = static_cast<VkCore*>(userData);
    if (vk) {
        if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) vk->validationErrors.fetch_add(1, std::memory_order_relaxed);
        else if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
            vk->validationWarnings.fetch_add(1, std::memory_order_relaxed);
    }
    if (sev >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) std::fprintf(stderr, "[vk] %s\n", data->pMessage);
    return VK_FALSE;
}

void VkCore::listDevices() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "engine_core";
    app.pEngineName = "engine_core";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    if (n) vkEnumeratePhysicalDevices(inst, &n, devs.data());
    int best = -1, bestScore = -1;
    for (uint32_t i = 0; i < n; ++i) {
        int s = scorePhysicalDevice(devs[i], i, -1, "");
        if (s > bestScore) { bestScore = s; best = (int)i; }
    }
    std::printf("[engine] Vulkan physical devices (%u found):\n", n);
    for (uint32_t i = 0; i < n; ++i) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devs[i], &p);
        double vramMB = deviceLocalHeapBytes(devs[i]) / 1048576.0;
        double budgetMB = deviceLocalBudgetBytes(devs[i]) / 1048576.0;
        int s = scorePhysicalDevice(devs[i], i, -1, "");
        std::printf("  [%u]%s %-28s %-14s Vulkan %u.%u.%u  VRAM %.0f MB", i, (int)i == best ? "*" : " ",
                    p.deviceName, deviceTypeName(p.deviceType), VK_API_VERSION_MAJOR(p.apiVersion),
                    VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion), vramMB);
        if (budgetMB > 0.0) std::printf(" (budget %.0f MB)", budgetMB);
        if (s < 0) std::printf(" [incompatible]");
        std::printf("\n");
    }
    vkDestroyInstance(inst, nullptr);
}

void VkCore::init(bool validation, int deviceIndex, const std::string& deviceNameFilter, bool enableRayQuery) {
    validationErrors.store(0, std::memory_order_relaxed);
    validationWarnings.store(0, std::memory_order_relaxed);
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
        dci.pUserData = this;
        auto fn = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
        if (fn) fn(instance, &dci, nullptr, &messenger);
    }

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    if (!n) throw std::runtime_error("no Vulkan devices");
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance, &n, devs.data());
    std::string filter = deviceNameFilter;
    if (filter.empty() && deviceIndex < 0)
        if (const char* envGpu = std::getenv("ENGINE_GPU")) filter = envGpu;
    std::string filterLower = toLowerCopy(filter);
    // prefer discrete > integrated > virtual > CPU, tie-breaking by VRAM, unless forced by index/name
    int best = -1, bestScore = -1;
    for (uint32_t i = 0; i < n; ++i) {
        int score = scorePhysicalDevice(devs[i], i, deviceIndex, filterLower);
        if (score > bestScore) { bestScore = score; best = (int)i; }
    }
    if (best < 0) throw std::runtime_error("no Vulkan 1.3 capable device with dynamicRendering + multiDrawIndirect");
    if (deviceIndex >= 0 && best != deviceIndex)
        std::fprintf(stderr, "[engine] warning: requested --device %d is unavailable or incompatible; using device %d\n",
                     deviceIndex, best);
    if (!filterLower.empty()) {
        VkPhysicalDeviceProperties chosen{};
        vkGetPhysicalDeviceProperties(devs[best], &chosen);
        if (toLowerCopy(chosen.deviceName).find(filterLower) == std::string::npos)
            std::fprintf(stderr, "[engine] warning: no compatible GPU matched '%s'; using %s\n", filter.c_str(),
                         chosen.deviceName);
    }
    phys = devs[best];
    vkGetPhysicalDeviceProperties(phys, &props);
    double vramMB = deviceLocalHeapBytes(phys) / 1048576.0;
    double budgetMB = deviceLocalBudgetBytes(phys) / 1048576.0;
    std::printf("[engine] device [%d]: %s (Vulkan %u.%u, %.0f MB VRAM", best, props.deviceName,
                VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion), vramMB);
    if (budgetMB > 0.0) std::printf(", %.0f MB budget", budgetMB);
    std::printf(")\n");

    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qf.data());
    queueFamily = UINT32_MAX;
    for (uint32_t i = 0; i < n; ++i)
        if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { queueFamily = i; break; }
    if (queueFamily == UINT32_MAX) throw std::runtime_error("no graphics+compute queue");

    caps = probeGpuCapabilities(phys, queueFamily);
    logGpuCapabilities(caps);

    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    // Device extensions: only VK_EXT_memory_budget by default. Hardware RT extensions are NEVER
    // enabled unless explicitly opted into (use_hw_rayquery_gi) AND supported on the GPU.
    std::vector<const char*> devExts;
    hasMemoryBudget = deviceSupportsExt(phys, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (hasMemoryBudget) devExts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

    const bool wantRayQuery = enableRayQuery && caps.supportsRayQuery && caps.supportsAccelStruct &&
                              deviceSupportsExt(phys, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    if (wantRayQuery) {
        devExts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        devExts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        devExts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        hasRayQuery = true;
    } else {
        hasRayQuery = false;
        if (enableRayQuery) {
            std::printf("[gpu] hw ray_query requested but not supported; using pure-compute fallback\n");
        }
    }

    for (const char* e : devExts) {
        if (!wantRayQuery && (std::strstr(e, "ray_tracing") || std::strstr(e, "acceleration_structure") || std::strstr(e, "ray_query")))
            throw std::runtime_error("ray tracing extensions are not allowed without explicit opt-in");
        enabledExtensions.push_back(e);
    }

    VkPhysicalDeviceVulkan13Features avail13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features avail12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    avail12.pNext = &avail13;
    VkPhysicalDeviceFeatures2 avail2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    avail2.pNext = &avail12;
    vkGetPhysicalDeviceFeatures2(phys, &avail2);

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    // Required by SPIR-V 1.6 / Vulkan 1.3 shaders using discard (OpDemoteToHelperInvocation)
    f13.shaderDemoteToHelperInvocation = avail13.shaderDemoteToHelperInvocation;
    hasDemoteToHelper = avail13.shaderDemoteToHelperInvocation == VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR rqFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    if (hasRayQuery) {
        rqFeat.rayQuery = VK_TRUE;
        asFeat.accelerationStructure = VK_TRUE;
        rqFeat.pNext = &asFeat;
        f13.pNext = &rqFeat;
    }
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = avail12.shaderFloat16;
    f12.pNext = &f13;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f12;
    f2.features.samplerAnisotropy = avail2.features.samplerAnisotropy;
    hasAnisotropy = avail2.features.samplerAnisotropy == VK_TRUE;
    f2.features.shaderStorageImageExtendedFormats = avail2.features.shaderStorageImageExtendedFormats;
    if (!avail2.features.multiDrawIndirect || !avail2.features.drawIndirectFirstInstance)
        throw std::runtime_error("device lacks multiDrawIndirect / drawIndirectFirstInstance (needed for meshlet LOD)");
    f2.features.multiDrawIndirect = VK_TRUE;
    f2.features.drawIndirectFirstInstance = VK_TRUE;
    f2.features.textureCompressionBC = avail2.features.textureCompressionBC;
    hasBC = avail2.features.textureCompressionBC == VK_TRUE;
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
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 512}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4096},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 2048;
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

uint32_t VkCore::findMemoryType(uint32_t bits, VkMemoryPropertyFlags flags, bool required) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
    if (required) throw std::runtime_error("no suitable memory type");
    return UINT32_MAX;
}

uint32_t VkCore::memoryType(uint32_t bits, VkMemoryPropertyFlags flags) const {
    return findMemoryType(bits, flags, true);
}

Buffer VkCore::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible, const char* tag) {
    return createBuffer(size, usage, hostVisible ? BufferMem::HostUpload : BufferMem::DeviceLocal, tag);
}

Buffer VkCore::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, BufferMem mem, const char* tag) {
    const bool hostVisible = (mem != BufferMem::DeviceLocal);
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
    if (mem == BufferMem::DeviceLocal) {
        ai.memoryTypeIndex = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    } else if (mem == BufferMem::HostReadback) {
        uint32_t idx = findMemoryType(req.memoryTypeBits,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                      false);
        if (idx == UINT32_MAX)
            idx = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        ai.memoryTypeIndex = idx;
    } else {
        ai.memoryTypeIndex = memoryType(req.memoryTypeBits,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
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

VkSampler VkCore::createSampler(VkFilter filter, VkSamplerAddressMode mode, bool compare, float maxLod,
                                VkSamplerAddressMode modeV) {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = filter;
    si.mipmapMode = filter == VK_FILTER_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = mode;
    si.addressModeV = (modeV == VK_SAMPLER_ADDRESS_MODE_MAX_ENUM) ? mode : modeV;
    si.addressModeW = mode;
    si.maxLod = maxLod;
    si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    if (filter == VK_FILTER_LINEAR && !compare && hasAnisotropy) {
        si.anisotropyEnable = VK_TRUE;
        si.maxAnisotropy = std::min(8.f, props.limits.maxSamplerAnisotropy);
    }
    if (compare) {
        si.compareEnable = VK_TRUE;
        si.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    }
    VkSampler s;
    VK_CHECK(vkCreateSampler(device, &si, nullptr, &s));
    return s;
}

VkCommandBuffer VkCore::allocateCommandBuffer() {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = cmdPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cb));
    return cb;
}

void VkCore::freeCommandBuffer(VkCommandBuffer cb) {
    if (cb) vkFreeCommandBuffers(device, cmdPool, 1, &cb);
}

VkFence VkCore::createFence(bool signaled) {
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (signaled) fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(device, &fi, nullptr, &fence));
    return fence;
}

void VkCore::destroyFence(VkFence fence) {
    if (fence) vkDestroyFence(device, fence, nullptr);
}

void VkCore::beginCommandBuffer(VkCommandBuffer cb, bool oneTime) {
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if (oneTime) bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
}

void VkCore::submitWithFence(VkCommandBuffer cb, VkFence fence) {
    VK_CHECK(vkEndCommandBuffer(cb));
    VK_CHECK(vkResetFences(device, 1, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
}

void VkCore::waitFence(VkFence fence) {
    VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
}

VkCommandBuffer VkCore::beginOneShot() {
    VkCommandBuffer cb = allocateCommandBuffer();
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
