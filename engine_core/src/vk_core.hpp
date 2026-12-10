// Minimal Vulkan 1.3 helper layer: headless device, buffers, images, compute pipelines.
#pragma once
#include "GpuCapabilities.hpp"
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#define VK_CHECK(x)                                                                         \
    do {                                                                                    \
        VkResult r_ = (x);                                                                  \
        if (r_ != VK_SUCCESS)                                                               \
            throw std::runtime_error(std::string("Vulkan error ") + std::to_string(r_) +    \
                                     " at " __FILE__ ":" + std::to_string(__LINE__) + " " #x); \
    } while (0)

enum class BufferMem {
    DeviceLocal,
    HostUpload,     // HOST_VISIBLE | HOST_COHERENT (CPU -> GPU writes)
    HostReadback,   // HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (fast GPU -> CPU reads)
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{};
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t mips = 1;
};

class VkCore {
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    std::vector<std::string> enabledExtensions;   // device extensions actually enabled (logged + reported)
    GpuCapabilities caps{};
    bool hasMemoryBudget = false, hasBC = false, hasAnisotropy = false, hasDemoteToHelper = false;
    bool hasRayQuery = false;
    std::atomic<uint64_t> validationErrors{0};
    std::atomic<uint64_t> validationWarnings{0};

    static void listDevices();
    void init(bool validation, int deviceIndex, const std::string& deviceNameFilter = "", bool enableRayQuery = false);
    void destroy();

    uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags flags) const;
    uint32_t findMemoryType(uint32_t bits, VkMemoryPropertyFlags flags, bool required = true) const;
    Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible, const char* tag = "buffers");
    Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, BufferMem mem, const char* tag = "buffers");
    void destroyBuffer(Buffer& b);
    void upload(Buffer& dst, const void* data, VkDeviceSize size, VkDeviceSize offset = 0);

    Image createImage(VkExtent3D extent, VkFormat format, VkImageUsageFlags usage,
                      VkImageType type = VK_IMAGE_TYPE_2D, uint32_t mips = 1, const char* tag = "images");
    // Upload pre-built mip levels (e.g. BC7 blocks from a KTX2 file); levels[i] = bytes of mip i.
    void uploadImageLevels(Image& img, const std::vector<std::vector<uint8_t>>& levels, VkImageLayout finalLayout);
    void destroyImage(Image& img);
    void uploadImage(Image& img, const void* pixels, size_t bytes, VkImageLayout finalLayout);
    VkSampler createSampler(VkFilter filter, VkSamplerAddressMode mode, bool compare = false, float maxLod = 0.f,
                            VkSamplerAddressMode modeV = VK_SAMPLER_ADDRESS_MODE_MAX_ENUM);

    VkCommandBuffer allocateCommandBuffer();
    void freeCommandBuffer(VkCommandBuffer cb);
    VkFence createFence(bool signaled = false);
    void destroyFence(VkFence fence);
    void beginCommandBuffer(VkCommandBuffer cb, bool oneTime = true);
    void submitWithFence(VkCommandBuffer cb, VkFence fence);
    void waitFence(VkFence fence);

    VkCommandBuffer beginOneShot();
    void endOneShot(VkCommandBuffer cb);
    void submitAndWait(VkCommandBuffer cb);

    VkShaderModule loadShader(const std::string& path);

    static void imageBarrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
                             VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                             VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                             VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT, uint32_t mips = 1);
    static void memoryBarrier(VkCommandBuffer cb, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                              VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);
};

// Generic compute pass: pipeline + one descriptor set built from a binding list.
struct Binding {
    VkDescriptorType type;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize range = VK_WHOLE_SIZE;
};

struct ComputePass {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;

    void create(VkCore& vk, const std::string& spv, const std::vector<VkDescriptorType>& types,
                uint32_t pushBytes = 0);
    VkDescriptorSet addSet(VkCore& vk, const std::vector<Binding>& bindings);
    void bind(VkCommandBuffer cb, size_t setIndex = 0) const;
    void destroy(VkCore& vk);
};

void writeDescriptors(VkCore& vk, VkDescriptorSet set, const std::vector<Binding>& bindings);
