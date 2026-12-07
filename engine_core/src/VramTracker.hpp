// Tracks every device-memory allocation the engine makes (per heap, running + peak) and, when
// VK_EXT_memory_budget is available, samples the driver's own heap usage each frame.
// Enforces the --vram-limit ceiling: an allocation that would push device-local memory past the
// limit throws, and the end-of-run report goes to vram_report.json.
#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

class VramTracker {
public:
    static VramTracker& get();

    void init(VkPhysicalDevice phys, bool hasBudgetExt);
    void setLimit(double bytes) { limit_ = bytes; }
    double limit() const { return limit_; }

    // Wrappers used by vk_core for every allocation / free.
    VkResult allocate(VkDevice dev, const VkMemoryAllocateInfo* info, VkDeviceMemory* mem, const char* tag);
    void free(VkDevice dev, VkDeviceMemory mem);

    void sampleBudget(int frame);   // reads VK_EXT_memory_budget heapUsage
    uint64_t deviceLocalCurrent() const { return deviceLocalCurrent_; }
    uint64_t deviceLocalPeak() const { return deviceLocalPeak_; }
    uint64_t totalPeak() const { return totalPeak_; }
    void writeReport(const std::string& path, const std::string& deviceName,
                     const std::vector<std::string>& enabledExtensions) const;
    void printSummary() const;

private:
    struct Alloc { uint64_t size; uint32_t heap; std::string tag; };
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memProps_{};
    bool budgetExt_ = false;
    double limit_ = 0.0;                         // bytes; 0 = unlimited
    std::map<VkDeviceMemory, Alloc> live_;
    std::vector<uint64_t> heapCurrent_, heapPeak_;
    uint64_t deviceLocalCurrent_ = 0, deviceLocalPeak_ = 0, totalCurrent_ = 0, totalPeak_ = 0;
    uint64_t budgetUsagePeak_ = 0, budgetBaseline_ = 0;
    bool budgetBaselineSet_ = false;
    std::map<std::string, uint64_t> tagPeak_, tagCurrent_;
    int peakFrame_ = -1, frame_ = -1;
    bool isDeviceLocalHeap(uint32_t heap) const;
};
