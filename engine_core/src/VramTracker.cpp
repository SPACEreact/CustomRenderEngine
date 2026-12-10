#include "VramTracker.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>

VramTracker& VramTracker::get() {
    static VramTracker t;
    return t;
}

void VramTracker::init(VkPhysicalDevice phys, bool hasBudgetExt) {
    std::lock_guard<std::mutex> lk(mtx_);
    phys_ = phys;
    budgetExt_ = hasBudgetExt;
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps_);
    heapCurrent_.assign(memProps_.memoryHeapCount, 0);
    heapPeak_.assign(memProps_.memoryHeapCount, 0);
    live_.clear();
    tagCurrent_.clear();
    tagPeak_.clear();
    deviceLocalCurrent_ = deviceLocalPeak_ = totalCurrent_ = totalPeak_ = 0;
    budgetUsagePeak_ = deviceLocalBudget_ = 0;
    peakFrame_ = frame_ = -1;
    if (budgetExt_) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        p.pNext = &b;
        vkGetPhysicalDeviceMemoryProperties2(phys_, &p);
        uint64_t largestSize = 0;
        for (uint32_t h = 0; h < memProps_.memoryHeapCount; ++h) {
            if (isDeviceLocalHeap(h) && memProps_.memoryHeaps[h].size > largestSize) {
                largestSize = memProps_.memoryHeaps[h].size;
                deviceLocalBudget_ = b.heapBudget[h];
            }
        }
    }
}

bool VramTracker::isDeviceLocalHeap(uint32_t heap) const {
    return (memProps_.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
}

VkResult VramTracker::allocate(VkDevice dev, const VkMemoryAllocateInfo* info, VkDeviceMemory* mem, const char* tag) {
    std::lock_guard<std::mutex> lk(mtx_);
    uint32_t heap = memProps_.memoryTypes[info->memoryTypeIndex].heapIndex;
    bool local = isDeviceLocalHeap(heap);
    // Every allocation counts toward the ceiling: on a discrete GPU host-visible staging lives in
    // system RAM, but counting it keeps the check conservative on unified-memory devices too.
    if (limit_ > 0.0 && (double)(totalCurrent_ + info->allocationSize) > limit_) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "VRAM limit exceeded: %.1f MB in use + %.1f MB requested (%s) > %.1f MB limit",
                      totalCurrent_ / 1048576.0, info->allocationSize / 1048576.0, tag, limit_ / 1048576.0);
        throw std::runtime_error(msg);
    }
    VkResult r = vkAllocateMemory(dev, info, nullptr, mem);
    if (r != VK_SUCCESS) return r;
    live_[*mem] = {info->allocationSize, heap, tag};
    heapCurrent_[heap] += info->allocationSize;
    heapPeak_[heap] = std::max(heapPeak_[heap], heapCurrent_[heap]);
    if (local) {
        deviceLocalCurrent_ += info->allocationSize;
        deviceLocalPeak_ = std::max(deviceLocalPeak_, deviceLocalCurrent_);
    }
    totalCurrent_ += info->allocationSize;
    if (totalCurrent_ > totalPeak_) {
        totalPeak_ = totalCurrent_;
        peakFrame_ = frame_;
    }
    tagCurrent_[tag] += info->allocationSize;
    tagPeak_[tag] = std::max(tagPeak_[tag], tagCurrent_[tag]);
    return r;
}

void VramTracker::free(VkDevice dev, VkDeviceMemory mem) {
    if (!mem) return;
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = live_.find(mem);
    if (it != live_.end()) {
        heapCurrent_[it->second.heap] -= it->second.size;
        if (isDeviceLocalHeap(it->second.heap)) deviceLocalCurrent_ -= it->second.size;
        totalCurrent_ -= it->second.size;
        tagCurrent_[it->second.tag] -= it->second.size;
        live_.erase(it);
    }
    vkFreeMemory(dev, mem, nullptr);
}

void VramTracker::sampleBudget(int frame) {
    std::lock_guard<std::mutex> lk(mtx_);
    frame_ = frame;
    if (!budgetExt_) return;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    p.pNext = &b;
    vkGetPhysicalDeviceMemoryProperties2(phys_, &p);
    uint64_t used = 0, largestSize = 0;
    for (uint32_t h = 0; h < memProps_.memoryHeapCount; ++h) {
        if (isDeviceLocalHeap(h)) {
            used += b.heapUsage[h];
            if (memProps_.memoryHeaps[h].size > largestSize) {
                largestSize = memProps_.memoryHeaps[h].size;
                deviceLocalBudget_ = b.heapBudget[h];
            }
        }
    }
    budgetUsagePeak_ = std::max(budgetUsagePeak_, used);
}

void VramTracker::printSummary() const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::printf("[vram] peak %.1f MB (device-local %.1f MB), limit %.1f MB\n", totalPeak_ / 1048576.0,
                deviceLocalPeak_ / 1048576.0, limit_ / 1048576.0);
    std::vector<std::pair<uint64_t, std::string>> tags;
    for (auto& [k, v] : tagPeak_) tags.push_back({v, k});
    std::sort(tags.rbegin(), tags.rend());
    for (size_t i = 0; i < tags.size() && i < 8; ++i)
        std::printf("[vram]   %-22s %8.1f MB\n", tags[i].second.c_str(), tags[i].first / 1048576.0);
}

void VramTracker::writeReport(const std::string& path, const std::string& deviceName,
                              const std::vector<std::string>& exts,
                              uint64_t validationErrors, uint64_t validationWarnings,
                              const GpuCapabilities* caps,
                              double avgFrameMs, double rcPassMs,
                              const std::string& profileName) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::ofstream f(path);
    auto mb = [](uint64_t b) { return b / 1048576.0; };
    f << "{\n  \"device\": \"" << deviceName << "\",\n";
    f << "  \"limit_mb\": " << limit_ / 1048576.0 << ",\n";
    f << "  \"peak_mb\": " << mb(totalPeak_) << ",\n";
    f << "  \"peak_device_local_mb\": " << mb(deviceLocalPeak_) << ",\n";
    f << "  \"device_local_budget_mb\": " << mb(deviceLocalBudget_) << ",\n";
    f << "  \"peak_frame\": " << peakFrame_ << ",\n";
    f << "  \"budget_ext\": " << (budgetExt_ ? "true" : "false") << ",\n";
    f << "  \"driver_heap_usage_peak_mb\": " << mb(budgetUsagePeak_) << ",\n";
    f << "  \"under_limit\": " << ((limit_ <= 0 || (double)totalPeak_ <= limit_) ? "true" : "false") << ",\n";
    f << "  \"validation_errors\": " << validationErrors << ",\n";
    f << "  \"validation_warnings\": " << validationWarnings << ",\n";
    f << "  \"heaps\": [";
    for (uint32_t h = 0; h < memProps_.memoryHeapCount; ++h)
        f << (h ? ", " : "") << "{\"index\": " << h << ", \"device_local\": " << (isDeviceLocalHeap(h) ? "true" : "false")
          << ", \"size_mb\": " << mb(memProps_.memoryHeaps[h].size) << ", \"peak_mb\": " << mb(heapPeak_[h]) << "}";
    f << "],\n  \"by_category_peak_mb\": {";
    bool first = true;
    for (auto& [k, v] : tagPeak_) {
        f << (first ? "" : ", ") << "\"" << k << "\": " << mb(v);
        first = false;
    }
    f << "},\n  \"enabled_device_extensions\": [";
    for (size_t i = 0; i < exts.size(); ++i) f << (i ? ", " : "") << "\"" << exts[i] << "\"";
    f << "]";
    if (!profileName.empty()) f << ",\n  \"profile\": \"" << profileName << "\"";
    if (avgFrameMs > 0.0) f << ",\n  \"avg_frame_ms\": " << avgFrameMs;
    if (rcPassMs > 0.0) f << ",\n  \"rc_pass_ms\": " << rcPassMs;
    if (caps) {
        f << ",\n  \"gpu_capabilities\": {"
          << "\"device_type\": \"" << caps->deviceType << "\", "
          << "\"api_version\": \"" << caps->apiMajor << "." << caps->apiMinor << "." << caps->apiPatch << "\", "
          << "\"device_local_vram_mb\": " << mb(caps->deviceLocalVramBytes) << ", "
          << "\"compute_queue_count\": " << caps->computeQueueCount << ", "
          << "\"dedicated_compute_queue_family\": " << (int)caps->dedicatedComputeQueueFamily << ", "
          << "\"supports_ray_tracing_pipeline\": " << (caps->supportsRayTracingPipeline ? "true" : "false") << ", "
          << "\"supports_ray_query\": " << (caps->supportsRayQuery ? "true" : "false") << ", "
          << "\"recommended_profile\": \"" << caps->recommendedProfile << "\""
          << "}";
    }
    f << "\n}\n";
}
