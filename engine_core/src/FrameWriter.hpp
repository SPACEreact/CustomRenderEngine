// Async multi-threaded PNG frame writer backed by a HOST_CACHED Vulkan readback ring buffer.
// Synchronisation contract (zero GPU/CPU race on shared render targets & UBOs):
//   1. Caller acquires a free ring slot (blocks only if all N slots are still being PNG-encoded).
//   2. Caller records frame N + vkCmdCopyImageToBuffer(ldr -> slot.staging) into slot.cb, submits
//      with slot.fence, and waits on slot.fence BEFORE frame N+1 modifies shared UBO/instances/RTs.
//   3. Caller calls enqueueEncode(slot.index, frame, path): a worker thread encodes directly from
//      HOST_CACHED slot.staging.mapped (zero extra memcpy) and returns the slot to the free pool
//      while frame N+1 renders immediately into the next ring slot.
#pragma once
#include "vk_core.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class FrameWriter {
public:
    struct Slot {
        int index = 0;
        Buffer staging;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
    };

    void init(VkCore& vk, uint32_t width, uint32_t height, int slots = 4, int writerThreads = 0, int pngLevel = 3);
    void destroy(VkCore& vk);

    // Acquires a free readback slot (blocks only when all N slots are in the PNG encoder queue).
    Slot& acquireSlot();
    // Releases a slot back to the free pool without encoding (e.g. skipped pre-roll frame).
    void releaseSlot(int slotIndex);
    // Hands a GPU-completed slot to the background PNG encoder thread pool.
    void enqueueEncode(int slotIndex, int frame, std::string outPath);
    // Waits until all queued PNG writes have finished on disk.
    void flush();

    int slotCount() const { return (int)slots_.size(); }
    int threadCount() const { return (int)workers_.size(); }
    uint64_t writeErrors() const { return writeErrors_.load(std::memory_order_relaxed); }
    uint64_t framesWritten() const { return framesWritten_.load(std::memory_order_relaxed); }
    double avgEncodeMs() const;

private:
    struct Job {
        int slotIndex = 0;
        int frame = 0;
        std::string path;
    };

    uint32_t width_ = 0, height_ = 0;
    std::vector<Slot> slots_;
    std::vector<std::thread> workers_;

    std::mutex mtx_;
    std::condition_variable cvFree_;
    std::condition_variable cvWork_;
    std::condition_variable cvIdle_;
    std::deque<int> freeSlots_;
    std::deque<Job> workQueue_;
    int inFlight_ = 0;
    bool stopping_ = false;
    bool initialized_ = false;

    std::atomic<uint64_t> writeErrors_{0};
    std::atomic<uint64_t> framesWritten_{0};
    std::atomic<uint64_t> totalEncodeUs_{0};

    void workerLoop();
};
