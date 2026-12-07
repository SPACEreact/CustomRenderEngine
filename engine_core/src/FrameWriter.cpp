#include "FrameWriter.hpp"

#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <cstdio>

void FrameWriter::init(VkCore& vk, uint32_t width, uint32_t height, int slots, int writerThreads, int pngLevel) {
    width_ = width;
    height_ = height;
    const uint64_t pixelCount = (uint64_t)width * height;
    int maxSlots = pixelCount >= 3840ull * 2160ull ? 2 : 8;
    int nSlots = std::clamp(slots <= 0 ? 4 : slots, 1, maxSlots);
    unsigned hw = std::thread::hardware_concurrency();
    int defaultThreads = (int)std::clamp<unsigned>(hw / 2u, 2u, 6u);
    int nThreads = std::clamp(writerThreads <= 0 ? defaultThreads : writerThreads, 1, 16);
    // Must be configured once before spawning worker threads (stb_image_write global).
    stbi_write_png_compression_level = std::clamp(pngLevel, 0, 9);

    const VkDeviceSize byteSize = (VkDeviceSize)width * height * 4;
    slots_.resize((size_t)nSlots);
    freeSlots_.clear();
    workQueue_.clear();
    inFlight_ = 0;
    stopping_ = false;
    writeErrors_.store(0, std::memory_order_relaxed);
    framesWritten_.store(0, std::memory_order_relaxed);
    totalEncodeUs_.store(0, std::memory_order_relaxed);

    for (int i = 0; i < nSlots; ++i) {
        Slot& s = slots_[(size_t)i];
        s.index = i;
        s.staging = vk.createBuffer(byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMem::HostReadback, "host_visible");
        s.cb = vk.allocateCommandBuffer();
        s.fence = vk.createFence(false);
        freeSlots_.push_back(i);
    }

    workers_.reserve((size_t)nThreads);
    for (int i = 0; i < nThreads; ++i) workers_.emplace_back([this] { workerLoop(); });
    initialized_ = true;
    std::printf("[engine] frame writer: %d HOST_CACHED readback slots (%.1f MB), %d PNG worker threads (zlib=%d)\n",
                nSlots, (double)(byteSize * (VkDeviceSize)nSlots) / 1048576.0, nThreads,
                stbi_write_png_compression_level);
}

void FrameWriter::destroy(VkCore& vk) {
    if (!initialized_) return;
    flush();
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stopping_ = true;
    }
    cvWork_.notify_all();
    for (auto& t : workers_)
        if (t.joinable()) t.join();
    workers_.clear();
    for (auto& s : slots_) {
        vk.destroyFence(s.fence);
        vk.freeCommandBuffer(s.cb);
        vk.destroyBuffer(s.staging);
    }
    slots_.clear();
    freeSlots_.clear();
    workQueue_.clear();
    initialized_ = false;
}

FrameWriter::Slot& FrameWriter::acquireSlot() {
    std::unique_lock<std::mutex> lk(mtx_);
    cvFree_.wait(lk, [&] { return !freeSlots_.empty(); });
    int idx = freeSlots_.front();
    freeSlots_.pop_front();
    return slots_[(size_t)idx];
}

void FrameWriter::releaseSlot(int slotIndex) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        freeSlots_.push_back(slotIndex);
    }
    cvFree_.notify_one();
}

void FrameWriter::enqueueEncode(int slotIndex, int frame, std::string outPath) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        workQueue_.push_back({slotIndex, frame, std::move(outPath)});
        ++inFlight_;
    }
    cvWork_.notify_one();
}

void FrameWriter::flush() {
    std::unique_lock<std::mutex> lk(mtx_);
    cvIdle_.wait(lk, [&] { return inFlight_ == 0 && workQueue_.empty(); });
}

double FrameWriter::avgEncodeMs() const {
    uint64_t n = framesWritten_.load(std::memory_order_relaxed);
    return n ? (double)totalEncodeUs_.load(std::memory_order_relaxed) / (1000.0 * (double)n) : 0.0;
}

void FrameWriter::workerLoop() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cvWork_.wait(lk, [&] { return stopping_ || !workQueue_.empty(); });
            if (stopping_ && workQueue_.empty()) return;
            job = std::move(workQueue_.front());
            workQueue_.pop_front();
        }
        auto t0 = std::chrono::steady_clock::now();
        const void* pixels = slots_[(size_t)job.slotIndex].staging.mapped;
        int ok = stbi_write_png(job.path.c_str(), (int)width_, (int)height_, 4, pixels, (int)width_ * 4);
        auto us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        if (!ok) {
            std::fprintf(stderr, "[engine] failed to write %s\n", job.path.c_str());
            writeErrors_.fetch_add(1, std::memory_order_relaxed);
        } else {
            framesWritten_.fetch_add(1, std::memory_order_relaxed);
            totalEncodeUs_.fetch_add(us, std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            freeSlots_.push_back(job.slotIndex);
            --inFlight_;
            if (inFlight_ == 0 && workQueue_.empty()) cvIdle_.notify_all();
        }
        cvFree_.notify_one();
    }
}
