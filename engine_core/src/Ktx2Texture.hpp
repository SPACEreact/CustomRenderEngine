// KTX2 + BC7 texture I/O (libktx container, bc7enc_rdo encoder) and Vulkan upload.
// Enforces the impostor atlas policy (<= 2048 px default), with optional 4096 px override for colab_overdrive.
#pragma once
#include "vk_core.hpp"

#include <string>
#include <vector>

constexpr uint32_t KTX2_MAX_ATLAS_SIZE = 2048;
constexpr uint32_t KTX2_MAX_COLAB_SIZE = 4096;

struct RGBA8Level {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> pixels;   // width * height * 4
};

struct Ktx2Data {
    uint32_t width = 0, height = 0, vkFormat = 0;
    std::vector<std::vector<uint8_t>> levels;   // BC7 blocks per mip
};

// BC7 blocks of one RGBA8 level (multi-threaded bc7enc_rdo).
std::vector<uint8_t> encodeBC7(const RGBA8Level& lvl, bool perceptual, int uber = 0);
// Encodes every level to BC7 (multi-threaded) and writes one KTX2 file. srgb selects BC7_SRGB_BLOCK.
void writeKtx2BC7(const std::string& path, const std::vector<RGBA8Level>& levels, bool srgb, bool perceptual,
                  int uber = 0, uint32_t maxDim = KTX2_MAX_ATLAS_SIZE);
// Loads a KTX2 file; throws unless it is BC7 and <= maxDim px on each side.
Ktx2Data loadKtx2BC7(const std::string& path, uint32_t maxDim = KTX2_MAX_ATLAS_SIZE);
// Creates a sampled, BC7 VkImage holding all mips of a KTX2 file.
Image uploadKtx2(VkCore& vk, const std::string& path, const char* tag, uint32_t maxDim = KTX2_MAX_ATLAS_SIZE);
