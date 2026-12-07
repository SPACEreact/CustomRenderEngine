// KTX2 + BC7 texture I/O (libktx container, bc7enc_rdo encoder) and Vulkan upload.
// Enforces the impostor atlas policy: BC7 only, at most 2048 x 2048 per texture.
#pragma once
#include "vk_core.hpp"

#include <string>
#include <vector>

constexpr uint32_t KTX2_MAX_ATLAS_SIZE = 2048;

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
                  int uber = 0);   // bc7enc uber level 0..4 (higher = slower, better smooth gradients)
// Loads a KTX2 file; throws unless it is BC7 and <= 2048 px on each side.
Ktx2Data loadKtx2BC7(const std::string& path);
// Creates a sampled, BC7 VkImage holding all mips of a KTX2 file.
Image uploadKtx2(VkCore& vk, const std::string& path, const char* tag);
