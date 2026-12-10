#include "Ktx2Texture.hpp"

#include <bc7enc.h>
#include <ktx.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

std::vector<uint8_t> encodeBC7(const RGBA8Level& lvl, bool perceptual, int uber) {
    static std::once_flag once;
    std::call_once(once, [] { bc7enc_compress_block_init(); });
    if (lvl.width % 4 || lvl.height % 4) throw std::runtime_error("BC7 level size must be a multiple of 4");
    const uint32_t bw = lvl.width / 4, bh = lvl.height / 4;
    std::vector<uint8_t> out((size_t)bw * bh * 16);
    bc7enc_compress_block_params p;
    bc7enc_compress_block_params_init(&p);
    if (!perceptual) bc7enc_compress_block_params_init_linear_weights(&p);
    p.m_uber_level = (uint32_t)std::clamp(uber, 0, 4);
    p.m_max_partitions = uber > 0 ? 64 : 16;
    std::atomic<uint32_t> nextRow{0};
    auto worker = [&] {
        uint8_t block[64];
        for (uint32_t by; (by = nextRow++) < bh;)
            for (uint32_t bx = 0; bx < bw; ++bx) {
                for (int y = 0; y < 4; ++y)
                    std::memcpy(block + y * 16, &lvl.pixels[(((size_t)by * 4 + y) * lvl.width + bx * 4) * 4], 16);
                bc7enc_compress_block(&out[((size_t)by * bw + bx) * 16], block, &p);
            }
    };
    unsigned n = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < n; ++i) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    return out;
}

void writeKtx2BC7(const std::string& path, const std::vector<RGBA8Level>& levels, bool srgb, bool perceptual,
                  int uber, uint32_t maxDim) {
    if (levels.empty()) throw std::runtime_error("no levels");
    if (levels[0].width > maxDim || levels[0].height > maxDim)
        throw std::runtime_error("atlas exceeds the " + std::to_string(maxDim) + " px cap: " + path);
    ktxTextureCreateInfo ci{};
    ci.vkFormat = srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
    ci.baseWidth = levels[0].width;
    ci.baseHeight = levels[0].height;
    ci.baseDepth = 1;
    ci.numDimensions = 2;
    ci.numLevels = (ktx_uint32_t)levels.size();
    ci.numLayers = 1;
    ci.numFaces = 1;
    ci.isArray = KTX_FALSE;
    ci.generateMipmaps = KTX_FALSE;
    ktxTexture2* tex = nullptr;
    if (ktxTexture2_Create(&ci, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &tex) != KTX_SUCCESS)
        throw std::runtime_error("ktxTexture2_Create failed");
    for (size_t m = 0; m < levels.size(); ++m) {
        std::vector<uint8_t> blocks = encodeBC7(levels[m], perceptual, uber);
        if (ktxTexture_SetImageFromMemory(ktxTexture(tex), (ktx_uint32_t)m, 0, 0, blocks.data(), blocks.size()) != KTX_SUCCESS) {
            ktxTexture_Destroy(ktxTexture(tex));
            throw std::runtime_error("ktxTexture_SetImageFromMemory failed");
        }
    }
    ktxHashList_AddKVPair(&tex->kvDataHead, KTX_WRITER_KEY, (ktx_uint32_t)std::strlen("engine_core ImpostorBaker") + 1,
                          "engine_core ImpostorBaker");
    KTX_error_code r = ktxTexture_WriteToNamedFile(ktxTexture(tex), path.c_str());
    ktxTexture_Destroy(ktxTexture(tex));
    if (r != KTX_SUCCESS) throw std::runtime_error("cannot write " + path);
}

Ktx2Data loadKtx2BC7(const std::string& path, uint32_t maxDim) {
    ktxTexture2* tex = nullptr;
    if (ktxTexture2_CreateFromNamedFile(path.c_str(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &tex) != KTX_SUCCESS)
        throw std::runtime_error("cannot read KTX2 " + path);
    Ktx2Data d;
    d.width = tex->baseWidth;
    d.height = tex->baseHeight;
    d.vkFormat = tex->vkFormat;
    bool ok = (d.vkFormat == VK_FORMAT_BC7_SRGB_BLOCK || d.vkFormat == VK_FORMAT_BC7_UNORM_BLOCK) &&
              d.width <= maxDim && d.height <= maxDim && tex->supercompressionScheme == KTX_SS_NONE;
    if (ok) {
        for (ktx_uint32_t m = 0; m < tex->numLevels; ++m) {
            ktx_size_t off = 0;
            ktxTexture_GetImageOffset(ktxTexture(tex), m, 0, 0, &off);
            size_t sz = ktxTexture_GetImageSize(ktxTexture(tex), m);
            const uint8_t* src = ktxTexture_GetData(ktxTexture(tex)) + off;
            d.levels.emplace_back(src, src + sz);
        }
    }
    ktxTexture_Destroy(ktxTexture(tex));
    if (!ok) throw std::runtime_error("impostor atlas policy violated (must be BC7, <= " + std::to_string(maxDim) + " px): " + path);
    return d;
}

Image uploadKtx2(VkCore& vk, const std::string& path, const char* tag, uint32_t maxDim) {
    Ktx2Data d = loadKtx2BC7(path, maxDim);
    Image img = vk.createImage({d.width, d.height, 1}, (VkFormat)d.vkFormat,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_TYPE_2D,
                               (uint32_t)d.levels.size(), tag);
    vk.uploadImageLevels(img, d.levels, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return img;
}
