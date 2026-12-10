#include "OidnLoader.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace fs = std::filesystem;

namespace {

// Intel OpenImageDenoise 2.x stable C ABI constants (no external oidn.h required)
constexpr int kOidnDeviceTypeDefault = 0;
constexpr int kOidnDeviceTypeCpu = 1;
constexpr int kOidnFormatFloat3 = 3;
constexpr int kOidnErrorNone = 0;

using OidnDeviceHandle = void*;
using OidnBufferHandle = void*;
using OidnFilterHandle = void*;

using FnNewDevice = OidnDeviceHandle (*)(int);
using FnCommitDevice = void (*)(OidnDeviceHandle);
using FnReleaseDevice = void (*)(OidnDeviceHandle);
using FnGetDeviceInt = int (*)(OidnDeviceHandle, const char*);
using FnGetDeviceError = int (*)(OidnDeviceHandle, const char**);
using FnNewBuffer = OidnBufferHandle (*)(OidnDeviceHandle, size_t);
using FnGetBufferData = void* (*)(OidnBufferHandle);
using FnReleaseBuffer = void (*)(OidnBufferHandle);
using FnNewFilter = OidnFilterHandle (*)(OidnDeviceHandle, const char*);
using FnSetFilterImage = void (*)(OidnFilterHandle, const char*, OidnBufferHandle, int, size_t, size_t, size_t, size_t,
                                  size_t);
using FnSetFilterBool = void (*)(OidnFilterHandle, const char*, bool);
using FnCommitFilter = void (*)(OidnFilterHandle);
using FnExecuteFilter = void (*)(OidnFilterHandle);
using FnReleaseFilter = void (*)(OidnFilterHandle);

inline float halfToFloat(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 127 - 15 + 1;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7f800000u | (m << 13);
    } else {
        out = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f = 0.f;
    std::memcpy(&f, &out, sizeof(f));
    return std::isfinite(f) ? f : 0.f;
}

inline uint16_t floatToHalf(float f) {
    if (!std::isfinite(f)) f = 0.f;
    f = std::clamp(f, -65504.f, 65504.f);
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t s = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7bffu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

#ifdef _WIN32
std::vector<fs::path> candidateOidnDlls() {
    std::vector<fs::path> out;
    if (const char* env = std::getenv("OIDN_DLL")) {
        if (env[0] != '\0') {
            fs::path p(env);
            if (fs::is_directory(p)) p /= "OpenImageDenoise.dll";
            out.push_back(p);
        }
    }
    // Auto-discover Blender 5.x / 4.x bundled OIDN runtime DLLs (newest first)
    std::error_code ec;
    fs::path blenderRoot("C:/Program Files/Blender Foundation");
    if (fs::exists(blenderRoot, ec)) {
        std::vector<fs::path> versions;
        for (const auto& entry : fs::directory_iterator(blenderRoot, ec)) {
            if (!entry.is_directory(ec)) continue;
            fs::path shared = entry.path() / "blender.shared" / "OpenImageDenoise.dll";
            if (fs::exists(shared, ec)) versions.push_back(shared);
            fs::path direct = entry.path() / "OpenImageDenoise.dll";
            if (fs::exists(direct, ec)) versions.push_back(direct);
        }
        std::sort(versions.begin(), versions.end(), std::greater<fs::path>());
        for (auto& v : versions) out.push_back(std::move(v));
    }
    fs::path c4d("C:/Program Files/Maxon Cinema 4D 2023/resource/modules/denoiser.module/libs/win64/OpenImageDenoise.dll");
    if (fs::exists(c4d, ec)) out.push_back(c4d);
    return out;
}

void prependPathDir(const fs::path& dir) {
    std::string dirStr = dir.string();
    const char* cur = std::getenv("PATH");
    std::string curStr = cur ? cur : "";
    if (curStr.find(dirStr) != std::string::npos) return;
    std::string next = dirStr + ";" + curStr;
    _putenv_s("PATH", next.c_str());
}
#endif

}  // namespace

struct OidnDenoiser::Impl {
#ifdef _WIN32
    HMODULE mod = nullptr;
#else
    void* mod = nullptr;
#endif
    FnNewDevice newDevice = nullptr;
    FnCommitDevice commitDevice = nullptr;
    FnReleaseDevice releaseDevice = nullptr;
    FnGetDeviceInt getDeviceInt = nullptr;
    FnGetDeviceError getDeviceError = nullptr;
    FnNewBuffer newBuffer = nullptr;
    FnGetBufferData getBufferData = nullptr;
    FnReleaseBuffer releaseBuffer = nullptr;
    FnNewFilter newFilter = nullptr;
    FnSetFilterImage setFilterImage = nullptr;
    FnSetFilterBool setFilterBool = nullptr;
    FnCommitFilter commitFilter = nullptr;
    FnExecuteFilter executeFilter = nullptr;
    FnReleaseFilter releaseFilter = nullptr;

    OidnDeviceHandle device = nullptr;
    OidnBufferHandle colorBuf = nullptr;
    OidnBufferHandle albedoBuf = nullptr;
    OidnBufferHandle normalBuf = nullptr;
    OidnFilterHandle filter = nullptr;
};

OidnDenoiser::~OidnDenoiser() { destroy(); }

bool OidnDenoiser::init(uint32_t width, uint32_t height, bool useAux) {
    destroy();
    auto* im = new Impl();
    std::string loaded;
#ifndef _WIN32
    const char* envLib = std::getenv("OIDN_LIB");
    const char* candidates[] = {envLib ? envLib : "", "libOpenImageDenoise.so.2", "libOpenImageDenoise.so"};
    for (const char* cand : candidates) {
        if (!cand || !cand[0]) continue;
        im->mod = dlopen(cand, RTLD_LAZY);
        if (im->mod) {
            loaded = cand;
            break;
        }
    }
    if (!im->mod) {
        delete im;
        std::fprintf(stderr, "[oidn] libOpenImageDenoise.so not found; --denoise skipped\n");
        return false;
    }
    auto loadSym = [&](auto& dst, const char* name) -> bool {
        dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(dlsym(im->mod, name));
        return dst != nullptr;
    };
#else
    // 1. Try default search path first, then discovered Blender/C4D locations
    HMODULE mod = LoadLibraryA("OpenImageDenoise.dll");
    if (mod) {
        char buf[MAX_PATH]{};
        if (GetModuleFileNameA(mod, buf, MAX_PATH)) loaded = buf;
    } else {
        for (const fs::path& p : candidateOidnDlls()) {
            fs::path dir = p.parent_path();
            prependPathDir(dir);
            SetDllDirectoryA(dir.string().c_str());
            mod = LoadLibraryA(p.string().c_str());
            SetDllDirectoryA(nullptr);
            if (mod) {
                loaded = p.string();
                break;
            }
        }
    }
    if (!mod) {
        delete im;
        std::fprintf(stderr, "[oidn] OpenImageDenoise.dll not found on PATH or in Blender; --denoise skipped\n");
        return false;
    }
    im->mod = mod;

    auto loadSym = [&](auto& dst, const char* name) -> bool {
        dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(GetProcAddress(mod, name));
        return dst != nullptr;
    };
#endif
    bool symsOk = loadSym(im->newDevice, "oidnNewDevice") &&
                  loadSym(im->commitDevice, "oidnCommitDevice") &&
                  loadSym(im->releaseDevice, "oidnReleaseDevice") &&
                  loadSym(im->getDeviceInt, "oidnGetDeviceInt") &&
                  loadSym(im->getDeviceError, "oidnGetDeviceError") &&
                  loadSym(im->newBuffer, "oidnNewBuffer") &&
                  loadSym(im->getBufferData, "oidnGetBufferData") &&
                  loadSym(im->releaseBuffer, "oidnReleaseBuffer") &&
                  loadSym(im->newFilter, "oidnNewFilter") &&
                  loadSym(im->setFilterImage, "oidnSetFilterImage") &&
                  loadSym(im->setFilterBool, "oidnSetFilterBool") &&
                  loadSym(im->commitFilter, "oidnCommitFilter") &&
                  loadSym(im->executeFilter, "oidnExecuteFilter") &&
                  loadSym(im->releaseFilter, "oidnReleaseFilter");
    if (!symsOk) {
#ifdef _WIN32
        FreeLibrary(im->mod);
#else
        dlclose(im->mod);
#endif
        delete im;
        std::fprintf(stderr, "[oidn] %s missing OIDN 2.x C API symbols; --denoise skipped\n", loaded.c_str());
        return false;
    }

    // Prefer CPU device (0 GPU VRAM, AVX2 accelerated; OIDN CUDA requires Volta SM 7.0+)
    im->device = im->newDevice(kOidnDeviceTypeCpu);
    if (!im->device) im->device = im->newDevice(kOidnDeviceTypeDefault);
    if (!im->device) {
        const char* err = nullptr;
        im->getDeviceError(nullptr, &err);
#ifdef _WIN32
        FreeLibrary(im->mod);
#else
        dlclose(im->mod);
#endif
        delete im;
        std::fprintf(stderr, "[oidn] oidnNewDevice failed (%s); --denoise skipped\n", err ? err : "unknown");
        return false;
    }
    im->commitDevice(im->device);
    const char* err = nullptr;
    if (im->getDeviceError(im->device, &err) != kOidnErrorNone) {
        std::fprintf(stderr, "[oidn] device commit failed (%s); --denoise skipped\n", err ? err : "unknown");
        impl_ = im;
        destroy();
        return false;
    }

    const size_t bufBytes = (size_t)width * height * 3 * sizeof(float);
    im->colorBuf = im->newBuffer(im->device, bufBytes);
    if (useAux) {
        im->albedoBuf = im->newBuffer(im->device, bufBytes);
        im->normalBuf = im->newBuffer(im->device, bufBytes);
    }
    im->filter = im->newFilter(im->device, "RT");
    if (!im->colorBuf || !im->filter || (useAux && (!im->albedoBuf || !im->normalBuf))) {
        std::fprintf(stderr, "[oidn] buffer/filter allocation failed; --denoise skipped\n");
        impl_ = im;
        destroy();
        return false;
    }

    im->setFilterImage(im->filter, "color", im->colorBuf, kOidnFormatFloat3, width, height, 0, 0, 0);
    if (useAux) {
        im->setFilterImage(im->filter, "albedo", im->albedoBuf, kOidnFormatFloat3, width, height, 0, 0, 0);
        im->setFilterImage(im->filter, "normal", im->normalBuf, kOidnFormatFloat3, width, height, 0, 0, 0);
        im->setFilterBool(im->filter, "cleanAux", true);
    }
    im->setFilterImage(im->filter, "output", im->colorBuf, kOidnFormatFloat3, width, height, 0, 0, 0);
    im->setFilterBool(im->filter, "hdr", true);
    im->commitFilter(im->filter);
    if (im->getDeviceError(im->device, &err) != kOidnErrorNone) {
        std::fprintf(stderr, "[oidn] filter commit failed (%s); --denoise skipped\n", err ? err : "unknown");
        impl_ = im;
        destroy();
        return false;
    }

    impl_ = im;
    width_ = width;
    height_ = height;
    useAux_ = useAux;
    version_ = im->getDeviceInt(im->device, "version");
    dllPath_ = loaded;
    ready_ = true;
    std::printf("[oidn] loaded %s (v%d.%d.%d, CPU AVX2, %ux%u HDR%s)\n", dllPath_.c_str(), version_ / 10000,
                (version_ / 100) % 100, version_ % 100, width_, height_, useAux_ ? " + aux" : "");
    return true;
}

bool OidnDenoiser::denoiseRGBA16F(uint16_t* rgba16f, const uint16_t* albedoRGBA16F, const uint16_t* normalRGBA16F) {
    if (!ready_ || !impl_ || !rgba16f) return false;
    const size_t n = (size_t)width_ * height_;
    auto* colorPtr = static_cast<float*>(impl_->getBufferData(impl_->colorBuf));
    if (!colorPtr) return false;
    for (size_t i = 0; i < n; ++i) {
        colorPtr[i * 3 + 0] = std::max(0.f, halfToFloat(rgba16f[i * 4 + 0]));
        colorPtr[i * 3 + 1] = std::max(0.f, halfToFloat(rgba16f[i * 4 + 1]));
        colorPtr[i * 3 + 2] = std::max(0.f, halfToFloat(rgba16f[i * 4 + 2]));
    }
    if (useAux_ && albedoRGBA16F && impl_->albedoBuf) {
        auto* albPtr = static_cast<float*>(impl_->getBufferData(impl_->albedoBuf));
        for (size_t i = 0; i < n; ++i) {
            albPtr[i * 3 + 0] = std::clamp(halfToFloat(albedoRGBA16F[i * 4 + 0]), 0.f, 1.f);
            albPtr[i * 3 + 1] = std::clamp(halfToFloat(albedoRGBA16F[i * 4 + 1]), 0.f, 1.f);
            albPtr[i * 3 + 2] = std::clamp(halfToFloat(albedoRGBA16F[i * 4 + 2]), 0.f, 1.f);
        }
    }
    if (useAux_ && normalRGBA16F && impl_->normalBuf) {
        auto* nrmPtr = static_cast<float*>(impl_->getBufferData(impl_->normalBuf));
        for (size_t i = 0; i < n; ++i) {
            nrmPtr[i * 3 + 0] = std::clamp(halfToFloat(normalRGBA16F[i * 4 + 0]), -1.f, 1.f);
            nrmPtr[i * 3 + 1] = std::clamp(halfToFloat(normalRGBA16F[i * 4 + 1]), -1.f, 1.f);
            nrmPtr[i * 3 + 2] = std::clamp(halfToFloat(normalRGBA16F[i * 4 + 2]), -1.f, 1.f);
        }
    }

    impl_->executeFilter(impl_->filter);
    const char* err = nullptr;
    if (impl_->getDeviceError(impl_->device, &err) != kOidnErrorNone) {
        std::fprintf(stderr, "[oidn] execute failed: %s\n", err ? err : "unknown");
        return false;
    }

    for (size_t i = 0; i < n; ++i) {
        rgba16f[i * 4 + 0] = floatToHalf(std::max(0.f, colorPtr[i * 3 + 0]));
        rgba16f[i * 4 + 1] = floatToHalf(std::max(0.f, colorPtr[i * 3 + 1]));
        rgba16f[i * 4 + 2] = floatToHalf(std::max(0.f, colorPtr[i * 3 + 2]));
        // preserve rgba16f[i * 4 + 3] alpha untouched
    }
    return true;
}

void OidnDenoiser::destroy() {
    if (!impl_) return;
    if (impl_->filter && impl_->releaseFilter) impl_->releaseFilter(impl_->filter);
    if (impl_->normalBuf && impl_->releaseBuffer) impl_->releaseBuffer(impl_->normalBuf);
    if (impl_->albedoBuf && impl_->releaseBuffer) impl_->releaseBuffer(impl_->albedoBuf);
    if (impl_->colorBuf && impl_->releaseBuffer) impl_->releaseBuffer(impl_->colorBuf);
    if (impl_->device && impl_->releaseDevice) impl_->releaseDevice(impl_->device);
#ifdef _WIN32
    if (impl_->mod) FreeLibrary(impl_->mod);
#else
    if (impl_->mod) dlclose(impl_->mod);
#endif
    delete impl_;
    impl_ = nullptr;
    ready_ = false;
    width_ = height_ = 0;
    useAux_ = false;
    version_ = 0;
    dllPath_.clear();
}
