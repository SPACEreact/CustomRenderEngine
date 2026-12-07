// Dynamic runtime loader for Intel OpenImageDenoise (OIDN 2.x) C ABI.
// Loads OpenImageDenoise.dll at runtime (auto-discovering Blender 5.x/4.x's bundled DLL or OIDN_DLL)
// without requiring OIDN SDK headers/import libs at compile time. Operates on RGBA16F buffers
// (matching Module 1's accumHdr) with persistent OIDNDevice / OIDNBuffer / OIDNFilter reuse across frames.
#pragma once

#include <cstdint>
#include <string>

class OidnDenoiser {
public:
    OidnDenoiser() = default;
    ~OidnDenoiser();

    OidnDenoiser(const OidnDenoiser&) = delete;
    OidnDenoiser& operator=(const OidnDenoiser&) = delete;

    // Initializes persistent OIDN CPU device + RT HDR filter for (width x height).
    // Returns false cleanly (with diagnostic message) if OpenImageDenoise.dll is unavailable.
    bool init(uint32_t width, uint32_t height, bool useAux = false);

    // Denoises an RGBA16F image in place (preserving alpha channel untouched).
    // Optional albedoRGBA16F and normalRGBA16F guides are used if init(..., useAux=true) succeeded.
    bool denoiseRGBA16F(uint16_t* rgba16f, const uint16_t* albedoRGBA16F = nullptr,
                        const uint16_t* normalRGBA16F = nullptr);

    void destroy();

    bool available() const { return ready_; }
    const std::string& loadedPath() const { return dllPath_; }
    int version() const { return version_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    uint32_t width_ = 0, height_ = 0;
    bool useAux_ = false;
    bool ready_ = false;
    int version_ = 0;
    std::string dllPath_;
};
