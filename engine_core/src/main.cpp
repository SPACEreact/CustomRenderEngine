// engine_core: headless C++/Vulkan offline renderer for the script-to-video pipeline.
//   engine_core --scene output/<title>/render_scene.json --root <project_root> [--shaders dir]
//               [--out dir] [--frames A:B] [--scale 0.5] [--device N] [--validation] [--denoise]
//               [--vram-limit GB] [--report-dir dir]
//   engine_core --bake-impostor in.glb --out dir [--grid 8] [--size 2048] [--roughness 0.8]
//   engine_core --normalize-glb in.gltf out.glb [--length m] [--max-tris 150000] [--rotate-y deg]
//   engine_core --encode-texture in.jpg out.ktx2 [--srgb|--linear] [--max 2048] [--swizzle arm2orm|gltf_mr]
//   engine_core --encode-hdri in.hdr out.ktx2 [--max 2048] [--range 64]
//   engine_core --bake-flipbook smoke|fire --out dir
//   engine_core --bake-storm-sky out.hdr
#include "AssetTools.hpp"
#include "ImpostorBaker.hpp"
#include "VramTracker.hpp"
#include "renderer.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

static void usage() {
    std::puts("usage: engine_core --scene render_scene.json [--root dir] [--shaders dir] [--out dir]\n"
              "                   [--frames A:B] [--scale s] [--device N] [--device-name substr] [--list-devices]\n"
              "                   [--validation] [--fail-on-validation-error] [--denoise]\n"
              "                   [--writer-threads N] [--readback-slots N] [--png-level 0..9]\n"
              "                   [--subframes N] [--shutter-angle DEG] [--fstop F] [--focal-dist M]\n"
              "                   [--vram-limit GB] [--max-tex-size N] [--profile NAME] [--report-dir dir]\n"
              "       engine_core --bake-impostor in.glb --out dir [--grid 8] [--size 2048] [--roughness 0.8]\n"
              "       engine_core --normalize-glb in.gltf out.glb [--length m] [--max-tris 150000] [--rotate-y deg]\n"
              "       engine_core --encode-texture in.jpg out.ktx2 [--srgb|--linear] [--max 2048] [--swizzle arm2orm]\n"
              "       engine_core --encode-hdri in.hdr out.ktx2 [--max 2048] [--range 64]\n"
              "       engine_core --fracture-mesh in.(obj|glb) out_dir [--pieces 28] [--style auto] [--seed 1] [--max-edge 1.2]");
}

static std::string resolveDefaultShaderDir(const char* argv0) {
    std::filesystem::path exeDir = std::filesystem::path(argv0).parent_path();
    std::filesystem::path direct = exeDir / "shaders";
    if (std::filesystem::exists(direct)) return direct.string();
    std::filesystem::path parent = exeDir.parent_path() / "shaders";
    if (std::filesystem::exists(parent)) return parent.string();
    return direct.string();
}

int main(int argc, char** argv) {
    std::string scenePath;
    RenderOptions opt;
    opt.shaderDir = resolveDefaultShaderDir(argv[0]);
    bool validation = false, failOnValidationError = false, listDevices = false;
    int device = -1;
    std::string deviceName;
    double vramLimitGB = 2.5;
    ImpostorBakeOptions bake;
    AssetToolOptions tool;
    bake.shaderDir = opt.shaderDir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--scene") scenePath = next();
        else if (a == "--root") opt.root = next();
        else if (a == "--shaders") opt.shaderDir = next();
        else if (a == "--out") opt.outDir = next();
        else if (a == "--scale") opt.scale = std::stof(next());
        else if (a == "--device") device = std::stoi(next());
        else if (a == "--device-name") deviceName = next();
        else if (a == "--list-devices") listDevices = true;
        else if (a == "--validation") validation = true;
        else if (a == "--fail-on-validation-error") failOnValidationError = true;
        else if (a == "--denoise") opt.denoise = true;
        else if (a == "--export-depth") opt.exportDepth = true;
        else if (a == "--writer-threads") opt.writerThreads = std::stoi(next());
        else if (a == "--readback-slots") opt.readbackSlots = std::stoi(next());
        else if (a == "--png-level") opt.pngLevel = std::stoi(next());
        else if (a == "--subframes") opt.subframes = std::stoi(next());
        else if (a == "--shutter-angle") opt.shutterAngle = std::stof(next());
        else if (a == "--fstop") opt.fStop = std::stof(next());
        else if (a == "--focal-dist") opt.focalDist = std::stof(next());
        else if (a == "--vram-limit") vramLimitGB = std::stod(next());
        else if (a == "--max-tex-size") opt.maxTexSize = (uint32_t)std::stoul(next());
        else if (a == "--profile") opt.profileName = next();
        else if (a == "--report-dir") opt.reportDir = next();
        else if (a == "--bake-impostor") bake.input = next();
        else if (a == "--bake-flipbook") {   // --bake-flipbook smoke|fire --out dir
            tool.mode = "bake-flipbook";
            tool.input = next();
        } else if (a == "--bake-storm-sky") {   // --bake-storm-sky out.hdr [--max 2048]
            tool.mode = "bake-storm-sky";
            tool.output = next();
        } else if (a == "--normalize-glb" || a == "--encode-texture" || a == "--encode-hdri" || a == "--fracture-mesh") {
            tool.mode = a.substr(2);
            tool.input = next();
            tool.output = next();
        } else if (a == "--pieces") tool.pieces = std::stoi(next());
        else if (a == "--style") tool.style = next();
        else if (a == "--seed") tool.seed = std::stoi(next());
        else if (a == "--max-edge") tool.maxEdge = std::stof(next());
        else if (a == "--length") tool.length = std::stof(next());
        else if (a == "--max-tris") tool.maxTris = std::stoi(next());
        else if (a == "--gun-decks") tool.gunDecks = std::stoi(next());
        else if (a == "--rotate-y") tool.rotateY = std::stof(next());
        else if (a == "--srgb") tool.srgb = true;
        else if (a == "--linear") tool.srgb = false;
        else if (a == "--max") tool.maxSize = std::stoi(next());
        else if (a == "--swizzle") tool.swizzle = next();
        else if (a == "--range") tool.range = std::stof(next());
        else if (a == "--grid") bake.grid = std::stoi(next());
        else if (a == "--size") bake.size = std::stoi(next());
        else if (a == "--roughness") bake.roughness = std::stof(next());
        else if (a == "--frames") {
            std::string r = next();
            auto c = r.find(':');
            opt.firstFrame = std::stoi(r.substr(0, c));
            opt.lastFrame = c == std::string::npos ? opt.firstFrame : std::stoi(r.substr(c + 1));
        } else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(); return 2; }
    }
    if (listDevices) {
        try {
            VkCore::listDevices();
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[engine] fatal: %s\n", e.what());
            return 1;
        }
    }
    VramTracker::get().setLimit(vramLimitGB * 1024.0 * 1024.0 * 1024.0);
    if (tool.mode == "bake-flipbook") tool.output = opt.outDir;
    if (!tool.mode.empty()) {
        try {
            return runAssetTool(tool);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[tools] fatal: %s\n", e.what());
            return 1;
        }
    }
    if (!bake.input.empty()) {
        if (opt.outDir.empty()) { usage(); return 2; }
        bake.outDir = opt.outDir;
        if (opt.shaderDir != bake.shaderDir) bake.shaderDir = opt.shaderDir;
        try {
            VkCore vk;
            vk.init(validation, device, deviceName);
            bakeImpostor(vk, bake);
            VramTracker::get().printSummary();
            uint64_t valErr = vk.validationErrors.load(std::memory_order_relaxed);
            vk.destroy();
            if (failOnValidationError && valErr > 0) {
                std::fprintf(stderr, "[engine] failing due to %llu Vulkan validation error(s)\n",
                             (unsigned long long)valErr);
                return 3;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[engine] fatal: %s\n", e.what());
            return 1;
        }
        return 0;
    }
    if (scenePath.empty()) { usage(); return 2; }
#ifndef ENGINE_WITH_OIDN
    if (opt.denoise) std::fprintf(stderr, "[engine] built without OpenImageDenoise; --denoise ignored\n");
#endif
    try {
        SceneDesc scene = loadScene(scenePath);
        std::printf("[engine] scene: %dx%d @ %d fps, %d frames, %zu shots\n", scene.width, scene.height, scene.fps,
                    scene.totalFrames, scene.shots.size());
        VkCore vk;
        vk.init(validation, device, deviceName, scene.rc.enabled && scene.rc.useHwRayQueryGi);
        {
            Renderer r(vk, scene, opt);
            r.renderAll();
        }
        uint64_t valErr = vk.validationErrors.load(std::memory_order_relaxed);
        uint64_t valWarn = vk.validationWarnings.load(std::memory_order_relaxed);
        vk.destroy();
        if (validation)
            std::printf("[vk] validation summary: %llu error(s), %llu warning(s)\n", (unsigned long long)valErr,
                        (unsigned long long)valWarn);
        if (failOnValidationError && valErr > 0) {
            std::fprintf(stderr, "[engine] failing due to %llu Vulkan validation error(s)\n", (unsigned long long)valErr);
            return 3;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[engine] fatal: %s\n", e.what());
        return 1;
    }
    return 0;
}
