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
              "                   [--frames A:B] [--scale s] [--device N] [--validation] [--denoise]\n"
              "                   [--vram-limit GB] [--report-dir dir]\n"
              "       engine_core --bake-impostor in.glb --out dir [--grid 8] [--size 2048] [--roughness 0.8]\n"
              "       engine_core --normalize-glb in.gltf out.glb [--length m] [--max-tris 150000] [--rotate-y deg]\n"
              "       engine_core --encode-texture in.jpg out.ktx2 [--srgb|--linear] [--max 2048] [--swizzle arm2orm]\n"
              "       engine_core --encode-hdri in.hdr out.ktx2 [--max 2048] [--range 64]");
}

int main(int argc, char** argv) {
    std::string scenePath;
    RenderOptions opt;
    opt.shaderDir = (std::filesystem::path(argv[0]).parent_path() / "shaders").string();
    bool validation = false;
    int device = -1;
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
        else if (a == "--validation") validation = true;
        else if (a == "--denoise") opt.denoise = true;
        else if (a == "--vram-limit") vramLimitGB = std::stod(next());
        else if (a == "--report-dir") opt.reportDir = next();
        else if (a == "--bake-impostor") bake.input = next();
        else if (a == "--bake-flipbook") {   // --bake-flipbook smoke|fire --out dir
            tool.mode = "bake-flipbook";
            tool.input = next();
        } else if (a == "--bake-storm-sky") {   // --bake-storm-sky out.hdr [--max 2048]
            tool.mode = "bake-storm-sky";
            tool.output = next();
        } else if (a == "--normalize-glb" || a == "--encode-texture" || a == "--encode-hdri") {
            tool.mode = a.substr(2);
            tool.input = next();
            tool.output = next();
        } else if (a == "--length") tool.length = std::stof(next());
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
            vk.init(validation, device);
            bakeImpostor(vk, bake);
            VramTracker::get().printSummary();
            vk.destroy();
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
        vk.init(validation, device);
        {
            Renderer r(vk, scene, opt);
            r.renderAll();
        }
        vk.destroy();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[engine] fatal: %s\n", e.what());
        return 1;
    }
    return 0;
}
