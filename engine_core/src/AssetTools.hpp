// Offline asset tools (overhaul Tasks 2 and 3), run through engine_core command-line modes:
//   --normalize-glb in.gltf out.glb [--length m] [--max-tris 150000] [--rotate-y deg]
//       flatten, rotate, center (x/z), scale to a target length, decimate past max-tris, tangents;
//       writes out.glb plus out.glb.json (materials with their source texture files, stats).
//   --encode-texture in.(png|jpg) out.ktx2 [--srgb|--linear] [--max 2048] [--swizzle arm2orm]
//       BC7 + KTX2 with a mip chain, longest side capped at --max (never above 2048).
//   --encode-hdri in.hdr out.ktx2 [--max 2048] [--range 64]
//       equirect HDR -> RGBM (rgb * a * range) in BC7 KTX2 with mips; decoded in the shader.
#pragma once
#include <string>

struct AssetToolOptions {
    std::string mode, input, output, swizzle;
    float length = 0.f, rotateY = 0.f, range = 64.f;
    int maxTris = 150000, maxSize = 2048;
    int gunDecks = 0;   // --gun-decks N: fit N broadside gun decks (ports, lids, cannon) to the hull
    bool srgb = true;
    // --fracture-mesh options
    int pieces = 28, seed = 1;
    std::string style = "auto";
    float maxEdge = 1.2f;
};

int runAssetTool(const AssetToolOptions& o);
