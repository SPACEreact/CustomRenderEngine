#include "renderer.hpp"

#include "GltfLoader.hpp"
#include "Ktx2Texture.hpp"
#include "VramTracker.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <stb_image.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

namespace fs = std::filesystem;

static constexpr int MAX_LIGHTS = 32;
static constexpr int MAX_VOLUMES = 12;
static constexpr int CSM_CASCADES = 4;
static constexpr int MAX_WAKES = 16;
static constexpr float CSM_MAX_DIST = 600.f, CSM_LAMBDA = 0.78f;
static constexpr VkFormat FMT_HDR = VK_FORMAT_R16G16B16A16_SFLOAT;
// lit colour, motion-blur and bloom targets: packed HDR float (half the memory of RGBA16F, no clamping before tonemap)
static constexpr VkFormat FMT_HDR_COLOR = VK_FORMAT_B10G11R11_UFLOAT_PACK32;

struct GfxMaterialPC {
    glm::vec4 tint;       // rgb = albedo tint, w = windSway (Tsushima Module 1 canopy wind sway)
    glm::vec4 emissive;   // rgb = emissive radiance, w = >0.5 faceSlot+1 | <-0.5 charShading | 0 standard PBR
    glm::vec4 pbrParams;  // x = roughnessScale, y = metallicScale, z = normalStrength, w = subsurface [0..1]
    glm::vec4 pomParams;  // x = pomScale, y = minLayers, z = maxLayers, w = reserved
    glm::vec4 procParams; // x = procId (0..3), y = scale, z = weathering, w = strength
};
static_assert(sizeof(GfxMaterialPC) == 80, "GfxMaterialPC must be 80 bytes");

struct FrameUBO {
    glm::mat4 viewProj, prevViewProj, invViewProj, lightViewProj;
    glm::vec4 camPos, sunDir, sunColor, skyZenith, skyHorizon, fogColor, fogParams, screen, oceanParams, oceanDeep,
        oceanSSS, mbParams;
    glm::ivec4 counts;
    glm::vec4 lightPos[MAX_LIGHTS];
    glm::vec4 lightColor[MAX_LIGHTS];
    glm::vec4 volA[MAX_VOLUMES], volB[MAX_VOLUMES], volC[MAX_VOLUMES], volD[MAX_VOLUMES], volE[MAX_VOLUMES];
    glm::vec4 hdriParams, rimDir, rimColor, keyDir;
    glm::mat4 csm[CSM_CASCADES];   // 4 cascaded shadow maps in 2x2 atlas
    glm::vec4 csmSplits;           // far distance of cascades 0..3 (w = max shadow distance)
    glm::vec4 csmParams;           // tiles per row (2), tile size (px), blend band (fraction), shadowSoftness
    glm::vec4 csmTexelWorld;       // exact world size of 1 shadow texel per cascade 0..3
    glm::vec4 wakeA[MAX_WAKES], wakeB[MAX_WAKES];
    glm::ivec4 wakeCount;
    glm::vec4 postParams;          // vignette, grain, bloom levels, bloomKnee
    glm::vec4 oceanWind;           // windDir.x, windDir.y, windSpeed, ssrStrength
    // Look Preset blocks (matching common.glsl bit-for-bit)
    glm::vec4 lookLight;           // contactShadowStrength, contactShadowLength, gtaoStrength, gtaoRadius
    glm::vec4 lookAtmo;            // mieG, mieIntensity, godRaysStrength, godRaysDensity
    glm::vec4 lookMat;             // microDetailStrength, microDetailScale, waterlineWetness, wetClearcoatStrength
    glm::vec4 lookMat2;            // specularAaStrength, subsurfaceStrength, haloStrength, autoExposureWeight
    glm::vec4 lookColorA;          // tonemapMode, lutStrength, temperature, tint
    glm::vec4 lookColorB;          // contrast, saturation, vibrance, halationStrength
    glm::vec4 lookLift;            // lift.rgb, chromaticAberration
    glm::vec4 lookGamma;           // gamma.rgb, sharpen
    glm::vec4 lookGain;            // gain.rgb, 0
    glm::vec4 lookShadowTint;      // shadowTint.rgb, 0
    glm::vec4 lookHighTint;        // highlightTint.rgb, 0
    // Module 1: offline sub-frame accumulation & temporal convergence (matching common.glsl bit-for-bit)
    glm::vec4 subframeParams;      // subIdx, subCount, dofApertureR (m), focalDist (m)
    glm::ivec4 sampleInfo;         // monotonic sampleIndex, 0, 0, 0
    // Module 3/6: SSGI + Vision3 Halation + Anamorphic Bloom
    glm::vec4 cinemaParams;        // ssgiStrength, halationThreshold, anamorphicBloom, 0
    // Tsushima Module 1/4/5: Global Wind Field & Stylized Atmosphere/Post (+64 B)
    glm::vec4 windParamsA;         // xyz = unit prevailing wind dir, w = base wind speed (m/s)
    glm::vec4 windParamsB;         // gustSpeed, gustFreq, gustStrength, foliageSwayScale
    glm::vec4 tsushimaStyle;       // renderStyle (0/1), painterlyStrength, godraySteps, fogMidDist
    glm::vec4 tsushimaFog;         // rgb = distantSilhouetteColor, w = distantSilhouetteStrength
    // Character Module 2: SDF Facial Emotion Engine (+256 B, matching common.glsl bit-for-bit)
    glm::vec4 faceParams[4][4];
    // Phase 2: 2.5D Far Parallax Matte Backdrop (+32 B, matching common.glsl bit-for-bit)
    glm::vec4 bgMatteParamsA;      // enabled (0/1), yawOffset (rad), pitchMin (rad), pitchMax (rad)
    glm::vec4 bgMatteParamsB;      // intensity, fogBlend, horizontalSpanRad, 0
    // Stage A: NeuralSpecOcean Coastal Shoreline & Bio-Optical Attenuation (+80 B, matching common.glsl bit-for-bit)
    glm::vec4 coastalParamsA;      // enabled (0/1), seaLevel (m), foamBoost, depthScale
    glm::vec4 coastalParamsB;      // minX (m), minZ (m), invSpanX (1/m), invSpanZ (1/m)
    glm::vec4 coastalAbsorption;   // rgb = Pope-Fry/Morel RGB absorption (m^-1), w = clarity
    glm::vec4 coastalScatter;      // rgb = shallow aquamarine-emerald scatter color, w = shoreSign (+1/-1)
    glm::vec4 coastalSeabed;       // rgb = sandy/rocky seabed base albedo, w = waveAmplitude
    glm::vec4 rcParamsA;           // x = rcEnabled, y = rcStrength, z = cascades, w = bounceFeedback
    glm::vec4 rcVolMin;            // xyz = world volume min, w = pcssEnabled (0/1)
    glm::vec4 rcVolMax;            // xyz = world volume max, w = paintMode (0=off, 1=gouache, 2=impasto)
    glm::vec4 froxelParams;        // x = froxelEnabled, y = maxDist (m), z = gridZ, w = nearPlane (m)
    glm::vec4 cloudParamsA;        // x = cloudsEnabled, y = coverage, z = baseAlt, w = topAlt
    glm::vec4 cloudParamsB;        // x = steps, y = density, z = silverLining, w = shadowStrength
};

struct InstanceGPU {
    glm::mat4 model, prevModel;
};

struct ParticleGPU {
    glm::vec4 pos, vel, rot, ang;
};

struct SparkGPU {
    glm::vec4 posLife;   // xyz = pos, w = remaining life
    glm::vec4 velStart;  // xyz = vel, w = startTime
    glm::vec4 prevTemp;  // xyz = prevPos, w = initTempK
    glm::vec4 meta;      // x = maxLife, y = width, z = seed, w = aliveFlag
};

struct MicroSplashBufGPU {
    uint32_t count = 0, pad0 = 0, pad1 = 0, pad2 = 0;
    glm::vec4 posRad[64];
    glm::vec4 velTime[64];
};

struct ShockwaveBufGPU {
    glm::uvec4 countPad{0u};
    glm::vec4 worldPosAge[8];
    glm::vec4 params[8];
};

static float halfToFloat(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; --e; }
            m &= 0x3ff;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) out = s | 0x7f800000u | (m << 13);
    else out = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static uint16_t floatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static void fullBarrier(VkCommandBuffer cb) {
    VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

static uint32_t groups(uint32_t n, uint32_t g) { return (n + g - 1) / g; }

static float halton(uint32_t index, uint32_t base) {
    float f = 1.f, r = 0.f;
    uint32_t i = index;
    while (i > 0u) {
        f /= (float)base;
        r += f * (float)(i % base);
        i /= base;
    }
    return r;
}

static glm::vec2 concentricDisk(float u1, float u2) {
    float a = 2.f * u1 - 1.f, b = 2.f * u2 - 1.f;
    if (a == 0.f && b == 0.f) return glm::vec2(0.f);
    float r, theta;
    if (std::fabs(a) > std::fabs(b)) {
        r = a;
        theta = 0.785398163f * (b / a);
    } else {
        r = b;
        theta = 1.570796327f - 0.785398163f * (a / b);
    }
    return glm::vec2(r * std::cos(theta), r * std::sin(theta));
}

// ======================================================================================= setup
Renderer::Renderer(VkCore& vk_, const SceneDesc& scene_, const RenderOptions& opt_) : vk(vk_), scene(scene_), opt(opt_) {
    W = std::max(64u, (uint32_t)std::lround(scene.width * opt.scale)) & ~1u;
    H = std::max(64u, (uint32_t)std::lround(scene.height * opt.scale)) & ~1u;
    for (auto& s : scene.shots) {
        if (s.ocean.enabled && oceanN == 256) oceanN = s.ocean.resolution;
        if (s.ocean.enabled && s.ocean.coastalShoreline) anyCoastal = true;
    }
    if (oceanN != 64 && oceanN != 128 && oceanN != 256 && oceanN != 512) oceanN = 256;
    createTargets();
    loadAssets();
    createPipelines();
    loadGeometryScaling();
    if (opt.denoise) oidn.init(W, H, false);
}

Renderer::~Renderer() {
    oidn.destroy();
    frameWriter.destroy(vk);
    vkDeviceWaitIdle(vk.device);
    vk.destroyFence(oceanFence);
    vk.destroyFence(simFence);
    vk.freeCommandBuffer(oceanCb);
    vk.freeCommandBuffer(simCb);
    for (ComputePass* p : {&gtao, &gtaoBlur, &volFog, &volumetricGodrays, &volFogBlur, &lighting, &volume, &ssgiPass,
                           &ssgiBlendPass, &ssrWater, &ssrBlend, &shockwavePass, &mbTile, &mbGather, &accumPass,
                           &postTsushima, &stylizedPaint, &bloomDown, &bloomBlur, &halationPass, &autoExposure,
                           &composite, &oceanSpectrum, &oceanFFT, &oceanFinalize, &coastalShallow, &debris,
                           &sparkSim})
        p->destroy(vk);
    volClouds.destroy(vk);
    froxels.destroy(vk);
    rc.destroy(vk);
    clusterCull.destroy(vk);
    for (VkPipeline p : {gbufferPipe, facePipe, oceanPipe, shadowPipe, shadowAlphaPipe, sparkPipe, impostorPipe,
                         impostorShadowPipe, meshletPipe})
        if (p) vkDestroyPipeline(vk.device, p, nullptr);
    vkDestroyPipelineLayout(vk.device, gfxLayout, nullptr);
    if (oceanPipeLayout) vkDestroyPipelineLayout(vk.device, oceanPipeLayout, nullptr);
    if (sparkPipeLayout) vkDestroyPipelineLayout(vk.device, sparkPipeLayout, nullptr);
    if (impostorLayout) vkDestroyPipelineLayout(vk.device, impostorLayout, nullptr);
    impostors.destroy(vk);
    ibl.destroy(vk);
    smoke.destroy(vk);
    grass.destroy(vk);
    foliage.destroy(vk);
    gsplat.destroy(vk);
    char25d.destroy(vk);
    pyChar2d.destroy(vk);
    destruction.destroy(vk);
    for (auto& h : heroes) {
        MeshletManager::destroy(vk, h.gpu);
        vk.destroyBuffer(h.plain.vbo);
        vk.destroyBuffer(h.plain.ibo);
        vk.destroyBuffer(h.drawsCamera);
        vk.destroyBuffer(h.drawsShadow);
    }
    vk.destroyBuffer(cullStats);
    if (atlasSampler) vkDestroySampler(vk.device, atlasSampler, nullptr);
    for (auto l : {frameLayout, materialLayout, oceanSetLayout, instanceLayout, gfxInstanceLayout, sparkSetLayout})
        if (l) vkDestroyDescriptorSetLayout(vk.device, l, nullptr);
    for (auto& [k, m] : meshes) { vk.destroyBuffer(m.vbo); vk.destroyBuffer(m.ibo); }
    for (auto& [k, vc] : vcacheMeshes) vc.destroy(vk);
    vk.destroyBuffer(oceanGrid.vbo);
    vk.destroyBuffer(oceanGrid.ibo);
    for (auto& [k, t] : textures) vk.destroyImage(t);
    for (Image* i : {&texWhite, &texFlatNormal, &texDefaultORM, &texMicroDetail, &volumeTex, &volumeDummy, &lutTex,
                     &terrainMap, &bgMatteTex, &gAlbedo, &gNormal, &gEmissive, &gMotion, &gDepth, &shadowMap,
                     &aoRaw, &aoTemp, &volFogA, &volFogB, &ssgiRT, &ssrRT,
                     &hdrA, &hdrB, &accumHdr, &halA, &halB, &tileMax, &ldr, &oceanDisp, &oceanNormal,
                     &oceanDispB, &oceanNormalB, &rippleTex, &coastalBathyTex, &coastalContactTex,
                     &swashState[0], &swashState[1]})
        vk.destroyImage(*i);
    for (auto& b : bloomMip) vk.destroyImage(b);
    for (Buffer* b : {&ubo, &instances, &exposureBuf, &particles, &microParticles, &microSplashBuf, &sparkBuf,
                      &shockwaveBuf, &hdrReadback, &depthReadback, &oceanH0, &oceanH0B, &oceanFields, &oceanReadback})
        vk.destroyBuffer(*b);
    for (VkSampler s : {linearRepeat, linearClamp, nearestClamp, shadowSampler}) vkDestroySampler(vk.device, s, nullptr);
}

void Renderer::createTargets() {
    const VkImageUsageFlags rt = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags st = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkExtent3D full{W, H, 1}, half{std::max(1u, W / 2), std::max(1u, H / 2), 1},
        quarter{std::max(1u, W / 4), std::max(1u, H / 4), 1};
    // Hardware sRGB target eliminates 8-bit linear banding in dark wood & shadows (alpha AO stays linear, 0 extra VRAM)
    gAlbedo = vk.createImage(full, VK_FORMAT_R8G8B8A8_SRGB, rt);
    gNormal = vk.createImage(full, FMT_HDR, rt);
    gEmissive = vk.createImage(full, FMT_HDR, rt);
    gMotion = vk.createImage(full, FMT_HDR, rt);
    gDepth = vk.createImage(full, VK_FORMAT_D32_SFLOAT,
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (opt.exportDepth) {
        depthReadback = vk.createBuffer((VkDeviceSize)W * H * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        BufferMem::HostReadback, "buffers");
    }
    uint32_t sm = (uint32_t)scene.shadowMapSize;
    shadowMap = vk.createImage({sm, sm, 1}, VK_FORMAT_D32_SFLOAT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    aoRaw = vk.createImage(half, VK_FORMAT_R8_UNORM, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    aoTemp = vk.createImage(half, VK_FORMAT_R8_UNORM, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    volFogA = vk.createImage(half, FMT_HDR, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    volFogB = vk.createImage(half, FMT_HDR, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    ssgiRT = vk.createImage(half, FMT_HDR, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    ssrRT = vk.createImage(half, FMT_HDR, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    hdrA = vk.createImage(full, FMT_HDR_COLOR, st | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    hdrB = vk.createImage(full, FMT_HDR_COLOR, st);
    accumHdr = vk.createImage(full, FMT_HDR, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    tileMax = vk.createImage({groups(W, 16), groups(H, 16), 1}, VK_FORMAT_R16G16_SFLOAT, st);
    for (int i = 0; i < BLOOM_LEVELS; ++i)
        bloomMip[i] = vk.createImage({std::max(1u, W >> (i + 1)), std::max(1u, H >> (i + 1)), 1}, FMT_HDR_COLOR, st);
    halA = vk.createImage(quarter, FMT_HDR_COLOR, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    halB = vk.createImage(quarter, FMT_HDR_COLOR, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    ldr = vk.createImage(full, VK_FORMAT_R8G8B8A8_UNORM, st);
    uint32_t N = (uint32_t)oceanN;
    oceanDisp = vk.createImage({N, N, 1}, FMT_HDR, st);
    oceanNormal = vk.createImage({N, N, 1}, FMT_HDR, st);
    oceanDispB = vk.createImage({N, N, 1}, FMT_HDR, st);
    oceanNormalB = vk.createImage({N, N, 1}, FMT_HDR, st);
    // Stage A opt-in coastal shoreline textures (512x256, +3.50 MB ONLY when coastal_shoreline=true; 0.00 MB when false!)
    if (anyCoastal) {
        coastalBathyTex = vk.createImage({512u, 256u, 1u}, FMT_HDR,
                                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                         VK_IMAGE_TYPE_2D, 1, "material_textures");
        coastalContactTex = vk.createImage({512u, 256u, 1u}, VK_FORMAT_R8G8B8A8_UNORM,
                                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                           VK_IMAGE_TYPE_2D, 1, "material_textures");
        swashState[0] = vk.createImage({512u, 256u, 1u}, FMT_HDR, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
        swashState[1] = vk.createImage({512u, 256u, 1u}, FMT_HDR, st, VK_IMAGE_TYPE_2D, 1, "render_targets");
    }

    // everything lives in GENERAL for the whole run (offline renderer: simplicity over micro-perf)
    VkCommandBuffer cb = vk.beginOneShot();
    std::vector<Image*> all = {&gAlbedo, &gNormal, &gEmissive, &gMotion, &gDepth, &shadowMap,
                               &aoRaw, &aoTemp, &volFogA, &volFogB, &ssgiRT, &ssrRT,
                               &hdrA, &hdrB, &accumHdr, &halA, &halB, &tileMax, &ldr,
                               &oceanDisp, &oceanNormal, &oceanDispB, &oceanNormalB};
    if (anyCoastal) {
        all.push_back(&swashState[0]);
        all.push_back(&swashState[1]);
    }
    for (auto& b : bloomMip) all.push_back(&b);
    for (Image* i : all)
        VkCore::imageBarrier(cb, i->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                             i->aspect);
    if (anyCoastal) {
        VkCore::imageBarrier(cb, coastalBathyTex.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
        VkCore::imageBarrier(cb, coastalContactTex.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    }
    VkClearColorValue zero{};
    VkClearColorValue one{{1.f, 1.f, 1.f, 1.f}};
    VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cb, oceanDisp.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vkCmdClearColorImage(cb, oceanNormal.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vkCmdClearColorImage(cb, oceanDispB.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vkCmdClearColorImage(cb, oceanNormalB.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    if (anyCoastal) {
        vkCmdClearColorImage(cb, swashState[0].image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
        vkCmdClearColorImage(cb, swashState[1].image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    }
    vkCmdClearColorImage(cb, aoRaw.image, VK_IMAGE_LAYOUT_GENERAL, &one, 1, &rng);
    vkCmdClearColorImage(cb, aoTemp.image, VK_IMAGE_LAYOUT_GENERAL, &one, 1, &rng);
    vkCmdClearColorImage(cb, volFogA.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vkCmdClearColorImage(cb, volFogB.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vkCmdClearColorImage(cb, ssgiRT.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vkCmdClearColorImage(cb, ssrRT.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vkCmdClearColorImage(cb, accumHdr.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vkCmdClearColorImage(cb, halA.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vkCmdClearColorImage(cb, halB.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    vk.endOneShot(cb);

    ubo = vk.createBuffer(sizeof(FrameUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    frameWriter.init(vk, W, H, opt.readbackSlots, opt.writerThreads, opt.pngLevel);
    oceanCb = vk.allocateCommandBuffer();
    oceanFence = vk.createFence(false);
    simCb = vk.allocateCommandBuffer();
    simFence = vk.createFence(false);
    if (opt.denoise)
        hdrReadback = vk.createBuffer((VkDeviceSize)W * H * 8,
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      BufferMem::HostReadback, "host_visible");
    oceanH0 = vk.createBuffer((VkDeviceSize)N * N * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    oceanH0B = vk.createBuffer((VkDeviceSize)N * N * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    oceanFields = vk.createBuffer((VkDeviceSize)N * N * 8 * 3, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    oceanReadback = vk.createBuffer((VkDeviceSize)N * N * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    BufferMem::HostReadback, "host_visible");

    // 256-bin histogram + adaptedMul = 1.0f SSBO for optional auto-exposure
    struct ExposureInit {
        uint32_t hist[256] = {};
        float adaptedMul = 1.f, targetMul = 1.f, pad0 = 0.f, pad1 = 0.f;
    } expInit{};
    exposureBuf = vk.createBuffer(sizeof(ExposureInit),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, "buffers");
    vk.upload(exposureBuf, &expInit, sizeof(expInit));

    const uint32_t maxChunks = destruction.maxChunkInstances(scene, opt.root);
    bool anyBlasts = false;
    size_t maxInst = 1, maxParticles = 1;
    for (auto& s : scene.shots) {
        if (s.debris.enabled || !s.fractureImpacts.empty() || !s.deformations.empty() || !s.volumes.empty())
            anyBlasts = true;
        size_t n = maxChunks;
        for (auto& d : s.draws) n += d.instances.size();
        if (s.debris.enabled) n += (size_t)s.debris.count;
        maxInst = std::max(maxInst, n);
        if (s.debris.enabled) maxParticles = std::max(maxParticles, (size_t)s.debris.count);
    }
    microDebrisCap = anyBlasts ? 6144u : 0u;
    sparkCap = anyBlasts ? 4096u : 0u;
    maxInst += microDebrisCap;
    heroInstanceBase = (uint32_t)maxInst;
    size_t heroInst = 0;
    for (auto& h : scene.heroMeshes) heroInst += h.instances.size();
    instances = vk.createBuffer((maxInst + heroInst) * sizeof(InstanceGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    destruction.initDeformBuffer(vk, (uint32_t)(maxInst + heroInst));
    particles = vk.createBuffer(maxParticles * sizeof(ParticleGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    microParticles = vk.createBuffer(std::max<size_t>(1, microDebrisCap) * sizeof(ParticleGPU),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, "buffers");
    microSplashBuf = vk.createBuffer(sizeof(MicroSplashBufGPU),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     BufferMem::HostReadback, "host_visible");
    std::memset(microSplashBuf.mapped, 0, sizeof(MicroSplashBufGPU));
    sparkBuf = vk.createBuffer(std::max<size_t>(1, sparkCap) * sizeof(SparkGPU),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, "buffers");
    shockwaveBuf = vk.createBuffer(sizeof(ShockwaveBufGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, "buffers");
    std::memset(shockwaveBuf.mapped, 0, sizeof(ShockwaveBufGPU));

    linearRepeat = vk.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, false, 16.f);
    linearClamp = vk.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    nearestClamp = vk.createSampler(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    shadowSampler = vk.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, true);

    auto solid = [&](uint8_t r, uint8_t g, uint8_t b, VkFormat f) {
        Image i = vk.createImage({1, 1, 1}, f, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        uint8_t px[4] = {r, g, b, 255};
        vk.uploadImage(i, px, 4, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        return i;
    };
    texWhite = solid(255, 255, 255, VK_FORMAT_R8G8B8A8_SRGB);
    texFlatNormal = solid(128, 128, 255, VK_FORMAT_R8G8B8A8_UNORM);
    // Neutral (1,1,1) ORM fallback: MaterialDesc roughnessScale/metallicScale carry exact defaults (0.784/0.0 when untextured)
    texDefaultORM = solid(255, 255, 255, VK_FORMAT_R8G8B8A8_UNORM);
    volumeDummy = vk.createImage({1, 1, 1}, VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 VK_IMAGE_TYPE_3D);
    uint8_t z = 0;
    vk.uploadImage(volumeDummy, &z, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    bakeMicroDetail();
    loadColorLut();
}

Image& Renderer::texture(const std::string& path, bool srgb, Image& fallback) {
    if (path.empty()) return fallback;
    std::string key = path + (srgb ? "#s" : "#l");
    auto it = textures.find(key);
    if (it != textures.end()) return it->second;
    fs::path p = fs::path(path).is_absolute() ? fs::path(path) : fs::path(opt.root) / path;
    if (p.extension() == ".ktx2") {   // BC7 KTX2 (colour space comes from the file's vkFormat)
        try {
            return textures[key] = uploadKtx2(vk, p.string(), "material_textures", opt.maxTexSize);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[engine] warning: %s, using default\n", e.what());
            return fallback;
        }
    }
    int w, h, c;
    stbi_uc* data = stbi_load(p.string().c_str(), &w, &h, &c, 4);
    if (!data) {
        std::fprintf(stderr, "[engine] warning: cannot load texture %s, using default\n", p.string().c_str());
        return fallback;
    }
    uint32_t mips = (uint32_t)std::floor(std::log2((double)std::max(w, h))) + 1;
    Image img = vk.createImage({(uint32_t)w, (uint32_t)h, 1}, srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                               VK_IMAGE_TYPE_2D, mips);
    vk.uploadImage(img, data, (size_t)w * h * 4, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    stbi_image_free(data);
    return textures[key] = img;
}

static GpuMesh uploadMesh(VkCore& vk, const MeshData& m) {
    GpuMesh g;
    g.vbo = vk.createBuffer(m.vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, false);
    g.ibo = vk.createBuffer(m.indices.size() * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, false);
    vk.upload(g.vbo, m.vertices.data(), m.vertices.size() * sizeof(Vertex));
    vk.upload(g.ibo, m.indices.data(), m.indices.size() * 4);
    g.indexCount = (uint32_t)m.indices.size();
    g.bmin = m.bmin;
    g.bmax = m.bmax;
    return g;
}

// Capillary ripples: tileable 512^2 normal map (sum of short periodic waves on an integer lattice), BC7 + mips.
void Renderer::bakeRipples() {
    const uint32_t N = 512;
    std::vector<float> h((size_t)N * N, 0.f);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> U(0.f, 1.f);
    struct Wave { int kx, ky; float amp, phase; };
    std::vector<Wave> waves;
    for (int i = 0; i < 96; ++i) {
        float ang = U(rng) * 6.2831853f, k = 6.f + std::pow(U(rng), 1.5f) * 58.f;   // cycles per tile
        int kx = (int)std::lround(std::cos(ang) * k), ky = (int)std::lround(std::sin(ang) * k);
        if (!kx && !ky) continue;
        waves.push_back({kx, ky, 1.f / std::sqrt((float)(kx * kx + ky * ky)), U(rng) * 6.2831853f});
    }
    for (uint32_t y = 0; y < N; ++y)
        for (uint32_t x = 0; x < N; ++x) {
            float s = 0.f, u = (float)x / N, v = (float)y / N;
            for (auto& w : waves) s += w.amp * std::sin(6.2831853f * (w.kx * u + w.ky * v) + w.phase);
            h[(size_t)y * N + x] = s;
        }
    RGBA8Level base;
    base.width = base.height = N;
    base.pixels.resize((size_t)N * N * 4);
    for (uint32_t y = 0; y < N; ++y)
        for (uint32_t x = 0; x < N; ++x) {
            auto H = [&](int xx, int yy) { return h[(size_t)((yy + N) % N) * N + (xx + N) % N]; };
            float dx = (H(x + 1, y) - H(x - 1, y)) * 0.5f, dy = (H(x, y + 1) - H(x, y - 1)) * 0.5f;
            glm::vec3 n = glm::normalize(glm::vec3(-dx * 2.f, 1.f, -dy * 2.f));
            uint8_t* p = &base.pixels[((size_t)y * N + x) * 4];
            p[0] = (uint8_t)std::lround((n.x * 0.5f + 0.5f) * 255.f);
            p[1] = (uint8_t)std::lround((n.y * 0.5f + 0.5f) * 255.f);
            p[2] = (uint8_t)std::lround((n.z * 0.5f + 0.5f) * 255.f);
            p[3] = 255;
        }
    std::vector<std::vector<uint8_t>> levels;
    RGBA8Level cur = base;
    for (;;) {
        levels.push_back(encodeBC7(cur, false));
        if (cur.width <= 4) break;
        RGBA8Level nx;
        nx.width = nx.height = cur.width / 2;
        nx.pixels.resize((size_t)nx.width * nx.height * 4);
        for (uint32_t y = 0; y < nx.height; ++y)
            for (uint32_t x = 0; x < nx.width; ++x)
                for (int c = 0; c < 4; ++c) {
                    int a = 0;
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx) a += cur.pixels[(((size_t)y * 2 + dy) * cur.width + x * 2 + dx) * 4 + c];
                    nx.pixels[((size_t)y * nx.width + x) * 4 + c] = (uint8_t)((a + 2) / 4);
                }
        cur = std::move(nx);
    }
    rippleTex = vk.createImage({N, N, 1}, VK_FORMAT_BC7_UNORM_BLOCK, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_TYPE_2D, (uint32_t)levels.size(), "material_textures");
    vk.uploadImageLevels(rippleTex, levels, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

// Shared tileable 256^2 micro-detail normal (RG, OpenGL +Y up) + roughness breakup (B) + grain (A), BC7 + mips (~85 KB VRAM).
void Renderer::bakeMicroDetail() {
    const uint32_t N = 256;
    std::vector<float> h((size_t)N * N, 0.f), g((size_t)N * N, 0.f);
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> U(0.f, 1.f);
    struct Wave { int kx, ky; float amp, ph; };
    std::vector<Wave> w1, w2;
    for (int i = 0; i < 80; ++i) {
        float ang = U(rng) * 6.2831853f, k = 3.f + std::pow(U(rng), 1.3f) * 32.f;
        int kx = (int)std::lround(std::cos(ang) * k), ky = (int)std::lround(std::sin(ang) * k);
        if (!kx && !ky) continue;
        float a = 1.f / std::pow((float)(kx * kx + ky * ky), 0.55f);
        w1.push_back({kx, ky, a, U(rng) * 6.2831853f});
        w2.push_back({kx, ky, a, U(rng) * 6.2831853f});
    }
    float hMin = 1e9f, hMax = -1e9f, gMin = 1e9f, gMax = -1e9f;
    for (uint32_t y = 0; y < N; ++y)
        for (uint32_t x = 0; x < N; ++x) {
            float u = (float)x / N, v = (float)y / N, s1 = 0.f, s2 = 0.f;
            for (auto& w : w1) s1 += w.amp * std::sin(6.2831853f * (w.kx * u + w.ky * v) + w.ph);
            for (auto& w : w2) s2 += w.amp * std::sin(6.2831853f * (w.kx * u + w.ky * v) + w.ph);
            h[(size_t)y * N + x] = s1;
            g[(size_t)y * N + x] = s2;
            hMin = std::min(hMin, s1); hMax = std::max(hMax, s1);
            gMin = std::min(gMin, s2); gMax = std::max(gMax, s2);
        }
    for (float& v : h) v = (v - hMin) / std::max(hMax - hMin, 1e-6f);
    for (float& v : g) v = (v - gMin) / std::max(gMax - gMin, 1e-6f);

    RGBA8Level base;
    base.width = base.height = N;
    base.pixels.resize((size_t)N * N * 4);
    for (uint32_t y = 0; y < N; ++y)
        for (uint32_t x = 0; x < N; ++x) {
            auto H = [&](int xx, int yy) { return h[(size_t)((yy + N) % N) * N + (xx + N) % N]; };
            float dx = (H((int)x + 1, (int)y) - H((int)x - 1, (int)y)) * 1.6f;
            float dy = (H((int)x, (int)y + 1) - H((int)x, (int)y - 1)) * 1.6f;
            // OpenGL tangent convention (+Y up in image): -dx, +dy
            glm::vec3 n = glm::normalize(glm::vec3(-dx, dy, 1.f));
            uint8_t* p = &base.pixels[((size_t)y * N + x) * 4];
            p[0] = (uint8_t)std::lround((n.x * 0.5f + 0.5f) * 255.f);
            p[1] = (uint8_t)std::lround((n.y * 0.5f + 0.5f) * 255.f);
            p[2] = (uint8_t)std::lround(std::clamp(g[(size_t)y * N + x], 0.f, 1.f) * 255.f);
            p[3] = (uint8_t)std::lround(std::clamp(h[(size_t)y * N + x], 0.f, 1.f) * 255.f);
        }
    std::vector<std::vector<uint8_t>> levels;
    RGBA8Level cur = base;
    for (;;) {
        levels.push_back(encodeBC7(cur, false));
        if (cur.width <= 4) break;
        RGBA8Level nx;
        nx.width = nx.height = cur.width / 2;
        nx.pixels.resize((size_t)nx.width * nx.height * 4);
        for (uint32_t y = 0; y < nx.height; ++y)
            for (uint32_t x = 0; x < nx.width; ++x)
                for (int c = 0; c < 4; ++c) {
                    int a = 0;
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            a += cur.pixels[(((size_t)y * 2 + dy) * cur.width + x * 2 + dx) * 4 + c];
                    nx.pixels[((size_t)y * nx.width + x) * 4 + c] = (uint8_t)((a + 2) / 4);
                }
        cur = std::move(nx);
    }
    texMicroDetail = vk.createImage({N, N, 1}, VK_FORMAT_BC7_UNORM_BLOCK,
                                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                    VK_IMAGE_TYPE_2D, (uint32_t)levels.size(), "material_textures");
    vk.uploadImageLevels(texMicroDetail, levels, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

// Loads optional 33^3 Adobe/Iridas .cube 3D LUT from LookDesc::lutPath, else uploads a 2^3 identity 3D LUT.
void Renderer::loadColorLut() {
    lutLoaded = false;
    uint32_t sz = 2;
    std::vector<uint16_t> data;
    if (!scene.look.lutPath.empty()) {
        fs::path p = fs::path(scene.look.lutPath).is_absolute() ? fs::path(scene.look.lutPath)
                                                                : fs::path(opt.root) / scene.look.lutPath;
        std::ifstream f(p);
        if (f) {
            std::string line;
            uint32_t cubeSz = 0;
            std::vector<glm::vec3> vals;
            while (std::getline(f, line)) {
                if (line.empty() || line[0] == '#') continue;
                if (line.rfind("LUT_3D_SIZE", 0) == 0) {
                    cubeSz = (uint32_t)std::strtoul(line.c_str() + 11, nullptr, 10);
                    if (cubeSz >= 2 && cubeSz <= 65) vals.reserve((size_t)cubeSz * cubeSz * cubeSz);
                    continue;
                }
                float r = 0.f, g = 0.f, b = 0.f;
                if (std::sscanf(line.c_str(), "%f %f %f", &r, &g, &b) == 3) vals.push_back({r, g, b});
            }
            if (cubeSz >= 2 && cubeSz <= 65 && vals.size() == (size_t)cubeSz * cubeSz * cubeSz) {
                sz = cubeSz;
                data.resize(vals.size() * 4);
                for (size_t i = 0; i < vals.size(); ++i) {
                    data[i * 4 + 0] = floatToHalf(vals[i].r);
                    data[i * 4 + 1] = floatToHalf(vals[i].g);
                    data[i * 4 + 2] = floatToHalf(vals[i].b);
                    data[i * 4 + 3] = floatToHalf(1.f);
                }
                lutLoaded = true;
                std::printf("[engine] color LUT: %s (%u^3)\n", p.string().c_str(), sz);
            } else {
                std::fprintf(stderr, "[engine] warning: invalid .cube LUT %s (using identity)\n", p.string().c_str());
            }
        } else {
            std::fprintf(stderr, "[engine] warning: cannot open LUT %s (using identity)\n", p.string().c_str());
        }
    }
    if (!lutLoaded) {
        sz = 2;
        data.resize(8 * 4);
        for (uint32_t b = 0; b < 2; ++b)
            for (uint32_t g = 0; g < 2; ++g)
                for (uint32_t r = 0; r < 2; ++r) {
                    size_t i = ((size_t)b * 4 + g * 2 + r) * 4;
                    data[i + 0] = floatToHalf((float)r);
                    data[i + 1] = floatToHalf((float)g);
                    data[i + 2] = floatToHalf((float)b);
                    data[i + 3] = floatToHalf(1.f);
                }
    }
    lutTex = vk.createImage({sz, sz, sz}, VK_FORMAT_R16G16B16A16_SFLOAT,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_TYPE_3D, 1, "material_textures");
    vk.uploadImage(lutTex, data.data(), data.size() * sizeof(uint16_t), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void Renderer::loadTerrainMap() {
    terrainParams = glm::vec4(scene.terrainMap.center.x, scene.terrainMap.center.y,
                              std::max(scene.terrainMap.size, 1.f), 0.f);
    if (!scene.terrainMap.path.empty()) {
        fs::path p = fs::path(scene.terrainMap.path).is_absolute() ? fs::path(scene.terrainMap.path)
                                                                   : fs::path(opt.root) / scene.terrainMap.path;
        std::ifstream f(p, std::ios::binary);
        struct HmapHeader {
            char magic[4];
            uint32_t w, h;
            float size, cx, cz, minY, maxY;
        };
        static_assert(sizeof(HmapHeader) == 32, "HmapHeader must be 32 bytes");
        HmapHeader hdr{};
        if (f && f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) && std::memcmp(hdr.magic, "HMAP", 4) == 0 &&
            hdr.w >= 2 && hdr.w <= 4096 && hdr.h >= 2 && hdr.h <= 4096) {
            const size_t bytes = (size_t)hdr.w * hdr.h * 4;
            std::vector<uint8_t> raw(bytes);
            if (f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)bytes)) {
                terrainMap = vk.createImage({hdr.w, hdr.h, 1}, VK_FORMAT_R16G16_SFLOAT,
                                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                            VK_IMAGE_TYPE_2D, 1, "material_textures");
                vk.uploadImage(terrainMap, raw.data(), bytes, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                terrainParams = glm::vec4(hdr.cx, hdr.cz, std::max(hdr.size, 1.f), 1.f);
                if (anyCoastal) {
                    terrainW = hdr.w;
                    terrainH = hdr.h;
                    terrainHeights.resize((size_t)hdr.w * hdr.h);
                    const auto* h16 = reinterpret_cast<const uint16_t*>(raw.data());
                    for (size_t i = 0; i < terrainHeights.size(); ++i) terrainHeights[i] = halfToFloat(h16[i * 2]);
                }
                std::printf("[engine] terrain heightmap: %s (%ux%u RG16F, %.0fm, y=[%.1f..%.1f], %.2f MB)\n",
                            p.string().c_str(), hdr.w, hdr.h, hdr.size, hdr.minY, hdr.maxY,
                            (double)bytes / 1048576.0);
                return;
            }
        }
        std::fprintf(stderr, "[engine] warning: failed to load terrain heightmap %s (using flat fallback)\n",
                     p.string().c_str());
    }
    uint16_t dummy[2] = {floatToHalf(0.f), floatToHalf(1.f)};
    terrainMap = vk.createImage({1, 1, 1}, VK_FORMAT_R16G16_SFLOAT,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_TYPE_2D, 1, "material_textures");
    vk.uploadImage(terrainMap, dummy, sizeof(dummy), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void Renderer::loadBgMatte() {
    bgMatteLoaded = false;
    if (!scene.bgMatte.path.empty()) {
        fs::path p = fs::path(scene.bgMatte.path).is_absolute() ? fs::path(scene.bgMatte.path)
                                                                : fs::path(opt.root) / scene.bgMatte.path;
        if (p.extension() == ".ktx2") {
            try {
                bgMatteTex = uploadKtx2(vk, p.string(), "material_textures", opt.maxTexSize);
                bgMatteLoaded = true;
                std::printf("[engine] bg_matte: %s (%ux%u, ktx2)\n", p.string().c_str(), bgMatteTex.extent.width,
                            bgMatteTex.extent.height);
                return;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[engine] warning: failed to load bg_matte %s (%s)\n", p.string().c_str(), e.what());
            }
        } else {
            int w = 0, h = 0, c = 0;
            stbi_uc* data = stbi_load(p.string().c_str(), &w, &h, &c, 4);
            if (data && w > 0 && h > 0) {
                bgMatteTex = vk.createImage({(uint32_t)w, (uint32_t)h, 1}, VK_FORMAT_R8G8B8A8_SRGB,
                                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                            VK_IMAGE_TYPE_2D, 1, "material_textures");
                vk.uploadImage(bgMatteTex, data, (size_t)w * h * 4, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                stbi_image_free(data);
                bgMatteLoaded = true;
                std::printf("[engine] bg_matte: %s (%dx%d, srgb)\n", p.string().c_str(), w, h);
                return;
            }
            if (data) stbi_image_free(data);
            std::fprintf(stderr, "[engine] warning: cannot load bg_matte %s (using sky fallback)\n", p.string().c_str());
        }
    }
    uint8_t zeroPx[4] = {0, 0, 0, 255};
    bgMatteTex = vk.createImage({1, 1, 1}, VK_FORMAT_R8G8B8A8_SRGB,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_TYPE_2D, 1, "material_textures");
    vk.uploadImage(bgMatteTex, zeroPx, sizeof(zeroPx), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void Renderer::loadAssets() {
    // Track which meshes are animated by an offline .vcache so we retain their CPU base vertices briefly
    std::map<std::string, bool> needsCpuMesh;
    for (const auto& sh : scene.shots)
        for (const auto& d : sh.draws)
            if (!d.vcache.empty()) needsCpuMesh[d.mesh] = true;
    std::map<std::string, std::pair<MeshData, std::vector<VcachePart>>> cpuMeshes;

    // Only assets referenced by the manifest are loaded: the script decides the GPU budget.
    for (auto& [name, path] : scene.meshes) {
        fs::path p = fs::path(path).is_absolute() ? fs::path(path) : fs::path(opt.root) / path;
        auto ext = p.extension().string();
        if (ext == ".glb" || ext == ".gltf") {
            GltfModel model = loadGltf(p.string(), false);
            MeshData merged;
            std::vector<MeshPart> parts;
            std::vector<VcachePart> vcParts;
            for (auto& prim : model.primitives) {   // primitives in material order -> one draw range each
                MeshPart part{(uint32_t)merged.indices.size(), (uint32_t)prim.mesh.indices.size()};
                uint32_t base = (uint32_t)merged.vertices.size();
                merged.vertices.insert(merged.vertices.end(), prim.mesh.vertices.begin(), prim.mesh.vertices.end());
                for (uint32_t i : prim.mesh.indices) merged.indices.push_back(base + i);
                merged.bmin = glm::min(merged.bmin, prim.mesh.bmin);
                merged.bmax = glm::max(merged.bmax, prim.mesh.bmax);
                parts.push_back(part);
                vcParts.push_back({part.firstIndex, part.indexCount});
            }
            meshes[name] = uploadMesh(vk, merged);
            meshes[name].parts = parts;
            if (needsCpuMesh.count(name)) cpuMeshes[name] = {std::move(merged), std::move(vcParts)};
            std::printf("[engine] mesh %-14s %7u tris  (glb, %zu parts)\n", name.c_str(), meshes[name].indexCount / 3,
                        parts.size());
        } else {
            MeshData obj = loadObj(p.string());
            meshes[name] = uploadMesh(vk, obj);
            if (needsCpuMesh.count(name)) cpuMeshes[name] = {std::move(obj), {}};
            std::printf("[engine] mesh %-14s %7u tris\n", name.c_str(), meshes[name].indexCount / 3);
        }
    }
    // Load offline VCAC vertex caches (Character Rig / NeDO / Verlet cloth)
    for (const auto& sh : scene.shots) {
        for (const auto& d : sh.draws) {
            if (d.vcache.empty()) continue;
            const std::string key = d.mesh + "|" + d.vcache;
            if (vcacheMeshes.count(key)) continue;
            auto ci = cpuMeshes.find(d.mesh);
            if (ci == cpuMeshes.end()) {
                std::fprintf(stderr, "[vcache] warning: base mesh '%s' not found for %s\n", d.mesh.c_str(),
                             d.vcache.c_str());
                continue;
            }
            fs::path vp = fs::path(d.vcache).is_absolute() ? fs::path(d.vcache) : fs::path(opt.root) / d.vcache;
            VertexCacheMesh vc;
            if (vc.load(vk, vp.string(), ci->second.first, ci->second.second)) {
                vcacheMeshes[key] = std::move(vc);
            }
        }
    }
    int grid = 384;
    float extent = 1400.f;
    for (auto& s : scene.shots)
        if (s.ocean.enabled) { grid = s.ocean.grid; extent = s.ocean.extent; break; }
    oceanGrid = uploadMesh(vk, makeGrid(grid, extent));
    std::string hdri;
    if (!scene.hdri.empty()) hdri = (fs::path(scene.hdri).is_absolute() ? fs::path(scene.hdri) : fs::path(opt.root) / scene.hdri).string();
    ibl.init(vk, hdri, scene.hdriRange, 0.f, opt.shaderDir);   // per-shot rotation is applied at lookup
    destruction.loadFracturedAssets(vk, scene, opt.root);
    loadTerrainMap();
    loadBgMatte();
}

VkPipeline Renderer::createGraphicsPipeline(const std::string& vsName, const std::string& fsName, bool depthOnly,
                                            int vertexMode, VkPipelineLayout layoutOverride) {
    VkShaderModule vs = vk.loadShader(opt.shaderDir + "/" + vsName);
    VkShaderModule fsm = fsName.empty() ? VK_NULL_HANDLE : vk.loadShader(opt.shaderDir + "/" + fsName);
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fsm, "main"}};
    VkVertexInputBindingDescription bind{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[4] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
        {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, tangent)}};
    VkVertexInputAttributeDescription posUvAttrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = vertexMode ? 1 : 0;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = vertexMode == 3 ? 2 : (vertexMode == 2 ? 4 : (vertexMode == 1 ? 1 : 0));
    vi.pVertexAttributeDescriptions = vertexMode == 3 ? posUvAttrs : attrs;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.f;
    if (depthOnly) {
        rs.depthBiasEnable = VK_TRUE;
        rs.depthBiasConstantFactor = 1.5f;
        rs.depthBiasSlopeFactor = 2.0f;
    }
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState cba[4]{};
    for (auto& c : cba) c.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = depthOnly ? 0 : 4;
    cb.pAttachments = cba;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;
    VkFormat colorFormats[4] = {gAlbedo.format, gNormal.format, gEmissive.format, gMotion.format};
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = depthOnly ? 0 : 4;
    ri.pColorAttachmentFormats = colorFormats;
    ri.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pi.pNext = &ri;
    pi.stageCount = fsm ? 2 : 1;
    pi.pStages = stages;
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &ds;
    pi.pColorBlendState = &cb;
    pi.pDynamicState = &dy;
    pi.layout = layoutOverride ? layoutOverride : gfxLayout;
    VkPipeline p;
    VK_CHECK(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &pi, nullptr, &p));
    vkDestroyShaderModule(vk.device, vs, nullptr);
    if (fsm) vkDestroyShaderModule(vk.device, fsm, nullptr);
    return p;
}

void Renderer::createPipelines() {
    auto layout = [&](std::vector<VkDescriptorType> types, VkShaderStageFlags stages) {
        std::vector<VkDescriptorSetLayoutBinding> b(types.size());
        for (size_t i = 0; i < types.size(); ++i) b[i] = {(uint32_t)i, types[i], 1, stages, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = (uint32_t)b.size();
        li.pBindings = b.data();
        VkDescriptorSetLayout l;
        VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &li, nullptr, &l));
        return l;
    };
    const auto VF = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               UB = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    {   // frameLayout (set 0): binding 0 = Frame UBO (VF), binding 1 = texMicroDetail (FRAGMENT)
        VkDescriptorSetLayoutBinding fb[2] = {
            {0, UB, 1, VF, nullptr},
            {1, CIS, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 2;
        li.pBindings = fb;
        VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &li, nullptr, &frameLayout));
    }
    materialLayout = layout({CIS, CIS, CIS}, VF);
    // Module 5 + Stage A: 8-binding oceanSetLayout (dispA, normalA, dispB, normalB, rippleTex, bathy, contact, swash)
    oceanSetLayout = layout({CIS, CIS, CIS, CIS, CIS, CIS, CIS, CIS}, VF);
    instanceLayout = layout({SB}, VK_SHADER_STAGE_VERTEX_BIT);            // 1-binding: impostorLayout
    gfxInstanceLayout = layout({SB, SB}, VK_SHADER_STAGE_VERTEX_BIT);     // 2-binding: instances + deformBuffer
    VkDescriptorSetLayout sets[3] = {frameLayout, materialLayout, gfxInstanceLayout};
    VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(GfxMaterialPC)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 3;
    pli.pSetLayouts = sets;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pr;
    VK_CHECK(vkCreatePipelineLayout(vk.device, &pli, nullptr, &gfxLayout));
    {
        VkDescriptorSetLayout oSets[2] = {frameLayout, oceanSetLayout};
        VkPipelineLayoutCreateInfo opli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        opli.setLayoutCount = 2;
        opli.pSetLayouts = oSets;
        VK_CHECK(vkCreatePipelineLayout(vk.device, &opli, nullptr, &oceanPipeLayout));
    }
    gbufferPipe = createGraphicsPipeline("gbuffer.vert.spv", "gbuffer.frag.spv", false, 2);
    facePipe = createGraphicsPipeline("gbuffer.vert.spv", "face_sdf.frag.spv", false, 2);
    oceanPipe = createGraphicsPipeline("ocean.vert.spv", "ocean.frag.spv", false, 1, oceanPipeLayout);
    shadowPipe = createGraphicsPipeline("shadow.vert.spv", "", true, 1);
    shadowAlphaPipe = createGraphicsPipeline("shadow_alpha.vert.spv", "shadow_alpha.frag.spv", true, 3);

    auto alloc = [&](VkDescriptorSetLayout l) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = vk.descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &l;
        VkDescriptorSet s;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &s));
        return s;
    };
    const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, G = VK_IMAGE_LAYOUT_GENERAL;
    frameSet = alloc(frameLayout);
    writeDescriptors(vk, frameSet, {{UB, 0, 0, {}, ubo.buffer}, {CIS, texMicroDetail.view, linearRepeat, RO}});
    instanceSet = alloc(gfxInstanceLayout);
    writeDescriptors(vk, instanceSet, {{SB, 0, 0, {}, instances.buffer}, {SB, 0, 0, {}, destruction.deformVkBuffer()}});
    for (auto& [name, m] : scene.materials) {
        VkDescriptorSet s = alloc(materialLayout);
        writeDescriptors(vk, s, {{CIS, texture(m.albedo, true, texWhite).view, linearRepeat, RO},
                                 {CIS, texture(m.normal, false, texFlatNormal).view, linearRepeat, RO},
                                 {CIS, texture(m.orm, false, texDefaultORM).view, linearRepeat, RO}});
        materialSets[name] = s;
    }
    bakeRipples();
    for (int s = 0; s < 2; ++s) {
        oceanSet[s] = alloc(oceanSetLayout);
        VkImageView bathyV = anyCoastal ? coastalBathyTex.view : texFlatNormal.view;
        VkImageView contV = anyCoastal ? coastalContactTex.view : texFlatNormal.view;
        VkImageView swashV = anyCoastal ? swashState[s].view : oceanDisp.view;
        writeDescriptors(vk, oceanSet[s], {{CIS, oceanDisp.view, linearRepeat, G},
                                           {CIS, oceanNormal.view, linearRepeat, G},
                                           {CIS, oceanDispB.view, linearRepeat, G},
                                           {CIS, oceanNormalB.view, linearRepeat, G},
                                           {CIS, rippleTex.view, linearRepeat, RO},
                                           {CIS, bathyV, linearClamp, RO},
                                           {CIS, contV, linearClamp, RO},
                                           {CIS, swashV, linearClamp, G}});
    }

    const std::string d = opt.shaderDir + "/";
    // Half-res GTAO + 2-pass separable bilateral blur
    gtao.create(vk, d + "gtao.comp.spv", {UB, CIS, CIS, CIS, SI});
    gtao.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, gDepth.view, nearestClamp}, {CIS, gNormal.view, nearestClamp},
                     {CIS, gMotion.view, nearestClamp}, {SI, aoRaw.view}});
    gtaoBlur.create(vk, d + "gtao_blur.comp.spv", {UB, CIS, CIS, CIS, SI}, 16);
    gtaoBlur.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, aoRaw.view, linearClamp}, {CIS, gDepth.view, nearestClamp},
                         {CIS, gNormal.view, nearestClamp}, {SI, aoTemp.view}});
    gtaoBlur.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, aoTemp.view, linearClamp}, {CIS, gDepth.view, nearestClamp},
                         {CIS, gNormal.view, nearestClamp}, {SI, aoRaw.view}});
    // Half-res volumetric CSM god rays (legacy 24-step & Tsushima 32..64-step wind-advected shafts) + bilateral blur
    volFog.create(vk, d + "vol_fog.comp.spv", {UB, CIS, CIS, SI});
    volFog.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, gDepth.view, nearestClamp}, {CIS, shadowMap.view, shadowSampler},
                       {SI, volFogA.view}});
    volumetricGodrays.create(vk, d + "volumetric_godrays.comp.spv", {UB, CIS, CIS, SI});
    volumetricGodrays.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, gDepth.view, nearestClamp},
                                  {CIS, shadowMap.view, shadowSampler}, {SI, volFogA.view}});
    volFogBlur.create(vk, d + "vol_fog_blur.comp.spv", {UB, CIS, SI}, 16);
    volFogBlur.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, volFogA.view, linearClamp}, {SI, volFogB.view}});
    volFogBlur.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, volFogB.view, linearClamp}, {SI, volFogA.view}});

    // Volumetric Clouds (SunshineClouds2), 3D Froxel Volumetric Grid, and Radiance Cascades GI
    {
        VolumetricClouds::InitInfo vci{};
        vci.desc = &scene.clouds;
        vci.width = W;
        vci.height = H;
        vci.uboBuffer = ubo.buffer;
        vci.gDepthView = gDepth.view;
        vci.nearestClamp = nearestClamp;
        vci.linearClamp = linearClamp;
        vci.linearRepeat = linearRepeat;
        vci.shaderDir = opt.shaderDir;
        volClouds.init(vk, vci);

        FroxelFog::InitInfo fxi{};
        fxi.desc = &scene.froxel;
        fxi.uboBuffer = ubo.buffer;
        fxi.shadowView = shadowMap.view;
        fxi.shadowSampler = shadowSampler;
        fxi.cloudShadowView = volClouds.shadowView();
        fxi.linearClamp = linearClamp;
        fxi.shaderDir = opt.shaderDir;
        froxels.init(vk, fxi);

        RadianceCascades::InitInfo rci{};
        rci.desc = &scene.rc;
        rci.width = W;
        rci.height = H;
        rci.uboBuffer = ubo.buffer;
        rci.gAlbedoView = gAlbedo.view;
        rci.gNormalView = gNormal.view;
        rci.gEmissiveView = gEmissive.view;
        rci.gDepthView = gDepth.view;
        rci.aoView = aoRaw.view;
        rci.hdrView = hdrA.view;
        rci.shadowView = shadowMap.view;
        rci.shadowSampler = shadowSampler;
        rci.terrainView = terrainMap.view;
        rci.cloudShadowView = volClouds.shadowView();
        rci.envIrradView = ibl.irradiance.img.view;
        rci.cubeSampler = ibl.cubeSampler;
        rci.linearClamp = linearClamp;
        rci.nearestClamp = nearestClamp;
        rci.terrainParams = terrainParams;
        rci.shaderDir = opt.shaderDir;
        rc.init(vk, rci);
    }

    // Deferred PBR lighting (IBL cleanly in SHADER_READ_ONLY_OPTIMAL + blurred GTAO, volFog/Froxels, 4K PCSS, Clouds)
    lighting.create(vk, d + "lighting.comp.spv",
                    {UB, CIS, CIS, CIS, CIS, CIS, CIS, SI, CIS, CIS, CIS, CIS, CIS, CIS, CIS, CIS, CIS, CIS, CIS});
    lighting.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, gAlbedo.view, nearestClamp}, {CIS, gNormal.view, nearestClamp},
                         {CIS, gEmissive.view, nearestClamp}, {CIS, gMotion.view, nearestClamp},
                         {CIS, gDepth.view, nearestClamp}, {CIS, shadowMap.view, shadowSampler}, {SI, hdrA.view},
                         {CIS, ibl.hdri.view, ibl.hdriSampler, RO}, {CIS, ibl.irradiance.img.view, ibl.cubeSampler, RO},
                         {CIS, ibl.prefiltered.img.view, ibl.cubeSampler, RO}, {CIS, ibl.brdfLut.view, ibl.lutSampler, RO},
                         {CIS, aoRaw.view, linearClamp}, {CIS, volFogA.view, linearClamp},
                         {CIS, bgMatteTex.view, linearClamp, RO}, {CIS, shadowMap.view, nearestClamp},
                         {CIS, froxels.integratedView(), linearClamp}, {CIS, volClouds.shadowView(), linearClamp},
                         {CIS, volClouds.colorView(), linearClamp}});
    volume.create(vk, d + "volume.comp.spv", {UB, CIS, CIS, SI, CIS, CIS});
    volume.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, volumeDummy.view, linearClamp, RO},
                       {CIS, gDepth.view, nearestClamp}, {SI, hdrA.view},
                       {CIS, ibl.irradiance.img.view, ibl.cubeSampler, RO},
                       {CIS, shadowMap.view, shadowSampler}});
    // Module 3: Half-res 1-bounce stochastic SSGI + full-res cross-bilateral blend (post-Smoke, pre-SSR/Accum)
    ssgiPass.create(vk, d + "ssgi.comp.spv", {UB, CIS, CIS, CIS, CIS, CIS, SI});
    ssgiPass.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrA.view, linearClamp}, {CIS, gDepth.view, nearestClamp},
                         {CIS, gNormal.view, nearestClamp}, {CIS, gAlbedo.view, nearestClamp},
                         {CIS, gMotion.view, nearestClamp}, {SI, ssgiRT.view}});
    ssgiBlendPass.create(vk, d + "ssgi_blend.comp.spv", {UB, CIS, CIS, CIS, CIS, CIS, CIS, SI});
    ssgiBlendPass.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, ssgiRT.view, linearClamp},
                              {CIS, gAlbedo.view, nearestClamp}, {CIS, gNormal.view, nearestClamp},
                              {CIS, gEmissive.view, nearestClamp}, {CIS, gMotion.view, nearestClamp},
                              {CIS, gDepth.view, nearestClamp}, {SI, hdrA.view}});
    // Screen-space water & wet clearcoat reflections (after Lighting + Volume + Smoke + SSGI)
    ssrWater.create(vk, d + "ssr_water.comp.spv", {UB, CIS, CIS, CIS, CIS, SI});
    ssrWater.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrA.view, linearClamp}, {CIS, gDepth.view, nearestClamp},
                         {CIS, gNormal.view, nearestClamp}, {CIS, gMotion.view, nearestClamp}, {SI, ssrRT.view}});
    ssrBlend.create(vk, d + "ssr_blend.comp.spv", {UB, CIS, CIS, CIS, CIS, SI});
    ssrBlend.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, ssrRT.view, linearClamp}, {CIS, gNormal.view, nearestClamp},
                         {CIS, gMotion.view, nearestClamp}, {CIS, gDepth.view, nearestClamp}, {SI, hdrA.view}});
    mbTile.create(vk, d + "mb_tile.comp.spv", {UB, CIS, SI});
    mbTile.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, gMotion.view, nearestClamp}, {SI, tileMax.view}});
    mbGather.create(vk, d + "mb_gather.comp.spv", {UB, CIS, CIS, CIS, CIS, SI});
    mbGather.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrA.view, linearClamp}, {CIS, gMotion.view, nearestClamp},
                         {CIS, gDepth.view, nearestClamp}, {CIS, tileMax.view, nearestClamp}, {SI, hdrB.view}});
    // Module 1/6: Welford FP16 running-mean sub-frame accumulator (set 0: hdrA -> accumHdr -> hdrB;
    // set 1: hdrB -> accumHdr copy for N==1 dynamic OIDN denoising without descriptor aliasing)
    accumPass.create(vk, d + "accum.comp.spv", {UB, CIS, SI, SI}, 16);
    accumPass.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrA.view, nearestClamp}, {SI, accumHdr.view},
                          {SI, hdrB.view}});
    accumPass.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrB.view, nearestClamp}, {SI, accumHdr.view},
                          {SI, hdrA.view}});
    // Tsushima Module 5: Subtle silhouette-protected painterly Kuwahara pass (hdrB -> hdrA -> hdrB on isFinal)
    postTsushima.create(vk, d + "post_tsushima.comp.spv", {UB, CIS, CIS, CIS, SI});
    postTsushima.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrB.view, nearestClamp}, {CIS, gDepth.view, nearestClamp},
                             {CIS, gNormal.view, nearestClamp}, {SI, hdrA.view}});
    // SeloSlav Stylized Paint Post-Process (subtle_gouache / impasto_oil toggle on isFinal, +0 MB VRAM)
    stylizedPaint.create(vk, d + "stylized_paint.comp.spv", {UB, CIS, CIS, CIS, SI});
    stylizedPaint.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrB.view, nearestClamp},
                              {CIS, gDepth.view, nearestClamp}, {CIS, gNormal.view, nearestClamp}, {SI, hdrA.view}});
    // 13-tap Karis anti-firefly bloom down chain + 9-tap tent up chain (with anamorphic horizontal stretch)
    bloomDown.create(vk, d + "kawase_down.comp.spv", {UB, CIS, SI}, 16);
    for (int i = 0; i < BLOOM_LEVELS; ++i)
        bloomDown.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, i == 0 ? hdrB.view : bloomMip[i - 1].view, linearClamp},
                              {SI, bloomMip[i].view}});
    bloomBlur.create(vk, d + "kawase_up.comp.spv", {UB, CIS, SI});
    for (int i = 0; i < BLOOM_LEVELS - 1; ++i)
        bloomBlur.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, bloomMip[i + 1].view, linearClamp}, {SI, bloomMip[i].view}});
    // Module 6: Quarter-res Kodak Vision3 red-orange optical halation (extract -> H blur -> V blur)
    halationPass.create(vk, d + "halation.comp.spv", {UB, CIS, SI}, 16);
    halationPass.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrB.view, linearClamp}, {SI, halA.view}});
    halationPass.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, halA.view, linearClamp}, {SI, halB.view}});
    halationPass.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, halB.view, linearClamp}, {SI, halA.view}});
    // Optional 256-bin histogram auto-exposure
    autoExposure.create(vk, d + "auto_exposure.comp.spv", {UB, CIS, SB}, 16);
    autoExposure.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrB.view, nearestClamp}, {SB, 0, 0, {}, exposureBuf.buffer}});
    // AgX / ACES + Vision3 halation + float color grading + optional 3D LUT + post-sRGB grain + IGN dither
    composite.create(vk, d + "composite.comp.spv", {UB, CIS, CIS, SI, CIS, SB, CIS});
    composite.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrB.view, linearClamp}, {CIS, bloomMip[0].view, linearClamp},
                          {SI, ldr.view}, {CIS, lutTex.view, linearClamp, RO}, {SB, 0, 0, {}, exposureBuf.buffer},
                          {CIS, halA.view, linearClamp}});
    oceanSpectrum.create(vk, d + "ocean_spectrum.comp.spv", {SB, SB}, 16);
    oceanSpectrum.addSet(vk, {{SB, 0, 0, {}, oceanH0.buffer}, {SB, 0, 0, {}, oceanFields.buffer}});
    oceanSpectrum.addSet(vk, {{SB, 0, 0, {}, oceanH0B.buffer}, {SB, 0, 0, {}, oceanFields.buffer}});
    oceanFFT.create(vk, d + "ocean_fft.comp.spv", {SB}, 16);
    oceanFFT.addSet(vk, {{SB, 0, 0, {}, oceanFields.buffer}});
    oceanFinalize.create(vk, d + "ocean_finalize.comp.spv", {SB, SI, SI}, 24);
    oceanFinalize.addSet(vk, {{SB, 0, 0, {}, oceanFields.buffer}, {SI, oceanDisp.view}, {SI, oceanNormal.view}});
    oceanFinalize.addSet(vk, {{SB, 0, 0, {}, oceanFields.buffer}, {SI, oceanDispB.view}, {SI, oceanNormalB.view}});
    if (anyCoastal) {
        coastalShallow.create(vk, d + "coastal_shallow_water.comp.spv", {UB, CIS, CIS, CIS, SI}, 32);
        coastalShallow.addSet(vk, {{UB, 0, 0, {}, ubo.buffer},
                                   {CIS, coastalBathyTex.view, linearClamp, RO},
                                   {CIS, coastalContactTex.view, linearClamp, RO},
                                   {CIS, swashState[0].view, linearClamp, G},
                                   {SI, swashState[1].view}});
        coastalShallow.addSet(vk, {{UB, 0, 0, {}, ubo.buffer},
                                   {CIS, coastalBathyTex.view, linearClamp, RO},
                                   {CIS, coastalContactTex.view, linearClamp, RO},
                                   {CIS, swashState[1].view, linearClamp, G},
                                   {SI, swashState[0].view}});
    }
    // Module 4: Tier-2 GPU micro-debris compute sim (6,144 splinters/gravel + atomic water-crossing splashes)
    debris.create(vk, d + "debris.comp.spv", {SB, SB, CIS, SB}, 48);
    debris.addSet(vk, {{SB, 0, 0, {}, microParticles.buffer}, {SB, 0, 0, {}, instances.buffer},
                       {CIS, oceanDisp.view, linearRepeat, G}, {SB, 0, 0, {}, microSplashBuf.buffer}});
    // Module 4: Tier-3 HDR sparks compute sim + depth-tested additive graphics pass into hdrA
    sparkSim.create(vk, d + "spark_sim.comp.spv", {SB, CIS}, 32);
    sparkSim.addSet(vk, {{SB, 0, 0, {}, sparkBuf.buffer}, {CIS, oceanDisp.view, linearRepeat, G}});
    sparkSetLayout = layout({SB}, VK_SHADER_STAGE_VERTEX_BIT);
    sparkSet = alloc(sparkSetLayout);
    writeDescriptors(vk, sparkSet, {{SB, 0, 0, {}, sparkBuf.buffer}});
    {
        VkDescriptorSetLayout sSets[2] = {frameLayout, sparkSetLayout};
        VkPipelineLayoutCreateInfo spli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        spli.setLayoutCount = 2;
        spli.pSetLayouts = sSets;
        VK_CHECK(vkCreatePipelineLayout(vk.device, &spli, nullptr, &sparkPipeLayout));
        VkShaderModule svs = vk.loadShader(d + "spark.vert.spv"), sfs = vk.loadShader(d + "spark.frag.spv");
        VkPipelineShaderStageCreateInfo ss[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, svs, "main"},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, sfs, "main"}};
        VkPipelineVertexInputStateCreateInfo svi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo sia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        sia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo svp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        svp.viewportCount = svp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo srs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        srs.polygonMode = VK_POLYGON_MODE_FILL;
        srs.cullMode = VK_CULL_MODE_NONE;
        srs.lineWidth = 1.f;
        VkPipelineMultisampleStateCreateInfo sms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        sms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo sdss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        sdss.depthTestEnable = VK_TRUE;
        sdss.depthWriteEnable = VK_FALSE;
        sdss.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState scba{};
        scba.blendEnable = VK_TRUE;
        scba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        scba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        scba.colorBlendOp = VK_BLEND_OP_ADD;
        scba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        scba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        scba.alphaBlendOp = VK_BLEND_OP_ADD;
        scba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo scbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        scbs.attachmentCount = 1;
        scbs.pAttachments = &scba;
        VkDynamicState sdyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo sdy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        sdy.dynamicStateCount = 2;
        sdy.pDynamicStates = sdyn;
        VkFormat sfmt = hdrA.format;
        VkPipelineRenderingCreateInfo sri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        sri.colorAttachmentCount = 1;
        sri.pColorAttachmentFormats = &sfmt;
        sri.depthAttachmentFormat = gDepth.format;
        VkGraphicsPipelineCreateInfo spi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        spi.pNext = &sri;
        spi.stageCount = 2;
        spi.pStages = ss;
        spi.pVertexInputState = &svi;
        spi.pInputAssemblyState = &sia;
        spi.pViewportState = &svp;
        spi.pRasterizationState = &srs;
        spi.pMultisampleState = &sms;
        spi.pDepthStencilState = &sdss;
        spi.pColorBlendState = &scbs;
        spi.pDynamicState = &sdy;
        spi.layout = sparkPipeLayout;
        VK_CHECK(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &spi, nullptr, &sparkPipe));
        vkDestroyShaderModule(vk.device, svs, nullptr);
        vkDestroyShaderModule(vk.device, sfs, nullptr);
    }
    // Module 4: 6-frame refractive supersonic shockwave pass (hdrA -> hdrB scratch, 0 MB extra RT)
    shockwavePass.create(vk, d + "shockwave.comp.spv", {UB, CIS, CIS, SI, SB});
    shockwavePass.addSet(vk, {{UB, 0, 0, {}, ubo.buffer}, {CIS, hdrA.view, linearClamp},
                              {CIS, gDepth.view, nearestClamp}, {SI, hdrB.view},
                              {SB, 0, 0, {}, shockwaveBuf.buffer}});
    smoke.init(vk, opt.root, scene.flipbooks, opt.shaderDir,
               {&gDepth, &hdrA, &ibl.irradiance.img, &shadowMap, nearestClamp, linearClamp, ibl.cubeSampler, shadowSampler,
                ubo.buffer, frameLayout, frameSet, W, H});
    {
        VkFormat gFormats[4] = {gAlbedo.format, gNormal.format, gEmissive.format, gMotion.format};
        GrassRenderer::InitInfo gi{};
        gi.desc = &scene.grass;
        gi.gbufferFormats = gFormats;
        gi.depthFormat = gDepth.format;
        gi.frameLayout = frameLayout;
        gi.frameSet = frameSet;
        gi.uboBuffer = ubo.buffer;
        gi.terrainView = terrainMap.view;
        gi.linearClamp = linearClamp;
        gi.terrainParams = terrainParams;
        gi.shaderDir = opt.shaderDir;
        grass.init(vk, gi);

        FoliageParticles::InitInfo fi{};
        fi.desc = &scene.foliageParticles;
        fi.hdrFormat = hdrA.format;
        fi.depthFormat = gDepth.format;
        fi.frameLayout = frameLayout;
        fi.frameSet = frameSet;
        fi.uboBuffer = ubo.buffer;
        fi.terrainView = terrainMap.view;
        fi.linearClamp = linearClamp;
        fi.shadowView = shadowMap.view;
        fi.shadowSampler = shadowSampler;
        fi.irradianceView = ibl.irradiance.img.view;
        fi.cubeSampler = ibl.cubeSampler;
        fi.gDepthView = gDepth.view;
        fi.gNormalView = gNormal.view;
        fi.froxelView = froxels.integratedView();
        fi.nearestClamp = nearestClamp;
        fi.terrainParams = terrainParams;
        fi.shaderDir = opt.shaderDir;
        foliage.init(vk, fi);

        if (scene.gaussianSplat.enabled) {
            GaussianSplatDesc gsDesc = scene.gaussianSplat;
            if (opt.profileName == "local_4gb") {
                gsDesc.maxSplats = std::min(gsDesc.maxSplats, 350000);
                gsDesc.maxShDegree = std::min(gsDesc.maxShDegree, 1);
            } else if (opt.profileName == "local_overdrive") {
                gsDesc.maxSplats = std::min(gsDesc.maxSplats, 750000);
                gsDesc.maxShDegree = std::min(gsDesc.maxShDegree, 1);
            }
            GaussianSplatRenderer::InitInfo gsi{};
            gsi.desc = &gsDesc;
            gsi.root = opt.root;
            gsi.shaderDir = opt.shaderDir;
            gsi.hdrFormat = hdrA.format;
            gsi.depthFormat = gDepth.format;
            gsi.frameLayout = frameLayout;
            gsi.frameSet = frameSet;
            gsi.uboBuffer = ubo.buffer;
            gsi.froxelView = froxels.integratedView();
            gsi.linearClamp = linearClamp;
            gsplat.init(vk, gsi);
        }
        if (scene.character25d.enabled) {
            Character25DRenderer::InitInfo c25{};
            c25.desc = &scene.character25d;
            c25.root = opt.root;
            c25.shaderDir = opt.shaderDir;
            c25.maxTexSize = std::min(opt.maxTexSize, 2048u);
            c25.gbufferFormats = gFormats;
            c25.hdrFormat = hdrA.format;
            c25.depthFormat = gDepth.format;
            c25.frameLayout = frameLayout;
            c25.frameSet = frameSet;
            c25.shadowView = shadowMap.view;
            c25.shadowSampler = shadowSampler;
            c25.froxelView = froxels.integratedView();
            c25.volFogView = volFogA.view;
            c25.iblIrradView = ibl.irradiance.img.view;
            c25.iblCubeSampler = ibl.cubeSampler;
            c25.linearClamp = linearClamp;
            char25d.init(vk, c25);
        }
        bool anyPyChar2d = scene.pyChar2d.enabled;
        for (const auto& sh : scene.shots) {
            if (sh.pyChar2dOverride.enabled) anyPyChar2d = true;
        }
        if (anyPyChar2d) {
            PyChar2DRenderer::InitInfo p2d{};
            p2d.scene = &scene;
            p2d.root = opt.root;
            p2d.shaderDir = opt.shaderDir;
            p2d.maxTexSize = std::min(opt.maxTexSize, 2048u);
            p2d.gbufferFormats = gFormats;
            p2d.hdrFormat = hdrA.format;
            p2d.depthFormat = gDepth.format;
            p2d.frameLayout = frameLayout;
            p2d.frameSet = frameSet;
            p2d.shadowView = shadowMap.view;
            p2d.shadowSampler = shadowSampler;
            p2d.froxelView = froxels.integratedView();
            p2d.volFogView = volFogA.view;
            p2d.iblIrradView = ibl.irradiance.img.view;
            p2d.iblCubeSampler = ibl.cubeSampler;
            p2d.gDepthView = gDepth.view;
            p2d.linearClamp = linearClamp;
            p2d.nearestClamp = nearestClamp;
            pyChar2d.init(vk, p2d);
        }
    }
}

// ============================================================================ geometry scaling
void Renderer::loadGeometryScaling() {
    const auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const std::string d = opt.shaderDir + "/";
    if (!scene.impostors.empty()) {
        VkDescriptorSetLayout sets[3] = {frameLayout, materialLayout, instanceLayout};
        VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ImpostorPC)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 3;
        pli.pSetLayouts = sets;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pr;
        VK_CHECK(vkCreatePipelineLayout(vk.device, &pli, nullptr, &impostorLayout));
        impostorPipe = createGraphicsPipeline("octahedral_impostor.vert.spv", "octahedral_impostor.frag.spv", false, 0, impostorLayout);
        impostorShadowPipe =
            createGraphicsPipeline("octahedral_impostor.vert.spv", "octahedral_impostor_shadow.frag.spv", true, 0, impostorLayout);
        atlasSampler = vk.createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false, 16.f);
        impostors.load(vk, scene.impostors, opt.root, materialLayout, instanceLayout, atlasSampler);
    }
    if (scene.heroMeshes.empty()) return;
    meshletPipe = createGraphicsPipeline("meshlet.vert.spv", "gbuffer.frag.spv", false, 2);
    cullStats = vk.createBuffer(64 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                BufferMem::HostReadback, "host_visible");
    clusterCull.create(vk, d + "cluster_cull.comp.spv", {SB, SB, SB, SB, SB}, 128);
    auto* inst = (InstanceGPU*)instances.mapped;
    uint32_t base = heroInstanceBase;
    heroes.reserve(scene.heroMeshes.size());
    for (const HeroMeshDesc& hd : scene.heroMeshes) {
        HeroRuntime h;
        h.desc = &hd;
        h.instanceBase = base;
        h.instanceCount = (uint32_t)hd.instances.size();
        for (uint32_t i = 0; i < h.instanceCount; ++i) inst[base + i] = {hd.instances[i], hd.instances[i]};
        base += h.instanceCount;
        fs::path glb = fs::path(hd.glb).is_absolute() ? fs::path(hd.glb) : fs::path(opt.root) / hd.glb;
        std::string cache = hd.meshletCache.empty() ? "" :
            (fs::path(hd.meshletCache).is_absolute() ? fs::path(hd.meshletCache) : fs::path(opt.root) / hd.meshletCache).string();
        MeshletMesh mm;
        MeshData plain;
        h.meshlet = MeshletManager::loadOrBuild(glb.string(), cache, mm, plain);
        if (h.meshlet) {
            h.gpu = MeshletManager::upload(vk, std::move(mm));
            size_t slots = (size_t)h.gpu.slots * h.instanceCount;
            const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
            h.drawsCamera = vk.createBuffer(slots * sizeof(VkDrawIndexedIndirectCommand), u, false, "meshlet_indirect");
            h.drawsShadow = vk.createBuffer(slots * sizeof(VkDrawIndexedIndirectCommand), u, false, "meshlet_indirect");
            h.cullSetCamera = clusterCull.sets.size();
            clusterCull.addSet(vk, {{SB, 0, 0, {}, h.gpu.meshlets.buffer}, {SB, 0, 0, {}, h.gpu.tiers.buffer},
                                    {SB, 0, 0, {}, instances.buffer}, {SB, 0, 0, {}, h.drawsCamera.buffer},
                                    {SB, 0, 0, {}, cullStats.buffer}});
            h.cullSetShadow = clusterCull.sets.size();
            clusterCull.addSet(vk, {{SB, 0, 0, {}, h.gpu.meshlets.buffer}, {SB, 0, 0, {}, h.gpu.tiers.buffer},
                                    {SB, 0, 0, {}, instances.buffer}, {SB, 0, 0, {}, h.drawsShadow.buffer},
                                    {SB, 0, 0, {}, cullStats.buffer}});
            std::printf("[engine] hero %-14s meshlet LOD: %zu source tris, %zu meshlets, %u slots x %u instances\n",
                        hd.id.c_str(), h.gpu.cpu.sourceTriangles, h.gpu.cpu.meshlets.size(), h.gpu.slots, h.instanceCount);
        } else {
            h.plain = uploadMesh(vk, plain);
            std::printf("[engine] hero %-14s %u tris (<= %zu): plain mesh path\n", hd.id.c_str(), h.plain.indexCount / 3,
                        MESHLET_MIN_TRIANGLES);
        }
        heroes.push_back(std::move(h));
    }
}

void Renderer::writeReports() {
    fs::path dir = opt.reportDir.empty() ? fs::path(opt.outDir).parent_path() : fs::path(opt.reportDir);
    fs::create_directories(dir);
    VramTracker::get().printSummary();
    const double avgMs = totalFrameSamples ? (totalFrameMs / (double)totalFrameSamples) : 0.0;
    const double rcMs = rc.readLastPassMs(vk);
    VramTracker::get().writeReport((dir / "vram_report.json").string(), vk.props.deviceName, vk.enabledExtensions,
                                   vk.validationErrors.load(std::memory_order_relaxed),
                                   vk.validationWarnings.load(std::memory_order_relaxed),
                                   &vk.caps, avgMs, rcMs, opt.profileName);
    destruction.writeStats(dir.string());
    if (heroes.empty() && impostors.empty()) return;
    std::ofstream f(dir / "cull_stats.json");
    f << "{\n  \"tiers\": " << MESHLET_TIERS << ",\n  \"heroes\": [";
    for (size_t i = 0; i < heroes.size(); ++i) {
        const HeroRuntime& h = heroes[i];
        f << (i ? ", " : "") << "{\"id\": \"" << h.desc->id << "\", \"meshlet\": " << (h.meshlet ? "true" : "false");
        if (h.meshlet) {
            f << ", \"source_triangles\": " << h.gpu.cpu.sourceTriangles << ", \"meshlets\": " << h.gpu.cpu.meshlets.size()
              << ", \"tier_triangles\": [";
            for (size_t t = 0; t < h.gpu.cpu.tiers.size(); ++t) f << (t ? ", " : "") << h.gpu.cpu.tiers[t].triangles;
            f << "], \"tier_meshlets\": [";
            for (size_t t = 0; t < h.gpu.cpu.tiers.size(); ++t) f << (t ? ", " : "") << h.gpu.cpu.tiers[t].meshletCount;
            f << "], \"tier_error\": [";
            for (size_t t = 0; t < h.gpu.cpu.tiers.size(); ++t) f << (t ? ", " : "") << h.gpu.cpu.tiers[t].error;
            f << "]";
        }
        f << "}";
    }
    f << "],\n  \"impostor_instances\": " << impostors.totalInstances() << ",\n  \"frames\": [\n";
    for (size_t i = 0; i < stats.size(); ++i) {
        const FrameCullStats& s = stats[i];
        auto arr = [&](const uint32_t* a) {
            std::string o = "[";
            for (uint32_t t = 0; t < MESHLET_TIERS; ++t) o += (t ? ", " : "") + std::to_string(a[t]);
            return o + "]";
        };
        f << "    {\"frame\": " << s.frame << ", \"meshlets_per_tier\": " << arr(s.meshlets) << ", \"triangles_per_tier\": "
          << arr(s.triangles) << ", \"shadow_meshlets_per_tier\": " << arr(s.shadowMeshlets)
          << ", \"impostors_drawn\": " << s.impostorsVisible << ", \"impostors_total\": " << s.impostorsTotal
          << ", \"ms\": " << (int)s.ms << "}" << (i + 1 < stats.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

// ===================================================================================== per shot
void Renderer::initOcean(const OceanDesc& o) {
    const int N = oceanN;
    // Module 5: Dual-cascade band-split Phillips spectrum:
    //   Cascade A = 120m rolling storm swells (k <= kCut), read back to CPU for physical 4-point hull buoyancy
    //   Cascade B = 18m sharp wind ripples (k > kCut), incommensurate ratio 6.67 -> zero tiling (+2.0 MB VRAM)
    oceanPatchA = (o.patchSize > 10.f) ? std::min(o.patchSize, 120.f) : 120.f;
    oceanPatchB = 18.f;
    const float kCut = 0.55f;   // ~11.4m wavelength crossover between swell and wind-chop cascades

    auto buildCascade = [&](Buffer& dst, float patchSize, float amplitude, uint32_t seed, bool highBand) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> g(0.f, 1.f);
        const float L = std::max(o.windSpeed * o.windSpeed / 9.81f, 2.f);
        const float l = highBand ? 0.018f : (L * 0.0008f);
        std::vector<glm::vec2> h0((size_t)N * N);
        double var = 0.0;
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                glm::vec2 k = 6.2831853f * glm::vec2(x - N / 2, y - N / 2) / patchSize;
                float kl = glm::length(k);
                float P = 0.f;
                if (kl > 1e-6f) {
                    float kd = glm::dot(k / kl, o.windDir);
                    P = std::exp(-1.f / (kl * L * kl * L)) / (kl * kl * kl * kl) * kd * kd * std::exp(-kl * kl * l * l);
                    if (kd < 0.f) P *= highBand ? 0.14f : 0.07f;   // waves mostly travel with the wind
                    float u = kl / kCut;
                    float u4 = u * u * u * u;
                    float band = highBand ? (1.f - std::exp(-u4 * 0.85f)) : std::exp(-u4 * 0.65f);
                    P *= band;
                }
                glm::vec2 h = glm::vec2(g(rng), g(rng)) * std::sqrt(std::max(P, 0.f) * 0.5f);
                h0[(size_t)y * N + x] = h;
                var += glm::dot(h, h);
            }
        float scale = (float)(amplitude * 0.40 / std::sqrt(std::max(2.0 * var, 1e-20)));
        std::vector<glm::vec4> packed((size_t)N * N);
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                glm::vec2 a = h0[(size_t)y * N + x] * scale;
                int mx = (N - x) % N, my = (N - y) % N;
                glm::vec2 b = h0[(size_t)my * N + mx] * scale;
                packed[(size_t)y * N + x] = glm::vec4(a, b.x, -b.y);
            }
        vk.upload(dst, packed.data(), packed.size() * sizeof(glm::vec4));
    };

    buildCascade(oceanH0, oceanPatchA, o.amplitude, (uint32_t)o.seed, false);
    buildCascade(oceanH0B, oceanPatchB, o.amplitude * 0.15f, (uint32_t)o.seed + 7919u, true);
}

void Renderer::initDebris(const DebrisDesc& d, uint32_t offset) {
    std::mt19937 rng((uint32_t)d.seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<ParticleGPU> p;
    p.reserve((size_t)d.count);
    for (const DebrisEmitter& e : d.emitters)
        for (int n = 0; n < e.count; ++n) {
            ParticleGPU q;
            glm::vec3 dir = glm::normalize(glm::vec3(u(rng) * 2 - 1, u(rng) * 0.9f + 0.25f, u(rng) * 2 - 1));
            float sc = d.scale * (0.35f + std::pow(u(rng), 3.f) * 2.2f);
            if (d.explode) {
                q.pos = glm::vec4(e.origin + glm::vec3(u(rng) - 0.5f, u(rng), u(rng) - 0.5f) * 3.f, sc);
                q.vel = glm::vec4(dir * e.speed * (0.25f + u(rng) * 0.9f) / std::sqrt(sc), e.startTime + u(rng) * 0.08f);
            } else {
                float a = u(rng) * 6.2831853f, r = 6.f + std::sqrt(u(rng)) * d.spread;
                q.pos = glm::vec4(e.origin.x + std::cos(a) * r, -0.2f, e.origin.z + std::sin(a) * r, sc * 1.4f);
                q.vel = glm::vec4(0, 0, 0, e.startTime);
            }
            glm::vec3 ax = glm::normalize(glm::vec3(u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f) + 1e-4f);
            float ang = u(rng) * 6.28f;
            q.rot = glm::vec4(ax * std::sin(ang * 0.5f), std::cos(ang * 0.5f));
            q.ang = glm::vec4(glm::normalize(glm::vec3(u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f) + 1e-4f) *
                                  (d.explode ? 4.f + u(rng) * 10.f : 0.3f),
                              u(rng));
            p.push_back(q);
        }
    vk.upload(particles, p.data(), p.size() * sizeof(ParticleGPU));
    std::memset((char*)instances.mapped + offset * sizeof(InstanceGPU), 0, (size_t)d.count * sizeof(InstanceGPU));
}

void Renderer::loadVolume(const std::string& name) {
    if (name == loadedVolume) return;
    auto it = scene.volumes.find(name);
    if (it == scene.volumes.end()) return;
    fs::path p = fs::path(it->second).is_absolute() ? fs::path(it->second) : fs::path(opt.root) / it->second;
    int nx, ny, nz;
    std::vector<float> data = loadVol(p.string(), nx, ny, nz);
    std::vector<uint8_t> bytes(data.size());
    float mx = 1e-6f;
    for (float v : data) mx = std::max(mx, v);
    for (size_t i = 0; i < data.size(); ++i) bytes[i] = (uint8_t)std::lround(glm::clamp(data[i] / mx, 0.f, 1.f) * 255.f);
    vk.destroyImage(volumeTex);
    volumeTex = vk.createImage({(uint32_t)nx, (uint32_t)ny, (uint32_t)nz}, VK_FORMAT_R8_UNORM,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_TYPE_3D);
    vk.uploadImage(volumeTex, bytes.data(), bytes.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    writeDescriptors(vk, volume.sets[0], {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 0, 0, {}, ubo.buffer},
                                          {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, volumeTex.view, linearClamp,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                          {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, gDepth.view, nearestClamp},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, hdrA.view},
                                          {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ibl.irradiance.img.view,
                                           ibl.cubeSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                          {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, shadowMap.view, shadowSampler}});
    loadedVolume = name;
    std::printf("[engine] volume %s %dx%dx%d\n", name.c_str(), nx, ny, nz);
}

void Renderer::setupShot(const ShotDesc& shot, std::vector<DrawRuntime>& draws, uint32_t& debrisOffset) {
    draws.clear();
    uint32_t off = 0;
    auto* inst = (InstanceGPU*)instances.mapped;
    for (auto& d : shot.draws) {
        if (!meshes.count(d.mesh)) {
            std::fprintf(stderr, "[engine] warning: mesh '%s' not in manifest, skipped\n", d.mesh.c_str());
            continue;
        }
        DrawRuntime r{&d, off, d.instances, d.instances, std::vector<BuoyancyState>(d.instances.size())};
        for (size_t i = 0; i < d.instances.size(); ++i) inst[off + i] = {d.instances[i], d.instances[i]};
        off += (uint32_t)d.instances.size();
        draws.push_back(std::move(r));
    }
    std::vector<DeformableDrawRef> defRefs;
    defRefs.reserve(draws.size());
    for (const auto& r : draws)
        if (r.desc->deformGroup >= 0) defRefs.push_back({r.firstInstance, (uint32_t)r.base.size(), r.desc->deformGroup});
    glm::vec3 debLo(-0.5f), debHi(0.5f);
    if (shot.debris.enabled && meshes.count(shot.debris.mesh)) {
        debLo = meshes.at(shot.debris.mesh).bmin;
        debHi = meshes.at(shot.debris.mesh).bmax;
    }
    auto staticHulls = hullColliders(draws, 0.f);
    off = destruction.setupDestructibles(shot, defRefs, off, physics, &inst[0].model, staticHulls, debLo, debHi);
    debrisOffset = off;
    if (shot.ocean.enabled) initOcean(shot.ocean);
    if (shot.debris.enabled) {
        initDebris(shot.debris, off);   // zeroes the debris instance range
        if (!destruction.hasActiveShotDestructibles()) physics.reset(shot.debris, debLo, debHi, staticHulls.size());
    }
    uint32_t mOff = debrisOffset + (shot.debris.enabled ? (uint32_t)shot.debris.count : 0u);
    initMicroAndSparks(shot, mOff);
    camSpring.reset(shotBlasts.size());
    for (auto& v : shot.volumes)
        if (v.kind == 0 && !v.grid.empty()) { loadVolume(v.grid); break; }

    // Per-shot decoupled simulation clocks (shot-local for deterministic multi-worker rendering)
    shotSimTime = 0.f;
    shotOceanTime = (float)shot.startFrame / (float)scene.fps;
    shotIblReady = false;

    // Seed FrameUBO wind & Tsushima style fields BEFORE prewarm/pre-roll so FoliageParticles compute sees exact wind
    // on both frame 0 and --workers 2 pre-roll frames (when outputFrame == false skips the full UBO write).
    if (ubo.mapped) {
        auto* u = reinterpret_cast<FrameUBO*>(ubo.mapped);
        glm::vec3 wDir = scene.wind.specified
                             ? scene.wind.dir
                             : (shot.ocean.enabled ? glm::vec3(shot.ocean.windDir.x, 0.f, shot.ocean.windDir.y)
                                                   : scene.wind.dir);
        float wLen = glm::length(wDir);
        wDir = wLen > 1e-4f ? (wDir / wLen) : glm::vec3(0.85f, 0.f, 0.52f);
        float wSpeed = scene.wind.specified ? scene.wind.speed
                                            : (shot.ocean.enabled ? shot.ocean.windSpeed : scene.wind.speed);
        u->windParamsA = glm::vec4(wDir, wSpeed);
        u->windParamsB = glm::vec4(scene.wind.gustSpeed, scene.wind.gustFreq, scene.wind.gustStrength,
                                   scene.wind.foliageSway);
        u->tsushimaStyle = glm::vec4((float)scene.renderStyle, scene.look.painterlyStrength,
                                     scene.look.godraySteps, scene.look.fogMidDist);
        u->tsushimaFog = glm::vec4(scene.look.distantSilhouetteColor, scene.look.distantSilhouetteStrength);
        if (shot.ocean.enabled && shot.ocean.coastalShoreline) {
            glm::vec2 span = glm::max(shot.ocean.coastSpan, glm::vec2(16.f));
            glm::vec2 mn = shot.ocean.coastCenter - span * 0.5f;
            u->coastalParamsA = glm::vec4(1.f, shot.ocean.seaLevel, shot.ocean.foamBoost, shot.ocean.depthScale);
            u->coastalParamsB = glm::vec4(mn.x, mn.y, 1.f / span.x, 1.f / span.y);
            u->coastalAbsorption = glm::vec4(shot.ocean.absorption, shot.ocean.clarity);
            u->coastalScatter = glm::vec4(shot.ocean.scatterColor, coastalShoreSign);
            u->coastalSeabed = glm::vec4(shot.ocean.seabedColor, shot.ocean.amplitude);
        } else {
            u->coastalParamsA = glm::vec4(0.f);
        }
    }
    if (shot.ocean.enabled && shot.ocean.coastalShoreline && anyCoastal) {
        bakeCoastalFields(shot, draws);
    }

    // Tsushima Module 3: deterministic leaf reset + 1.2s streamline warm-up so leaves swirl naturally from frame 0
    if (foliage.enabled()) {
        CameraState c0 = evalCamera(shot, 0.f);
        glm::vec3 f0 = glm::length(c0.target - c0.pos) > 1e-4f ? glm::normalize(c0.target - c0.pos) : glm::vec3(0.f, 0.f, -1.f);
        foliage.reset(vk, c0.pos, f0, 0x54535533u + (uint32_t)shot.camSeed * 7919u);
        vk.beginCommandBuffer(simCb);
        for (int k = 0; k < 24; ++k) {
            foliage.step(simCb, -1.2f + (float)k * 0.05f, 0.05f, c0.pos, f0);
            VkCore::memoryBarrier(simCb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        }
        vk.submitWithFence(simCb, simFence);
        vk.waitFence(simFence);
    }

    // Register camera fly-through spline corridor so prewarm & slow-mo keep debris clear of the near-plane
    if (shot.camClearance > 0.f && !shot.camKeys.empty()) {
        constexpr int kSamples = 64;
        std::vector<glm::vec3> corridor;
        corridor.reserve(kSamples + 1);
        for (int i = 0; i <= kSamples; ++i) {
            float tc = shot.duration * ((float)i / (float)kSamples);
            corridor.push_back(evalCamera(shot, tc).pos);
        }
        physics.setCameraCorridor(corridor, shot.camClearance);
    }

    // Deterministic pre-shot physics + ocean + deformation prewarm at 1/60 s before local frame 0
    if (shot.simPrewarm > 0.f) {
        if (shot.ocean.enabled) dispatchOcean(shot, shotOceanTime, 1.f / 60.f);
        auto water = [&](float x, float z) { return shot.ocean.enabled ? sampleOceanHeight(x, z) : 0.f; };
        int preSteps = std::max(1, (int)std::round(shot.simPrewarm * 60.f));
        float preDt = shot.simPrewarm / (float)preSteps;
        for (int k = 0; k < preSteps; ++k) {
            shotSimTime += preDt;
            shotOceanTime += preDt;
            if (shot.ocean.enabled && ((k + 1) % 6 == 0 || k + 1 == preSteps))
                dispatchOcean(shot, shotOceanTime, preDt);
            floatOnOcean(shot, draws, shotSimTime, preDt);
            if (destruction.hasActiveShotDestructibles() || !shot.deformations.empty()) {
                destruction.stepDestruction(shot, -1, shotSimTime, preDt, physics, &inst[0].model, debrisOffset,
                                            hullColliders(draws, shotSimTime), water, /*recordStats=*/false,
                                            /*isPrewarm=*/true);
                if (!destruction.hasActiveShotDestructibles() && shot.debris.enabled) {
                    physics.stepAll(shotSimTime, preDt, hullColliders(draws, shotSimTime), {}, water,
                                    shot.ocean.enabled, /*isPrewarm=*/true);
                    physics.write(&inst[debrisOffset].model);
                }
            } else if (shot.debris.enabled) {
                physics.stepAll(shotSimTime, preDt, hullColliders(draws, shotSimTime), {}, water,
                                shot.ocean.enabled, /*isPrewarm=*/true);
                physics.write(&inst[debrisOffset].model);
            }
            CameraState cPre = evalCamera(shot, 0.f);
            glm::vec3 fPre = glm::length(cPre.target - cPre.pos) > 1e-4f ? glm::normalize(cPre.target - cPre.pos) : glm::vec3(0.f, 0.f, -1.f);
            stepGpuParticles(shot, shotSimTime, preDt, glm::vec3(1e6f), fPre);
            stepCameraSpring(shot, shotSimTime, preDt, cPre.pos);
        }
        for (auto& r : draws)
            for (size_t i = 0; i < r.base.size(); ++i) {
                inst[r.firstInstance + i].prevModel = inst[r.firstInstance + i].model;
                r.prev[i] = inst[r.firstInstance + i].model;
            }
        for (uint32_t i = 0; i < microDebrisCount; ++i)
            inst[microOffset + i].prevModel = inst[microOffset + i].model;
        destruction.syncPrevTransforms(shot, physics, &inst[0].model, debrisOffset);
    }
}

void Renderer::initMicroAndSparks(const ShotDesc& shot, uint32_t offset) {
    microOffset = offset;
    microDebrisCount = 0;
    sparkCount = 0;
    microMesh.clear();
    microMat.clear();
    shotBlasts.clear();
    gpuSplashes.clear();
    gpuSplashSeq = 1u;
    if (microSplashBuf.mapped) std::memset(microSplashBuf.mapped, 0, sizeof(MicroSplashBufGPU));
    if (shockwaveBuf.mapped) std::memset(shockwaveBuf.mapped, 0, sizeof(ShockwaveBufGPU));

    // 1. Collect all blast origins (fracture impacts + explosion volume bursts) in world space
    // Always populate shotBlasts before GPU particle check so Module 6 concussive camera spring fires cleanly
    for (const FractureImpactDesc& imp : shot.fractureImpacts) {
        glm::vec3 wp = imp.localOrigin;
        for (const DestructibleInstanceDesc& di : shot.destructibles) {
            if (di.id == imp.targetId) {
                wp = glm::vec3(di.transform * glm::vec4(imp.localOrigin, 1.f)) + di.velocity * imp.time;
                break;
            }
        }
        shotBlasts.push_back({wp, imp.time, imp.radius, imp.impulse, false});
    }
    for (const VolumeDesc& V : shot.volumes) {
        if (V.kind != 1) continue;
        glm::vec3 ext = (V.bmax - V.bmin) * 0.5f;
        glm::vec3 c((V.bmin.x + V.bmax.x) * 0.5f, V.bmin.y + ext.y * 0.35f, (V.bmin.z + V.bmax.z) * 0.5f);
        bool dup = false;
        for (const BlastDesc& b : shotBlasts) {
            if (glm::length(b.pos - c) < 5.0f && std::fabs(b.time - V.startTime) < 0.25f) { dup = true; break; }
        }
        if (!dup) shotBlasts.push_back({c, V.startTime, std::min(ext.x, ext.z), 20.f, V.emissionStrength < 40.f});
    }
    if (shotBlasts.empty() || (microDebrisCap == 0 && sparkCap == 0)) return;

    // 2. Choose crisp micro-debris mesh matching shot material (wood splinters vs stone gravel)
    if (shot.debris.enabled && meshes.count(shot.debris.mesh)) {
        microMesh = shot.debris.mesh;
        microMat = shot.debris.material;
    } else if (meshes.count("debris_splinter")) {
        microMesh = "debris_splinter";
        microMat = "debris_splinter_mat";
    } else if (meshes.count("debris_stone")) {
        microMesh = "debris_stone";
        microMat = "debris_stone_mat";
    } else if (meshes.count("debris_shard")) {
        microMesh = "debris_shard";
        microMat = "debris_shard_mat";
    }

    uint32_t seedBase = (uint32_t)(shot.startFrame * 131 + shot.camSeed * 17 + 4242);
    std::mt19937 rng(seedBase);
    std::uniform_real_distribution<float> U(0.f, 1.f);

    // 3. Populate Tier-2 GPU micro-debris (5,400..6,144 chips/splinters/gravel)
    if (!microMesh.empty() && microDebrisCap > 0 && microOffset + microDebrisCap <= heroInstanceBase) {
        bool isStone = (microMesh == "debris_stone");
        uint32_t total = microDebrisCap;
        uint32_t nBlasts = (uint32_t)shotBlasts.size();
        auto* pDst = (ParticleGPU*)microParticles.mapped;
        auto* inst = (InstanceGPU*)instances.mapped;
        for (uint32_t i = 0; i < total; ++i) {
            const BlastDesc& b = shotBlasts[i % nBlasts];
            float th = U(rng) * 6.2831853f;
            float cosP = U(rng) * 1.35f - 0.35f; // mostly upward/radial hemisphere
            cosP = std::clamp(cosP, -0.4f, 1.f);
            float sinP = std::sqrt(std::max(0.f, 1.f - cosP * cosP));
            glm::vec3 dir(sinP * std::cos(th), cosP, sinP * std::sin(th));
            // Mix of fine dust chips & medium splinters/gravel shards
            float sc = isStone ? (0.045f + std::pow(U(rng), 2.4f) * 0.14f)
                               : (0.11f + std::pow(U(rng), 2.2f) * 0.36f);
            float spd = (b.isDent ? 0.65f : 1.0f) * (9.f + U(rng) * 26.f) * (0.75f + 0.015f * b.impulse);
            glm::vec3 origin = b.pos + glm::vec3(U(rng) - 0.5f, U(rng) - 0.25f, U(rng) - 0.5f) * std::min(b.radius * 0.65f, 3.6f);
            glm::vec3 ax = glm::normalize(glm::vec3(U(rng) - 0.5f, U(rng) - 0.5f, U(rng) - 0.5f) + 1e-4f);
            glm::quat q = glm::angleAxis(U(rng) * 6.2831853f, ax);
            glm::vec3 av = glm::normalize(glm::vec3(U(rng) - 0.5f, U(rng) - 0.5f, U(rng) - 0.5f) + 1e-4f) * (8.f + U(rng) * 22.f);
            ParticleGPU qP;
            qP.pos = glm::vec4(origin, sc);
            qP.vel = glm::vec4(dir * spd, b.time + U(rng) * 0.14f);
            qP.rot = glm::vec4(q.x, q.y, q.z, q.w);
            qP.ang = glm::vec4(av, 0.01f + U(rng) * 999.f); // positive seed -> unsplashed
            pDst[i] = qP;
            inst[microOffset + i] = {glm::mat4(0.f), glm::mat4(0.f)};
        }
        microDebrisCount = total;
    }

    // 4. Populate Tier-3 incandescent HDR sparks (3,584..4,096 velocity-stretched curl-wind embers)
    if (sparkCap > 0) {
        uint32_t total = sparkCap;
        uint32_t nBlasts = (uint32_t)shotBlasts.size();
        auto* sDst = (SparkGPU*)sparkBuf.mapped;
        for (uint32_t i = 0; i < total; ++i) {
            const BlastDesc& b = shotBlasts[i % nBlasts];
            float th = U(rng) * 6.2831853f;
            float cosP = std::clamp(U(rng) * 1.45f - 0.45f, -0.5f, 1.f);
            float sinP = std::sqrt(std::max(0.f, 1.f - cosP * cosP));
            glm::vec3 dir(sinP * std::cos(th), cosP, sinP * std::sin(th));
            float spd = (b.isDent ? 0.72f : 1.0f) * (13.f + U(rng) * 34.f);
            glm::vec3 origin = b.pos + glm::vec3(U(rng) - 0.5f, U(rng) - 0.2f, U(rng) - 0.5f) * std::min(b.radius * 0.55f, 3.2f);
            float life = 0.50f + std::pow(U(rng), 1.45f) * 1.85f;
            float initTemp = 3800.f + U(rng) * 2600.f; // 3800K..6400K Kelvin blackbody
            float width = 0.028f + U(rng) * 0.044f;
            SparkGPU sp{};
            sp.posLife = glm::vec4(origin, life);
            sp.velStart = glm::vec4(dir * spd, b.time + U(rng) * 0.22f);
            sp.prevTemp = glm::vec4(origin, initTemp);
            sp.meta = glm::vec4(life, width, U(rng) * 100.f, 0.f);
            sDst[i] = sp;
        }
        sparkCount = total;
    }
}

void Renderer::stepGpuParticles(const ShotDesc& shot, float tSim, float dtSim, const glm::vec3& camPos,
                                const glm::vec3& camFwd, bool stepFoliage) {
    if (microDebrisCount == 0 && sparkCount == 0 && (!foliage.enabled() || !stepFoliage)) return;
    vk.beginCommandBuffer(simCb);
    if (microDebrisCount > 0) {
        struct {
            float dt, t, start, gravity, patch, oceanOn;
            uint32_t count, offset;
            glm::vec4 camPosClear;
        } pc{dtSim, tSim, 0.f, shot.debris.enabled ? shot.debris.gravity : -9.81f,
             shot.ocean.enabled ? oceanPatchA : 120.f, shot.ocean.enabled ? 1.f : 0.f,
             microDebrisCount, microOffset, glm::vec4(camPos, shot.camClearance)};
        debris.bind(simCb);
        vkCmdPushConstants(simCb, debris.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(simCb, groups(microDebrisCount, 64), 1, 1);
    }
    if (sparkCount > 0) {
        struct {
            float dt, t, gravity, patch, oceanOn, windStrength;
            uint32_t count, pad;
        } spc{dtSim, tSim, shot.debris.enabled ? shot.debris.gravity : -9.81f,
              shot.ocean.enabled ? oceanPatchA : 120.f, shot.ocean.enabled ? 1.f : 0.f,
              11.5f, sparkCount, 0u};
        sparkSim.bind(simCb);
        vkCmdPushConstants(simCb, sparkSim.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        vkCmdDispatch(simCb, groups(sparkCount, 64), 1, 1);
    }
    if (foliage.enabled() && stepFoliage) {
        glm::vec3 fCam = (glm::dot(camPos, camPos) < 1e10f) ? camPos : evalCamera(shot, 0.f).pos;
        foliage.step(simCb, tSim, dtSim, fCam, camFwd, false);
    }
    VkCore::memoryBarrier(simCb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                          VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);
    vk.submitWithFence(simCb, simFence);
    vk.waitFence(simFence);

    // Drain atomic GPU water-crossing splash events from Tier-2 micro-debris into host splash ring
    auto* ms = (MicroSplashBufGPU*)microSplashBuf.mapped;
    if (ms && ms->count > 0) {
        uint32_t n = std::min(ms->count, 64u);
        for (uint32_t i = 0; i < n; ++i) {
            glm::vec3 pos = glm::vec3(ms->posRad[i]);
            float rad = ms->posRad[i].w;
            float spd = std::clamp(-ms->velTime[i].y, 4.0f, 20.f);
            float st = ms->velTime[i].w;
            bool dup = false;
            for (const SplashEvent& ex : gpuSplashes) {
                if (std::fabs(st - ex.startTime) < 0.14f && glm::length(glm::vec2(pos.x - ex.pos.x, pos.z - ex.pos.z)) < 2.2f) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            if (gpuSplashes.size() >= 48) {
                auto it = std::min_element(gpuSplashes.begin(), gpuSplashes.end(),
                                           [](const SplashEvent& a, const SplashEvent& b) { return a.startTime < b.startTime; });
                if (it != gpuSplashes.end() && (tSim - it->startTime) > 1.8f) gpuSplashes.erase(it);
                else break;
            }
            gpuSplashes.push_back({pos, spd, rad, st, (gpuSplashSeq++ * 2246822519u) ^ 0x55aa55aau});
        }
        ms->count = 0u;
    }
}

void Renderer::updateRcProxies(const ShotDesc& shot, const std::vector<DrawRuntime>& draws, float tSim) {
    if (!rc.enabled()) return;
    std::vector<RcProxyGPU> proxies;
    proxies.reserve(256);
    const auto* inst = (const InstanceGPU*)instances.mapped;

    auto pushBox = [&](const glm::vec3& bminL, const glm::vec3& bmaxL, const glm::mat4& M,
                       const std::string& matName, const glm::vec3& tintMul) {
        if (proxies.size() >= 256u) return;
        glm::vec3 c = 0.5f * (bminL + bmaxL);
        glm::vec3 h = 0.5f * (bmaxL - bminL);
        glm::vec3 wc = glm::vec3(M * glm::vec4(c, 1.f));
        glm::vec3 wh = glm::abs(glm::vec3(M[0])) * h.x + glm::abs(glm::vec3(M[1])) * h.y + glm::abs(glm::vec3(M[2])) * h.z;
        glm::vec3 alb(0.45f), emi(0.f);
        auto mi = scene.materials.find(matName);
        if (mi != scene.materials.end()) {
            alb = mi->second.tint * tintMul;
            emi = mi->second.emissive;
        }
        RcProxyGPU pr{};
        pr.bminKind = glm::vec4(wc - wh, 0.f);
        pr.bmaxRad = glm::vec4(wc + wh, 0.f);
        pr.albedoOcc = glm::vec4(alb, 1.f);
        pr.emissiveVal = glm::vec4(emi, 0.f);
        proxies.push_back(pr);
    };

    for (const auto& r : draws) {
        if (tSim < r.desc->visibleFrom || tSim >= r.desc->visibleUntil) continue;
        auto meshIt = meshes.find(r.desc->mesh);
        if (meshIt == meshes.end()) continue;
        const GpuMesh& m = meshIt->second;
        for (size_t i = 0; i < r.base.size() && proxies.size() < 256u; ++i) {
            pushBox(m.bmin, m.bmax, inst[r.firstInstance + i].model, r.desc->material, glm::vec3(1.f));
        }
    }
    for (const auto& h : heroes) {
        glm::vec3 bminL, bmaxL;
        if (h.meshlet) {
            glm::vec3 sc = glm::vec3(h.gpu.cpu.sphere);
            float sr = std::max(h.gpu.cpu.sphere.w, 0.5f);
            bminL = sc - glm::vec3(sr);
            bmaxL = sc + glm::vec3(sr);
        } else {
            bminL = h.plain.bmin;
            bmaxL = h.plain.bmax;
        }
        for (uint32_t i = 0; i < h.instanceCount && proxies.size() < 256u; ++i) {
            pushBox(bminL, bmaxL, inst[h.instanceBase + i].model, h.desc->material, h.desc->tint);
        }
    }
    rc.updateProxies(scene, shot, {}, proxies);
}

void Renderer::stepCoastalShallow(VkCommandBuffer cb, const ShotDesc& shot, float simTime, float dtSim, bool isInit) {
    struct CoastalPC {
        float time, dt, amplitude, foamBoost, initPass, shoreSign;
        int W, H;
    } pc{simTime, dtSim, shot.ocean.amplitude, shot.ocean.foamBoost, isInit ? 1.f : 0.f, coastalShoreSign, 512, 256};
    coastalShallow.bind(cb, (size_t)swashReadIdx);
    vkCmdPushConstants(cb, coastalShallow.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, groups(512u, 16u), groups(256u, 16u), 1);
    fullBarrier(cb);
    swashReadIdx ^= 1;
}

void Renderer::bakeCoastalFields(const ShotDesc& shot, const std::vector<DrawRuntime>& draws) {
    constexpr int BW = 512, BH = 256;
    const auto& oc = shot.ocean;
    const glm::vec2 span = glm::max(oc.coastSpan, glm::vec2(16.f));
    const glm::vec2 mn = oc.coastCenter - span * 0.5f;
    const float dx = span.x / (float)BW;
    const float dz = span.y / (float)BH;

    auto sampleBedRel = [&](float wx, float wz) -> float {
        if (terrainW >= 2 && terrainH >= 2 && terrainHeights.size() == (size_t)terrainW * terrainH) {
            float u = (wx - terrainParams.x) / std::max(terrainParams.z, 1.f) + 0.5f;
            float v = (wz - terrainParams.y) / std::max(terrainParams.z, 1.f) + 0.5f;
            float fx = std::clamp(u, 0.f, 1.f) * (float)(terrainW - 1);
            float fz = std::clamp(v, 0.f, 1.f) * (float)(terrainH - 1);
            uint32_t x0 = (uint32_t)fx, z0 = (uint32_t)fz;
            uint32_t x1 = std::min(x0 + 1u, terrainW - 1u), z1 = std::min(z0 + 1u, terrainH - 1u);
            float tx = fx - (float)x0, tz = fz - (float)z0;
            float h00 = terrainHeights[(size_t)z0 * terrainW + x0];
            float h10 = terrainHeights[(size_t)z0 * terrainW + x1];
            float h01 = terrainHeights[(size_t)z1 * terrainW + x0];
            float h11 = terrainHeights[(size_t)z1 * terrainW + x1];
            float h = glm::mix(glm::mix(h00, h10, tx), glm::mix(h01, h11, tx), tz);
            return h - oc.seaLevel;
        }
        // Smooth curved sandy beach fallback when no terrain .hmap is provided
        float shoreZ = mn.y + span.y * 0.68f + 3.2f * std::sin(wx * 0.045f) + 1.4f * std::cos(wx * 0.11f - 0.6f);
        float rel = wz - shoreZ;
        return rel >= 0.f ? (rel * 0.085f) : (rel * 0.075f - 0.00045f * rel * rel);
    };

    std::vector<float> bathy((size_t)BW * BH * 4, 0.f);
    double sumNearMinZ = 0.0, sumNearMaxZ = 0.0;
    for (int j = 0; j < BH; ++j) {
        float wz = mn.y + ((float)j + 0.5f) * dz;
        for (int i = 0; i < BW; ++i) {
            float wx = mn.x + ((float)i + 0.5f) * dx;
            float b = sampleBedRel(wx, wz);
            bathy[((size_t)j * BW + i) * 4 + 0] = b;
            if (j < 16) sumNearMinZ += b;
            if (j >= BH - 16) sumNearMaxZ += b;
        }
    }
    coastalShoreSign = (sumNearMaxZ >= sumNearMinZ) ? 1.f : -1.f;
    if (ubo.mapped) reinterpret_cast<FrameUBO*>(ubo.mapped)->coastalScatter.w = coastalShoreSign;

    // Collect explicit coastal obstacles + auto-harvest shoreline rocks/piers intersecting [seaLevel-1.5, seaLevel+0.8]
    std::vector<CoastalObstacleDesc> obs = oc.coastalObstacles;
    for (const auto& r : draws) {
        if (r.desc->floatOnOcean) continue;
        auto mi = meshes.find(r.desc->mesh);
        if (mi == meshes.end()) continue;
        const GpuMesh& m = mi->second;
        glm::vec3 ext = m.bmax - m.bmin;
        if (ext.y < 0.25f) continue;
        for (const glm::mat4& M : r.base) {
            float sx = glm::length(glm::vec3(M[0]));
            float sy = glm::length(glm::vec3(M[1]));
            float sz = glm::length(glm::vec3(M[2]));
            float wxExt = ext.x * sx, wzExt = ext.z * sz;
            if (wxExt > 35.f || wzExt > 35.f) continue; // skip terrain/ground meshes
            glm::vec3 centerW = glm::vec3(M * glm::vec4((m.bmin + m.bmax) * 0.5f, 1.f));
            float minY = centerW.y - 0.5f * ext.y * sy;
            float maxY = centerW.y + 0.5f * ext.y * sy;
            if (minY > oc.seaLevel + 0.80f || maxY < oc.seaLevel - 1.50f) continue;
            CoastalObstacleDesc co{};
            co.pos = {centerW.x, centerW.z};
            co.radiusX = std::max(0.45f, 0.48f * wxExt);
            co.radiusZ = std::max(0.45f, 0.48f * wzExt);
            co.yaw = std::atan2(M[0].z, M[0].x);
            co.support = minY - oc.seaLevel;
            co.topY = maxY - oc.seaLevel;
            obs.push_back(co);
        }
    }

    // Splat rock proximity (B), leeward V-wake (A) & contact AO / outward rock normals / tight meniscus
    std::vector<float> accNx((size_t)BW * BH, 0.f), accNz((size_t)BW * BH, 0.f), accW((size_t)BW * BH, 0.f);
    std::vector<uint8_t> contact((size_t)BW * BH * 4, 0u);
    for (size_t k = 0; k < (size_t)BW * BH; ++k) { contact[k * 4 + 1] = 128u; contact[k * 4 + 2] = 128u; }

    for (const CoastalObstacleDesc& r : obs) {
        if (r.support > 0.65f || r.topY < -1.45f) continue;
        float wetF = std::clamp((0.65f - r.support) / 0.50f, 0.f, 1.f) * std::clamp((r.topY + 0.35f) / 0.55f, 0.25f, 1.f);
        if (wetF <= 0.01f) continue;
        float rx = std::max(0.42f, r.radiusX * 0.94f);
        float rz = std::max(0.42f, r.radiusZ * 0.94f);
        float meanR = std::sqrt(rx * rz);
        float maxR = std::max(rx, rz);
        float co = std::cos(r.yaw), si = std::sin(r.yaw);
        float proxRange = 2.45f + 0.44f * meanR;
        float menHalo = 1.45f + 0.30f * std::min(1.8f, maxR);
        float wakeLen = 3.2f + 3.4f * std::min(1.65f, maxR);
        float pad = maxR + std::max(proxRange, wakeLen) + 1.f;

        int i0 = std::max(0, (int)std::floor((r.pos.x - pad - mn.x) / dx));
        int i1 = std::min(BW - 1, (int)std::ceil((r.pos.x + pad - mn.x) / dx));
        int j0 = std::max(0, (int)std::floor((r.pos.y - pad - mn.y) / dz));
        int j1 = std::min(BH - 1, (int)std::ceil((r.pos.y + pad - mn.y) / dz));
        for (int j = j0; j <= j1; ++j) {
            float wz = mn.y + ((float)j + 0.5f) * dz;
            float dzw = wz - r.pos.y;
            float dzShore = dzw * coastalShoreSign;
            for (int i = i0; i <= i1; ++i) {
                float wx = mn.x + ((float)i + 0.5f) * dx;
                float dxw = wx - r.pos.x;
                float u = dxw * co + dzw * si;
                float v = -dxw * si + dzw * co;
                float ell = std::hypot(u / rx, v / rz);
                float distM = std::max(0.f, (ell - 1.f) * meanR);
                size_t pIdx = (size_t)j * BW + i;
                if (distM < proxRange) {
                    float q = 1.f - distM / proxRange;
                    q = q * q * (3.f - 2.f * q) * wetF;
                    bathy[pIdx * 4 + 2] = std::max(bathy[pIdx * 4 + 2], q);
                }
                if (dzShore > -0.3f * rz && dzShore < wakeLen) {
                    float along = std::max(0.f, (dzShore + 0.3f * rz) / wakeLen);
                    float spread = rx * (0.85f + 1.35f * along);
                    float sideN = std::fabs(dxw) / std::max(0.35f, spread);
                    float lobe = std::exp(-std::pow((sideN - 0.58f) / 0.48f, 2.f));
                    float core = std::exp(-sideN * sideN * 1.6f) * 0.55f;
                    float wake = std::max(lobe, core) * (1.f - along) * (1.f - along * 0.35f) * wetF * (ell > 0.82f ? 1.f : ell);
                    bathy[pIdx * 4 + 3] = std::max(bathy[pIdx * 4 + 3], std::min(1.f, wake));
                }
                if (distM < menHalo) {
                    float mq = 1.f - distM / menHalo;
                    mq = mq * mq * (3.f - 2.f * mq) * wetF;
                    uint8_t aoB = (uint8_t)std::lround(std::clamp(mq * 0.85f, 0.f, 1.f) * 255.f);
                    uint8_t menB = (uint8_t)std::lround(std::clamp(mq, 0.f, 1.f) * 255.f);
                    contact[pIdx * 4 + 0] = std::max(contact[pIdx * 4 + 0], aoB);
                    contact[pIdx * 4 + 3] = std::max(contact[pIdx * 4 + 3], menB);
                    float rad = std::hypot(dxw, dzw);
                    if (rad > 1e-4f) {
                        accNx[pIdx] += (dxw / rad) * mq;
                        accNz[pIdx] += (dzw / rad) * mq;
                        accW[pIdx] += mq;
                    }
                }
            }
        }
    }
    for (size_t k = 0; k < (size_t)BW * BH; ++k) {
        if (accW[k] > 1e-4f) {
            float nx = accNx[k], nz = accNz[k];
            float l = std::hypot(nx, nz);
            if (l > 1e-4f) { nx /= l; nz /= l; }
            contact[k * 4 + 1] = (uint8_t)std::lround(std::clamp(nx * 0.5f + 0.5f, 0.f, 1.f) * 255.f);
            contact[k * 4 + 2] = (uint8_t)std::lround(std::clamp(nz * 0.5f + 0.5f, 0.f, 1.f) * 255.f);
        }
    }

    // 3 separable [0.25, 0.5, 0.25] binomial passes on rockProx (B) & rockWake (A)
    std::vector<float> tmpBA((size_t)BW * BH * 2, 0.f);
    for (int pass = 0; pass < 3; ++pass) {
        for (int j = 0; j < BH; ++j)
            for (int i = 0; i < BW; ++i) {
                int im = std::max(0, i - 1), ip = std::min(BW - 1, i + 1);
                size_t a0 = ((size_t)j * BW + im) * 4, a1 = ((size_t)j * BW + i) * 4, a2 = ((size_t)j * BW + ip) * 4;
                size_t dst = ((size_t)j * BW + i) * 2;
                tmpBA[dst + 0] = 0.25f * bathy[a0 + 2] + 0.5f * bathy[a1 + 2] + 0.25f * bathy[a2 + 2];
                tmpBA[dst + 1] = 0.25f * bathy[a0 + 3] + 0.5f * bathy[a1 + 3] + 0.25f * bathy[a2 + 3];
            }
        for (int j = 0; j < BH; ++j)
            for (int i = 0; i < BW; ++i) {
                int jm = std::max(0, j - 1), jp = std::min(BH - 1, j + 1);
                size_t b0 = ((size_t)jm * BW + i) * 2, b1 = ((size_t)j * BW + i) * 2, b2 = ((size_t)jp * BW + i) * 2;
                size_t dst = ((size_t)j * BW + i) * 4;
                bathy[dst + 2] = 0.25f * tmpBA[b0 + 0] + 0.5f * tmpBA[b1 + 0] + 0.25f * tmpBA[b2 + 0];
                bathy[dst + 3] = 0.25f * tmpBA[b0 + 1] + 0.5f * tmpBA[b1 + 1] + 0.25f * tmpBA[b2 + 1];
            }
    }

    // March 2D refracted Eikonal wave travel time tau(x,z) from offshore -> shoreward (+Huygens smoothing)
    auto celerity = [](float depth) -> float {
        if (depth <= 0.06f) return 1.85f;
        float d = std::clamp(depth, 0.08f, 3.2f);
        float cDisp = std::sqrt((9.81f * std::tanh(0.34f * d)) / 0.34f);
        return std::clamp(cDisp, 1.65f, 4.65f);
    };
    std::vector<double> tauRow(BW, 0.0), tauNext(BW, 0.0);
    int jStart = (coastalShoreSign > 0.f) ? 0 : (BH - 1);
    int jStep = (coastalShoreSign > 0.f) ? 1 : -1;
    for (int step = 0; step < BH; ++step) {
        int j = jStart + step * jStep;
        if (step == 0) {
            for (int i = 0; i < BW; ++i) bathy[((size_t)j * BW + i) * 4 + 1] = 0.f;
            continue;
        }
        for (int i = 0; i < BW; ++i) {
            size_t idx = ((size_t)j * BW + i) * 4;
            float depth = std::max(0.f, -bathy[idx + 0]);
            float speed = celerity(depth) * (1.f - 0.22f * bathy[idx + 2]);
            tauNext[i] = tauRow[i] + (double)dz / (double)speed;
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < BW; ++i) {
                int im = std::max(0, i - 1), ip = std::min(BW - 1, i + 1);
                tauRow[i] = 0.68 * tauNext[i] + 0.16 * (tauNext[im] + tauNext[ip]);
            }
            tauNext = tauRow;
        }
        for (int i = 0; i < BW; ++i) bathy[((size_t)j * BW + i) * 4 + 1] = (float)tauRow[i];
    }

    std::vector<uint16_t> bathyHalf(bathy.size());
    for (size_t k = 0; k < bathy.size(); ++k) bathyHalf[k] = floatToHalf(bathy[k]);
    vk.uploadImage(coastalBathyTex, bathyHalf.data(), bathyHalf.size() * sizeof(uint16_t),
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    vk.uploadImage(coastalContactTex, contact.data(), contact.size(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // Deterministic 54-step (14.0s) GPU warmup for shot-local & --workers 2 parity
    swashReadIdx = 0;
    vk.beginCommandBuffer(oceanCb);
    const float coarseSpan = 10.4f, fineSpan = 3.6f;
    const int coarseSteps = 22, fineSteps = 32;
    const float coarseDt = coarseSpan / (float)coarseSteps, fineDt = fineSpan / (float)fineSteps;
    const float t0 = shotOceanTime - coarseSpan - fineSpan;
    stepCoastalShallow(oceanCb, shot, t0, coarseDt, true);
    for (int k = 1; k <= coarseSteps; ++k) stepCoastalShallow(oceanCb, shot, t0 + (float)k * coarseDt, coarseDt, false);
    const float tFine0 = shotOceanTime - fineSpan;
    for (int k = 1; k <= fineSteps; ++k) stepCoastalShallow(oceanCb, shot, tFine0 + (float)k * fineDt, fineDt, false);
    vk.submitWithFence(oceanCb, oceanFence);
    vk.waitFence(oceanFence);
    std::printf("[engine] coastal shoreline: 512x256 FP16 bathy+swash baked (%zu obstacles, palette=%s, shore=%sZ, 54-step warmup)\n",
                obs.size(), oc.waterPalette.c_str(), coastalShoreSign > 0.f ? "+" : "-");
}

void Renderer::dispatchOcean(const ShotDesc& shot, float oceanTime, float dtSim) {
    vk.beginCommandBuffer(oceanCb);
    VkCommandBuffer cb = oceanCb;
    const int N = oceanN;
    int logN = 0;
    while ((1 << logN) < N) ++logN;

    // Run both 256^2 cascades sequentially through the single shared oceanFields scratch buffer (+0 MB scratch)
    auto runCascade = [&](size_t setIdx, float patchSize, float choppy, float foam) {
        struct { float time, patch; int n, pad; } sp{oceanTime, patchSize, N, 0};
        oceanSpectrum.bind(cb, setIdx);
        vkCmdPushConstants(cb, oceanSpectrum.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &sp);
        vkCmdDispatch(cb, groups(N, 16), groups(N, 16), 1);
        fullBarrier(cb);
        oceanFFT.bind(cb);
        for (int dir = 0; dir < 2; ++dir) {
            int pc[4] = {dir, N, logN, 0};
            vkCmdPushConstants(cb, oceanFFT.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, (uint32_t)N, 3, 1);
            fullBarrier(cb);
        }
        struct { float choppy, scale; int n; float foam, patch, dt; } fp{choppy, 1.f, N, foam, patchSize, dtSim};
        oceanFinalize.bind(cb, setIdx);
        vkCmdPushConstants(cb, oceanFinalize.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, &fp);
        vkCmdDispatch(cb, groups(N, 16), groups(N, 16), 1);
        fullBarrier(cb);
    };

    // Cascade B (18m wind ripples) first, then Cascade A (120m rolling swells) + readback for CPU buoyancy/physics
    runCascade(1, oceanPatchB, std::min(shot.ocean.choppiness * 0.95f, 1.35f), shot.ocean.foam * 0.85f);
    runCascade(0, oceanPatchA, shot.ocean.choppiness, shot.ocean.foam);

    if (shot.ocean.coastalShoreline && anyCoastal && dtSim > 1e-5f) {
        float clamped = std::min(0.20f, dtSim);
        int substeps = clamped > 0.055f ? 2 : 1;
        float subDt = clamped / (float)substeps;
        for (int s = 0; s < substeps; ++s) {
            stepCoastalShallow(cb, shot, oceanTime - (float)(substeps - 1 - s) * subDt, subDt, false);
        }
    }

    VkBufferImageCopy c{};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.imageExtent = {(uint32_t)N, (uint32_t)N, 1};
    vkCmdCopyImageToBuffer(cb, oceanDisp.image, VK_IMAGE_LAYOUT_GENERAL, oceanReadback.buffer, 1, &c);
    VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                          VK_ACCESS_2_HOST_READ_BIT);
    vk.submitWithFence(oceanCb, oceanFence);
    vk.waitFence(oceanFence);
}

std::vector<HullCollider> Renderer::hullColliders(const std::vector<DrawRuntime>& draws, float t) const {
    std::vector<HullCollider> out;
    auto* inst = (const InstanceGPU*)instances.mapped;
    for (auto& r : draws) {
        if (!r.desc->floatOnOcean || t < r.desc->visibleFrom || t >= r.desc->visibleUntil) continue;
        const GpuMesh& m = meshes.at(r.desc->mesh);
        if (m.bmax.z - m.bmin.z < 15.f) continue;
        for (size_t i = 0; i < r.base.size(); ++i) out.push_back({inst[r.firstInstance + i].model, m.bmin, m.bmax});
    }
    return out;
}

float Renderer::sampleOceanHeight(float x, float z) const {
    const int N = oceanN;
    const float L = oceanPatchA;
    float fx = x / L * N - 0.5f, fz = z / L * N - 0.5f;
    int x0 = (int)std::floor(fx), z0 = (int)std::floor(fz);
    float tx = fx - x0, tz = fz - z0;
    auto at = [&](int xi, int zi) {
        xi = ((xi % N) + N) % N;
        zi = ((zi % N) + N) % N;
        const uint16_t* p = (const uint16_t*)oceanReadback.mapped + ((size_t)zi * N + xi) * 4;
        return halfToFloat(p[1]);
    };
    return glm::mix(glm::mix(at(x0, z0), at(x0 + 1, z0), tx), glm::mix(at(x0, z0 + 1), at(x0 + 1, z0 + 1), tx), tz);
}

void Renderer::floatOnOcean(const ShotDesc& shot, std::vector<DrawRuntime>& draws, float t, float dt, bool logDebug) {
    auto* inst = (InstanceGPU*)instances.mapped;
    auto water = [&](float x, float z) { return shot.ocean.enabled ? sampleOceanHeight(x, z) : 0.f; };
    const bool dbg = logDebug && (std::getenv("BUOYANCY_DEBUG") != nullptr);
    bool printedHull = false;
    for (auto& r : draws) {
        if (!r.desc->floatOnOcean) continue;
        if (r.buoyancy.size() != r.base.size()) r.buoyancy.resize(r.base.size());
        const GpuMesh& m = meshes.at(r.desc->mesh);
        float halfLen = std::max(r.desc->floatSpan, (m.bmax.z - m.bmin.z) * 0.5f);
        float halfBeam = std::max(r.desc->floatSpan * 0.4f, (m.bmax.x - m.bmin.x) * 0.5f);
        for (size_t i = 0; i < r.base.size(); ++i) {
            glm::mat4 cur = evalBuoyancy4Pt(r.base[i], r.desc->velocity, halfLen, halfBeam, t, dt,
                                            shot.ocean.enabled, water, r.buoyancy[i]);
            inst[r.firstInstance + i] = {cur, r.prev[i]};
            r.prev[i] = cur;
            if (dbg && !printedHull && i == 0 && (m.bmax.z - m.bmin.z) >= 15.f) {
                const BuoyancyState& bs = r.buoyancy[i];
                std::printf("[buoyancy] %s[0] t=%.3fs heave=%+.3fm pitch=%+.2fdeg roll=%+.2fdeg\n",
                            r.desc->mesh.c_str(), t, bs.heave, glm::degrees(bs.pitch), glm::degrees(bs.roll));
                printedHull = true;
            }
        }
    }
}

// ===================================================================================== frames
void Renderer::renderAll() {
    fs::path outDir = opt.outDir.empty() ? fs::path(opt.root) / scene.framesDir : fs::path(opt.outDir);
    fs::create_directories(outDir);
    opt.outDir = outDir.string();
    int last = opt.lastFrame < 0 ? scene.totalFrames - 1 : std::min(opt.lastFrame, scene.totalFrames - 1);
    auto t0 = std::chrono::steady_clock::now();
    int rendered = 0;
    for (auto& shot : scene.shots) {
        int s0 = shot.startFrame, s1 = shot.startFrame + shot.frameCount - 1;
        if (s1 < opt.firstFrame || s0 > last) continue;
        std::vector<DrawRuntime> draws;
        uint32_t debrisOffset = 0;
        setupShot(shot, draws, debrisOffset);
        std::printf("[engine] shot %s: frames %d-%d, %zu draws, debris=%d, ocean=%d, volume=%d", shot.id.c_str(), s0, s1,
                    draws.size(), shot.debris.enabled ? shot.debris.count : 0, (int)shot.ocean.enabled,
                    (int)shot.volumes.size());
        if (shot.simPrewarm > 0.f || std::fabs(shot.simTimeScale - 1.f) > 1e-3f || !shot.simRamps.empty())
            std::printf(", sim_scale=%.2fx, prewarm=%.2fs, ramps=%zu, clear=%.1fm", shot.simTimeScale, shot.simPrewarm,
                        shot.simRamps.size(), shot.camClearance);
        int effSub = std::clamp(opt.subframes > 0 ? opt.subframes : shot.subframes, 1, 32);
        float effShut = std::clamp(opt.shutterAngle > 0.f ? opt.shutterAngle : shot.shutterAngle, 1.f, 360.f);
        if (effSub > 1) std::printf(", subframes=%dx (%.0f deg shutter)", effSub, effShut);
        std::printf("\n");
        // simulation must run from the start of the shot even if rendering starts later
        for (int f = s0; f <= std::min(s1, last); ++f) {
            bool output = f >= opt.firstFrame;
            auto ft = std::chrono::steady_clock::now();
            VramTracker::get().sampleBudget(f);
            renderFrame(shot, f, draws, debrisOffset, output);
            if (output && (!heroes.empty() || !impostors.empty())) {
                stats.back().ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ft).count();
            }
            if (output) {
                ++rendered;
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ft).count();
                if (f % 12 == 0 || f == last) std::printf("[engine] frame %4d/%d  %.0f ms\n", f, last, ms);
            }
        }
    }
    frameWriter.flush();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[engine] rendered %d frames in %.1f s (%.0f ms/frame, avg PNG encode %.1f ms on %d threads) -> %s\n",
                rendered, sec, rendered ? sec * 1000 / rendered : 0.0, frameWriter.avgEncodeMs(),
                frameWriter.threadCount(), opt.outDir.c_str());
    if (frameWriter.writeErrors() > 0)
        throw std::runtime_error("PNG writer reported " + std::to_string(frameWriter.writeErrors()) + " write failure(s)");
    writeReports();
}

void Renderer::stepSim(const ShotDesc& shot, int frame, std::vector<DrawRuntime>& draws, uint32_t debrisOffset,
                       float tSim, float dtSim, float tOcean, bool firstStep, bool recordStats, bool updateOcean,
                       const glm::vec3& camPos, const glm::vec3& camFwd, bool stepFoliage) {
    if (shot.ocean.enabled && updateOcean) dispatchOcean(shot, tOcean, dtSim);
    if (firstStep && shot.simPrewarm <= 0.f) {
        for (auto& r : draws) r.prev = r.base;
    }
    floatOnOcean(shot, draws, tSim, dtSim, recordStats);
    if (firstStep) {
        auto* inst = (InstanceGPU*)instances.mapped;
        for (auto& r : draws)
            for (size_t i = 0; i < r.base.size(); ++i) {
                inst[r.firstInstance + i].prevModel = inst[r.firstInstance + i].model;
                r.prev[i] = inst[r.firstInstance + i].model;
            }
    }
    auto water = [&](float x, float z) { return shot.ocean.enabled ? sampleOceanHeight(x, z) : 0.f; };
    if (destruction.hasActiveShotDestructibles() || !shot.deformations.empty()) {
        destruction.stepDestruction(shot, frame, tSim, dtSim, physics, &((InstanceGPU*)instances.mapped)[0].model, debrisOffset,
                                    hullColliders(draws, tSim), water, recordStats, /*isPrewarm=*/false, camPos, camFwd);
        if (!destruction.hasActiveShotDestructibles() && shot.debris.enabled) {
            physics.stepAll(tSim, dtSim, hullColliders(draws, tSim), {}, water, shot.ocean.enabled, false, camPos, camFwd);
            physics.write(&((InstanceGPU*)instances.mapped)[debrisOffset].model);
        }
    } else if (shot.debris.enabled) {   // Jolt step: debris vs hulls, buoyancy on the current ocean surface
        physics.stepAll(tSim, dtSim, hullColliders(draws, tSim), {}, water, shot.ocean.enabled, false, camPos, camFwd);
        physics.write(&((InstanceGPU*)instances.mapped)[debrisOffset].model);
        if (recordStats && std::getenv("DEBRIS_DEBUG") && frame % 6 == 0) {
            auto* in = (InstanceGPU*)instances.mapped + debrisOffset;
            int air = 0, waterCnt = 0, n = 0;
            double ym = 0;
            for (size_t i = 0; i < physics.count(); ++i) {
                if (in[i].model[3][3] == 0.f) continue;
                ++n;
                float y = in[i].model[3][1];
                ym += y;
                (y > 1.5f ? air : waterCnt)++;
            }
            std::printf("[debris] t=%.2f active=%d air=%d water=%d meanY=%.2f\n", tSim, n, air, waterCnt, n ? ym / n : 0.0);
        }
    }
    stepGpuParticles(shot, tSim, dtSim, camPos, camFwd, stepFoliage);
    stepCameraSpring(shot, tSim, dtSim, camPos);
}

static float springHash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (float)(x & 0x00ffffffu) * (2.f / 16777215.f) - 1.f;
}

void Renderer::stepCameraSpring(const ShotDesc& shot, float tSim, float dtStep, const glm::vec3& camPos) {
    if (camSpring.blastFired.size() != shotBlasts.size()) camSpring.reset(shotBlasts.size());
    if (shot.springShakeGain > 1e-4f) {
        constexpr float cSound = 343.f;
        for (size_t i = 0; i < shotBlasts.size(); ++i) {
            if (camSpring.blastFired[i]) continue;
            const BlastDesc& b = shotBlasts[i];
            glm::vec3 fromBlast = camPos - b.pos;
            float dist = std::max(glm::length(fromBlast), 2.f);
            float arrival = b.time + dist / cSound;
            if (tSim >= arrival) {
                camSpring.blastFired[i] = 1u;
                float energy = std::max(b.impulse, 8.f) * (b.isDent ? 0.55f : 1.0f);
                float atten = 1.f / std::pow(std::max(dist * 0.08f, 0.7f), 1.35f);
                float amp = std::clamp(shot.springShakeGain * (energy / 20.f) * atten, 0.f, 2.2f);
                uint32_t hSeed = (uint32_t)(i * 1973u + (uint32_t)shot.camSeed * 9277u + 137u);
                float hx = springHash(hSeed);
                float hy = springHash(hSeed + 17u);
                float hz = springHash(hSeed + 53u);
                glm::vec3 pushDir = fromBlast / dist;
                camSpring.posVel += (pushDir * 0.70f + glm::vec3(hx, 0.35f + 0.50f * hy, hz) * 0.55f) * (5.2f * amp);
                camSpring.rotVel += glm::vec3(0.45f + 0.55f * hx, 0.75f * hy, 0.95f * hz) * (1.25f * amp);
            }
        }
    }
    if (dtStep <= 1e-6f) return;
    // Sub-stepped damped harmonic oscillator (omega = 28 rad/s, zeta = 0.28): unconditionally stable at both N=1 and N=8
    constexpr float omega = 28.f;
    constexpr float zeta = 0.28f;
    constexpr float k = omega * omega;
    constexpr float c = 2.f * zeta * omega;
    int subSteps = std::clamp((int)std::ceil(dtStep / 0.004f), 1, 64);
    float h = dtStep / (float)subSteps;
    for (int s = 0; s < subSteps; ++s) {
        glm::vec3 accP = -k * camSpring.pos - c * camSpring.posVel;
        camSpring.posVel += accP * h;
        camSpring.pos += camSpring.posVel * h;
        glm::vec3 accR = -k * camSpring.rot - c * camSpring.rotVel;
        camSpring.rotVel += accR * h;
        camSpring.rot += camSpring.rotVel * h;
    }
    float pLen = glm::length(camSpring.pos);
    if (pLen > 0.90f) camSpring.pos *= (0.90f / pLen);
    camSpring.rot = glm::clamp(camSpring.rot, glm::vec3(-0.16f), glm::vec3(0.16f));
}

void Renderer::applyCameraRig(const ShotDesc& shot, CameraState& cam, float tOcean) const {
    glm::vec3 toT = cam.target - cam.pos;
    float focusLen = std::max(glm::length(toT), 0.1f);
    glm::vec3 fwd = toT / focusLen;
    glm::vec3 worldUp(0.f, 1.f, 0.f);
    glm::vec3 right = glm::length(glm::cross(fwd, worldUp)) > 1e-4f
                          ? glm::normalize(glm::cross(fwd, worldUp))
                          : glm::vec3(1.f, 0.f, 0.f);

    if (glm::dot(camSpring.pos, camSpring.pos) > 1e-10f) {
        cam.pos += camSpring.pos;
        cam.target += camSpring.pos;
    }
    if (glm::dot(camSpring.rot, camSpring.rot) > 1e-10f) {
        glm::mat4 R = glm::rotate(glm::mat4(1.f), camSpring.rot.y, worldUp) *
                      glm::rotate(glm::mat4(1.f), camSpring.rot.x, right);
        glm::vec3 newFwd = glm::normalize(glm::vec3(R * glm::vec4(fwd, 0.f)));
        cam.target = cam.pos + newFwd * focusLen;
        cam.dutchDeg += glm::degrees(camSpring.rot.z);
    }
    if (std::fabs(shot.oceanRollDeg) > 1e-4f) {
        float phase = (float)(shot.camSeed % 97) * 0.37f;
        cam.dutchDeg += shot.oceanRollDeg * (0.65f * std::sin(tOcean * 0.85f + phase) +
                                             0.35f * std::sin(tOcean * 1.43f + phase * 1.7f + 1.1f));
    }
    if (shot.ocean.enabled) {
        float h = sampleOceanHeight(cam.pos.x, cam.pos.z);
        float minY = h + 1.6f;
        if (cam.pos.y < minY) {
            cam.target.y += (minY - cam.pos.y) * 0.6f;
            cam.pos.y = minY;
        }
    }
}

void Renderer::renderFrame(const ShotDesc& shot, int frame, std::vector<DrawRuntime>& draws, uint32_t debrisOffset,
                           bool outputFrame) {
    const float dtCam = 1.f / (float)scene.fps;
    const int local = frame - shot.startFrame;
    const bool first = local == 0;
    const int N = std::clamp(opt.subframes > 0 ? opt.subframes : shot.subframes, 1, 32);
    const float shutterDeg = std::clamp(opt.shutterAngle > 0.f ? opt.shutterAngle : shot.shutterAngle, 1.f, 360.f);
    const float frameStartCam = local * dtCam;
    const float shutter = (shutterDeg / 360.f) * dtCam;
    const float dCamOpen = shutter / (float)N;

    auto evalCamSafe = [&](float tC) -> CameraState {
        CameraState c = evalCamera(shot, tC);
        if (shot.ocean.enabled) {  // keep a low camera riding above the swell instead of dipping under it
            float h = sampleOceanHeight(c.pos.x, c.pos.z);
            float minY = h + 1.6f;
            if (c.pos.y < minY) {
                c.target.y += (minY - c.pos.y) * 0.6f;
                c.pos.y = minY;
            }
        }
        return c;
    };

    // Fast physics-only pre-roll when frame < opt.firstFrame (preserves exact determinism without GPU shading)
    if (!outputFrame) {
        glm::mat4 lastVpm = prevViewProj;
        if (N == 1) {
            const float simScale = evalSimTimeScale(shot, first ? 0.f : (local - 0.5f) * dtCam);
            const float dtSim = std::max(simScale * dtCam, 1e-5f);
            if (!first) {
                shotSimTime += dtSim;
                shotOceanTime += dtSim;
            }
            if (shot.ocean.enabled) dispatchOcean(shot, shotOceanTime, dtSim);
            CameraState cam = evalCamSafe(frameStartCam);
            glm::vec3 fwd = glm::normalize(cam.target - cam.pos);
            stepSim(shot, frame, draws, debrisOffset, shotSimTime, dtSim, shotOceanTime, first, /*recordStats=*/true,
                    /*updateOcean=*/false, cam.pos, fwd);
            applyCameraRig(shot, cam, shotOceanTime);
            glm::vec3 upR(0, 1, 0);
            if (std::fabs(cam.dutchDeg) > 1e-4f) {
                glm::vec3 fR = glm::normalize(cam.target - cam.pos);
                upR = glm::vec3(glm::rotate(glm::mat4(1.f), glm::radians(cam.dutchDeg), fR) * glm::vec4(0, 1, 0, 0));
            }
            glm::mat4 view = glm::lookAt(cam.pos, cam.target, upR);
            glm::mat4 proj = glm::perspective(glm::radians(cam.fov), (float)W / (float)H, 0.1f, 3000.f);
            proj[1][1] *= -1.f;
            lastVpm = proj * view;
        } else {
            for (int s = 0; s < N; ++s) {
                float tCamS = frameStartCam + ((float)s + 0.5f) * dCamOpen;
                float dCamStep = (s == 0) ? (0.5f * dCamOpen) : dCamOpen;
                float dtSimS = std::max(evalSimTimeScale(shot, tCamS) * dCamStep, 1e-5f);
                shotSimTime += dtSimS;
                shotOceanTime += dtSimS;
                if (shot.ocean.enabled) dispatchOcean(shot, shotOceanTime, dtSimS);
                CameraState cam = evalCamSafe(tCamS);
                glm::vec3 fwd = glm::normalize(cam.target - cam.pos);
                stepSim(shot, frame, draws, debrisOffset, shotSimTime, dtSimS, shotOceanTime, first && s == 0,
                        /*recordStats=*/(s == N - 1), /*updateOcean=*/false, cam.pos, fwd);
                if (s == N - 1) {
                    applyCameraRig(shot, cam, shotOceanTime);
                    glm::vec3 upR(0, 1, 0);
                    if (std::fabs(cam.dutchDeg) > 1e-4f) {
                        glm::vec3 fR = glm::normalize(cam.target - cam.pos);
                        upR = glm::vec3(glm::rotate(glm::mat4(1.f), glm::radians(cam.dutchDeg), fR) * glm::vec4(0, 1, 0, 0));
                    }
                    glm::mat4 view = glm::lookAt(cam.pos, cam.target, upR);
                    glm::mat4 proj = glm::perspective(glm::radians(cam.fov), (float)W / (float)H, 0.1f, 3000.f);
                    proj[1][1] *= -1.f;
                    lastVpm = proj * view;
                }
            }
            // Shutter-closed catch-up: exact 1/fps elapsed per output frame
            const float dCamClosed = std::max(0.f, dtCam - ((float)N - 0.5f) * dCamOpen);
            if (dCamClosed > 1e-6f) {
                const int closedSteps = 2;
                const float stepCam = dCamClosed / (float)closedSteps;
                float tc = frameStartCam + ((float)N - 0.5f) * dCamOpen;
                for (int cs = 0; cs < closedSteps; ++cs) {
                    float tMid = tc + 0.5f * stepCam;
                    float dtSimC = std::max(evalSimTimeScale(shot, tMid) * stepCam, 1e-5f);
                    shotSimTime += dtSimC;
                    shotOceanTime += dtSimC;
                    if (shot.ocean.enabled) dispatchOcean(shot, shotOceanTime, dtSimC);
                    CameraState cC = evalCamSafe(tMid);
                    glm::vec3 fC = glm::normalize(cC.target - cC.pos);
                    stepSim(shot, frame, draws, debrisOffset, shotSimTime, dtSimC, shotOceanTime, false,
                            /*recordStats=*/false, /*updateOcean=*/false, cC.pos, fC);
                    tc += stepCam;
                }
            }
        }
        prevViewProj = lastVpm;
        return;
    }

    // ---------------------------------------------------------------- output frame: 1x legacy OR Nx shutter accumulation
    auto tFrameStart = std::chrono::steady_clock::now();
    for (int s = 0; s < N; ++s) {
        const bool isFinal = (s == N - 1);
        float tCam = frameStartCam;
        float dtSim = 0.f;
        if (N == 1) {
            const float simScale = evalSimTimeScale(shot, first ? 0.f : (local - 0.5f) * dtCam);
            dtSim = std::max(simScale * dtCam, 1e-5f);
            if (!first) {
                shotSimTime += dtSim;
                shotOceanTime += dtSim;
            }
        } else {
            tCam = frameStartCam + ((float)s + 0.5f) * dCamOpen;
            float dCamStep = (s == 0) ? (0.5f * dCamOpen) : dCamOpen;
            dtSim = std::max(evalSimTimeScale(shot, tCam) * dCamStep, 1e-5f);
            shotSimTime += dtSim;
            shotOceanTime += dtSim;
        }
        const float tSim = shotSimTime;
        const float tOcean = shotOceanTime;

        // 1. Ocean FFT + simulation step at sub-frame time
        if (shot.ocean.enabled) dispatchOcean(shot, tOcean, dtSim);
        CameraState cam = evalCamSafe(tCam);
        glm::vec3 fwd = glm::normalize(cam.target - cam.pos);
        stepSim(shot, frame, draws, debrisOffset, tSim, dtSim, tOcean, first && s == 0, /*recordStats=*/isFinal,
                /*updateOcean=*/false, cam.pos, fwd, /*stepFoliage=*/false);
        applyCameraRig(shot, cam, tOcean);
        fwd = glm::normalize(cam.target - cam.pos);

        // 2. Camera optics: Dutch roll, Halton(5,7) thin-lens bokeh DoF (off-axis skewed frustum), Halton(2,3) SSAA
        glm::vec3 baseUp(0.f, 1.f, 0.f);
        if (std::fabs(cam.dutchDeg) > 1e-4f) {
            baseUp = glm::vec3(glm::rotate(glm::mat4(1.f), glm::radians(cam.dutchDeg), fwd) * glm::vec4(0.f, 1.f, 0.f, 0.f));
        }
        glm::vec3 right = glm::normalize(glm::cross(fwd, baseUp));
        glm::vec3 camUp = glm::cross(right, fwd);

        const uint32_t sampleIdx = (uint32_t)(frame * N + s);
        const uint32_t hIdx = sampleIdx + 1u;
        float effFStop = opt.fStop > 0.f ? opt.fStop : cam.fStop;
        float effFocalDist = opt.focalDist > 0.f ? opt.focalDist
                           : (cam.focalDistance > 0.f ? cam.focalDistance : glm::length(cam.target - cam.pos));
        effFocalDist = std::max(effFocalDist, 0.5f);
        float effFocalMm = cam.focalMm > 0.f ? cam.focalMm : (12.f / std::tan(glm::radians(cam.fov) * 0.5f));
        float apertureR = (N > 1 && effFStop > 0.01f) ? (effFocalMm * 0.001f) / (2.f * effFStop) : 0.f;
        glm::vec2 lensOff = apertureR > 0.f ? (concentricDisk(halton(hIdx, 5), halton(hIdx, 7)) * apertureR) : glm::vec2(0.f);
        glm::vec3 eyePos = cam.pos + right * lensOff.x + camUp * lensOff.y;
        glm::vec3 eyeTarget = cam.target + right * lensOff.x + camUp * lensOff.y;

        glm::mat4 view = glm::lookAt(eyePos, eyeTarget, camUp);
        glm::mat4 proj = glm::perspective(glm::radians(cam.fov), (float)W / (float)H, 0.1f, 3000.f);
        proj[1][1] *= -1.f;
        if (apertureR > 0.f) {
            proj[2][0] += -proj[0][0] * (lensOff.x / effFocalDist);
            proj[2][1] += -proj[1][1] * (lensOff.y / effFocalDist);
        }
        if (N > 1) {
            proj[2][0] += (halton(hIdx, 2) - 0.5f) * (2.f / (float)W);
            proj[2][1] += (halton(hIdx, 3) - 0.5f) * (2.f / (float)H);
        }
        glm::mat4 vpm = proj * view;
        if (first && s == 0) prevViewProj = vpm;

        const LightingDesc& L = shot.lighting;
        const LookDesc& K = scene.look;
        glm::vec3 keyDir = L.rim ? L.rimDir : L.sunDir;   // shadows follow the key light (rim backlight when present)
        if (N > 1 && shot.sunJitterDeg > 0.f) {
            glm::vec3 kUp = std::fabs(keyDir.y) > 0.95f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
            glm::vec3 kT = glm::normalize(glm::cross(kUp, keyDir));
            glm::vec3 kB = glm::cross(keyDir, kT);
            glm::vec2 sd = concentricDisk(halton(hIdx, 11), halton(hIdx, 13)) * glm::radians(shot.sunJitterDeg * 0.5f);
            keyDir = glm::normalize(keyDir + kT * sd.x + kB * sd.y);
        }
        glm::vec3 up = std::fabs(keyDir.y) > 0.95f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
        // ---- cascaded shadow maps: 4 cascades (all 4 tiles of 2x2 atlas), practical splits + exact texelWorld
        const float nearP = 0.1f, tanH = std::tan(glm::radians(cam.fov) * 0.5f), aspect = (float)W / (float)H;
        const uint32_t tilesPerRow = 2, tile = (uint32_t)scene.shadowMapSize / tilesPerRow;
        float splits[CSM_CASCADES + 1];
        splits[0] = nearP;
        for (int i = 1; i <= CSM_CASCADES; ++i) {
            float f = (float)i / CSM_CASCADES;
            splits[i] = CSM_LAMBDA * nearP * std::pow(CSM_MAX_DIST / nearP, f) + (1.f - CSM_LAMBDA) * (nearP + (CSM_MAX_DIST - nearP) * f);
        }
        auto fitCascade = [&](float d0, float d1, uint32_t res, float& outTexelWorld) {
            glm::vec3 c[8];
            int k = 0;
            for (float d : {d0, d1})
                for (int sy : {-1, 1})
                    for (int sx : {-1, 1})
                        c[k++] = eyePos + fwd * d + right * (sx * d * tanH * aspect) + camUp * (sy * d * tanH);
            glm::vec3 center(0.f);
            for (auto& p : c) center += p / 8.f;
            float r = 0.f;
            for (auto& p : c) r = std::max(r, glm::length(p - center));
            r = std::ceil(r * 8.f) / 8.f;                       // fixed size per slice: no shimmering
            glm::mat4 lview = glm::lookAt(center + keyDir * (r + 500.f), center, up);
            float texel = 2.f * r / (float)res;
            outTexelWorld = texel;
            glm::vec4 o = lview * glm::vec4(center, 1.f);
            lview = glm::translate(glm::mat4(1), glm::vec3(-std::fmod(o.x, texel), -std::fmod(o.y, texel), 0.f)) * lview;
            return glm::ortho(-r, r, -r, r, 1.f, 2.f * r + 1000.f) * lview;
        };
        glm::mat4 csm[CSM_CASCADES];
        glm::vec4 csmTexelWorld(0.f);
        for (int i = 0; i < CSM_CASCADES; ++i) csm[i] = fitCascade(splits[i], splits[i + 1], tile, csmTexelWorld[i]);
        float dummyTexel = 0.f;
        glm::mat4 lvp = fitCascade(nearP, CSM_MAX_DIST, tile, dummyTexel);   // union of all cascades: meshlet shadow culling

        FrameUBO u{};
        u.viewProj = vpm;
        u.prevViewProj = prevViewProj;
        u.invViewProj = glm::inverse(vpm);
        u.lightViewProj = lvp;
        float flash = lightningFlash(L, tSim) * L.lightningIntensity * 0.15f;
        float effExposure = L.exposure * std::exp2(K.exposureEv);
        float effBloomStr = K.bloomStrength >= 0.f ? K.bloomStrength : (L.bloomStrength * K.bloomStrengthMul);
        float effBloomThr = K.bloomThreshold >= 0.f ? K.bloomThreshold : L.bloomThreshold;
        float effVignette = K.vignette >= 0.f ? K.vignette : scene.vignette;
        float effGrain = K.grain >= 0.f ? K.grain : scene.grain;
        float skyHorizonLuma = glm::dot(L.skyHorizon, glm::vec3(0.2126f, 0.7152f, 0.0722f));
        // Night / dark-sky shots use the procedural atmospheric night sky + baked IBL instead of a daytime scene HDRI
        bool shotUsesHdri = ibl.enabled && (L.rim || skyHorizonLuma > 0.15f);
        float iblMul = shotUsesHdri ? (L.hdriIntensity * K.iblIntensityMul) : K.iblIntensityMul;
        u.camPos = glm::vec4(eyePos, tOcean);
        u.sunDir = glm::vec4(L.sunDir, L.sunIntensity * K.sunIntensityMul);
        u.sunColor = glm::vec4(L.sunColor, flash);
        u.hdriParams = glm::vec4(L.hdriRotation, iblMul, shotUsesHdri ? 1.f : 2.f, (float)ibl.prefilterMips);
        u.rimDir = glm::vec4(L.rimDir, L.rim ? (L.rimIntensity * K.rimIntensityMul) : 0.f);
        u.rimColor = glm::vec4(L.rimColor, ibl.range);
        u.keyDir = glm::vec4(keyDir, 0.f);
        u.postParams = glm::vec4(effVignette, effGrain, (float)BLOOM_LEVELS, K.bloomKnee);
        for (int i = 0; i < CSM_CASCADES; ++i) u.csm[i] = csm[i];
        u.csmSplits = glm::vec4(splits[1], splits[2], splits[3], splits[4]);
        u.csmParams = glm::vec4((float)tilesPerRow, (float)tile, 0.12f, K.shadowSoftness);
        u.csmTexelWorld = csmTexelWorld;
        u.skyZenith = glm::vec4(L.skyZenith, L.cloudiness);
        u.skyHorizon = glm::vec4(L.skyHorizon, L.rain);
        u.fogColor = glm::vec4(L.fogColor, L.fogDensity * K.fogDensityMul);
        u.fogParams = glm::vec4(L.fogFalloff, effExposure, effBloomStr, effBloomThr);
        u.screen = glm::vec4((float)W, (float)H, 1.f / W, 1.f / H);
        u.oceanParams = glm::vec4(oceanPatchA, shot.ocean.enabled ? 1.f : 0.f, shot.ocean.foam * K.foamStrength,
                                  shot.ocean.choppiness);
        u.oceanDeep = glm::vec4(shot.ocean.deep * K.deepColorTint, shot.ocean.amplitude);
        // Module 5: Vivid turquoise backlit wave-crest subsurface scattering on steep storm swells
        glm::vec3 crestSSS = glm::mix(shot.ocean.sss, glm::vec3(0.02f, 0.44f, 0.38f), 0.70f);
        u.oceanSSS = glm::vec4(crestSSS * K.sssStrength, K.glintSharpness);
        u.oceanWind = glm::vec4(shot.ocean.windDir.x, shot.ocean.windDir.y, shot.ocean.windSpeed, K.ssrStrength);
        u.lookLight = glm::vec4(K.contactShadowStrength, K.contactShadowLength, K.gtaoStrength, K.gtaoRadius);
        u.lookAtmo = glm::vec4(K.mieG, K.mieIntensity, K.godRaysStrength, K.godRaysDensity);
        u.lookMat = glm::vec4(K.microDetailStrength, K.microDetailScale, K.waterlineWetness, K.wetClearcoatStrength);
        u.lookMat2 = glm::vec4(K.specularAaStrength, K.subsurfaceStrength, K.haloStrength, K.autoExposure);
        u.lookColorA = glm::vec4((float)K.tonemap, lutLoaded ? K.lutStrength : 0.f, K.temperature, K.tint);
        u.lookColorB = glm::vec4(K.contrast, K.saturation, K.vibrance, K.halationStrength);
        u.lookLift = glm::vec4(K.lift, K.chromaticAberration);
        u.lookGamma = glm::vec4(K.gamma, K.sharpen);
        u.lookGain = glm::vec4(K.gain, 0.f);
        u.lookShadowTint = glm::vec4(K.shadowTint, 0.f);
        u.lookHighTint = glm::vec4(K.highlightTint, 0.f);
        u.subframeParams = glm::vec4((float)s, (float)N, apertureR, effFocalDist);
        u.sampleInfo = glm::ivec4((int)sampleIdx, 0, 0, 0);
        u.cinemaParams = glm::vec4(K.ssgiStrength, K.halationThreshold, K.anamorphicBloom, 0.f);
        {
            glm::vec3 wDir = scene.wind.specified
                                 ? scene.wind.dir
                                 : (shot.ocean.enabled ? glm::vec3(shot.ocean.windDir.x, 0.f, shot.ocean.windDir.y)
                                                       : scene.wind.dir);
            float wLen = glm::length(wDir);
            wDir = wLen > 1e-4f ? (wDir / wLen) : glm::vec3(0.85f, 0.f, 0.52f);
            float wSpeed = scene.wind.specified ? scene.wind.speed
                                                : (shot.ocean.enabled ? shot.ocean.windSpeed : scene.wind.speed);
            u.windParamsA = glm::vec4(wDir, wSpeed);
            u.windParamsB = glm::vec4(scene.wind.gustSpeed, scene.wind.gustFreq, scene.wind.gustStrength,
                                      scene.wind.foliageSway);
            u.tsushimaStyle = glm::vec4((float)scene.renderStyle, K.painterlyStrength, K.godraySteps, K.fogMidDist);
            u.tsushimaFog = glm::vec4(K.distantSilhouetteColor, K.distantSilhouetteStrength);
        }
        {   // Character Module 2: evaluate per-slot SDF facial emotion tracks at exact sub-frame tCam
            FaceKeyDesc defFace{};
            for (int fs = 0; fs < 4; ++fs) {
                u.faceParams[fs][0] = glm::vec4(defFace.eyeOpen, defFace.squintLower, defFace.pupilScale, defFace.browHeight);
                u.faceParams[fs][1] = glm::vec4(defFace.gazeXY.x, defFace.gazeXY.y, defFace.browTilt, defFace.browFurrow);
                u.faceParams[fs][2] = glm::vec4(defFace.mouthCurve, defFace.mouthOpen, defFace.mouthWidth, defFace.browShadow);
                u.faceParams[fs][3] = glm::vec4(defFace.tearLevel, defFace.blushIntensity, defFace.microTremor, tCam);
            }
            for (const FaceTrackDesc& tr : shot.faceEmotions) {
                if (tr.slot < 0 || tr.slot >= 4) continue;
                FaceKeyDesc fk = evalFaceEmotion(tr, tCam);
                u.faceParams[tr.slot][0] = glm::vec4(fk.eyeOpen, fk.squintLower, fk.pupilScale, fk.browHeight);
                u.faceParams[tr.slot][1] = glm::vec4(fk.gazeXY.x, fk.gazeXY.y, fk.browTilt, fk.browFurrow);
                u.faceParams[tr.slot][2] = glm::vec4(fk.mouthCurve, fk.mouthOpen, fk.mouthWidth, fk.browShadow);
                u.faceParams[tr.slot][3] = glm::vec4(fk.tearLevel, fk.blushIntensity, fk.microTremor, tCam);
            }
        }
        u.bgMatteParamsA = glm::vec4(bgMatteLoaded ? 1.f : 0.f, scene.bgMatte.yawOffset,
                                     scene.bgMatte.pitchMin, scene.bgMatte.pitchMax);
        u.bgMatteParamsB = glm::vec4(scene.bgMatte.intensity, scene.bgMatte.fogBlend,
                                     scene.bgMatte.yawSpan, 0.f);
        u.rcParamsA = glm::vec4(rc.enabled() ? 1.f : 0.f, scene.rc.strength, (float)scene.rc.cascades,
                                scene.rc.bounceFeedback);
        u.rcVolMin = glm::vec4(scene.rc.volumeMin, scene.pcss ? 1.f : 0.f);
        u.rcVolMax = glm::vec4(scene.rc.volumeMax, (float)scene.paintMode);
        u.froxelParams = glm::vec4(froxels.enabled() ? 1.f : 0.f, scene.froxel.maxDist,
                                   (float)froxels.gridDim().z, 0.5f);
        u.cloudParamsA = glm::vec4(volClouds.enabled() ? 1.f : 0.f, scene.clouds.coverage, scene.clouds.baseAlt,
                                   scene.clouds.topAlt);
        u.cloudParamsB = glm::vec4((float)scene.clouds.steps, scene.clouds.density, scene.clouds.silverLining,
                                   scene.clouds.shadowStrength);
        if (rc.enabled() && s == 0) updateRcProxies(shot, draws, tSim);
        if (shot.ocean.enabled && shot.ocean.coastalShoreline && anyCoastal) {
            glm::vec2 cSpan = glm::max(shot.ocean.coastSpan, glm::vec2(16.f));
            glm::vec2 cMin = shot.ocean.coastCenter - cSpan * 0.5f;
            u.coastalParamsA = glm::vec4(1.f, shot.ocean.seaLevel, shot.ocean.foamBoost, shot.ocean.depthScale);
            u.coastalParamsB = glm::vec4(cMin.x, cMin.y, 1.f / cSpan.x, 1.f / cSpan.y);
            u.coastalAbsorption = glm::vec4(shot.ocean.absorption, shot.ocean.clarity);
            u.coastalScatter = glm::vec4(shot.ocean.scatterColor, coastalShoreSign);
            u.coastalSeabed = glm::vec4(shot.ocean.seabedColor, shot.ocean.amplitude);
        } else {
            u.coastalParamsA = glm::vec4(0.f);
        }
        {
            std::vector<const VolumeDesc*> vols;
            for (auto& v : shot.volumes) {
                bool hybridCore = (v.kind == 1 && smoke.enabled());
                if (tSim >= v.startTime && (v.kind != 0 || loadedVolume == v.grid) &&
                    (!hybridCore || (tSim - v.startTime) < 2.2f))
                    vols.push_back(&v);
            }
            std::sort(vols.begin(), vols.end(), [&](const VolumeDesc* a, const VolumeDesc* b) {
                return glm::length((a->bmin + a->bmax) * 0.5f - eyePos) > glm::length((b->bmin + b->bmax) * 0.5f - eyePos);
            });
            if (vols.size() > (size_t)MAX_VOLUMES) vols.erase(vols.begin(), vols.end() - MAX_VOLUMES);  // keep nearest
            for (size_t i = 0; i < vols.size(); ++i) {
                const VolumeDesc& V = *vols[i];
                bool hybridCore = (V.kind == 1 && smoke.enabled());
                u.volA[i] = glm::vec4(V.bmin, V.density);
                u.volB[i] = glm::vec4(V.bmax, (float)V.kind);
                u.volC[i] = glm::vec4(V.albedo, V.emissionStrength);
                u.volD[i] = glm::vec4(V.emission, tSim - V.startTime);
                u.volE[i] = glm::vec4(V.seed, V.riseSpeed, hybridCore ? 1.f : 0.f, 0.f);
            }
            u.counts.z = (int)vols.size();
        }
        // Bypass screen-space motion blur when physical sub-frame accumulation is active (N >= 2; >=4 cinema standard)
        u.mbParams = glm::vec4(shot.mbStrength, (float)shot.mbSamples, (N == 1 && shot.motionBlur && !first) ? 1.f : 0.f, dtCam);
        int nl = 0;
        for (size_t i = 0; i < L.lights.size() && nl < MAX_LIGHTS; ++i) {
            const PointLight& p = L.lights[i];
            if (tSim < p.startTime) continue;
            float k = 1.f + p.flicker * (std::sin(tOcean * 17.3f + i * 3.1f) * 0.5f + std::sin(tOcean * 31.7f + i) * 0.35f +
                                         std::sin(tOcean * 7.1f + i * 1.7f) * 0.4f);
            if (p.decay > 0.f) {
                k = std::exp(-(tSim - p.startTime) * p.decay) * (1.f + p.flicker * std::sin(tOcean * 43.f + i));
                if (k < 0.01f) continue;
            } else if (p.startTime > 0.f) k *= 1.f + 3.f * std::exp(-(tSim - p.startTime) * 4.f);
            if (p.beacon) k *= 0.85f + 0.15f * std::sin(tOcean * 2.0f);
            u.lightPos[nl] = glm::vec4(p.pos, p.radius);
            u.lightColor[nl] = glm::vec4(p.color * p.intensity * std::max(k, 0.f), p.beacon ? 1.f : 0.f);
            ++nl;
        }
        u.counts.x = nl;
        {   // moving ships drive hull foam + Kelvin wakes; stationary hulls/piers/rocks (wake=true) get shoreline foam (speed=0)
            auto* inst = (InstanceGPU*)instances.mapped;
            int nw = 0;
            for (auto& r : draws) {
                if (tSim < r.desc->visibleFrom || tSim >= r.desc->visibleUntil) continue;
                float spd = glm::length(r.desc->velocity);
                bool movingShip = r.desc->floatOnOcean && spd >= 0.1f;
                if (!movingShip && !r.desc->wake) continue;
                const GpuMesh& m = meshes.at(r.desc->mesh);
                glm::vec3 ext = m.bmax - m.bmin;
                if (movingShip && ext.z < 15.f) continue;
                if (!movingShip && std::max(ext.x, ext.z) < 2.f) continue;
                for (size_t i = 0; i < r.base.size() && nw < MAX_WAKES; ++i) {
                    const glm::mat4& M = inst[r.firstInstance + i].model;
                    glm::vec3 p = glm::vec3(M * glm::vec4((m.bmin.x + m.bmax.x) * 0.5f, 0.f, (m.bmin.z + m.bmax.z) * 0.5f, 1.f));
                    glm::vec3 h = glm::vec3(M * glm::vec4(0, 0, 1, 0));
                    glm::vec2 hd = glm::length(glm::vec2(h.x, h.z)) > 1e-4f ? glm::normalize(glm::vec2(h.x, h.z)) : glm::vec2(0, 1);
                    float sx = glm::length(glm::vec3(M[0])), sz = glm::length(glm::vec3(M[2]));
                    u.wakeA[nw] = glm::vec4(p.x, p.z, hd.x, hd.y);
                    u.wakeB[nw] = glm::vec4(ext.z * 0.5f * sz, ext.x * 0.5f * sx * (movingShip ? 0.62f : 0.55f), spd, 0.f);
                    ++nw;
                }
            }
            std::vector<WakeShipInfo> dw;
            destruction.collectWakes(dw);
            for (const WakeShipInfo& w : dw) {
                if (nw >= MAX_WAKES) break;
                u.wakeA[nw] = glm::vec4(w.posXZ.x, w.posXZ.y, w.headingXZ.x, w.headingXZ.y);
                u.wakeB[nw] = glm::vec4(w.halfLen, w.halfBeam, w.speed, 0.f);
                ++nw;
            }
            u.wakeCount = glm::ivec4(nw, 0, 0, 0);
        }
        u.counts.y = frame;
        std::memcpy(ubo.mapped, &u, sizeof(u));
        // Match IBL cubemaps once per shot (procedural sky IBL for night/non-HDRI shots; external HDRI for daylight/storm-break)
        if (!shotIblReady) {
            if (!shotUsesHdri) ibl.bakeProcedural(vk, ubo.buffer, opt.shaderDir);
            else if (ibl.procBaked) ibl.bakeHdri(vk, opt.shaderDir);
            shotIblReady = true;
        }
        std::vector<SplashEvent> allSplashes = physics.splashEvents();
        allSplashes.insert(allSplashes.end(), gpuSplashes.begin(), gpuSplashes.end());
        smoke.update(shot, tSim, eyePos, allSplashes);

        // Update active 6-frame (0..0.25 s) supersonic refractive shockwaves
        uint32_t activeShockwaves = 0u;
        if (auto* sw = (ShockwaveBufGPU*)shockwaveBuf.mapped) {
            for (const BlastDesc& b : shotBlasts) {
                if (activeShockwaves >= 8u) break;
                float age = tSim - b.time;
                if (age > 0.002f && age < 0.25f) {
                    sw->worldPosAge[activeShockwaves] = glm::vec4(b.pos, age);
                    sw->params[activeShockwaves] = glm::vec4(0.25f, b.isDent ? 0.65f : 1.0f, 44.f, std::max(b.radius, 2.f));
                    ++activeShockwaves;
                }
            }
            sw->countPad = glm::uvec4(activeShockwaves, 0u, 0u, 0u);
        }

        // ---------------------------------------------------------------- record sub-frame
        FrameWriter::Slot* outSlot = isFinal ? &frameWriter.acquireSlot() : nullptr;
        const uint32_t vcacheSlot = outSlot ? (outSlot->index % 4u) : 4u;
        if (!vcacheMeshes.empty()) {
            for (auto& r : draws) {
                if (r.desc->vcache.empty()) continue;
                if (tSim < r.desc->visibleFrom || tSim >= r.desc->visibleUntil) continue;
                auto it = vcacheMeshes.find(r.desc->mesh + "|" + r.desc->vcache);
                if (it != vcacheMeshes.end() && it->second.valid()) {
                    it->second.update(tSim, vcacheSlot);
                }
            }
        }
        const PyChar2DDesc* py2dOv = shot.pyChar2dOverride.overridePresent ? &shot.pyChar2dOverride : nullptr;
        if (pyChar2d.enabled()) {
            pyChar2d.updateFrame(py2dOv, tSim, std::max(0.f, tSim - dtSim), cam.pos, vcacheSlot);
        }
        VkCommandBuffer cb = outSlot ? outSlot->cb : simCb;
        VkFence fence = outSlot ? outSlot->fence : simFence;
        vk.beginCommandBuffer(cb);

        // ---------------------------------------------------------------- meshlet culling + LOD (compute)
        const float tanHalf = std::tan(glm::radians(cam.fov) * 0.5f);
        if (!heroes.empty()) {
            vkCmdFillBuffer(cb, cullStats.buffer, 0, VK_WHOLE_SIZE, 0);
            VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
            struct CullPC {
                glm::mat4 viewProj;
                glm::vec4 camPos, params;
                glm::uvec4 ids;
                glm::vec4 meshSphere;
            };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, clusterCull.pipeline);
            for (auto& h : heroes) {
                if (!h.meshlet) continue;
                uint32_t total = h.gpu.slots * h.instanceCount;
                for (int pass = 0; pass < 2; ++pass) {
                    CullPC pc{pass == 0 ? vpm : lvp, glm::vec4(eyePos, pass == 0 ? 1.f : 0.f),
                              glm::vec4((float)H / (2.f * tanHalf), scene.lodErrorPixels, (float)h.gpu.slots, (float)h.instanceCount),
                              glm::uvec4(h.instanceBase, (uint32_t)h.gpu.cpu.tiers.size(), pass == 0 ? 0u : 16u, 0u),
                              h.gpu.cpu.sphere};
                    VkDescriptorSet set = clusterCull.sets[pass == 0 ? h.cullSetCamera : h.cullSetShadow];
                    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, clusterCull.layout, 0, 1, &set, 0, nullptr);
                    vkCmdPushConstants(cb, clusterCull.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cb, groups(total, 64), 1, 1);
                }
            }
            VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                                  VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_HOST_READ_BIT);
        }
        // Tsushima Module 2: GPU frustum + terrain density cull for 196,608 pampas grass blades
        if (grass.enabled()) grass.cull(cb);

        auto drawScene = [&](bool shadowPass) {
            VkDescriptorSet sets[3] = {frameSet, VK_NULL_HANDLE, instanceSet};
            VkDeviceSize zero = 0;
            const VkShaderStageFlags gfxPcStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            auto makeMaterialPC = [&](const std::string& material, const glm::vec3& tintMul) -> GfxMaterialPC {
                auto mi = scene.materials.find(material);
                GfxMaterialPC pc{};
                if (mi != scene.materials.end()) {
                    pc.tint = glm::vec4(mi->second.tint * tintMul, mi->second.windSway);
                    float matTag = mi->second.faceSdf ? float(mi->second.faceSlot + 1)
                                                      : (mi->second.charShading ? -1.f : 0.f);
                    pc.emissive = glm::vec4(mi->second.emissive, matTag);
                    pc.pbrParams = glm::vec4(mi->second.roughnessScale, mi->second.metallicScale,
                                             mi->second.normalStrength, mi->second.subsurface);
                    pc.pomParams = glm::vec4(mi->second.pomScale, 8.f, 20.f, 0.f);
                    pc.procParams = glm::vec4((float)mi->second.proceduralMaterial, mi->second.procScale,
                                              mi->second.procWeathering, mi->second.procStrength);
                } else {
                    pc.tint = glm::vec4(tintMul, 0.f);
                    pc.emissive = glm::vec4(0.f);
                    pc.pbrParams = glm::vec4(0.784f, 0.f, 1.f, 0.f);
                    pc.pomParams = glm::vec4(0.f, 8.f, 16.f, 0.f);
                    pc.procParams = glm::vec4(0.f, 1.f, 0.5f, 1.f);
                }
                return pc;
            };
            auto pushDefaultPC = [&]() {
                GfxMaterialPC pc{};
                pc.tint = glm::vec4(1.f, 1.f, 1.f, 0.f);
                pc.emissive = glm::vec4(0.f);
                pc.pbrParams = glm::vec4(0.784f, 0.f, 1.f, 0.f);
                pc.pomParams = glm::vec4(0.f, 8.f, 16.f, 0.f);
                pc.procParams = glm::vec4(0.f, 1.f, 0.5f, 1.f);
                vkCmdPushConstants(cb, gfxLayout, gfxPcStages, 0, sizeof(GfxMaterialPC), &pc);
            };
            auto bindMaterial = [&](const std::string& material) {
                auto it = materialSets.find(material);
                VkDescriptorSet ms = it != materialSets.end() ? it->second : materialSets.begin()->second;
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxLayout, 1, 1, &ms, 0, nullptr);
                GfxMaterialPC pc = makeMaterialPC(material, glm::vec3(1.f));
                vkCmdPushConstants(cb, gfxLayout, gfxPcStages, 0, sizeof(GfxMaterialPC), &pc);
            };
            auto isAlphaShadowMat = [&](const std::string& material) -> bool {
                auto mi = scene.materials.find(material);
                return mi != scene.materials.end() && (mi->second.windSway > 0.001f || mi->second.subsurface > 0.4f);
            };
            auto isFaceSdfMat = [&](const std::string& material) -> bool {
                auto mi = scene.materials.find(material);
                return mi != scene.materials.end() && mi->second.faceSdf;
            };
            bool curShadowAlpha = false;
            auto setShadowPipe = [&](bool alpha) {
                if (!shadowPass || alpha == curShadowAlpha) return;
                curShadowAlpha = alpha;
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, alpha ? shadowAlphaPipe : shadowPipe);
            };
            bool curFacePipe = false;
            auto setGbufferPipe = [&](bool face) {
                if (shadowPass || face == curFacePipe) return;
                curFacePipe = face;
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, face ? facePipe : gbufferPipe);
            };
            auto drawMesh = [&](const GpuMesh& m, const std::string& material, uint32_t firstInst, uint32_t count,
                                const VertexCacheMesh* vc = nullptr) {
                if (!count) return;
                if (vc && vc->valid()) {
                    vc->bind(cb, vcacheSlot);
                } else {
                    vkCmdBindVertexBuffers(cb, 0, 1, &m.vbo.buffer, &zero);
                    vkCmdBindIndexBuffer(cb, m.ibo.buffer, 0, VK_INDEX_TYPE_UINT32);
                }
                if (m.parts.empty()) {
                    if (!shadowPass) {
                        setGbufferPipe(isFaceSdfMat(material));
                        bindMaterial(material);
                    } else if (isAlphaShadowMat(material)) {
                        setShadowPipe(true);
                        bindMaterial(material);
                    } else {
                        setShadowPipe(false);
                        GfxMaterialPC pc = makeMaterialPC(material, glm::vec3(1.f));
                        vkCmdPushConstants(cb, gfxLayout, gfxPcStages, 0, sizeof(GfxMaterialPC), &pc);
                    }
                    vkCmdDrawIndexed(cb, m.indexCount, count, 0, 0, firstInst);
                    return;
                }
                if (shadowPass) {
                    bool anySpecial = false;
                    for (size_t p = 0; p < m.parts.size(); ++p) {
                        std::string key = material + "#" + std::to_string(p);
                        const std::string& matKey = scene.materials.count(key) ? key : material;
                        if (isAlphaShadowMat(matKey)) { anySpecial = true; break; }
                    }
                    if (!anySpecial) {
                        setShadowPipe(false);
                        pushDefaultPC();
                        vkCmdDrawIndexed(cb, m.indexCount, count, 0, 0, firstInst);
                        return;
                    }
                    for (size_t p = 0; p < m.parts.size(); ++p) {
                        std::string key = material + "#" + std::to_string(p);
                        const std::string& matKey = scene.materials.count(key) ? key : material;
                        if (isAlphaShadowMat(matKey)) {
                            setShadowPipe(true);
                            bindMaterial(matKey);
                        } else {
                            setShadowPipe(false);
                            GfxMaterialPC pc = makeMaterialPC(matKey, glm::vec3(1.f));
                            vkCmdPushConstants(cb, gfxLayout, gfxPcStages, 0, sizeof(GfxMaterialPC), &pc);
                        }
                        vkCmdDrawIndexed(cb, m.parts[p].indexCount, count, m.parts[p].firstIndex, 0, firstInst);
                    }
                    return;
                }
                // .glb: one draw per glTF material, material key "<material>#<part>"
                for (size_t p = 0; p < m.parts.size(); ++p) {
                    std::string key = material + "#" + std::to_string(p);
                    const std::string& matKey = scene.materials.count(key) ? key : material;
                    setGbufferPipe(isFaceSdfMat(matKey));
                    bindMaterial(matKey);
                    vkCmdDrawIndexed(cb, m.parts[p].indexCount, count, m.parts[p].firstIndex, 0, firstInst);
                }
            };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPass ? shadowPipe : gbufferPipe);
            if (!materialSets.empty()) {
                sets[1] = materialSets.begin()->second;
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxLayout, 0, 3, sets, 0, nullptr);
            } else {
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxLayout, 0, 1, &frameSet, 0, nullptr);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxLayout, 2, 1, &instanceSet, 0, nullptr);
            }
            if (shadowPass) pushDefaultPC();
            for (auto& r : draws) {
                if (tSim < r.desc->visibleFrom || tSim >= r.desc->visibleUntil) continue;
                const VertexCacheMesh* vc = nullptr;
                if (!r.desc->vcache.empty()) {
                    auto it = vcacheMeshes.find(r.desc->mesh + "|" + r.desc->vcache);
                    if (it != vcacheMeshes.end() && it->second.valid()) vc = &it->second;
                }
                drawMesh(meshes.at(r.desc->mesh), r.desc->material, r.firstInstance, (uint32_t)r.base.size(), vc);
            }
            if (!shadowPass) setGbufferPipe(false);
            if (shadowPass) { setShadowPipe(false); pushDefaultPC(); }
            destruction.drawDestructibles(cb, shadowPass, bindMaterial);
            if (shot.debris.enabled && meshes.count(shot.debris.mesh))
                drawMesh(meshes.at(shot.debris.mesh), shot.debris.material, debrisOffset, (uint32_t)shot.debris.count);
            if (microDebrisCount > 0 && meshes.count(microMesh))
                drawMesh(meshes.at(microMesh), microMat, microOffset, microDebrisCount);
            if (shadowPass) setShadowPipe(false);
            // hero meshes: GPU-culled meshlet LOD through vkCmdDrawIndexedIndirect (plain mesh when small)
            for (auto& h : heroes) {
                if (!h.meshlet) {
                    drawMesh(h.plain, h.desc->material, h.instanceBase, h.instanceCount);
                    continue;
                }
                bool heroAlphaSh = shadowPass && isAlphaShadowMat(h.desc->material);
                if (shadowPass) {
                    setShadowPipe(heroAlphaSh);
                } else {
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, meshletPipe);
                }
                GfxMaterialPC pc = makeMaterialPC(h.desc->material, h.desc->tint);
                if (!shadowPass || heroAlphaSh) {
                    auto it = materialSets.find(h.desc->material);
                    VkDescriptorSet ms = it != materialSets.end() ? it->second : materialSets.begin()->second;
                    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxLayout, 1, 1, &ms, 0, nullptr);
                }
                vkCmdPushConstants(cb, gfxLayout, gfxPcStages, 0, sizeof(GfxMaterialPC), &pc);
                vkCmdBindVertexBuffers(cb, 0, 1, &h.gpu.vbo.buffer, &zero);
                vkCmdBindIndexBuffer(cb, h.gpu.ibo.buffer, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexedIndirect(cb, (shadowPass ? h.drawsShadow : h.drawsCamera).buffer, 0, h.gpu.slots * h.instanceCount,
                                         sizeof(VkDrawIndexedIndirectCommand));
            }
            if (!shadowPass && shot.ocean.enabled) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, oceanPipe);
                VkDescriptorSet oSets[2] = {frameSet, oceanSet[swashReadIdx]};
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, oceanPipeLayout, 0, 2, oSets, 0, nullptr);
                vkCmdBindVertexBuffers(cb, 0, 1, &oceanGrid.vbo.buffer, &zero);
                vkCmdBindIndexBuffer(cb, oceanGrid.ibo.buffer, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(cb, oceanGrid.indexCount, 1, 0, 0, 0);
            }
            if (!shadowPass && grass.enabled()) {
                grass.draw(cb, tOcean, std::max(0.f, tOcean - dtSim));
            }
            // Dedicated 360° turnable 2.5D character: CSM shadow caster + G-buffer depth/normal write
            if (char25d.enabled()) {
                const Character25DDesc* cOv = shot.character25dOverride.enabled ? &shot.character25dOverride : nullptr;
                if (shadowPass) char25d.drawShadow(cb, cOv, tSim);
                else char25d.drawGBuffer(cb, cOv, tSim);
            }
            // Pure-Python modular 2D character: alpha-tested CSM shadow caster + G-buffer depth/normal write
            if (pyChar2d.enabled()) {
                if (shadowPass) pyChar2d.drawShadow(cb, py2dOv);
                else pyChar2d.drawGBuffer(cb, py2dOv);
            }
            // octahedral impostors last: their pipeline layout differs, so set 0 is rebound here
            if (!impostors.empty()) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPass ? impostorShadowPipe : impostorPipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, impostorLayout, 0, 1, &frameSet, 0, nullptr);
                impostors.record(cb, impostorLayout, shadowPass, 2.f * tanHalf / (float)H);
            }
        };

        // cascaded shadow atlas: each cascade renders into its own tile; the shadow shaders read F.lightViewProj, which
        // is switched to the cascade's matrix with an in-stream buffer update between the tiles
        for (int c = 0; c < CSM_CASCADES; ++c) {
            VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                  VK_ACCESS_2_UNIFORM_READ_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdUpdateBuffer(cb, ubo.buffer, offsetof(FrameUBO, lightViewProj), sizeof(glm::mat4), &csm[c]);
            VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                  VK_ACCESS_2_UNIFORM_READ_BIT);
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = shadowMap.view;
            da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            da.loadOp = c == 0 ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil = {1.f, 0};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {shadowMap.extent.width, shadowMap.extent.height}};
            ri.layerCount = 1;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(cb, &ri);
            int32_t tx = (int32_t)((c % tilesPerRow) * tile), ty = (int32_t)((c / tilesPerRow) * tile);
            VkViewport vp{(float)tx, (float)ty, (float)tile, (float)tile, 0, 1};
            VkRect2D sc{{tx, ty}, {tile, tile}};
            vkCmdSetViewport(cb, 0, 1, &vp);
            vkCmdSetScissor(cb, 0, 1, &sc);
            drawScene(true);
            vkCmdEndRendering(cb);
            VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                  VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        }
        // G-buffer
        {
            VkRenderingAttachmentInfo ca[4]{};
            Image* targets[4] = {&gAlbedo, &gNormal, &gEmissive, &gMotion};
            for (int i = 0; i < 4; ++i) {
                ca[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                ca[i].imageView = targets[i]->view;
                ca[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = gDepth.view;
            da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil = {1.f, 0};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {W, H}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 4;
            ri.pColorAttachments = ca;
            ri.pDepthAttachment = &da;
            fullBarrier(cb);
            vkCmdBeginRendering(cb, &ri);
            VkViewport vp{0, 0, (float)W, (float)H, 0, 1};
            VkRect2D sc{{0, 0}, {W, H}};
            vkCmdSetViewport(cb, 0, 1, &vp);
            vkCmdSetScissor(cb, 0, 1, &sc);
            drawScene(false);
            vkCmdEndRendering(cb);
        }
        fullBarrier(cb);
        // Half-res GTAO + 2-pass separable cross-bilateral blur
        {
            uint32_t hw = aoRaw.extent.width, hh = aoRaw.extent.height;
            gtao.bind(cb);
            vkCmdDispatch(cb, groups(hw, 8), groups(hh, 8), 1);
            fullBarrier(cb);
            if (K.gtaoStrength > 0.001f) {
                glm::vec4 dirH(1.f, 0.f, 0.f, 0.f), dirV(0.f, 1.f, 0.f, 0.f);
                gtaoBlur.bind(cb, 0);
                vkCmdPushConstants(cb, gtaoBlur.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &dirH);
                vkCmdDispatch(cb, groups(hw, 8), groups(hh, 8), 1);
                fullBarrier(cb);
                gtaoBlur.bind(cb, 1);
                vkCmdPushConstants(cb, gtaoBlur.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &dirV);
                vkCmdDispatch(cb, groups(hw, 8), groups(hh, 8), 1);
                fullBarrier(cb);
            }
        }
        // Volumetric clouds + dense 3D froxel volumetric grid (or legacy 2D half-res shafts)
        if (volClouds.enabled()) {
            volClouds.record(cb);
            fullBarrier(cb);
        }
        if (froxels.enabled()) {
            froxels.dispatch(cb);
            fullBarrier(cb);
        } else {
            uint32_t vw = volFogA.extent.width, vh = volFogA.extent.height;
            if (scene.renderStyle == 1) volumetricGodrays.bind(cb);
            else volFog.bind(cb);
            vkCmdDispatch(cb, groups(vw, 8), groups(vh, 8), 1);
            fullBarrier(cb);
            if (K.godRaysStrength > 0.001f) {
                glm::vec4 dirH(1.f, 0.f, 0.f, 0.f), dirV(0.f, 1.f, 0.f, 0.f);
                volFogBlur.bind(cb, 0);
                vkCmdPushConstants(cb, volFogBlur.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &dirH);
                vkCmdDispatch(cb, groups(vw, 8), groups(vh, 8), 1);
                fullBarrier(cb);
                volFogBlur.bind(cb, 1);
                vkCmdPushConstants(cb, volFogBlur.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &dirV);
                vkCmdDispatch(cb, groups(vw, 8), groups(vh, 8), 1);
                fullBarrier(cb);
            }
        }
        // Step 4-layer GPU particles with current-frame G-buffer depth/normal collision & froxel light modulation
        if (foliage.enabled()) {
            foliage.step(cb, tSim, dtSim, cam.pos, fwd, true);
            fullBarrier(cb);
        }
        // Deferred PBR + Ocean lighting
        lighting.bind(cb);
        vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
        fullBarrier(cb);
        // Native Vulkan 3DGS Pass (frustum cull, EWA proj, GPU bitonic sort, depth-tested HDR composite)
        if (gsplat.enabled()) {
            gsplat.sort(cb);
            gsplat.draw(cb, hdrA.view, gDepth.view, W, H);
            fullBarrier(cb);
        }
        // Dedicated 360° Turnable 2.5D Cel & Inverted-Hull Ink Outline Pass (depth-tested into hdrA)
        if (char25d.enabled()) {
            const Character25DDesc* cOv = shot.character25dOverride.enabled ? &shot.character25dOverride : nullptr;
            char25d.drawCel(cb, hdrA.view, gDepth.view, W, H, cOv, tSim);
            fullBarrier(cb);
        }
        // Pure-Python modular 2D character: 3D floor-projected contact shadow + env-lit depth-tested 2D body
        if (pyChar2d.enabled()) {
            pyChar2d.drawContactShadow(cb, hdrA.view, W, H, py2dOv);
            fullBarrier(cb);
            pyChar2d.drawBody(cb, hdrA.view, gDepth.view, W, H, py2dOv);
            fullBarrier(cb);
        }
        if (u.counts.z > 0) {
            volume.bind(cb);
            vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
            fullBarrier(cb);
        }
        smoke.record(cb);
        fullBarrier(cb);
        // Module 4 Tier-3: Velocity-stretched HDR sparks (depth-tested additive into hdrA, BEFORE SSGI + SSR + Accum!)
        if (sparkCount > 0 && sparkPipe) {
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ca.imageView = hdrA.view;
            ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = gDepth.view;
            da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {W, H}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(cb, &ri);
            VkViewport vp{0, 0, (float)W, (float)H, 0, 1};
            VkRect2D sc{{0, 0}, {W, H}};
            vkCmdSetViewport(cb, 0, 1, &vp);
            vkCmdSetScissor(cb, 0, 1, &sc);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, sparkPipe);
            VkDescriptorSet sSets[2] = {frameSet, sparkSet};
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, sparkPipeLayout, 0, 2, sSets, 0, nullptr);
            vkCmdDraw(cb, 6, sparkCount, 0, 0);
            vkCmdEndRendering(cb);
            fullBarrier(cb);
        }
        // Tsushima Module 3: 16,384 GPU drifting maple/ginkgo leaves + sunlit pollen + guiding wind streaks
        if (foliage.enabled()) {
            foliage.draw(cb, hdrA.view, gDepth.view, W, H, tSim);
            fullBarrier(cb);
        }
        // Indirect GI: Radiance Cascades 3D/Screen GI (Overdrive) or legacy 1-bounce stochastic SSGI
        if (rc.enabled()) {
            rc.record(cb, tSim, first && s == 0);
            fullBarrier(cb);
        } else if (K.ssgiStrength > 0.001f) {
            ssgiPass.bind(cb);
            vkCmdDispatch(cb, groups(ssgiRT.extent.width, 8), groups(ssgiRT.extent.height, 8), 1);
            fullBarrier(cb);
            ssgiBlendPass.bind(cb);
            vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
            fullBarrier(cb);
        }
        // Screen-Space Water & Wet Clearcoat Reflections (after Lighting + Volume + Smoke + Sparks + SSGI!)
        if (K.ssrStrength > 0.01f) {
            ssrWater.bind(cb);
            vkCmdDispatch(cb, groups(ssrRT.extent.width, 8), groups(ssrRT.extent.height, 8), 1);
            fullBarrier(cb);
            ssrBlend.bind(cb);
            vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
            fullBarrier(cb);
        }
        // Module 4: 6-Frame Supersonic Refractive Shockwave Ring (hdrA -> hdrB scratch -> hdrA, 0 MB extra RT)
        if (activeShockwaves > 0u) {
            shockwavePass.bind(cb);
            vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
            fullBarrier(cb);
            VkImageCopy ic{};
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.extent = {W, H, 1};
            vkCmdCopyImage(cb, hdrB.image, VK_IMAGE_LAYOUT_GENERAL, hdrA.image, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
            fullBarrier(cb);
        }

        if (N == 1) {
            mbTile.bind(cb);
            vkCmdDispatch(cb, groups(W, 16), groups(H, 16), 1);
            fullBarrier(cb);
            mbGather.bind(cb);
            vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
            fullBarrier(cb);
        } else {
            // Module 1: Welford running-mean accumulation into RGBA16F accumHdr; resolves to hdrB on final sub-frame
            bool willDenoise = isFinal && opt.denoise && oidn.available();
            glm::vec4 apc((float)s, (float)N, (isFinal && !willDenoise) ? 1.f : 0.f, 0.f);
            accumPass.bind(cb, 0);
            vkCmdPushConstants(cb, accumPass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &apc);
            vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
            fullBarrier(cb);
        }

        if (isFinal) {
            if (opt.denoise && oidn.available()) {
                if (N == 1) {
                    // Copy R11G11B10F hdrB -> RGBA16F accumHdr so OIDN always receives exact 8 B/px RGBA16F
                    glm::vec4 cpc(0.f, 1.f, 0.f, 0.f);
                    accumPass.bind(cb, 1);
                    vkCmdPushConstants(cb, accumPass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &cpc);
                    vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
                    fullBarrier(cb);
                }
                VkBufferImageCopy c{};
                c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                c.imageExtent = {W, H, 1};
                vkCmdCopyImageToBuffer(cb, accumHdr.image, VK_IMAGE_LAYOUT_GENERAL, hdrReadback.buffer, 1, &c);
                VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
                vk.submitWithFence(cb, fence);
                vk.waitFence(fence);
                oidn.denoiseRGBA16F((uint16_t*)hdrReadback.mapped);
                vk.beginCommandBuffer(cb);
                vkCmdCopyBufferToImage(cb, hdrReadback.buffer, accumHdr.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
                fullBarrier(cb);
                // Resolve denoised RGBA16F accumHdr -> R11G11B10F hdrB for bloom, halation, autoExposure & composite
                glm::vec4 rpc(0.f, 1.f, 1.f, 1.f);
                accumPass.bind(cb, 0);
                vkCmdPushConstants(cb, accumPass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &rpc);
                vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
                fullBarrier(cb);
            }
            // SeloSlav Stylized Paint (subtle_gouache / impasto_oil) OR Tsushima Kuwahara finish (ONCE on isFinal)
            if (scene.paintMode > 0) {
                stylizedPaint.bind(cb);
                vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
                fullBarrier(cb);
                VkImageCopy ic{};
                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ic.extent = {W, H, 1};
                vkCmdCopyImage(cb, hdrA.image, VK_IMAGE_LAYOUT_GENERAL, hdrB.image, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
                fullBarrier(cb);
            } else if (scene.renderStyle == 1 && K.painterlyStrength > 0.01f) {
                postTsushima.bind(cb);
                vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
                fullBarrier(cb);
                VkImageCopy ic{};
                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ic.extent = {W, H, 1};
                vkCmdCopyImage(cb, hdrA.image, VK_IMAGE_LAYOUT_GENERAL, hdrB.image, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
                fullBarrier(cb);
            }
            for (int i = 0; i < BLOOM_LEVELS; ++i) {
                glm::vec4 pc(i == 0 ? 1.f : 0.f, 0.f, 0.f, 0.f);
                bloomDown.bind(cb, (size_t)i);
                vkCmdPushConstants(cb, bloomDown.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
                vkCmdDispatch(cb, groups(bloomMip[i].extent.width, 8), groups(bloomMip[i].extent.height, 8), 1);
                fullBarrier(cb);
            }
            for (int i = BLOOM_LEVELS - 2; i >= 0; --i) {
                bloomBlur.bind(cb, (size_t)i);
                vkCmdDispatch(cb, groups(bloomMip[i].extent.width, 8), groups(bloomMip[i].extent.height, 8), 1);
                fullBarrier(cb);
            }
            if (K.halationStrength > 0.001f) {
                uint32_t hw = halA.extent.width, hh = halA.extent.height;
                glm::vec4 h0(0.f, 0.f, 0.f, 0.f), h1(1.f, 0.f, 0.f, 0.f), h2(2.f, 0.f, 0.f, 0.f);
                halationPass.bind(cb, 0);
                vkCmdPushConstants(cb, halationPass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &h0);
                vkCmdDispatch(cb, groups(hw, 8), groups(hh, 8), 1);
                fullBarrier(cb);
                halationPass.bind(cb, 1);
                vkCmdPushConstants(cb, halationPass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &h1);
                vkCmdDispatch(cb, groups(hw, 8), groups(hh, 8), 1);
                fullBarrier(cb);
                halationPass.bind(cb, 2);
                vkCmdPushConstants(cb, halationPass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &h2);
                vkCmdDispatch(cb, groups(hw, 8), groups(hh, 8), 1);
                fullBarrier(cb);
            }
            if (K.autoExposure > 0.001f) {
                glm::uvec4 m0(0, 0, 0, 0), m1(1, 0, 0, 0), m2(2, 0, 0, 0);
                autoExposure.bind(cb);
                vkCmdPushConstants(cb, autoExposure.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &m0);
                vkCmdDispatch(cb, 1, 1, 1);
                fullBarrier(cb);
                vkCmdPushConstants(cb, autoExposure.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &m1);
                vkCmdDispatch(cb, groups(std::max(1u, W / 2), 16), groups(std::max(1u, H / 2), 16), 1);
                fullBarrier(cb);
                vkCmdPushConstants(cb, autoExposure.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &m2);
                vkCmdDispatch(cb, 1, 1, 1);
                fullBarrier(cb);
            }
            composite.bind(cb);
            vkCmdDispatch(cb, groups(W, 8), groups(H, 8), 1);
            fullBarrier(cb);
            if (outSlot) {
                VkBufferImageCopy c{};
                c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                c.imageExtent = {W, H, 1};
                vkCmdCopyImageToBuffer(cb, ldr.image, VK_IMAGE_LAYOUT_GENERAL, outSlot->staging.buffer, 1, &c);
                if (opt.exportDepth && depthReadback.buffer) {
                    VkBufferImageCopy dc{};
                    dc.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                    dc.imageExtent = {W, H, 1};
                    vkCmdCopyImageToBuffer(cb, gDepth.image, VK_IMAGE_LAYOUT_GENERAL, depthReadback.buffer, 1, &dc);
                }
                VkCore::memoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
            }
        }

        // Wait fence before next sub-frame or frame mutates shared UBO/instances/RTs (zero race, coherent cullStats)
        vk.submitWithFence(cb, fence);
        vk.waitFence(fence);
        if (isFinal) {
            totalFrameMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tFrameStart).count();
            ++totalFrameSamples;
            if (rc.enabled()) rc.readLastPassMs(vk);
        }
        if (outSlot) {
            char name[64];
            std::snprintf(name, sizeof(name), "frame_%05d.png", frame);
            frameWriter.enqueueEncode(outSlot->index, frame, (fs::path(opt.outDir) / name).string());
            if (opt.exportDepth && depthReadback.mapped) {
                char dname[64];
                std::snprintf(dname, sizeof(dname), "depth_%05d.f32", frame);
                std::ofstream df((fs::path(opt.outDir) / dname).string(), std::ios::binary);
                if (df) df.write(reinterpret_cast<const char*>(depthReadback.mapped), (std::streamsize)((size_t)W * H * sizeof(float)));
            }
        }
        prevViewProj = vpm;
        if (isFinal && (!heroes.empty() || !impostors.empty())) {
            FrameCullStats fs_{};
            fs_.frame = frame;
            if (!heroes.empty()) {
                const uint32_t* st = (const uint32_t*)cullStats.mapped;
                for (uint32_t t = 0; t < MESHLET_TIERS; ++t) {
                    fs_.meshlets[t] = st[t * 2];
                    fs_.triangles[t] = st[t * 2 + 1];
                    fs_.shadowMeshlets[t] = st[16 + t * 2];
                }
            }
            fs_.impostorsVisible = impostors.countVisible(vpm);
            fs_.impostorsTotal = impostors.totalInstances();
            stats.push_back(fs_);
        }
    }

    // Shutter-closed physics catch-up when N > 1 so exact 1/fps elapses per output frame (--workers 2 deterministic!)
    if (N > 1) {
        const float dCamClosed = std::max(0.f, dtCam - ((float)N - 0.5f) * dCamOpen);
        if (dCamClosed > 1e-6f) {
            const int closedSteps = 2;
            const float stepCam = dCamClosed / (float)closedSteps;
            float tc = frameStartCam + ((float)N - 0.5f) * dCamOpen;
            for (int cs = 0; cs < closedSteps; ++cs) {
                float tMid = tc + 0.5f * stepCam;
                float dtSimC = std::max(evalSimTimeScale(shot, tMid) * stepCam, 1e-5f);
                shotSimTime += dtSimC;
                shotOceanTime += dtSimC;
                if (shot.ocean.enabled) dispatchOcean(shot, shotOceanTime, dtSimC);
                CameraState cC = evalCamSafe(tMid);
                glm::vec3 fC = glm::normalize(cC.target - cC.pos);
                stepSim(shot, frame, draws, debrisOffset, shotSimTime, dtSimC, shotOceanTime, false,
                        /*recordStats=*/false, /*updateOcean=*/false, cC.pos, fC);
                tc += stepCam;
            }
        }
    }
}
