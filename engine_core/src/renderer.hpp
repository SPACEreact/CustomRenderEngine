// Offline deferred renderer: shadow -> G-buffer (instanced) -> compute lighting -> volumetrics ->
// motion blur -> bloom -> ACES composite -> PNG frames. Ocean (FFT) and debris run as compute.
#pragma once
#include "FrameWriter.hpp"
#include "Ibl.hpp"
#include "ImpostorRenderer.hpp"
#include "MeshletManager.hpp"
#include "DebrisPhysics.hpp"
#include "DestructionRenderer.hpp"
#include "FoliageParticles.hpp"
#include "FroxelFog.hpp"
#include "Character25DRenderer.hpp"
#include "PyChar2DRenderer.hpp"
#include "GaussianSplatRenderer.hpp"
#include "GrassRenderer.hpp"
#include "OidnLoader.hpp"
#include "RadianceCascades.hpp"
#include "SmokeParticles.hpp"
#include "VertexCacheLoader.hpp"
#include "VolumetricClouds.hpp"
#include "scene.hpp"
#include "vk_core.hpp"

#include <map>
#include <string>

static constexpr int BLOOM_LEVELS = 5;   // dual-Kawase bloom mip chain

struct MeshPart {               // one glTF material's index range inside a merged .glb mesh
    uint32_t firstIndex = 0, indexCount = 0;
};

struct GpuMesh {
    Buffer vbo, ibo;
    uint32_t indexCount = 0;
    glm::vec3 bmin, bmax;
    std::vector<MeshPart> parts;   // empty for OBJ meshes (single material)
};

struct DrawRuntime {
    const DrawDesc* desc;
    uint32_t firstInstance;
    std::vector<glm::mat4> base;          // authored transforms
    std::vector<glm::mat4> prev;          // last frame's transforms
    std::vector<BuoyancyState> buoyancy;  // Module 5: 4-point physical hull buoyancy spring per instance
};

// Hero mesh at runtime: meshlet LOD path (GPU culled, indirect) or plain mesh when <= 50k triangles.
struct HeroRuntime {
    const HeroMeshDesc* desc = nullptr;
    bool meshlet = false;
    MeshletGpuMesh gpu;
    GpuMesh plain;
    uint32_t instanceBase = 0, instanceCount = 0;
    Buffer drawsCamera, drawsShadow;        // VkDrawIndexedIndirectCommand slots
    size_t cullSetCamera = 0, cullSetShadow = 0;
};

struct FrameCullStats {
    int frame = 0;
    uint32_t meshlets[MESHLET_TIERS] = {}, triangles[MESHLET_TIERS] = {}, shadowMeshlets[MESHLET_TIERS] = {};
    uint32_t impostorsVisible = 0, impostorsTotal = 0;
    double ms = 0.0;
};

struct RenderOptions {
    std::string root = ".";
    std::string shaderDir = "shaders";
    std::string outDir;               // overrides scene frames_dir
    int firstFrame = 0, lastFrame = -1;
    float scale = 1.f;                // resolution scale for previews
    bool denoise = false;
    bool exportDepth = false;         // export hardware D32_SFLOAT depth_XXXXX.f32 alongside PNG frames
    int writerThreads = 0;            // 0 = auto (clamp(hw/2, 2, 6))
    int readbackSlots = 4;            // HOST_CACHED ring buffer slots (auto-clamped to 2 at 4K)
    int pngLevel = 3;                 // stbi_write_png_compression_level (0..9)
    int subframes = 0;                // 0 = use shot.subframes (default 1); >=1 overrides all shots
    float shutterAngle = 0.f;         // 0 = use shot.shutterAngle (default 180 deg); >0 overrides
    float fStop = 0.f;                // 0 = use shot/key f_stop (0 = pinhole); >0 overrides DoF aperture
    float focalDist = 0.f;            // 0 = use shot/key focal_distance / auto target; >0 overrides
    uint32_t maxTexSize = 2048;       // 2048 default (local_*); 4096 allowed on colab_overdrive
    std::string profileName;          // active profile name for telemetry
    std::string reportDir;            // vram_report.json / cull_stats.json (default: parent of frames dir)
};

class Renderer {
public:
    Renderer(VkCore& vk, const SceneDesc& scene, const RenderOptions& opt);
    ~Renderer();
    void renderAll();

private:
    VkCore& vk;
    const SceneDesc& scene;
    RenderOptions opt;
    uint32_t W, H;

    // shared resources
    Buffer ubo, instances, exposureBuf, particles, microParticles, microSplashBuf, sparkBuf, shockwaveBuf,
           hdrReadback, depthReadback, oceanH0, oceanH0B, oceanFields, oceanReadback;
    FrameWriter frameWriter;
    VkCommandBuffer oceanCb = VK_NULL_HANDLE, simCb = VK_NULL_HANDLE;
    VkFence oceanFence = VK_NULL_HANDLE, simFence = VK_NULL_HANDLE;
    VkSampler linearRepeat, linearClamp, nearestClamp, shadowSampler;
    Image texWhite, texFlatNormal, texDefaultORM, texMicroDetail, volumeTex, volumeDummy, lutTex, terrainMap, bgMatteTex;
    glm::vec4 terrainParams{0.f, 0.f, 360.f, 0.f}; // xy = center XZ, z = world size, w = 1 if heightmap valid
    bool lutLoaded = false;
    bool bgMatteLoaded = false;
    Image gAlbedo, gNormal, gEmissive, gMotion, gDepth, shadowMap;
    Image aoRaw, aoTemp, volFogA, volFogB, ssgiRT, ssrRT;
    Image hdrA, hdrB, accumHdr, tileMax, ldr;
    Image bloomMip[BLOOM_LEVELS];   // dual-Kawase chain: 1/2 .. 1/32 resolution, R11G11B10_FLOAT
    Image halA, halB;               // Module 6: quarter-res Kodak Vision3 red-orange optical halation (0.44 MB @ 720p)
    Image oceanDisp, oceanNormal, oceanDispB, oceanNormalB, rippleTex;
    Image coastalBathyTex, coastalContactTex, swashState[2];
    int oceanN = 256;
    float oceanPatchA = 120.f, oceanPatchB = 18.f;
    bool anyCoastal = false;
    int swashReadIdx = 0;
    float coastalShoreSign = 1.f;
    uint32_t terrainW = 0, terrainH = 0;
    std::vector<float> terrainHeights;
    std::map<std::string, Image> textures;
    std::map<std::string, GpuMesh> meshes;
    std::map<std::string, VertexCacheMesh> vcacheMeshes;
    GpuMesh oceanGrid;
    std::map<std::string, VkDescriptorSet> materialSets;
    VkDescriptorSet oceanSet[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet frameSet = VK_NULL_HANDLE, instanceSet = VK_NULL_HANDLE;
    std::string loadedVolume;

    VkDescriptorSetLayout frameLayout = VK_NULL_HANDLE, materialLayout = VK_NULL_HANDLE,
                          oceanSetLayout = VK_NULL_HANDLE,
                          instanceLayout = VK_NULL_HANDLE, gfxInstanceLayout = VK_NULL_HANDLE,
                          sparkSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout gfxLayout = VK_NULL_HANDLE, oceanPipeLayout = VK_NULL_HANDLE, sparkPipeLayout = VK_NULL_HANDLE;
    VkPipeline gbufferPipe = VK_NULL_HANDLE, facePipe = VK_NULL_HANDLE, oceanPipe = VK_NULL_HANDLE,
               shadowPipe = VK_NULL_HANDLE, shadowAlphaPipe = VK_NULL_HANDLE, sparkPipe = VK_NULL_HANDLE;
    VkDescriptorSet sparkSet = VK_NULL_HANDLE;
    ComputePass gtao, gtaoBlur, volFog, volumetricGodrays, volFogBlur, lighting, volume, ssgiPass, ssgiBlendPass,
                ssrWater, ssrBlend, shockwavePass, mbTile, mbGather, accumPass, postTsushima, stylizedPaint,
                bloomDown, bloomBlur, halationPass, autoExposure, composite;
    ComputePass oceanSpectrum, oceanFFT, oceanFinalize, coastalShallow, debris, sparkSim;

    // Module 4: Tier-2 GPU micro-debris, Tier-3 HDR sparks, water-crossing splashes, and 6-frame shockwaves
    struct BlastDesc {
        glm::vec3 pos{0.f};
        float time = 0.f, radius = 6.f, impulse = 20.f;
        bool isDent = false;
    };
    uint32_t microDebrisCap = 0, sparkCap = 0;
    uint32_t microOffset = 0, microDebrisCount = 0, sparkCount = 0;
    std::string microMesh, microMat;
    std::vector<BlastDesc> shotBlasts;
    std::vector<SplashEvent> gpuSplashes;
    uint32_t gpuSplashSeq = 1u;

    // Module 6: Dynamic Blender 5.x OIDN denoiser + concussive damped-spring camera rig
    OidnDenoiser oidn;
    struct CameraSpringState {
        glm::vec3 pos{0.f}, posVel{0.f};
        glm::vec3 rot{0.f}, rotVel{0.f}; // x = pitch (rad), y = yaw (rad), z = roll (rad)
        std::vector<uint8_t> blastFired;
        void reset(size_t n) {
            pos = posVel = rot = rotVel = glm::vec3(0.f);
            blastFired.assign(n, 0u);
        }
    } camSpring;

    // geometry scaling: octahedral impostors (Task 1) + meshlet LOD heroes (Task 2)
    Ibl ibl;
    DebrisPhysics physics;   // Jolt rigid-body debris + structural fracture
    DestructionRenderer destruction;
    SmokeParticles smoke;   // flipbook smoke / fire for explosion bursts (Task 5)
    GrassRenderer grass;    // Tsushima Module 2: GPU-culled instanced multi-species foliage
    FoliageParticles foliage; // Tsushima Module 3: 4-layer GPU particles with depth collision & culling
    FroxelFog froxels;        // Overdrive: dense 3D exponential froxel volumetric grid
    RadianceCascades rc;      // Overdrive: 3D SDF + screen-space Radiance Cascades GI
    VolumetricClouds volClouds; // SunshineClouds2: raymarched volumetric clouds + ground shadow
    GaussianSplatRenderer gsplat; // Native Vulkan 3DGS hardware-depth-tested splat pass
    Character25DRenderer char25d; // Dedicated 360° turnable 2.5D cel + inverted-hull outline pass
    PyChar2DRenderer pyChar2d;    // Pure-Python modular 2D animatable character (3D-environment-aware)
    double totalFrameMs = 0.0;
    uint32_t totalFrameSamples = 0;
    ImpostorRenderer impostors;
    std::vector<HeroRuntime> heroes;
    VkPipelineLayout impostorLayout = VK_NULL_HANDLE;
    VkPipeline impostorPipe = VK_NULL_HANDLE, impostorShadowPipe = VK_NULL_HANDLE, meshletPipe = VK_NULL_HANDLE;
    VkSampler atlasSampler = VK_NULL_HANDLE;
    ComputePass clusterCull;
    Buffer cullStats;
    uint32_t heroInstanceBase = 0;
    std::vector<FrameCullStats> stats;
    void loadGeometryScaling();
    void writeReports();

    glm::mat4 prevViewProj{1.f};
    float shotSimTime = 0.f, shotOceanTime = 0.f;
    bool shotIblReady = false;

    void createTargets();
    void createPipelines();
    void loadAssets();
    void bakeRipples();
    void bakeMicroDetail();
    void loadColorLut();
    void loadTerrainMap();
    void loadBgMatte();
    Image& texture(const std::string& path, bool srgb, Image& fallback);
    // vertexMode: 0 = no vertex buffer, 1 = position only, 2 = full Vertex
    VkPipeline createGraphicsPipeline(const std::string& vs, const std::string& fs, bool depthOnly, int vertexMode,
                                      VkPipelineLayout layout = VK_NULL_HANDLE);
    void setupShot(const ShotDesc& shot, std::vector<DrawRuntime>& draws, uint32_t& debrisOffset);
    void initOcean(const OceanDesc& o);
    void bakeCoastalFields(const ShotDesc& shot, const std::vector<DrawRuntime>& draws);
    void stepCoastalShallow(VkCommandBuffer cb, const ShotDesc& shot, float simTime, float dtSim, bool isInit);
    void dispatchOcean(const ShotDesc& shot, float oceanTime, float dtSim);
    void initDebris(const DebrisDesc& d, uint32_t offset);
    void initMicroAndSparks(const ShotDesc& shot, uint32_t offset);
    void updateRcProxies(const ShotDesc& shot, const std::vector<DrawRuntime>& draws, float tSim);
    void stepGpuParticles(const ShotDesc& shot, float tSim, float dtSim, const glm::vec3& camPos, const glm::vec3& camFwd,
                          bool stepFoliage = true);
    void loadVolume(const std::string& name);
    void stepSim(const ShotDesc& shot, int frame, std::vector<DrawRuntime>& draws, uint32_t debrisOffset, float tSim,
                 float dtSim, float tOcean, bool firstStep, bool recordStats, bool updateOcean, const glm::vec3& camPos,
                 const glm::vec3& camFwd, bool stepFoliage = true);
    void stepCameraSpring(const ShotDesc& shot, float tSim, float dtStep, const glm::vec3& camPos);
    void applyCameraRig(const ShotDesc& shot, CameraState& cam, float tOcean) const;
    void renderFrame(const ShotDesc& shot, int frame, std::vector<DrawRuntime>& draws, uint32_t debrisOffset, bool outputFrame);
    void floatOnOcean(const ShotDesc& shot, std::vector<DrawRuntime>& draws, float t, float dt, bool logDebug = false);
    std::vector<HullCollider> hullColliders(const std::vector<DrawRuntime>& draws, float t) const;
    float sampleOceanHeight(float x, float z) const;
};
