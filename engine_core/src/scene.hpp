// Render manifest (render_scene.json) data model + asset loaders.
#pragma once
#include <glm/glm.hpp>

#include <functional>
#include <map>
#include <string>
#include <vector>

struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;
    glm::vec4 tangent;
};

struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    glm::vec3 bmin{1e30f}, bmax{-1e30f};
};

struct MaterialDesc {
    std::string albedo, normal, orm;
    glm::vec3 tint{1.f}, emissive{0.f};
    float roughnessScale = 1.f;   // multiplied with texORM.r
    float metallicScale = 1.f;    // multiplied with texORM.g
    float normalStrength = 1.f;   // tangent-space normal XY scale
    float subsurface = 0.f;       // [0..1] backlit transmission (sails/foliage)
    float windSway = 0.f;         // [0..2] Tsushima Module 1 canopy wind sway amplitude
    bool faceSdf = false;         // Character Module 2: pure-math 2D SDF face shader
    int faceSlot = 0;             // Character Module 2: faceParams[faceSlot] index (0..3)
    bool charShading = false;     // Phase 2: unified Tsushima 3-step painterly character shading + golden rim
    float pomScale = 0.f;         // Parallax Occlusion Mapping depth scale (0 = off)
    int proceduralMaterial = 0;   // 0=none, 1=peeling_paint, 2=layered_stone, 3=woven_cloth
    float procScale = 1.f;
    float procWeathering = 0.5f;
    float procStrength = 1.f;
};

struct LookDesc {
    std::string name = "default";
    // lighting
    float exposureEv = 0.f, autoExposure = 0.f;
    float sunIntensityMul = 1.f, rimIntensityMul = 1.f, iblIntensityMul = 1.f;
    float shadowSoftness = 1.25f, contactShadowStrength = 0.85f, contactShadowLength = 0.9f;
    float gtaoStrength = 1.f, gtaoRadius = 1.8f, ssgiStrength = 1.f;
    // atmosphere
    float fogDensityMul = 1.f, mieG = 0.72f, mieIntensity = 0.45f;
    float godRaysStrength = 0.5f, godRaysDensity = 1.f, haloStrength = 0.85f;
    // materials
    float microDetailStrength = 0.5f, microDetailScale = 12.f;
    float waterlineWetness = 0.9f, wetClearcoatStrength = 0.85f;
    float specularAaStrength = 1.f, subsurfaceStrength = 0.65f;
    // ocean
    float sssStrength = 1.2f, foamStrength = 1.1f, ssrStrength = 0.75f, glintSharpness = 1.f;
    glm::vec3 deepColorTint{1.f, 1.f, 1.f};
    // color
    int tonemap = 1; // 0 = "aces", 1 = "agx_punchy" (default), 2 = "agx"
    std::string lutPath;
    float lutStrength = 1.f, temperature = 0.f, tint = 0.f;
    float contrast = 1.05f, saturation = 1.04f, vibrance = 0.1f;
    glm::vec3 lift{0.f}, gamma{1.f}, gain{1.f};
    glm::vec3 shadowTint{1.f}, highlightTint{1.f};
    // post (-1.f = inherit shot/scene value; >=0.f = explicit override)
    float bloomStrengthMul = 1.f, bloomStrength = -1.f, bloomThreshold = -1.f, bloomKnee = 0.5f;
    float halationStrength = 0.2f, halationThreshold = 3.f, anamorphicBloom = 0.f, chromaticAberration = 0.0012f;
    float vignette = -1.f, grain = -1.f, sharpen = 0.15f;
    // tsushima stylized rendering parameters ("tsushima" look section)
    float painterlyStrength = 0.f;
    float godraySteps = 48.f;
    float fogMidDist = 68.f;
    glm::vec3 distantSilhouetteColor{0.13f, 0.20f, 0.34f};
    float distantSilhouetteStrength = 0.f;
};

struct CamKey {
    float t;
    glm::vec3 pos, target;
    float fov;
    float focalMm = 0.f;        // >0: physical lens focal length (mm, 24mm vertical filmback)
    float fStop = 0.f;          // >0: thin-lens aperture f-stop (0 = inherit shot / pinhole)
    float focalDistance = 0.f;  // >0: focus plane distance in meters (0 = auto target distance)
    float dutchDeg = 0.f;       // roll angle around view axis (degrees)
};

struct PointLight {
    glm::vec3 pos, color;
    float intensity, radius, flicker, startTime;
    bool beacon;
    float decay = 0.f;   // >0: flash that dies out (cannon / explosion)
};

struct DrawDesc {
    std::string mesh, material;
    std::vector<glm::mat4> instances;
    bool floatOnOcean = false;
    float floatSpan = 0.8f;
    glm::vec3 velocity{0.f};   // world-space drift (m/s): ships under sail
    float visibleFrom = 0.f, visibleUntil = 1e9f;
    int deformGroup = -1;      // >=0: opt into GPU plastic deformation zones for this group
    bool wake = false;         // true: emit ocean contact/shoreline foam even when speed == 0
    std::string vcache;        // Character/Cloth Module 3: optional VCAC .vcache path
};

struct FracturedAssetDesc {
    std::string id, glb, chunksJson;
    std::string exteriorMaterial, interiorMaterial, multiPartPrefix;
    int chunkCount = 0;
};

struct DestructibleInstanceDesc {
    std::string id, asset;
    glm::mat4 transform{1.f};
    bool floatOnOcean = false;
    float floatSpan = 0.8f;
    glm::vec3 velocity{0.f};
    float bondStrength = 1.f;
    float density = 650.f;
    float buoyancy = 1.55f;
    bool clusterIslands = true;
    int deformGroup = -1;
};

struct FractureImpactDesc {
    std::string targetId;
    float time = 0.f;
    std::string kind = "shatter"; // shatter | split | collapse | dismast | breach | crush
    glm::vec3 localOrigin{0.f};
    glm::vec3 localDir{0.f, -1.f, 0.f};
    float radius = 6.f;
    float impulse = 20.f;
    float damage = 3.f;
    int splinters = 250;
};

struct DeformationDesc {
    int deformGroup = -1;
    float time = 0.f;
    float rampDuration = 0.12f;
    glm::vec3 localCenter{0.f};
    glm::vec3 localDir{0.f, -1.f, 0.f};
    float radius = 4.f;
    float depth = 0.7f;
    float lipHeight = 0.16f;
    float buckleFreq = 2.2f;
    float charStrength = 0.85f;
    float emberDecay = 1.8f;
    int style = 0; // 0 = wood, 1 = metal, 2 = stone
};

struct CoastalObstacleDesc {
    glm::vec2 pos{0.f};
    float radiusX = 2.f, radiusZ = 2.f, yaw = 0.f;
    float support = -0.5f, topY = 1.5f;
};

struct OceanDesc {
    bool enabled = false;
    float patchSize = 140.f, extent = 1400.f, windSpeed = 12.f, amplitude = 1.f, choppiness = 1.f, foam = 0.5f;
    int resolution = 256, grid = 384, seed = 5;
    glm::vec2 windDir{0.8f, 0.6f};
    glm::vec3 deep{0.004f, 0.018f, 0.026f}, sss{0.03f, 0.18f, 0.17f};
    // Stage A opt-in NeuralSpecOcean coastal shoreline & bio-optical ocean (0 overhead when false)
    bool coastalShoreline = false;
    float seaLevel = 0.f;
    glm::vec2 coastCenter{0.f, -15.f};
    glm::vec2 coastSpan{360.f, 150.f};
    std::string waterPalette = "emerald"; // emerald | maldives | pacific | jade | nordic
    glm::vec3 absorption{0.68f, 0.148f, 0.068f};
    glm::vec3 scatterColor{0.012f, 0.192f, 0.228f};
    glm::vec3 seabedColor{0.52f, 0.43f, 0.30f};
    float clarity = 1.f;
    float depthScale = 1.f;
    float foamBoost = 1.f;
    std::vector<CoastalObstacleDesc> coastalObstacles;
};

struct DebrisEmitter {
    glm::vec3 origin{0.f};
    float startTime = 0.f, speed = 15.f;
    int count = 0;
};

struct DebrisDesc {
    std::vector<DebrisEmitter> emitters;
    bool enabled = false, explode = true;
    std::string mesh, material;
    int count = 0, seed = 1;
    glm::vec3 origin{0.f};
    float startTime = 0.f, speed = 15.f, spread = 40.f, gravity = -9.81f, scale = 1.f;
};

struct VolumeDesc {
    bool enabled = false;
    int kind = 0;        // 0 baked grid plume, 1 fireball -> smoke burst, 2 water spray
    float seed = 0.f;
    std::string grid;
    glm::vec3 bmin{0.f}, bmax{1.f}, albedo{0.3f}, emission{0.f};
    float density = 1.f, emissionStrength = 0.f, startTime = 0.f, riseSpeed = 1.f;
};

struct LightingDesc {
    glm::vec3 sunDir{0, 1, 0}, sunColor{1.f}, skyZenith{0.2f}, skyHorizon{0.5f}, fogColor{0.5f};
    float sunIntensity = 1.f, fogDensity = 0.005f, fogFalloff = 0.06f, exposure = 1.f, bloomStrength = 0.05f,
          bloomThreshold = 1.f, lightningIntensity = 6.f, rain = 0.f, cloudiness = 0.5f;
    std::vector<float> lightningTimes;
    std::vector<PointLight> lights;
    // overhaul Task 3: HDRI sky + warm storm-break rim backlight (the shadow-casting key light when enabled)
    float hdriRotation = 0.f, hdriIntensity = 1.f;
    bool rim = false;
    glm::vec3 rimDir{0.f, 0.15f, 1.f}, rimColor{1.f, 0.72f, 0.38f};
    float rimIntensity = 6.f;
};

struct SimRampDesc {
    float startT = 0.f, endT = 0.f, fromScale = 1.f, toScale = 1.f;
};

struct FaceKeyDesc {
    float t = 0.f;
    float eyeOpen = 0.85f;
    float squintLower = 0.05f;
    float pupilScale = 1.0f;
    glm::vec2 gazeXY{0.f, 0.f};
    float browHeight = 0.0f;
    float browTilt = 0.0f;
    float browFurrow = 0.0f;
    float mouthCurve = 0.05f;
    float mouthOpen = 0.0f;
    float mouthWidth = 0.50f;
    float browShadow = 0.0f;
    float tearLevel = 0.0f;
    float blushIntensity = 0.08f;
    float microTremor = 0.0f;
};

struct FaceTrackDesc {
    int slot = 0;
    std::vector<FaceKeyDesc> keys;
};

struct Character25DDesc {
    bool enabled = false;
    std::string modelPath;
    glm::vec3 position{0.f, 0.f, 0.f};
    glm::vec3 rotationDeg{0.f, 0.f, 0.f};
    glm::vec3 scale{1.f, 1.f, 1.f};
    std::string shaderPreset = "cel_25d";
    float outlineThickness = 0.015f;
    glm::vec3 outlineColor{0.12f, 0.08f, 0.06f};
    float flatFaceStrength = 0.88f;
    float flatTorsoStrength = 0.56f;
    float rimStrength = 0.85f;
    float grainStrength = 0.09f;
    float alphaCutoff = 0.45f;
    float turntableDegPerSec = 0.f;
};

struct PyChar2DDesc {
    bool enabled = false;
    bool overridePresent = false;
    std::string preset = "traveler";
    std::string animation = "idle";
    std::string animPath;
    std::string albedoPath;
    std::string auxPath;
    glm::vec3 position{0.f, 0.f, 0.f};
    glm::vec3 velocity{0.f, 0.f, 0.f};
    float scale = 1.f;
    std::string facingMode = "camera_y"; // "camera_y" | "locked"
    float rotationYDeg = 0.f;
    float envLightingStrength = 0.85f;
    float rimLightStrength = 0.60f;
    float contactShadowStrength = 0.72f;
    float alphaCutoff = 0.45f;
    float frameOffset = 0.f;
};

struct ShotDesc {
    std::string id;
    int startFrame = 0, frameCount = 0;
    float duration = 0.f;
    float simTimeScale = 1.f;
    float simPrewarm = 0.f;
    float camClearance = 0.f;
    std::vector<SimRampDesc> simRamps;
    std::vector<CamKey> camKeys;
    float shake = 0.f;
    int camSeed = 1;
    LightingDesc lighting;
    std::vector<DrawDesc> draws;
    OceanDesc ocean;
    DebrisDesc debris;
    std::vector<VolumeDesc> volumes;
    std::vector<DestructibleInstanceDesc> destructibles;
    std::vector<FractureImpactDesc> fractureImpacts;
    std::vector<DeformationDesc> deformations;
    bool motionBlur = true;
    float mbStrength = 0.5f;
    int mbSamples = 12;
    // Module 1: offline sub-frame shutter accumulation, thin-lens DoF & solar-disc soft shadows
    int subframes = 1;           // 1 = legacy single-pass; >=4 = physical sub-frame accumulation
    float shutterAngle = 180.f;  // cinema shutter angle in degrees (180 = 0.5 frame exposure)
    float sunJitterDeg = 0.53f;  // solar disc angular diameter (deg) for physical soft penumbra
    float focalMm = 35.f;        // default shot lens focal length (mm) for aperture radius
    float fStop = 0.f;           // 0 = pinhole; >0 (e.g. 2.0, 2.8) enables thin-lens bokeh DoF
    float focalDistance = 0.f;   // 0 = auto focus to length(target - pos)
    float dutchDeg = 0.f;        // default camera roll (degrees)
    // Module 6: physical concussive spring-damper camera shake + ocean-swell horizon roll
    float springShakeGain = 1.f; // blast-triggered damped spring impulse gain (0 = disable)
    float oceanRollDeg = 0.f;    // low-frequency ocean-swell camera horizon roll amplitude (degrees)
    // Character Module 2: per-slot facial emotion keyframe tracks
    std::vector<FaceTrackDesc> faceEmotions;
    // Optional per-shot transform/outline override for 2.5D turnable character
    Character25DDesc character25dOverride;
    // Optional per-shot animation/placement override for pure-Python modular 2D character
    PyChar2DDesc pyChar2dOverride;
};

// Octahedral impostor asset (Task 1): baked BC7/KTX2 atlases + a packed instance file
// (16 bytes per instance: xyz position, w = packHalf2x16(yaw, scale)).
struct ImpostorDesc {
    std::string id, albedo, normal, depth, meta, instances;
    int count = 0;
    glm::vec3 tint{1.f};
};

// Hero mesh (Task 2): .glb source, meshlet cache path, one or more instance transforms.
struct HeroMeshDesc {
    std::string id, glb, meshletCache, material;
    std::vector<glm::mat4> instances;
    glm::vec3 tint{1.f};
};

struct TerrainMapDesc {
    std::string path;               // raw 512x512 RG16F height (R) + grass density (G) .hmap
    float size = 360.f;             // world XZ span (m)
    glm::vec2 center{0.f, 0.f};     // world XZ center (m)
};

struct WindDesc {
    glm::vec3 dir{0.85f, 0.f, 0.52f};
    float speed = 6.5f;
    float gustSpeed = 9.0f;
    float gustFreq = 0.055f;
    float gustStrength = 1.0f;
    float foliageSway = 1.0f;
    bool specified = false;
};

struct GrassDesc {
    bool enabled = false;
    int count = 196608;
    float area = 84.f;
    glm::vec2 center{0.f, 0.f};
    float heightMin = 0.55f, heightMax = 1.35f;
    glm::vec3 baseColor{0.11f, 0.14f, 0.06f};
    glm::vec3 tipColor{0.86f, 0.78f, 0.58f};
    glm::vec3 sssColor{0.96f, 0.72f, 0.34f};
};

struct FoliageParticlesDesc {
    bool enabled = false;
    int count = 16384;
    std::string leafType = "maple"; // "maple" | "ginkgo" | "ash"
    glm::vec3 volumeSize{72.f, 26.f, 72.f};
    glm::vec3 colorA{0.78f, 0.07f, 0.03f};
    glm::vec3 colorB{0.94f, 0.24f, 0.04f};
    glm::vec3 sssColor{1.00f, 0.26f, 0.05f};
    glm::vec3 canopyOrigin{0.f, 6.f, -24.f};
    float canopyRadius = 8.f;
};

struct BgMatteDesc {
    std::string path;
    float yawOffset = 0.f;
    float pitchMin = -0.10f;
    float pitchMax = 0.62f;
    float intensity = 1.15f;
    float fogBlend = 0.42f;
    float yawSpan = 1.65f;
};

struct RadianceCascadesDesc {
    bool enabled = false;
    int cascades = 4;
    glm::ivec3 volumeDim{128, 64, 128};
    float strength = 1.0f;
    float bounceFeedback = 0.55f;
    glm::vec3 volumeMin{-48.f, -6.f, -64.f};
    glm::vec3 volumeMax{48.f, 26.f, 32.f};
    bool useHwRayQueryGi = false;
};

struct FroxelFogDesc {
    bool enabled = false;
    glm::ivec3 gridDim{160, 90, 128};
    float maxDist = 220.f;
    float temporalBlend = 0.0f;
};

struct VolumetricCloudsDesc {
    bool enabled = false;
    float coverage = 0.52f;
    float baseAlt = 900.f;
    float topAlt = 2400.f;
    int steps = 64;
    int noiseDim = 64;
    float density = 0.045f;
    float silverLining = 0.85f;
    float shadowStrength = 0.55f;
};

struct GaussianSplatDesc {
    bool enabled = false;
    std::string path;
    glm::vec3 position{0.f};
    glm::vec3 rotationDeg{0.f};
    glm::vec3 scale{1.f};
    int maxShDegree = 1;
    float opacityScale = 1.f;
    int maxSplats = 350000;
};

struct SceneDesc {
    int width = 960, height = 540, fps = 24, totalFrames = 0, shadowMapSize = 2048;
    bool pcss = false;
    int paintMode = 0;               // 0 = off, 1 = subtle_gouache, 2 = impasto_oil
    std::string framesDir;
    std::map<std::string, std::string> meshes, volumes;
    std::map<std::string, MaterialDesc> materials;
    std::vector<ShotDesc> shots;
    std::vector<ImpostorDesc> impostors;
    std::vector<HeroMeshDesc> heroMeshes;
    float lodErrorPixels = 1.f;      // screen-space error threshold for meshlet LOD selection
    std::string hdri;                // equirect RGBM BC7 KTX2 sky (empty: procedural sky)
    float hdriRange = 64.f;
    float vignette = 0.f, grain = 0.f;   // film look, applied in the composite pass after ACES
    std::map<std::string, std::string> flipbooks;   // "smoke"/"fire" -> baked flipbook dir (overhaul Task 5)
    LookDesc look;
    std::map<std::string, FracturedAssetDesc> fracturedAssets;
    // Tsushima stylized pipeline schema (Module 1 frozen contract)
    int renderStyle = 0;             // 0 = default photoreal, 1 = "tsushima"
    std::string biome;
    TerrainMapDesc terrainMap;
    WindDesc wind;
    GrassDesc grass;
    FoliageParticlesDesc foliageParticles;
    BgMatteDesc bgMatte;
    RadianceCascadesDesc rc;
    FroxelFogDesc froxel;
    VolumetricCloudsDesc clouds;
    GaussianSplatDesc gaussianSplat;
    Character25DDesc character25d;
    PyChar2DDesc pyChar2d;
};

SceneDesc loadScene(const std::string& path);
MeshData loadObj(const std::string& path);
MeshData makeGrid(int n, float extent);
std::vector<float> loadVol(const std::string& path, int& nx, int& ny, int& nz);

struct CameraState {
    glm::vec3 pos, target;
    float fov;
    float focalMm = 35.f;
    float fStop = 0.f;
    float focalDistance = 0.f;
    float dutchDeg = 0.f;
};
CameraState evalCamera(const ShotDesc& s, float t);
FaceKeyDesc evalFaceEmotion(const FaceTrackDesc& tr, float t);
float evalSimTimeScale(const ShotDesc& s, float tCam);
float lightningFlash(const LightingDesc& l, float t);

// Module 5: Critically-damped 4-point physical hull buoyancy spring state (bow/stern/port/starboard)
struct BuoyancyState {
    float heave = 0.f, heaveVel = 0.f;
    float pitch = 0.f, pitchVel = 0.f;
    float roll = 0.f, rollVel = 0.f;
    bool initialized = false;
};

glm::mat4 evalBuoyancy4Pt(const glm::mat4& baseTransform, const glm::vec3& velocity, float halfLen, float halfBeam,
                          float t, float dt, bool oceanEnabled, const std::function<float(float, float)>& water,
                          BuoyancyState& state);
