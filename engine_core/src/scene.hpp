// Render manifest (render_scene.json) data model + asset loaders.
#pragma once
#include <glm/glm.hpp>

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
};

struct CamKey {
    float t;
    glm::vec3 pos, target;
    float fov;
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
};

struct OceanDesc {
    bool enabled = false;
    float patchSize = 140.f, extent = 1400.f, windSpeed = 12.f, amplitude = 1.f, choppiness = 1.f, foam = 0.5f;
    int resolution = 256, grid = 384, seed = 5;
    glm::vec2 windDir{0.8f, 0.6f};
    glm::vec3 deep{0.004f, 0.018f, 0.026f}, sss{0.03f, 0.18f, 0.17f};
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

struct ShotDesc {
    std::string id;
    int startFrame = 0, frameCount = 0;
    float duration = 0.f;
    std::vector<CamKey> camKeys;
    float shake = 0.f;
    int camSeed = 1;
    LightingDesc lighting;
    std::vector<DrawDesc> draws;
    OceanDesc ocean;
    DebrisDesc debris;
    std::vector<VolumeDesc> volumes;
    bool motionBlur = true;
    float mbStrength = 0.5f;
    int mbSamples = 12;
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

struct SceneDesc {
    int width = 960, height = 540, fps = 24, totalFrames = 0, shadowMapSize = 2048;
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
};

SceneDesc loadScene(const std::string& path);
MeshData loadObj(const std::string& path);
MeshData makeGrid(int n, float extent);
std::vector<float> loadVol(const std::string& path, int& nx, int& ny, int& nz);

struct CameraState {
    glm::vec3 pos, target;
    float fov;
};
CameraState evalCamera(const ShotDesc& s, float t);
float lightningFlash(const LightingDesc& l, float t);
