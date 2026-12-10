#include "scene.hpp"

#include <glm/gtc/type_ptr.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

using json = nlohmann::json;

static glm::vec2 v2(const json& j, glm::vec2 d = glm::vec2(0.f)) {
    if (!j.is_array()) return d;
    if (j.size() == 2) return {j[0].get<float>(), j[1].get<float>()};
    if (j.size() >= 3) return {j[0].get<float>(), j[2].get<float>()}; // [x, y, z] -> XZ
    return d;
}

static glm::vec3 v3(const json& j, glm::vec3 d = glm::vec3(0.f)) {
    if (!j.is_array() || j.size() < 3) return d;
    return {j[0].get<float>(), j[1].get<float>(), j[2].get<float>()};
}

static float optFloat(const json& j, const char* k, float def) {
    if (!j.is_object() || !j.contains(k) || !j[k].is_number()) return def;
    return j[k].get<float>();
}

static int optInt(const json& j, const char* k, int def) {
    if (!j.is_object() || !j.contains(k) || !j[k].is_number()) return def;
    return j[k].get<int>();
}

static std::string optStr(const json& j, const char* k, const std::string& def = "") {
    if (!j.is_object() || !j.contains(k) || !j[k].is_string()) return def;
    return j[k].get<std::string>();
}

static glm::mat4 readMat4(const json& m) {
    glm::mat4 M(1.f);
    if (m.is_array() && m.size() == 16)
        for (int i = 0; i < 16; ++i) glm::value_ptr(M)[i] = m[i].get<float>();
    return M;
}

static LookDesc parseLook(const json& jl) {
    LookDesc lk;
    if (!jl.is_object()) return lk;
    lk.name = optStr(jl, "name", lk.name);
    if (jl.contains("lighting") && jl["lighting"].is_object()) {
        const auto& o = jl["lighting"];
        lk.exposureEv = optFloat(o, "exposure_ev", lk.exposureEv);
        lk.autoExposure = optFloat(o, "auto_exposure", lk.autoExposure);
        lk.sunIntensityMul = optFloat(o, "sun_intensity_mul", lk.sunIntensityMul);
        lk.rimIntensityMul = optFloat(o, "rim_intensity_mul", lk.rimIntensityMul);
        lk.iblIntensityMul = optFloat(o, "ibl_intensity_mul", lk.iblIntensityMul);
        lk.shadowSoftness = optFloat(o, "shadow_softness", lk.shadowSoftness);
        lk.contactShadowStrength = optFloat(o, "contact_shadow_strength", lk.contactShadowStrength);
        lk.contactShadowLength = optFloat(o, "contact_shadow_length", lk.contactShadowLength);
        lk.gtaoStrength = optFloat(o, "gtao_strength", lk.gtaoStrength);
        lk.gtaoRadius = optFloat(o, "gtao_radius", lk.gtaoRadius);
        lk.ssgiStrength = optFloat(o, "ssgi_strength", lk.ssgiStrength);
    }
    if (jl.contains("atmosphere") && jl["atmosphere"].is_object()) {
        const auto& o = jl["atmosphere"];
        lk.fogDensityMul = optFloat(o, "fog_density_mul", lk.fogDensityMul);
        lk.mieG = optFloat(o, "mie_g", lk.mieG);
        lk.mieIntensity = optFloat(o, "mie_intensity", lk.mieIntensity);
        lk.godRaysStrength = optFloat(o, "god_rays_strength", lk.godRaysStrength);
        lk.godRaysDensity = optFloat(o, "god_rays_density", lk.godRaysDensity);
        lk.haloStrength = optFloat(o, "halo_strength", lk.haloStrength);
    }
    if (jl.contains("materials") && jl["materials"].is_object()) {
        const auto& o = jl["materials"];
        lk.microDetailStrength = optFloat(o, "micro_detail_strength", lk.microDetailStrength);
        lk.microDetailScale = optFloat(o, "micro_detail_scale", lk.microDetailScale);
        lk.waterlineWetness = optFloat(o, "waterline_wetness", lk.waterlineWetness);
        lk.wetClearcoatStrength = optFloat(o, "wet_clearcoat_strength", lk.wetClearcoatStrength);
        lk.specularAaStrength = optFloat(o, "specular_aa_strength", lk.specularAaStrength);
        lk.subsurfaceStrength = optFloat(o, "subsurface_strength", lk.subsurfaceStrength);
    }
    if (jl.contains("ocean") && jl["ocean"].is_object()) {
        const auto& o = jl["ocean"];
        lk.sssStrength = optFloat(o, "sss_strength", lk.sssStrength);
        lk.foamStrength = optFloat(o, "foam_strength", lk.foamStrength);
        lk.ssrStrength = optFloat(o, "ssr_strength", lk.ssrStrength);
        lk.glintSharpness = optFloat(o, "glint_sharpness", lk.glintSharpness);
        if (o.contains("deep_color_tint")) lk.deepColorTint = v3(o["deep_color_tint"], lk.deepColorTint);
    }
    if (jl.contains("color") && jl["color"].is_object()) {
        const auto& o = jl["color"];
        if (o.contains("tonemap")) {
            if (o["tonemap"].is_string()) {
                std::string tm = o["tonemap"].get<std::string>();
                if (tm == "aces") lk.tonemap = 0;
                else if (tm == "agx") lk.tonemap = 2;
                else lk.tonemap = 1; // agx_punchy
            } else if (o["tonemap"].is_number_integer()) {
                lk.tonemap = o["tonemap"].get<int>();
            }
        }
        lk.lutPath = optStr(o, "lut_path", lk.lutPath);
        lk.lutStrength = optFloat(o, "lut_strength", lk.lutStrength);
        lk.temperature = optFloat(o, "temperature", lk.temperature);
        lk.tint = optFloat(o, "tint", lk.tint);
        lk.contrast = optFloat(o, "contrast", lk.contrast);
        lk.saturation = optFloat(o, "saturation", lk.saturation);
        lk.vibrance = optFloat(o, "vibrance", lk.vibrance);
        if (o.contains("lift")) lk.lift = v3(o["lift"], lk.lift);
        if (o.contains("gamma")) lk.gamma = v3(o["gamma"], lk.gamma);
        if (o.contains("gain")) lk.gain = v3(o["gain"], lk.gain);
        if (o.contains("shadow_tint")) lk.shadowTint = v3(o["shadow_tint"], lk.shadowTint);
        if (o.contains("highlight_tint")) lk.highlightTint = v3(o["highlight_tint"], lk.highlightTint);
    }
    if (jl.contains("post") && jl["post"].is_object()) {
        const auto& o = jl["post"];
        lk.bloomStrengthMul = optFloat(o, "bloom_strength_mul", lk.bloomStrengthMul);
        lk.bloomStrength = optFloat(o, "bloom_strength", -1.f);
        lk.bloomThreshold = optFloat(o, "bloom_threshold", -1.f);
        lk.bloomKnee = optFloat(o, "bloom_knee", lk.bloomKnee);
        lk.halationStrength = optFloat(o, "halation_strength", lk.halationStrength);
        lk.halationThreshold = optFloat(o, "halation_threshold", lk.halationThreshold);
        lk.anamorphicBloom = optFloat(o, "anamorphic_bloom", lk.anamorphicBloom);
        lk.chromaticAberration = optFloat(o, "chromatic_aberration", lk.chromaticAberration);
        lk.vignette = optFloat(o, "vignette", -1.f);
        lk.grain = optFloat(o, "grain", -1.f);
        lk.sharpen = optFloat(o, "sharpen", lk.sharpen);
    }
    if (jl.contains("tsushima") && jl["tsushima"].is_object()) {
        const auto& o = jl["tsushima"];
        lk.painterlyStrength = optFloat(o, "painterly_strength", lk.painterlyStrength);
        lk.godraySteps = optFloat(o, "godray_steps", lk.godraySteps);
        lk.fogMidDist = optFloat(o, "fog_mid_dist", lk.fogMidDist);
        if (o.contains("distant_silhouette_color"))
            lk.distantSilhouetteColor = v3(o["distant_silhouette_color"], lk.distantSilhouetteColor);
        lk.distantSilhouetteStrength = optFloat(o, "distant_silhouette_strength", lk.distantSilhouetteStrength);
    }
    return lk;
}

static Character25DDesc parseCharacter25D(const json& jc, const Character25DDesc& base = Character25DDesc{}) {
    Character25DDesc c = base;
    if (!jc.is_object()) return c;
    c.enabled = jc.value("enabled", c.enabled);
    c.modelPath = optStr(jc, "model_path", c.modelPath);
    if (jc.contains("position")) c.position = v3(jc["position"], c.position);
    if (jc.contains("rotation")) c.rotationDeg = v3(jc["rotation"], c.rotationDeg);
    else if (jc.contains("rotation_deg")) c.rotationDeg = v3(jc["rotation_deg"], c.rotationDeg);
    if (jc.contains("scale")) {
        if (jc["scale"].is_number()) {
            float sc = std::max(1e-3f, jc["scale"].get<float>());
            c.scale = glm::vec3(sc);
        } else {
            c.scale = glm::max(v3(jc["scale"], c.scale), glm::vec3(1e-3f));
        }
    }
    c.shaderPreset = optStr(jc, "shader_preset", c.shaderPreset);
    c.outlineThickness = std::clamp(optFloat(jc, "outline_thickness", c.outlineThickness), 0.f, 0.25f);
    if (jc.contains("outline_color")) c.outlineColor = glm::clamp(v3(jc["outline_color"], c.outlineColor), glm::vec3(0.f), glm::vec3(1.f));
    c.flatFaceStrength = std::clamp(optFloat(jc, "flat_face_strength", c.flatFaceStrength), 0.f, 1.f);
    c.flatTorsoStrength = std::clamp(optFloat(jc, "flat_torso_strength", c.flatTorsoStrength), 0.f, 1.f);
    c.rimStrength = std::clamp(optFloat(jc, "rim_strength", c.rimStrength), 0.f, 3.f);
    c.grainStrength = std::clamp(optFloat(jc, "grain_strength", c.grainStrength), 0.f, 0.5f);
    c.alphaCutoff = std::clamp(optFloat(jc, "alpha_cutoff", c.alphaCutoff), 0.05f, 0.95f);
    c.turntableDegPerSec = optFloat(jc, "turntable_deg_per_sec", c.turntableDegPerSec);
    return c;
}

static PyChar2DDesc parsePyChar2D(const json& jp, const PyChar2DDesc& base = PyChar2DDesc{}, bool isOverride = false) {
    PyChar2DDesc c = base;
    if (!jp.is_object()) return c;
    c.overridePresent = isOverride;
    c.enabled = jp.value("enabled", c.enabled);
    c.preset = optStr(jp, "preset", c.preset);
    c.animation = optStr(jp, "animation", c.animation);
    c.animPath = optStr(jp, "anim_path", c.animPath);
    c.albedoPath = optStr(jp, "albedo_path", c.albedoPath);
    c.auxPath = optStr(jp, "aux_path", c.auxPath);
    if (jp.contains("position")) c.position = v3(jp["position"], c.position);
    if (jp.contains("velocity")) c.velocity = v3(jp["velocity"], c.velocity);
    if (jp.contains("scale")) {
        if (jp["scale"].is_number()) {
            c.scale = std::max(1e-3f, jp["scale"].get<float>());
        } else if (jp["scale"].is_array() && !jp["scale"].empty() && jp["scale"][0].is_number()) {
            c.scale = std::max(1e-3f, jp["scale"][0].get<float>());
        }
    }
    c.facingMode = optStr(jp, "facing_mode", c.facingMode);
    if (jp.contains("rotation_y_deg") && jp["rotation_y_deg"].is_number()) {
        c.rotationYDeg = jp["rotation_y_deg"].get<float>();
    } else if (jp.contains("rotation") && jp["rotation"].is_array() && jp["rotation"].size() >= 2) {
        c.rotationYDeg = jp["rotation"][1].get<float>();
    }
    c.envLightingStrength = std::clamp(optFloat(jp, "env_lighting_strength", c.envLightingStrength), 0.f, 1.f);
    c.rimLightStrength = std::clamp(optFloat(jp, "rim_light_strength", c.rimLightStrength), 0.f, 3.f);
    c.contactShadowStrength = std::clamp(optFloat(jp, "contact_shadow_strength", c.contactShadowStrength), 0.f, 1.f);
    c.alphaCutoff = std::clamp(optFloat(jp, "alpha_cutoff", c.alphaCutoff), 0.05f, 0.95f);
    c.frameOffset = optFloat(jp, "frame_offset", c.frameOffset);
    return c;
}

SceneDesc loadScene(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open scene " + path);
    json j = json::parse(f);
    SceneDesc s;
    s.width = j.value("width", 960);
    s.height = j.value("height", 540);
    s.fps = j.value("fps", 24);
    s.totalFrames = j.value("total_frames", 0);
    s.shadowMapSize = j.value("shadow_map_size", 2048);
    s.framesDir = j.value("frames_dir", "output/frames");
    for (auto& [k, v] : j["meshes"].items()) s.meshes[k] = v.get<std::string>();
    if (j.contains("volumes"))
        for (auto& [k, v] : j["volumes"].items()) s.volumes[k] = v.get<std::string>();
    for (auto& [k, v] : j["materials"].items()) {
        MaterialDesc m;
        m.albedo = optStr(v, "albedo");
        m.normal = optStr(v, "normal");
        m.orm = optStr(v, "orm");
        m.tint = v3(v.value("tint", json()), glm::vec3(1.f));
        m.emissive = v3(v.value("emissive", json()));
        bool hasOrm = !m.orm.empty();
        m.roughnessScale = optFloat(v, "roughness_scale", hasOrm ? 1.f : 0.784f);
        m.metallicScale = optFloat(v, "metallic_scale", hasOrm ? 1.f : 0.f);
        m.normalStrength = optFloat(v, "normal_strength", 1.f);
        m.subsurface = optFloat(v, "subsurface", 0.f);
        m.windSway = std::max(0.f, optFloat(v, "wind_sway", 0.f));
        m.faceSdf = v.value("face_sdf", false);
        m.faceSlot = std::clamp(optInt(v, "face_slot", 0), 0, 3);
        m.charShading = v.value("char_shading", false);
        m.pomScale = std::clamp(optFloat(v, "pom_scale", 0.f), 0.f, 0.12f);
        {
            std::string pm = optStr(v, "procedural_material", "none");
            if (pm == "peeling_paint") m.proceduralMaterial = 1;
            else if (pm == "layered_stone") m.proceduralMaterial = 2;
            else if (pm == "woven_cloth") m.proceduralMaterial = 3;
            else if (v.contains("procedural_material") && v["procedural_material"].is_number_integer())
                m.proceduralMaterial = std::clamp(v["procedural_material"].get<int>(), 0, 3);
            else m.proceduralMaterial = 0;
            m.procScale = std::clamp(optFloat(v, "proc_scale", 1.f), 0.05f, 32.f);
            m.procWeathering = std::clamp(optFloat(v, "proc_weathering", 0.55f), 0.f, 1.f);
            m.procStrength = std::clamp(optFloat(v, "proc_strength", 1.f), 0.f, 1.5f);
        }
        s.materials[k] = m;
    }
    if (j.contains("look") && j["look"].is_object()) s.look = parseLook(j["look"]);
    {
        std::string rs = optStr(j, "render_style", "");
        if (rs == "tsushima") s.renderStyle = 1;
        else if (j.contains("render_style") && j["render_style"].is_number_integer())
            s.renderStyle = j["render_style"].get<int>();
        s.biome = optStr(j, "biome", "");
    }
    if (j.contains("terrain_heightmap") && j["terrain_heightmap"].is_object()) {
        const auto& tm = j["terrain_heightmap"];
        s.terrainMap.path = optStr(tm, "path");
        s.terrainMap.size = std::max(1.f, optFloat(tm, "size", s.terrainMap.size));
        if (tm.contains("center")) s.terrainMap.center = v2(tm["center"], s.terrainMap.center);
    }
    if (j.contains("wind") && j["wind"].is_object()) {
        const auto& w = j["wind"];
        s.wind.specified = true;
        if (w.contains("dir")) {
            if (w["dir"].is_array() && w["dir"].size() == 2)
                s.wind.dir = glm::vec3(w["dir"][0].get<float>(), 0.f, w["dir"][1].get<float>());
            else
                s.wind.dir = v3(w["dir"], s.wind.dir);
            float dl = glm::length(s.wind.dir);
            s.wind.dir = dl > 1e-4f ? (s.wind.dir / dl) : glm::vec3(0.85f, 0.f, 0.52f);
        }
        s.wind.speed = std::max(0.f, optFloat(w, "speed", s.wind.speed));
        s.wind.gustSpeed = std::max(0.f, optFloat(w, "gust_speed", s.wind.gustSpeed));
        s.wind.gustFreq = std::max(1e-4f, optFloat(w, "gust_freq", s.wind.gustFreq));
        s.wind.gustStrength = std::max(0.f, optFloat(w, "gust_strength", s.wind.gustStrength));
        s.wind.foliageSway = std::max(0.f, optFloat(w, "foliage_sway", s.wind.foliageSway));
    }
    if (j.contains("grass") && j["grass"].is_object()) {
        const auto& g = j["grass"];
        s.grass.enabled = g.value("enabled", false);
        s.grass.count = std::max(0, optInt(g, "count", s.grass.count));
        s.grass.area = std::max(1.f, optFloat(g, "area", s.grass.area));
        if (g.contains("center")) s.grass.center = v2(g["center"], s.grass.center);
        s.grass.heightMin = std::max(0.05f, optFloat(g, "height_min", s.grass.heightMin));
        s.grass.heightMax = std::max(s.grass.heightMin, optFloat(g, "height_max", s.grass.heightMax));
        if (g.contains("base_color")) s.grass.baseColor = v3(g["base_color"], s.grass.baseColor);
        if (g.contains("tip_color")) s.grass.tipColor = v3(g["tip_color"], s.grass.tipColor);
        if (g.contains("sss_color")) s.grass.sssColor = v3(g["sss_color"], s.grass.sssColor);
    }
    if (j.contains("foliage_particles") && j["foliage_particles"].is_object()) {
        const auto& fp = j["foliage_particles"];
        s.foliageParticles.enabled = fp.value("enabled", false);
        s.foliageParticles.count = std::max(0, optInt(fp, "count", s.foliageParticles.count));
        s.foliageParticles.leafType = optStr(fp, "leaf_type", s.foliageParticles.leafType);
        if (fp.contains("volume_size")) {
            if (fp["volume_size"].is_number()) {
                float vs = std::max(2.f, fp["volume_size"].get<float>());
                s.foliageParticles.volumeSize = glm::vec3(vs, vs * 0.36f, vs);
            } else {
                s.foliageParticles.volumeSize = v3(fp["volume_size"], s.foliageParticles.volumeSize);
            }
        }
        if (fp.contains("color_a")) s.foliageParticles.colorA = v3(fp["color_a"], s.foliageParticles.colorA);
        if (fp.contains("color_b")) s.foliageParticles.colorB = v3(fp["color_b"], s.foliageParticles.colorB);
        if (fp.contains("sss_color")) s.foliageParticles.sssColor = v3(fp["sss_color"], s.foliageParticles.sssColor);
        if (fp.contains("canopy_origin"))
            s.foliageParticles.canopyOrigin = v3(fp["canopy_origin"], s.foliageParticles.canopyOrigin);
        s.foliageParticles.canopyRadius = std::max(0.5f, optFloat(fp, "canopy_radius", s.foliageParticles.canopyRadius));
    }
    if (j.contains("bg_matte") && j["bg_matte"].is_object()) {
        const auto& bm = j["bg_matte"];
        s.bgMatte.path = optStr(bm, "path");
        s.bgMatte.yawOffset = optFloat(bm, "yaw_offset", s.bgMatte.yawOffset);
        s.bgMatte.pitchMin = optFloat(bm, "pitch_min", s.bgMatte.pitchMin);
        s.bgMatte.pitchMax = optFloat(bm, "pitch_max", s.bgMatte.pitchMax);
        s.bgMatte.intensity = std::max(0.f, optFloat(bm, "intensity", s.bgMatte.intensity));
        s.bgMatte.fogBlend = std::clamp(optFloat(bm, "fog_blend", s.bgMatte.fogBlend), 0.f, 1.f);
        s.bgMatte.yawSpan = std::clamp(optFloat(bm, "yaw_span", s.bgMatte.yawSpan), 0.6f, 6.2831853f);
    }
    auto parsePaintMode = [](const std::string& pm) -> int {
        if (pm == "subtle_gouache") return 1;
        if (pm == "impasto_oil") return 2;
        if (pm == "two_ink_risograph") return 3;
        if (pm == "halftone_1970s") return 4;
        if (pm == "airbrushed_scifi") return 5;
        if (pm == "cobalt_cathedral") return 6;
        return 0;
    };
    s.pcss = j.value("pcss", false);
    {
        std::string pm = optStr(j, "paint_mode", "");
        if (pm.empty() && j.contains("post") && j["post"].is_object()) pm = optStr(j["post"], "paint_mode", "");
        s.paintMode = parsePaintMode(pm);
        if (s.paintMode == 0) {
            std::string rs = optStr(j, "render_style", "");
            int rsPaint = parsePaintMode(rs);
            if (rsPaint > 0) s.paintMode = rsPaint;
        }
    }
    if (j.contains("radiance_cascades") && j["radiance_cascades"].is_object()) {
        const auto& rc = j["radiance_cascades"];
        s.rc.enabled = rc.value("enabled", false);
        s.rc.cascades = std::clamp(optInt(rc, "cascades", s.rc.cascades), 3, 5);
        s.rc.strength = std::clamp(optFloat(rc, "strength", s.rc.strength), 0.f, 4.f);
        s.rc.bounceFeedback = std::clamp(optFloat(rc, "bounce_feedback", s.rc.bounceFeedback), 0.f, 0.9f);
        if (rc.contains("volume_dim") && rc["volume_dim"].is_array() && rc["volume_dim"].size() >= 3) {
            s.rc.volumeDim = {
                std::clamp(rc["volume_dim"][0].get<int>(), 32, 256),
                std::clamp(rc["volume_dim"][1].get<int>(), 32, 128),
                std::clamp(rc["volume_dim"][2].get<int>(), 32, 256),
            };
        }
        if (rc.contains("volume_min")) s.rc.volumeMin = v3(rc["volume_min"], s.rc.volumeMin);
        if (rc.contains("volume_max")) s.rc.volumeMax = v3(rc["volume_max"], s.rc.volumeMax);
        s.rc.useHwRayQueryGi = rc.value("use_hw_rayquery_gi", j.value("use_hw_rayquery_gi", false));
    } else {
        s.rc.useHwRayQueryGi = j.value("use_hw_rayquery_gi", false);
    }
    if (j.contains("froxel_fog") && j["froxel_fog"].is_object()) {
        const auto& fx = j["froxel_fog"];
        s.froxel.enabled = fx.value("enabled", false);
        s.froxel.maxDist = std::clamp(optFloat(fx, "max_dist", s.froxel.maxDist), 40.f, 600.f);
        if (fx.contains("grid_dim") && fx["grid_dim"].is_array() && fx["grid_dim"].size() >= 3) {
            s.froxel.gridDim = {
                std::clamp(fx["grid_dim"][0].get<int>(), 64, 320),
                std::clamp(fx["grid_dim"][1].get<int>(), 36, 180),
                std::clamp(fx["grid_dim"][2].get<int>(), 32, 256),
            };
        }
    }
    if (j.contains("gaussian_splat") && j["gaussian_splat"].is_object()) {
        const auto& gs = j["gaussian_splat"];
        s.gaussianSplat.enabled = gs.value("enabled", false);
        s.gaussianSplat.path = optStr(gs, "path");
        if (gs.contains("position")) s.gaussianSplat.position = v3(gs["position"], s.gaussianSplat.position);
        if (gs.contains("rotation_deg")) s.gaussianSplat.rotationDeg = v3(gs["rotation_deg"], s.gaussianSplat.rotationDeg);
        if (gs.contains("scale")) {
            if (gs["scale"].is_number()) {
                float sc = std::max(1e-3f, gs["scale"].get<float>());
                s.gaussianSplat.scale = glm::vec3(sc);
            } else {
                s.gaussianSplat.scale = glm::max(v3(gs["scale"], s.gaussianSplat.scale), glm::vec3(1e-3f));
            }
        }
        s.gaussianSplat.maxShDegree = std::clamp(optInt(gs, "max_sh_degree", s.gaussianSplat.maxShDegree), 0, 3);
        s.gaussianSplat.opacityScale = std::clamp(optFloat(gs, "opacity_scale", s.gaussianSplat.opacityScale), 0.f, 4.f);
        s.gaussianSplat.maxSplats = std::clamp(optInt(gs, "max_splats", s.gaussianSplat.maxSplats), 1, 4000000);
    }
    if (j.contains("character_25d") && j["character_25d"].is_object()) {
        s.character25d = parseCharacter25D(j["character_25d"]);
    }
    if (j.contains("py_character_2d") && j["py_character_2d"].is_object()) {
        s.pyChar2d = parsePyChar2D(j["py_character_2d"]);
    }
    if (j.contains("volumetric_clouds")) {
        if (j["volumetric_clouds"].is_boolean()) {
            s.clouds.enabled = j["volumetric_clouds"].get<bool>();
        } else if (j["volumetric_clouds"].is_object()) {
            const auto& vc = j["volumetric_clouds"];
            s.clouds.enabled = vc.value("enabled", true);
            s.clouds.coverage = std::clamp(optFloat(vc, "coverage", s.clouds.coverage), 0.f, 1.f);
            s.clouds.baseAlt = std::max(100.f, optFloat(vc, "base_alt", s.clouds.baseAlt));
            s.clouds.topAlt = std::max(s.clouds.baseAlt + 200.f, optFloat(vc, "top_alt", s.clouds.topAlt));
            s.clouds.steps = std::clamp(optInt(vc, "steps", s.clouds.steps), 16, 160);
            s.clouds.noiseDim = std::clamp(optInt(vc, "noise_dim", s.clouds.noiseDim), 32, 128);
            s.clouds.density = std::clamp(optFloat(vc, "density", s.clouds.density), 0.002f, 0.25f);
            s.clouds.silverLining = std::clamp(optFloat(vc, "silver_lining", s.clouds.silverLining), 0.f, 2.f);
            s.clouds.shadowStrength = std::clamp(optFloat(vc, "shadow_strength", s.clouds.shadowStrength), 0.f, 1.f);
        }
    }
    if (j.contains("cloud_coverage") && j["cloud_coverage"].is_number()) {
        s.clouds.coverage = std::clamp(j["cloud_coverage"].get<float>(), 0.f, 1.f);
    }
    if (j.contains("fractured_assets") && j["fractured_assets"].is_object()) {
        for (auto& [k, v] : j["fractured_assets"].items()) {
            FracturedAssetDesc fa;
            fa.id = k;
            fa.glb = optStr(v, "glb");
            fa.chunksJson = optStr(v, "chunks_json");
            fa.exteriorMaterial = optStr(v, "exterior_material");
            fa.interiorMaterial = optStr(v, "interior_material");
            fa.multiPartPrefix = optStr(v, "multi_part_prefix");
            fa.chunkCount = optInt(v, "chunk_count", 0);
            s.fracturedAssets[k] = std::move(fa);
        }
    }
    s.lodErrorPixels = j.value("lod_error_pixels", 1.f);
    if (j.contains("flipbooks") && j["flipbooks"].is_object())
        for (auto& [k, v] : j["flipbooks"].items()) s.flipbooks[k] = v.get<std::string>();
    if (j.contains("post") && j["post"].is_object()) {
        s.vignette = j["post"].value("vignette", 0.f);
        s.grain = j["post"].value("grain", 0.f);
    }
    if (j.contains("hdri") && j["hdri"].is_object()) {
        s.hdri = j["hdri"].value("path", std::string());
        s.hdriRange = j["hdri"].value("range", 64.f);
    }
    for (auto& ji : j.value("impostors", json::array())) {
        ImpostorDesc d;
        d.id = ji.value("id", "impostor");
        auto& a = ji["atlas"];
        d.albedo = a.value("albedo", "");
        d.normal = a.value("normal", "");
        d.depth = a.value("depth", "");
        d.meta = ji.value("meta", "");
        d.instances = ji.value("instances", "");
        d.count = ji.value("count", 0);
        d.tint = v3(ji.value("tint", json()), glm::vec3(1.f));
        s.impostors.push_back(d);
    }
    for (auto& jh : j.value("hero_meshes", json::array())) {
        HeroMeshDesc h;
        h.id = jh.value("id", "hero");
        h.glb = jh.value("glb", "");
        h.meshletCache = jh.value("meshlet_cache", "");
        h.material = jh.value("material", "");
        h.tint = v3(jh.value("tint", json()), glm::vec3(1.f));
        auto readMat = [](const json& m) {
            glm::mat4 M(1.f);
            if (m.is_array() && m.size() == 16)
                for (int i = 0; i < 16; ++i) glm::value_ptr(M)[i] = m[i].get<float>();
            return M;
        };
        if (jh.contains("instances"))
            for (auto& m : jh["instances"]) h.instances.push_back(readMat(m));
        if (jh.contains("transform")) h.instances.push_back(readMat(jh["transform"]));
        if (h.instances.empty()) h.instances.push_back(glm::mat4(1.f));
        s.heroMeshes.push_back(h);
    }
    for (auto& js : j["shots"]) {
        ShotDesc sh;
        sh.id = js.value("id", "shot");
        sh.startFrame = js.value("start_frame", 0);
        sh.frameCount = js.value("frame_count", 1);
        sh.duration = js.value("duration", 1.f);
        sh.simTimeScale = std::max(0.f, optFloat(js, "sim_time_scale", 1.f));
        sh.simPrewarm = std::max(0.f, optFloat(js, "sim_prewarm", 0.f));
        sh.camClearance = std::max(0.f, optFloat(js, "cam_clearance", 0.f));
        auto parseRamp = [&](const json& jr) {
            if (!jr.is_object()) return;
            SimRampDesc rd;
            rd.startT = optFloat(jr, "start_t", 0.f);
            rd.endT = optFloat(jr, "end_t", rd.startT);
            rd.fromScale = std::max(0.f, optFloat(jr, "from_scale", sh.simTimeScale));
            rd.toScale = std::max(0.f, optFloat(jr, "to_scale", sh.simTimeScale));
            sh.simRamps.push_back(rd);
        };
        if (js.contains("sim_ramp")) {
            if (js["sim_ramp"].is_array()) {
                for (const auto& jr : js["sim_ramp"]) parseRamp(jr);
            } else {
                parseRamp(js["sim_ramp"]);
            }
        }
        for (const auto& jr : js.value("sim_ramps", json::array())) parseRamp(jr);
        std::sort(sh.simRamps.begin(), sh.simRamps.end(),
                  [](const SimRampDesc& a, const SimRampDesc& b) { return a.startT < b.startT; });
        auto& cam = js["camera"];
        sh.focalMm = optFloat(cam, "focal_mm", optFloat(js, "focal_mm", 35.f));
        sh.fStop = std::max(0.f, optFloat(cam, "f_stop", optFloat(js, "f_stop", 0.f)));
        sh.focalDistance = std::max(0.f, optFloat(cam, "focal_distance", optFloat(js, "focal_distance", 0.f)));
        sh.dutchDeg = optFloat(cam, "dutch_deg", optFloat(js, "dutch_deg", 0.f));
        sh.springShakeGain = std::max(0.f, optFloat(cam, "spring_shake_gain", optFloat(js, "spring_shake_gain", 1.f)));
        sh.oceanRollDeg = optFloat(cam, "ocean_roll_deg", optFloat(js, "ocean_roll_deg", 0.f));
        sh.subframes = std::max(1, optInt(js, "subframes", optInt(cam, "subframes", 1)));
        sh.shutterAngle = std::clamp(optFloat(js, "shutter_angle", optFloat(cam, "shutter_angle", 180.f)), 1.f, 360.f);
        sh.sunJitterDeg = std::max(0.f, optFloat(js, "sun_jitter_deg", 0.53f));
        for (auto& k : cam["keys"]) {
            CamKey ck{};
            ck.t = k.value("t", 0.f);
            ck.pos = v3(k["pos"]);
            ck.target = v3(k["target"]);
            ck.focalMm = optFloat(k, "focal_mm", 0.f);
            ck.fStop = std::max(0.f, optFloat(k, "f_stop", 0.f));
            ck.focalDistance = std::max(0.f, optFloat(k, "focal_distance", 0.f));
            ck.dutchDeg = optFloat(k, "dutch_deg", 0.f);
            if (k.contains("fov") && k["fov"].is_number()) {
                ck.fov = k["fov"].get<float>();
            } else if (ck.focalMm > 1.f) {
                ck.fov = glm::degrees(2.f * std::atan(12.f / ck.focalMm));
            } else {
                ck.fov = 50.f;
            }
            sh.camKeys.push_back(ck);
        }
        sh.shake = cam.value("shake", 0.f);
        sh.camSeed = cam.value("seed", 1);
        auto& L = js["lighting"];
        auto& l = sh.lighting;
        l.sunDir = glm::normalize(v3(L["sun_dir"], {0, 1, 0}));
        l.sunColor = v3(L["sun_color"], glm::vec3(1));
        l.sunIntensity = L.value("sun_intensity", 1.f);
        l.skyZenith = v3(L["sky_zenith"]);
        l.skyHorizon = v3(L["sky_horizon"]);
        l.fogColor = v3(L["fog_color"]);
        l.fogDensity = L.value("fog_density", 0.005f);
        l.fogFalloff = L.value("fog_height_falloff", 0.06f);
        l.exposure = L.value("exposure", 1.f);
        l.bloomStrength = L.value("bloom_strength", 0.05f);
        l.bloomThreshold = L.value("bloom_threshold", 1.f);
        l.lightningIntensity = L.value("lightning_intensity", 6.f);
        l.rain = L.value("rain", 0.f);
        l.cloudiness = L.value("cloudiness", 0.5f);
        l.hdriRotation = L.value("hdri_rotation", 0.f);
        l.hdriIntensity = L.value("hdri_intensity", 1.f);
        if (L.contains("rim_dir")) {
            l.rim = true;
            l.rimDir = glm::normalize(v3(L["rim_dir"], {0.f, 0.15f, 1.f}));
            l.rimColor = v3(L["rim_color"], glm::vec3(1.f, 0.72f, 0.38f));
            l.rimIntensity = L.value("rim_intensity", 6.f);
        }
        for (auto& t : L.value("lightning_times", json::array())) l.lightningTimes.push_back(t.get<float>());
        for (auto& p : L.value("point_lights", json::array()))
            l.lights.push_back({v3(p["pos"]), v3(p["color"], glm::vec3(1)), p.value("intensity", 10.f),
                                p.value("radius", 30.f), p.value("flicker", 0.f), p.value("start_time", 0.f),
                                p.value("beacon", false), p.value("decay", 0.f)});
        for (auto& d : js["draws"]) {
            DrawDesc dd;
            dd.mesh = d["mesh"];
            dd.material = d["material"];
            dd.floatOnOcean = d.value("float_on_ocean", false);
            dd.floatSpan = d.value("float_span", 0.8f);
            if (d.contains("velocity")) dd.velocity = v3(d["velocity"]);
            dd.visibleFrom = d.value("visible_from", 0.f);
            dd.visibleUntil = d.value("visible_until", 1e9f);
            dd.deformGroup = optInt(d, "deform_group", -1);
            dd.wake = d.value("wake", false);
            dd.vcache = optStr(d, "vcache");
            for (auto& m : d["instances"]) dd.instances.push_back(readMat4(m));
            sh.draws.push_back(std::move(dd));
        }
        for (auto& jd : js.value("destructibles", json::array())) {
            DestructibleInstanceDesc di;
            di.id = optStr(jd, "id", "destructible");
            di.asset = optStr(jd, "asset");
            if (jd.contains("transform")) di.transform = readMat4(jd["transform"]);
            di.floatOnOcean = jd.value("float_on_ocean", false);
            di.floatSpan = optFloat(jd, "float_span", 0.8f);
            if (jd.contains("velocity")) di.velocity = v3(jd["velocity"]);
            di.bondStrength = optFloat(jd, "bond_strength", 1.f);
            di.density = optFloat(jd, "density", 650.f);
            di.buoyancy = optFloat(jd, "buoyancy", 1.55f);
            di.clusterIslands = jd.value("cluster_islands", true);
            di.deformGroup = optInt(jd, "deform_group", -1);
            sh.destructibles.push_back(std::move(di));
        }
        for (auto& ji : js.value("fracture_impacts", json::array())) {
            FractureImpactDesc fi;
            fi.targetId = optStr(ji, "target_id");
            fi.time = optFloat(ji, "time", 0.f);
            fi.kind = optStr(ji, "kind", "shatter");
            if (ji.contains("local_origin")) fi.localOrigin = v3(ji["local_origin"]);
            if (ji.contains("local_dir")) fi.localDir = v3(ji["local_dir"], glm::vec3(0.f, -1.f, 0.f));
            fi.radius = optFloat(ji, "radius", 6.f);
            fi.impulse = optFloat(ji, "impulse", 20.f);
            fi.damage = optFloat(ji, "damage", 3.f);
            fi.splinters = optInt(ji, "splinters", 250);
            sh.fractureImpacts.push_back(std::move(fi));
        }
        for (auto& jdf : js.value("deformations", json::array())) {
            DeformationDesc df;
            df.deformGroup = optInt(jdf, "deform_group", -1);
            df.time = optFloat(jdf, "time", 0.f);
            df.rampDuration = optFloat(jdf, "ramp_duration", 0.12f);
            if (jdf.contains("local_center")) df.localCenter = v3(jdf["local_center"]);
            if (jdf.contains("local_dir")) df.localDir = v3(jdf["local_dir"], glm::vec3(0.f, -1.f, 0.f));
            df.radius = optFloat(jdf, "radius", 4.f);
            df.depth = optFloat(jdf, "depth", 0.7f);
            df.lipHeight = optFloat(jdf, "lip_height", 0.16f);
            df.buckleFreq = optFloat(jdf, "buckle_freq", 2.2f);
            df.charStrength = optFloat(jdf, "char_strength", 0.85f);
            df.emberDecay = optFloat(jdf, "ember_decay", 1.8f);
            df.style = optInt(jdf, "style", 0);
            sh.deformations.push_back(df);
        }
        auto& o = js["ocean"];
        sh.ocean.enabled = o.value("enabled", false);
        if (sh.ocean.enabled) {
            sh.ocean.patchSize = o.value("patch_size", 140.f);
            sh.ocean.extent = o.value("extent", 1400.f);
            sh.ocean.resolution = o.value("resolution", 256);
            sh.ocean.grid = o.value("grid", 384);
            sh.ocean.windSpeed = o.value("wind_speed", 12.f);
            auto wd = o.value("wind_dir", json::array({0.8, 0.6}));
            sh.ocean.windDir = glm::normalize(glm::vec2(wd[0].get<float>(), wd[1].get<float>()));
            sh.ocean.amplitude = o.value("amplitude", 1.f);
            sh.ocean.choppiness = o.value("choppiness", 1.f);
            sh.ocean.foam = o.value("foam", 0.5f);
            if (o.contains("deep_color")) sh.ocean.deep = v3(o["deep_color"], sh.ocean.deep);
            if (o.contains("sss_color")) sh.ocean.sss = v3(o["sss_color"], sh.ocean.sss);
            sh.ocean.seed = o.value("seed", 5);

            sh.ocean.coastalShoreline = o.value("coastal_shoreline", j.value("coastal_shoreline", false));
            sh.ocean.seaLevel = optFloat(o, "sea_level", 0.f);
            if (o.contains("coast_center")) sh.ocean.coastCenter = v2(o["coast_center"], sh.ocean.coastCenter);
            else if (!s.terrainMap.path.empty()) sh.ocean.coastCenter = s.terrainMap.center;
            if (o.contains("coast_span")) {
                sh.ocean.coastSpan = glm::max(v2(o["coast_span"], sh.ocean.coastSpan), glm::vec2(16.f));
            } else if (!s.terrainMap.path.empty()) {
                sh.ocean.coastSpan = glm::vec2(s.terrainMap.size, s.terrainMap.size);
            }
            sh.ocean.waterPalette = optStr(o, "water_palette", "emerald");
            sh.ocean.clarity = std::clamp(optFloat(o, "clarity", 1.f), 0.35f, 2.5f);
            sh.ocean.depthScale = std::clamp(optFloat(o, "depth_scale", 1.f), 0.2f, 3.0f);
            sh.ocean.foamBoost = std::clamp(optFloat(o, "foam_boost", 1.f), 0.f, 3.0f);
            // Pope & Fry (1997) / Morel & Prieur (1977) calibrated RGB palettes from NeuralSpecOcean
            glm::vec3 palAbs{0.68f, 0.148f, 0.068f}, palScat{0.012f, 0.192f, 0.228f}, palDeep{0.0026f, 0.036f, 0.124f};
            if (sh.ocean.waterPalette == "maldives") {
                palAbs = {0.54f, 0.092f, 0.040f}; palScat = {0.018f, 0.268f, 0.305f}; palDeep = {0.0042f, 0.068f, 0.178f};
            } else if (sh.ocean.waterPalette == "pacific") {
                palAbs = {0.86f, 0.215f, 0.046f}; palScat = {0.005f, 0.096f, 0.225f}; palDeep = {0.0014f, 0.018f, 0.118f};
            } else if (sh.ocean.waterPalette == "jade") {
                palAbs = {0.66f, 0.118f, 0.112f}; palScat = {0.019f, 0.228f, 0.162f}; palDeep = {0.0030f, 0.048f, 0.082f};
            } else if (sh.ocean.waterPalette == "nordic") {
                palAbs = {0.82f, 0.245f, 0.158f}; palScat = {0.010f, 0.108f, 0.142f}; palDeep = {0.0018f, 0.020f, 0.064f};
            }
            sh.ocean.absorption = palAbs / sh.ocean.clarity;
            sh.ocean.scatterColor = palScat;
            if (sh.ocean.coastalShoreline && !o.contains("deep_color")) sh.ocean.deep = palDeep;
            if (o.contains("absorption")) sh.ocean.absorption = glm::max(v3(o["absorption"], sh.ocean.absorption), glm::vec3(0.005f));
            if (o.contains("scatter_color")) sh.ocean.scatterColor = v3(o["scatter_color"], sh.ocean.scatterColor);
            if (o.contains("seabed_color")) sh.ocean.seabedColor = v3(o["seabed_color"], sh.ocean.seabedColor);
            for (const auto& ob : o.value("coastal_obstacles", json::array())) {
                if (!ob.is_object()) continue;
                CoastalObstacleDesc co;
                if (ob.contains("pos")) co.pos = v2(ob["pos"], co.pos);
                float rDef = optFloat(ob, "radius", 2.0f);
                co.radiusX = std::max(0.3f, optFloat(ob, "radius_x", rDef));
                co.radiusZ = std::max(0.3f, optFloat(ob, "radius_z", rDef));
                co.yaw = optFloat(ob, "yaw", 0.f);
                co.support = optFloat(ob, "support", sh.ocean.seaLevel - 0.5f);
                co.topY = optFloat(ob, "top_y", sh.ocean.seaLevel + 1.5f);
                sh.ocean.coastalObstacles.push_back(co);
            }
        }
        auto& db = js["debris"];
        sh.debris.enabled = db.value("enabled", false);
        if (sh.debris.enabled) {
            sh.debris.mesh = db["mesh"];
            sh.debris.material = db["material"];
            sh.debris.explode = db.value("mode", "explode") == "explode";
            sh.debris.count = db.value("count", 1000);
            sh.debris.origin = v3(db["origin"]);
            sh.debris.startTime = db.value("start_time", 0.f);
            sh.debris.speed = db.value("speed", 15.f);
            sh.debris.spread = db.value("spread", 40.f);
            sh.debris.gravity = db.value("gravity", -9.81f);
            sh.debris.seed = db.value("seed", 1);
            sh.debris.scale = db.value("scale", 1.f);
            for (auto& e : db.value("emitters", json::array()))
                sh.debris.emitters.push_back({v3(e["origin"]), e.value("start_time", 0.f), e.value("speed", sh.debris.speed),
                                              e.value("count", 0)});
            if (sh.debris.emitters.empty())
                sh.debris.emitters.push_back({sh.debris.origin, sh.debris.startTime, sh.debris.speed, sh.debris.count});
            int total = 0;
            for (auto& e : sh.debris.emitters) total += e.count;
            sh.debris.count = total;
        }
        auto parseVol = [&](const json& vo) {
            VolumeDesc v;
            v.enabled = vo.value("enabled", false);
            if (!v.enabled) return;
            v.kind = vo.value("kind", 0);
            v.grid = vo.value("grid", "");
            v.bmin = v3(vo["bounds_min"]);
            v.bmax = v3(vo["bounds_max"], glm::vec3(1));
            v.density = vo.value("density", 1.f);
            v.albedo = v3(vo["albedo"], glm::vec3(0.3f));
            v.emission = v3(vo["emission"]);
            v.emissionStrength = vo.value("emission_strength", 0.f);
            v.startTime = vo.value("start_time", 0.f);
            v.riseSpeed = vo.value("rise_speed", 1.f);
            v.seed = vo.value("seed", 0.f);
            sh.volumes.push_back(v);
        };
        if (js.contains("volume")) parseVol(js["volume"]);
        for (auto& vo : js.value("volumes", json::array())) parseVol(vo);
        auto& mb = js["motion_blur"];
        sh.motionBlur = mb.value("enabled", true);
        sh.mbStrength = mb.value("strength", 0.5f);
        sh.mbSamples = mb.value("samples", 12);
        for (const auto& jfe : js.value("face_emotions", json::array())) {
            if (!jfe.is_object()) continue;
            FaceTrackDesc tr;
            tr.slot = std::clamp(optInt(jfe, "slot", 0), 0, 3);
            for (const auto& jk : jfe.value("keys", json::array())) {
                if (!jk.is_object()) continue;
                FaceKeyDesc fk;
                fk.t = optFloat(jk, "t", 0.f);
                fk.eyeOpen = optFloat(jk, "eye_open", fk.eyeOpen);
                fk.squintLower = optFloat(jk, "squint_lower", fk.squintLower);
                fk.pupilScale = optFloat(jk, "pupil_scale", fk.pupilScale);
                if (jk.contains("gaze_xy")) fk.gazeXY = v2(jk["gaze_xy"], fk.gazeXY);
                fk.browHeight = optFloat(jk, "brow_height", fk.browHeight);
                fk.browTilt = optFloat(jk, "brow_tilt", fk.browTilt);
                fk.browFurrow = optFloat(jk, "brow_furrow", fk.browFurrow);
                fk.mouthCurve = optFloat(jk, "mouth_curve", fk.mouthCurve);
                fk.mouthOpen = optFloat(jk, "mouth_open", fk.mouthOpen);
                fk.mouthWidth = optFloat(jk, "mouth_width", fk.mouthWidth);
                fk.browShadow = optFloat(jk, "brow_shadow", fk.browShadow);
                fk.tearLevel = optFloat(jk, "tear_level", fk.tearLevel);
                fk.blushIntensity = optFloat(jk, "blush_intensity", fk.blushIntensity);
                fk.microTremor = optFloat(jk, "micro_tremor", fk.microTremor);
                tr.keys.push_back(fk);
            }
            std::sort(tr.keys.begin(), tr.keys.end(),
                      [](const FaceKeyDesc& a, const FaceKeyDesc& b) { return a.t < b.t; });
            if (!tr.keys.empty()) sh.faceEmotions.push_back(std::move(tr));
        }
        if (js.contains("character_25d") && js["character_25d"].is_object()) {
            sh.character25dOverride = parseCharacter25D(js["character_25d"], s.character25d);
        }
        if (js.contains("py_character_2d") && js["py_character_2d"].is_object()) {
            sh.pyChar2dOverride = parsePyChar2D(js["py_character_2d"], s.pyChar2d, true);
        }
        s.shots.push_back(std::move(sh));
    }
    if (!s.totalFrames)
        for (auto& sh : s.shots) s.totalFrames = std::max(s.totalFrames, sh.startFrame + sh.frameCount);
    return s;
}

// ------------------------------------------------------------------------------- OBJ loader
static void computeTangents(MeshData& m) {
    std::vector<glm::vec3> tan(m.vertices.size(), glm::vec3(0)), bit(m.vertices.size(), glm::vec3(0));
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        uint32_t a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
        const Vertex &A = m.vertices[a], &B = m.vertices[b], &C = m.vertices[c];
        glm::vec3 e1 = B.pos - A.pos, e2 = C.pos - A.pos;
        glm::vec2 d1 = B.uv - A.uv, d2 = C.uv - A.uv;
        float det = d1.x * d2.y - d2.x * d1.y;
        if (std::fabs(det) < 1e-12f) continue;
        float r = 1.f / det;
        glm::vec3 t = (e1 * d2.y - e2 * d1.y) * r, bt = (e2 * d1.x - e1 * d2.x) * r;
        for (uint32_t k : {a, b, c}) { tan[k] += t; bit[k] += bt; }
    }
    for (size_t i = 0; i < m.vertices.size(); ++i) {
        glm::vec3 n = m.vertices[i].normal;
        glm::vec3 t = tan[i] - n * glm::dot(n, tan[i]);
        if (glm::dot(t, t) < 1e-12f) t = std::fabs(n.x) < 0.9f ? glm::cross(n, glm::vec3(1, 0, 0)) : glm::cross(n, glm::vec3(0, 1, 0));
        t = glm::normalize(t);
        // Vulkan top-left UVs have +v pointing down, while OpenGL normal maps (+G = up) align with -dP/dv.
        float w = glm::dot(glm::cross(n, t), -bit[i]) < 0.f ? -1.f : 1.f;
        m.vertices[i].tangent = glm::vec4(t, w);
    }
}

MeshData loadObj(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open mesh " + path);
    std::vector<glm::vec3> P, N;
    std::vector<glm::vec2> T;
    MeshData m;
    std::unordered_map<std::string, uint32_t> cache;
    std::string line;
    auto vertexFor = [&](const std::string& tok) -> uint32_t {
        auto it = cache.find(tok);
        if (it != cache.end()) return it->second;
        int vi = 0, ti = 0, ni = 0;
        const char* s = tok.c_str();
        vi = std::atoi(s);
        const char* p1 = std::strchr(s, '/');
        if (p1) {
            if (p1[1] != '/') ti = std::atoi(p1 + 1);
            const char* p2 = std::strchr(p1 + 1, '/');
            if (p2) ni = std::atoi(p2 + 1);
        }
        auto fix = [](int i, size_t n) { return i < 0 ? (int)n + i : i - 1; };
        Vertex v{};
        v.pos = P.at(fix(vi, P.size()));
        v.uv = ti ? T.at(fix(ti, T.size())) : glm::vec2(0);
        v.uv.y = 1.f - v.uv.y;
        v.normal = ni ? N.at(fix(ni, N.size())) : glm::vec3(0);
        m.vertices.push_back(v);
        m.bmin = glm::min(m.bmin, v.pos);
        m.bmax = glm::max(m.bmax, v.pos);
        return cache[tok] = (uint32_t)m.vertices.size() - 1;
    };
    bool needNormals = false;
    while (std::getline(f, line)) {
        std::istringstream ss(line);
        std::string t;
        ss >> t;
        if (t == "v") { glm::vec3 p; ss >> p.x >> p.y >> p.z; P.push_back(p); }
        else if (t == "vn") { glm::vec3 n; ss >> n.x >> n.y >> n.z; N.push_back(n); }
        else if (t == "vt") { glm::vec2 u; ss >> u.x >> u.y; T.push_back(u); }
        else if (t == "f") {
            std::vector<uint32_t> poly;
            std::string tok;
            while (ss >> tok) {
                poly.push_back(vertexFor(tok));
                if (tok.find("//") == std::string::npos && std::count(tok.begin(), tok.end(), '/') < 2) needNormals = true;
            }
            for (size_t k = 1; k + 1 < poly.size(); ++k) {
                m.indices.push_back(poly[0]);
                m.indices.push_back(poly[k]);
                m.indices.push_back(poly[k + 1]);
            }
        }
    }
    if (needNormals || N.empty()) {
        for (auto& v : m.vertices) v.normal = glm::vec3(0);
        for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
            Vertex &a = m.vertices[m.indices[i]], &b = m.vertices[m.indices[i + 1]], &c = m.vertices[m.indices[i + 2]];
            glm::vec3 n = glm::cross(b.pos - a.pos, c.pos - a.pos);
            a.normal += n; b.normal += n; c.normal += n;
        }
    }
    for (auto& v : m.vertices) v.normal = glm::dot(v.normal, v.normal) > 0 ? glm::normalize(v.normal) : glm::vec3(0, 1, 0);
    computeTangents(m);
    return m;
}

MeshData makeGrid(int n, float extent) {
    // radial-density grid: denser near the centre (camera region), coarser towards the horizon
    MeshData m;
    for (int z = 0; z <= n; ++z)
        for (int x = 0; x <= n; ++x) {
            float u = (float)x / n * 2.f - 1.f, v = (float)z / n * 2.f - 1.f;
            float warp = 0.5f * extent;
            glm::vec3 p(std::copysign(u * u, u) * 0.75f + u * 0.25f, 0, std::copysign(v * v, v) * 0.75f + v * 0.25f);
            p *= warp;
            Vertex vt{};
            vt.pos = p;
            vt.normal = {0, 1, 0};
            vt.uv = {p.x, p.z};
            vt.tangent = {1, 0, 0, 1};
            m.vertices.push_back(vt);
        }
    for (int z = 0; z < n; ++z)
        for (int x = 0; x < n; ++x) {
            uint32_t a = z * (n + 1) + x;
            m.indices.insert(m.indices.end(), {a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2});
        }
    m.bmin = glm::vec3(-extent * 0.5f, -10, -extent * 0.5f);
    m.bmax = glm::vec3(extent * 0.5f, 10, extent * 0.5f);
    return m;
}

std::vector<float> loadVol(const std::string& path, int& nx, int& ny, int& nz) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "VOL1", 4)) throw std::runtime_error("bad volume file " + path);
    int32_t d[3];
    f.read(reinterpret_cast<char*>(d), 12);
    nx = d[0]; ny = d[1]; nz = d[2];
    std::vector<float> data((size_t)nx * ny * nz);
    f.read(reinterpret_cast<char*>(data.data()), (std::streamsize)(data.size() * 4));
    return data;
}

// --------------------------------------------------------------------------- camera / events
static float hash1(float x) { return glm::fract(std::sin(x * 127.1f) * 43758.5453f); }
static float noise1(float x) {
    float i = std::floor(x), f = x - i;
    float u = f * f * (3 - 2 * f);
    return glm::mix(hash1(i), hash1(i + 1), u) * 2.f - 1.f;
}

static glm::vec3 catmull(const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& p2, const glm::vec3& p3, float t) {
    float t2 = t * t, t3 = t2 * t;
    return 0.5f * ((2.f * p1) + (-p0 + p2) * t + (2.f * p0 - 5.f * p1 + 4.f * p2 - p3) * t2 + (-p0 + 3.f * p1 - 3.f * p2 + p3) * t3);
}

CameraState evalCamera(const ShotDesc& s, float t) {
    const auto& k = s.camKeys;
    CameraState c{};
    c.focalMm = s.focalMm;
    c.fStop = s.fStop;
    c.focalDistance = s.focalDistance;
    c.dutchDeg = s.dutchDeg;
    if (k.empty()) {
        c.pos = {0, 5, 20};
        c.target = {0, 3, 0};
        c.fov = 50.f;
        return c;
    }
    auto effFocal = [&](const CamKey& ck) { return ck.focalMm > 0.f ? ck.focalMm : s.focalMm; };
    auto effFStop = [&](const CamKey& ck) { return ck.fStop > 0.f ? ck.fStop : s.fStop; };
    auto effFocus = [&](const CamKey& ck) { return ck.focalDistance > 0.f ? ck.focalDistance : s.focalDistance; };
    auto effDutch = [&](const CamKey& ck) { return std::fabs(ck.dutchDeg) > 1e-4f ? ck.dutchDeg : s.dutchDeg; };
    if (k.size() == 1) {
        c.pos = k[0].pos;
        c.target = k[0].target;
        c.fov = k[0].fov;
        c.focalMm = effFocal(k[0]);
        c.fStop = effFStop(k[0]);
        c.focalDistance = effFocus(k[0]);
        c.dutchDeg = effDutch(k[0]);
    } else {
        float T = k.back().t > 0 ? k.back().t : 1.f;
        float u = glm::clamp(t / T, 0.f, 1.f);
        u = u * u * (3.f - 2.f * u) * 0.7f + u * 0.3f;  // ease in/out, never fully stops
        float tt = u * T;
        size_t i = 0;
        while (i + 2 < k.size() && tt > k[i + 1].t) ++i;
        float seg = k[i + 1].t - k[i].t;
        float lt = seg > 0 ? (tt - k[i].t) / seg : 0.f;
        const auto& a = k[i > 0 ? i - 1 : i];
        const auto& d = k[i + 2 < k.size() ? i + 2 : i + 1];
        c.pos = catmull(a.pos, k[i].pos, k[i + 1].pos, d.pos, lt);
        c.target = catmull(a.target, k[i].target, k[i + 1].target, d.target, lt);
        c.fov = glm::mix(k[i].fov, k[i + 1].fov, lt);
        c.focalMm = glm::mix(effFocal(k[i]), effFocal(k[i + 1]), lt);
        c.fStop = glm::mix(effFStop(k[i]), effFStop(k[i + 1]), lt);
        c.focalDistance = glm::mix(effFocus(k[i]), effFocus(k[i + 1]), lt);
        c.dutchDeg = glm::mix(effDutch(k[i]), effDutch(k[i + 1]), lt);
    }
    if (s.shake > 0) {
        float sd = (float)(s.camSeed % 1000);
        glm::vec3 j(noise1(t * 1.7f + sd) + 0.4f * noise1(t * 5.3f + sd * 2),
                    noise1(t * 1.3f + sd + 31) + 0.4f * noise1(t * 4.1f + sd + 7),
                    noise1(t * 1.1f + sd + 77));
        float dist = glm::length(c.target - c.pos);
        c.pos += j * s.shake * 0.35f;
        c.target += j * s.shake * 0.012f * dist;
    }
    return c;
}

float evalSimTimeScale(const ShotDesc& s, float tCam) {
    if (s.simRamps.empty()) return std::max(0.f, s.simTimeScale);
    float scale = s.simRamps.front().fromScale;
    for (const SimRampDesc& r : s.simRamps) {
        if (tCam <= r.startT) break;
        if (tCam >= r.endT || r.endT <= r.startT + 1e-5f) {
            scale = r.toScale;
        } else {
            float u = glm::clamp((tCam - r.startT) / (r.endT - r.startT), 0.f, 1.f);
            float sm = u * u * (3.f - 2.f * u);
            scale = glm::mix(r.fromScale, r.toScale, sm);
            break;
        }
    }
    return std::max(0.f, scale);
}

float lightningFlash(const LightingDesc& l, float t) {
    float f = 0.f;
    for (float lt : l.lightningTimes) {
        float d = t - lt;
        if (d < 0.f || d > 0.8f) continue;
        // main stroke + two return strokes
        f += std::exp(-d * 18.f) + 0.6f * std::exp(-std::fabs(d - 0.12f) * 40.f) + 0.4f * std::exp(-std::fabs(d - 0.26f) * 35.f);
    }
    return f;
}

glm::mat4 evalBuoyancy4Pt(const glm::mat4& baseTransform, const glm::vec3& velocity, float halfLen, float halfBeam,
                          float t, float dt, bool oceanEnabled, const std::function<float(float, float)>& water,
                          BuoyancyState& state) {
    glm::vec3 basePos = glm::vec3(baseTransform[3]) + velocity * t;
    float sx = std::max(glm::length(glm::vec3(baseTransform[0])), 1e-4f);
    float sy = std::max(glm::length(glm::vec3(baseTransform[1])), 1e-4f);
    float sz = std::max(glm::length(glm::vec3(baseTransform[2])), 1e-4f);
    glm::mat4 Rbase(1.f);
    Rbase[0] = glm::vec4(glm::vec3(baseTransform[0]) / sx, 0.f);
    Rbase[1] = glm::vec4(glm::vec3(baseTransform[1]) / sy, 0.f);
    Rbase[2] = glm::vec4(glm::vec3(baseTransform[2]) / sz, 0.f);
    glm::mat4 Sbase = glm::scale(glm::mat4(1.f), glm::vec3(sx, sy, sz));

    if (!oceanEnabled) {
        return glm::translate(glm::mat4(1.f), basePos) * Rbase * Sbase;
    }

    glm::vec2 fwdXZ(Rbase[2].x, Rbase[2].z);
    fwdXZ = glm::length(fwdXZ) > 1e-4f ? glm::normalize(fwdXZ) : glm::vec2(0.f, 1.f);
    glm::vec2 rightXZ(Rbase[0].x, Rbase[0].z);
    rightXZ = glm::length(rightXZ) > 1e-4f ? glm::normalize(rightXZ) : glm::vec2(1.f, 0.f);

    float pLen = std::max(0.45f, halfLen * sz * 0.72f);
    float pBeam = std::max(0.35f, halfBeam * sx * 0.75f);

    float hBow = water(basePos.x + fwdXZ.x * pLen, basePos.z + fwdXZ.y * pLen);
    float hStern = water(basePos.x - fwdXZ.x * pLen, basePos.z - fwdXZ.y * pLen);
    float hStbd = water(basePos.x + rightXZ.x * pBeam, basePos.z + rightXZ.y * pBeam);
    float hPort = water(basePos.x - rightXZ.x * pBeam, basePos.z - rightXZ.y * pBeam);
    float hMid = water(basePos.x, basePos.z);

    float targetHeave = 0.20f * hMid + 0.20f * (hBow + hStern + hStbd + hPort);
    float targetPitch = std::clamp(std::atan2(hStern - hBow, 2.f * pLen), -0.32f, 0.32f);
    float targetRoll = std::clamp(std::atan2(hStbd - hPort, 2.f * pBeam), -0.40f, 0.40f);

    float vesselLen = 2.f * halfLen * sz;
    float bigShip = std::clamp((vesselLen - 4.f) / 28.f, 0.f, 1.f);
    float wHeave = glm::mix(5.2f, 2.65f, bigShip);
    float wPitch = glm::mix(4.6f, 2.25f, bigShip);
    float wRoll = glm::mix(4.2f, 1.95f, bigShip);
    float zeta = glm::mix(0.78f, 0.70f, bigShip);

    if (!state.initialized) {
        state.heave = targetHeave;
        state.pitch = targetPitch;
        state.roll = targetRoll;
        state.heaveVel = state.pitchVel = state.rollVel = 0.f;
        state.initialized = true;
    } else if (dt > 1e-6f) {
        auto stepSpring = [](float& x, float& v, float target, float omega, float z, float stepDt) {
            float dtc = std::min(stepDt, 0.05f);
            float a = omega * omega * (target - x) - 2.f * z * omega * v;
            v += a * dtc;
            x += v * dtc;
        };
        stepSpring(state.heave, state.heaveVel, targetHeave, wHeave, zeta, dt);
        stepSpring(state.pitch, state.pitchVel, targetPitch, wPitch, zeta, dt);
        stepSpring(state.roll, state.rollVel, targetRoll, wRoll, zeta, dt);
    }

    return glm::translate(glm::mat4(1.f), glm::vec3(basePos.x, basePos.y + state.heave, basePos.z)) * Rbase *
           glm::rotate(glm::mat4(1.f), state.pitch, glm::vec3(1.f, 0.f, 0.f)) *
           glm::rotate(glm::mat4(1.f), state.roll, glm::vec3(0.f, 0.f, 1.f)) * Sbase;
}

FaceKeyDesc evalFaceEmotion(const FaceTrackDesc& tr, float t) {
    if (tr.keys.empty()) return FaceKeyDesc{};
    if (tr.keys.size() == 1 || t <= tr.keys.front().t) return tr.keys.front();
    if (t >= tr.keys.back().t) return tr.keys.back();
    size_t i = 0;
    while (i + 1 < tr.keys.size() && tr.keys[i + 1].t < t) ++i;
    const FaceKeyDesc& a = tr.keys[i];
    const FaceKeyDesc& b = tr.keys[i + 1];
    const float span = std::max(b.t - a.t, 1e-5f);
    const float u = std::clamp((t - a.t) / span, 0.f, 1.f);
    FaceKeyDesc r;
    r.t = t;
    r.eyeOpen = glm::mix(a.eyeOpen, b.eyeOpen, u);
    r.squintLower = glm::mix(a.squintLower, b.squintLower, u);
    r.pupilScale = glm::mix(a.pupilScale, b.pupilScale, u);
    r.gazeXY = glm::mix(a.gazeXY, b.gazeXY, u);
    r.browHeight = glm::mix(a.browHeight, b.browHeight, u);
    r.browTilt = glm::mix(a.browTilt, b.browTilt, u);
    r.browFurrow = glm::mix(a.browFurrow, b.browFurrow, u);
    r.mouthCurve = glm::mix(a.mouthCurve, b.mouthCurve, u);
    r.mouthOpen = glm::mix(a.mouthOpen, b.mouthOpen, u);
    r.mouthWidth = glm::mix(a.mouthWidth, b.mouthWidth, u);
    r.browShadow = glm::mix(a.browShadow, b.browShadow, u);
    r.tearLevel = glm::mix(a.tearLevel, b.tearLevel, u);
    r.blushIntensity = glm::mix(a.blushIntensity, b.blushIntensity, u);
    r.microTremor = glm::mix(a.microTremor, b.microTremor, u);
    return r;
}
