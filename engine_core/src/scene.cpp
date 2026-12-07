#include "scene.hpp"

#include <glm/gtc/type_ptr.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

using json = nlohmann::json;

static glm::vec3 v3(const json& j, glm::vec3 d = glm::vec3(0.f)) {
    if (!j.is_array() || j.size() < 3) return d;
    return {j[0].get<float>(), j[1].get<float>(), j[2].get<float>()};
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
        m.albedo = v.value("albedo", "");
        m.normal = v.value("normal", "");
        m.orm = v.value("orm", "");
        m.tint = v3(v.value("tint", json()), glm::vec3(1.f));
        m.emissive = v3(v.value("emissive", json()));
        s.materials[k] = m;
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
        auto& cam = js["camera"];
        for (auto& k : cam["keys"]) sh.camKeys.push_back({k.value("t", 0.f), v3(k["pos"]), v3(k["target"]), k.value("fov", 50.f)});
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
            for (auto& m : d["instances"]) {
                glm::mat4 M;
                for (int i = 0; i < 16; ++i) glm::value_ptr(M)[i] = m[i].get<float>();
                dd.instances.push_back(M);
            }
            sh.draws.push_back(std::move(dd));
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
            sh.ocean.deep = v3(o["deep_color"], sh.ocean.deep);
            sh.ocean.sss = v3(o["sss_color"], sh.ocean.sss);
            sh.ocean.seed = o.value("seed", 5);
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
        float w = glm::dot(glm::cross(n, t), bit[i]) < 0.f ? -1.f : 1.f;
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
    if (k.empty()) return {{0, 5, 20}, {0, 3, 0}, 50.f};
    if (k.size() == 1) {
        c = {k[0].pos, k[0].target, k[0].fov};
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
