"""Scene builder: high-level scene description -> explicit render manifest for the C++ core.

Resolves assets through the asset layer (only what the script needs), lays out props,
generates camera key-frames from the camera move vocabulary, expands lighting moods into
physical parameters, and schedules events (lightning, explosions) shared by the renderer,
the audio synthesiser and the post-production layer so picture and sound stay in sync.
"""
from __future__ import annotations

import copy
import math
import re
from pathlib import Path

import numpy as np

from .asset_pipeline.manager import IMPOSTOR_TAGS, AssetManager
from .asset_pipeline.meshes import resolve_generator, tsushima_terrain_field

# Curated Ghost of Tsushima biome parameters aligned with engine_core/src/scene.hpp (#116)
BIOME_CONFIGS = {
    "crimson_autumn": {
        "wind": {"dir": [0.96, 0.0, 0.28], "speed": 9.5, "gust_speed": 14.0, "gust_freq": 0.085,
                 "gust_strength": 1.40, "foliage_sway": 1.0},
        "grass": {"count": 196608, "area": 88.0, "center": [0.0, -8.0], "height_min": 0.68, "height_max": 1.65,
                  "base_color": [0.14, 0.13, 0.07], "tip_color": [0.90, 0.82, 0.64], "sss_color": [1.0, 0.78, 0.40]},
        "foliage_particles": {"count": 16384, "leaf_type": "maple", "volume_size": [72.0, 26.0, 72.0],
                              "color_a": [0.84, 0.09, 0.04], "color_b": [0.98, 0.32, 0.05],
                              "sss_color": [1.0, 0.26, 0.05]},
        "sun_dir": [0.22, 0.21, -0.952], "sun_color": [1.0, 0.72, 0.40], "sun_intensity": 4.5,
        "sky_zenith": [0.10, 0.16, 0.30], "sky_horizon": [0.85, 0.56, 0.36],
        "fog_color": [0.68, 0.48, 0.36], "fog_density": 0.0052,
    },
    "golden_temple": {
        "wind": {"dir": [0.92, 0.0, 0.39], "speed": 7.5, "gust_speed": 11.5, "gust_freq": 0.075,
                 "gust_strength": 1.15, "foliage_sway": 0.90},
        "grass": {"count": 196608, "area": 88.0, "center": [0.0, -8.0], "height_min": 0.62, "height_max": 1.50,
                  "base_color": [0.18, 0.14, 0.05], "tip_color": [0.95, 0.78, 0.34], "sss_color": [1.0, 0.82, 0.30]},
        "foliage_particles": {"count": 16384, "leaf_type": "ginkgo", "volume_size": [72.0, 26.0, 72.0],
                              "color_a": [0.95, 0.68, 0.06], "color_b": [1.0, 0.84, 0.18],
                              "sss_color": [1.0, 0.80, 0.15]},
        "sun_dir": [0.20, 0.23, -0.952], "sun_color": [1.0, 0.78, 0.42], "sun_intensity": 4.8,
        "sky_zenith": [0.14, 0.21, 0.36], "sky_horizon": [0.92, 0.68, 0.38],
        "fog_color": [0.76, 0.58, 0.36], "fog_density": 0.0055,
    },
    "storm_duel": {
        "wind": {"dir": [0.98, 0.0, -0.20], "speed": 14.5, "gust_speed": 20.0, "gust_freq": 0.095,
                 "gust_strength": 1.85, "foliage_sway": 1.35},
        "grass": {"count": 196608, "area": 88.0, "center": [0.0, -8.0], "height_min": 0.75, "height_max": 1.75,
                  "base_color": [0.08, 0.11, 0.10], "tip_color": [0.56, 0.62, 0.60], "sss_color": [0.68, 0.78, 0.86]},
        "foliage_particles": {"count": 16384, "leaf_type": "maple", "volume_size": [72.0, 26.0, 72.0],
                              "color_a": [0.72, 0.07, 0.05], "color_b": [0.24, 0.22, 0.24],
                              "sss_color": [0.92, 0.18, 0.08]},
        "sun_dir": [0.18, 0.26, -0.948], "sun_color": [0.74, 0.80, 0.92], "sun_intensity": 2.6,
        "sky_zenith": [0.07, 0.10, 0.17], "sky_horizon": [0.34, 0.40, 0.48],
        "fog_color": [0.28, 0.34, 0.42], "fog_density": 0.0068,
    },
}

LIGHT_PRESETS = {
    "stormy_day":   ((0.35, 0.42, -0.65), (1.00, 0.94, 0.86), 1.70, (0.16, 0.18, 0.21),    (0.62, 0.63, 0.65),    (0.50, 0.52, 0.55),    0.0040, 0.80, 0.07),
    #               to-sun dir            sun colour          sun I  sky zenith             sky horizon          fog colour             fog   expo  bloom
    "stormy_night": ((-0.3, 0.55, -0.6), (0.55, 0.65, 0.85), 0.45, (0.010, 0.013, 0.020), (0.040, 0.048, 0.060), (0.030, 0.037, 0.046), 0.010, 2.2, 0.10),
    "night":        ((-0.4, 0.6, -0.5),  (0.60, 0.70, 0.95), 0.35, (0.006, 0.008, 0.016), (0.025, 0.030, 0.045), (0.020, 0.025, 0.035), 0.006, 2.4, 0.10),
    "overcast":     ((0.3, 0.8, 0.2),    (0.90, 0.92, 0.95), 1.20, (0.30, 0.34, 0.38),    (0.55, 0.58, 0.60),    (0.50, 0.53, 0.56),    0.006, 0.9, 0.05),
    "golden_hour":  ((0.8, 0.14, 0.35),  (1.00, 0.62, 0.32), 3.20, (0.18, 0.28, 0.48),    (0.95, 0.62, 0.38),    (0.80, 0.58, 0.42),    0.004, 0.8, 0.08),
    "noon":         ((0.25, 0.92, 0.3),  (1.00, 0.97, 0.92), 4.00, (0.18, 0.36, 0.70),    (0.60, 0.72, 0.85),    (0.62, 0.72, 0.82),    0.002, 0.6, 0.04),
    "dawn":         ((-0.75, 0.16, -0.5), (1.00, 0.70, 0.55), 1.80, (0.16, 0.22, 0.36),   (0.85, 0.62, 0.55),    (0.62, 0.58, 0.60),    0.010, 1.0, 0.07),
    "dusk":         ((0.7, 0.10, -0.6),  (0.95, 0.50, 0.45), 1.30, (0.08, 0.09, 0.22),    (0.60, 0.38, 0.42),    (0.40, 0.32, 0.38),    0.008, 1.2, 0.08),
    "foggy":        ((0.3, 0.6, 0.3),    (0.85, 0.87, 0.90), 0.80, (0.45, 0.48, 0.50),    (0.62, 0.64, 0.65),    (0.60, 0.62, 0.63),    0.030, 1.0, 0.04),
}
FRAMING = {"extreme_wide": (6.0, 60.0), "wide": (3.2, 52.0), "medium": (1.9, 45.0), "close": (1.0, 35.0)}
LAND = {"lighthouse", "pillar", "tree", "terrain", "bridge", "wall", "torii", "maple", "tsushima_terrain"}
GALLEON_LENGTH = 41.0
FLEET_SPEED = 2.6   # m/s (~5 knots): ships under sail; drives hull motion and the Kelvin wake
RIM_MOODS = {"stormy_day"}                 # moods that get the storm-break warm rim backlight
HDRI_MOODS = {"stormy_day", "golden_hour", "dusk", "dawn"}
RIM_COLOR, RIM_INTENSITY = (1.0, 0.72, 0.38), 6.0
HDRI_TARGET_MEAN = 0.28                     # sky brightness matched to the preset exposure
EXPLODE_WORDS = r"\b(explod\w*|explosion|shatter\w*|smash\w*|crash\w*|blast\w*|burst\w*|destroy\w*)\b"


def _is_subsurface_mat(name: str, preset: str = "") -> bool:
    s = (name + " " + preset).lower()
    return any(w in s for w in ("sail", "canvas", "foliage", "leaf", "leaves", "cloth", "flag"))


def _mat_entry(mat: dict, name: str = "", tint=None, emissive=None, roughness_scale=None, metallic_scale=None,
               normal_strength: float = 1.0, subsurface: float | None = None, wind_sway: float = 0.0,
               face_sdf: bool = False, face_slot: int = 0, char_shading: bool = False,
               pom_scale: float | None = None, procedural_material: str = "none",
               proc_scale: float = 1.0, proc_weathering: float = 0.55, proc_strength: float = 1.0) -> dict:
    has_orm = bool(mat.get("orm"))
    if roughness_scale is None:
        roughness_scale = 1.0 if has_orm else float(mat.get("roughness", 0.784))
    if metallic_scale is None:
        metallic_scale = 1.0 if has_orm else float(mat.get("metallic", 0.0))
    if subsurface is None:
        subsurface = 0.6 if _is_subsurface_mat(name, mat.get("preset", "")) else 0.0
    if pom_scale is None:
        s_low = (name + " " + mat.get("preset", "")).lower()
        pom_scale = 0.028 if any(k in s_low for k in ("torii", "bark", "stone", "rock", "lantern", "cliff")) else 0.0
    entry = {
        "albedo": mat.get("albedo", ""), "normal": mat.get("normal", ""), "orm": mat.get("orm", ""),
        "tint": list(tint) if tint is not None else [1, 1, 1],
        "emissive": list(emissive) if emissive is not None else [0, 0, 0],
        "roughness_scale": round(float(roughness_scale), 4),
        "metallic_scale": round(float(metallic_scale), 4),
        "normal_strength": round(float(normal_strength), 4),
        "subsurface": round(float(subsurface), 4),
        "wind_sway": round(float(wind_sway), 4),
    }
    if pom_scale > 0.0:
        entry["pom_scale"] = round(float(pom_scale), 4)
    if procedural_material and procedural_material != "none":
        entry["procedural_material"] = str(procedural_material)
        entry["proc_scale"] = round(float(proc_scale), 4)
        entry["proc_weathering"] = round(float(proc_weathering), 4)
        entry["proc_strength"] = round(float(proc_strength), 4)
    if face_sdf:
        entry["face_sdf"] = True
        entry["face_slot"] = int(face_slot)
    if char_shading:
        entry["char_shading"] = True
    return entry


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    if len(h) != 6:
        return [1.0, 0.7, 0.4]
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def obj_bounds(path: Path):
    vs = [list(map(float, ln.split()[1:4])) for ln in path.read_text().splitlines() if ln.startswith("v ")]
    a = np.array(vs)
    return a.min(0), a.max(0)


def trs(pos, yaw=0.0, scale=1.0, pitch=0.0, roll=0.0):
    """Column-major 4x4 (glm layout) as a flat list."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    R = Ry @ Rx @ Rz * (scale if np.isscalar(scale) else np.array(scale))
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = pos
    return [round(float(x), 5) for x in M.T.ravel()]


class SceneBuilder:
    def __init__(self, root: Path, log=print, engine: Path | None = None, shader_dir: Path | None = None,
                 real_ships: bool = True):
        self.root = root
        self.real_ships = real_ships
        self.log = log
        self.assets = AssetManager(root, log)
        if engine:
            self.assets.engine = Path(engine)
        if shader_dir:
            self.assets.shader_dir = Path(shader_dir)

    # ------------------------------------------------------------------ public
    def build(self, scene: dict, out_dir: Path) -> dict:
        fps = scene["fps"]
        look = scene.get("look")
        if not isinstance(look, dict):
            try:
                from .look_presets import resolve_look
                look = resolve_look(self.root, (scene.get("post") or {}).get("look"), scene)
            except Exception:  # noqa: BLE001
                look = None
        shadow_size = 2048
        if isinstance(look, dict) and look.get("lighting", {}).get("shadow_map_size"):
            shadow_size = int(look["lighting"]["shadow_map_size"])
        self.render_style = str(scene.get("render_style") or "realistic").lower()
        self.is_tsushima = self.render_style == "tsushima"
        self.biome = str(scene.get("biome") or ("crimson_autumn" if self.is_tsushima else "")).lower()
        no_overlays = bool(scene.get("post", {}).get("no_overlays", False) or self.is_tsushima)
        manifest = {"width": scene["width"], "height": scene["height"], "fps": fps,
                    "render_style": self.render_style, "biome": self.biome,
                    "volumetric_clouds": bool(scene.get("volumetric_clouds", False)),
                    "cloud_coverage": float(scene.get("cloud_coverage", 0.52)),
                    "paint_mode": str(scene.get("paint_mode", "off")),
                    "frames_dir": str((out_dir / "frames").relative_to(self.root)),
                    "shadow_map_size": shadow_size, "meshes": {}, "materials": {}, "volumes": {}, "shots": [],
                    "impostors": [], "hero_meshes": [], "fractured_assets": {}, "lod_error_pixels": 1.0,
                    "grass": {"enabled": False}, "foliage_particles": {"enabled": False},
                    "post": {"vignette": float(scene.get("post", {}).get("vignette", 0.0)),
                             "grain": float(scene.get("post", {}).get("grain", 0.0)),
                             "no_overlays": no_overlays,
                             "engine_grade": bool(look)}}
        if isinstance(look, dict):
            manifest["look"] = look
        self.bounds = {}
        self.out_dir = out_dir
        self.impostor_info, self.hero_info, self.fractured_info = {}, {}, {}
        self.tsushima_hmap = None
        asset_by_id = {a["id"]: a for a in scene["assets"]}
        used = {e["asset"] for s in scene["shots"] for e in s["elements"]}
        self.ship_draws = {}
        galleons = [aid for aid in used if resolve_generator(asset_by_id.get(aid, {}).get("generator", aid)) == "galleon"]
        ship_variants = self.assets.ships(GALLEON_LENGTH) if galleons and self.real_ships else []
        if galleons:
            self.log(f"[assets] ships: {'%d CC0 PBR models' % len(ship_variants) if ship_variants else 'procedural galleon'}")
        for aid in list(used):
            if ship_variants:
                break
            if resolve_generator(asset_by_id.get(aid, {}).get("generator", aid)) == "galleon":
                if not asset_by_id.get(aid, {}).get("destructible"):
                    used.add(f"{aid}_sails")
                    asset_by_id.setdefault(f"{aid}_sails", {"id": f"{aid}_sails", "generator": "galleon_sails",
                                                            "material": "canvas", "source": "procedural", "path": "",
                                                            "prompt": ""})
        self.battle = any(s["vfx"].get("battle") for s in scene["shots"])
        self.has_destruction = any(s["vfx"].get("destruction") or s.get("destruction_events") for s in scene["shots"])
        if any(s["vfx"]["debris"] for s in scene["shots"]) or self.has_destruction:
            used.add("__debris")
            if self.has_destruction:
                used.add("__debris_stone")
        if any(s["vfx"]["ocean"] for s in scene["shots"]) and any(e["asset"] in LAND for s in scene["shots"]
                                                                   for e in s["elements"]):
            if not any(e["asset"] in ("bridge", "wall") for s in scene["shots"] for e in s["elements"]):
                used.add("rock")
                asset_by_id.setdefault("rock", {"id": "rock", "generator": "rock", "material": "rock",
                                                "source": "procedural", "path": "", "prompt": ""})
        forest = any(set(asset_by_id.get(e["asset"], {}).get("tags") or []) & IMPOSTOR_TAGS
                     for s in scene["shots"] for e in s["elements"])
        if any(not s["vfx"]["ocean"] for s in scene["shots"]):
            if self.is_tsushima:
                gid = "tsushima_terrain"
                used.add(gid)
                asset_by_id.setdefault(gid, {"id": gid, "generator": gid, "material": "tsushima_meadow",
                                             "source": "procedural", "path": "", "prompt": ""})
                self.tsushima_hmap = self.assets.terrain_heightmap(seed=42, size=360.0, res=512)
                manifest["terrain_heightmap"] = {
                    "path": self.tsushima_hmap["path"],
                    "size": float(self.tsushima_hmap["size"]),
                    "center": list(self.tsushima_hmap["center"]),
                }
                if "rock" in asset_by_id and asset_by_id["rock"].get("material") in ("", "rock"):
                    asset_by_id["rock"]["material"] = "mossy_stone"
            else:
                gid = "meadow" if forest else "terrain"
                used.add(gid)
                asset_by_id.setdefault(gid, {"id": gid, "generator": gid, "material": "grass" if forest else "rock",
                                             "source": "procedural", "path": "", "prompt": ""})
        if self.is_tsushima:
            bcfg = BIOME_CONFIGS.get(self.biome, BIOME_CONFIGS["crimson_autumn"])
            ts_ov = scene.get("tsushima_overrides") or {}
            wind_cfg = {**bcfg["wind"], **(ts_ov.get("wind") or {})}
            wdir = np.array(wind_cfg["dir"], float)
            wdir /= max(float(np.linalg.norm(wdir)), 1e-6)
            wind_cfg["dir"] = [round(float(x), 4) for x in wdir]
            grass_cfg = {"enabled": True, **bcfg["grass"]}
            if ts_ov.get("grass_count"):
                grass_cfg["count"] = max(1000, min(int(ts_ov["grass_count"]), 2000000))
            mh_y, _ = tsushima_terrain_field(4.2, -26.2)
            fol_cfg = {
                "enabled": True, **bcfg["foliage_particles"],
                "canopy_origin": [4.2, round(float(mh_y) + 7.2, 3), -26.2],
                "canopy_radius": 9.5,
            }
            if ts_ov.get("leaf_count"):
                fol_cfg["count"] = max(512, min(int(ts_ov["leaf_count"]), 1000000))
            manifest["wind"] = wind_cfg
            manifest["grass"] = grass_cfg
            manifest["foliage_particles"] = fol_cfg
        self.hdri = None
        hdri_mood = next((sh["lighting"]["mood"] for sh in scene["shots"] if sh["lighting"]["mood"] in HDRI_MOODS), None)
        if hdri_mood and self.real_ships:
            self.hdri = self.assets.hdri(mood=hdri_mood)
            if self.hdri:
                manifest["hdri"] = {"path": self.hdri["ktx2"], "range": self.hdri["range"]}
        if self.real_ships and (self.battle or self.has_destruction):   # explosion bursts render as flipbook smoke / fire
            manifest["flipbooks"] = {"smoke": self.assets.flipbook("smoke"), "fire": self.assets.flipbook("fire")}
        self.log(f"[assets] resolving {len(used)} assets required by the script")
        for aid in sorted(used):
            if aid == "__debris_stone":
                a = {"id": "debris_stone", "generator": "rock", "material": "stone",
                     "source": "procedural", "path": "", "prompt": ""}
            else:
                a = asset_by_id.get(aid) or ({"id": "debris_splinter", "generator": "splinter", "material": "raw_wood",
                                              "source": "procedural", "path": "", "prompt": ""} if (self.battle or galleons) else
                                             {"id": "debris_shard", "generator": "shard", "material": "planks",
                                              "source": "procedural", "path": "", "prompt": ""})
            mid = a["id"]
            tags = set(a.get("tags") or [])
            is_dest = bool(a.get("destructible")) or ("destructible" in tags)
            if tags & IMPOSTOR_TAGS:
                info = self.assets.impostor(a)
                self.impostor_info[mid] = info
                self.bounds[mid] = (np.array(info["center"]) - info["radius"], np.array(info["center"]) + info["radius"])
                self.log(f"  {mid:12s} impostor atlases={Path(info['albedo']).parent}  (BC7/KTX2)")
                continue
            if "hero" in tags and not is_dest:
                info = self.assets.hero_mesh(a)
                mat = self.assets.material_ktx2(self.assets.material(f"{mid}_mat", a["material"], a["source"], a.get("prompt", "")))
                manifest["materials"][f"{mid}_mat"] = _mat_entry(mat, name=mid)
                self.hero_info[mid] = info
                self.bounds[mid] = (np.array(info["bounds"]["min"]), np.array(info["bounds"]["max"]))
                self.log(f"  {mid:12s} hero glb={info['glb']}  material={mat['preset']}")
                continue
            if mid in galleons and ship_variants:
                ids = []
                for v in ship_variants:
                    did = f"{mid}__{v['id']}"
                    manifest["meshes"][did] = v["glb"]
                    for i, part in enumerate(v["parts"]):
                        manifest["materials"][f"{did}#{i}"] = _mat_entry(part, name=part.get("name", did), tint=part.get("tint", [1, 1, 1]))
                    manifest["materials"][did] = manifest["materials"][f"{did}#0"]
                    ids.append(did)
                self.ship_draws[mid] = ids
                self.bounds[mid] = (np.array(ship_variants[0]["bounds"]["min"]), np.array(ship_variants[0]["bounds"]["max"]))
                if is_dest:
                    v0 = ship_variants[0]
                    did0 = f"{mid}__{v0['id']}"
                    int_mat = self.assets.material_ktx2(
                        self.assets.material(f"{mid}_interior_mat", a.get("interior_material") or "raw_wood", "procedural"))
                    manifest["materials"][f"{mid}_interior_mat"] = _mat_entry(int_mat, name=f"{mid}_interior")
                    frac = self.assets.fracture(a, v0["glb"], style_override="ship" if a.get("fracture_style", "auto") == "auto" else None)
                    fid = f"{mid}_frac"
                    manifest["fractured_assets"][fid] = {
                        "glb": frac["glb"], "chunks_json": frac["chunks_json"],
                        "exterior_material": did0, "interior_material": f"{mid}_interior_mat",
                        "multi_part_prefix": did0, "chunk_count": frac["chunk_count"],
                    }
                    self.fractured_info[mid] = {**frac, "frac_id": fid, "style": frac["style"]}
                continue
            if mid == "maple" or a.get("generator") in ("maple", "maple_hero"):
                mh = self.assets.maple_hero(a, biome=self.biome or "crimson_autumn")
                manifest["meshes"][mid] = mh["glb"]
                for pi, part in enumerate(mh["parts"]):
                    manifest["materials"][f"{mid}#{pi}"] = _mat_entry(
                        part, name=part["name"], tint=part["tint"],
                        subsurface=part["subsurface"], wind_sway=part["wind_sway"],
                        pom_scale=0.030 if pi == 0 else 0.0,
                    )
                manifest["materials"][mid] = manifest["materials"][f"{mid}#0"]
                self.bounds[mid] = (np.array(mh["bounds"]["min"]), np.array(mh["bounds"]["max"]))
                self.log(f"  {mid:12s} hero maple glb={mh['glb']} ({mh['bounds']['triangles']} tris, wind_sway=0.85, sss=0.85)")
                continue
            mesh = self.assets.mesh(a)
            mat = self.assets.material_ktx2(self.assets.material(f"{mid}_mat", a["material"], a["source"], a.get("prompt", "")))
            manifest["meshes"][mid] = mesh
            manifest["materials"][f"{mid}_mat"] = _mat_entry(mat, name=mid)
            self.bounds[mid] = obj_bounds(self.root / mesh)
            if is_dest:
                int_mat_name = a.get("interior_material") or ("raw_wood" if resolve_generator(a.get("generator", mid)) in ("galleon", "ship", "crate") else "stone")
                int_mat = self.assets.material_ktx2(self.assets.material(f"{mid}_interior_mat", int_mat_name, "procedural"))
                manifest["materials"][f"{mid}_interior_mat"] = _mat_entry(int_mat, name=f"{mid}_interior")
                frac = self.assets.fracture(a, mesh)
                fid = f"{mid}_frac"
                manifest["fractured_assets"][fid] = {
                    "glb": frac["glb"], "chunks_json": frac["chunks_json"],
                    "exterior_material": f"{mid}_mat", "interior_material": f"{mid}_interior_mat",
                    "multi_part_prefix": "", "chunk_count": frac["chunk_count"],
                }
                self.fractured_info[mid] = {**frac, "frac_id": fid, "style": frac["style"]}
            self.log(f"  {mid:12s} mesh={mesh}  material={mat['preset']}" + ("  [destructible]" if is_dest else ""))

        frame, t_global = 0, 0.0
        events = {"thunder": [], "impacts": [], "overlays": [], "slowmo_windows": [], "slowmo_transitions": []}
        for idx, shot in enumerate(scene["shots"]):
            n = max(1, round(shot["duration"] * fps))
            built = self._shot(shot, idx, manifest, frame, n, fps, t_global, events)
            manifest["shots"].append(built)
            frame += n
            t_global += n / fps
        manifest["total_frames"] = frame
        manifest["duration"] = t_global
        if isinstance(scene.get("character_25d"), dict):
            manifest["character_25d"] = copy.deepcopy(scene["character_25d"])
        if isinstance(scene.get("py_character_2d"), dict) and scene["py_character_2d"].get("enabled"):
            from .py_char_2d import prepare_py_character_2d_for_manifest
            manifest["py_character_2d"] = copy.deepcopy(scene["py_character_2d"])
            manifest = prepare_py_character_2d_for_manifest(manifest, root=self.root)
        self.assets.save()
        return {"manifest": manifest, "events": events}

    # ------------------------------------------------------------- sim timing
    @staticmethod
    def _eval_sim_scale(s: dict, t_cam: float) -> float:
        ramps = s.get("sim_ramps") or []
        if not ramps:
            return max(0.0, float(s.get("sim_time_scale", 1.0)))
        scale = float(ramps[0]["from_scale"])
        for r in ramps:
            st, et = float(r["start_t"]), float(r["end_t"])
            if t_cam <= st:
                break
            if t_cam >= et or et <= st + 1e-5:
                scale = float(r["to_scale"])
            else:
                u = max(0.0, min(1.0, (t_cam - st) / (et - st)))
                sm = u * u * (3.0 - 2.0 * u)
                scale = float(r["from_scale"]) * (1.0 - sm) + float(r["to_scale"]) * sm
                break
        return max(0.0, scale)

    @classmethod
    def _sim_time_at(cls, s: dict, t_cam: float) -> float:
        pre = max(0.0, float(s.get("sim_prewarm", 0.0)))
        if t_cam <= 0.0:
            return pre
        if not (s.get("sim_ramps") or []):
            return pre + t_cam * max(0.0, float(s.get("sim_time_scale", 1.0)))
        steps = 120
        dt = t_cam / steps
        acc = pre
        for i in range(steps):
            acc += cls._eval_sim_scale(s, (i + 0.5) * dt) * dt
        return acc

    @classmethod
    def _cam_time_for_sim(cls, s: dict, t_sim: float, dur: float) -> float:
        pre = max(0.0, float(s.get("sim_prewarm", 0.0)))
        if t_sim <= pre:
            return 0.05
        steps = 200
        dt = dur / steps
        acc = pre
        for i in range(steps):
            nxt = acc + cls._eval_sim_scale(s, (i + 0.5) * dt) * dt
            if nxt >= t_sim:
                frac = (t_sim - acc) / max(nxt - acc, 1e-6)
                return min(dur - 0.05, (i + frac) * dt)
            acc = nxt
        return dur * 0.5

    # ------------------------------------------------------------------- shots
    def _shot(self, s, idx, manifest, start, n, fps, t0, events):
        rng = np.random.default_rng(1000 + idx)
        dur = n / fps
        vfx = s["vfx"]
        ocean = vfx["ocean"]
        draws, placed, fleet = [], {}, []
        destructibles, fracture_impacts, deformations = [], [], []
        face_emotions: list[dict] = []
        dest_by_asset: dict[str, list[dict]] = {}
        next_deform_group = 0
        sail = np.zeros(3)   # fleet velocity (m/s); the camera and the battle effects travel with the fleet
        hero_pos = np.zeros(3)
        char_world_pos = None
        centers = 0
        has_galleon_and_bridge = ({e["asset"] for e in s["elements"]} >= {"galleon", "bridge"})
        island = ocean and any(e["asset"] in (LAND - {"bridge"}) for e in s["elements"])
        land_y = 1.4 if island else 0.0

        scatters = []
        for e in s["elements"]:
            aid = e["asset"]
            if aid in self.hero_info:
                lo, hi = self.bounds[aid]
                pos = np.array([0.0, -float(lo[1]), 0.0]) if centers == 0 else np.array([40.0 * centers, -float(lo[1]), 30.0])
                M = trs(pos, 0.35, 1.0)
                h = next((x for x in manifest["hero_meshes"] if x["id"] == aid), None)
                if h is None:
                    info = self.hero_info[aid]
                    manifest["hero_meshes"].append({"id": aid, "glb": info["glb"], "meshlet_cache": info["meshlet_cache"],
                                                    "material": f"{aid}_mat", "instances": [M]})
                if centers == 0:
                    hero_pos = pos.copy()
                centers += 1
                placed[aid] = (pos, float(hi[1] - lo[1]))
                continue
            if aid in self.impostor_info:
                scatters.append(e)
                lo, hi = self.bounds[aid]
                placed.setdefault(aid, (np.zeros(3), float(hi[1] - lo[1])))
                continue
            if aid not in manifest["meshes"] and aid not in self.ship_draws:
                continue
            lo, hi = self.bounds[aid]
            height = float(hi[1] - lo[1])
            inst, bob = [], False
            gen = resolve_generator(aid)
            span = 0.8
            if gen == "galleon":
                span, bob = 9.0, ocean
                if e["placement"] == "fleet" or e["count"] > 1 or s["camera"]["move"] == "through_fleet":
                    n_ships = max(e["count"], 6) if s["camera"]["move"] == "through_fleet" else e["count"]
                    for k in range(n_ships):
                        col = k % 2
                        row = k // 2
                        x = (-21.0 if col == 0 else 21.0) + rng.uniform(-2, 2)
                        z = row * 46.0 - 20.0 + (23.0 if col else 0.0) + rng.uniform(-6, 6)
                        pos = np.array([x, 0.0, z])
                        inst.append(trs(pos, rng.uniform(-0.07, 0.07), rng.uniform(0.9, 1.05)))
                        fleet.append((pos, inst[-1]))
                    placed[aid] = (np.array([0.0, 0, 30.0]), height)
                else:
                    if has_galleon_and_bridge:
                        pos = np.array([12.5, 0.0, -4.0])
                        inst.append(trs(pos, 0.22, 1.0))
                    else:
                        pos = np.array([0.0, 0.0, 0.0]) if centers == 0 else np.array([30.0 * centers, 0, 25.0])
                        inst.append(trs(pos, 0.25, 1.0))
                    fleet.append((pos, inst[-1]))
                    if centers == 0:
                        hero_pos = pos.copy()
                    centers += 1
                    placed[aid] = (pos, height)
                if aid in self.fractured_info:
                    finfo = self.fractured_info[aid]
                    vel = [0.0, 0.0, FLEET_SPEED] if bob else [0.0, 0.0, 0.0]
                    for k, M in enumerate(inst):
                        did = f"{aid}_{k}"
                        dg = next_deform_group; next_deform_group += 1
                        entry = {"id": did, "asset": finfo["frac_id"], "transform": M, "float_on_ocean": bob,
                                 "float_span": span, "velocity": vel, "bond_strength": 1.0, "density": 580.0,
                                 "buoyancy": 1.65, "cluster_islands": True, "deform_group": dg}
                        destructibles.append(entry)
                        dest_by_asset.setdefault(aid, []).append({**entry, "pos": fleet[k][0], "yaw": 0.25 if len(inst) == 1 else 0.0})
                    if bob:
                        sail = np.array([0.0, 0.0, FLEET_SPEED])
                    continue
                if aid in self.ship_draws:   # real ships: same transforms, variants alternate along the fleet
                    ids = self.ship_draws[aid]
                    for vi, did in enumerate(ids):
                        sub = inst[vi::len(ids)]
                        if sub:
                            draws.append({"mesh": did, "material": did, "instances": sub, "float_on_ocean": bob,
                                          "float_span": span, "visible_from": 0.0, "visible_until": 1e9, "wake": bob,
                                          "velocity": [0.0, 0.0, FLEET_SPEED] if bob else [0.0, 0.0, 0.0]})
                    if bob:
                        sail = np.array([0.0, 0.0, FLEET_SPEED])
                    continue
                for did in (aid, f"{aid}_sails"):
                    if did in manifest["meshes"]:
                        draws.append({"mesh": did, "material": f"{did}_mat", "instances": inst, "float_on_ocean": bob,
                                      "float_span": span, "visible_from": 0.0, "visible_until": 1e9, "wake": bob and did == aid})
                continue
            if e["placement"] == "center" or (e["count"] == 1 and e["placement"] != "floating"):
                if self.is_tsushima and aid == "torii":
                    ty, _ = tsushima_terrain_field(-3.2, -25.5)
                    pos = np.array([-3.2, ty - 0.15, -25.5])
                    yaw = 0.22
                elif self.is_tsushima and aid == "maple":
                    my, _ = tsushima_terrain_field(4.2, -26.2)
                    pos = np.array([4.2, my - 0.25, -26.2])
                    yaw = -0.35
                else:
                    ang = math.radians(35 + 70 * centers)
                    r = 0.0 if centers == 0 else 16.0 + 4 * centers
                    pos = np.array([math.sin(ang) * r, 0.0, math.cos(ang) * r])
                    if gen == "bridge":
                        if has_galleon_and_bridge:
                            pos = np.array([-23.0, -0.35 if ocean else -float(lo[1]), 9.0])
                        else:
                            pos[1] = -0.35 if ocean else -float(lo[1])
                    elif gen in LAND:
                        pos[1] = land_y if r == 0 else 0.0
                    elif ocean:
                        pos[1] = -0.5 if gen == "ship" else 0.0
                        bob = gen != "ship"
                    yaw = (0.42 if (gen == "bridge" and has_galleon_and_bridge) else
                           0.0 if gen in ("lighthouse", "bridge", "wall") else rng.uniform(0, 6.28))
                inst.append(trs(pos, yaw, 1.0))
                if centers == 0:
                    hero_pos = pos.copy()
                centers += 1
                frame_h = max(height, float(max(hi[0] - lo[0], hi[2] - lo[2])) * 0.42) if gen in ("bridge", "wall") else height
                placed[aid] = (pos, frame_h)
            elif e["placement"] == "cluster":
                if self.is_tsushima and aid == "rock":
                    boulders = [
                        (-6.8, -24.8, 1.8), (-0.1, -24.4, 1.4), (2.3, -24.9, 1.6),
                        (6.4, -24.5, 2.3), (8.2, -22.8, 1.9), (4.8, -28.6, 2.1), (-5.2, -27.4, 1.7),
                    ]
                    for bx, bz, bsc in boulders:
                        by, _ = tsushima_terrain_field(bx, bz)
                        inst.append(trs(np.array([bx, by - 0.35 * bsc * 0.5, bz]),
                                        rng.uniform(0, 6.28), [bsc, bsc * 0.68, bsc * 0.9], rng.uniform(-0.15, 0.15)))
                    placed.setdefault(aid, (np.array([0.5, 3.2, -25.8]), height))
                else:
                    for k in range(e["count"]):
                        a = 2 * math.pi * k / e["count"] + rng.uniform(-0.3, 0.3)
                        r = rng.uniform(2.5, 7.5)
                        sc = rng.uniform(1.8, 4.2) * (1.3 if r < 4 else 1.0)
                        pos = hero_pos + np.array([math.cos(a) * r, rng.uniform(-1.6, 0.2) * (sc / 3), math.sin(a) * r])
                        inst.append(trs(pos, rng.uniform(0, 6.28), sc, rng.uniform(-0.3, 0.3)))
                    inst.append(trs(hero_pos + [0, -1.2, 0], 0.0, [5.0, 3.0, 5.0]))
                    placed.setdefault(aid, (hero_pos, height))
            else:
                for k in range(e["count"]):
                    if e["placement"] == "ring":
                        a = 2 * math.pi * k / e["count"]; r = 12.0
                    elif e["placement"] == "line":
                        a = 0.0; r = (k - e["count"] / 2) * 3.0
                    else:
                        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(9.0, 45.0)
                    pos = np.array([math.cos(a) * r, 0.0, math.sin(a) * r])
                    if e["placement"] == "floating" or (ocean and gen not in LAND):
                        bob = True
                        pos[1] = -height * 0.35
                    inst.append(trs(pos, rng.uniform(0, 6.28), rng.uniform(0.7, 1.3),
                                    rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)))
                placed.setdefault(aid, (np.array([0.0, 0, 0]), height))
            if aid in self.fractured_info:
                finfo = self.fractured_info[aid]
                is_wood = finfo["style"] in ("wood", "ship")
                dens = 580.0 if is_wood else (7800.0 if finfo["style"] == "metal" else 2400.0)
                buoy = 1.65 if is_wood else (0.14 if finfo["style"] == "metal" else 0.42)
                for k, M in enumerate(inst):
                    did = f"{aid}_{k}"
                    dg = next_deform_group; next_deform_group += 1
                    entry = {"id": did, "asset": finfo["frac_id"], "transform": M, "float_on_ocean": bob,
                             "float_span": span, "velocity": [0.0, 0.0, 0.0], "bond_strength": 1.0,
                             "density": dens, "buoyancy": buoy, "cluster_islands": True, "deform_group": dg}
                    destructibles.append(entry)
                    dest_by_asset.setdefault(aid, []).append({**entry, "pos": np.array(M[12:15], float), "yaw": 0.0})
                continue
            wake = ocean and (bob or gen in ("ship", "lighthouse", "rock", "bridge"))
            mat_name = aid if aid == "maple" else f"{aid}_mat"
            draws.append({"mesh": aid, "material": mat_name, "instances": inst, "float_on_ocean": bob,
                          "float_span": span, "visible_from": 0.0, "visible_until": 1e9, "wake": wake})

        # -------------------------------------------- procedural character + SDF face + offline cloth
        ch_cfg = s.get("character") or {}
        if isinstance(ch_cfg, dict) and ch_cfg.get("enabled"):
            from .char_rig import bake_character
            from .emotions import build_emotion_track
            from .nedo_cloth_baker import bake_cloth

            cache_dir = self.root / "assets" / "cache"
            if self.is_tsushima and self.tsushima_hmap is not None:
                # Stand on the sunlit ridge crown facing +Z (camera) so weathered Torii frames screen-left
                # and gnarled crimson maple frames screen-right in 50mm f/2.0 bokeh!
                cx, cz = 0.20, -13.50
                cy, _ = tsushima_terrain_field(cx, cz)
                char_world_pos = np.array([cx, float(cy) - 0.02, cz], float)
            else:
                char_world_pos = np.array([0.0, land_y, 0.0], float)

            wind_cfg = manifest.get("wind") or BIOME_CONFIGS["crimson_autumn"]["wind"]
            cname = str(ch_cfg.get("name") or "char_hero")
            cmeta = bake_character(
                cache_dir, frame_count=n, fps=float(fps),
                poses=ch_cfg.get("poses") or None, wind_cfg=wind_cfg,
                world_pos=tuple(float(v) for v in char_world_pos), name=cname,
            )
            c_glb_rel = str(Path(cmeta["glb"]).resolve().relative_to(self.root.resolve())).replace("\\", "/")
            c_vc_rel = str(Path(cmeta["vcache"]).resolve().relative_to(self.root.resolve())).replace("\\", "/")
            manifest["meshes"][cname] = c_glb_rel
            # 4 part materials matching char_rig.py primitives [char_skin, char_face_sdf, char_outfit, char_hair_sleeves]
            skin_tint = [0.92, 0.78, 0.67]
            manifest["materials"][f"{cname}#0"] = _mat_entry({}, name="char_skin", tint=skin_tint,
                                                             roughness_scale=0.56, metallic_scale=0.0, subsurface=0.35)
            manifest["materials"][f"{cname}#1"] = _mat_entry({}, name="char_face_sdf", tint=skin_tint,
                                                             roughness_scale=0.52, metallic_scale=0.0, subsurface=0.35,
                                                             face_sdf=True, face_slot=0)
            manifest["materials"][f"{cname}#2"] = _mat_entry({}, name="char_outfit", tint=[0.11, 0.13, 0.18],
                                                             roughness_scale=0.84, metallic_scale=0.0, subsurface=0.08)
            manifest["materials"][f"{cname}#3"] = _mat_entry({}, name="char_hair_sleeves", tint=[0.055, 0.055, 0.075],
                                                             roughness_scale=0.44, metallic_scale=0.0, subsurface=0.14)
            manifest["materials"][cname] = manifest["materials"][f"{cname}#0"]

            char_xform = trs(char_world_pos, yaw=0.04, scale=1.0)
            draws.append({
                "mesh": cname, "material": cname, "instances": [char_xform],
                "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9,
                "vcache": c_vc_rel,
            })
            self.log(f"  {cname:12s} rig vcache={c_vc_rel} ({cmeta['vertex_count']} verts == glb {cmeta['glb_vertex_count']}, "
                     f"{cmeta['triangles']} tris, {cmeta['joints']} joints, {'hit' if cmeta.get('cache_hit') else 'baked'})")

            if ch_cfg.get("cloth", True):
                cl_meta = bake_cloth(cache_dir, Path(cmeta["colliders"]), wind_cfg=wind_cfg, backend="auto", name="cloth_cloak")
                cl_glb_rel = str(Path(cl_meta["glb"]).resolve().relative_to(self.root.resolve())).replace("\\", "/")
                cl_vc_rel = str(Path(cl_meta["vcache"]).resolve().relative_to(self.root.resolve())).replace("\\", "/")
                manifest["meshes"]["cloth_cloak"] = cl_glb_rel
                manifest["materials"]["cloth_cloak#0"] = _mat_entry({}, name="samurai_cloak", tint=[0.14, 0.11, 0.13],
                                                                    roughness_scale=0.82, metallic_scale=0.0, subsurface=0.22)
                manifest["materials"]["cloth_cloak#1"] = _mat_entry({}, name="samurai_scarf", tint=[0.64, 0.09, 0.06],
                                                                    roughness_scale=0.72, metallic_scale=0.0, subsurface=0.48)
                manifest["materials"]["cloth_cloak"] = manifest["materials"]["cloth_cloak#0"]
                draws.append({
                    "mesh": "cloth_cloak", "material": "cloth_cloak", "instances": [char_xform],
                    "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9,
                    "vcache": cl_vc_rel,
                })
                self.log(f"  {'cloth_cloak':12s} cloth vcache={cl_vc_rel} ({cl_meta['vertex_count']} verts == glb {cl_meta['glb_vertex_count']}, "
                         f"{cl_meta['triangles']} tris, backend={cl_meta['backend']}, {'hit' if cl_meta.get('cache_hit') else 'baked'})")

            emo_track = build_emotion_track(ch_cfg.get("emotions") or None, frame_count=n, fps=float(fps), slot=0, seed=17 + idx)
            face_emotions.append(emo_track)
            placed[cname] = (char_world_pos, 1.78)
            hero_pos = char_world_pos.copy()
            s["camera"]["subject"] = cname

        # --------------------------------------------------------------- camera
        subj = s["camera"]["subject"]
        spos, sh = placed[subj] if subj in placed else (hero_pos, 10.0)
        sim_scale = float(s.get("sim_time_scale", 1.0))
        sim_prewarm = float(s.get("sim_prewarm", 0.0))
        cam_clearance = float(s.get("cam_clearance", 0.0))
        sim_ramps = list(s.get("sim_ramps") or [])
        is_bullet_time = sim_scale < 0.5 or bool(sim_ramps) or sim_prewarm > 0.0
        camera = self._camera(s["camera"], np.array(spos, float), max(float(sh), 3.0), dur, rng, ocean,
                              subject=subj, bullet_time=is_bullet_time, has_corridor=has_galleon_and_bridge)
        for k in camera["keys"]:   # keep the framing: the camera rides along with the sailing fleet in sim time
            st_k = self._sim_time_at(s, k["t"])
            k["pos"] = [round(float(a + b * st_k), 3) for a, b in zip(k["pos"], sail)]
            k["target"] = [round(float(a + b * st_k), 3) for a, b in zip(k["target"], sail)]
        self._sail = sail
        self._cam_keys = camera["keys"]
        # Record bullet-time audio windows and time-warp transition cues (in global real camera time)
        if sim_ramps:
            for r in sim_ramps:
                if r["from_scale"] > 0.45 >= r["to_scale"]:
                    events["slowmo_transitions"].append({"t": round(t0 + float(r["start_t"]), 3), "kind": "enter"})
                    events["slowmo_windows"].append({"start": round(t0 + float(r["start_t"]), 3),
                                                     "end": round(t0 + dur, 3), "scale": float(r["to_scale"])})
                elif r["from_scale"] <= 0.45 < r["to_scale"]:
                    events["slowmo_windows"].append({"start": round(t0, 3),
                                                     "end": round(t0 + float(r["end_t"]), 3), "scale": float(r["from_scale"])})
                    events["slowmo_transitions"].append({"t": round(t0 + float(r["start_t"]), 3), "kind": "exit"})
        elif sim_scale <= 0.45:
            events["slowmo_windows"].append({"start": round(t0, 3), "end": round(t0 + dur, 3), "scale": sim_scale})
        for e in scatters:
            self._scatter_impostors(e, manifest, hero_pos, camera["keys"], idx)

        # ------------------------------------------------------------- lighting
        L = LIGHT_PRESETS[s["lighting"]["mood"]]
        storm = vfx["storm_intensity"]
        lightning = []
        if s["lighting"]["lightning"]:
            t = rng.uniform(0.3, 0.9)
            while t < dur - 0.3:
                lightning.append(round(t, 3))
                t += rng.uniform(1.2, 2.4)
        events["thunder"] += [round(t0 + t, 3) for t in lightning]
        lights = []
        for pl in s["lighting"]["practical_lights"]:
            anchor = placed.get(pl["attach_to"])
            if anchor is not None:
                pos = np.array(anchor[0]) + [0, anchor[1] * 0.93, 0]
            else:
                pos = np.array(spos) + [0, 3, 0]
            lights.append({"pos": [round(float(x), 3) for x in pos], "color": hex_to_rgb(pl["color"]),
                           "intensity": float(pl["intensity"]) * 4.0, "radius": 60.0, "flicker": 0.08,
                           "start_time": 0.0, "beacon": pl["attach_to"] == "lighthouse"})
        # Soft warm sunset bounce-reflector fill for backlit character portraits so SDF face reads cleanly
        if char_world_pos is not None:
            fill_pos = char_world_pos + np.array([-2.1, 1.95, 2.9], float)
            lights.append({"pos": [round(float(x), 3) for x in fill_pos], "color": [1.0, 0.78, 0.58],
                           "intensity": 26.0, "radius": 16.0, "flicker": 0.0, "start_time": 0.0, "beacon": False})
        lighting = {"sun_dir": list(L[0]), "sun_color": list(L[1]), "sun_intensity": L[2],
                    "sky_zenith": list(L[3]), "sky_horizon": list(L[4]), "fog_color": list(L[5]),
                    "fog_density": L[6] * (1 + storm), "fog_height_falloff": 0.06, "exposure": L[7],
                    "bloom_strength": L[8], "bloom_threshold": 1.0, "lightning_times": lightning,
                    "lightning_intensity": 6.0, "point_lights": lights,
                    "rain": storm if storm > 0.4 and (s["lighting"]["mood"] == "stormy_night" or
                                                      re.search(r"\brain(ing|y|storm)?\b", (s["description"] + " " + s["heading"]).lower()))
                    else 0.0,
                    "cloudiness": 0.6 + 0.4 * storm}
        if self.is_tsushima:
            bcfg = BIOME_CONFIGS.get(self.biome, BIOME_CONFIGS["crimson_autumn"])
            sd = np.array(bcfg["sun_dir"], float)
            sd /= max(float(np.linalg.norm(sd)), 1e-6)
            lighting["sun_dir"] = [round(float(x), 4) for x in sd]
            lighting["sun_color"] = list(bcfg["sun_color"])
            lighting["sun_intensity"] = float(bcfg["sun_intensity"])
            lighting["sky_zenith"] = list(bcfg["sky_zenith"])
            lighting["sky_horizon"] = list(bcfg["sky_horizon"])
            lighting["fog_color"] = list(bcfg["fog_color"])
            lighting["fog_density"] = float(bcfg["fog_density"])
            lighting["fog_height_falloff"] = 0.055
            if self.hdri:
                phi_sun_scene = math.atan2(sd[2], sd[0])
                phi_sun_hdri = (self.hdri["sun_uv"][0] - 0.5) * 2 * math.pi
                lighting["hdri_rotation"] = round((phi_sun_scene - phi_sun_hdri) % (2 * math.pi), 4)
                lighting["hdri_intensity"] = round(min(2.6, max(0.35, HDRI_TARGET_MEAN / max(self.hdri["mean"], 1e-4))), 4)
        elif self.hdri and s["lighting"]["mood"] in RIM_MOODS:
            lighting.update(self._storm_break(camera["keys"], self.hdri))
        elif self.hdri and s["lighting"]["mood"] in HDRI_MOODS:
            sd = np.array(lighting["sun_dir"], float)
            phi_sun_scene = math.atan2(sd[2], sd[0])
            phi_sun_hdri = (self.hdri["sun_uv"][0] - 0.5) * 2 * math.pi
            lighting["hdri_rotation"] = round((phi_sun_scene - phi_sun_hdri) % (2 * math.pi), 4)
            lighting["hdri_intensity"] = round(min(3.5, max(0.2, HDRI_TARGET_MEAN / max(self.hdri["mean"], 1e-4))), 4)

        # ------------------------------------------------------------------ vfx
        explode = bool(re.search(EXPLODE_WORDS, s["description"].lower())) or vfx["fire"]
        t_event = round(dur * 0.3, 3)
        debris = {"enabled": False}
        origin = np.array(placed.get("ship", (hero_pos + [10, 0, 8], 0))[0], float) + [0, 2.0, 0]
        if vfx["debris"] and not vfx.get("battle") and not s.get("destruction_events"):
            debris = {"enabled": True, "mesh": self._debris_id(manifest), "material": f"{self._debris_id(manifest)}_mat",
                      "mode": "explode" if explode else "float", "count": 3000 if explode else 400,
                      "origin": [round(float(x), 3) for x in origin], "start_time": t_event if explode else 0.0,
                      "speed": 16.0, "spread": 40.0, "gravity": -9.81, "seed": 77 + idx, "scale": 1.0}
            if explode:
                events["impacts"].append(round(t0 + t_event, 3))
                for d in draws:
                    if d["mesh"] == "ship":
                        d["visible_until"] = t_event
        volume = {"enabled": False}
        if (vfx["smoke"] or vfx["fire"]) and not vfx.get("battle") and not s.get("destruction_events"):
            kind = "fire" if vfx["fire"] else "smoke"
            vol_path = self.assets.volume(f"{kind}_plume", "smoke", 64)
            manifest["volumes"]["plume"] = vol_path
            base = origin - [0, 2.0, 0]
            volume = {"enabled": True, "grid": "plume",
                      "bounds_min": [round(float(base[0] - 9), 3), -0.5, round(float(base[2] - 9), 3)],
                      "bounds_max": [round(float(base[0] + 9), 3), 26.0, round(float(base[2] + 9), 3)],
                      "density": 2.2, "albedo": [0.10, 0.095, 0.09],
                      "emission": [1.0, 0.45, 0.12] if vfx["fire"] else [0, 0, 0],
                      "emission_strength": 5.0 if vfx["fire"] else 0.0,
                      "start_time": t_event if explode else 0.0, "rise_speed": 1.4}
            if vfx["fire"]:
                lights.append({"pos": [round(float(base[0]), 3), 2.5, round(float(base[2]), 3)],
                               "color": [1.0, 0.5, 0.18], "intensity": 160.0, "radius": 60.0,
                               "flicker": 0.35, "start_time": t_event if explode else 0.0, "beacon": False})
        ocean_cfg = {"enabled": ocean, "patch_size": 140.0, "resolution": 256, "extent": 1400.0,
                     "grid": 384, "wind_speed": 6 + 24 * storm, "wind_dir": [0.8, 0.6],
                     "amplitude": 0.6 + 2.2 * storm, "choppiness": 0.9 + 1.0 * storm,
                     "deep_color": [0.003, 0.016, 0.022], "sss_color": [0.05, 0.35, 0.30],
                     "foam": 0.15 + 0.4 * storm, "seed": 5}
        ground = ("tsushima_terrain" if "tsushima_terrain" in manifest["meshes"]
                  else ("meadow" if "meadow" in manifest["meshes"] else "terrain"))
        if not ocean and ground in manifest["meshes"] and not any(d["mesh"] == ground for d in draws):
            g_pos = np.zeros(3) if ground == "tsushima_terrain" else (hero_pos - [0, 0.3, 0])
            draws.append({"mesh": ground, "material": f"{ground}_mat", "instances": [trs(g_pos)],
                          "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9})
        volumes = [volume] if volume.get("enabled") else []
        if vfx.get("battle"):
            self._battle(s, dur, t0, rng, fleet, debris, volumes, lights, events, draws)
        if s.get("destruction_events"):
            self._destruction(s, dur, t0, rng, manifest, ocean, dest_by_asset,
                              fracture_impacts, deformations, debris, volumes, lights, events)
        if s["overlay_text"] and not manifest["post"].get("no_overlays"):
            events["overlays"].append({"text": s["overlay_text"], "start": round(t0 + 0.4, 3),
                                       "end": round(t0 + min(dur - 0.2, 3.4), 3)})
        shot_out = {"id": s["id"], "start_frame": start, "frame_count": n, "duration": dur,
                    "sim_time_scale": round(sim_scale, 4), "sim_prewarm": round(sim_prewarm, 4),
                    "cam_clearance": round(cam_clearance, 3), "sim_ramps": sim_ramps,
                    "subframes": int(s.get("subframes", 1)),
                    "shutter_angle": round(float(s.get("shutter_angle", 180.0)), 2),
                    "sun_jitter_deg": round(float(s.get("sun_jitter_deg", 0.53)), 3),
                    "focal_mm": camera["focal_mm"],
                    "f_stop": camera["f_stop"],
                    "focal_distance": camera["focal_distance"],
                    "dutch_deg": camera["dutch_deg"],
                    "spring_shake_gain": round(float(s.get("spring_shake_gain", 1.0)), 3),
                    "ocean_roll_deg": round(float(s.get("ocean_roll_deg", 0.0)), 3),
                    "camera": camera,
                    "lighting": lighting, "draws": draws, "destructibles": destructibles,
                    "fracture_impacts": fracture_impacts, "deformations": deformations,
                    "ocean": ocean_cfg, "debris": debris, "volumes": volumes,
                    "motion_blur": {"enabled": vfx["motion_blur"], "strength": 0.5, "samples": 12}}
        if face_emotions:
            shot_out["face_emotions"] = face_emotions
        return shot_out

    # ----------------------------------------------------------- impostor scatter
    @staticmethod
    def _storm_break(keys, hdri) -> dict:
        """Warm rim backlight behind the ships as seen from the camera, 6-12 deg above the horizon; the HDRI is
        rotated so its brightest point (the sun breaking through) sits in the same direction."""
        mid = keys[len(keys) // 2]
        fwd = np.array(mid["target"], float) - np.array(mid["pos"], float)
        fwd[1] = 0.0
        fwd /= max(np.linalg.norm(fwd), 1e-6)
        elev = math.radians(9.0)
        rim = np.array([fwd[0] * math.cos(elev), math.sin(elev), fwd[2] * math.cos(elev)])
        u = hdri["sun_uv"][0]
        phi_sun = (u - 0.5) * 2 * math.pi
        phi_rim = math.atan2(rim[2], rim[0])
        return {"rim_dir": [round(float(x), 4) for x in rim], "rim_color": list(RIM_COLOR), "rim_intensity": RIM_INTENSITY,
                "hdri_rotation": round((phi_rim - phi_sun) % (2 * math.pi), 4),
                "hdri_intensity": round(min(4.0, max(0.05, HDRI_TARGET_MEAN / max(hdri["mean"], 1e-4))), 4)}

    def _scatter_impostors(self, e, manifest, center, cam_keys, idx):
        """Deterministic jittered-grid scatter (blue-noise-like spacing) around a clearing that holds the hero
        and the whole camera path; writes the packed 16-byte instance file the engine uploads as-is."""
        aid = e["asset"]
        if any(x["id"] == aid for x in manifest["impostors"]):
            return
        info = self.impostor_info[aid]
        count = int(e["count"])
        seed_off = sum(ord(ch) * (k + 1) for k, ch in enumerate(aid)) % 997
        rng = np.random.default_rng(4242 + idx + seed_off)
        cam = np.array([k["pos"] for k in cam_keys], float)
        if self.is_tsushima and self.tsushima_hmap is not None:
            # Place distant forested mountain ridge trees on exact terrain_heightmap elevation, keeping the
            # foreground pampas meadow, hero Torii/maple rise, and central sun-beam valley saddle clear.
            spacing = 3.6 if aid == "japanese_pine" else 6.0
            r_max = 172.0
            n = int(math.ceil(2 * r_max / spacing)) + 2
            gx, gz = np.meshgrid(np.arange(n), np.arange(n))
            pts = np.stack([gx.ravel(), gz.ravel()], 1).astype(float) * spacing - r_max
            pts += rng.uniform(-0.44, 0.44, pts.shape) * spacing
            px, pz = pts[:, 0], pts[:, 1]
            r = np.sqrt(px * px + (pz + 15.0) ** 2)
            # Keep foreground meadow & hero rocky rise completely open; forest the flanking and far ridges
            in_meadow = (pz > -42.0) & (np.abs(px) < 38.0)
            in_sun_saddle = (pz > -96.0) & (np.abs(px - 3.5) < 15.5)
            # Only scatter within the visible mountain hemisphere (avoid wasting instances behind camera z > 25)
            keep = (~in_meadow) & (~in_sun_saddle) & (pz < 28.0) & (r < r_max)
            pts = pts[keep]
            # Prefer mid-to-far ridges so skyline silhouette is lush and continuous
            order = np.argsort(np.abs(pts[:, 1] + 95.0) * 0.4 + np.abs(pts[:, 0]) * 0.25 + rng.uniform(0, 45.0, len(pts)))
            pts = pts[order[:count]]
            m = len(pts)
            hy, _ = tsushima_terrain_field(pts[:, 0], pts[:, 1])
            yaw = rng.uniform(0, 2 * math.pi, m).astype(np.float16)
            scale = rng.uniform(0.95, 1.55, m).astype(np.float16)
            packed = yaw.view(np.uint16).astype(np.uint32) | (scale.view(np.uint16).astype(np.uint32) << 16)
            rec = np.zeros(m, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("w", "<u4")])
            rec["x"] = pts[:, 0]
            rec["y"] = hy - 0.45
            rec["z"] = pts[:, 1]
            rec["w"] = packed
            out = self.out_dir / "instances" / f"{aid}.bin"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(rec.tobytes())
            manifest["impostors"].append({"id": aid, "atlas": {k: info[k] for k in ("albedo", "normal", "depth")},
                                          "meta": info["meta"], "instances": str(out.relative_to(self.root)),
                                          "count": m, "tint": [1, 1, 1]})
            self.log(f"  {aid}: {m} ridge impostor instances on terrain heightmap (r <= {r_max:.0f} m)")
            return
        reach = float(np.max(np.linalg.norm(cam[:, [0, 2]] - center[[0, 2]], axis=1))) if len(cam) else 30.0
        clear = max(25.0, reach * 1.15)
        spacing = max(info["radius"] * 0.95, 3.2)
        area = count * spacing * spacing * 1.15
        r_max = math.sqrt(area / math.pi + clear * clear)
        n = int(math.ceil(2 * r_max / spacing)) + 2
        gx, gz = np.meshgrid(np.arange(n), np.arange(n))
        pts = np.stack([gx.ravel(), gz.ravel()], 1).astype(float) * spacing - r_max
        pts += rng.uniform(-0.42, 0.42, pts.shape) * spacing
        r = np.linalg.norm(pts, axis=1)
        keep = (r > clear + rng.uniform(-6, 6, len(r))) & (r < r_max)
        pts = pts[keep]
        # keep the camera path clear (sampled densely between keys)
        if len(cam) > 1:
            path = np.concatenate([np.linspace(cam[i], cam[i + 1], 24) for i in range(len(cam) - 1)])
            path_xz = path[:, [0, 2]] - center[[0, 2]]
            for chunk in range(0, len(pts), 20000):
                d = np.linalg.norm(pts[chunk:chunk + 20000, None, :] - path_xz[None], axis=2).min(1)
                pts[chunk:chunk + 20000][d < 8.0] = np.nan
            pts = pts[~np.isnan(pts[:, 0])]
        order = np.argsort(np.linalg.norm(pts, axis=1))
        pts = pts[order[:count]]
        m = len(pts)
        yaw = rng.uniform(0, 2 * math.pi, m).astype(np.float16)
        scale = rng.uniform(0.75, 1.3, m).astype(np.float16)
        packed = yaw.view(np.uint16).astype(np.uint32) | (scale.view(np.uint16).astype(np.uint32) << 16)
        rec = np.zeros(m, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("w", "<u4")])
        rec["x"] = pts[:, 0] + center[0]
        rec["y"] = -0.05
        rec["z"] = pts[:, 1] + center[2]
        rec["w"] = packed
        out = self.out_dir / "instances" / f"{aid}.bin"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(rec.tobytes())
        manifest["impostors"].append({"id": aid, "atlas": {k: info[k] for k in ("albedo", "normal", "depth")},
                                      "meta": info["meta"], "instances": str(out.relative_to(self.root)),
                                      "count": m, "tint": [1, 1, 1]})
        self.log(f"  {aid}: {m} impostor instances, clearing {clear:.0f} m, field radius {r_max:.0f} m")

    # ------------------------------------------------------------------ camera
    def _camera(self, c, spos, height, dur, rng, ocean, subject: str = "",
                bullet_time: bool = False, has_corridor: bool = False):
        dist_f, fov = FRAMING[c["framing"]]
        D = height * dist_f
        focus = spos + [0, height * 0.45, 0]
        az = rng.uniform(-0.6, 0.6) + math.pi * 0.15
        if subject == "galleon" and c["move"] != "through_fleet":
            # Dramatic 3/4 broadside framing so hull length, decks, and masts read clearly
            az = math.pi * 0.44
            D = height * (1.42 if c["framing"] == "medium" else dist_f * 0.78)
            focus = spos + [0, height * 0.34, 0]
        min_y = 1.6 if ocean else 0.6

        def at(azimuth, dist, h):
            return focus + np.array([math.sin(azimuth) * dist, 0, math.cos(azimuth) * dist]) + [0, h, 0]

        def rot_y(pt, yaw_rad):
            cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
            return np.array([pt[0] * cy + pt[2] * sy, pt[1], -pt[0] * sy + pt[2] * cy], float)

        move = c["move"]
        if move == "through_debris":
            move = "through_breach" if subject == "galleon" else ("through_bridge" if subject == "bridge" else "through_breach")

        keys = []  # tuples of (u, pos, target) or (u, pos, target, fov_override)
        if move == "portrait_push":
            # Cinematic 50mm f/2.0 close-to-medium push-in locked onto character face/eyes:
            # golden-ratio framing keeping expressive face + crimson scarf + billowing hair crisp,
            # with Torii arch & crimson maple bokeh visible behind the warrior's shoulders!
            face_c = spos + np.array([0.0, 1.59, 0.10], float)
            waypoints = [
                # (u, cam_offset_xyz, target_offset_xyz)
                (0.00, ( 0.22, -0.14, 2.30), ( 0.00, -0.05, 0.0)),
                (0.33, ( 0.16, -0.11, 1.92), ( 0.00, -0.03, 0.0)),
                (0.66, ( 0.10, -0.07, 1.52), ( 0.00, -0.01, 0.0)),
                (1.00, ( 0.05, -0.03, 1.18), ( 0.00,  0.01, 0.0)),
            ]
            for u, coff, toff in waypoints:
                keys.append((u, face_c + np.array(coff, float), face_c + np.array(toff, float), 27.0))
        elif move == "pampas_glide":
            # Sweeping low-angle cinema glide skimming above rolling pampas grass toward Torii + crimson maple
            tgt_y, _ = tsushima_terrain_field(0.45, -25.8)
            tgt = np.array([0.45, tgt_y + 4.35, -25.8], float)
            waypoints = [
                (0.00, -2.0,  12.0, 1.48),
                (0.25, -1.1,   6.5, 1.65),
                (0.50, -0.2,   1.0, 1.92),
                (0.75,  0.6,  -4.0, 2.25),
                (1.00,  1.3,  -8.5, 2.62),
            ]
            for u, wx, wz, h_above in waypoints:
                wy, _ = tsushima_terrain_field(wx, wz)
                # Subtle organic parallax drift across the Torii/maple focal pair
                t_u = tgt + np.array([0.35 * (u - 0.5), 0.25 * u, 0.0])
                keys.append((u, np.array([wx, wy + h_above, wz], float), t_u))
        elif move == "through_breach":
            ship_yaw = 0.25 if subject == "galleon" else 0.0
            pts = [
                (0.00, ( 24.5, 7.2,  11.5), (  1.5, 4.8,   0.0), 48.0),
                (0.17, ( 15.0, 6.6,   6.2), ( -1.5, 4.7,  -1.8), 50.0),
                (0.35, (  6.4, 6.5,   2.4), ( -7.5, 4.9,  -5.0), 54.0),
                (0.53, ( -1.0, 6.8,  -1.0), (-14.5, 5.1,  -9.0), 56.0),
                (0.71, ( -9.8, 7.2,  -5.5), (-20.0, 5.4, -12.5), 54.0),
                (0.87, (-18.5, 7.8, -11.0), ( -2.5, 5.4,  -0.5), 50.0),
                (1.00, (-24.5, 8.6, -15.0), (  0.0, 5.6,   0.0), 48.0),
            ]
            for u, lp, lt, fv in pts:
                keys.append((u, spos + rot_y(lp, ship_yaw), spos + rot_y(lt, ship_yaw), fv))
        elif move == "mast_orbit":
            for k in range(7):
                u = k / 6.0
                a = math.pi * 0.22 + u * math.pi * 0.94
                rad = 22.0 - 8.5 * math.sin(u * math.pi) + 2.2 * math.cos(u * math.pi * 2.0)
                yy = 14.0 + 3.6 * math.sin(u * math.pi * 1.5 - 0.35) - 2.8 * u
                p = spos + np.array([math.sin(a) * rad, yy, math.cos(a) * rad])
                tgt = spos + np.array([-math.sin(a) * 2.5, 11.2 - 3.4 * u, -math.cos(a) * 2.5])
                keys.append((u, p, tgt, 48.0 + 4.5 * math.sin(u * math.pi)))
        elif move == "through_bridge":
            pts = [
                (0.00, (-18.5, 9.6,  21.5), (  0.0, 6.4,   0.0), 50.0),
                (0.18, ( -9.2, 8.4,  13.2), (  0.5, 6.0,  -1.5), 52.0),
                (0.36, ( -2.4, 7.2,   5.6), (  2.0, 5.6,  -6.5), 55.0),
                (0.54, (  0.6, 6.2,   0.0), (  6.5, 5.4, -14.0), 56.0),
                (0.72, (  4.8, 5.8,  -6.8), ( 12.0, 5.6, -18.5), 54.0),
                (0.88, ( 12.8, 6.8, -14.8), (  0.0, 6.2,   0.0), 50.0),
                (1.00, ( 20.5, 8.2, -19.8), (  0.0, 6.0,   0.0), 48.0),
            ]
            for u, lp, lt, fv in pts:
                keys.append((u, spos + np.array(lp, float), spos + np.array(lt, float), fv))
        elif move == "low_debris_glide":
            base = np.zeros(3) if has_corridor else spos
            pts = [
                (0.00, ( -5.5, 3.6,  33.0), (  2.0, 4.8,   4.0), 52.0),
                (0.17, ( -3.0, 2.9,  22.5), (  4.0, 4.4,  -2.0), 54.0),
                (0.34, ( -0.5, 2.6,  12.0), (  5.5, 4.2, -10.0), 56.0),
                (0.51, (  2.5, 3.1,   1.5), (  3.0, 4.6, -18.0), 56.0),
                (0.68, (  1.2, 2.8,  -9.0), ( -1.5, 4.8, -26.0), 54.0),
                (0.85, ( -2.5, 3.5, -19.5), (  2.0, 5.5,  -4.0), 52.0),
                (1.00, ( -6.0, 4.4, -29.0), (  6.0, 6.2,  -4.0), 50.0),
            ]
            for u, lp, lt, fv in pts:
                keys.append((u, base + np.array(lp, float), base + np.array(lt, float), fv))
        elif move == "orbit":
            for k in range(6):
                u = k / 5
                keys.append((u, at(az + u * 1.3, D, height * 0.15), focus))
        elif move == "dolly_in":
            if bullet_time and subject == "galleon":
                keys = [
                    (0.00, at(az - 0.12, D * 1.18, height * 0.10), focus + [0, 0.8, 0], 46.0),
                    (0.35, at(az - 0.04, D * 0.96, height * 0.04), focus + [0, 0.2, 0], 48.0),
                    (0.70, at(az + 0.06, D * 0.62, -height * 0.06), focus + [0, -0.4, 0], 52.0),
                    (1.00, at(az + 0.14, D * 0.44, -height * 0.10), focus + [0, -0.6, 0], 54.0),
                ]
            else:
                keys = [(0, at(az, D * 1.35, height * 0.1), focus), (1, at(az, D * 0.85, height * 0.05), focus)]
        elif move == "dolly_out":
            if bullet_time and subject == "galleon":
                base_d = height * 1.38
                keys = [
                    (0.00, at(az + 0.10, base_d * 0.52, -height * 0.08), focus + [0, -0.4, 0], 50.0),
                    (0.35, at(az + 0.02, base_d * 0.74, height * 0.00), focus + [0, 0.0, 0], 48.0),
                    (0.70, at(az - 0.10, base_d * 0.98, height * 0.08), focus + [0, 0.4, 0], 46.0),
                    (1.00, at(az - 0.22, base_d * 1.22, height * 0.16), focus + [0, 0.8, 0], 45.0),
                ]
            else:
                keys = [(0, at(az, D * 0.8, height * 0.05), focus), (1, at(az, D * 1.4, height * 0.15), focus)]
        elif move == "crane_up":
            keys = [(0, at(az, D * 0.9, -height * 0.3), focus + [0, -height * 0.15, 0]),
                    (1, at(az + 0.2, D * 1.15, height * 1.1), focus)]
        elif move == "crane_down":
            keys = [(0, at(az, D * 1.15, height * 1.1), focus), (1, at(az, D * 0.9, -height * 0.25), focus)]
        elif move in ("pan_left", "pan_right"):
            p = at(az, D, height * 0.05)
            sgn = 1 if move == "pan_left" else -1
            d0 = focus - p
            for k in range(3):
                u = k / 2
                ang = sgn * (u - 0.5) * 0.6
                rot = np.array([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]])
                keys.append((u, p, p + rot @ d0))
        elif move == "tracking":
            side = np.array([math.cos(az), 0, -math.sin(az)])
            keys = [(0, at(az, D, height * 0.05) - side * D * 0.35, focus - side * D * 0.1),
                    (1, at(az, D, height * 0.05) + side * D * 0.35, focus + side * D * 0.1)]
        elif move == "flyover":
            keys = [(0, at(az, D * 2.0, -height * 0.45), focus + [0, height * 0.1, 0]),
                    (1, at(az, D * 0.95, -height * 0.25), focus + [0, height * 0.05, 0])]
        elif move == "push_in_low":
            keys = [(0, at(az, D * 1.4, -height * 0.4), focus + [0, height * 0.3, 0]),
                    (1, at(az, D * 0.9, -height * 0.4), focus + [0, height * 0.35, 0])]
        elif move == "through_fleet":
            side = rng.choice([-1.0, 1.0])
            z0, z1 = -55.0, -55.0 + 12.0 * dur
            for k in range(4):
                u = k / 3
                z = z0 + (z1 - z0) * u
                x = side * (1.5 + 3.0 * math.sin(u * 2.5))
                keys.append((u, np.array([x, 2.6 + 1.2 * math.sin(u * 3.1), z]),
                             np.array([-side * (10.0 + 6.0 * u), 9.0, z + 70.0])))
        elif move == "reveal":
            p0 = at(az, D * 1.1, -height * 0.2)
            keys = [(0, p0, p0 + (focus - p0) * [1, 0, 1] * 0.3 + [0, -2.0, 0]), (1, at(az, D, 0), focus)]
        else:
            keys = [(0, at(az, D, height * 0.05), focus), (1, at(az, D, height * 0.05), focus)]
        focal_mm = float(c.get("focal_mm", 0.0))
        f_stop = float(c.get("f_stop", 0.0))
        focal_dist = float(c.get("focal_distance", 0.0))
        dutch_deg = float(c.get("dutch_deg", 0.0))
        lens_fov = math.degrees(2.0 * math.atan(12.0 / focal_mm)) if focal_mm > 1.0 else None
        out = []
        for item in keys:
            u, p, tgt = item[0], item[1], item[2]
            kfov = lens_fov if lens_fov is not None else (float(item[3]) if len(item) > 3 else fov)
            p = np.array(p, float)
            if self.is_tsushima and self.tsushima_hmap is not None:
                gy, _ = tsushima_terrain_field(float(p[0]), float(p[2]))
                p[1] = max(p[1], gy + 1.15)
            else:
                p[1] = max(p[1], min_y)
            krec = {"t": round(u * dur, 4), "pos": [round(float(x), 3) for x in p],
                    "target": [round(float(x), 3) for x in np.array(tgt, float)], "fov": round(kfov, 2)}
            if focal_mm > 1.0:
                krec["focal_mm"] = round(focal_mm, 3)
            out.append(krec)
        eff_focal_mm = round(focal_mm, 3) if focal_mm > 1.0 else round(12.0 / math.tan(math.radians(fov) * 0.5), 2)
        return {"keys": out, "shake": max(c["shake"], 0.7 if move == "through_fleet" else 0.0),
                "seed": int(rng.integers(1, 1 << 30)),
                "focal_mm": eff_focal_mm, "f_stop": round(f_stop, 3),
                "focal_distance": round(focal_dist, 3), "dutch_deg": round(dutch_deg, 3)}

    def _debris_id(self, manifest):
        return "debris_splinter" if "debris_splinter" in manifest["meshes"] else "debris_shard"

    # ------------------------------------------------------------- destruction
    def _region_local(self, aid: str, region: str) -> tuple[np.ndarray, np.ndarray]:
        """Map a semantic region name onto (local_origin, local_inward_dir) in asset rest space."""
        lo, hi = self.bounds.get(aid, (np.array([-2.0, 0.0, -2.0]), np.array([2.0, 4.0, 2.0])))
        mid = 0.5 * (lo + hi)
        ext = np.maximum(hi - lo, 0.2)
        if region == "bow":
            return np.array([lo[0] + ext[0] * 0.22, lo[1] + ext[1] * 0.24, hi[2] - ext[2] * 0.24]), np.array([0.85, -0.25, -0.45])
        if region == "stern":
            return np.array([mid[0], lo[1] + ext[1] * 0.26, lo[2] + ext[2] * 0.22]), np.array([0.0, -0.3, 0.95])
        if region == "midships":
            return np.array([mid[0], lo[1] + ext[1] * 0.22, mid[2]]), np.array([0.92, -0.35, 0.15])
        if region == "mast":
            return np.array([mid[0], lo[1] + ext[1] * 0.44, mid[2]]), np.array([0.92, -0.25, 0.3])
        if region == "center_span":
            return np.array([mid[0], hi[1] - ext[1] * 0.15, mid[2]]), np.array([0.0, -1.0, 0.0])
        if region == "pier":
            return np.array([lo[0] + ext[0] * 0.25, lo[1] + ext[1] * 0.4, mid[2]]), np.array([0.85, -0.5, 0.0])
        if region == "top":
            return np.array([mid[0], hi[1] - ext[1] * 0.2, mid[2]]), np.array([0.0, -1.0, 0.0])
        if region == "base":
            return np.array([mid[0], lo[1] + ext[1] * 0.2, mid[2]]), np.array([0.0, 0.2, 1.0])
        if region == "left":
            return np.array([lo[0] + ext[0] * 0.2, mid[1], mid[2]]), np.array([1.0, -0.2, 0.0])
        if region == "right":
            return np.array([hi[0] - ext[0] * 0.2, mid[1], mid[2]]), np.array([-1.0, -0.2, 0.0])
        return mid.copy(), np.array([0.0, -0.8, 0.6])

    def _destruction(self, s, dur, t0, rng, manifest, ocean, dest_by_asset,
                     fracture_impacts, deformations, debris, volumes, lights, events):
        """Expand high-level destruction_events into fracture_impacts, GPU deformations, and synced VFX/audio."""
        emitters = []
        for ev in s.get("destruction_events") or []:
            aid = ev["target"]
            targets = dest_by_asset.get(aid) or []
            if not targets:
                continue
            inst_idx = min(int(ev.get("instance", 0)), len(targets) - 1)
            tgt = targets[inst_idx]
            local_pt, local_dir = self._region_local(aid, ev.get("region", "center"))
            local_dir = local_dir / max(float(np.linalg.norm(local_dir)), 1e-6)
            te = float(ev["time"])
            kind = ev["kind"]
            finfo = self.fractured_info.get(aid, {})
            style_str = finfo.get("style", "stone")
            def_style = 0 if style_str in ("wood", "ship") else (1 if style_str == "metal" else 2)

            # Every destruction/dent event registers a persistent rest-space GPU plastic deformation + char zone
            deformations.append({
                "deform_group": int(tgt["deform_group"]),
                "time": round(te, 3),
                "ramp_duration": 0.14 if kind == "dent" else 0.10,
                "local_center": [round(float(x), 3) for x in local_pt],
                "local_dir": [round(float(x), 4) for x in local_dir],
                "radius": round(float(ev.get("radius", 5.0)) * (0.95 if kind == "dent" else 0.85), 3),
                "depth": round(float(ev.get("dent_depth", 0.75)), 3),
                "lip_height": round(float(ev.get("dent_depth", 0.75)) * (0.28 if def_style == 1 else 0.22), 3),
                "buckle_freq": 1.6 if style_str == "ship" else (2.2 if def_style == 2 else 1.8),
                "char_strength": round(float(ev.get("char_strength", 0.85)), 3),
                "ember_decay": 1.6 if kind in ("split", "shatter", "breach", "dent") else 2.2,
                "style": def_style,
            })

            # World position of impact at time te (for synced smoke/fire/lights/splinters)
            M = np.array(tgt["transform"], float).reshape(4, 4).T
            vel = np.array(tgt.get("velocity", [0.0, 0.0, 0.0]), float)
            wpos = (M @ np.append(local_pt, 1.0))[:3] + vel * te
            wo = [round(float(x), 3) for x in wpos]

            if kind != "dent":
                eff_radius = float(ev.get("radius", 6.5))
                if style_str == "ship" and kind == "split":
                    eff_radius = max(eff_radius, 11.5)
                fracture_impacts.append({
                    "target_id": tgt["id"],
                    "time": round(te, 3),
                    "kind": kind,
                    "local_origin": [round(float(x), 3) for x in local_pt],
                    "local_dir": [round(float(x), 4) for x in local_dir],
                    "radius": round(eff_radius, 3),
                    "impulse": round(float(ev.get("impulse", 22.0)) * (1.2 if style_str == "ship" else 1.0), 3),
                    "damage": 7.5 if kind in ("split", "collapse", "shatter", "dismast") else 4.5,
                    "splinters": int(ev.get("splinters", 280)),
                })
                sp_cnt = int(ev.get("splinters", 280))
                if sp_cnt > 0:
                    emitters.append({"origin": wo, "start_time": round(te, 3), "count": sp_cnt,
                                     "speed": float(max(12.0, ev.get("impulse", 20.0) * 0.85))})

            # Synced fireball/smoke/dust burst + flash light + water spray + audio impact
            is_stone = def_style == 2
            smoke_r = 6.0 if style_str == "ship" else 8.5
            volumes.append({
                "enabled": True, "kind": 1, "grid": "", "seed": float(rng.uniform(0, 10)),
                "bounds_min": [wo[0] - smoke_r, wo[1] - 3.5, wo[2] - smoke_r],
                "bounds_max": [wo[0] + smoke_r, wo[1] + 17.0, wo[2] + smoke_r],
                "density": 1.25 if is_stone else 1.30,
                "albedo": [0.46, 0.42, 0.36] if is_stone else [0.24, 0.23, 0.22],
                "emission": [1.0, 0.48, 0.14],
                "emission_strength": 35.0 if kind == "dent" else (48.0 if is_stone else 62.0),
                "start_time": round(te, 3), "rise_speed": 1.45,
            })
            if ocean and kind != "dent":
                volumes.append({
                    "enabled": True, "kind": 2, "grid": "", "seed": float(rng.uniform(0, 10)),
                    "bounds_min": [wo[0] - 8.0, -2.0, wo[2] - 8.0],
                    "bounds_max": [wo[0] + 8.0, 16.0, wo[2] + 8.0],
                    "density": 0.95, "albedo": [0.85, 0.88, 0.90], "emission": [0, 0, 0],
                    "emission_strength": 0.0, "start_time": round(te + 0.12, 3), "rise_speed": 0.0,
                })
            lights.append({"pos": wo, "color": [1.0, 0.54, 0.20], "intensity": 900.0 if kind == "dent" else 1650.0,
                           "radius": 95.0, "flicker": 0.3, "start_time": round(te, 3), "beacon": False, "decay": 3.4})
            t_audio = self._cam_time_for_sim(s, te, dur)
            events["impacts"].append(round(t0 + t_audio, 3))

        if emitters:
            all_stone = all(self.fractured_info.get(ev["target"], {}).get("style") in ("bridge", "stone", "masonry")
                            for ev in s.get("destruction_events") or [])
            did = "debris_stone" if (all_stone and "debris_stone" in manifest["meshes"]) else self._debris_id(manifest)
            debris.clear()
            is_bt = float(s.get("sim_time_scale", 1.0)) < 0.5 or bool(s.get("sim_ramps"))
            deb_scale = (0.14 if is_bt else 0.34) if did == "debris_stone" else (0.78 if is_bt else 1.0)
            debris.update({
                "enabled": True, "mesh": did, "material": f"{did}_mat", "mode": "explode",
                "count": sum(e["count"] for e in emitters), "origin": emitters[0]["origin"],
                "start_time": emitters[0]["start_time"], "speed": 18.0, "spread": 35.0,
                "gravity": -9.81, "seed": int(rng.integers(1, 1 << 20)),
                "scale": deb_scale,
                "emitters": emitters,
            })

    # ------------------------------------------------------------------ battle
    def _battle(self, s, dur, t0, rng, fleet, debris, volumes, lights, events, draws):
        """Cannon fire: timed hits on the ships - splinter bursts, fireball->smoke volumes, spray, flashes."""
        n = int(min(6, max(2, round(dur * 1.2))))
        times = sorted(rng.uniform(0.15, max(0.3, dur - 0.7), n))
        keys = self._cam_keys
        targets = [f for f in fleet] or [(np.zeros(3), None)]
        emitters = []
        for k, te in enumerate(times):
            # camera position at that moment -> prefer ships ahead of the camera and near it
            u = te / dur
            cp = np.array(keys[0]["pos"]) * (1 - u) + np.array(keys[-1]["pos"]) * u
            ct = np.array(keys[0]["target"]) * (1 - u) + np.array(keys[-1]["target"]) * u
            fwd = (ct - cp) / max(np.linalg.norm(ct - cp), 1e-6)
            def score(f):
                d = f[0] + self._sail * te - cp
                dist = np.linalg.norm(d)
                ahead = np.dot(d, fwd) / max(dist, 1e-6)
                return abs(dist - 50.0) - 30.0 * ahead + (1e3 if dist < 28.0 else 0.0)
            scored = sorted(targets, key=score)
            path = [np.array(keys[0]["pos"]) * (1 - v) + np.array(keys[-1]["pos"]) * v
                    for v in np.linspace(u, 1.0, 12)]
            origin = None
            for attempt in range(24):
                ship = scored[int(rng.integers(0, min(3 + attempt // 4, len(scored))))][0]
                side = -1.0 if (cp - ship)[0] > 0 else 1.0      # blast on the far side of the hull, away from camera
                cand = ship + self._sail * te + np.array([side * rng.uniform(2.0, 4.5), rng.uniform(1.0, 6.0),
                                                           rng.uniform(-11, 11)])
                clear = min(np.linalg.norm((cand - p)[[0, 2]]) for p in path)
                if clear > 19.0:                                 # smoke lingers: keep the camera's path out of it
                    origin = cand
                    break
            if origin is None:
                continue
            o = [round(float(x), 3) for x in origin]
            emitters.append({"origin": o, "start_time": round(float(te), 3), "count": 900,
                             "speed": float(rng.uniform(12, 18))})
            volumes.append({"enabled": True, "kind": 1, "grid": "", "seed": float(rng.uniform(0, 10)),
                            "bounds_min": [o[0] - 9, o[1] - 5, o[2] - 9], "bounds_max": [o[0] + 9, o[1] + 22, o[2] + 9],
                            "density": 1.5, "albedo": [0.26, 0.25, 0.24], "emission": [1.0, 0.42, 0.1],
                            "emission_strength": 60.0, "start_time": round(float(te), 3), "rise_speed": 1.3})
            if k % 2 == 0:
                w = [o[0] + side * 3.0, 0.0, o[2]]
                volumes.append({"enabled": True, "kind": 2, "grid": "", "seed": float(rng.uniform(0, 10)),
                                "bounds_min": [w[0] - 7, -2.0, w[2] - 7], "bounds_max": [w[0] + 7, 18.0, w[2] + 7],
                                "density": 0.9, "albedo": [0.85, 0.87, 0.88], "emission": [0, 0, 0],
                                "emission_strength": 0.0, "start_time": round(float(te) + 0.05, 3), "rise_speed": 0.0})
            lights.append({"pos": o, "color": [1.0, 0.55, 0.22], "intensity": 1800.0, "radius": 110.0,
                           "flicker": 0.3, "start_time": round(float(te), 3), "beacon": False, "decay": 3.2})
            lights.append({"pos": [o[0], o[1] - 1.0, o[2]], "color": [1.0, 0.42, 0.12], "intensity": 140.0,
                           "radius": 35.0, "flicker": 0.45, "start_time": round(float(te) + 0.3, 3), "beacon": False})
            events["impacts"].append(round(t0 + float(te), 3))
        if not emitters:
            return
        debris.clear()
        did = "debris_splinter"
        debris.update({"enabled": True, "mesh": did, "material": f"{did}_mat", "mode": "explode",
                       "count": sum(e["count"] for e in emitters), "origin": emitters[0]["origin"],
                       "start_time": emitters[0]["start_time"], "speed": 22.0, "spread": 40.0, "gravity": -9.81,
                       "seed": int(rng.integers(1, 1 << 20)), "scale": 1.0, "emitters": emitters})
