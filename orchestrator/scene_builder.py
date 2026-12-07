"""Scene builder: high-level scene description -> explicit render manifest for the C++ core.

Resolves assets through the asset layer (only what the script needs), lays out props,
generates camera key-frames from the camera move vocabulary, expands lighting moods into
physical parameters, and schedules events (lightning, explosions) shared by the renderer,
the audio synthesiser and the post-production layer so picture and sound stay in sync.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .asset_pipeline.manager import IMPOSTOR_TAGS, AssetManager
from .asset_pipeline.meshes import resolve_generator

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
LAND = {"lighthouse", "pillar", "tree", "terrain"}
GALLEON_LENGTH = 41.0
FLEET_SPEED = 2.6   # m/s (~5 knots): ships under sail; drives hull motion and the Kelvin wake
RIM_MOODS = {"stormy_day"}                 # moods that get the HDRI sky + storm-break rim light
RIM_COLOR, RIM_INTENSITY = (1.0, 0.72, 0.38), 6.0
HDRI_TARGET_MEAN = 0.28                     # sky brightness matched to the preset exposure      # bow-to-stern length of the procedural galleon: real ships are scaled to match
EXPLODE_WORDS = r"\b(explod\w*|explosion|shatter\w*|smash\w*|crash\w*|blast\w*|burst\w*|destroy\w*)\b"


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
        manifest = {"width": scene["width"], "height": scene["height"], "fps": fps,
                    "frames_dir": str((out_dir / "frames").relative_to(self.root)),
                    "shadow_map_size": 2048, "meshes": {}, "materials": {}, "volumes": {}, "shots": [],
                    "impostors": [], "hero_meshes": [], "lod_error_pixels": 1.0,
                    "post": {"vignette": float(scene.get("post", {}).get("vignette", 0.0)),
                             "grain": float(scene.get("post", {}).get("grain", 0.0))}}
        self.bounds = {}
        self.out_dir = out_dir
        self.impostor_info, self.hero_info = {}, {}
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
                used.add(f"{aid}_sails")
                asset_by_id.setdefault(f"{aid}_sails", {"id": f"{aid}_sails", "generator": "galleon_sails",
                                                        "material": "canvas", "source": "procedural", "path": "",
                                                        "prompt": ""})
        self.battle = any(s["vfx"].get("battle") for s in scene["shots"])
        if any(s["vfx"]["debris"] for s in scene["shots"]):
            used.add("__debris")
        if any(s["vfx"]["ocean"] for s in scene["shots"]) and any(e["asset"] in LAND for s in scene["shots"]
                                                                   for e in s["elements"]):
            used.add("rock")
            asset_by_id.setdefault("rock", {"id": "rock", "generator": "rock", "material": "rock",
                                            "source": "procedural", "path": "", "prompt": ""})
        forest = any(set(asset_by_id.get(e["asset"], {}).get("tags") or []) & IMPOSTOR_TAGS
                     for s in scene["shots"] for e in s["elements"])
        if any(not s["vfx"]["ocean"] for s in scene["shots"]):
            gid = "meadow" if forest else "terrain"
            used.add(gid)
            asset_by_id.setdefault(gid, {"id": gid, "generator": gid, "material": "grass" if forest else "rock",
                                         "source": "procedural", "path": "", "prompt": ""})
        self.hdri = None
        if any(sh["lighting"]["mood"] in RIM_MOODS for sh in scene["shots"]) and self.real_ships:
            self.hdri = self.assets.hdri()
            if self.hdri:
                manifest["hdri"] = {"path": self.hdri["ktx2"], "range": self.hdri["range"]}
        if self.real_ships and self.battle:   # explosion bursts render as flipbook smoke / fire
            manifest["flipbooks"] = {"smoke": self.assets.flipbook("smoke"), "fire": self.assets.flipbook("fire")}
        self.log(f"[assets] resolving {len(used)} assets required by the script")
        for aid in sorted(used):
            a = asset_by_id.get(aid) or ({"id": "debris_splinter", "generator": "splinter", "material": "raw_wood",
                                          "source": "procedural", "path": "", "prompt": ""} if self.battle else
                                         {"id": "debris_shard", "generator": "shard", "material": "planks",
                                          "source": "procedural", "path": "", "prompt": ""})
            mid = a["id"]
            tags = set(a.get("tags") or [])
            if tags & IMPOSTOR_TAGS:
                info = self.assets.impostor(a)
                self.impostor_info[mid] = info
                self.bounds[mid] = (np.array(info["center"]) - info["radius"], np.array(info["center"]) + info["radius"])
                self.log(f"  {mid:12s} impostor atlases={Path(info['albedo']).parent}  (BC7/KTX2)")
                continue
            if "hero" in tags:
                info = self.assets.hero_mesh(a)
                mat = self.assets.material_ktx2(self.assets.material(f"{mid}_mat", a["material"], a["source"], a.get("prompt", "")))
                manifest["materials"][f"{mid}_mat"] = {**{k: mat[k] for k in ("albedo", "normal", "orm")},
                                                       "tint": [1, 1, 1], "emissive": [0, 0, 0]}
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
                        entry = {k: part[k] for k in ("albedo", "normal", "orm")}
                        manifest["materials"][f"{did}#{i}"] = {**entry, "tint": part.get("tint", [1, 1, 1]),
                                                               "emissive": [0, 0, 0]}
                    manifest["materials"][did] = manifest["materials"][f"{did}#0"]
                    ids.append(did)
                self.ship_draws[mid] = ids
                self.bounds[mid] = (np.array(ship_variants[0]["bounds"]["min"]), np.array(ship_variants[0]["bounds"]["max"]))
                continue
            mesh = self.assets.mesh(a)
            mat = self.assets.material_ktx2(self.assets.material(f"{mid}_mat", a["material"], a["source"], a.get("prompt", "")))
            manifest["meshes"][mid] = mesh
            manifest["materials"][f"{mid}_mat"] = {**{k: mat[k] for k in ("albedo", "normal", "orm")},
                                                   "tint": [1, 1, 1], "emissive": [0, 0, 0]}
            self.bounds[mid] = obj_bounds(self.root / mesh)
            self.log(f"  {mid:12s} mesh={mesh}  material={mat['preset']}")

        frame, t_global = 0, 0.0
        events = {"thunder": [], "impacts": [], "overlays": []}
        for idx, shot in enumerate(scene["shots"]):
            n = max(1, round(shot["duration"] * fps))
            built = self._shot(shot, idx, manifest, frame, n, fps, t_global, events)
            manifest["shots"].append(built)
            frame += n
            t_global += n / fps
        manifest["total_frames"] = frame
        manifest["duration"] = t_global
        self.assets.save()
        return {"manifest": manifest, "events": events}

    # ------------------------------------------------------------------- shots
    def _shot(self, s, idx, manifest, start, n, fps, t0, events):
        rng = np.random.default_rng(1000 + idx)
        dur = n / fps
        vfx = s["vfx"]
        ocean = vfx["ocean"]
        draws, placed, fleet = [], {}, []
        sail = np.zeros(3)   # fleet velocity (m/s); the camera and the battle effects travel with the fleet
        hero_pos = np.zeros(3)
        centers = 0
        island = ocean and any(e["asset"] in LAND for e in s["elements"])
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
                    pos = np.array([0.0, 0.0, 0.0]) if centers == 0 else np.array([30.0 * centers, 0, 25.0])
                    inst.append(trs(pos, 0.3, 1.0))
                    fleet.append((pos, inst[-1]))
                    if centers == 0:
                        hero_pos = pos.copy()
                    centers += 1
                    placed[aid] = (pos, height)
                if aid in self.ship_draws:   # real ships: same transforms, variants alternate along the fleet
                    ids = self.ship_draws[aid]
                    for vi, did in enumerate(ids):
                        sub = inst[vi::len(ids)]
                        if sub:
                            draws.append({"mesh": did, "material": did, "instances": sub, "float_on_ocean": bob,
                                          "float_span": span, "visible_from": 0.0, "visible_until": 1e9,
                                          "velocity": [0.0, 0.0, FLEET_SPEED] if bob else [0.0, 0.0, 0.0]})
                    if bob:
                        sail = np.array([0.0, 0.0, FLEET_SPEED])
                    continue
                for did in (aid, f"{aid}_sails"):
                    if did in manifest["meshes"]:
                        draws.append({"mesh": did, "material": f"{did}_mat", "instances": inst, "float_on_ocean": bob,
                                      "float_span": span, "visible_from": 0.0, "visible_until": 1e9})
                continue
            if e["placement"] == "center" or (e["count"] == 1 and e["placement"] != "floating"):
                ang = math.radians(35 + 70 * centers)
                r = 0.0 if centers == 0 else 16.0 + 4 * centers
                pos = np.array([math.sin(ang) * r, 0.0, math.cos(ang) * r])
                if gen in LAND:
                    pos[1] = land_y if r == 0 else 0.0
                elif ocean:
                    pos[1] = -0.5 if gen == "ship" else 0.0
                    bob = gen != "ship"
                yaw = rng.uniform(0, 6.28) if gen != "lighthouse" else 0.0
                inst.append(trs(pos, yaw, 1.0))
                if centers == 0:
                    hero_pos = pos.copy()
                centers += 1
                placed[aid] = (pos, height)
            elif e["placement"] == "cluster":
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
            draws.append({"mesh": aid, "material": f"{aid}_mat", "instances": inst, "float_on_ocean": bob,
                          "float_span": span, "visible_from": 0.0, "visible_until": 1e9})

        # --------------------------------------------------------------- camera
        subj = s["camera"]["subject"]
        spos, sh = placed[subj] if subj in placed else (hero_pos, 10.0)
        camera = self._camera(s["camera"], np.array(spos, float), max(float(sh), 3.0), dur, rng, ocean)
        for k in camera["keys"]:   # keep the framing: the camera rides along with the sailing fleet
            k["pos"] = [round(float(a + b * k["t"]), 3) for a, b in zip(k["pos"], sail)]
            k["target"] = [round(float(a + b * k["t"]), 3) for a, b in zip(k["target"], sail)]
        self._sail = sail
        self._cam_keys = camera["keys"]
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
        lighting = {"sun_dir": list(L[0]), "sun_color": list(L[1]), "sun_intensity": L[2],
                    "sky_zenith": list(L[3]), "sky_horizon": list(L[4]), "fog_color": list(L[5]),
                    "fog_density": L[6] * (1 + storm), "fog_height_falloff": 0.06, "exposure": L[7],
                    "bloom_strength": L[8], "bloom_threshold": 1.0, "lightning_times": lightning,
                    "lightning_intensity": 6.0, "point_lights": lights,
                    "rain": storm if storm > 0.4 and (s["lighting"]["mood"] == "stormy_night" or
                                                      re.search(r"\brain(ing|y|storm)?\b", (s["description"] + " " + s["heading"]).lower()))
                    else 0.0,
                    "cloudiness": 0.6 + 0.4 * storm}
        if self.hdri and s["lighting"]["mood"] in RIM_MOODS:
            lighting.update(self._storm_break(camera["keys"], self.hdri))

        # ------------------------------------------------------------------ vfx
        explode = bool(re.search(EXPLODE_WORDS, s["description"].lower())) or vfx["fire"]
        t_event = round(dur * 0.3, 3)
        debris = {"enabled": False}
        origin = np.array(placed.get("ship", (hero_pos + [10, 0, 8], 0))[0], float) + [0, 2.0, 0]
        if vfx["debris"] and not vfx.get("battle"):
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
        if (vfx["smoke"] or vfx["fire"]) and not vfx.get("battle"):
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
        ground = "meadow" if "meadow" in manifest["meshes"] else "terrain"
        if not ocean and ground in manifest["meshes"] and not any(d["mesh"] == ground for d in draws):
            draws.append({"mesh": ground, "material": f"{ground}_mat", "instances": [trs(hero_pos - [0, 0.3, 0])],
                          "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9})
        volumes = [volume] if volume.get("enabled") else []
        if vfx.get("battle"):
            self._battle(s, dur, t0, rng, fleet, debris, volumes, lights, events, draws)
        if s["overlay_text"]:
            events["overlays"].append({"text": s["overlay_text"], "start": round(t0 + 0.4, 3),
                                       "end": round(t0 + min(dur - 0.2, 3.4), 3)})
        return {"id": s["id"], "start_frame": start, "frame_count": n, "duration": dur, "camera": camera,
                "lighting": lighting, "draws": draws, "ocean": ocean_cfg, "debris": debris, "volumes": volumes,
                "motion_blur": {"enabled": vfx["motion_blur"], "strength": 0.5, "samples": 12}}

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
        rng = np.random.default_rng(4242 + idx)
        cam = np.array([k["pos"] for k in cam_keys], float)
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
    def _camera(self, c, spos, height, dur, rng, ocean):
        dist_f, fov = FRAMING[c["framing"]]
        D = height * dist_f
        focus = spos + [0, height * 0.45, 0]
        az = rng.uniform(-0.6, 0.6) + math.pi * 0.15
        min_y = 1.6 if ocean else 0.6

        def at(azimuth, dist, h):
            return focus + np.array([math.sin(azimuth) * dist, 0, math.cos(azimuth) * dist]) + [0, h, 0]
        move = c["move"]
        keys = []
        if move == "orbit":
            for k in range(6):
                u = k / 5
                keys.append((u, at(az + u * 1.3, D, height * 0.15), focus))
        elif move == "dolly_in":
            keys = [(0, at(az, D * 1.35, height * 0.1), focus), (1, at(az, D * 0.85, height * 0.05), focus)]
        elif move == "dolly_out":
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
        out = []
        for u, p, tgt in keys:
            p = np.array(p, float)
            p[1] = max(p[1], min_y)
            out.append({"t": round(u * dur, 4), "pos": [round(float(x), 3) for x in p],
                        "target": [round(float(x), 3) for x in np.array(tgt, float)], "fov": fov})
        return {"keys": out, "shake": max(c["shake"], 0.7 if move == "through_fleet" else 0.0),
                "seed": int(rng.integers(1, 1 << 30))}

    def _debris_id(self, manifest):
        return "debris_splinter" if "debris_splinter" in manifest["meshes"] else "debris_shard"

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
