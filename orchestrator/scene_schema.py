"""Scene description schema (Layer 1 output) + normalisation.

The high-level scene file is what the LLM / rule parser produces from a script. It only uses
a closed vocabulary (camera moves, lighting moods, placements, grades) so the scene builder can
turn it deterministically into the explicit render manifest consumed by the C++ core.
"""
from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from pathlib import Path

CAMERA_MOVES = ["static", "dolly_in", "dolly_out", "orbit", "crane_up", "crane_down", "pan_left",
                "pan_right", "tracking", "flyover", "push_in_low", "reveal", "through_fleet",
                "through_breach", "mast_orbit", "through_bridge", "low_debris_glide", "through_debris",
                "pampas_glide", "portrait_push"]
RENDER_STYLES = ["realistic", "tsushima"]
BIOMES = ["", "crimson_autumn", "golden_temple", "storm_duel"]
PAINT_MODES = ["off", "subtle_gouache", "impasto_oil"]


@lru_cache(maxsize=1)
def load_director_kb() -> dict:
    """Load reusable 24fps 8-subframe camera presets & look archetypes from orchestrator/director_kb.json."""
    kb_path = Path(__file__).with_name("director_kb.json")
    if kb_path.is_file():
        return json.loads(kb_path.read_text(encoding="utf-8"))
    return {"camera_presets": {}, "look_archetypes": {}}
FRAMINGS = ["extreme_wide", "wide", "medium", "close"]
LIGHT_MOODS = ["stormy_day", "stormy_night", "night", "overcast", "golden_hour", "noon", "dawn", "foggy", "dusk"]
TIMES = ["day", "night", "dawn", "dusk", "golden_hour"]
PLACEMENTS = ["center", "scatter", "ring", "line", "floating", "cluster", "fleet"]
GRADES = ["teal_orange", "cold", "warm", "neutral", "bleach_bypass", "noir"]
SOURCES = ["procedural", "file", "url", "blender", "colab"]
# geometry-scaling & destruction tags: foliage / background_prop -> baked octahedral impostor (instanced at scale),
# hero -> meshlet LOD with GPU culling (meshes over 50k triangles), destructible -> pre-fractured rigid chunks + Jolt
TAGS = ["foliage", "background_prop", "hero", "destructible"]
FRACTURE_STYLES = ["auto", "wood", "ship", "stone", "masonry", "bridge", "metal"]
DESTRUCTION_KINDS = ["shatter", "split", "collapse", "dismast", "breach", "dent", "crush"]
DESTRUCTION_REGIONS = ["center", "midships", "bow", "stern", "mast", "center_span", "pier", "top", "base", "left", "right"]
DEFAULT_TAGS = {"tree": ["foliage"], "bush": ["foliage"], "monument": ["hero"],
                "japanese_pine": ["foliage"], "pine": ["foliage"], "autumn_maple": ["foliage"]}
MAX_ELEMENT_COUNT = 100000
MUSIC_MOODS = ["ominous", "tense", "epic", "calm", "hopeful", "melancholic"]
BEDS = ["ocean", "wind", "rain"]

_str = {"type": "string"}
_num = {"type": "number"}
_int = {"type": "integer"}
_bool = {"type": "boolean"}


def _enum(v):
    return {"type": "string", "enum": v}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


SCENE_SCHEMA = _obj({
    "title": _str,
    "render_style": _enum(RENDER_STYLES),
    "biome": _enum(BIOMES),
    "volumetric_clouds": _bool,
    "cloud_coverage": _num,
    "paint_mode": _enum(PAINT_MODES),
    "fps": _int,
    "width": _int,
    "height": _int,
    "shots": {"type": "array", "items": _obj({
        "id": _str,
        "heading": _str,
        "description": _str,
        "duration": _num,
        "sim_time_scale": _num,
        "sim_prewarm": _num,
        "cam_clearance": _num,
        "sim_ramps": {"type": "array", "items": _obj({
            "start_t": _num, "end_t": _num, "from_scale": _num, "to_scale": _num})},
        "subframes": _int,
        "shutter_angle": _num,
        "sun_jitter_deg": _num,
        "spring_shake_gain": _num,
        "ocean_roll_deg": _num,
        "time_of_day": _enum(TIMES),
        "camera": _obj({"move": _enum(CAMERA_MOVES), "framing": _enum(FRAMINGS), "subject": _str,
                        "shake": _num, "preset": _str, "focal_mm": _num, "f_stop": _num,
                        "focal_distance": _num, "dutch_deg": _num}),
        "lighting": _obj({"mood": _enum(LIGHT_MOODS), "lightning": _bool,
                          "practical_lights": {"type": "array", "items": _obj({
                              "color": _str, "intensity": _num, "attach_to": _str})}}),
        "elements": {"type": "array", "items": _obj({"asset": _str, "count": _int,
                                                     "placement": _enum(PLACEMENTS)})},
        "vfx": _obj({"ocean": _bool, "storm_intensity": _num, "debris": _bool, "smoke": _bool,
                     "fire": _bool, "battle": _bool, "motion_blur": _bool, "destruction": _bool}),
        "destruction_events": {"type": "array", "items": _obj({
            "target": _str, "instance": _int, "kind": _enum(DESTRUCTION_KINDS), "time": _num,
            "region": _enum(DESTRUCTION_REGIONS), "radius": _num, "impulse": _num,
            "dent_depth": _num, "char_strength": _num, "splinters": _int})},
        "character": _obj({"enabled": _bool, "name": _str, "style": _str, "cloth": _bool,
                           "poses": {"type": "array", "items": _obj({"frame": _int, "pose": _str, "ease": _str})},
                           "emotions": {"type": "array", "items": _obj({"start_frame": _int, "end_frame": _int,
                                                                        "emotion": _str})}}),
        "audio_cues": {"type": "array", "items": _str},
        "overlay_text": _str,
    })},
    "assets": {"type": "array", "items": _obj({
        "id": _str, "generator": _str, "material": _str, "source": _enum(SOURCES), "path": _str,
        "prompt": _str, "tags": {"type": "array", "items": _enum(TAGS)},
        "destructible": _bool, "fracture_pieces": _int, "fracture_style": _enum(FRACTURE_STYLES),
        "interior_material": _str})},
    "audio": _obj({"mood": _enum(MUSIC_MOODS), "beds": {"type": "array", "items": _enum(BEDS)},
                   "user_file": _str}),
    "post": _obj({"grade": _enum(GRADES), "look": _str, "vignette": _num, "grain": _num, "letterbox": _bool,
                  "no_overlays": _bool, "fade_in": _num, "fade_out": _num, "title_card": _str}),
})

DEFAULT_DESTRUCTION_EVENT = {
    "target": "", "instance": 0, "kind": "shatter", "time": 1.0, "region": "center",
    "radius": 6.0, "impulse": 20.0, "dent_depth": 0.75, "char_strength": 0.85, "splinters": 250,
}

DEFAULT_SHOT = {
    "id": "shot_01", "heading": "", "description": "", "duration": 4.0,
    "sim_time_scale": 1.0, "sim_prewarm": 0.0, "cam_clearance": 0.0, "sim_ramps": [],
    "subframes": 1, "shutter_angle": 180.0, "sun_jitter_deg": 0.53,
    "spring_shake_gain": 1.0, "ocean_roll_deg": 0.0,
    "time_of_day": "night",
    "camera": {"move": "dolly_in", "framing": "wide", "subject": "", "shake": 0.0,
               "preset": "", "focal_mm": 0.0, "f_stop": 0.0, "focal_distance": 0.0, "dutch_deg": 0.0},
    "lighting": {"mood": "overcast", "lightning": False, "practical_lights": []},
    "elements": [],
    "vfx": {"ocean": False, "storm_intensity": 0.0, "debris": False, "smoke": False, "fire": False,
            "battle": False, "motion_blur": True, "destruction": False},
    "destruction_events": [],
    "character": {"enabled": False, "name": "char_hero", "style": "samurai", "cloth": True,
                  "poses": [], "emotions": []},
    "audio_cues": [], "overlay_text": "",
}
DEFAULT_SCENE = {
    "title": "untitled", "render_style": "realistic", "biome": "",
    "volumetric_clouds": False, "cloud_coverage": 0.52, "paint_mode": "off",
    "fps": 24, "width": 960, "height": 540, "shots": [], "assets": [],
    "audio": {"mood": "ominous", "beds": [], "user_file": ""},
    "post": {"grade": "teal_orange", "look": "", "vignette": 0.35, "grain": 0.04, "letterbox": True,
             "no_overlays": False, "fade_in": 0.6, "fade_out": 1.0, "title_card": ""},
}


def _merge(default, value):
    if isinstance(default, dict):
        value = value if isinstance(value, dict) else {}
        return {k: _merge(v, value.get(k)) for k, v in default.items()}
    if value is None:
        return copy.deepcopy(default)
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default
    if isinstance(default, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    return value


def _pick(value, allowed, fallback):
    return value if value in allowed else fallback


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "asset"


def normalize_scene(scene: dict) -> dict:
    """Fill defaults, clamp ranges, coerce enums and make every referenced asset exist."""
    out = _merge(DEFAULT_SCENE, scene)
    out["render_style"] = _pick(out.get("render_style"), RENDER_STYLES, "realistic")
    out["biome"] = _pick(out.get("biome"), BIOMES, "")
    out["volumetric_clouds"] = bool(out.get("volumetric_clouds", False))
    out["cloud_coverage"] = max(0.0, min(1.0, float(out.get("cloud_coverage", 0.52))))
    out["paint_mode"] = _pick(out.get("paint_mode"), PAINT_MODES, "off")
    if out["render_style"] == "tsushima" and not out["biome"]:
        out["biome"] = "crimson_autumn"
    out["fps"] = max(1, min(out["fps"], 120))
    out["width"] = max(64, min(out["width"], 7680)) // 2 * 2
    out["height"] = max(64, min(out["height"], 4320)) // 2 * 2
    out["audio"]["mood"] = _pick(out["audio"]["mood"], MUSIC_MOODS, "ominous")
    out["audio"]["beds"] = [b for b in out["audio"].get("beds") or [] if b in BEDS]
    p = out["post"]
    p["grade"] = _pick(p["grade"], GRADES, "teal_orange")
    for k, hi in (("vignette", 1.0), ("grain", 0.3), ("fade_in", 5.0), ("fade_out", 5.0)):
        p[k] = max(0.0, min(float(p[k]), hi))

    assets = {}
    for a in scene.get("assets") or []:
        if not isinstance(a, dict) or not a.get("id"):
            continue
        aid = slug(a["id"])
        tags = [t for t in (a.get("tags") or []) if t in TAGS] if a.get("tags") is not None else None
        is_dest = bool(a.get("destructible", False)) or (tags is not None and "destructible" in tags)
        if is_dest and tags is not None and "destructible" not in tags:
            tags.append("destructible")
        assets[aid] = {
            "id": aid, "generator": a.get("generator") or aid, "material": a.get("material") or "",
            "source": _pick(a.get("source"), SOURCES, "procedural"), "path": a.get("path") or "",
            "prompt": a.get("prompt") or "", "tags": tags,
            "destructible": is_dest,
            "fracture_pieces": max(4, min(int(a.get("fracture_pieces") or 0), 96)) if a.get("fracture_pieces") else 0,
            "fracture_style": _pick(a.get("fracture_style"), FRACTURE_STYLES, "auto"),
            "interior_material": str(a.get("interior_material") or ""),
        }

    shots = []
    for i, s in enumerate(scene.get("shots") or []):
        s = _merge(DEFAULT_SHOT, s)
        s["id"] = slug(s["id"]) if s["id"] and s["id"] != "shot_01" else f"shot_{i + 1:02d}"
        s["duration"] = max(0.5, min(float(s["duration"]), 60.0))
        s["sim_time_scale"] = max(0.0, min(float(s.get("sim_time_scale", 1.0)), 10.0))
        s["sim_prewarm"] = max(0.0, min(float(s.get("sim_prewarm", 0.0)), 10.0))
        s["cam_clearance"] = max(0.0, min(float(s.get("cam_clearance", 0.0)), 6.0))
        ramps = []
        for r in s.get("sim_ramps") or []:
            if not isinstance(r, dict):
                continue
            st = max(0.0, min(float(r.get("start_t", 0.0)), s["duration"]))
            et = max(st, min(float(r.get("end_t", st)), s["duration"]))
            ramps.append({
                "start_t": round(st, 4), "end_t": round(et, 4),
                "from_scale": max(0.0, min(float(r.get("from_scale", s["sim_time_scale"])), 10.0)),
                "to_scale": max(0.0, min(float(r.get("to_scale", s["sim_time_scale"])), 10.0)),
            })
        ramps.sort(key=lambda x: x["start_t"])
        s["sim_ramps"] = ramps
        s["subframes"] = max(1, min(int(s.get("subframes", 1)), 32))
        s["shutter_angle"] = max(1.0, min(float(s.get("shutter_angle", 180.0)), 360.0))
        s["sun_jitter_deg"] = max(0.0, min(float(s.get("sun_jitter_deg", 0.53)), 5.0))
        s["spring_shake_gain"] = max(0.0, min(float(s.get("spring_shake_gain", 1.0)), 5.0))
        s["ocean_roll_deg"] = max(-15.0, min(float(s.get("ocean_roll_deg", 0.0)), 15.0))
        s["time_of_day"] = _pick(s["time_of_day"], TIMES, "night")
        c = s["camera"]
        c["move"] = _pick(c["move"], CAMERA_MOVES, "dolly_in")
        c["framing"] = _pick(c["framing"], FRAMINGS, "wide")
        c["shake"] = max(0.0, min(float(c["shake"]), 1.0))
        c["subject"] = slug(c["subject"]) if c["subject"] else ""
        c["preset"] = slug(c["preset"]) if c.get("preset") else ""
        c["focal_mm"] = max(0.0, min(float(c.get("focal_mm", 0.0)), 300.0))
        c["f_stop"] = max(0.0, min(float(c.get("f_stop", 0.0)), 32.0))
        c["focal_distance"] = max(0.0, min(float(c.get("focal_distance", 0.0)), 1000.0))
        c["dutch_deg"] = max(-35.0, min(float(c.get("dutch_deg", 0.0)), 35.0))
        L = s["lighting"]
        L["mood"] = _pick(L["mood"], LIGHT_MOODS, "overcast")
        L["practical_lights"] = [_merge({"color": "#ffb060", "intensity": 30.0, "attach_to": ""}, pl)
                                 for pl in L.get("practical_lights") or []]
        for pl in L["practical_lights"]:
            pl["attach_to"] = slug(pl["attach_to"]) if pl["attach_to"] else ""
        els = []
        for e in s.get("elements") or []:
            e = _merge({"asset": "rock", "count": 1, "placement": "center"}, e)
            e["asset"] = slug(e["asset"])
            e["count"] = max(1, min(int(e["count"]), MAX_ELEMENT_COUNT))
            e["placement"] = _pick(e["placement"], PLACEMENTS, "scatter")
            els.append(e)
        s["elements"] = els
        v = s["vfx"]
        v["storm_intensity"] = max(0.0, min(float(v["storm_intensity"]), 1.0))
        if not c["subject"] and els:
            c["subject"] = els[0]["asset"]
        for e in els:
            assets.setdefault(e["asset"], {
                "id": e["asset"], "generator": e["asset"], "material": "",
                "source": "procedural", "path": "", "prompt": "", "tags": None,
                "destructible": False, "fracture_pieces": 0, "fracture_style": "auto", "interior_material": "",
            })
        devs = []
        for de in s.get("destruction_events") or []:
            if not isinstance(de, dict):
                continue
            d = _merge(DEFAULT_DESTRUCTION_EVENT, de)
            d["target"] = slug(d["target"]) if d["target"] else (els[0]["asset"] if els else "")
            if not d["target"] or d["target"] not in assets:
                continue
            d["instance"] = max(0, int(d["instance"]))
            d["kind"] = _pick(d["kind"], DESTRUCTION_KINDS, "shatter")
            d["region"] = _pick(d["region"], DESTRUCTION_REGIONS, "center")
            d["time"] = max(0.0, min(float(d["time"]), max(s["duration"], s["sim_prewarm"] + s["duration"])))
            d["radius"] = max(0.5, min(float(d["radius"]), 40.0))
            d["impulse"] = max(0.0, min(float(d["impulse"]), 200.0))
            d["dent_depth"] = max(0.0, min(float(d["dent_depth"]), 4.0))
            d["char_strength"] = max(0.0, min(float(d["char_strength"]), 1.0))
            d["splinters"] = max(0, min(int(d["splinters"]), 2000))
            devs.append(d)
            if d["kind"] != "dent":
                assets[d["target"]]["destructible"] = True
        s["destruction_events"] = devs
        if devs:
            v["destruction"] = True
        ch = s.get("character") or {}
        if isinstance(ch, dict) and ch.get("enabled"):
            poses_clean = []
            for pk in ch.get("poses") or []:
                if isinstance(pk, dict) and pk.get("pose"):
                    poses_clean.append({
                        "frame": max(0, int(pk.get("frame", 0))),
                        "pose": str(pk["pose"]).strip().lower(),
                        "ease": str(pk.get("ease", "hermite")).strip().lower(),
                    })
            emos_clean = []
            for ek in ch.get("emotions") or []:
                if isinstance(ek, dict) and ek.get("emotion"):
                    sf = max(0, int(ek.get("start_frame", ek.get("frame", 0))))
                    ef = max(sf, int(ek.get("end_frame", sf)))
                    emos_clean.append({
                        "start_frame": sf, "end_frame": ef,
                        "emotion": str(ek["emotion"]).strip().lower(),
                    })
            s["character"] = {
                "enabled": True,
                "name": slug(ch.get("name") or "char_hero"),
                "style": str(ch.get("style") or "samurai").strip().lower(),
                "cloth": bool(ch.get("cloth", True)),
                "poses": poses_clean,
                "emotions": emos_clean,
            }
        else:
            s["character"] = {"enabled": False, "name": "char_hero", "style": "samurai", "cloth": True,
                              "poses": [], "emotions": []}
        for pl in L["practical_lights"]:
            if pl["attach_to"] and pl["attach_to"] not in assets:
                pl["attach_to"] = ""
        shots.append(s)
    if not shots:
        shots.append(_merge(DEFAULT_SHOT, {}))
    out["shots"] = shots

    from .asset_pipeline.meshes import resolve_generator
    default_mats = {"rock": "rock", "shard": "planks", "crate": "planks", "pillar": "concrete",
                    "lighthouse": "painted", "ship": "wood", "tree": "foliage", "buoy": "red_paint",
                    "terrain": "rock", "sphere": "metal", "galleon": "dark_wood",
                    "galleon_sails": "canvas", "splinter": "raw_wood", "monument": "stone",
                    "bridge": "concrete", "wall": "stone",
                    "torii": "vermilion_wood", "maple": "maple_bark", "tsushima_terrain": "tsushima_meadow",
                    "japanese_pine": "foliage", "pine": "foliage", "autumn_maple": "foliage"}
    default_interior = {"galleon": "raw_wood", "ship": "raw_wood", "crate": "raw_wood",
                        "bridge": "concrete", "wall": "stone", "pillar": "concrete",
                        "lighthouse": "stone", "monument": "stone", "rock": "rock", "sphere": "metal"}
    default_pieces = {"galleon": 32, "bridge": 36, "wall": 28, "lighthouse": 28, "ship": 24}
    for a in assets.values():
        gen = resolve_generator(a["generator"])
        if not a["material"]:
            a["material"] = default_mats.get(gen, "stone")
        if a.get("tags") is None:
            a["tags"] = list(DEFAULT_TAGS.get(a["id"], DEFAULT_TAGS.get(gen, [])))
        if a.get("destructible") and "destructible" not in a["tags"]:
            a["tags"].append("destructible")
        if "destructible" in a["tags"]:
            a["destructible"] = True
        if not a.get("fracture_pieces"):
            a["fracture_pieces"] = default_pieces.get(gen, 24)
        if not a.get("interior_material"):
            a["interior_material"] = default_interior.get(gen, "stone")
    out["assets"] = list(assets.values())
    if isinstance(scene.get("look"), dict):
        out["look"] = copy.deepcopy(scene["look"])
    for extra_k in ("tsushima_overrides", "character_25d", "py_character_2d"):
        if isinstance(scene.get(extra_k), dict):
            out[extra_k] = copy.deepcopy(scene[extra_k])
    return out
