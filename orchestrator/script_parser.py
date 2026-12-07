"""Deterministic script parser (Layer 1, offline path).

Understands screenplay-style scripts with optional directive lines:

    TITLE: The Last Light
    STYLE / GRADE: teal orange, film grain, letterbox
    AUDIO: ominous score, wind, rain, ocean        (AUDIO FILE: path/to/track.wav)
    RESOLUTION: 1280x720        FPS: 24

    SHOT 1 - EXT. OPEN SEA - NIGHT          (also SCENE n / INT. / EXT. sluglines)
    DURATION: 4s
    CAMERA: low flyover toward the lighthouse, handheld shake
    LIGHTING: stormy night, lightning, warm lamp in the lighthouse
    ASSET: ship = file:assets/user/ship.glb      (optional explicit asset source)
    SUPER: "North Atlantic, 1897"
    <free action text>

Everything not covered by a directive is inferred from keywords in the shot text.
"""
from __future__ import annotations

import re

from .scene_schema import load_director_kb, normalize_scene, slug

CAMERA_KW = [
    ("portrait_push", ["portrait push", "portrait_push", "pushes in toward", "push in toward the character",
                       "push in on the character", "push in toward the face", "close-to-medium", "medium-to-close"]),
    ("pampas_glide", ["pampas glide", "pampas grass", "gliding dolly", "low-angle gliding",
                      "skimming just above", "pampas_glide"]),
    ("through_breach", ["through the hull", "through the breach", "through the shattered", "through midships",
                        "through the blast", "hull breach fly-through", "through_breach"]),
    ("mast_orbit", ["mast orbit", "around the mast", "through the mast", "falling mast", "snapping mast",
                    "mainmast orbit", "mast_orbit"]),
    ("through_bridge", ["through the bridge", "down the bridge", "bridge fly-through", "bridge deck",
                        "through the arch", "through the collapsing bridge", "through_bridge"]),
    ("low_debris_glide", ["low water", "low-water", "above the waves", "skimming the waves", "splash corridor",
                          "waterline glide", "low debris", "low_debris_glide"]),
    ("through_debris", ["through the debris", "through debris", "debris fly-through", "through the wreckage",
                        "through the rubble", "through_debris"]),
    ("through_fleet", ["through the fleet", "between the ships", "through the battle", "weaves", "weaving",
                       "among the ships", "amid the ships", "through the armada"]),
    ("orbit", ["orbit", "circles", "circling", "360", "around the"]),
    ("crane_up", ["crane up", "rises", "rising", "boom up", "pull up", "ascend"]),
    ("crane_down", ["crane down", "descend", "boom down", "lowers"]),
    ("dolly_out", ["dolly out", "pull back", "pulls back", "pull out", "widens"]),
    ("flyover", ["flyover", "fly over", "flies over", "skims", "sweeps over", "drone"]),
    ("tracking", ["tracking", "tracks", "follows", "following"]),
    ("pan_left", ["pan left", "pans left"]),
    ("pan_right", ["pan right", "pans right", "pan across", "pans across"]),
    ("push_in_low", ["low angle push", "push in low", "low push"]),
    ("reveal", ["reveal", "reveals"]),
    ("dolly_in", ["dolly in", "push in", "pushes in", "moves in", "closer", "approach"]),
    ("static", ["static", "locked off", "locked-off", "still frame", "tripod"]),
]
FRAMING_KW = [("close", ["close-up", "close up", "closeup", "tight"]), ("medium", ["medium"]),
              ("extreme_wide", ["extreme wide", "establishing", "aerial"]), ("wide", ["wide"])]
MOOD_KW = [
    ("stormy_night", ["stormy night", "storm at night", "night storm"]),
    ("stormy_day", ["storm", "stormy", "tempest", "hurricane", "squall"]),
    ("golden_hour", ["golden hour", "sunset", "golden"]),
    ("dawn", ["dawn", "sunrise", "first light"]),
    ("dusk", ["dusk", "twilight"]),
    ("foggy", ["fog", "foggy", "mist", "haze"]),
    ("noon", ["noon", "midday", "harsh sun", "sunny", "bright day"]),
    ("night", ["night", "moonlight", "moonlit", "dark"]),
    ("overcast", ["overcast", "cloudy", "grey", "gray"]),
]
ASSET_KW = {
    "galleon": ["galleon", "galleons", "warship", "warships", "frigate", "frigates", "man-of-war", "men-of-war",
                "fleet", "armada", "tall ships", "tall ship"],
    "torii": ["torii", "torii gate", "shrine gate"],
    "maple": ["crimson maple", "maple tree", "japanese maple", "gnarled maple", "maple"],
    "japanese_pine": ["japanese pine", "pine forest", "ridge forest", "ridge forests", "pine trees", "pines", "cedar forest"],
    "autumn_maple": ["autumn maples", "ridge maples", "autumn ridge"],
    "bridge": ["bridge", "bridges", "viaduct", "overpass", "aqueduct"],
    "wall": ["fortress wall", "stone wall", "rampart", "bastion", "wall", "walls"],
    "lighthouse": ["lighthouse", "beacon tower"], "ship": ["ship", "boat", "vessel", "trawler", "schooner"],
    "rock": ["rock", "rocks", "boulder", "boulders", "cliff", "reef"], "crate": ["crate", "crates", "cargo", "box"],
    "pillar": ["pillar", "pillars", "column", "columns", "ruins"], "tree": ["tree", "trees", "forest", "pine", "woods"],
    "monument": ["monument", "statue", "monolith", "obelisk"],
    "buoy": ["buoy", "buoys"], "shard": ["debris", "splinter", "wreckage", "shards", "fragments", "planks"],
    "sphere": ["orb", "sphere"], "terrain": ["island", "shore", "beach", "ground", "hills"],
}
COUNT_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
               "eight": 8, "nine": 9, "ten": 10, "a dozen": 12, "dozen": 12, "twelve": 12, "twenty": 20, "a few": 4, "few": 4, "several": 7, "many": 25,
               "dozens of": 40, "dozens": 40, "scores of": 80, "hundreds of": 300, "hundreds": 300,
               "thousands of": 2000, "thousands": 2000}
COLOR_WORDS = {"warm": "#ffb060", "orange": "#ff8030", "red": "#ff3020", "blue": "#4080ff",
               "cold": "#90b8ff", "white": "#ffffff", "green": "#40ff80", "amber": "#ffa040",
               "yellow": "#ffe070"}
GRADE_KW = [("teal_orange", ["teal", "orange and teal", "blockbuster"]), ("bleach_bypass", ["bleach"]),
            ("noir", ["noir", "black and white", "monochrome"]), ("cold", ["cold", "icy", "blue grade"]),
            ("warm", ["warm grade", "warm"]), ("neutral", ["neutral", "natural"])]
MUSIC_KW = [("epic", ["epic", "heroic", "orchestral"]), ("tense", ["tense", "suspense", "thriller"]),
            ("calm", ["calm", "peaceful", "serene"]), ("hopeful", ["hopeful", "uplifting"]),
            ("melancholic", ["sad", "melancholic", "melancholy"]), ("ominous", ["ominous", "dark", "dread"])]

SHOT_RE = re.compile(r"^\s*(?:(SHOT|SCENE)\s*\d*\b|(INT\.|EXT\.|INT/EXT\.))", re.I)
DIRECTIVE_RE = re.compile(r"^\s*([A-Z][A-Z /-]+?)\s*:\s*(.*)$")


def _first(text: str, table, default=None):
    best, pos = default, None
    for key, words in table:
        for w in words:
            m = re.search(r"\b" + re.escape(w) + r"\b", text)
            if m and (pos is None or m.start() < pos):
                best, pos = key, m.start()
    return best


def _has(text, *words):
    return any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in words)


def _count_before(text: str, word: str) -> int:
    m = re.search(r"(\d[\d,]*|" + "|".join(re.escape(k) for k in sorted(COUNT_WORDS, key=len, reverse=True))
                  + r")\s+(?:\w+\s+){0,2}" + re.escape(word), text)
    if not m:
        return 0
    tok = m.group(1).replace(",", "")
    return int(tok) if tok.isdigit() else COUNT_WORDS.get(tok, 1)


def _duration(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds)\b", text)
    return float(m.group(1)) if m else None


def _parse_lens(val: str) -> tuple[float | None, float | None]:
    """Parse 'LENS: 35mm f/2.0', 'LENS: 50 f/2.2', 'LENS: 35mm', or 'LENS: f/2.8'."""
    low = val.lower().strip()
    f_stop = None
    fm = re.search(r"\bf\s*/\s*(\d+(?:\.\d+)?)", low)
    if fm:
        f_stop = float(fm.group(1))
        low = low[:fm.start()] + " " + low[fm.end():]
    focal = None
    mm = re.search(r"(\d+(?:\.\d+)?)\s*(?:mm\b)?", low)
    if mm:
        focal = float(mm.group(1))
    return focal, f_stop


def _parse_signed_float(val: str) -> float | None:
    m = re.search(r"([+-]?\d+(?:\.\d+)?)", val)
    return float(m.group(1)) if m else None


def _extract_optics_directives(kv: dict[str, str]) -> dict:
    """Extract optional optics, sub-frame accumulation, and spring-rig directives."""
    out: dict = {}
    if "CAMERA PRESET" in kv and kv["CAMERA PRESET"].strip():
        out["preset"] = slug(kv["CAMERA PRESET"].strip())
    if "LENS" in kv and kv["LENS"].strip():
        focal, fstop = _parse_lens(kv["LENS"])
        if focal is not None:
            out["focal_mm"] = focal
        if fstop is not None:
            out["f_stop"] = fstop
    if "FOCUS" in kv:
        v = _parse_signed_float(kv["FOCUS"])
        if v is not None:
            out["focal_distance"] = max(0.0, v)
    if "DUTCH" in kv:
        v = _parse_signed_float(kv["DUTCH"])
        if v is not None:
            out["dutch_deg"] = v
    if "SUBFRAMES" in kv:
        v = _parse_signed_float(kv["SUBFRAMES"])
        if v is not None:
            out["subframes"] = max(1, int(round(v)))
    if "SHUTTER" in kv:
        v = _parse_signed_float(kv["SHUTTER"])
        if v is not None:
            out["shutter_angle"] = v
    if "SUN JITTER" in kv:
        v = _parse_signed_float(kv["SUN JITTER"])
        if v is not None:
            out["sun_jitter_deg"] = max(0.0, v)
    if "SPRING SHAKE" in kv:
        v = _parse_signed_float(kv["SPRING SHAKE"])
        if v is not None:
            out["spring_shake_gain"] = max(0.0, v)
    if "OCEAN ROLL" in kv:
        v = _parse_signed_float(kv["OCEAN ROLL"])
        if v is not None:
            out["ocean_roll_deg"] = v
    return out


def parse_script(text: str) -> dict:
    header, blocks, cur = [], [], None
    for line in text.splitlines():
        if SHOT_RE.match(line):
            cur = {"heading": line.strip(), "lines": []}
            blocks.append(cur)
        elif cur is None:
            header.append(line)
        else:
            cur["lines"].append(line)
    if not blocks:                                   # no sluglines: one shot per paragraph
        paras = [p for p in re.split(r"\n\s*\n", "\n".join(header)) if p.strip()]
        directive_only = [p for p in paras if all(DIRECTIVE_RE.match(l) for l in p.splitlines() if l.strip())
                          and not re.search(r"(?im)^\s*(CAMERA|LIGHTING|DURATION)\s*:", p)]
        header = "\n".join(directive_only).splitlines()
        blocks = [{"heading": f"SHOT {i + 1}", "lines": p.splitlines()}
                  for i, p in enumerate(p for p in paras if p not in directive_only)]

    scene: dict = {"assets": [], "shots": [], "audio": {}, "post": {}}
    hdr_optics_raw: dict[str, str] = {}
    ts_overrides: dict = {}
    explicit_title_card = False
    hdr_text = "\n".join(header)
    for line in header:
        m = DIRECTIVE_RE.match(line)
        if not m:
            continue
        key, val = m.group(1).strip().upper(), m.group(2).strip()
        low = val.lower()
        if key == "TITLE":
            scene["title"] = val
            if not explicit_title_card:
                scene["post"]["title_card"] = val
        elif key == "RENDER STYLE":
            scene["render_style"] = low.split(",")[0].strip()
        elif key == "BIOME":
            scene["biome"] = low.split(",")[0].strip()
        elif key in ("OVERLAYS", "NO OVERLAYS"):
            if low in ("none", "off", "false", "0", "disabled") or (key == "NO OVERLAYS" and low in ("true", "1", "yes", "on")):
                scene["post"]["no_overlays"] = True
                scene["post"]["title_card"] = ""
                explicit_title_card = True
        elif key == "TITLE CARD":
            explicit_title_card = True
            if low in ("none", "off", "false", ""):
                scene["post"]["title_card"] = ""
                scene["post"]["no_overlays"] = True
            else:
                scene["post"]["title_card"] = val.strip('"“”')
        elif key == "LOOK":
            scene["post"]["look"] = val.split(",")[0].strip()
        elif key == "WIND":
            nums = [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", val)]
            spd = re.search(r"speed\s*=?\s*(\d+(?:\.\d+)?)", low)
            gst = re.search(r"gust\s*=?\s*(\d+(?:\.\d+)?)", low)
            wcfg: dict = {}
            if len(nums) >= 2:
                wcfg["dir"] = [nums[0], 0.0, nums[1]]
            if spd:
                wcfg["speed"] = float(spd.group(1))
            if gst:
                wcfg["gust_strength"] = float(gst.group(1))
            if wcfg:
                ts_overrides["wind"] = wcfg
        elif key == "GRASS":
            gm = re.search(r"(\d+)", val)
            if gm:
                ts_overrides["grass_count"] = int(gm.group(1))
        elif key == "LEAVES":
            lm = re.search(r"(\d+)", val)
            if lm:
                ts_overrides["leaf_count"] = int(lm.group(1))
        elif key in ("STYLE", "GRADE"):
            scene["post"]["grade"] = _first(low, GRADE_KW, "teal_orange")
            if "grain" in low:
                scene["post"]["grain"] = 0.06
            if "letterbox" in low or "scope" in low or "anamorphic" in low:
                scene["post"]["letterbox"] = True
        elif key == "AUDIO FILE":
            scene["audio"]["user_file"] = val
        elif key in ("AUDIO", "MUSIC", "SOUND"):
            scene["audio"]["mood"] = _first(low, MUSIC_KW, "ominous")
            scene["audio"]["beds"] = [b for b in ("ocean", "wind", "rain") if b in low or
                                      (b == "ocean" and ("waves" in low or "sea" in low))]
        elif key == "RESOLUTION":
            r = re.match(r"(\d+)\s*[x×]\s*(\d+)", val)
            if r:
                scene["width"], scene["height"] = int(r.group(1)), int(r.group(2))
        elif key == "FPS":
            scene["fps"] = int(float(val))
        elif key == "ASSET":
            _asset_directive(scene, val)
        elif key in ("LENS", "FOCUS", "DUTCH", "SUBFRAMES", "SHUTTER", "SUN JITTER",
                     "SPRING SHAKE", "OCEAN ROLL", "CAMERA PRESET"):
            hdr_optics_raw[key] = val

    # Tsushima style defaults to zero title cards / overlays / watermarks unless explicitly requested
    if scene.get("render_style") == "tsushima" and not explicit_title_card:
        scene["post"]["title_card"] = ""
        scene["post"]["no_overlays"] = True
    if ts_overrides:
        scene["tsushima_overrides"] = ts_overrides

    hdr_optics = _extract_optics_directives(hdr_optics_raw)
    for i, b in enumerate(blocks):
        scene["shots"].append(_parse_shot(i, b, scene, hdr_optics))
    if not scene.get("title"):
        scene["title"] = blocks[0]["heading"].title() if blocks else "Untitled"
    if not scene["audio"].get("beds"):
        all_text = (hdr_text + " ".join(" ".join(b["lines"]) for b in blocks)).lower()
        scene["audio"]["beds"] = [b for b, ws in (("ocean", ("ocean", "sea", "waves")), ("wind", ("wind", "storm", "gale")),
                                                  ("rain", ("rain", "downpour", "storm"))) if _has(all_text, *ws)]
    return normalize_scene(scene)


def _asset_directive(scene, val):
    # "ship = file:assets/user/ship.glb"   "crate = colab: weathered cargo crate"   "rock = material:stone"
    # "rock = tag: background_prop"
    m = re.match(r"\s*([\w\- ]+?)\s*=\s*(\w+)\s*:\s*(.+)$", val)
    if not m:
        return
    aid, kind, arg = slug(m.group(1)), m.group(2).lower(), m.group(3).strip()
    a = next((x for x in scene["assets"] if x["id"] == aid), None)
    if a is None:
        a = {"id": aid, "generator": aid, "material": "", "source": "procedural", "path": "", "prompt": ""}
        scene["assets"].append(a)
    if kind in ("file", "url", "blender"):
        a["source"], a["path"] = kind, arg
    elif kind == "colab":
        a["source"], a["prompt"] = "colab", arg
    elif kind == "material":
        a["material"] = arg
    elif kind == "generator":
        a["generator"] = arg
    elif kind in ("tag", "tags"):           # "rock = tag: background_prop" or "bridge = tag: destructible"
        a["tags"] = [t.strip() for t in re.split(r"[,\s]+", arg) if t.strip()]
        if "destructible" in a["tags"]:
            a["destructible"] = True
    elif kind == "destructible":            # "bridge = destructible: 36, style: bridge"
        a["destructible"] = True
        a.setdefault("tags", [])
        if "destructible" not in a["tags"]:
            a["tags"].append("destructible")
        pm = re.search(r"\b(\d+)\b", arg)
        if pm:
            a["fracture_pieces"] = int(pm.group(1))
        sm = re.search(r"style\s*:\s*(\w+)", arg, re.I)
        if sm:
            a["fracture_style"] = sm.group(1).lower()
    elif kind in ("fracture_pieces", "pieces"):
        a["fracture_pieces"] = int(float(arg))
    elif kind in ("fracture_style", "style"):
        a["fracture_style"] = arg.lower()
    elif kind == "interior":
        a["interior_material"] = arg.lower()


def _parse_destruction_directive(kind_prefix: str, val: str, dur: float, elements: list[dict]) -> dict | None:
    """Parse 'DESTROY: galleon split midships at 0.95s' or 'DENT: galleon bow at 0.45s'."""
    low = val.lower().strip()
    t_m = re.search(r"\bat\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?\b", low)
    t_val = float(t_m.group(1)) if t_m else round(dur * (0.2 if kind_prefix == "DENT" else 0.4), 3)
    target = ""
    for e in elements:
        if re.search(r"\b" + re.escape(e["asset"]) + r"\b", low):
            target = e["asset"]
            break
    if not target:
        for aid, ws in ASSET_KW.items():
            if any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in [aid] + ws):
                if any(e["asset"] == aid for e in elements):
                    target = aid
                    break
    if not target and elements:
        target = elements[0]["asset"]
    if not target:
        return None
    if kind_prefix == "DENT":
        kind = "dent"
    else:
        kind = _first(low, [
            ("dismast", ["dismast", "mast", "mainmast"]),
            ("split", ["split", "splits", "cleave", "halve", "half"]),
            ("collapse", ["collapse", "collapses", "crumble", "cave"]),
            ("breach", ["breach", "hole", "punch"]),
            ("crush", ["crush", "smash", "ram"]),
            ("shatter", ["shatter", "explode", "blast", "destroy"]),
        ], "shatter")
    region = _first(low, [
        ("center_span", ["center_span", "center span", "span", "arch"]),
        ("midships", ["midships", "midship", "hull", "broadside"]),
        ("bow", ["bow", "prow", "front"]),
        ("stern", ["stern", "rear", "aft"]),
        ("mast", ["mast", "mainmast", "rigging"]),
        ("pier", ["pier", "piers", "pillar"]),
        ("top", ["top", "upper", "roof"]),
        ("base", ["base", "bottom", "foundation"]),
        ("left", ["left", "port"]),
        ("right", ["right", "starboard"]),
    ], "mast" if kind == "dismast" else ("center_span" if target == "bridge" else "center"))
    inst_m = re.search(r"#(\d+)", low)
    inst = int(inst_m.group(1)) if inst_m else 0
    rad_m = re.search(r"\bradius\s*=?\s*(\d+(?:\.\d+)?)", low)
    imp_m = re.search(r"\bimpulse\s*=?\s*(\d+(?:\.\d+)?)", low)
    spl_m = re.search(r"\bsplinters?\s*=?\s*(\d+)", low)
    dep_m = re.search(r"\bdepth\s*=?\s*(\d+(?:\.\d+)?)", low)
    return {
        "target": target, "instance": inst, "kind": kind, "time": round(min(t_val, max(0.1, dur - 0.05)), 3),
        "region": region,
        "radius": float(rad_m.group(1)) if rad_m else (4.2 if kind == "dent" else (7.5 if target == "bridge" else 6.8)),
        "impulse": float(imp_m.group(1)) if imp_m else (0.0 if kind == "dent" else (18.0 if kind == "collapse" else 24.0)),
        "dent_depth": float(dep_m.group(1)) if dep_m else (0.85 if kind == "dent" else 0.75),
        "char_strength": 0.9 if kind == "dent" else 0.85,
        "splinters": int(spl_m.group(1)) if spl_m else (0 if kind == "dent" else 300),
    }


def _parse_sim_timing(directives: dict, full: str, dur: float, move: str) -> tuple[float, float, float, list[dict]]:
    """Parse per-shot TIME SCALE / PREWARM / CLEARANCE directives + natural-language slow-mo cues."""
    sim_scale = 1.0
    sim_ramps: list[dict] = []
    ts_raw = (directives.get("TIME SCALE") or directives.get("SLOWMO")
              or directives.get("SLOW-MO") or directives.get("BULLET TIME") or "").strip().lower()
    if ts_raw:
        # Ramp syntax: "1.0 -> 0.08 @ 2.4-3.2s" or "ramp 0.09 to 1.0 at 2.0-5.2s"
        rm = re.search(
            r"(\d+(?:\.\d+)?)\s*x?\s*(?:->|to)\s*(\d+(?:\.\d+)?)\s*x?.*?"
            r"(?:@|at|from)?\s*(\d+(?:\.\d+)?)\s*s?\s*(?:-|to|\.\.)\s*(\d+(?:\.\d+)?)\s*s?",
            ts_raw,
        )
        if rm:
            f_sc, t_sc, s_t, e_t = float(rm.group(1)), float(rm.group(2)), float(rm.group(3)), float(rm.group(4))
            sim_scale = f_sc
            sim_ramps.append({"start_t": round(s_t, 3), "end_t": round(max(s_t, e_t), 3),
                              "from_scale": f_sc, "to_scale": t_sc})
        else:
            sm = re.search(r"(\d+(?:\.\d+)?)", ts_raw)
            if sm:
                sim_scale = float(sm.group(1))
    elif _has(full, "bullet time", "bullet-time", "slow motion", "slow-motion", "slow mo", "slow-mo"):
        sim_scale = 0.08

    sim_prewarm = 0.0
    pw_raw = (directives.get("PREWARM") or "").strip().lower()
    if pw_raw:
        pm = re.search(r"(\d+(?:\.\d+)?)", pw_raw)
        if pm:
            sim_prewarm = float(pm.group(1))

    cam_clearance = 0.0
    cl_raw = (directives.get("CLEARANCE") or "").strip().lower()
    if cl_raw:
        cm = re.search(r"(\d+(?:\.\d+)?)", cl_raw)
        if cm:
            cam_clearance = float(cm.group(1))
    elif sim_scale < 0.5 or sim_ramps or move in ("through_breach", "mast_orbit", "through_bridge",
                                                  "low_debris_glide", "through_debris"):
        cam_clearance = 1.65

    return sim_scale, sim_prewarm, cam_clearance, sim_ramps


def _infer_destruction_events(full: str, dur: float, elements: list[dict], scene: dict) -> list[dict]:
    """Extract natural-language destruction/deformation cues when no explicit DESTROY/DENT directives were given."""
    events: list[dict] = []
    if not elements:
        return events
    primary = elements[0]["asset"]
    has_galleon = any(e["asset"] == "galleon" for e in elements)
    has_bridge = any(e["asset"] == "bridge" for e in elements)
    has_wall = any(e["asset"] == "wall" for e in elements)
    # Explicit structural destruction verbs (kept distinct from generic battle splinters on broadside.txt)
    if _has(full, "dent", "dents", "denting", "buckle", "buckles", "buckling", "crumple", "crumples", "scorch", "scorches"):
        tgt = "galleon" if has_galleon else ("bridge" if has_bridge else primary)
        reg = "bow" if _has(full, "bow", "prow") else ("center_span" if tgt == "bridge" else "midships" if tgt == "galleon" else "center")
        events.append({"target": tgt, "instance": 0, "kind": "dent", "time": round(dur * 0.2, 3),
                       "region": reg, "radius": 4.2, "impulse": 0.0, "dent_depth": 0.85, "char_strength": 0.9, "splinters": 0})
    if _has(full, "split", "splits", "splits in two", "cleaves", "breaks in half", "breaks apart"):
        tgt = "galleon" if has_galleon else primary
        events.append({"target": tgt, "instance": 0, "kind": "split", "time": round(dur * 0.38, 3),
                       "region": "midships" if tgt == "galleon" else "center", "radius": 7.0,
                       "impulse": 24.0, "dent_depth": 0.8, "char_strength": 0.9, "splinters": 320})
    if _has(full, "dismast", "dismasts", "snaps the mast", "snaps the mainmast", "mast snaps", "masts snap"):
        tgt = "galleon" if has_galleon else primary
        events.append({"target": tgt, "instance": 0, "kind": "dismast", "time": round(dur * 0.44, 3),
                       "region": "mast", "radius": 6.0, "impulse": 20.0, "dent_depth": 0.6, "char_strength": 0.7, "splinters": 220})
    if _has(full, "collapse", "collapses", "collapsing", "crumbles", "caves in", "gives way"):
        tgt = "bridge" if has_bridge else ("wall" if has_wall else primary)
        events.append({"target": tgt, "instance": 0, "kind": "collapse", "time": round(dur * 0.28, 3),
                       "region": "center_span" if tgt == "bridge" else "center", "radius": 7.5,
                       "impulse": 18.0, "dent_depth": 0.75, "char_strength": 0.85, "splinters": 280})
    if _has(full, "breach", "breaches", "punches a hole", "blasts through"):
        tgt = "wall" if has_wall else ("galleon" if has_galleon else primary)
        events.append({"target": tgt, "instance": 0, "kind": "breach", "time": round(dur * 0.32, 3),
                       "region": "center", "radius": 5.5, "impulse": 26.0, "dent_depth": 0.8, "char_strength": 0.9, "splinters": 260})
    # If an asset in this shot was explicitly tagged destructible and shot mentions explosion/shatter, fracture it
    if not events and _has(full, "shatter", "shatters", "shattering", "explodes", "explosion", "obliterates", "destroys"):
        dest_ids = {a["id"] for a in scene.get("assets", []) if a.get("destructible") or "destructible" in (a.get("tags") or [])}
        hit = next((e["asset"] for e in elements if e["asset"] in dest_ids), None)
        if hit:
            events.append({"target": hit, "instance": 0, "kind": "shatter", "time": round(dur * 0.32, 3),
                           "region": "center", "radius": 6.5, "impulse": 24.0, "dent_depth": 0.8, "char_strength": 0.85, "splinters": 300})
    return events


def _parse_character_directives(directives: dict, full: str, fps: int, dur: float) -> dict:
    """Parse CHARACTER / POSE / EMOTION / EMOTIONS / CLOTH directives into shot['character']."""
    raw_char = (directives.get("CHARACTER") or "").strip()
    raw_pose = (directives.get("POSE") or directives.get("POSES") or "").strip()
    raw_emo = (directives.get("EMOTION") or directives.get("EMOTIONS") or "").strip()
    raw_cloth = (directives.get("CLOTH") or "").strip()
    enabled = bool(raw_char or raw_pose or raw_emo or raw_cloth)
    if not enabled:
        return {"enabled": False, "name": "char_hero", "style": "samurai", "cloth": True, "poses": [], "emotions": []}

    low_char = raw_char.lower()
    style = "samurai"
    name = "char_hero"
    toks = [t.strip() for t in re.split(r"[,;/]+", low_char) if t.strip()]
    if toks:
        style = toks[0].replace(" ", "_")
    cloth = True
    if raw_cloth.lower() in ("none", "off", "false", "0"):
        cloth = False
    elif any(w in low_char for w in ("no cloak", "no cloth")):
        cloth = False

    # Parse POSE: "0=calm_stance, 41=dread_recoil(cubic_out), 81=rage_brace(overshoot)"
    poses: list[dict] = []
    if raw_pose:
        for item in re.split(r"[,;]+", raw_pose):
            item = item.strip()
            if not item:
                continue
            m = re.match(r"(\d+)\s*(?:=|:|->|\s+)\s*([a-zA-Z0-9_\-]+)(?:\s*\(\s*([a-zA-Z0-9_\-]+)\s*\))?", item)
            if m:
                poses.append({
                    "frame": int(m.group(1)),
                    "pose": m.group(2).lower(),
                    "ease": (m.group(3) or "hermite").lower(),
                })

    # Parse EMOTION / EMOTIONS: "0-40 calm, 41-80 dread, 81-120 rage" or "0=calm, 41=dread, 81=rage"
    emotions: list[dict] = []
    total_f = max(1, round(dur * fps))
    if raw_emo:
        for item in re.split(r"[,;]+", raw_emo):
            item = item.strip()
            if not item:
                continue
            mr = re.match(r"(\d+)\s*(?:-|to|\.\.)\s*(\d+)\s*(?:=|:|\s+)\s*([a-zA-Z0-9_\-]+)", item, re.I)
            if mr:
                emotions.append({
                    "start_frame": int(mr.group(1)),
                    "end_frame": int(mr.group(2)),
                    "emotion": mr.group(3).lower(),
                })
                continue
            mk = re.match(r"(\d+)\s*(?:=|:|->|\s+)\s*([a-zA-Z0-9_\-]+)", item, re.I)
            if mk:
                emotions.append({
                    "start_frame": int(mk.group(1)),
                    "end_frame": total_f,
                    "emotion": mk.group(2).lower(),
                })
        # Fix open-ended end_frame if single-frame keys were given
        for idx in range(len(emotions) - 1):
            if emotions[idx]["end_frame"] >= total_f and emotions[idx + 1]["start_frame"] > emotions[idx]["start_frame"]:
                emotions[idx]["end_frame"] = emotions[idx + 1]["start_frame"] - 1

    return {
        "enabled": True, "name": name, "style": style, "cloth": cloth,
        "poses": poses, "emotions": emotions,
    }


def _parse_shot(i: int, block: dict, scene: dict, hdr_optics: dict | None = None) -> dict:
    directives, action, destroy_lines = {}, [], []
    for line in block["lines"]:
        m = DIRECTIVE_RE.match(line)
        if m and m.group(1).strip().upper() in ("DURATION", "CAMERA", "LIGHTING", "LIGHT", "SUPER", "TEXT",
                                                  "TITLE CARD", "AUDIO", "SFX", "ASSET", "VFX", "DESTROY", "DENT",
                                                  "TIME SCALE", "SLOWMO", "SLOW-MO", "BULLET TIME", "PREWARM",
                                                  "CLEARANCE", "LENS", "FOCUS", "DUTCH", "SUBFRAMES", "SHUTTER",
                                                  "SUN JITTER", "SPRING SHAKE", "OCEAN ROLL", "CAMERA PRESET",
                                                  "CHARACTER", "POSE", "POSES", "EMOTION", "EMOTIONS", "CLOTH"):
            dk = m.group(1).strip().upper()
            if dk in ("DESTROY", "DENT"):
                destroy_lines.append((dk, m.group(2).strip()))
            else:
                directives[dk] = m.group(2).strip()
        elif line.strip():
            action.append(line.strip())
    for k in [k for k in directives if k == "ASSET"]:
        _asset_directive(scene, directives[k])
    heading = block["heading"]
    action_text = " ".join(action)
    full = " ".join([heading, action_text] + list(directives.values())).lower()
    cam = directives.get("CAMERA", "").lower() or full
    light = (directives.get("LIGHTING") or directives.get("LIGHT") or "").lower() + " " + full

    # Resolve Director KB camera preset + header defaults + per-shot optical/rig overrides
    kb_presets = load_director_kb().get("camera_presets") or {}
    hdr_opt = dict(hdr_optics or {})
    shot_opt = _extract_optics_directives(directives)
    optics: dict = {
        "preset": "", "focal_mm": 0.0, "f_stop": 0.0, "focal_distance": 0.0, "dutch_deg": 0.0,
        "subframes": 1, "shutter_angle": 180.0, "sun_jitter_deg": 0.53,
        "spring_shake_gain": 1.0, "ocean_roll_deg": 0.0,
    }
    preset_cfg = None
    if hdr_opt.get("preset") in kb_presets:
        preset_cfg = kb_presets[hdr_opt["preset"]]
        optics["preset"] = hdr_opt["preset"]
        for k in ("focal_mm", "f_stop", "focal_distance", "dutch_deg",
                  "subframes", "shutter_angle", "spring_shake_gain", "ocean_roll_deg"):
            if k in preset_cfg:
                optics[k] = preset_cfg[k]
    for k, v in hdr_opt.items():
        if k != "preset":
            optics[k] = v
    if shot_opt.get("preset") in kb_presets:
        preset_cfg = kb_presets[shot_opt["preset"]]
        optics["preset"] = shot_opt["preset"]
        for k in ("focal_mm", "f_stop", "focal_distance", "dutch_deg",
                  "subframes", "shutter_angle", "spring_shake_gain", "ocean_roll_deg"):
            if k in preset_cfg:
                optics[k] = preset_cfg[k]
    for k, v in shot_opt.items():
        if k != "preset":
            optics[k] = v

    dur = _duration(directives.get("DURATION", "")) or _duration(full) or 4.0
    default_move = preset_cfg.get("move", "dolly_in") if preset_cfg else "dolly_in"
    default_framing = preset_cfg.get("framing", "wide") if preset_cfg else "wide"
    move = _first(cam, CAMERA_KW, default_move)
    framing = _first(cam, FRAMING_KW, default_framing)
    if _has(cam, "handheld", "shaky", "shake", "turbulent"):
        shake = 0.6
    elif preset_cfg and "shake" in preset_cfg:
        shake = float(preset_cfg["shake"])
    elif _has(full, "storm"):
        shake = 0.15
    else:
        shake = 0.0

    mood = _first(light, MOOD_KW, None)
    if mood is None:
        mood = "night" if "night" in heading.lower() else "overcast"
    if mood == "stormy_day" and ("night" in heading.lower() or _has(light, "night", "moonlight", "midnight")):
        mood = "stormy_night"
    tod = "night" if mood in ("stormy_night", "night") else ("golden_hour" if mood == "golden_hour" else
                                                              "dawn" if mood == "dawn" else "dusk" if mood == "dusk" else "day")
    lightning = _has(light, "lightning", "thunder", "flash", "flashes")

    elements, seen = [], set()
    for asset, words in ASSET_KW.items():
        hit = next((w for w in words if re.search(r"\b" + re.escape(w) + r"\b", full)), None)
        if not hit or asset in seen:
            continue
        seen.add(asset)
        cnt = max((_count_before(full, w) for w in words), default=0) or (1 if not hit.endswith("s") else 6)
        if asset == "shard":
            continue                                  # debris is a VFX system, not a placed prop
        if asset == "ship" and "galleon" in seen:
            continue
        if asset == "galleon":
            cnt = max((_count_before(full, w) for w in words + ["ships", "vessels"]), default=0) or \
                (6 if _has(full, "fleet", "armada", "galleons", "warships", "frigates") else 1)
            elements.append({"asset": "galleon", "count": cnt, "placement": "fleet" if cnt > 1 else "center"})
            continue
        if asset == "tree" and ("japanese_pine" in seen or "maple" in seen):
            continue
        if asset == "japanese_pine":
            cnt = max(cnt, 4200)
            elements.append({"asset": "japanese_pine", "count": cnt, "placement": "scatter"})
            continue
        if asset == "autumn_maple":
            cnt = max(cnt, 1200)
            elements.append({"asset": "autumn_maple", "count": cnt, "placement": "scatter"})
            continue
        if asset in ("torii", "maple"):
            elements.append({"asset": asset, "count": 1, "placement": "center"})
            continue
        placement = "center" if cnt == 1 else "floating" if asset in ("crate", "buoy") and _has(full, "sea", "ocean",
                                                                                                   "waves") else "scatter"
        if asset == "tree" and _has(full, "forest", "woods") and cnt < 50:
            cnt = max(cnt, 5000)
        if asset == "tree" and cnt > 1:
            placement = "scatter"
        if asset == "rock" and ("lighthouse" in seen or "torii" in seen or "maple" in seen):
            placement, cnt = "cluster", max(cnt, 7)
        elements.append({"asset": asset, "count": cnt, "placement": placement})
    # hero first: single, large subjects lead
    priority = ["galleon", "torii", "maple", "bridge", "wall", "monument", "lighthouse", "ship", "pillar", "tree", "japanese_pine", "autumn_maple", "crate", "buoy", "rock", "sphere", "terrain"]
    elements.sort(key=lambda e: (e["count"] != 1, priority.index(e["asset"]) if e["asset"] in priority else 99))
    subject = ""
    m = re.search(r"\b(?:toward|towards|on|around|at|of)\s+(?:the\s+)?(\w+)", cam)
    if m:
        cand = next((a for a, ws in ASSET_KW.items() if m.group(1) in ws or m.group(1) == a), None)
        subject = cand if cand and any(e["asset"] == cand for e in elements) else ""

    practical = []
    lm = re.search(r"\b(warm|orange|red|blue|cold|white|green|amber|yellow)\s+(?:\w+\s+)?(lamp|light|glow|beacon|lantern)"
                   r"(?:\s+(?:in|on|of|atop)\s+(?:the\s+)?(\w+))?", light)
    if lm or _has(full, "beacon", "lantern", "lamp"):
        color = COLOR_WORDS.get(lm.group(1), "#ffb060") if lm else "#ffb060"
        target = lm.group(3) if lm and lm.group(3) else ""
        attach = next((a for a, ws in ASSET_KW.items() if target and (target in ws or target == a)), "")
        if not attach:
            attach = next((e["asset"] for e in elements if e["asset"] in ("lighthouse", "ship")), "")
        practical.append({"color": color, "intensity": 60.0, "attach_to": attach})

    destruction_events = []
    for dk, dv in destroy_lines:
        ev = _parse_destruction_directive(dk, dv, dur, elements)
        if ev:
            destruction_events.append(ev)
    if not destruction_events:
        destruction_events = _infer_destruction_events(full, dur, elements, scene)
    has_destruction = bool(destruction_events)
    debris = has_destruction and any(e["kind"] != "dent" for e in destruction_events)
    # Avoid metaphorical "sea of grass / reeds / leaves / flowers" triggering ocean water simulation
    full_no_sea_metaphor = re.sub(r"\b(?:sea|ocean)\s+of\s+(?:tall\s+|swaying\s+|golden\s+|silver\s+|pampas\s+)?(?:grass|reeds|leaves|flowers|trees|mist)\b", "field", full)
    ocean = _has(full_no_sea_metaphor, "ocean", "sea", "waves", "swell", "surf", "reef", "tide", "harbor", "harbour", "river")
    storm = 0.15 if _has(full, "calm", "calmer", "breaks", "subsides") else 0.9 if _has(full, "hurricane", "tempest", "violent") else 0.7 if _has(full, "storm", "stormy") \
        else 0.3 if _has(full, "wind", "choppy") else 0.1
    debris = debris or _has(full, "debris", "explodes", "explosion", "shatters", "shattering", "splinters", "wreckage",
                            "smashes", "crashes", "fragments")
    # Single destructible hero ship uses its own scripted fracture events instead of random fleet battle emitters
    battle = _has(full, "battle", "cannon", "cannons", "cannonball", "cannonballs", "broadside", "broadsides",
                  "bombard", "bombardment", "artillery", "volley", "firing") and not has_destruction
    debris = debris or battle
    fire = _has(full, "fire", "flames", "burning", "blaze", "explosion", "explodes") or battle
    smoke = fire or _has(full, "smoke", "smoking", "smoulder", "smolder", "ash", "dust")
    overlay = directives.get("SUPER") or directives.get("TEXT") or directives.get("TITLE CARD") or ""
    sim_scale, sim_prewarm, cam_clearance, sim_ramps = _parse_sim_timing(directives, full, dur, move)
    character = _parse_character_directives(directives, full, int(scene.get("fps", 24)), dur)
    if character["enabled"] and move == "dolly_in" and framing in ("close", "medium"):
        move = "portrait_push"
    return {
        "id": f"shot_{i + 1:02d}", "heading": heading, "description": action_text, "duration": dur,
        "sim_time_scale": sim_scale, "sim_prewarm": sim_prewarm, "cam_clearance": cam_clearance,
        "sim_ramps": sim_ramps,
        "subframes": int(optics["subframes"]),
        "shutter_angle": float(optics["shutter_angle"]),
        "sun_jitter_deg": float(optics["sun_jitter_deg"]),
        "spring_shake_gain": float(optics["spring_shake_gain"]),
        "ocean_roll_deg": float(optics["ocean_roll_deg"]),
        "time_of_day": tod,
        "camera": {"move": move, "framing": framing, "subject": subject, "shake": shake,
                   "preset": optics["preset"], "focal_mm": float(optics["focal_mm"]),
                   "f_stop": float(optics["f_stop"]), "focal_distance": float(optics["focal_distance"]),
                   "dutch_deg": float(optics["dutch_deg"])},
        "lighting": {"mood": mood, "lightning": lightning, "practical_lights": practical},
        "elements": elements,
        "vfx": {"ocean": ocean, "storm_intensity": storm, "debris": debris, "smoke": smoke, "fire": fire,
                "battle": battle, "motion_blur": True, "destruction": has_destruction},
        "destruction_events": destruction_events,
        "character": character,
        "audio_cues": [w for w in ("thunder", "impact", "explosion", "cannon", "waves", "wind") if w in full],
        "overlay_text": overlay.strip().strip('"“”'),
    }
