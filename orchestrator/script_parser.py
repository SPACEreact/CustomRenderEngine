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

from .scene_schema import normalize_scene, slug

CAMERA_KW = [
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
    "lighthouse": ["lighthouse", "beacon tower"], "ship": ["ship", "boat", "vessel", "trawler", "schooner"],
    "rock": ["rock", "rocks", "boulder", "cliff", "reef"], "crate": ["crate", "crates", "cargo", "box"],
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
DIRECTIVE_RE = re.compile(r"^\s*([A-Z][A-Z /]+?)\s*:\s*(.*)$")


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
    hdr_text = "\n".join(header)
    for line in header:
        m = DIRECTIVE_RE.match(line)
        if not m:
            continue
        key, val = m.group(1).strip().upper(), m.group(2).strip()
        low = val.lower()
        if key == "TITLE":
            scene["title"] = val
            scene["post"]["title_card"] = val
        elif key in ("STYLE", "GRADE", "LOOK"):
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

    for i, b in enumerate(blocks):
        scene["shots"].append(_parse_shot(i, b, scene))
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
    elif kind in ("tag", "tags"):           # "rock = tag: background_prop"
        a["tags"] = [t.strip() for t in re.split(r"[,\s]+", arg) if t.strip()]


def _parse_shot(i: int, block: dict, scene: dict) -> dict:
    directives, action = {}, []
    for line in block["lines"]:
        m = DIRECTIVE_RE.match(line)
        if m and m.group(1).strip().upper() in ("DURATION", "CAMERA", "LIGHTING", "LIGHT", "SUPER", "TEXT",
                                                  "TITLE CARD", "AUDIO", "SFX", "ASSET", "VFX"):
            directives[m.group(1).strip().upper()] = m.group(2).strip()
        elif line.strip():
            action.append(line.strip())
    for k in [k for k in directives if k == "ASSET"]:
        _asset_directive(scene, directives[k])
    heading = block["heading"]
    action_text = " ".join(action)
    full = " ".join([heading, action_text] + list(directives.values())).lower()
    cam = directives.get("CAMERA", "").lower() or full
    light = (directives.get("LIGHTING") or directives.get("LIGHT") or "").lower() + " " + full

    dur = _duration(directives.get("DURATION", "")) or _duration(full) or 4.0
    move = _first(cam, CAMERA_KW, "dolly_in")
    framing = _first(cam, FRAMING_KW, "wide")
    shake = 0.6 if _has(cam, "handheld", "shaky", "shake", "turbulent") else 0.15 if _has(full, "storm") else 0.0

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
        placement = "center" if cnt == 1 else "floating" if asset in ("crate", "buoy") and _has(full, "sea", "ocean",
                                                                                                   "waves") else "scatter"
        if asset == "tree" and _has(full, "forest", "woods") and cnt < 50:
            cnt = max(cnt, 5000)
        if asset == "tree" and cnt > 1:
            placement = "scatter"
        if asset == "rock" and "lighthouse" in seen:
            placement, cnt = "cluster", max(cnt, 8)
        elements.append({"asset": asset, "count": cnt, "placement": placement})
    # hero first: single, large subjects lead
    priority = ["galleon", "monument", "lighthouse", "ship", "pillar", "tree", "crate", "buoy", "rock", "sphere", "terrain"]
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

    ocean = _has(full, "ocean", "sea", "waves", "swell", "surf", "reef", "tide", "harbor", "harbour")
    storm = 0.15 if _has(full, "calm", "calmer", "breaks", "subsides") else 0.9 if _has(full, "hurricane", "tempest", "violent") else 0.7 if _has(full, "storm", "stormy") \
        else 0.3 if _has(full, "wind", "choppy") else 0.1
    debris = _has(full, "debris", "explodes", "explosion", "shatters", "shattering", "splinters", "wreckage",
                  "smashes", "crashes", "fragments")
    battle = _has(full, "battle", "cannon", "cannons", "cannonball", "cannonballs", "broadside", "broadsides",
                  "bombard", "bombardment", "artillery", "volley", "firing")
    debris = debris or battle
    fire = _has(full, "fire", "flames", "burning", "blaze", "explosion", "explodes") or battle
    smoke = fire or _has(full, "smoke", "smoking", "smoulder", "smolder", "ash")
    overlay = directives.get("SUPER") or directives.get("TEXT") or directives.get("TITLE CARD") or ""
    return {
        "id": f"shot_{i + 1:02d}", "heading": heading, "description": action_text, "duration": dur,
        "time_of_day": tod,
        "camera": {"move": move, "framing": framing, "subject": subject, "shake": shake},
        "lighting": {"mood": mood, "lightning": lightning, "practical_lights": practical},
        "elements": elements,
        "vfx": {"ocean": ocean, "storm_intensity": storm, "debris": debris, "smoke": smoke, "fire": fire,
                "battle": battle, "motion_blur": True},
        "audio_cues": [w for w in ("thunder", "impact", "explosion", "cannon", "waves", "wind") if w in full],
        "overlay_text": overlay.strip().strip('"“”'),
    }
