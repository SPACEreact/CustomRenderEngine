"""Reusable Look & Color-Grade Preset System for CustomRenderEngine.

Supports:
  - Curated & user-saved YAML presets under `presets/looks/*.yaml`
  - Inheritance (`inherits: default`) so improvements saved to `default.yaml`
    automatically compound across every preset and every future video
  - Per-run CLI overrides (`--look-set section.key=value`) for fast 1-frame tuning
  - Round-trip saving (`--save-look <name>`) that persists tuned settings as clean diffs
  - Exact schema alignment with C++ `LookDesc` (`engine_core/src/scene.hpp`) and
    `render_scene.json["look"]`.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

VALID_TONEMAPS = ("aces", "agx_punchy", "agx")
VALID_SHADOW_SIZES = (1024, 2048, 3072, 4096)

# Built-in baseline matching C++ LookDesc defaults (engine_core/src/scene.hpp).
DEFAULT_LOOK: dict[str, Any] = {
    "name": "default",
    "version": 1,
    "description": "Studio filmic baseline: AgX Punchy, multi-scatter IBL, GTAO, contact shadows, volumetric god rays, waterline wetness, and SSR water.",
    "lighting": {
        "exposure_ev": 0.0,
        "auto_exposure": 0.0,
        "sun_intensity_mul": 1.0,
        "rim_intensity_mul": 1.0,
        "ibl_intensity_mul": 1.0,
        "shadow_softness": 1.25,
        "contact_shadow_strength": 0.85,
        "contact_shadow_length": 0.9,
        "gtao_strength": 1.0,
        "gtao_radius": 1.8,
        "ssgi_strength": 1.0,
        "shadow_map_size": None,
    },
    "atmosphere": {
        "fog_density_mul": 1.0,
        "mie_g": 0.72,
        "mie_intensity": 0.45,
        "god_rays_strength": 0.50,
        "god_rays_density": 1.0,
        "halo_strength": 0.85,
    },
    "materials": {
        "micro_detail_strength": 0.50,
        "micro_detail_scale": 12.0,
        "waterline_wetness": 0.90,
        "wet_clearcoat_strength": 0.85,
        "specular_aa_strength": 1.0,
        "subsurface_strength": 0.65,
    },
    "ocean": {
        "sss_strength": 0.65,
        "foam_strength": 1.10,
        "ssr_strength": 0.75,
        "glint_sharpness": 1.0,
        "deep_color_tint": [0.85, 0.95, 1.10],
    },
    "color": {
        "tonemap": "agx_punchy",
        "lut_path": "",
        "lut_strength": 1.0,
        "temperature": 0.0,
        "tint": 0.0,
        "contrast": 1.05,
        "saturation": 1.04,
        "vibrance": 0.10,
        "lift": [0.0, 0.0, 0.0],
        "gamma": [1.0, 1.0, 1.0],
        "gain": [1.0, 1.0, 1.0],
        "shadow_tint": [1.0, 1.0, 1.0],
        "highlight_tint": [1.0, 1.0, 1.0],
    },
    "post": {
        "bloom_strength_mul": 1.0,
        "bloom_strength": None,
        "bloom_threshold": None,
        "bloom_knee": 0.5,
        "halation_strength": 0.20,
        "halation_threshold": 3.0,
        "anamorphic_bloom": 0.0,
        "chromatic_aberration": 0.0012,
        "vignette": None,
        "grain": None,
        "sharpen": 0.15,
    },
    "tsushima": {
        "painterly_strength": 0.0,
        "godray_steps": 48,
        "fog_mid_dist": 68.0,
        "distant_silhouette_color": [0.13, 0.20, 0.34],
        "distant_silhouette_strength": 0.0,
    },
}

SECTIONS = ("lighting", "atmosphere", "materials", "ocean", "color", "post", "tsushima")

# Optional numeric clamps: (section, key) -> (min, max)
_CLAMPS: dict[tuple[str, str], tuple[float, float]] = {
    ("lighting", "exposure_ev"): (-6.0, 6.0),
    ("lighting", "auto_exposure"): (0.0, 1.0),
    ("lighting", "sun_intensity_mul"): (0.0, 8.0),
    ("lighting", "rim_intensity_mul"): (0.0, 8.0),
    ("lighting", "ibl_intensity_mul"): (0.0, 8.0),
    ("lighting", "shadow_softness"): (0.0, 6.0),
    ("lighting", "contact_shadow_strength"): (0.0, 1.0),
    ("lighting", "contact_shadow_length"): (0.05, 5.0),
    ("lighting", "gtao_strength"): (0.0, 2.5),
    ("lighting", "gtao_radius"): (0.1, 8.0),
    ("lighting", "ssgi_strength"): (0.0, 2.5),
    ("atmosphere", "fog_density_mul"): (0.0, 8.0),
    ("atmosphere", "mie_g"): (-0.9, 0.95),
    ("atmosphere", "mie_intensity"): (0.0, 4.0),
    ("atmosphere", "god_rays_strength"): (0.0, 3.0),
    ("atmosphere", "god_rays_density"): (0.0, 4.0),
    ("atmosphere", "halo_strength"): (0.0, 4.0),
    ("materials", "micro_detail_strength"): (0.0, 2.0),
    ("materials", "micro_detail_scale"): (1.0, 64.0),
    ("materials", "waterline_wetness"): (0.0, 1.5),
    ("materials", "wet_clearcoat_strength"): (0.0, 2.0),
    ("materials", "specular_aa_strength"): (0.0, 2.0),
    ("materials", "subsurface_strength"): (0.0, 3.0),
    ("ocean", "sss_strength"): (0.0, 4.0),
    ("ocean", "foam_strength"): (0.0, 4.0),
    ("ocean", "ssr_strength"): (0.0, 1.0),
    ("ocean", "glint_sharpness"): (0.1, 4.0),
    ("color", "lut_strength"): (0.0, 1.0),
    ("color", "temperature"): (-1.0, 1.0),
    ("color", "tint"): (-1.0, 1.0),
    ("color", "contrast"): (0.5, 2.0),
    ("color", "saturation"): (0.0, 2.5),
    ("color", "vibrance"): (-1.0, 1.5),
    ("post", "bloom_strength_mul"): (0.0, 5.0),
    ("post", "bloom_strength"): (0.0, 2.0),
    ("post", "bloom_threshold"): (0.0, 20.0),
    ("post", "bloom_knee"): (0.0, 1.0),
    ("post", "halation_strength"): (0.0, 1.5),
    ("post", "halation_threshold"): (0.2, 20.0),
    ("post", "anamorphic_bloom"): (0.0, 1.5),
    ("post", "chromatic_aberration"): (0.0, 0.02),
    ("post", "vignette"): (0.0, 1.0),
    ("post", "grain"): (0.0, 0.3),
    ("post", "sharpen"): (0.0, 1.0),
    ("tsushima", "painterly_strength"): (0.0, 1.0),
    ("tsushima", "godray_steps"): (32.0, 64.0),
    ("tsushima", "fog_mid_dist"): (20.0, 200.0),
    ("tsushima", "distant_silhouette_strength"): (0.0, 1.0),
}

_NULLABLE_FLOATS = {
    ("post", "bloom_strength"),
    ("post", "bloom_threshold"),
    ("post", "vignette"),
    ("post", "grain"),
}
_VEC3_KEYS = {
    ("ocean", "deep_color_tint"),
    ("color", "lift"),
    ("color", "gamma"),
    ("color", "gain"),
    ("color", "shadow_tint"),
    ("color", "highlight_tint"),
    ("tsushima", "distant_silhouette_color"),
}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_") or "custom"


def presets_dir(root: Path) -> Path:
    return Path(root) / "presets" / "looks"


def list_looks(root: Path) -> list[str]:
    d = presets_dir(root)
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.yaml"))


def _locate_preset(root: Path, name_or_path: str) -> Path | None:
    p = Path(name_or_path)
    if p.suffix.lower() in (".yaml", ".yml"):
        if p.exists():
            return p
        rel = Path(root) / p
        if rel.exists():
            return rel
        return None
    cand = presets_dir(root) / f"{_slug(name_or_path)}.yaml"
    if cand.exists():
        return cand
    cand_yml = presets_dir(root) / f"{_slug(name_or_path)}.yml"
    return cand_yml if cand_yml.exists() else None


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (patch or {}).items():
        if k == "inherits":
            continue
        if k in SECTIONS and isinstance(v, dict) and isinstance(out.get(k), dict):
            for sk, sv in v.items():
                if sk in out[k]:
                    out[k][sk] = copy.deepcopy(sv)
        elif k in ("name", "version", "description") and v is not None:
            out[k] = v
    return out


def _load_yaml_chain(root: Path, path: Path, seen: set[Path]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"Circular look preset inheritance detected at {path}")
    seen.add(resolved)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Look preset {path} must be a YAML mapping")
    parent_name = raw.get("inherits")
    if parent_name:
        parent_path = _locate_preset(root, str(parent_name))
        if parent_path is None:
            raise FileNotFoundError(f"Look preset '{path.stem}' inherits unknown preset '{parent_name}'")
        base = _load_yaml_chain(root, parent_path, seen)
    else:
        base = copy.deepcopy(DEFAULT_LOOK)
        default_path = _locate_preset(root, "default")
        if default_path is not None and default_path.resolve() != resolved and default_path.resolve() not in seen:
            base = _load_yaml_chain(root, default_path, seen)
    merged = _deep_merge(base, raw)
    if not raw.get("name"):
        merged["name"] = path.stem
    return merged


def _auto_select_look(root: Path, scene: dict | None) -> str:
    if not isinstance(scene, dict):
        return "default"
    post = scene.get("post") or {}
    explicit = str(post.get("look") or "").strip()
    if explicit:
        return explicit
    biome = str(scene.get("biome") or "").strip().lower()
    if biome and _locate_preset(root, biome) is not None:
        return biome
    if str(scene.get("render_style") or "").strip().lower() == "tsushima":
        return "crimson_autumn" if _locate_preset(root, "crimson_autumn") is not None else "default"
    grade = str(post.get("grade") or "").strip().lower()
    shots = scene.get("shots") or []
    mood = str(shots[0].get("lighting", {}).get("mood", "")).lower() if shots else ""
    ocean = bool(shots[0].get("vfx", {}).get("ocean", False)) if shots else False
    if grade == "bleach_bypass":
        cand = "gritty_war"
    elif grade == "noir" or mood in ("stormy_night", "night"):
        cand = "noir_beacon"
    elif mood == "stormy_day" and ocean:
        cand = "storm_armada"
    elif mood in ("golden_hour", "dawn", "dusk") or grade == "warm":
        cand = "golden_epic"
    elif grade == "neutral":
        cand = "natural_film"
    elif grade == "cold":
        cand = "storm_armada"
    else:
        cand = "default"
    return cand if _locate_preset(root, cand) is not None else "default"


def _parse_override_value(sec: str, key: str, raw_val: str) -> Any:
    s = raw_val.strip()
    if s.lower() in ("null", "none", "~", ""):
        if (sec, key) in _NULLABLE_FLOATS or (sec, key) == ("lighting", "shadow_map_size"):
            return None
        if (sec, key) == ("color", "lut_path"):
            return ""
    if (sec, key) in _VEC3_KEYS:
        if s.startswith("["):
            parsed = yaml.safe_load(s)
            if not isinstance(parsed, list) or len(parsed) != 3:
                raise ValueError(f"Expected 3-element list for {sec}.{key}, got '{raw_val}'")
            return [float(x) for x in parsed]
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError(f"Expected 3 comma-separated floats for {sec}.{key}, got '{raw_val}'")
        return [float(x) for x in parts]
    if (sec, key) in (("lighting", "shadow_map_size"), ("tsushima", "godray_steps")):
        return int(float(s))
    if (sec, key) in (("color", "tonemap"), ("color", "lut_path")):
        return s
    return float(s)


def _apply_overrides(look: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    if not overrides:
        return look
    out = copy.deepcopy(look)
    # Build shorthand index for keys unique across sections
    key_to_secs: dict[str, list[str]] = {}
    for sec in SECTIONS:
        for k in DEFAULT_LOOK[sec]:
            key_to_secs.setdefault(k, []).append(sec)

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --look-set '{item}' (expected section.key=value)")
        lhs, rhs = item.split("=", 1)
        lhs = lhs.strip()
        if "." in lhs:
            sec, key = [x.strip() for x in lhs.split(".", 1)]
        else:
            matches = key_to_secs.get(lhs, [])
            if len(matches) != 1:
                raise ValueError(f"Ambiguous or unknown look key '{lhs}'; use section.key format")
            sec, key = matches[0], lhs
        if sec not in SECTIONS or key not in DEFAULT_LOOK[sec]:
            valid = ", ".join(f"{s}.{k}" for s in SECTIONS for k in DEFAULT_LOOK[s])
            raise ValueError(f"Unknown look parameter '{sec}.{key}'. Valid keys: {valid}")
        out[sec][key] = _parse_override_value(sec, key, rhs)
    return out


def _validate_look(look: dict[str, Any]) -> dict[str, Any]:
    out = _deep_merge(DEFAULT_LOOK, look)
    out["name"] = str(out.get("name") or "default")
    out["version"] = int(out.get("version") or 1)
    out["description"] = str(out.get("description") or "")

    for sec in SECTIONS:
        for k, default_v in DEFAULT_LOOK[sec].items():
            val = out[sec].get(k)
            if (sec, k) in _NULLABLE_FLOATS:
                if val is None:
                    out[sec][k] = None
                else:
                    fv = float(val)
                    if fv < 0.0:
                        out[sec][k] = None
                    else:
                        lo, hi = _CLAMPS[(sec, k)]
                        out[sec][k] = round(max(lo, min(hi, fv)), 6)
            elif (sec, k) == ("lighting", "shadow_map_size"):
                if val is None:
                    out[sec][k] = None
                else:
                    iv = int(val)
                    if iv not in VALID_SHADOW_SIZES:
                        raise ValueError(f"lighting.shadow_map_size must be one of {VALID_SHADOW_SIZES}, got {iv}")
                    out[sec][k] = iv
            elif (sec, k) == ("tsushima", "godray_steps"):
                iv = int(round(float(default_v if val is None else val)))
                out[sec][k] = max(32, min(64, iv))
            elif (sec, k) in _VEC3_KEYS:
                if not isinstance(val, (list, tuple)) or len(val) != 3:
                    val = list(default_v)
                out[sec][k] = [round(float(x), 6) for x in val]
            elif (sec, k) == ("color", "tonemap"):
                tm = str(val or "agx_punchy").strip().lower()
                if tm not in VALID_TONEMAPS:
                    raise ValueError(f"color.tonemap must be one of {VALID_TONEMAPS}, got '{tm}'")
                out[sec][k] = tm
            elif (sec, k) == ("color", "lut_path"):
                out[sec][k] = str(val or "").strip()
            else:
                fv = float(default_v if val is None else val)
                if (sec, k) in _CLAMPS:
                    lo, hi = _CLAMPS[(sec, k)]
                    fv = max(lo, min(hi, fv))
                out[sec][k] = round(fv, 6)
    return out


def resolve_look(
    root: Path,
    look_name: str | None = None,
    scene: dict | None = None,
    overrides: list[str] | None = None,
) -> dict:
    """Load presets/looks/default.yaml -> inherits chain -> look_name (or scene/mood auto-pick)
    -> CLI 'section.key=value' overrides. Returns complete validated dict matching render_scene.json['look']."""
    root = Path(root)
    chosen = look_name.strip() if isinstance(look_name, str) and look_name.strip() else _auto_select_look(root, scene)
    path = _locate_preset(root, chosen)
    if path is not None:
        look = _load_yaml_chain(root, path, set())
    elif look_name:
        available = ", ".join(list_looks(root)) or "(none)"
        raise FileNotFoundError(f"Look preset '{look_name}' not found under {presets_dir(root)} (available: {available})")
    else:
        look = copy.deepcopy(DEFAULT_LOOK)
    look = _apply_overrides(look, overrides)
    return _validate_look(look)


def save_look(root: Path, look: dict, save_name: str) -> Path:
    """Persist tuned look dict to presets/looks/<save_name>.yaml (creates dir if needed).
    Non-default presets store `inherits: default` plus only differing keys so future updates to
    `default.yaml` automatically compound across every saved preset."""
    root = Path(root)
    validated = _validate_look(look)
    p = Path(save_name)
    if p.suffix.lower() in (".yaml", ".yml"):
        dest = p if p.is_absolute() else root / p
        stem = dest.stem
    else:
        stem = _slug(save_name)
        dest = presets_dir(root) / f"{stem}.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)

    is_default = stem == "default" and dest.resolve() == (presets_dir(root) / "default.yaml").resolve()
    if is_default:
        doc = copy.deepcopy(validated)
        doc["name"] = "default"
    else:
        default_path = _locate_preset(root, "default")
        base = _load_yaml_chain(root, default_path, set()) if default_path else copy.deepcopy(DEFAULT_LOOK)
        base = _validate_look(base)
        doc = {
            "name": stem,
            "version": validated["version"],
            "description": validated.get("description") or f"Saved look preset '{stem}'",
            "inherits": "default",
        }
        for sec in SECTIONS:
            diff = {k: v for k, v in validated[sec].items() if v != base[sec].get(k)}
            if diff:
                doc[sec] = diff

    dest.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return dest


def resolve_and_apply(
    root: Path,
    scene: dict,
    out_dir: Path,
    look_name: str | None = None,
    overrides: list[str] | None = None,
    save_name: str | None = None,
    log=print,
) -> dict:
    """Single entry point for build_and_run.py right after normalize_scene() and before SceneBuilder.build():
    1. Resolves look via resolve_look(root, look_name, scene, overrides).
    2. Sets scene['look'] = resolved_look and scene['post']['look'] = resolved_look['name'].
    3. Archives out_dir / 'look_applied.yaml'.
    4. If save_name is set, calls save_look(root, resolved_look, save_name).
    5. Returns resolved_look."""
    root = Path(root)
    out_dir = Path(out_dir)
    resolved = resolve_look(root, look_name=look_name, scene=scene, overrides=overrides)
    scene["look"] = resolved
    scene.setdefault("post", {})["look"] = resolved["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    applied_path = out_dir / "look_applied.yaml"
    applied_path.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    ov_note = f" (+{len(overrides)} override{'s' if len(overrides) != 1 else ''})" if overrides else ""
    log(f"[look] preset '{resolved['name']}' (tonemap={resolved['color']['tonemap']}){ov_note} -> {applied_path.name}")
    if save_name:
        saved = save_look(root, resolved, save_name)
        try:
            rel = saved.relative_to(root)
        except ValueError:
            rel = saved
        log(f"[look] saved reusable preset -> {rel}")
    return resolved
