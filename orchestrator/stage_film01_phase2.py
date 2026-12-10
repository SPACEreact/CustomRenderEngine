"""Film 01 Phase 2 Asset Assembly & Still-Preview Manifest Stager (NO video renders).

Prepares all Phase 2 assets strictly offline (ZERO C++/shader edits, ZERO Vulkan overlap):
  1. Encodes approved Phase 1 look-dev art (`output/film_01/01_lookdev/bg_matte_far.png` &
     `tex_fabric_painterly.png` + derived woven normal/ORM, patterned haori, crimson scarf, ochre obi)
     to <=2K BC7/KTX2.
  2. Bakes upgraded Catmull-Rom spline gnarled crimson maple (`gen_maple_hero` v3) + Torii + terrain `.hmap`
     + 5,274 ridge impostors.
  3. Bakes custom 6.7-head-tall stylized ronin (`orchestrator/custom_char.py`) + draped crimson scarf
     (`orchestrator/nedo_cloth_baker.py`) into `assets/cache/film01_{char,cloth}.{glb,vcache}` (plus
     emotion-pose stills for calm, dread, resolve, sorrow) with exact `.vcache == .glb` vertex parity.
  4. Writes 7 lightweight 1-frame render manifests under `output/film_01/02_assets/manifests/` so
     `@build-parallel` can render the exact 4 Gate 2 still previews (`env_wide.png`,
     `char_closeup_front_34.png`, `char_emotions_2x2.png`, `char_in_env.png`) with `--subframes 8`
     and stitch the side-by-side / 2x2 sheets cleanly via `--stitch` (ZERO text labels/watermarks!).
"""
from __future__ import annotations

import copy
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from .asset_pipeline.manager import AssetManager
from .asset_pipeline.meshes import tsushima_terrain_field
from .char_rig import glb_total_vertices, read_vcache_header
from .custom_char import CHAR_CONFIG, bake_custom_ronin
from .emotions import get_preset
from .look_presets import resolve_look
from .nedo_cloth_baker import bake_ronin_scarf
from .parallel_runner import engine_binary_path
from .scene_builder import BIOME_CONFIGS, _mat_entry, trs


def _rel(p: Path, root: Path) -> str:
    return str(Path(p).resolve().relative_to(root.resolve())).replace("\\", "/")


def _cam_fov_from_mm(focal_mm: float) -> float:
    return round(math.degrees(2.0 * math.atan(12.0 / max(focal_mm, 1.0))), 2)


def _single_emotion_track(name: str, slot: int = 0) -> list[dict]:
    st = get_preset(name)
    return [{"slot": slot, "keys": [st.to_dict(0.0), st.to_dict(2.0)]}]


def _write_cleared_heightmap(path: Path, clear_xz: tuple[float, float], cam_xz: tuple[float, float],
                             clear_radius: float = 2.6, seed: int = 42, size: float = 360.0, res: int = 512) -> dict:
    """Write a Film-01 512x512 RG16F .hmap with a clean grass-free shrine path pocket around the hero
    and along the portrait sightline so tall pampas grass flanks the hero without poking across the obi/haori!"""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    coords = ((np.arange(res, dtype=np.float64) + 0.5) / res - 0.5) * size
    xx, zz = np.meshgrid(coords, coords)
    hy, gd = tsushima_terrain_field(xx, zz, seed=seed)

    # 1. Circular shrine-path clearing right around hero feet (radius clear_radius, soft feather +1.2m)
    cx, cz = clear_xz
    d_hero = np.sqrt((xx - cx) ** 2 + (zz - cz) ** 2)
    hero_mask = np.clip((d_hero - clear_radius) / 1.35, 0.0, 1.0)

    # 2. Gentle mowed path corridor from hero forward toward portrait camera so foreground blades never obscure obi/hands
    ax, az = cx, cz
    bx, bz = cam_xz
    abx, abz = bx - ax, bz - az
    ab2 = max(abx * abx + abz * abz, 1e-6)
    t_seg = np.clip(((xx - ax) * abx + (zz - az) * abz) / ab2, 0.0, 1.0)
    px, pz = ax + t_seg * abx, az + t_seg * abz
    d_corr = np.sqrt((xx - px) ** 2 + (zz - pz) ** 2)
    corr_mask = np.clip((d_corr - 1.55) / 1.15, 0.0, 1.0)

    gd = np.clip(gd * np.minimum(hero_mask, corr_mask), 0.0, 1.0)
    rg = np.stack([hy, gd], axis=-1).astype("<f2")
    hdr = struct.pack("<4sIIfffff", b"HMAP", res, res, float(size), 0.0, 0.0, float(hy.min()), float(hy.max()))
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(rg.tobytes())
    return {"path": str(path), "width": res, "height": res, "size": float(size), "center": [0.0, 0.0]}


def _build_base_tsushima_env(root: Path, out_assets: Path, assets: AssetManager,
                             look: dict, bg_matte_ktx: str) -> dict:
    """Shared Tsushima crimson-autumn world matching `env_lookdev.png` composition."""
    bcfg = BIOME_CONFIGS["crimson_autumn"]
    hmap = assets.terrain_heightmap(seed=42, size=360.0, res=512)
    hdri = assets.hdri(mood="golden_hour")

    # Assets: terrain, spline maple (v3), weathered Myojin Torii, mossy boulders, ridge impostors
    terrain_mesh = assets.mesh({"id": "tsushima_terrain", "generator": "tsushima_terrain",
                                "material": "tsushima_meadow", "source": "procedural", "path": ""})
    terrain_mat = assets.material_ktx2(assets.material("tsushima_terrain_mat", "tsushima_meadow", "procedural"))
    torii_mesh = assets.mesh({"id": "torii", "generator": "torii",
                              "material": "vermilion_wood", "source": "procedural", "path": ""})
    torii_mat = assets.material_ktx2(assets.material("torii_mat", "vermilion_wood", "procedural"))
    rock_mesh = assets.mesh({"id": "rock", "generator": "rock",
                             "material": "mossy_stone", "source": "procedural", "path": ""})
    rock_mat = assets.material_ktx2(assets.material("rock_mat", "mossy_stone", "procedural"))
    maple = assets.maple_hero({"id": "maple", "seed": 19}, biome="crimson_autumn")
    pine_imp = assets.impostor({"id": "japanese_pine", "generator": "japanese_pine",
                                "source": "procedural", "tags": ["foliage"]})
    maple_imp = assets.impostor({"id": "autumn_maple", "generator": "autumn_maple",
                                 "source": "procedural", "tags": ["foliage"]})

    # Scatter 5,274 ridge impostors on terrain heightmap (keeping foreground pampas & sun saddle wide open)
    impostors = []
    inst_dir = out_assets / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    for aid, info, count, spacing in [
        ("japanese_pine", pine_imp, 4074, 3.6),
        ("autumn_maple",  maple_imp, 1200, 6.0),
    ]:
        seed_off = sum(ord(ch) * (k + 1) for k, ch in enumerate(aid)) % 997
        rng = np.random.default_rng(4242 + seed_off)
        r_max = 172.0
        n = int(math.ceil(2 * r_max / spacing)) + 2
        gx, gz = np.meshgrid(np.arange(n), np.arange(n))
        pts = np.stack([gx.ravel(), gz.ravel()], 1).astype(float) * spacing - r_max
        pts += rng.uniform(-0.44, 0.44, pts.shape) * spacing
        px, pz = pts[:, 0], pts[:, 1]
        r = np.sqrt(px * px + (pz + 15.0) ** 2)
        in_meadow = (pz > -42.0) & (np.abs(px) < 40.0)
        in_sun_saddle = (pz > -104.0) & (np.abs(px - 0.5) < 18.0)
        keep = (~in_meadow) & (~in_sun_saddle) & (pz < 28.0) & (r < r_max)
        pts = pts[keep]
        order = np.argsort(np.abs(pts[:, 1] + 95.0) * 0.4 + np.abs(pts[:, 0]) * 0.25 + rng.uniform(0, 45.0, len(pts)))
        pts = pts[order[:count]]
        m = len(pts)
        hy, _ = tsushima_terrain_field(pts[:, 0], pts[:, 1])
        yaw = rng.uniform(0, 2 * math.pi, m).astype(np.float16)
        scale = rng.uniform(0.95, 1.55, m).astype(np.float16)
        packed = yaw.view(np.uint16).astype(np.uint32) | (scale.view(np.uint16).astype(np.uint32) << 16)
        rec = np.zeros(m, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("w", "<u4")])
        rec["x"], rec["y"], rec["z"], rec["w"] = pts[:, 0], hy - 0.45, pts[:, 1], packed
        ib = inst_dir / f"{aid}.bin"
        ib.write_bytes(rec.tobytes())
        impostors.append({
            "id": aid, "atlas": {k: info[k] for k in ("albedo", "normal", "depth")},
            "meta": info["meta"], "instances": _rel(ib, root), "count": m, "tint": [1, 1, 1],
        })

    # `env_lookdev.png` hero composition: ancient spline crimson maple LEFT (-3.8, -25.4) arching right
    # over mossy shrine boulders toward the weathered vermilion Torii gate RIGHT (+3.6, -24.8)!
    my, _ = tsushima_terrain_field(-3.8, -25.4)
    ty, _ = tsushima_terrain_field(3.6, -24.8)
    maple_pos = np.array([-3.8, float(my) - 0.25, -25.4])
    torii_pos = np.array([3.6, float(ty) - 0.15, -24.8])

    rng_r = np.random.default_rng(109)
    boulders = [
        (-6.2, -24.2, 2.2), (-4.0, -23.6, 2.0), (-1.4, -24.0, 1.7),
        ( 0.8, -24.4, 1.6), ( 2.5, -23.8, 1.5), ( 5.8, -24.2, 2.1),
        ( 7.6, -22.8, 1.8), (-6.8, -26.8, 2.3), ( 4.4, -27.2, 1.9),
    ]
    rock_insts = []
    for bx, bz, bsc in boulders:
        by, _ = tsushima_terrain_field(bx, bz)
        rock_insts.append(trs([bx, float(by) - 0.32 * bsc * 0.5, bz],
                              float(rng_r.uniform(0, 6.28)), [bsc, bsc * 0.64, bsc * 0.88],
                              float(rng_r.uniform(-0.14, 0.14))))

    # Sun positioned right in the gap between gnarled maple trunk & Torii pillars (blasting god rays!)
    sd = np.array([0.04, 0.20, -0.979], dtype=float)
    sd /= np.linalg.norm(sd)
    hdri_rot, hdri_int = 0.0, 1.0
    if hdri:
        phi_sun_scene = math.atan2(sd[2], sd[0])
        phi_sun_hdri = (hdri["sun_uv"][0] - 0.5) * 2.0 * math.pi
        hdri_rot = round((phi_sun_scene - phi_sun_hdri) % (2.0 * math.pi), 4)
        hdri_int = round(min(2.4, max(0.35, 0.28 / max(hdri["mean"], 1e-4))), 4)

    base_draws = [
        {"mesh": "maple", "material": "maple", "instances": [trs(maple_pos, yaw=0.06, scale=1.0)],
         "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9, "wake": False},
        {"mesh": "torii", "material": "torii_mat", "instances": [trs(torii_pos, yaw=-0.16, scale=1.0)],
         "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9, "wake": False},
        {"mesh": "rock", "material": "rock_mat", "instances": rock_insts,
         "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9, "wake": False},
        {"mesh": "tsushima_terrain", "material": "tsushima_terrain_mat", "instances": [trs([0.0, 0.0, 0.0])],
         "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9, "wake": False},
    ]

    materials = {
        "tsushima_terrain_mat": _mat_entry(terrain_mat, name="tsushima_terrain"),
        "torii_mat":            _mat_entry(torii_mat, name="torii", pom_scale=0.032),
        "rock_mat":             _mat_entry(rock_mat, name="rock", pom_scale=0.036),
        "maple":                _mat_entry(maple["parts"][0], name="maple_bark", tint=maple["parts"][0]["tint"],
                                           subsurface=0.0, wind_sway=0.10, pom_scale=0.030),
    }
    for pi, part in enumerate(maple["parts"]):
        materials[f"maple#{pi}"] = _mat_entry(part, name=part["name"], tint=part["tint"],
                                              subsurface=part["subsurface"], wind_sway=part["wind_sway"],
                                              pom_scale=0.030 if pi == 0 else 0.0)

    wind_cfg = {**bcfg["wind"], "dir": [0.96, 0.0, 0.28], "speed": 9.2, "gust_strength": 1.40}
    manifest = {
        "width": 1280, "height": 720, "fps": 24,
        "render_style": "tsushima", "biome": "crimson_autumn",
        "frames_dir": _rel(out_assets / "raw" / "env_wide", root),
        "shadow_map_size": 2048,
        "look": look,
        "bg_matte": {
            "path": bg_matte_ktx,
            "yaw_offset": 0.0,
            "pitch_min": -0.10,
            "pitch_max": 0.62,
            "intensity": 1.15,
            "fog_blend": 0.42,
        },
        "terrain_heightmap": {"path": hmap["path"], "size": float(hmap["size"]), "center": list(hmap["center"])},
        "wind": wind_cfg,
        "grass": {"enabled": True, **bcfg["grass"]},
        "foliage_particles": {
            "enabled": True, **bcfg["foliage_particles"],
            "canopy_origin": [round(float(maple_pos[0]) + 1.4, 3), round(float(maple_pos[1]) + 7.2, 3), round(float(maple_pos[2]), 3)],
            "canopy_radius": 9.5,
        },
        "meshes": {
            "tsushima_terrain": terrain_mesh,
            "torii": torii_mesh,
            "rock": rock_mesh,
            "maple": maple["glb"],
        },
        "materials": materials,
        "volumes": {},
        "impostors": impostors,
        "hero_meshes": [],
        "fractured_assets": {},
        "lod_error_pixels": 1.0,
        "post": {"vignette": 0.22, "grain": 0.025, "no_overlays": True, "engine_grade": True},
        "shots": [],
        "total_frames": 1,
        "duration": 1.0 / 24.0,
        "_base_draws": base_draws,
        "_base_lighting": {
            "sun_dir": [round(float(x), 4) for x in sd],
            "sun_color": list(bcfg["sun_color"]),
            "sun_intensity": float(bcfg["sun_intensity"]),
            "sky_zenith": list(bcfg["sky_zenith"]),
            "sky_horizon": list(bcfg["sky_horizon"]),
            "fog_color": list(bcfg["fog_color"]),
            "fog_density": float(bcfg["fog_density"]),
            "fog_height_falloff": 0.055,
            "exposure": 0.85,
            "bloom_strength": 0.08,
            "bloom_threshold": 1.0,
            "lightning_times": [],
            "lightning_intensity": 6.0,
            "point_lights": [],
            "rain": 0.0,
            "cloudiness": 0.65,
            "hdri_rotation": hdri_rot,
            "hdri_intensity": hdri_int,
        },
    }
    if hdri:
        manifest["hdri"] = {"path": hdri["ktx2"], "range": hdri["range"]}
    return manifest


def _add_ronin_materials(manifest: dict, fabrics: dict, cname: str, cl_name: str, c_glb: str, cl_glb: str) -> None:
    """Register custom ronin 6-part materials + draped crimson scarf with `char_shading: true` & BC7 fabric maps."""
    manifest["meshes"][cname] = c_glb
    manifest["meshes"][cl_name] = cl_glb
    skin = CHAR_CONFIG["skin_tint"]
    manifest["materials"][f"{cname}#0"] = _mat_entry(
        {}, name="char_skin", tint=skin, roughness_scale=0.54, metallic_scale=0.0, subsurface=0.35, char_shading=True,
    )
    manifest["materials"][f"{cname}#1"] = _mat_entry(
        {}, name="char_face_sdf", tint=skin, roughness_scale=0.50, metallic_scale=0.0, subsurface=0.35,
        face_sdf=True, face_slot=0, char_shading=True,
    )
    manifest["materials"][f"{cname}#2"] = _mat_entry(
        {}, name="char_hair", tint=CHAR_CONFIG["hair_tint"], roughness_scale=0.40, metallic_scale=0.0,
        subsurface=0.10, char_shading=True,
    )
    manifest["materials"][f"{cname}#3"] = _mat_entry(
        fabrics["tunic_hakama"], name="char_tunic_hakama", tint=CHAR_CONFIG["tunic_hakama_tint"],
        roughness_scale=1.0, metallic_scale=0.0, normal_strength=0.85, subsurface=0.10, char_shading=True,
    )
    manifest["materials"][f"{cname}#4"] = _mat_entry(
        fabrics["haori"], name="char_haori", tint=CHAR_CONFIG["haori_tint"],
        roughness_scale=1.0, metallic_scale=0.0, normal_strength=0.90, subsurface=0.16, char_shading=True,
    )
    manifest["materials"][f"{cname}#5"] = _mat_entry(
        fabrics["obi"], name="char_obi", tint=CHAR_CONFIG["obi_tint"],
        roughness_scale=1.0, metallic_scale=0.0, normal_strength=0.80, subsurface=0.12, char_shading=True,
    )
    manifest["materials"][cname] = manifest["materials"][f"{cname}#0"]

    manifest["materials"][f"{cl_name}#0"] = _mat_entry(
        fabrics["scarf"], name="ronin_scarf", tint=CHAR_CONFIG["scarf_tint"],
        roughness_scale=1.0, metallic_scale=0.0, normal_strength=0.85, subsurface=0.44, char_shading=True,
    )
    manifest["materials"][cl_name] = manifest["materials"][f"{cl_name}#0"]


def _make_shot(shot_id: str, cam_pos, cam_tgt, focal_mm: float, f_stop: float,
               base_lighting: dict, draws: list[dict], extra_lights: list[dict] | None = None,
               face_emotions: list[dict] | None = None) -> dict:
    lig = copy.deepcopy(base_lighting)
    if extra_lights:
        lig["point_lights"] = list(lig.get("point_lights") or []) + list(extra_lights)
    dist = float(np.linalg.norm(np.array(cam_tgt) - np.array(cam_pos)))
    fov = _cam_fov_from_mm(focal_mm)
    cam = {
        "keys": [
            {"t": 0.0, "pos": [round(float(x), 3) for x in cam_pos],
             "target": [round(float(x), 3) for x in cam_tgt], "fov": fov, "focal_mm": focal_mm},
            {"t": 1.0, "pos": [round(float(x), 3) for x in cam_pos],
             "target": [round(float(x), 3) for x in cam_tgt], "fov": fov, "focal_mm": focal_mm},
        ],
        "shake": 0.0, "seed": 42,
        "focal_mm": focal_mm, "f_stop": f_stop, "focal_distance": round(dist, 3), "dutch_deg": 0.0,
    }
    sh = {
        "id": shot_id, "start_frame": 0, "frame_count": 1, "duration": 1.0 / 24.0,
        "sim_time_scale": 1.0, "sim_prewarm": 0.0, "cam_clearance": 0.0, "sim_ramps": [],
        "subframes": 8, "shutter_angle": 180.0, "sun_jitter_deg": 0.53,
        "focal_mm": focal_mm, "f_stop": f_stop, "focal_distance": round(dist, 3), "dutch_deg": 0.0,
        "spring_shake_gain": 0.0, "ocean_roll_deg": 0.0,
        "camera": cam, "lighting": lig, "draws": draws,
        "destructibles": [], "fracture_impacts": [], "deformations": [],
        "ocean": {"enabled": False}, "debris": {"enabled": False}, "volumes": [],
        "motion_blur": {"enabled": False, "strength": 0.0, "samples": 1},
    }
    if face_emotions:
        sh["face_emotions"] = face_emotions
    return sh


def stage_phase2(root: Path, log=print) -> dict:
    """Bake & stage all Phase 2 assets + 7 still-preview manifests under output/film_01/02_assets/."""
    root = Path(root).resolve()
    lookdev_dir = root / "output" / "film_01" / "01_lookdev"
    out_assets = root / "output" / "film_01" / "02_assets"
    man_dir = out_assets / "manifests"
    cache_dir = root / "assets" / "cache"
    man_dir.mkdir(parents=True, exist_ok=True)

    assets = AssetManager(root, log)
    assets.engine = engine_binary_path(root / "engine_core" / "build") or (root / "engine_core" / "build" / "engine_core")
    assets.shader_dir = root / "engine_core" / "build" / "shaders"

    look = resolve_look(root, "crimson_autumn", {"render_style": "tsushima", "biome": "crimson_autumn"})
    bg_matte_ktx = assets.bg_matte(lookdev_dir / "bg_matte_far.png")
    log(f"[phase2] bg_matte BC7 KTX2 -> {bg_matte_ktx}")

    base = _build_base_tsushima_env(root, out_assets, assets, look, bg_matte_ktx)
    base_draws = base.pop("_base_draws")
    base_lighting = base.pop("_base_lighting")
    wind_cfg = base["wind"]

    # Hero placement resting solidly on the sunlit shrine path crown facing +Z toward camera (waraji soles flush on terrain!)
    cx, cz = 0.55, -13.20
    cy, _ = tsushima_terrain_field(cx, cz)
    char_pos = np.array([cx, float(cy) - 0.004, cz], float)
    char_xf = trs(char_pos, yaw=0.05, scale=1.0)

    # Dedicated Film-01 heightmap with clean ~2.6m shrine-path grass clearing around hero + camera corridor
    # (env_wide keeps the full untouched Tsushima meadow heightmap!).
    char_hmap = _write_cleared_heightmap(cache_dir / "film01_char_clear.hmap",
                                         clear_xz=(cx, cz), cam_xz=(cx + 0.55, cz + 5.2), clear_radius=2.55)
    char_hmap_rel = _rel(Path(char_hmap["path"]), root)

    # Bake 4 pose caches (calm/hero, dread, resolve, sorrow) + draped crimson scarf cloth caches!
    bakes: dict[str, dict] = {}
    for pname, pose_key in [("calm", "calm"), ("dread", "dread_recoil"),
                            ("resolve", "brace_against_wind"), ("sorrow", "sorrow")]:
        cname = "film01_char" if pname == "calm" else f"film01_char_{pname}"
        clname = "film01_cloth" if pname == "calm" else f"film01_cloth_{pname}"
        cmeta = bake_custom_ronin(
            cache_dir, frame_count=2, fps=24.0,
            poses=[{"frame": 0, "pose": pose_key, "ease": "hermite"},
                   {"frame": 2, "pose": pose_key, "ease": "hermite"}],
            wind_cfg=wind_cfg, world_pos=tuple(float(v) for v in char_pos), name=cname,
        )
        clmeta = bake_ronin_scarf(
            cache_dir, Path(cmeta["colliders"]), wind_cfg=wind_cfg,
            scarf_length=float(CHAR_CONFIG["scarf_length"]), backend="auto", name=clname,
        )
        # Strict VCAC == GLB vertex-count parity assertions
        assert read_vcache_header(Path(cmeta["vcache"]))["vertex_count"] == glb_total_vertices(Path(cmeta["glb"]))
        assert read_vcache_header(Path(clmeta["vcache"]))["vertex_count"] == glb_total_vertices(Path(clmeta["glb"]))
        bakes[pname] = {"char": cmeta, "cloth": clmeta, "cname": cname, "clname": clname}
        log(f"[phase2] {pname:7s} ronin={cmeta['vertex_count']}v ({cmeta['triangles']}t) | "
            f"scarf={clmeta['vertex_count']}v ({clmeta['triangles']}t) VCAC==GLB OK")

    # Bake multi-scale curvature + CIE L* fold-creased ronin fabric BC7 KTX2 textures using actual 3D meshes!
    fabrics = assets.ronin_fabric_materials(
        lookdev_dir / "tex_fabric_painterly.png",
        ronin_glb=bakes["calm"]["char"]["glb"],
        scarf_glb=bakes["calm"]["cloth"]["glb"],
    )
    log(f"[phase2] ronin fabrics BC7 KTX2 -> haori={fabrics['haori']['albedo']}, scarf={fabrics['scarf']['albedo']}")
    for fk, fst in (fabrics.get("paint_stats") or {}).items():
        log(f"[phase2] PAINTSTATS {fk:13s}: L* p50={fst['L_p50']:5.1f} | crease={fst['crease_delta_pct']:+6.1f}% | rim={fst['rim_delta_pct']:+5.1f}%")

    # Warm golden-hour sunset reflector fill so hero face & woven indigo linen read with lush cinematic depth
    portrait_fill = [
        {"pos": [round(float(char_pos[0] - 2.0), 3), round(float(char_pos[1] + 2.05), 3), round(float(char_pos[2] + 2.8), 3)],
         "color": [1.0, 0.78, 0.56], "intensity": 28.0, "radius": 16.0, "flicker": 0.0, "start_time": 0.0, "beacon": False},
        {"pos": [round(float(char_pos[0] + 2.2), 3), round(float(char_pos[1] + 1.55), 3), round(float(char_pos[2] + 2.0), 3)],
         "color": [0.58, 0.70, 0.92], "intensity": 8.0, "radius": 14.0, "flicker": 0.0, "start_time": 0.0, "beacon": False},
    ]

    written_manifests: dict[str, str] = {}

    def _emit(key: str, w: int, h: int, m: dict):
        m["width"], m["height"] = w, h
        m["frames_dir"] = _rel(out_assets / "raw" / key, root)
        p = man_dir / f"{key}.json"
        p.write_text(json.dumps(m, indent=2), encoding="utf-8")
        written_manifests[key] = _rel(p, root)

    # 1. env_wide.json (1280x720 — matches env_lookdev.png: spline maple left, Torii right, god rays, pampas, bg_matte_far!)
    m_env = copy.deepcopy(base)
    c_env_y, _ = tsushima_terrain_field(-0.4, -3.5)
    t_env_y, _ = tsushima_terrain_field(-0.1, -25.0)
    m_env["shots"] = [_make_shot(
        "env_wide", [-0.4, float(c_env_y) + 1.52, -3.5], [-0.1, float(t_env_y) + 4.15, -25.0],
        focal_mm=32.0, f_stop=2.8, base_lighting=base_lighting, draws=copy.deepcopy(base_draws),
    )]
    _emit("env_wide", 1280, 720, m_env)

    # Helper to inject a baked ronin + scarf into a manifest (with clean grass-free shrine path pocket!)
    def _with_ronin(pose_name: str, emo_name: str):
        m = copy.deepcopy(base)
        m["terrain_heightmap"]["path"] = char_hmap_rel
        b = bakes[pose_name]
        _add_ronin_materials(m, fabrics, b["cname"], b["clname"], _rel(b["char"]["glb"], root), _rel(b["cloth"]["glb"], root))
        draws = copy.deepcopy(base_draws) + [
            {"mesh": b["cname"], "material": b["cname"], "instances": [char_xf],
             "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9, "vcache": _rel(b["char"]["vcache"], root)},
            {"mesh": b["clname"], "material": b["clname"], "instances": [char_xf],
             "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9, "vcache": _rel(b["cloth"]["vcache"], root)},
        ]
        return m, draws, _single_emotion_track(emo_name)

    # 2a. char_front.json (640x720 -> left half of 1280x720 char_closeup_front_34.png)
    #     Frames head through lower haori/obi/upper hakama cleanly with zero foreground grass clutter!
    face_c = char_pos + np.array([0.0, 1.46, 0.05])
    m_cf, d_cf, e_cf = _with_ronin("calm", "calm")
    m_cf["shots"] = [_make_shot(
        "char_front", face_c + [0.06, -0.02, 2.38], face_c + [0.0, -0.05, 0.0],
        focal_mm=50.0, f_stop=2.4, base_lighting=base_lighting, draws=d_cf,
        extra_lights=portrait_fill, face_emotions=e_cf,
    )]
    _emit("char_front", 640, 720, m_cf)

    # 2b. char_34.json (640x720 -> right half of 1280x720 char_closeup_front_34.png: 3/4 front-right turnaround!)
    az34 = math.radians(34.0)
    m_c34, d_c34, e_c34 = _with_ronin("calm", "calm")
    m_c34["shots"] = [_make_shot(
        "char_34", face_c + [math.sin(az34) * 2.40, -0.02, math.cos(az34) * 2.40], face_c + [0.02, -0.05, 0.0],
        focal_mm=50.0, f_stop=2.4, base_lighting=base_lighting, draws=d_c34,
        extra_lights=portrait_fill, face_emotions=e_c34,
    )]
    _emit("char_34", 640, 720, m_c34)

    # 3a-d. 4 tight face/bust emotion stills (640x360 each -> 1280x720 2x2 char_emotions_2x2.png!)
    bust_c = char_pos + np.array([0.0, 1.582, 0.08])
    for ename in ("calm", "dread", "resolve", "sorrow"):
        m_e, d_e, e_e = _with_ronin(ename, ename)
        m_e["shots"] = [_make_shot(
            f"char_{ename}", bust_c + [0.05, -0.015, 1.15], bust_c + [0.0, -0.015, 0.0],
            focal_mm=65.0, f_stop=2.2, base_lighting=base_lighting, draws=d_e,
            extra_lights=portrait_fill, face_emotions=e_e,
        )]
        _emit(f"char_{ename}", 640, 360, m_e)

    # 4. char_in_env.json (1280x720 — hero ronin standing cleanly in shrine-path clearing with FULL arching
    #    spline maple canopy left + FULL Torii crossbeams right + god rays + flanking pampas + bg_matte_far!)
    m_ie, d_ie, e_ie = _with_ronin("calm", "calm")
    cam_ie_pos = char_pos + np.array([0.45, 1.24, 5.15])
    # Aim slightly upward across hero chest toward Torii/maple threshold while focusing exact plane on hero!
    hero_env_tgt = char_pos + np.array([-0.22, 1.88, 0.0])
    hero_focus_d = float(np.linalg.norm((char_pos + np.array([0.0, 1.48, 0.0])) - cam_ie_pos))
    sh_ie = _make_shot(
        "char_in_env", cam_ie_pos, hero_env_tgt,
        focal_mm=30.0, f_stop=2.2, base_lighting=base_lighting, draws=d_ie,
        extra_lights=portrait_fill, face_emotions=e_ie,
    )
    sh_ie["focal_distance"] = round(hero_focus_d, 3)
    sh_ie["camera"]["focal_distance"] = round(hero_focus_d, 3)
    m_ie["shots"] = [sh_ie]
    _emit("char_in_env", 1280, 720, m_ie)

    assets.save()
    summary = {
        "bg_matte_ktx2": bg_matte_ktx,
        "fabrics": fabrics,
        "spline_maple_glb": base["meshes"]["maple"],
        "bakes": {k: {"char_verts": v["char"]["vertex_count"], "char_tris": v["char"]["triangles"],
                      "cloth_verts": v["cloth"]["vertex_count"], "cloth_tris": v["cloth"]["triangles"],
                      "char_vcache": _rel(v["char"]["vcache"], root),
                      "cloth_vcache": _rel(v["cloth"]["vcache"], root)} for k, v in bakes.items()},
        "manifests": written_manifests,
    }
    (out_assets / "phase2_manifest_index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def stitch_phase2_stills(root: Path) -> dict:
    """Stitch rendered Phase 2 raw frames cleanly into the 4 Gate 2 preview PNGs (ZERO text/watermarks!)."""
    root = Path(root).resolve()
    out_assets = root / "output" / "film_01" / "02_assets"
    raw = out_assets / "raw"

    def _load(key: str) -> Image.Image:
        p = raw / key / "frame_00000.png"
        if not p.exists():
            raise FileNotFoundError(f"Missing rendered still: {p}")
        return Image.open(p).convert("RGB")

    # 1. env_wide.png
    env_p = out_assets / "env_wide.png"
    _load("env_wide").save(env_p)

    # 2. char_closeup_front_34.png (clean side-by-side Front | 3/4, 2px dark hairline divider, 0 text)
    f_img, t34_img = _load("char_front"), _load("char_34")
    w, h = f_img.size
    sbs = Image.new("RGB", (w * 2, h), (18, 20, 26))
    sbs.paste(f_img, (0, 0))
    sbs.paste(t34_img, (w, 0))
    c34_p = out_assets / "char_closeup_front_34.png"
    sbs.save(c34_p)

    # 3. char_emotions_2x2.png (top-left Calm, top-right Dread, bottom-left Resolve, bottom-right Sorrow, 0 text)
    imgs = [_load(f"char_{k}") for k in ("calm", "dread", "resolve", "sorrow")]
    ew, eh = imgs[0].size
    grid = Image.new("RGB", (ew * 2, eh * 2), (18, 20, 26))
    grid.paste(imgs[0], (0, 0))
    grid.paste(imgs[1], (ew, 0))
    grid.paste(imgs[2], (0, eh))
    grid.paste(imgs[3], (ew, eh))
    emo_p = out_assets / "char_emotions_2x2.png"
    grid.save(emo_p)

    # 4. char_in_env.png
    ie_p = out_assets / "char_in_env.png"
    _load("char_in_env").save(ie_p)

    return {
        "env_wide": str(env_p),
        "char_closeup_front_34": str(c34_p),
        "char_emotions_2x2": str(emo_p),
        "char_in_env": str(ie_p),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Stage Film 01 Phase 2 assets & 4 still-preview manifests")
    ap.add_argument("--root", default=".")
    ap.add_argument("--stitch", action="store_true", help="Stitch rendered raw frames into the 4 Gate 2 PNGs")
    args = ap.parse_args()
    if args.stitch:
        print(json.dumps(stitch_phase2_stills(Path(args.root)), indent=2))
    else:
        print(json.dumps(stage_phase2(Path(args.root)), indent=2))
