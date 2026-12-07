"""Film 01 Phase 3 — Storyboard Generator, 10-Shot Keyframe Manifest Stager & Contact-Sheet Assembler.

Film 01: *Threshold of the Crimson Wind*
Format: 10 shots | exact 1,440 frames (60.000 s @ 24 FPS) | `render_style: tsushima` | `biome: crimson_autumn`

Reads `orchestrator/director_kb.json`, writes machine-readable:
  - `output/film_01/03_storyboard/storyboard.json`
  - `output/film_01/03_storyboard/manifests/shot_01.json` .. `shot_10.json` (1280x720 fast 2-subframe previews)

After `engine_core.exe` renders frame 0 of each manifest, run `--stitch` to produce:
  - Clean zero-text individual stills: `output/film_01/03_storyboard/shot_01.png` .. `shot_10.png`
  - Labeled 2x5 review sheet:          `output/film_01/03_storyboard/storyboard_contact_sheet.png`

STOP AT GATE 3 — no Phase 4 video rendering happens here!
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .asset_pipeline.manager import AssetManager
from .asset_pipeline.meshes import tsushima_terrain_field
from .char_rig import glb_total_vertices, read_vcache_header
from .custom_char import CHAR_CONFIG, bake_custom_ronin
from .emotions import get_preset
from .look_presets import resolve_look
from .nedo_cloth_baker import bake_ronin_scarf
from .scene_builder import trs
from .stage_film01_phase2 import (
    _add_ronin_materials,
    _build_base_tsushima_env,
    _cam_fov_from_mm,
    _rel,
    _write_cleared_heightmap,
)

FPS = 24
TOTAL_FRAMES = 1440


def _emotion_curve_dict(keyframes: list[tuple[float, str, dict | None]]) -> list[dict]:
    """Build timestamped SDF face emotion curve entries from `(t_rel_sec, preset_name, overrides)`."""
    keys = []
    for t_rel, preset, overrides in keyframes:
        st = get_preset(preset)
        d = st.to_dict(round(float(t_rel), 3))
        if overrides:
            d.update(overrides)
        keys.append(d)
    return keys


def _ground_pt(x: float, z: float, dy: float = 0.0) -> list[float]:
    hy, _ = tsushima_terrain_field(x, z)
    return [round(float(x), 3), round(float(hy) + float(dy), 3), round(float(z), 3)]


def build_film01_storyboard(root: Path) -> dict:
    """Construct the complete 10-shot, 1,440-frame (60.0s @ 24 FPS) Film 01 storyboard spec."""
    kb_path = root / "orchestrator" / "director_kb.json"
    kb = json.loads(kb_path.read_text(encoding="utf-8"))
    presets = kb["camera_presets"]

    # World anchors matching Phase 2 `env_wide` & `char_in_env`
    # Spline maple LEFT: (-3.8, my, -25.4) | Vermilion Torii RIGHT: (+3.6, ty, -24.8)
    hx, hz = 1.40, -18.50     # Hero threshold halt point on sunlit shrine footpath
    hy, _ = tsushima_terrain_field(hx, hz)
    hy = float(hy) - 0.004

    w_x0, w_z0 = -2.20, -12.00  # S02 walking start
    w_x1, w_z1 =  0.80, -16.60  # S02 walking end
    w_xm, w_zm = -0.70, -14.30  # S02 keyframe mid-stride position
    w_ym = float(tsushima_terrain_field(w_xm, w_zm)[0]) - 0.004
    walk_yaw = round(math.atan2(w_x1 - w_x0, w_z1 - w_z0), 4)  # faces diagonal toward Torii!

    def _cam_block(preset_name: str, focal_mm: float, f_stop: float, dutch_deg: float,
                   start_pos: list[float], start_tgt: list[float],
                   end_pos: list[float], end_tgt: list[float],
                   key_pos: list[float], key_tgt: list[float],
                   focal_distance: float | None = None,
                   handheld_shake: float | None = None,
                   impact_shake: float = 0.0,
                   move_override: str | None = None) -> dict:
        pr = presets[preset_name]
        fd = focal_distance if focal_distance is not None else float(
            np.linalg.norm(np.array(key_tgt) - np.array(key_pos))
        )
        return {
            "preset": preset_name,
            "move": move_override or pr["move"],
            "focal_length_mm": float(focal_mm),
            "fov_deg": _cam_fov_from_mm(focal_mm),
            "aperture_fstop": float(f_stop),
            "focal_distance": round(float(fd), 3),
            "dutch_deg": float(dutch_deg),
            "handheld_shake": float(pr["shake"] if handheld_shake is None else handheld_shake),
            "spring_shake_gain": float(pr.get("spring_shake_gain", 1.0)),
            "impact_shake": float(impact_shake),
            "start": {"pos": [round(float(v), 3) for v in start_pos],
                      "target": [round(float(v), 3) for v in start_tgt]},
            "end":   {"pos": [round(float(v), 3) for v in end_pos],
                      "target": [round(float(v), 3) for v in end_tgt]},
            "keyframe": {"pos": [round(float(v), 3) for v in key_pos],
                         "target": [round(float(v), 3) for v in key_tgt]},
        }

    shots: list[dict] = [
        # ---- S01 (0-167, 7.0s): Wide establishing glide over sunlit pampas toward Torii & spline maple
        {
            "shot_id": "S01",
            "title": "Establishing Meadow Glide",
            "emotion_label": "Awe / Calm",
            "start_frame": 0,
            "end_frame": 167,
            "duration_sec": 7.0,
            "camera": _cam_block(
                "low_wide_orbit_18", focal_mm=24.0, f_stop=3.2, dutch_deg=0.0,
                start_pos=_ground_pt(-3.2, -2.0, 1.50), start_tgt=_ground_pt(-0.2, -25.0, 4.35),
                end_pos=_ground_pt(1.6, -5.6, 1.85),    end_tgt=_ground_pt(-0.1, -25.0, 4.20),
                key_pos=_ground_pt(-0.8, -3.6, 1.62),   key_tgt=_ground_pt(-0.15, -25.0, 4.25),
                handheld_shake=0.06,
            ),
            "character": {
                "visible": False,
                "pose_keyframes": [],
                "root_path": [],
                "face_emotion_curve": [],
                "bake_key": None,
            },
            "environment": {
                "wind_speed": 8.5,
                "gust_strength": 1.25,
                "leaf_density": 12000,
                "god_ray_angle": 11.5,
                "sun_dir": [0.04, 0.20, -0.979],
                "heightmap_mode": "full_meadow",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "ambient_wind", "intensity": 0.55, "note": "Broad hillside golden-hour breeze"},
                {"t_sec": 1.4, "type": "rustling_grass", "intensity": 0.65, "note": "Backlit silver pampas wave swell"},
                {"t_sec": 4.8, "type": "distant_chime", "intensity": 0.28, "note": "Faint wooden shrine bell in the distance"},
            ],
        },
        # ---- S02 (168-311, 6.0s): Lateral track as upgraded SDF ronin enters walking mid-stride
        {
            "shot_id": "S02",
            "title": "Footpath Approach Track",
            "emotion_label": "Calm",
            "start_frame": 168,
            "end_frame": 311,
            "duration_sec": 6.0,
            "camera": _cam_block(
                "track_40", focal_mm=40.0, f_stop=2.4, dutch_deg=0.0,
                start_pos=[w_x0 + 3.55, w_ym + 1.32, w_z0 - 1.15], start_tgt=[w_x0, w_ym + 1.18, w_z0],
                end_pos=[w_x1 + 3.45, w_ym + 1.38, w_z1 - 1.10],   end_tgt=[w_x1, w_ym + 1.22, w_z1],
                key_pos=[w_xm + 3.40, w_ym + 1.34, w_zm - 1.20],   key_tgt=[w_xm - 0.10, w_ym + 1.18, w_zm - 0.25],
                focal_distance=3.62, handheld_shake=0.12,
            ),
            "character": {
                "visible": True,
                "pose_keyframes": [
                    {"t_sec": 0.0, "pose": "walk", "ease": "auto"},
                    {"t_sec": 3.0, "pose": "walk", "ease": "auto"},
                    {"t_sec": 6.0, "pose": "calm", "ease": "ease"},
                ],
                "root_path": [
                    {"t_sec": 0.0, "pos": _ground_pt(w_x0, w_z0, -0.004), "yaw_rad": walk_yaw},
                    {"t_sec": 3.0, "pos": [round(w_xm, 3), round(w_ym, 3), round(w_zm, 3)], "yaw_rad": walk_yaw},
                    {"t_sec": 6.0, "pos": _ground_pt(w_x1, w_z1, -0.004), "yaw_rad": walk_yaw},
                ],
                "key_pos": [round(w_xm, 3), round(w_ym, 3), round(w_zm, 3)],
                "key_yaw": round(math.radians(48.0), 4),  # crisp front-3/4 stride visible to right-side tracking camera!
                "face_emotion_curve": _emotion_curve_dict([
                    (0.0, "calm", None),
                    (6.0, "calm", None),
                ]),
                "bake_key": "sb_walk",
            },
            "environment": {
                "wind_speed": 9.2,
                "gust_strength": 1.35,
                "leaf_density": 12000,
                "god_ray_angle": 11.5,
                "sun_dir": [0.04, 0.20, -0.979],
                "heightmap_mode": "walk_path",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "ambient_wind", "intensity": 0.55, "note": "Steady autumn hillside wind"},
                {"t_sec": 0.4, "type": "footsteps", "intensity": 0.50, "note": "Straw waraji on mossy footpath (rhythmic 1.1s cadence)"},
                {"t_sec": 1.2, "type": "rustling_grass", "intensity": 0.72, "note": "Haori brushing through pampas plumes"},
                {"t_sec": 2.8, "type": "cloth_flutter", "intensity": 0.48, "note": "Crimson scarf trailing softly in breeze"},
            ],
        },
        # ---- S03 (312-431, 5.0s): Grounded medium at Torii steps; traveler halts beneath maple & Torii
        {
            "shot_id": "S03",
            "title": "Halt at Torii Threshold",
            "emotion_label": "Calm -> Curiosity",
            "start_frame": 312,
            "end_frame": 431,
            "duration_sec": 5.0,
            "camera": _cam_block(
                "static_mid_35", focal_mm=35.0, f_stop=2.8, dutch_deg=0.0,
                start_pos=[hx - 0.55, hy + 1.26, hz + 4.55], start_tgt=[hx - 0.35, hy + 1.66, hz - 0.40],
                end_pos=[hx - 0.45, hy + 1.30, hz + 4.35],   end_tgt=[hx - 0.30, hy + 1.68, hz - 0.40],
                key_pos=[hx - 0.50, hy + 1.28, hz + 4.45],   key_tgt=[hx - 0.32, hy + 1.68, hz - 0.40],
                focal_distance=4.48, handheld_shake=0.04,
            ),
            "character": {
                "visible": True,
                "pose_keyframes": [
                    {"t_sec": 0.0, "pose": "calm", "ease": "ease"},
                    {"t_sec": 3.4, "pose": "curiosity", "ease": "hermite"},
                    {"t_sec": 5.0, "pose": "curiosity", "ease": "ease"},
                ],
                "root_path": [
                    {"t_sec": 0.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": -0.22},
                    {"t_sec": 5.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": -0.22},
                ],
                "key_pos": [round(hx, 3), round(hy, 3), round(hz, 3)],
                "key_yaw": -0.22,
                "face_emotion_curve": _emotion_curve_dict([
                    (0.0, "calm", None),
                    (2.8, "calm", {"brow_height": 0.18}),
                    (4.5, "awe", {"brow_height": 0.32, "gaze_x": -0.18, "mouth_open": 0.06}),
                ]),
                "bake_key": "sb_calm",
            },
            "environment": {
                "wind_speed": 8.2,
                "gust_strength": 1.15,
                "leaf_density": 11000,
                "god_ray_angle": 11.2,
                "sun_dir": [0.04, 0.20, -0.979],
                "heightmap_mode": "shrine_clear",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "footsteps", "intensity": 0.45, "note": "Final two steps halting on stone-moss threshold"},
                {"t_sec": 1.8, "type": "wood_creak", "intensity": 0.35, "note": "Weathered Torii timber settles in light wind"},
                {"t_sec": 3.2, "type": "cloth_flutter", "intensity": 0.32, "note": "Scarf eases down as wind begins to drop"},
            ],
        },
        # ---- S04 (432-551, 5.0s): Intimate 3/4 portrait push-in; eerie stillness, single leaf bokeh
        {
            "shot_id": "S04",
            "title": "Stillness Portrait Push-In",
            "emotion_label": "Curiosity",
            "start_frame": 432,
            "end_frame": 551,
            "duration_sec": 5.0,
            "camera": _cam_block(
                "push_in_50", focal_mm=50.0, f_stop=2.0, dutch_deg=0.0,
                start_pos=[hx + 1.02, hy + 1.56, hz + 2.18], start_tgt=[hx + 0.02, hy + 1.50, hz + 0.04],
                end_pos=[hx + 0.72, hy + 1.57, hz + 1.52],   end_tgt=[hx + 0.02, hy + 1.53, hz + 0.04],
                key_pos=[hx + 0.84, hy + 1.56, hz + 1.78],   key_tgt=[hx + 0.02, hy + 1.52, hz + 0.04],
                focal_distance=1.94, handheld_shake=0.04,
            ),
            "character": {
                "visible": True,
                "pose_keyframes": [
                    {"t_sec": 0.0, "pose": "curiosity", "ease": "hermite"},
                    {"t_sec": 5.0, "pose": "curiosity", "ease": "ease"},
                ],
                "root_path": [
                    {"t_sec": 0.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": 0.06},
                    {"t_sec": 5.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": 0.06},
                ],
                "key_pos": [round(hx, 3), round(hy, 3), round(hz, 3)],
                "key_yaw": 0.06,
                "face_emotion_curve": _emotion_curve_dict([
                    (0.0, "awe", {"brow_height": 0.35, "brow_tilt": 0.14, "gaze_x": 0.18, "mouth_open": 0.04}),
                    (2.4, "awe", {"brow_height": 0.42, "brow_tilt": 0.18, "gaze_x": -0.24, "mouth_open": 0.05}),
                    (5.0, "awe", {"brow_height": 0.38, "brow_tilt": 0.10, "gaze_x": -0.28, "mouth_open": 0.06}),
                ]),
                "bake_key": "sb_still",
            },
            "environment": {
                "wind_speed": 1.6,
                "gust_strength": 0.20,
                "leaf_density": 2200,
                "god_ray_angle": 10.6,
                "sun_dir": [0.04, 0.19, -0.981],
                "heightmap_mode": "shrine_clear",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "silence_drop", "intensity": 0.85, "note": "Wind collapses abruptly into uncanny quiet"},
                {"t_sec": 2.2, "type": "breath", "intensity": 0.30, "note": "Quiet attentive inhale as single leaf drifts past"},
                {"t_sec": 4.1, "type": "distant_chime", "intensity": 0.22, "note": "Single low harmonic bell tone"},
            ],
        },
        # ---- S05 (552-695, 6.0s): Low Dutch push past towering Torii pillars toward gnarled maple trunk
        {
            "shot_id": "S05",
            "title": "Looming Torii & Maple Dutch Push",
            "emotion_label": "Tension",
            "start_frame": 552,
            "end_frame": 695,
            "duration_sec": 6.0,
            "camera": _cam_block(
                "low_dutch_push_28", focal_mm=28.0, f_stop=2.4, dutch_deg=4.5,
                start_pos=_ground_pt(4.8, -14.8, 1.50), start_tgt=_ground_pt(-1.0, -25.0, 4.45),
                end_pos=_ground_pt(2.2, -19.2, 1.64),   end_tgt=_ground_pt(-1.6, -25.2, 4.75),
                key_pos=_ground_pt(3.6, -16.8, 1.56),   key_tgt=_ground_pt(-1.2, -25.0, 4.55),
                focal_distance=10.20, handheld_shake=0.18,
            ),
            "character": {
                "visible": False,
                "pose_keyframes": [],
                "root_path": [],
                "face_emotion_curve": [],
                "bake_key": None,
            },
            "environment": {
                "wind_speed": 6.8,
                "gust_strength": 1.15,
                "leaf_density": 13500,
                "god_ray_angle": 9.8,
                "sun_dir": [0.06, 0.17, -0.984],
                "heightmap_mode": "s05_clear",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "low_rumble", "intensity": 0.45, "note": "Sub-audible pressure drop building across ridge"},
                {"t_sec": 1.8, "type": "wood_creak", "intensity": 0.65, "note": "Heavy gnarled maple boughs groan overhead"},
                {"t_sec": 3.8, "type": "rustling_grass", "intensity": 0.62, "note": "Eddying dry leaves whirl around Torii base"},
            ],
        },
        # ---- S06 (696-839, 6.0s): Tight 85mm telephoto eyes close-up; shrinking pupils & dread brow shadow
        {
            "shot_id": "S06",
            "title": "Telephoto Dread Eyes Close-Up",
            "emotion_label": "Dread",
            "start_frame": 696,
            "end_frame": 839,
            "duration_sec": 6.0,
            "camera": _cam_block(
                "tele_push_85", focal_mm=85.0, f_stop=1.8, dutch_deg=0.0,
                start_pos=[hx + 0.08, hy + 1.59, hz + 1.62], start_tgt=[hx + 0.01, hy + 1.58, hz + 0.06],
                end_pos=[hx + 0.05, hy + 1.60, hz + 1.18],   end_tgt=[hx + 0.01, hy + 1.59, hz + 0.06],
                key_pos=[hx + 0.06, hy + 1.595, hz + 1.34],  key_tgt=[hx + 0.01, hy + 1.585, hz + 0.06],
                focal_distance=1.28, handheld_shake=0.14,
            ),
            "character": {
                "visible": True,
                "pose_keyframes": [
                    {"t_sec": 0.0, "pose": "curiosity", "ease": "hermite"},
                    {"t_sec": 2.5, "pose": "dread_recoil", "ease": "hermite"},
                    {"t_sec": 6.0, "pose": "dread_recoil", "ease": "ease"},
                ],
                "root_path": [
                    {"t_sec": 0.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": 0.04},
                    {"t_sec": 6.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": 0.04},
                ],
                "key_pos": [round(hx, 3), round(hy, 3), round(hz, 3)],
                "key_yaw": 0.04,
                "face_emotion_curve": _emotion_curve_dict([
                    (0.0, "dread", {"pupil_scale": 0.62, "brow_shadow": 0.45, "micro_tremor": 0.25}),
                    (3.0, "dread", {"pupil_scale": 0.45, "brow_shadow": 0.82, "micro_tremor": 0.72}),
                    (6.0, "dread", {"pupil_scale": 0.42, "brow_shadow": 0.90, "micro_tremor": 0.85}),
                ]),
                "bake_key": "sb_dread",
            },
            "environment": {
                "wind_speed": 11.5,
                "gust_strength": 1.65,
                "leaf_density": 13000,
                "god_ray_angle": 9.5,
                "sun_dir": [0.05, 0.17, -0.984],
                "heightmap_mode": "shrine_clear",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "heartbeat_low", "intensity": 0.55, "note": "Tight pulse under sudden wind hush"},
                {"t_sec": 2.4, "type": "cloth_snap", "intensity": 0.78, "note": "Crimson scarf cracks sharply across shoulder"},
                {"t_sec": 4.5, "type": "gale_approach", "intensity": 0.72, "note": "Distant roaring gust sweeping up valley"},
            ],
        },
        # ---- S07 (840-935, 4.0s): Over-the-shoulder through Torii arch as wall of wind flattens far pampas
        {
            "shot_id": "S07",
            "title": "OTS Through Torii — Approaching Gale",
            "emotion_label": "Dread -> Anticipation",
            "start_frame": 840,
            "end_frame": 935,
            "duration_sec": 4.0,
            "camera": _cam_block(
                "handheld_40_dutch", focal_mm=40.0, f_stop=2.2, dutch_deg=-5.5,
                start_pos=[hx - 0.78, hy + 1.54, hz + 1.82], start_tgt=[2.6, hy + 2.35, -24.8],
                end_pos=[hx - 0.58, hy + 1.58, hz + 1.48],   end_tgt=[2.4, hy + 2.45, -25.2],
                key_pos=[hx - 0.68, hy + 1.56, hz + 1.65],   key_tgt=[2.5, hy + 2.40, -25.0],
                focal_distance=8.40, handheld_shake=0.38, impact_shake=0.45,
            ),
            "character": {
                "visible": True,
                "pose_keyframes": [
                    {"t_sec": 0.0, "pose": "dread_recoil", "ease": "hermite"},
                    {"t_sec": 4.0, "pose": "brace_against_wind", "ease": "hermite"},
                ],
                "root_path": [
                    {"t_sec": 0.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": round(math.pi - 0.14, 4)},
                    {"t_sec": 4.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": round(math.pi - 0.14, 4)},
                ],
                "key_pos": [round(hx, 3), round(hy, 3), round(hz, 3)],
                "key_yaw": round(math.pi - 0.14, 4),  # Facing -Z straight into the Torii arch & oncoming wind!
                "face_emotion_curve": _emotion_curve_dict([
                    (0.0, "dread", None),
                    (4.0, "resolve", None),
                ]),
                "bake_key": "sb_ots",
            },
            "environment": {
                "wind_speed": 15.5,
                "gust_strength": 2.20,
                "leaf_density": 15000,
                "god_ray_angle": 10.5,
                "sun_dir": [0.04, 0.185, -0.982],
                "heightmap_mode": "shrine_clear",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "gale_swell", "intensity": 0.85, "note": "Roaring wind wall sweeps through Torii pillars"},
                {"t_sec": 1.1, "type": "rustling_grass", "intensity": 0.92, "note": "Far valley pampas waves bend flat"},
                {"t_sec": 2.6, "type": "cloth_flutter", "intensity": 0.88, "note": "Scarf & haori snap violently ahead of gust"},
            ],
        },
        # ---- S08 (936-1079, 6.0s): Front-3/4 close-medium; ronin plants brace stance, fierce resolve
        {
            "shot_id": "S08",
            "title": "Braced Stance — Fierce Resolve",
            "emotion_label": "Dread -> Resolve",
            "start_frame": 936,
            "end_frame": 1079,
            "duration_sec": 6.0,
            "camera": _cam_block(
                "push_in_50", focal_mm=50.0, f_stop=2.0, dutch_deg=0.0,
                start_pos=[hx + 1.38, hy + 1.40, hz + 2.38], start_tgt=[hx - 0.04, hy + 1.40, hz + 0.02],
                end_pos=[hx + 1.02, hy + 1.44, hz + 1.78],   end_tgt=[hx - 0.02, hy + 1.46, hz + 0.02],
                key_pos=[hx + 1.16, hy + 1.43, hz + 2.02],   key_tgt=[hx - 0.03, hy + 1.44, hz + 0.02],
                focal_distance=2.31, handheld_shake=0.22, impact_shake=1.25,
            ),
            "character": {
                "visible": True,
                "pose_keyframes": [
                    {"t_sec": 0.0, "pose": "dread_recoil", "ease": "hermite"},
                    {"t_sec": 1.8, "pose": "brace_against_wind", "ease": "auto"},
                    {"t_sec": 6.0, "pose": "brace_against_wind", "ease": "ease"},
                ],
                "root_path": [
                    {"t_sec": 0.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": 0.10},
                    {"t_sec": 6.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": 0.10},
                ],
                "key_pos": [round(hx, 3), round(hy, 3), round(hz, 3)],
                "key_yaw": 0.10,
                "face_emotion_curve": _emotion_curve_dict([
                    (0.0, "dread", {"brow_shadow": 0.72}),
                    (1.6, "resolve", {"brow_tilt": -0.92, "brow_furrow": 0.94, "brow_shadow": 0.18}),
                    (6.0, "resolve", {"brow_tilt": -0.95, "brow_furrow": 0.96, "brow_shadow": 0.12}),
                ]),
                "bake_key": "sb_brace",
            },
            "environment": {
                "wind_speed": 17.8,
                "gust_strength": 2.55,
                "leaf_density": 16000,
                "god_ray_angle": 11.5,
                "sun_dir": [0.04, 0.20, -0.979],
                "heightmap_mode": "shrine_clear",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "gale_impact", "intensity": 1.0, "note": "Full crimson gale strikes the shrine ridge"},
                {"t_sec": 0.6, "type": "footsteps", "intensity": 0.75, "note": "Planting grounded stance firmly into soil"},
                {"t_sec": 1.5, "type": "cloth_flutter", "intensity": 0.95, "note": "Haori & scarf snapping rhythmically in gale"},
            ],
        },
        # ---- S09 (1080-1271, 8.0s): Heroic 180-deg orbit around braced ronin in peak crimson gale!
        {
            "shot_id": "S09",
            "title": "Heroic 180° Gale Orbit Climax",
            "emotion_label": "Resolve Climax",
            "start_frame": 1080,
            "end_frame": 1271,
            "duration_sec": 8.0,
            "camera": _cam_block(
                "orbit_50_pair", focal_mm=50.0, f_stop=2.0, dutch_deg=-2.0,
                start_pos=[hx - 3.20, hy + 1.18, hz + 1.25], start_tgt=[hx + 0.10, hy + 1.38, hz - 0.20],
                end_pos=[hx + 3.25, hy + 1.32, hz - 1.10],   end_tgt=[hx + 0.05, hy + 1.40, hz - 0.10],
                key_pos=[hx - 1.72, hy + 1.16, hz + 3.10],   key_tgt=[hx + 0.25, hy + 1.48, hz - 0.55],
                focal_distance=3.56, handheld_shake=0.28, impact_shake=1.35,
            ),
            "character": {
                "visible": True,
                "pose_keyframes": [
                    {"t_sec": 0.0, "pose": "brace_against_wind", "ease": "hermite"},
                    {"t_sec": 4.0, "pose": "brace_against_wind", "ease": "auto"},
                    {"t_sec": 8.0, "pose": "brace_against_wind", "ease": "ease"},
                ],
                "root_path": [
                    {"t_sec": 0.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": -0.18},
                    {"t_sec": 8.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": -0.18},
                ],
                "key_pos": [round(hx, 3), round(hy, 3), round(hz, 3)],
                "key_yaw": -0.18,
                "face_emotion_curve": _emotion_curve_dict([
                    (0.0, "resolve", None),
                    (8.0, "resolve", None),
                ]),
                "bake_key": "sb_gale",
            },
            "environment": {
                "wind_speed": 21.0,
                "gust_strength": 3.00,
                "leaf_density": 16000,
                "god_ray_angle": 12.0,
                "sun_dir": [0.04, 0.205, -0.978],
                "heightmap_mode": "shrine_clear",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "gale_swell", "intensity": 1.0, "note": "Climax howling crimson-autumn wind symphony"},
                {"t_sec": 1.2, "type": "cloth_flutter", "intensity": 1.0, "note": "Scarf ribbons & haori roaring in 21 m/s gale"},
                {"t_sec": 3.5, "type": "rustling_grass", "intensity": 0.95, "note": "196k pampas waves roaring across ridge"},
                {"t_sec": 6.4, "type": "wood_creak", "intensity": 0.60, "note": "Ancient maple canopy rushing with falling leaves"},
            ],
        },
        # ---- S10 (1272-1439, 7.0s): Epic wide pull-out rising back over wind-swept shrine silhouette
        {
            "shot_id": "S10",
            "title": "Epic Shrine Pull-Out Aftermath",
            "emotion_label": "Resolve / Awe",
            "start_frame": 1272,
            "end_frame": 1439,
            "duration_sec": 7.0,
            "camera": _cam_block(
                "high_wide_pullout_24", focal_mm=24.0, f_stop=4.0, dutch_deg=0.0,
                start_pos=[hx - 0.35, hy + 1.90, hz + 5.20], start_tgt=[0.35, hy + 2.25, -22.5],
                end_pos=_ground_pt(-0.6, -3.4, 4.45),        end_tgt=[0.20, hy + 3.20, -24.5],
                key_pos=_ground_pt(-0.15, -7.2, 3.25),       key_tgt=[0.25, hy + 2.85, -23.5],
                focal_distance=11.65, handheld_shake=0.06,
            ),
            "character": {
                "visible": True,
                "pose_keyframes": [
                    {"t_sec": 0.0, "pose": "brace_against_wind", "ease": "hermite"},
                    {"t_sec": 4.5, "pose": "calm", "ease": "hermite"},
                    {"t_sec": 7.0, "pose": "calm", "ease": "ease"},
                ],
                "root_path": [
                    {"t_sec": 0.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": 0.04},
                    {"t_sec": 7.0, "pos": [round(hx, 3), round(hy, 3), round(hz, 3)], "yaw_rad": 0.04},
                ],
                "key_pos": [round(hx, 3), round(hy, 3), round(hz, 3)],
                "key_yaw": 0.04,
                "face_emotion_curve": _emotion_curve_dict([
                    (0.0, "resolve", None),
                    (7.0, "calm", {"brow_tilt": -0.25}),
                ]),
                "bake_key": "sb_gale",
            },
            "environment": {
                "wind_speed": 16.5,
                "gust_strength": 2.20,
                "leaf_density": 15000,
                "god_ray_angle": 11.8,
                "sun_dir": [0.04, 0.205, -0.978],
                "heightmap_mode": "shrine_clear",
            },
            "sfx": [
                {"t_sec": 0.0, "type": "gale_swell", "intensity": 0.80, "note": "Gale tapers into sweeping cinematic hillside wind"},
                {"t_sec": 3.0, "type": "distant_chime", "intensity": 0.42, "note": "Clear wooden shrine chime rings out over ridge"},
                {"t_sec": 5.5, "type": "ambient_wind", "intensity": 0.45, "note": "Warm fading wind tail to final frame"},
            ],
        },
    ]

    # Strict frame-continuity assertions (0..1439, zero gaps/overlaps, exact 60.000s!)
    expected_start = 0
    for s in shots:
        nf = s["end_frame"] - s["start_frame"] + 1
        assert s["start_frame"] == expected_start, f"{s['shot_id']} start={s['start_frame']} != {expected_start}"
        assert abs(nf / FPS - s["duration_sec"]) < 1e-6, f"{s['shot_id']} frames={nf} != {s['duration_sec']}s"
        expected_start = s["end_frame"] + 1
    assert expected_start == TOTAL_FRAMES, f"Total frames {expected_start} != {TOTAL_FRAMES}"

    return {
        "film_id": "film_01",
        "title": "Threshold of the Crimson Wind",
        "render_style": "tsushima",
        "biome": "crimson_autumn",
        "fps": FPS,
        "total_frames": TOTAL_FRAMES,
        "duration_sec": TOTAL_FRAMES / FPS,
        "director_kb_version": kb.get("version", 2),
        "shots": shots,
    }


def _make_preview_shot(shot: dict, base_lighting: dict, draws: list[dict],
                       extra_lights: list[dict] | None = None,
                       face_emotions: list[dict] | None = None) -> dict:
    lig = copy.deepcopy(base_lighting)
    env = shot["environment"]
    sd = np.array(env["sun_dir"], dtype=float)
    sd /= np.linalg.norm(sd)
    lig["sun_dir"] = [round(float(x), 4) for x in sd]
    if extra_lights:
        lig["point_lights"] = list(lig.get("point_lights") or []) + list(extra_lights)

    c = shot["camera"]
    kp, kt = c["keyframe"]["pos"], c["keyframe"]["target"]
    cam = {
        "keys": [
            {"t": 0.0, "pos": kp, "target": kt, "fov": c["fov_deg"], "focal_mm": c["focal_length_mm"]},
            {"t": 1.0, "pos": kp, "target": kt, "fov": c["fov_deg"], "focal_mm": c["focal_length_mm"]},
        ],
        "shake": 0.0,
        "seed": 42,
        "focal_mm": c["focal_length_mm"],
        "f_stop": c["aperture_fstop"],
        "focal_distance": c["focal_distance"],
        "dutch_deg": c["dutch_deg"],
    }
    sh = {
        "id": shot["shot_id"],
        "start_frame": 0,
        "frame_count": 1,
        "duration": 1.0 / FPS,
        "sim_time_scale": 1.0,
        "sim_prewarm": 0.0,
        "cam_clearance": 0.0,
        "sim_ramps": [],
        "subframes": 2,
        "shutter_angle": 180.0,
        "sun_jitter_deg": 0.53,
        "focal_mm": c["focal_length_mm"],
        "f_stop": c["aperture_fstop"],
        "focal_distance": c["focal_distance"],
        "dutch_deg": c["dutch_deg"],
        "spring_shake_gain": 0.0,
        "ocean_roll_deg": 0.0,
        "camera": cam,
        "lighting": lig,
        "draws": draws,
        "destructibles": [],
        "fracture_impacts": [],
        "deformations": [],
        "ocean": {"enabled": False},
        "debris": {"enabled": False},
        "volumes": [],
        "motion_blur": {"enabled": False, "strength": 0.0, "samples": 1},
    }
    if face_emotions:
        sh["face_emotions"] = face_emotions
    return sh


def stage_film01_storyboard(root: Path, log=print) -> dict:
    """Write `storyboard.json` + bake lightweight pose/wind caches + stage `shot_01..10.json` manifests."""
    root = Path(root).resolve()
    lookdev_dir = root / "output" / "film_01" / "01_lookdev"
    out_sb = root / "output" / "film_01" / "03_storyboard"
    man_dir = out_sb / "manifests"
    cache_dir = root / "assets" / "cache"
    man_dir.mkdir(parents=True, exist_ok=True)

    sb = build_film01_storyboard(root)
    sb_path = out_sb / "storyboard.json"
    sb_path.write_text(json.dumps(sb, indent=2), encoding="utf-8")
    log(f"[phase3] wrote {sb_path.relative_to(root)} ({len(sb['shots'])} shots, {sb['total_frames']} frames = {sb['duration_sec']:.1f}s)")

    assets = AssetManager(root, log)
    assets.engine = root / "engine_core" / "build" / "engine_core.exe"
    assets.shader_dir = root / "engine_core" / "build" / "shaders"

    look = resolve_look(root, "crimson_autumn", {"render_style": "tsushima", "biome": "crimson_autumn"})
    bg_matte_ktx = assets.bg_matte(lookdev_dir / "bg_matte_far.png")
    base = _build_base_tsushima_env(root, root / "output" / "film_01" / "02_assets", assets, look, bg_matte_ktx)
    base_draws = base.pop("_base_draws")
    base_lighting = base.pop("_base_lighting")
    base_wind = base["wind"]

    # Dedicated cleared heightmaps for S02 walk path, S05 Dutch push lens pocket, & S03..S10 shrine threshold
    hx, hz = 1.40, -18.50
    hmap_walk = _write_cleared_heightmap(
        cache_dir / "film01_sb_walk_clear.hmap",
        clear_xz=(-0.70, -14.30), cam_xz=(2.70, -15.50), clear_radius=1.65,
    )
    hmap_shrine = _write_cleared_heightmap(
        cache_dir / "film01_sb_shrine_clear.hmap",
        clear_xz=(hx, hz), cam_xz=(hx + 0.55, hz + 4.40), clear_radius=2.15,
    )
    hmap_s05 = _write_cleared_heightmap(
        cache_dir / "film01_sb_s05_clear.hmap",
        clear_xz=(3.60, -16.80), cam_xz=(1.80, -20.00), clear_radius=3.40,
    )
    hmap_map = {
        "full_meadow": base["terrain_heightmap"]["path"],
        "walk_path": _rel(Path(hmap_walk["path"]), root),
        "shrine_clear": _rel(Path(hmap_shrine["path"]), root),
        "s05_clear": _rel(Path(hmap_s05["path"]), root),
    }

    # Bake 7 lightweight 2-frame SDF ronin + scarf caches matching unique shot poses & wind speeds
    bake_specs = {
        "sb_walk":  ("walk",               9.2,  1.35, (-0.70, hz)),
        "sb_calm":  ("calm",               8.2,  1.15, (hx, hz)),
        "sb_still": ("curiosity",          1.6,  0.20, (hx, hz)),
        "sb_dread": ("dread_recoil",      11.5,  1.65, (hx, hz)),
        "sb_ots":   ("dread_recoil",      15.5,  2.20, (hx, hz)),
        "sb_brace": ("brace_against_wind", 17.8, 2.55, (hx, hz)),
        "sb_gale":  ("brace_against_wind", 21.0, 3.00, (hx, hz)),
    }
    bakes: dict[str, dict] = {}
    for bkey, (pose_name, wspd, wgust, (bx, bz)) in bake_specs.items():
        by = float(tsushima_terrain_field(bx, bz)[0]) - 0.004
        wcfg = {**base_wind, "speed": wspd, "gust_strength": wgust}
        cname = f"film01_{bkey}_char"
        clname = f"film01_{bkey}_cloth"
        cmeta = bake_custom_ronin(
            cache_dir, frame_count=2, fps=float(FPS),
            poses=[{"frame": 0, "pose": pose_name, "ease": "hermite"},
                   {"frame": 2, "pose": pose_name, "ease": "hermite"}],
            wind_cfg=wcfg, world_pos=(bx, by, bz), name=cname,
        )
        clmeta = bake_ronin_scarf(
            cache_dir, Path(cmeta["colliders"]), wind_cfg=wcfg,
            scarf_length=float(CHAR_CONFIG["scarf_length"]), backend="auto", name=clname,
        )
        assert read_vcache_header(Path(cmeta["vcache"]))["vertex_count"] == glb_total_vertices(Path(cmeta["glb"]))
        assert read_vcache_header(Path(clmeta["vcache"]))["vertex_count"] == glb_total_vertices(Path(clmeta["glb"]))
        bakes[bkey] = {"char": cmeta, "cloth": clmeta, "cname": cname, "clname": clname}
        log(f"[phase3] bake {bkey:8s}: pose={pose_name:18s} wind={wspd:4.1f}m/s | "
            f"ronin={cmeta['vertex_count']}v scarf={clmeta['vertex_count']}v VCAC==GLB OK")

    # Reuse CIE L* curvature-baked 1024^2 BC7 KTX2 character fabric maps (0 MB extra VRAM!)
    fabrics = assets.ronin_fabric_materials(
        lookdev_dir / "tex_fabric_painterly.png",
        ronin_glb=bakes["sb_calm"]["char"]["glb"],
        scarf_glb=bakes["sb_calm"]["cloth"]["glb"],
    )

    written_manifests: dict[str, str] = {}
    for idx, shot in enumerate(sb["shots"], start=1):
        sid = f"shot_{idx:02d}"
        m = copy.deepcopy(base)
        m["width"], m["height"] = 1280, 720
        m["frames_dir"] = _rel(out_sb / "raw" / sid, root)
        env = shot["environment"]
        m["terrain_heightmap"]["path"] = hmap_map[env["heightmap_mode"]]
        m["wind"] = {**base_wind, "speed": float(env["wind_speed"]), "gust_strength": float(env["gust_strength"])}
        m["foliage_particles"] = {**m["foliage_particles"], "count": int(env["leaf_density"])}

        draws = copy.deepcopy(base_draws)
        extra_lights = []
        face_emotions = None
        ch = shot["character"]
        if ch["visible"] and ch["bake_key"]:
            b = bakes[ch["bake_key"]]
            _add_ronin_materials(m, fabrics, b["cname"], b["clname"],
                                 _rel(b["char"]["glb"], root), _rel(b["cloth"]["glb"], root))
            cpos = np.array(ch["key_pos"], dtype=float)
            cyaw = float(ch["key_yaw"])
            cxf = trs(cpos, yaw=cyaw, scale=1.0)
            draws.extend([
                {"mesh": b["cname"], "material": b["cname"], "instances": [cxf],
                 "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9,
                 "vcache": _rel(b["char"]["vcache"], root)},
                {"mesh": b["clname"], "material": b["clname"], "instances": [cxf],
                 "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9,
                 "vcache": _rel(b["cloth"]["vcache"], root)},
            ])
            # Pick mid-shot emotion keyframe for the preview still (t=0..2s)
            ecurve = ch["face_emotion_curve"]
            mid_k = dict(ecurve[len(ecurve) // 2])
            k0, k1 = {**mid_k, "t": 0.0}, {**mid_k, "t": 2.0}
            face_emotions = [{"slot": 0, "keys": [k0, k1]}]
            # Gentle golden-hour reflector bounce so hero face & woven indigo linen read cleanly in closeups
            extra_lights = [
                {"pos": [round(float(cpos[0] - 2.0), 3), round(float(cpos[1] + 2.05), 3), round(float(cpos[2] + 2.8), 3)],
                 "color": [1.0, 0.78, 0.56], "intensity": 26.0, "radius": 16.0, "flicker": 0.0, "start_time": 0.0, "beacon": False},
                {"pos": [round(float(cpos[0] + 2.2), 3), round(float(cpos[1] + 1.55), 3), round(float(cpos[2] + 2.0), 3)],
                 "color": [0.58, 0.70, 0.92], "intensity": 8.0, "radius": 14.0, "flicker": 0.0, "start_time": 0.0, "beacon": False},
            ]

        m["shots"] = [_make_preview_shot(shot, base_lighting, draws, extra_lights=extra_lights, face_emotions=face_emotions)]
        mp = man_dir / f"{sid}.json"
        mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
        written_manifests[sid] = _rel(mp, root)

    assets.save()
    summary = {
        "storyboard": _rel(sb_path, root),
        "total_frames": sb["total_frames"],
        "duration_sec": sb["duration_sec"],
        "manifests": written_manifests,
    }
    (out_sb / "storyboard_manifest_index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold else
        [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:  # noqa: BLE001
                pass
    return ImageFont.load_default()


def stitch_storyboard_contact_sheet(root: Path) -> dict:
    """Copy clean zero-text `shot_01..10.png` and assemble labeled 2x5 `storyboard_contact_sheet.png`."""
    root = Path(root).resolve()
    out_sb = root / "output" / "film_01" / "03_storyboard"
    raw = out_sb / "raw"
    sb = json.loads((out_sb / "storyboard.json").read_text(encoding="utf-8"))

    # 1. Copy clean individual 1280x720 stills (ZERO text/overlays!)
    clean_paths: list[str] = []
    tiles: list[Image.Image] = []
    tile_w, tile_h = 640, 360
    for idx in range(1, 11):
        sid = f"shot_{idx:02d}"
        src = raw / sid / "frame_00000.png"
        if not src.exists():
            raise FileNotFoundError(f"Missing rendered storyboard frame: {src}")
        img = Image.open(src).convert("RGB")
        dst = out_sb / f"{sid}.png"
        img.save(dst)
        clean_paths.append(str(dst))
        tiles.append(img.resize((tile_w, tile_h), Image.Resampling.LANCZOS))

    # 2. Assemble crisp 2-column x 5-row labeled storyboard contact sheet (labels ONLY in dark footer strip!)
    cols, rows = 2, 5
    pad = 18
    header_h = 68
    footer_h = 52
    cell_w = tile_w
    cell_h = tile_h + footer_h
    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (sheet_w, sheet_h), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(24, bold=True)
    f_sub = _load_font(15, bold=False)
    f_lbl = _load_font(16, bold=True)
    f_meta = _load_font(13, bold=False)

    # Top title banner
    draw.rectangle([0, 0, sheet_w, header_h], fill=(22, 24, 34))
    draw.line([(0, header_h - 1), (sheet_w, header_h - 1)], fill=(192, 74, 48), width=2)
    draw.text((pad, 12), f"FILM 01: {sb['title'].upper()} — STORYBOARD CONTACT SHEET",
              fill=(242, 232, 214), font=f_hdr)
    draw.text((pad, 43), f"10 Shots  |  Exact {sb['total_frames']:,} Frames ({sb['duration_sec']:.1f}s @ {sb['fps']} FPS)  |  "
                         f"Tsushima Crimson Autumn  |  Gate 3 Review",
              fill=(178, 182, 198), font=f_sub)

    for idx, (shot, tile) in enumerate(zip(sb["shots"], tiles)):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        # Subtle frame border + pasted clean render
        draw.rectangle([x0 - 1, y0 - 1, x0 + cell_w, y0 + cell_h], outline=(62, 66, 82), width=1)
        canvas.paste(tile, (x0, y0))

        # Dark footer caption bar beneath frame (never over rendered pixels!)
        fy = y0 + tile_h
        draw.rectangle([x0, fy, x0 + cell_w - 1, fy + footer_h - 1], fill=(24, 26, 36))
        cam = shot["camera"]
        dutch_s = f" | dutch {cam['dutch_deg']:+.1f}°" if abs(cam["dutch_deg"]) > 0.1 else ""
        line1 = (f"{shot['shot_id']}  |  f{shot['start_frame']}-{shot['end_frame']} ({shot['duration_sec']:.1f}s)  |  "
                 f"{cam['focal_length_mm']:.0f}mm f/{cam['aperture_fstop']:.1f}{dutch_s}  |  {shot['emotion_label']}")
        env = shot["environment"]
        line2 = (f"{shot['title']}  —  {cam['preset']} ({cam['move']})  |  "
                 f"wind {env['wind_speed']:.1f} m/s  |  leaves {env['leaf_density']//1000}k")
        draw.text((x0 + 10, fy + 6), line1, fill=(244, 224, 186), font=f_lbl)
        draw.text((x0 + 10, fy + 29), line2, fill=(166, 174, 194), font=f_meta)

    sheet_p = out_sb / "storyboard_contact_sheet.png"
    canvas.save(sheet_p)
    return {"contact_sheet": str(sheet_p), "shots": clean_paths, "size": [sheet_w, sheet_h]}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Film 01 Phase 3 Storyboard & Contact-Sheet Stager")
    ap.add_argument("--root", default=".")
    ap.add_argument("--stitch", action="store_true", help="Copy clean shot_01..10.png & build storyboard_contact_sheet.png")
    args = ap.parse_args()
    if args.stitch:
        print(json.dumps(stitch_storyboard_contact_sheet(Path(args.root)), indent=2))
    else:
        print(json.dumps(stage_film01_storyboard(Path(args.root)), indent=2))
