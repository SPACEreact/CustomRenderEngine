"""Film 01 Phase 4 — Full-Length 1,440-Frame Animation Baker & 10-Shot Production Manifest Stager.

Film 01: *Threshold of the Crimson Wind*
Format: 10 shots | exact 1,440 frames (60.000 s @ 24 FPS) | `render_style: tsushima` | `biome: crimson_autumn`

Reads `output/film_01/03_storyboard/storyboard.json` and:
  1. Builds the shared upgraded SDF ronin & draped crimson scarf `.glb`s once (`film01_p4_{ronin,scarf}.glb`),
     enforcing all `code-built-character-skill` QA gates (`0` open edges & positive signed volume on
     `char_skin` & `char_haori`, `0` brow hits).
  2. Bakes full-length per-shot animated `.vcache`s (with 24-frame Verlet pre-roll for back-hair & scarf
     plus +2 tail frames for 8x sub-frame shutter interpolation without clamping!) for all 8 character shots
     (`S02`:144f, `S03`:120f, `S04`:120f, `S06`:144f, `S07`:96f, `S08`:144f, `S09`:192f, `S10`:168f) into
     `assets/cache/film01_p4_<shot>_{ronin,scarf}.vcache`:
       - `S02`: true continuous bipedal uphill walk cycle (~1.10 s cadence) with soft 2-bone leg IK
         following `tsushima_terrain_field` along `root_path`, counter-swinging arms, and dynamic wind+walk scarf.
       - `S03..S10`: smooth Hermite `Clip` pose transitions with `RONIN_JOINT_DELAY` follow-through,
         organic breathing/weight shift, soft 2-bone leg IK grounding, world-rotated local wind vectors,
         and bespoke per-shot wind gust envelopes.
     Verifies every `.vcache` (`VCAC` v1 exact byte size, `0` NaN/Inf, grounded feet `>= -5.0 mm`).
  3. Writes dedicated cleared heightmaps (`film01_p4_walk_clear.hmap`, `film01_p4_orbit_clear.hmap`) so
     ZERO near-lens pampas blades obstruct `S02`'s tracking rail or `S09`'s 180-degree heroic orbit.
  4. Stages all 10 production manifests `output/film_01/04_renders/manifests/shot_01.json`..`shot_10.json`
     (`1280x720`, `24 FPS`, `subframes: 8`, `shutter_angle: 180.0`, `no_overlays: true`, `bg_matte` wired,
     `debris: {"enabled": false}`, `motion_blur: {"enabled": false, "strength": 0.0, "samples": 1}`, dense
     smooth Catmull-Rom camera keys including 17-key circular `S09` 180-deg orbit, and dense 48 Hz
     `face_emotions` with natural ~0.14s blinks & micro-saccades).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

from .asset_pipeline.gltf_writer import write_glb
from .asset_pipeline.manager import AssetManager
from .asset_pipeline.meshes import compute_normals, tsushima_terrain_field
from .char_rig import (
    COLLIDER_CAPSULES,
    JOINT_INDEX,
    JOINT_REST,
    JOINT_SPEC,
    glb_total_vertices,
    read_vcache_header,
    sample_tsushima_wind,
    write_vcache,
)
from .char_sdf_kit import Clip, solid_report
from .custom_char import (
    CHAR_CONFIG,
    RONIN_JOINT_DELAY,
    _build_ronin_geometry,
    _pose_arr,
    _reconstruct_lock_verts,
    _skin_weights,
    _solve_fk,
    _step_back_hair,
)
from .emotions import (
    FaceEmotionState,
    _build_saccades,
    _schedule_blinks,
    eval_emotion_at,
)
from .look_presets import resolve_look
from .nedo_cloth_baker import (
    _build_edge_groups,
    _build_ronin_scarf_rest,
    _project_capsules,
)
from .parallel_runner import engine_binary_path, find_toolchain, run_parallel_render, runtime_env
from .profiles import apply_profile_to_manifest, resolve_profile
from .scene_builder import trs
from .stage_film01_phase2 import (
    _add_ronin_materials,
    _build_base_tsushima_env,
    _rel,
    _write_cleared_heightmap,
)

FPS = 24
PREROLL_FRAMES = 24
TAIL_PAD_FRAMES = 2  # Guarantees 8x sub-frame shutter at last frame interpolates smoothly without clamping


# --------------------------------------------------------------- camera helpers
def _eval_cam_ease(u: float) -> float:
    """Exact replica of `engine_core/src/scene.cpp::evalCamera` ease curve."""
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u) * 0.7 + u * 0.3


def _ground_pt(x: float, z: float, dy: float = 0.0) -> list[float]:
    hy, _ = tsushima_terrain_field(x, z)
    return [round(float(x), 3), round(float(hy) + float(dy), 3), round(float(z), 3)]


def _rotate_wind_to_local(wind_cfg: dict, yaw_rad: float) -> dict:
    """Rotate world wind `dir` by `Ry(-yaw_rad)` into character-local space so scarf & grass match world wind."""
    w = copy.deepcopy(wind_cfg)
    d = np.asarray(w.get("dir", [0.96, 0.0, 0.28]), dtype=np.float64)
    if len(d) == 2:
        d = np.array([d[0], 0.0, d[1]], dtype=np.float64)
    cy, sy = math.cos(-yaw_rad), math.sin(-yaw_rad)
    # Ry(-yaw) @ [dx, 0, dz] = [cy*dx + sy*dz, 0, -sy*dx + cy*dz]
    lx = cy * d[0] + sy * d[2]
    lz = -sy * d[0] + cy * d[2]
    ln = max(math.hypot(lx, lz), 1e-6)
    w["dir"] = [round(lx / ln, 5), 0.0, round(lz / ln, 5)]
    return w


# --------------------------------------------------------- heightmap utilities
def _write_corridor_heightmap(
    path: Path,
    corridors: list[tuple[tuple[float, float], tuple[float, float], float, float]],
    circles: list[tuple[tuple[float, float], float, float]] | None = None,
    seed: int = 42,
    size: float = 360.0,
    res: int = 512,
) -> dict:
    """Write 512x512 RG16F `.hmap` with arbitrary grass-cleared line corridors & circular pockets."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    coords = ((np.arange(res, dtype=np.float64) + 0.5) / res - 0.5) * size
    xx, zz = np.meshgrid(coords, coords)
    hy, gd = tsushima_terrain_field(xx, zz, seed=seed)
    mask = np.ones_like(gd)

    for (ax, az), (bx, bz), rad, feather in corridors:
        abx, abz = bx - ax, bz - az
        ab2 = max(abx * abx + abz * abz, 1e-6)
        t_seg = np.clip(((xx - ax) * abx + (zz - az) * abz) / ab2, 0.0, 1.0)
        px, pz = ax + t_seg * abx, az + t_seg * abz
        d = np.sqrt((xx - px) ** 2 + (zz - pz) ** 2)
        mask = np.minimum(mask, np.clip((d - rad) / max(feather, 1e-3), 0.0, 1.0))

    for (cx, cz), rad, feather in (circles or []):
        d = np.sqrt((xx - cx) ** 2 + (zz - cz) ** 2)
        mask = np.minimum(mask, np.clip((d - rad) / max(feather, 1e-3), 0.0, 1.0))

    gd = np.clip(gd * mask, 0.0, 1.0)
    rg = np.stack([hy, gd], axis=-1).astype("<f2")
    hdr = struct.pack("<4sIIfffff", b"HMAP", res, res, float(size), 0.0, 0.0, float(hy.min()), float(hy.max()))
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(rg.tobytes())
    return {"path": str(path), "width": res, "height": res, "size": float(size), "center": [0.0, 0.0]}


# ---------------------------------------------- per-shot Verlet scarf cloth sim
def _bake_shot_scarf_verlet(
    rest_pos: np.ndarray,
    all_tris: np.ndarray,
    sim_meta: dict,
    joint_pos_seq: np.ndarray,
    skin_mat_seq: np.ndarray,
    capsules: np.ndarray,
    wind_cfg: dict,
    fps: float,
    wind_env: tuple[float, float] = (1.0, 1.0),
    preroll: int = PREROLL_FRAMES,
    local_rel_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    floor_y_seq: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic vectorized XPBD/Verlet scarlet scarf baker with 24-frame pre-roll & shot wind envelope."""
    F = len(joint_pos_seq)
    V = len(rest_pos)
    pin_mask = sim_meta["pin_mask"]
    pin_joint = sim_meta["pin_joint"]
    free_idx = np.nonzero(~pin_mask)[0]
    pin_idx = np.nonzero(pin_mask)[0]
    inv_mass = np.where(pin_mask, 0.0, 1.0)

    edge_groups = _build_edge_groups(rest_pos, sim_meta["grids"])
    tri_a, tri_b, tri_c = all_tris[:, 0], all_tris[:, 1], all_tris[:, 2]
    wind_weight = np.asarray(sim_meta["wind_weights"], dtype=np.float64)
    rel_air = np.asarray(local_rel_vel, dtype=np.float64)

    def pinned_targets(f_idx: int) -> np.ndarray:
        sM = skin_mat_seq[f_idx].astype(np.float64)
        M = sM[pin_joint[pin_idx]]
        rp = rest_pos[pin_idx]
        return np.einsum("vij,vj->vi", M[:, :3, :3], rp) + M[:, :3, 3]

    cur = rest_pos.copy()
    cur[pin_idx] = pinned_targets(0)
    prev = cur.copy()

    dt_frame = 1.0 / max(fps, 1.0)
    substeps = 8
    h = dt_frame / substeps
    grav = np.array([0.0, -9.81, 0.0], dtype=np.float64)
    wb0, wb1 = float(wind_env[0]), float(wind_env[1])

    def step_frame(f_idx: int, t_sec: float, w_mul: float, f_floor: float) -> None:
        nonlocal cur, prev
        jp = joint_pos_seq[f_idx]
        p_tgt = pinned_targets(f_idx)
        for s in range(substeps):
            t_sub = t_sec + (s / substeps) * dt_frame
            vel = (cur - prev) / h

            wind_v, _ = sample_tsushima_wind(cur, t_sub, wind_cfg)
            wind_v = wind_v * w_mul + rel_air[None, :]
            rel_v = wind_v - vel

            e1 = cur[tri_b] - cur[tri_a]
            e2 = cur[tri_c] - cur[tri_a]
            tn = np.cross(e1, e2)
            vn = np.zeros_like(cur)
            np.add.at(vn, tri_a, tn)
            np.add.at(vn, tri_b, tn)
            np.add.at(vn, tri_c, tn)
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-6)

            vn_dot = np.sum(rel_v * vn, axis=1, keepdims=True)
            aero = (vn * vn_dot * 1.15 + rel_v * 0.42) * wind_weight[:, None]
            aero_mag = np.linalg.norm(aero, axis=1, keepdims=True)
            aero = np.where(aero_mag > 38.0, aero * (38.0 / np.maximum(aero_mag, 1e-6)), aero)

            nxt = cur + (cur - prev) * 0.982 + (grav[None, :] + aero) * (h * h)
            nxt[pin_idx] = p_tgt

            for _it in range(4):
                for i0, i1, rest_l, stiff in edge_groups:
                    d = nxt[i1] - nxt[i0]
                    dist = np.linalg.norm(d, axis=1)
                    w0, w1 = inv_mass[i0], inv_mass[i1]
                    wsum = w0 + w1
                    valid = (dist > 1e-7) & (wsum > 0.0)
                    if not np.any(valid):
                        continue
                    corr = ((dist[valid] - rest_l[valid]) / dist[valid]) * stiff / wsum[valid]
                    delta = d[valid] * corr[:, None]
                    nxt[i0[valid]] += delta * w0[valid, None]
                    nxt[i1[valid]] -= delta * w1[valid, None]
                nxt[pin_idx] = p_tgt

            _project_capsules(nxt, free_idx, jp, capsules, margin=0.018)
            nxt[free_idx, 1] = np.maximum(nxt[free_idx, 1], f_floor + 0.03)
            nxt[pin_idx] = p_tgt
            prev[:] = cur
            cur[:] = nxt

    f0_floor = float(floor_y_seq[0]) if floor_y_seq is not None else 0.0
    for pre in range(preroll):
        step_frame(0, -(preroll - pre) * dt_frame, wb0, f0_floor)

    out_frames = np.empty((F, V, 3), dtype=np.float32)
    for f in range(F):
        u = f / max(F - 1, 1)
        w_mul = wb0 + (wb1 - wb0) * (u * u * (3.0 - 2.0 * u))
        fl = float(floor_y_seq[f]) if floor_y_seq is not None else 0.0
        step_frame(f, f * dt_frame, w_mul, fl)
        out_frames[f] = cur.astype(np.float32)
    return out_frames


# ---------------------------------------------- S02 real grounded bipedal walk
def _s02_walk_eval_factory(w_x0: float, w_z0: float, w_x1: float, w_z1: float, dur_sec: float):
    """Build exact terrain-following uphill bipedal walk pose + soft 2-bone leg IK evaluator for S02."""
    dx, dz = w_x1 - w_x0, w_z1 - w_z0
    dist_total = math.hypot(dx, dz)
    dir_x, dir_z = dx / dist_total, dz / dist_total
    y0 = float(tsushima_terrain_field(w_x0, w_z0)[0]) - 0.004

    def world_xz_at_s(s: float) -> tuple[float, float]:
        return w_x0 + dir_x * s, w_z0 + dir_z * s

    cy_w = math.cos(math.atan2(dx, dz))
    sy_w = math.sin(math.atan2(dx, dz))

    def local_terr_y_xz(lx: float, lz: float) -> float:
        wx = w_x0 + cy_w * lx + sy_w * lz
        wz = w_z0 - sy_w * lx + cy_w * lz
        return float(tsushima_terrain_field(wx, wz)[0]) - 0.004 - y0

    def local_terr_y(s: float) -> float:
        return local_terr_y_xz(0.0, s)

    # Smooth gentle halt deceleration only in the final 0.7s so traveler approaches the Torii naturally
    def progress_s(t: float) -> float:
        u = max(0.0, min(1.0, t / max(dur_sec, 1e-4)))
        # Keep 92% steady pace then soft cosine ease near end
        u_soft = u if u < 0.86 else (0.86 + 0.14 * math.sin(((u - 0.86) / 0.14) * math.pi * 0.5))
        return dist_total * u_soft

    base_calm = _pose_arr("calm")
    cadence = 1.10  # matches storyboard.json SFX "rhythmic 1.1s cadence"!
    l_ank_rest = JOINT_REST[JOINT_INDEX["L_ankle"]]
    r_ank_rest = JOINT_REST[JOINT_INDEX["R_ankle"]]

    def eval_walk(t: float):
        s_now = progress_s(t)
        h_now = local_terr_y(s_now)
        # Smooth stride fade-down right at end as traveler slows toward halt
        u = max(0.0, min(1.0, t / max(dur_sec, 1e-4)))
        amp = 1.0 if u < 0.88 else max(0.28, 1.0 - 0.72 * ((u - 0.88) / 0.12))
        phi = (2.0 * math.pi * t) / cadence

        ang = base_calm.copy()
        # Pelvis twist, lateral sway, subtle forward uphill lean
        ang[JOINT_INDEX["pelvis"]] = [3.2, 5.5 * math.cos(phi) * amp, 2.2 * math.sin(phi) * amp]
        ang[JOINT_INDEX["spine"]] = [2.8, -3.2 * math.cos(phi) * amp, -1.5 * math.sin(phi) * amp]
        ang[JOINT_INDEX["chest"]] = [1.0 - 0.9 * math.sin(t * 2.0 * math.pi * 0.28),
                                     -4.2 * math.cos(phi) * amp, -0.8 * math.sin(phi) * amp]
        ang[JOINT_INDEX["neck"]] = [-2.0, 1.8 * math.cos(phi) * amp, 0.0]
        ang[JOINT_INDEX["head"]] = [-1.5, 1.6 * math.cos(phi) * amp, 0.6 * math.sin(phi) * amp]

        # Natural opposite arm swing (left arm forward when right leg forward!)
        sw_l = -14.5 * math.sin(phi) * amp
        sw_r =  14.5 * math.sin(phi) * amp
        ang[JOINT_INDEX["L_shoulder"]] = [4.0 + sw_l, 2.0, -7.8]
        ang[JOINT_INDEX["L_elbow"]] = [-17.0 - 5.0 * max(0.0, sw_l / 14.5), 0.0, -2.2]
        ang[JOINT_INDEX["R_shoulder"]] = [4.0 + sw_r, -2.0, 7.8]
        ang[JOINT_INDEX["R_elbow"]] = [-17.0 - 5.0 * max(0.0, sw_r / 14.5), 0.0, 2.2]

        # Vertical pelvis bob + uphill knee-bend headroom + forward local +Z progression
        bob = 0.014 * abs(math.sin(phi)) * amp
        sway_x = 0.014 * math.sin(phi) * amp
        root_off = np.array([sway_x, h_now - 0.048 + bob, s_now], dtype=np.float64)

        # Ground-locked 2-bone IK foot targets directly on exact sloped terrain (heel-to-toe clearance!)
        stride_half = 0.190 * amp
        ik_targets = {}
        for side_lbl, ph_off, rest_ank in (("L", 0.0, l_ank_rest), ("R", math.pi, r_ank_rest)):
            ph = phi + ph_off
            dz_f = stride_half * math.sin(ph)
            lift = 0.082 * (max(0.0, math.cos(ph)) ** 1.35) * amp
            s_foot = s_now + dz_f
            # Evaluate terrain across full waraji sole footprint (heel/toe x left/right) so slope never clips sandal!
            fx = float(rest_ank[0])
            y_sole = max(
                local_terr_y_xz(fx - 0.055, s_foot - 0.07),
                local_terr_y_xz(fx + 0.055, s_foot - 0.07),
                local_terr_y_xz(fx - 0.055, s_foot + 0.21),
                local_terr_y_xz(fx + 0.055, s_foot + 0.21),
            )
            y_foot = y_sole + float(rest_ank[1]) + 0.004 + lift
            tgt = np.array([float(rest_ank[0]), y_foot, s_foot], dtype=np.float64)
            pole = np.array([float(rest_ank[0]), h_now + 0.45, s_now + 0.65], dtype=np.float64)
            ik_targets[side_lbl] = (tgt, pole)

        return ang, root_off, ik_targets, h_now

    return eval_walk, progress_s, world_xz_at_s, y0, dist_total


# -------------------------------------------- dense 48 Hz face emotion builder
def _build_shot_face_track(shot: dict, frame_count: int, fps: float, seed: int) -> dict:
    """Convert `storyboard.json` shot `face_emotion_curve` into dense 48 Hz keys with natural ~0.14s blinks."""
    ecurve = shot["character"]["face_emotion_curve"]
    dur = frame_count / max(fps, 1.0)
    ctrl_keys = []
    for k in ecurve:
        gxy = k.get("gaze_xy", [0.0, 0.0])
        st = FaceEmotionState(
            eye_open=float(k.get("eye_open", 0.84)),
            squint_lower=float(k.get("squint_lower", 0.06)),
            pupil_scale=float(k.get("pupil_scale", 1.0)),
            gaze_x=float(k.get("gaze_x", gxy[0] if len(gxy) >= 1 else 0.0)),
            gaze_y=float(k.get("gaze_y", gxy[1] if len(gxy) >= 2 else 0.0)),
            brow_height=float(k.get("brow_height", 0.52)),
            brow_tilt=float(k.get("brow_tilt", 0.04)),
            brow_furrow=float(k.get("brow_furrow", 0.04)),
            mouth_curve=float(k.get("mouth_curve", 0.08)),
            mouth_open=float(k.get("mouth_open", 0.02)),
            mouth_width=float(k.get("mouth_width", 0.48)),
            brow_shadow=float(k.get("brow_shadow", 0.05)),
            tear_level=float(k.get("tear_level", 0.0)),
            blush_intensity=float(k.get("blush_intensity", 0.10)),
            micro_tremor=float(k.get("micro_tremor", 0.0)),
        )
        f_idx = int(round(float(k.get("t", 0.0)) * fps))
        ease = "overshoot" if (shot["shot_id"] == "S08" and st.brow_tilt < -0.5) else "cubic_in_out"
        ctrl_keys.append({"frame": max(0, min(frame_count, f_idx)), "state": st, "ease": ease})
    ctrl_keys.sort(key=lambda x: x["frame"])
    if ctrl_keys[0]["frame"] > 0:
        ctrl_keys.insert(0, {**ctrl_keys[0], "frame": 0})
    if ctrl_keys[-1]["frame"] < frame_count:
        ctrl_keys.append({**ctrl_keys[-1], "frame": frame_count})

    blinks = _schedule_blinks(dur, fps, seed=seed)
    # On S06 tight dread close-up, place one tense early blink at t=1.15s then hold haunting wide-eyed stare!
    if shot["shot_id"] == "S06":
        blinks = [1.15]
    elif shot["shot_id"] == "S04":
        blinks = [1.35, 4.10]
    elif shot["shot_id"] == "S08":
        blinks = [0.95]

    saccades = _build_saccades(dur, seed=seed)
    dt = 1.0 / max(fps, 1.0)
    times = [i * 0.5 * dt for i in range(frame_count * 2 + 1)]
    out_keys = [eval_emotion_at(ctrl_keys, t, fps, blinks, saccades).to_dict(t) for t in times]
    return {"slot": 0, "keys": out_keys}


# ------------------------------------------- dense per-shot Catmull-Rom camera
def _build_shot_camera(shot: dict, s02_helpers: dict | None = None) -> tuple[dict, float]:
    """Build smooth full-length Catmull-Rom camera keys & tasteful handheld shake for each Phase 4 shot."""
    sid = shot["shot_id"]
    c = shot["camera"]
    dur = float(shot["duration_sec"])
    fov = float(c["fov_deg"])
    fmm = float(c["focal_length_mm"])
    fst = float(c["aperture_fstop"])
    dutch = float(c["dutch_deg"])

    # Note: scene.cpp multiplies `shake * 0.35m` directly on cam.pos, so keep amplitude cinema-grade & non-clipping!
    shake_map = {
        "S01": 0.03, "S02": 0.045, "S03": 0.02, "S04": 0.02, "S05": 0.075,
        "S06": 0.045, "S07": 0.095, "S08": 0.085, "S09": 0.105, "S10": 0.03,
    }
    shake = shake_map.get(sid, 0.04)

    def _key(t: float, pos, tgt, fd: float | None = None, d_deg: float | None = None) -> dict:
        p = [round(float(v), 3) for v in pos]
        g = [round(float(v), 3) for v in tgt]
        fdist = float(fd) if fd is not None else float(np.linalg.norm(np.array(g) - np.array(p)))
        return {
            "t": round(float(t), 4),
            "pos": p,
            "target": g,
            "fov": fov,
            "focal_mm": fmm,
            "f_stop": fst,
            "focal_distance": round(fdist, 3),
            "dutch_deg": round(float(dutch if d_deg is None else d_deg), 3),
        }

    keys: list[dict] = []
    if sid == "S01":
        # Wide establishing glide over sunlit pampas toward maple & Torii (keep >= +1.62m above meadow!)
        pts = [
            (0.0,  _ground_pt(-3.2, -2.0, 1.62), _ground_pt(-0.20, -25.0, 4.35)),
            (0.25, _ground_pt(-2.0, -2.8, 1.66), _ground_pt(-0.18, -25.0, 4.30)),
            (0.50, _ground_pt(-0.8, -3.6, 1.72), _ground_pt(-0.15, -25.0, 4.25)),
            (0.75, _ground_pt( 0.4, -4.6, 1.80), _ground_pt(-0.12, -25.0, 4.22)),
            (1.0,  _ground_pt( 1.6, -5.6, 1.88), _ground_pt(-0.10, -25.0, 4.20)),
        ]
        keys = [_key(u * dur, p, g) for u, p, g in pts]
    elif sid == "S02" and s02_helpers is not None:
        # Synchronized lateral 3/4 footpath tracking camera matching exact uphill ascent of walking ronin!
        progress_s = s02_helpers["progress_s"]
        world_xz_at_s = s02_helpers["world_xz_at_s"]
        n_k = 13
        for j in range(n_k):
            u = j / (n_k - 1)
            t_orig = u * dur
            s_cur = progress_s(t_orig)
            wx, wz = world_xz_at_s(s_cur)
            wy = float(tsushima_terrain_field(wx, wz)[0]) - 0.004
            cam_x, cam_z = wx + 3.45, wz - 1.15
            cam_terr = float(tsushima_terrain_field(cam_x, cam_z)[0])
            cam_y = max(wy + 1.36, cam_terr + 1.18)
            tgt = [wx - 0.06, wy + 1.18, wz - 0.22]
            # Place key at warped `evalCamera` time so runtime `evalCamera(t)` aligns with ronin(t) to <1cm!
            t_warped = _eval_cam_ease(u) * dur
            keys.append(_key(t_warped, [cam_x, cam_y, cam_z], tgt))
    elif sid == "S05":
        # Dramatic Dutch-angle push past towering Torii pillar toward gnarled maple trunk (+3.8 -> +5.2 deg cant!)
        n_k = 7
        for j in range(n_k):
            u = j / (n_k - 1)
            px = 4.8 + (2.2 - 4.8) * u
            pz = -14.8 + (-19.2 - (-14.8)) * u
            pdy = 1.50 + (1.64 - 1.50) * u
            tx = -1.0 + (-1.6 - (-1.0)) * u
            tz = -25.0 + (-25.2 - (-25.0)) * u
            tdy = 4.45 + (4.75 - 4.45) * u
            keys.append(_key(u * dur, _ground_pt(px, pz, pdy), _ground_pt(tx, tz, tdy),
                             fd=10.20 - 1.4 * u, d_deg=3.8 + 1.4 * u))
    elif sid == "S09":
        # TRUE smooth 180-degree heroic circular gale orbit around braced ronin (17 dense Catmull-Rom keys!)
        hx, hy, hz = shot["character"]["key_pos"]
        radius = 3.55
        th0, th1 = math.radians(-102.0), math.radians(78.0)  # Exact 180.0 deg arc passing through front hero (-29 deg)!
        n_k = 17
        for j in range(n_k):
            u = j / (n_k - 1)
            th = th0 + (th1 - th0) * u
            ox = hx + radius * math.sin(th)
            oz = hz + radius * math.cos(th)
            loc_h = float(tsushima_terrain_field(ox, oz)[0])
            oy = max(hy + 1.24, loc_h + 1.15) + 0.16 * u
            tgt = [hx + 0.14 * math.cos(th), hy + 1.44 + 0.04 * math.sin(u * math.pi), hz - 0.22]
            keys.append(_key(u * dur, [ox, oy, oz], tgt, d_deg=-2.0 - 0.6 * math.sin(u * math.pi)))
    elif sid == "S10":
        # Smooth rising crane pull-out aftermath across Start -> Key -> End
        p0, g0 = np.array(c["start"]["pos"], dtype=float), np.array(c["start"]["target"], dtype=float)
        pm, gm = np.array(c["keyframe"]["pos"], dtype=float), np.array(c["keyframe"]["target"], dtype=float)
        p1, g1 = np.array(c["end"]["pos"], dtype=float), np.array(c["end"]["target"], dtype=float)
        n_k = 9
        for j in range(n_k):
            u = j / (n_k - 1)
            # Quadratic Bezier passing cleanly through start -> keyframe -> end
            pos = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * (2 * pm - 0.5 * (p0 + p1)) + u ** 2 * p1
            tgt = (1 - u) ** 2 * g0 + 2 * (1 - u) * u * (2 * gm - 0.5 * (g0 + g1)) + u ** 2 * g1
            keys.append(_key(u * dur, pos, tgt))
    else:
        # S03, S04, S06, S07, S08: smooth multi-key linear/curved push-in locking focal_distance onto hero eyes!
        p0, g0 = np.array(c["start"]["pos"], dtype=float), np.array(c["start"]["target"], dtype=float)
        p1, g1 = np.array(c["end"]["pos"], dtype=float), np.array(c["end"]["target"], dtype=float)
        n_k = 7
        for j in range(n_k):
            u = j / (n_k - 1)
            pos = p0 + (p1 - p0) * u
            tgt = g0 + (g1 - g0) * u
            fd = float(np.linalg.norm(tgt - pos)) if sid in ("S04", "S06", "S08") else float(c["focal_distance"])
            keys.append(_key(u * dur, pos, tgt, fd=fd))

    cam = {
        "keys": keys,
        "shake": shake,
        "seed": 42 + int(sid[1:]) * 17,
        "focal_mm": fmm,
        "f_stop": fst,
        "focal_distance": keys[len(keys) // 2]["focal_distance"],
        "dutch_deg": dutch,
    }
    return cam, shake


# -------------------------------------------------------------- main p4 stager
def stage_film01_phase4(
    root: Path,
    force_bake: bool = False,
    profile_name: str | None = None,
    res: str | None = None,
    subframes: int | None = None,
    volumetric_clouds: bool | None = None,
    paint_mode: str | None = None,
    use_ez_tree: bool = False,
    log=print,
) -> dict:
    """Bake full-length per-shot animated `.vcache`s and stage `output/film_01/04_renders/manifests/shot_01..10.json`."""
    root = Path(root).resolve()
    prof = resolve_profile(profile_name, res=res, subframes=subframes) if (profile_name or res or subframes) else None
    sb_path = root / "output" / "film_01" / "03_storyboard" / "storyboard.json"
    if not sb_path.exists():
        raise FileNotFoundError(f"Missing Phase 3 storyboard: {sb_path}")
    sb = json.loads(sb_path.read_text(encoding="utf-8"))

    lookdev_dir = root / "output" / "film_01" / "01_lookdev"
    out_p4 = root / "output" / "film_01" / "04_renders"
    man_dir = out_p4 / "manifests"
    cache_dir = root / "assets" / "cache"
    man_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build shared SDF ronin & draped crimson scarf rest meshes ONCE (enforce solid & brow gates!)
    cfg = dict(CHAR_CONFIG)
    prims_raw, mats_ronin, verlet_chains = _build_ronin_geometry(cfg)
    ronin_glb = cache_dir / "film01_p4_ronin.glb"
    glb_prims, part_offsets = [], []
    cursor = 0
    for p in prims_raw:
        nrm = compute_normals(p["pos"], p["idx"])
        glb_prims.append({"pos": p["pos"], "nrm": nrm, "uv": p["uv"], "idx": p["idx"], "material": p["material"]})
        part_offsets.append((cursor, len(p["pos"])))
        cursor += len(p["pos"])
    write_glb(ronin_glb, glb_prims, mats_ronin)
    ronin_verts = cursor
    assert glb_total_vertices(ronin_glb) == ronin_verts

    # Verify solid & brow gates once on the shared base GLB
    for p in prims_raw:
        n_open, _, comps = solid_report(p["pos"], p["idx"], min_tris=200)
        assert not [c for c in comps if c["volume"] < 0.0], f"Inside-out component on {p['name']}"
        if p["name"] in ("char_skin", "char_haori"):
            assert n_open == 0, f"Open edges on {p['name']}: {n_open}"
    fpos_r, fuv_r = prims_raw[1]["pos"], prims_raw[1]["uv"]
    hpos_r = prims_raw[2]["pos"]
    front_h = hpos_r[hpos_r[:, 2] > 0.06]
    brow_hits = 0
    for hv in front_h:
        d2 = (fpos_r[:, 0] - hv[0]) ** 2 + (fpos_r[:, 1] - hv[1]) ** 2
        idx_n = int(np.argmin(d2))
        if d2[idx_n] < 0.015 ** 2 and abs(float(fuv_r[idx_n, 0]) - 0.5) <= 0.37 and float(fuv_r[idx_n, 1]) < 0.735:
            brow_hits += 1
    assert brow_hits == 0, f"Brow hits: {brow_hits}"

    weights = [_skin_weights(p["pos"], p["name"]) for p in prims_raw]
    hair_part_off = part_offsets[2][0]

    scarf_prims, scarf_mats, scarf_sim_meta = _build_ronin_scarf_rest(scarf_length=float(cfg["scarf_length"]))
    scarf_p0 = scarf_prims[0]
    scarf_glb = cache_dir / "film01_p4_scarf.glb"
    write_glb(scarf_glb, [{"pos": scarf_p0["pos"], "nrm": compute_normals(scarf_p0["pos"], scarf_p0["idx"]),
                           "uv": scarf_p0["uv"], "idx": scarf_p0["idx"], "material": 0}], scarf_mats)
    scarf_verts = len(scarf_p0["pos"])
    assert glb_total_vertices(scarf_glb) == scarf_verts
    log(f"[phase4] shared base GLBs ready: ronin={ronin_verts}v scarf={scarf_verts}v (solid+brow gates PASS)")

    # 2. Build shared Tsushima world, cleared heightmaps, and CIE L* curvature-baked fabrics (0 MB extra VRAM!)
    max_atlas = int(prof["max_tex_size"]) if prof else 2048
    assets = AssetManager(root, log, max_atlas=max_atlas)
    assets.engine = engine_binary_path(root / "engine_core" / "build") or (root / "engine_core" / "build" / "engine_core")
    assets.shader_dir = root / "engine_core" / "build" / "shaders"
    look = resolve_look(root, "crimson_autumn", {"render_style": "tsushima", "biome": "crimson_autumn"})
    bg_matte_ktx = assets.bg_matte(lookdev_dir / "bg_matte_far.png")
    base = _build_base_tsushima_env(root, root / "output" / "film_01" / "02_assets", assets, look, bg_matte_ktx)
    base_draws = base.pop("_base_draws")
    base_lighting = base.pop("_base_lighting")
    if use_ez_tree:
        try:
            ez = assets.ez_tree_hero({"id": "tsushima_maple", "preset": "tsushima_maple", "seed": 19},
                                     biome="crimson_autumn", max_tex_size=max_atlas)
            base["meshes"]["maple"] = ez["glb"]
            base["materials"]["maple"] = _mat_entry(
                ez["parts"][0], name="maple_bark", tint=ez["parts"][0]["tint"],
                subsurface=0.0, wind_sway=0.10, pom_scale=0.032,
            )
            for pi, part in enumerate(ez["parts"]):
                base["materials"][f"maple#{pi}"] = _mat_entry(
                    part, name=part["name"], tint=part["tint"],
                    subsurface=part["subsurface"], wind_sway=part["wind_sway"],
                    pom_scale=0.032 if pi == 0 else 0.0,
                )
        except Exception as exc:  # noqa: BLE001
            log(f"[phase4] ez-tree fallback to spline maple ({exc})")
    base_wind = base["wind"]

    hx, hz = 1.40, -18.50
    hmap_walk_p4 = _write_corridor_heightmap(
        cache_dir / "film01_p4_walk_clear.hmap",
        corridors=[
            ((-2.20, -12.00), (0.80, -16.60), 1.35, 1.10),   # full uphill footpath
            (( 1.25, -13.15), (4.25, -17.75), 2.15, 1.10),   # full lateral tracking camera rail
        ],
    )
    hmap_shrine = _write_cleared_heightmap(
        cache_dir / "film01_sb_shrine_clear.hmap",
        clear_xz=(hx, hz), cam_xz=(hx + 0.55, hz + 4.40), clear_radius=2.15,
    )
    hmap_s05 = _write_cleared_heightmap(
        cache_dir / "film01_sb_s05_clear.hmap",
        clear_xz=(3.60, -16.80), cam_xz=(1.80, -20.00), clear_radius=3.40,
    )
    hmap_orbit_p4 = _write_corridor_heightmap(
        cache_dir / "film01_p4_orbit_clear.hmap",
        corridors=[],
        circles=[((hx, hz), 4.45, 1.35)],  # clears full 3.55m 180-deg orbit + 0.90m safety margin!
    )
    hmap_map = {
        "full_meadow": base["terrain_heightmap"]["path"],
        "walk_path": _rel(Path(hmap_walk_p4["path"]), root),
        "shrine_clear": _rel(Path(hmap_shrine["path"]), root),
        "s05_clear": _rel(Path(hmap_s05["path"]), root),
        "orbit_clear": _rel(Path(hmap_orbit_p4["path"]), root),
    }

    fabrics = assets.ronin_fabric_materials(
        lookdev_dir / "tex_fabric_painterly.png",
        ronin_glb=str(ronin_glb),
        scarf_glb=str(scarf_glb),
    )

    # Per-shot cloth wind envelopes (start_mul, end_mul) so stillness stays calm and gale surges naturally!
    wind_envelopes = {
        "S02": (1.00, 1.05),
        "S03": (1.05, 0.78),
        "S04": (0.80, 0.65),
        "S06": (0.90, 1.28),
        "S07": (0.88, 1.48),
        "S08": (1.12, 1.42),
        "S09": (1.30, 1.52),
        "S10": (1.22, 0.85),
    }

    dt = 1.0 / float(FPS)
    capsules_arr = np.array(COLLIDER_CAPSULES, dtype=np.float32)
    bake_report: dict[str, dict] = {}
    written_manifests: dict[str, str] = {}

    for idx, shot in enumerate(sb["shots"], start=1):
        sid = shot["shot_id"]
        sid_lo = sid.lower()
        file_stem = f"shot_{idx:02d}"
        nf = int(shot["end_frame"] - shot["start_frame"] + 1)
        dur = nf / float(FPS)
        env = shot["environment"]
        ch = shot["character"]

        m = copy.deepcopy(base)
        m["width"], m["height"] = 1280, 720
        m["fps"] = FPS
        m["total_frames"] = nf
        m["no_overlays"] = True
        m["frames_dir"] = _rel(out_p4 / file_stem, root)
        hkey = "orbit_clear" if sid == "S09" else env["heightmap_mode"]
        m["terrain_heightmap"]["path"] = hmap_map[hkey]
        shot_wind_world = {**base_wind, "speed": float(env["wind_speed"]), "gust_strength": float(env["gust_strength"])}
        m["wind"] = shot_wind_world
        m["foliage_particles"] = {**m["foliage_particles"], "count": int(env["leaf_density"])}

        draws = copy.deepcopy(base_draws)
        extra_lights: list[dict] = []
        face_emotions: list[dict] | None = None
        s02_helpers: dict | None = None

        if ch["visible"]:
            f_bake = nf + TAIL_PAD_FRAMES
            ronin_vc = cache_dir / f"film01_p4_{sid_lo}_ronin.vcache"
            scarf_vc = cache_dir / f"film01_p4_{sid_lo}_scarf.vcache"
            meta_vc = cache_dir / f"film01_p4_{sid_lo}_meta.json"

            # Anchor transform & world-rotated local wind for this shot
            if sid == "S02":
                rp0 = ch["root_path"][0]["pos"]
                rp1 = ch["root_path"][-1]["pos"]
                w_x0, w_z0 = float(rp0[0]), float(rp0[2])
                w_x1, w_z1 = float(rp1[0]), float(rp1[2])
                cyaw = round(math.atan2(w_x1 - w_x0, w_z1 - w_z0), 5)
                eval_walk, progress_s, world_xz_at_s, y0_w, dist_tot = _s02_walk_eval_factory(w_x0, w_z0, w_x1, w_z1, dur)
                anchor_pos = np.array([w_x0, y0_w, w_z0], dtype=float)
                light_center = np.array([0.5 * (w_x0 + w_x1), y0_w + 0.50, 0.5 * (w_z0 + w_z1)], dtype=float)
                s02_helpers = {"progress_s": progress_s, "world_xz_at_s": world_xz_at_s}
                rel_air_vel = (0.0, 0.0, -(dist_tot / dur))  # forward walk creates rearward relative airflow!
            else:
                anchor_pos = np.array(ch["key_pos"], dtype=float)
                cyaw = float(ch["key_yaw"])
                light_center = anchor_pos.copy()
                rel_air_vel = (0.0, 0.0, 0.0)

            local_wind = _rotate_wind_to_local(shot_wind_world, cyaw)
            w_env = wind_envelopes.get(sid, (1.0, 1.0))

            sig = json.dumps({
                "v": 1, "sid": sid, "F": f_bake, "poses": ch["pose_keyframes"],
                "yaw": round(cyaw, 5), "wind": local_wind, "w_env": w_env, "rel": rel_air_vel,
            }, sort_keys=True)
            bhash = hashlib.sha1(sig.encode()).hexdigest()[:12]

            cache_ok = False
            if not force_bake and ronin_vc.exists() and scarf_vc.exists() and meta_vc.exists():
                try:
                    bm = json.loads(meta_vc.read_text(encoding="utf-8"))
                    rh = read_vcache_header(ronin_vc)
                    sh = read_vcache_header(scarf_vc)
                    if (bm.get("hash") == bhash and rh["vertex_count"] == ronin_verts
                            and rh["frame_count"] == f_bake and sh["vertex_count"] == scarf_verts
                            and sh["frame_count"] == f_bake):
                        bake_report[sid] = {**bm, "cache_hit": True}
                        cache_ok = True
                        log(f"[phase4] {sid} cache hit ({f_bake}f, floor={bm['floor_mm']:.2f}mm)")
                except Exception:  # noqa: BLE001
                    cache_ok = False

            if not cache_ok:
                # Build pose evaluator for static-anchor shots (`Clip` + `RONIN_JOINT_DELAY` + subtle gale sway)
                if sid != "S02":
                    pose_keys = sorted(
                        [{"frame": int(round(float(pk["t_sec"]) * FPS)),
                          "angles": _pose_arr(pk["pose"]),
                          "ease": str(pk.get("ease", "hermite"))}
                         for pk in ch["pose_keyframes"]],
                        key=lambda x: x["frame"],
                    )
                    if pose_keys[0]["frame"] > 0:
                        pose_keys.insert(0, {**pose_keys[0], "frame": 0})
                    if pose_keys[-1]["frame"] < f_bake:
                        pose_keys.append({**pose_keys[-1], "frame": f_bake})

                    base_ch, delay_ch = {}, {}
                    for ji, (jname, _, _) in enumerate(JOINT_SPEC):
                        for ax in range(3):
                            ck = f"{ji}_{ax}"
                            base_ch[ck] = float(pose_keys[0]["angles"][ji, ax])
                            if jname in RONIN_JOINT_DELAY:
                                delay_ch[ck] = RONIN_JOINT_DELAY[jname]
                    clip = Clip(sid_lo, max((f_bake - 1) * dt, dt), base_ch, delay=delay_ch, loop=False, fps=float(FPS))
                    for pk in pose_keys:
                        t_k = pk["frame"] * dt
                        mode = "ease" if pk["ease"] in ("hermite", "ease") else "auto"
                        kv = {f"{ji}_{ax}": float(pk["angles"][ji, ax]) for ji in range(len(JOINT_SPEC)) for ax in range(3)}
                        clip.k(t_k, mode, **kv)

                    # Subtle gale torso lean/micro-sway amplitude scaled by wind speed (0 on S04 stillness!)
                    gale_sway = max(0.0, (float(env["wind_speed"]) - 8.0) / 14.0)

                    def eval_static(t_sec: float, _clip=clip, _gale=gale_sway, _sid=sid):
                        ang = np.zeros((len(JOINT_SPEC), 3), dtype=np.float64)
                        for ji in range(len(JOINT_SPEC)):
                            for ax in range(3):
                                ang[ji, ax] = _clip.value(f"{ji}_{ax}", t_sec)
                        br = math.sin(t_sec * 2.0 * math.pi * 0.26)
                        ang[JOINT_INDEX["chest"], 0] += -1.1 * br
                        ang[JOINT_INDEX["L_shoulder"], 2] += 0.85 * br
                        ang[JOINT_INDEX["R_shoulder"], 2] += -0.85 * br
                        ang[JOINT_INDEX["head"], 0] += 0.55 * br
                        # Subtle wind buffeting & gaze head-follow on S04 stillness
                        if _sid == "S04":
                            ang[JOINT_INDEX["head"], 1] += 3.2 * math.sin(t_sec * 0.62 - 0.6)
                            ang[JOINT_INDEX["neck"], 1] += 1.4 * math.sin(t_sec * 0.62 - 0.8)
                        elif _gale > 0.05:
                            gust_w = math.sin(t_sec * 2.9) * 0.6 + math.sin(t_sec * 5.1 + 1.1) * 0.4
                            ang[JOINT_INDEX["spine"], 2] += 1.2 * _gale * gust_w
                            ang[JOINT_INDEX["chest"], 2] += 1.6 * _gale * gust_w
                            ang[JOINT_INDEX["head"], 2] += -0.8 * _gale * gust_w
                        root_off = np.array([math.sin(t_sec * 1.05) * 0.005, -0.012 + 0.004 * br, 0.0], dtype=np.float64)
                        return ang, root_off, None, 0.0

                # Initialize Verlet back-hair chains & run exact 24-frame pre-roll!
                chains_state = []
                for hc_def in verlet_chains:
                    nodes = hc_def["rest_nodes"].copy()
                    seg_lens = [max(float(np.linalg.norm(nodes[k] - nodes[k - 1])), 1e-4) for k in range(1, len(nodes))]
                    chains_state.append({**hc_def, "cur": nodes.copy(), "prev": nodes.copy(), "seg_lens": seg_lens})

                ang0, roff0, ik0, _ = eval_walk(0.0) if sid == "S02" else eval_static(0.0)
                _, _, sm0 = _solve_fk(ang0, roff0, enable_leg_ik=True, leg_ik_targets=ik0)
                hc0 = (sm0[5, :3, :3] @ np.array([0.0, 1.616, 0.022])) + sm0[5, :3, 3]
                for pre in range(PREROLL_FRAMES):
                    _step_back_hair(chains_state, sm0, hc0, -(PREROLL_FRAMES - pre) * dt, dt, local_wind, w_env[0])

                frames_pos = np.empty((f_bake, ronin_verts, 3), dtype=np.float32)
                joint_pos_seq = np.empty((f_bake, len(JOINT_SPEC), 3), dtype=np.float32)
                skin_mat_seq = np.empty((f_bake, len(JOINT_SPEC), 4, 4), dtype=np.float32)
                floor_y_seq = np.zeros(f_bake, dtype=np.float64)

                for f in range(f_bake):
                    t = f * dt
                    u_f = f / max(f_bake - 1, 1)
                    w_mul = w_env[0] + (w_env[1] - w_env[0]) * (u_f * u_f * (3.0 - 2.0 * u_f))
                    ang, roff, ik_tgt, fl_y = eval_walk(t) if sid == "S02" else eval_static(t)
                    floor_y_seq[f] = fl_y
                    _, wp, sM = _solve_fk(ang, roff, enable_leg_ik=True, leg_ik_targets=ik_tgt)
                    joint_pos_seq[f] = wp
                    skin_mat_seq[f] = sM
                    hc = (sM[5, :3, :3] @ np.array([0.0, 1.616, 0.022])) + sM[5, :3, 3]
                    _step_back_hair(chains_state, sM, hc, t, dt, local_wind, w_mul)

                    for p, (off, cnt), (j_idx, j_w) in zip(prims_raw, part_offsets, weights):
                        rp = p["pos"]
                        M0, M1 = sM[j_idx[:, 0]], sM[j_idx[:, 1]]
                        p0 = np.einsum("vij,vj->vi", M0[:, :3, :3], rp) + M0[:, :3, 3]
                        p1 = np.einsum("vij,vj->vi", M1[:, :3, :3], rp) + M1[:, :3, 3]
                        frames_pos[f, off:off + cnt] = (p0 * j_w[:, 0:1] + p1 * j_w[:, 1:2]).astype(np.float32)

                    for st in chains_state:
                        rv = _reconstruct_lock_verts(st["cur"], st["widths"], st["thickness"])
                        s0 = hair_part_off + st["v_start"]
                        frames_pos[f, s0:s0 + st["v_count"]] = rv.astype(np.float32)

                # Grounding QA check: measure exact world clearance relative to terrain (or local y=0 on flat anchor)
                if sid == "S02":
                    # Check lowest vertices each frame against exact world terrain surface!
                    cy_c, sy_c = math.cos(cyaw), math.sin(cyaw)
                    min_clr = 1e9
                    for f in range(f_bake):
                        vp = frames_pos[f]
                        # Evaluate bottom 300 vertices (feet & waraji soles) in world space
                        low_i = np.argpartition(vp[:, 1], 300)[:300]
                        lv = vp[low_i]
                        wx_v = anchor_pos[0] + cy_c * lv[:, 0] + sy_c * lv[:, 2]
                        wy_v = anchor_pos[1] + lv[:, 1]
                        wz_v = anchor_pos[2] - sy_c * lv[:, 0] + cy_c * lv[:, 2]
                        th_v, _ = tsushima_terrain_field(wx_v, wz_v)
                        min_clr = min(min_clr, float(np.min(wy_v - (th_v - 0.004))))
                    floor_mm = round(min_clr * 1000.0, 2)
                else:
                    floor_mm = round(float(frames_pos[:, :, 1].min()) * 1000.0, 2)

                if not np.all(np.isfinite(frames_pos)):
                    raise RuntimeError(f"{sid} ronin vcache contains NaN/Inf!")
                if floor_mm < -5.0:
                    raise RuntimeError(f"{sid} floor gate failed: min clearance = {floor_mm} mm (< -5.0 mm)")

                write_vcache(ronin_vc, frames_pos, fps=float(FPS), flags=0)

                # Bake full-length crimson scarf Verlet with 24-frame pre-roll!
                scarf_frames = _bake_shot_scarf_verlet(
                    scarf_p0["pos"], scarf_p0["idx"], scarf_sim_meta,
                    joint_pos_seq, skin_mat_seq, capsules_arr,
                    local_wind, float(FPS), wind_env=w_env, preroll=PREROLL_FRAMES,
                    local_rel_vel=rel_air_vel, floor_y_seq=floor_y_seq,
                )
                if not np.all(np.isfinite(scarf_frames)):
                    raise RuntimeError(f"{sid} scarf vcache contains NaN/Inf!")
                write_vcache(scarf_vc, scarf_frames, fps=float(FPS), flags=0)

                # Exact header & byte-size parity verification
                rh = read_vcache_header(ronin_vc)
                sh = read_vcache_header(scarf_vc)
                assert rh["vertex_count"] == ronin_verts and rh["frame_count"] == f_bake
                assert sh["vertex_count"] == scarf_verts and sh["frame_count"] == f_bake
                assert ronin_vc.stat().st_size == 24 + f_bake * ronin_verts * 12
                assert scarf_vc.stat().st_size == 24 + f_bake * scarf_verts * 12

                bm = {
                    "hash": bhash, "ronin_vcache": _rel(ronin_vc, root), "scarf_vcache": _rel(scarf_vc, root),
                    "frame_count": f_bake, "shot_frames": nf, "preroll": PREROLL_FRAMES,
                    "ronin_verts": ronin_verts, "scarf_verts": scarf_verts,
                    "floor_mm": floor_mm, "finite": True, "cache_hit": False,
                }
                meta_vc.write_text(json.dumps(bm, indent=1), encoding="utf-8")
                bake_report[sid] = bm
                log(f"[phase4] baked {sid}: {nf}f (+{TAIL_PAD_FRAMES} pad, {PREROLL_FRAMES}f pre-roll) | "
                    f"ronin={ronin_verts}v scarf={scarf_verts}v | floor={floor_mm:+.2f}mm | wind={env['wind_speed']}m/s OK")

            # Wire ronin + scarf materials & draws into manifest
            cname, clname = "film01_p4_ronin", "film01_p4_scarf"
            _add_ronin_materials(m, fabrics, cname, clname, _rel(ronin_glb, root), _rel(scarf_glb, root))
            cxf = trs(anchor_pos, yaw=cyaw, scale=1.0)
            draws.extend([
                {"mesh": cname, "material": cname, "instances": [cxf],
                 "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9,
                 "vcache": _rel(ronin_vc, root)},
                {"mesh": clname, "material": clname, "instances": [cxf],
                 "float_on_ocean": False, "visible_from": 0.0, "visible_until": 1e9,
                 "vcache": _rel(scarf_vc, root)},
            ])

            # Dense 48 Hz face emotions with natural ~0.14s blinks & micro-saccades
            face_emotions = [_build_shot_face_track(shot, nf, float(FPS), seed=100 + idx * 31)]

            # Subtle golden-hour bounce fill (slightly wider radius on S02 to cover full 5.5m walk path)
            l_rad = 22.0 if sid == "S02" else 16.0
            extra_lights = [
                {"pos": [round(float(light_center[0] - 2.0), 3), round(float(light_center[1] + 2.05), 3),
                         round(float(light_center[2] + 2.8), 3)],
                 "color": [1.0, 0.78, 0.56], "intensity": 26.0, "radius": l_rad, "flicker": 0.0, "start_time": 0.0, "beacon": False},
                {"pos": [round(float(light_center[0] + 2.2), 3), round(float(light_center[1] + 1.55), 3),
                         round(float(light_center[2] + 2.0), 3)],
                 "color": [0.58, 0.70, 0.92], "intensity": 8.0, "radius": l_rad, "flicker": 0.0, "start_time": 0.0, "beacon": False},
            ]

        # Build shot lighting & full-length Catmull-Rom camera
        lig = copy.deepcopy(base_lighting)
        sd = np.array(env["sun_dir"], dtype=float)
        sd /= np.linalg.norm(sd)
        lig["sun_dir"] = [round(float(x), 4) for x in sd]
        if extra_lights:
            lig["point_lights"] = list(lig.get("point_lights") or []) + extra_lights

        cam, _ = _build_shot_camera(shot, s02_helpers=s02_helpers)
        c_meta = shot["camera"]
        sh_entry = {
            "id": sid,
            "start_frame": 0,
            "frame_count": nf,
            "duration": round(dur, 5),
            "sim_time_scale": 1.0,
            "sim_prewarm": 0.0,
            "cam_clearance": 0.0,
            "sim_ramps": [],
            "subframes": 8,
            "shutter_angle": 180.0,
            "sun_jitter_deg": 0.53,
            "focal_mm": float(c_meta["focal_length_mm"]),
            "f_stop": float(c_meta["aperture_fstop"]),
            "focal_distance": cam["focal_distance"],
            "dutch_deg": float(c_meta["dutch_deg"]),
            "spring_shake_gain": float(c_meta.get("spring_shake_gain", 1.0)),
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
            sh_entry["face_emotions"] = face_emotions

        m["shots"] = [sh_entry]
        if volumetric_clouds is not None:
            m["volumetric_clouds"] = bool(volumetric_clouds)
            m["cloud_coverage"] = float(m.get("cloud_coverage", 0.52))
        if paint_mode:
            m["paint_mode"] = paint_mode
        if prof is not None:
            m = apply_profile_to_manifest(m, prof, override_res=bool(res or prof["name"] == "colab_overdrive"))
        mp = man_dir / f"{file_stem}.json"
        mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
        written_manifests[file_stem] = _rel(mp, root)

    assets.save()
    total_frames = sum(int(s["end_frame"] - s["start_frame"] + 1) for s in sb["shots"])
    assert total_frames == 1440, f"Expected 1440 frames, got {total_frames}"

    index_data = {
        "film_id": sb["film_id"],
        "title": sb["title"],
        "fps": FPS,
        "total_frames": total_frames,
        "duration_sec": total_frames / float(FPS),
        "manifests": written_manifests,
        "bakes": bake_report,
    }
    (out_p4 / "phase4_manifest_index.json").write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    log(f"[phase4] staged all 10 manifests ({total_frames} frames = {total_frames/FPS:.1f}s) -> {man_dir.relative_to(root)}")
    return index_data


def render_film01_phase4(
    root: Path,
    index_data: dict,
    profile_name: str | None = None,
    res: str | None = None,
    subframes: int | None = None,
    workers: str | None = None,
    validation: bool = False,
    log=print,
) -> dict:
    """Render all 10 staged Film 01 shots via active profile, mux Mixkit audio, and export final MP4."""
    import json as _json
    import subprocess as _sp

    root = Path(root).resolve()
    prof = resolve_profile(profile_name or "auto", res=res, subframes=subframes)
    exe = engine_binary_path(root / "engine_core" / "build")
    if not exe:
        raise RuntimeError("engine_core binary not found; build engine_core before rendering")
    tc = find_toolchain()
    env = runtime_env(tc)
    out_p4 = root / "output" / "film_01" / "04_renders"
    rep_dir = out_p4 / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    shot_reports = {}
    eff_workers = workers if workers is not None else prof["workers"]
    for stem, rel_man in sorted(index_data["manifests"].items()):
        man_path = root / rel_man
        manifest = _json.loads(man_path.read_text(encoding="utf-8"))
        shot_out = root / manifest["frames_dir"]
        shot_out.mkdir(parents=True, exist_ok=True)
        shot_rep = rep_dir / stem
        shot_rep.mkdir(parents=True, exist_ok=True)
        nf = int(manifest["total_frames"])
        base_cmd = [
            str(exe), "--scene", str(man_path), "--root", str(root),
            "--shaders", str(root / "engine_core" / "build" / "shaders"),
            "--out", str(shot_out),
            "--subframes", str(prof["subframes"]),
            "--shutter-angle", "180",
            "--profile", prof["name"],
            "--max-tex-size", str(prof["max_tex_size"]),
        ]
        if validation:
            base_cmd += ["--validation", "--fail-on-validation-error"]
        vr = run_parallel_render(
            exe=exe, manifest=manifest, out_dir=shot_rep, base_cmd=base_cmd,
            workers=eff_workers, vram_limit_gb=float(prof["vram_limit_gb"]),
            first_frame=0, last_frame=nf - 1, scale=1.0, readback_slots=4, env=env, log=log,
            hard_ceiling_mb=float(prof["hard_vram_ceiling_gb"]) * 1024.0,
            combined_target_mb=float(prof["combined_target_cap_gb"]) * 1024.0,
        )
        shot_reports[stem] = vr or {}

    # Concat rendered frames + mux Mixkit audio master
    concat_txt = out_p4 / "concat_1440.txt"
    lines = []
    for stem in sorted(index_data["manifests"].keys()):
        man = _json.loads((root / index_data["manifests"][stem]).read_text(encoding="utf-8"))
        sdir = (root / man["frames_dir"]).resolve()
        for f in range(int(man["total_frames"])):
            fp = (sdir / f"frame_{f:05d}.png").as_posix()
            lines.append(f"file '{fp}'\nduration {1.0 / FPS:.8f}\n")
    if lines:
        lines.append(lines[-1].splitlines()[0] + "\n")
    concat_txt.write_text("".join(lines), encoding="utf-8")

    audio_wav = out_p4 / "film01_mixkit_audio.wav"
    if not audio_wav.exists():
        try:
            from .film01_audio_mix import build_film01_audio
            build_film01_audio(root)
        except Exception as exc:  # noqa: BLE001
            log(f"[phase4] warning: Mixkit audio mix skipped ({exc})")

    w_out, h_out = prof["output_res"]
    final_mp4 = root / "output" / "film_01" / f"final_short_film_60s_{prof['name']}.mp4"
    ff_cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt)]
    if audio_wav.exists():
        ff_cmd += ["-i", str(audio_wav)]
    ff_cmd += [
        "-vf", f"scale={w_out}:{h_out}:flags=lanczos,cas=strength=0.22,fade=t=in:st=0:d=0.4,fade=t=out:st=58.8:d=1.2,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
    ]
    if audio_wav.exists():
        ff_cmd += ["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-shortest"]
    ff_cmd += ["-movflags", "+faststart", str(final_mp4)]
    _sp.run(ff_cmd, check=True)
    log(f"[phase4] final master encoded -> {final_mp4}")
    return {"profile": prof["name"], "final_mp4": str(final_mp4), "reports": shot_reports}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Film 01 Phase 4 Full-Length Animation Baker & Manifest Stager")
    ap.add_argument("--root", default=".")
    ap.add_argument("--force", action="store_true", help="Force re-bake of all .vcache files")
    ap.add_argument("--profile", choices=["auto", "local_4gb", "local_overdrive", "colab_overdrive"], default=None)
    ap.add_argument("--res", choices=["720p", "1080p", "4k"], default=None)
    ap.add_argument("--subframes", type=int, default=None)
    ap.add_argument("--workers", default=None)
    ap.add_argument("--volumetric-clouds", dest="volumetric_clouds", action="store_true", default=None)
    ap.add_argument("--paint-mode", choices=["off", "subtle_gouache", "impasto_oil"], default=None)
    ap.add_argument("--ez-tree", action="store_true", help="Use ez-tree hero maple GLB when available")
    ap.add_argument("--render", action="store_true", help="Execute full 10-shot render + Mixkit audio mux")
    ap.add_argument("--validation", action="store_true")
    args = ap.parse_args()
    idx_data = stage_film01_phase4(
        Path(args.root), force_bake=args.force, profile_name=args.profile,
        res=args.res, subframes=args.subframes, volumetric_clouds=args.volumetric_clouds,
        paint_mode=args.paint_mode, use_ez_tree=args.ez_tree,
    )
    if args.render:
        render_res = render_film01_phase4(
            Path(args.root), idx_data, profile_name=args.profile, res=args.res,
            subframes=args.subframes, workers=args.workers, validation=args.validation,
        )
        print(json.dumps(render_res, indent=2))
    else:
        print(json.dumps(idx_data, indent=2))
