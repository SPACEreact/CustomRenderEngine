"""Offline NeDO / XPBD Verlet Cloth-Cache Baker (Module 3).

Strictly offline pre-render utility (NEVER executes concurrently with Vulkan rendering) that takes:
  - Animated 18-bone character collider sequence (`char_colliders.npz` from `char_rig.py`),
  - Stylized samurai garment rest mesh (~3,200 tris: draped haori cloak + flowing crimson neck scarf),
  - Global Tsushima wind vector + gust parameters,
and bakes a binary `VCAC` vertex cache (`assets/cache/cloth_sim.vcache`) + base `.glb` whose
concatenated vertex count matches `engine_core/src/GltfLoader.cpp` bit-for-bit.

Backends (`--backend auto|nedo-wsl|verlet|colab-bundle`):
  1. `nedo-wsl`     : Invokes Linux CUDA 12 `zhojyu/nedo` inside WSL2 when installed (`NEDO_REPO` or `--nedo-dir`).
  2. `verlet`       : Immediate zero-install pure-NumPy vectorized XPBD/Verlet cloth solver with structural,
                      shear, and 2-hop bending constraints, aerodynamic wind drag+lift, and 18-bone capsule
                      collisions (default automatically on Windows when WSL2/CUDA/NeDO are not present).
  3. `colab-bundle` : Exports a turnkey Colab/WSL2 NeDO bake package (`garment_rest.obj`, `char_colliders.npz`,
                      `wind_config.json`, `run_nedo_bake.py`) that emits the exact same `VCAC` `.vcache`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .asset_pipeline.gltf_writer import glb_info, write_glb
from .asset_pipeline.meshes import compute_normals
from .char_rig import (
    JOINT_INDEX,
    JOINT_REST,
    glb_total_vertices,
    read_vcache_header,
    sample_tsushima_wind,
    write_vcache,
)


# ------------------------------------------------------ WSL2 / NeDO detection
def detect_nedo_wsl(nedo_dir: str | None = None) -> dict:
    """Read-only probe for WSL2 + Linux CUDA 12 + zhojyu/nedo."""
    wsl = shutil.which("wsl") or shutil.which("wsl.exe")
    if not wsl:
        return {"available": False, "reason": "wsl.exe not found"}
    try:
        r = subprocess.run([wsl, "-l", "-q"], capture_output=True, text=True, timeout=4)
        distros = [ln.strip().replace("\x00", "") for ln in (r.stdout or "").splitlines() if ln.strip().replace("\x00", "")]
        if r.returncode != 0 or not distros:
            return {"available": False, "reason": "WSL2 not installed (0 distros)"}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"WSL2 probe failed: {exc}"}

    repo = nedo_dir or os.environ.get("NEDO_REPO", "")
    if not repo:
        return {"available": False, "reason": f"WSL2 distros={distros} found, but NEDO_REPO not set"}
    try:
        chk = subprocess.run(
            [wsl, "bash", "-lc", f"test -d '{repo}' && python3 -c 'import torch; assert torch.cuda.is_available()'"],
            capture_output=True, text=True, timeout=8,
        )
        if chk.returncode == 0:
            return {"available": True, "wsl": wsl, "repo": repo, "distros": distros}
        return {"available": False, "reason": f"NeDO repo or Linux CUDA torch unavailable at {repo}"}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"NeDO WSL check failed: {exc}"}


def detect_nedo_linux_cuda(nedo_dir: str | None = None) -> dict:
    """Read-only probe for native Linux + CUDA 12 + zhojyu/nedo (Colab Pro+ L4/A100/G4)."""
    if platform.system() != "Linux":
        return {"available": False, "reason": f"host OS is {platform.system()} (native nedo-cuda requires Linux)"}

    candidates = [
        nedo_dir,
        os.environ.get("NEDO_REPO", ""),
        str(Path.cwd() / "third_party" / "nedo"),
        str(Path.cwd() / "tmp_refs" / "nedo"),
        "/content/nedo",
        "/opt/nedo",
    ]
    repo_path = next((Path(p) for p in candidates if p and (Path(p) / "rollout.py").exists()), None)
    if repo_path is None:
        return {"available": False, "reason": "zhojyu/nedo repository with rollout.py not found"}

    cuda_ok = False
    cuda_info = ""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=4)
        if r.returncode == 0 and r.stdout.strip():
            cuda_ok = True
            cuda_info = r.stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        pass

    if not cuda_ok:
        return {"available": False, "reason": "CUDA GPU not visible via nvidia-smi"}

    try:
        chk = subprocess.run(
            [sys.executable, "-c", "import torch; assert torch.cuda.is_available(), torch.__version__"],
            capture_output=True, text=True, timeout=8,
        )
        if chk.returncode != 0:
            return {"available": False, "reason": f"PyTorch CUDA unavailable: {(chk.stderr or chk.stdout).strip()}"}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"PyTorch CUDA probe failed: {exc}"}

    return {"available": True, "repo": str(repo_path), "gpu": cuda_info}


# ------------------------------------------- samurai cloak + scarf rest mesh
def _build_garment_rest() -> tuple[list[dict], list[dict], dict]:
    """Build 2-part stylized samurai haori cloak + flowing crimson neck scarf (~3,200 tris).

    Returns (prims_raw, mats, sim_meta) where sim_meta describes pinned vertex bindings and
    vectorized constraint edge color groups for blazing-fast XPBD/Verlet cloth simulation.
    """
    # ---- Part 0: Samurai Haori Cloak (36 cols x 32 rows -> 2,170 tris, open front, draped shoulders)
    nu_c, nv_c = 36, 32
    # Azimuth wraps around the back (-Z is pi/-pi) leaving front chest open (|az| >= 38 deg)
    az_span = math.radians(284.0)  # +38 deg (L chest lapel) around back to +322 deg (-38 deg R lapel)
    az_vals = math.radians(38.0) + np.linspace(0.0, az_span, nu_c)
    v_vals = np.linspace(0.0, 1.0, nv_c)  # 0 = pinned collar/shoulder yoke, 1 = flowing lower hem

    cP = np.zeros((nv_c, nu_c, 3), dtype=np.float64)
    cU = np.zeros((nv_c, nu_c, 2), dtype=np.float64)
    for iv, v in enumerate(v_vals):
        # Smooth anatomical drape profile: collar (y=1.46) -> broad shoulders (1.42) -> billowing flare (0.34)
        y = 1.465 - 1.12 * v
        # Horizontal radius expands from collar -> shoulders -> gentle A-line mantle flare
        shoulder_bump = math.exp(-(((v - 0.10) / 0.14) ** 2)) * 0.085
        rx = 0.125 + shoulder_bump + 0.24 * (v ** 0.82)
        rz = 0.105 + shoulder_bump * 0.55 + 0.18 * (v ** 0.85)
        # Subtle back drape offset so cloak hangs clear behind spine/pelvis
        z_shift = -0.025 - 0.065 * (v ** 1.1)
        for iu, az in enumerate(az_vals):
            sa, ca = math.sin(az), math.cos(az)
            # Subtle organic pleat waves along cloak hem
            pleat = 0.012 * math.sin(az * 7.0) * (v ** 1.2)
            x = sa * (rx + pleat)
            z = ca * (rz + pleat) + z_shift
            # Raise collar slightly near nape of neck (back ca < 0)
            y_adj = y + (0.028 * max(0.0, -ca) * (1.0 - v) ** 2)
            cP[iv, iu] = [x, y_adj, z]
            cU[iv, iu] = [iu / max(nu_c - 1, 1), v]

    c_idx = []
    for iv in range(nv_c - 1):
        for iu in range(nu_c - 1):
            a = iv * nu_c + iu
            b = a + 1
            c = a + nu_c
            d = c + 1
            c_idx.append([a, c, b])
            c_idx.append([b, c, d])
    cloak_pos = cP.reshape(-1, 3)
    cloak_uv = cU.reshape(-1, 2)
    cloak_idx = np.array(c_idx, dtype=np.int32)

    # Pin rows 0..1 of cloak to chest/L_shoulder/R_shoulder joints
    cloak_pin_mask = np.zeros(len(cloak_pos), dtype=bool)
    cloak_pin_joint = np.full(len(cloak_pos), JOINT_INDEX["chest"], dtype=np.int32)
    for iv in (0, 1):
        for iu in range(nu_c):
            vid = iv * nu_c + iu
            cloak_pin_mask[vid] = True
            px = cloak_pos[vid, 0]
            if px > 0.10:
                cloak_pin_joint[vid] = JOINT_INDEX["L_shoulder"]
            elif px < -0.10:
                cloak_pin_joint[vid] = JOINT_INDEX["R_shoulder"]
            else:
                cloak_pin_joint[vid] = JOINT_INDEX["chest"]

    # ---- Part 1: Iconic Crimson Samurai Neck Scarf (snug collar ring + 2 long fluttering ribbon tails!)
    scarf_parts_pos, scarf_parts_uv, scarf_parts_idx = [], [], []
    scarf_pin_masks, scarf_pin_joints = [], []
    scarf_grids: list[tuple[int, int, int]] = []  # (offset_in_total, nv, nu)
    total_off = len(cloak_pos)

    # 1a. Folded neck collar wrap (24 radial x 5 vertical rings, fully pinned to neck/chest so it never clips chin!)
    nu_w, nv_w = 24, 5
    wP = np.zeros((nv_w, nu_w, 3), dtype=np.float64)
    wU = np.zeros((nv_w, nu_w, 2), dtype=np.float64)
    for iv in range(nv_w):
        v = iv / (nv_w - 1)
        y = 1.435 + 0.068 * v
        r = 0.096 + 0.012 * math.sin(v * math.pi)
        for iu in range(nu_w):
            th = (2.0 * math.pi * iu) / nu_w
            wP[iv, iu] = [math.sin(th) * r, y + 0.008 * math.cos(th * 2.0), math.cos(th) * (r * 0.94) + 0.012]
            wU[iv, iu] = [iu / nu_w, v]
    w_idx = []
    for iv in range(nv_w - 1):
        for iu in range(nu_w):
            iun = (iu + 1) % nu_w
            a, b = iv * nu_w + iu, iv * nu_w + iun
            c, d = (iv + 1) * nu_w + iu, (iv + 1) * nu_w + iun
            w_idx.append([a, b, d])
            w_idx.append([a, d, c])
    scarf_parts_pos.append(wP.reshape(-1, 3))
    scarf_parts_uv.append(wU.reshape(-1, 2))
    scarf_parts_idx.append(np.array(w_idx, dtype=np.int32))
    scarf_pin_masks.append(np.ones(nv_w * nu_w, dtype=bool))
    scarf_pin_joints.append(np.full(nv_w * nu_w, JOINT_INDEX["neck"], dtype=np.int32))
    total_off += nv_w * nu_w

    # 1b. Two dramatic flowing scarf tails exiting from back-right/left collar and streaming downwind (+X)
    tail_specs = [
        # (attach_xyz, length_m, base_width, nu, nv)
        (np.array([ 0.045, 1.468, -0.088]), 1.12, 0.135, 7, 28),   # long upper hero scarf tail
        (np.array([-0.035, 1.448, -0.092]), 0.88, 0.115, 7, 22),   # secondary trailing tail
    ]
    local_scarf_off = nv_w * nu_w
    for attach, length, bw, nu_t, nv_t in tail_specs:
        tP = np.zeros((nv_t, nu_t, 3), dtype=np.float64)
        tU = np.zeros((nv_t, nu_t, 2), dtype=np.float64)
        for iv in range(nv_t):
            v = iv / (nv_t - 1)
            # Initial rest curve gently sweeping outward +X and downward so pre-roll starts smoothly
            cx = attach[0] + length * v * 0.72
            cy = attach[1] - length * v * 0.42 + 0.025 * math.sin(v * math.pi * 2.0)
            cz = attach[2] - 0.14 * (v ** 0.75) + 0.03 * math.sin(v * math.pi)
            w_cur = bw * (0.68 + 0.48 * v)  # graceful flare toward tail hem
            for iu in range(nu_t):
                u = iu / (nu_t - 1) - 0.5
                tP[iv, iu] = [cx, cy + u * w_cur * 0.78, cz + u * w_cur * 0.32]
                tU[iv, iu] = [iu / (nu_t - 1), v]
        t_idx = []
        for iv in range(nv_t - 1):
            for iu in range(nu_t - 1):
                a = iv * nu_t + iu
                b = a + 1
                c = a + nu_t
                d = c + 1
                t_idx.append([a, b, d])
                t_idx.append([a, d, c])
        scarf_parts_pos.append(tP.reshape(-1, 3))
        scarf_parts_uv.append(tU.reshape(-1, 2))
        scarf_parts_idx.append(np.array(t_idx, dtype=np.int32) + local_scarf_off)
        pm = np.zeros(nv_t * nu_t, dtype=bool)
        pm[:2 * nu_t] = True  # pin first 2 rows rigidly to neck collar knot
        scarf_pin_masks.append(pm)
        scarf_pin_joints.append(np.full(nv_t * nu_t, JOINT_INDEX["neck"], dtype=np.int32))
        scarf_grids.append((total_off, nv_t, nu_t))
        local_scarf_off += nv_t * nu_t
        total_off += nv_t * nu_t

    scarf_pos = np.concatenate(scarf_parts_pos, axis=0)
    scarf_uv = np.concatenate(scarf_parts_uv, axis=0)
    scarf_idx = np.concatenate(scarf_parts_idx, axis=0)

    prims_raw = [
        {"name": "samurai_cloak", "pos": cloak_pos, "uv": cloak_uv, "idx": cloak_idx, "material": 0},
        {"name": "samurai_scarf", "pos": scarf_pos, "uv": scarf_uv, "idx": scarf_idx, "material": 1},
    ]
    mats = [
        # Deep weathered charcoal-plum haori mantle (dramatic dark silhouette framing the bright SDF face!)
        {"name": "samurai_cloak", "base_color": (0.14, 0.11, 0.13, 1.0), "roughness": 0.82, "metallic": 0.0, "double_sided": True},
        # Iconic glowing vermilion-crimson neck scarf catching backlit golden-hour sun!
        {"name": "samurai_scarf", "base_color": (0.64, 0.09, 0.06, 1.0), "roughness": 0.72, "metallic": 0.0, "double_sided": True},
    ]

    pin_mask = np.concatenate([cloak_pin_mask] + scarf_pin_masks, axis=0)
    pin_joint = np.concatenate([cloak_pin_joint] + scarf_pin_joints, axis=0)
    # All simulated cloth grids: [(global_v_offset, nv, nu, stiffness_mul)]
    grids = [(0, nv_c, nu_c, 1.0)] + [(off, nv, nu, 0.92) for off, nv, nu in scarf_grids]
    sim_meta = {"pin_mask": pin_mask, "pin_joint": pin_joint, "grids": grids}
    return prims_raw, mats, sim_meta


# ---------------------------------- vectorized XPBD / Verlet cloth constraints
def _build_edge_groups(rest_pos: np.ndarray, grids: list[tuple[int, int, int, float]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Build non-overlapping edge groups (i0, i1, rest_len, compliance) for vectorized PBD relaxation."""
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []

    def add_group(pairs: list[tuple[int, int]], stiffness: float):
        if not pairs:
            return
        arr = np.array(pairs, dtype=np.int32)
        i0, i1 = arr[:, 0], arr[:, 1]
        L = np.linalg.norm(rest_pos[i1] - rest_pos[i0], axis=1)
        keep = L > 1e-6
        if np.any(keep):
            groups.append((i0[keep], i1[keep], L[keep], stiffness))

    for off, nv, nu, smul in grids:
        # Horizontal structural (even/odd col parity)
        for p in (0, 1):
            add_group([(off + r * nu + c, off + r * nu + c + 1)
                       for r in range(nv) for c in range(p, nu - 1, 2)], 0.95 * smul)
        # Vertical structural (even/odd row parity)
        for p in (0, 1):
            add_group([(off + r * nu + c, off + (r + 1) * nu + c)
                       for r in range(p, nv - 1, 2) for c in range(nu)], 0.98 * smul)
        # Diagonal shear constraints
        for p in (0, 1):
            add_group([(off + r * nu + c, off + (r + 1) * nu + c + 1)
                       for r in range(p, nv - 1, 2) for c in range(nu - 1)], 0.72 * smul)
            add_group([(off + r * nu + c + 1, off + (r + 1) * nu + c)
                       for r in range(p, nv - 1, 2) for c in range(nu - 1)], 0.72 * smul)
        # 2-hop bending constraints (prevents jagged accordion creases, yields broad painterly folds!)
        for p in (0, 1):
            add_group([(off + r * nu + c, off + r * nu + c + 2)
                       for r in range(nv) for c in range(p, nu - 2, 2)], 0.32 * smul)
            add_group([(off + r * nu + c, off + (r + 2) * nu + c)
                       for r in range(p, nv - 2, 2) for c in range(nu)], 0.32 * smul)
    return groups


def _project_capsules(pos: np.ndarray, free_idx: np.ndarray, joint_pos: np.ndarray,
                      capsules: np.ndarray, margin: float = 0.016) -> None:
    """Vectorized 18-bone capsule collision projection keeping cloak & scarf cleanly outside the character body."""
    P = pos[free_idx]
    for j0_f, j1_f, rad_f in capsules:
        j0, j1 = int(j0_f), int(j1_f)
        r = float(rad_f) + margin
        a = joint_pos[j0].astype(np.float64)
        b = joint_pos[j1].astype(np.float64)
        if j0 == 5 and j1 == 5:  # head sphere center slightly above neck-head pivot
            a = a + np.array([0.0, 0.032, 0.004])
            b = a
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 > 1e-8:
            t = np.clip(np.sum((P - a) * ab, axis=1) / ab2, 0.0, 1.0)
            closest = a + t[:, None] * ab[None, :]
        else:
            closest = np.broadcast_to(a, P.shape)
        diff = P - closest
        dist2 = np.sum(diff * diff, axis=1)
        hit = dist2 < (r * r)
        if np.any(hit):
            d = np.sqrt(np.maximum(dist2[hit], 1e-12))
            P[hit] = closest[hit] + diff[hit] * (r / d)[:, None]
    # Keep cloth above ground y = 0.03
    P[:, 1] = np.maximum(P[:, 1], 0.03)
    pos[free_idx] = P


def _bake_verlet_cloth(rest_pos: np.ndarray, all_tris: np.ndarray, sim_meta: dict,
                       coll_data: dict, wind_cfg: dict | None, fps: float) -> np.ndarray:
    """Run deterministic vectorized XPBD/Verlet cloth simulation across all frames (+ pre-roll)."""
    joint_pos_seq = coll_data["joint_pos"]     # (F, 18, 3)
    skin_mat_seq = coll_data["skin_mat"]       # (F, 18, 4, 4)
    capsules = coll_data["capsules"]           # (17, 3)
    F = len(joint_pos_seq)
    V = len(rest_pos)

    pin_mask = sim_meta["pin_mask"]
    pin_joint = sim_meta["pin_joint"]
    free_mask = ~pin_mask
    free_idx = np.nonzero(free_mask)[0]
    pin_idx = np.nonzero(pin_mask)[0]
    inv_mass = np.where(pin_mask, 0.0, 1.0)

    edge_groups = _build_edge_groups(rest_pos, sim_meta["grids"])
    # Precompute triangle vertex indices for aerodynamic surface wind lift+drag
    tri_a, tri_b, tri_c = all_tris[:, 0], all_tris[:, 1], all_tris[:, 2]

    # Per-vertex wind weight (allows calm chest lapel drape alongside strongly billowing rear tails!)
    if "wind_weights" in sim_meta and sim_meta["wind_weights"] is not None:
        wind_weight = np.asarray(sim_meta["wind_weights"], dtype=np.float64)
    else:
        n_cloak = sim_meta["grids"][0][1] * sim_meta["grids"][0][2]
        wind_weight = np.ones(V, dtype=np.float64)
        wind_weight[:n_cloak] = 0.92
        wind_weight[n_cloak:] = 1.48

    def pinned_targets(f_idx: int) -> np.ndarray:
        sM = skin_mat_seq[f_idx].astype(np.float64)
        M = sM[pin_joint[pin_idx]]
        rp = rest_pos[pin_idx]
        return np.einsum("vij,vj->vi", M[:, :3, :3], rp) + M[:, :3, 3]

    # Initialize at frame 0 pinned pose
    cur = rest_pos.copy()
    cur[pin_idx] = pinned_targets(0)
    prev = cur.copy()

    dt_frame = 1.0 / max(fps, 1.0)
    substeps = 8
    h = dt_frame / substeps
    grav = np.array([0.0, -9.81, 0.0], dtype=np.float64)

    def step_frame(f_idx: int, t_sec: float, wind_boost: float) -> None:
        nonlocal cur, prev
        jp = joint_pos_seq[f_idx]
        p_tgt = pinned_targets(f_idx)
        for s in range(substeps):
            t_sub = t_sec + (s / substeps) * dt_frame
            vel = (cur - prev) / h

            # Aerodynamic drag + flutter lift driven by Tsushima global wind field!
            wind_v, gust = sample_tsushima_wind(cur, t_sub, wind_cfg)
            wind_v = wind_v * wind_boost
            rel_v = wind_v - vel

            # Compute per-vertex approximate normals from triangles for realistic cloth sail-billowing
            e1 = cur[tri_b] - cur[tri_a]
            e2 = cur[tri_c] - cur[tri_a]
            tn = np.cross(e1, e2)
            vn = np.zeros_like(cur)
            np.add.at(vn, tri_a, tn)
            np.add.at(vn, tri_b, tn)
            np.add.at(vn, tri_c, tn)
            vnl = np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-6)
            vn /= vnl

            # Normal pressure + tangential skin friction drag -> crisp organic billowing ripples
            vn_dot = np.sum(rel_v * vn, axis=1, keepdims=True)
            aero = (vn * vn_dot * 1.15 + rel_v * 0.42) * wind_weight[:, None]
            # Clamp aerodynamic acceleration for unconditional numerical stability in storm gusts
            aero_mag = np.linalg.norm(aero, axis=1, keepdims=True)
            aero = np.where(aero_mag > 38.0, aero * (38.0 / np.maximum(aero_mag, 1e-6)), aero)

            nxt = cur + (cur - prev) * 0.982 + (grav[None, :] + aero) * (h * h)
            nxt[pin_idx] = p_tgt

            # 4 XPBD distance-constraint relaxation passes
            for _it in range(4):
                for i0, i1, rest_l, stiff in edge_groups:
                    d = nxt[i1] - nxt[i0]
                    dist = np.linalg.norm(d, axis=1)
                    w0 = inv_mass[i0]
                    w1 = inv_mass[i1]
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
            nxt[pin_idx] = p_tgt
            prev[:] = cur
            cur[:] = nxt

    # 28-frame warm-up at frame 0 pose so cloak & scarf already billow gracefully on frame 0!
    for pre in range(28):
        step_frame(0, -(28 - pre) * dt_frame, 1.0)

    out_frames = np.empty((F, V, 3), dtype=np.float32)
    for f in range(F):
        progress = f / max(F - 1, 1)
        # Wind gust surges smoothly during rage (frames 80-120) so cloak & scarf whip dramatically!
        wind_boost = 1.0 + 0.85 * max(0.0, min(1.0, (progress - 0.63) / 0.18))
        step_frame(f, f * dt_frame, wind_boost)
        out_frames[f] = cur.astype(np.float32)
    return out_frames


# -------------------------------------------- Colab / WSL2 NeDO bundle export
def export_nedo_colab_bundle(bundle_dir: Path, glb_prims: list[dict], coll_path: Path,
                             wind_cfg: dict | None, fps: float = 24.0) -> Path:
    """Export a self-contained WSL2 / Google Colab NeDO bake bundle outputting exact VCAC .vcache."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    # Write garment rest OBJ matching exact concatenated primitive vertex order
    obj_lines = ["# Samurai haori cloak + crimson scarf rest mesh (exact VCAC vertex order)\n"]
    v_off = 0
    for p in glb_prims:
        for v in p["pos"]:
            obj_lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in np.asarray(p["idx"]).reshape(-1, 3):
            obj_lines.append(f"f {t[0] + v_off + 1} {t[1] + v_off + 1} {t[2] + v_off + 1}\n")
        v_off += len(p["pos"])
    (bundle_dir / "garment_rest.obj").write_text("".join(obj_lines), encoding="utf-8")
    shutil.copy2(coll_path, bundle_dir / "char_colliders.npz")
    (bundle_dir / "wind_config.json").write_text(
        json.dumps({"fps": fps, "wind": wind_cfg or {}, "vertex_count": v_off}, indent=2),
        encoding="utf-8",
    )
    runner = '''"""Turnkey NeDO (zhojyu/nedo) Linux CUDA 12 / Google Colab Cloth -> VCAC .vcache Runner.

Usage on WSL2 Linux CUDA 12 or Google Colab (with zhojyu/nedo cloned & checkpoints downloaded):
    python3 run_nedo_bake.py --nedo-dir /path/to/nedo --out cloth_sim.vcache
Drop the resulting `cloth_sim.vcache` straight into `CustomRenderEngine/assets/cache/cloth_sim.vcache`.
"""
import argparse, json, struct, subprocess, sys
from pathlib import Path
import numpy as np

def write_vcache(path: Path, positions: np.ndarray, fps: float):
    arr = np.ascontiguousarray(positions, dtype="<f4")
    F, V, _ = arr.shape
    hdr = struct.pack("<4sIIIfI", b"VCAC", 1, V, F, float(fps), 0)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(arr.tobytes())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nedo-dir", required=True, help="Path to cloned zhojyu/nedo repository")
    ap.add_argument("--out", default="cloth_sim.vcache")
    args = ap.parse_args()
    cfg = json.loads(Path("wind_config.json").read_text())
    coll = np.load("char_colliders.npz")
    print(f"[nedo-bundle] garment verts={cfg['vertex_count']}, frames={len(coll['joint_pos'])}, fps={cfg['fps']}")
    print(f"[nedo-bundle] invoking NeDO in {args.nedo_dir} ...")
    # Hook for zhojyu/nedo rollout script -> expects (F, V, 3) float32 numpy array `cloth_frames.npy`
    rollout = Path(args.nedo_dir) / "rollout.py"
    if not rollout.exists():
        raise FileNotFoundError(f"Expected zhojyu/nedo rollout script at {rollout}")
    subprocess.run([sys.executable, str(rollout), "--garment", "garment_rest.obj",
                    "--colliders", "char_colliders.npz", "--wind", "wind_config.json",
                    "--out-npy", "cloth_frames.npy"], check=True)
    frames = np.load("cloth_frames.npy")
    assert frames.shape[1] == cfg["vertex_count"], f"vert mismatch: {frames.shape[1]} != {cfg['vertex_count']}"
    write_vcache(Path(args.out), frames, cfg["fps"])
    print(f"[nedo-bundle] wrote {args.out} ({frames.shape[0]} frames x {frames.shape[1]} verts)")

if __name__ == "__main__":
    main()
'''
    (bundle_dir / "run_nedo_bake.py").write_text(runner, encoding="utf-8")
    return bundle_dir


# ----------------------------------------------------------- main bake entry
def bake_cloth(out_dir: Path, colliders_path: Path, wind_cfg: dict | None = None,
               backend: str = "auto", nedo_dir: str | None = None,
               export_colab_dir: Path | None = None, name: str = "cloth_cloak",
               force: bool = False) -> dict:
    """Offline cloth bake producing `cloth_cloak.glb` + `cloth_sim.vcache` (strictly before Vulkan)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    colliders_path = Path(colliders_path).resolve()
    coll = np.load(colliders_path)
    fps = float(coll["fps"])
    frame_count = int(len(coll["joint_pos"]))

    probe_cuda = detect_nedo_linux_cuda(nedo_dir)
    probe = detect_nedo_wsl(nedo_dir)
    chosen = backend.lower()
    if chosen == "auto":
        if probe_cuda["available"]:
            chosen = "nedo-cuda"
        elif probe["available"]:
            chosen = "nedo-wsl"
        else:
            chosen = "verlet"
    elif chosen == "nedo-cuda" and not probe_cuda["available"]:
        raise RuntimeError(f"Requested backend='nedo-cuda', but probe failed: {probe_cuda['reason']}")
    elif chosen == "nedo-wsl" and not probe["available"]:
        chosen = "verlet"

    coll_hash = hashlib.sha1(colliders_path.read_bytes()).hexdigest()[:12]
    sig = json.dumps({"v": 2, "name": name, "coll": coll_hash, "wind": wind_cfg or {}, "be": chosen}, sort_keys=True)
    key = hashlib.sha1(sig.encode()).hexdigest()[:12]

    glb_path = out_dir / f"{name}.glb"
    vcache_path = out_dir / "cloth_sim.vcache"
    meta_path = out_dir / f"{name}_meta.json"

    if (not force and export_colab_dir is None and glb_path.exists() and vcache_path.exists() and meta_path.exists()):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("key") == key and read_vcache_header(vcache_path)["vertex_count"] == glb_total_vertices(glb_path):
                return {**meta, "cache_hit": True}
        except Exception:  # noqa: BLE001
            pass

    prims_raw, mats, sim_meta = _build_garment_rest()
    glb_prims = []
    all_pos = []
    all_tris = []
    v_off = 0
    for p in prims_raw:
        nrm = compute_normals(p["pos"], p["idx"])
        glb_prims.append({"pos": p["pos"], "nrm": nrm, "uv": p["uv"], "idx": p["idx"], "material": p["material"]})
        all_pos.append(p["pos"])
        all_tris.append(p["idx"] + v_off)
        v_off += len(p["pos"])

    write_glb(glb_path, glb_prims, mats)
    rest_pos = np.concatenate(all_pos, axis=0)
    tris = np.concatenate(all_tris, axis=0)
    total_verts = len(rest_pos)
    glb_v = glb_total_vertices(glb_path)
    if glb_v != total_verts:
        raise RuntimeError(f"cloth vertex mismatch: python={total_verts} vs glb={glb_v}")

    if export_colab_dir is not None or backend.lower() == "colab-bundle":
        bdir = Path(export_colab_dir) if export_colab_dir else (out_dir / "nedo_colab_bundle")
        export_nedo_colab_bundle(bdir, glb_prims, colliders_path, wind_cfg, fps)

    if chosen == "nedo-cuda" and probe_cuda["available"]:
        bdir = out_dir / f"nedo_cuda_work_{name}"
        export_nedo_colab_bundle(bdir, glb_prims, colliders_path, wind_cfg, fps)
        subprocess.run(
            [sys.executable, "run_nedo_bake.py", "--nedo-dir", probe_cuda["repo"], "--out", str(vcache_path)],
            cwd=str(bdir), check=True,
        )
    elif chosen == "nedo-wsl" and probe["available"]:
        bdir = out_dir / "nedo_wsl_work"
        export_nedo_colab_bundle(bdir, glb_prims, colliders_path, wind_cfg, fps)
        wsl_path = subprocess.check_output([probe["wsl"], "wslpath", "-u", str(bdir.resolve())], text=True).strip()
        subprocess.run([probe["wsl"], "bash", "-lc",
                        f"cd '{wsl_path}' && python3 run_nedo_bake.py --nedo-dir '{probe['repo']}' --out cloth_sim.vcache"],
                       check=True)
        shutil.copy2(bdir / "cloth_sim.vcache", vcache_path)
    else:
        frames_pos = _bake_verlet_cloth(rest_pos, tris, sim_meta, coll, wind_cfg, fps)
        write_vcache(vcache_path, frames_pos, flags=0)

    hdr = read_vcache_header(vcache_path)
    if hdr["vertex_count"] != glb_v:
        raise RuntimeError(f"cloth vcache mismatch: vcache={hdr['vertex_count']} vs glb={glb_v}")

    info = glb_info(glb_path)
    meta = {
        "key": key,
        "backend": chosen,
        "nedo_wsl_probe": probe.get("reason", "available"),
        "glb": str(glb_path),
        "vcache": str(vcache_path),
        "vertex_count": int(total_verts),
        "glb_vertex_count": int(glb_v),
        "frame_count": int(hdr["frame_count"]),
        "fps": float(hdr["fps"]),
        "triangles": int(info["triangles"]),
        "parts": [p["name"] for p in prims_raw],
        "bounds": {"min": info["min"], "max": info["max"]},
        "cache_hit": False,
    }
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


# ------------------------------------ Phase 2 Ronin Scarf (char_design_sheet)
def _build_ronin_scarf_rest(scarf_length: float = 1.18) -> tuple[list[dict], list[dict], dict]:
    """Thick multi-fold wrapped crimson-vermilion ronin neck scarf + front-left chest drape +
    two long weathered tattered trailing wind ribbons (matching `char_design_sheet.png`)."""
    parts_pos, parts_uv, parts_idx = [], [], []
    pin_masks, pin_joints = [], []
    grids: list[tuple[int, int, int, float]] = []
    v_off = 0

    # 1. Thick layered wrapped cowl collar around neck (32 radial x 9 rows with sculpted cloth folds!)
    nu_w, nv_w = 32, 9
    wP = np.zeros((nv_w, nu_w, 3), dtype=np.float64)
    wU = np.zeros((nv_w, nu_w, 2), dtype=np.float64)
    for iv in range(nv_w):
        v = iv / (nv_w - 1)
        y = 1.418 + 0.082 * v
        # Sculpted triple-fold scarf wrap profile (plump draped rings matching char_design_sheet!)
        fold_r = 0.014 * math.sin(v * math.pi * 2.6) + 0.016 * math.sin(v * math.pi)
        r_base = 0.092 + fold_r
        for iu in range(nu_w):
            th = (2.0 * math.pi * iu) / nu_w
            # Gentle diagonal drape dip toward front-center chest
            y_dip = -0.016 * max(0.0, math.cos(th)) * (1.0 - v * 0.6) + 0.008 * math.sin(th * 3.0 + v * 4.0)
            wP[iv, iu] = [math.sin(th) * (r_base * 1.08), y + y_dip, math.cos(th) * (r_base * 0.96) + 0.016]
            wU[iv, iu] = [(iu / nu_w) * 2.5, v]
    w_idx = []
    for iv in range(nv_w - 1):
        for iu in range(nu_w):
            iun = (iu + 1) % nu_w
            a, b = iv * nu_w + iu, iv * nu_w + iun
            c, d = (iv + 1) * nu_w + iu, (iv + 1) * nu_w + iun
            w_idx.append([a, b, d])
            w_idx.append([a, d, c])
    parts_pos.append(wP.reshape(-1, 3))
    parts_uv.append(wU.reshape(-1, 2))
    parts_idx.append(np.array(w_idx, dtype=np.int32))
    pin_masks.append(np.ones(nv_w * nu_w, dtype=bool))
    pin_joints.append(np.full(nv_w * nu_w, JOINT_INDEX["neck"], dtype=np.int32))
    v_off += nv_w * nu_w

    # 2. Front-left draped weathered chest scarf end hanging cleanly over left kimono lapel (matching design sheet!)
    nu_f, nv_f = 9, 18
    fP = np.zeros((nv_f, nu_f, 3), dtype=np.float64)
    fU = np.zeros((nv_f, nu_f, 2), dtype=np.float64)
    for iv in range(nv_f):
        v = iv / (nv_f - 1)
        cx = -0.072 - 0.022 * v
        cy = 1.435 - 0.36 * v
        cz = 0.118 + 0.032 * math.sin(v * math.pi * 0.7)
        w_cur = 0.068 + 0.026 * v
        for iu in range(nu_f):
            u = iu / (nu_f - 1) - 0.5
            # Tattered diagonal weathered hem notches at tip (v > 0.78)
            tatter = -0.045 * max(0.0, (v - 0.76) / 0.24) * (0.5 + 0.5 * math.sin(u * 14.0))
            fP[iv, iu] = [cx + u * w_cur, cy + tatter, cz + 0.008 * math.cos(u * 6.0)]
            fU[iv, iu] = [iu / (nu_f - 1), v]
    f_idx = []
    for iv in range(nv_f - 1):
        for iu in range(nu_f - 1):
            a = iv * nu_f + iu
            b, c, d = a + 1, a + nu_f, a + nu_f + 1
            f_idx.append([a, b, d])
            f_idx.append([a, d, c])
    parts_pos.append(fP.reshape(-1, 3))
    parts_uv.append(fU.reshape(-1, 2))
    parts_idx.append(np.array(f_idx, dtype=np.int32) + v_off)
    pm_f = np.zeros(nv_f * nu_f, dtype=bool)
    pm_f[:3 * nu_f] = True  # pin top rows neatly under collar wrap
    pin_masks.append(pm_f)
    pin_joints.append(np.full(nv_f * nu_f, JOINT_INDEX["chest"], dtype=np.int32))
    grids.append((v_off, nv_f, nu_f, 0.95))
    v_off += nv_f * nu_f

    # 3. TWO dramatic tattered wind-whipped trailing scarf ends streaming behind & downwind (+X, -Z)
    tail_specs = [
        # (attach_xyz, length_m, base_width, nu, nv)
        (np.array([-0.065, 1.455, -0.082]), scarf_length,        0.155, 9, 30),
        (np.array([ 0.015, 1.432, -0.090]), scarf_length * 0.80, 0.130, 8, 24),
    ]
    for attach, length, bw, nu_t, nv_t in tail_specs:
        tP = np.zeros((nv_t, nu_t, 3), dtype=np.float64)
        tU = np.zeros((nv_t, nu_t, 2), dtype=np.float64)
        for iv in range(nv_t):
            v = iv / (nv_t - 1)
            cx = attach[0] + length * v * 0.76
            cy = attach[1] - length * v * 0.40 + 0.025 * math.sin(v * math.pi * 2.0)
            cz = attach[2] - 0.16 * (v ** 0.75) + 0.03 * math.sin(v * math.pi)
            w_cur = bw * (0.62 + 0.56 * v)
            for iu in range(nu_t):
                u = iu / (nu_t - 1) - 0.5
                # Weathered tattered banner tips matching char_design_sheet.png!
                tatter_x = 0.08 * max(0.0, (v - 0.80) / 0.20) * math.sin(u * 16.0 + 0.8)
                tP[iv, iu] = [cx + tatter_x, cy + u * w_cur * 0.82, cz + u * w_cur * 0.30]
                tU[iv, iu] = [iu / (nu_t - 1), v * 1.8]
        t_idx = []
        for iv in range(nv_t - 1):
            for iu in range(nu_t - 1):
                a = iv * nu_t + iu
                b, c, d = a + 1, a + nu_t, a + nu_t + 1
                t_idx.append([a, b, d])
                t_idx.append([a, d, c])
        parts_pos.append(tP.reshape(-1, 3))
        parts_uv.append(tU.reshape(-1, 2))
        parts_idx.append(np.array(t_idx, dtype=np.int32) + v_off)
        pm_t = np.zeros(nv_t * nu_t, dtype=bool)
        pm_t[:2 * nu_t] = True
        pin_masks.append(pm_t)
        pin_joints.append(np.full(nv_t * nu_t, JOINT_INDEX["neck"], dtype=np.int32))
        grids.append((v_off, nv_t, nu_t, 0.92))
        v_off += nv_t * nu_t

    pos = np.concatenate(parts_pos, axis=0)
    uv = np.concatenate(parts_uv, axis=0)
    idx = np.concatenate(parts_idx, axis=0)
    # Keep front chest lapel drape calm & vertical while rear tattered tails billow dramatically!
    w_weights = np.full(len(pos), 1.45, dtype=np.float64)
    w_weights[:nv_w * nu_w] = 0.0
    w_weights[nv_w * nu_w : nv_w * nu_w + nv_f * nu_f] = 0.24
    prims_raw = [{"name": "ronin_scarf", "pos": pos, "uv": uv, "idx": idx, "material": 0}]
    mats = [{"name": "ronin_scarf", "base_color": (0.62, 0.14, 0.10, 1.0), "roughness": 0.74, "metallic": 0.0, "double_sided": True}]
    sim_meta = {
        "pin_mask": np.concatenate(pin_masks, axis=0),
        "pin_joint": np.concatenate(pin_joints, axis=0),
        "grids": grids,
        "wind_weights": w_weights,
    }
    return prims_raw, mats, sim_meta


def bake_ronin_scarf(out_dir: Path, colliders_path: Path, wind_cfg: dict | None = None,
                     scarf_length: float = 1.18, backend: str = "auto", nedo_dir: str | None = None,
                     name: str = "film01_cloth", force: bool = False) -> dict:
    """Bake draped multi-fold crimson ronin neck scarf + front lapel end + tattered trailing wind ribbons."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    colliders_path = Path(colliders_path).resolve()
    coll = np.load(colliders_path)
    fps = float(coll["fps"])

    probe_cuda = detect_nedo_linux_cuda(nedo_dir)
    probe = detect_nedo_wsl(nedo_dir)
    chosen = backend.lower()
    if chosen == "auto":
        if probe_cuda["available"]:
            chosen = "nedo-cuda"
        elif probe["available"]:
            chosen = "nedo-wsl"
        else:
            chosen = "verlet"
    elif chosen == "nedo-cuda" and not probe_cuda["available"]:
        raise RuntimeError(f"Requested backend='nedo-cuda', but probe failed: {probe_cuda['reason']}")
    elif chosen == "nedo-wsl" and not probe["available"]:
        chosen = "verlet"

    coll_hash = hashlib.sha1(colliders_path.read_bytes()).hexdigest()[:12]
    sig = json.dumps({"v": 1, "kind": "ronin_scarf", "name": name, "len": scarf_length,
                      "coll": coll_hash, "wind": wind_cfg or {}, "be": chosen}, sort_keys=True)
    key = hashlib.sha1(sig.encode()).hexdigest()[:12]
    glb_path = out_dir / f"{name}.glb"
    vcache_path = out_dir / f"{name}.vcache"
    meta_path = out_dir / f"{name}_meta.json"

    if not force and glb_path.exists() and vcache_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("key") == key and read_vcache_header(vcache_path)["vertex_count"] == glb_total_vertices(glb_path):
                return {**meta, "cache_hit": True}
        except Exception:  # noqa: BLE001
            pass

    prims_raw, mats, sim_meta = _build_ronin_scarf_rest(scarf_length=scarf_length)
    p0 = prims_raw[0]
    nrm = compute_normals(p0["pos"], p0["idx"])
    write_glb(glb_path, [{"pos": p0["pos"], "nrm": nrm, "uv": p0["uv"], "idx": p0["idx"], "material": 0}], mats)
    total_verts = len(p0["pos"])
    glb_v = glb_total_vertices(glb_path)
    if glb_v != total_verts:
        raise RuntimeError(f"ronin_scarf vertex mismatch: python={total_verts} vs glb={glb_v}")

    if chosen == "nedo-cuda" and probe_cuda["available"]:
        bdir = out_dir / f"nedo_cuda_work_{name}"
        export_nedo_colab_bundle(
            bdir,
            [{"pos": p0["pos"], "nrm": nrm, "uv": p0["uv"], "idx": p0["idx"], "material": 0}],
            colliders_path, wind_cfg, fps,
        )
        subprocess.run(
            [sys.executable, "run_nedo_bake.py", "--nedo-dir", probe_cuda["repo"], "--out", str(vcache_path)],
            cwd=str(bdir), check=True,
        )
    else:
        # Run vectorized XPBD Verlet cloth solver (keep collar & chest lapel serene, billow rear tails strongly!)
        frames_pos = _bake_verlet_cloth(p0["pos"], p0["idx"], sim_meta, coll, wind_cfg, fps)
        write_vcache(vcache_path, frames_pos, fps=fps, flags=0)

    hdr = read_vcache_header(vcache_path)
    if hdr["vertex_count"] != glb_v:
        raise RuntimeError(f"ronin_scarf vcache mismatch: {hdr['vertex_count']} != {glb_v}")
    info = glb_info(glb_path)
    meta = {
        "key": key,
        "backend": chosen,
        "glb": str(glb_path),
        "vcache": str(vcache_path),
        "vertex_count": int(total_verts),
        "glb_vertex_count": int(glb_v),
        "frame_count": int(hdr["frame_count"]),
        "fps": float(hdr["fps"]),
        "triangles": int(info["triangles"]),
        "parts": ["ronin_scarf"],
        "bounds": {"min": info["min"], "max": info["max"]},
        "cache_hit": False,
    }
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def bake_storyboard_cloth(storyboard_path: Path, out_dir: Path, backend: str = "auto",
                          nedo_dir: str | None = None, force: bool = False) -> list[dict]:
    """Batch-bake cloth .vcache caches for every shot referenced in a storyboard JSON."""
    sb = json.loads(Path(storyboard_path).read_text(encoding="utf-8"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wind_cfg = sb.get("wind") or {"dir": [0.92, 0.0, 0.38], "speed": 9.5, "gust_speed": 14.0, "gust_strength": 1.4}
    results = []
    seen_pairs: set[tuple[str, str]] = set()
    shots = sb.get("shots") or [{"id": "default_shot"}]
    for idx, sh in enumerate(shots):
        coll_cand = Path(sh.get("colliders") or (out_dir / "char_colliders.npz"))
        if not coll_cand.exists():
            alt = out_dir / "film01_colliders.npz"
            if alt.exists():
                coll_cand = alt
            else:
                continue
        cname = str(sh.get("cloth_name") or (f"shot_{idx + 1:02d}_cloth" if sh.get("colliders") else "film01_cloth"))
        key = (str(coll_cand.resolve()), cname)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        res = bake_ronin_scarf(
            out_dir, coll_cand, wind_cfg=sh.get("wind") or wind_cfg,
            backend=backend, nedo_dir=nedo_dir, name=cname, force=force,
        )
        results.append(res)
    if not results:
        default_coll = out_dir / "char_colliders.npz"
        if default_coll.exists():
            results.append(bake_cloth(out_dir, default_coll, wind_cfg=wind_cfg,
                                      backend=backend, nedo_dir=nedo_dir, force=force))
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Offline NeDO / XPBD Verlet cloth .vcache baker")
    ap.add_argument("--colliders", default="assets/cache/char_colliders.npz")
    ap.add_argument("--out", default="assets/cache")
    ap.add_argument("--backend", default="auto", choices=["auto", "nedo-cuda", "nedo-wsl", "verlet", "colab-bundle"])
    ap.add_argument("--nedo-dir", default=None)
    ap.add_argument("--export-colab-bundle", default=None)
    ap.add_argument("--storyboard", default=None, help="Batch bake all shots from storyboard.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.storyboard:
        res = bake_storyboard_cloth(Path(args.storyboard), Path(args.out), backend=args.backend,
                                    nedo_dir=args.nedo_dir, force=args.force)
    else:
        res = bake_cloth(
            Path(args.out), Path(args.colliders), backend=args.backend, nedo_dir=args.nedo_dir,
            export_colab_dir=Path(args.export_colab_bundle) if args.export_colab_bundle else None,
            force=args.force,
        )
    print(json.dumps(res, indent=2))
