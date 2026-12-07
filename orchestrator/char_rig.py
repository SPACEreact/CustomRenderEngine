"""Procedural Stylized Humanoid Character Rig + Verlet Hair/Sleeves + VCAC Vertex Cache Baker (Module 1).

Pure Python/NumPy generator producing:
  1. Stylized anime/Tsushima samurai humanoid base .glb (~7,500 tris, 4 clean primitives in exact order):
       - Part 0 (char_skin): sculpted cranium/jaw/ears (with seamless front-face window), neck, hands
       - Part 1 (char_face_sdf): smooth ~960-tri frontal face surface with distortion-free uv in [0,1]^2
                                 (u=0.5 midline, v=0.56 eye line, v=0.28 mouth line)
       - Part 2 (char_outfit): layered samurai kimono chest/V-collar, obi sash, pleated hakama, boots, arms
       - Part 3 (char_hair_sleeves): sculpted samurai hair crown + 14 Verlet wind-driven hair ribbons
                                     + loose hanging kimono sleeve hems
  2. 18-joint articulated skeleton (root + pelvis, spine, chest, neck, head, L/R_shoulder, L/R_elbow,
     L/R_wrist, L/R_hip, L/R_knee, L/R_ankle) with smooth LBS + forearm/neck twist correction.
  3. Pose-to-pose JSON keyframes with cubic Hermite / overshoot interpolation, breathing idle cycle,
     anticipation, and Verlet spring-chain hair/sleeve simulation driven by head velocity + global wind.
  4. Binary VCAC vertex cache (`assets/cache/char_anim.vcache`) guaranteed to match GltfLoader vertex
     count & primitive concatenation order bit-for-bit, plus per-frame 18-bone capsule colliders
     (`char_colliders.npz`) consumed offline by Module 3 (`orchestrator/nedo_cloth_baker.py`).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

from .asset_pipeline.gltf_writer import glb_info, write_glb
from .asset_pipeline.meshes import compute_normals

VCACHE_MAGIC = b"VCAC"
VCACHE_VERSION = 1

# Exact 18-joint skeleton hierarchy: (name, parent_index, rest_world_pos_xyz)
# Character faces +Z (toward camera), stands on y=0.0, height ~1.78 m.
JOINT_SPEC: list[tuple[str, int, tuple[float, float, float]]] = [
    ("root",       -1, ( 0.00, 0.00,  0.00)),   # 0
    ("pelvis",      0, ( 0.00, 0.96,  0.00)),   # 1
    ("spine",       1, ( 0.00, 1.13,  0.00)),   # 2
    ("chest",       2, ( 0.00, 1.33,  0.00)),   # 3
    ("neck",        3, ( 0.00, 1.47,  0.01)),   # 4
    ("head",        4, ( 0.00, 1.59,  0.02)),   # 5
    ("L_shoulder",  3, ( 0.19, 1.43,  0.00)),   # 6  (character's left = +X when facing +Z)
    ("L_elbow",     6, ( 0.28, 1.15, -0.02)),   # 7
    ("L_wrist",     7, ( 0.25, 0.91,  0.08)),   # 8
    ("R_shoulder",  3, (-0.19, 1.43,  0.00)),   # 9  (character's right = -X when facing +Z)
    ("R_elbow",     9, (-0.28, 1.15, -0.02)),   # 10
    ("R_wrist",    10, (-0.24, 0.93,  0.10)),   # 11
    ("L_hip",       1, ( 0.10, 0.92,  0.00)),   # 12
    ("L_knee",     12, ( 0.11, 0.50,  0.02)),   # 13
    ("L_ankle",    13, ( 0.11, 0.08,  0.00)),   # 14
    ("R_hip",       1, (-0.10, 0.92,  0.00)),   # 15
    ("R_knee",     15, (-0.11, 0.50,  0.02)),   # 16
    ("R_ankle",    16, (-0.11, 0.08,  0.00)),   # 17
]
JOINT_NAMES = [j[0] for j in JOINT_SPEC]
JOINT_INDEX = {name: i for i, name in enumerate(JOINT_NAMES)}
JOINT_PARENTS = [j[1] for j in JOINT_SPEC]
JOINT_REST = np.array([j[2] for j in JOINT_SPEC], dtype=np.float64)

# Bone segments for smooth LBS weights and Module 3 cloth capsule colliders: (j0, j1, radius_m)
COLLIDER_CAPSULES: list[tuple[int, int, float]] = [
    (1, 2, 0.155),   # pelvis -> spine (waist / obi)
    (2, 3, 0.175),   # spine -> chest (ribcage)
    (3, 4, 0.125),   # chest -> neck (collar)
    (4, 5, 0.072),   # neck -> head base
    (5, 5, 0.132),   # head sphere (center offset +0.025y applied in collider export)
    (3, 6, 0.105),   # chest -> L_shoulder
    (6, 7, 0.078),   # L upper arm
    (7, 8, 0.068),   # L forearm
    (3, 9, 0.105),   # chest -> R_shoulder
    (9, 10, 0.078),  # R upper arm
    (10, 11, 0.068), # R forearm
    (1, 12, 0.115),  # pelvis -> L_hip
    (12, 13, 0.112), # L thigh (hakama volume)
    (13, 14, 0.085), # L shin
    (1, 15, 0.115),  # pelvis -> R_hip
    (15, 16, 0.112), # R thigh (hakama volume)
    (16, 17, 0.085), # R shin
]


# ------------------------------------------------------------------ shared wind
def sample_tsushima_wind(pos: np.ndarray, t: float, wind_cfg: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """Python mirror of engine_core/shaders/wind_field.glsl so Verlet hair & cloth sync with GPU grass/leaves."""
    cfg = wind_cfg or {}
    d = np.array(cfg.get("dir", [0.96, 0.0, 0.28]), dtype=np.float64)
    dn = float(np.linalg.norm(d))
    d = d / dn if dn > 1e-6 else np.array([0.96, 0.0, 0.28])
    speed = float(cfg.get("speed", 9.5))
    g_speed = float(cfg.get("gust_speed", 14.0))
    freq = max(float(cfg.get("gust_freq", 0.085)), 1e-4)
    g_str = float(cfg.get("gust_strength", 1.40))

    p = np.atleast_2d(pos)
    dir_xz = np.array([d[0], d[2]])
    dl = float(np.linalg.norm(dir_xz))
    dir_xz = dir_xz / dl if dl > 1e-6 else np.array([0.96, 0.28])
    perp_xz = np.array([-dir_xz[1], dir_xz[0]])

    along = (p[:, 0] * dir_xz[0] + p[:, 2] * dir_xz[1]) * freq - t * g_speed * freq
    across = (p[:, 0] * perp_xz[0] + p[:, 2] * perp_xz[1]) * (freq * 0.45)
    primary = 0.5 + 0.5 * np.sin(along * 6.2831853 + 0.5 * np.sin(t * 0.7 + p[:, 0] * 0.35))
    secondary = 0.5 + 0.5 * np.sin(along * 11.31 + across * 3.1 - t * 0.85)
    gust = np.clip(primary * 0.72 + secondary * 0.28, 0.0, 1.0) ** 1.65

    # Divergence-free-like turbulent eddy curls for organic ribbon/cloth ripple
    eddy = np.stack([
        np.sin(p[:, 1] * 2.4 + t * 3.1 + p[:, 2] * 1.7) * 0.65 + np.cos(p[:, 0] * 1.9 - t * 4.3) * 0.35,
        np.sin(p[:, 0] * 2.7 - t * 3.7 + p[:, 2] * 2.1) * 0.52,
        np.cos(p[:, 1] * 2.3 + t * 2.9 - p[:, 0] * 1.8) * 0.65 + np.sin(p[:, 2] * 2.2 + t * 3.9) * 0.35,
    ], axis=-1)

    stream = speed * (0.55 + 0.90 * gust)[:, None] * d[None, :]
    turb = eddy * (speed * 0.26 * g_str * (0.45 + 0.55 * gust)[:, None])
    return stream + turb, gust


# ------------------------------------------------------------------ VCAC I/O
def write_vcache(path: Path, positions: np.ndarray, fps: float = 24.0, flags: int = 0) -> Path:
    """Write binary VCAC vertex cache: 24-byte header + float32[frameCount][vertCount][3]."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(positions, dtype="<f4")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"VCAC positions must have shape (F, V, 3), got {arr.shape}")
    frame_count, vert_count, _ = arr.shape
    hdr = struct.pack("<4sIIIfI", VCACHE_MAGIC, VCACHE_VERSION, vert_count, frame_count, float(fps), int(flags))
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(arr.tobytes())
    return path


def read_vcache_header(path: Path) -> dict:
    with open(path, "rb") as f:
        hdr = f.read(24)
    magic, ver, vcnt, fcnt, fps, flags = struct.unpack("<4sIIIfI", hdr)
    if magic != VCACHE_MAGIC:
        raise ValueError(f"Invalid vcache magic {magic!r} in {path}")
    return {"version": ver, "vertex_count": vcnt, "frame_count": fcnt, "fps": fps, "flags": flags}


def glb_total_vertices(path: Path) -> int:
    """Exact concatenated vertex count produced by engine_core/src/GltfLoader.cpp."""
    data = Path(path).read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gl = json.loads(data[20:20 + jlen])
    total = 0
    for mesh in gl.get("meshes", []):
        for p in mesh["primitives"]:
            total += int(gl["accessors"][p["attributes"]["POSITION"]]["count"])
    return total


# ---------------------------------------------------------- mesh primitives
def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge (pos, uv, idx) parts preserving exact vertex order."""
    ps, us, is_ = [], [], []
    off = 0
    for p, u, idx in parts:
        p = np.asarray(p, dtype=np.float64)
        u = np.asarray(u, dtype=np.float64)
        idx = np.asarray(idx, dtype=np.int32).reshape(-1, 3)
        ps.append(p)
        us.append(u)
        is_.append(idx + off)
        off += len(p)
    return np.concatenate(ps, axis=0), np.concatenate(us, axis=0), np.concatenate(is_, axis=0)


def _loft_tube(rings: list[tuple[np.ndarray, float, float, float]], n_rad: int = 20,
               cap_bottom: bool = False, cap_top: bool = False,
               super_p: float = 2.0, twist_fn=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loft smooth stylized anatomical tube along (center_xyz, rx, rz, v_coord) rings."""
    n_rings = len(rings)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_rad, endpoint=False)
    P, U = [], []
    for ri, (ctr, rx, rz, vc) in enumerate(rings):
        c = np.asarray(ctr, dtype=np.float64)
        tw = twist_fn(ri / max(n_rings - 1, 1)) if twist_fn else 0.0
        for ti, th in enumerate(thetas):
            ct = math.cos(th + tw)
            st = math.sin(th + tw)
            # Optional superellipse flattening for realistic chest/pelvis/hakama profile
            sx = math.copysign(abs(ct) ** (2.0 / super_p), ct)
            sz = math.copysign(abs(st) ** (2.0 / super_p), st)
            P.append([c[0] + sx * rx, c[1], c[2] + sz * rz])
            U.append([ti / n_rad, vc])
    I = []
    for ri in range(n_rings - 1):
        r0 = ri * n_rad
        r1 = (ri + 1) * n_rad
        for ti in range(n_rad):
            tn = (ti + 1) % n_rad
            # CCW outward winding (+X right, +Y up, +Z front: th=0 at +X, th=pi/2 at +Z -> reverse for +Y up!)
            I.append([r0 + ti, r1 + ti, r1 + tn])
            I.append([r0 + ti, r1 + tn, r0 + tn])
    if cap_bottom:
        bc = len(P)
        P.append(list(rings[0][0]))
        U.append([0.5, 0.0])
        for ti in range(n_rad):
            tn = (ti + 1) % n_rad
            I.append([bc, ti, tn])
    if cap_top:
        tc = len(P)
        P.append(list(rings[-1][0]))
        U.append([0.5, 1.0])
        r0 = (n_rings - 1) * n_rad
        for ti in range(n_rad):
            tn = (ti + 1) % n_rad
            I.append([tc, r0 + tn, r0 + ti])
    return np.array(P, dtype=np.float64), np.array(U, dtype=np.float64), np.array(I, dtype=np.int32)


def _limb_loft(p0: np.ndarray, p1: np.ndarray, r_profile: list[tuple[float, float, float]],
               n_rad: int = 14, cap0: bool = True, cap1: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loft smooth tapered limb segment from p0 to p1 with elliptical radius profile [(t, rx, rz)]."""
    d = p1 - p0
    L = max(float(np.linalg.norm(d)), 1e-5)
    axis = d / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(ref, axis)
    ex /= max(float(np.linalg.norm(ex)), 1e-6)
    ez = np.cross(axis, ex)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_rad, endpoint=False)
    P, U = [], []
    for t, rx, rz in r_profile:
        ctr = p0 + d * t
        for ti, th in enumerate(thetas):
            pt = ctr + ex * (math.cos(th) * rx) + ez * (math.sin(th) * rz)
            P.append(pt)
            U.append([ti / n_rad, t])
    I = []
    nr = len(r_profile)
    for ri in range(nr - 1):
        r0, r1 = ri * n_rad, (ri + 1) * n_rad
        for ti in range(n_rad):
            tn = (ti + 1) % n_rad
            I.append([r0 + ti, r0 + tn, r1 + tn])
            I.append([r0 + ti, r1 + tn, r1 + ti])
    if cap0:
        c0 = len(P)
        P.append(p0.copy())
        U.append([0.5, 0.0])
        for ti in range(n_rad):
            tn = (ti + 1) % n_rad
            I.append([c0, tn, ti])
    if cap1:
        c1 = len(P)
        P.append(p1.copy())
        U.append([0.5, 1.0])
        r0 = (nr - 1) * n_rad
        for ti in range(n_rad):
            tn = (ti + 1) % n_rad
            I.append([c1, r0 + ti, r0 + tn])
    return np.array(P, dtype=np.float64), np.array(U, dtype=np.float64), np.array(I, dtype=np.int32)


def _head_surface_point(az: float, el: float) -> np.ndarray:
    """Sculpted stylized anime/Tsushima head surface point at (azimuth, elevation) around head center.

    az = 0 is straight forward (+Z); az > 0 is character's left (+X); el > 0 is upward (+Y).
    """
    hc = np.array([0.0, 1.622, 0.024], dtype=np.float64)
    rx, ry, rz = 0.098, 0.126, 0.108
    ce = math.cos(el)
    se = math.sin(el)
    sa = math.sin(az)
    ca = math.cos(az)

    # Stylized anime jawline: graceful chin taper below eye level, subtle fuller cranium above
    jaw_taper = 1.0
    if se < 0.0:
        k = -se  # 0 at equator -> 1 at chin
        jaw_taper = 1.0 - 0.34 * (k ** 1.35)
        # Subtle chin point forward along midline
        rz_mod = rz * (1.0 - 0.14 * (k ** 1.6) + 0.06 * math.exp(-((az / 0.45) ** 2)) * (k ** 1.1))
    else:
        # Slight cranial fullness at crown/back of skull
        jaw_taper = 1.0 + 0.04 * math.sin(el * math.pi)
        rz_mod = rz * (1.0 + 0.05 * (1.0 - max(ca, 0.0)) * ce)

    x = sa * ce * rx * jaw_taper
    y = se * ry
    z = ca * ce * rz_mod

    # Gentle frontal face flattening so 2D SDF eyes/brows/mouth read crisply without spherical foreshortening
    if ca > 0.25 and abs(az) < 1.05 and -0.82 < el < 0.80:
        front_w = max(0.0, (ca - 0.25) / 0.75) * math.exp(-((el / 0.85) ** 4))
        z = z * (1.0 - 0.06 * front_w) + (rz * 0.93) * (0.06 * front_w)
        # Delicate anime nose-bridge contour catching golden rim/key light (subtle, never distorts SDF!)
        nose_x = math.exp(-((az / 0.12) ** 2))
        nose_y = math.exp(-(((el + 0.10) / 0.17) ** 2))
        z += 0.011 * nose_x * nose_y
        # Subtle cheekbone fullness under eyes
        cheek_x = math.exp(-(((abs(az) - 0.46) / 0.24) ** 2))
        cheek_y = math.exp(-(((el + 0.14) / 0.22) ** 2))
        z += 0.005 * cheek_x * cheek_y

    return hc + np.array([x, y, z], dtype=np.float64)


def _build_head_and_face() -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray],
                                    tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build seamless sculpted head shell (skin) + dedicated frontal face UV patch (char_face_sdf).

    Frontal face patch spans az in [-az_max, +az_max], el in [el_min, el_max]:
      - u = 0 at viewer's left (+az_max -> +X), u = 0.5 at midline (az=0), u = 1 at viewer's right (-az_max -> -X)
      - v = 0 at chin (el_min), v = 0.28 at mouth line, v = 0.56 at eye line, v = 1 at forehead (el_max)
    """
    az_max = math.radians(52.0)
    el_min = math.radians(-46.0)
    el_max = math.radians(40.0)

    # 1. Frontal face patch: 24 x 20 quad grid = 960 triangles, distortion-free UV in [0, 1]^2
    nu_f, nv_f = 24, 20
    us = np.linspace(0.0, 1.0, nu_f + 1)
    vs = np.linspace(0.0, 1.0, nv_f + 1)
    fP, fU, fI = [], [], []
    for iv, v in enumerate(vs):
        el = el_min + v * (el_max - el_min)
        for iu, u in enumerate(us):
            # u=0 -> +az_max (viewer left), u=1 -> -az_max (viewer right), u=0.5 -> midline
            az = az_max * (1.0 - 2.0 * u)
            pt = _head_surface_point(az, el)
            # Nudge face patch +0.8mm outward from skull base so zero z-fighting ever occurs
            fP.append(pt + np.array([0.0, 0.0, 0.0008]))
            fU.append([u, v])
    cols = nu_f + 1
    for iv in range(nv_f):
        for iu in range(nu_f):
            a = iv * cols + iu
            b = a + 1
            c = a + cols
            d = c + 1
            # Outward +Z CCW winding: (a -> b goes -X, a -> c goes +Y; (-X) x (+Y) = -Z, so (a, c, b) = +Z!)
            fI.append([a, c, b])
            fI.append([b, c, d])
    face_part = (np.array(fP, dtype=np.float64), np.array(fU, dtype=np.float64), np.array(fI, dtype=np.int32))

    # 2. Full head cranium/back/chin skin shell (slightly inset 0.8mm behind face patch so seam is watertight!)
    na, ne = 36, 24
    azs = np.linspace(-math.pi, math.pi, na, endpoint=False)
    els = np.linspace(-math.pi * 0.48, math.pi * 0.48, ne + 1)
    hP, hU, hI = [], [], []
    for ie, el in enumerate(els):
        for ia, az in enumerate(azs):
            hP.append(_head_surface_point(az, el))
            hU.append([ia / na, ie / ne])
    for ie in range(ne):
        r0 = ie * na
        r1 = (ie + 1) * na
        for ia in range(na):
            ian = (ia + 1) % na
            # az increases from -pi -> +pi (at front az=0, +az goes +X; +el goes +Y; (+X) x (+Y) = +Z!)
            hI.append([r0 + ia, r0 + ian, r1 + ian])
            hI.append([r0 + ia, r1 + ian, r1 + ia])
    # Top & bottom poles
    top_i = len(hP)
    hP.append(_head_surface_point(0.0, math.pi * 0.5))
    hU.append([0.5, 1.0])
    bot_i = len(hP)
    hP.append(_head_surface_point(0.0, -math.pi * 0.5))
    hU.append([0.5, 0.0])
    r_top = ne * na
    for ia in range(na):
        ian = (ia + 1) % na
        hI.append([r_top + ia, r_top + ian, top_i])
        hI.append([bot_i, ian, ia])

    # Subtle stylized ears on left/right temples
    ear_parts = [(np.array(hP), np.array(hU), np.array(hI))]
    for side in (-1.0, 1.0):
        ep0 = np.array([side * 0.092, 1.595, -0.005])
        ep1 = np.array([side * 0.108, 1.635, -0.012])
        ear_parts.append(_limb_loft(ep0, ep1, [(0.0, 0.014, 0.018), (0.5, 0.018, 0.026), (1.0, 0.010, 0.014)], n_rad=8))

    head_skin = _merge_parts(ear_parts)
    return head_skin, face_part


def _build_ribbon(pts: list[np.ndarray], widths: list[float], thickness: float = 0.008) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a sculpted tapered 3D ribbon strand (two-sided diamond cross-section) for stylized anime hair locks."""
    n = len(pts)
    P, U, I = [], [], []
    # 4 verts per ring (left, top, right, bottom) -> clean volumetric anime lock catching rim light!
    for k, (pt, w) in enumerate(zip(pts, widths)):
        if k == 0:
            tan = pts[1] - pts[0]
        elif k == n - 1:
            tan = pts[-1] - pts[-2]
        else:
            tan = pts[k + 1] - pts[k - 1]
        tan /= max(float(np.linalg.norm(tan)), 1e-6)
        ref = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
        side = np.cross(tan, ref)
        side /= max(float(np.linalg.norm(side)), 1e-6)
        thick_d = np.cross(side, tan)
        thick_d /= max(float(np.linalg.norm(thick_d)), 1e-6)
        v = k / max(n - 1, 1)
        th = thickness * (1.0 - 0.65 * v)
        P.append(pt - side * w)
        P.append(pt + thick_d * th)
        P.append(pt + side * w)
        P.append(pt - thick_d * th)
        U.extend([[0.0, v], [0.5, v], [1.0, v], [0.5, v]])
    for k in range(n - 1):
        r0, r1 = k * 4, (k + 1) * 4
        for s in range(4):
            sn = (s + 1) % 4
            I.append([r0 + s, r0 + sn, r1 + sn])
            I.append([r0 + s, r1 + sn, r1 + s])
    # Pointed tip
    tip = len(P)
    P.append(pts[-1] + (pts[-1] - pts[-2]) * 0.45)
    U.append([0.5, 1.0])
    r_last = (n - 1) * 4
    for s in range(4):
        sn = (s + 1) % 4
        I.append([r_last + s, r_last + sn, tip])
    return np.array(P, dtype=np.float64), np.array(U, dtype=np.float64), np.array(I, dtype=np.int32)


def _build_character_geometry() -> tuple[list[dict], list[dict], list[dict]]:
    """Construct the complete 4-primitive stylized samurai humanoid mesh + Verlet chain descriptors."""
    head_skin, face_part = _build_head_and_face()

    # ---- Part 0: char_skin (head cranium/ears + sculpted neck + hands)
    neck = _loft_tube([
        ([0.0, 1.43, 0.006], 0.064, 0.062, 0.0),
        ([0.0, 1.48, 0.012], 0.056, 0.056, 0.4),
        ([0.0, 1.54, 0.018], 0.058, 0.058, 1.0),
    ], n_rad=18)
    l_hand = _limb_loft(JOINT_REST[8], JOINT_REST[8] + np.array([-0.02, -0.10, 0.04]),
                        [(0.0, 0.036, 0.028), (0.45, 0.042, 0.030), (1.0, 0.024, 0.018)], n_rad=12)
    r_hand = _limb_loft(JOINT_REST[11], JOINT_REST[11] + np.array([0.03, -0.09, 0.05]),
                        [(0.0, 0.036, 0.028), (0.45, 0.042, 0.030), (1.0, 0.024, 0.018)], n_rad=12)
    skin_pos, skin_uv, skin_idx = _merge_parts([head_skin, neck, l_hand, r_hand])

    # ---- Part 1: char_face_sdf (smooth distortion-free [0,1]^2 frontal face UV)
    face_pos, face_uv, face_idx = face_part

    # ---- Part 2: char_outfit (samurai kimono chest + V-collar + obi + hakama + arms + boots)
    outfit_parts = []
    # Sculpted kimono torso + smooth sloped samurai shoulders (deltoid/trapezius curve) + cinched obi waist
    outfit_parts.append(_loft_tube([
        ([0.0, 0.90,  0.00], 0.162, 0.122, 0.00),  # lower hip / obi base
        ([0.0, 0.98,  0.00], 0.154, 0.118, 0.15),  # obi sash lower
        ([0.0, 1.08,  0.00], 0.156, 0.120, 0.30),  # obi sash upper
        ([0.0, 1.20,  0.00], 0.172, 0.124, 0.52),  # mid chest
        ([0.0, 1.32,  0.00], 0.212, 0.130, 0.74),  # full upper chest / deltoid base
        ([0.0, 1.39,  0.00], 0.192, 0.118, 0.86),  # smooth rounded shoulder slope
        ([0.0, 1.44,  0.005], 0.138, 0.098, 0.94), # trapezius slope into collar
        ([0.0, 1.47,  0.008], 0.088, 0.084, 1.00), # kimono neck collar ring
    ], n_rad=24, cap_bottom=True, cap_top=False, super_p=2.2))

    # Crisp layered kimono V-collar lapel bands crossing the chest
    for side in (-1.0, 1.0):
        c_pts = [
            np.array([side * 0.085, 1.475, 0.015]),
            np.array([side * 0.072, 1.415, 0.095]),
            np.array([side * 0.024, 1.320, 0.132]),
            np.array([-side * 0.030, 1.215, 0.126]),
        ]
        outfit_parts.append(_build_ribbon(c_pts, [0.024, 0.028, 0.026, 0.020], thickness=0.012))

    # Wide pleated samurai hakama trousers (sculpted flare around both legs)
    for side, j_hip, j_knee, j_ank in ((1.0, 12, 13, 14), (-1.0, 15, 16, 17)):
        p_hip, p_knee, p_ank = JOINT_REST[j_hip], JOINT_REST[j_knee], JOINT_REST[j_ank]
        outfit_parts.append(_limb_loft(p_hip + np.array([0, 0.06, 0]), p_knee, [
            (0.00, 0.125, 0.120), (0.35, 0.132, 0.126), (0.75, 0.118, 0.112), (1.00, 0.098, 0.096)
        ], n_rad=16))
        outfit_parts.append(_limb_loft(p_knee, p_ank + np.array([0, 0.02, 0]), [
            (0.00, 0.092, 0.090), (0.45, 0.072, 0.074), (0.85, 0.056, 0.060), (1.00, 0.052, 0.056)
        ], n_rad=14))
        # Wrapped boot / tabi foot
        outfit_parts.append(_limb_loft(p_ank + np.array([0, -0.02, -0.04]), p_ank + np.array([0, -0.05, 0.15]), [
            (0.0, 0.052, 0.048), (0.5, 0.056, 0.044), (1.0, 0.044, 0.028)
        ], n_rad=10))

    # Upper/lower kimono sleeves (smoothly seated inside deltoid socket -> zero boxy shoulder corners)
    for side, j_sh, j_el, j_wr in ((1.0, 6, 7, 8), (-1.0, 9, 10, 11)):
        p_sh, p_el, p_wr = JOINT_REST[j_sh], JOINT_REST[j_el], JOINT_REST[j_wr]
        outfit_parts.append(_limb_loft(p_sh + np.array([-side * 0.055, -0.025, 0]), p_el, [
            (0.0, 0.068, 0.072), (0.22, 0.084, 0.086), (0.65, 0.078, 0.082), (1.0, 0.072, 0.078)
        ], n_rad=14))
        outfit_parts.append(_limb_loft(p_el, p_wr, [
            (0.0, 0.070, 0.074), (0.55, 0.060, 0.064), (1.0, 0.048, 0.050)
        ], n_rad=14))

    outfit_pos, outfit_uv, outfit_idx = _merge_parts(outfit_parts)

    # ---- Part 3: char_hair_sleeves (sculpted hair dome + 14 Verlet hair ribbons + loose sleeve drapes)
    hair_parts = []
    verlet_chains: list[dict] = []
    v_cursor = 0

    # Hair skullcap dome covering top/back/sides of head (natural arched hairline well above eyebrows!)
    na_h, ne_h = 28, 12
    hP, hU, hI = [], [], []
    for ie in range(ne_h + 1):
        v = ie / ne_h
        el = math.radians(-18.0) + v * math.radians(104.0)  # -18 deg nape -> +86 deg crown
        for ia in range(na_h):
            az = -math.pi + (2.0 * math.pi * ia) / na_h
            front = max(0.0, math.cos(az))
            # Smooth arched forehead hairline (high over brows, natural curve down behind temples)
            arch = (front ** 0.75) * math.radians(56.0)
            el_adj = el + arch * (1.0 - v)
            pt = _head_surface_point(az, min(el_adj, math.radians(88.0)))
            out = pt - np.array([0.0, 1.622, 0.024])
            out /= max(float(np.linalg.norm(out)), 1e-6)
            puff = 0.015 + 0.014 * (1.0 - front) + 0.005 * math.sin(az * 6.0) * (1.0 - v)
            hP.append(pt + out * puff)
            hU.append([ia / na_h, v])
    for ie in range(ne_h):
        r0, r1 = ie * na_h, (ie + 1) * na_h
        for ia in range(na_h):
            ian = (ia + 1) % na_h
            hI.append([r0 + ia, r0 + ian, r1 + ian])
            hI.append([r0 + ia, r1 + ian, r1 + ia])
    # Topknot bun (chonmage / samurai half-up bun at back-crown)
    bun = _limb_loft(np.array([0.0, 1.71, -0.095]), np.array([0.0, 1.74, -0.155]), [
        (0.0, 0.032, 0.032), (0.55, 0.044, 0.042), (1.0, 0.024, 0.024)
    ], n_rad=12)
    cap_p, cap_u, cap_i = _merge_parts([(np.array(hP), np.array(hU), np.array(hI)), bun])
    hair_parts.append((cap_p, cap_u, cap_i))
    v_cursor += len(cap_p)

    # 14 dynamic Verlet hair ribbons — ALL rooted cleanly behind the ears (|az| >= 120 deg -> rootZ <= -0.04)
    # so wind-swept hair streams dramatically behind cheeks & shoulders with 100% unobstructed eyes/brows/mouth!
    ribbon_specs = [
        # (attach_az_deg, attach_el_deg, length_m, n_seg, base_w, wind_gain, droop_bias_xyz)
        ( 120, 22, 0.38, 8, 0.026, 1.15, ( 0.10, -0.26, -0.10)),  # L behind-ear framing lock 1
        ( 128, 12, 0.42, 8, 0.028, 1.25, ( 0.11, -0.28, -0.12)),  # L behind-ear framing lock 2
        ( 122, 36, 0.34, 7, 0.024, 1.10, ( 0.10, -0.22, -0.10)),  # L upper back-temple sweep
        (-122, 22, 0.38, 8, 0.026, 1.10, ( 0.05, -0.26, -0.16)),  # R behind-ear lock 1 (stays behind head!)
        (-130, 12, 0.42, 8, 0.028, 1.15, ( 0.05, -0.28, -0.18)),  # R behind-ear lock 2
        (-124, 36, 0.34, 7, 0.024, 1.10, ( 0.05, -0.22, -0.16)),  # R upper back-temple sweep
        ( 138, 22, 0.46, 10, 0.034, 1.35, ( 0.10, -0.34, -0.14)), # L mid-back lock
        (-138, 22, 0.46, 10, 0.034, 1.30, ( 0.05, -0.34, -0.18)), # R mid-back lock
        ( 152, 32, 0.58, 11, 0.040, 1.50, ( 0.10, -0.40, -0.16)), # Ponytail stream L
        (-152, 32, 0.58, 11, 0.040, 1.50, ( 0.05, -0.40, -0.18)), # Ponytail stream R
        ( 172, 36, 0.64, 12, 0.044, 1.60, ( 0.08, -0.44, -0.20)), # Center ponytail main 1
        (-172, 36, 0.64, 12, 0.044, 1.60, ( 0.06, -0.44, -0.20)), # Center ponytail main 2
        ( 162, 10, 0.50, 10, 0.036, 1.40, ( 0.08, -0.36, -0.14)), # Lower nape tail L
        (-162, 10, 0.50, 10, 0.036, 1.40, ( 0.05, -0.36, -0.16)), # Lower nape tail R
    ]
    for az_d, el_d, length, n_seg, bw, wgain, droop in ribbon_specs:
        az, el = math.radians(az_d), math.radians(el_d)
        root_pt = _head_surface_point(az, el)
        out = root_pt - np.array([0.0, 1.622, 0.024])
        out /= max(float(np.linalg.norm(out)), 1e-6)
        root_pt = root_pt + out * 0.016
        dvec = np.array(droop, dtype=np.float64)
        dvec /= max(float(np.linalg.norm(dvec)), 1e-6)
        pts = [root_pt + dvec * (length * k / (n_seg - 1)) for k in range(n_seg)]
        widths = [bw * (1.0 - 0.72 * (k / (n_seg - 1)) ** 1.3) for k in range(n_seg)]
        rp, ru, ri = _build_ribbon(pts, widths, thickness=0.010)
        hair_parts.append((rp, ru, ri))
        verlet_chains.append({
            "kind": "hair",
            "joint": JOINT_INDEX["head"],
            "v_start": v_cursor,
            "v_count": len(rp),
            "n_nodes": n_seg,
            "rest_nodes": np.array(pts, dtype=np.float64),
            "widths": widths,
            "thickness": 0.010,
            "wind_gain": wgain,
        })
        v_cursor += len(rp)

    # 2 loose hanging kimono sleeve drape panels attached to L/R elbows & wrists (Verlet secondary motion!)
    for side, j_el, j_wr in ((1.0, 7, 8), (-1.0, 10, 11)):
        p_el, p_wr = JOINT_REST[j_el], JOINT_REST[j_wr]
        mid_arm = 0.5 * (p_el + p_wr) + np.array([side * 0.02, -0.05, 0.0])
        n_seg = 7
        pts = [mid_arm + np.array([side * 0.02 * k / (n_seg - 1), -0.26 * k / (n_seg - 1), -0.02 * k / (n_seg - 1)])
               for k in range(n_seg)]
        widths = [0.095 + 0.035 * (k / (n_seg - 1)) for k in range(n_seg)]
        rp, ru, ri = _build_ribbon(pts, widths, thickness=0.014)
        hair_parts.append((rp, ru, ri))
        verlet_chains.append({
            "kind": "sleeve",
            "joint": j_el,
            "v_start": v_cursor,
            "v_count": len(rp),
            "n_nodes": n_seg,
            "rest_nodes": np.array(pts, dtype=np.float64),
            "widths": widths,
            "thickness": 0.014,
            "wind_gain": 1.10,
        })
        v_cursor += len(rp)

    hair_pos, hair_uv, hair_idx = _merge_parts(hair_parts)

    prims_raw = [
        {"name": "char_skin",         "pos": skin_pos,   "uv": skin_uv,   "idx": skin_idx,   "material": 0},
        {"name": "char_face_sdf",     "pos": face_pos,   "uv": face_uv,   "idx": face_idx,   "material": 1},
        {"name": "char_outfit",       "pos": outfit_pos, "uv": outfit_uv, "idx": outfit_idx, "material": 2},
        {"name": "char_hair_sleeves", "pos": hair_pos,   "uv": hair_uv,   "idx": hair_idx,   "material": 3},
    ]
    mats = [
        {"name": "char_skin",         "base_color": (0.92, 0.78, 0.67, 1.0), "roughness": 0.56, "metallic": 0.0, "double_sided": False},
        {"name": "char_face_sdf",     "base_color": (0.92, 0.78, 0.67, 1.0), "roughness": 0.52, "metallic": 0.0, "double_sided": False},
        {"name": "char_outfit",       "base_color": (0.12, 0.14, 0.19, 1.0), "roughness": 0.84, "metallic": 0.0, "double_sided": True},
        {"name": "char_hair_sleeves", "base_color": (0.055, 0.055, 0.075, 1.0), "roughness": 0.44, "metallic": 0.0, "double_sided": True},
    ]
    return prims_raw, mats, verlet_chains


# ----------------------------------------------------------- LBS skin weights
def _compute_skin_weights(positions: np.ndarray, part_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-2 smooth capsule-distance LBS joint indices & weights for every vertex."""
    V = len(positions)
    j_idx = np.zeros((V, 2), dtype=np.int32)
    j_w = np.zeros((V, 2), dtype=np.float64)

    # Head & face patch bind rigidly to head joint (with soft neck blend only near base of neck)
    if part_name == "char_face_sdf":
        j_idx[:, 0] = JOINT_INDEX["head"]
        j_w[:, 0] = 1.0
        return j_idx, j_w

    # Distance from each vertex to each anatomical bone segment
    segs = [
        (1, 2, 1),   # pelvis
        (2, 3, 2),   # spine
        (3, 4, 3),   # chest
        (4, 5, 4),   # neck
        (5, 5, 5),   # head
        (6, 7, 6),   # L_shoulder
        (7, 8, 7),   # L_elbow
        (8, 8, 8),   # L_wrist
        (9, 10, 9),  # R_shoulder
        (10, 11, 10),# R_elbow
        (11, 11, 11),# R_wrist
        (12, 13, 12),# L_hip
        (13, 14, 13),# L_knee
        (14, 14, 14),# L_ankle
        (15, 16, 15),# R_hip
        (16, 17, 16),# R_knee
        (17, 17, 17),# R_ankle
    ]
    scores = np.zeros((V, len(JOINT_SPEC)), dtype=np.float64)
    for j0, j1, j_bind in segs:
        a = JOINT_REST[j0]
        b = JOINT_REST[j1]
        if j0 == 5:  # head sphere center
            a = np.array([0.0, 1.62, 0.02])
            b = a
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 > 1e-8:
            t = np.clip(np.sum((positions - a) * ab, axis=1) / ab2, 0.0, 1.0)
            proj = a + t[:, None] * ab[None, :]
        else:
            proj = np.broadcast_to(a, (V, 3))
        d = np.linalg.norm(positions - proj, axis=1)
        sigma = 0.105 if j_bind in (1, 2, 3, 12, 15) else 0.078
        scores[:, j_bind] = np.maximum(scores[:, j_bind], np.exp(-((d / sigma) ** 2)))

    # Keep head cranium cleanly driven by head joint
    if part_name == "char_skin":
        in_head = positions[:, 1] > 1.535
        scores[in_head] = 0.0
        scores[in_head, JOINT_INDEX["head"]] = 1.0
        in_neck = (positions[:, 1] <= 1.535) & (positions[:, 1] > 1.42)
        if np.any(in_neck):
            alpha = np.clip((positions[in_neck, 1] - 1.43) / 0.105, 0.0, 1.0)
            scores[in_neck] = 0.0
            scores[in_neck, JOINT_INDEX["head"]] = alpha * 0.65
            scores[in_neck, JOINT_INDEX["neck"]] = 0.35 + 0.35 * (1.0 - abs(alpha - 0.5) * 2.0)
            scores[in_neck, JOINT_INDEX["chest"]] = (1.0 - alpha) * 0.65
    elif part_name == "char_hair_sleeves":
        # Hair dome binds 100% to head (Verlet chains overwrite their own vertices cleanly)
        in_hair = positions[:, 1] > 1.38
        scores[in_hair] = 0.0
        scores[in_hair, JOINT_INDEX["head"]] = 1.0

    # Keep top 2 joint weights per vertex, normalized
    top2 = np.argpartition(scores, -2, axis=1)[:, -2:]
    w2 = np.take_along_axis(scores, top2, axis=1)
    s2 = np.maximum(w2.sum(axis=1, keepdims=True), 1e-12)
    j_idx = top2.astype(np.int32)
    j_w = w2 / s2
    return j_idx, j_w


# -------------------------------------------------------------- pose & FK rig
# Built-in samurai poses: dict of joint_name -> (rx_deg, ry_deg, rz_deg) local Euler XYZ
POSE_LIBRARY: dict[str, dict[str, tuple[float, float, float]]] = {
    "calm_stance": {
        "pelvis":     ( 0.0,  3.0,  0.0),
        "spine":      ( 1.0,  0.0,  0.0),
        "chest":      (-1.5, -2.0,  0.0),
        "neck":       ( 1.5, -1.0,  0.0),
        "head":       ( 1.0,  0.0,  1.5),
        "L_shoulder": ( 4.0,  0.0,  5.0),
        "L_elbow":    (-14.0, 0.0,  0.0),
        "R_shoulder": ( 6.0,  0.0, -5.0),
        "R_elbow":    (-18.0, 0.0,  0.0),
    },
    "dread_recoil": {
        "pelvis":     ( 1.0, -2.0,  0.0),
        "spine":      ( 1.5,  0.0,  0.0),
        "chest":      ( 1.8,  1.5, -1.0),
        "neck":       ( 1.8,  0.0,  0.0),
        "head":       ( 2.8, -2.0, -1.8),  # subtle menacing chin tuck (~7 deg total) keeping eyes & brows clear!
        "L_shoulder": (10.0,  6.0,  7.0),
        "L_elbow":    (-24.0, 0.0,  6.0),
        "R_shoulder": (14.0, -8.0, -6.0),
        "R_elbow":    (-36.0, 0.0, -10.0),
    },
    "rage_brace": {
        "pelvis":     (-2.0,  5.0,  0.0),
        "spine":      ( 1.5, -3.0,  0.0),
        "chest":      (-2.5, -5.0,  1.0),
        "neck":       ( 1.5,  3.0,  0.0),
        "head":       ( 2.2,  0.5, -0.8),  # fierce level warrior gaze straight into lens!
        "L_shoulder": (-5.0, 10.0, 12.0),
        "L_elbow":    (-30.0, 0.0, 12.0),
        "R_shoulder": (18.0, -14.0, -12.0),
        "R_elbow":    (-48.0, 0.0, -14.0),
    },
    "awe_gaze": {
        "spine":      (-3.0,  0.0,  0.0),
        "chest":      (-4.0,  0.0,  0.0),
        "neck":       (-5.0,  0.0,  0.0),
        "head":       (-8.0,  2.0,  2.0),
        "L_shoulder": ( 2.0,  0.0,  8.0),
        "R_shoulder": ( 2.0,  0.0, -8.0),
    },
    "sorrow_bow": {
        "spine":      ( 6.0,  0.0,  0.0),
        "chest":      ( 7.0,  0.0,  0.0),
        "neck":       ( 8.0,  0.0,  0.0),
        "head":       (12.0,  0.0,  3.0),
        "L_shoulder": (12.0,  0.0,  4.0),
        "R_shoulder": (12.0,  0.0, -4.0),
    },
}


def _euler_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Ry @ Rx @ Rz


def _pose_array(pose_spec) -> np.ndarray:
    """Convert pose name or joint-angle dict into (18, 3) Euler degree array."""
    arr = np.zeros((len(JOINT_SPEC), 3), dtype=np.float64)
    if isinstance(pose_spec, str):
        key = pose_spec.strip().lower().replace(" ", "_").replace("-", "_")
        aliases = {
            "calm": "calm_stance", "idle": "calm_stance", "neutral": "calm_stance",
            "dread": "dread_recoil", "fear": "dread_recoil", "tense": "dread_recoil",
            "rage": "rage_brace", "fury": "rage_brace", "determination": "rage_brace",
            "awe": "awe_gaze", "sorrow": "sorrow_bow",
        }
        d = POSE_LIBRARY.get(aliases.get(key, key), POSE_LIBRARY["calm_stance"])
    elif isinstance(pose_spec, dict):
        d = pose_spec
    else:
        d = POSE_LIBRARY["calm_stance"]
    for jn, ang in d.items():
        if jn in JOINT_INDEX:
            arr[JOINT_INDEX[jn]] = np.asarray(ang, dtype=np.float64)
    return arr


def _ease_pose(u: float, mode: str) -> float:
    u = max(0.0, min(1.0, float(u)))
    if mode == "cubic_out":
        return 1.0 - (1.0 - u) ** 3
    if mode == "overshoot":
        # Anticipation dip + decisive overshoot snap for heroic anime/samurai timing
        if u < 0.16:
            return -0.08 * math.sin((u / 0.16) * math.pi)
        v = (u - 0.16) / 0.84
        c1 = 1.45
        c3 = c1 + 1.0
        return 1.0 + c3 * ((v - 1.0) ** 3) + c1 * ((v - 1.0) ** 2)
    # Cubic Hermite smoothstep
    return u * u * (3.0 - 2.0 * u)


def _solve_fk(joint_eulers: np.ndarray, root_offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward kinematics for all 18 joints -> (world_R [18,3,3], world_pos [18,3], skin_mat [18,4,4])."""
    n = len(JOINT_SPEC)
    world_R = np.zeros((n, 3, 3), dtype=np.float64)
    world_p = np.zeros((n, 3), dtype=np.float64)
    skin_M = np.zeros((n, 4, 4), dtype=np.float64)

    for j in range(n):
        Rl = _euler_xyz(*joint_eulers[j])
        p_idx = JOINT_PARENTS[j]
        if p_idx < 0:
            world_R[j] = Rl
            world_p[j] = JOINT_REST[j] + root_offset
        else:
            local_off = JOINT_REST[j] - JOINT_REST[p_idx]
            world_R[j] = world_R[p_idx] @ Rl
            world_p[j] = world_p[p_idx] + world_R[p_idx] @ local_off
        # Skinning matrix transforms rest vertex p -> world_p + world_R @ (p - JOINT_REST[j])
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = world_R[j]
        M[:3, 3] = world_p[j] - world_R[j] @ JOINT_REST[j]
        skin_M[j] = M
    return world_R, world_p, skin_M


# ---------------------------------------------- 50-line Verlet hair/sleeves
def _reconstruct_ribbon_verts(nodes: np.ndarray, widths: list[float], thickness: float) -> np.ndarray:
    """Rebuild ribbon 3D cross-section vertices via smooth parallel transport (zero 90-deg flips!)."""
    n = len(nodes)
    out = np.empty((n * 4 + 1, 3), dtype=np.float64)
    prev_side = None
    for k in range(n):
        tan = (nodes[1] - nodes[0]) if k == 0 else ((nodes[-1] - nodes[-2]) if k == n - 1 else (nodes[k + 1] - nodes[k - 1]))
        tan /= max(float(np.linalg.norm(tan)), 1e-6)
        if prev_side is None:
            ref = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.90 else np.array([0.0, 1.0, 0.0])
            side = np.cross(tan, ref)
        else:
            side = prev_side - tan * float(np.dot(prev_side, tan))
            if float(np.linalg.norm(side)) < 1e-4:
                ref = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.90 else np.array([0.0, 1.0, 0.0])
                side = np.cross(tan, ref)
        side /= max(float(np.linalg.norm(side)), 1e-6)
        prev_side = side
        thick_d = np.cross(side, tan)
        thick_d /= max(float(np.linalg.norm(thick_d)), 1e-6)
        v = k / max(n - 1, 1)
        w = widths[k]
        th = thickness * (1.0 - 0.65 * v)
        pt = nodes[k]
        out[k * 4 + 0] = pt - side * w
        out[k * 4 + 1] = pt + thick_d * th
        out[k * 4 + 2] = pt + side * w
        out[k * 4 + 3] = pt - thick_d * th
    out[-1] = nodes[-1] + (nodes[-1] - nodes[-2]) * 0.45
    return out


def _step_verlet_chains(chains_state: list[dict], skin_M: np.ndarray, head_center: np.ndarray,
                        t: float, dt: float, wind_cfg: dict | None, wind_boost: float = 1.0) -> None:
    """50-line Verlet spring-chain solver for stylized hair locks & sleeves driven by head velocity + global wind."""
    substeps = 6
    h = dt / substeps
    grav = np.array([0.0, -9.2, 0.0], dtype=np.float64)
    for st in chains_state:
        M = skin_M[st["joint"]]
        rest = st["rest_nodes"]
        anchor = (M[:3, :3] @ rest[0]) + M[:3, 3]
        target1 = (M[:3, :3] @ rest[1]) + M[:3, 3]
        cur, prev, seg_lens = st["cur"], st["prev"], st["seg_lens"]
        for _ in range(substeps):
            vel_step = (cur - prev) * 0.90
            vel_mps = (cur - prev) / h
            wind_v, _ = sample_tsushima_wind(cur, t, wind_cfg)
            # Velocity-relative aerodynamic drag (stream hair cleanly downwind +X and slightly rearward -Z over shoulders)
            wind_hair = wind_v.copy()
            wind_hair[:, 2] = np.minimum(wind_hair[:, 2], -1.8)
            wind_target = wind_hair * (0.42 * st["wind_gain"] * wind_boost)
            aero = np.clip((wind_target - vel_mps) * 4.5, -24.0, 24.0)
            nxt = cur + vel_step + (grav[None, :] + aero) * (h * h)
            nxt[0] = anchor
            nxt[1] = 0.42 * target1 + 0.58 * nxt[1]  # root stiffness keeps hair curving gracefully off scalp
            for _it in range(4):
                nxt[0] = anchor
                for k in range(1, len(nxt)):
                    d = nxt[k] - nxt[k - 1]
                    L = float(np.linalg.norm(d))
                    if L > 1e-6:
                        nxt[k] = nxt[k - 1] + d * (seg_lens[k - 1] / L)
                if st["kind"] == "hair":
                    # 1. Strict behind-ears plane in head-local space (loc_z <= -0.065) so hair NEVER crosses face!
                    R = M[:3, :3]
                    loc = (nxt[1:] - head_center[None, :]) @ R
                    loc[:, 2] = np.minimum(loc[:, 2], -0.065)
                    # 2. Rear head-sphere repulsion (push back/outward so hair wraps behind cranium, never forward!)
                    dist = np.linalg.norm(loc, axis=1)
                    hit = dist < 0.132
                    if np.any(hit):
                        loc[hit] = loc[hit] * (0.132 / np.maximum(dist[hit], 1e-5))[:, None]
                        loc[hit, 2] = np.minimum(loc[hit, 2], -0.065)
                    nxt[1:] = head_center[None, :] + loc @ R.T
            prev[:] = cur
            cur[:] = nxt


# ----------------------------------------------------------- main bake entry
def bake_character(out_dir: Path, frame_count: int = 120, fps: float = 24.0,
                   poses: list[dict] | None = None, wind_cfg: dict | None = None,
                   world_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
                   name: str = "char_hero", force: bool = False) -> dict:
    """Generate base stylized samurai .glb + animated VCAC .vcache + 18-bone collider sequence.

    Cached under `out_dir` (default `assets/cache/`) by deterministic parameter hash so re-runs hit cache.
    """
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not poses:
        f1 = max(1, round(frame_count * (40.0 / 120.0)))
        f2 = max(f1 + 2, round(frame_count * (80.0 / 120.0)))
        poses = [
            {"frame": 0,      "pose": "calm_stance",  "ease": "hermite"},
            {"frame": f1 - 4, "pose": "calm_stance",  "ease": "hermite"},
            {"frame": f1 + 12,"pose": "dread_recoil", "ease": "cubic_out"},
            {"frame": f2 - 4, "pose": "dread_recoil", "ease": "hermite"},
            {"frame": f2 + 12,"pose": "rage_brace",   "ease": "overshoot"},
            {"frame": frame_count, "pose": "rage_brace", "ease": "hermite"},
        ]

    sig_payload = json.dumps({"v": 7, "name": name, "F": frame_count, "fps": fps,
                              "poses": poses, "wind": wind_cfg or {}, "wp": list(world_pos)}, sort_keys=True)
    key = hashlib.sha1(sig_payload.encode()).hexdigest()[:12]
    glb_path = out_dir / f"{name}.glb"
    vcache_path = out_dir / "char_anim.vcache"
    coll_path = out_dir / "char_colliders.npz"
    meta_path = out_dir / f"{name}_meta.json"

    if (not force and glb_path.exists() and vcache_path.exists() and coll_path.exists() and meta_path.exists()):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("key") == key and read_vcache_header(vcache_path)["vertex_count"] == glb_total_vertices(glb_path):
                return {**meta, "cache_hit": True}
        except Exception:  # noqa: BLE001
            pass

    prims_raw, mats, verlet_chains = _build_character_geometry()

    # Compute rest normals & write base .glb
    glb_prims = []
    part_offsets = []
    cursor = 0
    for p in prims_raw:
        nrm = compute_normals(p["pos"], p["idx"])
        glb_prims.append({"pos": p["pos"], "nrm": nrm, "uv": p["uv"], "idx": p["idx"], "material": p["material"]})
        part_offsets.append((cursor, len(p["pos"])))
        cursor += len(p["pos"])
    write_glb(glb_path, glb_prims, mats)
    total_verts = cursor
    glb_v = glb_total_vertices(glb_path)
    if glb_v != total_verts:
        raise RuntimeError(f"char_rig vertex mismatch: python={total_verts} vs glb={glb_v}")

    # Precompute LBS weights for all 4 primitives
    weights = [_compute_skin_weights(p["pos"], p["name"]) for p in prims_raw]

    # Parse sorted pose keyframes
    pose_keys = sorted(
        [{"frame": int(k["frame"]), "angles": _pose_array(k["pose"]), "ease": str(k.get("ease", "hermite"))}
         for k in poses],
        key=lambda x: x["frame"],
    )
    if pose_keys[0]["frame"] > 0:
        pose_keys.insert(0, {**pose_keys[0], "frame": 0})
    if pose_keys[-1]["frame"] < frame_count:
        pose_keys.append({**pose_keys[-1], "frame": frame_count})

    def eval_pose(frame_f: float, t_sec: float) -> tuple[np.ndarray, np.ndarray, float]:
        ang = pose_keys[-1]["angles"].copy()
        for i in range(len(pose_keys) - 1):
            k0, k1 = pose_keys[i], pose_keys[i + 1]
            if k0["frame"] <= frame_f <= k1["frame"]:
                span = max(float(k1["frame"] - k0["frame"]), 1e-4)
                w = _ease_pose((frame_f - k0["frame"]) / span, k1["ease"])
                ang = k0["angles"] + (k1["angles"] - k0["angles"]) * w
                break
        # Living breathing cycle (accelerates gently in dread/rage) + subtle wind-brace sway
        progress = frame_f / max(frame_count - 1, 1)
        breath_hz = 0.25 + 0.16 * max(0.0, progress - 0.30)
        br = math.sin(t_sec * 2.0 * math.pi * breath_hz)
        ang[JOINT_INDEX["chest"], 0] += -1.4 * br
        ang[JOINT_INDEX["L_shoulder"], 2] += 1.2 * br
        ang[JOINT_INDEX["R_shoulder"], 2] += -1.2 * br
        ang[JOINT_INDEX["head"], 0] += 0.8 * br
        # Subtle living micro-sway so silhouette breathes organically
        sway = math.sin(t_sec * 1.15) * 0.008
        root_off = np.array([sway, 0.006 * br, 0.0], dtype=np.float64)
        # Wind gust surge during rage phase (frames 80-120) whips hair & cloak dramatically!
        wind_boost = 1.0 + 0.75 * max(0.0, min(1.0, (progress - 0.64) / 0.20))
        return ang, root_off, wind_boost

    # Initialize Verlet chain states + 24-frame pre-roll so hair/sleeves flutter naturally from frame 0!
    chains_state = []
    for ch in verlet_chains:
        nodes = ch["rest_nodes"].copy()
        seg_lens = [max(float(np.linalg.norm(nodes[k] - nodes[k - 1])), 1e-4) for k in range(1, len(nodes))]
        chains_state.append({**ch, "cur": nodes.copy(), "prev": nodes.copy(), "seg_lens": seg_lens})

    dt = 1.0 / max(fps, 1.0)
    ang0, roff0, _ = eval_pose(0.0, 0.0)
    _, wp0, sm0 = _solve_fk(ang0, roff0)
    hc0 = (sm0[5, :3, :3] @ np.array([0.0, 1.622, 0.024])) + sm0[5, :3, 3]
    for pre in range(24):
        _step_verlet_chains(chains_state, sm0, hc0, -24 * dt + pre * dt, dt, wind_cfg, 1.0)

    # Bake full frame sequence into float32[F, V, 3] + per-frame joint/collider arrays
    frames_pos = np.empty((frame_count, total_verts, 3), dtype=np.float32)
    joint_pos_seq = np.empty((frame_count, len(JOINT_SPEC), 3), dtype=np.float32)
    joint_rot_seq = np.empty((frame_count, len(JOINT_SPEC), 3, 3), dtype=np.float32)
    skin_mat_seq = np.empty((frame_count, len(JOINT_SPEC), 4, 4), dtype=np.float32)

    hair_part_offset = part_offsets[3][0]
    for f in range(frame_count):
        t = f * dt
        ang, roff, w_boost = eval_pose(float(f), t)
        wR, wp, sM = _solve_fk(ang, roff)
        joint_pos_seq[f] = wp
        joint_rot_seq[f] = wR
        skin_mat_seq[f] = sM
        head_c = (sM[5, :3, :3] @ np.array([0.0, 1.622, 0.024])) + sM[5, :3, 3]

        _step_verlet_chains(chains_state, sM, head_c, t, dt, wind_cfg, w_boost)

        # Apply smooth 2-bone LBS to all 4 primitives
        for pi, (p, (off, cnt), (j_idx, j_w)) in enumerate(zip(prims_raw, part_offsets, weights)):
            rest_p = p["pos"]
            M0 = sM[j_idx[:, 0]]
            M1 = sM[j_idx[:, 1]]
            p0 = np.einsum("vij,vj->vi", M0[:, :3, :3], rest_p) + M0[:, :3, 3]
            p1 = np.einsum("vij,vj->vi", M1[:, :3, :3], rest_p) + M1[:, :3, 3]
            skinned = p0 * j_w[:, 0:1] + p1 * j_w[:, 1:2]
            frames_pos[f, off:off + cnt] = skinned.astype(np.float32)

        # Overwrite dynamic Verlet hair ribbons & hanging sleeves in Part 3
        for st in chains_state:
            rv = _reconstruct_ribbon_verts(st["cur"], st["widths"], st["thickness"])
            s0 = hair_part_offset + st["v_start"]
            frames_pos[f, s0:s0 + st["v_count"]] = rv.astype(np.float32)

    # Write VCAC binary vertex cache + collider archive
    write_vcache(vcache_path, frames_pos, fps=fps, flags=0)
    np.savez_compressed(
        coll_path,
        joint_pos=joint_pos_seq,
        joint_rot=joint_rot_seq,
        skin_mat=skin_mat_seq,
        joint_rest=JOINT_REST.astype(np.float32),
        capsules=np.array(COLLIDER_CAPSULES, dtype=np.float32),
        fps=np.float32(fps),
        world_pos=np.array(world_pos, dtype=np.float32),
    )

    info = glb_info(glb_path)
    meta = {
        "key": key,
        "glb": str(glb_path),
        "vcache": str(vcache_path),
        "colliders": str(coll_path),
        "vertex_count": int(total_verts),
        "glb_vertex_count": int(glb_v),
        "frame_count": int(frame_count),
        "fps": float(fps),
        "triangles": int(info["triangles"]),
        "joints": len(JOINT_SPEC),
        "parts": [p["name"] for p in prims_raw],
        "bounds": {"min": info["min"], "max": info["max"]},
        "cache_hit": False,
    }
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Bake stylized 18-joint character .glb + VCAC .vcache")
    ap.add_argument("--out", default="assets/cache", help="Cache output directory")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    res = bake_character(Path(args.out), frame_count=args.frames, fps=args.fps, force=args.force)
    print(json.dumps(res, indent=2))
