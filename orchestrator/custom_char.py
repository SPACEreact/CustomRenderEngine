"""Custom Stylized Ronin Hero Character Generator & 18-Joint Animator (Phase 2 — Film 01).

Pure Python/NumPy sculpted 6.7-head-tall stylized anime/painterly ronin matching
`output/film_01/01_lookdev/char_design_sheet.png` — ZERO raw primitive/blobby shapes,
ALL raw joint seams concealed under layered draped samurai garments:
  - Part 0 (char_skin): sculpted anime cranium/jawline/pointed chin, natural ears, clean neck taper,
                        sculpted wrists/hands with thumb & fingers, bare feet in sandals
  - Part 1 (char_face_sdf): smooth distortion-free frontal face UV patch (`uv in [0,1]^2`:
                            u=0.5 midline, v=0.56 eye line, v=0.42 nose, v=0.28 mouth)
  - Part 2 (char_hair): tousled raven-black hair crown + 7 layered sweeping forehead bangs framing
                        the upper brow (keeping BOTH eyes & eyebrows 100% unobstructed!) +
                        8 multi-strand tapered Verlet back-hair locks streaming behind ears/shoulders
  - Part 3 (char_tunic_hakama): inner charcoal-indigo kimono V-collar tunic + inner sleeve cuffs +
                                voluminous 8-pleat hakama trousers + wrapped shin guards (kyahan) & waraji sandals
  - Part 4 (char_haori): wide draped weathered slate-indigo haori cloak/mantle with open front lapels,
                         flared trapezoidal layered sleeves, and split flowing hem (mapped cleanly with
                         `tex_fabric_painterly.png` + weathered ochre wave & crimson maple hem accents)
  - Part 5 (char_obi): layered warm ochre-gold obi waist sash with knotted front bow + hanging sash tails

All tunable hero proportions, hair counts, garment dimensions, and colors live in `CHAR_CONFIG` below.
Exports base `.glb` + binary `VCAC` `.vcache` (guaranteed exact vertex-count parity with GltfLoader.cpp)
+ 18-bone capsule collider archive (`film01_colliders.npz`) for offline cloth simulation.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .asset_pipeline.gltf_writer import glb_info, write_glb
from .asset_pipeline.meshes import compute_normals
from .char_rig import (
    COLLIDER_CAPSULES,
    JOINT_INDEX,
    JOINT_PARENTS,
    JOINT_REST,
    JOINT_SPEC,
    glb_total_vertices,
    read_vcache_header,
    sample_tsushima_wind,
    write_vcache,
)
from .char_sdf_kit import (
    Clip,
    blob,
    braid,
    flat_capsule,
    orient_outward,
    sd_ellipsoid,
    sheet,
    slot_crease_2d,
    smax,
    smin,
    smooth_path_radii,
    solid_report,
    solve_two_bone_ik,
)

# ==============================================================================
# Editable Character Proportions, Hair, Garment & Color Configuration
# All geometric dimensions normalize cleanly to total standing height H = 1.78 m
# (matching `char_design_sheet.png` and `code-built-character-skill` H-ratio discipline).
# ==============================================================================
H_REF: float = 1.78

CHAR_CONFIG: dict = {
    # Overall stylized heroic anime/painterly proportions (H-normalized ratios)
    "height": H_REF,                  # total standing height H in meters (feet on y = 0.0)
    "head_ratio": 6.7,                # heroic 6.7 heads tall (head_h = H / 6.7 = 0.149 H)
    "jaw_taper": 0.38,                # anime tapered jawline narrowing cleanly below cheekbones
    "chin_sharpness": 0.11,           # sculpted pointed chin contour along midline
    "neck_taper": round(0.0292 * H_REF, 4),      # 0.0292 H clean slender neck radius (~0.052 m)
    "shoulder_width": round(0.1152 * H_REF, 4),  # 0.1152 H half shoulder span (~0.205 m)
    "ear_scale": 1.0,                 # natural sculpted ear scale

    # Sculpted SDF tousled raven-black ronin hair (matching char_design_sheet.png!)
    "bang_count": 7,                  # 7 sleek asymmetrical parted bangs (eyes & brows 100% clear!)
    "bang_length": round(0.0652 * H_REF, 4),     # 0.0652 H (~0.116 m) sweeping forehead bangs
    "hair_sdf_step": 0.0095,          # 9.5 mm Surface Nets grid step (~21k total tris, fast & smooth!)
    "back_hair_strands": 8,           # 8 staggered tapered Verlet back-hair locks behind neck/ears
    "back_hair_length": round(0.1517 * H_REF, 4),# 0.1517 H (~0.27 m) windswept shoulder-length locks

    # Closed solid beveled garments (thickness >= 0.62% H -> zero paper-thin edges!)
    "haori_length": round(0.4382 * H_REF, 4),    # 0.4382 H (~0.78 m) draped outer haori coat length
    "haori_thickness": 0.011,         # 11 mm closed beveled cloth slab (rolls to ~16.5 mm at hem!)
    "sleeve_flare": round(0.1096 * H_REF, 4),    # 0.1096 H (~0.195 m) wide trapezoidal haori cuff
    "obi_width": round(0.0646 * H_REF, 4),       # 0.0646 H (~0.115 m) layered ochre-gold obi sash
    "scarf_length": round(0.6629 * H_REF, 4),    # 0.6629 H (~1.18 m) trailing weathered crimson scarf
    "hakama_fullness": round(0.0888 * H_REF, 4), # 0.0888 H (~0.158 m) 8-pleat hakama flare
    "enable_leg_ik": True,            # soft 2-bone leg IK keeping waraji soles flat on ground

    # Curated look-dev linear PBR base tints (matching char_design_sheet.png & env_lookdev.png)
    "skin_tint": [0.90, 0.73, 0.59],
    "hair_tint": [0.052, 0.050, 0.062],
    "haori_tint": [0.92, 0.94, 0.98],        # multiplies tex_haori_patterned (from tex_fabric_painterly.png)
    "tunic_hakama_tint": [0.78, 0.82, 0.88], # multiplies tex_fabric_painterly.png
    "obi_tint": [0.96, 0.88, 0.74],          # multiplies tex_obi_ochre (woven ochre-gold linen)
    "scarf_tint": [0.94, 0.86, 0.84],        # multiplies tex_scarf_crimson (woven vermilion linen)

    # Approved Phase 1 painterly fabric tile
    "fabric_texture": "output/film_01/01_lookdev/tex_fabric_painterly.png",
}


# --------------------------------------------------------------- mesh helpers
def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def _loft_tube(rings: list[tuple[np.ndarray, float, float, float]], n_rad: int = 24,
               cap_bottom: bool = False, cap_top: bool = False,
               super_p: float = 2.0, pleat_amp: float = 0.0, pleat_freq: int = 8,
               u_scale: float = 2.0, v_scale: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth parametric anatomical/garment loft with optional pleated fabric cross-section."""
    n_rings = len(rings)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_rad, endpoint=False)
    P, U = [], []
    for ri, (ctr, rx, rz, vc) in enumerate(rings):
        c = np.asarray(ctr, dtype=np.float64)
        p_w = pleat_amp * math.sin((ri / max(n_rings - 1, 1)) * math.pi)
        for ti, th in enumerate(thetas):
            ct, st = math.cos(th), math.sin(th)
            sx = math.copysign(abs(ct) ** (2.0 / super_p), ct)
            sz = math.copysign(abs(st) ** (2.0 / super_p), st)
            pl = 1.0 + p_w * math.cos(th * pleat_freq)
            P.append([c[0] + sx * rx * pl, c[1], c[2] + sz * rz * pl])
            U.append([(ti / n_rad) * u_scale, vc * v_scale])
    I = []
    for ri in range(n_rings - 1):
        r0, r1 = ri * n_rad, (ri + 1) * n_rad
        for ti in range(n_rad):
            tn = (ti + 1) % n_rad
            I.append([r0 + ti, r1 + ti, r1 + tn])
            I.append([r0 + ti, r1 + tn, r0 + tn])
    if cap_bottom:
        bc = len(P)
        P.append(list(rings[0][0]))
        U.append([0.5, 0.0])
        for ti in range(n_rad):
            I.append([bc, ti, (ti + 1) % n_rad])
    if cap_top:
        tc = len(P)
        P.append(list(rings[-1][0]))
        U.append([0.5, 1.0])
        r0 = (n_rings - 1) * n_rad
        for ti in range(n_rad):
            I.append([tc, r0 + ((ti + 1) % n_rad), r0 + ti])
    v_arr = np.array(P, dtype=np.float64)
    i_arr = np.array(I, dtype=np.int32)
    if cap_bottom and cap_top:
        i_arr = orient_outward(v_arr, i_arr)
    return v_arr, np.array(U, dtype=np.float64), i_arr


def _limb_loft(p0: np.ndarray, p1: np.ndarray, r_profile: list[tuple[float, float, float]],
               n_rad: int = 16, cap0: bool = True, cap1: bool = True,
               pleat_amp: float = 0.0, pleat_freq: int = 6,
               u_scale: float = 1.5, v_scale: float = 1.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth elliptical limb or draped sleeve loft from p0 to p1."""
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
        pl_w = pleat_amp * math.sin(t * math.pi)
        for ti, th in enumerate(thetas):
            pl = 1.0 + pl_w * math.cos(th * pleat_freq)
            pt = ctr + ex * (math.cos(th) * rx * pl) + ez * (math.sin(th) * rz * pl)
            P.append(pt)
            U.append([(ti / n_rad) * u_scale, t * v_scale])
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
            I.append([c0, (ti + 1) % n_rad, ti])
    if cap1:
        c1 = len(P)
        P.append(p1.copy())
        U.append([0.5, 1.0])
        r0 = (nr - 1) * n_rad
        for ti in range(n_rad):
            I.append([c1, r0 + ti, r0 + ((ti + 1) % n_rad)])
    v_arr = np.array(P, dtype=np.float64)
    i_arr = np.array(I, dtype=np.int32)
    if cap0 and cap1:
        i_arr = orient_outward(v_arr, i_arr)
    return v_arr, np.array(U, dtype=np.float64), i_arr


def _sculpted_lock(pts: list[np.ndarray], widths: list[float], thickness: float = 0.011,
                   side_hint: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Volumetric tapered anime hair lock with 4-point diamond cross-section and smooth parallel transport."""
    n = len(pts)
    P, U, I = [], [], []
    prev_side = None
    for k, (pt, w) in enumerate(zip(pts, widths)):
        tan = (pts[1] - pts[0]) if k == 0 else ((pts[-1] - pts[-2]) if k == n - 1 else (pts[k + 1] - pts[k - 1]))
        tan /= max(float(np.linalg.norm(tan)), 1e-6)
        if prev_side is None:
            ref = side_hint if side_hint is not None else (np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.88 else np.array([0.0, 1.0, 0.0]))
            side = np.cross(tan, ref)
        else:
            side = prev_side - tan * float(np.dot(prev_side, tan))
            if float(np.linalg.norm(side)) < 1e-4:
                ref = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.88 else np.array([0.0, 1.0, 0.0])
                side = np.cross(tan, ref)
        side /= max(float(np.linalg.norm(side)), 1e-6)
        prev_side = side
        thick_d = np.cross(side, tan)
        thick_d /= max(float(np.linalg.norm(thick_d)), 1e-6)
        v = k / max(n - 1, 1)
        th = thickness * (1.0 - 0.68 * v)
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
    tip = len(P)
    P.append(pts[-1] + (pts[-1] - pts[-2]) * 0.48)
    U.append([0.5, 1.0])
    r_last = (n - 1) * 4
    for s in range(4):
        I.append([r_last + s, r_last + ((s + 1) % 4), tip])
    return np.array(P, dtype=np.float64), np.array(U, dtype=np.float64), np.array(I, dtype=np.int32)


def _sculpted_hand(wrist: np.ndarray, side: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sculpted watertight stylized anime hand (palm + tapered thumb + 4 curled fingers, 0 open edges!)."""
    parts = []
    # Tapered palm block
    p0 = wrist + np.array([0.0, 0.005, 0.0])
    p1 = wrist + np.array([-side * 0.008, -0.072, 0.024])
    parts.append(_limb_loft(p0, p1, [(0.0, 0.028, 0.020), (0.45, 0.036, 0.020), (1.0, 0.034, 0.015)], n_rad=10))
    # 4 natural relaxed fingers (closed watertight 2-segment lofts)
    for fx, flen in [(-0.023, 0.056), (-0.008, 0.064), (0.008, 0.060), (0.022, 0.048)]:
        base = p1 + np.array([side * fx * 0.85, 0.006, 0.004])
        mid = base + np.array([-side * 0.006, -flen * 0.56, 0.014])
        tip = mid + np.array([-side * 0.012, -flen * 0.46, 0.008])
        parts.append(_limb_loft(base, mid, [(0.0, 0.0076, 0.0070), (1.0, 0.0064, 0.0060)], n_rad=6, cap0=True, cap1=True))
        parts.append(_limb_loft(mid, tip, [(0.0, 0.0064, 0.0060), (1.0, 0.0044, 0.0042)], n_rad=6, cap0=True, cap1=True))
    # Opposable thumb along inner edge
    tb = wrist + np.array([-side * 0.026, -0.030, 0.026])
    tm = tb + np.array([-side * 0.016, -0.028, 0.020])
    tt = tm + np.array([-side * 0.006, -0.024, 0.014])
    parts.append(_limb_loft(tb, tm, [(0.0, 0.0095, 0.0085), (1.0, 0.0075, 0.0070)], n_rad=6, cap0=True, cap1=True))
    parts.append(_limb_loft(tm, tt, [(0.0, 0.0075, 0.0070), (1.0, 0.0052, 0.0050)], n_rad=6, cap0=True, cap1=True))
    return _merge_parts(parts)


# ------------------------------------------- sculpted 6.7-head ronin head/face
def _ronin_head_point(az: float, el: float, cfg: dict) -> np.ndarray:
    """Sculpted 6.7-head-tall stylized anime/painterly ronin head surface point.

    az=0 -> front (+Z), az>0 -> character left (+X), el>0 -> upward (+Y).
    """
    head_h = cfg["height"] / cfg["head_ratio"]  # ~0.265 m
    ry = head_h * 0.475                         # ~0.126 m
    rx = ry * 0.745                             # ~0.094 m (slender heroic oval!)
    rz = ry * 0.845                             # ~0.106 m
    hc = np.array([0.0, 1.616, 0.022], dtype=np.float64)

    ce, se = math.cos(el), math.sin(el)
    sa, ca = math.sin(az), math.cos(az)

    jaw_taper = float(cfg["jaw_taper"])
    chin_sharp = float(cfg["chin_sharpness"])

    if se < 0.0:
        k = -se  # 0 at eye equator -> 1 at chin tip
        # Clean angular-yet-organic anime jawline tapering to a refined pointed chin!
        jaw_curve = 1.0 - jaw_taper * (k ** 1.18) - 0.14 * (k ** 2.2)
        # Subtle mandibular corner hint at ~40 deg azimuth, el ~ -22 deg
        jaw_corner = 0.032 * math.exp(-(((abs(az) - 0.82) / 0.28) ** 2)) * math.exp(-(((k - 0.45) / 0.24) ** 2))
        x_scale = jaw_curve + jaw_corner
        rz_mod = rz * (1.0 - 0.12 * (k ** 1.45) + chin_sharp * math.exp(-((az / 0.36) ** 2)) * (k ** 1.15))
    else:
        # Refined cranial brow & back-skull fullness
        x_scale = 1.0 + 0.045 * math.sin(el * math.pi)
        rz_mod = rz * (1.0 + 0.07 * (1.0 - max(ca, 0.0)) * ce)

    x = sa * ce * rx * x_scale
    y = se * ry
    z = ca * ce * rz_mod

    # Gentle stylized facial plane + sculpted nose bridge & brow ridge catching golden-hour light!
    if ca > 0.25 and abs(az) < 1.08 and -0.84 < el < 0.82:
        front_w = max(0.0, (ca - 0.25) / 0.75) * math.exp(-((el / 0.88) ** 4))
        z = z * (1.0 - 0.055 * front_w) + (rz * 0.935) * (0.055 * front_w)
        # Clean anime nose bridge & subtle tip aligned exactly to v=0.42 (el ~ -0.17 rad)
        nose_x = math.exp(-((az / 0.105) ** 2))
        nose_y = math.exp(-(((el + 0.15) / 0.16) ** 2))
        z += 0.0145 * nose_x * nose_y
        # Subtle brow-ridge overhang above eyes (el ~ +0.20 rad) for authentic directional brow lighting
        brow_x = math.exp(-(((abs(az) - 0.28) / 0.30) ** 2))
        brow_y = math.exp(-(((el - 0.22) / 0.10) ** 2))
        z += 0.0045 * brow_x * brow_y
        # Delicate cheekbone plane
        cheek_x = math.exp(-(((abs(az) - 0.44) / 0.22) ** 2))
        cheek_y = math.exp(-(((el + 0.13) / 0.20) ** 2))
        z += 0.0055 * cheek_x * cheek_y

    return hc + np.array([x, y, z], dtype=np.float64)


def _build_ronin_head_and_face(cfg: dict) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray],
                                                   tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build seamless sculpted head shell + dedicated distortion-free frontal face UV patch (`char_face_sdf`).

    Frontal face UV guarantees exact alignment with `engine_core/shaders/face_sdf.frag`:
      - u=0.5 midline, u=0 viewer-left (+X), u=1 viewer-right (-X)
      - v=0.0 chin, v=0.28 mouth, v=0.42 nose, v=0.56 eyes, v=1.0 upper forehead
    """
    az_max = math.radians(52.0)
    el_min = math.radians(-47.0)
    el_max = math.radians(41.0)

    # 1. Frontal face patch (28 x 24 = 1,344 tris, ultra-smooth jawline & nose relief)
    nu_f, nv_f = 28, 24
    us = np.linspace(0.0, 1.0, nu_f + 1)
    vs = np.linspace(0.0, 1.0, nv_f + 1)
    fP, fU, fI = [], [], []
    for v in vs:
        el = el_min + v * (el_max - el_min)
        for u in us:
            az = az_max * (1.0 - 2.0 * u)
            pt = _ronin_head_point(az, el, cfg)
            # Nudge +0.9mm along outward radial normal so zero z-fighting with underlying cranium shell
            fP.append(pt + np.array([0.0, 0.0, 0.0009]))
            fU.append([u, v])
    cols = nu_f + 1
    for iv in range(nv_f):
        for iu in range(nu_f):
            a = iv * cols + iu
            b, c, d = a + 1, a + cols, a + cols + 1
            fI.append([a, c, b])
            fI.append([b, c, d])
    face_part = (np.array(fP, dtype=np.float64), np.array(fU, dtype=np.float64), np.array(fI, dtype=np.int32))

    # 2. Full head shell (cranium/back/jaw/chin) + natural sculpted ears
    na, ne = 36, 26
    azs = np.linspace(-math.pi, math.pi, na, endpoint=False)
    els = np.linspace(-math.pi * 0.48, math.pi * 0.48, ne + 1)
    hP, hU, hI = [], [], []
    for ie, el in enumerate(els):
        for ia, az in enumerate(azs):
            hP.append(_ronin_head_point(az, el, cfg))
            hU.append([ia / na, ie / ne])
    for ie in range(ne):
        r0, r1 = ie * na, (ie + 1) * na
        for ia in range(na):
            ian = (ia + 1) % na
            hI.append([r0 + ia, r0 + ian, r1 + ian])
            hI.append([r0 + ia, r1 + ian, r1 + ia])
    top_i = len(hP)
    hP.append(_ronin_head_point(0.0, math.pi * 0.5, cfg))
    hU.append([0.5, 1.0])
    bot_i = len(hP)
    hP.append(_ronin_head_point(0.0, -math.pi * 0.5, cfg))
    hU.append([0.5, 0.0])
    r_top = ne * na
    for ia in range(na):
        ian = (ia + 1) % na
        hI.append([r_top + ia, r_top + ian, top_i])
        hI.append([bot_i, ian, ia])

    # Sculpted ears with natural helix curve & lobe (matching char_design_sheet.png)
    hP_arr = np.array(hP, dtype=np.float64)
    hI_arr = orient_outward(hP_arr, np.array(hI, dtype=np.int32))
    ear_parts = [(hP_arr, np.array(hU, dtype=np.float64), hI_arr)]
    es = float(cfg["ear_scale"])
    for side in (-1.0, 1.0):
        ep0 = np.array([side * 0.088, 1.592, -0.008])
        ep1 = np.array([side * 0.104, 1.644, -0.016])
        ear_parts.append(_limb_loft(ep0, ep1, [
            (0.00, 0.010 * es, 0.014 * es),
            (0.30, 0.014 * es, 0.022 * es),
            (0.75, 0.016 * es, 0.025 * es),
            (1.00, 0.009 * es, 0.014 * es),
        ], n_rad=10))
    return _merge_parts(ear_parts), face_part


# ------------------------------------------- sculpted layered ronin garments
def _haori_shoulder_ceiling(abs_x: float) -> float:
    """Single smooth C^1 convex downward shoulder-to-sleeve drape ceiling (ZERO epaulette peaks or notches!)."""
    u = max(0.0, abs_x - 0.082)
    return 1.454 - 0.14 * u - 1.55 * (u ** 1.85)


def _build_haori_panel(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed solid 11 mm beveled weathered slate-indigo haori cloak/mantle + wide trapezoidal sleeves.

    Built via `char_sdf_kit.sheet()` (outer + inner + stitched rims + rolled cuffs/hem -> ZERO open edges,
    positive signed volume, tangible cloth thickness from front/3-4/side views!). Conceals 100% of
    shoulder/upper-arm/waist seams under ONE continuous smooth downward-sloping drape.
    """
    parts = []
    sw = float(cfg["shoulder_width"])
    hlen = float(cfg["haori_length"])
    sflare = float(cfg["sleeve_flare"])
    thick = float(cfg.get("haori_thickness", 0.011))

    # 1. Closed solid beveled open-front haori body mantle (11 mm slab + rolled lower hem!)
    def _mantle_mid(u: float, v: float) -> np.ndarray:
        az = math.radians(20.0) + u * math.radians(320.0)
        if v < 0.16:
            u_sh = v / 0.16
            y = 1.450 - 0.084 * (u_sh ** 1.25)
            rx = 0.084 + (sw - 0.084) * math.sin(u_sh * math.pi * 0.5)
            rz = 0.084 + 0.044 * math.sin(u_sh * math.pi * 0.5)
        else:
            u_sk = (v - 0.16) / 0.84
            y = 1.366 - (hlen - 0.084) * u_sk
            rx = sw + 0.140 * (u_sk ** 1.12)
            rz = 0.128 + 0.098 * (u_sk ** 1.08)
        z_off = -0.004 - 0.040 * (v ** 1.15)
        sa, ca = math.sin(az), math.cos(az)
        fold = (0.016 * math.sin(az * 9.0 + 0.4) + 0.008 * math.cos(az * 15.0)) * (v ** 1.12)
        lapel_open = 1.0 + 0.08 * max(0.0, ca) * (v ** 0.9)
        x = sa * (rx * lapel_open + fold)
        z = ca * (rz + fold) + z_off
        y_adj = y + 0.011 * max(0.0, -ca) * ((1.0 - v) ** 2.4)
        y_adj = min(y_adj, _haori_shoulder_ceiling(abs(x)) - thick * 0.55)
        if v > 0.85:
            y_adj -= 0.036 * ((v - 0.85) / 0.15) * (0.5 + 0.5 * math.sin(az * 6.0 + 0.8))
        return np.array([x, y_adj, z], dtype=np.float64)

    mP, mU, mI = sheet(
        _mantle_mid, nu=34, nv=22, thick=thick,
        outward=lambda p: np.array([p[0], 0.10 * max(0.0, p[1] - 1.34), p[2] + 0.004], dtype=np.float64),
        closed_u=False, u_scale=2.4, v_scale=1.0, hem_roll=0.50,
    )
    # Keep outer/inner top shoulder vertices strictly below smooth C^1 ceiling
    ceil_m = np.array([_haori_shoulder_ceiling(abs(float(x))) for x in mP[:, 0]], dtype=np.float64)
    mP[:, 1] = np.minimum(mP[:, 1], ceil_m)
    parts.append((mP, mU, orient_outward(mP, mI)))

    # 2. Closed solid beveled trapezoidal samurai haori sleeves with rolled cuffs (ZERO open edges!)
    for side, j_sh, j_el in ((1.0, 6, 7), (-1.0, 9, 10)):
        p_sh = np.array([side * 0.126, 1.350, -0.004], dtype=np.float64)
        p_cuff = JOINT_REST[j_el] + np.array([side * 0.022, -0.175, 0.015])
        d = p_cuff - p_sh
        axis = d / max(float(np.linalg.norm(d)), 1e-6)
        ref = np.array([0.0, 0.0, 1.0])
        ex = np.cross(ref, axis)
        ex /= max(float(np.linalg.norm(ex)), 1e-6)
        ez = np.cross(axis, ex)

        def _sleeve_mid(u: float, v: float, _p_sh=p_sh, _d=d, _ex=ex, _ez=ez, _side=side) -> np.ndarray:
            th = u * 2.0 * math.pi
            ct, st = math.cos(th), math.sin(th)
            ctr = _p_sh + _d * v
            rx_s = 0.044 + (sflare * 0.88 - 0.044) * (v ** 0.92)
            rz_s = 0.056 + (sflare * 0.74 - 0.056) * (v ** 0.90)
            fold = 1.0 + 0.075 * math.sin(th * 5.0) * (v ** 1.15)
            pt = ctr + _ex * (ct * rx_s * fold) + _ez * (st * rz_s * fold)
            ceil_y = _haori_shoulder_ceiling(abs(float(pt[0]))) - thick * 0.65 - 0.003
            if pt[1] > ceil_y:
                pt[1] = ceil_y
            if ct * _side < 0.0:
                pt[1] -= 0.088 * abs(ct) * (v ** 1.15)
            return pt

        def _sleeve_out(p: np.ndarray, _p_sh=p_sh, _axis=axis) -> np.ndarray:
            rel = p - _p_sh
            return rel - _axis * float(np.dot(rel, _axis))

        sP, sU, sI = sheet(
            _sleeve_mid, nu=18, nv=14, thick=thick,
            outward=_sleeve_out, closed_u=True, u_scale=1.4, v_scale=0.78, v_offset=0.22, hem_roll=0.55,
        )
        ceil_s = np.array([_haori_shoulder_ceiling(abs(float(x))) - 0.002 for x in sP[:, 0]], dtype=np.float64)
        sP[:, 1] = np.minimum(sP[:, 1], ceil_s)
        parts.append((sP, sU, orient_outward(sP, sI)))

    return _merge_parts(parts)


def _build_obi_sash(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Layered warm weathered ochre-gold obi waist sash + twisted `braid()` front cord knot + hanging sash tails."""
    parts = []
    ow = float(cfg["obi_width"])
    y0 = 0.995
    # Multi-layer wrapped waist sash bands (closed solid tube with subtle ribbed folds)
    rings = []
    for k in range(7):
        u = k / 6.0
        y = y0 + u * ow
        rib = 0.005 * math.sin(u * math.pi * 4.0)
        rings.append(([0.0, y, 0.002], 0.166 + rib, 0.130 + rib, u))
    parts.append(_loft_tube(rings, n_rad=26, cap_bottom=True, cap_top=True, super_p=2.2, u_scale=3.0, v_scale=1.0))

    # Twisted braided obi cord (obijime) wrapping front waist + sculpted front bow knot!
    knot_c = np.array([0.012, y0 + ow * 0.46, 0.138], dtype=np.float64)
    cord_pts = []
    for th in np.linspace(-math.pi * 0.62, math.pi * 0.62, 17):
        cord_pts.append([math.sin(th) * 0.172, y0 + ow * 0.48 + 0.004 * math.cos(th * 2.0), math.cos(th) * 0.138 + 0.003])
    parts.append(braid(cord_pts, r=0.0085, closed=False, turns=7.0, sides=6, step=0.016, strands=2))

    # Braided knot collar loops framing the front tie
    knot_path = [
        knot_c + np.array([-0.042, -0.006, -0.008]),
        knot_c + np.array([-0.020,  0.012,  0.014]),
        knot_c + np.array([ 0.000,  0.016,  0.018]),
        knot_c + np.array([ 0.022,  0.010,  0.014]),
        knot_c + np.array([ 0.044, -0.008, -0.006]),
    ]
    parts.append(braid(knot_path, r=0.014, closed=False, turns=3.0, sides=7, step=0.011, strands=2,
                       taper=[0.75, 1.0, 1.12, 1.0, 0.75]))

    # Two hanging weathered ochre-gold obi sash tails draping cleanly down front hakama!
    tail_defs = [
        ([knot_c, knot_c + np.array([-0.012, -0.14, 0.018]), knot_c + np.array([-0.022, -0.28, 0.026]),
          knot_c + np.array([-0.014, -0.40, 0.022])], [0.030, 0.036, 0.042, 0.046]),
        ([knot_c + np.array([0.020, -0.01, -0.002]), knot_c + np.array([0.046, -0.12, 0.014]),
          knot_c + np.array([0.064, -0.24, 0.020]), knot_c + np.array([0.072, -0.34, 0.016])],
         [0.028, 0.032, 0.036, 0.038]),
    ]
    for pts, widths in tail_defs:
        parts.append(_sculpted_lock(pts, widths, thickness=0.009, side_hint=np.array([0.0, 0.0, 1.0])))
    return _merge_parts(parts)


def _build_sdf_hair_crown(cfg: dict, hc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sculpted sleek `flat_capsule` SDF swept ronin hair crown (`surface_nets` + `relax`).

    Replaces the 10 spiky crown/side ribbon strips with one cohesive watertight sculpted hair volume
    matching `char_design_sheet.png`'s sleeker windswept samurai silhouette:
      - Zero straight horizontal dark forehead cap edge (cleanly carved above brows via `smax`)
      - Zero brow/eye obstruction (`z > 0.045, y < 1.662` carved away smoothly)
      - 0 open edges & positive signed volume!
    """
    # Precompute smooth-interpolated swept hair lobes (Catmull-Rom `smooth_path_radii`)
    lobe_defs = [
        # (control_points_relative_to_hc, radii, flat_normal, flatten, exp_e)
        # Crown left & right parted sweeps (sleek layered flow from off-center part +0.012x!)
        ([(0.012, 0.132, 0.018), (0.062, 0.122, -0.006), (0.104, 0.082, -0.036), (0.124, 0.016, -0.058)],
         [0.036, 0.040, 0.034, 0.014], (0.30, 0.85, 0.40), 0.62, 1.68),
        ([(0.006, 0.130, 0.018), (-0.056, 0.120, -0.006), (-0.100, 0.080, -0.036), (-0.122, 0.014, -0.058)],
         [0.036, 0.040, 0.034, 0.014], (-0.30, 0.85, 0.40), 0.62, 1.68),
        # Subtle swept side temple waves (sleek downward-back flow — NOT spiky horizontal antennae!)
        ([(0.072, 0.082, 0.034), (0.108, 0.048, -0.004), (0.126, -0.012, -0.042), (0.132, -0.064, -0.068)],
         [0.026, 0.030, 0.024, 0.010], (0.88, 0.12, 0.45), 0.56, 1.65),
        ([(-0.072, 0.082, 0.034), (-0.108, 0.048, -0.004), (-0.126, -0.012, -0.042), (-0.132, -0.064, -0.068)],
         [0.026, 0.030, 0.024, 0.010], (-0.88, 0.12, 0.45), 0.56, 1.65),
        # Rear crown volume & swept nape layers flowing smoothly into behind-ear Verlet locks
        ([(0.048, 0.108, -0.048), (0.082, 0.052, -0.094), (0.098, -0.024, -0.118), (0.104, -0.096, -0.128)],
         [0.038, 0.042, 0.034, 0.015], (0.45, 0.10, -0.88), 0.64, 1.72),
        ([(-0.048, 0.108, -0.048), (-0.082, 0.052, -0.094), (-0.098, -0.024, -0.118), (-0.104, -0.096, -0.128)],
         [0.038, 0.042, 0.034, 0.015], (-0.45, 0.10, -0.88), 0.64, 1.72),
        ([(0.000, 0.114, -0.058), (0.004, 0.046, -0.110), (0.008, -0.036, -0.126), (0.012, -0.112, -0.130)],
         [0.046, 0.048, 0.038, 0.016], (0.0, 0.10, -1.0), 0.66, 1.74),
        # Gentle tousled rear-side wind-swept tips (soft ~22 deg flare matching char_design_sheet.png)
        ([(0.096, 0.028, -0.046), (0.128, -0.004, -0.072), (0.152, -0.038, -0.096)],
         [0.022, 0.019, 0.007], (0.55, 0.35, -0.75), 0.56, 1.65),
        ([(-0.096, 0.028, -0.046), (-0.128, -0.004, -0.072), (-0.150, -0.038, -0.096)],
         [0.022, 0.019, 0.007], (-0.55, 0.35, -0.75), 0.56, 1.65),
    ]
    lobes_baked = []
    for pts, rads, nrm, flt, ee in lobe_defs:
        sp, sr = smooth_path_radii(np.asarray(pts, dtype=np.float64) + hc[None, :], rads, steps=3)
        lobes_baked.append((sp, sr, nrm, flt, ee))

    # Subtle carved crown part & side-wave V-creases (in relative x, z)
    part_crease = [(0.012, 0.060), (0.010, 0.010), (0.004, -0.048), (0.000, -0.095)]

    def hair_sdf(p: np.ndarray) -> np.ndarray:
        # Base fitted cranium volume (sleek, NOT round bowl helmet!)
        d = sd_ellipsoid(p, hc + np.array([0.0, 0.028, -0.016]), (0.108, 0.114, 0.118))
        d = smin(d, sd_ellipsoid(p, hc + np.array([0.0, -0.028, -0.046]), (0.104, 0.096, 0.098)), 0.022)
        for sp, sr, nrm, flt, ee in lobes_baked:
            ld = None
            for k in range(len(sp) - 1):
                seg = flat_capsule(p, sp[k], sp[k + 1], sr[k], sr[k + 1], nrm, flt, ee)
                ld = seg if ld is None else smin(ld, seg, 0.006)
            d = smin(d, ld, 0.014)
        # Subtle carved crown part groove on top surface
        rx_p = p[..., 0] - hc[0]
        ry_p = p[..., 1] - hc[1]
        rz_p = p[..., 2] - hc[2]
        top_mask = np.clip((ry_p - 0.075) / 0.045, 0.0, 1.0)
        d = d + slot_crease_2d(rx_p, rz_p, part_crease, depth=0.0065, half_w=0.014, soft=0.003) * top_mask
        # Cleanly carve out the frontal face & eyebrow/forehead zone so ZERO dark cap edge or brow overlap!
        face_cut = sd_ellipsoid(p, hc + np.array([0.0, -0.024, 0.078]), (0.088, 0.104, 0.082))
        d = smax(d, -face_cut, 0.012)
        # Carve soft arched neckline underneath back-of-head so neck stays clean
        neck_cut = sd_ellipsoid(p, hc + np.array([0.0, -0.155, 0.018]), (0.074, 0.068, 0.078))
        d = smax(d, -neck_cut, 0.010)
        return d

    h_step = float(cfg.get("hair_sdf_step", 0.0082))
    lo = hc + np.array([-0.185, -0.155, -0.175])
    hi = hc + np.array([0.185, 0.178, 0.130])
    v, t = blob(hair_sdf, lo, hi, h_step, iters=5, sharp=False, min_faces=120)

    # Clean cylindrical UVs around head center
    rel = v - hc[None, :]
    az = np.arctan2(rel[:, 0], -rel[:, 2])
    u = (az / (2.0 * math.pi) + 0.5) * 2.0
    vv = np.clip((rel[:, 1] + 0.15) / 0.32, 0.0, 1.0)
    uv = np.stack([u, vv], axis=1)
    return v, uv, t


def _build_ronin_hair(cfg: dict) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], list[dict]]:
    """Sculpted sleek windswept raven-black ronin hair matching `char_design_sheet.png`:
    watertight `flat_capsule` SDF swept crown (`surface_nets` + `relax`) + 7 sleek asymmetrical
    parted forehead bangs (0 brow obstruction!) + cheek-hugging jaw locks + 8 Verlet back-hair locks."""
    hair_parts = []
    verlet_chains: list[dict] = []
    v_cursor = 0
    hc = np.array([0.0, 1.616, 0.022], dtype=np.float64)

    # 1. Sleek watertight sculpted SDF hair crown & swept side/nape volume (ZERO bowl-helmet, ZERO spiky ribbons!)
    crown = _build_sdf_hair_crown(cfg, hc)
    hair_parts.append(crown)
    v_cursor += len(crown[0])

    # 2. 7 Sleek Asymmetrical Parted Forehead Bangs radiating from an off-center part (+7 deg),
    #    framing upper forehead & temples cleanly while keeping BOTH eyes & eyebrows 100% unobstructed!
    blen = float(cfg["bang_length"])
    bang_specs = [
        # (part_az_deg, tip_az_deg, start_el_deg, tip_el_deg, base_w, out_lift)
        (  8,  -3, 66, 23.2, 0.022, 0.015),  # airy center-left parted wisp over glabella
        (  6,  21, 64, 23.4, 0.025, 0.015),  # left-inner sweeping bang cleanly above brow
        (  2, -19, 64, 22.8, 0.025, 0.015),  # right-inner asymmetrical bang cleanly above brow
        ( 16,  39, 60, 19.8, 0.026, 0.016),  # left mid-outer staggered lock
        (-12, -38, 60, 20.2, 0.026, 0.016),  # right mid-outer staggered lock
        ( 26,  53, 54,  7.5, 0.025, 0.016),  # left temple framing wisp (outside eyebrow!)
        (-24, -52, 54,  6.8, 0.025, 0.016),  # right temple framing wisp (outside eyebrow!)
    ][:int(cfg["bang_count"])]
    for p_az, t_az, s_el, t_el, bw, lift in bang_specs:
        pts, widths = [], []
        n_b = 7
        for k in range(n_b):
            u = k / (n_b - 1)
            az = math.radians(p_az + (t_az - p_az) * (u ** 0.88))
            el = math.radians(s_el + (t_el - s_el) * (u ** 1.05))
            surf = _ronin_head_point(az, el, cfg)
            out = surf - hc
            out /= max(float(np.linalg.norm(out)), 1e-6)
            bump = lift * (0.40 + 0.60 * math.sin(u * math.pi * 0.85))
            pts.append(surf + out * bump + np.array([0.0, -0.005 * blen * u, 0.0]))
            widths.append(bw * (0.86 + 0.24 * math.sin(u * math.pi)) * (1.0 - 0.78 * (u ** 1.55)))
        bp, bu, bi = _sculpted_lock(pts, widths, thickness=0.008, side_hint=np.array([0.0, 0.0, 1.0]))
        hair_parts.append((bp, bu, bi))
        v_cursor += len(bp)

    # 3. Cheek-hugging jawline side locks draping gently down along ears/jaw (matching char_design_sheet.png!)
    for side in (-1.0, 1.0):
        for az_d, el_d, jaw_in, L_t, bw in [
            (74, 18, -0.014, 0.135, 0.022),
            (88, 12,  0.004, 0.152, 0.024),
            (102, 6,  0.022, 0.145, 0.022),
        ]:
            r0 = _ronin_head_point(math.radians(side * az_d), math.radians(el_d), cfg) + np.array([side * 0.012, 0.0, -0.006])
            pts = [
                r0,
                r0 + np.array([side * 0.016, -L_t * 0.34, -0.010]),
                r0 + np.array([side * (0.014 + jaw_in * 0.6), -L_t * 0.70, -0.016]),
                r0 + np.array([side * (0.008 + jaw_in),       -L_t * 1.00, -0.022]),
            ]
            sp, su, si = _sculpted_lock(pts, [bw, bw * 0.95, bw * 0.68, bw * 0.28],
                                       thickness=0.0085, side_hint=np.array([0.0, 0.0, 1.0]))
            hair_parts.append((sp, su, si))
            v_cursor += len(sp)

    # 4. 8 Staggered Tapered Verlet Back-Hair Locks (ALL rooted behind ears |az| >= 118 deg!)
    bhl = float(cfg["back_hair_length"])
    back_specs = [
        ( 120, 22, 0.78, 8, 0.026, 0.78, ( 0.08, -0.26, -0.10)),
        ( 136, 14, 0.92, 9, 0.030, 0.92, ( 0.10, -0.28, -0.14)),
        ( 154, 24, 1.04, 9, 0.034, 1.02, ( 0.09, -0.30, -0.16)),
        ( 170, 16, 1.12, 10, 0.036, 1.10, ( 0.07, -0.32, -0.18)),
        (-170, 16, 1.10, 10, 0.036, 1.08, ( 0.05, -0.32, -0.18)),
        (-154, 24, 1.00, 9, 0.034, 0.98, ( 0.04, -0.30, -0.16)),
        (-136, 14, 0.90, 9, 0.030, 0.88, ( 0.03, -0.28, -0.14)),
        (-120, 22, 0.76, 8, 0.026, 0.75, ( 0.03, -0.26, -0.12)),
    ][:int(cfg["back_hair_strands"])]
    for az_d, el_d, lmul, n_seg, bw, wgain, droop in back_specs:
        az, el = math.radians(az_d), math.radians(el_d)
        root_pt = _ronin_head_point(az, el, cfg)
        out = root_pt - hc
        out /= max(float(np.linalg.norm(out)), 1e-6)
        root_pt = root_pt + out * 0.018
        dv = np.array(droop, dtype=np.float64)
        dv /= max(float(np.linalg.norm(dv)), 1e-6)
        length = bhl * lmul
        pts = [root_pt + dv * (length * k / (n_seg - 1)) for k in range(n_seg)]
        widths = [bw * (1.0 - 0.72 * (k / (n_seg - 1)) ** 1.25) for k in range(n_seg)]
        rp, ru, ri = _sculpted_lock(pts, widths, thickness=0.010, side_hint=np.array([0.0, 0.0, 1.0]))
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

    return _merge_parts(hair_parts), verlet_chains


def _build_grounded_foot_and_waraji(p_ank: np.ndarray, p_mid_calf: np.ndarray, side: float):
    """Build explicitly world-aligned grounded bare foot (char_skin), dark waraji straps (char_tunic_hakama),
    and flat woven straw waraji sole + kyahan spiral binding cords (char_obi).

    Uses explicit world (X=width, Y=height, Z=length) cross-sections so soles rest 100% flat on y=0.000
    (0.24 m long x 0.094 m wide, slight natural 6 deg outward toe turnout — ZERO pointed vertical spikes!).
    """
    yaw = math.radians(side * 6.5)
    cy, sy = math.cos(yaw), math.sin(yaw)

    def _rot_xz(pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        dx = pts[:, 0] - p_ank[0]
        dz = pts[:, 2] - p_ank[2]
        out[:, 0] = p_ank[0] + dx * cy + dz * sy
        out[:, 2] = p_ank[2] - dx * sy + dz * cy
        return out

    def _horiz_loft(slices: list[tuple[float, float, float, float]], n_rad: int = 14,
                    super_p: float = 2.8, u_scale: float = 1.6, v_scale: float = 1.6):
        """Loft explicitly along +Z with X=horizontal half-width, Y=[y_bot, y_top] height."""
        thetas = np.linspace(0.0, 2.0 * math.pi, n_rad, endpoint=False)
        P, U = [], []
        nr = len(slices)
        for ri, (zc, hw, yb, yt) in enumerate(slices):
            yc = 0.5 * (yb + yt)
            hh = 0.5 * (yt - yb)
            t = ri / max(nr - 1, 1)
            for ti, th in enumerate(thetas):
                ct, st = math.cos(th), math.sin(th)
                sx = math.copysign(abs(ct) ** (2.0 / super_p), ct)
                sy_ = math.copysign(abs(st) ** (2.0 / super_p), st)
                P.append([p_ank[0] + sx * hw, yc + sy_ * hh, p_ank[2] + zc])
                U.append([(ti / n_rad) * u_scale, t * v_scale])
        I = []
        for ri in range(nr - 1):
            r0, r1 = ri * n_rad, (ri + 1) * n_rad
            for ti in range(n_rad):
                tn = (ti + 1) % n_rad
                I.append([r0 + ti, r0 + tn, r1 + tn])
                I.append([r0 + ti, r1 + tn, r1 + ti])
        # Flat heel & toe caps
        bc = len(P)
        z0, _, yb0, yt0 = slices[0]
        P.append([p_ank[0], 0.5 * (yb0 + yt0), p_ank[2] + z0])
        U.append([0.5, 0.0])
        for ti in range(n_rad):
            I.append([bc, (ti + 1) % n_rad, ti])
        tc = len(P)
        z1, _, yb1, yt1 = slices[-1]
        P.append([p_ank[0], 0.5 * (yb1 + yt1), p_ank[2] + z1])
        U.append([0.5, 1.0])
        r0 = (nr - 1) * n_rad
        for ti in range(n_rad):
            I.append([tc, r0 + ti, r0 + ((ti + 1) % n_rad)])
        v_rot = _rot_xz(np.array(P, dtype=np.float64))
        return v_rot, np.array(U, dtype=np.float64), orient_outward(v_rot, np.array(I, dtype=np.int32))

    # 1. Flat woven straw waraji sole resting firmly on y = [0.000, 0.025] (length 0.24 m, width 0.094 m!)
    sole = _horiz_loft([
        (-0.072, 0.036, 0.000, 0.025),
        (-0.042, 0.041, 0.000, 0.024),
        ( 0.015, 0.042, 0.000, 0.024),
        ( 0.088, 0.047, 0.000, 0.025),
        ( 0.145, 0.044, 0.001, 0.025),
        ( 0.168, 0.032, 0.004, 0.024),
    ], n_rad=16, super_p=3.4, u_scale=2.2, v_scale=2.6)

    # 2. Grounded bare foot nested cleanly ON TOP of sole (y = [0.023, 0.078], NEVER sticking below sole!)
    foot_skin = _horiz_loft([
        (-0.056, 0.030, 0.025, 0.076),
        (-0.018, 0.034, 0.024, 0.078),
        ( 0.035, 0.036, 0.024, 0.068),
        ( 0.095, 0.040, 0.024, 0.052),
        ( 0.138, 0.037, 0.024, 0.044),
        ( 0.155, 0.026, 0.025, 0.039),
    ], n_rad=14, super_p=2.6, u_scale=1.2, v_scale=1.4)

    # 3. Dark cloth sandal toe-bridge + crisscrossing instep straps (char_tunic_hakama)
    strap_parts = []
    # Front toe-bridge strap gripping across forefoot
    strap_parts.append(_horiz_loft([
        (0.082, 0.044, 0.018, 0.058),
        (0.108, 0.044, 0.018, 0.055),
    ], n_rad=14, super_p=2.6))
    # Ankle heel-cup binding strap
    strap_parts.append(_horiz_loft([
        (-0.060, 0.040, 0.020, 0.086),
        (-0.010, 0.042, 0.020, 0.088),
    ], n_rad=14, super_p=2.4))
    # Diagonal crisscrossing instep straps on both sides of the foot
    for xs in (-1.0, 1.0):
        pts = _rot_xz(np.array([
            [p_ank[0] + xs * 0.041, 0.022, p_ank[2] + 0.098],
            [p_ank[0] + xs * 0.016, 0.065, p_ank[2] + 0.050],
            [p_ank[0] - xs * 0.038, 0.078, p_ank[2] - 0.005],
        ], dtype=np.float64))
        strap_parts.append(_sculpted_lock(list(pts), [0.010, 0.011, 0.010], thickness=0.006,
                                          side_hint=np.array([0.0, 1.0, 0.0])))

    # 4. Twisted `braid()` ochre straw-cord spiral wraps around kyahan shin guards (0 open edges, matching design sheet!)
    obi_parts = [sole]
    for k in range(4):
        u = 0.08 + 0.80 * (k / 3.0)
        y_c = p_ank[1] + 0.014 + u * (p_mid_calf[1] - p_ank[1])
        r_shin = 0.049 + u * 0.016
        tilt = 0.016 * (1.0 if k % 2 == 0 else -1.0)
        ths = np.linspace(0.0, 2.0 * math.pi, 17)
        ring_pts = np.stack([
            p_ank[0] + (r_shin + 0.004) * np.cos(ths),
            y_c + tilt * np.sin(ths),
            p_ank[2] + (r_shin + 0.005) * np.sin(ths),
        ], axis=1)
        obi_parts.append(braid(ring_pts, r=0.0068, closed=True, turns=5.0, sides=6, step=0.016, strands=2))

    return foot_skin, _merge_parts(strap_parts), _merge_parts(obi_parts)


def _build_ronin_geometry(cfg: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Build all 6 primitives of the custom stylized ronin hero."""
    head_skin, face_part = _build_ronin_head_and_face(cfg)

    # ---- Part 0: char_skin (watertight sculpted head/ears + neck + wrists/hands + grounded feet -> 0 open edges!)
    nt = float(cfg["neck_taper"])
    neck = _loft_tube([
        ([0.0, 1.38, 0.016], nt * 1.48, nt * 1.38, 0.0),   # upper chest throat base under kimono V-collar
        ([0.0, 1.44, 0.012], nt * 1.12, nt * 1.10, 0.35),
        ([0.0, 1.50, 0.016], nt * 1.00, nt * 1.00, 0.72),
        ([0.0, 1.55, 0.020], nt * 1.04, nt * 1.02, 1.00),
    ], n_rad=20, cap_bottom=True, cap_top=True, u_scale=1.0, v_scale=1.0)
    # Exposed lower wrists emerging cleanly from layered inner kimono cuffs + sculpted hands
    l_wrist_skin = _limb_loft(JOINT_REST[8] + np.array([0.01, 0.06, -0.01]), JOINT_REST[8],
                              [(0.0, 0.030, 0.026), (1.0, 0.026, 0.022)], n_rad=10)
    r_wrist_skin = _limb_loft(JOINT_REST[11] + np.array([-0.01, 0.06, -0.01]), JOINT_REST[11],
                              [(0.0, 0.030, 0.026), (1.0, 0.026, 0.022)], n_rad=10)
    l_hand = _sculpted_hand(JOINT_REST[8], 1.0)
    r_hand = _sculpted_hand(JOINT_REST[11], -1.0)

    # Build grounded feet, dark waraji straps, and woven straw soles + kyahan cord wraps
    feet_skin, waraji_straps, foot_obi_parts = [], [], []
    for side, j_knee, j_ank in ((1.0, 13, 14), (-1.0, 16, 17)):
        p_mid_calf = JOINT_REST[j_knee] * 0.62 + JOINT_REST[j_ank] * 0.38
        f_skin, f_straps, f_obi = _build_grounded_foot_and_waraji(JOINT_REST[j_ank], p_mid_calf, side)
        feet_skin.append(f_skin)
        waraji_straps.append(f_straps)
        foot_obi_parts.append(f_obi)
    skin_pos, skin_uv, skin_idx = _merge_parts([head_skin, neck, l_wrist_skin, r_wrist_skin, l_hand, r_hand] + feet_skin)

    # ---- Part 1: char_face_sdf
    face_pos, face_uv, face_idx = face_part

    # ---- Part 2: char_hair
    (hair_pos, hair_uv, hair_idx), verlet_chains = _build_ronin_hair(cfg)

    # ---- Part 3: char_tunic_hakama (layered kimono V-collar tunic + inner cuffs + 8-pleat hakama + kyahan + straps)
    th_parts = []
    # Inner charcoal-indigo kimono torso
    th_parts.append(_loft_tube([
        ([0.0, 0.88, 0.000], 0.160, 0.122, 0.00),
        ([0.0, 0.99, 0.000], 0.150, 0.116, 0.22),
        ([0.0, 1.14, 0.000], 0.162, 0.120, 0.52),
        ([0.0, 1.30, 0.000], 0.184, 0.122, 0.82),
        ([0.0, 1.41, 0.002], 0.126, 0.094, 0.94),
        ([0.0, 1.45, 0.006], 0.082, 0.080, 1.00),
    ], n_rad=24, cap_bottom=True, super_p=2.2, u_scale=2.2, v_scale=2.0))

    # Crisp diagonal layered kimono V-collar lapels crossing chest (left-over-right traditional samurai fold!)
    for side, z_bias in ((1.0, 0.006), (-1.0, 0.0)):
        c_pts = [
            np.array([side * 0.080, 1.454, 0.018 + z_bias]),
            np.array([side * 0.068, 1.388, 0.096 + z_bias]),
            np.array([side * 0.018, 1.285, 0.128 + z_bias]),
            np.array([-side * 0.042, 1.155, 0.124 + z_bias]),
        ]
        th_parts.append(_sculpted_lock(c_pts, [0.024, 0.028, 0.028, 0.024], thickness=0.011,
                                       side_hint=np.array([0.0, 0.0, 1.0])))

    # Layered inner forearm kimono sleeves tucked cleanly INSIDE haori shoulder yoke (ZERO shoulder poke-through!)
    for side, j_sh, j_el, j_wr in ((1.0, 6, 7, 8), (-1.0, 9, 10, 11)):
        p_sh, p_el, p_wr = JOINT_REST[j_sh], JOINT_REST[j_el], JOINT_REST[j_wr]
        uP, uU, uI = _limb_loft(p_sh + np.array([-side * 0.045, -0.088, 0.0]), p_el,
                                [(0.0, 0.040, 0.044), (0.5, 0.048, 0.050), (1.0, 0.052, 0.054)],
                                n_rad=14, cap0=False)
        for vi in range(len(uP)):
            ceil_y = _haori_shoulder_ceiling(abs(uP[vi, 0])) - 0.018
            if uP[vi, 1] > ceil_y:
                uP[vi, 1] = ceil_y
        th_parts.append((uP, uU, uI))
        th_parts.append(_limb_loft(p_el, p_wr + np.array([side * 0.01, 0.055, -0.01]), [
            (0.0, 0.068, 0.070), (0.55, 0.060, 0.062), (1.0, 0.046, 0.048)
        ], n_rad=14, cap1=False))

    # Voluminous 8-pleat dark slate-indigo hakama trousers flaring to mid-calf, cinched cleanly into shin wraps!
    hf = float(cfg["hakama_fullness"])
    for side, j_hip, j_knee, j_ank in ((1.0, 12, 13, 14), (-1.0, 15, 16, 17)):
        p_hip, p_knee, p_ank = JOINT_REST[j_hip], JOINT_REST[j_knee], JOINT_REST[j_ank]
        p_mid_calf = p_knee * 0.62 + p_ank * 0.38
        th_parts.append(_limb_loft(p_hip + np.array([0.0, 0.07, 0.0]), p_mid_calf, [
            (0.00, hf * 0.86, hf * 0.82),
            (0.28, hf * 1.00, hf * 0.96),
            (0.62, hf * 1.08, hf * 1.02),
            (0.88, hf * 0.94, hf * 0.90),
            (1.00, 0.062, 0.064),
        ], n_rad=20, pleat_amp=0.11, pleat_freq=8, u_scale=2.0, v_scale=2.2))
        # Wrapped dark shin guards (kyahan) down to ankle strap
        th_parts.append(_limb_loft(p_mid_calf + np.array([0.0, 0.02, 0.0]), p_ank + np.array([0.0, -0.005, 0.0]), [
            (0.00, 0.062, 0.064), (0.25, 0.057, 0.060), (0.50, 0.052, 0.056),
            (0.75, 0.048, 0.052), (1.00, 0.044, 0.048),
        ], n_rad=14, pleat_amp=0.04, pleat_freq=4))
    th_parts.extend(waraji_straps)

    # Front hakama center flap drape panels below obi
    for side in (-1.0, 1.0):
        fp = [
            np.array([side * 0.045, 0.99, 0.125]),
            np.array([side * 0.065, 0.82, 0.145]),
            np.array([side * 0.082, 0.66, 0.140]),
        ]
        th_parts.append(_sculpted_lock(fp, [0.068, 0.088, 0.095], thickness=0.010, side_hint=np.array([0.0, 0.0, 1.0])))

    th_pos, th_uv, th_idx = _merge_parts(th_parts)

    # ---- Part 4: char_haori
    haori_pos, haori_uv, haori_idx = _build_haori_panel(cfg)

    # ---- Part 5: char_obi (waist obi sash + woven straw waraji soles + kyahan spiral binding cords)
    obi_pos, obi_uv, obi_idx = _merge_parts([_build_obi_sash(cfg)] + foot_obi_parts)

    prims_raw = [
        {"name": "char_skin",         "pos": skin_pos,  "uv": skin_uv,  "idx": skin_idx,  "material": 0},
        {"name": "char_face_sdf",     "pos": face_pos,  "uv": face_uv,  "idx": face_idx,  "material": 1},
        {"name": "char_hair",         "pos": hair_pos,  "uv": hair_uv,  "idx": hair_idx,  "material": 2},
        {"name": "char_tunic_hakama", "pos": th_pos,    "uv": th_uv,    "idx": th_idx,    "material": 3},
        {"name": "char_haori",        "pos": haori_pos, "uv": haori_uv, "idx": haori_idx, "material": 4},
        {"name": "char_obi",          "pos": obi_pos,   "uv": obi_uv,   "idx": obi_idx,   "material": 5},
    ]
    mats = [
        {"name": "char_skin",         "base_color": (*cfg["skin_tint"], 1.0), "roughness": 0.54, "metallic": 0.0, "double_sided": False},
        {"name": "char_face_sdf",     "base_color": (*cfg["skin_tint"], 1.0), "roughness": 0.50, "metallic": 0.0, "double_sided": False},
        {"name": "char_hair",         "base_color": (*cfg["hair_tint"], 1.0), "roughness": 0.42, "metallic": 0.0, "double_sided": True},
        {"name": "char_tunic_hakama", "base_color": (0.14, 0.17, 0.22, 1.0),  "roughness": 0.84, "metallic": 0.0, "double_sided": True},
        {"name": "char_haori",        "base_color": (0.16, 0.20, 0.27, 1.0),  "roughness": 0.82, "metallic": 0.0, "double_sided": False},
        {"name": "char_obi",          "base_color": (0.76, 0.56, 0.28, 1.0),  "roughness": 0.80, "metallic": 0.0, "double_sided": True},
    ]
    return prims_raw, mats, verlet_chains


# ---------------------------------------------------------- LBS & pose library
# Note on Rz sign: for downward-hanging arms, L_shoulder rz < 0 pulls arm INWARD toward torso,
# and R_shoulder rz > 0 pulls arm INWARD toward torso (eliminating stiff wide A-pose!).
RONIN_POSES: dict[str, dict[str, tuple[float, float, float]]] = {
    "calm": {
        "pelvis":     ( 0.0,  5.0,  0.0),
        "spine":      ( 0.6, -1.8,  0.8),
        "chest":      (-1.0, -2.5,  0.5),
        "neck":       ( 0.6, -1.2, -0.5),
        "head":       ( 0.8,  1.2,  1.2),
        "L_shoulder": ( 2.5,  2.0, -9.5),
        "L_elbow":    (-16.0, 0.0, -2.5),
        "R_shoulder": ( 5.5, -3.0,  8.2),
        "R_elbow":    (-22.0, 0.0,  3.5),
        "L_hip":      ( 0.0, -5.0,  0.0),
        "R_hip":      ( 0.0, -5.0,  0.0),
    },
    "walk": {
        "pelvis":     ( 2.0,  6.0,  1.5),
        "spine":      ( 2.5, -3.0, -1.0),
        "chest":      ( 1.0, -5.0,  0.0),
        "neck":       (-1.5,  2.0,  0.0),
        "head":       (-1.0,  1.5,  0.5),
        "L_shoulder": (14.0,  0.0, -6.0),
        "L_elbow":    (-18.0, 0.0, -2.0),
        "R_shoulder": (-12.0, 0.0,  6.0),
        "R_elbow":    (-16.0, 0.0,  2.0),
        "L_hip":      (-16.0, 0.0,  0.0),
        "L_knee":     ( 12.0, 0.0,  0.0),
        "R_hip":      ( 14.0, 0.0,  0.0),
        "R_knee":     ( 18.0, 0.0,  0.0),
    },
    "curiosity": {
        "pelvis":     ( 0.0, -3.0,  0.0),
        "spine":      ( 1.5,  2.0,  0.0),
        "chest":      (-1.0,  3.0,  1.5),
        "neck":       (-1.5, -2.0,  3.5),
        "head":       (-2.5, -4.0,  5.5),
        "L_shoulder": ( 4.0,  0.0, -7.5),
        "L_elbow":    (-18.0, 0.0, -2.0),
        "R_shoulder": ( 8.0, -4.0,  7.0),
        "R_elbow":    (-24.0, 0.0,  3.0),
    },
    "dread_recoil": {
        "pelvis":     ( 1.0, -2.0,  0.0),
        "spine":      ( 1.2,  0.0,  0.0),
        "chest":      ( 1.5,  1.2, -0.8),
        "neck":       ( 1.5,  0.0,  0.0),
        "head":       ( 2.2, -1.8, -1.4),
        "L_shoulder": ( 9.0,  5.0, -6.0),
        "L_elbow":    (-22.0, 0.0, -3.0),
        "R_shoulder": (13.0, -6.0,  6.5),
        "R_elbow":    (-32.0, 0.0,  4.0),
    },
    "brace_against_wind": {
        "pelvis":     (-2.0,  6.0,  0.0),
        "spine":      ( 2.0, -4.0,  1.0),
        "chest":      (-2.5, -6.0,  1.2),
        "neck":       ( 1.5,  3.5,  0.0),
        "head":       ( 1.8,  1.0, -0.8),
        "L_shoulder": (-4.0,  7.0, -5.0),
        "L_elbow":    (-26.0, 0.0, -4.0),
        "R_shoulder": (16.0, -10.0, 5.5),
        "R_elbow":    (-38.0, 0.0,  6.0),
    },
    "sorrow": {
        "pelvis":     ( 0.5,  0.0,  0.0),
        "spine":      ( 1.8,  0.0,  0.0),
        "chest":      ( 2.0,  0.0,  0.0),
        "neck":       ( 2.0,  0.0,  1.0),
        "head":       ( 3.2,  1.0,  2.2),
        "L_shoulder": ( 6.0,  3.0, -8.5),
        "L_elbow":    (-16.0, 0.0, -2.0),
        "R_shoulder": ( 6.0, -3.0,  8.5),
        "R_elbow":    (-16.0, 0.0,  2.0),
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


def _pose_arr(spec) -> np.ndarray:
    arr = np.zeros((len(JOINT_SPEC), 3), dtype=np.float64)
    if isinstance(spec, str):
        key = spec.strip().lower().replace(" ", "_").replace("-", "_")
        aliases = {
            "calm_stance": "calm", "idle": "calm", "neutral": "calm",
            "dread": "dread_recoil", "rage": "brace_against_wind", "rage_brace": "brace_against_wind",
            "resolve": "brace_against_wind", "brace": "brace_against_wind", "awe": "curiosity",
        }
        d = RONIN_POSES.get(aliases.get(key, key), RONIN_POSES["calm"])
    elif isinstance(spec, dict):
        d = spec
    else:
        d = RONIN_POSES["calm"]
    for jn, ang in d.items():
        if jn in JOINT_INDEX:
            arr[JOINT_INDEX[jn]] = np.asarray(ang, dtype=np.float64)
    return arr


# Per-joint overlap delays (seconds) for natural Phase 3 follow-through (`code-built-character-skill` principle 5!)
RONIN_JOINT_DELAY: dict[str, float] = {
    "spine":      0.015,
    "chest":      0.025,
    "neck":       0.035,
    "head":       0.055,
    "L_elbow":    0.045,
    "R_elbow":    0.045,
    "L_wrist":    0.065,
    "R_wrist":    0.065,
}


def _solve_fk(joint_eulers: np.ndarray, root_off: np.ndarray,
              enable_leg_ik: bool = True,
              leg_ik_targets: dict[str, tuple[np.ndarray, np.ndarray]] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward kinematics + soft 2-bone leg IK keeping waraji sandals planted flat on ground."""
    n = len(JOINT_SPEC)
    wR = np.zeros((n, 3, 3), dtype=np.float64)
    wp = np.zeros((n, 3), dtype=np.float64)
    sM = np.zeros((n, 4, 4), dtype=np.float64)
    for j in range(n):
        Rl = _euler_xyz(*joint_eulers[j])
        p = JOINT_PARENTS[j]
        if p < 0:
            wR[j] = Rl
            wp[j] = JOINT_REST[j] + root_off
        else:
            wR[j] = wR[p] @ Rl
            wp[j] = wp[p] + wR[p] @ (JOINT_REST[j] - JOINT_REST[p])
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = wR[j]
        M[:3, 3] = wp[j] - wR[j] @ JOINT_REST[j]
        sM[j] = M

    # Soft 2-bone leg IK: pins planted feet cleanly onto y = rest_ankle_y (zero floor sinking / knee snap!)
    if enable_leg_ik:
        for side_lbl, j_hip, j_knee, j_ank in (("L", 12, 13, 14), ("R", 15, 16, 17)):
            # Skip IK if hip/knee explicitly keyed in walk stride unless explicit IK target provided
            has_leg_ang = (float(np.abs(joint_eulers[j_hip, 0])) > 1.5
                           or float(np.abs(joint_eulers[j_knee, 0])) > 1.5)
            if leg_ik_targets and side_lbl in leg_ik_targets:
                tgt, pole = leg_ik_targets[side_lbl]
            elif not has_leg_ang:
                tgt = np.array([JOINT_REST[j_ank, 0], JOINT_REST[j_ank, 1], JOINT_REST[j_ank, 2]], dtype=np.float64)
                pole = wp[j_hip] + np.array([0.0, -0.38, 0.55], dtype=np.float64)
            else:
                continue
            Ru, Rl, E, W = solve_two_bone_ik(
                wp[j_hip], JOINT_REST[j_knee], JOINT_REST[j_ank],
                JOINT_REST[j_hip], tgt, pole, soft=0.004,
            )
            wR[j_hip] = Ru
            wp[j_knee] = E
            wR[j_knee] = Rl
            wp[j_ank] = W
            # Keep foot sole level & grounded (flat world orientation!)
            wR[j_ank] = np.eye(3, dtype=np.float64)
            for jb in (j_hip, j_knee, j_ank):
                M = np.eye(4, dtype=np.float64)
                M[:3, :3] = wR[jb]
                M[:3, 3] = wp[jb] - wR[jb] @ JOINT_REST[jb]
                sM[jb] = M

    return wR, wp, sM


def _skin_weights(positions: np.ndarray, part_name: str) -> tuple[np.ndarray, np.ndarray]:
    V = len(positions)
    if part_name in ("char_face_sdf", "char_hair"):
        j_idx = np.full((V, 2), JOINT_INDEX["head"], dtype=np.int32)
        j_w = np.zeros((V, 2), dtype=np.float64)
        j_w[:, 0] = 1.0
        return j_idx, j_w
    if part_name == "char_obi":
        # Waist obi sash (y > 0.55) follows pelvis/spine; lower kyahan cords & waraji soles follow ankles/shins!
        in_waist = positions[:, 1] > 0.55
        if np.all(in_waist):
            j_idx = np.zeros((V, 2), dtype=np.int32)
            j_idx[:, 0] = JOINT_INDEX["pelvis"]
            j_idx[:, 1] = JOINT_INDEX["spine"]
            u = np.clip((positions[:, 1] - 0.96) / 0.18, 0.0, 1.0)
            j_w = np.stack([1.0 - u * 0.55, u * 0.55], axis=1)
            return j_idx, j_w

    segs = [
        (1, 2, 1), (2, 3, 2), (3, 4, 3), (4, 5, 4), (5, 5, 5),
        (6, 7, 6), (7, 8, 7), (8, 8, 8), (9, 10, 9), (10, 11, 10), (11, 11, 11),
        (12, 13, 12), (13, 14, 13), (14, 14, 14), (15, 16, 15), (16, 17, 16), (17, 17, 17),
    ]
    scores = np.zeros((V, len(JOINT_SPEC)), dtype=np.float64)
    for j0, j1, jb in segs:
        a = np.array([0.0, 1.616, 0.022]) if j0 == 5 else JOINT_REST[j0]
        b = a if j0 == 5 else JOINT_REST[j1]
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        proj = (a + np.clip(np.sum((positions - a) * ab, axis=1) / ab2, 0.0, 1.0)[:, None] * ab[None, :]) if ab2 > 1e-8 else np.broadcast_to(a, (V, 3))
        d = np.linalg.norm(positions - proj, axis=1)
        sig = 0.12 if part_name == "char_haori" else (0.105 if jb in (1, 2, 3, 12, 15) else 0.078)
        scores[:, jb] = np.maximum(scores[:, jb], np.exp(-((d / sig) ** 2)))

    if part_name == "char_obi":
        in_waist = positions[:, 1] > 0.55
        if np.any(in_waist):
            u = np.clip((positions[in_waist, 1] - 0.96) / 0.18, 0.0, 1.0)
            scores[in_waist] = 0.0
            scores[in_waist, JOINT_INDEX["pelvis"]] = 1.0 - u * 0.55
            scores[in_waist, JOINT_INDEX["spine"]] = u * 0.55

    if part_name == "char_haori":
        # Smooth upper shoulder yoke blends strongly to chest so inward arm relaxation NEVER creates shoulder peaks!
        in_yoke = positions[:, 1] > 1.24
        if np.any(in_yoke):
            a = np.clip((positions[in_yoke, 1] - 1.24) / 0.16, 0.0, 1.0)
            scores[in_yoke] *= (1.0 - 0.85 * a)[:, None]
            scores[in_yoke, JOINT_INDEX["chest"]] += 1.6 * a

    if part_name == "char_skin":
        in_head = positions[:, 1] > 1.54
        scores[in_head] = 0.0
        scores[in_head, JOINT_INDEX["head"]] = 1.0
        in_neck = (positions[:, 1] <= 1.54) & (positions[:, 1] > 1.41)
        if np.any(in_neck):
            a = np.clip((positions[in_neck, 1] - 1.42) / 0.12, 0.0, 1.0)
            scores[in_neck] = 0.0
            scores[in_neck, JOINT_INDEX["head"]] = a * 0.65
            scores[in_neck, JOINT_INDEX["neck"]] = 0.35 + 0.35 * (1.0 - abs(a - 0.5) * 2.0)
            scores[in_neck, JOINT_INDEX["chest"]] = (1.0 - a) * 0.65

    # Rigidly pin feet & flat waraji sandals (y <= 0.12) to their respective ankle so soles stay 100% flat on ground!
    if part_name in ("char_skin", "char_tunic_hakama", "char_obi"):
        in_lfoot = (positions[:, 1] <= 0.12) & (positions[:, 0] >= 0.0)
        in_rfoot = (positions[:, 1] <= 0.12) & (positions[:, 0] < 0.0)
        if np.any(in_lfoot):
            scores[in_lfoot] = 0.0
            scores[in_lfoot, JOINT_INDEX["L_ankle"]] = 1.0
        if np.any(in_rfoot):
            scores[in_rfoot] = 0.0
            scores[in_rfoot, JOINT_INDEX["R_ankle"]] = 1.0

    top2 = np.argpartition(scores, -2, axis=1)[:, -2:]
    w2 = np.take_along_axis(scores, top2, axis=1)
    s2 = np.maximum(w2.sum(axis=1, keepdims=True), 1e-12)
    return top2.astype(np.int32), w2 / s2


def _reconstruct_lock_verts(nodes: np.ndarray, widths: list[float], thickness: float) -> np.ndarray:
    """Rebuild XY-flat parallel-transported hair lock vertices from animated Verlet nodes."""
    n = len(nodes)
    out = np.empty((n * 4 + 1, 3), dtype=np.float64)
    prev_side = None
    for k in range(n):
        tan = (nodes[1] - nodes[0]) if k == 0 else ((nodes[-1] - nodes[-2]) if k == n - 1 else (nodes[k + 1] - nodes[k - 1]))
        tan /= max(float(np.linalg.norm(tan)), 1e-6)
        if prev_side is None:
            ref = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.88 else np.array([0.0, 1.0, 0.0])
            side = np.cross(tan, ref)
        else:
            side = prev_side - tan * float(np.dot(prev_side, tan))
            if float(np.linalg.norm(side)) < 1e-4:
                ref = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.88 else np.array([0.0, 1.0, 0.0])
                side = np.cross(tan, ref)
        side /= max(float(np.linalg.norm(side)), 1e-6)
        prev_side = side
        thick_d = np.cross(side, tan)
        thick_d /= max(float(np.linalg.norm(thick_d)), 1e-6)
        v = k / max(n - 1, 1)
        w = widths[k]
        th = thickness * (1.0 - 0.68 * v)
        pt = nodes[k]
        out[k * 4 + 0] = pt - side * w
        out[k * 4 + 1] = pt + thick_d * th
        out[k * 4 + 2] = pt + side * w
        out[k * 4 + 3] = pt - thick_d * th
    out[-1] = nodes[-1] + (nodes[-1] - nodes[-2]) * 0.48
    return out


def _step_back_hair(chains_state: list[dict], skin_M: np.ndarray, head_c: np.ndarray,
                    t: float, dt: float, wind_cfg: dict | None, wind_boost: float = 1.0) -> None:
    """Verlet back-hair spring-chain solver with strict behind-ears plane (ZERO face obstruction!)."""
    substeps = 6
    h = dt / substeps
    grav = np.array([0.0, -9.2, 0.0], dtype=np.float64)
    for st in chains_state:
        M = skin_M[st["joint"]]
        R = M[:3, :3]
        rest = st["rest_nodes"]
        anchor = (R @ rest[0]) + M[:3, 3]
        target1 = (R @ rest[1]) + M[:3, 3]
        cur, prev, seg_lens = st["cur"], st["prev"], st["seg_lens"]
        for _ in range(substeps):
            vel_step = (cur - prev) * 0.90
            vel_mps = (cur - prev) / h
            wind_v, _ = sample_tsushima_wind(cur, t, wind_cfg)
            wind_h = wind_v.copy()
            wind_h[:, 2] = np.minimum(wind_h[:, 2], -2.0)  # stream cleanly rearward over shoulders
            aero = np.clip((wind_h * (0.28 * st["wind_gain"] * wind_boost) - vel_mps) * 4.2, -18.0, 18.0)
            nxt = cur + vel_step + (grav[None, :] + aero) * (h * h)
            nxt[0] = anchor
            nxt[1] = 0.45 * target1 + 0.55 * nxt[1]
            for _it in range(4):
                nxt[0] = anchor
                for k in range(1, len(nxt)):
                    d = nxt[k] - nxt[k - 1]
                    L = float(np.linalg.norm(d))
                    if L > 1e-6:
                        nxt[k] = nxt[k - 1] + d * (seg_lens[k - 1] / L)
                loc = (nxt[1:] - head_c[None, :]) @ R
                loc[:, 2] = np.minimum(loc[:, 2], -0.062)
                dist = np.linalg.norm(loc, axis=1)
                hit = dist < 0.128
                if np.any(hit):
                    loc[hit] = loc[hit] * (0.128 / np.maximum(dist[hit], 1e-5))[:, None]
                    loc[hit, 2] = np.minimum(loc[hit, 2], -0.062)
                nxt[1:] = head_c[None, :] + loc @ R.T
            prev[:] = cur
            cur[:] = nxt


# ----------------------------------------------------------- public bake entry
def bake_custom_ronin(out_dir: Path, frame_count: int = 24, fps: float = 24.0,
                      poses: list[dict] | None = None, wind_cfg: dict | None = None,
                      world_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
                      name: str = "custom_ronin", config_overrides: dict | None = None,
                      force: bool = False) -> dict:
    """Bake custom 6.7-head-tall stylized ronin `.glb`, `VCAC` `.vcache`, and 18-bone colliders."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**CHAR_CONFIG, **(config_overrides or {})}
    if not poses:
        poses = [{"frame": 0, "pose": "calm", "ease": "hermite"},
                 {"frame": max(1, frame_count), "pose": "calm", "ease": "hermite"}]

    sig = json.dumps({"v": 5, "name": name, "F": frame_count, "fps": fps, "poses": poses,
                      "wind": wind_cfg or {}, "wp": list(world_pos), "cfg": cfg}, sort_keys=True)
    key = hashlib.sha1(sig.encode()).hexdigest()[:12]
    glb_path = out_dir / f"{name}.glb"
    vcache_path = out_dir / f"{name}.vcache"
    coll_path = out_dir / f"{name}_colliders.npz"
    meta_path = out_dir / f"{name}_meta.json"

    if not force and glb_path.exists() and vcache_path.exists() and coll_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("key") == key and read_vcache_header(vcache_path)["vertex_count"] == glb_total_vertices(glb_path):
                return {**meta, "cache_hit": True}
        except Exception:  # noqa: BLE001
            pass

    prims_raw, mats, verlet_chains = _build_ronin_geometry(cfg)
    glb_prims, part_offsets = [], []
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
        raise RuntimeError(f"custom_char vertex mismatch: python={total_verts} vs glb={glb_v}")

    weights = [_skin_weights(p["pos"], p["name"]) for p in prims_raw]
    pose_keys = sorted(
        [{"frame": int(k["frame"]), "angles": _pose_arr(k["pose"]), "ease": str(k.get("ease", "hermite"))}
         for k in poses],
        key=lambda x: x["frame"],
    )
    if pose_keys[0]["frame"] > 0:
        pose_keys.insert(0, {**pose_keys[0], "frame": 0})
    if pose_keys[-1]["frame"] < frame_count:
        pose_keys.append({**pose_keys[-1], "frame": frame_count})

    # Build monotone Hermite Clip with per-joint overlap delays for multi-frame clips!
    dur_sec = max((frame_count - 1) / max(fps, 1.0), 1.0 / max(fps, 1.0))
    use_overlap = (frame_count > 4) and (len(pose_keys) >= 2)
    base_ch: dict[str, float] = {}
    delay_ch: dict[str, float] = {}
    for ji, (jname, _, _) in enumerate(JOINT_SPEC):
        for ax in range(3):
            ck = f"{ji}_{ax}"
            base_ch[ck] = float(pose_keys[0]["angles"][ji, ax])
            if use_overlap and jname in RONIN_JOINT_DELAY:
                delay_ch[ck] = RONIN_JOINT_DELAY[jname]
    clip = Clip(name, dur_sec, base_ch, delay=delay_ch, loop=False, fps=fps)
    for pk in pose_keys:
        t_k = pk["frame"] / max(fps, 1.0)
        mode = "ease" if pk["ease"] in ("hermite", "ease") else "auto"
        kv = {f"{ji}_{ax}": float(pk["angles"][ji, ax]) for ji in range(len(JOINT_SPEC)) for ax in range(3)}
        clip.k(t_k, mode, **kv)

    def eval_pose(frame_f: float, t_sec: float):
        ang = np.zeros((len(JOINT_SPEC), 3), dtype=np.float64)
        for ji in range(len(JOINT_SPEC)):
            for ax in range(3):
                ang[ji, ax] = clip.value(f"{ji}_{ax}", t_sec)
        br = math.sin(t_sec * 2.0 * math.pi * 0.26)
        ang[JOINT_INDEX["chest"], 0] += -1.1 * br
        ang[JOINT_INDEX["L_shoulder"], 2] += 0.9 * br
        ang[JOINT_INDEX["R_shoulder"], 2] += -0.9 * br
        ang[JOINT_INDEX["head"], 0] += 0.5 * br
        root_off = np.array([math.sin(t_sec * 1.05) * 0.005, -0.012 + 0.004 * br, 0.0], dtype=np.float64)
        return ang, root_off

    chains_state = []
    for ch in verlet_chains:
        nodes = ch["rest_nodes"].copy()
        seg_lens = [max(float(np.linalg.norm(nodes[k] - nodes[k - 1])), 1e-4) for k in range(1, len(nodes))]
        chains_state.append({**ch, "cur": nodes.copy(), "prev": nodes.copy(), "seg_lens": seg_lens})

    enable_ik = bool(cfg.get("enable_leg_ik", True))
    dt = 1.0 / max(fps, 1.0)
    ang0, roff0 = eval_pose(0.0, 0.0)
    _, _, sm0 = _solve_fk(ang0, roff0, enable_leg_ik=enable_ik)
    hc0 = (sm0[5, :3, :3] @ np.array([0.0, 1.616, 0.022])) + sm0[5, :3, 3]
    for pre in range(28):
        _step_back_hair(chains_state, sm0, hc0, -(28 - pre) * dt, dt, wind_cfg, 1.0)

    frames_pos = np.empty((frame_count, total_verts, 3), dtype=np.float32)
    joint_pos_seq = np.empty((frame_count, len(JOINT_SPEC), 3), dtype=np.float32)
    joint_rot_seq = np.empty((frame_count, len(JOINT_SPEC), 3, 3), dtype=np.float32)
    skin_mat_seq = np.empty((frame_count, len(JOINT_SPEC), 4, 4), dtype=np.float32)

    hair_part_off = part_offsets[2][0]
    for f in range(frame_count):
        t = f * dt
        ang, roff = eval_pose(float(f), t)
        wR, wp, sM = _solve_fk(ang, roff, enable_leg_ik=enable_ik)
        joint_pos_seq[f] = wp
        joint_rot_seq[f] = wR
        skin_mat_seq[f] = sM
        hc = (sM[5, :3, :3] @ np.array([0.0, 1.616, 0.022])) + sM[5, :3, 3]
        _step_back_hair(chains_state, sM, hc, t, dt, wind_cfg, 1.0)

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

    # Built-in `code-built-character-skill` QA gates: solid orientation, floor >= -5 mm, 0 brow hits!
    solid_summary = {}
    for p in prims_raw:
        n_open, n_nm, comps = solid_report(p["pos"], p["idx"], min_tris=200)
        inward = [c for c in comps if c["volume"] < 0.0]
        if inward:
            raise RuntimeError(f"solid_report gate failed on {p['name']}: inside-out components {inward}")
        if p["name"] in ("char_skin", "char_haori") and n_open != 0:
            raise RuntimeError(f"solid_report gate failed on {p['name']}: {n_open} open edges (expected 0)")
        solid_summary[p["name"]] = {"open": n_open, "non_manifold": n_nm, "components": len(comps)}

    floor_mm = round(float(frames_pos[:, :, 1].min()) * 1000.0, 2)
    if floor_mm < -5.0:
        raise RuntimeError(f"floor gate failed: min vertex y = {floor_mm} mm (< -5.0 mm)")

    fpos_r, fuv_r = prims_raw[1]["pos"], prims_raw[1]["uv"]
    hpos_r = prims_raw[2]["pos"]
    front_h = hpos_r[hpos_r[:, 2] > 0.06]
    brow_hits = 0
    for hv in front_h:
        d2 = (fpos_r[:, 0] - hv[0]) ** 2 + (fpos_r[:, 1] - hv[1]) ** 2
        idx_n = int(np.argmin(d2))
        if d2[idx_n] < 0.015 ** 2:
            if abs(float(fuv_r[idx_n, 0]) - 0.5) <= 0.37 and float(fuv_r[idx_n, 1]) < 0.735:
                brow_hits += 1
    if brow_hits > 0:
        raise RuntimeError(f"brow-clearance gate failed: {brow_hits} front hair vertices overlap brow zone")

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
        "gates": {"solids": solid_summary, "floor_mm": floor_mm, "brow_hits": brow_hits},
        "cache_hit": False,
    }
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Bake custom 6.7-head-tall stylized ronin .glb + VCAC .vcache")
    ap.add_argument("--out", default="assets/cache")
    ap.add_argument("--name", default="custom_ronin")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    print(json.dumps(bake_custom_ronin(Path(args.out), args.frames, args.fps, name=args.name, force=args.force), indent=2))
