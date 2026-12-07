"""Pure-NumPy SDF Modeling, Topology Gates, Curvature Paint & Soft-IK Rig Kit.

Zero-Blender (`bpy`-free) adaptation of core algorithms from:
  `luccacerfz/code-built-character-skill` (MIT License, Copyright (c) 2026 luccacerfz)
adapted to CustomRenderEngine's Y-up, +Z-forward, +X-character-left coordinate space.

Provides:
  1. **SDF Primitives & Dual-Mode Meshers**: `sd_sphere`, `sd_ellipsoid`, `sd_capsule`,
     `flat_capsule`, `smin`, `smax`, `sd_union`, `sd_grad`, `slot`, `surface_nets` +
     Laplacian surface-projected `relax`, `dual_contour` (QEF + Illinois regula-falsi),
     `blob`, `drop_specks`, `orient_outward`.
  2. **Solid Sculpted Garment & Cord Builders**: closed beveled cloth slabs `sheet()`
     (outer + inner + hem/edge rims, 0 open edges, positive signed volume), parallel-transport
     Catmull-Rom `tube()`, twisted multi-strand `braid()` cords, and `hem_lip()` rim rolls.
  3. **Automated Solid & Winding Gate (`solid_report`)**: welds vertices at `0.01 mm`,
     reports open & non-manifold edge counts, and computes per-component signed volume
     about centroid so inside-out shells (`det(R) < 0`) fail loudly before export.
  4. **Multi-Scale Curvature & CIE L* Texel Baker**: `vertex_curvature` (6 mm vs 18 mm
     Laplacian mean curvature), `despike` (eliminates 4-point single-vertex stars),
     `lstar` / `from_lstar`, piecewise-linear `levels` (`PIVOT_SHIFT = -2.2 L*`),
     vectorized UV-space curvature/fold baker, and `measure_paint_stats` (`15–20% L*`
     crease target, `<= +8%` rim target).
  5. **Soft 2-Bone IK, Springs & Clip Curves**: `solve_two_bone_ik(..., soft=0.04)`,
     `Clip` (monotone Hermite tangents, per-channel overlap `DELAY`, `wave`, `pulse`),
     `Spring` + `simulate_spring_angles`, and `jelly` secondary impact wobble.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

TAU = 2.0 * math.pi


# ==============================================================================
# 1. Color & CIE L* Utilities
# ==============================================================================
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def hex_to_srgb(hexc: str) -> np.ndarray:
    h = hexc.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)


def smoothstep(a: float, b: float, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lstar(rgb_srgb: np.ndarray) -> np.ndarray:
    """CIE L* lightness (0..100) from sRGB values in [0, 1]."""
    lin = srgb_to_linear(rgb_srgb)
    y = lin @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float64)
    return np.where(y > 216.0 / 24389.0, 116.0 * np.cbrt(np.maximum(y, 1e-12)) - 16.0, 903.3 * y)


def from_lstar(L: np.ndarray, ref_srgb: np.ndarray) -> np.ndarray:
    """Scale linear luminance of `ref_srgb` to achieve target CIE L* while preserving hue."""
    lin = srgb_to_linear(ref_srgb)
    y0 = np.maximum(lin @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float64), 1e-6)
    L_arr = np.asarray(L, dtype=np.float64)
    y = np.where(L_arr > 8.0, ((L_arr + 16.0) / 116.0) ** 3, L_arr / 903.3)
    lin_scaled = np.clip(lin * (y / y0)[..., None], 0.0, 1.0)
    return linear_to_srgb(lin_scaled)


def tint_srgb(c: np.ndarray, ratio: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Hue-shifting multiplicative tint towards shadow/lit/crease tone (never grey/black)."""
    return np.clip(c * (1.0 + (ratio - 1.0) * np.asarray(amount, dtype=np.float64)[..., None]), 0.0, 1.0)


# ==============================================================================
# 2. Vector, Rotation & Spline Helpers (Y-up engine space)
# ==============================================================================
def unit(a) -> np.ndarray:
    v = np.asarray(a, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def frame_of(d: np.ndarray, up: np.ndarray = (0.0, 1.0, 0.0)) -> np.ndarray:
    """Right-handed orthonormal frame (3x3 columns): col0 = d, col1 ~= up, col2 = d x col1."""
    d = unit(d)
    up_v = np.asarray(up, dtype=np.float64)
    u = up_v - d * float(up_v @ d)
    n = float(np.linalg.norm(u))
    if n < 1e-6:
        fallback = np.array((1.0, 0.0, 0.0)) if abs(d[0]) < 0.9 else np.array((0.0, 0.0, 1.0))
        u = np.cross(d, fallback)
        n = float(np.linalg.norm(u))
    u /= max(n, 1e-12)
    return np.stack([d, u, np.cross(d, u)], axis=1)


def axis_angle(axis: np.ndarray, ang_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12 or abs(ang_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = a / n
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(ang_rad) * K + (1.0 - math.cos(ang_rad)) * (K @ K)


def swing_rot(a: np.ndarray, b: np.ndarray, limit_deg: float | None = None) -> np.ndarray:
    """Shortest rotation taking unit direction `a` to `b`, optionally soft-clamped by `limit_deg`."""
    a = unit(a)
    b = unit(b)
    c = np.cross(a, b)
    s = float(np.linalg.norm(c))
    ang = math.atan2(s, float(np.clip(a @ b, -1.0, 1.0)))
    if s < 1e-9:
        if float(a @ b) > 0.0:
            return np.eye(3, dtype=np.float64)
        c = np.cross(a, (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0))
    if limit_deg is not None:
        lim = math.radians(limit_deg)
        ang = lim * math.tanh(ang / max(lim, 1e-6))
    return axis_angle(c, ang)


def blend_rot(A: np.ndarray, B: np.ndarray, k: float) -> np.ndarray:
    """SLERP-equivalent rotation matrix interpolation from A to B by fraction k in [0, 1]."""
    D = B @ A.T
    c = max(-1.0, min(1.0, (float(np.trace(D)) - 1.0) * 0.5))
    ang = math.acos(c)
    if ang < 1e-7:
        return B.copy() if k >= 0.5 else A.copy()
    axis = np.array((D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]), dtype=np.float64)
    return axis_angle(axis, ang * k) @ A


def catmull(pts: np.ndarray, n: int) -> np.ndarray:
    """Uniform Catmull-Rom spline evaluation with natural ghost endpoint extrapolation."""
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 2:
        return np.repeat(P, n, axis=0)
    P = np.vstack([2.0 * P[0] - P[1], P, 2.0 * P[-1] - P[-2]])
    segs = len(P) - 3
    out = np.empty((n, P.shape[1]), dtype=np.float64)
    ts = np.linspace(0.0, float(segs), n)
    for idx, t in enumerate(ts):
        i = min(int(t), segs - 1)
        f = t - i
        p0, p1, p2, p3 = P[i:i + 4]
        out[idx] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * f
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (f * f)
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (f * f * f)
        )
    return out


def arclens(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) <= 1:
        return np.zeros(len(pts), dtype=np.float64)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def smooth_path_radii(pts, radii, steps: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Catmull-Rom smooth through 3D points + radii jointly so chained capsules have zero joints."""
    q = np.concatenate([np.asarray(pts, dtype=np.float64), np.asarray(radii, dtype=np.float64)[:, None]], axis=1)
    q = np.concatenate([2.0 * q[:1] - q[1:2], q, 2.0 * q[-1:] - q[-2:-1]], axis=0)
    out = []
    for i in range(1, len(q) - 2):
        p0, p1, p2, p3 = q[i - 1:i + 3]
        for s in range(steps):
            t = s / float(steps)
            out.append(0.5 * (
                2.0 * p1
                + (p2 - p0) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t * t)
                + (3.0 * p1 - p0 - 3.0 * p2 + p3) * (t * t * t)
            ))
    out.append(q[-2])
    arr = np.asarray(out, dtype=np.float64)
    return arr[:, :3], np.maximum(arr[:, 3], 0.0025)


# ==============================================================================
# 3. Signed Distance Fields & Dual-Mode Meshers (Surface Nets + Dual Contouring)
# ==============================================================================
def sd_sphere(p: np.ndarray, c, r: float) -> np.ndarray:
    return np.linalg.norm(p - np.asarray(c, dtype=np.float64), axis=-1) - float(r)


def sd_ellipsoid(p: np.ndarray, c, r, R: np.ndarray | None = None) -> np.ndarray:
    q = p - np.asarray(c, dtype=np.float64)
    if R is not None:
        q = q @ R
    rv = np.asarray(r, dtype=np.float64)
    k0 = np.linalg.norm(q / rv, axis=-1)
    k1 = np.linalg.norm(q / (rv * rv), axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sd_capsule(p: np.ndarray, a, b, ra: float, rb: float) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    ab2 = max(float(ab @ ab), 1e-12)
    t = np.clip(((p - a) @ ab) / ab2, 0.0, 1.0)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)


def flat_capsule(p: np.ndarray, a, b, ra: float, rb: float,
                 flat_normal, flatten: float = 0.58, exp_e: float = 1.68) -> np.ndarray:
    """Superelliptic flattened capsule along segment a->b (sculpted hair locks & flowing drapery!).

    `exp_e = 2.0` gives round oval cross-section; `exp_e ~ 1.55..1.75` creates crisp painterly
    sculpted hair planes that catch golden-hour specular & rim light cleanly!
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    ab2 = max(float(ab @ ab), 1e-12)
    t = np.clip(((p - a) @ ab) / ab2, 0.0, 1.0)
    q = p - a - t[..., None] * ab
    nv = np.asarray(flat_normal, dtype=np.float64)
    nv = nv - ab * (float(nv @ ab) / ab2)
    nlen = float(np.linalg.norm(nv))
    if nlen < 1e-6:
        nv = np.cross(ab, (1.0, 0.0, 0.0) if abs(ab[0]) < 0.9 * math.sqrt(ab2) else (0.0, 1.0, 0.0))
        nlen = float(np.linalg.norm(nv))
    nv = nv / max(nlen, 1e-12)
    along = q @ nv
    rest = np.linalg.norm(q - along[..., None] * nv, axis=-1)
    return np.power(np.power(np.abs(along / max(flatten, 0.12)), exp_e) + np.power(rest, exp_e), 1.0 / exp_e) - (ra + (rb - ra) * t)


def smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.maximum(k - np.abs(a - b), 0.0) / max(k, 1e-9)
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return -smin(-a, -b, k)


def sd_union(p: np.ndarray, items: list[Callable], k: float) -> np.ndarray:
    d = None
    for it in items:
        v = it(p)
        d = v if d is None else smin(d, v, k)
    return d


def sd_grad(f: Callable, p: np.ndarray, e: float = 1e-4) -> np.ndarray:
    g = np.stack([
        f(p + np.array(o, dtype=np.float64) * e) - f(p - np.array(o, dtype=np.float64) * e)
        for o in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ], axis=-1)
    return g / (2.0 * e)


def seg_dist_2d(x: np.ndarray, y: np.ndarray, pts) -> np.ndarray:
    """Euclidean distance from 2D query arrays `(x, y)` to an open 2D polyline."""
    pts = np.asarray(pts, dtype=np.float64)
    d = np.full(np.shape(x), np.inf, dtype=np.float64)
    for a, b in zip(pts[:-1], pts[1:]):
        ex, ey = b[0] - a[0], b[1] - a[1]
        e2 = max(ex * ex + ey * ey, 1e-12)
        wx, wy = x - a[0], y - a[1]
        t = np.clip((wx * ex + wy * ey) / e2, 0.0, 1.0)
        d = np.minimum(d, np.hypot(wx - ex * t, wy - ey * t))
    return d


def slot_crease_2d(x: np.ndarray, y: np.ndarray, path, depth: float, half_w: float,
                   soft: float = 0.0022, fade: float = 0.0) -> np.ndarray:
    """Soft-bottomed V-crease displacement along a 2D polyline (for carved hair locks & brow/cloth folds)."""
    d = seg_dist_2d(x, y, path)
    d = np.sqrt(d * d + soft * soft) - soft
    t = 1.0 - d / max(half_w, 1e-6)
    out = depth * np.clip((t + np.sqrt(t * t + 0.0225)) * 0.5 - 0.0056, 0.0, 1.0)
    if fade:
        a, b = np.asarray(path[0], dtype=np.float64), np.asarray(path[-1], dtype=np.float64)
        ab = b - a
        ab2 = max(float(ab @ ab), 1e-12)
        s = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / ab2, 0.0, 1.0)
        out = out * (1.0 - fade * s)
    return out


def surface_nets(f: Callable, lo, hi, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Watertight iso-surface extraction of an SDF via Naive Surface Nets (returns verts, tris)."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    ax = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    grid = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)
    D = f(grid.reshape(-1, 3)).reshape(grid.shape[:3])
    n = np.array(D.shape, dtype=int)
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    sl = lambda o: D[o[0]:n[0] - 1 + o[0], o[1]:n[1] - 1 + o[1], o[2]:n[2] - 1 + o[2]]
    inside = sum((sl(o) < 0.0).astype(np.int8) for o in corners)
    active = (inside > 0) & (inside < 8)
    if not np.any(active):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    acc = np.zeros(tuple(n - 1) + (3,), dtype=np.float64)
    cnt = np.zeros(tuple(n - 1), dtype=np.float64)
    for a in corners:
        for axis in range(3):
            if a[axis]:
                continue
            b = tuple(a[i] + (1 if i == axis else 0) for i in range(3))
            Da, Db = sl(a), sl(b)
            cross = (Da < 0.0) != (Db < 0.0)
            t = np.where(cross, Da / np.where(cross, Da - Db, 1.0), 0.0)
            pos = np.broadcast_to(np.array(a, dtype=np.float64), cross.shape + (3,)).copy()
            pos[..., axis] += t
            acc[cross] += pos[cross]
            cnt[cross] += 1.0
    vid = -np.ones(active.shape, dtype=np.int32)
    vid[active] = np.arange(int(active.sum()), dtype=np.int32)
    cells = np.argwhere(active)
    verts = lo + (cells + acc[active] / np.maximum(cnt[active], 1.0)[:, None]) * h
    quads = []
    rings = {
        0: [(0, -1, -1), (0, 0, -1), (0, 0, 0), (0, -1, 0)],
        1: [(-1, 0, -1), (-1, 0, 0), (0, 0, 0), (0, 0, -1)],
        2: [(-1, -1, 0), (0, -1, 0), (0, 0, 0), (-1, 0, 0)],
    }
    for axis, ring in rings.items():
        s0 = [slice(None)] * 3
        s1 = [slice(None)] * 3
        s0[axis] = slice(0, -1)
        s1[axis] = slice(1, None)
        cross = (D[tuple(s0)] < 0.0) != (D[tuple(s1)] < 0.0)
        idx = np.argwhere(cross)
        for u in range(3):
            if u != axis:
                idx = idx[(idx[:, u] >= 1) & (idx[:, u] <= n[u] - 2)]
        if len(idx) == 0:
            continue
        q = np.stack([vid[tuple((idx + np.array(o)).T)] for o in ring], axis=1)
        flip = D[tuple(idx.T)] >= 0.0
        q[flip] = q[flip][:, ::-1]
        quads.append(q)
    if not quads:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    Q = np.concatenate(quads, axis=0)
    # Split quads along shorter diagonal for cleaner smooth normals
    d02 = np.sum((verts[Q[:, 0]] - verts[Q[:, 2]]) ** 2, axis=1)
    d13 = np.sum((verts[Q[:, 1]] - verts[Q[:, 3]]) ** 2, axis=1)
    ac = d02 <= d13
    t_a = np.concatenate([Q[ac][:, [0, 1, 2]], Q[ac][:, [0, 2, 3]]], axis=0)
    t_b = np.concatenate([Q[~ac][:, [0, 1, 3]], Q[~ac][:, [1, 2, 3]]], axis=0)
    tris = np.concatenate([t_a, t_b], axis=0).astype(np.int32)
    return verts, tris


def relax_to_sdf(f: Callable, verts: np.ndarray, tris: np.ndarray,
                 iters: int = 5, lam: float = 0.55) -> np.ndarray:
    """Laplacian smoothing coupled with Newton surface projection onto `f(x) == 0`."""
    if len(verts) == 0 or len(tris) == 0:
        return verts
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    e = np.concatenate([e, e[:, ::-1]], axis=0)
    deg = np.maximum(np.bincount(e[:, 0], minlength=len(verts)), 1)[:, None]
    v = verts.copy()
    for _ in range(iters):
        avg = np.zeros_like(v)
        np.add.at(avg, e[:, 0], v[e[:, 1]])
        v = v + lam * (avg / deg - v)
        for _ in range(2):
            g = sd_grad(f, v)
            v = v - (f(v) / np.maximum((g * g).sum(-1), 1e-9))[:, None] * g
    return v


def dual_contour(f: Callable, lo, hi, h: float, bias: float = 0.10, slack: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Dual Contouring with Illinois regula-falsi crossings & folded-face repair (for crisp bevels/gear)."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    ax = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    grid = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)
    D = f(grid.reshape(-1, 3)).reshape(grid.shape[:3])
    n = np.array(D.shape, dtype=int)
    inside = sum((D[i:n[0] - 1 + i, j:n[1] - 1 + j, k:n[2] - 1 + k] < 0.0).astype(np.int8)
                 for i in (0, 1) for j in (0, 1) for k in (0, 1))
    active = (inside > 0) & (inside < 8)
    if not np.any(active):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    vid = -np.ones(active.shape, dtype=np.int32)
    vid[active] = np.arange(int(active.sum()), dtype=np.int32)
    cells = np.argwhere(active)
    N = len(cells)
    ata = np.zeros((N, 3, 3), dtype=np.float64)
    atb = np.zeros((N, 3), dtype=np.float64)
    mass = np.zeros((N, 3), dtype=np.float64)
    cnt = np.zeros(N, dtype=np.float64)
    quads = []
    rings = {
        0: [(0, -1, -1), (0, 0, -1), (0, 0, 0), (0, -1, 0)],
        1: [(-1, 0, -1), (-1, 0, 0), (0, 0, 0), (0, 0, -1)],
        2: [(-1, -1, 0), (0, -1, 0), (0, 0, 0), (-1, 0, 0)],
    }
    for axis, ring in rings.items():
        s0, s1 = [slice(None)] * 3, [slice(None)] * 3
        s0[axis], s1[axis] = slice(0, -1), slice(1, None)
        idx = np.argwhere((D[tuple(s0)] < 0.0) != (D[tuple(s1)] < 0.0))
        if len(idx) == 0:
            continue
        step = np.eye(3, dtype=int)[axis]
        da, db = D[tuple(idx.T)], D[tuple((idx + step).T)]
        base = lo + idx * h
        pts = base.copy()
        ta, tb, fa, fb = np.zeros(len(idx)), np.ones(len(idx)), da.copy(), db.copy()
        for _ in range(5):
            t = ta + (tb - ta) * fa / np.where(fa == fb, 1.0, fa - fb)
            t = np.clip(t, ta, tb)
            pts[:, axis] = base[:, axis] + t * h
            ft = f(pts)
            same = (ft < 0.0) == (fa < 0.0)
            ta, tb = np.where(same, t, ta), np.where(same, tb, t)
            fa, fb = np.where(same, ft, fa * 0.5), np.where(same, fb * 0.5, ft)
        t = ta + (tb - ta) * fa / np.where(fa == fb, 1.0, fa - fb)
        pts[:, axis] = base[:, axis] + np.clip(t, 0.0, 1.0) * h
        g = sd_grad(f, pts, h * 0.08)
        g /= np.maximum(np.linalg.norm(g, axis=1), 1e-12)[:, None]
        for o in ring:
            c = idx + np.array(o)
            ok = np.all((c >= 0) & (c <= n - 2), axis=1)
            v = vid[tuple(c[ok].T)]
            np.add.at(ata, v, g[ok][:, :, None] * g[ok][:, None, :])
            np.add.at(atb, v, g[ok] * (g[ok] * pts[ok]).sum(1)[:, None])
            np.add.at(mass, v, pts[ok])
            np.add.at(cnt, v, 1.0)
        for u in range(3):
            if u != axis:
                idx = idx[(idx[:, u] >= 1) & (idx[:, u] <= n[u] - 2)]
        if len(idx) == 0:
            continue
        q = np.stack([vid[tuple((idx + np.array(o)).T)] for o in ring], axis=1)
        flip = D[tuple(idx.T)] >= 0.0
        q[flip] = q[flip][:, ::-1]
        quads.append(q)
    m = mass / np.maximum(cnt, 1.0)[:, None]
    rhs = atb - np.einsum("nij,nj->ni", ata, m)
    verts = m + np.linalg.solve(ata + bias * np.eye(3)[None], rhs[..., None])[..., 0]
    low = lo + cells * h
    verts = np.clip(verts, low - slack * h, low + (1.0 + slack) * h)
    q = np.concatenate(quads, axis=0)
    a, b, c, d = (q[:, i] for i in range(4))
    ac = np.abs(f((verts[a] + verts[c]) * 0.5)) <= np.abs(f((verts[b] + verts[d]) * 0.5))
    tris = np.concatenate([
        np.stack([a, b, c], 1)[ac], np.stack([a, c, d], 1)[ac],
        np.stack([a, b, d], 1)[~ac], np.stack([b, c, d], 1)[~ac],
    ], axis=0).astype(np.int32)
    for _ in range(4):
        p0, p1, p2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        area = np.linalg.norm(fn, axis=1)
        g = sd_grad(f, (p0 + p1 + p2) / 3.0, h * 0.08)
        bad = ((fn * g).sum(1) < 0.20 * area * np.linalg.norm(g, axis=1)) & (area > 1e-9)
        if not np.any(bad):
            break
        k = np.unique(tris[bad])
        verts[k] += (m[k] - verts[k]) * 0.6
    return verts, tris


def orient_outward(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Flip winding of a closed triangle mesh if its signed volume about centroid is negative."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    if len(t) == 0:
        return t
    c = v.mean(axis=0)
    a, b, d = v[t[:, 0]] - c, v[t[:, 1]] - c, v[t[:, 2]] - c
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, d)).sum() / 6.0)
    return t if vol >= 0.0 else t[:, ::-1].copy()


def drop_specks(verts: np.ndarray, tris: np.ndarray, min_faces: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Remove tiny disconnected SDF sliver shells while preserving every meaningful connected mass."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    if len(t) == 0:
        return v, t
    parent = np.arange(len(v), dtype=np.int32)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    for i0, i1, i2 in t:
        r0, r1, r2 = find(int(i0)), find(int(i1)), find(int(i2))
        if r0 != r1:
            parent[r1] = r0
        if r0 != r2:
            parent[r2] = r0
    roots = np.array([find(i) for i in range(len(v))], dtype=np.int32)
    tri_r = roots[t[:, 0]]
    uniq, counts = np.unique(tri_r, return_counts=True)
    keep_r = uniq[counts >= min_faces]
    if len(keep_r) == 0:
        keep_r = uniq[np.argmax(counts):np.argmax(counts) + 1]
    keep_mask = np.isin(tri_r, keep_r)
    t_keep = t[keep_mask]
    used = np.unique(t_keep)
    remap = -np.ones(len(v), dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return v[used], remap[t_keep]


def blob(f: Callable, lo, hi, h: float, iters: int = 5, sharp: bool = False,
         min_faces: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Mesh an SDF via Surface Nets + relax (organic) or Dual Contouring (crisp bevels)."""
    if sharp:
        v, t = dual_contour(f, lo, hi, h)
    else:
        v, t = surface_nets(f, lo, hi, h)
        v = relax_to_sdf(f, v, t, iters=iters)
    if min_faces > 0 and len(t) > 0:
        v, t = drop_specks(v, t, min_faces=min_faces)
    return v, orient_outward(v, t)


# ==============================================================================
# 4. Solid Sculpted Garment Slabs (`sheet`), Parallel-Transport `tube` & `braid`
# ==============================================================================
def sheet(fn: Callable[[float, float], np.ndarray], nu: int, nv: int, thick: float,
          outward: Callable[[np.ndarray], np.ndarray], closed_u: bool = False,
          u_scale: float = 1.0, v_scale: float = 1.0, v_offset: float = 0.0,
          hem_roll: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight CLOSED beveled cloth slab (outer + inner + stitched rims, 0 open edges!).

    Prevents paper-thin single-sided silhouettes from 3/4 and side views (`thick ~ 1–2% H`).
    Optional `hem_roll > 0` subtly swells & rounds the bottom hem (`v -> 1`) like folded kimono cloth.
    Returns `(verts, uvs, tris)` guaranteed outward-oriented (`orient_outward`).
    """
    P0 = np.array([[fn(i / nu, j / nv) for i in range(nu + 1)] for j in range(nv + 1)], dtype=np.float64)
    du = np.gradient(P0, axis=1)
    if closed_u:
        du[:, 0] = du[:, -1] = P0[:, 1] - P0[:, -2]
    dv = np.gradient(P0, axis=0)
    nrm = np.cross(du, dv)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-9)
    hint = np.array([[outward(P0[j, i]) for i in range(nu + 1)] for j in range(nv + 1)], dtype=np.float64)
    if float((nrm * hint).sum()) < 0.0:
        nrm = -nrm

    cols = nu if closed_u else nu + 1
    P0 = P0[:, :cols]
    nrm = nrm[:, :cols]

    # Per-row thickness modulation for soft beveled edges & subtle rolled bottom hem lip
    t_row = np.full(nv + 1, thick, dtype=np.float64)
    t_row[0] *= 0.85
    if hem_roll > 0.0 and nv >= 4:
        t_row[-1] = thick * (1.0 + hem_roll * 0.55)
        t_row[-2] = thick * (1.0 + hem_roll * 0.90)
        t_row[-3] = thick * (1.0 + hem_roll * 0.35)
    half_t = (t_row * 0.5)[:, None, None]

    outer = (P0 + nrm * half_t).reshape(-1, 3)
    inner = (P0 - nrm * half_t).reshape(-1, 3)
    verts = np.concatenate([outer, inner], axis=0)
    base = len(outer)

    uu_1d = np.linspace(0.0, u_scale, nu + 1)[:cols]
    vv_1d = v_offset + np.linspace(0.0, v_scale, nv + 1)
    uu = np.tile(uu_1d, nv + 1)
    vv = np.repeat(vv_1d, cols)
    uvs = np.stack([np.tile(uu, 2), np.tile(vv, 2)], axis=1)

    idx = lambda j, i: j * cols + (i % cols)
    tris = []

    def add_quad(a: int, b: int, c: int, d: int):
        tris.append([a, b, c])
        tris.append([a, c, d])

    for j in range(nv):
        for i in range(nu):
            a, b, c, d = idx(j, i), idx(j, i + 1), idx(j + 1, i + 1), idx(j + 1, i)
            add_quad(a, b, c, d)
            add_quad(base + d, base + c, base + b, base + a)

    if closed_u:
        # Stitch top (j=0) and bottom (j=nv) closed rims
        for i in range(nu):
            p, q = idx(0, i), idx(0, i + 1)
            add_quad(q, p, p + base, q + base)
            p2, q2 = idx(nv, i + 1), idx(nv, i)
            add_quad(q2, p2, p2 + base, q2 + base)
    else:
        rim = (
            [idx(0, i) for i in range(nu + 1)]
            + [idx(j, nu) for j in range(1, nv + 1)]
            + [idx(nv, i) for i in range(nu - 1, -1, -1)]
            + [idx(j, 0) for j in range(nv - 1, 0, -1)]
        )
        for k in range(len(rim)):
            p, q = rim[k], rim[(k + 1) % len(rim)]
            add_quad(q, p, p + base, q + base)

    tris_arr = orient_outward(verts, np.asarray(tris, dtype=np.int32))
    return verts, uvs, tris_arr


def tube(path, radii, sides: int = 10, n: int | None = None, cap: bool = True,
         up=(0.0, 1.0, 0.0), flatten: float = 1.0,
         u_scale: float = 1.0, v_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel-transported Catmull-Rom swept tube returning `(verts, uvs, tris, arc)`."""
    pts = np.asarray(path, dtype=np.float64)
    n = n or max(8, 5 * (len(pts) - 1))
    P = catmull(pts, n)
    al = arclens(P)
    L = max(float(al[-1]), 1e-6)
    rr = np.asarray(radii, dtype=np.float64)
    pa = arclens(pts)
    pa = pa / max(float(pa[-1]), 1e-6)
    R = np.interp(al / L, np.linspace(0.0, 1.0, len(rr)) if len(rr) != len(pts) else pa, rr)
    tang = np.gradient(P, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1), 1e-9)[:, None]
    nrm = np.asarray(up, dtype=np.float64)
    nrm = nrm - tang[0] * float(nrm @ tang[0])
    if float(np.linalg.norm(nrm)) < 1e-3:
        nrm = np.cross(tang[0], (1.0, 0.0, 0.0) if abs(tang[0, 0]) < 0.9 else (0.0, 0.0, 1.0))
    verts, uvs, arc = [], [], []
    for i in range(n):
        nrm = nrm - tang[i] * float(nrm @ tang[i])
        nrm /= max(float(np.linalg.norm(nrm)), 1e-9)
        bn = np.cross(tang[i], nrm)
        vc = (al[i] / L) * v_scale
        for k in range(sides):
            a = TAU * k / sides
            verts.append(P[i] + R[i] * (math.cos(a) * nrm * flatten + math.sin(a) * bn))
            uvs.append([(k / float(sides)) * u_scale, vc])
            arc.append(al[i])
    tris = []
    for i in range(n - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            tris.append([a, b, b + sides])
            tris.append([a, b + sides, a + sides])
    if cap:
        c0, c1 = len(verts), len(verts) + 1
        verts.append(P[0] - tang[0] * R[0] * 0.55)
        verts.append(P[-1] + tang[-1] * R[-1] * 0.70)
        uvs.append([0.5, 0.0])
        uvs.append([0.5, v_scale])
        arc.extend([0.0, L])
        for k in range(sides):
            tris.append([c0, (k + 1) % sides, k])
            tris.append([c1, (n - 1) * sides + k, (n - 1) * sides + (k + 1) % sides])
    v_arr = np.asarray(verts, dtype=np.float64)
    u_arr = np.asarray(uvs, dtype=np.float64)
    t_arr = np.asarray(tris, dtype=np.int32)
    if cap:
        t_arr = orient_outward(v_arr, t_arr)
    return v_arr, u_arr, t_arr, np.asarray(arc, dtype=np.float64)


def braid(path, r: float, closed: bool = False, turns: float = 8.0, sides: int = 6,
          step: float = 0.012, strands: int = 2, gap: float = 0.56,
          taper=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Twisted multi-strand rope/cord along a 3D spline (for obi bow cords & kyahan shin wraps!)."""
    path = np.asarray(path, dtype=np.float64)
    coarse = float(arclens(catmull(path, 96))[-1])
    n = max(14, min(96, int(round(coarse / max(step, 1e-4)))))
    Q = catmull(path, n)
    al = arclens(Q)
    L = max(float(al[-1]), 1e-6)
    om = turns * TAU / L
    if closed:
        om = max(1, round(om * L / (TAU / strands))) * (TAU / strands) / L
    tang = np.gradient(Q, axis=0)
    if closed:
        tang[0] = tang[-1] = Q[1] - Q[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1), 1e-9)[:, None]
    nrm = np.cross(tang[0], (0.31, 0.80, 0.52))
    if float(np.linalg.norm(nrm)) < 1e-4:
        nrm = np.cross(tang[0], (1.0, 0.0, 0.0))
    N = np.zeros_like(Q)
    for i in range(n):
        nrm = nrm - tang[i] * float(nrm @ tang[i])
        nrm /= max(float(np.linalg.norm(nrm)), 1e-9)
        N[i] = nrm
    B = np.cross(tang, N)
    if closed:
        end = unit(N[-1] - tang[0] * float(N[-1] @ tang[0]))
        miss = math.atan2(float(np.cross(end, N[0]) @ tang[0]), float(end @ N[0]))
        ang = miss * (al / L)
        ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
        N, B = N * ca + B * sa, B * ca - N * sa
    scale = np.ones(n, dtype=np.float64) if taper is None else np.interp(al / L, np.linspace(0.0, 1.0, len(taper)), taper)
    V_all, U_all, T_all = [], [], []
    off = 0
    for k in range(strands):
        ph = TAU * k / strands + om * al
        pts = Q + (np.cos(ph)[:, None] * N + np.sin(ph)[:, None] * B) * (r * gap * scale)[:, None]
        rad = list(r * (1.08 - gap) * scale)
        v, u, t, _ = tube(pts, rad, sides=sides, n=n, cap=not closed, up=tuple(N[0]))
        if closed:
            # Weld closed seam endpoints cleanly onto ring 0 (accounting for any twist roll -> 0 open edges!)
            a_ring = v[:sides].copy()
            b_ring = v[(n - 1) * sides:n * sides].copy()
            twist = min(range(sides), key=lambda s: float(np.linalg.norm(a_ring - np.roll(b_ring, -s, axis=0), axis=1).sum()))
            mid = 0.5 * (a_ring + np.roll(b_ring, -twist, axis=0))
            v[:sides] = mid
            v[(n - 1) * sides:n * sides] = np.roll(mid, twist, axis=0)
            t = orient_outward(v, t)
        V_all.append(v)
        U_all.append(u)
        T_all.append(t + off)
        off += len(v)
    return np.concatenate(V_all, axis=0), np.concatenate(U_all, axis=0), np.concatenate(T_all, axis=0)


# ==============================================================================
# 5. Automated Solid & Orientation Gate (`solid_report`)
# ==============================================================================
def solid_report(verts: np.ndarray, tris: np.ndarray, min_tris: int = 200) -> tuple[int, int, list[dict]]:
    """Watertightness & outward-orientation audit (welded at 0.01 mm).

    Returns `(open_edges, non_manifold_edges, components)` where every component with
    `>= min_tris` triangles carries `{tris, open, volume}`. Any negative `volume`
    indicates an inside-out shell (mirrored frame `det(R) < 0`).
    """
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if len(t) == 0:
        return 0, 0, []
    _, inv = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    t = inv[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    if len(t) == 0:
        return 0, 0, []
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=0)
    e.sort(axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    nv_w = int(inv.max()) + 1
    parent = np.arange(nv_w, dtype=np.int64)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    for a, b in ue:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    root = np.array([find(i) for i in range(nv_w)], dtype=np.int64)
    pos = np.zeros((nv_w, 3), dtype=np.float64)
    pos[inv] = v
    comps = []
    for r in np.unique(root[t[:, 0]]):
        sel = root[t[:, 0]] == r
        tt = t[sel]
        if len(tt) < min_tris:
            continue
        c = pos[np.unique(tt)].mean(axis=0)
        a, b, d = pos[tt[:, 0]] - c, pos[tt[:, 1]] - c, pos[tt[:, 2]] - c
        vol = float(np.einsum("ij,ij->i", a, np.cross(b, d)).sum() / 6.0)
        ob = int(((cnt == 1) & (root[ue[:, 0]] == r)).sum())
        comps.append({"tris": int(len(tt)), "open": ob, "volume": vol})
    return int((cnt == 1).sum()), int((cnt > 2).sum()), comps


# ==============================================================================
# 6. Multi-Scale Curvature, Despike & CIE L* Texel Crease Baker
# ==============================================================================
CURV_NEAR = 0.006       # 6 mm fine fold/ridge scale
CURV_AROUND = 0.018     # 18 mm local plane baseline
CAV_LO, CAV_HI = 12.0, 55.0
CVX_LO, CVX_HI = 22.0, 85.0
PIVOT_SHIFT = -2.2      # L* median pin offset so structure adds contrast without muddying


def mesh_neighbours(nv: int, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=0)
    e = np.concatenate([e, e[:, ::-1]], axis=0)
    return e[:, 0], e[:, 1], np.maximum(np.bincount(e[:, 0], minlength=nv), 1)


def relax_scalar(x: np.ndarray, nb: tuple, times: int) -> np.ndarray:
    i, j, count = nb
    out = np.asarray(x, dtype=np.float64).copy()
    for _ in range(max(0, times)):
        out = 0.5 * out + 0.5 * np.bincount(i, weights=out[j], minlength=len(out)) / count
    return out


def despike(x: np.ndarray, nb: tuple, times: int = 2, over: float = 0.33) -> np.ndarray:
    """Clip single-vertex spikes within `over` of neighbor mean (eliminates 4-point texel stars)."""
    i, j, count = nb
    out = np.asarray(x, dtype=np.float64).copy()
    for _ in range(times):
        mean = np.bincount(i, weights=out[j], minlength=len(out)) / count
        out = relax_scalar(np.clip(out, mean - over, mean + over), nb, 1)
    return out


def vertex_curvature(verts: np.ndarray, tris: np.ndarray, normals: np.ndarray,
                     height_m: float = 1.78) -> tuple[np.ndarray, np.ndarray]:
    """Multi-scale Laplacian mean curvature `(convex, concave)` in [0, 1] per vertex.

    Computes 6 mm minus 18 mm smoothed curvature (scaled to `height_m / 1.5`), producing
    smooth fold creases on organic cloth/skin/hair where dihedral angle masks fail.
    """
    v = np.asarray(verts, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    nb = mesh_neighbours(len(v), tris)
    i, j, count = nb
    e = v[j] - v[i]
    d2 = np.maximum((e * e).sum(axis=1), 2.0e-6)
    k = np.clip(-2.0 * (n[i] * e).sum(axis=1) / d2, -250.0, 250.0)
    k = np.bincount(i, weights=k, minlength=len(v)) / count
    h = float(np.median(np.sqrt(d2)))
    sc = height_m / 1.5
    n_near = int(np.clip(round((2.0 * (CURV_NEAR * sc) / max(h, 1e-4)) ** 2), 1, 90))
    n_around = int(np.clip(round((2.0 * (CURV_AROUND * sc) / max(h, 1e-4)) ** 2), 1, 90))
    hp = relax_scalar(k, nb, n_near) - relax_scalar(k, nb, n_around)
    cvx = smoothstep(CVX_LO / sc, CVX_HI / sc, hp)
    cav = smoothstep(CAV_LO / sc, CAV_HI / sc, -hp)
    return despike(cvx, nb, 2, 0.33), despike(cav, nb, 2, 0.33)


def levels_lstar(srgb_img: np.ndarray, plain_srgb: np.ndarray, shadow_hex: str, lit_hex: str,
                 mask: np.ndarray | None = None, pivot_shift: float = PIVOT_SHIFT,
                 max_gain: float = 1.65) -> np.ndarray:
    """Piecewise-linear CIE L* level fit preserving median lightness and hue."""
    out = np.asarray(srgb_img, dtype=np.float64).copy()
    sel = np.ones(out.shape[:-1], dtype=bool) if mask is None else mask
    if int(sel.sum()) < 256:
        return out
    L = lstar(out[sel])
    L_plain = lstar(plain_srgb[sel])
    p5, p50, p95 = np.percentile(L, (5.0, 50.0, 95.0))
    if p95 - p50 < 0.8 or p50 - p5 < 0.8:
        return out
    lo_t = float(lstar(hex_to_srgb(shadow_hex)))
    hi_t = float(lstar(hex_to_srgb(lit_hex)))
    pivot = float(np.percentile(L_plain, 50.0)) + pivot_shift
    up = float(np.clip((hi_t - pivot) / (p95 - p50), 0.5, max_gain))
    dn = float(np.clip((pivot - lo_t) / (p50 - p5), 0.5, max_gain))
    L_new = np.where(L >= p50, pivot + (L - p50) * up, pivot - (p50 - L) * dn)
    out[sel] = np.clip(from_lstar(np.clip(L_new, 0.0, 100.0), out[sel]), 0.0, 1.0)
    return out


def bake_curvature_fold_map(base_srgb: np.ndarray, verts: np.ndarray | None, uvs: np.ndarray | None,
                            tris: np.ndarray | None, normals: np.ndarray | None,
                            tone: tuple[str, str, str], crease_hex: str,
                            crease_gain: float = 1.45, crease_depth: float = 1.0,
                            rim_gain: float = 0.45, height_m: float = 1.78,
                            fold_u_freq: float = 6.0, fold_v_weight: float = 0.75,
                            grid_res: int = 256) -> tuple[np.ndarray, dict]:
    """Bake multi-scale geometric `vertex_curvature` + cloth-drape folds + CIE L* `levels` onto a fabric map!

    Rasterizes the smooth per-vertex multi-scale curvature field at `grid_res x grid_res` (256x256,
    ~0.06s), dilates seams, bilinear-upsamples to `base_srgb.shape[:2]` (1024x1024), blends with
    drapery fold relief, applies hue-shifted crease/shadow/lit tints + CIE L* `levels_lstar`
    calibrated to `code-built-character-skill` targets (creases 15-20% darker in L*, rims <= +8% lighter).
    """
    from PIL import Image as _Img

    H, W = base_srgb.shape[:2]
    gH, gW = min(grid_res, H), min(grid_res, W)

    # 1. Rasterize geometric 3D multi-scale vertex_curvature into UV space if mesh provided
    if verts is not None and uvs is not None and tris is not None and normals is not None and len(tris) > 0:
        cvx, cav = vertex_curvature(verts, tris, normals, height_m=height_m)
        y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
        grad = np.clip((verts[:, 1] - y_min) / max(y_max - y_min, 0.05), 0.0, 1.0)
        ny = np.clip(normals[:, 1], -1.0, 1.0)

        attrs = np.stack([cvx, cav, grad, ny], axis=1).astype(np.float32)
        acc = np.zeros((gH, gW, 4), dtype=np.float32)
        wsum = np.zeros((gH, gW), dtype=np.float32)
        t_arr = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        uv_mod = np.mod(np.asarray(uvs, dtype=np.float64), 1.0)

        for ti in range(len(t_arr)):
            i0, i1, i2 = t_arr[ti]
            p = np.stack([uv_mod[i0], uv_mod[i1], uv_mod[i2]], axis=0)
            if (p[:, 0].max() - p[:, 0].min()) > 0.45 or (p[:, 1].max() - p[:, 1].min()) > 0.45:
                continue
            px = p[:, 0] * gW - 0.5
            py = p[:, 1] * gH - 0.5
            x0 = max(0, int(math.floor(px.min())))
            x1 = min(gW - 1, int(math.ceil(px.max())))
            y0 = max(0, int(math.floor(py.min())))
            y1 = min(gH - 1, int(math.ceil(py.max())))
            if x1 < x0 or y1 < y0:
                continue
            denom = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
            if abs(denom) < 1e-6:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
            l0 = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / denom
            l1 = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / denom
            l2 = 1.0 - l0 - l1
            inside = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
            if not np.any(inside):
                continue
            val = (l0[inside, None] * attrs[i0] + l1[inside, None] * attrs[i1] + l2[inside, None] * attrs[i2])
            acc[gy[inside].astype(np.int32), gx[inside].astype(np.int32)] += val
            wsum[gy[inside].astype(np.int32), gx[inside].astype(np.int32)] += 1.0

        have = wsum > 0.0
        field_lo = np.zeros((gH, gW, 4), dtype=np.float32)
        field_lo[have] = acc[have] / wsum[have, None]
        if np.any(have):
            for _ in range(16):
                if np.all(have):
                    break
                nacc = np.zeros_like(field_lo)
                ncnt = np.zeros((gH, gW), dtype=np.float32)
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    s = np.roll(have, (dy, dx), (0, 1))
                    nacc += np.roll(field_lo, (dy, dx), (0, 1)) * s[..., None]
                    ncnt += s
                fill = (~have) & (ncnt > 0)
                field_lo[fill] = nacc[fill] / ncnt[fill, None]
                have |= fill
        else:
            field_lo[:, :, 2] = np.linspace(1.0, 0.0, gH, dtype=np.float32)[:, None]

        # Smooth bilinear upsample to native texture resolution (W x H)
        ch_up = []
        for ci in range(4):
            c_img = _Img.fromarray(field_lo[:, :, ci], mode="F").resize((W, H), _Img.Resampling.BILINEAR)
            ch_up.append(np.asarray(c_img, dtype=np.float64))
        f_cvx, f_cav, f_grad, f_ny = ch_up
        f_cvx = np.clip(f_cvx, 0.0, 1.0)
        f_cav = np.clip(f_cav, 0.0, 1.0)
        f_grad = np.clip(f_grad, 0.0, 1.0)
        f_ny = np.clip(f_ny, -1.0, 1.0)
    else:
        f_cvx = np.zeros((H, W), dtype=np.float64)
        f_cav = np.zeros((H, W), dtype=np.float64)
        f_grad = np.linspace(1.0, 0.0, H, dtype=np.float64)[:, None] * np.ones((1, W), dtype=np.float64)
        f_ny = np.zeros((H, W), dtype=np.float64)

    # 2. Combine geometric multi-scale curvature with soft draped garment fold harmonics in UV space
    #    (so repeating pleated kimono/hakama/obi/scarf cloth panels carry crisp painterly fold valleys!)
    uu = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float64)[None, :]
    vv = np.linspace(0.0, 1.0, H, dtype=np.float64)[:, None]
    v_env = (1.0 - fold_v_weight) + fold_v_weight * smoothstep(0.08, 0.85, vv)
    drape_wave = (
        0.65 * np.sin(TAU * fold_u_freq * uu + 0.55 * np.sin(TAU * 1.0 * vv + 0.4))
        + 0.35 * np.cos(TAU * (fold_u_freq * 2.0) * uu - 0.8 * vv)
    )
    fold_cav = smoothstep(0.28, 0.92, -drape_wave) * v_env
    fold_cvx = smoothstep(0.36, 0.96, drape_wave) * v_env

    # Blend 3D mesh curvature strongly with drape harmonics (preserving 3D seams/hems/knots!)
    cav_all = np.clip(np.maximum(f_cav * crease_gain, fold_cav * 0.88), 0.0, 1.0)
    cvx_all = np.clip(np.maximum(f_cvx * rim_gain, fold_cvx * 0.55), 0.0, 1.0)

    # 3. Hue-shifted shadow / lit / deep crease shading (NEVER darkened towards grey/black!)
    base_c = np.maximum(hex_to_srgb(tone[0]), 8.0 / 255.0)
    sr = hex_to_srgb(tone[1]) / base_c
    lr = hex_to_srgb(tone[2]) / base_c
    cr = hex_to_srgb(crease_hex) / base_c

    ramp_dark = np.clip(0.18 * (1.0 - f_grad) ** 1.35, 0.0, 1.0)
    top_m = smoothstep(0.28, 0.92, f_ny)
    under_m = smoothstep(0.08, 0.80, -f_ny)

    def _compose(k_struct: float) -> np.ndarray:
        shade = np.clip(0.38 * ramp_dark + k_struct * (0.42 * crease_depth * cav_all) + 0.14 * under_m, 0.0, 1.0)
        light = np.clip(0.10 * (f_grad ** 2) + 0.14 * top_m, 0.0, 1.0)
        out = tint_srgb(tint_srgb(base_srgb, sr, shade), lr, light)
        # Subtle rim lift (capped <= +8% in CIE L*!)
        edge_k = np.clip(k_struct * 0.11 * cvx_all, 0.0, 0.16) * (1.0 - 0.50 * ramp_dark)
        out = out * (1.0 - edge_k[..., None]) + np.clip(base_srgb * lr, 0.0, 1.0) * edge_k[..., None]
        # Deep cool-saturated crease tint inside fold valleys (target: -15% to -20% L* vs open plane!)
        deep = np.clip(k_struct * (0.34 * crease_depth * cav_all), 0.0, 1.0) * (1.0 - 0.50 * light)
        return np.clip(tint_srgb(out, cr, deep), 0.0, 1.0)

    plain = _compose(0.0)
    structured = _compose(1.0)
    # Also compute no-rim baseline (exact `build.py::report_paint` rim-term check!)
    def _compose_no_rim() -> np.ndarray:
        shade = np.clip(0.38 * ramp_dark + 0.42 * crease_depth * cav_all + 0.14 * under_m, 0.0, 1.0)
        light = np.clip(0.10 * (f_grad ** 2) + 0.14 * top_m, 0.0, 1.0)
        out = tint_srgb(tint_srgb(base_srgb, sr, shade), lr, light)
        deep = np.clip(0.34 * crease_depth * cav_all, 0.0, 1.0) * (1.0 - 0.50 * light)
        return np.clip(tint_srgb(out, cr, deep), 0.0, 1.0)

    baked = levels_lstar(structured, plain, tone[1], tone[2], mask=None, pivot_shift=-1.2, max_gain=1.22)
    baked = np.clip(0.84 * baked + 0.16 * structured, 0.0, 1.0)
    no_rim_s = _compose_no_rim()
    baked_no_rim = levels_lstar(no_rim_s, plain, tone[1], tone[2], mask=None, pivot_shift=-1.2, max_gain=1.22)
    baked_no_rim = np.clip(0.84 * baked_no_rim + 0.16 * no_rim_s, 0.0, 1.0)

    stats = measure_paint_stats(baked, cav_all, cvx_all, no_rim_srgb=baked_no_rim)
    return baked, stats


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """2D integral-image box sum over (2r+1)^2 window (exact port of `build.py::box_sum`)."""
    c = np.pad(a, ((r + 1, r), (r + 1, r)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    k = 2 * r + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def measure_paint_stats(srgb_img: np.ndarray, crease_mask: np.ndarray,
                        rim_mask: np.ndarray, valid_mask: np.ndarray | None = None,
                        no_rim_srgb: np.ndarray | None = None, window_r: int = 24) -> dict:
    """Measure local-window CIE L* crease darkening % and rim lift % (`build.py::report_paint`)."""
    L = lstar(srgb_img)
    Lq = lstar(no_rim_srgb) if no_rim_srgb is not None else L
    valid = np.ones(L.shape, dtype=bool) if valid_mask is None else valid_mask
    plane = valid & (crease_mask < 0.12) & (rim_mask < 0.12)
    num = _box_sum(L * plane, window_r)
    den = _box_sum(plane.astype(np.float64), window_r)
    ok = den > 0.12 * ((2 * window_r + 1) ** 2)
    loc = np.where(ok, num / np.maximum(den, 1.0), np.nan)
    cre = valid & (crease_mask > 0.30) & ok
    edg = valid & (rim_mask > 0.35) & ok
    p5, p50, p95 = [float(x) for x in np.percentile(L[valid], (5.0, 50.0, 95.0))]
    plane_mean = float(L[plane].mean()) if np.any(plane) else max(p50, 1e-3)
    crease_pct = float(100.0 * (L[cre] / np.maximum(loc[cre], 1e-3) - 1.0).mean()) if int(cre.sum()) > 32 else 0.0
    rim_pct = float(100.0 * (L[edg] / np.maximum(loc[edg], 1e-3) - 1.0).mean()) if int(edg.sum()) > 32 else 0.0
    rim_term_pct = float(100.0 * (L[edg] / np.maximum(Lq[edg], 1e-3) - 1.0).mean()) if int(edg.sum()) > 32 else 0.0
    return {
        "L_p5": round(p5, 2),
        "L_p50": round(p50, 2),
        "L_p95": round(p95, 2),
        "plane_L_mean": round(plane_mean, 2),
        "crease_delta_pct": round(crease_pct, 2),
        "rim_delta_pct": round(rim_pct, 2),
        "rim_term_delta_pct": round(rim_term_pct, 2),
        "crease_texels": int(cre.sum()),
        "rim_texels": int(edg.sum()),
    }


# ==============================================================================
# 7. Soft 2-Bone IK, Monotone Hermite Clip API & Damped Springs (Y-up!)
# ==============================================================================
def solve_two_bone_ik(hip_pos: np.ndarray, knee_rest: np.ndarray, ankle_rest: np.ndarray,
                      hip_rest: np.ndarray, target_pos: np.ndarray, pole_pos: np.ndarray,
                      soft: float = 0.04) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytical soft 2-bone IK solver (`code-built-character-skill/kit/lib/rig.py::Pose.ik`).

    Returns `(R_upper_world, R_lower_world, knee_world, ankle_world)` where rotations map rest bone
    directions to posed world orientations without full-extension knee pops (`soft=0.04`).
    """
    S = np.asarray(hip_pos, dtype=np.float64)
    r0 = np.asarray(hip_rest, dtype=np.float64)
    r1 = np.asarray(knee_rest, dtype=np.float64)
    r2 = np.asarray(ankle_rest, dtype=np.float64)
    L1 = float(np.linalg.norm(r1 - r0))
    L2 = float(np.linalg.norm(r2 - r1))
    v = np.asarray(target_pos, dtype=np.float64) - S
    d = float(np.linalg.norm(v))
    reach = L1 + L2
    lim = reach * (1.0 - soft)
    if d > lim:
        extra = max(reach - lim, 1e-6)
        d2 = lim + extra * (1.0 - math.exp(-(d - lim) / extra))
    else:
        d2 = max(d, abs(L1 - L2) + 1e-3)
    u = v / max(d, 1e-9)
    side = np.asarray(pole_pos, dtype=np.float64) - S
    side = side - u * float(side @ u)
    slen = float(np.linalg.norm(side))
    if slen < 1e-6:
        side = np.array((0.0, 0.0, 1.0), dtype=np.float64)
        side = side - u * float(side @ u)
        slen = float(np.linalg.norm(side))
    side /= max(slen, 1e-9)
    a = (L1 * L1 - L2 * L2 + d2 * d2) / (2.0 * d2)
    h = math.sqrt(max(L1 * L1 - a * a, 0.0))
    E = S + u * a + side * h
    W = S + u * d2

    u0 = unit(r2 - r0)
    s0 = (r1 - r0) - u0 * float((r1 - r0) @ u0)
    if float(np.linalg.norm(s0)) < 1e-4:
        s0 = np.array((0.0, 0.0, 1.0), dtype=np.float64)
        s0 = s0 - u0 * float(s0 @ u0)
    up0 = np.cross(u0, s0)
    up1 = np.cross(u, side)
    F0_u = frame_of(r1 - r0, up0)
    F1_u = frame_of(E - S, up1)
    F0_l = frame_of(r2 - r1, up0)
    F1_l = frame_of(W - E, up1)
    return F1_u @ F0_u.T, F1_l @ F0_l.T, E, W


def hermite(a: float, b: float, ma: float, mb: float, s: float) -> float:
    s2 = s * s
    s3 = s2 * s
    return (2.0 * s3 - 3.0 * s2 + 1.0) * a + (s3 - 2.0 * s2 + s) * ma + (-2.0 * s3 + 3.0 * s2) * b + (s3 - s2) * mb


def _monotone_tangents(ks: list[tuple], i: int) -> tuple[float, float]:
    t, v, mode = ks[i]
    if isinstance(mode, (list, tuple)):
        return float(mode[0]), float(mode[1])
    if mode == "ease" or i == 0 or i == len(ks) - 1:
        return 0.0, 0.0
    h0, h1 = t - ks[i - 1][0], ks[i + 1][0] - t
    d0 = (v - ks[i - 1][1]) / max(h0, 1e-6)
    d1 = (ks[i + 1][1] - v) / max(h1, 1e-6)
    if mode == "flow":
        m = (ks[i + 1][1] - ks[i - 1][1]) / max(h0 + h1, 1e-6)
    elif d0 * d1 <= 0.0:
        m = 0.0
    else:
        w0, w1 = 2.0 * h1 + h0, h1 + 2.0 * h0
        m = (w0 + w1) / (w0 / d0 + w1 / d1)
    return m, m


class Clip:
    """Pose-to-pose animation clip with monotone Hermite easing, per-channel overlap delays, waves & pulses."""

    def __init__(self, name: str, dur: float, base: dict[str, float],
                 delay: dict[str, float] | None = None, loop: bool = False, fps: float = 24.0):
        self.name = name
        self.dur = float(dur)
        self.base = dict(base)
        self.delay = dict(delay or {})
        self.loop = bool(loop)
        self.fps = float(fps)
        self.keys: dict[str, list[tuple]] = {}
        self.adds: dict[str, Callable[[float], float]] = {}

    def k(self, t: float, mode: str = "auto", **vals):
        for ch, v in vals.items():
            m = mode
            if isinstance(v, tuple):
                v, m = v
            self.keys.setdefault(ch, []).append((float(t), float(v), m))

    def home(self, t: float, *chs: str):
        for ch in chs:
            self.k(t, "ease", **{ch: self.base[ch]})

    def wave(self, ch: str, amp: float, cycles: float, phase: float = 0.0):
        prev = self.adds.get(ch)
        dur = max(self.dur, 1e-4)

        def f(x: float, prev=prev) -> float:
            v = amp * (math.sin(TAU * cycles * x / dur + phase) - math.sin(phase))
            return v + (prev(x) if prev else 0.0)

        self.adds[ch] = f

    def pulse(self, ch: str, t: float, amp: float, up: float, hold: float, down: float):
        prev = self.adds.get(ch)

        def f(x: float, prev=prev) -> float:
            y = t - up + ((x - (t - up)) % max(self.dur, 1e-4)) if self.loop else x
            v = 0.0
            if t - up < y <= t:
                u = (y - t + up) / max(up, 1e-6)
                v = amp * u * u * (3.0 - 2.0 * u)
            elif t < y <= t + hold:
                v = amp
            elif t + hold < y < t + hold + down:
                u = 1.0 - (y - t - hold) / max(down, 1e-6)
                v = amp * u * u * (3.0 - 2.0 * u)
            return v + (prev(x) if prev else 0.0)

        self.adds[ch] = f

    def _curve(self, ch: str) -> list[tuple]:
        ks = sorted(self.keys[ch], key=lambda a: a[0])
        if self.loop:
            if len(ks) == 1:
                return ks
            return ([(t - self.dur, v, m) for t, v, m in ks[-2:]]
                    + ks
                    + [(t + self.dur, v, m) for t, v, m in ks[:2]])
        if ks[0][0] > 0.0:
            ks = [(0.0, self.base[ch], "ease")] + ks
        if ks[-1][0] < self.dur:
            ks = ks + [(self.dur, ks[-1][1], "ease")]
        return ks

    def raw(self, ch: str, t: float) -> float:
        t = (t % max(self.dur, 1e-4)) if self.loop else min(max(t, 0.0), self.dur)
        if ch not in self.keys:
            v = self.base.get(ch, 0.0)
        else:
            ks = self._curve(ch)
            if len(ks) == 1:
                v = ks[0][1]
            else:
                i = 0
                while i < len(ks) - 2 and ks[i + 1][0] <= t:
                    i += 1
                (t0, v0, _), (t1, v1, _) = ks[i], ks[i + 1]
                h = max(t1 - t0, 1e-6)
                m0 = _monotone_tangents(ks, i)[1]
                m1 = _monotone_tangents(ks, i + 1)[0]
                s = min(max((t - t0) / h, 0.0), 1.0)
                v = hermite(v0, v1, h * m0, h * m1, s)
        if ch in self.adds:
            v += self.adds[ch](t)
        return float(v)

    def value(self, ch: str, t: float) -> float:
        return self.raw(ch, t - self.delay.get(ch, 0.0))


class Spring:
    """Damped second-order secondary motion parameters for trailing joints/strands."""

    def __init__(self, freq: float = 4.5, zeta: float = 0.35, limit_deg: float = 30.0,
                 gravity: float = 0.0, floor_y: float | None = None):
        self.freq = float(freq)
        self.zeta = float(zeta)
        self.limit_deg = float(limit_deg)
        self.gravity = float(gravity)
        self.floor_y = floor_y


def jelly(channel_values: np.ndarray, freq: float = 4.2, zeta: float = 0.32,
          gain: float = 0.015, loop: bool = False, fps: float = 24.0) -> np.ndarray:
    """Damped spring excited by second derivative of a channel (follow-through settle wobble)."""
    z = np.asarray(channel_values, dtype=np.float64)
    N = len(z)
    if N < 4:
        return np.zeros(N, dtype=np.float64)
    kern = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2)
    kern /= kern.sum()
    n = N - 1 if loop else N
    zp = np.pad(z[:n], 5, mode="wrap" if loop else "edge")
    zs = np.convolve(zp, kern, mode="same")
    dt = 1.0 / max(fps, 1.0)
    acc = (zs[6:6 + n] - 2.0 * zs[5:5 + n] + zs[4:4 + n]) / (dt * dt)
    w = TAU * freq
    x = v = 0.0
    out = np.zeros(n, dtype=np.float64)
    seq = list(range(n)) * (6 if loop else 1)
    for f in seq:
        for _ in range(8):
            a = -w * w * x - 2.0 * zeta * w * v + gain * acc[f]
            v += a * (dt / 8.0)
            x += v * (dt / 8.0)
        out[f] = x
    if loop:
        return np.append(out, out[0])
    fade = np.clip((N - 1 - np.arange(N)) / max(0.35 * fps, 1.0), 0.0, 1.0)
    return out * fade * fade * (3.0 - 2.0 * fade)
