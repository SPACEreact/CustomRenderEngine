"""Procedural, tileable PBR texture synthesis (Layer 2).

Outputs per material (default 1024x1024, encoded to <=2K BC7/KTX2 by AssetManager):
  <id>_albedo.png  - exact sRGB base colour
  <id>_normal.png  - OpenGL tangent-space normal map (+X right, +Y up, Scharr filter)
  <id>_orm.png     - R = roughness, G = metallic, B = baked ambient occlusion
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from PIL import Image


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)


def tileable_noise(size: int, beta: float, seed: int) -> np.ndarray:
    """1/f^beta noise, periodic by construction (FFT-filtered white noise)."""
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(size, size))
    f = np.fft.fftfreq(size)
    fx, fy = np.meshgrid(f, f)
    r = np.sqrt(fx ** 2 + fy ** 2)
    r[0, 0] = 1.0
    spec = np.fft.fft2(white) / (r ** beta)
    spec[0, 0] = 0.0
    out = np.real(np.fft.ifft2(spec))
    out -= out.min()
    return out / max(float(out.max()), 1e-9)


def _tileable_voronoi(size: int, cells: int, seed: int, jitter: float = 0.85) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic 2D Voronoi returning (f1_dist, edge_dist = f2 - f1, cell_id_hash)."""
    rng = np.random.default_rng(seed)
    pts_x = (np.arange(cells)[None, :] + 0.5 + rng.uniform(-0.5, 0.5, (cells, cells)) * jitter) / cells
    pts_y = (np.arange(cells)[:, None] + 0.5 + rng.uniform(-0.5, 0.5, (cells, cells)) * jitter) / cells
    cell_val = rng.uniform(0.0, 1.0, (cells, cells))

    u = np.linspace(0.0, 1.0, size, endpoint=False)
    xx, yy = np.meshgrid(u, u)
    gx = np.floor(xx * cells).astype(np.int32)
    gy = np.floor(yy * cells).astype(np.int32)

    d1 = np.full((size, size), 1e9, dtype=np.float32)
    d2 = np.full((size, size), 1e9, dtype=np.float32)
    cid = np.zeros((size, size), dtype=np.float32)

    for oy in (-1, 0, 1):
        ny = (gy + oy) % cells
        for ox in (-1, 0, 1):
            nx = (gx + ox) % cells
            px = pts_x[ny, nx]
            py = pts_y[ny, nx]
            dx = xx - px
            dy = yy - py
            dx -= np.round(dx)
            dy -= np.round(dy)
            dist = np.sqrt(dx * dx + dy * dy).astype(np.float32) * cells
            closer1 = dist < d1
            d2 = np.where(closer1, d1, np.minimum(d2, dist))
            d1 = np.where(closer1, dist, d1)
            cid = np.where(closer1, cell_val[ny, nx], cid)

    f1 = np.clip(d1, 0.0, 1.5) / 1.5
    edge = np.clip(d2 - d1, 0.0, 1.0)
    return f1, edge, cid


def _grain_wood(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Multi-scale wood growth rings + fibrous fine grain + subtle knots."""
    u = np.linspace(0.0, 1.0, size, endpoint=False)
    xx, yy = np.meshgrid(u, u)
    n_low = tileable_noise(size, 2.0, seed)
    n_mid = tileable_noise(size, 1.3, seed + 11)
    # Anisotropic fine fiber streaks stretched along Y
    fiber = tileable_noise(size, 0.9, seed + 23)
    fiber = 0.5 * fiber + 0.5 * np.roll(fiber, 2, axis=0)
    rings = 0.5 + 0.5 * np.sin((xx * 14.0 + n_low * 3.8 + n_mid * 0.6) * 2.0 * np.pi)
    rings = np.power(rings, 1.4)
    # Occasional subtle knot
    rng = np.random.default_rng(seed + 7)
    knot = np.zeros((size, size), dtype=np.float32)
    for _ in range(3):
        kx, ky = rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)
        dx = xx - kx
        dy = yy - ky
        dx -= np.round(dx)
        dy -= np.round(dy)
        kr = np.sqrt((dx * 16.0) ** 2 + (dy * 5.0) ** 2)
        knot = np.maximum(knot, np.exp(-kr * kr) * (0.5 + 0.5 * np.cos(kr * 10.0)))
    h = np.clip(rings * 0.52 + fiber * 0.28 + n_low * 0.20 - knot * 0.35, 0.0, 1.0)
    mask = np.clip(rings * 0.65 + n_low * 0.35 - knot * 0.5, 0.0, 1.0)
    return h, mask


def _planks(size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Staggered wood planks with beveled seams, per-board tonal variation, and iron nails."""
    base_h, base_m = _grain_wood(size, seed)
    u = np.linspace(0.0, 1.0, size, endpoint=False)
    xx, yy = np.meshgrid(u, u)
    rng = np.random.default_rng(seed + 31)

    n_cols, n_rows = 6, 3
    col = np.floor(xx * n_cols).astype(np.int32)
    stagger = ((col % 2) * 0.5 + (col % 3) * 0.22) % 1.0
    yy_s = (yy + stagger) % 1.0
    row = np.floor(yy_s * n_rows).astype(np.int32)

    board_tone = rng.uniform(0.76, 1.18, (n_rows, n_cols))[row, col]
    board_shift = rng.integers(0, size, (n_rows, n_cols))
    # Shift grain vertically per column for board uniqueness
    col_shift = rng.integers(0, size, n_cols)
    shifted_h = np.empty_like(base_h)
    shifted_m = np.empty_like(base_m)
    for c in range(n_cols):
        m_c = col == c
        s_y = int(col_shift[c])
        shifted_h[m_c] = np.roll(base_h, s_y, axis=0)[m_c]
        shifted_m[m_c] = np.roll(base_m, s_y, axis=0)[m_c]
    _ = board_shift

    # Local plank coordinates in [0, 1]
    lx = (xx * n_cols) % 1.0
    ly = (yy_s * n_rows) % 1.0
    edge_x = np.minimum(lx, 1.0 - lx)
    edge_y = np.minimum(ly, 1.0 - ly)
    seam_x = np.clip(edge_x / 0.032, 0.0, 1.0)
    seam_y = np.clip(edge_y / 0.018, 0.0, 1.0)
    bevel = np.minimum(seam_x, seam_y)
    gap = 1.0 - np.clip(bevel * 1.4, 0.0, 1.0)

    # Small recessed nail heads near plank butt joints
    nail_d1 = np.sqrt(((lx - 0.18) * 1.0) ** 2 + ((ly - 0.055) * 2.5) ** 2)
    nail_d2 = np.sqrt(((lx - 0.82) * 1.0) ** 2 + ((ly - 0.055) * 2.5) ** 2)
    nail_d3 = np.sqrt(((lx - 0.18) * 1.0) ** 2 + ((ly - 0.945) * 2.5) ** 2)
    nail_d4 = np.sqrt(((lx - 0.82) * 1.0) ** 2 + ((ly - 0.945) * 2.5) ** 2)
    nail_d = np.minimum(np.minimum(nail_d1, nail_d2), np.minimum(nail_d3, nail_d4))
    nails = np.clip(1.0 - nail_d / 0.032, 0.0, 1.0)

    h = np.clip(shifted_h * (0.28 + 0.72 * bevel) - nails * 0.25, 0.0, 1.0)
    mask = np.clip(shifted_m * board_tone * (1.0 - 0.75 * gap) * (1.0 - 0.65 * nails), 0.0, 1.0)
    return h, mask, np.maximum(gap, nails * 0.8)


def _stone_pattern(size: int, seed: int, craggy: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voronoi stone/rock blocks + multi-octave craggy micro-fractures + cavity mortar."""
    cells = 7 if craggy else 9
    f1, edge, cid = _tileable_voronoi(size, cells, seed, jitter=0.92 if craggy else 0.72)
    n_hi = tileable_noise(size, 1.2, seed + 5)
    n_lo = tileable_noise(size, 2.0, seed + 13)
    crack_w = 0.09 if craggy else 0.065
    mortar = 1.0 - np.clip(edge / crack_w, 0.0, 1.0)
    bevel = np.clip(edge / (crack_w * 2.2), 0.0, 1.0)
    h = np.clip((0.35 + 0.45 * bevel) * (0.65 + 0.35 * n_hi) + 0.22 * n_lo - 0.38 * mortar - 0.12 * f1, 0.0, 1.0)
    mask = np.clip(0.45 * cid + 0.35 * n_lo + 0.20 * n_hi, 0.0, 1.0) * (1.0 - 0.45 * mortar)
    return h, mask, mortar


def _canvas_weave(size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Woven sail/linen warp-weft grid + vertical stitched cloth panels + salt weathering."""
    u = np.linspace(0.0, 1.0, size, endpoint=False)
    xx, yy = np.meshgrid(u, u)
    freq = 96.0
    warp = 0.5 + 0.5 * np.sin(xx * freq * 2.0 * np.pi)
    weft = 0.5 + 0.5 * np.sin(yy * freq * 2.0 * np.pi)
    checker = np.sin(xx * freq * np.pi) * np.sin(yy * freq * np.pi)
    weave = np.where(checker >= 0.0, warp, weft)
    # Stitched panel seams (4 vertical panels)
    lx = (xx * 4.0) % 1.0
    seam = np.exp(-((np.minimum(lx, 1.0 - lx)) / 0.012) ** 2)
    weather = tileable_noise(size, 2.2, seed)
    fine = tileable_noise(size, 1.1, seed + 9)
    h = np.clip(0.55 * weave + 0.25 * fine + 0.20 * weather - 0.22 * seam, 0.0, 1.0)
    mask = np.clip(0.60 * weather + 0.25 * fine + 0.15 * weave - 0.25 * seam, 0.0, 1.0)
    return h, mask, seam


def _metal_pattern(size: int, seed: int, rusty: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brushed metal micro-scratches + optional oxidation/rust patches returning (h, mask, rust_factor)."""
    n_lo = tileable_noise(size, 2.1, seed)
    n_hi = tileable_noise(size, 1.0, seed + 3)
    # Horizontal brushed streaks
    streak = tileable_noise(size, 0.85, seed + 17)
    streak = (streak + np.roll(streak, 1, axis=1) + np.roll(streak, -1, axis=1) + np.roll(streak, 2, axis=1)) * 0.25
    if rusty:
        rust_noise = 0.65 * n_lo + 0.35 * n_hi
        rust = np.clip((rust_noise - 0.36) / 0.34, 0.0, 1.0)
        h = np.clip(0.5 * streak + 0.35 * n_hi + 0.3 * rust * n_hi - 0.15 * rust, 0.0, 1.0)
        mask = np.clip(1.0 - rust * 0.85 + 0.15 * streak, 0.0, 1.0)
        return h, mask, rust
    wear = np.clip((n_lo - 0.55) / 0.45, 0.0, 1.0)
    h = np.clip(0.55 * streak + 0.25 * n_hi + 0.20 * n_lo, 0.0, 1.0)
    mask = np.clip(0.65 * streak + 0.35 * n_lo, 0.0, 1.0)
    return h, mask, wear * 0.25


def _height_to_normal(h: np.ndarray, strength: float) -> np.ndarray:
    """Isotropic 3x3 Scharr gradient -> OpenGL tangent-space normal (+X right, +Y up, +Z out)."""
    tl = np.roll(np.roll(h, 1, 0), 1, 1)
    tc = np.roll(h, 1, 0)
    tr = np.roll(np.roll(h, 1, 0), -1, 1)
    ml = np.roll(h, 1, 1)
    mr = np.roll(h, -1, 1)
    bl = np.roll(np.roll(h, -1, 0), 1, 1)
    bc = np.roll(h, -1, 0)
    br = np.roll(np.roll(h, -1, 0), -1, 1)
    # Scharr derivatives (normalized by 1/16)
    dx = ((3.0 * tr + 10.0 * mr + 3.0 * br) - (3.0 * tl + 10.0 * ml + 3.0 * bl)) * (strength / 16.0)
    dy = ((3.0 * bl + 10.0 * bc + 3.0 * br) - (3.0 * tl + 10.0 * tc + 3.0 * tr)) * (strength / 16.0)
    # OpenGL convention (+Y up in image): top slope of a bump has dy > 0 -> +ny (green > 128)
    n = np.stack([-dx, dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def _ao_from_height(h: np.ndarray, cavity: np.ndarray | None = None) -> np.ndarray:
    """Multi-radius heightfield ambient occlusion + optional seam/mortar cavity darkening."""
    blur = h.copy()
    for step in (1, 2, 4, 8, 12):
        blur = (blur + np.roll(blur, step, 0) + np.roll(blur, -step, 0)
                + np.roll(blur, step, 1) + np.roll(blur, -step, 1)) / 5.0
    ao = np.clip(1.0 - np.maximum(blur - h, 0.0) * 3.8, 0.28, 1.0)
    if cavity is not None:
        ao *= np.clip(1.0 - cavity * 0.55, 0.35, 1.0)
    return np.clip(ao, 0.22, 1.0)


PRESETS = {
    #             colour A            colour B           rough         metal  normal  pattern
    "stone":     ((0.42, 0.40, 0.37), (0.19, 0.18, 0.17), (0.72, 0.94), 0.0,  5.5, "stone"),
    "rock":      ((0.34, 0.32, 0.29), (0.11, 0.10, 0.09), (0.78, 0.97), 0.0,  7.5, "rock"),
    "wood":      ((0.42, 0.25, 0.12), (0.19, 0.10, 0.04), (0.52, 0.80), 0.0,  3.2, "wood"),
    "planks":    ((0.44, 0.27, 0.13), (0.17, 0.09, 0.04), (0.50, 0.84), 0.0,  4.2, "planks"),
    "metal":     ((0.66, 0.68, 0.70), (0.36, 0.38, 0.40), (0.22, 0.48), 1.0,  1.8, "metal"),
    "rust":      ((0.52, 0.50, 0.48), (0.32, 0.13, 0.05), (0.35, 0.94), 0.9,  4.8, "rust"),
    "painted":   ((0.76, 0.75, 0.71), (0.54, 0.52, 0.48), (0.42, 0.70), 0.0,  1.8, "fbm"),
    "red_paint": ((0.58, 0.07, 0.05), (0.28, 0.04, 0.03), (0.38, 0.68), 0.0,  1.8, "fbm"),
    "concrete":  ((0.54, 0.53, 0.50), (0.34, 0.33, 0.31), (0.82, 0.96), 0.0,  3.6, "stone"),
    "sand":      ((0.74, 0.66, 0.48), (0.54, 0.46, 0.32), (0.82, 0.98), 0.0,  2.4, "fbm"),
    "grass":     ((0.20, 0.35, 0.10), (0.08, 0.17, 0.05), (0.76, 0.96), 0.0,  3.2, "fbm"),
    "foliage":   ((0.12, 0.28, 0.09), (0.04, 0.14, 0.04), (0.68, 0.92), 0.0,  3.0, "fbm"),
    "glass":     ((0.84, 0.90, 0.95), (0.68, 0.77, 0.85), (0.05, 0.15), 0.0,  0.5, "fbm"),
    "canvas":    ((0.58, 0.54, 0.46), (0.32, 0.29, 0.24), (0.80, 0.96), 0.0,  2.2, "canvas"),
    "raw_wood":        ((0.72, 0.43, 0.20), (0.44, 0.23, 0.09), (0.58, 0.84), 0.0,  3.4, "wood"),
    "dark_wood":       ((0.22, 0.14, 0.07), (0.08, 0.05, 0.025), (0.52, 0.82), 0.0, 4.4, "planks"),
    "vermilion_wood":  ((0.56, 0.09, 0.04), (0.14, 0.07, 0.04), (0.46, 0.86), 0.0,  4.0, "vermilion_wood"),
    "mossy_stone":     ((0.24, 0.25, 0.22), (0.09, 0.13, 0.07), (0.76, 0.96), 0.0,  6.2, "mossy_stone"),
    "tsushima_meadow": ((0.22, 0.20, 0.10), (0.09, 0.09, 0.05), (0.82, 0.97), 0.0,  3.4, "fbm"),
    "maple_bark":      ((0.18, 0.13, 0.10), (0.07, 0.06, 0.05), (0.74, 0.95), 0.0,  5.2, "wood"),
    "emissive":        ((1.00, 0.85, 0.55), (0.90, 0.70, 0.40), (0.45, 0.60), 0.0,  0.5, "fbm"),
}


def resolve_preset(name: str) -> str:
    key = name.lower()
    if key in PRESETS:
        return key
    for k in PRESETS:
        if k in key:
            return k
    return "stone"


def generate_material(material: str, out_dir: Path, mat_id: str, size: int = 1024, seed: int = 0) -> dict:
    preset = resolve_preset(material)
    ca, cb, (r0, r1), metal, nstr, pattern = PRESETS[preset]
    seed = seed or (zlib.crc32(mat_id.encode()) % 10_000)
    cavity: np.ndarray | None = None
    metal_map = np.full((size, size), metal, dtype=np.float32)

    if pattern == "wood":
        h, mask = _grain_wood(size, seed)
    elif pattern == "vermilion_wood":
        # Peeled aged vermilion shrine lacquer revealing dark weathered cedar grain underneath
        wh, wm = _grain_wood(size, seed)
        peel_n = tileable_noise(size, 1.7, seed + 41) * 0.65 + tileable_noise(size, 0.95, seed + 59) * 0.35
        lacquer = np.clip((peel_n - 0.28) / 0.24, 0.0, 1.0)
        h = np.clip(wh * 0.78 + lacquer * 0.22, 0.0, 1.0)
        mask = np.clip(lacquer * (0.76 + 0.24 * wm), 0.0, 1.0)
        cavity = np.clip((1.0 - lacquer) * 0.45, 0.0, 1.0)
    elif pattern == "mossy_stone":
        sh, sm, cavity = _stone_pattern(size, seed, craggy=True)
        moss_n = tileable_noise(size, 1.6, seed + 71)
        moss = np.clip((moss_n - 0.52 + cavity * 0.45) / 0.30, 0.0, 1.0)
        h = np.clip(sh + moss * 0.08, 0.0, 1.0)
        mask = np.clip(sm * (1.0 - moss * 0.85), 0.0, 1.0)
    elif pattern == "planks":
        h, mask, cavity = _planks(size, seed)
    elif pattern == "stone":
        h, mask, cavity = _stone_pattern(size, seed, craggy=False)
    elif pattern == "rock":
        h, mask, cavity = _stone_pattern(size, seed, craggy=True)
    elif pattern == "canvas":
        h, mask, cavity = _canvas_weave(size, seed)
    elif pattern in ("metal", "rust"):
        h, mask, rust = _metal_pattern(size, seed, rusty=(pattern == "rust"))
        metal_map = np.clip(metal * (1.0 - rust * 0.95), 0.0, 1.0)
        cavity = rust * 0.35 if pattern == "rust" else None
    else:
        h = tileable_noise(size, 1.8, seed) * 0.65 + tileable_noise(size, 1.0, seed + 1) * 0.35
        mask = tileable_noise(size, 2.2, seed + 2)

    ca_arr, cb_arr = np.array(ca, dtype=np.float32), np.array(cb, dtype=np.float32)
    albedo = cb_arr + (ca_arr - cb_arr) * mask[..., None]
    albedo *= (0.84 + 0.32 * h[..., None])
    if cavity is not None:
        albedo *= (1.0 - 0.30 * cavity[..., None])
    albedo = np.clip(albedo, 0.0, 1.0)

    normal = _height_to_normal(h, nstr)
    rough_breakup = tileable_noise(size, 1.4, seed + 53)
    rough = np.clip(r0 + (r1 - r0) * (0.65 * (1.0 - h) + 0.35 * rough_breakup), 0.04, 1.0)
    if pattern == "rust":
        rough = np.clip(rough + (1.0 - metal_map) * 0.35, 0.04, 1.0)
    if cavity is not None:
        rough = np.clip(rough + cavity * 0.18, 0.04, 1.0)
    ao = _ao_from_height(h, cavity)
    orm = np.stack([rough, metal_map, ao], -1)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, img in (("albedo", _linear_to_srgb(albedo)), ("normal", normal), ("orm", orm)):
        p = out_dir / f"{mat_id}_{name}.png"
        Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB").save(p)
        paths[name] = p
    return {"preset": preset, **{k: str(v) for k, v in paths.items()}}
