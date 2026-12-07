"""Procedural, tileable PBR texture synthesis (Layer 2).

Outputs per material:
  <id>_albedo.png  - sRGB base colour
  <id>_normal.png  - tangent-space normal map
  <id>_orm.png     - R = roughness, G = metallic, B = baked ambient occlusion
These are the "borrowed / generated PBR maps" the rendering core samples directly.
A Colab worker or image-AI API can replace any of them (see colab_client.py).
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from PIL import Image


def tileable_noise(size: int, beta: float, seed: int) -> np.ndarray:
    """1/f^beta noise, periodic by construction (FFT-filtered white noise)."""
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(size, size))
    f = np.fft.fftfreq(size)
    fx, fy = np.meshgrid(f, f)
    r = np.sqrt(fx ** 2 + fy ** 2)
    r[0, 0] = 1.0
    spec = np.fft.fft2(white) / r ** beta
    spec[0, 0] = 0
    out = np.real(np.fft.ifft2(spec))
    out -= out.min()
    return out / max(out.max(), 1e-9)


def _grain_wood(size, seed):
    y = np.linspace(0, 1, size, endpoint=False)
    _, yy = np.meshgrid(y, y)
    n = tileable_noise(size, 1.6, seed)
    rings = 0.5 + 0.5 * np.sin((yy * 18 + n * 4.0) * 2 * np.pi)
    return rings * 0.6 + n * 0.4


def _planks(size, seed):
    base = _grain_wood(size, seed)
    x = np.linspace(0, 1, size, endpoint=False)
    xx, _ = np.meshgrid(x, x)
    gaps = (np.abs(((xx * 4) % 1.0) - 0.5) > 0.47).astype(float)
    return base * (1 - 0.7 * gaps), gaps


def _height_to_normal(h: np.ndarray, strength: float) -> np.ndarray:
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    n = np.stack([-dx, -dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def _ao_from_height(h: np.ndarray) -> np.ndarray:
    blur = h.copy()
    for _ in range(6):
        blur = (blur + np.roll(blur, 2, 0) + np.roll(blur, -2, 0) + np.roll(blur, 2, 1) + np.roll(blur, -2, 1)) / 5
    return np.clip(1.0 - np.maximum(blur - h, 0) * 4.0, 0.3, 1.0)


PRESETS = {
    #           colour A            colour B           rough      metal  normal  pattern
    "stone":   ((0.42, 0.40, 0.37), (0.20, 0.19, 0.18), (0.75, 0.95), 0.0, 6.0, "fbm"),
    "rock":    ((0.35, 0.33, 0.30), (0.12, 0.11, 0.10), (0.8, 0.98), 0.0, 8.0, "fbm"),
    "wood":    ((0.45, 0.28, 0.14), (0.22, 0.12, 0.05), (0.55, 0.8), 0.0, 3.0, "wood"),
    "planks":  ((0.48, 0.31, 0.16), (0.20, 0.11, 0.05), (0.55, 0.85), 0.0, 4.0, "planks"),
    "metal":   ((0.62, 0.63, 0.65), (0.35, 0.36, 0.38), (0.25, 0.5), 1.0, 1.5, "fbm"),
    "rust":    ((0.45, 0.22, 0.10), (0.20, 0.16, 0.14), (0.6, 0.95), 0.4, 5.0, "fbm"),
    "painted": ((0.75, 0.74, 0.70), (0.55, 0.54, 0.50), (0.45, 0.7), 0.0, 1.5, "fbm"),
    "red_paint": ((0.62, 0.08, 0.06), (0.35, 0.05, 0.04), (0.4, 0.65), 0.0, 1.5, "fbm"),
    "concrete": ((0.55, 0.55, 0.53), (0.38, 0.38, 0.37), (0.85, 0.97), 0.0, 3.0, "fbm"),
    "sand":    ((0.76, 0.68, 0.50), (0.58, 0.50, 0.35), (0.85, 1.0), 0.0, 2.0, "fbm"),
    "grass":   ((0.22, 0.38, 0.12), (0.10, 0.20, 0.06), (0.8, 1.0), 0.0, 3.0, "fbm"),
    "foliage": ((0.12, 0.30, 0.10), (0.05, 0.16, 0.05), (0.7, 0.95), 0.0, 3.0, "fbm"),
    "glass":   ((0.85, 0.90, 0.95), (0.70, 0.78, 0.85), (0.05, 0.15), 0.0, 0.5, "fbm"),
    "canvas":  ((0.58, 0.55, 0.48), (0.34, 0.31, 0.26), (0.85, 1.0), 0.0, 1.2, "fbm"),
    "raw_wood": ((0.78, 0.46, 0.22), (0.50, 0.26, 0.10), (0.6, 0.85), 0.0, 3.0, "wood"),
    "dark_wood": ((0.24, 0.15, 0.08), (0.10, 0.06, 0.03), (0.6, 0.85), 0.0, 4.0, "planks"),
    "emissive": ((1.0, 0.85, 0.55), (0.9, 0.7, 0.4), (0.5, 0.6), 0.0, 0.5, "fbm"),
}


def resolve_preset(name: str) -> str:
    key = name.lower()
    if key in PRESETS:
        return key
    for k in PRESETS:
        if k in key:
            return k
    return "stone"


def generate_material(material: str, out_dir: Path, mat_id: str, size: int = 512, seed: int = 0) -> dict:
    preset = resolve_preset(material)
    ca, cb, (r0, r1), metal, nstr, pattern = PRESETS[preset]
    seed = seed or (zlib.crc32(mat_id.encode()) % 10_000)
    if pattern == "wood":
        h = _grain_wood(size, seed)
        mask = h
    elif pattern == "planks":
        h, gaps = _planks(size, seed)
        mask = h
    else:
        h = tileable_noise(size, 1.8, seed) * 0.7 + tileable_noise(size, 1.0, seed + 1) * 0.3
        mask = tileable_noise(size, 2.2, seed + 2)
    ca, cb = np.array(ca), np.array(cb)
    albedo = cb + (ca - cb) * mask[..., None]
    albedo *= (0.85 + 0.3 * h[..., None])
    albedo = np.clip(albedo, 0, 1)
    normal = _height_to_normal(h, nstr)
    rough = r0 + (r1 - r0) * (1 - h)
    ao = _ao_from_height(h)
    orm = np.stack([rough, np.full_like(h, metal), ao], -1)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, img in (("albedo", albedo ** (1 / 2.2)), ("normal", normal), ("orm", orm)):
        p = out_dir / f"{mat_id}_{name}.png"
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB").save(p)
        paths[name] = p
    return {"preset": preset, **{k: str(v) for k, v in paths.items()}}
