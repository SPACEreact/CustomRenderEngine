"""Volumetric density caches (Layer 2).

Writes a compact "VOL1" grid (little-endian):  b"VOL1" | int32 nx, ny, nz | float32[nz][ny][nx]
This is the light-weight stand-in for an OpenVDB cache: Blender Mantaflow / EmberGen / Colab
exports can be converted to it with `convert_vdb()` (requires the `openvdb` Python module).
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _fbm3(shape, seed, octaves=4):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        res = 4 * 2 ** o
        g = rng.random((res + 1, res + 1, res + 1)).astype(np.float32)
        zi = np.linspace(0, res, shape[0]); yi = np.linspace(0, res, shape[1]); xi = np.linspace(0, res, shape[2])
        z0 = np.minimum(zi.astype(int), res - 1); y0 = np.minimum(yi.astype(int), res - 1); x0 = np.minimum(xi.astype(int), res - 1)
        fz = (zi - z0)[:, None, None]; fy = (yi - y0)[None, :, None]; fx = (xi - x0)[None, None, :]
        fz, fy, fx = [f * f * (3 - 2 * f) for f in (fz, fy, fx)]

        def G(dz, dy, dx):
            return g[np.ix_(z0 + dz, y0 + dy, x0 + dx)]
        c = (G(0, 0, 0) * (1 - fx) + G(0, 0, 1) * fx) * (1 - fy) + (G(0, 1, 0) * (1 - fx) + G(0, 1, 1) * fx) * fy
        d = (G(1, 0, 0) * (1 - fx) + G(1, 0, 1) * fx) * (1 - fy) + (G(1, 1, 0) * (1 - fx) + G(1, 1, 1) * fx) * fy
        out += amp * (c * (1 - fz) + d * fz)
        total += amp
        amp *= 0.5
    return out / total


def smoke_plume(n=64, seed=11, kind="smoke") -> np.ndarray:
    """Rising, widening plume with turbulent breakup. Axis order: z, y, x (y is up)."""
    z, y, x = np.meshgrid(*(np.linspace(-1, 1, n),) * 3, indexing="ij")
    h = (y + 1) / 2                                   # 0 at bottom, 1 at top
    width = 0.15 + 0.55 * h ** 0.8
    sway = 0.25 * h ** 1.5
    r = np.sqrt((x - sway) ** 2 + z ** 2)
    core = np.clip(1 - r / width, 0, 1) ** 1.5
    noise = _fbm3((n, n, n), seed)
    dens = core * np.clip(noise * 1.8 - 0.35, 0, 1) * (1 - h ** 3)
    if kind == "fire":
        dens *= np.clip(1.2 - h * 2.2, 0, 1)
    return dens.astype(np.float32)


def write_vol(path: Path, grid: np.ndarray) -> Path:
    nz, ny, nx = grid.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"VOL1" + struct.pack("<3i", nx, ny, nz))
        f.write(np.ascontiguousarray(grid, dtype="<f4").tobytes())
    return path


def generate_volume(kind: str, out_path: Path, n: int = 64, seed: int = 11) -> Path:
    return write_vol(out_path, smoke_plume(n, seed, kind))


def convert_vdb(vdb_path: Path, out_path: Path, grid_name: str = "density", n: int = 96) -> Path:
    """Resample an OpenVDB density grid into a VOL1 cache (needs `pip install openvdb`)."""
    import openvdb  # noqa: WPS433  (optional dependency)
    grid = openvdb.read(str(vdb_path), grid_name)
    bmin, bmax = grid.evalActiveVoxelBoundingBox()
    dense = np.zeros(tuple(b - a + 1 for a, b in zip(bmin, bmax)), np.float32)
    grid.copyToArray(dense, ijk=bmin)
    # nearest-neighbour resample to n^3, reorder x,y,z -> z,y,x
    idx = [np.linspace(0, s - 1, n).astype(int) for s in dense.shape]
    dense = dense[np.ix_(*idx)].transpose(2, 1, 0)
    return write_vol(out_path, dense / max(dense.max(), 1e-6))
