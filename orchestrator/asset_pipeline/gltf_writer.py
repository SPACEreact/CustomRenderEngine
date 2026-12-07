"""Minimal binary glTF 2.0 (.glb) writer + procedural test assets for the geometry-scaling systems.

write_glb() takes one or more primitives (positions, normals, UVs, uint32 indices) with simple PBR
materials (base-colour factor, optional embedded PNG base-colour texture with alpha mask) and writes a
self-contained .glb that the engine loads through fastgltf.

Generators:
  tree_glb  - broadleaf tree: trunk + branches + alpha-tested leaf cards (~8k triangles), tagged foliage
  hero_glb  - weathered stone monument (~520k triangles), tagged hero (meshlet LOD path)
"""
from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .meshes import _value_noise3, compute_normals, merge, oriented_cylinder

GLB_MAGIC, CHUNK_JSON, CHUNK_BIN = 0x46546C67, 0x4E4F534A, 0x004E4942


def _pad4(b: bytes, fill: bytes = b"\x00") -> bytes:
    return b + fill * (-len(b) % 4)


def write_glb(path: Path, primitives: list[dict], materials: list[dict]) -> Path:
    """primitives: [{"pos","nrm","uv","idx","material"}]; materials: [{"name","base_color","roughness",
    "metallic","texture_png" (bytes|None),"alpha_mask","double_sided"}]."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gl = {"asset": {"version": "2.0", "generator": "orchestrator.gltf_writer"}, "scene": 0,
          "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "meshes": [{"primitives": []}],
          "buffers": [], "bufferViews": [], "accessors": [], "materials": [], "textures": [], "images": [],
          "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]}
    blob = bytearray()

    def view(data: bytes, target=None) -> int:
        blob.extend(b"\x00" * (-len(blob) % 4))
        bv = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            bv["target"] = target
        blob.extend(data)
        gl["bufferViews"].append(bv)
        return len(gl["bufferViews"]) - 1

    def accessor(arr: np.ndarray, ctype: int, typ: str, target, minmax=False) -> int:
        acc = {"bufferView": view(arr.tobytes(), target), "componentType": ctype, "count": int(len(arr)), "type": typ}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(0)]
            acc["max"] = [float(x) for x in arr.max(0)]
        gl["accessors"].append(acc)
        return len(gl["accessors"]) - 1

    for m in materials:
        mat = {"name": m.get("name", "mat"), "pbrMetallicRoughness": {
            "baseColorFactor": list(m.get("base_color", (1, 1, 1, 1))),
            "metallicFactor": float(m.get("metallic", 0.0)), "roughnessFactor": float(m.get("roughness", 0.8))},
            "doubleSided": bool(m.get("double_sided", False))}
        if m.get("texture_png"):
            gl["images"].append({"bufferView": view(m["texture_png"]), "mimeType": "image/png"})
            gl["textures"].append({"sampler": 0, "source": len(gl["images"]) - 1})
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(gl["textures"]) - 1}
        if m.get("alpha_mask"):
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = 0.5
        gl["materials"].append(mat)

    for p in primitives:
        pos = np.ascontiguousarray(p["pos"], np.float32)
        nrm = np.ascontiguousarray(p["nrm"], np.float32)
        uv = np.ascontiguousarray(p["uv"], np.float32)
        idx = np.ascontiguousarray(np.asarray(p["idx"]).reshape(-1), np.uint32)
        gl["meshes"][0]["primitives"].append({
            "attributes": {"POSITION": accessor(pos, 5126, "VEC3", 34962, True),
                           "NORMAL": accessor(nrm, 5126, "VEC3", 34962),
                           "TEXCOORD_0": accessor(uv, 5126, "VEC2", 34962)},
            "indices": accessor(idx, 5125, "SCALAR", 34963), "material": int(p.get("material", 0)), "mode": 4})
    for k in ("textures", "images"):
        if not gl[k]:
            del gl[k]
    if "textures" not in gl:
        del gl["samplers"]
    gl["buffers"].append({"byteLength": len(blob)})
    js = _pad4(json.dumps(gl, separators=(",", ":")).encode(), b" ")
    bn = _pad4(bytes(blob))
    total = 12 + 8 + len(js) + 8 + len(bn)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", GLB_MAGIC, 2, total))
        f.write(struct.pack("<II", len(js), CHUNK_JSON) + js)
        f.write(struct.pack("<II", len(bn), CHUNK_BIN) + bn)
    return path


def glb_info(path: Path) -> dict:
    """Bounds + triangle count from a .glb written by any exporter (positions accessor min/max)."""
    data = Path(path).read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gl = json.loads(data[20:20 + jlen])
    lo, hi, tris = np.full(3, 1e30), np.full(3, -1e30), 0
    for mesh in gl.get("meshes", []):
        for p in mesh["primitives"]:
            a = gl["accessors"][p["attributes"]["POSITION"]]
            if "min" in a:
                lo, hi = np.minimum(lo, a["min"]), np.maximum(hi, a["max"])
            cnt = gl["accessors"][p["indices"]]["count"] if "indices" in p else a["count"]
            tris += cnt // 3
    return {"min": lo.tolist(), "max": hi.tolist(), "triangles": int(tris)}


def _png(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


# ------------------------------------------------------------------------------- tree
def _leaf_texture(seed: int, size: int = 256) -> bytes:
    rng = np.random.default_rng(seed)
    img = Image.new("RGBA", (size, size), (40, 70, 25, 0))
    d = ImageDraw.Draw(img)
    for _ in range(46):
        cx, cy = rng.uniform(0.12, 0.88, 2) * size
        L, W = rng.uniform(0.10, 0.2) * size, rng.uniform(0.04, 0.075) * size
        a = rng.uniform(0, math.pi)
        g = rng.uniform(0.75, 1.15)
        col = (int(48 * g), int(92 * g), int(30 * g), 255)
        pts = []
        for k in range(14):
            t = k / 13 * 2 * math.pi
            x, y = math.cos(t) * L, math.sin(t) * W * (1 - 0.35 * math.cos(t))
            pts.append((cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)))
        d.polygon(pts, fill=col)
        d.line([pts[0], pts[7]], fill=(int(70 * g), int(105 * g), int(40 * g), 255), width=1)
    return _png(img)


def tree_glb(path: Path, seed: int = 7, height: float = 9.0) -> Path:
    rng = np.random.default_rng(seed)
    trunk_top = np.array([0.0, height * 0.55, 0.0])
    wood = [oriented_cylinder([0, -0.3, 0], trunk_top, 0.34, 12, 0.22)]
    tips = []
    for k in range(9):
        a = 2 * math.pi * k / 9 + rng.uniform(-0.3, 0.3)
        y0 = height * rng.uniform(0.36, 0.56)
        L = height * rng.uniform(0.22, 0.32)
        start = np.array([0.0, y0, 0.0])
        end = start + np.array([math.cos(a) * L, L * rng.uniform(0.45, 0.8), math.sin(a) * L])
        wood.append(oriented_cylinder(start, end, 0.13, 7, 0.04))
        tips.append(end)
    tips.append(trunk_top + [0, height * 0.12, 0])
    wp, wn, wu, wi = merge(*wood)
    wu = wu * [1.0, 3.0]

    crown_c = np.array([0.0, height * 0.7, 0.0])
    crown_r = np.array([height * 0.36, height * 0.27, height * 0.36])
    P, N, U, I = [], [], [], []
    n_cards = 3600
    for k in range(n_cards):
        if k % 3 == 0:
            c = tips[k % len(tips)] + rng.normal(0, 0.55, 3)
        else:
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            c = crown_c + v * crown_r * rng.uniform(0.45, 1.0) ** 0.5
        out = c - crown_c
        out = out / max(np.linalg.norm(out), 1e-6)
        s = rng.uniform(0.75, 1.15)
        ax = rng.normal(size=3); ax -= out * ax.dot(out); ax /= max(np.linalg.norm(ax), 1e-6)
        ay = np.cross(out, ax)
        base = len(P)
        for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            P.append(c + (ax * du + ay * dv) * s * 0.5)
            N.append(out * 0.7 + np.array([0, 0.3, 0]))
            U.append(((du + 1) / 2, (1 - dv) / 2))
        I += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    N = np.array(N); N /= np.linalg.norm(N, axis=1, keepdims=True)
    prims = [{"pos": wp, "nrm": wn, "uv": wu, "idx": wi, "material": 0},
             {"pos": np.array(P), "nrm": N, "uv": np.array(U), "idx": np.array(I), "material": 1}]
    mats = [{"name": "bark", "base_color": (0.24, 0.17, 0.11, 1.0), "roughness": 0.9},
            {"name": "leaves", "base_color": (1, 1, 1, 1), "roughness": 0.75, "texture_png": _leaf_texture(seed),
             "alpha_mask": True, "double_sided": True}]
    return write_glb(path, prims, mats)


# ------------------------------------------------------------------------------- hero
def hero_glb(path: Path, seed: int = 21, height: float = 22.0, rings: int = 508, segments: int = 512) -> Path:
    """Weathered stone monolith, rings x segments quads (~520k triangles at the defaults)."""
    th = np.linspace(0, 2 * math.pi, segments + 1)
    y = np.linspace(0, height, rings)
    T, Y = np.meshgrid(th, y)                      # (rings, segments + 1)
    u = Y / height
    prof = 4.6 * (1 - 0.5 * u) * (1 + 0.18 * np.exp(-((u - 0.18) / 0.08) ** 2)) * (1 - 0.6 * np.clip((u - 0.9) / 0.1, 0, 1) ** 2)
    square = 1.0 / np.maximum(np.abs(np.cos(T)), np.abs(np.sin(T))) ** 0.35        # squarish cross-section
    base = np.stack([np.cos(T) * prof * square, Y, np.sin(T) * prof * square], -1)
    flat = base.reshape(-1, 3)
    noise = _value_noise3(flat * 0.35, seed) * 0.55 + _value_noise3(flat * 1.4, seed + 1) * 0.18 \
        + _value_noise3(flat * 4.5, seed + 2) * 0.05
    strata = 0.06 * np.clip(np.sin(Y.reshape(-1) / 1.7 * 2 * math.pi) * 3 - 2, 0, 1)
    rscale = (1 + 0.09 * noise - strata).reshape(rings, segments + 1)
    pos = base.copy()
    pos[..., 0] *= rscale
    pos[..., 2] *= rscale
    pos[:, -1] = pos[:, 0]                          # close the seam exactly
    P = pos.reshape(-1, 3)
    UV = np.stack([T / (2 * math.pi) * 6, Y / 3.0], -1).reshape(-1, 2)
    r, s = np.meshgrid(np.arange(rings - 1), np.arange(segments), indexing="ij")
    a = r * (segments + 1) + s
    b, c, d = a + 1, a + segments + 1, a + segments + 2
    I = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    top_c = len(P)
    P = np.vstack([P, [[0.0, float(pos[-1, :, 1].mean()) + 0.15, 0.0]]])
    UV = np.vstack([UV, [[0.5, 0.5]]])
    last = (rings - 1) * (segments + 1)
    cap = np.stack([np.full(segments, top_c), last + np.arange(segments) + 1, last + np.arange(segments)], -1)
    I = np.concatenate([I, cap]).astype(np.uint32)
    N = compute_normals(P, I.astype(np.int64))
    seam0 = np.arange(rings) * (segments + 1)
    avg = N[seam0] + N[seam0 + segments]
    avg /= np.maximum(np.linalg.norm(avg, axis=1, keepdims=True), 1e-9)
    N[seam0] = avg
    N[seam0 + segments] = avg
    prims = [{"pos": P, "nrm": N, "uv": UV, "idx": I, "material": 0}]
    mats = [{"name": "stone", "base_color": (1, 1, 1, 1), "roughness": 0.85}]
    return write_glb(path, prims, mats)


GLB_GENERATORS = {"tree": tree_glb, "hero": hero_glb, "monument": hero_glb}


def generate_glb(generator: str, out_path: Path, seed: int = 1) -> Path:
    key = next((k for k in sorted(GLB_GENERATORS, key=len, reverse=True) if k in generator), "tree")
    fn = GLB_GENERATORS[key]
    return fn(out_path) if seed in (None, 1) else fn(out_path, seed=seed)
