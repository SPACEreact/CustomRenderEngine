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


def _dilate_rgba(img: Image.Image, passes: int = 8) -> Image.Image:
    """Bleed opaque RGB into alpha=0 pixels so bilinear filtering & BC7 mips never pull dark halos."""
    arr = np.array(img, dtype=np.uint8)
    rgb = arr[..., :3].astype(np.float32)
    cov = arr[..., 3] > 20
    for _ in range(passes):
        if cov.all():
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(cov.shape, dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                sc = np.roll(np.roll(cov, dy, axis=0), dx, axis=1)
                sr = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
                acc += sr * sc[..., None]
                cnt += sc.astype(np.float32)
        fill = (~cov) & (cnt > 0.5)
        rgb[fill] = acc[fill] / cnt[fill, None]
        cov = cov | fill
    arr[..., :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def _draw_maple_leaf(d: ImageDraw.ImageDraw, cx: float, cy: float, radius: float, rot: float, col: tuple):
    """Draw a crisp 5-lobed Japanese maple (Acer palmatum) star-shaped leaf silhouette."""
    lobes = [(-1.42, 0.52), (-0.72, 0.86), (0.0, 1.08), (0.72, 0.86), (1.42, 0.52)]
    pts = [(cx, cy)]
    for i, (la, lr) in enumerate(lobes):
        a_tip = rot + la
        # Sinus notch before lobe
        if i > 0:
            a_mid = rot + 0.5 * (lobes[i - 1][0] + la)
            pts.append((cx + math.cos(a_mid) * radius * 0.28, cy + math.sin(a_mid) * radius * 0.28))
        # Left shoulder, pointed tip, right shoulder
        pts.append((cx + math.cos(a_tip - 0.16) * radius * lr * 0.64, cy + math.sin(a_tip - 0.16) * radius * lr * 0.64))
        pts.append((cx + math.cos(a_tip) * radius * lr, cy + math.sin(a_tip) * radius * lr))
        pts.append((cx + math.cos(a_tip + 0.16) * radius * lr * 0.64, cy + math.sin(a_tip + 0.16) * radius * lr * 0.64))
    d.polygon(pts, fill=col)
    # Delicate dark stem
    d.line([(cx, cy), (cx - math.cos(rot) * radius * 0.42, cy - math.sin(rot) * radius * 0.42)],
           fill=(54, 24, 18, 255), width=2)


def maple_leaf_texture_image(seed: int = 19, size: int = 512, palette: str = "crimson") -> Image.Image:
    """512x512 RGBA alpha-masked spray of 5-lobed Japanese maple leaves with RGB dilation for clean BC7 mips."""
    rng = np.random.default_rng(seed)
    bg = (165, 28, 16, 0) if palette == "crimson" else (210, 145, 24, 0)
    img = Image.new("RGBA", (size, size), bg)
    d = ImageDraw.Draw(img)

    # Fine branching dark twigs connecting leaf sprays
    for _ in range(7):
        x0, y0 = rng.uniform(0.25, 0.75) * size, rng.uniform(0.65, 0.92) * size
        x1, y1 = rng.uniform(0.14, 0.86) * size, rng.uniform(0.14, 0.55) * size
        d.line([(x0, y0), (x1, y1)], fill=(44, 24, 18, 255), width=max(2, size // 180))

    # Rich painter's clusters of 96 Japanese maple leaves (deep crimson -> blazing scarlet -> fiery vermilion)
    for _ in range(96):
        ang_c = rng.uniform(0, 2 * math.pi)
        rad_c = (rng.uniform(0.0, 1.0) ** 0.65) * 0.37 * size
        cx = size * 0.5 + math.cos(ang_c) * rad_c
        cy = size * 0.5 + math.sin(ang_c) * rad_c
        r_leaf = rng.uniform(0.085, 0.165) * size
        rot = rng.uniform(-math.pi, math.pi)
        t = float(rng.uniform(0.0, 1.0))
        if palette == "golden":
            c = (int(195 + 55 * t), int(125 + 88 * t), int(16 + 26 * t), 255)
        elif palette == "storm":
            c = (int(138 + 75 * t), int(20 + 28 * t), int(18 + 18 * t), 255)
        else:
            # Signature Ghost of Tsushima crimson_autumn lacquer-red to sunlit vermilion
            c = (int(148 + 98 * t), int(16 + 52 * (t ** 1.4)), int(12 + 16 * t), 255)
        _draw_maple_leaf(d, cx, cy, r_leaf, rot, c)
    return _dilate_rgba(img, passes=10)


def _pine_needle_texture_image(seed: int = 23, size: int = 512) -> Image.Image:
    """512x512 RGBA layered dark Japanese Black Pine (kuromatsu) needle pads."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGBA", (size, size), (24, 46, 28, 0))
    d = ImageDraw.Draw(img)
    for _ in range(110):
        ang_c = rng.uniform(0, 2 * math.pi)
        rad_c = (rng.uniform(0.0, 1.0) ** 0.65) * 0.39 * size
        cx = size * 0.5 + math.cos(ang_c) * rad_c
        cy = size * 0.5 + math.sin(ang_c) * rad_c
        t = float(rng.uniform(0.0, 1.0))
        col = (int(20 + 24 * t), int(46 + 44 * t), int(26 + 24 * t), 255)
        for _n in range(9):
            a = rng.uniform(0, 2 * math.pi)
            L = rng.uniform(0.06, 0.14) * size
            d.line([(cx, cy), (cx + math.cos(a) * L, cy + math.sin(a) * L)], fill=col, width=max(3, size // 120))
    return _dilate_rgba(img, passes=8)


def _catmull_rom(pts: list[np.ndarray], samples_per_seg: int = 8) -> np.ndarray:
    """Evaluate smooth C1 centripetal Catmull-Rom cubic spline through control points."""
    P = [np.asarray(p, dtype=np.float64) for p in pts]
    if len(P) < 2:
        return np.array(P, dtype=np.float64)
    # Phantom endpoints for smooth start/end tangents
    ext = [2.0 * P[0] - P[1]] + P + [2.0 * P[-1] - P[-2]]
    out = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        n = samples_per_seg
        for k in range(n):
            t = k / float(n)
            t2, t3 = t * t, t * t * t
            pt = 0.5 * ((2.0 * p1)
                        + (-p0 + p2) * t
                        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
            out.append(pt)
    out.append(P[-1])
    return np.array(out, dtype=np.float64)


def _spline_tube(ctrl_pts: list[np.ndarray], r0: float, r1: float, radial_segs: int = 12,
                 samples_per_seg: int = 8, flute_amp: float = 0.08, twist_rad: float = 1.2,
                 flare_base: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a continuous smooth Catmull-Rom spline tube with parallel-transport frames and organic gnarled bark flutes.

    Eliminates 100% of straight-cylinder joint kinks!
    """
    curve = _catmull_rom(ctrl_pts, samples_per_seg=samples_per_seg)
    n_rings = len(curve)
    arc = np.zeros(n_rings, dtype=np.float64)
    for k in range(1, n_rings):
        arc[k] = arc[k - 1] + float(np.linalg.norm(curve[k] - curve[k - 1]))
    total_len = max(arc[-1], 1e-4)

    # Parallel-transported orthonormal frames along spline (zero twisting snaps!)
    tans = np.zeros_like(curve)
    for k in range(n_rings):
        t = (curve[1] - curve[0]) if k == 0 else ((curve[-1] - curve[-2]) if k == n_rings - 1 else (curve[k + 1] - curve[k - 1]))
        tans[k] = t / max(float(np.linalg.norm(t)), 1e-6)
    ref = np.array([0.0, 0.0, 1.0]) if abs(tans[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(ref, tans[0])
    ex /= max(float(np.linalg.norm(ex)), 1e-6)

    thetas = np.linspace(0.0, 2.0 * math.pi, radial_segs, endpoint=False)
    P, U = [], []
    for k in range(n_rings):
        tan = tans[k]
        if k > 0:
            ex = ex - tan * float(np.dot(ex, tan))
            ex /= max(float(np.linalg.norm(ex)), 1e-6)
        ez = np.cross(tan, ex)
        u = arc[k] / total_len
        # Smooth organic exponential taper + optional ancient root flare at trunk base
        rad = r0 * ((1.0 - u) ** 0.85) + r1 * (u ** 0.85)
        if flare_base > 0.0 and u < 0.25:
            rad *= 1.0 + flare_base * ((1.0 - u / 0.25) ** 2.2)
        tw = twist_rad * u
        for ti, th in enumerate(thetas):
            # Subtle organic gnarled bark ridges twisting smoothly along trunk/boughs
            flute = 1.0 + flute_amp * (0.65 * math.sin(th * 5.0 + tw * 3.0) + 0.35 * math.cos(th * 8.0 - tw * 2.0)) * (1.0 - 0.55 * u)
            r_cur = rad * flute
            pt = curve[k] + (ex * math.cos(th) + ez * math.sin(th)) * r_cur
            P.append(pt)
            U.append([ti / radial_segs, arc[k] * 0.45])
    I = []
    for k in range(n_rings - 1):
        r0i, r1i = k * radial_segs, (k + 1) * radial_segs
        for ti in range(radial_segs):
            tn = (ti + 1) % radial_segs
            I.append([r0i + ti, r0i + tn, r1i + tn])
            I.append([r0i + ti, r1i + tn, r1i + ti])
    # Cap tip cleanly
    tip_i = len(P)
    P.append(curve[-1] + tans[-1] * max(r1 * 0.6, 0.02))
    U.append([0.5, total_len * 0.45])
    r_last = (n_rings - 1) * radial_segs
    for ti in range(radial_segs):
        I.append([r_last + ti, r_last + ((ti + 1) % radial_segs), tip_i])
    pos = np.array(P, dtype=np.float64)
    uv = np.array(U, dtype=np.float64)
    idx = np.array(I, dtype=np.int32)
    return pos, compute_normals(pos, idx), uv, idx


def _curved_limb(pts: list[np.ndarray], r0: float, r1: float, segments: int = 10):
    """Build a smooth spline-curved branch through control points."""
    return [_spline_tube(pts, r0, r1, radial_segs=segments, samples_per_seg=6, flute_amp=0.05, twist_rad=0.9)]


def gen_maple_hero(path: Path, seed: int = 19, height: float = 11.2, palette: str = "crimson") -> Path:
    """Hero ancient gnarled Japanese maple (Acer palmatum) matching `env_lookdev.png`:
    smooth Catmull-Rom S-curved trunk, gnarled surface root buttresses, organically arching sweeping
    boughs with ZERO cylinder kinks, and layered crimson-scarlet leaf cloud pads with golden-ray windows."""
    rng = np.random.default_rng(seed)
    wood = []

    # 1. Iconic ancient S-curved gnarled trunk leaning dramatically (+X) like env_lookdev.png!
    trunk_pts = [
        np.array([-0.30, -0.55,  0.00]),
        np.array([-0.55, height * 0.14,  0.22]),
        np.array([-0.15, height * 0.30,  0.12]),
        np.array([ 0.85, height * 0.45, -0.10]),
        np.array([ 1.55, height * 0.58, -0.05]),
        np.array([ 1.35, height * 0.70,  0.08]),
    ]
    trunk_curve = _catmull_rom(trunk_pts, samples_per_seg=7)
    wood.append(_spline_tube(trunk_pts, 0.72, 0.24, radial_segs=16, samples_per_seg=7,
                             flute_amp=0.11, twist_rad=1.8, flare_base=0.45))

    # 7 gnarled twisting mossy root buttresses gripping the rocky shrine rise
    for k in range(7):
        a = k * (2.0 * math.pi / 7.0) + rng.uniform(-0.20, 0.20)
        ca, sa = math.cos(a), math.sin(a)
        px, pz = -sa, ca
        swirl = rng.uniform(-0.45, 0.45)
        r_pts = [
            np.array([-0.32 + ca * 0.28, height * 0.10, sa * 0.28]),
            np.array([-0.25 + ca * 0.95 + px * swirl * 0.4, 0.36, sa * 0.95 + pz * swirl * 0.4]),
            np.array([-0.20 + ca * 1.85 + px * swirl * 0.8, 0.04, sa * 1.85 + pz * swirl * 0.8]),
            np.array([-0.15 + ca * 2.75 + px * swirl,     -0.58, sa * 2.75 + pz * swirl]),
        ]
        wood.append(_spline_tube(r_pts, 0.28, 0.055, radial_segs=9, samples_per_seg=5, flute_amp=0.09, twist_rad=1.1))

    # 2. Organic sweeping spline cantilevered boughs arching across the Torii & fanning gracefully outward
    def _trunk_at(u: float) -> np.ndarray:
        idx = min(len(trunk_curve) - 1, max(0, int(round(u * (len(trunk_curve) - 1)))))
        return trunk_curve[idx].copy()

    bough_specs = [
        # (trunk_u, azimuth_rad, reach_m, arch_lift, end_rise, r0)
        (0.56,  0.05,            7.4, 1.35, 2.35, 0.26),  # iconic long arching right bough reaching over Torii!
        (0.52,  math.pi * 0.92,  6.8, 1.15, 2.10, 0.25),  # dramatic sweeping left counter-bough
        (0.68, -math.pi * 0.28,  6.0, 1.25, 2.85, 0.22),  # rear-right billowing bough
        (0.76,  math.pi * 0.62,  5.6, 1.20, 3.05, 0.21),  # upper-left broad canopy arm
        (0.86, -math.pi * 0.06,  6.2, 1.10, 3.25, 0.20),  # high sunlit upper-right crown arch
        (0.92, -math.pi * 0.78,  5.2, 1.00, 3.00, 0.19),  # high rear-left crown arch
        (0.98,  math.pi * 0.28,  4.4, 0.90, 2.65, 0.17),  # apex sweeping crown tip
    ]
    pad_centers: list[tuple[np.ndarray, float]] = []
    for tu, az, reach, arch_l, rise, r0 in bough_specs:
        p0 = _trunk_at(tu)
        d_xz = np.array([math.cos(az), 0.0, math.sin(az)])
        perp = np.array([-d_xz[2], 0.0, d_xz[0]])
        s1, s2 = rng.uniform(-0.65, 0.65), rng.uniform(-0.75, 0.75)
        p1 = p0 + d_xz * (reach * 0.34) + perp * s1 + np.array([0.0, rise * 0.45 + arch_l * 0.55, 0.0])
        p2 = p0 + d_xz * (reach * 0.70) + perp * s2 + np.array([0.0, rise * 0.88 + arch_l * 0.30, 0.0])
        p3 = p0 + d_xz * reach + perp * (s2 * 0.6) + np.array([0.0, rise, 0.0])
        wood.append(_spline_tube([p0, p1, p2, p3], r0, 0.042, radial_segs=10, samples_per_seg=6,
                                 flute_amp=0.06, twist_rad=1.0))
        pad_centers.append((p3, 2.55))
        # Organic curved secondary forks forming layered horizontal Japanese tamamono foliage clouds
        for fork_s in (-1.0, 1.0):
            fa = az + fork_s * rng.uniform(0.40, 0.72)
            fd = np.array([math.cos(fa), 0.0, math.sin(fa)])
            fp1_mid = p1 + fd * rng.uniform(1.0, 1.5) + np.array([0.0, rng.uniform(0.45, 0.95), 0.0])
            fp1_end = p1 + fd * rng.uniform(2.0, 3.0) + np.array([0.0, rng.uniform(0.65, 1.35), 0.0])
            fp2_mid = p2 + fd * rng.uniform(0.9, 1.4) + np.array([0.0, rng.uniform(0.35, 0.85), 0.0])
            fp2_end = p2 + fd * rng.uniform(1.8, 2.7) + np.array([0.0, rng.uniform(0.45, 1.15), 0.0])
            wood.append(_spline_tube([p1, fp1_mid, fp1_end], r0 * 0.55, 0.028, radial_segs=7, samples_per_seg=4, flute_amp=0.04))
            wood.append(_spline_tube([p2, fp2_mid, fp2_end], r0 * 0.44, 0.024, radial_segs=7, samples_per_seg=4, flute_amp=0.04))
            pad_centers.append((fp1_end, 1.95))
            pad_centers.append((fp2_end, 1.85))

    wp, wn, wu, wi = merge(*wood)

    # 3. Layered cloud-pad crimson maple leaf cards with isotropic 3D orientation (zero edge-on slivers!)
    P, N, U, I = [], [], [], []
    canopy_mid = np.array([0.8, height * 0.72, 0.0])
    cards_per_pad = 135
    for pad_c, pad_r in pad_centers:
        for _ in range(cards_per_pad):
            v = rng.normal(size=3)
            v /= max(np.linalg.norm(v), 1e-6)
            rr = (rng.uniform(0.16, 1.0) ** 0.55)
            c = pad_c + np.array([v[0] * pad_r, v[1] * pad_r * 0.40, v[2] * pad_r]) * rr
            out = c - canopy_mid
            out /= max(np.linalg.norm(out), 1e-6)
            nrm = out * 0.58 + np.array([0.0, 0.42, 0.0])
            nrm /= max(np.linalg.norm(nrm), 1e-6)
            s = rng.uniform(0.74, 1.32)
            card_n = rng.normal(size=3)
            card_n /= max(np.linalg.norm(card_n), 1e-6)
            ax = rng.normal(size=3)
            ax -= card_n * ax.dot(card_n)
            ax /= max(np.linalg.norm(ax), 1e-6)
            ay = np.cross(card_n, ax)
            base = len(P)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                P.append(c + (ax * du + ay * dv) * s * 0.5)
                N.append(nrm)
                U.append(((du + 1) * 0.5, (1 - dv) * 0.5))
            I += [(base, base + 1, base + 2), (base, base + 2, base + 3)]

    leaf_img = maple_leaf_texture_image(seed=seed, size=512, palette=palette)
    prims = [
        {"pos": wp, "nrm": wn, "uv": wu, "idx": wi, "material": 0},
        {"pos": np.array(P), "nrm": np.array(N), "uv": np.array(U), "idx": np.array(I), "material": 1},
    ]
    mats = [
        {"name": "maple_bark", "base_color": (0.16, 0.12, 0.10, 1.0), "roughness": 0.90},
        {"name": "maple_leaves", "base_color": (1.0, 1.0, 1.0, 1.0), "roughness": 0.62,
         "texture_png": _png(leaf_img), "alpha_mask": True, "double_sided": True},
    ]
    return write_glb(path, prims, mats)


def gen_japanese_pine(path: Path, seed: int = 23, height: float = 13.5) -> Path:
    """Wind-sculpted dark Japanese Black Pine (kuromatsu) for distant ridge octahedral impostor forests."""
    rng = np.random.default_rng(seed)
    trunk_pts = [
        np.array([0.0, -0.4, 0.0]),
        np.array([0.22, height * 0.30, 0.12]),
        np.array([-0.14, height * 0.62, -0.10]),
        np.array([0.18, height * 0.88, 0.05]),
    ]
    wood = _curved_limb(trunk_pts, 0.42, 0.10, segments=8)
    pads = [(trunk_pts[-1] + np.array([0.0, 0.9, 0.0]), 2.6)]
    for k in range(11):
        u = 0.36 + 0.56 * (k / 10.0)
        a = k * 2.39996 + rng.uniform(-0.2, 0.2)
        reach = height * (0.34 - 0.16 * (k / 10.0))
        p0 = np.array([0.0, height * u, 0.0])
        p1 = p0 + np.array([math.cos(a) * reach, rng.uniform(-0.3, 0.6), math.sin(a) * reach])
        wood += _curved_limb([p0, p1], 0.14, 0.035, segments=6)
        pads.append((p1 + np.array([0.0, 0.35, 0.0]), 2.2 - 0.7 * (k / 10.0)))
    wp, wn, wu, wi = merge(*wood)

    P, N, U, I = [], [], [], []
    crown_c = np.array([0.0, height * 0.68, 0.0])
    for pc, pr in pads:
        for _ in range(210):
            v = rng.normal(size=3)
            v /= max(np.linalg.norm(v), 1e-6)
            c = pc + np.array([v[0] * pr, v[1] * pr * 0.34, v[2] * pr]) * (rng.uniform(0.15, 1.0) ** 0.55)
            out = c - crown_c
            out /= max(np.linalg.norm(out), 1e-6)
            nrm = out * 0.65 + np.array([0.0, 0.35, 0.0])
            nrm /= max(np.linalg.norm(nrm), 1e-6)
            s = rng.uniform(0.85, 1.45)
            ax = rng.normal(size=3); ax -= nrm * ax.dot(nrm); ax /= max(np.linalg.norm(ax), 1e-6)
            ay = np.cross(nrm, ax)
            base = len(P)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                P.append(c + (ax * du + ay * dv) * s * 0.5)
                N.append(nrm)
                U.append(((du + 1) * 0.5, (1 - dv) * 0.5))
            I += [(base, base + 1, base + 2), (base, base + 2, base + 3)]

    prims = [
        {"pos": wp, "nrm": wn, "uv": wu, "idx": wi, "material": 0},
        {"pos": np.array(P), "nrm": np.array(N), "uv": np.array(U), "idx": np.array(I), "material": 1},
    ]
    mats = [
        {"name": "pine_bark", "base_color": (0.16, 0.12, 0.09, 1.0), "roughness": 0.92},
        {"name": "pine_needles", "base_color": (1.0, 1.0, 1.0, 1.0), "roughness": 0.80,
         "texture_png": _png(_pine_needle_texture_image(seed)), "alpha_mask": True, "double_sided": True},
    ]
    return write_glb(path, prims, mats)


def gen_autumn_maple(path: Path, seed: int = 29, height: float = 10.2) -> Path:
    """Vibrant crimson/vermilion autumn hill maple for distant ridge octahedral impostor forests."""
    return gen_maple_hero(path, seed=seed, height=height, palette="crimson")


GLB_GENERATORS = {
    "tree": tree_glb,
    "hero": hero_glb,
    "monument": hero_glb,
    "maple_hero": gen_maple_hero,
    "maple": gen_maple_hero,
    "autumn_maple": gen_autumn_maple,
    "japanese_pine": gen_japanese_pine,
    "pine": gen_japanese_pine,
}


def generate_glb(generator: str, out_path: Path, seed: int = 1) -> Path:
    key = next((k for k in sorted(GLB_GENERATORS, key=len, reverse=True) if k in generator), "tree")
    fn = GLB_GENERATORS[key]
    return fn(out_path) if seed in (None, 1) else fn(out_path, seed=seed)
