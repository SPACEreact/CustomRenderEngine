"""Phase 2 finish: bake Flow albedo sheets onto prop UVs, derive normal/ORM, KTX2 copies,
place props in the room, render from the original camera, checkpoint + contact sheet.

  python finish_phase2.py PHASE1_DIR PHASE2_DIR paint_map.json
paint_map.json: {"<prop>": "<harvested albedo sheet path>", ...}
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

P1, P2 = Path(sys.argv[1]), Path(sys.argv[2])
PAINT = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8-sig"))
CRE = Path(__file__).resolve().parents[2]  # CustomRenderEngine/ (scene_char_pipeline/phase2/this.py)
ENGINE = CRE / "engine_core/build/engine_core.exe"
PROPS_DIR, TEXD = P2 / "props", P2 / "props/textures"
NAMES = ["low_table", "floor_cushion", "tea_set", "sword_stand", "glass_lantern_case", "andon_lamp_left",
         "hanging_lamp", "shelf_lamp_right"]
OFFSET = {n: i * 2.0 for i, n in enumerate(NAMES)}  # x offsets used in props_set.glb
MATS = {  # roughness, metallic
    "low_table": (0.35, 0.0), "floor_cushion": (0.9, 0.0), "tea_set": (0.3, 0.0), "sword_stand": (0.45, 0.0),
    "glass_lantern_case": (0.55, 0.0), "andon_lamp_left": (0.8, 0.0), "hanging_lamp": (0.5, 0.6),
    "shelf_lamp_right": (0.35, 0.7)}
LIGHT_PROPS = {"andon_lamp_left", "floor_cushion", "shelf_lamp_right", "hanging_lamp"}  # pale paint near bg grey
YAW_DEG = {}  # sword_stand +/-30 deg tested: IoU 0.26/0.37 vs 0.39 at 0
meas = json.loads((P2 / "measure.json").read_text())
YUP2Z = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])  # glTF Y-up -> working Z-up
Z2YUP = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])

# ---- 1. bake: stage paint dir and run the repo's multiview pipeline (DirectoryPainter)
paint_dir = PROPS_DIR / "paint"


def fg_bbox(cell, bg):
    d = np.abs(cell.astype(np.int16) - np.asarray(bg, np.int16)).max(2) > 18
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(d)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) > 50 else None


def align_sheet(paint_img, clay_path, light=False):
    """Flow returns a 4:3 sheet with objects shifted a little: per cell, map the painted silhouette bbox onto
    the clay silhouette bbox (scale + translate) so the projection lands on the mesh."""
    clay = np.asarray(Image.open(clay_path).convert("RGB"))
    H_, W_ = clay.shape[:2]
    paint = np.asarray(paint_img.convert("RGB").resize((W_, H_), Image.LANCZOS))
    out, stats = paint.copy(), []
    cw_, ch_ = W_ // 3, H_ // 2
    for r in range(2):
        for c in range(3):
            sl = (slice(r * ch_ + 6, (r + 1) * ch_ - 6), slice(c * cw_ + 6, (c + 1) * cw_ - 6))
            pc, cc = paint[sl], clay[sl]
            pb = fg_bbox(pc, np.median(np.concatenate([pc[:8].reshape(-1, 3), pc[-8:].reshape(-1, 3)]), 0))
            cb = fg_bbox(cc, np.median(cc[-8:].reshape(-1, 3), 0))
            if pb is None or cb is None:
                stats.append(None); continue
            sx, sy = (cb[2] - cb[0]) / max(pb[2] - pb[0], 1), (cb[3] - cb[1]) / max(pb[3] - pb[1], 1)
            M = np.float32([[sx, 0, cb[0] - pb[0] * sx], [0, sy, cb[1] - pb[1] * sy]])
            bgc = np.median(np.concatenate([pc[:8].reshape(-1, 3), pc[-8:].reshape(-1, 3)]), 0)
            wc = cv2.warpAffine(pc, M, (pc.shape[1], pc.shape[0]), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(v) for v in bgc))
            # background must never reach the mesh: push nearest painted object colour into every bg pixel
            # background = near-bg colour AND connected to the cell border (keeps cream paper / glass inside)
            near = (np.abs(wc.astype(np.int16) - bgc.astype(np.int16)).max(2) <= 30).astype(np.uint8)
            nlab, lab = cv2.connectedComponents(near, connectivity=4)
            edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            bgm = np.isin(lab, edge[edge > 0]) if light else near.astype(bool)
            fg = cv2.erode((~bgm).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if fg.sum() > 50:
                from scipy.ndimage import distance_transform_edt
                _, (iy, ix) = distance_transform_edt(~fg, return_indices=True)
                wc = wc[iy, ix]
            out[sl] = wc
            stats.append([round(sx, 3), round(sy, 3)])
    return Image.fromarray(out), stats


align_stats = {}
for n, src in PAINT.items():
    (paint_dir / n).mkdir(parents=True, exist_ok=True)
    clay_p = next((PROPS_DIR / "mvt").glob(f"*_{n}_*")) / "clay_sheet.png"
    img, align_stats[n] = align_sheet(Image.open(src), clay_p, light=n in LIGHT_PROPS)
    img.save(paint_dir / n / "albedo_sheet.png")
dbg = PROPS_DIR / "mvt_baked"
subprocess.run([sys.executable, str(CRE / "multiview_texturing/main.py"), "--mode", "set",
                "--input", str(PROPS_DIR / "props_set.glb"), "--paint-dir", str(paint_dir),
                "--out", str(PROPS_DIR / "props_baked.glb"), "--debug-dir", str(dbg),
                "--tex-size", "1024", "--minor-tex-size", "1024", "--no-closeup"], check=True, cwd=str(CRE))

# ---- 2. derived maps: normal from albedo detail, ORM from material + detail
def derive(n, alb):
    a = np.asarray(alb.convert("RGB")).astype(np.float32) / 255
    lum = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    hp = lum - cv2.GaussianBlur(lum, (0, 0), 6)
    gx, gy = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)
    s = 2.5
    nm = np.dstack([-gx * s, gy * s, np.ones_like(lum)])
    nm /= np.linalg.norm(nm, axis=2, keepdims=True)
    normal = Image.fromarray(((nm * 0.5 + 0.5) * 255).astype(np.uint8))
    r0, m0 = MATS[n]
    rough = np.clip(r0 + (0.5 - lum) * 0.15 + np.abs(hp) * 0.8, 0.04, 1)
    orm = np.dstack([np.ones_like(lum), rough, np.full_like(lum, m0)])
    return normal, Image.fromarray((orm * 255).astype(np.uint8))


scene_in = trimesh.load(PROPS_DIR / "props_baked.glb", force="scene")
geoms = {}
for node in scene_in.graph.nodes_geometry:
    T, gname = scene_in.graph[node]
    g = scene_in.geometry[gname].copy()
    g.apply_transform(T)
    g.apply_transform(YUP2Z)
    key = next((n for n in NAMES if n in node or n in gname), None)
    if key:
        geoms[key] = g
tex_info, ktx = {}, {}
for n in NAMES:
    d = next(dbg.glob(f"*_{n}_*"), None)
    alb = Image.open(d / "albedo.png").convert("RGB")
    if max(alb.size) > 1024:
        alb = alb.resize((1024, 1024), Image.LANCZOS)
    normal, orm = derive(n, alb)
    out = TEXD / n
    out.mkdir(parents=True, exist_ok=True)
    alb.save(out / "albedo.png"); normal.save(out / "normal.png"); orm.save(out / "orm.png")
    tex_info[n] = {k: f"props/textures/{n}/{k}.png" for k in ("albedo", "normal", "orm")}
    if ENGINE.exists():  # BC7 KTX2 copies (engine encoder, <=1K)
        for k, srgb, sw in (("albedo", True, ""), ("normal", False, "normal"), ("orm", False, "")):
            dst = out / f"{k}.ktx2"
            cmd = [str(ENGINE), "--encode-texture", str(out / f"{k}.png"), str(dst),
                   "--srgb" if srgb else "--linear", "--max", "1024"] + (["--swizzle", sw] if sw else [])
            r = subprocess.run(cmd, capture_output=True, text=True)
            ktx[f"{n}/{k}"] = "ok" if r.returncode == 0 and dst.exists() else f"failed rc={r.returncode}"

# ---- 3. per-prop textured GLB (origin at base centre) + placed scene GLB
placed, fitted = {}, {}
_cw = meas["camera_world"]
cx, f_, vh_, EYE_ = _cw["cx"], _cw["f_px"], _cw["horizon_y_px"], _cw["position"][2]
scene_out = trimesh.load(P2 / "shell.glb", force="scene")
for n, g in geoms.items():
    g = g.copy()
    g.apply_translation([-OFFSET[n], 0, 0])
    if n in YAW_DEG:  # turn to the angle seen in the Phase 1 plate
        g.apply_transform(trimesh.transformations.rotation_matrix(np.radians(YAW_DEG[n]), [0, 0, 1]))
    r0, m0 = MATS[n]
    t = TEXD / n
    g.visual = trimesh.visual.TextureVisuals(uv=g.visual.uv, material=trimesh.visual.material.PBRMaterial(
        name=n, baseColorTexture=Image.open(t / "albedo.png"), normalTexture=Image.open(t / "normal.png"),
        metallicRoughnessTexture=Image.open(t / "orm.png"), roughnessFactor=1.0, metallicFactor=1.0))
    g.copy().apply_transform(Z2YUP).export(PROPS_DIR / f"{n}_textured.glb")
    p = meas["props"][n]
    # fit to the Phase 1 mask: uniform scale (width), x from column centre, depth from bottom row
    mk = cv2.imread(str(P1 / f"props/{n}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    ys_, xs_ = np.nonzero(mk)
    tu0, tu1, tv1 = xs_.min(), xs_.max(), ys_.max()
    x, y, zb, s = p["center"][0], p["center"][1], p["base_z"], 1.0
    for _ in range(6):
        gp = g.copy(); gp.apply_scale(s); gp.apply_translation([x, y, zb])
        V = np.asarray(gp.vertices)
        u = cx + f_ * V[:, 0] / V[:, 1]; v = vh_ - f_ * (V[:, 2] - EYE_) / V[:, 1]
        s = float(np.clip(s * (tu1 - tu0) / max(u.max() - u.min(), 1), 0.6, 1.6))
        if abs(v.max() - vh_) > 3 and abs(tv1 - vh_) > 3:
            y *= (v.max() - vh_) / (tv1 - vh_)
        x += ((tu0 + tu1) / 2 - (u.min() + u.max()) / 2) * y / f_
    gp = g.copy(); gp.apply_scale(s); gp.apply_translation([x, y, zb])
    fitted[n] = dict(center=[round(x, 3), round(y, 3)], base_z=zb, scale=round(s, 3),
                     size_m=[round(float(e), 3) for e in gp.extents])
    placed[n] = gp
    scene_out.add_geometry(gp.copy().apply_transform(Z2YUP), geom_name=n, node_name=n)
glass = trimesh.load(PROPS_DIR / "case_glass.glb", force="mesh"); glass.apply_transform(YUP2Z)
pc = meas["props"]["glass_lantern_case"]
glass.apply_scale(fitted["glass_lantern_case"]["scale"])
glass.apply_translation([*fitted["glass_lantern_case"]["center"], 0])
glass.visual = trimesh.visual.ColorVisuals(glass, face_colors=[200, 220, 230, 60])
scene_out.add_geometry(glass.apply_transform(Z2YUP), geom_name="case_glass", node_name="case_glass")
scene_out.export(P2 / "scene_phase2.glb")

# ---- 4. software render from the original camera (z-buffer, textured, simple lambert)
cw = meas["camera_world"]
W, H, f, cx, vh, EYE = cw["width"], cw["height"], cw["f_px"], cw["cx"], cw["horizon_y_px"], cw["position"][2]


def proj(V, cam):
    if cam is None:
        x, y, z = V[:, 0], V[:, 1], V[:, 2] - EYE
        return np.stack([cx + f * x / y, vh - f * z / y], 1), y
    Rm, pos, ff, w, h = cam
    c = (V - pos) @ Rm.T  # rows: right, forward, up
    return np.stack([w / 2 + ff * c[:, 0] / c[:, 1], h / 2 - ff * c[:, 2] / c[:, 1]], 1), c[:, 1]


def raster(meshes, bg, cam=None, light=np.array([0.3, -0.5, 0.8])):
    img = np.asarray(bg).astype(np.float32).copy() / 255
    h, w = img.shape[:2]
    zb = np.full((h, w), np.inf, np.float32)
    L = light / np.linalg.norm(light)
    for m in meshes:
        V, F = np.asarray(m.vertices), np.asarray(m.faces)
        uv = np.asarray(m.visual.uv) if hasattr(m.visual, "uv") and m.visual.uv is not None else None
        tex = None
        if uv is not None and getattr(m.visual.material, "baseColorTexture", None) is not None:
            tex = np.asarray(m.visual.material.baseColorTexture.convert("RGB")).astype(np.float32) / 255
        P, D = proj(V, cam)
        shade = 0.35 + 0.65 * np.clip(m.face_normals @ L, 0, 1)
        for fi, (a, b, c) in enumerate(F):
            if min(D[a], D[b], D[c]) <= 0.05:
                continue
            pa, pb, pc_ = P[a], P[b], P[c]
            x0, x1 = int(max(0, math.floor(min(pa[0], pb[0], pc_[0])))), int(min(w - 1, math.ceil(max(pa[0], pb[0], pc_[0]))))
            y0, y1 = int(max(0, math.floor(min(pa[1], pb[1], pc_[1])))), int(min(h - 1, math.ceil(max(pa[1], pb[1], pc_[1]))))
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            den = (pb[1] - pc_[1]) * (pa[0] - pc_[0]) + (pc_[0] - pb[0]) * (pa[1] - pc_[1])
            if abs(den) < 1e-9:
                continue
            w0 = ((pb[1] - pc_[1]) * (xs - pc_[0]) + (pc_[0] - pb[0]) * (ys - pc_[1])) / den
            w1 = ((pc_[1] - pa[1]) * (xs - pc_[0]) + (pa[0] - pc_[0]) * (ys - pc_[1])) / den
            w2 = 1 - w0 - w1
            ins = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not ins.any():
                continue
            iz = w0 / D[a] + w1 / D[b] + w2 / D[c]
            depth = 1 / np.maximum(iz, 1e-6)
            yy, xx = np.nonzero(ins)
            gy, gx = yy + y0, xx + x0
            dz = depth[yy, xx]
            closer = dz < zb[gy, gx]
            if not closer.any():
                continue
            gy, gx, yy, xx, dz = gy[closer], gx[closer], yy[closer], xx[closer], dz[closer]
            zb[gy, gx] = dz
            if tex is not None:
                pw = np.stack([w0[yy, xx] / D[a], w1[yy, xx] / D[b], w2[yy, xx] / D[c]], 1) * dz[:, None]
                t = pw @ uv[[a, b, c]]
                th, tw = tex.shape[:2]
                col = tex[np.clip(((1 - t[:, 1] % 1) * (th - 1)).astype(int), 0, th - 1),
                          np.clip(((t[:, 0] % 1) * (tw - 1)).astype(int), 0, tw - 1)]
            else:
                col = np.array([0.75, 0.82, 0.88])
            img[gy, gx] = col * shade[fi]
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)), zb


plate = Image.open(P1 / "passes/plate.png").convert("RGB")
scene_img = Image.open(P1 / "passes/scene.png").convert("RGB")
render, _ = raster(list(placed.values()), plate)
render.save(P2 / "render_camera.png")
overlay = Image.blend(scene_img, render, 0.5)
overlay.save(P2 / "render_overlay.png")
# silhouette agreement vs Phase 1 masks
iou = {}
for n, m in placed.items():
    blank = Image.new("RGB", (W, H), (0, 0, 0))
    _, zb = raster([m], blank)
    pred = np.isfinite(zb)
    gt = cv2.imread(str(P1 / f"props/{n}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    iou[n] = round(float((pred & gt).sum() / max((pred | gt).sum(), 1)), 3)

# per-prop turntable stills
turn = {}
for n, g in placed.items():
    c = g.bounds.mean(0)
    rad = float(np.linalg.norm(g.extents)) * 1.3
    pos = c + np.array([rad * 0.7, -rad * 0.7, rad * 0.55])
    fwd = (c - pos) / np.linalg.norm(c - pos)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    img, _ = raster([g], Image.new("RGB", (480, 480), (36, 36, 40)), cam=(np.stack([right, fwd, up]), pos, 520, 480, 480))
    img.save(PROPS_DIR / f"{n}_textured_iso.png")
    turn[n] = f"props/{n}_textured_iso.png"

# ---- 5. contact sheet (captions only in dark footer bars)
tiles = [("scene (Phase 1)", P1 / "passes/scene.png"), ("render: shell + props, original camera", P2 / "render_camera.png"),
         ("overlay 50/50 vs scene", P2 / "render_overlay.png"), ("clean plate (shell texture)", P1 / "passes/plate.png")]
tiles += [(f"{n}", P2 / turn[n]) for n in NAMES if n in turn]
TW, TH, FOOT, COLS = 480, 270, 26, 4
rows = math.ceil(len(tiles) / COLS)
sheet = Image.new("RGB", (COLS * TW, rows * (TH + FOOT)), (12, 12, 12))
dr = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("arial.ttf", 15)
except OSError:
    font = ImageFont.load_default()
for i, (label, p) in enumerate(tiles):
    im = Image.open(p).convert("RGB"); im.thumbnail((TW, TH))
    x, y = (i % COLS) * TW, (i // COLS) * (TH + FOOT)
    sheet.paste(im, (x + (TW - im.width) // 2, y + (TH - im.height) // 2))
    dr.rectangle([x, y + TH, x + TW, y + TH + FOOT], fill=(0, 0, 0))
    extra = f"  IoU {iou[label]}" if label in iou else ""
    dr.text((x + 8, y + TH + 5), label + extra, fill=(230, 230, 230), font=font)
sheet.save(P2 / "phase2_contact.png")

ck = dict(phase=2, method=meas["method"], room=meas["room"], camera_world=cw,
          shell=meas["shell"], scene_glb="scene_phase2.glb",
          props={n: dict(sculta_glb=f"props/{n}.glb", textured_glb=f"props/{n}_textured.glb",
                         clay_quad=f"props/{n}_clay.png", placement_prior=meas["props"][n],
                         placement_fitted=fitted.get(n), textures=tex_info.get(n),
                         tris=int(len(placed[n].faces)), silhouette_iou_vs_phase1=iou.get(n),
                         roughness_metallic=MATS[n], flow_albedo_sheet=str(PAINT.get(n, "")),
                         sheet_align_scale_per_view=align_stats.get(n))
                 for n in NAMES if n in placed},
          ktx2=ktx or "engine_core.exe not found: no KTX2 copies",
          textures_note="albedo from Flow (Nano Banana, 1K, multi-view sheet baked by multiview_texturing/uv_baker); "
                        "normal + ORM derived locally from albedo detail and per-material roughness/metallic",
          renders=dict(camera="render_camera.png", overlay="render_overlay.png"), contact_sheet="phase2_contact.png")
(P2 / "phase2_checkpoint.json").write_text(json.dumps(ck, indent=2, default=float))
print(json.dumps(dict(iou=iou, ktx2_ok=sum(v == "ok" for v in ktx.values()) if ktx else 0, ktx_total=len(ktx)), indent=1))
