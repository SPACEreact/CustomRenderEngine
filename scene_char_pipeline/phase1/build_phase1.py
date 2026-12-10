"""Phase 1 assembly: align Flow passes to the scene, derive light maps, prop cutouts,
camera estimate, checkpoint manifest and contact sheet.

  python build_phase1.py PHASE1_DIR passes.json
passes.json maps pass name -> harvested file (scene, character, depth, normals, albedo,
lamp1, lamp2, lamp3, moon, idmatte, plate) plus gflow ids/prompts for the manifest.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(sys.argv[1])
SPEC = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
SRC = ROOT / "inputs"
PASSES, PROPS, MAPS = ROOT / "passes", ROOT / "props", ROOT / "lightmaps"
for d in (PASSES, PROPS, MAPS):
    d.mkdir(parents=True, exist_ok=True)

ID_COLORS = {  # prop -> RGB requested in the ID-matte prompt
    "low_table": (255, 0, 0), "tea_set": (255, 255, 0), "floor_cushion": (0, 255, 0),
    "sword_stand": (0, 0, 255), "glass_lantern_case": (255, 0, 255), "andon_lamp_left": (0, 255, 255),
    "hanging_lamp": (255, 128, 0), "shelf_lamp_right": (255, 255, 255),
}


def load(name, mode="RGB"):
    return Image.open(SRC / SPEC["files"][name]).convert(mode)


scene = load("scene")
W, H = scene.size
scene_np = np.asarray(scene).astype(np.float32) / 255.0
scene.save(PASSES / "scene.png")
load("character").save(PASSES / "character.png")
out_files = {"scene": "passes/scene.png", "character": "passes/character.png"}


def aligned(name, mode="RGB", resample=Image.LANCZOS):
    im = load(name, mode)
    src_size = im.size
    if im.size != (W, H):
        im = im.resize((W, H), resample)
    im.save(PASSES / f"{name}.png")
    out_files[name] = f"passes/{name}.png"
    return im, src_size


notes = {}

# ---- depth: grayscale near=white -> relative inverse depth -> metric (assumed range)
depth_im, notes["depth_src_size"] = aligned("depth", "L")
d = np.asarray(depth_im).astype(np.float32) / 255.0
d = cv2.bilateralFilter(d, 7, 0.05, 5)
sky = d < 0.03
NEAR_M, FAR_M = 0.9, 14.0  # assumption: bottom-edge floor ~0.9 m, back wall ~14 m
inv = 1 / FAR_M + d * (1 / NEAR_M - 1 / FAR_M)
metric = (1.0 / inv).astype(np.float32)
metric[sky] = np.inf
np.save(PASSES / "depth_metric_m.npy", metric)
cv2.imwrite(str(PASSES / "depth_16bit.png"), (np.clip(d, 0, 1) * 65535).astype(np.uint16))
out_files.update(depth_metric="passes/depth_metric_m.npy", depth_16bit="passes/depth_16bit.png")
notes["depth"] = dict(encoding="near=white relative inverse depth; metric = 1/(1/far + d*(1/near-1/far))",
                      near_m=NEAR_M, far_m=FAR_M, sky_pixels=int(sky.sum()),
                      glass_case="prompt asked for candle depth through the glass (glass transparent)")

# ---- normals: OpenGL RGB -> unit vectors
n_im, notes["normals_src_size"] = aligned("normals")
n = np.asarray(n_im).astype(np.float32) / 127.5 - 1.0
n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
np.save(PASSES / "normals_gl.npy", n.astype(np.float16))
out_files["normals_npy"] = "passes/normals_gl.npy"

# ---- intrinsic: albedo + per-light relit -> light maps = lit / albedo
alb_im, _ = aligned("albedo")
alb = np.asarray(alb_im).astype(np.float32) / 255.0
lit_sum = np.zeros_like(alb)
lm_stats = {}
for k in ("lamp1", "lamp2", "lamp3", "moon"):
    if k not in SPEC["files"]:
        continue
    lit_im, _ = aligned(k)
    lit = (np.asarray(lit_im).astype(np.float32) / 255.0) ** 2.2  # to linear
    lm = lit / np.maximum(alb ** 2.2, 0.02)
    lit_sum += lit
    np.save(MAPS / f"lightmap_{k}.npy", lm.astype(np.float16))
    prev = np.clip(lm / (1 + lm), 0, 1) ** (1 / 2.2)
    Image.fromarray((prev * 255).astype(np.uint8)).save(MAPS / f"lightmap_{k}_preview.png")
    out_files[f"lightmap_{k}"] = f"lightmaps/lightmap_{k}.npy"
    lm_stats[k] = dict(mean=float(lm.mean()), p99=float(np.percentile(lm, 99)))
recon = np.clip(lit_sum, 0, 1) ** (1 / 2.2)
Image.fromarray((recon * 255).astype(np.uint8)).save(MAPS / "sum_of_lights_preview.png")
notes["lightmaps"] = dict(formula="lightmap = linear(lit) / max(linear(albedo), 0.02)", stats=lm_stats,
                          recon_vs_scene_mae=float(np.abs(recon - scene_np).mean()))

# ---- ID matte -> per-prop alpha + RGBA cutouts
idm, _ = aligned("idmatte", "RGB", Image.NEAREST)
ida = np.asarray(idm).astype(np.int32)
names = list(ID_COLORS)
pal = np.array([ID_COLORS[k] for k in names] + [(0, 0, 0)], np.int32)
dist = ((ida[:, :, None, :] - pal[None, None]) ** 2).sum(-1)
lab = dist.argmin(-1)
ok = dist.min(-1) < 90 ** 2
props = {}
scene_rgba = np.dstack([np.asarray(scene), np.full((H, W), 255, np.uint8)])
for i, k in enumerate(names):
    m = ((lab == i) & ok).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if m.sum() < 150:
        props[k] = dict(found=False)
        continue
    alpha = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0)
    cv2.imwrite(str(PROPS / f"{k}_mask.png"), (alpha * 255).astype(np.uint8))
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cut = scene_rgba[y0:y1, x0:x1].copy()
    cut[:, :, 3] = (alpha[y0:y1, x0:x1] * 255).astype(np.uint8)
    Image.fromarray(cut).save(PROPS / f"{k}_cutout.png")
    zs = metric[ys, xs]
    zs = zs[np.isfinite(zs)]
    props[k] = dict(found=True, bbox_xyxy=[int(x0), int(y0), int(x1), int(y1)], pixels=int(m.sum()),
                    median_depth_m=float(np.median(zs)) if zs.size else None,
                    mask=f"props/{k}_mask.png", cutout=f"props/{k}_cutout.png")
plate_im, _ = aligned("plate")

# ---- camera: horizon from vanishing point of floor/ceiling lines; FOV prior from prompt (35 mm)
gray = cv2.cvtColor(np.asarray(scene), cv2.COLOR_RGB2GRAY)
edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
lines = cv2.HoughLinesP(edges, 1, np.pi / 360, 80, minLineLength=W // 12, maxLineGap=8)
A, b = [], []
for x1, y1, x2, y2 in (lines[:, 0] if lines is not None else []):
    ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180
    if 12 < ang < 78 or 102 < ang < 168:  # converging receding edges, not verticals/horizontals
        nx, ny = y2 - y1, x1 - x2
        L = math.hypot(nx, ny)
        A.append([nx / L, ny / L])
        b.append((nx * x1 + ny * y1) / L)
vp = None
if len(A) >= 6:
    A, b = np.array(A), np.array(b)
    vp = np.linalg.lstsq(A, b, rcond=None)[0]
    for _ in range(3):  # trim outliers
        r = np.abs(A @ vp - b)
        keep = r < max(np.percentile(r, 60), 3)
        vp = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
HFOV = 54.43  # 35 mm on 36 mm-wide sensor, as prompted
fx = (W / 2) / math.tan(math.radians(HFOV / 2))
cam = dict(width=W, height=H, hfov_deg=HFOV, vfov_deg=math.degrees(2 * math.atan((H / 2) / fx)), fx_px=fx,
           fy_px=fx, cx=W / 2, cy=H / 2,
           fov_source="prior: scene prompt asked for a 35 mm lens; Nano Banana is image-only and returns no numbers",
           vanishing_point_px=[float(vp[0]), float(vp[1])] if vp is not None else None,
           horizon_y_px=float(vp[1]) if vp is not None else None,
           pitch_deg=float(math.degrees(math.atan((H / 2 - vp[1]) / fx))) if vp is not None else None,
           lines_used=int(len(A)) if len(A) else 0, up_axis="+Y image up; camera looks -Z (OpenGL)")
(ROOT / "camera.json").write_text(json.dumps(cam, indent=2))
out_files["camera"] = "camera.json"

# ---- contact sheet (labels only in dark footer bars)
tiles = [("scene", PASSES / "scene.png"), ("character", PASSES / "character.png"),
         ("depth (near=white)", PASSES / "depth.png"), ("normals (OpenGL)", PASSES / "normals.png"),
         ("albedo (flat)", PASSES / "albedo.png"), ("plate (props removed)", PASSES / "plate.png")]
for k in ("lamp1", "lamp2", "lamp3", "moon"):
    if (MAPS / f"lightmap_{k}_preview.png").exists():
        tiles.append((f"relit {k}", PASSES / f"{k}.png"))
        tiles.append((f"lightmap {k}", MAPS / f"lightmap_{k}_preview.png"))
tiles += [("ID matte", PASSES / "idmatte.png"), ("sum of light maps", MAPS / "sum_of_lights_preview.png")]
TW, TH, FOOT, COLS = 480, 270, 26, 4
rows = math.ceil(len(tiles) / COLS)
sheet = Image.new("RGB", (COLS * TW, rows * (TH + FOOT)), (12, 12, 12))
draw = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("arial.ttf", 15)
except OSError:
    font = ImageFont.load_default()
for i, (label, p) in enumerate(tiles):
    im = Image.open(p).convert("RGB")
    im.thumbnail((TW, TH))
    x, y = (i % COLS) * TW, (i // COLS) * (TH + FOOT)
    sheet.paste(im, (x + (TW - im.width) // 2, y + (TH - im.height) // 2))
    draw.rectangle([x, y + TH, x + TW, y + TH + FOOT], fill=(0, 0, 0))
    draw.text((x + 8, y + TH + 5), label, fill=(230, 230, 230), font=font)
sheet.save(ROOT / "phase1_contact.png")

manifest = dict(phase=1, resolution=[W, H], files=out_files, props=props, camera=cam, notes=notes,
                gflow=SPEC.get("gflow", {}), prompts=SPEC.get("prompts", {}),
                contact_sheet="phase1_contact.png")
(ROOT / "phase1_checkpoint.json").write_text(json.dumps(manifest, indent=2, default=float))
print(json.dumps(dict(resolution=[W, H], props={k: v.get("found") for k, v in props.items()},
                      horizon_y=cam["horizon_y_px"], recon_mae=notes["lightmaps"]["recon_vs_scene_mae"]),
                 indent=1))

