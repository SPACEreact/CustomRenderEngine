"""Phase 2 step A: metric room + prop placement from single-view ground-plane geometry, shell.glb.

Why not the Phase 1 depth map: Nano Banana's "depth" is ordinal (it falls almost linearly with
screen row on the floor), so it cannot give metres. With a level camera, a known horizon row and an
eye height, every floor-contact pixel has an exact position:
    z = h * f / (v - v_h),  x = (u - cx) * h / (v - v_h)
Eye height h is solved from prop size priors (cushion, low table width); f is the 35 mm prior.

World frame (Blender/Sculta): X right, Y forward, Z up, floor Z=0, camera at (0, 0, h) looking +Y.
  python build_shell.py PHASE1_DIR PHASE2_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

P1, P2 = Path(sys.argv[1]), Path(sys.argv[2])
P2.mkdir(parents=True, exist_ok=True)
cam = json.loads((P1 / "camera.json").read_text())
ck = json.loads((P1 / "phase1_checkpoint.json").read_text())
W, H, f, cx, cy = cam["width"], cam["height"], cam["fx_px"], cam["cx"], cam["cy"]
vh = cam["horizon_y_px"]
bb = {k: v["bbox_xyxy"] for k, v in ck["props"].items() if v.get("found")}

# ---- eye height from size priors of floor props (metres): width = px_w * h / (v_base - vh)
PRIOR_W = {"floor_cushion": 0.60, "low_table": 0.85}
h_est = {k: PRIOR_W[k] * (bb[k][3] - vh) / (bb[k][2] - bb[k][0]) for k in PRIOR_W if k in bb}
EYE_H = float(np.mean(list(h_est.values())))


def floor_point(u, v):
    z = EYE_H * f / max(v - vh, 1e-3)
    return np.array([(u - cx) * z / f, z, 0.0])  # world: x, y(forward), z=0


def size_at(z, px):
    return px * z / f


# ---- room box from image landmarks (rows/cols read off the scene; see notes)
V_BACK_FLOOR = 462      # back wall meets floor
V_BACK_TOP = 80         # back wall top beam
U_BACK_L, U_BACK_R = 430, 975   # back wall span between the side pillars at floor row
y_back = EYE_H * f / (V_BACK_FLOOR - vh)
x_l = (U_BACK_L - cx) * y_back / f
x_r = (U_BACK_R - cx) * y_back / f
ceil_h = EYE_H + (vh - V_BACK_TOP) * y_back / f
y_near = 0.3  # shell starts just in front of the camera
room = dict(eye_height_m=EYE_H, back_wall_y=y_back, left_wall_x=x_l, right_wall_x=x_r, ceiling_z=ceil_h,
            hfov_deg=cam["hfov_deg"], f_px=f, horizon_y_px=vh, eye_height_from=h_est)


def project(Pw):
    """world -> pixel (level camera at (0,0,h) looking +Y)."""
    x, y, z = Pw[:, 0], np.maximum(Pw[:, 1], 1e-3), Pw[:, 2] - EYE_H
    return np.stack([cx + f * x / y, vh - f * z / y], 1)


def grid_plane(origin, ax_u, ax_v, nu, nv):
    s, t = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    P = origin + s.reshape(-1, 1) * ax_u + t.reshape(-1, 1) * ax_v
    idx = np.arange(nu * nv).reshape(nv, nu)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return P, np.vstack([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])


planes = {
    "floor": grid_plane(np.array([x_l, y_near, 0]), np.array([x_r - x_l, 0, 0]), np.array([0, y_back - y_near, 0]), 24, 48),
    "back_wall": grid_plane(np.array([x_l, y_back, 0]), np.array([x_r - x_l, 0, 0]), np.array([0, 0, ceil_h]), 24, 16),
    "left_wall": grid_plane(np.array([x_l, y_near, 0]), np.array([0, y_back - y_near, 0]), np.array([0, 0, ceil_h]), 48, 16),
    "right_wall": grid_plane(np.array([x_r, y_near, 0]), np.array([0, y_back - y_near, 0]), np.array([0, 0, ceil_h]), 48, 16),
    "ceiling": grid_plane(np.array([x_l, y_near, ceil_h]), np.array([x_r - x_l, 0, 0]), np.array([0, y_back - y_near, 0]), 24, 48),
}
plate = Image.open(P1 / "passes/plate.png").convert("RGB")
tex = plate.resize((1024, 572), Image.LANCZOS)
tex.save(P2 / "shell_plate_1k.png")
Image.open(P1 / "passes/albedo.png").convert("RGB").resize((1024, 572), Image.LANCZOS).save(P2 / "shell_albedo_1k.png")
parts, stats = [], {}
for name, (P, F) in planes.items():
    px = project(P)
    uv = np.stack([px[:, 0] / (W - 1), 1 - px[:, 1] / (H - 1)], 1)
    inside = (px[:, 0] > -W * 0.5) & (px[:, 0] < W * 1.5) & (px[:, 1] > -H * 0.5) & (px[:, 1] < H * 1.5)
    keep = inside[F].all(1)
    m = trimesh.Trimesh(P, F[keep], process=False)
    m.visual = trimesh.visual.TextureVisuals(
        uv=np.clip(uv, 0, 1), material=trimesh.visual.material.PBRMaterial(
            name=f"shell_{name}", baseColorTexture=tex, roughnessFactor=0.85, metallicFactor=0.0, doubleSided=True))
    m.remove_unreferenced_vertices()
    parts.append((name, m))
    stats[name] = dict(tris=int(len(m.faces)))
scene = trimesh.Scene()
for name, m in parts:
    scene.add_geometry(m, geom_name=f"shell_{name}", node_name=f"shell_{name}")
scene.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # Z-up -> glTF Y-up
scene.export(P2 / "shell.glb")

# ---- props: placement + size in metres
ref_z = {}
props = {}
for k, (x0, y0, x1, y1) in bb.items():
    uc = (x0 + x1) / 2
    if k in ("tea_set",):
        continue
    if k == "hanging_lamp":
        base = floor_point(uc, bb["glass_lantern_case"][3])  # hangs above the case row
        z = base[1]
        bottom = EYE_H + (vh - y1) * z / f
        top = EYE_H + (vh - y0) * z / f
        props[k] = dict(center=[base[0], z], base_z=bottom, width=size_at(z, x1 - x0), height=top - bottom,
                        placement="assumed same depth as lantern case row")
        continue
    if k == "shelf_lamp_right":
        z = x_r * f / max(uc - cx, 1)  # sits against the right wall
        base_z = EYE_H + (vh - y1) * z / f
        props[k] = dict(center=[x_r - 0.25, z], base_z=base_z, width=size_at(z, x1 - x0),
                        height=size_at(z, y1 - y0), placement="on right-wall shelf")
        continue
    p = floor_point(uc, y1)
    props[k] = dict(center=[p[0], p[1]], base_z=0.0, width=size_at(p[1], x1 - x0), height=size_at(p[1], y1 - y0),
                    placement="floor contact at bbox bottom row")
t = props["low_table"]
x0, y0, x1, y1 = bb["tea_set"]
z_t = t["center"][1]
props["tea_set"] = dict(center=[(((x0 + x1) / 2) - cx) * z_t / f, z_t], base_z=t["height"] * 0.92,
                        width=size_at(z_t, x1 - x0), height=size_at(z_t, y1 - y0) * 0.9, placement="on table top")
for k, p in props.items():
    p.update({kk: round(float(vv), 3) for kk, vv in p.items() if isinstance(vv, (float, np.floating))})
    p["center"] = [round(float(c), 3) for c in p["center"]]

out = dict(method="single-view ground-plane geometry (level camera, horizon row, eye height from prop size priors)",
           room={k: (round(v, 3) if isinstance(v, float) else v) for k, v in room.items()},
           shell=dict(file="shell.glb", parts=stats, texture="shell_plate_1k.png (camera-projected UVs)",
                      albedo_texture="shell_albedo_1k.png"),
           props=props,
           camera_world=dict(position=[0, 0, EYE_H], forward=[0, 1, 0], up=[0, 0, 1], hfov_deg=cam["hfov_deg"],
                             f_px=f, cx=cx, horizon_y_px=vh, width=W, height=H))
(P2 / "measure.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(dict(eye_h=round(EYE_H, 3), from_=h_est, room={k: round(v, 2) for k, v in room.items()
                      if isinstance(v, float)}, props={k: [p["center"], p["width"], p["height"], p["base_z"]]
                                                       for k, p in props.items()}), indent=1, default=float))
