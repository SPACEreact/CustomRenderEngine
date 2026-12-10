"""Reduced Phase 4 + 5 (no rigged character, no Clay Graph).

Phase 4: character 2.5D card (1K cutout) placed in the Phase 2 room -> stage.glb + stage.usda.
Phase 5: self-contained three.js WebGPU viewer lit from the Phase 1 light maps, with debug modes.

  python build_stage.py            (paths come from scene_char_pipeline.config)
"""
import base64
import io
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scene_char_pipeline import config  # noqa: E402

P1, P2, P3 = config.phase_dir(1), config.phase_dir(2), config.phase_dir(3)
P4, P5 = config.phase_dir(4), config.phase_dir(5)
P4.mkdir(parents=True, exist_ok=True)
P5.mkdir(parents=True, exist_ok=True)

CHECK2 = json.loads((P2 / "phase2_checkpoint.json").read_text(encoding="utf-8-sig"))
ROOM, CAM, PROPS = CHECK2["room"], CHECK2["camera_world"], CHECK2["props"]
CHAR_H = json.loads((P3 / "inputs" / "scale.json").read_text(encoding="utf-8-sig")).get("char_height_m", 1.72)
CARD_XY = (0.55, 8.0)          # world Z-up floor position: free floor between cushion and sword stand
FPS = 24


def card_animation():
    """Keyframed transforms for the 2.5D card (offsets in glTF Y-up metres, roll in degrees about the feet).

    idle: frames 0-47 (2 s loop): breathing bob + slight sway.
    walk: frames 48-239 (8 s loop): walk 1.3 m to the left and back with step bob and lean.
    """
    keys = []
    for f in range(48):
        t = f / 48 * 2 * math.pi
        keys.append(dict(frame=f, clip="idle", dx=0.0, dy=0.006 * (1 - math.cos(t)) / 2, dz=0.0,
                         roll=0.8 * math.sin(t)))
    n = 192
    for i in range(n):
        u = i / n
        pos = -1.3 * (0.5 - 0.5 * math.cos(2 * math.pi * u))        # out and back, eased at the ends
        speed = abs(math.sin(2 * math.pi * u))
        step = i / FPS * 2 * math.pi * 1.8                            # ~1.8 steps per second
        keys.append(dict(frame=48 + i, clip="walk", dx=pos, dy=0.03 * speed * abs(math.sin(step)), dz=0.0,
                         roll=2.5 * speed * math.sin(step) * (1 if math.sin(2 * math.pi * u) >= 0 else -1)))
    return keys


def z2y(p):
    """World Z-up (x, y, z) -> glTF Y-up (x, z, -y)."""
    x, y, z = p
    return [float(x), float(z), float(-y)]


# ---------------------------------------------------------------- character cutout
def cutout(src: Path, dst: Path) -> Image.Image:
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    border = np.concatenate([bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]])
    bg = np.median(border, axis=0)
    diff = np.abs(bgr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    near_bg = (diff <= 26).astype(np.uint8)
    n, lab = cv2.connectedComponents(near_bg, connectivity=4)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bgmask = np.isin(lab, list(edge))
    fg = (~bgmask).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = (lab == keep).astype(np.uint8)
    alpha = cv2.GaussianBlur(fg.astype(np.float32), (3, 3), 0)
    ys, xs = np.nonzero(fg)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgba = np.dstack([cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (alpha * 255).astype(np.uint8)])[y0:y1, x0:x1]
    im = Image.fromarray(rgba, "RGBA")
    if im.height > config.IMAGE_SIZE:                       # 1K rule: downscale only
        im = im.resize((round(im.width * config.IMAGE_SIZE / im.height), config.IMAGE_SIZE), Image.LANCZOS)
    im.save(dst)
    return im


def card_mesh(im: Image.Image) -> trimesh.Trimesh:
    hgt = CHAR_H
    wid = hgt * im.width / im.height
    x, y = CARD_XY
    # quad facing the camera (camera at world origin looking +Y), base on the floor
    v = [z2y((x - wid / 2, y, 0)), z2y((x + wid / 2, y, 0)), z2y((x + wid / 2, y, hgt)), z2y((x - wid / 2, y, hgt))]
    m = trimesh.Trimesh(vertices=v, faces=[[0, 1, 2], [0, 2, 3]], process=False)
    mat = trimesh.visual.material.PBRMaterial(name="character_card", baseColorTexture=im, metallicFactor=0.0,
                                              roughnessFactor=0.85, alphaMode="MASK", alphaCutoff=0.5,
                                              doubleSided=True)
    m.visual = trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [1, 1], [0, 1]], material=mat)
    return m, wid


def contact_shadow(wid: float) -> trimesh.Trimesh:
    r = 256
    yy, xx = np.mgrid[-1:1:r * 1j, -1:1:r * 1j]
    a = np.clip(1 - (xx ** 2 + yy ** 2), 0, 1) ** 1.6 * 0.55
    tex = Image.fromarray(np.dstack([np.zeros((r, r, 3), np.uint8), (a * 255).astype(np.uint8)]), "RGBA")
    x, y = CARD_XY
    sx, sy, z = wid * 0.45, 0.28, 0.004
    v = [z2y((x - sx, y - sy, z)), z2y((x + sx, y - sy, z)), z2y((x + sx, y + sy, z)), z2y((x - sx, y + sy, z))]
    m = trimesh.Trimesh(vertices=v, faces=[[0, 2, 1], [0, 3, 2]], process=False)
    mat = trimesh.visual.material.PBRMaterial(name="card_contact_shadow", baseColorTexture=tex, alphaMode="BLEND",
                                              metallicFactor=0.0, roughnessFactor=1.0)
    m.visual = trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [1, 1], [0, 1]], material=mat)
    return m


# ---------------------------------------------------------------- lights from Phase 1 light maps
def lights():
    f, cx, hy = CAM["f_px"], CAM["cx"], CAM["horizon_y_px"]
    out = []
    spec = {
        "lamp1": ("andon_lamp_left", 0.6),
        "lamp2": ("hanging_lamp", 0.4),
        "lamp3": ("shelf_lamp_right", 0.5),
    }
    lums = {}
    for key in ["lamp1", "lamp2", "lamp3", "moon"]:
        a = np.load(P1 / "lightmaps" / f"lightmap_{key}.npy").astype(np.float32)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=2)
        lum = a[..., :3].mean(axis=2)
        col = a[..., :3].reshape(-1, 3).sum(0)
        col = col / max(col.max(), 1e-6)
        ys, xs = np.mgrid[0:lum.shape[0], 0:lum.shape[1]]
        wsum = lum.sum() + 1e-6
        cu, cv = float((xs * lum).sum() / wsum), float((ys * lum).sum() / wsum)
        lums[key] = float(lum.mean())
        out.append(dict(key=key, color=[round(float(c), 3) for c in col], centroid_px=[round(cu, 1), round(cv, 1)],
                        mean=lums[key]))
    top = max(lums.values())
    for L in out:
        L["share"] = round(L["mean"] / top, 3)
        if L["key"] in spec:
            prop, frac = spec[L["key"]]
            p = PROPS[prop]["placement_fitted"]
            L["name"] = prop
            L["type"] = "point"
            L["world_zup"] = [p["center"][0], p["center"][1], p["base_z"] + p["size_m"][2] * frac]
        else:   # moon: ray through the light-map centroid to the first wall it hits
            u, v = L["centroid_px"]
            d = np.array([(u - cx) / f, 1.0, -(v - hy) / f])
            eye = np.array([0.0, 0.0, ROOM["eye_height_m"]])
            ts = []
            for axis, val in ((1, ROOM["back_wall_y"]), (0, ROOM["left_wall_x"]), (0, ROOM["right_wall_x"]),
                              (2, ROOM["ceiling_z"])):
                if abs(d[axis]) > 1e-6:
                    t = (val - eye[axis]) / d[axis]
                    if t > 0:
                        ts.append(t)
            hit = eye + d * min(ts)
            L["name"] = "moon_window"
            L["type"] = "directional"
            L["world_zup"] = [round(float(c), 3) for c in hit]
            L["target_zup"] = [0.0, 8.0, 0.0]
            # The moon map's brightness centroid sits on the moonlit floor, below the window:
            # keep its x on the back wall, put the window at sill height.
            L["world_zup"][2] = max(L["world_zup"][2], 2.6)
        # Measured colours are dominated by the shared blue moonlight in every pass; use
        # warm paper-lamp / cool moon colours and keep the measured strength (share).
        L["measured_color"] = L["color"]
        L["color"] = [1.0, 0.68, 0.38] if L["type"] == "point" else [0.55, 0.68, 1.0]
        L["gltf"] = z2y(L["world_zup"])
        if "target_zup" in L:
            L["target_gltf"] = z2y(L["target_zup"])
    return out


# ---------------------------------------------------------------- USD stage
def write_usd(scene: trimesh.Scene, lights_, anim, path: Path):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
    texdir = path.parent / "textures"
    texdir.mkdir(exist_ok=True)
    if path.exists():
        path.unlink()          # regenerated output of this script
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(anim[-1]["frame"])
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Stage")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/Stage/Looks")
    seen = {}
    for i, node in enumerate(scene.graph.nodes_geometry):
        tf, gname = scene.graph[node]
        g = scene.geometry[gname]
        if not isinstance(g, trimesh.Trimesh):
            continue
        name = "".join(c if c.isalnum() else "_" for c in str(node))[:48] or f"mesh{i}"
        name = f"{name}_{i}" if name in seen else name
        seen[name] = 1
        mesh = UsdGeom.Mesh.Define(stage, f"/Stage/{name}")
        pts = trimesh.transform_points(g.vertices, tf)
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(g.faces)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(g.faces.reshape(-1).tolist()))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        vis = g.visual
        uv = getattr(vis, "uv", None)
        mat = getattr(vis, "material", None)
        img = None
        if mat is not None:
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if uv is not None and len(uv) == len(g.vertices):
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                         UsdGeom.Tokens.vertex)
            st.Set(Vt.Vec2fArray([Gf.Vec2f(float(a), float(b)) for a, b in uv]))
        look = UsdShade.Material.Define(stage, f"/Stage/Looks/{name}_mat")
        sh = UsdShade.Shader.Define(stage, f"/Stage/Looks/{name}_mat/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        if img is not None and uv is not None:
            tex_path = texdir / f"{name}.png"
            im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
            if max(im.size) > config.TEXTURE_MAX:
                s = config.TEXTURE_MAX / max(im.size)
                im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            im.save(tex_path)
            rd = UsdShade.Shader.Define(stage, f"/Stage/Looks/{name}_mat/st")
            rd.CreateIdAttr("UsdPrimvarReader_float2")
            rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tx = UsdShade.Shader.Define(stage, f"/Stage/Looks/{name}_mat/albedo")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./textures/{tex_path.name}")
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
            tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
            if im.mode == "RGBA":
                tx.CreateOutput("a", Sdf.ValueTypeNames.Float)
                sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tx.ConnectableAPI(), "a")
                sh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
        look.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
        if name in ("character_card", "card_contact_shadow"):
            # time-sampled card animation: offset, then roll about the feet pivot
            off = mesh.AddTranslateOp(opSuffix="anim")
            pivot = Gf.Vec3d(*z2y((CARD_XY[0], CARD_XY[1], 0)))
            if name == "character_card":
                mesh.AddTranslateOp(opSuffix="pivot").Set(pivot)
                roll = mesh.AddRotateZOp(opSuffix="anim")
                mesh.AddTranslateOp(opSuffix="pivot", isInverseOp=True)
            for k in anim:
                bob = k["dy"] if name == "character_card" else 0.0
                off.Set(Gf.Vec3d(k["dx"], bob, k["dz"]), k["frame"])
                if name == "character_card":
                    roll.Set(k["roll"], k["frame"])
    cam = UsdGeom.Camera.Define(stage, "/Stage/ShotCamera")
    ap = 36.0
    cam.CreateHorizontalApertureAttr(ap)
    cam.CreateFocalLengthAttr(ap / (2 * math.tan(math.radians(CAM["hfov_deg"]) / 2)))
    cam.AddTranslateOp().Set(Gf.Vec3d(*z2y(CAM["position"])))
    for L in lights_:
        c = Gf.Vec3f(*L["color"])
        if L["type"] == "point":
            lt = UsdLux.SphereLight.Define(stage, f"/Stage/Lights/{L['name']}")
            lt.CreateRadiusAttr(0.08)
            lt.CreateIntensityAttr(40.0 * L["share"])
            lt.AddTranslateOp().Set(Gf.Vec3d(*L["gltf"]))
        else:
            lt = UsdLux.DistantLight.Define(stage, f"/Stage/Lights/{L['name']}")
            lt.CreateIntensityAttr(1.5 * L["share"])
            d = np.array(L["target_gltf"]) - np.array(L["gltf"])
            yaw = math.degrees(math.atan2(-d[0], -d[2]))
            pitch = math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))
            lt.AddRotateXYZOp().Set(Gf.Vec3f(pitch, yaw, 0))
        lt.CreateColorAttr(c)
    stage.GetRootLayer().Save()


# ---------------------------------------------------------------- viewer
VIEWER = Path(__file__).with_name("viewer_template.html")


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main():
    card_png = P4 / "character_card.png"
    im = cutout(P3 / "inputs" / "character.png", card_png)
    scene = trimesh.load(P2 / "scene_phase2.glb", force="scene")
    card, wid = card_mesh(im)
    scene.add_geometry(card, node_name="character_card", geom_name="character_card")
    scene.add_geometry(contact_shadow(wid), node_name="card_contact_shadow", geom_name="card_contact_shadow")
    stage_glb = P4 / "stage.glb"
    scene.export(stage_glb)
    L = lights()
    anim = card_animation()
    write_usd(scene, L, anim, P4 / "stage.usda")
    cam = dict(position=z2y(CAM["position"]), target=z2y((0, 8.0, 0.9)), vfov=2 * math.degrees(
        math.atan(CAM["height"] / 2 / CAM["f_px"])), aspect=CAM["width"] / CAM["height"])
    data = dict(lights=L, camera=cam, card=dict(world_zup=[*CARD_XY, 0], pivot_gltf=z2y((*CARD_XY, 0)),
                                                width_m=round(wid, 3), height_m=CHAR_H),
                anim=dict(fps=FPS, clips={"idle": [0, 47], "walk": [48, len(anim) - 1]},
                          keys=[[k["dx"], k["dy"], k["roll"]] for k in anim]),
                lightmap_previews={k: b64(P1 / "lightmaps" / f"lightmap_{k}_preview.png") for k in
                                   ["lamp1", "lamp2", "lamp3", "moon"]})
    html = VIEWER.read_text(encoding="utf-8")
    html = html.replace("__GLB_B64__", b64(stage_glb)).replace("__DATA_JSON__", json.dumps(data))
    (P5 / "viewer.html").write_text(html, encoding="utf-8")
    meta = {k: v for k, v in data.items() if k != "lightmap_previews"}
    (P4 / "stage_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("card", im.size, "width_m", round(wid, 3))
    for l_ in L:
        print(l_["key"], l_["name"], l_["type"], l_["world_zup"], l_["color"], l_["share"])
    print("wrote", stage_glb, P4 / "stage.usda", P5 / "viewer.html")


if __name__ == "__main__":
    main()
