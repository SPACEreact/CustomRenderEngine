"""Headless Blender hooks (Layer 2).

prepare_mesh(): import a user-supplied model (.obj/.fbx/.glb/.gltf/.ply/.stl), decimate it,
smart-UV-unwrap it, bake ambient occlusion into a lightmap PNG and export a clean OBJ that
the C++ core loads directly. Runs `blender -b --python-expr ...`; skipped if Blender is absent.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

BLENDER_SCRIPT = r'''
import bpy, json, sys
args = json.loads(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
src = args["src"]
ext = src.lower().rsplit(".", 1)[-1]
if ext == "obj":
    bpy.ops.wm.obj_import(filepath=src)
elif ext == "fbx":
    bpy.ops.import_scene.fbx(filepath=src)
elif ext in ("glb", "gltf"):
    bpy.ops.import_scene.gltf(filepath=src)
elif ext == "ply":
    bpy.ops.wm.ply_import(filepath=src)
elif ext == "stl":
    bpy.ops.wm.stl_import(filepath=src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
# decimate
if args["ratio"] < 1.0:
    m = obj.modifiers.new("decimate", "DECIMATE")
    m.ratio = args["ratio"]
    bpy.ops.object.modifier_apply(modifier=m.name)
# triangulate + UV unwrap
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.quads_convert_to_tris()
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
bpy.ops.object.mode_set(mode="OBJECT")
# bake AO lightmap
if args.get("bake_ao"):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.get("samples", 64)
    img = bpy.data.images.new("ao_bake", args["res"], args["res"])
    mat = bpy.data.materials.new("bake_mat"); mat.use_nodes = True
    node = mat.node_tree.nodes.new("ShaderNodeTexImage"); node.image = img
    mat.node_tree.nodes.active = node
    obj.data.materials.clear(); obj.data.materials.append(mat)
    bpy.ops.object.bake(type="AO")
    img.filepath_raw = args["ao_out"]; img.file_format = "PNG"; img.save()
bpy.ops.wm.obj_export(filepath=args["dst"], export_selected_objects=False, export_materials=False,
                      export_uv=True, export_normals=True, export_triangulated_mesh=True)
'''


BLENDER_FRACTURE_SCRIPT = r'''
import bpy, bmesh, json, math, random, sys
from mathutils import Vector

args = json.loads(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
src = args["src"]
ext = src.lower().rsplit(".", 1)[-1]
if ext == "obj":
    bpy.ops.wm.obj_import(filepath=src)
elif ext in ("glb", "gltf"):
    bpy.ops.import_scene.gltf(filepath=src)
elif ext == "fbx":
    bpy.ops.import_scene.fbx(filepath=src)
else:
    raise RuntimeError(f"Unsupported mesh extension: {ext}")

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
base_obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

rng = random.Random(int(args.get("seed", 1)))
pieces = max(2, min(int(args.get("pieces", 24)), 96))
cuts = max(1, int(math.ceil(math.log2(pieces))))
chunks = [base_obj]
for _ in range(cuts):
    nxt = []
    for obj in chunks:
        if len(nxt) + len(chunks) >= pieces:
            nxt.append(obj)
            continue
        bb = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        bmin = Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
        bmax = Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))
        ctr = (bmin + bmax) * 0.5 + Vector((rng.uniform(-0.1, 0.1) * (bmax.x - bmin.x),
                                            rng.uniform(-0.1, 0.1) * (bmax.y - bmin.y),
                                            rng.uniform(-0.1, 0.1) * (bmax.z - bmin.z)))
        nrm = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))).normalized()
        for side in (-1.0, 1.0):
            dup = obj.copy()
            dup.data = obj.data.copy()
            bpy.context.collection.objects.link(dup)
            bm = bmesh.new()
            bm.from_mesh(dup.data)
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
            bmesh.ops.bisect_plane(bm, geom=geom, plane_co=ctr, plane_no=nrm * side,
                                   clear_outer=True, clear_inner=False, use_snap_center=False)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            if len(bm.faces) >= 4:
                bm.to_mesh(dup.data)
                dup.data.update()
                nxt.append(dup)
            else:
                bpy.data.objects.remove(dup, do_unlink=True)
            bm.free()
        bpy.data.objects.remove(obj, do_unlink=True)
    chunks = nxt or chunks

out_dir = args["out_dir"]
meta_chunks, meta_bonds = [], []
gmin = Vector((1e30, 1e30, 1e30))
gmax = Vector((-1e30, -1e30, -1e30))
for idx, obj in enumerate(chunks):
    obj.name = f"chunk_{idx:03d}"
    vs = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not vs:
        continue
    com = sum(vs, Vector()) / len(vs)
    for v in obj.data.vertices:
        v.co -= com
    obj.data.update()
    lo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    hi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    gmin = Vector((min(gmin.x, lo.x), min(gmin.y, lo.y), min(gmin.z, lo.z)))
    gmax = Vector((max(gmax.x, hi.x), max(gmax.y, hi.y), max(gmax.z, hi.z)))
    lmin, lmax = lo - com, hi - com
    hull = [[lmin.x if sx < 0 else lmax.x, lmin.y if sy < 0 else lmax.y, lmin.z if sz < 0 else lmax.z]
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    meta_chunks.append({
        "id": idx, "node_index": idx, "rest_com": [com.x, com.y, com.z],
        "bmin": [lmin.x, lmin.y, lmin.z], "bmax": [lmax.x, lmax.y, lmax.z],
        "volume": max(0.05, (lmax.x - lmin.x) * (lmax.y - lmin.y) * (lmax.z - lmin.z) * 0.5),
        "triangles": len(obj.data.polygons), "anchored": False, "role": "body", "hull_points": hull,
    })

ext_y = max(gmax.y - gmin.y, 0.1)
for c in meta_chunks:
    if c["rest_com"][1] + c["bmin"][1] <= gmin.y + ext_y * 0.18:
        c["anchored"] = True
        c["role"] = "anchor"
if meta_chunks and not any(c["anchored"] for c in meta_chunks):
    meta_chunks[0]["anchored"] = True
for i in range(len(meta_chunks)):
    for j in range(i + 1, len(meta_chunks)):
        ci, cj = meta_chunks[i], meta_chunks[j]
        a_lo = [ci["rest_com"][k] + ci["bmin"][k] - 0.2 for k in range(3)]
        a_hi = [ci["rest_com"][k] + ci["bmax"][k] + 0.2 for k in range(3)]
        b_lo = [cj["rest_com"][k] + cj["bmin"][k] for k in range(3)]
        b_hi = [cj["rest_com"][k] + cj["bmax"][k] for k in range(3)]
        if all(a_lo[k] <= b_hi[k] and b_lo[k] <= a_hi[k] for k in range(3)):
            pt = [0.5 * (ci["rest_com"][k] + cj["rest_com"][k]) for k in range(3)]
            meta_bonds.append({"a": i, "b": j, "contact_point": pt, "contact_normal": [0, 1, 0], "area": 1.0, "strength": 1.0})

bpy.ops.export_scene.gltf(filepath=out_dir + "/chunks.glb", export_format="GLB", export_apply=True)
meta = {"version": 1, "source": src, "style": "blender", "seed": args.get("seed", 1),
        "bmin": [gmin.x, gmin.y, gmin.z], "bmax": [gmax.x, gmax.y, gmax.z],
        "total_chunks": len(meta_chunks), "total_bonds": len(meta_bonds),
        "total_triangles": sum(c["triangles"] for c in meta_chunks),
        "exterior_material_count": 1, "interior_material_index": 1,
        "chunks": meta_chunks, "bonds": meta_bonds}
with open(out_dir + "/chunks.json", "w") as f:
    json.dump(meta, f, indent=2)
'''


def find_blender() -> str | None:
    hit = os.environ.get("BLENDER_BIN") or shutil.which("blender")
    if hit:
        return hit
    if platform.system() == "Windows":
        cands: list[Path] = []
        for base in (Path(r"C:\Program Files\Blender Foundation"), Path(r"C:\Program Files (x86)\Blender Foundation")):
            if base.exists():
                cands.extend(base.glob("Blender */blender.exe"))
        if cands:
            cands.sort(key=lambda p: p.parent.name, reverse=True)
            return str(cands[0])
    return None


def fracture_mesh_blender(src: Path, out_dir: Path, pieces: int = 28, seed: int = 1, timeout: int = 600) -> dict:
    """Optional headless Blender bisect-fracture backend writing chunks.glb + chunks.json."""
    blender = find_blender()
    if not blender:
        raise RuntimeError("Blender not found for fracture_backend='blender' (set BLENDER_BIN)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = {"src": str(Path(src).resolve()), "out_dir": str(out_dir.resolve()), "pieces": int(pieces), "seed": int(seed)}
    subprocess.run([blender, "-b", "--python-expr", BLENDER_FRACTURE_SCRIPT, "--", json.dumps(args)],
                   check=True, timeout=timeout)
    return {"glb": str(out_dir / "chunks.glb"), "chunks_json": str(out_dir / "chunks.json")}


def prepare_mesh(src: Path, dst: Path, decimate_ratio: float = 0.5, bake_ao: bool = True,
                 ao_res: int = 1024, timeout: int = 1800) -> dict:
    blender = find_blender()
    if not blender:
        if src.suffix.lower() == ".obj":
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            return {"mesh": str(dst), "lightmap": None, "note": "blender not found; OBJ copied as-is"}
        raise RuntimeError(f"Blender is required to convert {src.suffix} models (set BLENDER_BIN)")
    ao_out = dst.with_name(dst.stem + "_ao.png")
    args = {"src": str(src.resolve()), "dst": str(dst.resolve()), "ratio": decimate_ratio,
            "bake_ao": bake_ao, "res": ao_res, "ao_out": str(ao_out.resolve())}
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([blender, "-b", "--python-expr", BLENDER_SCRIPT, "--", json.dumps(args)],
                   check=True, timeout=timeout)
    return {"mesh": str(dst), "lightmap": str(ao_out) if bake_ao else None}
