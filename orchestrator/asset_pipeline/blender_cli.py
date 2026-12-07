"""Headless Blender hooks (Layer 2).

prepare_mesh(): import a user-supplied model (.obj/.fbx/.glb/.gltf/.ply/.stl), decimate it,
smart-UV-unwrap it, bake ambient occlusion into a lightmap PNG and export a clean OBJ that
the C++ core loads directly. Runs `blender -b --python-expr ...`; skipped if Blender is absent.
"""
from __future__ import annotations

import json
import os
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


def find_blender() -> str | None:
    return os.environ.get("BLENDER_BIN") or shutil.which("blender")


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
