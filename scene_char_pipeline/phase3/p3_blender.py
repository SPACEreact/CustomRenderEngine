"""Phase 3 Blender helper (runs with the `bpy` pip module inside the SkinTokens venv).

Modes
  prep     : import raw image-to-3D GLB, join, scale to CHAR_HEIGHT_M, ground at z=0,
             decimate to TARGET_TRIS, shrink textures to TEXTURE_PX, export prep.glb
  animate  : import SkinTokens rigged.glb, label its skeleton by topology, retarget
             Kimodo (SMPL-X joint order) or Mixamo FBX clips onto it, remove root motion,
             run the motion check, export GLB (all clips) + one USDZ per clip.
"""
import argparse
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

# --------------------------------------------------------------------------- common

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_any(path):
    ext = Path(path).suffix.lower()
    if ext in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == '.fbx':
        bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False)
    elif ext == '.obj':
        bpy.ops.wm.obj_import(filepath=str(path))
    else:
        raise ValueError(f'unsupported mesh format: {path}')


def objs(kind):
    return [o for o in bpy.context.scene.objects if o.type == kind]


def tri_count(o):
    return sum(len(p.vertices) - 2 for p in o.data.polygons)


def select_only(items, active=None):
    bpy.ops.object.select_all(action='DESELECT')
    for o in items:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or items[0]


def resize_images(px):
    changed = []
    for img in bpy.data.images:
        w, h = img.size
        if w == 0 or h == 0 or max(w, h) <= px:
            continue
        s = px / max(w, h)
        img.scale(max(1, round(w * s)), max(1, round(h * s)))
        img.pack()  # dirty image -> packed as PNG so the exporters see the small copy
        changed.append((img.name, (w, h), tuple(img.size)))
    return changed


def export_glb(path, animations):
    kw = dict(filepath=str(path), export_format='GLB', export_animations=animations,
              export_image_format='AUTO')
    if animations:
        kw.update(export_animation_mode='ACTIONS', export_force_sampling=True)
    bpy.ops.export_scene.gltf(**kw)


def rot3(m):
    """Rotation part of a 4x4/3x3 mathutils matrix, scale removed."""
    return m.to_quaternion().to_matrix()

# --------------------------------------------------------------------------- prep

def prep(a):
    reset()
    import_any(a.inp)
    meshes = objs('MESH')
    if not meshes:
        raise RuntimeError('no mesh in ' + a.inp)
    select_only(meshes)
    bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
    for o in list(bpy.context.scene.objects):
        if o.type != 'MESH':
            bpy.data.objects.remove(o, do_unlink=True)
    meshes = objs('MESH')
    select_only(meshes)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = a.name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    lo, hi = co.min(0), co.max(0)
    s = a.height / max(hi[2] - lo[2], 1e-6)
    co = (co - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])) * s
    obj.data.vertices.foreach_set('co', co.ravel())
    obj.data.update()

    t0 = tri_count(obj)
    if t0 > a.target_tris:
        m = obj.modifiers.new('decimate', 'DECIMATE')
        m.ratio = a.target_tris / t0
        m.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=m.name)
    tex = resize_images(a.tex)
    export_glb(a.out, animations=False)
    rep = dict(tris_before=t0, tris_after=tri_count(obj), height_m=a.height, textures=tex)
    print(json.dumps(rep, indent=2))
    Path(a.out).with_suffix('.prep.json').write_text(json.dumps(rep, indent=2))

# --------------------------------------------------------------------------- sources

SMPL_NAMES = ['pelvis', 'l_hip', 'r_hip', 'spine1', 'l_knee', 'r_knee', 'spine2', 'l_ankle',
              'r_ankle', 'spine3', 'l_foot', 'r_foot', 'neck', 'l_collar', 'r_collar', 'head',
              'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow', 'l_wrist', 'r_wrist']
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
SMPL_LABEL = {
    'pelvis': 'pelvis', 'spine': ['spine1', 'spine2', 'spine3'], 'neck': 'neck', 'head': 'head',
    'l_clav': 'l_collar', 'l_upper': 'l_shoulder', 'l_fore': 'l_elbow', 'l_hand': 'l_wrist',
    'r_clav': 'r_collar', 'r_upper': 'r_shoulder', 'r_fore': 'r_elbow', 'r_hand': 'r_wrist',
    'l_thigh': 'l_hip', 'l_shin': 'l_knee', 'l_foot': 'l_ankle', 'l_toe': 'l_foot',
    'r_thigh': 'r_hip', 'r_shin': 'r_knee', 'r_foot': 'r_ankle', 'r_toe': 'r_foot',
}
MIXAMO_LABEL = {
    'pelvis': 'Hips', 'spine': ['Spine', 'Spine1', 'Spine2'], 'neck': 'Neck', 'head': 'Head',
    'l_clav': 'LeftShoulder', 'l_upper': 'LeftArm', 'l_fore': 'LeftForeArm', 'l_hand': 'LeftHand',
    'r_clav': 'RightShoulder', 'r_upper': 'RightArm', 'r_fore': 'RightForeArm', 'r_hand': 'RightHand',
    'l_thigh': 'LeftUpLeg', 'l_shin': 'LeftLeg', 'l_foot': 'LeftFoot', 'l_toe': 'LeftToeBase',
    'r_thigh': 'RightUpLeg', 'r_shin': 'RightLeg', 'r_foot': 'RightFoot', 'r_toe': 'RightToeBase',
}


def _squeeze(x, nd):
    while x.ndim > nd:
        x = x[0]  # drop num_samples / batch dims, keep first sample
    return x


def load_kimodo(path, fps_default):
    """Kimodo NPZ from an SMPL-X model. Rest pose = T-pose with identity global rotations."""
    d = np.load(path, allow_pickle=True)
    print('kimodo npz keys:', {k: d[k].shape for k in d.files})
    if 'global_rot_mats' in d.files:
        G = _squeeze(d['global_rot_mats'], 4)[:, :22]
    else:
        L = _squeeze(d['local_rot_mats'], 4)[:, :22]
        G = np.zeros_like(L)
        for j, p in enumerate(SMPL_PARENTS):
            G[:, j] = L[:, j] if p < 0 else G[:, p] @ L[:, j]
    P = _squeeze(d['posed_joints'], 3)[:, :22]
    up_vec = P[0, 15] - P[0, 0]
    up = int(np.argmax(np.abs(up_vec)))
    if up == 1:
        C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # Y-up -> Blender Z-up
    elif up == 2:
        C = np.eye(3)
    else:
        raise RuntimeError(f'unexpected Kimodo up axis {up}')
    if up_vec[up] < 0:
        raise RuntimeError('Kimodo skeleton looks upside down; check joint order (expects SMPL-X).')
    Gz = np.einsum('ab,tjbc,dc->tjad', C, G, C)
    Pz = P @ C.T
    fps = float(d['fps']) if 'fps' in d.files else fps_default
    floor = min(Pz[0, 7, 2], Pz[0, 8, 2])
    return dict(fps=fps, n=len(Gz), label=SMPL_LABEL,
                delta={nm: Gz[:, i] for i, nm in enumerate(SMPL_NAMES)},
                root_z=Pz[:, 0, 2], hip_h=Pz[0, 0, 2] - floor)


def load_mixamo(path):
    """Mixamo FBX ('without skin', in-place preferred). Rest pose = Mixamo T-pose."""
    scene = bpy.context.scene
    before = set(scene.objects)
    bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False)
    new = [o for o in scene.objects if o not in before]
    src = next(o for o in new if o.type == 'ARMATURE')
    act = src.animation_data.action
    f0, f1 = (int(round(v)) for v in act.frame_range)
    Wr = rot3(src.matrix_world)
    names = {b.name.split(':')[-1]: b.name for b in src.pose.bones}
    rest_inv = {k: (Wr @ rot3(src.data.bones[v].matrix_local)).inverted() for k, v in names.items()}
    delta = {k: [] for k in names}
    root_z = []
    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        for k, v in names.items():
            R = Wr @ rot3(src.pose.bones[v].matrix)
            delta[k].append(np.array(R @ rest_inv[k]))
        root_z.append((src.matrix_world @ src.pose.bones[names['Hips']].head).z)
    floor = min((src.matrix_world @ src.data.bones[names[k]].head_local).z for k in ('LeftFoot', 'RightFoot'))
    hip_rest = (src.matrix_world @ src.data.bones[names['Hips']].head_local).z
    fps = scene.render.fps / scene.render.fps_base
    out = dict(fps=fps, n=len(root_z), label=MIXAMO_LABEL,
               delta={k: np.stack(v) for k, v in delta.items()},
               root_z=np.array(root_z), hip_h=hip_rest - floor)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.actions.remove(act)
    return out

# --------------------------------------------------------------------------- target rig

def chain_main(b):
    out = [b]
    while b.children:
        b = max(b.children, key=lambda c: len(c.children_recursive))
        out.append(b)
    return out


def label_rig(arm):
    """Find hips/spine/neck/head/arms/legs on an unnamed auto-rig by topology + position."""
    W = arm.matrix_world
    pos = lambda b: W @ b.head_local  # noqa: E731
    bones = arm.data.bones
    root = max([b for b in bones if b.parent is None], key=lambda b: len(b.children_recursive))
    hips = root
    while len(hips.children) == 1:
        hips = hips.children[0]
    if len(hips.children) < 3:
        raise RuntimeError('hips branch (spine + 2 legs) not found; inspect the rig')

    def mean_z(c):
        return float(np.mean([pos(b).z for b in [c] + list(c.children_recursive)]))

    kids = sorted(hips.children, key=mean_z)
    r_leg_root, l_leg_root = sorted(kids[:2], key=lambda c: pos(c).x)  # character faces -Y: left = +X
    spine = [max(kids[2:], key=lambda c: len(c.children_recursive))]
    while len(spine[-1].children) == 1:
        spine.append(spine[-1].children[0])
    chest = spine[-1]
    if len(chest.children) < 3:
        raise RuntimeError('chest branch (neck + 2 arms) not found; inspect the rig')
    ends = {c.name: pos(chain_main(c)[-1]) for c in chest.children}
    neck_root = min(chest.children, key=lambda c: abs(ends[c.name].x) - 0.5 * ends[c.name].z)
    arms = sorted([c for c in chest.children if c != neck_root], key=lambda c: abs(ends[c.name].x))[-2:]
    r_arm_root, l_arm_root = sorted(arms, key=lambda c: ends[c.name].x)

    lab = {'pelvis': hips.name, 'spine': [b.name for b in spine]}
    nch = chain_main(neck_root)
    lab['neck'] = nch[0].name
    if len(nch) > 1:
        lab['head'] = nch[-1].name if len(nch) == 2 else nch[1].name
    for side, aroot in (('l', l_arm_root), ('r', r_arm_root)):
        ch = chain_main(aroot)
        hand_i = next((i for i, b in enumerate(ch) if len(b.children) >= 2), len(ch) - 1)
        a = ch[:hand_i + 1]
        if len(a) < 3:
            raise RuntimeError(f'{side} arm chain too short: {[b.name for b in a]}')
        if len(a) >= 4:
            lab[f'{side}_clav'] = a[-4].name
        lab[f'{side}_upper'], lab[f'{side}_fore'], lab[f'{side}_hand'] = a[-3].name, a[-2].name, a[-1].name
    for side, lroot in (('l', l_leg_root), ('r', r_leg_root)):
        ch = chain_main(lroot)
        for key, i in (('thigh', 0), ('shin', 1), ('foot', 2), ('toe', 3)):
            if i < len(ch):
                lab[f'{side}_{key}'] = ch[i].name
    return lab


def build_map(lab, src_label):
    """target bone name -> source joint name."""
    m = {}
    for k, tname in lab.items():
        if k == 'spine':
            ss = src_label['spine']
            for i, tb in enumerate(tname):
                j = round(i * (len(ss) - 1) / max(1, len(tname) - 1))
                m[tb] = ss[j]
        elif k in src_label:
            m[tname] = src_label[k]
    return m

# --------------------------------------------------------------------------- retarget

def apply_clip(arm, lab, src, name):
    scene = bpy.context.scene
    ad = arm.animation_data or arm.animation_data_create()
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    ad.action = act
    pbs = arm.pose.bones
    for pb in pbs:
        pb.rotation_mode = 'QUATERNION'
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()

    tmap = build_map(lab, src['label'])
    missing = sorted({j for j in tmap.values() if j not in src['delta']})
    if missing:
        raise RuntimeError(f'source clip lacks joints {missing}')
    W = arm.matrix_world
    Wr = rot3(W)
    Wr_inv = Wr.inverted()
    bones = arm.data.bones
    R0 = {n: Wr @ rot3(bones[n].matrix_local) for n in tmap}
    depth = {}
    for n in tmap:
        depth.setdefault(len(bones[n].parent_recursive), []).append(n)
    hips = lab['pelvis']
    foot_z = min((W @ bones[lab[k]].head_local).z for k in ('l_foot', 'r_foot') if k in lab)
    hip_rest_arm = bones[hips].head_local.copy()
    ratio = ((W @ bones[hips].head_local).z - foot_z) / max(src['hip_h'], 1e-6)
    scene.render.fps = int(round(src['fps']))
    scene.frame_start, scene.frame_end = 1, src['n']

    for t in range(src['n']):
        f = t + 1
        for d in sorted(depth):
            for n in depth[d]:
                pb = pbs[n]
                D = Matrix(src['delta'][tmap[n]][t].tolist())
                M = (Wr_inv @ D @ R0[n]).to_4x4()
                if n == hips:  # root motion removed: keep only scaled vertical bob
                    dz = (src['root_z'][t] - src['root_z'][0]) * ratio
                    M.translation = hip_rest_arm + Wr_inv @ Vector((0, 0, dz))
                else:
                    M.translation = pb.head
                pb.matrix = M
            bpy.context.view_layer.update()
        for n in tmap:
            pbs[n].keyframe_insert('rotation_quaternion', frame=f, group=n)
        pbs[hips].keyframe_insert('location', frame=f, group=hips)
    ad.action = None
    tr = ad.nla_tracks.new()
    tr.name = name
    tr.strips.new(name, 1, act)
    return act, tmap

# --------------------------------------------------------------------------- motion check

def vertex_owner(mesh_obj):
    names = [g.name for g in mesh_obj.vertex_groups]
    owner = []
    for v in mesh_obj.data.vertices:
        best = max(v.groups, key=lambda g: g.weight, default=None)
        owner.append(names[best.group] if best is not None and best.group < len(names) else None)
    return owner


def eval_verts(meshes):
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in meshes:
        oe = o.evaluated_get(dg)
        me = oe.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get('co', co)
        M = np.array(o.matrix_world)
        out.append(co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        oe.to_mesh_clear()
    return np.concatenate(out)


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t * ab), axis=-1)


def ranges(frames):
    out, start, prev = [], None, None
    for f in frames:
        if start is None:
            start = prev = f
        elif f == prev + 1:
            prev = f
        else:
            out.append([start, prev])
            start = prev = f
    if start is not None:
        out.append([start, prev])
    return out


def motion_check(arm, meshes, lab, act, n, joints_out):
    """Per-frame: hand/wrist inside torso, planted-foot tilt, feet floating / below floor,
    feet intersecting, body turned away from the rest facing (-Y)."""
    scene = bpy.context.scene
    ad = arm.animation_data
    for tr in ad.nla_tracks:
        tr.mute = True
    ad.action = act
    W = arm.matrix_world
    Wr = rot3(W)
    bones = arm.data.bones
    pbs = arm.pose.bones

    def subtree(name):
        b = bones[name]
        return {b.name} | {c.name for c in b.children_recursive}

    owner = sum((vertex_owner(m) for m in meshes), [])
    owner = np.array([o or '' for o in owner])
    feet = {s: np.isin(owner, list(subtree(lab[f'{s}_foot']))) for s in 'lr' if f'{s}_foot' in lab}
    torso_names = [lab['pelvis']] + lab['spine']
    torso = np.isin(owner, torso_names)

    scene.frame_set(1)
    bpy.context.view_layer.update()
    rest_v = eval_verts(meshes)
    neck_b = lab.get('neck', lab['spine'][-1])
    a0, b0 = np.array(W @ pbs[lab['pelvis']].head), np.array(W @ pbs[neck_b].head)
    torso_r = 0.75 * float(np.median(seg_dist(rest_v[torso], a0, b0))) if torso.any() else 0.0
    R0 = {k: Wr @ rot3(bones[lab[k]].matrix_local) for k in ('l_foot', 'r_foot', 'pelvis') if k in lab}

    issues = {k: [] for k in ('hand_in_body', 'foot_tilt', 'feet_float', 'below_floor',
                              'feet_intersect', 'facing_turned')}
    names = [b.name for b in bones]
    J = np.zeros((n, len(names), 2, 3), np.float32)
    for f in range(1, n + 1):
        scene.frame_set(f)
        v = eval_verts(meshes)
        for i, nm in enumerate(names):
            J[f - 1, i, 0] = W @ pbs[nm].head
            J[f - 1, i, 1] = W @ pbs[nm].tail
        a, b = np.array(W @ pbs[lab['pelvis']].head), np.array(W @ pbs[neck_b].head)
        for s in 'lr':
            hk = f'{s}_hand'
            if hk in lab and torso_r > 0:
                hp = np.array([W @ pbs[lab[hk]].head, W @ pbs[lab[hk]].tail])
                if (seg_dist(hp, a, b) < torso_r).any():
                    issues['hand_in_body'].append(f)
                    break
        foot_min = {s: float(v[m, 2].min()) for s, m in feet.items() if m.any()}
        for s, zmin in foot_min.items():
            if zmin < 0.015:
                D = Wr @ rot3(pbs[lab[f'{s}_foot']].matrix) @ R0[f'{s}_foot'].inverted()
                up = D @ Vector((0, 0, 1))
                if math.degrees(up.angle(Vector((0, 0, 1)))) > 20:
                    issues['foot_tilt'].append(f)
                    break
        if foot_min and min(foot_min.values()) > 0.02:
            issues['feet_float'].append(f)
        if v[:, 2].min() < -0.01:
            issues['below_floor'].append(f)
        if len(feet) == 2 and all(m.any() for m in feet.values()):
            lo = {s: np.percentile(v[m], 10, axis=0) for s, m in feet.items()}
            hi = {s: np.percentile(v[m], 90, axis=0) for s, m in feet.items()}
            if np.all(np.minimum(hi['l'], hi['r']) > np.maximum(lo['l'], lo['r'])):
                issues['feet_intersect'].append(f)
        D = Wr @ rot3(pbs[lab['pelvis']].matrix) @ R0['pelvis'].inverted()
        fwd = D @ Vector((0, -1, 0))
        fwd.z = 0
        if fwd.length > 1e-6 and math.degrees(fwd.angle(Vector((0, -1, 0)))) > 60:
            issues['facing_turned'].append(f)

    np.savez_compressed(joints_out, joints=J, names=np.array(names))
    ad.action = None
    for tr in ad.nla_tracks:
        tr.mute = False
    counts = {k: len(v) for k, v in issues.items()}
    return dict(frames=n, counts=counts, flagged={k: ranges(v) for k, v in issues.items() if v},
                passed=not any(counts.values()), torso_radius_m=round(torso_r, 4),
                note='Not covered: cape/coat/skirt/tail through legs; check those by eye.')


def export_usdz(arm, act, n, path):
    scene = bpy.context.scene
    ad = arm.animation_data
    for tr in ad.nla_tracks:
        tr.mute = True
    ad.action = act
    scene.frame_start, scene.frame_end = 1, n
    try:
        bpy.ops.wm.usd_export(filepath=str(path), export_animation=True, export_armatures=True,
                              export_textures=True, generate_preview_surface=True)
    except TypeError:
        bpy.ops.wm.usd_export(filepath=str(path), export_animation=True)
    ad.action = None
    for tr in ad.nla_tracks:
        tr.mute = False


def animate(a):
    reset()
    import_any(a.rig)
    arm = objs('ARMATURE')[0]
    meshes = [o for o in objs('MESH') if any(m.type == 'ARMATURE' for m in o.modifiers)]
    if not meshes:
        raise RuntimeError('rigged GLB has no skinned mesh')
    resize_images(a.tex)
    lab = label_rig(arm)
    print('rig labels:', json.dumps(lab, indent=1))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(rig_labels=lab, clips={})
    acts = {}
    for spec in a.clip:
        name, path = spec.split('=', 1)
        src = load_kimodo(path, a.fps) if a.src == 'kimodo' else load_mixamo(path)
        act, tmap = apply_clip(arm, lab, src, name)
        acts[name] = (act, src['n'])
        rep = motion_check(arm, meshes, lab, act, src['n'], out / f'{a.name}_{name}_joints.npz')
        rep.update(fps=src['fps'], source=path, mapped_bones=len(tmap))
        report['clips'][name] = rep
        print(name, json.dumps(rep['counts']), 'PASS' if rep['passed'] else 'FLAGGED')
    for name, (act, n) in acts.items():
        export_usdz(arm, act, n, out / f'{a.name}_{name}.usdz')
    export_glb(out / f'{a.name}.glb', animations=True)
    report['tris'] = sum(tri_count(m) for m in meshes)
    (out / f'{a.name}_motion_check.json').write_text(json.dumps(report, indent=2))
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('prep')
    p.add_argument('--inp', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--name', default='character')
    p.add_argument('--height', type=float, default=1.75)
    p.add_argument('--target-tris', type=int, default=20000)
    p.add_argument('--tex', type=int, default=1024)
    q = sub.add_parser('animate')
    q.add_argument('--rig', required=True)
    q.add_argument('--src', choices=['kimodo', 'mixamo'], required=True)
    q.add_argument('--clip', action='append', required=True, help='name=path, repeatable')
    q.add_argument('--out-dir', required=True)
    q.add_argument('--name', default='character')
    q.add_argument('--tex', type=int, default=1024)
    q.add_argument('--fps', type=float, default=30.0)
    a = ap.parse_args()
    prep(a) if a.mode == 'prep' else animate(a)


if __name__ == '__main__':
    main()
