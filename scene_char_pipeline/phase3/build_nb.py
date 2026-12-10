import json, sys
from pathlib import Path

here = Path(__file__).parent
blender_src = (here / 'p3_blender.py').read_text(encoding='utf-8')
out_path = Path(sys.argv[1])

cells = []
def md(s): cells.append(('markdown', s.strip('\n')))
def code(s): cells.append(('code', s.strip('\n')))

md(r'''
# Phase 3 — Rigged Character on Colab GPU (Just Add Z engines, run directly)

Image → BiRefNet cut-out → **TRELLIS.2** (or **Pixal3D** fallback) mesh → decimate to ~20k tris, 1024 px textures →
**SkinTokens** auto-rig → idle + walk from **Kimodo** text prompts (or your Mixamo FBX) → motion check → GLB + USDZ on Drive.

**Runtime:** `Runtime → Change runtime type → A100` (recommended) or **L4** (minimum; TRELLIS.2 wants ≥24 GB, L4 is at the edge).
**T4 is not enough:** SkinTokens needs ≥14 GB *and* flash-attn (Ampere/Ada, compute ≥ 8.0); T4 is Turing 7.5.

Outputs go to `/MyDrive/video-kit/phase3/<CHAR_NAME>/`. Every step writes a checkpoint there; stop after any cell to review.
Installs are fresh each session (~20–40 min, mostly CUDA extension builds).

Licenses: TRELLIS.2 MIT · Pixal3D MIT · SkinTokens MIT · BiRefNet MIT · Kimodo code Apache-2.0, **checkpoints under NVIDIA Open Model / R&D Model licenses (SMPL-X model is R&D-only: check before commercial use)**.
''')

code(r'''
#@title Cell 1 — Mount Drive, inputs, GPU check
import os, json, shlex, shutil, subprocess
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive', force_remount=False)

CHARACTER_IMAGE_PATH = '/content/drive/MyDrive/video-kit/inputs/character.png'  #@param {type:"string"}
CHAR_NAME = 'hero'  #@param {type:"string"}
CHAR_HEIGHT_M = 1.75  #@param {type:"number"}
TARGET_TRIS = 20000  #@param {type:"integer"}
TEXTURE_PX = 1024  #@param {type:"integer"}
FORCE_ENGINE = 'auto'  #@param ["auto", "hunyuan3d2", "trellis2", "pixal3d"]
MOTION_SOURCE = 'kimodo'  #@param ["kimodo", "mixamo"]
KIMODO_MODEL = 'nvidia/Kimodo-SMPLX-RP-v1'  #@param {type:"string"}
KIMODO_IDLE_PROMPT = 'a person stands relaxed in place, breathing calmly and shifting weight slightly'  #@param {type:"string"}
KIMODO_WALK_PROMPT = 'a person walks forward at a normal relaxed pace'  #@param {type:"string"}
KIMODO_SECONDS = 4.0  #@param {type:"number"}
MIXAMO_IDLE_FBX = '/content/drive/MyDrive/video-kit/inputs/mixamo_idle.fbx'  #@param {type:"string"}
MIXAMO_WALK_FBX = '/content/drive/MyDrive/video-kit/inputs/mixamo_walk_inplace.fbx'  #@param {type:"string"}

DRIVE_OUT = Path('/content/drive/MyDrive/video-kit/phase3') / CHAR_NAME
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
WORK, ENVS, REPOS = Path('/content/p3'), Path('/content/envs'), Path('/content/repos')
for p in (WORK, ENVS, REPOS):
    p.mkdir(parents=True, exist_ok=True)
assert Path(CHARACTER_IMAGE_PATH).exists(), f'Put the character image on Drive: {CHARACTER_IMAGE_PATH}'

import torch
assert torch.cuda.is_available(), 'No GPU. Runtime > Change runtime type > A100 (or L4).'
_p = torch.cuda.get_device_properties(0)
GPU_NAME, VRAM_GB, CC = _p.name, _p.total_memory / 2**30, (_p.major, _p.minor)
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Default is Hunyuan3D-2: its weights download without a Hugging Face login.
# TRELLIS.2 / Pixal3D need the gated facebook/dinov3 model (HF_TOKEN + accepted license).
MESH_ENGINE = 'hunyuan3d2' if FORCE_ENGINE == 'auto' else FORCE_ENGINE
ATTN_BACKEND = 'flash_attn' if CC >= (8, 0) else 'sdpa'
CAN_RIG = VRAM_GB >= 14 and CC >= (8, 0)

print(f'GPU {GPU_NAME} | {VRAM_GB:.1f} GiB | compute {CC[0]}.{CC[1]}')
print(f'mesh engine: {MESH_ENGINE} | attention backend: {ATTN_BACKEND} | rigging possible: {CAN_RIG}')
if VRAM_GB < 22 and MESH_ENGINE == 'trellis2':
    print('WARNING: TRELLIS.2 needs >=24 GB. Expect OOM; set FORCE_ENGINE="pixal3d".')
if 22 <= VRAM_GB < 30 and MESH_ENGINE == 'trellis2':
    print('NOTE: L4-class GPU. TRELLIS.2 is at its memory edge; if it OOMs, rerun Cell 4 with FORCE_ENGINE="pixal3d".')
if not CAN_RIG:
    print('WARNING: this runtime cannot run SkinTokens (needs >=14 GB and compute >=8.0). '
          'Switch to A100 or L4 before Cell 6. T4 can at most produce the unrigged mesh via Pixal3D --low_vram.')

def sh(cmd, env=None, extra_env=None, cwd=None):
    """Run a bash command, optionally inside a venv under /content/envs/<env>."""
    if env:
        cmd = f'source {ENVS / env}/bin/activate && {cmd}'
    e = dict(os.environ)
    e.update(extra_env or {})
    print('$', cmd if len(cmd) < 300 else cmd[:300] + ' ...')
    subprocess.run(['bash', '-lc', cmd], check=True, env=e, cwd=cwd)

def checkpoint(*paths):
    for p in paths:
        p = Path(p)
        if p.exists():
            shutil.copy2(p, DRIVE_OUT / p.name)
            print('checkpoint ->', DRIVE_OUT / p.name)

sh('pip install -q uv')
json.dump(dict(gpu=GPU_NAME, vram_gb=round(VRAM_GB, 1), cc=CC, mesh_engine=MESH_ENGINE,
               attn=ATTN_BACKEND, can_rig=CAN_RIG), open(WORK / 'runtime.json', 'w'), indent=2)
''')

code(r'''
#@title Cell 2 — BiRefNet background removal → 1024 px RGBA
!pip install -q timm kornia einops "transformers>=4.44"
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

seg = AutoModelForImageSegmentation.from_pretrained('ZhengPeng7/BiRefNet', trust_remote_code=True).cuda().eval().half()
img = Image.open(CHARACTER_IMAGE_PATH).convert('RGB')
tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
with torch.no_grad():
    pred = seg(tf(img).unsqueeze(0).cuda().half())[-1].sigmoid().float().cpu()[0].squeeze()
mask = transforms.ToPILImage()(pred).resize(img.size, Image.BILINEAR)
rgba = img.copy(); rgba.putalpha(mask)

bbox = mask.point(lambda v: 255 if v > 16 else 0).getbbox()
assert bbox, 'BiRefNet found no foreground'
rgba = rgba.crop(bbox)
side = int(max(rgba.size) * 1.08)
canvas = Image.new('RGBA', (side, side), (0, 0, 0, 0))
canvas.paste(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2))
canvas = canvas.resize((1024, 1024), Image.LANCZOS)
CHAR_RGBA = WORK / f'{CHAR_NAME}_rgba.png'
canvas.save(CHAR_RGBA)
del seg; torch.cuda.empty_cache()
checkpoint(CHAR_RGBA)
display(canvas.resize((384, 384)))
''')

code(r'''
#@title Cell 3 — Install image-to-3D engine (Hunyuan3D-2 default; TRELLIS.2 / Pixal3D need an HF token)
# Colab ships only a CUDA 13 toolkit; torch here is cu12, so the CUDA extensions
# must compile with a CUDA 12 nvcc.
if not Path('/usr/local/cuda-12.8').exists():
    sh('apt-get install -y -q cuda-toolkit-12-8')
os.environ['CUDA_HOME'] = '/usr/local/cuda-12.8'
os.environ['PATH'] = '/usr/local/cuda-12.8/bin:' + os.environ['PATH']
ENGINE_ENV = 'hunyuan' if MESH_ENGINE == 'hunyuan3d2' else 'trellis2'
if not (ENVS / ENGINE_ENV).exists():
    sh(f'uv venv --seed --python 3.10 {ENVS}/{ENGINE_ENV}')
sh('pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124', env=ENGINE_ENV)

if MESH_ENGINE == 'hunyuan3d2':
    HY = REPOS / 'Hunyuan3D-2'
    if not HY.exists():
        sh(f'git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2 {HY}')
    sh(f'cd {HY} && pip install -r requirements.txt && pip install -e . && pip install ninja pybind11', env='hunyuan')
    arch = f'{CC[0]}.{CC[1]}'
    sh(f'cd {HY}/hy3dgen/texgen/custom_rasterizer && TORCH_CUDA_ARCH_LIST={arch} pip install . --no-build-isolation',
       env='hunyuan')
    sh(f'cd {HY}/hy3dgen/texgen/differentiable_renderer && pip install . --no-build-isolation', env='hunyuan')
    sh('python -c "import custom_rasterizer, hy3dgen.shapegen, hy3dgen.texgen; print(\'hunyuan ok\')"', env='hunyuan')
else:
    if not (REPOS / 'TRELLIS.2').exists():
        sh(f'git clone -b main --recursive https://github.com/microsoft/TRELLIS.2.git {REPOS}/TRELLIS.2')
    if ATTN_BACKEND == 'flash_attn':
        # Prebuilt wheel: building flash-attn 2.7.3 from source fails in setup.sh.
        sh('pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/'
           'flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl', env='trellis2')
    sh('rm -rf /tmp/extensions')
    sh(f'cd {REPOS}/TRELLIS.2 && . ./setup.sh --basic --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm',
       env='trellis2')
    # trellis2 is imported from the repo dir, not site-packages.
    sh(f'cd {REPOS}/TRELLIS.2 && python -c "import trellis2, o_voxel, cumesh, flex_gemm, nvdiffrast.torch; print(\'trellis2 ok\')"',
       env='trellis2')

if MESH_ENGINE == 'pixal3d':
    if not (REPOS / 'Pixal3D').exists():
        sh(f'git clone https://github.com/TencentARC/Pixal3D.git {REPOS}/Pixal3D')
    sh(f'cd {REPOS}/Pixal3D && pip install -r requirements.txt', env='trellis2')
    sh('pip install natten==0.21.0 --no-build-isolation', env='trellis2',
       extra_env={'NATTEN_CUDA_ARCH': f'{CC[0]}.{CC[1]}', 'NATTEN_N_WORKERS': str(os.cpu_count() or 4)})
    sh('pip install https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl',
       env='trellis2')
print('engine ready:', MESH_ENGINE)
''')

code(r'''
#@title Cell 4 — Image → textured mesh (raw GLB)
RAW_GLB = WORK / f'{CHAR_NAME}_raw.glb'
TRELLIS_RUN = WORK / 'p3_trellis_run.py'
TRELLIS_RUN.write_text("""
import os, sys
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
sys.path.insert(0, '/content/repos/TRELLIS.2')
from PIL import Image
try:
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
except ImportError as exc:
    raise SystemExit(f'TRELLIS.2 import path changed ({exc}); compare with /content/repos/TRELLIS.2/example.py')
import o_voxel
img_path, out_path, tex = sys.argv[1], sys.argv[2], int(sys.argv[3])
pipe = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
pipe.cuda()
mesh = pipe.run(Image.open(img_path))[0]
mesh.simplify(16777216)
glb = o_voxel.postprocess.to_glb(
    vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
    attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target=200000, texture_size=tex, remesh=True)
glb.export(out_path, extension_webp=False)
print('wrote', out_path)
""")
HUNYUAN_RUN = WORK / 'p3_hunyuan_run.py'
HUNYUAN_RUN.write_text("""
import sys, torch
from PIL import Image
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FloaterRemover, DegenerateFaceRemover, FaceReducer
from hy3dgen.texgen import Hunyuan3DPaintPipeline
src, out, tex = sys.argv[1], sys.argv[2], int(sys.argv[3])
img = Image.open(src).convert('RGBA')
shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2')
mesh = shape(image=img, num_inference_steps=30, octree_resolution=380, num_chunks=20000,
             generator=torch.manual_seed(0), output_type='trimesh')[0]
mesh = FaceReducer()(DegenerateFaceRemover()(FloaterRemover()(mesh)), max_facenum=200000)
del shape; torch.cuda.empty_cache()
paint = Hunyuan3DPaintPipeline.from_pretrained('tencent/Hunyuan3D-2')
paint.config.texture_size = tex
mesh = paint(mesh, image=img)
mesh.export(out)
print('wrote', out, len(mesh.faces), 'faces')
""")
attn_env = {'ATTN_BACKEND': ATTN_BACKEND}
if MESH_ENGINE == 'hunyuan3d2':
    sh(f'python {HUNYUAN_RUN} {CHAR_RGBA} {RAW_GLB} {TEXTURE_PX}', env='hunyuan')
elif MESH_ENGINE == 'trellis2':
    sh(f'python {TRELLIS_RUN} {CHAR_RGBA} {RAW_GLB} {TEXTURE_PX}', env='trellis2', extra_env=attn_env)
else:
    sh(f'cd {REPOS}/Pixal3D && python inference.py --image {CHAR_RGBA} --output {RAW_GLB} --low_vram --resolution 1024',
       env='trellis2', extra_env=attn_env)
assert RAW_GLB.exists(), 'mesh step produced no GLB'
checkpoint(RAW_GLB)
''')

code(r'''
#@title Cell 5 — Install SkinTokens (auto-rig) env: also provides bpy for prep / retarget / export
assert CAN_RIG, 'This GPU cannot run SkinTokens. Switch runtime to A100 or L4 and rerun from Cell 1.'
if not (REPOS / 'SkinTokens').exists():
    sh(f'git clone https://github.com/VAST-AI-Research/SkinTokens.git {REPOS}/SkinTokens')
if not (ENVS / 'skintokens').exists():
    sh(f'uv venv --seed --python 3.11 {ENVS}/skintokens')
sh('pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128',
   env='skintokens')
sh(f'cd {REPOS}/SkinTokens && pip install -r requirements.txt && pip install flash-attn --no-build-isolation',
   env='skintokens')
sh(f'cd {REPOS}/SkinTokens && python download.py --model', env='skintokens')
sh('pip install numpy usd-core', env='skintokens')
''')

blender_cell = "%%writefile /content/p3/p3_blender.py\n" + blender_src.rstrip('\n')
code(blender_cell)

code(r'''
#@title Cell 7 — Prep: scale to height, ground, decimate to TARGET_TRIS, textures to TEXTURE_PX
PREP_GLB = WORK / f'{CHAR_NAME}_prep.glb'
sh(f'python {WORK}/p3_blender.py prep --inp {RAW_GLB} --out {PREP_GLB} --name {CHAR_NAME} '
   f'--height {CHAR_HEIGHT_M} --target-tris {TARGET_TRIS} --tex {TEXTURE_PX}', env='skintokens')
checkpoint(PREP_GLB, PREP_GLB.with_suffix('.prep.json'))
''')

code(r'''
#@title Cell 8 — SkinTokens auto-rig (skeleton + skin weights, keeps texture)
RIG_GLB = WORK / f'{CHAR_NAME}_rigged.glb'
sh(f'cd {REPOS}/SkinTokens && python demo.py --input {PREP_GLB} --output {RIG_GLB} --use_transfer', env='skintokens')
assert RIG_GLB.exists(), 'SkinTokens produced no rigged GLB'
checkpoint(RIG_GLB)
''')

code(r'''
#@title Cell 9 — Motion clips: Kimodo text-to-motion (SMPL-X) or your Mixamo FBX
CLIPS = {}
if MOTION_SOURCE == 'kimodo':
    from google.colab import userdata
    try:
        hf_token = userdata.get('HF_TOKEN')  # Colab Secrets; never printed
    except Exception:
        hf_token = None
    if not hf_token:
        print('NOTE: no HF_TOKEN secret. If the Kimodo text encoder is gated, add HF_TOKEN in Colab Secrets (key icon).')
    if not (ENVS / 'kimodo').exists():
        sh(f'uv venv --seed --python 3.11 {ENVS}/kimodo')
    sh('pip install git+https://github.com/nv-tlabs/kimodo.git', env='kimodo')
    kenv = {'TEXT_ENCODER_DEVICE': 'cpu'}  # <3 GB GPU instead of ~17 GB
    if hf_token:
        kenv['HF_TOKEN'] = hf_token
    for clip, prompt in (('idle', KIMODO_IDLE_PROMPT), ('walk', KIMODO_WALK_PROMPT)):
        cdir = WORK / 'kimodo' / clip
        cdir.mkdir(parents=True, exist_ok=True)
        sh(f'kimodo_gen {shlex.quote(prompt)} --model {KIMODO_MODEL} --duration {KIMODO_SECONDS} '
           f'--num_samples 1 --seed 0', env='kimodo', extra_env=kenv, cwd=str(cdir))
        found = sorted(cdir.rglob('*.npz'), key=lambda p: p.stat().st_mtime)
        assert found, f'no NPZ written for {clip}; run `kimodo_gen --help` in the kimodo env for the output flag'
        CLIPS[clip] = str(found[-1])
        checkpoint(found[-1])
else:
    for clip, path in (('idle', MIXAMO_IDLE_FBX), ('walk', MIXAMO_WALK_FBX)):
        assert Path(path).exists(), f'missing Mixamo FBX for {clip}: {path} (download "Without Skin", walk "In Place")'
        CLIPS[clip] = path
print(CLIPS)
''')

code(r'''
#@title Cell 10 — Retarget, remove root motion, motion check, export GLB + USDZ
OUT = WORK / 'out'
clip_args = ' '.join(f'--clip {k}={shlex.quote(v)}' for k, v in CLIPS.items())
sh(f'python {WORK}/p3_blender.py animate --rig {RIG_GLB} --src {MOTION_SOURCE} {clip_args} '
   f'--out-dir {OUT} --name {CHAR_NAME} --tex {TEXTURE_PX}', env='skintokens')
REPORT = json.loads((OUT / f'{CHAR_NAME}_motion_check.json').read_text())
for clip, r in REPORT['clips'].items():
    print(f"{clip:5s} {'PASS' if r['passed'] else 'FLAGGED'}  frames={r['frames']}  {r['counts']}")
    for k, rng in r.get('flagged', {}).items():
        print(f'      {k}: frames {rng}')
print('rig labels used:', REPORT['rig_labels'])
''')

code(r'''
#@title Cell 11 — Review sheet for flagged frames, USD/GLB validation, copy to Drive
!pip install -q usd-core trimesh matplotlib
import numpy as np, matplotlib.pyplot as plt, trimesh
from pxr import Usd, UsdSkel, UsdGeom

for clip, r in REPORT['clips'].items():
    data = np.load(OUT / f'{CHAR_NAME}_{clip}_joints.npz')
    J = data['joints']
    flagged = sorted({f for rng in r.get('flagged', {}).values() for a, b in rng for f in range(a, b + 1)})
    frames = (flagged[:: max(1, len(flagged) // 6)][:6] if flagged
              else list(np.linspace(1, r['frames'], 6, dtype=int)))
    fig, ax = plt.subplots(2, len(frames), figsize=(2.4 * len(frames), 6), squeeze=False)
    for i, f in enumerate(frames):
        seg = J[f - 1]
        for row, (u, lbl) in enumerate(((0, 'front X/Z'), (1, 'side Y/Z'))):
            a = ax[row][i]
            for h, t in seg:
                a.plot([h[u], t[u]], [h[2], t[2]], 'k-', lw=1)
            a.axhline(0, color='tab:green', lw=0.8)
            a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
            a.set_title(f'f{f} {lbl}' + (' ⚑' if f in flagged else ''), fontsize=8)
    fig.suptitle(f'{CHAR_NAME} · {clip} · ' + ('PASS' if r['passed'] else 'FLAGGED: ' + ', '.join(r['flagged'])))
    sheet = OUT / f'{CHAR_NAME}_{clip}_review.png'
    fig.savefig(sheet, dpi=110, bbox_inches='tight'); plt.show()

summary = {}
glb = OUT / f'{CHAR_NAME}.glb'
scene = trimesh.load(glb, force='scene')
summary['glb'] = dict(path=str(glb), triangles=int(sum(len(g.faces) for g in scene.geometry.values())),
                      size_mb=round(glb.stat().st_size / 2**20, 2))
for clip in REPORT['clips']:
    usdz = OUT / f'{CHAR_NAME}_{clip}.usdz'
    if not usdz.exists():
        summary[clip] = 'USDZ missing'
        continue
    st = Usd.Stage.Open(str(usdz))
    prims = list(st.Traverse())
    summary[clip] = dict(
        usdz=str(usdz), size_mb=round(usdz.stat().st_size / 2**20, 2),
        skeletons=sum(p.IsA(UsdSkel.Skeleton) for p in prims),
        skel_anims=sum(p.IsA(UsdSkel.Animation) for p in prims),
        meshes=sum(p.IsA(UsdGeom.Mesh) for p in prims),
        time_codes=[st.GetStartTimeCode(), st.GetEndTimeCode()], up_axis=UsdGeom.GetStageUpAxis(st))
print(json.dumps(summary, indent=2))
(OUT / f'{CHAR_NAME}_export_summary.json').write_text(json.dumps(summary, indent=2))

for p in OUT.iterdir():
    if p.suffix in ('.glb', '.usdz', '.json', '.png'):
        checkpoint(p)
print('\nDone. Review the sheets + motion_check.json on Drive before Phase 4:', DRIVE_OUT)
''')

nb = {
    'nbformat': 4, 'nbformat_minor': 5,
    'metadata': {
        'accelerator': 'GPU',
        'colab': {'gpuType': 'A100', 'machine_shape': 'hm', 'provenance': []},
        'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
        'language_info': {'name': 'python'},
    },
    'cells': [],
}
for i, (kind, src) in enumerate(cells):
    lines = src.split('\n')
    source = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    c = {'cell_type': kind, 'id': f'cell-{i}', 'metadata': {}, 'source': source}
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    nb['cells'].append(c)
out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
print('wrote', out_path, len(cells), 'cells')
