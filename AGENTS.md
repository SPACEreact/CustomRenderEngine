# CustomRenderEngine — Antigravity Studio Project Rules

This repository (`C:\Users\lenovo\Downloads\video-kit\CustomRenderEngine`) is a headless **C++20 / Vulkan 1.3 / Python 3.13** offline cinema rendering studio optimized for 4 GB discrete GPUs. Follow every rule below unconditionally in every conversation.

> **Rule #0 (Mandatory First Read):** ALWAYS read [`PIPELINE.md`](PIPELINE.md) first in every session before proposing or executing production work. When the user changes the pipeline, update `PIPELINE.md` in place first, sync `AGENTS.md` and `C:\Users\lenovo\.gemini\GEMINI.md`, and push to GitHub upon approval.

---

## 1. Hardware & Toolchain

- **OS / Shell**: Windows 10/11 (PowerShell 5.1; do NOT assume `&&`/`||` or POSIX commands).
- **CPU / GPU**: Intel i7-8850H | **NVIDIA Quadro P1000 (4 GB VRAM, 3,403 MB WDDM budget, NO RTX / NO hardware RT)**.
- **Build Toolchain**: Visual Studio 2022 (`vcvars64.bat`, `cmake`, `ninja`), LunarG Vulkan SDK `1.4.363.0` (`C:\VulkanSDK\1.4.363.0`, `glslc`, `VK_LAYER_PATH` validation layers). Auto-discovered by `orchestrator/parallel_runner.py`.
- **Runtime Tools**: Python 3.13, FFmpeg (`libx264`, `aac`, `loudnorm`, `cas`), optional Blender 5.3 dynamic Intel OIDN v2.5.0 (`OpenImageDenoise.dll`).

---

## 2. Non-Negotiable Quality & Engine Guardrails

1. **Zero Vulkan Ray-Tracing Extensions**: Standard rasterization + compute ONLY. Never enable `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_query`, or `VK_KHR_acceleration_structure`. The only optional device extension allowed is `VK_EXT_memory_budget`.
2. **Strict `< 3.2 GB` Peak VRAM Ceiling**:
   - Always pass `--vram-limit 3.0` and verify `vram_report.json` (`peak_mb`, `peak_device_local_mb`, `device_local_budget_mb`, `driver_heap_usage_peak_mb`, `validation_errors`, `enabled_device_extensions`).
   - All GPU textures MUST be **<= 2K (`2048px`) BC7 `.ktx2`** (verified via `check_ktx2_bc7`).
   - Film 01 single-process baseline peak: **190.67 MB** (~381 MB 2-wide parallel << 3.2 GB).
3. **Zero Vulkan Validation Errors**: Always render and verify with `--validation --fail-on-validation-error`; `0` errors and `0` warnings required.
4. **Zero Overlays / Watermarks / HUD Text**: Always pass `--no-overlays` to `build_and_run.py` and set `"no_overlays": true` in manifests (`engine_core.exe` itself never renders HUD/overlays and does not accept `--no-overlays`). On contact sheets (`storyboard_contact_sheet.png`), place captions **only** in dark footer bars outside the rendered frame tiles.
5. **Studio Quality Bar — Ghost-of-Tsushima 3D Worlds + Pure-Python 3D Characters/Animals + Multi-View AI Texturing (Mandatory Pipeline — see `PIPELINE.md`)**:
   - **Never drop below Film 01's benchmark** (`output/film_01/03_storyboard/storyboard_contact_sheet.png`, `output/film_01/02_assets/env_wide.png`) or the project's own Gate 1 look-dev (`env_lookdev.png`, `char_design_sheet.png`).
   - **ZERO Untextured Placeholder Boxes**: NEVER pass empty `{}` texture dicts to `_mat_entry(...)` for architectural, interior, or environment meshes. Every visible surface (walls, plazas, corridors, wood, concrete, stone, glass, metal, fabrics) MUST carry real `<= 2K` BC7 PBR `albedo + normal + ORM` maps (`multiview_texturing/` baked maps, `assets.material_ktx2(assets.material(...))`, or multi-scale procedural PBR with `pom_scale`). Every world MUST layer foreground/midground/background depth, atmospheric fog/volumetric shafts, and — for exterior/park/nature/advanced-sci-fi spaces — full engine capabilities: spline/pure-Python hero trees, GPU wind-swept grass (`grass.enabled: true` on cleared `.hmap`), drifting GPU particles (`foliage_particles.enabled: true`), and octahedral impostors.
   - **ZERO Ugly 3D Primitives, ZERO Crude Clipart Polygons, ZERO Frozen Statue Poses**:
     - **Layer 1 (Look-Dev Art)**: Generate 2.5D parallax far background matte (`bg_matte_far.png` -> KTX2), painterly fabric tile (`tex_fabric_painterly.png`), and studio-illustrated character turnaround sheet (`char_design_sheet.png`).
     - **Layer 2A (Pure-Python 3D Characters, Animals & Set + `multiview_texturing/` — Mandatory Default)**:
       - Build humans in pure Python (`orchestrator/char_sdf_kit.py`, `orchestrator/custom_char.py`, `orchestrator/py_char_3d_skeleton.py`, `multiview_texturing/character_builder.py`: closed beveled garments with `0` open edges, SDF hair with `0` brow hits, soft 2-bone IK `floor >= -5 mm`, Verlet `.vcache`s, SDF facial emotions) and animals/creatures via `orchestrator/py_creature_3d_rig.py` (`CreatureRig3D`: 35-bone SDF rig, 4-leg analytical IK, Verlet tail).
       - Texture all hero characters, animals, and set props through `multiview_texturing/` (`xatlas` UV unwrap preserving `JOINTS_0`/`WEIGHTS_0` -> headless 6-view clay + `R32F` Z-buffers -> Neon Banana Pass A diffuse + Pass B `#8080FF` normal -> Z-buffer UV projection + `>= 16 px` seam dilation -> PBR `.glb` -> `<= 2K` BC7 `.ktx2`).
     - **Layer 2B (2D Studio-Illustrated Acting Plates — Optional Fallback Only When Explicitly Requested)**: Only if the user explicitly asks for 2D cards, use studio-illustrated 2D character plates matching `char_design_sheet.png` (NEVER raw OpenCV `cv2.fillPoly` polygons, and NEVER frozen poses), chroma-keyed with spill suppression, 12 px RGB edge bleed, and convex `distance_transform_edt` normal maps -> `<= 2K` RGBA BC7 `.ktx2` on `alpha_mask: true`, `char_shading: true` cards.
     - **Layer 3 (Unified Vulkan 1.3 Cinema Rendering)**: Ghost of Tsushima 3-step character toon/painterly shading (`char_shading: true`, warm terminator + directional nose shadow + golden Fresnel rim), `cinema_overhaul_v2` ACES Filmic look (cool-teal/warm-amber split-toning, Kodak halation, anamorphic bloom, 1-bounce SSGI, GTAO, contact shadows), 196k GPU grass, 16k GPU particles, hero trees, and physical **8x sub-frame 180-deg shutter** (`subframes: 8`, `motion_blur.enabled: false`).
   - **Mandatory Benchmark Self-QA Before Every Gate**: Before showing Gate 2 or Gate 3 renders to the user, inspect rendered PNGs side-by-side against `output/film_01/03_storyboard/storyboard_contact_sheet.png` and the current film's `01_lookdev/env_lookdev.png` & `char_design_sheet.png`. Reject and rebuild immediately if any set looks flat/untextured/boxy or any character looks stiff/off-model/clipart.
6. **Mandatory 3 Approval Gates (Never Skip!)**:
   - **Gate 1 (Look-Dev)**: Present environment look-dev, `bg_matte_far.png`, `tex_fabric_painterly.png`, and `char_design_sheet.png`. **STOP & wait for user approval.**
   - **Gate 2 (Asset Assembly & Still Previews)**: Render & visually inspect `env_wide.png`, `char_closeup_front_34.png`, `char_emotions_2x2.png`, `char_in_env.png` (`--subframes 8 --no-overlays`). **STOP & wait for user approval.**
   - **Gate 3 (Storyboard & Contact Sheet)**: Produce `storyboard.json` (exact `1,440` frames = `60.0 s` @ 24 FPS), render 10 clean stills (`--subframes 2`) + labeled 2x5 `storyboard_contact_sheet.png`. **STOP & wait for user approval before rendering any Phase 4 video.**
7. **Real Royalty-Free Audio Standard**:
   - Use **100% real Mixkit music & SFX** (`https://mixkit.co/`, Mixkit Free License) stored in `assets/audio/mixkit/` — zero synthetic oscillators or synthetic noise.
   - Sync to exact `storyboard.json` shot & SFX timestamps, peak-align impacts, and master via 2-pass FFmpeg EBU R128 `loudnorm` (`-14.0 LUFS` target, `-1.0 dBTP` ceiling, `48 kHz` stereo 16-bit PCM, `0` clipped samples).
   - Always preserve all third-party entries (**CC0 Poly Haven + MIT code refs + Mixkit audio**) in `assets/attribution_log.txt` and `orchestrator/asset_pipeline/manager.py`.
8. **Safety & Git Hygiene**:
   - Ask explicit user approval before deleting files, installing system software, spending money, or publishing externally.
   - **NEVER run `git add -A`**. Keep `assets/audio/`, `assets/cache/`, `assets/library/`, `assets/sources/`, `assets/asset_index.json`, `tmp_refs/`, and `output/` unstaged/untracked. Stage only clean source, skill, preset, test, and attribution files.
9. **3D Multi-View AI Texturing & UV Projection Standard (`multiview_texturing/` + Inbuilt Neon Banana)**:
   - **Decompose & Unwrap**: Load `.glb`/`.gltf`/`.obj`/`.fbx` scenes via `multiview_texturing/scene_decomposer.py` into `HERO_PROP` vs `TERRAIN_SURFACE` (preserving world transforms) or generate rigged humanoids via `character_builder.py`; unwrap missing/overlapping UVs on CPU with `xatlas` (always remapping `JOINTS_0`/`WEIGHTS_0`).
   - **Headless Clay & Depth**: Render 6-view (`FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP_FRONT_3Q`, `TOP_BACK_3Q`) + optional `3.0x`-weighted `CLOSEUP` `#808080` matte-clay/SSAO 3×2 contact sheets (`1536x1024`, 4 px black borders) and exact linear Z-buffers (`R32F`) via `clay_renderer.py` (`--dry-run-clay`).
   - **Paint & Normals via Inbuilt Neon Banana**: Use Antigravity's inbuilt `image-generator` subagent (Neon Banana) for Pass A (flat shadow-free diffuse albedo 3×2 sheet + `CLOSEUP` + seamless `1:1` terrain) and Pass B (1:1 pixel-aligned `#8080FF` OpenGL normal maps), staging outputs as `.png` under `<paint_dir>/<asset_name>/` and feeding `--paint-dir` (or using `NanoBananaPainter` / `gemini-nano-banana-3` when a billed `GEMINI_API_KEY` is configured).
   - **Bake, Pack & Inspect**: Project multi-view paints back onto `<= 2K` (`2048px` hero / `1024px` minor/terrain) UV atlases via `uv_baker.py` (Z-buffer occlusion test + `(dot(-view_dir, N)^2) * priority_weight` + `>= 16px` `distance_transform_edt` seam dilation), export PBR `.glb` via `glb_assembler.py`, and visually verify with `render_textured_preview_sheet()`.

---

## 3. Verified Commands (Windows PowerShell)

### Build Engine (C++20 / Vulkan 1.3 + GLSL Shaders)
```powershell
# Preferred: auto-discovers VS 2022, Ninja, Vulkan SDK 1.4.363.0, and optional OIDN
python -c "from pathlib import Path; from orchestrator.parallel_runner import configure_and_build; print(configure_and_build(Path('engine_core'), Path('engine_core/build')))"

# Direct VS 2022 + Ninja rebuild
cmd /c "`"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat`" && cmake -S engine_core -B engine_core/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build engine_core/build"
```

### Automated Verification Suite (84 Tests — Must Stay 84/84 PASS)
```powershell
python tests/verify_character_gates.py     # 32/32: SDF solids, floor, brow clearance, CIE L* creases, VCAC
python tests/verify_destruction.py         # 34/34: Jolt v5.2.0 fracture, bond graphs, anchor stability, plastic denting & BC7
python tests/verify_geometry_scaling.py    # 18/18: octahedral impostors, meshlets, BC7 <=2K, VRAM ceiling
```

### Single-Shot Production Render (Quadro P1000 Safe)
```powershell
$env:VK_LAYER_PATH = "C:\VulkanSDK\1.4.363.0\Bin"
.\engine_core\build\engine_core.exe `
  --scene output/film_01/04_renders/manifests/shot_01.json `
  --root . --shaders engine_core/build/shaders `
  --out output/film_01/04_renders/shot_01 `
  --report-dir output/film_01/04_renders/reports/shot_01 `
  --subframes 8 --shutter-angle 180 `
  --validation --fail-on-validation-error --vram-limit 3.0
```
*(2 concurrent `engine_core.exe` workers peak at ~381 MB combined << 3.2 GB and cut 1,440-frame render wall time to ~15 min.)*

### Final 1080p Master Encode (Lanczos + CAS, Rec.709, CRF 16 + Mixkit Audio)
```powershell
ffmpeg -y -f concat -safe 0 -i output/film_01/04_renders/concat_1440.txt `
  -i output/film_01/04_renders/film01_mixkit_audio.wav `
  -vf "scale=1920:1080:flags=lanczos,cas=strength=0.22,fade=t=in:st=0:d=0.4,fade=t=out:st=58.8:d=1.2,format=yuv420p" `
  -c:v libx264 -preset slow -crf 16 -color_primaries bt709 -color_trc bt709 -colorspace bt709 `
  -c:a aac -b:a 256k -ar 48000 -ac 2 -shortest -movflags +faststart `
  output/film_01/final_short_film_60s.mp4
```

### Multi-View AI Texturing (`multiview_texturing/` + Neon Banana)
```powershell
python multiview_texturing/tests/test_pipeline.py
python multiview_texturing/main.py --mode character --dry-run-clay --out multiview_texturing/out/hero_dry.glb
python multiview_texturing/main.py --mode character --paint-dir multiview_texturing/out/neon_banana_paints/hero_character --out multiview_texturing/out/hero_neon_banana.glb
python multiview_texturing/main.py --mode set --input raw_set.glb --paint-dir multiview_texturing/out/neon_banana_paints --out multiview_texturing/out/textured_set.glb
```

---

## 4. Concise Repository Map

| Path | Role |
|---|---|
| `PIPELINE.md` | **Canonical 4-phase, 3-gate production pipeline** (read first every session; pure-Python 3D + `multiview_texturing` default) |
| `.agents/skills/tsushima-short-film/SKILL.md` | Full 4-phase gated short-film production runbook & solved gotchas |
| `engine_core/src/` & `engine_core/shaders/` | C++20/Vulkan 1.3 renderer, `face_sdf.frag`, `lighting.comp` (3-step char shading + warm terminator + 2.5D `bg_matte`), Jolt v5.2.0 `DestructionRenderer.*` / `FractureTools.*` / `DebrisPhysics.*`, `coastal_shallow_water.comp` (`"coastal_shoreline": true`), `VertexCacheLoader`, GPU grass & maple particles |
| `orchestrator/char_sdf_kit.py` | Pure-NumPy SDF Surface Nets, `sheet()`, `braid()`, `Clip`, soft 2-bone IK, CIE `L*` curvature fold baker |
| `orchestrator/custom_char.py` | Editable `CHAR_CONFIG` stylized ronin geometry, 18-joint rig, Verlet back hair, `VCAC` baker |
| `orchestrator/nedo_cloth_baker.py` | Vectorized XPBD/Verlet scarlet scarf & cloak `.vcache` baker (24f pre-roll, 18-bone capsule collisions) |
| `orchestrator/emotions.py` | 14-parameter facial emotion presets & dense 48 Hz blink/saccade keyframe generator |
| `orchestrator/director_kb.json` | Camera presets (`24mm`–`85mm`, Dutch cant, shake, orbit), pacing & biome lighting knowledge base |
| `orchestrator/asset_pipeline/manager.py` | Content-hash asset cache, BC7 `<=2K` KTX2 encoder, `ronin_fabric_materials()`, attribution persistence |
| `orchestrator/stage_film01_phase2.py` | Film 01 Phase 2 asset assembly, cleared heightmaps & Gate 2 still stager |
| `orchestrator/film01_storyboard.py` | Film 01 Phase 3 10-shot `storyboard.json`, preview manifest stager & 2x5 contact-sheet stitcher |
| `orchestrator/film01_phase4.py` | Film 01 Phase 4 full-length 1,440f `.vcache` baker (incl. uphill IK walk & 180-deg orbit) & manifest stager |
| `orchestrator/film01_audio_mix.py` | 100% real Mixkit 11-track beat-synced mixer & 2-pass EBU R128 mastering engine |
| `presets/looks/` | Look presets (`crimson_autumn.yaml`, `golden_temple.yaml`, `storm_duel.yaml`, `cinema_overhaul_v2.yaml`, `bullet_time_cinema.yaml`, etc.) |
| `assets/attribution_log.txt` | Persistent CC0 Poly Haven + MIT + Mixkit third-party attribution ledger |
| `multiview_texturing/` | Headless Python/ModernGL/xatlas multi-view clay rendering, Neon Banana (`--paint-dir` / `gemini-nano-banana-3`) albedo+normal projection, UV baking, and `.glb` exporter |
| `scene_char_pipeline/` | Scene + character concept → 3D stage, 5 gated phases (`python -m scene_char_pipeline --phase N`); runbook in its `README.md`, skill `.agents/skills/scene-char-pipeline/` |
| `_archive/` | Moved-aside unused files (never deleted); each dated folder has a `MANIFEST.md` with restore commands |

---

## 5. Scene + Character Pipeline (`scene_char_pipeline/`)

- **Phases**:
  1. gflow perception passes.
  2. Sculta environment + props and the clay → paint → bake loop (`multiview_texturing`).
  3. Rigged, animated character on Google Colab (`colab/phase3_character.ipynb`).
  4. Clay Graph OpenUSD stage + C# behaviours.
  5. WebGPU lighting + debug overlay.
- **Approval gate after every phase**: present `output/scene_char_pipeline/phaseN/phaseN_contact.png` and **STOP** until the user approves.
- **Images 1K only, never upscale.** Every gflow generation spends credits, so confirm first. Harvest timed-out Flow i2i jobs from the project page (`scene_char_pipeline/common/harvest_flow_project.py`).
- **Textures ≤ 1K** with BC7 `.ktx2` copies; contact-sheet captions only in dark footer bars.
- **Tools**:
  - gflow MCP (Flow images);
  - Sculta MCP (props);
  - Clay Graph MCP (needs the app open);
  - Google Colab for Phase 3: A100 or L4, never T4; needs an `HF_TOKEN` Colab secret with access to the gated DINOv3 model. The user must click the Drive popup and file pickers.
- Outputs stay in `output/scene_char_pipeline/` (untracked).
