# CustomRenderEngine — Antigravity Studio Project Rules

This repository (`C:\Users\lenovo\Downloads\video-kit\CustomRenderEngine`) is a headless **C++20 / Vulkan 1.3 / Python 3.13** offline cinema rendering studio optimized for 4 GB discrete GPUs. Follow every rule below unconditionally in every conversation.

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
5. **NO Ugly 3D Bodies (Mandatory 3-Layer Hybrid Pipeline)**:
   - Never ship raw primitive/blobby characters or exposed joint seams.
   - **Layer 1 (Look-Dev Art)**: Generate 2.5D parallax far background matte (`bg_matte_far.png` -> KTX2), painterly fabric tile (`tex_fabric_painterly.png`), and character turnaround sheet (`char_design_sheet.png`).
   - **Layer 2 (Hero Character & Cloth)**: Editable H-normalized `CHAR_CONFIG` in `orchestrator/custom_char.py` + `orchestrator/char_sdf_kit.py`: closed beveled garments (`sheet()`, `0` open edges & positive signed volume on `char_skin` & `char_haori`), `flat_capsule` SDF hair crown (`0` brow hits), braided cords (`braid()`), soft 2-bone leg IK (`floor >= -5 mm`), CIE `L*` curvature-baked `1024^2` BC7 fabric crease maps, 24-frame pre-rolled Verlet hair & scarlet scarf (`orchestrator/nedo_cloth_baker.py`) baked into binary `VCAC` `.vcache`s, plus pure-GLSL 2D SDF facial emotion shader (`engine_core/shaders/face_sdf.frag` + `orchestrator/emotions.py` 48 Hz blinks/saccades).
   - **Layer 3 (Unified Rendering)**: Ghost of Tsushima 3-step character toon/painterly shading (`char_shading: true`, warm terminator + directional nose shadow + golden Fresnel rim), 196k GPU grass, 16k GPU maple leaves, spline maple (`gen_maple_hero` v3), and physical **8x sub-frame 180-deg shutter** (`subframes: 8`, `motion_blur.enabled: false`).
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

---

## 4. Concise Repository Map

| Path | Role |
|---|---|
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
