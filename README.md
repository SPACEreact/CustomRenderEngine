# CustomRenderEngine — Headless C++20 / Vulkan 1.3 Cinema & Stylized Short-Film Studio

A modular, self-bootstrapping **C++20 / Vulkan 1.3 / Python 3.13** offline cinema rendering engine and AI-orchestrated short-film studio engineered for **4 GB discrete GPUs** (verified on NVIDIA Quadro P1000 — `< 3.2 GB` hard VRAM ceiling, **0 Vulkan ray-tracing extensions**, **0 validation errors**).

---

## Open as an Antigravity Studio Project (Zero-Setup in Any Future Chat)

Open `C:\Users\lenovo\Downloads\video-kit\CustomRenderEngine` as your active workspace in **Google Antigravity**. Two version-controlled project customizations activate automatically:

- **[`AGENTS.md`](AGENTS.md)** — Always-on workspace rules enforcing hardware targets (Quadro P1000, VS 2022, Vulkan SDK `1.4.363.0`), `< 3.2 GB` VRAM ceiling, `0` RT extensions, `<= 2K` BC7 `.ktx2` textures, zero overlays, the 3-layer character quality bar, mandatory 3 approval gates, Mixkit audio standard, and git hygiene.
- **[`.agents/skills/tsushima-short-film/SKILL.md`](.agents/skills/tsushima-short-film/SKILL.md)** — On-demand workspace skill with the complete 4-phase gated production runbook (Look-Dev -> Gate 2 Stills -> Storyboard Contact Sheet -> 1,440-frame 8x Sub-Frame Render + Mixkit Audio Master) and all solved production gotchas.

Just open this workspace and say *"Start Film 02: ..."* or *"Tweak Film 01 character proportions and re-render S06"* — Antigravity automatically applies the full studio pipeline and stops at Gates 1, 2, and 3 for your review.

---

## Engine Architecture & Capabilities

| Subsystem | Code | Highlights |
|---|---|---|
| **C++20 / Vulkan 1.3 Core** | `engine_core/src/`, `engine_core/shaders/` | Headless deferred renderer, PCF sun shadows, GGX + GTAO + SSGI + screen-space contact shadows, physical **8x sub-frame 180-deg shutter accumulation**, volumetric smoke/fire + god rays, AgX / ACES tonemapping + 3D LUTs + halation + anamorphic bloom, optional dynamic Intel OIDN 2.5 denoise, multi-threaded async PNG writer, strict `VK_EXT_memory_budget` VRAM governor (`--vram-limit`). |
| **Ghost of Tsushima Stylized Engine** | `engine_core/shaders/lighting.comp`, `grass.*`, `foliage_particles.*`, `renderer.cpp` | 2.5D horizon parallax matte (`bg_matte` in `lighting.comp` + `renderer.cpp`), 196k GPU wind-swept pampas grass blades on RG16F terrain `.hmap`, 16k GPU swirling maple leaves, Catmull-Rom spline gnarled maple (`gen_maple_hero` v3), 3-step stylized character shading (`char_shading: true`, warm terminator + directional nose shadow + golden Fresnel rim), `presets/looks/crimson_autumn.yaml`. |
| **Custom Stylized Character, SDF Face & Cloth** | `orchestrator/custom_char.py`, `char_sdf_kit.py`, `nedo_cloth_baker.py`, `emotions.py`, `shaders/face_sdf.frag` | Pure-NumPy H-normalized SDF sculpting (`flat_capsule` hair crown, closed beveled `sheet()` garments, `braid()` cords, soft 2-bone leg IK, CIE `L*` curvature-baked `1024^2` BC7 fabric creases), 24-frame pre-rolled Verlet back-hair & scarlet scarf baked to binary `VCAC` `.vcache`, pure-GLSL 2D SDF facial emotion shader driven at 48 Hz with natural `~0.14 s` blinks & micro-saccades. |
| **Jolt Physics v5.2.0 Destruction & Deformation** | `engine_core/src/DestructionRenderer.*`, `FractureTools.*`, `DebrisPhysics.*`, `orchestrator/asset_pipeline/manager.py` | Cached pre-fractured convex chunks (`--fracture-mesh` -> `assets/library/fractures/`), structural bond-graph fracture (shattering ship hulls, collapsing bridges), GPU SSBO plastic impact denting/charring, buoyancy & secondary splinter/shockwave emitters. |
| **Dual-Cascade FFT & Coastal Ocean** | `engine_core/shaders/ocean_*`, `coastal_shallow_water.comp`, `coastal_common.glsl` | Dual-cascade (`120 m` swells + `18 m` wind ripples) Tessendorf FFT ocean, 4-point ship buoyancy + Kelvin wakes, plus opt-in `"coastal_shoreline": true` 512x256 FP16 shallow-water swash/foam solver, boulder deflection, and bio-optical depth palettes (`emerald`, `maldives`, `pacific`, `jade`, `nordic`). |
| **Geometry Scaling (No RT)** | `ImpostorBaker.cpp`, `MeshletManager.cpp`, `cluster_cull.comp` | 8x8 hemi-octahedral BC7/KTX2 impostors (`<= 2K` atlases) for foliage/background props + meshoptimizer GPU-culled meshlet LODs (`vkCmdDrawIndexedIndirect`) for hero meshes. |
| **Director KB & Mixkit Audio** | `orchestrator/director_kb.json`, `film01_audio_mix.py`, `post_production.py` | Reusable camera/lens/pacing KB, 100% real royalty-free Mixkit music & SFX beat-synced mastering (2-pass EBU R128 `-14 LUFS` / `-1.0 dBTP`), Lanczos+CAS 1080p Rec.709 `crf 16` muxing, and persistent third-party attribution ledger (`assets/attribution_log.txt`). |

---

## Verified Film 01 Benchmark (*Threshold of the Crimson Wind*)

Produced end-to-end through the 4-phase gated studio pipeline on **Intel i7-8850H + NVIDIA Quadro P1000 (4 GB VRAM)**:

| Metric | Verified Result |
|---|---|
| **Final Master** | `output/film_01/final_short_film_60s.mp4` (`1920x1080`, `24 FPS`, exact `1,440` frames / `60.000 s`, H.264 High Rec.709 `crf 16` Lanczos+CAS, `255.56 MiB`) |
| **Audio Master** | 11/11 real Mixkit music & SFX tracks (`output/film_01/04_renders/film01_mixkit_audio.wav`, `48 kHz` stereo, AAC `256 kbps`, `-13.50 LUFS`, `-1.00 dBTP`, `0` clipped samples) |
| **Peak VRAM** | **`190.67 MB`** single-process (`164.31 MB` device-local; `~381 MB` 2-wide parallel << `3.2 GB` ceiling) |
| **Vulkan Validation & RT** | **`0` errors, `0` warnings** across all 10 shots (`11,520` sub-frames); **`0` RT extensions** (`VK_EXT_memory_budget` only) |
| **Render Wall Time** | `14m 45s` (`885.3 s`) for all `1,440` frames @ `8x` sub-frames (`180°` shutter), 2-wide parallel on Quadro P1000 |
| **Automated Test Suite** | **`84/84` PASS** (`verify_character_gates.py` 32/32 + `verify_destruction.py` 34/34 + `verify_geometry_scaling.py` 18/18) |

---

## Quickstart & Common Workflows

### 1. Build & Verify (Windows PowerShell)
```powershell
# Auto-discover VS 2022, Ninja, LunarG Vulkan SDK 1.4.363.0 and build Release engine + GLSL shaders
python -c "from pathlib import Path; from orchestrator.parallel_runner import configure_and_build; print(configure_and_build(Path('engine_core'), Path('engine_core/build')))"

# Run full 84-test verification suite
python tests/verify_character_gates.py
python tests/verify_destruction.py
python tests/verify_geometry_scaling.py
```

### 2. Edit Hero Character Proportions, Garments, or Colors (`CHAR_CONFIG`)
All hero proportions (H-normalized to `H_REF = 1.78 m`), hair parameters, closed beveled garment dimensions, and PBR tints live in **`CHAR_CONFIG`** at the top of [`orchestrator/custom_char.py`](orchestrator/custom_char.py#L69-L105):

- **Proportions**: `height`, `head_ratio`, `jaw_taper`, `chin_sharpness`, `neck_taper`, `shoulder_width`, `ear_scale`
- **SDF Hair & Verlet Locks**: `bang_count`, `bang_length`, `hair_sdf_step`, `back_hair_strands`, `back_hair_length`
- **Beveled Garments & IK**: `haori_length`, `haori_thickness` (`>= 0.011 m`), `sleeve_flare`, `obi_width`, `scarf_length`, `hakama_fullness`, `enable_leg_ik`
- **Tints & Texture**: `skin_tint`, `hair_tint`, `haori_tint`, `tunic_hakama_tint`, `obi_tint`, `scarf_tint`, `fabric_texture`

After editing `CHAR_CONFIG`, validate and re-bake:
```powershell
python tests/verify_character_gates.py                    # Must stay 32/32 PASS
python -m orchestrator.film01_phase4 --root . --force     # Re-bake animated .vcache files & manifests
```

### 3. Start a New 60-Second Short Film (`film_02`)
1. Open this folder in Antigravity and describe your concept (setting, biome from `presets/looks/`, emotional arc, optional `"coastal_shoreline": true` beach/ocean or Jolt destruction beats).
2. Follow the 4-phase gated workflow in [`.agents/skills/tsushima-short-film/SKILL.md`](.agents/skills/tsushima-short-film/SKILL.md):
   - **Phase 1 (Gate 1)**: Approve look-dev art (`output/film_02/01_lookdev/`).
   - **Phase 2 (Gate 2)**: Approve 4 still previews (`env_wide`, `char_closeup_front_34`, `char_emotions_2x2`, `char_in_env`).
   - **Phase 3 (Gate 3)**: Approve `storyboard.json` (10 shots, `1,440` frames) & 2x5 `storyboard_contact_sheet.png`.
   - **Phase 4**: Bake full-length `.vcache`s, render 2-wide @ 8x sub-frames on Quadro P1000, mix real Mixkit music & SFX, and mux `output/film_02/final_short_film_60s.mp4`.

### 4. Script-Driven Pipeline Entry Point (General Videos)
```powershell
python build_and_run.py scripts/the_last_light.txt --vram-limit 3.0 --validation --no-overlays
```
See `scripts/` for naval battle, bridge/ship destruction, bullet-time, and coastal shoreline examples, and `presets/looks/` for all 11 calibrated color/atmosphere presets.

---

## Project Layout

```text
CustomRenderEngine/
├── AGENTS.md                                      # Auto-loaded Antigravity workspace studio rules
├── .agents/skills/tsushima-short-film/SKILL.md    # Reusable 4-phase gated short-film runbook
├── engine_core/                                   # C++20/Vulkan 1.3 renderer, GLSL shaders, CMake
├── orchestrator/                                  # Python orchestration, character SDF/cloth/emotions, Film 01 scripts, Mixkit mixer
├── presets/looks/                                 # 11 calibrated look & biome YAML presets
├── scripts/                                       # Example text-to-video scripts
├── tests/                                         # 84 automated QA gates (character, destruction, geometry scaling)
├── assets/attribution_log.txt                     # CC0 Poly Haven + MIT + Mixkit attribution ledger
└── build_and_run.py                               # General script-to-MP4 entry point
```
