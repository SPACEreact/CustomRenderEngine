# CustomRenderEngine — Canonical Production Pipeline

> **Rule #0:** Read this file first in every session. When the user changes the pipeline, update `PIPELINE.md` in place first, sync `AGENTS.md` and `C:\Users\lenovo\.gemini\GEMINI.md`, and push to `SPACEreact/CustomRenderEngine` upon approval.

---

## Phase 1 — Look-Dev & Concept Art (`Gate 1 — STOP & Approve`)
- Generate 4 clean, zero-text PNGs in `output/<film_id>/01_lookdev/` via Neon Banana (`image-generator`):
  1. `env_lookdev.png` — key establishing shot showing all set zones and lighting mood.
  2. `bg_matte_far.png` — seamless 2.5D far-horizon sky & landscape matte (`<= 2K` BC7 `.ktx2`).
  3. `tex_fabric_painterly.png` — flat, even-lit `1:1` seamless tileable painterly surface/fabric base.
  4. `char_design_sheet.png` — cast turnaround sheet (all humans + animals, consistent style/proportions).
- **STOP** and wait for explicit user approval.

## Phase 2 — Pure-Python 3D Modeling + Multi-View AI Texturing (`Gate 2 — STOP & Approve`)
1. **Pure-Python 3D Characters & Animals (Default — NO 2D cards unless explicitly requested):**
   - **Humans:** watertight rigged 3D SDF/procedural meshes (`orchestrator/char_sdf_kit.py`, `custom_char.py`, `py_char_3d_skeleton.py`, `multiview_texturing/character_builder.py`) — 17–23 bones, 2-bone IK (`floor >= -5 mm`), closed garments (`0` open edges), SDF hair (`0` brow hits), Verlet `.vcache`.
   - **Animals / Creatures:** pure-Python 35-bone SDF rigged creatures (`orchestrator/py_creature_3d_rig.py`, `CreatureRig3D`) — smooth Surface Nets anatomy, 4-leg analytical 2-bone IK, Verlet tail, facial emotions & locomotion.
2. **Pure-Python 3D Set & Hero Props:** Build the unified 3D environment, architecture, trees/fruit, hero props, and cleared `.hmap` terrain in pure Python — zero untextured placeholder boxes.
3. **Multi-View AI Texturing (`multiview_texturing/` + Neon Banana) on all hero characters, animals, and set props:**
   - `xatlas` CPU UV unwrap (preserving/remapping `JOINTS_0` / `WEIGHTS_0`).
   - Headless 6-view (`3x2`, `1536x1024`) + optional 3x closeup `#808080` matte-clay & `R32F` linear Z-buffers (`clay_renderer.py --dry-run-clay`).
   - Neon Banana (`image-generator`) **Pass A** shadow-free diffuse albedo + **Pass B** pixel-aligned `#8080FF` OpenGL normal maps matching Gate 1 look-dev.
   - Z-buffer UV projection + `>= 16 px` `distance_transform_edt` seam dilation onto `<= 2K` (`2048px` hero / `1024px` minor/terrain) UV atlases (`uv_baker.py`) -> PBR `.glb` (`glb_assembler.py`) -> `<= 2K` BC7 `.ktx2` + preview QA.
4. **Vulkan 1.3 Gate 2 Stills:** Assemble with cleared `.hmap`, GPU grass, drifting particles, 2.5D `bg_matte`, and 3-step stylized shading (`engine_core.exe --subframes 8 --validation --fail-on-validation-error --vram-limit 3.0`, `< 3.2 GB` VRAM, `0` RT extensions, `0` validation errors, zero overlays). Inspect `env_wide.png`, character/animal closeups, and `char_in_env.png`.
- **STOP** and wait for explicit user approval.

## Phase 3 — Storyboard & Contact Sheet (`Gate 3 — STOP & Approve`)
- Author contiguous `storyboard.json` (cameras, focal lengths, character/animal action & emotion timelines, wind, lighting, SFX timestamps).
- Render preview frames (`--subframes 2`) + labeled `storyboard_contact_sheet.png` (captions **only** in dark footer bars outside tiles).
- **STOP** and wait for explicit user approval before rendering any video.

## Phase 4 — Full Animation Bake, Parallel Vulkan Render, Mixkit Audio & 1080p Master
- Bake per-shot `.vcache`s (24f Verlet pre-roll, `+2` tail frames, grounded IK, cleared `.hmap` corridors).
- Render in `engine_core.exe --subframes 8 --shutter-angle 180` (2-wide parallel safe on Quadro P1000, verify `vram_report.json`).
- Mix **100% real Mixkit music & SFX** (`assets/audio/mixkit/`, logged in `assets/attribution_log.txt`) synced to `storyboard.json`, 2-pass FFmpeg EBU R128 `loudnorm` (`-14.0 LUFS`, `-1.0 dBTP`, `48 kHz` stereo, `0` clipping).
- Encode 1080p Rec.709 `libx264` CRF 16 MP4 (`Lanczos` + `cas=0.22`), verify via `ffprobe` + frame QA.
