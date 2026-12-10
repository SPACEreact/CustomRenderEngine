---
name: tsushima-short-film
description: >-
  Guides the complete 4-phase, 3-gate production workflow for creating or iterating on stylized
  60-second Ghost of Tsushima / anime short films in CustomRenderEngine (C++20 / Vulkan 1.3 on
  NVIDIA Quadro P1000). Use this skill whenever the user asks to create a new short film
  (e.g., film_02), adjust character proportions or outfits (CHAR_CONFIG), re-render shots,
  assemble storyboards/contact sheets, or mix real Mixkit music and SFX into a final 1080p master.
---

# Tsushima Stylized Short-Film Production Runbook

Reusable 4-phase, 3-gate studio workflow validated on **Film 01: *Threshold of the Crimson Wind*** (`output/film_01/final_short_film_60s.mp4`: `1920x1080`, `24 FPS`, exact `1,440` frames / `60.000 s`, `190.67 MB` single-process peak VRAM, `0` Vulkan validation errors, `0` RT extensions, 100% real Mixkit audio).

All hard guardrails in `AGENTS.md` apply at every step: `< 3.2 GB` VRAM ceiling (`--vram-limit 3.0`), `0` RT extensions, `<= 2K` BC7 `.ktx2` textures, `0` validation errors, zero overlays (`build_and_run.py --no-overlays` / manifest `"no_overlays": true`; `engine_core.exe` itself does not take `--no-overlays`), real Mixkit audio, and **strict STOP after Gates 1, 2, and 3**.

---

## Starting a New Film (`film_02` or higher)

Create a clean folder tree under `output/<film_id>/`:
```text
output/<film_id>/
├── 01_lookdev/      # Phase 1: env_lookdev.png, bg_matte_far.png, tex_fabric_painterly.png, char_design_sheet.png
├── 02_assets/       # Phase 2: Gate 2 still previews + manifests/ + reports/
├── 03_storyboard/   # Phase 3: storyboard.json, shot_01..10.png, storyboard_contact_sheet.png
└── 04_renders/      # Phase 4: manifests/, shot_01..10/, reports/, filmXX_mixkit_audio.wav
```

---

## Phase 1 — Look-Dev & Concept Art (STOP AT GATE 1)

1. Choose biome & look preset from `presets/looks/` (e.g., `crimson_autumn.yaml`, `golden_temple.yaml`, `storm_duel.yaml`, `golden_epic.yaml`; enable `"coastal_shoreline": true` in `ocean` if the film has a beach/shoreline).
2. Generate four clean, zero-text look-dev art assets into `output/<film_id>/01_lookdev/`:
   - `env_lookdev.png`: key establishing composition (sun angle, hero architecture, foliage palette).
   - `bg_matte_far.png`: seamless 2.5D far-horizon mountain/sky matte (encoded to `<= 2K` BC7 `.ktx2` via `assets.bg_matte(...)`).
   - `tex_fabric_painterly.png`: tileable hand-painted woven fabric albedo (feeds `assets.ronin_fabric_materials(...)` for CIE `L*` curvature-baked normal/ORM/albedo maps).
   - `char_design_sheet.png`: hero turnaround / face & garment reference.
3. **GATE 1 STOP**: Show all 4 look-dev images to the user and wait for explicit approval before moving to Phase 2.

---

## Phase 2 — Asset Assembly, Character Customization & Gate 2 Stills (STOP AT GATE 2)

1. **Customize Hero Character (`orchestrator/custom_char.py`)**:
   - Edit `CHAR_CONFIG` (all dimensions H-normalized to `H_REF = 1.78`): `head_ratio`, `jaw_taper`, `chin_sharpness`, `shoulder_width`, `bang_count`, `bang_length`, `back_hair_strands`, `haori_length`, `haori_thickness` (`>= 0.011 m` closed beveled sheet), `sleeve_flare`, `obi_width`, `scarf_length`, `hakama_fullness`, and PBR tints (`skin_tint`, `hair_tint`, `haori_tint`, `tunic_hakama_tint`, `obi_tint`, `scarf_tint`, `fabric_texture`).
   - Verify all 32 geometry/shading gates pass:
     ```powershell
     python tests/verify_character_gates.py
     ```
     Required: `0` open edges & positive signed volume on `char_skin` & `char_haori`, `floor >= -5.0 mm`, `0` brow hits, `PAINTSTATS` crease contrast, and exact `VCAC == GLB` vertex parity.
2. **Stage Phase 2 Assets & Still Manifests** (reference: `orchestrator/stage_film01_phase2.py`):
   - Encode `bg_matte_far.png` and CIE `L*` curvature-baked `1024^2` BC7 character fabric KTX2 maps.
   - Generate cleared heightmap (`_write_cleared_heightmap`) around the hero feet and camera sightline so tall grass flanks the character without poking through garments or lens.
   - Render the 4 Gate 2 still previews with `engine_core.exe --subframes 8 --validation --fail-on-validation-error --vram-limit 3.0` (manifests set `"no_overlays": true`):
     - `env_wide.png`, `char_closeup_front_34.png`, `char_emotions_2x2.png`, `char_in_env.png`.
3. **Visually Inspect Every Still** (`read_file` on each PNG) and verify `vram_report.json` (`< 3.2 GB`, `0` validation errors, `0` RT extensions).
4. **GATE 2 STOP**: Present all 4 Gate 2 still previews to the user and wait for explicit approval before Phase 3.

---

## Phase 3 — Storyboarding & 10-Shot Contact Sheet (STOP AT GATE 3)

1. **Author `storyboard.json`** (reference: `orchestrator/film01_storyboard.py` + `orchestrator/director_kb.json`):
   - Define contiguous shots covering exact **`0..1439` (`1,440` frames = `60.000 s` @ 24 FPS)** with `0` gaps/overlaps.
   - Each shot MUST specify `camera` (`preset`, `focal_length_mm`, `aperture_fstop`, `dutch_deg`, `start`/`end`/`keyframe`), `character` (`visible`, `pose_keyframes`, `root_path`, `face_emotion_curve`), `environment` (`wind_speed`, `gust_strength`, `leaf_density`, `sun_dir`, `heightmap_mode`), and `sfx` timestamps.
2. **Stage & Render Fast Preview Keyframes** (`1280x720`, `subframes: 2`, `frame_count: 1`, `no_overlays: true`):
   ```powershell
   python -m orchestrator.film01_storyboard --root .
   # Render manifests/shot_01..10.json via engine_core.exe --out ... --report-dir ... --subframes 2 --validation --fail-on-validation-error --vram-limit 3.0
   python -m orchestrator.film01_storyboard --root . --stitch
   ```
   `--stitch` saves clean zero-text `shot_01.png`..`shot_10.png` and builds the labeled 2x5 `storyboard_contact_sheet.png` (captions strictly inside dark footer bars beneath each tile).
3. **Visual QA**: Inspect `storyboard_contact_sheet.png` and any tight/low-angle shots individually to catch near-lens grass/branch occlusion before Phase 4.
4. **GATE 3 STOP**: Present the contact sheet and shot list to the user. **Do NOT render any Phase 4 video until Gate 3 is approved.**

---

## Phase 4 — Full-Length Baking, Parallel Vulkan Render, Mixkit Audio & 1080p Master

### Step 4A — Full-Length Per-Shot Animation Baking & Manifests
Reference: `orchestrator/film01_phase4.py`:
- Build shared hero `.glb`s once (`filmXX_p4_{ronin,scarf}.glb`) and run solid/brow gates.
- Bake per-shot `.vcache`s (`assets/cache/<film>_p4_<shot>_{ronin,scarf}.vcache`) with:
  - **24-frame Verlet pre-roll** on back-hair & scarf so frame 0 starts streaming organically with zero snap.
  - **`frame_count + 2` tail frames** so 8x sub-frame shutter on the final frame interpolates cleanly without clamping.
  - **World-to-local wind rotation** (`Ry(-cyaw)`) so scarf & hair blow in the exact same world direction as the GPU grass and falling maple leaves.
  - **Dedicated cleared `.hmap` corridors** (`grass_dens = 0.0`) along every moving camera track (walk tracking rails, Dutch push paths, 180-deg orbits).
  - **Dense 48 Hz `face_emotions`** with natural `~0.14 s` asymmetric blinks and micro-saccades (`orchestrator/emotions.py`).
  - **Exact `VCAC` verification**: header `vertCount == glb_total_vertices`, byte size `== 24 + frames * verts * 12`, `0` NaN/Inf, grounded feet `>= -5.0 mm` against actual terrain surface.

### Step 4B — Full 1,440-Frame Vulkan Render (Quadro P1000)
1. Benchmark `shot_01.json` solo first (`engine_core.exe --scene ... --out ... --report-dir ... --subframes 8 --shutter-angle 180 --validation --fail-on-validation-error --vram-limit 3.0`) and confirm `vram_report.json` (`~180–191 MB` peak, `0` errors).
2. Render remaining shots **2-wide concurrently** (`~381 MB` combined << `3.2 GB` ceiling; ~14–16 min total for all 1,440 frames / 11,520 sub-frames on Quadro P1000). Save each shot's `vram_report.json` under `output/<film_id>/04_renders/reports/shot_XX/`.

### Step 4C — Real Mixkit Music & SFX Audio Mix
Reference: `orchestrator/film01_audio_mix.py`:
1. Download royalty-free Mixkit music & SFX (`https://mixkit.co/`) into `assets/audio/mixkit/` (keep untracked in git).
2. Register all Mixkit tracks (Title, URL, Mixkit Free License) in `assets/attribution_log.txt` and preserve them inside `orchestrator/asset_pipeline/manager.py` (`AssetManager.save()`) alongside the 5 CC0 Poly Haven + 2 MIT entries.
3. Mix 100% real Mixkit recordings synced directly to `storyboard.json` shot timestamps:
   - Detect exact transient peak of trailer whoosh/impact clips (`np.argmax`) and offset start time so the hit lands on the exact cut frame (e.g., `39.000 s` for S08).
   - Trim silent tails from storm-wind recordings before equal-power cosine crossfade looping.
   - Soft-tame isolated single-sample transient spikes (e.g., quiet grass footsteps boosted in gain) with smooth `tanh` headroom before mastering.
   - Master with 2-pass FFmpeg EBU R128 `loudnorm` (`I=-14.0:TP=-1.0:LRA=11.0`) to exact `60.000000 s` (`2,880,000` samples @ `48,000 Hz`, stereo `pcm_s16le`, `0` clipped samples).
   - Verify with `ffprobe`, `volumedetect`, and per-act RMS contrast (confirming calm/stillness dip vs climax swell).

### Step 4D — Final 1080p Master Mux & Final QA
1. Build a `concat_1440.txt` frame list (`duration 0.0416666667` across all 1,440 PNGs in `shot_01..10`) and encode with FFmpeg (`scale=1920:1080:flags=lanczos,cas=strength=0.22`, subtle `0.4 s` fade-in / `1.2 s` fade-out, `libx264 -preset slow -crf 16`, Rec.709 `bt709`, `aac 256k 48 kHz stereo`, `+faststart`) into `output/<film_id>/final_short_film_60s.mp4`.
2. Verify final MP4 via `ffprobe` (exact `1920x1080`, `24/1 fps`, `1,440` frames, `60.000 s` video & audio, `bt709`, `0` clipping) + visually inspect decoded frames from the MP4.
3. Run the 84-test regression suite (`verify_character_gates.py`, `verify_destruction.py`, `verify_geometry_scaling.py`) and commit only clean source/attribution files (never `git add -A`).

---

## Iterating on Film 01 (Quick Recipes)

- **Edit character look/proportions**: Tweak `CHAR_CONFIG` in `orchestrator/custom_char.py` -> run `python tests/verify_character_gates.py` -> re-run `python -m orchestrator.film01_phase4 --root . --force` -> re-render only affected character shots -> re-mux.
- **Re-render a single shot** (e.g., `shot_05`): Edit camera/heightmap in `orchestrator/film01_phase4.py` -> re-stage -> run `engine_core.exe --scene output/film_01/04_renders/manifests/shot_05.json ...` -> re-mux `final_short_film_60s.mp4` (`~3 min`, no need to re-render the other 9 shots!).
- **Re-mix Mixkit audio**: Edit levels/timings in `orchestrator/film01_audio_mix.py` -> run `python -m orchestrator.film01_audio_mix --root .` -> stream-copy video (`-c:v copy -c:a aac -b:a 256k`) when re-muxing (`< 5 s`!).

---

## Production Pitfalls & Solved Gotchas (Do Not Re-Introduce!)

1. **`scene.cpp` schema strictness**: `debris` MUST be an object (`{"enabled": false}`), NEVER `[]` (crashes `nlohmann::json::value()`). Always include `"motion_blur": {"enabled": false, "strength": 0.0, "samples": 1}` alongside physical `"subframes": 8` — screen-space velocity blur smears 16k red maple leaves; physical 8x sub-frame shutter accumulation looks silky and sharp.
2. **Near-lens grass occlusion**: Tsushima pampas blades reach `1.65 m` tall. Any camera under `1.7 m` high MUST use a dedicated cleared `.hmap` (`grass_dens == 0.0` within `>= 2.0–3.4 m` of every camera key along walk rails, Dutch pushes, and 180-deg orbits). Always assert `max_gd == 0.0` at all camera keys before launching GPU renders.
3. **Uphill terrain & 2-bone IK grounding**: `renderer.cpp` does not translate non-ocean static draws via `velocity`. Bake walking root displacement directly into the `.vcache` (`S02`), evaluate terrain across all 4 corners of each waraji sandal (heel `-0.07 m` to toe `+0.21 m`, width `±0.055 m`) so hillside slopes never clip toes, and give the pelvis ~`4.8 cm` crouch headroom so legs never over-extend.
4. **`evalCamera` ease warping**: `scene.cpp::evalCamera` applies `u_ease = 0.7 * smoothstep(u) + 0.3 * u` plus Catmull-Rom interpolation. For synced lateral tracking (`S02`), place camera keys at `t_warped = u_ease(u) * dur` so camera and walking character stay locked to `< 1 cm`. For circular orbits (`S09`), use `>= 17` keys so Catmull-Rom traces a true smooth arc instead of cutting chords.
5. **Handheld `shake` amplitude**: `scene.cpp` multiplies `shake * 0.35 m` directly onto `cam.pos`. Keep `shake` in `0.02–0.11` (never `> 0.30` on close-ups or OTS shots, or the camera can clip into the character's head/shoulder).
6. **Per-shot cloth wind envelopes**: Do not rely on `nedo_cloth_baker.py`'s legacy hardcoded 63%-progress rage wind surge on calm/stillness shots; use explicit per-shot `wind_env` tuples (`(0.80, 0.65)` on stillness, `(1.30, 1.52)` on gale climax) plus 24-frame Verlet pre-roll and `+2` tail frames.
7. **Mixkit audio mastering**: Check waveform onset/peak times before placing impact SFX (`mixkit-movie-trailer-whoosh-hit-2919.wav` peaks at `3.170 s`, NOT `0.0 s`!), trim silent tails before looping storm wind, and tame spiky transient SFX so 2-pass `loudnorm` hits `-14 LUFS` / `-1.0 dBTP` with `0` clipped samples.
8. **Attribution preservation**: `AssetManager.save()` rewrites `assets/attribution_log.txt` from `self.credits`. Always register durable MIT + Mixkit entries inside `AssetManager.save()` in `orchestrator/asset_pipeline/manager.py` so staging a new shot never wipes previous credits.
9. **ZERO Untextured Set-Pieces & Ghost-of-Tsushima 3D World Standard**: Never pass `{}` to `_mat_entry(...)` for environment/interior/architectural meshes. Every surface MUST have real BC7 `<= 2K` PBR maps (`albedo` + `normal` + `ORM` + `pom_scale`), architectural depth/mullions/props, atmospheric volumetric mist/light shafts, and full engine foliage (`maple_hero`, GPU grass on cleared `.hmap`, drifting `foliage_particles`, impostors) wherever nature/park/advanced sci-fi spaces appear. Always benchmark Gate 2/3 stills directly against `output/film_01/03_storyboard/storyboard_contact_sheet.png` and the film's own `01_lookdev/env_lookdev.png` before presenting.
10. **Maximum-Acting 2D Anime Characters in 3D Vulkan (Never Raw OpenCV Clipart or Frozen Statues)**: When directing films with 2D anime characters for maximum acting, NEVER hand-draw characters from crude OpenCV polygons (`cv2.fillPoly`) and NEVER freeze characters in one stiff A-pose across shots. Use studio-illustrated 2D character acting plates matching `char_design_sheet.png` (per-shot acting poses & supporting cast), chroma-keyed in Python (spill suppression + 12 px RGB edge bleed + convex `distance_transform_edt` 2D-to-3D normal map -> `<= 2K` RGBA BC7 `.ktx2`), mounted on camera-facing `alpha_mask: true`, `char_shading: true` cards so they inherit real 3D Vulkan lighting, Fresnel rim light, fog, and shadows.
