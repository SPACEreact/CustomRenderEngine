---
name: scene-char-pipeline
description: >-
  Runs the 5-phase gated "scene + character concept image -> 3D stage" pipeline in
  CustomRenderEngine. Phases: gflow perception passes, Sculta environment and props with
  clay-to-texture baking, a rigged and animated character on Google Colab, a Clay Graph
  OpenUSD stage with C# behaviours, and WebGPU lighting with a debug overlay. Use this skill
  whenever the user asks to turn concept art into a 3D scene, rerun or fix one of these
  phases, harvest Google Flow images, texture props from paint sheets, or run the Colab
  character notebook.
---

# Scene + character pipeline runbook

Source: `scene_char_pipeline/` (read its `README.md` first). Outputs: `output/scene_char_pipeline/phaseN/`.
Entry point: `python -m scene_char_pipeline --phase N`, run from the repo root.

## Rules (non-negotiable)
1. **Approval gate after every phase.** Show the phase's `phaseN_contact.png` and wait for the user's
   own approval before starting the next phase.
2. **Images 1K only, never upscale.** Request 1K from gflow; harvested thumbnails are rewritten to `=s1024`.
3. **Every gflow generation spends credits.** Confirm with the user before each batch.
4. **Textures ≤ 1K, each with a BC7 `.ktx2` copy.** Contact-sheet captions go only in dark footer bars.
5. **GLBs are glTF Y-up.** The working frame is Z-up: rotate +90° about X on import and −90° on export.
6. Never `git add -A`. Outputs stay untracked.

## Tools
| Phase | Tool | Notes |
|---|---|---|
| 1, 2 | gflow MCP (`gflow_generate_image`) | i2i calls time out client-side although Flow finishes them; harvest the project page with `common/harvest_flow_project.py`. Close the gflow Chrome profile first. |
| 2 | Sculta MCP (`eval`, `export`) | Props as GLB into `phase2/props/`. |
| 2 | `multiview_texturing/main.py --mode set` | Bake 1K sheets; `finish_phase2.py` wraps it. |
| 3 | Google Colab (browser), notebook from `phase3/build_nb.py` | A100, else L4, never T4. Needs an `HF_TOKEN` secret with DINOv3 license access. The user must click the Drive popup and file pickers. |
| 4 | Clay Graph MCP | The app must be open; otherwise ECONNREFUSED. |

## Phase 3 gotchas (already fixed in `build_nb.py`)
- Colab has only CUDA 13: build the TRELLIS.2 extensions with `cuda-toolkit-12-8` and the prebuilt
  flash-attn `2.7.4.post1` wheel.
- `trellis2` imports only from `/content/repos/TRELLIS.2`.
- Background (papermill) kernels cannot read Colab secrets: write the HF token to
  `/root/.cache/huggingface/token` from a UI cell. Never print it.
- The character is in A-pose: retarget the Kimodo clips accordingly, then run the motion check
  (hands outside the body, feet flat).
