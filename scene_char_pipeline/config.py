"""Shared paths and house rules for the scene + character pipeline."""
from pathlib import Path

CRE = Path(__file__).resolve().parents[1]          # CustomRenderEngine/
PKG = Path(__file__).resolve().parent              # scene_char_pipeline/
OUT = CRE / "output" / "scene_char_pipeline"       # all run outputs (untracked)


def phase_dir(n: int) -> Path:
    return OUT / f"phase{n}"


# House rules (also stated in AGENTS.md section 10).
IMAGE_SIZE = 1024            # gflow images: 1K only, never upscale (saves quota)
TEXTURE_MAX = 1024           # baked textures <= 1K, each with a BC7 .ktx2 copy
CAPTIONS_IN_FOOTER_ONLY = True   # contact sheets: captions only in dark footer bars
APPROVAL_GATE_AFTER_EACH_PHASE = True

# gflow image-to-image jobs often time out client-side although Flow finished them;
# harvest the project page instead (common/harvest_flow_project.py), rewriting
# thumbnail URLs "=s512-rw" -> "=s1024" so harvested images are 1K.
FLOW_THUMB_SIZE_SUFFIX = "=s1024"

# Phase 3 runs on Google Colab (A100 preferred, L4 minimum; never T4).
COLAB_DRIVE_INPUTS = "/content/drive/MyDrive/video-kit/phase3/inputs"
COLAB_DRIVE_OUT = "/content/drive/MyDrive/video-kit/phase3"
