"""Headless capture of the Phase 5 viewer -> shots, contact sheet (captions in dark footer bars), checkpoint.

  python capture.py
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scene_char_pipeline import config  # noqa: E402

P1, P4, P5 = config.phase_dir(1), config.phase_dir(4), config.phase_dir(5)
SHOTS = P5 / "shots"
SHOTS.mkdir(exist_ok=True)
W, H = 1376, 768

PLAN = [  # (file, view, mode, frame, caption)
    ("view0_lit.png", 0, 1, 0, "Shot camera: final lit (WebGPU)"),
    ("view1_lit.png", 1, 1, 120, "Offset left: final lit, walk frame 120"),
    ("view2_lit.png", 2, 1, 60, "Offset right/high: final lit, walk frame 60"),
    ("view0_depth.png", 0, 2, 0, "[2] depth / planes"),
    ("view0_normals.png", 0, 3, 0, "[3] normals"),
    ("view0_albedo.png", 0, 4, 0, "[4] albedo (unlit) vs light maps"),
    ("view0_wire.png", 0, 5, 0, "[5] wireframe + light gizmos"),
]


def capture():
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="msedge", args=["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--ignore-gpu-blocklist"])
        pg = br.new_page(viewport={"width": W, "height": H})
        logs = []
        pg.on("console", lambda m: logs.append(m.text))
        pg.goto((P5 / "viewer.html").as_uri())
        pg.wait_for_function("window.viewerReady === true", timeout=180_000)
        backend = pg.evaluate("window.viewer.backend")
        for name, view, mode, frame, _ in PLAN:
            hud = mode == 4          # the light-map panel is part of mode 4
            pg.evaluate(f"(() => {{ viewer.setView({view}); viewer.setMode({mode}); viewer.setFrame({frame});"
                        f" viewer.hud({str(hud).lower()}); }})()")
            pg.wait_for_timeout(1500)
            pg.screenshot(path=str(SHOTS / name))
        br.close()
    return backend, logs


def contact_sheet(backend):
    tw, th, foot = 688, 384, 44
    tiles = [(P1 / "inputs" / "scene.jpg", "Concept (Phase 1 input)")] + [(SHOTS / p[0], p[4]) for p in PLAN]
    cols, rows = 4, 2
    title_h = 56
    sheet = Image.new("RGB", (cols * tw, title_h + rows * (th + foot)), (10, 11, 14))
    d = ImageDraw.Draw(sheet)
    try:
        f = ImageFont.truetype("segoeui.ttf", 20)
        ft = ImageFont.truetype("segoeuib.ttf", 24)
    except OSError:
        f = ft = ImageFont.load_default()
    d.text((16, 14), f"Ronin room: Phase 4+5 stage (2.5D animated card, USD stage, {backend} viewer)",
           fill=(242, 196, 107), font=ft)
    for i, (p, cap) in enumerate(tiles):
        c, r = i % cols, i // cols
        x, y = c * tw, title_h + r * (th + foot)
        im = Image.open(p).convert("RGB").resize((tw, th), Image.LANCZOS)
        sheet.paste(im, (x, y))
        d.rectangle([x, y + th, x + tw, y + th + foot], fill=(16, 18, 24))   # dark footer bar
        d.text((x + 12, y + th + 10), cap, fill=(216, 219, 226), font=f)
    out = P5 / "phase5_contact.png"
    sheet.save(out)
    return out


if __name__ == "__main__":
    backend, logs = capture()
    sheet = contact_sheet(backend)
    meta = json.loads((P4 / "stage_meta.json").read_text(encoding="utf-8"))
    ck = {
        "phase": "4+5 (reduced scope, approved: no rigged character, no Clay Graph/C#)",
        "phase4": {"stage_glb": str(P4 / "stage.glb"), "stage_usda": str(P4 / "stage.usda"),
                   "character_card": str(P4 / "character_card.png"),
                   "card": meta["card"], "animation": {"fps": meta["anim"]["fps"], "clips": meta["anim"]["clips"],
                                                       "method": "keyframed card transforms (time samples)"},
                   "lights": [{k: L[k] for k in ("name", "type", "world_zup", "color", "share")} for L in meta["lights"]]},
        "phase5": {"viewer": str(P5 / "viewer.html"), "renderer_backend_in_capture": backend,
                   "debug_modes": {"1": "final lit", "2": "depth/planes", "3": "normals", "4": "albedo vs light maps",
                                   "5": "wireframe"},
                   "keys": "1-5 modes, C shot camera, A card animation, H hide overlay",
                   "shots": [str(SHOTS / p[0]) for p in PLAN], "contact_sheet": str(sheet)},
        "notes": ["three.js r171 loads from jsDelivr: the viewer needs internet on first open",
                  "light colours: warm lamps / cool moon priors; strengths and positions from the Phase 1 light maps"],
        "console_errors": [m for m in logs if "rror" in m][:10],
    }
    (P5 / "phase5_checkpoint.json").write_text(json.dumps(ck, indent=2), encoding="utf-8")
    print("backend", backend, "sheet", sheet, "errors", ck["console_errors"])
