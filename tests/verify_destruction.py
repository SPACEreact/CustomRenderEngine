"""Verification milestone for the script-driven Destruction & Deformation System.

Run after:
    python build_and_run.py scripts/destruction_showcase.txt --parser rules --validation --vram-limit 3.0

Checks:
  - 120 frames exported to output/destruction_showcase/frames at manifest resolution, non-empty content
  - MP4 video encoded cleanly
  - Peak VRAM strictly under 3.2 GB (vram_report.json), zero ray-tracing extensions, zero validation errors
  - Pre-fractured assets cached under assets/library/fractures/ with valid chunks.glb + chunks.json
    (>=16 chunks each, convex hulls >=4 pts, non-empty structural bonds, anchored chunks present)
    and registered in assets/asset_index.json["fractures"]
  - All material/interior textures referenced in render_scene.json are valid BC7 KTX2 <= 2048 px
  - destruction_stats.json confirms intact start (0 broken/detached at shot frame 0), dynamic fracture
    after impact (>=6 detached chunks, >2.0 m displacement, active deform zones >=1), and stationary
    anchored bridge piers (<0.01 m drift)
  - Visual RMS pixel delta between pre-impact and post-impact frames confirms visible destruction on screen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from orchestrator.asset_pipeline.manager import check_ktx2_bc7  # noqa: E402

OUT = ROOT / "output" / "destruction_showcase"
LIMIT_MB = 3.2 * 1024.0
results: list[tuple[bool, str]] = []


def check(ok: bool, msg: str):
    results.append((bool(ok), msg))
    print(("PASS " if ok else "FAIL ") + msg)


def main() -> int:
    manifest_path = OUT / "render_scene.json"
    if not manifest_path.exists():
        print(f"FAIL missing {manifest_path}")
        return 1
    manifest = json.loads(manifest_path.read_text())
    W, H = manifest["width"], manifest["height"]
    expected_frames = int(manifest.get("total_frames", 120))

    # 1. Frames & video
    frames = sorted((OUT / "frames").glob("frame_*.png"))
    check(len(frames) == expected_frames, f"{expected_frames} frames exported (found {len(frames)})")
    bad = []
    for f in frames[:: max(1, len(frames) // 24)]:
        im = Image.open(f)
        a = np.asarray(im.convert("RGB"), dtype=np.float32)
        if im.size != (W, H) or a.std() < 3.0:
            bad.append(f.name)
    check(bool(frames) and not bad, f"sampled frames are {W}x{H} with real content" + (f" (bad: {bad[:3]})" if bad else ""))
    video = OUT / "destruction_showcase.mp4"
    check(video.exists() and video.stat().st_size > 10_000, f"video encoded: {video.relative_to(ROOT)}")

    # 2. VRAM, zero RT extensions, zero validation errors
    vr = json.loads((OUT / "vram_report.json").read_text())
    check(vr["peak_mb"] < LIMIT_MB, f"peak VRAM {vr['peak_mb']:.1f} MB < {LIMIT_MB:.0f} MB (3.2 GB)")
    rt = [e for e in vr.get("enabled_device_extensions", [])
          if "ray_tracing" in e or "acceleration_structure" in e or "ray_query" in e]
    check(not rt, f"no ray-tracing extensions enabled ({vr.get('enabled_device_extensions', [])})")
    val_errs = int(vr.get("validation_errors", 0))
    check(val_errs == 0, f"zero Vulkan validation errors (found {val_errs})")

    # 3. Fractured asset cache & chunks.json integrity
    frac_assets = manifest.get("fractured_assets", {})
    check(len(frac_assets) >= 2, f"at least 2 fractured assets in manifest (found {len(frac_assets)}: {list(frac_assets)})")
    for fid, fdesc in frac_assets.items():
        glb = ROOT / fdesc["glb"]
        cjs = ROOT / fdesc["chunks_json"]
        check(glb.exists() and glb.stat().st_size > 1024, f"{fid}: chunks.glb cached ({fdesc['glb']})")
        check(cjs.exists(), f"{fid}: chunks.json cached ({fdesc['chunks_json']})")
        if cjs.exists():
            meta = json.loads(cjs.read_text())
            chunks = meta.get("chunks", [])
            bonds = meta.get("bonds", [])
            hulls_ok = all(len(c.get("hull_points", [])) >= 4 for c in chunks)
            anchors = sum(1 for c in chunks if c.get("anchored"))
            check(len(chunks) >= 16, f"{fid}: chunk count {len(chunks)} >= 16")
            check(hulls_ok, f"{fid}: all chunks have valid >=4-pt convex hulls")
            check(len(bonds) >= len(chunks) - 1, f"{fid}: structural bond graph connected ({len(bonds)} bonds)")
            check(anchors >= 1, f"{fid}: anchored chunks present ({anchors})")

    idx_path = ROOT / "assets" / "asset_index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        check(len(idx.get("fractures", {})) >= 2,
              f"assets/asset_index.json registers fractures ({len(idx.get('fractures', {}))})")
    else:
        check(False, "assets/asset_index.json exists")

    # 4. BC7 <= 2048 px texture policy on all materials
    tex_bad = []
    tex_checked = 0
    for mname, m in manifest.get("materials", {}).items():
        for k in ("albedo", "normal", "orm"):
            rel = m.get(k, "")
            if not rel:
                continue
            tex_checked += 1
            try:
                check_ktx2_bc7(ROOT / rel)
            except ValueError as e:
                tex_bad.append(f"{mname}.{k}: {e}")
    check(tex_checked > 0 and not tex_bad,
          f"all {tex_checked} material maps are valid BC7 KTX2 <= 2048 px" + (f" ({tex_bad[:2]})" if tex_bad else ""))

    # 5. Physics & deformation runtime stats (destruction_stats.json)
    ds_path = OUT / "destruction_stats.json"
    check(ds_path.exists(), f"destruction_stats.json generated ({ds_path.relative_to(ROOT)})")
    if ds_path.exists():
        ds = json.loads(ds_path.read_text())
        shots_stats = ds.get("shots", [])
        check(len(shots_stats) >= 2, f"destruction stats recorded for >=2 shots (found {len(shots_stats)})")
        for sh in shots_stats:
            sid = sh.get("shot_id", "shot")
            fr = sh.get("frames", [])
            if not fr:
                check(False, f"{sid}: has per-frame destruction stats")
                continue
            f0, flast = fr[0], fr[-1]
            max_disp = max(float(x.get("max_chunk_displacement_m", 0.0)) for x in fr)
            max_det = max(int(x.get("detached_chunks", 0)) for x in fr)
            max_brk = max(int(x.get("broken_bonds", 0)) for x in fr)
            max_def = max(int(x.get("active_deform_zones", 0)) for x in fr)
            max_anchor_drift = max(float(x.get("max_anchor_drift_m", 0.0)) for x in fr)
            check(f0.get("broken_bonds", 0) == 0 and f0.get("detached_chunks", 0) == 0,
                  f"{sid}: intact at shot start (broken={f0.get('broken_bonds')}, detached={f0.get('detached_chunks')})")
            check(max_brk > 0 and max_det >= 6,
                  f"{sid}: dynamic fracture triggered (broken_bonds={max_brk}, detached_chunks={max_det})")
            check(max_disp > 2.0,
                  f"{sid}: detached chunks displaced dynamically ({max_disp:.2f} m > 2.0 m)")
            check(max_def >= 1,
                  f"{sid}: plastic deformation zones active ({max_def})")
            if not sh.get("float_on_ocean", False):
                check(max_anchor_drift < 0.01,
                      f"{sid}: anchored piers/foundations stayed stationary (drift={max_anchor_drift:.5f} m < 0.01 m)")

    # 6. Visual RMS delta before vs after impact in each shot
    if len(frames) >= expected_frames:
        for sh in manifest.get("shots", []):
            s0 = int(sh["start_frame"])
            fc = int(sh["frame_count"])
            if fc < 10:
                continue
            pre = OUT / "frames" / f"frame_{s0:05d}.png"
            post = OUT / "frames" / f"frame_{s0 + fc - 1:05d}.png"
            if pre.exists() and post.exists():
                a = np.asarray(Image.open(pre).convert("RGB"), dtype=np.float32)
                b = np.asarray(Image.open(post).convert("RGB"), dtype=np.float32)
                rms = float(np.sqrt(np.mean((a - b) ** 2)))
                check(rms > 5.0, f"{sh['id']}: pre->post frame visual delta RMS={rms:.2f} > 5.0")

    failed = [m for ok, m in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    summary = {
        "passed": len(results) - len(failed),
        "total": len(results),
        "failed": failed,
        "peak_vram_mb": vr["peak_mb"],
        "frames": len(frames),
    }
    (OUT / "verification.json").write_text(json.dumps(summary, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
