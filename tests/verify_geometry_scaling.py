"""Verification milestone for the geometry-scaling systems.

Run after:  python build_and_run.py scripts/geometry_scaling_test.txt --parser rules --vram-limit 2.5
Checks:
  - 24 frames exported to output/geometry_scaling_test/frames at the manifest resolution, non-empty content
  - peak VRAM (engine allocation tracker) under 2.5 GB
  - every impostor atlas is KTX2 / BC7 and at most 2048 px
  - 50,000 impostor instances and a > 500k-triangle hero mesh in the manifest
  - the .meshlet cache has 4 tiers, meshlets <= 64 vertices / 124 triangles
  - LOD selection and culling ran on the GPU (cull_stats.json), impostors drawn every frame
  - no ray-tracing extension was enabled on the device
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from orchestrator.asset_pipeline.manager import check_ktx2_bc7  # noqa: E402

OUT = ROOT / "output" / "geometry_scaling_test"
LIMIT_MB = 2.5 * 1024
results: list[tuple[bool, str]] = []


def check(ok: bool, msg: str):
    results.append((bool(ok), msg))
    print(("PASS " if ok else "FAIL ") + msg)


def read_meshlet(path: Path) -> dict:
    data = path.read_bytes()
    assert data[:4] == b"MSHL", "bad magic"
    version, = struct.unpack_from("<I", data, 4)
    max_v, max_t = struct.unpack_from("<II", data, 24)
    src_tris, = struct.unpack_from("<Q", data, 32)
    off = 40 + 16                                    # + whole-mesh sphere
    n_tiers, = struct.unpack_from("<Q", data, off); off += 8
    tiers = [struct.unpack_from("<IIIf", data, off + 16 * i) for i in range(n_tiers)]
    off += 16 * n_tiers
    n_ml, = struct.unpack_from("<Q", data, off); off += 8
    ml = np.frombuffer(data, dtype=np.uint32, count=n_ml * 16, offset=off).reshape(n_ml, 16)
    return {"version": version, "max_v": max_v, "max_t": max_t, "source_tris": src_tris, "tiers": tiers,
            "vertex_counts": ml[:, 14], "triangle_counts": ml[:, 15]}


def main() -> int:
    manifest = json.loads((OUT / "render_scene.json").read_text())
    W, H = manifest["width"], manifest["height"]

    frames = sorted((OUT / "frames").glob("frame_*.png"))
    check(len(frames) == 24, f"24 frames exported (found {len(frames)})")
    bad = []
    for f in frames:
        im = Image.open(f)
        a = np.asarray(im.convert("RGB"), dtype=np.float32)
        if im.size != (W, H) or a.std() < 3.0:
            bad.append(f.name)
    check(frames and not bad, f"frames are {W}x{H} with real content" + (f" (bad: {bad[:3]})" if bad else ""))
    video = OUT / "geometry_scaling_test.mp4"
    check(video.exists() and video.stat().st_size > 10000, f"video encoded: {video.relative_to(ROOT)}")

    vr = json.loads((OUT / "vram_report.json").read_text())
    check(vr["peak_mb"] < LIMIT_MB, f"peak VRAM {vr['peak_mb']:.1f} MB < {LIMIT_MB:.0f} MB")
    rt = [e for e in vr["enabled_device_extensions"] if "ray_tracing" in e or "acceleration_structure" in e
          or "ray_query" in e]
    check(not rt, f"no ray-tracing extensions enabled ({vr['enabled_device_extensions']})")

    imps = manifest.get("impostors", [])
    check(sum(i["count"] for i in imps) == 50000, f"impostor instances: {sum(i['count'] for i in imps)}")
    for imp in imps:
        for k, rel in imp["atlas"].items():
            try:
                fmt, w, h = check_ktx2_bc7(ROOT / rel)
                check(True, f"{imp['id']} {k} atlas KTX2 BC7 (vkFormat {fmt}) {w}x{h} <= 2048")
            except ValueError as e:
                check(False, str(e))
        inst = ROOT / imp["instances"]
        check(inst.stat().st_size == imp["count"] * 16, f"{imp['id']} instance file is 16 B per instance")

    heroes = manifest.get("hero_meshes", [])
    check(len(heroes) == 1, f"one hero mesh ({len(heroes)})")
    for h in heroes:
        m = read_meshlet(ROOT / h["meshlet_cache"])
        check(m["source_tris"] > 500000, f"hero source triangles {m['source_tris']} > 500k")
        check(len(m["tiers"]) == 4, f"meshlet cache tiers: {len(m['tiers'])} (LOD0 + 3)")
        check(m["vertex_counts"].max() <= 64 and m["triangle_counts"].max() <= 124,
              f"meshlets <= 64 verts / 124 tris (max {m['vertex_counts'].max()} / {m['triangle_counts'].max()})")
        tri = [t[2] for t in m["tiers"]]
        check(all(tri[i + 1] < tri[i] for i in range(3)), f"tier triangle counts decrease: {tri}")

    cs = json.loads((OUT / "cull_stats.json").read_text())
    fr = [f for f in cs["frames"]]
    check(len(fr) >= 24 and all(sum(f["meshlets_per_tier"]) > 0 for f in fr), "GPU culling drew hero meshlets every frame")
    total_ml = sum(t for t in cs["heroes"][0]["tier_meshlets"])
    check(all(sum(f["meshlets_per_tier"]) < cs["heroes"][0]["tier_meshlets"][0] for f in fr),
          f"culling + LOD reduced the drawn meshlets below LOD0's {cs['heroes'][0]['tier_meshlets'][0]} (of {total_ml} total)")
    check(all(f["impostors_drawn"] > 0 for f in fr), "impostors visible every frame")

    failed = [m for ok, m in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    summary = {"passed": len(results) - len(failed), "total": len(results), "failed": failed,
               "peak_vram_mb": vr["peak_mb"], "frames": len(frames)}
    (OUT / "verification.json").write_text(json.dumps(summary, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
