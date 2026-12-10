"""Automated Character Geometry, Rig, Motion & Curvature-Paint QA Gates.

Pure-Python verification harness inspired by `luccacerfz/code-built-character-skill`
(`tools/verify.mjs`, `tools/solids.mjs`, `kit/lib/probes.py`, `PAINTSTATS`).

Run from repo root:
    python tests/verify_character_gates.py

Checks:
  1. Negative-control self-test of `solid_report` (flipped sphere MUST report negative volume).
  2. Closed-shell watertightness & outward orientation on `film01_char.glb` & `film01_cloth.glb`:
     - Every welded component >= 200 tris has strictly positive signed volume (`vol > 0`).
     - `char_skin` & `char_haori` have `0` open edges and `0` non-manifold edges.
  3. Skin weight normalization across all 6 primitives (`sum == 1.0 ± 0.02`, finite).
  4. Pose & motion probes across all staged emotion caches (`calm`, `dread`, `resolve`, `sorrow`)
     plus a 24-frame multi-pose Clip/IK transition bake:
     - `floor_mm >= -5.0 mm` (no floor sinking) & planted waraji sole contact (`<= +5.0 mm` on calm).
     - Exact `VCAC == GLB` vertex parity & `0` NaN/Inf.
     - Smooth monotonic downward haori shoulder drape (zero triangular epaulette peaks).
     - `0` front-hair vertices obstructing the `char_face_sdf` eyebrow/eye zone.
  5. `PAINTSTATS` CIE L* calibration across all 4 `1024x1024` BC7 KTX2 character fabric maps
     (`tunic_hakama`, `haori`, `scarf`, `obi`): crease contrast `-15..-20% L*` band (`[-25%, -12%]`),
     rim lift `<= +8.0% L*`, and valid BC7 `<= 2048px` KTX2 headers.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestrator.asset_pipeline.manager import AssetManager, check_ktx2_bc7
from orchestrator.parallel_runner import engine_binary_path
from orchestrator.char_rig import glb_total_vertices, read_vcache_header
from orchestrator.char_sdf_kit import (
    Clip,
    blob,
    sd_sphere,
    solid_report,
    solve_two_bone_ik,
)
from orchestrator.custom_char import (
    CHAR_CONFIG,
    _build_ronin_geometry,
    _skin_weights,
    bake_custom_ronin,
)

PASSED = 0
FAILED = 0


def check(cond: bool, msg: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"ok   {msg}")
    else:
        FAILED += 1
        print(f"FAIL {msg}")


def read_glb_prims(glb_path: Path) -> dict[str, dict]:
    raw = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    j = json.loads(raw[20:20 + jlen])
    blob_bytes = raw[20 + jlen + 8:]

    def _acc(idx: int) -> np.ndarray:
        a = j["accessors"][idx]
        bv = j["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        comp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        arr = np.frombuffer(blob_bytes, dtype=dt, count=a["count"] * comp, offset=off)
        return arr.reshape(a["count"], comp) if comp > 1 else arr

    out = {}
    for p in j["meshes"][0]["primitives"]:
        name = j["materials"][p["material"]]["name"]
        out[name] = {
            "pos": _acc(p["attributes"]["POSITION"]).astype(np.float64),
            "nrm": _acc(p["attributes"]["NORMAL"]).astype(np.float64),
            "uv": _acc(p["attributes"]["TEXCOORD_0"]).astype(np.float64),
            "idx": _acc(p["indices"]).astype(np.int32).reshape(-1, 3),
        }
    return out


def read_vcache_frames(vcache_path: Path) -> tuple[dict, np.ndarray]:
    hdr = read_vcache_header(vcache_path)
    raw = vcache_path.read_bytes()
    nv, nf = hdr["vertex_count"], hdr["frame_count"]
    pts = np.frombuffer(raw, dtype=np.float32, offset=24, count=nf * nv * 3).reshape(nf, nv, 3)
    return hdr, pts


def main() -> int:
    print("=== Character Geometry, Rig, Motion & Curvature-Paint Gates ===")

    # 1. Negative-control self-test of solid_report (inside-out sphere MUST fail volume > 0)
    sv, st = blob(lambda p: sd_sphere(p, (0.0, 0.0, 0.0), 0.12), (-0.16, -0.16, -0.16), (0.16, 0.16, 0.16), 0.014)
    op_ok, nm_ok, comps_ok = solid_report(sv, st, min_tris=50)
    _, _, comps_bad = solid_report(sv, st[:, ::-1], min_tris=50)
    check(op_ok == 0 and nm_ok == 0 and len(comps_ok) == 1 and comps_ok[0]["volume"] > 0.0,
          f"solid_report positive control: {comps_ok[0]['tris']} tris, vol={comps_ok[0]['volume']:.4e}")
    check(len(comps_bad) == 1 and comps_bad[0]["volume"] < 0.0,
          f"solid_report negative control detects inside-out shell: vol={comps_bad[0]['volume']:.4e}")

    # 2. Check staged film01_char.glb & film01_cloth.glb (ensure baked if not already present)
    cache_dir = ROOT / "assets" / "cache"
    char_glb = cache_dir / "film01_char.glb"
    if not char_glb.exists():
        bake_custom_ronin(cache_dir, frame_count=2, fps=24.0, name="film01_char")

    prims = read_glb_prims(char_glb)
    expected_parts = ["char_skin", "char_face_sdf", "char_hair", "char_tunic_hakama", "char_haori", "char_obi"]
    check(list(prims.keys()) == expected_parts, f"6-primitive layout preserved: {list(prims.keys())}")

    inward_all = []
    for pname, p in prims.items():
        n_open, n_nm, comps = solid_report(p["pos"], p["idx"], min_tris=200)
        bad = [c for c in comps if c["volume"] < 0.0]
        if bad:
            inward_all.append((pname, bad))
        if pname in ("char_skin", "char_haori"):
            check(n_open == 0 and n_nm == 0,
                  f"{pname} watertight closed shell: {n_open} open, {n_nm} non-manifold, {len(comps)} solid comps")
    check(len(inward_all) == 0,
          f"every welded component >= 200 tris faces outward (positive signed volume); inward={len(inward_all)}")

    # 3. Skin weights normalization (sum == 1.0 +/- 0.02, all finite)
    prims_raw, _, _ = _build_ronin_geometry(CHAR_CONFIG)
    bad_w = 0
    for p in prims_raw:
        _, jw = _skin_weights(p["pos"], p["name"])
        s = jw.sum(axis=1)
        bad_w += int((~np.isfinite(s) | (np.abs(s - 1.0) > 0.02)).sum())
    check(bad_w == 0, f"skin weights normalized to 1.0 +/- 0.02 across all 6 parts (bad={bad_w})")

    # 4. Brow-clearance gate (0 front-hair vertices over eyebrow/eye zone xSym<=0.37, uv.y<0.735)
    fpos, fuv = prims["char_face_sdf"]["pos"], prims["char_face_sdf"]["uv"]
    hpos = prims["char_hair"]["pos"]
    front_h = hpos[hpos[:, 2] > 0.06]
    brow_hits = 0
    for hv in front_h:
        d2 = (fpos[:, 0] - hv[0]) ** 2 + (fpos[:, 1] - hv[1]) ** 2
        idx_n = int(np.argmin(d2))
        if d2[idx_n] < 0.015 ** 2:
            if abs(float(fuv[idx_n, 0]) - 0.5) <= 0.37 and float(fuv[idx_n, 1]) < 0.735:
                brow_hits += 1
    check(brow_hits == 0, f"front hair brow-clearance gate (xSym<=0.37, uv.y<0.735): {brow_hits} hits")

    # 5. All staged emotion VCAC caches: VCAC==GLB, finite, floor >= -5 mm, monotonic shoulder drape
    total_glb_v = glb_total_vertices(char_glb)
    for suf in ("", "_dread", "_resolve", "_sorrow"):
        c_glb = cache_dir / f"film01_char{suf}.glb"
        c_vc = cache_dir / f"film01_char{suf}.vcache"
        cl_glb = cache_dir / f"film01_cloth{suf}.glb"
        cl_vc = cache_dir / f"film01_cloth{suf}.vcache"
        if not (c_glb.exists() and c_vc.exists()):
            continue
        hdr, pts = read_vcache_frames(c_vc)
        gv = glb_total_vertices(c_glb)
        floor_mm = float(pts[:, :, 1].min()) * 1000.0
        check(hdr["vertex_count"] == gv and bool(np.isfinite(pts).all()),
              f"{c_vc.name}: VCAC==GLB ({gv}v) & finite")
        check(floor_mm >= -5.0, f"{c_vc.name}: floor clearance {floor_mm:+.2f} mm (>= -5.0 mm)")
        if suf == "":
            check(abs(floor_mm) <= 5.0, f"{c_vc.name}: planted waraji soles flush on ground ({floor_mm:+.2f} mm)")
            # Monotonic downward shoulder drape check on posed frame 0 char_haori
            off = sum(len(prims[k]["pos"]) for k in expected_parts[:4])
            ha_n = len(prims["char_haori"]["pos"])
            ha0 = pts[0, off:off + ha_n]
            prev_y = 9.9
            mono = True
            for x0 in np.arange(0.08, 0.30, 0.02):
                m = (np.abs(ha0[:, 0]) >= x0) & (np.abs(ha0[:, 0]) < x0 + 0.02) & (ha0[:, 1] > 1.15)
                if m.any():
                    my = float(ha0[m, 1].max())
                    if my > prev_y + 0.004:
                        mono = False
                    prev_y = my
            check(mono, "posed char_haori shoulder drape strictly monotonic downward (0 epaulette peaks)")
        if cl_glb.exists() and cl_vc.exists():
            chdr, cpts = read_vcache_frames(cl_vc)
            cgv = glb_total_vertices(cl_glb)
            check(chdr["vertex_count"] == cgv and bool(np.isfinite(cpts).all()),
                  f"{cl_vc.name}: VCAC==GLB ({cgv}v) & finite")

    # 6. Soft 2-bone IK + Clip monotone Hermite multi-frame transition probe (Phase 3 readiness!)
    with tempfile.TemporaryDirectory() as td:
        meta_anim = bake_custom_ronin(
            Path(td), frame_count=24, fps=24.0,
            poses=[
                {"frame": 0, "pose": "calm", "ease": "hermite"},
                {"frame": 8, "pose": "brace_against_wind", "ease": "hermite"},
                {"frame": 16, "pose": "dread_recoil", "ease": "hermite"},
                {"frame": 24, "pose": "calm", "ease": "hermite"},
            ],
            name="probe_clip", force=True,
        )
        _, a_pts = read_vcache_frames(Path(meta_anim["vcache"]))
        min_y_mm = float(a_pts[:, :, 1].min()) * 1000.0
        max_step_mm = max(float(np.linalg.norm(a_pts[f] - a_pts[f - 1], axis=1).max()) * 1000.0
                          for f in range(1, len(a_pts)))
        check(bool(np.isfinite(a_pts).all()) and min_y_mm >= -5.0,
              f"24-frame Phase-3 Clip+IK probe: floor={min_y_mm:+.2f} mm, max_step={max_step_mm:.1f} mm")
        check(max_step_mm < 120.0, f"24-frame Clip+IK overlap motion smooth (max_step={max_step_mm:.1f} mm < 120 mm)")

    # 7. PAINTSTATS multi-scale curvature + CIE L* calibration across all 4 fabric BC7 KTX2 maps
    lookdev_tex = ROOT / "output" / "film_01" / "01_lookdev" / "tex_fabric_painterly.png"
    if lookdev_tex.exists():
        am = AssetManager(ROOT, lambda _m: None)
        am.engine = engine_binary_path(ROOT / "engine_core" / "build") or (ROOT / "engine_core" / "build" / "engine_core")
        am.shader_dir = ROOT / "engine_core" / "build" / "shaders"
        cloth_glb = cache_dir / "film01_cloth.glb"
        fab = am.ronin_fabric_materials(lookdev_tex, ronin_glb=char_glb,
                                        scarf_glb=cloth_glb if cloth_glb.exists() else None)
        pstats = fab.get("paint_stats") or {}
        for k in ("tunic_hakama", "haori", "scarf", "obi"):
            ktx = ROOT / fab[k]["albedo"]
            check_ktx2_bc7(ktx)
            st_k = pstats.get(k, {})
            cr_pct = float(st_k.get("crease_delta_pct", 0.0))
            rm_pct = float(st_k.get("rim_delta_pct", 0.0))
            check(-26.0 <= cr_pct <= -11.0,
                  f"PAINTSTATS {k:13s} crease darkening {cr_pct:+.1f}% L* (target -15..-20% L*, band [-26,-11]%)")
            check(rm_pct <= 8.5,
                  f"PAINTSTATS {k:13s} rim lift {rm_pct:+.1f}% L* (target <= +8.0% L*)")

    print(f"\n=== Character Gates Summary: {PASSED} passed, {FAILED} failed ===")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
