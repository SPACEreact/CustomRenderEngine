"""Windows/Linux toolchain discovery, VRAM-governed parallel GPU rendering, and CPU pool helpers.

Designed for 4 GB discrete GPUs (NVIDIA Quadro P1000, 3.32 GiB WDDM budget, strict <3.2 GB peak ceiling):
  - Auto-discovers VS 2022 CMake/Ninja/vcvars64 and LunarG Vulkan SDK (VULKAN_SDK + VK_LAYER_PATH)
    without requiring manual PATH edits.
  - Enforces a hard combined VRAM budget (<3.0 GB target, <3.2 GB absolute ceiling) including
    200 MB/process WDDM driver overhead before spawning concurrent GPU workers.
  - Merges per-worker vram_report.json and cull_stats.json cleanly into the standard output schema.
  - Provides reusable run_cpu_pool() for parallel CPU asset prep and load_project_defaults() for
    persistent project/look workflow settings across future videos.
"""
from __future__ import annotations

import copy
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable, TypeVar

import yaml

T = TypeVar("T")
R = TypeVar("R")

HARD_VRAM_CEILING_MB = 3200.0        # Absolute ceiling (< 3.2 GB)
COMBINED_TARGET_CAP_MB = 3072.0      # Multi-worker combined cap (< 3.0 GB)
WDDM_DRIVER_OVERHEAD_MB = 200.0      # Per-process WDDM / Vulkan driver overhead
LIVE_FREE_MARGIN_MB = 350.0          # Headroom below nvidia-smi live free VRAM


# ---------------------------------------------------------------------------- project config
def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None:
            out[k] = copy.deepcopy(v)
    return out


def load_project_defaults(root: Path, config_path: Path | None = None) -> dict:
    """Load presets/project_defaults.yaml and optionally merge a user --config YAML."""
    defaults = {
        "render": {
            "vram_limit": 3.0,
            "workers": 1,
            "writer_threads": 0,
            "readback_slots": 4,
            "png_level": 3,
            "device": None,
            "device_name": "",
            "validation": False,
            "fail_on_validation_error": False,
        },
        "look": {"preset": "", "overrides": []},
        "pipeline": {"overlap_audio": True, "cpu_asset_workers": 0},
    }
    base_cfg = root / "presets" / "project_defaults.yaml"
    if base_cfg.exists():
        defaults = _deep_merge(defaults, yaml.safe_load(base_cfg.read_text(encoding="utf-8")) or {})
    if config_path is not None:
        cp = Path(config_path)
        if not cp.exists():
            raise SystemExit(f"project config not found: {cp}")
        defaults = _deep_merge(defaults, yaml.safe_load(cp.read_text(encoding="utf-8")) or {})
    return defaults


# ----------------------------------------------------------------------- toolchain discovery
def _vs_install_roots() -> list[Path]:
    roots: list[Path] = []
    if platform.system() != "Windows":
        return roots
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if vswhere.exists():
        try:
            proc = subprocess.run(
                [str(vswhere), "-all", "-products", "*", "-requires",
                 "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                capture_output=True, text=True, timeout=10,
            )
            for line in proc.stdout.splitlines():
                p = Path(line.strip())
                if p.exists() and p not in roots:
                    roots.append(p)
        except (OSError, subprocess.SubprocessError):
            pass
    for base in (
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"),
    ):
        if base.exists() and base not in roots:
            roots.append(base)
    return roots


def _find_vulkan_sdk() -> Path | None:
    env_sdk = os.environ.get("VULKAN_SDK")
    if env_sdk:
        p = Path(env_sdk)
        if (p / "Include" / "vulkan" / "vulkan.h").exists() or (p / "include" / "vulkan" / "vulkan.h").exists():
            return p
    if platform.system() == "Windows":
        candidates: list[Path] = []
        for parent in (Path(r"C:\VulkanSDK"), Path.home() / "VulkanSDK"):
            if parent.exists():
                candidates.extend(sorted((d for d in parent.iterdir() if d.is_dir()), reverse=True))
        for p in candidates:
            if (p / "Include" / "vulkan" / "vulkan.h").exists() and (
                (p / "Bin" / "glslc.exe").exists() or (p / "Bin" / "glslangValidator.exe").exists()
            ):
                return p
    return None


def find_toolchain() -> dict:
    """Discover CMake, Ninja, MSVC vcvars64.bat, Vulkan SDK, and VK_LAYER_PATH."""
    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    vcvars64 = None
    for vs in _vs_install_roots():
        if not cmake:
            c = vs / r"Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
            if c.exists():
                cmake = str(c)
        if not ninja:
            n = vs / r"Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
            if n.exists():
                ninja = str(n)
        if not vcvars64:
            v = vs / r"VC\Auxiliary\Build\vcvars64.bat"
            if v.exists():
                vcvars64 = str(v)

    vk_sdk = _find_vulkan_sdk()
    vk_layer_path = os.environ.get("VK_LAYER_PATH") or ""
    if not vk_layer_path and vk_sdk is not None:
        bin_dir = vk_sdk / "Bin"
        if (bin_dir / "VkLayer_khronos_validation.json").exists():
            vk_layer_path = str(bin_dir)

    return {
        "cmake": cmake,
        "ninja": ninja,
        "vcvars64": vcvars64,
        "vulkan_sdk": str(vk_sdk) if vk_sdk else "",
        "vk_layer_path": vk_layer_path,
    }


def runtime_env(tc: dict | None = None) -> dict[str, str]:
    """Build subprocess environment with Vulkan SDK, VK_LAYER_PATH, CMake, and Ninja on PATH."""
    tc = tc or find_toolchain()
    env = os.environ.copy()
    extra_paths: list[str] = []
    if tc.get("vulkan_sdk"):
        env["VULKAN_SDK"] = tc["vulkan_sdk"]
        for sub in ("Bin", "bin"):
            d = Path(tc["vulkan_sdk"]) / sub
            if d.exists():
                extra_paths.append(str(d))
    if tc.get("vk_layer_path"):
        env["VK_LAYER_PATH"] = tc["vk_layer_path"]
    for key in ("cmake", "ninja"):
        if tc.get(key):
            extra_paths.append(str(Path(tc[key]).parent))
    if extra_paths:
        sep = ";" if platform.system() == "Windows" else ":"
        env["PATH"] = sep.join(extra_paths) + sep + env.get("PATH", "")
    return env


def engine_binary_path(build_dir: Path) -> Path | None:
    exe = "engine_core.exe" if platform.system() == "Windows" else "engine_core"
    for p in (build_dir / exe, build_dir / "Release" / exe, build_dir / "RelWithDebInfo" / exe):
        if p.exists():
            return p
    return None


def configure_and_build(engine_dir: Path, build_dir: Path, force: bool = False, log=print) -> Path:
    """Configure and build engine_core (Release), auto-discovering VS 2022 + Ninja + Vulkan SDK on Windows."""
    t = time.time()
    tc = find_toolchain()
    if not tc["cmake"]:
        raise SystemExit("cmake not found (neither on PATH nor in VS 2022): install CMake 3.20+ or Visual Studio C++ tools")
    if platform.system() == "Windows" and not tc["vulkan_sdk"]:
        raise SystemExit("Vulkan SDK not found (VULKAN_SDK unset and C:\\VulkanSDK\\* empty): install KhronosGroup.VulkanSDK")

    env = runtime_env(tc)
    jobs = str(os.cpu_count() or 4)
    cache = build_dir / "CMakeCache.txt"
    need_configure = force or not cache.exists()

    if platform.system() == "Windows" and tc["vcvars64"] and tc["ninja"]:
        # Single-config Ninja + MSVC x64: fastest 12-thread builds & incremental rebuilds
        lines = ["@echo off", "setlocal", f'call "{tc["vcvars64"]}" >nul', "if errorlevel 1 exit /b %errorlevel%"]
        if need_configure:
            lines.append(f'"{tc["cmake"]}" -S "{engine_dir}" -B "{build_dir}" -G Ninja -DCMAKE_BUILD_TYPE=Release')
            lines.append("if errorlevel 1 exit /b %errorlevel%")
        lines.append(f'"{tc["cmake"]}" --build "{build_dir}" --config Release -j {jobs}')
        lines.append("exit /b %errorlevel%")
        with tempfile.NamedTemporaryFile("w", suffix=".cmd", delete=False, encoding="ascii") as tf:
            tf.write("\r\n".join(lines) + "\r\n")
            cmd_path = tf.name
        try:
            proc = subprocess.run(["cmd.exe", "/c", cmd_path], env=env, capture_output=True, text=True)
        finally:
            try:
                os.unlink(cmd_path)
            except OSError:
                pass
    else:
        if need_configure:
            cfg = subprocess.run(
                [tc["cmake"], "-S", str(engine_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
                env=env, capture_output=True, text=True,
            )
            if cfg.returncode != 0:
                sys.stderr.write(cfg.stdout[-6000:] + cfg.stderr[-6000:])
                raise SystemExit("engine CMake configure failed (output above)")
        proc = subprocess.run(
            [tc["cmake"], "--build", str(build_dir), "--config", "Release", "-j", jobs],
            env=env, capture_output=True, text=True,
        )

    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-6000:] + proc.stderr[-6000:])
        raise SystemExit("engine build failed (compiler output above)")
    exe = engine_binary_path(build_dir)
    if not exe:
        raise SystemExit("engine build produced no binary")
    log(f"[build] engine_core ready ({time.time() - t:.1f}s): {exe.name}")
    return exe


# -------------------------------------------------------------------------- CPU worker pool
def run_cpu_pool(fn: Callable[[T], R], items: Iterable[T], max_workers: int | None = None) -> list[R]:
    """Run independent CPU tasks (texture encoding, mesh normalization, procedural gen) in parallel."""
    item_list = list(items)
    if not item_list:
        return []
    if len(item_list) == 1:
        return [fn(item_list[0])]
    if not max_workers or max_workers <= 0:
        max_workers = max(2, min(6, (os.cpu_count() or 4) // 2))
    workers = min(max_workers, len(item_list))
    results: list[R | None] = [None] * len(item_list)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fn, item): idx for idx, item in enumerate(item_list)}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
    return results  # type: ignore[return-value]


# ------------------------------------------------------------------ VRAM governor & parallel
def query_gpu_vram() -> dict | None:
    """Query live discrete GPU VRAM via nvidia-smi (MB). Returns None if unavailable."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None
    try:
        proc = subprocess.run(
            [nvsmi, "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 4:
            return None
        return {
            "name": parts[0],
            "total_mb": float(parts[1]),
            "used_mb": float(parts[2]),
            "free_mb": float(parts[3]),
        }
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def estimate_scene_vram_mb(manifest: dict, scale: float = 1.0, readback_slots: int = 4,
                           prev_report: Path | None = None) -> float:
    """Conservative single-worker VRAM estimate (MB) for multi-worker scheduling."""
    w = max(64, round(manifest.get("width", 960) * scale)) & ~1
    h = max(64, round(manifest.get("height", 540) * scale)) & ~1
    px_scale = (w * h) / (1920.0 * 1080.0)
    # G-buffer + HDR + bloom + CSM + ocean + readback staging ring
    rt_mb = 95.0 * px_scale + 16.0 + (w * h * 4 * max(1, readback_slots)) / 1048576.0
    tex_paths = {
        v[k]
        for v in (manifest.get("materials") or {}).values()
        for k in ("albedo", "normal", "orm")
        if v.get(k)
    }
    mat_mb = len(tex_paths) * 5.8
    flip_mb = 38.0 if manifest.get("flipbooks") else 0.0
    hdri_mb = 6.0 if manifest.get("hdri") else 0.0
    mesh_mb = sum(10.0 if str(p).lower().endswith((".glb", ".gltf")) else 1.0
                  for p in (manifest.get("meshes") or {}).values())
    imp_mb = len(manifest.get("impostors") or []) * 18.0
    hero_mb = len(manifest.get("hero_meshes") or []) * 30.0
    est = max(180.0, rt_mb + mat_mb + flip_mb + hdri_mb + mesh_mb + imp_mb + hero_mb)
    if prev_report and prev_report.exists():
        try:
            vr = json.loads(prev_report.read_text(encoding="utf-8"))
            single_peak = float(vr.get("max_worker_peak_mb") or vr.get("peak_mb") or 0.0)
            if single_peak > 0.0:
                est = max(single_peak, est * 0.8)
        except (OSError, ValueError, TypeError):
            pass
    return est


def compute_safe_workers(requested: str | int, est_worker_mb: float, vram_limit_gb: float,
                         max_jobs: int, log=print) -> int:
    """Determine safe concurrent GPU worker count keeping combined VRAM strictly < 3.0 GB (incl. 200 MB/proc WDDM)."""
    if max_jobs <= 1:
        return 1
    is_auto = isinstance(requested, str) and requested.strip().lower() == "auto"
    req_n = max_jobs if is_auto else max(1, int(requested))
    if req_n <= 1:
        return 1

    combined_cap_mb = min(vram_limit_gb * 1024.0, COMBINED_TARGET_CAP_MB)
    effective_per_worker = est_worker_mb + WDDM_DRIVER_OVERHEAD_MB
    live = query_gpu_vram()
    live_cap_mb = combined_cap_mb
    if live is not None:
        live_cap_mb = max(effective_per_worker, live["free_mb"] - LIVE_FREE_MARGIN_MB)
    usable_mb = min(combined_cap_mb, live_cap_mb)
    max_safe = max(1, int(usable_mb // effective_per_worker))
    chosen = min(req_n, max_jobs, max_safe, 3 if is_auto else max_jobs)

    gpu_note = f", live free {live['free_mb']:.0f} MB" if live else ""
    log(f"[parallel] VRAM governor: est {est_worker_mb:.0f} MB + {WDDM_DRIVER_OVERHEAD_MB:.0f} MB WDDM/worker, "
        f"cap {usable_mb:.0f} MB{gpu_note} -> {chosen} GPU worker(s) (requested={requested})")
    return chosen


def split_frame_chunks(manifest: dict, first_frame: int, last_frame: int, n_workers: int) -> list[tuple[int, int]]:
    """Split [first_frame, last_frame] into up to n_workers disjoint ranges, preferring shot boundaries."""
    total = last_frame - first_frame + 1
    if n_workers <= 1 or total < 4:
        return [(first_frame, last_frame)]

    # Collect active shot ranges clipped to [first_frame, last_frame]
    shot_ranges: list[tuple[int, int]] = []
    for sh in manifest.get("shots") or []:
        s0 = max(first_frame, int(sh["start_frame"]))
        s1 = min(last_frame, int(sh["start_frame"]) + int(sh["frame_count"]) - 1)
        if s0 <= s1:
            shot_ranges.append((s0, s1))

    if len(shot_ranges) >= n_workers:
        # Pack shots into n_workers balanced buckets (preserving contiguous ranges when possible)
        # Simple greedy contiguous partition across shots minimizes shot re-init overhead.
        buckets: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
        loads = [0] * n_workers
        for sr in sorted(shot_ranges, key=lambda x: -(x[1] - x[0] + 1)):
            bi = min(range(n_workers), key=lambda i: loads[i])
            buckets[bi].append(sr)
            loads[bi] += sr[1] - sr[0] + 1
        # If every bucket is a single contiguous span, use it; else fall back to uniform split.
        out: list[tuple[int, int]] = []
        contiguous_ok = True
        for b in buckets:
            if not b:
                continue
            b.sort()
            for j in range(len(b) - 1):
                if b[j][1] + 1 != b[j + 1][0]:
                    contiguous_ok = False
                    break
            out.append((b[0][0], b[-1][1]))
        if contiguous_ok and len(out) >= 2:
            out.sort()
            return out

    # Balanced frame-range split (engine_core deterministically simulates from shot start to firstFrame)
    k = min(n_workers, total // 2)
    chunks: list[tuple[int, int]] = []
    base, rem = divmod(total, k)
    cur = first_frame
    for i in range(k):
        sz = base + (1 if i < rem else 0)
        chunks.append((cur, cur + sz - 1))
        cur += sz
    return chunks


def _merge_vram_reports(reports: list[dict], limit_mb: float, workers: int) -> dict:
    base = copy.deepcopy(reports[0])
    sum_peak = sum(float(r.get("peak_mb", 0.0)) for r in reports)
    max_peak = max(float(r.get("peak_mb", 0.0)) for r in reports)
    sum_local = sum(float(r.get("peak_device_local_mb", 0.0)) for r in reports)
    max_driver = max(float(r.get("driver_heap_usage_peak_mb", 0.0)) for r in reports)
    sum_val_err = sum(int(r.get("validation_errors", 0)) for r in reports)
    sum_val_warn = sum(int(r.get("validation_warnings", 0)) for r in reports)
    by_cat: dict[str, float] = {}
    for r in reports:
        for k, v in (r.get("by_category_peak_mb") or {}).items():
            by_cat[k] = round(by_cat.get(k, 0.0) + float(v), 3)

    combined_ok = (sum_peak <= limit_mb) and (sum_peak <= HARD_VRAM_CEILING_MB) and (max_driver <= HARD_VRAM_CEILING_MB)
    base.update({
        "limit_mb": limit_mb,
        "peak_mb": round(sum_peak, 3),
        "max_worker_peak_mb": round(max_peak, 3),
        "sum_worker_peak_mb": round(sum_peak, 3),
        "peak_device_local_mb": round(sum_local, 3),
        "driver_heap_usage_peak_mb": round(max_driver, 3),
        "under_limit": combined_ok,
        "combined_under_limit": combined_ok,
        "workers": workers,
        "validation_errors": sum_val_err,
        "validation_warnings": sum_val_warn,
        "by_category_peak_mb": by_cat,
    })
    return base


def _merge_cull_stats(worker_dirs: list[Path], out_dir: Path) -> None:
    docs = []
    for wd in worker_dirs:
        p = wd / "cull_stats.json"
        if p.exists():
            docs.append(json.loads(p.read_text(encoding="utf-8")))
    if not docs:
        return
    merged = copy.deepcopy(docs[0])
    frames = []
    for d in docs:
        frames.extend(d.get("frames") or [])
    frames.sort(key=lambda f: int(f.get("frame", 0)))
    merged["frames"] = frames
    (out_dir / "cull_stats.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")


def run_parallel_render(
    exe: Path,
    manifest: dict,
    out_dir: Path,
    base_cmd: list[str],
    workers: str | int,
    vram_limit_gb: float,
    first_frame: int,
    last_frame: int,
    scale: float,
    readback_slots: int,
    env: dict[str, str],
    log=print,
) -> dict | None:
    """Run single or multi-worker VRAM-governed GPU rendering and return merged vram_report dict."""
    total_frames = last_frame - first_frame + 1
    est_mb = estimate_scene_vram_mb(manifest, scale=scale, readback_slots=readback_slots,
                                    prev_report=out_dir / "vram_report.json")
    n_workers = compute_safe_workers(workers, est_mb, vram_limit_gb, max_jobs=max(1, total_frames // 4), log=log)
    chunks = split_frame_chunks(manifest, first_frame, last_frame, n_workers)

    if len(chunks) == 1:
        cmd = list(base_cmd) + ["--frames", f"{chunks[0][0]}:{chunks[0][1]}",
                                "--vram-limit", f"{vram_limit_gb:.3f}",
                                "--report-dir", str(out_dir)]
        log("[render] " + " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)))
        subprocess.run(cmd, env=env, check=True)
        rp = out_dir / "vram_report.json"
        return json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None

    # Multi-worker parallel render: enforce per-worker cap so sum + WDDM overhead stays < 3.0 GB
    combined_cap_mb = min(vram_limit_gb * 1024.0, COMBINED_TARGET_CAP_MB)
    per_worker_gb = max(0.5, (combined_cap_mb - WDDM_DRIVER_OVERHEAD_MB * len(chunks)) / (len(chunks) * 1024.0))
    log(f"[parallel] launching {len(chunks)} GPU workers: "
        + ", ".join(f"w{i}=[{a}:{b}]" for i, (a, b) in enumerate(chunks))
        + f" (per-worker limit {per_worker_gb:.2f} GB, combined cap {combined_cap_mb / 1024.0:.2f} GB)")

    worker_dirs: list[Path] = []
    procs: list[tuple[int, subprocess.Popen]] = []
    try:
        for i, (a, b) in enumerate(chunks):
            wd = out_dir / f"_worker_{i}"
            wd.mkdir(parents=True, exist_ok=True)
            worker_dirs.append(wd)
            cmd = list(base_cmd) + ["--frames", f"{a}:{b}",
                                    "--vram-limit", f"{per_worker_gb:.3f}",
                                    "--report-dir", str(wd)]
            procs.append((i, subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))

        failed = None
        for i, p in procs:
            out_txt, _ = p.communicate()
            for line in (out_txt or "").splitlines():
                log(f"[w{i}] {line}")
            if p.returncode != 0 and failed is None:
                failed = (i, p.returncode)
        if failed is not None:
            raise SystemExit(f"parallel GPU worker w{failed[0]} failed with exit code {failed[1]}")
    except BaseException:
        for _, p in procs:
            if p.poll() is None:
                p.terminate()
        raise

    reports = []
    for wd in worker_dirs:
        rp = wd / "vram_report.json"
        if rp.exists():
            reports.append(json.loads(rp.read_text(encoding="utf-8")))
    _merge_cull_stats(worker_dirs, out_dir)
    merged = None
    if reports:
        merged = _merge_vram_reports(reports, limit_mb=vram_limit_gb * 1024.0, workers=len(chunks))
        (out_dir / "vram_report.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    for wd in worker_dirs:
        shutil.rmtree(wd, ignore_errors=True)
    return merged
