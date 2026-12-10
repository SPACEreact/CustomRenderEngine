#!/usr/bin/env python3
"""Master entry point: script -> scene JSON/YAML -> assets -> C++/Vulkan render -> FFmpeg video.

    python build_and_run.py                                  # first script in scripts/
    python build_and_run.py scripts/the_last_light.txt --notes scripts/notes.md
    python build_and_run.py SCRIPT --parser claude           # force the Claude parser
    python build_and_run.py SCRIPT --preview                 # half resolution, fast check
    python build_and_run.py SCRIPT --frames 0:47             # render a frame range only
    python build_and_run.py SCRIPT --stage scene             # stop after scene JSON (also: assets, render)

Stages: build engine (CMake) -> orchestrate (parse) -> assets -> render -> post.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from orchestrator.asset_pipeline import audio  # noqa: E402
from orchestrator.parallel_runner import (  # noqa: E402
    HARD_VRAM_CEILING_MB,
    configure_and_build,
    engine_binary_path,
    find_toolchain,
    load_project_defaults,
    run_parallel_render,
    runtime_env,
)
from orchestrator.post_production import compose  # noqa: E402
from orchestrator.profiles import apply_profile_to_manifest, resolve_profile  # noqa: E402
from orchestrator.scene_builder import SceneBuilder  # noqa: E402
from orchestrator.scene_schema import slug  # noqa: E402
from orchestrator.script_parser import parse_script  # noqa: E402

ENGINE_DIR = ROOT / "engine_core"
BUILD_DIR = ENGINE_DIR / "build"
STAGES = ["scene", "assets", "render", "post"]


def log(msg: str):
    print(msg, flush=True)


def engine_binary() -> Path | None:
    return engine_binary_path(BUILD_DIR)


def shader_dir() -> Path:
    return BUILD_DIR / "shaders"


def build_engine(force: bool = False) -> Path:
    return configure_and_build(ENGINE_DIR, BUILD_DIR, force=force, log=log)


def engine_stale(exe: Path) -> bool:
    srcs = (
        [p for p in (ENGINE_DIR / "src").rglob("*") if p.is_file()]
        + [p for p in (ENGINE_DIR / "shaders").rglob("*") if p.is_file()]
        + [ENGINE_DIR / "CMakeLists.txt"]
    )
    exe_mtime = exe.stat().st_mtime
    return any(p.stat().st_mtime > exe_mtime for p in srcs)


def orchestrate(script: Path, notes: Path | None, parser: str) -> dict:
    text = script.read_text(encoding="utf-8")
    notes_text = notes.read_text(encoding="utf-8") if notes else ""
    if parser in ("auto", "claude"):
        try:
            from orchestrator.llm_parser import MODEL, parse_with_claude
            log(f"[orchestrator] parsing with Claude ({MODEL})")
            return parse_with_claude(text, notes_text)
        except Exception as exc:  # noqa: BLE001
            if parser == "claude":
                raise SystemExit(f"Claude parser failed: {exc}")
            log(f"[orchestrator] Claude parser unavailable ({type(exc).__name__}: {str(exc)[:120]}); "
                "using the rule-based parser")
    log("[orchestrator] parsing with the rule-based parser")
    return parse_script(text + ("\n" + notes_text if notes_text else ""))


def _apply_look_preset(scene: dict, out_dir: Path, look_name: str | None, overrides: list[str] | None,
                       save_name: str | None) -> dict | None:
    try:
        from orchestrator.look_presets import resolve_and_apply
    except ImportError:
        if look_name or overrides or save_name:
            log("[look] warning: orchestrator/look_presets.py not installed yet; look flags skipped")
        return None
    return resolve_and_apply(ROOT, scene, out_dir, look_name=look_name or None,
                             overrides=overrides or None, save_name=save_name or None, log=log)


def _prepare_job(a, cfg: dict, script_override: str | None, exe: Path, env: dict[str, str]) -> dict:
    """Layer 1 (orchestrate + look preset) & Layer 2 (assets + manifest)."""
    timings = {}
    t = time.time()
    if a.scene and not script_override:
        sp = Path(a.scene)
        raw = yaml.safe_load(sp.read_text(encoding="utf-8")) if sp.suffix in (".yaml", ".yml") else json.loads(sp.read_text(encoding="utf-8"))
        from orchestrator.scene_schema import normalize_scene
        scene = normalize_scene(raw)
    else:
        script_arg = script_override or a.script
        script = Path(script_arg) if script_arg else next(iter(sorted((ROOT / "scripts").glob("*.*"))), None)
        if not script or not script.exists():
            raise SystemExit("no script given and scripts/ is empty")
        scene = orchestrate(script, Path(a.notes) if a.notes else None, a.parser)
    for key in ("width", "height", "fps"):
        if getattr(a, key):
            scene[key] = getattr(a, key)
    if a.width or a.height or a.fps:
        from orchestrator.scene_schema import normalize_scene
        scene = normalize_scene(scene)
    if a.render_style:
        scene["render_style"] = a.render_style
    if a.biome:
        scene["biome"] = a.biome
        if not a.look:
            scene.setdefault("post", {})["look"] = a.biome
    if a.no_overlays:
        scene.setdefault("post", {})["no_overlays"] = True
        scene["post"]["title_card"] = ""
    out_slug = slug(a.out_name) if (a.out_name and not script_override) else slug(scene["title"])
    out_dir = ROOT / "output" / out_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    look_cfg = cfg.get("look") or {}
    look_name = a.look if a.look is not None else (look_cfg.get("preset") or None)
    look_overrides = list(look_cfg.get("overrides") or []) + list(a.look_set or [])
    _apply_look_preset(scene, out_dir, look_name, look_overrides or None, a.save_look)

    (out_dir / "scene.json").write_text(json.dumps(scene, indent=2), encoding="utf-8")
    (out_dir / "scene.yaml").write_text(yaml.safe_dump(scene, sort_keys=False, allow_unicode=True), encoding="utf-8")
    timings["parse"] = time.time() - t
    log(f"[orchestrator] {len(scene['shots'])} shots, {sum(s['duration'] for s in scene['shots']):.1f}s "
        f"-> {(out_dir / 'scene.json').relative_to(ROOT)} (+ .yaml)")
    for s in scene["shots"]:
        log(f"  {s['id']}: {s['duration']:.1f}s camera={s['camera']['move']}/{s['camera']['framing']} "
            f"light={s['lighting']['mood']} elements={[e['asset'] for e in s['elements']]} "
            f"vfx={[k for k, v in s['vfx'].items() if v is True]}")
    if a.stage == "scene":
        return {"stage_done": True, "timings": timings}

    t = time.time()
    built = SceneBuilder(ROOT, log, engine=exe, shader_dir=shader_dir()).build(scene, out_dir)
    manifest, events = built["manifest"], built["events"]
    if a.render_style and not manifest.get("render_style"):
        manifest["render_style"] = a.render_style
    if a.biome and not manifest.get("biome"):
        manifest["biome"] = a.biome
    if a.profile:
        prof = resolve_profile(a.profile, res=a.res, subframes=a.subframes)
        manifest = apply_profile_to_manifest(manifest, prof, override_res=bool(a.res))
    if a.volumetric_clouds is not None:
        manifest["volumetric_clouds"] = bool(a.volumetric_clouds)
    if a.paint_mode:
        manifest["paint_mode"] = a.paint_mode
    (out_dir / "render_scene.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (out_dir / "events.json").write_text(json.dumps(events, indent=1), encoding="utf-8")
    timings["assets"] = time.time() - t

    beds = scene["audio"]["beds"]
    storm = max((s["vfx"]["storm_intensity"] for s in scene["shots"]), default=0.0)
    audio_cues = {**events, "duration": manifest["duration"], "mood": scene["audio"]["mood"],
                  "storm_intensity": storm, "beds": beds}
    synth_path = out_dir / "soundtrack.wav"
    return {
        "stage_done": False,
        "scene": scene,
        "out_dir": out_dir,
        "manifest": manifest,
        "events": events,
        "audio_cues": audio_cues,
        "synth_path": synth_path,
        "timings": timings,
    }


def _execute_render_and_post(a, cfg: dict, job: dict, exe: Path, env: dict[str, str], batch_mode: bool = False):
    if job.get("stage_done"):
        return
    scene = job["scene"]
    out_dir: Path = job["out_dir"]
    manifest = job["manifest"]
    events = job["events"]
    synth_path: Path = job["synth_path"]
    timings = job["timings"]
    rcfg = cfg.get("render") or {}
    pcfg = cfg.get("pipeline") or {}
    post_cfg = cfg.get("post") or {}
    overlap_audio = bool(pcfg.get("overlap_audio", True)) and a.stage != "assets"

    audio_pool = ThreadPoolExecutor(max_workers=1) if overlap_audio else None
    audio_fut = None
    t_audio_start = time.time()
    if overlap_audio and audio_pool is not None:
        audio_fut = audio_pool.submit(audio.synthesize, job["audio_cues"], synth_path)
    else:
        synth = audio.synthesize(job["audio_cues"], synth_path)
        timings["assets"] += time.time() - t_audio_start
        log(f"[assets] manifest -> {(out_dir / 'render_scene.json').relative_to(ROOT)}; soundtrack "
            f"({len(events['thunder'])} thunder, {len(events['impacts'])} impacts) -> {synth.relative_to(ROOT)}")
    if a.stage == "assets":
        return

    try:
        # ---------------------------------------------------------------- Layer 3: rendering core
        t = time.time()
        use_out_name = bool(a.out_name) and not batch_mode
        frames_dir = out_dir if use_out_name else out_dir / "frames"
        if frames_dir.exists() and not a.frames:
            if not use_out_name:
                shutil.rmtree(frames_dir)
            else:
                for stale in frames_dir.glob("frame_*.png"):
                    stale.unlink()
        frames_dir.mkdir(parents=True, exist_ok=True)
        prof = resolve_profile(a.profile, res=a.res, subframes=a.subframes) if a.profile else None
        hard_ceiling_mb = (float(prof["hard_vram_ceiling_gb"]) * 1024.0) if prof else HARD_VRAM_CEILING_MB
        combined_cap_mb = (float(prof["combined_target_cap_gb"]) * 1024.0) if prof else 3072.0
        scale = 0.5 if a.preview else a.scale
        default_vram = float(prof["vram_limit_gb"]) if prof else float(rcfg.get("vram_limit", 3.0))
        vram_limit = a.vram_limit if a.vram_limit is not None else default_vram
        if vram_limit * 1024.0 > hard_ceiling_mb:
            raise SystemExit(f"--vram-limit {vram_limit} GB exceeds hard {hard_ceiling_mb / 1024.0:.2f} GB ceiling")
        workers = a.workers if a.workers is not None else (prof["workers"] if prof else rcfg.get("workers", 1))
        writer_threads = a.writer_threads if a.writer_threads is not None else int(rcfg.get("writer_threads", 0))
        readback_slots = a.readback_slots if a.readback_slots is not None else int(rcfg.get("readback_slots", 4))
        png_level = a.png_level if a.png_level is not None else int(rcfg.get("png_level", 3))
        device = a.device if a.device is not None else rcfg.get("device")
        device_name = a.device_name if a.device_name is not None else (rcfg.get("device_name") or "")
        validation = a.validation or bool(rcfg.get("validation", False))
        fail_val = a.fail_on_validation_error or bool(rcfg.get("fail_on_validation_error", False))
        subframes = a.subframes if a.subframes is not None else (int(prof["subframes"]) if prof else int(rcfg.get("subframes", 0)))
        shutter_angle = a.shutter_angle if a.shutter_angle is not None else float(rcfg.get("shutter_angle", 180.0))

        base_cmd = [
            str(exe), "--scene", str(out_dir / "render_scene.json"), "--root", str(ROOT),
            "--shaders", str(shader_dir()), "--out", str(frames_dir), "--scale", str(scale),
            "--writer-threads", str(writer_threads), "--readback-slots", str(readback_slots),
            "--png-level", str(png_level),
        ]
        if prof:
            base_cmd += ["--profile", prof["name"], "--max-tex-size", str(prof["max_tex_size"])]
        if subframes > 0:
            base_cmd += ["--subframes", str(subframes)]
        if a.shutter_angle is not None or abs(shutter_angle - 180.0) > 1e-3:
            base_cmd += ["--shutter-angle", f"{shutter_angle:.2f}"]
        if device is not None:
            base_cmd += ["--device", str(device)]
        if device_name:
            base_cmd += ["--device-name", str(device_name)]
        if a.denoise:
            base_cmd.append("--denoise")
        if validation:
            base_cmd.append("--validation")
        if fail_val:
            base_cmd.append("--fail-on-validation-error")

        total_frames = max(1, int(manifest.get("total_frames", 1)))
        if a.frames:
            parts = a.frames.split(":")
            first_f = int(parts[0])
            last_f = int(parts[1]) if len(parts) > 1 else first_f
        else:
            first_f, last_f = 0, total_frames - 1
        last_f = min(last_f, total_frames - 1)

        vr = run_parallel_render(
            exe=exe, manifest=manifest, out_dir=out_dir, base_cmd=base_cmd,
            workers=workers, vram_limit_gb=vram_limit, first_frame=first_f, last_frame=last_f,
            scale=scale, readback_slots=readback_slots, env=env, log=log,
            hard_ceiling_mb=hard_ceiling_mb, combined_target_mb=combined_cap_mb,
        )
        timings["render"] = time.time() - t
        if vr:
            report = out_dir / "vram_report.json"
            w_tag = f" ({vr['workers']} workers)" if vr.get("workers", 1) > 1 else ""
            log(f"[render] peak VRAM {vr['peak_mb']:.1f} MB{w_tag} (limit {vram_limit * 1024:.0f} MB, "
                f"driver {vr.get('driver_heap_usage_peak_mb', 0.0):.1f} MB) -> {report.relative_to(ROOT)}")
            if vr["peak_mb"] > vram_limit * 1024.0:
                raise SystemExit(f"peak VRAM {vr['peak_mb']:.1f} MB exceeds --vram-limit {vram_limit} GB")
            if vr["peak_mb"] > hard_ceiling_mb or vr.get("driver_heap_usage_peak_mb", 0.0) > hard_ceiling_mb:
                raise SystemExit(f"VRAM exceeded hard {hard_ceiling_mb / 1024.0:.2f} GB ceiling (peak={vr['peak_mb']:.1f} MB)")
        # Verify exact contiguous frame completeness for [first_f, last_f] (zero gaps/empty PNGs)
        expected_n = last_f - first_f + 1
        missing = [f for f in range(first_f, last_f + 1)
                   if not (frames_dir / f"frame_{f:05d}.png").exists()
                   or (frames_dir / f"frame_{f:05d}.png").stat().st_size == 0]
        if missing:
            raise SystemExit(f"frame sequence incomplete: {len(missing)} missing/empty frame(s) "
                             f"(first few: {missing[:5]}) in {frames_dir}")
        log(f"[render] verified {expected_n}/{expected_n} frames ({first_f:05d}..{last_f:05d}, 0 gaps)")

        if audio_fut is not None:
            synth = audio_fut.result()
            log(f"[assets] soundtrack (overlapped) -> {synth.relative_to(ROOT)} "
                f"({len(events['thunder'])} thunder, {len(events['impacts'])} impacts)")
        if a.stage == "render":
            return

        # ---------------------------------------------------------------- Layer 4: post-production
        t = time.time()
        w = max(64, round(manifest["width"] * scale)) & ~1
        h = max(64, round(manifest["height"] * scale)) & ~1
        n_frames = expected_n
        duration = n_frames / manifest["fps"]
        upscale = a.upscale if a.upscale is not None else (post_cfg.get("upscale") or "")
        upscale_filter = a.upscale_filter if a.upscale_filter is not None else (post_cfg.get("upscale_filter") or "lanczos_cas")
        crf = a.crf if a.crf is not None else int(post_cfg.get("crf", 18))
        x264_preset = a.x264_preset if a.x264_preset is not None else (post_cfg.get("x264_preset") or "medium")
        is_tsushima = str(manifest.get("render_style") or scene.get("render_style") or "").lower() == "tsushima"
        explicit_title = bool(scene.get("post", {}).get("explicit_title_card", False))
        no_overlays = bool(
            a.no_overlays
            or post_cfg.get("no_overlays", False)
            or scene.get("post", {}).get("no_overlays", False)
            or (is_tsushima and not explicit_title)
        )
        post = {
            **scene["post"],
            "overlays": [] if no_overlays else events["overlays"],
            "engine_film": "post" in manifest,
            "engine_grade": bool(manifest.get("post", {}).get("engine_grade", False) or "look" in manifest),
            "upscale": upscale,
            "upscale_filter": upscale_filter,
            "crf": crf,
            "x264_preset": x264_preset,
            "no_overlays": no_overlays,
        }
        if no_overlays:
            post.update(title_card="", overlays=[], no_overlays=True)
        if a.frames:
            post.update(fade_in=0, fade_out=0, title_card="", overlays=[], no_overlays=True)
        user_audio = Path(a.audio) if a.audio else (ROOT / scene["audio"]["user_file"] if scene["audio"]["user_file"] else None)
        out_mp4 = (ROOT / "output" / f"{slug(a.out_name)}.mp4") if use_out_name else out_dir / f"{slug(scene['title'])}.mp4"
        video = compose(frames_dir, manifest["fps"], w, h, duration, post, out_mp4,
                        synth_audio=None if a.frames else synth_path, user_audio=user_audio, log=log)
        timings["post"] = time.time() - t
        log(f"[post] video -> {video.relative_to(ROOT)} ({video.stat().st_size / 1e6:.1f} MB, {duration:.2f}s)")
    finally:
        if audio_pool is not None:
            audio_pool.shutdown(wait=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script", nargs="?", help="script file (.txt/.md); default: first file in scripts/")
    ap.add_argument("--batch", nargs="+", help="render multiple scripts in a pipelined batch (CPU prep overlaps GPU)")
    ap.add_argument("--config", help="project defaults YAML (overrides presets/project_defaults.yaml)")
    ap.add_argument("--notes", help="directional notes file")
    ap.add_argument("--parser", choices=["auto", "claude", "rules"], default="auto")
    ap.add_argument("--scene", help="skip parsing and use this scene .json/.yaml")
    ap.add_argument("--stage", choices=STAGES, default="post", help="last stage to run")
    ap.add_argument("--preview", action="store_true", help="render at half resolution")
    ap.add_argument("--scale", type=float, default=1.0, help="render resolution scale")
    ap.add_argument("--frames", help="frame range A:B")
    ap.add_argument("--rebuild", action="store_true", help="reconfigure + rebuild the C++ engine")
    ap.add_argument("--denoise", action="store_true", help="OIDN denoise (engine built with OpenImageDenoise)")
    ap.add_argument("--validation", action="store_true", help="enable Vulkan validation layers")
    ap.add_argument("--fail-on-validation-error", action="store_true", help="abort if Vulkan validation logs errors")
    ap.add_argument("--device", type=int, default=None, help="force Vulkan physical device index")
    ap.add_argument("--device-name", default=None, help="select Vulkan GPU matching substring (e.g. 'Quadro')")
    ap.add_argument("--list-devices", action="store_true", help="list available Vulkan GPUs and exit")
    ap.add_argument("--workers", default=None, help="GPU worker processes: 1, N, or 'auto' (VRAM-governed <3.0 GB)")
    ap.add_argument("--writer-threads", type=int, default=None, help="async PNG encoder worker threads (0=auto)")
    ap.add_argument("--readback-slots", type=int, default=None, help="HOST_CACHED readback ring slots (default 4)")
    ap.add_argument("--png-level", type=int, default=None, help="PNG zlib compression level 0..9 (default 3)")
    ap.add_argument("--subframes", type=int, default=None, help="offline shutter sub-frames per output frame (e.g. 8)")
    ap.add_argument("--shutter-angle", type=float, default=None, help="camera shutter angle in degrees (default 180)")
    ap.add_argument("--upscale", default=None, help="upscale video in FFmpeg post-production (e.g. '1920x1080')")
    ap.add_argument("--upscale-filter", choices=["lanczos_cas", "lanczos", "zscale", "none"], default=None,
                    help="FFmpeg upscale kernel (default lanczos_cas)")
    ap.add_argument("--crf", type=int, default=None, help="libx264 CRF quality (16=cinema high bitrate, default 18)")
    ap.add_argument("--x264-preset", default=None, help="libx264 encoder preset (medium, slow, fast)")
    ap.add_argument("--no-overlays", action="store_true",
                    help="suppress all FFmpeg drawtext overlays, title cards, and watermarks")
    ap.add_argument("--render-style", choices=["cinema", "tsushima"], default=None,
                    help="override scene render_style ('cinema' or 'tsushima')")
    ap.add_argument("--biome", default=None,
                    help="override Tsushima biome preset (e.g. 'crimson_autumn', 'golden_temple', 'storm_duel')")
    ap.add_argument("--look", default=None, help="reusable look preset name or .yaml path")
    ap.add_argument("--look-set", action="append", default=None, help="override look param 'section.key=value' (repeatable)")
    ap.add_argument("--save-look", default=None, help="save resolved look tweaks to presets/looks/<name>.yaml")
    ap.add_argument("--audio", help="user audio file to mix in (overrides scene audio.user_file)")
    ap.add_argument("--vram-limit", type=float, default=None,
                    help="peak VRAM ceiling in GB; engine aborts past it (default from project_defaults.yaml: 3.0)")
    ap.add_argument("--width", type=int, help="output width (overrides the script)")
    ap.add_argument("--height", type=int, help="output height (overrides the script)")
    ap.add_argument("--fps", type=int, help="frame rate (overrides the script)")
    ap.add_argument("--out-name", help="write frames to output/<name>/ and the video to output/<name>.mp4")
    ap.add_argument("--profile", choices=["auto", "local_4gb", "local_overdrive", "colab_overdrive"], default=None,
                    help="hardware profile (auto | local_4gb | local_overdrive | colab_overdrive)")
    ap.add_argument("--res", choices=["720p", "1080p", "4k"], default=None, help="output resolution preset")
    ap.add_argument("--volumetric-clouds", dest="volumetric_clouds", action="store_true", default=None,
                    help="enable volumetric raymarched clouds")
    ap.add_argument("--no-volumetric-clouds", dest="volumetric_clouds", action="store_false",
                    help="disable volumetric raymarched clouds")
    ap.add_argument("--paint-mode", choices=["off", "subtle_gouache", "impasto_oil"], default=None,
                    help="stylized paint post-process mode")
    a = ap.parse_args()
    t_all = time.time()
    cfg = load_project_defaults(ROOT, Path(a.config) if a.config else None)
    tc = find_toolchain()
    env = runtime_env(tc)
    # Apply discovered toolchain/Vulkan paths once at startup (thread-safe for --batch)
    os.environ.update(env)

    # Ensure engine_core is built before asset baking, --list-devices, or rendering
    t_build = time.time()
    exe = engine_binary()
    if a.rebuild or exe is None or engine_stale(exe):
        exe = build_engine(force=a.rebuild)
    build_sec = time.time() - t_build

    if a.list_devices:
        subprocess.run([str(exe), "--list-devices"], env=env, check=True)
        return

    if a.batch:
        # Pipelined multi-video batch: prepare video k+1 (CPU parse/assets) while video k renders on GPU
        with ThreadPoolExecutor(max_workers=1) as prep_pool:
            next_fut = prep_pool.submit(_prepare_job, a, cfg, a.batch[0], exe, env)
            for idx, _scr in enumerate(a.batch):
                job = next_fut.result()
                if idx + 1 < len(a.batch):
                    next_fut = prep_pool.submit(_prepare_job, a, cfg, a.batch[idx + 1], exe, env)
                _execute_render_and_post(a, cfg, job, exe, env, batch_mode=True)
                t_map = {"build": build_sec if idx == 0 else 0.0, **job["timings"]}
                log(f"[batch {idx + 1}/{len(a.batch)}] " + "  ".join(f"{k}={v:.1f}s" for k, v in t_map.items()))
        log(f"[done] batch ({len(a.batch)} videos) total={time.time() - t_all:.1f}s")
        return

    job = _prepare_job(a, cfg, None, exe, env)
    _execute_render_and_post(a, cfg, job, exe, env, batch_mode=False)
    timings = {"build": build_sec, **job["timings"]}
    log("[done] " + "  ".join(f"{k}={v:.1f}s" for k, v in timings.items()) + f"  total={time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
