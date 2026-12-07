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
from orchestrator.post_production import compose  # noqa: E402
from orchestrator.scene_builder import SceneBuilder  # noqa: E402
from orchestrator.scene_schema import slug  # noqa: E402
from orchestrator.script_parser import parse_script  # noqa: E402

ENGINE_DIR = ROOT / "engine_core"
BUILD_DIR = ENGINE_DIR / "build"
STAGES = ["scene", "assets", "render", "post"]


def log(msg: str):
    print(msg, flush=True)


def engine_binary() -> Path | None:
    exe = "engine_core.exe" if platform.system() == "Windows" else "engine_core"
    for p in (BUILD_DIR / exe, BUILD_DIR / "Release" / exe, BUILD_DIR / "RelWithDebInfo" / exe):
        if p.exists():
            return p
    return None


def shader_dir() -> Path:
    return BUILD_DIR / "shaders"


def build_engine(force: bool = False) -> Path:
    t = time.time()
    if not shutil.which("cmake"):
        raise SystemExit("cmake not found: install CMake 3.20+ and the Vulkan SDK")
    if force or not (BUILD_DIR / "CMakeCache.txt").exists():
        subprocess.run(["cmake", "-S", str(ENGINE_DIR), "-B", str(BUILD_DIR), "-DCMAKE_BUILD_TYPE=Release"], check=True)
    proc = subprocess.run(["cmake", "--build", str(BUILD_DIR), "--config", "Release", "-j", str(os.cpu_count() or 4)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-6000:] + proc.stderr[-6000:])
        raise SystemExit("engine build failed (compiler output above)")
    exe = engine_binary()
    if not exe:
        raise SystemExit("engine build produced no binary")
    log(f"[build] engine_core ready ({time.time() - t:.1f}s): {exe.relative_to(ROOT)}")
    return exe


def engine_stale(exe: Path) -> bool:
    srcs = list((ENGINE_DIR / "src").glob("*")) + list((ENGINE_DIR / "shaders").glob("*")) + [ENGINE_DIR / "CMakeLists.txt"]
    return any(p.stat().st_mtime > exe.stat().st_mtime for p in srcs)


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script", nargs="?", help="script file (.txt/.md); default: first file in scripts/")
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
    ap.add_argument("--audio", help="user audio file to mix in (overrides scene audio.user_file)")
    ap.add_argument("--vram-limit", type=float, default=2.5,
                    help="peak VRAM ceiling in GB; the engine aborts past it and the run fails (default 2.5)")
    ap.add_argument("--width", type=int, help="output width (overrides the script)")
    ap.add_argument("--height", type=int, help="output height (overrides the script)")
    ap.add_argument("--fps", type=int, help="frame rate (overrides the script)")
    ap.add_argument("--out-name", help="write frames to output/<name>/ and the video to output/<name>.mp4")
    a = ap.parse_args()
    t_all = time.time()
    timings = {}

    # ---------------------------------------------------------------- Layer 1: orchestration
    t = time.time()
    if a.scene:
        sp = Path(a.scene)
        raw = yaml.safe_load(sp.read_text()) if sp.suffix in (".yaml", ".yml") else json.loads(sp.read_text())
        from orchestrator.scene_schema import normalize_scene
        scene = normalize_scene(raw)
    else:
        script = Path(a.script) if a.script else next(iter(sorted((ROOT / "scripts").glob("*.*"))), None)
        if not script or not script.exists():
            raise SystemExit("no script given and scripts/ is empty")
        scene = orchestrate(script, Path(a.notes) if a.notes else None, a.parser)
    for key in ("width", "height", "fps"):
        if getattr(a, key):
            scene[key] = getattr(a, key)
    if a.width or a.height or a.fps:
        from orchestrator.scene_schema import normalize_scene
        scene = normalize_scene(scene)
    out_dir = ROOT / "output" / (slug(a.out_name) if a.out_name else slug(scene["title"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scene.json").write_text(json.dumps(scene, indent=2))
    (out_dir / "scene.yaml").write_text(yaml.safe_dump(scene, sort_keys=False, allow_unicode=True))
    timings["parse"] = time.time() - t
    log(f"[orchestrator] {len(scene['shots'])} shots, {sum(s['duration'] for s in scene['shots']):.1f}s "
        f"-> {(out_dir / 'scene.json').relative_to(ROOT)} (+ .yaml)")
    for s in scene["shots"]:
        log(f"  {s['id']}: {s['duration']:.1f}s camera={s['camera']['move']}/{s['camera']['framing']} "
            f"light={s['lighting']['mood']} elements={[e['asset'] for e in s['elements']]} "
            f"vfx={[k for k, v in s['vfx'].items() if v is True]}")
    if a.stage == "scene":
        return

    # ---------------------------------------------------------------- Layer 2: assets + render manifest
    # the engine is needed here: impostor baking, ship normalization and BC7/KTX2 texture encoding
    t = time.time()
    exe = engine_binary()
    needs_bake = True
    if needs_bake and (a.rebuild or exe is None or engine_stale(exe)):
        exe = build_engine(force=a.rebuild)
    timings["build"] = time.time() - t
    t = time.time()
    built = SceneBuilder(ROOT, log, engine=exe, shader_dir=shader_dir()).build(scene, out_dir)
    manifest, events = built["manifest"], built["events"]
    (out_dir / "render_scene.json").write_text(json.dumps(manifest, indent=1))
    beds = scene["audio"]["beds"]
    storm = max((s["vfx"]["storm_intensity"] for s in scene["shots"]), default=0.0)
    synth = audio.synthesize({"duration": manifest["duration"], "mood": scene["audio"]["mood"],
                              "storm_intensity": storm, "beds": beds, "thunder": events["thunder"],
                              "impacts": events["impacts"]}, out_dir / "soundtrack.wav")
    (out_dir / "events.json").write_text(json.dumps(events, indent=1))
    timings["assets"] = time.time() - t
    log(f"[assets] manifest -> {(out_dir / 'render_scene.json').relative_to(ROOT)}; soundtrack "
        f"({len(events['thunder'])} thunder, {len(events['impacts'])} impacts) -> {synth.relative_to(ROOT)}")
    if a.stage == "assets":
        return

    # ---------------------------------------------------------------- Layer 3: rendering core
    t = time.time()
    exe = engine_binary()
    if (a.rebuild and not needs_bake) or exe is None or engine_stale(exe):
        exe = build_engine(force=a.rebuild)
    timings["build"] += time.time() - t
    t = time.time()
    frames_dir = out_dir if a.out_name else out_dir / "frames"
    if frames_dir.exists() and not a.frames and not a.out_name:
        shutil.rmtree(frames_dir)
    cmd = [str(exe), "--scene", str(out_dir / "render_scene.json"), "--root", str(ROOT), "--shaders", str(shader_dir()),
           "--out", str(frames_dir), "--scale", str(0.5 if a.preview else a.scale)]
    if a.frames:
        cmd += ["--frames", a.frames]
    if a.denoise:
        cmd.append("--denoise")
    if a.validation:
        cmd.append("--validation")
    cmd += ["--vram-limit", str(a.vram_limit), "--report-dir", str(out_dir)]
    log("[render] " + " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)))
    subprocess.run(cmd, check=True)
    timings["render"] = time.time() - t
    report = out_dir / "vram_report.json"
    if report.exists():
        vr = json.loads(report.read_text())
        log(f"[render] peak VRAM {vr['peak_mb']:.1f} MB (limit {a.vram_limit * 1024:.0f} MB) -> {report.relative_to(ROOT)}")
        if vr["peak_mb"] > a.vram_limit * 1024:
            raise SystemExit(f"peak VRAM {vr['peak_mb']:.1f} MB exceeds --vram-limit {a.vram_limit} GB")
    if a.stage == "render":
        return

    # ---------------------------------------------------------------- Layer 4: post-production
    t = time.time()
    scale = 0.5 if a.preview else a.scale
    w = max(64, round(manifest["width"] * scale)) & ~1
    h = max(64, round(manifest["height"] * scale)) & ~1
    n_frames = len(list(frames_dir.glob("frame_*.png")))
    duration = n_frames / manifest["fps"]
    post = {**scene["post"], "overlays": events["overlays"], "engine_film": "post" in manifest}
    if a.frames:
        post.update(fade_in=0, fade_out=0, title_card="", overlays=[])
    user_audio = Path(a.audio) if a.audio else (ROOT / scene["audio"]["user_file"] if scene["audio"]["user_file"] else None)
    video = compose(frames_dir, manifest["fps"], w, h, duration, post, (ROOT / "output" / f"{slug(a.out_name)}.mp4") if a.out_name else out_dir / f"{slug(scene['title'])}.mp4",
                    synth_audio=None if a.frames else synth, user_audio=user_audio, log=log)
    timings["post"] = time.time() - t
    log(f"[post] video -> {video.relative_to(ROOT)} ({video.stat().st_size / 1e6:.1f} MB, {duration:.2f}s)")
    log("[done] " + "  ".join(f"{k}={v:.1f}s" for k, v in timings.items()) + f"  total={time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
