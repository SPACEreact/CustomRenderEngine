"""Post-production layer (Layer 4): FFmpeg compositor.

Ingests the rendered PNG sequence, syncs the soundtrack (synthesised cues and/or a user track),
applies the creative grade, vignette, film grain, letterbox, timed text overlays, title card and
fades, then encodes an H.264/AAC MP4.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

GRADES = {
    "teal_orange": "colorbalance=rs=-0.06:gs=-0.01:bs=0.09:rm=0.02:bm=-0.02:rh=0.09:gh=0.03:bh=-0.07,"
                   "eq=contrast=1.08:saturation=1.12",
    "cold": "colorbalance=rs=-0.07:bs=0.07:rm=-0.03:bm=0.05,eq=contrast=1.05:saturation=0.88",
    "warm": "colorbalance=rs=0.06:bs=-0.06:rm=0.04:bm=-0.03,eq=contrast=1.04:saturation=1.06",
    "neutral": "eq=contrast=1.03",
    "bleach_bypass": "eq=contrast=1.28:saturation=0.45:brightness=0.01",
    "noir": "hue=s=0,eq=contrast=1.32:brightness=-0.01",
}


def _font() -> str:
    for cand in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
                 "C:/Windows/Fonts/arialbd.ttf", "/Library/Fonts/Arial Bold.ttf"):
        if Path(cand).exists():
            return cand
    try:
        out = subprocess.run(["fc-match", "sans:bold", "--format=%{file}"], capture_output=True, text=True, timeout=10)
        if out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _esc(text: str) -> str:
    return (text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\u2019").replace("%", "\\%")
            .replace(",", "\\,"))


def _ffpath(p: Path) -> str:
    return str(p).replace("\\", "/").replace(":", "\\:")


def parse_resolution(spec: str | None) -> tuple[int, int] | None:
    if not spec:
        return None
    s = str(spec).strip().lower().replace(":", "x")
    if "x" not in s:
        return None
    a, b = s.split("x", 1)
    w, h = max(64, int(a)) & ~1, max(64, int(b)) & ~1
    return w, h


def build_filter(post: dict, width: int, height: int, duration: float) -> str:
    # When in-engine float color grading ran (manifest contains "look" / engine_grade=True),
    # skip FFmpeg's 8-bit sRGB colorbalance/eq pass to prevent double-grading and sky banding.
    grade_in_engine = bool(post.get("engine_grade"))
    f: list[str] = []
    if not grade_in_engine:
        f.append(GRADES.get(post.get("grade", "neutral"), GRADES["neutral"]))
    # engine renders apply vignette + film grain in the engine's composite pass (after tone mapping)
    film_in_engine = bool(post.get("engine_film"))
    vig = 0.0 if film_in_engine else float(post.get("vignette", 0.0))
    if vig > 0:
        f.append(f"vignette=angle={0.25 + 0.5 * vig:.3f}")
    grain = 0.0 if film_in_engine else float(post.get("grain", 0.0))
    if grain > 0:
        f.append(f"noise=alls={max(1, int(grain * 180))}:allf=t")
    # Crisp high-res upscale BEFORE letterbox/drawtext so bars and titles render at native target sharpness.
    up = parse_resolution(post.get("upscale"))
    up_filter = str(post.get("upscale_filter") or "lanczos_cas").strip().lower()
    if up and up != (width, height) and up_filter != "none":
        uw, uh = up
        if up_filter == "lanczos":
            f.append(f"scale={uw}:{uh}:flags=lanczos+accurate_rnd+full_chroma_int")
        elif up_filter == "zscale":
            f.append(f"format=gbrp,zscale=w={uw}:h={uh}:f=lanczos:d=error_diffusion,format=gbrp,cas=strength=0.18")
        else:  # default "lanczos_cas"
            f.append(f"scale={uw}:{uh}:flags=lanczos+accurate_rnd+full_chroma_int")
            f.append("cas=strength=0.22")
        width, height = uw, uh
    if post.get("letterbox"):
        bar = max(0, int((height - width / 2.39) / 2))
        if bar > 0:
            f.append(f"drawbox=x=0:y=0:w=iw:h={bar}:color=black:t=fill")
            f.append(f"drawbox=x=0:y=ih-{bar}:w=iw:h={bar}:color=black:t=fill")
    if not post.get("no_overlays"):
        font = _font()
        fontopt = f"fontfile='{_ffpath(Path(font))}':" if font else ""
        size = max(14, height // 26)
        for ov in post.get("overlays", []):
            a, b = float(ov["start"]), float(ov["end"])
            alpha = f"if(lt(t\\,{a + 0.5:.3f})\\,(t-{a:.3f})/0.5\\,if(gt(t\\,{b - 0.5:.3f})\\,({b:.3f}-t)/0.5\\,1))"
            f.append(f"drawtext={fontopt}text='{_esc(ov['text'])}':fontsize={size}:fontcolor=white:"
                     f"x=w*0.06:y=h*0.78:alpha='{alpha}':enable='between(t,{a:.3f},{b:.3f})':"
                     f"shadowcolor=black@0.6:shadowx=2:shadowy=2")
        title = post.get("title_card") or ""
        if title:
            a = max(0.0, duration - 2.6)
            b = duration
            alpha = f"min(1\\,(t-{a:.3f})/0.8)"
            f.append(f"drawtext={fontopt}text='{_esc(title.upper())}':fontsize={int(size * 2.1)}:fontcolor=white:"
                     f"x=(w-text_w)/2:y=(h-text_h)/2:alpha='{alpha}':enable='between(t,{a:.3f},{b:.3f})'")
    fi, fo = float(post.get("fade_in", 0)), float(post.get("fade_out", 0))
    if fi > 0:
        f.append(f"fade=t=in:st=0:d={fi:.3f}")
    if fo > 0:
        f.append(f"fade=t=out:st={max(0.0, duration - fo):.3f}:d={fo:.3f}")
    f.append("scale=out_color_matrix=bt709:out_range=tv")
    f.append("format=yuv420p")
    f.append("setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
    return ",".join(f)


def compose(frames_dir: Path, fps: int, width: int, height: int, duration: float, post: dict, out_path: Path,
            synth_audio: Path | None = None, user_audio: Path | None = None, log=print) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    first = sorted(frames_dir.glob("frame_*.png"))
    if not first:
        raise RuntimeError(f"no frames in {frames_dir}")
    start = int(first[0].stem.split("_")[1])
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(start),
           "-i", str(frames_dir / "frame_%05d.png")]
    audio_inputs = [p for p in (synth_audio, user_audio) if p and Path(p).exists()]
    for a in audio_inputs:
        cmd += ["-i", str(a)]
    vf = build_filter(post, width, height, duration)
    fc = f"[0:v]{vf}[v]"
    maps = ["-map", "[v]"]
    fo = float(post.get("fade_out", 0))
    afade = f"afade=t=out:st={max(0.0, duration - max(fo, 0.5)):.3f}:d={max(fo, 0.5):.3f}"
    if len(audio_inputs) == 2:   # user track on top, synthesized SFX/ambience ducked under it
        fc += (f";[1:a]volume=0.55[sfx];[2:a]volume=1.0[usr];[sfx][usr]amix=inputs=2:duration=first:normalize=0,"
               f"atrim=0:{duration:.3f},{afade}[a]")
        maps += ["-map", "[a]"]
    elif len(audio_inputs) == 1:
        fc += f";[1:a]apad,atrim=0:{duration:.3f},{afade}[a]"
        maps += ["-map", "[a]"]
    cmd += ["-filter_complex", fc] + maps
    crf = max(0, min(51, int(post.get("crf", 18))))
    preset = str(post.get("x264_preset") or "medium")
    cmd += [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-r", str(fps),
    ]
    if audio_inputs:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-t", f"{duration:.3f}", "-movflags", "+faststart", str(out_path)]
    up = parse_resolution(post.get("upscale"))
    up_flt = str(post.get("upscale_filter") or "lanczos_cas").strip().lower()
    up_note = f" upscale {width}x{height}->{up[0]}x{up[1]} ({up_flt})" if up and up != (width, height) and up_flt != "none" else ""
    log(f"[post] libx264 preset={preset} crf={crf} bt709{up_note}: "
        + " ".join(c if " " not in c else f'"{c}"' for c in cmd[:10]) + " ...")
    subprocess.run(cmd, check=True)
    return out_path
