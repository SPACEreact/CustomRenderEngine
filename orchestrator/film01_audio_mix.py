"""Film 01 Phase 4 — 100% Real Mixkit Music & SFX Cinematic Audio Mixer & Mastering Engine.

Film 01: *Threshold of the Crimson Wind* (exact 60.000 s @ 48,000 Hz stereo 16-bit PCM)
Reads `output/film_01/03_storyboard/storyboard.json` and mixes ONLY verified royalty-free Mixkit
tracks from `assets/audio/mixkit/` (ZERO synthetic oscillators or synthetic noise!):
  - Syncs every SFX cue directly to `storyboard.json` shot timestamps & emotional beats.
  - Aligns `mixkit-movie-trailer-whoosh-hit-2919.wav` transient peak (`3.17s`) onto exact `39.000s` (S08 Gale Impact).
  - Applies uncanny S04 stillness dip (`18.0-23.0s`), S05-S07 dread heartbeat & gale build, S08-S09
    heroic *Epical Drums 05* + storm climax, and S10 crossfade back into *Forest Mist Whispers* + shrine bell
    with smooth `1.5s` cosine fade-out to `60.000s`.
  - Masters via two-pass FFmpeg EBU R128 `loudnorm` (`I=-14.0 LUFS`, `TP=-1.0 dBTP`, `linear=true`) ->
    zero clipping, preserved dramatic dynamic contrast!
  - Preserves all 11 Mixkit entries (+ 5 CC0 Poly Haven + 2 MIT code entries) in `assets/attribution_log.txt`.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 48000
DURATION_SEC = 60.0
TOTAL_SAMPLES = int(round(SR * DURATION_SEC))  # Exact 2,880,000 samples = 60.000000 s

MIXKIT_TRACKS: list[dict] = [
    {
        "role": "music_calm",
        "asset_id": "mixkit_forest_mist_whispers_148",
        "asset_name": "Forest Mist Whispers",
        "filename": "mixkit-forest-mist-whispers-148.mp3",
        "url": "https://mixkit.co/free-stock-music/ambient/",
        "author": "Mixkit Stock Music",
        "license": "Mixkit Sound Effects / Stock Music Free License",
    },
    {
        "role": "music_dramatic",
        "asset_id": "mixkit_epical_drums_05_680",
        "asset_name": "Epical Drums 05",
        "filename": "mixkit-epical-drums-05-680.mp3",
        "url": "https://mixkit.co/free-stock-music/tag/cinematic/",
        "author": "Mixkit Stock Music",
        "license": "Mixkit Sound Effects / Stock Music Free License",
    },
    {
        "role": "sfx_ambient_wind",
        "asset_id": "mixkit_wind_blowing_ambience_2658",
        "asset_name": "Wind blowing ambience",
        "filename": "mixkit-wind-blowing-ambience-2658.wav",
        "url": "https://mixkit.co/free-sound-effects/wind/",
        "author": "Mixkit Sound Effects",
        "license": "Mixkit Sound Effects Free License",
    },
    {
        "role": "sfx_gale_wind",
        "asset_id": "mixkit_strong_wild_wind_in_a_storm_2407",
        "asset_name": "Strong wild wind in a storm",
        "filename": "mixkit-strong-wild-wind-in-a-storm-2407.wav",
        "url": "https://mixkit.co/free-sound-effects/storm/",
        "author": "Mixkit Sound Effects",
        "license": "Mixkit Sound Effects Free License",
    },
    {
        "role": "sfx_rustling_grass",
        "asset_id": "mixkit_dry_leaves_rustling_2430",
        "asset_name": "Dry leaves rustling",
        "filename": "mixkit-dry-leaves-rustling-2430.wav",
        "url": "https://mixkit.co/free-sound-effects/discover/leaves/",
        "author": "Mixkit Sound Effects",
        "license": "Mixkit Sound Effects Free License",
    },
    {
        "role": "sfx_distant_chime",
        "asset_id": "mixkit_relaxing_bell_chime_3109",
        "asset_name": "Relaxing bell chime",
        "filename": "mixkit-relaxing-bell-chime-3109.wav",
        "url": "https://mixkit.co/free-sound-effects/chimes/",
        "author": "Mixkit Sound Effects",
        "license": "Mixkit Sound Effects Free License",
    },
    {
        "role": "sfx_footsteps",
        "asset_id": "mixkit_footsteps_on_tall_grass_532",
        "asset_name": "Footsteps on tall grass",
        "filename": "mixkit-footsteps-on-tall-grass-532.wav",
        "url": "https://mixkit.co/free-sound-effects/footsteps/",
        "author": "Mixkit Sound Effects",
        "license": "Mixkit Sound Effects Free License",
    },
    {
        "role": "sfx_cloth_flutter",
        "asset_id": "mixkit_cloth_slide_out_1898",
        "asset_name": "Cloth slide out",
        "filename": "mixkit-cloth-slide-out-1898.wav",
        "url": "https://mixkit.co/free-sound-effects/discover/cloth/",
        "author": "Mixkit Sound Effects",
        "license": "Mixkit Sound Effects Free License",
    },
    {
        "role": "sfx_wood_creak",
        "asset_id": "mixkit_slow_creaking_floorboard_178",
        "asset_name": "Slow creaking floorboard",
        "filename": "mixkit-slow-creaking-floorboard-178.wav",
        "url": "https://mixkit.co/free-sound-effects/wood/",
        "author": "Mixkit Sound Effects",
        "license": "Mixkit Sound Effects Free License",
    },
    {
        "role": "sfx_tension_rumble",
        "asset_id": "mixkit_cinematic_mystery_heartbeat_transition_492",
        "asset_name": "Cinematic mystery heartbeat transition",
        "filename": "mixkit-cinematic-mystery-heartbeat-transition-492.wav",
        "url": "https://mixkit.co/free-sound-effects/cinematic/",
        "author": "Mixkit Sound Effects",
        "license": "Mixkit Sound Effects Free License",
    },
    {
        "role": "sfx_wind_impact",
        "asset_id": "mixkit_movie_trailer_whoosh_hit_2919",
        "asset_name": "Movie trailer whoosh hit",
        "filename": "mixkit-movie-trailer-whoosh-hit-2919.wav",
        "url": "https://mixkit.co/free-sound-effects/wind/",
        "author": "Mixkit Sound Effects",
        "license": "Mixkit Sound Effects Free License",
    },
]


def _decode_stereo_48k(path: Path) -> np.ndarray:
    """Decode any audio file (.wav/.mp3) via FFmpeg to stereo float64 at exact 48,000 Hz."""
    if not path.exists():
        raise FileNotFoundError(f"Missing Mixkit audio file: {path}")
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    )
    arr = np.frombuffer(raw, dtype="<f4").reshape(-1, 2).astype(np.float64)
    if len(arr) == 0:
        raise RuntimeError(f"Empty decoded audio: {path}")
    return arr


def _piecewise_env(n_samples: int, pts: list[tuple[float, float]]) -> np.ndarray:
    """Smooth cosine-interpolated gain automation curve across `(time_sec, gain)` control points."""
    t = np.arange(n_samples, dtype=np.float64) / SR
    pts_s = sorted(pts, key=lambda x: x[0])
    out = np.full(n_samples, pts_s[0][1], dtype=np.float64)
    for (t0, g0), (t1, g1) in zip(pts_s[:-1], pts_s[1:]):
        if t1 <= t0 + 1e-6:
            out[t >= t1] = g1
            continue
        m = (t >= t0) & (t < t1)
        u = (t[m] - t0) / (t1 - t0)
        # Smooth cosine ease between automation nodes
        w = 0.5 - 0.5 * np.cos(math.pi * u)
        out[m] = g0 + (g1 - g0) * w
    out[t >= pts_s[-1][0]] = pts_s[-1][1]
    return out


def _loop_crossfade(clip: np.ndarray, total_samples: int, xfade_sec: float = 2.0) -> np.ndarray:
    """Seamlessly tile a shorter real audio recording with equal-power cosine crossfade."""
    xf = min(int(round(xfade_sec * SR)), len(clip) // 3)
    stride = max(1, len(clip) - xf)
    out = np.zeros((total_samples, 2), dtype=np.float64)
    pos = 0
    first = True
    while pos < total_samples:
        seg = clip.copy()
        if not first and xf > 0:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, xf))
            seg[:xf] *= ramp[:, None]
        end = min(pos + len(seg), total_samples)
        n = end - pos
        if pos + len(seg) < total_samples and xf > 0 and n > xf:
            ramp_out = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, xf))
            seg[-xf:] *= ramp_out[:, None]
        out[pos:end] += seg[:n]
        pos += stride
        first = False
    return out


def _add_clip(
    bus: np.ndarray,
    clip: np.ndarray,
    start_sec: float,
    gain: float = 1.0,
    src_offset_sec: float = 0.0,
    max_dur_sec: float | None = None,
    fade_in_sec: float = 0.02,
    fade_out_sec: float = 0.05,
    pan: float = 0.0,
) -> None:
    """Layer a real Mixkit clip onto `bus` with smooth fades & optional stereo pan (`-1..+1`)."""
    s0 = int(round(src_offset_sec * SR))
    seg = clip[s0:]
    if max_dur_sec is not None:
        seg = seg[: int(round(max_dur_sec * SR))]
    if len(seg) == 0:
        return
    seg = seg.copy() * float(gain)

    fi = min(int(round(fade_in_sec * SR)), len(seg) // 2)
    fo = min(int(round(fade_out_sec * SR)), len(seg) // 2)
    if fi > 1:
        seg[:fi] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fi)))[:, None]
    if fo > 1:
        seg[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fo)))[:, None]

    # Constant-power stereo pan tilt
    if abs(pan) > 1e-3:
        theta = (max(-1.0, min(1.0, pan)) * 0.5 + 0.5) * (math.pi * 0.5)
        l_g = math.cos(theta) * math.sqrt(2.0)
        r_g = math.sin(theta) * math.sqrt(2.0)
        seg[:, 0] *= l_g
        seg[:, 1] *= r_g

    dst0 = int(round(start_sec * SR))
    src_trim = 0
    if dst0 < 0:
        src_trim = -dst0
        dst0 = 0
    if dst0 >= len(bus) or src_trim >= len(seg):
        return
    n = min(len(seg) - src_trim, len(bus) - dst0)
    bus[dst0 : dst0 + n] += seg[src_trim : src_trim + n]


def _write_wav_f32(path: Path, data: np.ndarray) -> None:
    """Write uncompressed IEEE float32 WAV cleanly for lossless FFmpeg mastering input."""
    pcm = np.clip(data, -4.0, 4.0).astype("<f4")
    # Use FFmpeg to pack exact float32 stereo WAV cleanly without extra dependencies
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
        "-c:a", "pcm_f32le", str(path),
    ]
    subprocess.run(cmd, input=pcm.tobytes(), check=True)


def _master_loudnorm_2pass(raw_wav: Path, out_wav: Path) -> dict:
    """Two-pass FFmpeg EBU R128 loudnorm (`I=-14.0 LUFS`, `TP=-1.0 dBTP`, `LRA=11`, `linear=true`)."""
    # Pass 1: measure true integrated loudness & true peak without distorting dynamics
    p1 = subprocess.run(
        [
            "ffmpeg", "-v", "info", "-i", str(raw_wav),
            "-af", "loudnorm=I=-14.0:TP=-1.0:LRA=11.0:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, check=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.S)
    if not m:
        raise RuntimeError(f"Failed to parse loudnorm pass-1 stats:\n{p1.stderr[-800:]}")
    st = json.loads(m.group(0))

    # Pass 2: exact linear loudness normalization + true-peak brickwall safety at -1.0 dBTP -> exact 60.000s 16-bit PCM!
    filt = (
        f"loudnorm=I=-14.0:TP=-1.0:LRA=11.0:"
        f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
        f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
        f"offset={st['target_offset']}:linear=true:print_format=json,"
        f"atrim=0:{DURATION_SEC:.6f},apad=whole_dur={DURATION_SEC:.6f}"
    )
    p2 = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "info", "-i", str(raw_wav),
            "-af", filt,
            "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le",
            str(out_wav),
        ],
        capture_output=True, text=True, check=True,
    )
    m2 = re.search(r"\{[^{}]*\"output_i\"[^{}]*\}", p2.stderr, re.S)
    out_stats = json.loads(m2.group(0)) if m2 else {}

    # Independent verification via ffprobe + volumedetect
    vd = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(out_wav), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    max_vol = re.search(r"max_volume:\s*([-\d.]+)\s*dB", vd.stderr)
    mean_vol = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", vd.stderr)
    with wave.open(str(out_wav), "rb") as wf:
        n_ch, sw, fr, n_fr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()

    return {
        "channels": n_ch,
        "sample_width_bytes": sw,
        "sample_rate": fr,
        "total_samples": n_fr,
        "duration_sec": round(n_fr / float(fr), 6),
        "loudnorm": out_stats,
        "max_volume_db": float(max_vol.group(1)) if max_vol else None,
        "mean_volume_db": float(mean_vol.group(1)) if mean_vol else None,
    }


def mix_film01_audio(root: Path, log=print) -> dict:
    """Build exact 60.000 s Film 01 stereo master from 11 verified Mixkit audio files."""
    root = Path(root).resolve()
    sb_path = root / "output" / "film_01" / "03_storyboard" / "storyboard.json"
    sb = json.loads(sb_path.read_text(encoding="utf-8"))
    mixkit_dir = root / "assets" / "audio" / "mixkit"
    out_wav = root / "output" / "film_01" / "04_renders" / "film01_mixkit_audio.wav"
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    # Decode all 11 verified real Mixkit files (ZERO synthetic audio!)
    clips: dict[str, np.ndarray] = {}
    for tr in MIXKIT_TRACKS:
        p = mixkit_dir / tr["filename"]
        clips[tr["role"]] = _decode_stereo_48k(p)
        log(f"[audio] loaded {tr['role']:18s}: {tr['filename']} ({len(clips[tr['role']])/SR:.2f}s)")

    # Locate exact transient peak of `sfx_wind_impact` so the trailer hit lands RIGHT on S08 (39.000s)!
    whoosh_clip = clips["sfx_wind_impact"]
    whoosh_peak_sec = float(np.argmax(np.abs(whoosh_clip).max(axis=1))) / SR
    log(f"[audio] whoosh-hit peak detected at {whoosh_peak_sec:.3f}s -> anchoring hit directly to 39.000s (S08 impact)")

    # Build shot absolute start-time lookup directly from `storyboard.json`
    fps = float(sb["fps"])
    shot_t0 = {s["shot_id"]: float(s["start_frame"]) / fps for s in sb["shots"]}
    assert abs(shot_t0["S01"] - 0.0) < 1e-4
    assert abs(shot_t0["S04"] - 18.0) < 1e-4
    assert abs(shot_t0["S05"] - 23.0) < 1e-4
    assert abs(shot_t0["S08"] - 39.0) < 1e-4
    assert abs(shot_t0["S10"] - 53.0) < 1e-4

    mix = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)

    # ---- LAYER 1: Calm/Aftermath Ambient Score (`Forest Mist Whispers`)
    # Active 0.0-18.0s (S01-S03), dips abruptly into uncanny hush at 18.0s (S04), blooms back 53.0-60.0s (S10)!
    calm_bed = clips["music_calm"][int(4.2 * SR) : int(4.2 * SR) + TOTAL_SAMPLES]
    calm_env = _piecewise_env(TOTAL_SAMPLES, [
        (0.0, 0.00), (0.6, 0.42), (12.5, 0.44), (17.6, 0.36),
        (18.05, 0.045), (22.6, 0.035), (23.3, 0.00),
        (52.2, 0.00), (53.6, 0.42), (57.8, 0.40), (58.5, 0.34), (60.0, 0.00),
    ])
    mix += calm_bed * calm_env[:, None]

    # ---- LAYER 2: Epic Heroic Climax Score (`Epical Drums 05`)
    # Teases softly into S07 (35.5-39.0s), explodes to full heroic climax at 39.0s (S08-S09), resolves at 53.0s!
    drums_clip = clips["music_dramatic"]
    drums_bus = np.zeros_like(mix)
    # Start drums at t=35.2s from offset 0.2s so the natural opening build explodes right on 39.0s!
    _add_clip(drums_bus, drums_clip, start_sec=35.2, gain=1.0, src_offset_sec=0.2,
              max_dur_sec=21.5, fade_in_sec=0.8, fade_out_sec=2.6)
    drums_env = _piecewise_env(TOTAL_SAMPLES, [
        (0.0, 0.0), (35.2, 0.0), (37.6, 0.20), (38.85, 0.42),
        (39.02, 0.82), (45.0, 0.90), (52.4, 0.86), (53.8, 0.24), (56.0, 0.0), (60.0, 0.0),
    ])
    mix += drums_bus * drums_env[:, None]

    # ---- LAYER 3: Ambient Hillside Wind (`Wind blowing ambience` — 61.84s continuous real recording!)
    amb_wind = clips["sfx_ambient_wind"][:TOTAL_SAMPLES]
    amb_env = _piecewise_env(TOTAL_SAMPLES, [
        (0.0, 0.00), (0.5, 0.28), (7.0, 0.30), (13.0, 0.27), (17.5, 0.20),
        (18.05, 0.025), (22.8, 0.025), (23.6, 0.16), (29.0, 0.22),
        (34.5, 0.18), (39.0, 0.12), (52.5, 0.15), (53.8, 0.30), (58.2, 0.24), (60.0, 0.00),
    ])
    mix += amb_wind * amb_env[:, None]

    # ---- LAYER 4: Roaring Storm Gale (`Strong wild wind in a storm`, seamless active-core crossfade loop!)
    # Trim silent tail (>10.6s) and loop seamlessly across S06 tail -> S07 -> S08 -> S09 -> S10 taper!
    gale_core = clips["sfx_gale_wind"][int(0.4 * SR) : int(10.6 * SR)]
    gale_loop = _loop_crossfade(gale_core, TOTAL_SAMPLES, xfade_sec=2.2)
    gale_env = _piecewise_env(TOTAL_SAMPLES, [
        (0.0, 0.0), (33.0, 0.0), (33.8, 0.12), (35.2, 0.30), (38.7, 0.50),
        (39.05, 0.72), (45.2, 0.82), (52.5, 0.76), (54.2, 0.28), (57.2, 0.06), (59.5, 0.0), (60.0, 0.0),
    ])
    mix += gale_loop * gale_env[:, None]

    # ---- LAYER 5: Tension / Dread Heartbeat Bed (`Cinematic mystery heartbeat transition`)
    # Enters cleanly at S05 (23.0s), intensifies through S06 dread eyes close-up & S07 OTS, cuts cleanly at S08 impact!
    hb_bus = np.zeros_like(mix)
    _add_clip(hb_bus, clips["sfx_tension_rumble"], start_sec=23.0, gain=1.0,
              src_offset_sec=1.0, max_dur_sec=17.0, fade_in_sec=0.8, fade_out_sec=0.7)
    hb_env = _piecewise_env(TOTAL_SAMPLES, [
        (0.0, 0.0), (22.9, 0.0), (23.8, 0.32), (28.8, 0.42),
        (29.3, 0.56), (34.5, 0.62), (38.6, 0.52), (39.15, 0.0), (60.0, 0.0),
    ])
    mix += hb_bus * hb_env[:, None]

    # S01-S10 SFX clips (soft-tame footsteps' isolated 0.94 transient spike so tall-grass crunch sits cleanly in linear master!)
    sfx_leaves = clips["sfx_rustling_grass"]
    sfx_chime = clips["sfx_distant_chime"]
    sfx_steps = 0.55 * np.tanh(clips["sfx_footsteps"] * (2.6 / 0.55))
    sfx_cloth = clips["sfx_cloth_flutter"]
    sfx_wood = clips["sfx_wood_creak"]

    # S01 (0-7s): grass rustle (1.4s), distant shrine bell chime (4.8s)
    _add_clip(mix, sfx_leaves, start_sec=shot_t0["S01"] + 1.4, gain=0.45, fade_in_sec=0.06, fade_out_sec=0.14, pan=-0.20)
    _add_clip(mix, sfx_leaves, start_sec=shot_t0["S01"] + 3.2, gain=0.35, fade_in_sec=0.08, fade_out_sec=0.18, pan=0.25)
    _add_clip(mix, sfx_chime,  start_sec=shot_t0["S01"] + 4.8, gain=0.32, fade_in_sec=0.01, fade_out_sec=0.20, pan=0.15)

    # S02 (7-13s) + S03 halt (13-14.5s): rhythmic footsteps on tall grass (7.4-14.5s), grass brush (8.2s), scarf (9.8s)
    _add_clip(mix, sfx_steps,  start_sec=shot_t0["S02"] + 0.4, gain=0.85, src_offset_sec=0.5,
              max_dur_sec=7.1, fade_in_sec=0.15, fade_out_sec=0.55, pan=-0.10)
    _add_clip(mix, sfx_leaves, start_sec=shot_t0["S02"] + 1.2, gain=0.50, fade_in_sec=0.05, fade_out_sec=0.14, pan=-0.15)
    _add_clip(mix, sfx_leaves, start_sec=shot_t0["S02"] + 4.0, gain=0.42, fade_in_sec=0.05, fade_out_sec=0.14, pan=0.18)
    _add_clip(mix, sfx_cloth,  start_sec=shot_t0["S02"] + 2.8, gain=0.32, fade_in_sec=0.04, fade_out_sec=0.14, pan=0.12)

    # S03 (13-18s): weathered Torii timber creak (14.8s), scarf settling (16.2s)
    _add_clip(mix, sfx_wood,   start_sec=shot_t0["S03"] + 1.8, gain=0.42, fade_in_sec=0.03, fade_out_sec=0.12, pan=0.28)
    _add_clip(mix, sfx_cloth,  start_sec=shot_t0["S03"] + 3.2, gain=0.24, fade_in_sec=0.04, fade_out_sec=0.18, pan=-0.10)

    # S04 (18-23s Stillness): eerie quiet + single soft harmonic shrine bell at 22.1s!
    _add_clip(mix, sfx_chime,  start_sec=shot_t0["S04"] + 4.1, gain=0.26, fade_in_sec=0.01, fade_out_sec=0.25, pan=0.08)

    # S05 (23-29s Tension): gnarled maple boughs groaning (24.8s), eddying dry leaves (26.8s)
    _add_clip(mix, sfx_wood,   start_sec=shot_t0["S05"] + 1.8, gain=0.68, fade_in_sec=0.03, fade_out_sec=0.14, pan=-0.25)
    _add_clip(mix, sfx_leaves, start_sec=shot_t0["S05"] + 3.8, gain=0.52, fade_in_sec=0.05, fade_out_sec=0.14, pan=0.22)

    # S06 (29-35s Dread): sharp scarlet scarf crack (31.4s)
    _add_clip(mix, sfx_cloth,  start_sec=shot_t0["S06"] + 2.4, gain=0.62, fade_in_sec=0.01, fade_out_sec=0.10, pan=0.18)

    # S07 (35-39s Approaching Gale): valley grass flattening (36.1s), scarf snapping (37.6s),
    # AND `Movie trailer whoosh hit` rising into exact peak SLAM on S08 frame 0 (39.000s)!
    _add_clip(mix, sfx_leaves, start_sec=shot_t0["S07"] + 1.1, gain=0.68, fade_in_sec=0.04, fade_out_sec=0.12, pan=-0.15)
    _add_clip(mix, sfx_cloth,  start_sec=shot_t0["S07"] + 2.6, gain=0.66, fade_in_sec=0.02, fade_out_sec=0.12, pan=0.22)
    _add_clip(mix, whoosh_clip, start_sec=shot_t0["S08"] - whoosh_peak_sec, gain=0.92,
              fade_in_sec=0.08, fade_out_sec=0.20, pan=0.0)

    # S08 (39-45s Gale Impact & Resolve): grounded footstep plant (39.6s), snapping cloth (40.5s, 43.2s), leaves (42.0s)
    step_pk_i = int(np.argmax(np.abs(clips["sfx_footsteps"]).max(axis=1)))
    step_hit_off = max(0.0, step_pk_i / SR - 0.12)
    _add_clip(mix, sfx_steps,  start_sec=shot_t0["S08"] + 0.6, gain=0.85, src_offset_sec=step_hit_off,
              max_dur_sec=0.95, fade_in_sec=0.02, fade_out_sec=0.15, pan=0.0)
    _add_clip(mix, sfx_cloth,  start_sec=shot_t0["S08"] + 1.5, gain=0.72, fade_in_sec=0.02, fade_out_sec=0.12, pan=-0.18)
    _add_clip(mix, sfx_leaves, start_sec=shot_t0["S08"] + 3.0, gain=0.62, fade_in_sec=0.04, fade_out_sec=0.14, pan=0.22)
    _add_clip(mix, sfx_cloth,  start_sec=shot_t0["S08"] + 4.2, gain=0.64, fade_in_sec=0.02, fade_out_sec=0.12, pan=0.14)

    # S09 (45-53s Heroic 180-deg Gale Climax): whipping cloth (46.2s, 49.6s), roaring pampas (48.5s, 50.8s), maple creak (51.4s)
    _add_clip(mix, sfx_cloth,  start_sec=shot_t0["S09"] + 1.2, gain=0.78, fade_in_sec=0.02, fade_out_sec=0.12, pan=-0.26)
    _add_clip(mix, sfx_leaves, start_sec=shot_t0["S09"] + 3.5, gain=0.72, fade_in_sec=0.04, fade_out_sec=0.12, pan=0.28)
    _add_clip(mix, sfx_cloth,  start_sec=shot_t0["S09"] + 4.6, gain=0.72, fade_in_sec=0.02, fade_out_sec=0.12, pan=0.20)
    _add_clip(mix, sfx_leaves, start_sec=shot_t0["S09"] + 5.8, gain=0.62, fade_in_sec=0.04, fade_out_sec=0.14, pan=-0.18)
    _add_clip(mix, sfx_wood,   start_sec=shot_t0["S09"] + 6.4, gain=0.60, fade_in_sec=0.03, fade_out_sec=0.14, pan=-0.22)

    # S10 (53-60s Aftermath): clear wooden shrine chime ringing out over ridge (56.0s), smooth 1.5s fade-out to 60.000s!
    _add_clip(mix, sfx_chime,  start_sec=shot_t0["S10"] + 3.0, gain=0.52, fade_in_sec=0.01, fade_out_sec=0.25, pan=0.0)

    # Final master 1.5s smooth cosine tail-out so ending hits dead digital silence right at 60.000s
    fade_n = int(round(1.5 * SR))
    mix[-fade_n:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fade_n)))[:, None]
    mix[-24:] = 0.0  # crisp zero-crossing tail

    # Clean headroom scaling + gentle studio bus soft-knee limiter (keeps two-pass loudnorm in pure linear=true mode!)
    mix = 0.72 * np.tanh(mix / 0.72)

    # Two-pass EBU R128 mastering (-14.0 LUFS, -1.0 dBTP true peak, zero clipping!)
    with tempfile.TemporaryDirectory() as td:
        raw_wav = Path(td) / "film01_raw_f32.wav"
        _write_wav_f32(raw_wav, mix)
        stats = _master_loudnorm_2pass(raw_wav, out_wav)

    # Register all 11 Mixkit entries in `assets/attribution_log.txt` via AssetManager!
    from .asset_pipeline.manager import AssetManager
    am = AssetManager(root, log=lambda *_a, **_k: None)
    for tr in MIXKIT_TRACKS:
        am.credits.add(
            tr["asset_id"],
            f"Mixkit: {tr['asset_name']}",
            "Mixkit",
            tr["url"],
            tr["author"],
            tr["license"],
            f"assets\\audio\\mixkit\\{tr['filename']}",
        )
    am.save()

    report = {
        "output": str(out_wav.relative_to(root)).replace("\\", "/"),
        "tracks_used": len(MIXKIT_TRACKS),
        "whoosh_peak_sec": round(whoosh_peak_sec, 4),
        "master": stats,
    }
    (out_wav.parent / "film01_audio_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"[audio] mastered {report['output']} | {stats['duration_sec']:.3f}s @ {stats['sample_rate']}Hz stereo | "
        f"I={stats['loudnorm'].get('output_i')} LUFS, TP={stats['loudnorm'].get('output_tp')} dBTP, "
        f"max={stats['max_volume_db']} dB")
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Film 01 Phase 4 Real Mixkit Audio Mixer & EBU R128 Master")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()
    print(json.dumps(mix_film01_audio(Path(args.root)), indent=2))
