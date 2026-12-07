"""Procedural Facial Emotion Engine (Module 2 Python).

Drives engine_core's pure-math 2D SDF face shader (`engine_core/shaders/face_sdf.frag`)
through a 14-parameter `FaceEmotionState` evaluated at dense per-frame keys (plus half-frame
blink anchors) so 8x physical sub-frame accumulation smoothly blurs blinks, saccades, and tremor.

Presets: calm, dread, rage, sorrow, awe, warm_smile.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class FaceEmotionState:
    eye_open: float = 0.84          # [0.0..1.25] 0=closed blink, 0.84=calm, 1.12=wide dread, 0.62=narrow rage
    squint_lower: float = 0.06      # [0.0..1.0] lower-lid push-up (rage, warm_smile, dread tension)
    pupil_scale: float = 1.00       # [0.35..1.35] iris/pupil dilation (0.45 constricted dread -> 1.22 awe)
    gaze_x: float = 0.00            # [-0.5..0.5] horizontal iris gaze shift
    gaze_y: float = 0.00            # [-0.5..0.5] vertical iris gaze shift
    brow_height: float = 0.52       # [0.0..1.0] vertical brow offset (0.20 fierce low -> 0.86 raised)
    brow_tilt: float = 0.04         # [-1.0..1.0] -1=angry V-tilt inward, +1=sorrow/dread inner lift
    brow_furrow: float = 0.04       # [0.0..1.0] >0.4 draws glabella furrow crease lines
    mouth_curve: float = 0.08       # [-1.0..1.0] -1=fierce snarl/frown, +1=warm smile
    mouth_open: float = 0.02        # [0.0..1.0] 0=closed line, >0.1 opens mouth cavity + subtle teeth/tongue
    mouth_width: float = 0.48       # [0.2..1.0] mouth horizontal span
    brow_shadow: float = 0.06       # [0.0..1.0] dramatic upper-eye anime/Tsushima shadow gradient
    tear_level: float = 0.00        # [0.0..1.0] >0.2 glossy lower-lid tear meniscus shimmer
    blush_intensity: float = 0.10   # [0.0..1.0] warm cheek subsurface flush
    micro_tremor: float = 0.00      # [0.0..1.0] high-frequency eyelid/pupil/lip tremor amplitude

    def to_dict(self, t: float) -> dict:
        return {
            "t": round(float(t), 5),
            "eye_open": round(float(self.eye_open), 4),
            "squint_lower": round(float(self.squint_lower), 4),
            "pupil_scale": round(float(self.pupil_scale), 4),
            "gaze_xy": [round(float(self.gaze_x), 4), round(float(self.gaze_y), 4)],
            "brow_height": round(float(self.brow_height), 4),
            "brow_tilt": round(float(self.brow_tilt), 4),
            "brow_furrow": round(float(self.brow_furrow), 4),
            "mouth_curve": round(float(self.mouth_curve), 4),
            "mouth_open": round(float(self.mouth_open), 4),
            "mouth_width": round(float(self.mouth_width), 4),
            "brow_shadow": round(float(self.brow_shadow), 4),
            "tear_level": round(float(self.tear_level), 4),
            "blush_intensity": round(float(self.blush_intensity), 4),
            "micro_tremor": round(float(self.micro_tremor), 4),
        }


EMOTION_PRESETS: dict[str, FaceEmotionState] = {
    "calm": FaceEmotionState(
        eye_open=0.84, squint_lower=0.06, pupil_scale=1.00,
        gaze_x=0.00, gaze_y=0.00,
        brow_height=0.52, brow_tilt=0.04, brow_furrow=0.04,
        mouth_curve=0.08, mouth_open=0.02, mouth_width=0.48,
        brow_shadow=0.05, tear_level=0.00, blush_intensity=0.10, micro_tremor=0.00,
    ),
    "dread": FaceEmotionState(
        eye_open=1.14, squint_lower=0.18, pupil_scale=0.44,
        gaze_x=0.00, gaze_y=-0.03,
        brow_height=0.78, brow_tilt=0.68, brow_furrow=0.62,
        mouth_curve=-0.42, mouth_open=0.22, mouth_width=0.38,
        brow_shadow=0.86, tear_level=0.34, blush_intensity=0.02, micro_tremor=0.74,
    ),
    "rage": FaceEmotionState(
        eye_open=0.62, squint_lower=0.64, pupil_scale=0.72,
        gaze_x=0.00, gaze_y=0.02,
        brow_height=0.18, brow_tilt=-0.95, brow_furrow=0.96,
        mouth_curve=-0.78, mouth_open=0.38, mouth_width=0.76,
        brow_shadow=0.58, tear_level=0.06, blush_intensity=0.24, micro_tremor=0.55,
    ),
    "sorrow": FaceEmotionState(
        eye_open=0.64, squint_lower=0.30, pupil_scale=1.10,
        gaze_x=0.00, gaze_y=-0.10,
        brow_height=0.74, brow_tilt=0.92, brow_furrow=0.52,
        mouth_curve=-0.64, mouth_open=0.07, mouth_width=0.44,
        brow_shadow=0.34, tear_level=0.90, blush_intensity=0.22, micro_tremor=0.26,
    ),
    "resolve": FaceEmotionState(
        eye_open=0.66, squint_lower=0.58, pupil_scale=0.78,
        gaze_x=0.00, gaze_y=0.02,
        brow_height=0.22, brow_tilt=-0.92, brow_furrow=0.94,
        mouth_curve=-0.68, mouth_open=0.24, mouth_width=0.68,
        brow_shadow=0.52, tear_level=0.04, blush_intensity=0.18, micro_tremor=0.35,
    ),
    "awe": FaceEmotionState(
        eye_open=1.10, squint_lower=0.00, pupil_scale=1.24,
        gaze_x=0.00, gaze_y=0.08,
        brow_height=0.88, brow_tilt=0.22, brow_furrow=0.00,
        mouth_curve=0.16, mouth_open=0.48, mouth_width=0.44,
        brow_shadow=0.00, tear_level=0.22, blush_intensity=0.16, micro_tremor=0.04,
    ),
    "warm_smile": FaceEmotionState(
        eye_open=0.74, squint_lower=0.50, pupil_scale=1.14,
        gaze_x=0.00, gaze_y=0.02,
        brow_height=0.62, brow_tilt=0.14, brow_furrow=0.00,
        mouth_curve=0.84, mouth_open=0.15, mouth_width=0.68,
        brow_shadow=0.00, tear_level=0.04, blush_intensity=0.48, micro_tremor=0.00,
    ),
}

_FIELDS = (
    "eye_open", "squint_lower", "pupil_scale", "gaze_x", "gaze_y",
    "brow_height", "brow_tilt", "brow_furrow",
    "mouth_curve", "mouth_open", "mouth_width",
    "brow_shadow", "tear_level", "blush_intensity", "micro_tremor",
)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _smoothstep(u: float) -> float:
    u = _clamp(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _cubic_ease(u: float, mode: str = "cubic_in_out") -> float:
    u = _clamp(u, 0.0, 1.0)
    if mode == "cubic_out":
        return 1.0 - (1.0 - u) ** 3
    if mode == "cubic_in":
        return u ** 3
    if mode == "overshoot":
        c1 = 1.35
        c3 = c1 + 1.0
        return 1.0 + c3 * ((u - 1.0) ** 3) + c1 * ((u - 1.0) ** 2)
    return _smoothstep(u)


def get_preset(name: str) -> FaceEmotionState:
    key = str(name or "calm").strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "determination": "resolve", "determined": "resolve", "focused": "resolve",
        "angry": "rage", "fury": "rage", "wrath": "rage",
        "fear": "dread", "terror": "dread", "horror": "dread", "unease": "dread",
        "sad": "sorrow", "grief": "sorrow", "melancholy": "sorrow",
        "wonder": "awe", "amazed": "awe", "shock": "dread",
        "smile": "warm_smile", "happy": "warm_smile", "warm": "warm_smile",
        "neutral": "calm", "serene": "calm", "peaceful": "calm",
    }
    key = aliases.get(key, key)
    base = EMOTION_PRESETS.get(key, EMOTION_PRESETS["calm"])
    return FaceEmotionState(**{f: getattr(base, f) for f in _FIELDS})


def _lerp_state(a: FaceEmotionState, b: FaceEmotionState, w: float) -> FaceEmotionState:
    vals = {}
    for f in _FIELDS:
        va = getattr(a, f)
        vb = getattr(b, f)
        vals[f] = va + (vb - va) * w
    return FaceEmotionState(**vals)


def normalize_emotion_phases(phases: list[dict] | None, frame_count: int) -> list[dict]:
    """Turn high-level emotion phase entries into sorted control keyframes (frame, state, ease).

    Accepts either:
      - Range items: {"start_frame": 0, "end_frame": 40, "emotion": "calm"}
      - Keyframe items: {"frame": 41, "emotion": "dread", "ease": "cubic_out"}
    """
    if not phases:
        # Default canonical 120-frame showcase arc: calm (0-40) -> dread (41-80) -> rage (81-120)
        f1 = max(1, round(frame_count * (40.0 / 120.0)))
        f2 = max(f1 + 2, round(frame_count * (80.0 / 120.0)))
        phases = [
            {"start_frame": 0, "end_frame": f1, "emotion": "calm"},
            {"start_frame": f1 + 1, "end_frame": f2, "emotion": "dread"},
            {"start_frame": f2 + 1, "end_frame": frame_count, "emotion": "rage"},
        ]

    # Expand range items so each phase ramps smoothly into its target then holds expressively
    keys: list[dict] = []
    has_ranges = any("end_frame" in p for p in phases)
    if has_ranges:
        sorted_p = sorted(phases, key=lambda x: int(x.get("start_frame", x.get("frame", 0))))
        for idx, p in enumerate(sorted_p):
            s0 = max(0, int(p.get("start_frame", p.get("frame", 0))))
            s1 = min(frame_count, int(p.get("end_frame", frame_count)))
            emo = str(p.get("emotion", "calm"))
            st = get_preset(emo)
            if idx == 0:
                keys.append({"frame": 0, "emotion": emo, "state": st, "ease": "cubic_in_out"})
                hold_end = max(s0 + 1, s1 - 5)
                keys.append({"frame": hold_end, "emotion": emo, "state": st, "ease": "cubic_in_out"})
            else:
                # 14-frame organic emotional morph from previous hold into this peak emotion
                span = max(8, s1 - s0)
                ramp_end = min(s1 - 4, s0 + min(14, max(8, span // 3)))
                ease = "overshoot" if emo == "rage" else "cubic_in_out"
                keys.append({"frame": ramp_end, "emotion": emo, "state": st, "ease": ease})
                hold_end = max(ramp_end + 1, s1 - (6 if idx + 1 < len(sorted_p) else 0))
                keys.append({"frame": hold_end, "emotion": emo, "state": st, "ease": "cubic_in_out"})
    else:
        for p in sorted(phases, key=lambda x: int(x.get("frame", 0))):
            emo = str(p.get("emotion", "calm"))
            keys.append({
                "frame": max(0, int(p.get("frame", 0))),
                "emotion": emo,
                "state": get_preset(emo),
                "ease": str(p.get("ease", "cubic_in_out")),
            })
        if keys[0]["frame"] > 0:
            keys.insert(0, {**keys[0], "frame": 0})
        if keys[-1]["frame"] < frame_count:
            keys.append({**keys[-1], "frame": frame_count})

    # Deduplicate identical frame timestamps keeping the latest entry
    dedup: dict[int, dict] = {}
    for k in keys:
        dedup[int(k["frame"])] = k
    return [dedup[f] for f in sorted(dedup)]


def _schedule_blinks(duration: float, fps: float, seed: int = 17) -> list[float]:
    """Schedule realistic natural blinks every 3.0-5.0 s (plus a crisp blink in calm phase for short shots)."""
    rng = np.random.default_rng(seed + 409)
    # First natural blink around ~0.92 s (frame ~22 during calm phase, avoiding frame 15/60/105 hero holds)
    blinks: list[float] = []
    if duration >= 2.0:
        t = 0.92
        while t < duration - 0.35:
            blinks.append(t)
            t += float(rng.uniform(3.05, 4.45))
    return blinks


def _blink_factor(t: float, blink_times: list[float], fps: float) -> float:
    """Asymmetric 3-frame natural blink envelope in [0.02..1.0] (1 frame snap close, 2 frames organic reopen)."""
    dt = 1.0 / max(fps, 1.0)
    mul = 1.0
    for tb in blink_times:
        rel = (t - tb) / dt  # in frames relative to blink start
        if -0.25 <= rel <= 3.25:
            if rel < 0.0:
                u = (rel + 0.25) / 0.25
                m = 1.0 - 0.15 * _smoothstep(u)
            elif rel < 0.95:
                u = rel / 0.95
                m = 0.85 * (1.0 - _smoothstep(u)) + 0.02
            elif rel < 1.55:
                m = 0.02
            else:
                u = (rel - 1.55) / 1.70
                m = 0.02 + 0.98 * _cubic_ease(u, "cubic_out")
            mul = min(mul, m)
    return mul


def _build_saccades(duration: float, seed: int = 17) -> list[tuple[float, float, float]]:
    """Generate crisp micro-saccade eye darts every 0.6-1.8 s (step-and-hold, never robotic sine wandering)."""
    rng = np.random.default_rng(seed + 881)
    darts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    t = float(rng.uniform(0.65, 1.05))
    while t < duration + 0.5:
        gx = float(rng.uniform(-0.075, 0.075))
        gy = float(rng.uniform(-0.045, 0.040))
        darts.append((t, gx, gy))
        t += float(rng.uniform(0.65, 1.55))
    return darts


def _eval_saccade(t: float, darts: list[tuple[float, float, float]]) -> tuple[float, float]:
    """Crisp 0.055 s saccade snap between hold targets."""
    if len(darts) <= 1:
        return (0.0, 0.0)
    prev = darts[0]
    for cur in darts[1:]:
        if t < cur[0]:
            break
        prev = cur
    # Find index of prev
    idx = darts.index(prev)
    if idx == 0:
        return (prev[1], prev[2])
    prior = darts[idx - 1]
    u = _smoothstep((t - prev[0]) / 0.055)
    return (prior[1] + (prev[1] - prior[1]) * u, prior[2] + (prev[2] - prior[2]) * u)


def eval_emotion_at(keys: list[dict], t: float, fps: float,
                    blink_times: list[float], saccades: list[tuple[float, float, float]]) -> FaceEmotionState:
    """Evaluate exact 14-param FaceEmotionState at arbitrary time t (seconds)."""
    f = max(0.0, t * fps)
    if f <= keys[0]["frame"]:
        st = FaceEmotionState(**{k: getattr(keys[0]["state"], k) for k in _FIELDS})
    elif f >= keys[-1]["frame"]:
        st = FaceEmotionState(**{k: getattr(keys[-1]["state"], k) for k in _FIELDS})
    else:
        st = FaceEmotionState()
        for i in range(len(keys) - 1):
            k0, k1 = keys[i], keys[i + 1]
            if k0["frame"] <= f <= k1["frame"]:
                span = max(float(k1["frame"] - k0["frame"]), 1e-4)
                w = _cubic_ease((f - k0["frame"]) / span, k1.get("ease", "cubic_in_out"))
                st = _lerp_state(k0["state"], k1["state"], w)
                break

    # Apply subtle living micro-saccades (amplified slightly during dread, locked intense during rage)
    sx, sy = _eval_saccade(t, saccades)
    rage_lock = _clamp((-st.brow_tilt - 0.35) / 0.55, 0.0, 1.0)
    dread_boost = 1.0 + 0.65 * _clamp(st.brow_shadow - 0.45, 0.0, 1.0)
    sacc_scale = (1.0 - 0.78 * rage_lock) * dread_boost
    st.gaze_x = _clamp(st.gaze_x + sx * sacc_scale, -0.42, 0.42)
    st.gaze_y = _clamp(st.gaze_y + sy * sacc_scale, -0.35, 0.35)

    # Apply subtle organic micro-breathing on brows & mouth so face never feels frozen
    breath = math.sin(t * 2.0 * math.pi * 0.28)
    st.brow_height = _clamp(st.brow_height + 0.014 * breath, 0.0, 1.0)
    st.mouth_open = _clamp(st.mouth_open + 0.008 * max(0.0, breath) * (0.4 + st.micro_tremor), 0.0, 1.0)

    # Apply natural 3-frame blink envelope (softly suppresses upper lid only)
    bmul = _blink_factor(t, blink_times, fps)
    if bmul < 0.999:
        st.eye_open = _clamp(st.eye_open * bmul, 0.02, 1.25)
        st.squint_lower = _clamp(st.squint_lower + (1.0 - bmul) * 0.16, 0.0, 1.0)

    # Clamp final physical bounds
    st.eye_open = _clamp(st.eye_open, 0.02, 1.25)
    st.squint_lower = _clamp(st.squint_lower, 0.0, 1.0)
    st.pupil_scale = _clamp(st.pupil_scale, 0.35, 1.35)
    st.brow_height = _clamp(st.brow_height, 0.0, 1.0)
    st.brow_tilt = _clamp(st.brow_tilt, -1.0, 1.0)
    st.brow_furrow = _clamp(st.brow_furrow, 0.0, 1.0)
    st.mouth_curve = _clamp(st.mouth_curve, -1.0, 1.0)
    st.mouth_open = _clamp(st.mouth_open, 0.0, 1.0)
    st.mouth_width = _clamp(st.mouth_width, 0.20, 1.0)
    st.brow_shadow = _clamp(st.brow_shadow, 0.0, 1.0)
    st.tear_level = _clamp(st.tear_level, 0.0, 1.0)
    st.blush_intensity = _clamp(st.blush_intensity, 0.0, 1.0)
    st.micro_tremor = _clamp(st.micro_tremor, 0.0, 1.0)
    return st


def build_emotion_track(phases: list[dict] | None, frame_count: int, fps: float = 24.0,
                        slot: int = 0, seed: int = 17, enable_blinks: bool = True) -> dict:
    """Build dense per-frame emotion track JSON matching render_scene.json['shots'][]['face_emotions']."""
    duration = frame_count / max(fps, 1.0)
    ctrl_keys = normalize_emotion_phases(phases, frame_count)
    blinks = _schedule_blinks(duration, fps, seed) if enable_blinks else []
    saccades = _build_saccades(duration, seed)

    # Sample at 2x frame rate (48 Hz) so 3-frame blinks and 55ms saccades interpolate accurately across 8x subframes!
    dt = 1.0 / max(fps, 1.0)
    times = [i * 0.5 * dt for i in range(frame_count * 2 + 1)]
    out_keys = [eval_emotion_at(ctrl_keys, t, fps, blinks, saccades).to_dict(t) for t in times]
    return {"slot": int(slot), "keys": out_keys}
