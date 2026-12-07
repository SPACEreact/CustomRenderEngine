"""Procedural audio synthesis (Layer 2).

Builds a stereo 48 kHz WAV soundtrack from timed cues produced by the scene builder:
ambience beds (wind / rain / ocean), thunder hits synced to lightning strikes,
impacts synced to debris events, and a mood-based music drone.
User-supplied audio always wins: the post-production layer mixes it on top or instead.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 48_000


def _fft_filter(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, len(x))


def _env(n, attack, decay):
    t = np.arange(n) / SR
    return np.minimum(t / max(attack, 1e-4), 1.0) * np.exp(-t / decay)


def _norm(x, peak=1.0):
    m = np.max(np.abs(x))
    return x * (peak / m) if m > 0 else x


def ocean_bed(dur, rng, intensity):
    n = int(dur * SR)
    noise = rng.normal(size=n)
    surf = _fft_filter(noise, 40, 900)
    t = np.arange(n) / SR
    swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / (5.5 - 2 * intensity) + rng.uniform(0, 6))
    return _norm(surf * swell) * (0.35 + 0.4 * intensity)


def wind_bed(dur, rng, intensity):
    n = int(dur * SR)
    noise = rng.normal(size=n)
    howl = _fft_filter(noise, 200, 2500)
    t = np.arange(n) / SR
    gust = 0.4 + 0.6 * np.clip(np.sin(2 * np.pi * t / 3.1) * np.sin(2 * np.pi * t / 7.3 + 1) + 0.5, 0, 1)
    return _norm(howl * gust) * (0.15 + 0.3 * intensity)


def rain_bed(dur, rng, intensity):
    n = int(dur * SR)
    return _norm(_fft_filter(rng.normal(size=n), 2000, 12000)) * 0.12 * intensity


def thunder(rng, length=4.0):
    n = int(length * SR)
    crack = _fft_filter(rng.normal(size=n), 30, 3000) * _env(n, 0.005, 0.25)
    rumble = _fft_filter(rng.normal(size=n), 20, 160) * _env(n, 0.15, 1.4)
    return _norm(crack * 0.6 + rumble * 1.2)


def impact(rng, length=1.5):
    n = int(length * SR)
    t = np.arange(n) / SR
    body = np.sin(2 * np.pi * 55 * t * (1 - 0.3 * t)) * _env(n, 0.002, 0.35)
    debris = _fft_filter(rng.normal(size=n), 300, 6000) * _env(n, 0.001, 0.12)
    return _norm(body + debris * 0.6)


def slowmo_impact(rng, length=3.2):
    """Deep stretched sub-bass boom + muffled underwater-like debris rumble for bullet-time hits."""
    n = int(length * SR)
    t = np.arange(n) / SR
    freq = 64.0 * np.exp(-t * 1.15) + 26.0
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sub = np.sin(phase) * _env(n, 0.02, 1.15)
    rumble = _fft_filter(rng.normal(size=n), 28, 220) * _env(n, 0.04, 1.35)
    return _norm(sub * 1.1 + rumble * 0.75)


def sub_bass_drop(rng, length=2.4):
    """Cinematic time-warp downward bass sweep when entering bullet-time slow motion."""
    n = int(length * SR)
    t = np.arange(n) / SR
    freq = 115.0 * np.exp(-t * 1.65) + 28.0
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sweep = np.sin(phase) * _env(n, 0.015, 0.95)
    whoosh = _fft_filter(rng.normal(size=n), 35, 340) * _env(n, 0.08, 0.85)
    return _norm(sweep * 1.15 + whoosh * 0.55)


def time_resume_riser(rng, length=3.2):
    """Rising tension swell + impact release when bullet-time ramps back to 1.0x speed."""
    n = int(length * SR)
    t = np.arange(n) / SR
    u = t / max(length, 1e-4)
    freq = 32.0 + 115.0 * (u ** 2.1)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    swell = (u ** 1.7) * np.exp(-np.maximum(0.0, u - 0.88) * 18.0)
    tone = (np.sin(phase) + 0.35 * np.sin(phase * 1.5)) * swell
    air = _fft_filter(rng.normal(size=n), 80, 1400) * (u ** 2.2) * np.exp(-np.maximum(0.0, u - 0.90) * 16.0)
    return _norm(tone * 0.95 + air * 0.65)


def slowmo_envelope(n: int, windows: list[dict]) -> np.ndarray:
    """Smooth 0..1 mask indicating bullet-time slow-motion windows."""
    env = np.zeros(n, dtype=float)
    ramp = int(0.45 * SR)
    for w in windows:
        s = max(0, int(float(w.get("start", 0.0)) * SR))
        e = min(n, int(float(w.get("end", 0.0)) * SR))
        if e <= s:
            continue
        seg = np.ones(e - s, dtype=float)
        r = min(ramp, (e - s) // 2)
        if r > 1:
            seg[:r] *= np.linspace(0.0, 1.0, r)
            seg[-r:] *= np.linspace(1.0, 0.0, r)
        env[s:e] = np.maximum(env[s:e], seg)
    return env


def slowmo_bed(dur, windows, rng):
    """Deep pulsing sub-bass tension pad active during bullet-time windows."""
    n = int(dur * SR)
    env = slowmo_envelope(n, windows)
    if np.max(env) <= 1e-4:
        return np.zeros(n), env
    t = np.arange(n) / SR
    pulse = 0.65 + 0.35 * np.sin(2 * np.pi * 0.72 * t)
    sub = (np.sin(2 * np.pi * 36.71 * t) + 0.55 * np.sin(2 * np.pi * 55.0 * t + 0.7)
           + 0.25 * np.sin(2 * np.pi * 73.42 * t + 1.4)) * pulse
    rumble = _fft_filter(rng.normal(size=n), 25, 130) * 0.45
    return _norm(sub + rumble) * 0.34 * env, env


MOODS = {
    "ominous": [36.71, 43.65, 55.00],      # D1 F1 A1-ish minor stack
    "tense": [41.20, 49.00, 61.74],
    "epic": [43.65, 55.00, 65.41, 87.31],
    "calm": [65.41, 82.41, 98.00],
    "hopeful": [65.41, 82.41, 98.00, 130.81],
    "melancholic": [55.00, 65.41, 82.41],
}


def drone(dur, mood, rng):
    n = int(dur * SR)
    t = np.arange(n) / SR
    freqs = MOODS.get(mood, MOODS["ominous"])
    out = np.zeros(n)
    for k, f in enumerate(freqs):
        for h, amp in ((1, 1.0), (2, 0.4), (3, 0.18), (4, 0.08)):
            detune = 1 + rng.uniform(-0.002, 0.002)
            out += amp * np.sin(2 * np.pi * f * h * detune * t + rng.uniform(0, 6)) / (k + 1)
    swell = np.minimum(t / 3.0, 1.0) * np.minimum((dur - t) / 2.0, 1.0)
    return _norm(out * (0.7 + 0.3 * np.sin(2 * np.pi * t / 6))) * 0.25 * np.clip(swell, 0, 1)


def synthesize(cues: dict, out_path: Path, seed: int = 7) -> Path:
    """cues = {duration, mood, storm_intensity, beds:[ocean|wind|rain], thunder:[t...], impacts:[t...],
               optional slowmo_windows:[{start,end,scale}], slowmo_transitions:[{t,kind}]}"""
    rng = np.random.default_rng(seed)
    dur = float(cues["duration"])
    n = int(dur * SR)
    L = np.zeros(n); R = np.zeros(n)
    inten = float(cues.get("storm_intensity", 0.5))
    beds = cues.get("beds", [])
    sm_windows = cues.get("slowmo_windows") or []
    sm_env = slowmo_envelope(n, sm_windows) if sm_windows else None
    bed_duck = (1.0 - 0.55 * sm_env) if sm_env is not None else 1.0
    for name, fn in (("ocean", ocean_bed), ("wind", wind_bed), ("rain", rain_bed)):
        if name in beds:
            a, b = fn(dur, rng, inten), fn(dur, rng, inten)
            L += a * bed_duck; R += b * bed_duck
    if cues.get("mood"):
        d = drone(dur, cues["mood"], rng)
        L += d; R += d * 0.95
    if sm_windows:
        sb, _ = slowmo_bed(dur, sm_windows, rng)
        L += sb; R += sb * 0.96

    def place(sig, t0, gain, pan):
        s = int(max(0.0, t0) * SR)
        if s >= n:
            return
        e = min(n, s + len(sig))
        L[s:e] += sig[:e - s] * gain * (1 - pan)
        R[s:e] += sig[:e - s] * gain * (1 + pan)

    def in_slowmo(t0: float) -> bool:
        return any(float(w.get("start", 0.0)) <= t0 <= float(w.get("end", 0.0)) for w in sm_windows)

    for t0 in cues.get("thunder", []):
        place(thunder(rng), t0 + 0.25, 0.8, rng.uniform(-0.4, 0.4))
    for t0 in cues.get("impacts", []):
        if in_slowmo(float(t0)):
            place(slowmo_impact(rng), t0, 0.65, rng.uniform(-0.25, 0.25))
        else:
            place(impact(rng), t0, 0.7, rng.uniform(-0.2, 0.2))
    for tr in cues.get("slowmo_transitions") or []:
        if tr.get("kind") == "enter":
            place(sub_bass_drop(rng), float(tr.get("t", 0.0)), 0.85, 0.0)
        elif tr.get("kind") == "exit":
            place(time_resume_riser(rng), float(tr.get("t", 0.0)), 0.80, 0.0)

    st = np.stack([L, R], 1)
    st = np.tanh(st * 1.1) * 0.89
    fade = int(0.5 * SR)
    st[:fade] *= np.linspace(0, 1, fade)[:, None]
    st[-fade:] *= np.linspace(1, 0, fade)[:, None]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((st * 32767).astype("<i2").tobytes())
    return out_path
