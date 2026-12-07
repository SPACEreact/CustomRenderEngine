# 24 FPS 8-Subframe Cinema Shot Builder Prompt

Use this director's blueprint when writing screenplay scripts (`scripts/*.txt`) or structured storyboards for **CustomRenderEngine** (Feature-Film Overhaul v2: 8× sub-frame temporal accumulation, physical 180° shutter, Halton thin-lens bokeh DoF, 3D curl Kelvin fireballs, 1-bounce SSGI, 3-tier Jolt/GPU destruction + Mach shockwave + ballistic splashes, dual-cascade 120m+18m FFT ocean + 4-point ship buoyancy, concussive spring camera rig, Kodak Vision3 halation, anamorphic bloom, and ACES split-tone grade).

---

## 1. Global Header Template

```text
TITLE: <Film Title>
LOOK: cinema_overhaul_v2
STYLE: cinematic, film grain, letterbox
AUDIO: epic score, wind, ocean waves
RESOLUTION: 1280x720
FPS: 24
SUBFRAMES: 8
SHUTTER: 180
ASSET: galleon = destructible, style=ship, pieces=32
ASSET: bridge = destructible, style=bridge, pieces=36
```

- **FPS & Sub-frames**: Always target **24 FPS**, **SUBFRAMES: 8**, and **SHUTTER: 180** (1/48 s physical shutter) for authentic cinema motion cadence, smooth Halton(2,3) SSAA, Halton(5,7) bokeh DoF, and Halton(11,13) solar penumbrae.
- **Worker Balance**: Author shot durations as clean multiples of `0.5s` (e.g. `2.5s = 60 frames`, `5.0s = 120 frames`) so `--workers 2` splits work evenly across parallel GPU workers with bit-for-bit determinism.

---

## 2. Per-Shot Optical & Rig Directives

Each shot (`SHOT N - EXT./INT. LOCATION - TIME`) accepts explicit optical and physical-rig overrides, optionally anchored to a preset from [`orchestrator/director_kb.json`](director_kb.json):

| Directive | Syntax Example | Purpose |
| --- | --- | --- |
| `CAMERA PRESET` | `CAMERA PRESET: storm_orbit_24` | Loads defaults from `director_kb.json` (`move`, `framing`, `focal_mm`, `f_stop`, `dutch_deg`, `shake`, `spring_shake_gain`, `ocean_roll_deg`, `subframes`, `shutter_angle`). |
| `CAMERA` | `CAMERA: dolly in on the galleon, medium` | Overrides camera trajectory (`dolly_in`, `orbit`, `through_breach`, `through_bridge`, `through_fleet`, `mast_orbit`, `low_debris_glide`, `push_in_low`, `crane_up`, `tracking`, `dolly_out`, `static`) and framing. |
| `LENS` | `LENS: 35mm f/2.0` | Sets full-frame 35mm focal length (mm) and thin-lens aperture (`f/1.8`..`f/16`). `f/2.0–f/2.4` yields creamy shallow bokeh on sparks and spray. |
| `FOCUS` | `FOCUS: 26m` | Explicit focus distance in meters (`0` = automatic subject tracking). |
| `DUTCH` | `DUTCH: -4.5` | Camera roll cant in degrees for menace or disorientation. |
| `SUBFRAMES` | `SUBFRAMES: 8` | Per-shot temporal accumulation count (`1..32`; `8` cinema standard). |
| `SHUTTER` | `SHUTTER: 180` | Shutter angle in degrees (`180` = cinematic motion blur; `90` = crisp Saving-Private-Ryan staccato; `360` = dreamy smear). |
| `SPRING SHAKE` | `SPRING SHAKE: 1.2` | Concussive 6-DOF spring camera gain (`omega=28 rad/s`, `zeta=0.28`, delayed by speed of sound `dist / 343 m/s` from every blast). |
| `OCEAN ROLL` | `OCEAN ROLL: 1.5` | Low-frequency wave-coupled horizon roll in degrees for sea shots. |
| `TIME SCALE` | `TIME SCALE: 1.0 -> 0.22 @ 0.45-1.1s` | Smooth Hermite speed ramp into bullet-time slow motion right after ignition. |
| `PREWARM` | `PREWARM: 0.65s` | Pre-rolls Jolt physics, dual-cascade swells, and buoyancy before frame 0 of the shot. |
| `CLEARANCE` | `CLEARANCE: 1.8m` | Keeps flying debris clear of the camera near plane during fly-throughs. |
| `DENT` / `DESTROY` | `DESTROY: galleon split midships at 0.40s radius=12.5 impulse=28 splinters=700` | Scripted rest-space plastic denting/charring and Jolt structural bond fracture + 3-tier sparks/splinters/shockwave/splashes. |

---

## 3. Director KB Camera Presets (`director_kb.json`)

- **Establishing & Scale**: `high_wide_pullout_24`, `crane_up_35`, `static_mid_35`
- **Naval & Storm Action**: `storm_orbit_24`, `deck_wide_28`, `low_wide_orbit_18`, `low_dutch_push_28`
- **Combat & Drama**: `handheld_40_dutch`, `track_40`, `push_in_50`, `slow_zoom_50`, `orbit_50_pair`, `tele_push_85`

## 4. ACES Split-Tone Look Archetypes (`director_kb.json`)

- **`storm_sea`** (`stormy_day`, `cinema_overhaul_v2`): slate-teal troughs, turquoise backlit wave crests, amber storm-break rim, Vision3 fire halation.
- **`golden_gulmohar`** (`golden_hour`, `cinema_overhaul_v2`): warm marigold sun shafts, deep cool stone shadows lit by 1-bounce orange SSGI.
- **`rain_dusk`** (`dusk`), **`night_practical`** (`stormy_night`), **`morning_soft`** (`dawn`), **`hard_noon`** (`noon`), **`overcast_lost`** (`overcast`).

---

## 5. Storyboarding Checklist (Before Rendering)

1. **Detonation Beat vs. Speed Ramp**: Trigger primary `DESTROY:` at `t = 0.30..0.45s` while `TIME SCALE = 1.0` so the 6-frame refractive shockwave, Kelvin fireball, and speed-of-sound camera jolt land with maximum punch, then ramp down to `0.20..0.25` right after ignition to savor suspended timbers/masonry, HDR sparks, and ballistic water plumes.
2. **Motivated Contrast**: Pair every intense detonation (`emission > 3.0`) with cool shadowed geometry or dark storm swells so 1-bounce SSGI, Vision3 red-orange halation, and anamorphic horizontal bloom read cleanly through ACES.
3. **Budget Discipline**: Keep peak VRAM strictly `< 3.2 GB` on 4 GB GPUs (Quadro P1000), `0` Vulkan RT extensions, and `0` validation errors/warnings.
