# AI-Driven Modular Custom Rendering Pipeline

Script in, finished video out. Four layers, one entry point:

```
python build_and_run.py scripts/the_last_light.txt
```

| Layer | Code | What it does |
|---|---|---|
| 1. Orchestration | `orchestrator/script_parser.py`, `llm_parser.py`, `scene_schema.py`, `scene_builder.py` | Parses the script + directional notes into `scene.json` / `scene.yaml` (shots, camera moves, lighting moods, assets, VFX, audio, grade), then expands it into the explicit `render_scene.json` the engine reads (camera key-frames, physical light values, instance transforms, event timings). |
| 2. Content & assets | `orchestrator/asset_pipeline/` | Builds only the assets the script needs: procedural meshes (OBJ, pre-unwrapped UVs), tileable PBR maps (albedo / normal / roughness-metal-AO), smoke/fire density caches, a synthesized soundtrack synced to lightning and explosions. Hooks: headless Blender (decimate, UV unwrap, AO bake), URL download, user files, Colab GPU worker. Content-hash cache in `assets/.cache.json`. |
| 3. Rendering core | `engine_core/` (C++17, Vulkan 1.3, GLSL) | Headless offline renderer: sun shadow map, instanced G-buffer pass, compute deferred lighting (GGX, 32 point lights, hemispheric ambient, lightning, height fog, analytic light halos), Tessendorf FFT ocean in compute (spectrum, radix-2 FFT, Jacobian foam, subsurface tint), GPU debris simulation feeding a single instanced draw, volumetric smoke/fire raymarcher, velocity buffer + tiled motion blur, bloom, ACES filmic tonemap, PNG frames. Optional Intel OIDN denoise. |
| 4. Post-production | `orchestrator/post_production.py` | FFmpeg: frame sequence + audio sync, colour grade preset, vignette, grain, 2.39:1 letterbox, timed text overlays, title card, fades, H.264/AAC MP4. |

```
project_root/
├── scripts/            input scripts + directional notes (.txt / .md)
├── orchestrator/       Python layers 1, 2 and 4 + Colab worker
├── assets/             generated / borrowed meshes, textures, volumes (assets/user/ for your files)
├── engine_core/        C++/Vulkan renderer, GLSL shaders, CMake
├── output/<title>/     scene.json, scene.yaml, render_scene.json, soundtrack.wav, frames/, <title>.mp4
└── build_and_run.py    master entry point
```

## Setup

- Python 3.10+: `pip install -r requirements.txt`
- C++20 compiler + CMake 3.20+ (git on PATH: meshoptimizer, fastgltf, bc7enc_rdo and KTX-Software are fetched into the build folder by FetchContent on first configure)
- Vulkan SDK (headers, loader, `glslc`) and a Vulkan 1.3 GPU driver. Linux: `libvulkan-dev glslc` (+ `mesa-vulkan-drivers` for a CPU fallback). glm is found on the system or fetched by CMake.
- FFmpeg on PATH (with libx264 and drawtext).
- Optional: Blender on PATH or `BLENDER_BIN`, OpenImageDenoise 2.x (CMake picks it up and enables `--denoise`), `openvdb` Python module for `.vdb` conversion.
- Claude parser: `ant auth login` (or set `ANTHROPIC_API_KEY`). Without credentials the deterministic parser is used automatically.

`build_and_run.py` configures and builds the engine on first run and rebuilds it whenever a C++ or shader file changes.

## Usage

```
python build_and_run.py SCRIPT [--notes NOTES] [--parser auto|claude|rules]
                        [--preview | --scale S] [--frames A:B] [--stage scene|assets|render|post]
                        [--scene output/x/scene.yaml] [--audio track.wav] [--denoise] [--validation] [--rebuild]
```

- `--stage scene` stops after `scene.json`/`scene.yaml`; edit the YAML and continue with `--scene output/<title>/scene.yaml`.
- `--frames 96:191` renders one shot only (simulations still run from the shot start).
- `--audio` or `AUDIO FILE:` in the script mixes your track over the synthesized ambience/SFX.
- Model for the Claude parser: `PIPELINE_LLM_MODEL` (default `claude-opus-5-5`).

Engine directly:

```
engine_core/build/engine_core --scene output/<title>/render_scene.json --root . \
    --shaders engine_core/build/shaders [--frames A:B] [--scale 0.5] [--device N] [--validation] [--denoise]
```

## Script format

```
TITLE: The Last Light
STYLE: teal and orange grade, film grain, letterbox
AUDIO: ominous score, wind, rain, ocean waves        (AUDIO FILE: assets/user/score.wav)
RESOLUTION: 1920x1080
FPS: 24
ASSET: ship = file:assets/user/ship.glb             (also url:, blender:, colab:<prompt>, material:<preset>)

SHOT 1 - EXT. OPEN SEA - NIGHT
DURATION: 4s
CAMERA: low wide flyover skimming the waves toward the lighthouse, handheld shake
LIGHTING: stormy night, lightning flashes, warm lamp in the lighthouse
Action text ...
SUPER: "North Atlantic, 1897"
```

Vocabulary the builder understands:

- Camera moves: through_fleet (low handheld camera moving between ships), static, dolly_in, dolly_out, orbit, crane_up, crane_down, pan_left, pan_right, tracking, flyover, push_in_low, reveal. Framing: extreme_wide, wide, medium, close.
- Lighting moods: stormy_day, stormy_night, night, overcast, golden_hour, noon, dawn, dusk, foggy (+ lightning, practical lamps / beacons, fire lights).
- Built-in generators: galleon (hull + sails + rigging), lighthouse, ship, rock, crate, pillar, tree, buoy, sphere, terrain. Materials: stone, rock, wood, dark_wood, raw_wood, canvas, planks, metal, rust, painted, red_paint, concrete, sand, grass, foliage, glass, emissive.
- VFX: battle (cannon fire: timed hits on ships with splinter bursts, fireball-to-smoke volumes, water spray, muzzle flashes, cannon booms), ocean (FFT, storm intensity drives wind/amplitude/foam), debris (explode or float), smoke, fire, motion blur, rain.
- Grades: teal_orange, cold, warm, neutral, bleach_bypass, noir.

## Colab GPU worker

Run `orchestrator/colab_worker/server.py --tunnel cloudflared` (or `ngrok`) in a Colab GPU runtime, then set `COLAB_WORKER_URL` (and optionally `COLAB_WORKER_TOKEN` on both sides) locally. Assets with `source: colab` are generated remotely and unpacked into `assets/`; if the worker is unreachable they fall back to procedural generation. Texture generation uses a diffusers text-to-image model when installed (`WORKER_TEXTURE_MODEL`); plug an image/text-to-3D model into `_mesh_model()`.

## Borrowed data formats

- Meshes: OBJ (triangulated or polygons, normals optional). Other formats go through Blender (`source: file` / `blender`).
- PBR maps: `<id>_albedo.png`, `<id>_normal.png`, `<id>_orm.png` (R roughness, G metallic, B baked AO).
- Volumes: `VOL1` grids (`orchestrator/asset_pipeline/volumes.py`); `convert_vdb()` resamples OpenVDB caches.

## Geometry scaling: octahedral impostors + meshlet LOD

Standard Vulkan rasterization and compute only (no ray tracing extensions).

- **Impostors** (`engine_core/src/ImpostorBaker.cpp`, `shaders/octahedral_impostor.vert/.frag`): any asset tagged
  `foliage` or `background_prop` is loaded as `.glb`, rendered headlessly from an 8 x 8 hemi-octahedral grid into
  three 2048 px atlases (albedo_alpha, world_normal, depth), compressed to BC7 / KTX2 and cached once in
  `assets/library/impostors/<id>_<hash>/`. At render time instanced quads blend the 3 nearest views with a parallax
  depth search and write the deferred G-buffer (albedo, normal + roughness, motion vectors) with per-pixel depth.
  Bake by hand: `engine_core --bake-impostor tree.glb --out dir [--grid 8] [--size 2048]`.
- **Meshlet LOD** (`engine_core/src/MeshletManager.cpp`, `shaders/cluster_cull.comp`): `hero` .glb meshes over 50k
  triangles are split by meshoptimizer into meshlets (<= 64 vertices / 124 triangles) at LOD0 + 3 simplified tiers
  and cached as `assets/library/meshes/<id>_<hash>.meshlet`. Each frame a compute pass picks the tier per instance by
  screen-space error, frustum- and cone-culls the meshlets, and writes `VkDrawIndexedIndirectCommand`s that are
  drawn with `vkCmdDrawIndexedIndirect`.
- **VRAM ceiling**: every device allocation is tracked; `--vram-limit GB` (default 2.5) aborts past the limit and
  `output/<title>/vram_report.json` records the peak. `cull_stats.json` records per-frame meshlets per tier and
  impostors drawn.
- Tags come from the scene (`assets[].tags`), from defaults (tree -> foliage, monument -> hero) or from a script
  directive: `ASSET: rock = tag: background_prop`. User models: `ASSET: tree = file: assets/user/oak.glb`.
- Test: `python build_and_run.py scripts/geometry_scaling_test.txt --parser rules` then
  `python tests/verify_geometry_scaling.py`.

## Reference runs

`scripts/broadside.txt` (naval battle): 6-galleon fleet, 3 shots, 13 s, 390 frames at 30 fps, 15 cannon hits. Render about 2.5 min on lavapipe.

### The Last Light

`scripts/the_last_light.txt`: 3 shots, 12 s, 288 frames at 960x540. Measured on Mesa lavapipe (CPU Vulkan, 4 cores): render 80 s (277 ms/frame), post 10 s, full pipeline 91 s. A discrete GPU is far faster.
