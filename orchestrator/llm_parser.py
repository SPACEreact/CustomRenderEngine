"""LLM script parser (Layer 1, Claude path).

Sends the raw script + directional notes to Claude and gets back a scene description that is
guaranteed to match SCENE_SCHEMA (structured outputs). Credentials are picked up automatically
from `ant auth login` or ANTHROPIC_API_KEY. Any failure falls back to the deterministic parser.
"""
from __future__ import annotations

import json
import os

from .scene_schema import (BEDS, CAMERA_MOVES, DESTRUCTION_KINDS, DESTRUCTION_REGIONS, FRACTURE_STYLES,
                           FRAMINGS, GRADES, LIGHT_MOODS, MUSIC_MOODS, PLACEMENTS, SCENE_SCHEMA, TAGS,
                           normalize_scene)

MODEL = os.environ.get("PIPELINE_LLM_MODEL", "claude-opus-5-5")

SYSTEM = f"""You are the orchestration brain of an offline script-to-video rendering pipeline.
Convert the user's script and directional notes into a scene description for a custom GPU renderer.

Rules:
- One entry in `shots` per shot/scene/slugline. Use explicit DURATION lines; otherwise estimate 3-6 s.
- camera.move is one of {CAMERA_MOVES}; camera.framing one of {FRAMINGS}.
  camera.subject is the asset id the camera frames (must also appear in that shot's elements), or "".
  camera.shake is 0..1 (handheld / storm buffeting).
- lighting.mood is one of {LIGHT_MOODS}. lighting.lightning=true only when lightning/thunder is called for.
  practical_lights are motivated lights (lamps, beacons, fires); color is a hex string, intensity 10..200,
  attach_to is the asset id it sits on (or "").
- elements are placed props. asset is a short snake_case id. Prefer these built-in generators so they can be
  built procedurally: galleon (multi-mast sailing warship with sails and rigging), bridge (multi-span arched stone
  bridge with piers), wall (fortified stone wall), lighthouse, ship (small boat), rock, crate, pillar, tree, buoy,
  sphere, terrain, monument (large detailed stone hero mesh).
  placement is one of {PLACEMENTS}; use "center" for the single hero subject, "cluster" for rocks at the hero's
  base, "floating" for objects bobbing on water, "fleet" for several ships sailing in formation, "scatter" for crowds/foliage. count is the instance count.
- Debris, splinters and wreckage are vfx.debris=true (rigid-body simulation), not elements.
  vfx.ocean for open water/rivers, vfx.smoke / vfx.fire for volumetrics, storm_intensity 0..1.
  vfx.battle=true for multi-ship cannon combat; vfx.destruction=true when structures/ships actually fracture, split,
  collapse, dismast, breach, or dent on screen.
- destruction_events: list of timed structural fracture or plastic deformation events per shot:
  target (asset id), instance (0-based), kind in {DESTRUCTION_KINDS}, time (seconds into shot),
  region in {DESTRUCTION_REGIONS}, radius (meters), impulse (m/s), dent_depth (meters), char_strength (0..1), splinters (count).
  Whenever a shot splits/shatters/collapses/dismasts/breaches an asset, include "destructible" in that asset's tags
  (and set destructible=true, fracture_pieces=24..48, fracture_style in {FRACTURE_STYLES}, interior_material e.g. raw_wood/concrete/stone/metal).
- assets: one entry per element asset id with generator (closest built-in generator), material (stone, rock,
  wood, dark_wood, raw_wood, canvas, planks, metal, rust, painted, red_paint, concrete, sand, grass, foliage, glass, emissive),
  source "procedural" unless the notes give a file path ("file"), URL ("url") or request AI generation
  ("colab", put the description in prompt). path/prompt are "" when unused.
  tags (subset of {TAGS}) drive the geometry-scaling & destruction systems: "foliage" / "background_prop" -> octahedral
  impostors (up to 100000 instances); "hero" -> meshlet LOD; "destructible" -> cached pre-fractured rigid chunks.
- audio.mood one of {MUSIC_MOODS}; audio.beds subset of {BEDS}; audio.user_file is a path the notes give, or "".
- post.grade one of {GRADES}; post.look is an optional look preset name (e.g. storm_armada, golden_epic, noir_beacon, gritty_war, natural_film, or ""). title_card is the film title (or ""). overlay_text is on-screen text for a shot.
- fps 24 and 960x540 unless the notes ask otherwise.
Return only the JSON object."""


def parse_with_claude(script: str, notes: str = "") -> dict:
    import anthropic

    client = anthropic.Anthropic()
    content = f"<script>\n{script}\n</script>"
    if notes:
        content += f"\n<directional_notes>\n{notes}\n</directional_notes>"
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=32000,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium",
                       "format": {"type": "json_schema", "schema": SCENE_SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": content}],
    ) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError("model declined the request")
    if msg.stop_reason == "max_tokens":
        raise RuntimeError("scene JSON was truncated")
    text = "".join(b.text for b in msg.content if b.type == "text")
    return normalize_scene(json.loads(text))
