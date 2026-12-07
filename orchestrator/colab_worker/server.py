"""Remote GPU worker — run inside a Google Colab GPU runtime.

    !pip install fastapi uvicorn numpy pillow pyyaml
    !pip install diffusers transformers accelerate        # optional: AI texture synthesis
    !python orchestrator/colab_worker/server.py --tunnel cloudflared   # or --tunnel ngrok

Endpoints (all return a zip of generated files):
    GET  /health
    POST /generate/texture  {"id", "material", "prompt", "size"}
    POST /generate/mesh     {"id", "generator", "prompt", "seed"}
    POST /generate/volume   {"id", "kind", "resolution"}

Texture generation uses a diffusers text-to-image pipeline when one is installed
(model from WORKER_TEXTURE_MODEL, default stabilityai/sdxl-turbo) and falls back to the
procedural generators otherwise. Plug a text/image-to-3D model into `_mesh_model()`.
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI, Header, HTTPException  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from orchestrator.asset_pipeline import meshes, textures, volumes  # noqa: E402

TOKEN = os.environ.get("COLAB_WORKER_TOKEN", "")
app = FastAPI(title="render-pipeline colab worker")
_pipe = None


class TextureReq(BaseModel):
    id: str
    material: str = "stone"
    prompt: str = ""
    size: int = 1024


class MeshReq(BaseModel):
    id: str
    generator: str = "rock"
    prompt: str = ""
    seed: int = 1


class VolumeReq(BaseModel):
    id: str
    kind: str = "smoke"
    resolution: int = 96


def _auth(authorization: str | None):
    if TOKEN and authorization != f"Bearer {TOKEN}":
        raise HTTPException(401, "bad token")


def _zip(files: list[Path]) -> Response:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)
    return Response(buf.getvalue(), media_type="application/zip")


def _texture_model():
    global _pipe
    if _pipe is None:
        try:
            import torch
            from diffusers import AutoPipelineForText2Image
            _pipe = AutoPipelineForText2Image.from_pretrained(
                os.environ.get("WORKER_TEXTURE_MODEL", "stabilityai/sdxl-turbo"),
                torch_dtype=torch.float16).to("cuda")
        except Exception as exc:  # noqa: BLE001
            print("diffusers unavailable, procedural fallback:", exc)
            _pipe = False
    return _pipe or None


def _mesh_model():
    """Hook for an image/text-to-3D model (e.g. a TripoSR / Hunyuan3D wrapper). None = procedural."""
    return None


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate/texture")
def gen_texture(req: TextureReq, authorization: str | None = Header(default=None)):
    _auth(authorization)
    out = Path(tempfile.mkdtemp())
    info = textures.generate_material(req.material, out, req.id, size=min(req.size, 2048))
    pipe = _texture_model()
    if pipe is not None and req.prompt:
        img = pipe(prompt=f"seamless tileable PBR albedo texture, {req.prompt}, flat lighting, top-down",
                   num_inference_steps=2, guidance_scale=0.0, width=1024, height=1024).images[0]
        img.save(info["albedo"])
    return _zip([Path(info[k]) for k in ("albedo", "normal", "orm")])


@app.post("/generate/mesh")
def gen_mesh(req: MeshReq, authorization: str | None = Header(default=None)):
    _auth(authorization)
    out = Path(tempfile.mkdtemp()) / f"{req.id}.obj"
    model = _mesh_model()
    if model is not None:
        model(req.prompt, out)
    else:
        meshes.generate_mesh(req.generator, out, req.seed)
    return _zip([out])


@app.post("/generate/volume")
def gen_volume(req: VolumeReq, authorization: str | None = Header(default=None)):
    _auth(authorization)
    out = Path(tempfile.mkdtemp()) / f"{req.id}.vol"
    volumes.generate_volume(req.kind, out, n=min(req.resolution, 192))
    return _zip([out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tunnel", choices=["none", "cloudflared", "ngrok"], default="none")
    a = ap.parse_args()
    if a.tunnel == "cloudflared":
        subprocess.Popen(["cloudflared", "tunnel", "--url", f"http://localhost:{a.port}"])
    elif a.tunnel == "ngrok":
        from pyngrok import ngrok
        print("PUBLIC URL:", ngrok.connect(a.port).public_url)
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=a.port)


if __name__ == "__main__":
    main()
