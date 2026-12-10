"""Download every image in a Flow project with gflow's saved session.

gflow's i2i on flow.google.com finishes in Flow but times out reading the reply,
so this pulls the finished images straight from the project page.

Run with gflow's own interpreter (it has playwright + gflow_cli):
  %APPDATA%\\uv\\tools\\gflow-cli\\Scripts\\python.exe harvest_flow_project.py PROJECT_ID OUT_DIR
"""
import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path

from gflow_cli.api.client import FlowApiClient


async def main(project_id: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    async with FlowApiClient(profile_dir=Path(r"C:\Users\lenovo\AppData\Local\ffroliva\gflow-cli\profile_himanshuworkofficial")) as client:
        page = client._page
        await page.goto(f"https://flow.google.com/project/{project_id}", wait_until="domcontentloaded")
        await page.wait_for_timeout(8000)
        srcs = []
        await page.mouse.move(700, 500)
        for _ in range(30):  # scroll to load the whole grid
            got = await page.evaluate(
                """() => [...document.images]
                    .filter(i => i.naturalWidth >= 400)
                    .map(i => ({src: i.currentSrc || i.src, w: i.naturalWidth, h: i.naturalHeight,
                                alt: i.alt || ''}))"""
            )
            for g in got:
                if g["src"] not in {s["src"] for s in srcs}:
                    srcs.append(g)
            await page.mouse.wheel(0, 1500)
            await page.wait_for_timeout(1200)
        print("page:", page.url.split("?")[0], "| images found:", len(srcs))
        (out / "srcs.json").parent.mkdir(parents=True, exist_ok=True)
        (out / "srcs.json").write_text(json.dumps([s["src"][:300] for s in srcs], indent=1))
        manifest = []
        for i, g in enumerate(srcs):
            g["src"] = re.sub(r"=s\d+(-rw)?$", "=s1024", g["src"])  # 1K, never larger
            resp = await client._context.request.get(g["src"])
            if not resp.ok:
                print("skip", i, resp.status)
                continue
            body = await resp.body()
            ctype = resp.headers.get("content-type", "")
            ext = ".png" if "png" in ctype else ".webp" if "webp" in ctype else ".jpg"
            digest = hashlib.sha1(body).hexdigest()[:10]
            path = out / f"flow_{i:02d}_{digest}{ext}"
            path.write_bytes(body)
            manifest.append(dict(file=path.name, bytes=len(body), w=g["w"], h=g["h"], alt=g["alt"][:200],
                                 grid_index=i))
        (out / "harvest.json").write_text(json.dumps(manifest, indent=2))
        print("saved", len(manifest), "to", out)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], Path(sys.argv[2])))

