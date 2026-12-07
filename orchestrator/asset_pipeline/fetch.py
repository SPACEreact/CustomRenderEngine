"""Free-licence asset fetching (overhaul Task 2/3): Poly Haven (CC0) and Sketchfab (CC0 / CC-BY only).

Everything lands under assets/sources/ and every download is credited in assets/attribution_log.txt.
Sources already on disk (e.g. fetched on another machine and copied in, with an attribution.json next to
them) are used as-is: nothing is downloaded twice.

  Poly Haven API:  https://api.polyhaven.com/assets?t=hdris|models, /files/<id>
  Sketchfab API:   https://api.sketchfab.com/v3/search?type=models&downloadable=true&license=cc0|by
                   /v3/models/<uid>/download   (needs SKETCHFAB_API_TOKEN in the environment)
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import zipfile
from pathlib import Path

import requests

PH_API = "https://api.polyhaven.com"
SF_API = "https://api.sketchfab.com/v3"
SF_LICENSES = {"cc0": "CC0 1.0", "by": "CC-BY 4.0"}
UA = {"User-Agent": "render-pipeline-asset-fetch/1.0"}


class Attribution:
    """assets/attribution_log.txt (human readable) + the machine-readable credit list it is built from."""

    def __init__(self, assets: Path):
        self.log_file = assets / "attribution_log.txt"
        self.json_file = assets / "library" / "attribution.json"
        self.entries = json.loads(self.json_file.read_text()) if self.json_file.exists() else []

    def add(self, asset_id: str, name: str, site: str, url: str, author: str, license: str, path: str, **extra):
        self.entries = [e for e in self.entries if e["asset_id"] != asset_id]
        self.entries.append({"asset_id": asset_id, "asset_name": name, "source_site": site, "url": url,
                             "author": author, "license": license, "local_path": path, **extra})

    def import_sidecar(self, sidecar: Path, root: Path):
        """attribution.json written by a fetch on another machine (overhaul_assets layout)."""
        for e in json.loads(sidecar.read_text()):
            lp = e.get("local_path", "").replace("overhaul_assets/", "")
            self.add(e["asset_id"], e["asset_name"], e["source_site"], e["url"], e["author"], e["license"],
                     str((sidecar.parent / lp).resolve().relative_to(root.resolve())),
                     **{k: e[k] for k in ("polycount", "resolution", "format") if k in e})

    def save(self):
        self.json_file.parent.mkdir(parents=True, exist_ok=True)
        self.json_file.write_text(json.dumps(self.entries, indent=1))
        lines = [f"# Third-party assets used by the render pipeline (generated {_dt.date.today().isoformat()})", ""]
        for e in sorted(self.entries, key=lambda e: e["asset_id"]):
            lines.append(f"{e['asset_name']} ({e['asset_id']})")
            lines.append(f"  author:  {e['author']}")
            lines.append(f"  license: {e['license']}")
            lines.append(f"  source:  {e['source_site']} - {e['url']}")
            lines.append(f"  file:    {e['local_path']}")
            lines.append("")
        self.log_file.write_text("\n".join(lines))


def _get(url: str, **kw):
    r = requests.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=kw.pop("timeout", 120), **kw)
    r.raise_for_status()
    return r


def _download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=UA, stream=True, timeout=600) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)


def polyhaven_hdri(asset_id: str, dest_dir: Path, credits: Attribution, root: Path, res: str = "2k") -> Path:
    out = dest_dir / f"{asset_id}_{res}.hdr"
    if not out.exists():
        files = _get(f"{PH_API}/files/{asset_id}").json()
        _download(files["hdri"][res]["hdr"]["url"], out)
    if not any(e["asset_id"] == asset_id for e in credits.entries):
        info = _get(f"{PH_API}/info/{asset_id}").json()
        credits.add(asset_id, info["name"], "Poly Haven", f"https://polyhaven.com/a/{asset_id}",
                    ", ".join(info.get("authors", {})), "CC0 1.0", str(out.relative_to(root)))
    return out


def polyhaven_model(asset_id: str, dest_dir: Path, credits: Attribution, root: Path, res: str = "2k") -> Path:
    out_dir = dest_dir / asset_id
    gltf = out_dir / f"{asset_id}_{res}.gltf"
    if not gltf.exists():
        files = _get(f"{PH_API}/files/{asset_id}").json()["gltf"][res]["gltf"]
        _download(files["url"], gltf)
        for rel, f in files.get("include", {}).items():
            _download(f["url"], out_dir / rel)
    if not any(e["asset_id"] == asset_id for e in credits.entries):
        info = _get(f"{PH_API}/info/{asset_id}").json()
        credits.add(asset_id, info["name"], "Poly Haven", f"https://polyhaven.com/a/{asset_id}",
                    ", ".join(info.get("authors", {})), "CC0 1.0", str(out_dir.relative_to(root)))
    return gltf


def sketchfab_search(query: str, max_faces: int = 150_000, count: int = 12) -> list[dict]:
    """Downloadable CC0 / CC-BY models only."""
    hits = []
    for lic in SF_LICENSES:
        r = _get(f"{SF_API}/search", params={"type": "models", "downloadable": "true", "license": lic, "q": query,
                                             "max_face_count": max_faces, "count": count, "sort_by": "-likeCount"})
        for m in r.json().get("results", []):
            m["_license"] = SF_LICENSES[lic]
            hits.append(m)
    return hits


def sketchfab_download(model: dict, dest_dir: Path, credits: Attribution, root: Path) -> Path:
    token = os.environ.get("SKETCHFAB_API_TOKEN")
    if not token:
        raise RuntimeError("SKETCHFAB_API_TOKEN is not set")
    uid = model["uid"]
    out_dir = dest_dir / uid
    found = list(out_dir.rglob("*.gltf")) + list(out_dir.rglob("*.glb"))
    if not found:
        dl = _get(f"{SF_API}/models/{uid}/download", headers={"Authorization": f"Token {token}"}).json()
        src = dl.get("gltf") or dl.get("glb")
        archive = out_dir / "model.zip"
        _download(src["url"], archive)
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                z.extractall(out_dir)
            archive.unlink()
        found = list(out_dir.rglob("*.gltf")) + list(out_dir.rglob("*.glb"))
    credits.add(uid, model["name"], "Sketchfab", model["viewerUrl"], model["user"]["displayName"], model["_license"],
                str(out_dir.relative_to(root)), polycount=model.get("faceCount"))
    return found[0]
