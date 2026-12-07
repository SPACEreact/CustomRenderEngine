"""Local-to-cloud routing for heavy AI asset generation (Section 7 of the blueprint).

Set COLAB_WORKER_URL (e.g. https://xyz.trycloudflare.com) to the tunnel exposed by
orchestrator/colab_worker/server.py running in a Colab GPU runtime. Requests post a prompt,
the remote GPU generates/bakes the asset, and the returned zip is unpacked into assets/.
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import requests


class ColabWorker:
    def __init__(self, url: str | None = None, token: str | None = None, timeout: int = 1800):
        self.url = (url or os.environ.get("COLAB_WORKER_URL", "")).rstrip("/")
        self.token = token or os.environ.get("COLAB_WORKER_TOKEN", "")
        self.timeout = timeout

    @property
    def available(self) -> bool:
        if not self.url:
            return False
        try:
            return requests.get(f"{self.url}/health", timeout=5, headers=self._h()).ok
        except requests.RequestException:
            return False

    def _h(self):
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def generate(self, kind: str, payload: dict, out_dir: Path) -> list[Path]:
        """kind: 'texture' | 'mesh' | 'volume'. Returns the files written into out_dir."""
        r = requests.post(f"{self.url}/generate/{kind}", json=payload, headers=self._h(), timeout=self.timeout)
        r.raise_for_status()
        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            for name in z.namelist():
                safe = Path(name).name          # never trust archive paths
                if not safe:
                    continue
                dst = out_dir / safe
                dst.write_bytes(z.read(name))
                written.append(dst)
        return written
