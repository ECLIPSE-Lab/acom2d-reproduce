"""Download single files of the paper dataset and verify their sha256."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

_manifests: dict[tuple[str, str, str], dict[str, str]] = {}


class ChecksumError(Exception):
    def __init__(self, path: str, want: str, got: str):
        super().__init__(f"checksum mismatch for {path}: want {want}, got {got}")
        self.path, self.want, self.got = path, want, got


def _sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest(dataset: str, revision: str, repo: str) -> dict[str, str]:
    """Return {path relative to repo root: sha256}, cached per process."""
    key = (repo, revision, dataset)
    if key not in _manifests:
        local = hf_hub_download(
            repo, f"{dataset}/MANIFEST.json", repo_type="dataset", revision=revision
        )
        with open(local) as f:
            files = json.load(f)["files"]
        table = {}
        for e in files:
            p = e["path"]
            # The manifests list paths relative to the repo root. Accept
            # dataset-relative paths too.
            if not p.startswith(dataset + "/"):
                p = f"{dataset}/{p}"
            table[p] = e["sha256"]
        _manifests[key] = table
    return _manifests[key]


def fetch(path: str, *, revision: str = "v1.0", repo: str = "philipp-pelz/acom2d-paper") -> Path:
    """Download one file (path relative to the repo root) and check its sha256."""
    path = path.lstrip("/")
    dataset = path.split("/", 1)[0]
    manifest = _manifest(dataset, revision, repo)
    if path not in manifest:
        raise KeyError(f"{path} is not listed in {dataset}/MANIFEST.json")
    want = manifest[path]
    local = Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision))
    got = _sha256(local)
    if got != want:
        # Delete the resolved file (cache symlink target and link).
        target = local.resolve()
        local.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise ChecksumError(path, want, got)
    return local
