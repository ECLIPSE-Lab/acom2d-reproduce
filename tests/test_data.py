import hashlib
import json

import pytest

from acom2d_repro import data


def _setup(monkeypatch, tmp_path, sha):
    f = tmp_path / "x.npz"
    f.write_bytes(b"hello")
    man = tmp_path / "MANIFEST.json"
    man.write_text(json.dumps({"dataset": "sb2se3", "files": [
        {"path": "sb2se3/peaks/x.npz", "bytes": 5, "sha256": sha, "zenodo_doi": "d"}]}))

    def fake(repo, filename, **kw):
        assert kw["repo_type"] == "dataset" and kw["revision"] == "v1.0"
        return str(man if filename.endswith("MANIFEST.json") else f)

    monkeypatch.setattr(data, "hf_hub_download", fake)
    data._manifests.clear()
    return f


def test_fetch_ok(monkeypatch, tmp_path):
    f = _setup(monkeypatch, tmp_path, hashlib.sha256(b"hello").hexdigest())
    assert data.fetch("sb2se3/peaks/x.npz") == f


def test_fetch_bad_checksum(monkeypatch, tmp_path):
    f = _setup(monkeypatch, tmp_path, "0" * 64)
    with pytest.raises(data.ChecksumError) as e:
        data.fetch("sb2se3/peaks/x.npz")
    assert "sb2se3/peaks/x.npz" in str(e.value)
    assert "0" * 64 in str(e.value) and hashlib.sha256(b"hello").hexdigest() in str(e.value)
    assert not f.exists()
