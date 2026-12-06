import hashlib

from conftest import write_manifest
from llmbench.ollama import manifests


def test_list(tmp_path):
    f = write_manifest(tmp_path, "llama3.2", "3b")
    (tmp_path / "manifests/registry.ollama.ai/library/llama3.2/bad").write_text("{nojson")
    ms = manifests.list_models(tmp_path)
    assert len(ms) == 1
    assert ms[0].name == "llama3.2:3b"
    assert ms[0].size_bytes == 310
    assert ms[0].digest == "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest()


def test_empty(tmp_path):
    assert manifests.list_models(tmp_path) == []
    assert manifests.blobs_size(tmp_path) == 0


def test_blobs_size(tmp_path):
    b = tmp_path / "blobs"
    b.mkdir()
    (b / "x").write_bytes(b"1234")
    (b / "y").write_bytes(b"12")
    assert manifests.blobs_size(tmp_path) == 6
