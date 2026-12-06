#!/usr/bin/env python3
"""Lädt Ollama-Modelle per IPv4 direkt ins Ablageformat von models/ollama.

Grund: IPv6 zum Blob-CDN (r2.cloudflarestorage.com) ist auf diesem System gestört,
`ollama pull` hängt dann. Jede Datei wird per SHA256 gegen das Manifest geprüft.
Budget (ADR-011) wird VOR dem Download geprüft.
"""
import hashlib
import json
import pathlib
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
STORE = ROOT / "models" / "ollama"
REG = "https://registry.ollama.ai"
BUDGET = 10 * 10**9
ACCEPT = "application/vnd.docker.distribution.manifest.v2+json"


def manifest(name: str, tag: str) -> bytes:
    req = urllib.request.Request(f"{REG}/v2/library/{name}/manifests/{tag}", headers={"Accept": ACCEPT})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def store_size() -> int:
    return sum(f.stat().st_size for f in STORE.rglob("*") if f.is_file())


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def fetch(model: str) -> None:
    name, _, tag = model.partition(":")
    tag = tag or "latest"
    raw = manifest(name, tag)
    m = json.loads(raw)
    layers = m["layers"] + [m["config"]]
    blobs = STORE / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    missing = [l for l in layers if not (blobs / l["digest"].replace(":", "-")).exists()]
    need = sum(l["size"] for l in missing)
    if store_size() + need > BUDGET:
        sys.exit(f"ABBRUCH {model}: Budget 10 GB würde überschritten ({(store_size()+need)/1e9:.2f} GB)")
    for l in missing:
        dst = blobs / l["digest"].replace(":", "-")
        part = dst.with_suffix(".part")
        url = f"{REG}/v2/library/{name}/blobs/{l['digest']}"
        print(f"  {model}: {l['digest'][:19]} {l['size']/1e9:.2f} GB", flush=True)
        subprocess.run(["curl", "-4", "-sSLf", "--retry", "5", "-C", "-", "-o", str(part), url], check=True)
        if sha256(part) != l["digest"]:
            part.unlink()
            sys.exit(f"PRÜFSUMME FALSCH {model} {l['digest']}")
        part.rename(dst)
    mdir = STORE / "manifests" / "registry.ollama.ai" / "library" / name
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / tag).write_bytes(raw)
    print(f"OK {model}  belegt {store_size()/1e9:.2f} GB / 10 GB", flush=True)


if __name__ == "__main__":
    for mdl in sys.argv[1:]:
        fetch(mdl)
