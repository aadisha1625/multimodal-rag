"""The benchmark's documents, loaded once and cached (PDF parsing is the slowest step)."""
import json
from pathlib import Path
import pickle

from .document import load_pdf

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "documents"


def registry():
    return json.loads((HERE / "documents.json").read_text(encoding="utf-8"))


def available():
    return [d for d in registry() if (HERE / d["file"]).exists()]


def load(entry):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = HERE / entry["file"]
    cached = CACHE / f"{entry['id']}.pkl"
    if cached.exists() and cached.stat().st_mtime >= path.stat().st_mtime:
        return pickle.loads(cached.read_bytes())
    doc = load_pdf(path, entry["id"], entry["title"])
    cached.write_bytes(pickle.dumps(doc))
    return doc
