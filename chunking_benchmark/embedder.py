"""all-MiniLM-L6-v2, the app's embedding model, with a disk cache.

Two interchangeable backends load the same model weights:
  * sentence-transformers (what the app uses; needs huggingface.co)
  * Chroma's ONNX export of all-MiniLM-L6-v2 (downloads from Chroma's model bucket)
Both truncate input at 256 word pieces and return unit-normalised 384-d vectors.
Set CHUNK_BENCH_EMBEDDER=onnx or =st to force one; otherwise sentence-transformers is
tried first.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import numpy as np

MAX_TOKENS = 256          # MiniLM's input limit: later word pieces are invisible to dense search
CACHE_DIR = Path(__file__).resolve().parent / "cache" / "embeddings"


class _STBackend:
    name = "sentence-transformers"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.tok = self.model.tokenizer

    def encode(self, texts):
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False)

    def offsets(self, text):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True,
                       truncation=False, verbose=False)
        return enc["offset_mapping"]

    def count(self, text):
        return len(self.tok(text, add_special_tokens=False, truncation=False,
                            verbose=False)["input_ids"])


class _ONNXBackend:
    name = "onnx-minilm (chroma)"

    def __init__(self):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        from tokenizers import Tokenizer
        self.fn = ONNXMiniLM_L6_V2()
        self.fn(["warm up"])  # downloads the model on first use
        folder = Path(self.fn.DOWNLOAD_PATH) / self.fn.EXTRACTED_FOLDER_NAME
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()

    def encode(self, texts):
        vectors = np.asarray(self.fn(list(texts)), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-9)

    def offsets(self, text):
        return self.tok.encode(text, add_special_tokens=False).offsets

    def count(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)


@lru_cache(maxsize=1)
def backend():
    choice = os.getenv("CHUNK_BENCH_EMBEDDER", "").lower()
    if choice != "onnx":
        try:
            return _STBackend()
        except Exception:
            if choice == "st":
                raise
    return _ONNXBackend()


def _key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Embeddings keyed by text hash, so repeated texts are never embedded twice."""

    def __init__(self, name):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / f"{name}.npz"
        self.vectors = {}
        if self.path.exists():
            data = np.load(self.path, allow_pickle=False)
            self.vectors = dict(zip(data["keys"].tolist(), data["vectors"]))
        self.dirty = False

    def encode(self, texts):
        keys = [_key(t) for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self.vectors))
        if missing:
            lookup = {k: t for k, t in zip(keys, texts)}
            new = backend().encode([lookup[k] for k in missing])
            self.vectors.update(zip(missing, new))
            self.dirty = True
        return np.stack([self.vectors[k] for k in keys]) if keys else np.zeros((0, 384), np.float32)

    def save(self):
        if self.dirty:
            keys = list(self.vectors)
            np.savez(self.path, keys=np.array(keys), vectors=np.stack([self.vectors[k] for k in keys]))
            self.dirty = False


def count_tokens(text):
    return backend().count(text)
