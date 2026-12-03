"""Embedders: a deterministic hash embedder (no downloads) and a real local model."""

from __future__ import annotations

import hashlib
import struct
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import numpy as np

DIM = 64
MODEL_CACHE = Path.home() / ".cache" / "ragdel-models"


def hash_embed(text: str, dim: int = DIM) -> list[float]:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
    vec = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec]


class Embedder(ABC):
    name: str
    dim: int
    semantic: bool

    def __init__(self) -> None:
        self._cache: dict[str, list[float]] = {}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            self._cache.update(zip(missing, self._embed(missing), strict=True))
        return [self._cache[t] for t in texts]

    @abstractmethod
    def _embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder(Embedder):
    name = "hash"
    dim = DIM
    semantic = False

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [hash_embed(t, self.dim) for t in texts]


class BgeSmallEmbedder(Embedder):
    """BAAI/bge-small-en-v1.5 via fastembed (ONNX, local after a one-time download)."""

    name = "bge-small-en-v1.5"
    dim = 384
    semantic = True

    def __init__(self) -> None:
        super().__init__()
        from fastembed import TextEmbedding

        self._model = TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=str(MODEL_CACHE))

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in np.asarray(v, dtype=np.float32)] for v in self._model.embed(texts)]


EMBEDDERS: dict[str, type[Embedder]] = {"hash": HashEmbedder, "bge-small": BgeSmallEmbedder}


def get_embedder(name: str) -> Embedder:
    return EMBEDDERS[name]()


def vector_needles(vec: list[float], n: int = 8) -> list[bytes]:
    """Byte encodings of the first ``n`` components, covering common on-disk layouts."""
    head = vec[:n]
    return [
        struct.pack(f"<{n}f", *head),  # float32 little-endian (HNSW, pgvector, Lance, FAISS)
        struct.pack(f"<{n}d", *head),  # float64 little-endian
        b"".join(b"G" + struct.pack(">d", x) for x in head),  # pickled list of floats (BINFLOAT opcodes)
        ", ".join(repr(x) for x in head[:3]).encode(),  # JSON / repr text
        ",".join(repr(x) for x in head[:3]).encode(),
    ]
