from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient

from ragdel.adapters.base import Adapter
from ragdel.data import Record, make_filler

FOLLOWUP_WRITES = 1100


def chroma_vacuum(path: Path) -> None:
    exe = shutil.which("chroma") or str(Path(sys.executable).parent / "chroma")
    subprocess.run([exe, "vacuum", "--path", str(path), "--force"], check=True, capture_output=True, text=True)


class ChromaNative(Adapter):
    name = "chroma"
    store = "chroma"

    def open(self) -> None:
        self.client = chromadb.PersistentClient(path=str(self.workdir))
        self.col = self.client.get_or_create_collection("ragdel")

    def close(self) -> None:
        SharedSystemClient.clear_system_cache()
        self.client = None
        self.col = None

    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None:
        self.col.add(
            ids=[r.rid for r in records],
            embeddings=list(vectors),
            documents=[r.text for r in records],
            metadatas=[{"kind": r.kind} for r in records],
        )

    def delete(self, rids: Sequence[str]) -> str:
        self.col.delete(ids=list(rids))
        return "collection.delete(ids=...)"

    def get_by_id(self, rids: Sequence[str]) -> set[str]:
        return set(self.col.get(ids=list(rids))["ids"])

    def search(self, vector: list[float], k: int) -> list[str]:
        return list(self.col.query(query_embeddings=[vector], n_results=k)["ids"][0])

    def _followup_writes(self) -> None:
        filler = make_filler(FOLLOWUP_WRITES)
        for start in range(0, len(filler), 100):
            batch = filler[start : start + 100]
            texts = [t for _, t in batch]
            self.col.add(ids=[i for i, _ in batch], documents=texts, embeddings=self.embedder.embed(texts))

    def _vacuum(self) -> None:
        self.close()
        chroma_vacuum(self.workdir)
        self.open()

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        return [(f"{FOLLOWUP_WRITES}_later_writes", self._followup_writes), ("chroma_vacuum", self._vacuum)]
