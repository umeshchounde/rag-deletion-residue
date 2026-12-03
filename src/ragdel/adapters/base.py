from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path

from ragdel.data import Record
from ragdel.embed import Embedder


class Adapter(ABC):
    """
    One vector store (optionally behind a framework wrapper) under test.

    Each method maps to the public API a RAG developer would use. ``rid`` is the
    harness record id; adapters map it to whatever id type the store needs.
    """

    name: str
    framework: str = "native"
    store: str = ""

    def __init__(self, workdir: Path, embedder: Embedder) -> None:
        self.workdir = workdir
        self.embedder = embedder
        self.dim = embedder.dim

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None: ...

    @abstractmethod
    def delete(self, rids: Sequence[str]) -> str:
        """Delete via the documented API and return a short description of the call used."""

    @abstractmethod
    def get_by_id(self, rids: Sequence[str]) -> set[str]: ...

    @abstractmethod
    def search(self, vector: list[float], k: int) -> list[str]: ...

    def history_get(self, rids: Sequence[str]) -> set[str] | None:
        """Read through a documented versioning/time-travel API. None if the store has none."""
        return None

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        """Documented compaction/cleanup steps, in the order an operator would try them."""
        return []

    def raw_root(self) -> Path:
        """Directory holding the store's files, ready for a byte scan."""
        return self.workdir

    def flush(self) -> None:
        """Make sure pending writes reach disk before a raw scan."""

    def setup(self) -> None:
        """Start any external service. Called once before the first open()."""

    def teardown(self) -> None:
        """Stop any external service. Called once after the last close()."""
