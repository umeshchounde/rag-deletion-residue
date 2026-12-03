from __future__ import annotations

from collections.abc import Callable, Sequence

from chromadb.api.shared_system_client import SharedSystemClient
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from ragdel.adapters.base import Adapter
from ragdel.adapters.chroma_native import FOLLOWUP_WRITES, chroma_vacuum
from ragdel.data import Record, make_filler
from ragdel.embed import Embedder


class HarnessEmbeddings(Embeddings):
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embedder.embed([text])[0]


class LangChainChroma(Adapter):
    name = "langchain-chroma"
    framework = "langchain"
    store = "chroma"

    def open(self) -> None:
        self.vs = Chroma(
            collection_name="ragdel", embedding_function=HarnessEmbeddings(self.embedder), persist_directory=str(self.workdir)
        )

    def close(self) -> None:
        SharedSystemClient.clear_system_cache()
        self.vs = None

    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None:
        self.vs.add_texts([r.text for r in records], metadatas=[{"kind": r.kind} for r in records], ids=[r.rid for r in records])

    def delete(self, rids: Sequence[str]) -> str:
        self.vs.delete(ids=list(rids))
        return "Chroma.delete(ids=...)"

    def get_by_id(self, rids: Sequence[str]) -> set[str]:
        return {d.id for d in self.vs.get_by_ids(list(rids))}

    def search(self, vector: list[float], k: int) -> list[str]:
        return [d.id for d in self.vs.similarity_search_by_vector(vector, k=k)]

    def _followup_writes(self) -> None:
        filler = make_filler(FOLLOWUP_WRITES)
        self.vs.add_texts([t for _, t in filler], ids=[i for i, _ in filler])

    def _vacuum(self) -> None:
        self.close()
        chroma_vacuum(self.workdir)
        self.open()

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        return [(f"{FOLLOWUP_WRITES}_later_writes", self._followup_writes), ("chroma_vacuum", self._vacuum)]


class LangChainFAISS(Adapter):
    name = "langchain-faiss"
    framework = "langchain"
    store = "faiss (save_local)"

    def open(self) -> None:
        self.emb = HarnessEmbeddings(self.embedder)
        index = self.workdir / "index.faiss"
        self.vs = (
            FAISS.load_local(str(self.workdir), self.emb, allow_dangerous_deserialization=True) if index.exists() else None
        )

    def close(self) -> None:
        self.vs = None

    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None:
        pairs = [(r.text, v) for r, v in zip(records, vectors, strict=True)]
        metas = [{"kind": r.kind} for r in records]
        ids = [r.rid for r in records]
        if self.vs is None:
            self.vs = FAISS.from_embeddings(pairs, self.emb, metadatas=metas, ids=ids)
        else:
            self.vs.add_embeddings(pairs, metadatas=metas, ids=ids)

    def delete(self, rids: Sequence[str]) -> str:
        self.vs.delete(ids=list(rids))
        return "FAISS.delete(ids=...) + save_local()"

    def get_by_id(self, rids: Sequence[str]) -> set[str]:
        return {d.id for d in self.vs.get_by_ids(list(rids))}

    def search(self, vector: list[float], k: int) -> list[str]:
        return [d.id for d in self.vs.similarity_search_by_vector(vector, k=k)]

    def flush(self) -> None:
        self.vs.save_local(str(self.workdir))
