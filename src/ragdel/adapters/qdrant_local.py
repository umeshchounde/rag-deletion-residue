from __future__ import annotations

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from ragdel.adapters.base import Adapter
from ragdel.data import Record

_COL = "ragdel"


def _pid(rid: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, rid))


class QdrantLocal(Adapter):
    name = "qdrant-local"
    store = "qdrant (embedded local mode)"

    def open(self) -> None:
        self.client = QdrantClient(path=str(self.workdir))
        if not self.client.collection_exists(_COL):
            self.client.create_collection(
                # EUCLID keeps stored vectors byte-identical; COSINE renormalizes them.
                _COL, vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.EUCLID)
            )

    def close(self) -> None:
        self.client.close()

    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None:
        self.client.upsert(
            _COL,
            points=[
                models.PointStruct(id=_pid(r.rid), vector=v, payload={"rid": r.rid, "text": r.text})
                for r, v in zip(records, vectors, strict=True)
            ],
        )

    def delete(self, rids: Sequence[str]) -> str:
        self.client.delete(_COL, points_selector=models.PointIdsList(points=[_pid(r) for r in rids]))
        return "client.delete(points_selector=PointIdsList(...))"

    def get_by_id(self, rids: Sequence[str]) -> set[str]:
        return {p.payload["rid"] for p in self.client.retrieve(_COL, ids=[_pid(r) for r in rids], with_payload=True)}

    def search(self, vector: list[float], k: int) -> list[str]:
        return [p.payload["rid"] for p in self.client.query_points(_COL, query=vector, limit=k, with_payload=True).points]
