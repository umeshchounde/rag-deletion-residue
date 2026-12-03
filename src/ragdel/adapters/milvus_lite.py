from __future__ import annotations

from collections.abc import Callable, Sequence

from pymilvus import DataType, MilvusClient

from ragdel.adapters.base import Adapter
from ragdel.data import Record

_COL = "ragdel"


class MilvusLite(Adapter):
    name = "milvus-lite"
    store = "milvus (lite)"

    def open(self) -> None:
        self.client = MilvusClient(str(self.workdir / "milvus.db"))
        if not self.client.has_collection(_COL):
            schema = MilvusClient.create_schema(auto_id=False)
            schema.add_field("rid", DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field("text", DataType.VARCHAR, max_length=16384)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.dim)
            index = self.client.prepare_index_params()
            index.add_index("vector", metric_type="L2", index_type="FLAT")
            self.client.create_collection(_COL, schema=schema, index_params=index)
        self.client.load_collection(_COL)

    def close(self) -> None:
        self.client.close()

    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None:
        self.client.insert(
            _COL, data=[{"rid": r.rid, "text": r.text, "vector": v} for r, v in zip(records, vectors, strict=True)]
        )

    def delete(self, rids: Sequence[str]) -> str:
        self.client.delete(_COL, ids=list(rids))
        return "client.delete(ids=...)"

    def get_by_id(self, rids: Sequence[str]) -> set[str]:
        return {row["rid"] for row in self.client.get(_COL, ids=list(rids), output_fields=["rid"])}

    def search(self, vector: list[float], k: int) -> list[str]:
        return [hit["rid"] for hit in self.client.search(_COL, data=[vector], limit=k, output_fields=["rid"])[0]]

    def flush(self) -> None:
        self.client.flush(_COL)

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        return [("compact", lambda: self.client.compact(_COL))]
