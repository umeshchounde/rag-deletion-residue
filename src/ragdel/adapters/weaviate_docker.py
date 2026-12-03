from __future__ import annotations

import time
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

import weaviate
from weaviate.classes.config import Configure, DataType, Property, VectorDistances
from weaviate.classes.data import DataObject
from weaviate.classes.query import Filter

from ragdel.adapters.base import Adapter
from ragdel.adapters.dockerutil import docker, host_port, remove, snapshot
from ragdel.data import Record

_IMAGE = "semitechnologies/weaviate:1.40.5"
_DATA = "/var/lib/weaviate"
_COL = "Ragdel"
IDLE_SECONDS = 90


def _uuid(rid: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, rid))


class WeaviateDocker(Adapter):
    name = "weaviate"
    store = "weaviate 1.40.5 (docker, defaults)"

    def setup(self) -> None:
        self.container = f"ragdel-wv-{uuid.uuid4().hex[:8]}"
        docker(
            "run", "-d", "--name", self.container,
            "-p", "127.0.0.1::8080", "-p", "127.0.0.1::50051",
            "-e", f"PERSISTENCE_DATA_PATH={_DATA}",
            "-e", "DEFAULT_VECTORIZER_MODULE=none",
            "-e", "AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true",
            "-e", "CLUSTER_HOSTNAME=node1",
            _IMAGE,
        )
        self._wait_ready()

    def _wait_ready(self) -> None:
        self.http = host_port(self.container, 8080)
        self.grpc = host_port(self.container, 50051)
        for _ in range(90):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.http}/v1/.well-known/ready", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(1)
        raise RuntimeError("weaviate did not become ready")

    def teardown(self) -> None:
        remove(self.container)

    def open(self) -> None:
        self.client = weaviate.connect_to_local(host="127.0.0.1", port=int(self.http), grpc_port=int(self.grpc))
        if not self.client.collections.exists(_COL):
            self.client.collections.create(
                _COL,
                properties=[Property(name="rid", data_type=DataType.TEXT), Property(name="body", data_type=DataType.TEXT)],
                vector_config=Configure.Vectors.self_provided(
                    vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.L2_SQUARED)
                ),
            )
        self.col = self.client.collections.get(_COL)

    def close(self) -> None:
        self.client.close()
        docker("restart", self.container)
        self._wait_ready()

    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None:
        result = self.col.data.insert_many(
            [
                DataObject(properties={"rid": r.rid, "body": r.text}, uuid=_uuid(r.rid), vector=v)
                for r, v in zip(records, vectors, strict=True)
            ]
        )
        if result.has_errors:
            raise RuntimeError(f"weaviate insert errors: {list(result.errors.values())[:2]}")

    def delete(self, rids: Sequence[str]) -> str:
        self.col.data.delete_many(where=Filter.by_property("rid").contains_any(list(rids)))
        return "collection.data.delete_many(where=rid contains_any ...)"

    def get_by_id(self, rids: Sequence[str]) -> set[str]:
        return {r for r in rids if self.col.query.fetch_object_by_id(_uuid(r)) is not None}

    def search(self, vector: list[float], k: int) -> list[str]:
        return [o.properties["rid"] for o in self.col.query.near_vector(near_vector=vector, limit=k).objects]

    def _idle(self) -> None:
        # Weaviate has no user-facing purge call; LSM compaction and memtable flushes run in the background.
        time.sleep(IDLE_SECONDS)
        self.close()
        self.open()

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        return [(f"idle_{IDLE_SECONDS}s_and_restart", self._idle)]

    def raw_root(self) -> Path:
        return snapshot(self.container, _DATA, self.workdir / "weaviate_snapshot")
