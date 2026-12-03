"""Downstream AI copy: a LangChain vector store plus the indexing API's record manager."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path

from langchain_core.indexing import InMemoryRecordManager, RecordManager
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore

from ragdel.adapters.langchain_stores import HarnessEmbeddings
from ragdel.embed import Embedder

NAMESPACE = "ragdel/lineage"


class Sink(ABC):
    name: str
    vs: VectorStore
    rm: RecordManager

    def __init__(self, workdir: Path, embedder: Embedder) -> None:
        self.workdir = workdir
        self.embeddings = HarnessEmbeddings(embedder)

    def setup(self) -> None: ...

    def teardown(self) -> None: ...

    @abstractmethod
    def chunk_counts(self, rids: Sequence[str]) -> dict[str, int]:
        """Stored chunks per source doc_id (direct table read where the store has one)."""

    def search(self, vector: list[float], k: int) -> list[str]:
        return [d.metadata.get("doc_id", "") for d in self.vs.similarity_search_by_vector(vector, k=k)]

    def rm_groups(self, rids: Sequence[str]) -> set[str]:
        return {rid for rid in rids if self.rm.list_keys(group_ids=[rid])}

    def flush(self) -> None: ...

    def raw_root(self) -> Path | None:
        return None

    def classify(self, rel: str) -> str:
        return "sink_other"

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        return []

    def info(self) -> dict[str, str]:
        return {"sink": self.name}


class MemorySink(Sink):
    """In-process store for tests and quick logic runs. No files, so no raw layers."""

    name = "memory"

    def setup(self) -> None:
        self.vs = InMemoryVectorStore(embedding=self.embeddings)
        self.rm = InMemoryRecordManager(namespace=NAMESPACE)
        self.rm.create_schema()

    def chunk_counts(self, rids: Sequence[str]) -> dict[str, int]:
        wanted = set(rids)
        counts: dict[str, int] = {}
        for item in self.vs.store.values():
            rid = item["metadata"].get("doc_id")
            if rid in wanted:
                counts[rid] = counts.get(rid, 0) + 1
        return counts


_TABLES = {
    "langchain_pg_embedding": "pg_embedding_table",
    "upsertion_record": "pg_record_manager_table",
    "langchain_pg_collection": "pg_collection_table",
}


class PgSink(Sink):
    """langchain-postgres PGVector and SQLRecordManager in the same Postgres 17 + pgvector container."""

    name = "pgvector"

    def setup(self) -> None:
        import psycopg
        from langchain_classic.indexes import SQLRecordManager
        from langchain_postgres import PGVector

        from ragdel.adapters.pgvector_docker import PgVectorDocker

        self.pg = PgVectorDocker(self.workdir, self.embeddings.embedder)
        self.pg.setup()
        url = f"postgresql+psycopg://postgres:ragdel@127.0.0.1:{self.pg.port}/postgres"
        self.vs = PGVector(self.embeddings, connection=url, collection_name="ragdel", use_jsonb=True)
        self.rm = SQLRecordManager(NAMESPACE, db_url=url)
        self.rm.create_schema()
        self.conn = psycopg.connect(self.pg._dsn(), autocommit=True)

    def teardown(self) -> None:
        """Always remove the container, even if setup failed partway."""
        for close in (lambda: self.conn.close(), lambda: self.rm.engine.dispose(), lambda: self.vs._engine.dispose()):
            try:
                close()
            except Exception:  # noqa: BLE001, S110 - best-effort cleanup
                pass
        if hasattr(self, "pg"):
            self.pg.teardown()

    def chunk_counts(self, rids: Sequence[str]) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT cmetadata->>'doc_id', count(*) FROM langchain_pg_embedding "
            "WHERE cmetadata->>'doc_id' = ANY(%s) GROUP BY 1",
            (list(rids),),
        )
        return {rid: n for rid, n in rows}

    def flush(self) -> None:
        self.conn.execute("CHECKPOINT")

    def raw_root(self) -> Path:
        self._paths: dict[str, str] = {}
        for rel, layer in _TABLES.items():
            rows = self.conn.execute(
                """
                WITH t AS (SELECT oid, reltoastrelid FROM pg_class WHERE relname = %s)
                SELECT pg_relation_filepath(oid) FROM t
                UNION ALL SELECT pg_relation_filepath(reltoastrelid) FROM t WHERE reltoastrelid <> 0
                UNION ALL SELECT pg_relation_filepath(indexrelid) FROM pg_index
                  WHERE indrelid IN (SELECT oid FROM t UNION SELECT reltoastrelid FROM t)
                """,
                (rel,),
            ).fetchall()
            for (path,) in rows:
                if path:
                    self._paths[path] = layer
        return self.pg.raw_root()

    def classify(self, rel: str) -> str:
        if rel.startswith("pg_wal/"):
            return "pg_wal"
        stem = rel.split("_")[0].split(".")[0]  # base/5/16400.1, base/5/16400_fsm -> base/5/16400
        if stem in self._paths:
            return self._paths[stem]
        if stem.endswith("/2619"):
            return "pg_statistic"  # planner statistics: sampled column values (fixed OID)
        if rel.startswith("base/"):
            return "pg_other_base"
        return "pg_other"

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        tables = "langchain_pg_embedding, upsertion_record"
        return [
            ("pg_vacuum", lambda: self.conn.execute(f"VACUUM {tables}")),
            ("pg_vacuum_full", lambda: self.conn.execute(f"VACUUM FULL {tables}")),
        ]

    def info(self) -> dict[str, str]:
        return {"sink": self.name, "store": self.pg.store}


class PgSinkUncompressed(PgSink):
    """Probe-visibility variant: chunk text stored without TOAST compression so the byte scan can see every chunk."""

    name = "pgvector-uncompressed"

    def setup(self) -> None:
        super().setup()
        self.conn.execute("ALTER TABLE langchain_pg_embedding ALTER COLUMN document SET STORAGE EXTERNAL")

    def info(self) -> dict[str, str]:
        return {"sink": self.name, "store": self.pg.store + "; document STORAGE EXTERNAL"}


SINKS: dict[str, type[Sink]] = {"memory": MemorySink, "pgvector": PgSink, "pgvector-uncompressed": PgSinkUncompressed}
