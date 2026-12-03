"""LlamaIndex path: IngestionPipeline with a docstore and vector store, fed from the Delta source (configs L1-L5)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import SimpleVectorStore, VectorStoreQuery

from ragdel.adapters.llamaindex_simple import HarnessEmbedding
from ragdel.embed import Embedder
from ragdel.lineage.source import DeltaSource
from ragdel.lineage.sync import UPSERT_TYPES, Config

SPLITTER = SentenceSplitter(chunk_size=256, chunk_overlap=0)


META_KEYS = ["doc_id", "kind", "user_email"]


def to_li_docs(rows: list[dict[str, Any]]) -> list[Document]:
    """
    Metadata is stored but left out of the embedded and split text, so a stored vector equals embed(chunk text)
    and the exact-vector probe can find it. By default LlamaIndex prepends metadata before embedding.
    """
    return [
        Document(
            id_=r["doc_id"], text=r["body"],
            metadata={k: r[k] for k in META_KEYS},
            excluded_embed_metadata_keys=META_KEYS, excluded_llm_metadata_keys=META_KEYS,
        )
        for r in rows
    ]


class LlamaSink:
    """Same probe surface as lineage.sink.Sink, backed by a LlamaIndex vector store and docstore."""

    name = "llamaindex"

    def __init__(self, workdir: Path, embedder: Embedder) -> None:
        self.workdir = workdir
        self.embed_model = HarnessEmbedding(embedder)

    def setup(self) -> None: ...

    def teardown(self) -> None: ...

    def chunk_counts(self, rids: Sequence[str]) -> dict[str, int]:
        raise NotImplementedError

    def search(self, vector: list[float], k: int) -> list[str]:
        res = self.vector_store.query(VectorStoreQuery(query_embedding=vector, similarity_top_k=k))
        return [self._ref_of(node_id) for node_id in res.ids or []]

    def _ref_of(self, node_id: str) -> str:
        raise NotImplementedError

    def rm_groups(self, rids: Sequence[str]) -> set[str]:
        """Docs the docstore still tracks (by stored hash or ref-doc info)."""
        hashes = set(self.docstore.get_all_document_hashes().values())
        refs = set((self.docstore.get_all_ref_doc_info() or {}).keys())
        return {rid for rid in rids if rid in hashes or rid in refs}

    def flush(self) -> None: ...

    def raw_root(self) -> Path | None:
        return None

    def classify(self, rel: str) -> str:
        return "sink_other"

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        return []

    def info(self) -> dict[str, str]:
        return {"sink": self.name}


class MemoryLlamaSink(LlamaSink):
    """SimpleVectorStore and SimpleDocumentStore, persisted to files after each step so they can be scanned."""

    name = "llamaindex-simple"

    def setup(self) -> None:
        self.vector_store = SimpleVectorStore()
        self.docstore = SimpleDocumentStore()
        self.workdir.mkdir(parents=True, exist_ok=True)

    def chunk_counts(self, rids: Sequence[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ref in self.vector_store.data.text_id_to_ref_doc_id.values():
            if ref in rids:
                counts[ref] = counts.get(ref, 0) + 1
        return counts

    def _ref_of(self, node_id: str) -> str:
        return self.vector_store.data.text_id_to_ref_doc_id.get(node_id, "")

    def flush(self) -> None:
        self.vector_store.persist(str(self.workdir / "vector_store.json"))
        self.docstore.persist(str(self.workdir / "docstore.json"))

    def raw_root(self) -> Path:
        return self.workdir

    def classify(self, rel: str) -> str:
        return {"vector_store.json": "li_vector_store_file", "docstore.json": "li_docstore_file"}.get(rel, "sink_other")


_PG_TABLES = {"data_ragdel": "pg_li_vector_table", "data_docstore": "pg_li_docstore_table"}


class PgLlamaSink(LlamaSink):
    """llama-index PGVectorStore and PostgresDocumentStore in one Postgres 17 + pgvector container."""

    name = "llamaindex-pgvector"

    def setup(self) -> None:
        import psycopg
        from llama_index.storage.docstore.postgres import PostgresDocumentStore
        from llama_index.storage.kvstore.postgres import PostgresKVStore
        from llama_index.vector_stores.postgres import PGVectorStore

        from ragdel.adapters.pgvector_docker import PgVectorDocker

        self.pg = PgVectorDocker(self.workdir, self.embed_model._embedder)
        self.pg.setup()
        common = {"host": "127.0.0.1", "port": str(self.pg.port), "user": "postgres", "password": "ragdel", "database": "postgres"}
        self.vector_store = PGVectorStore.from_params(**common, table_name="ragdel", embed_dim=self.pg.dim)
        # PostgresDocumentStore.from_params (0.6.0) passes create_engine_kwargs, which kvstore-postgres 0.4.3 rejects
        self.docstore = PostgresDocumentStore(PostgresKVStore.from_params(**common, table_name="docstore"))
        self.conn = psycopg.connect(self.pg._dsn(), autocommit=True)

    def teardown(self) -> None:
        """Always remove the container, even if setup failed partway."""
        for closer in ("conn", "vector_store"):
            try:
                getattr(self, closer).close()
            except Exception:  # noqa: BLE001, S110 - best-effort cleanup
                pass
        if hasattr(self, "pg"):
            self.pg.teardown()

    def chunk_counts(self, rids: Sequence[str]) -> dict[str, int]:
        try:
            rows = self.conn.execute(
                "SELECT metadata_->>'doc_id', count(*) FROM data_ragdel WHERE metadata_->>'doc_id' = ANY(%s) GROUP BY 1",
                (list(rids),),
            )
        except Exception:
            return {}
        return {rid: n for rid, n in rows}

    def search(self, vector: list[float], k: int) -> list[str]:
        res = self.vector_store.query(VectorStoreQuery(query_embedding=vector, similarity_top_k=k))
        return [n.metadata.get("doc_id", "") for n in res.nodes or []]

    def flush(self) -> None:
        self.conn.execute("CHECKPOINT")

    def raw_root(self) -> Path:
        self._paths: dict[str, str] = {}
        for rel, layer in _PG_TABLES.items():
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
        stem = rel.split("_")[0].split(".")[0]
        if stem in self._paths:
            return self._paths[stem]
        if stem.endswith("/2619"):
            return "pg_statistic"  # planner statistics: sampled column values (fixed OID)
        return "pg_other_base" if rel.startswith("base/") else "pg_other"

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        tables = "data_ragdel, data_docstore"
        return [
            ("pg_vacuum", lambda: self.conn.execute(f"VACUUM {tables}")),
            ("pg_vacuum_full", lambda: self.conn.execute(f"VACUUM FULL {tables}")),
        ]

    def info(self) -> dict[str, str]:
        return {"sink": self.name, "store": self.pg.store}


class PgLlamaSinkUncompressed(PgLlamaSink):
    """Probe-visibility variant: text and JSON columns stored without TOAST compression so the byte scan sees every row."""

    name = "llamaindex-pgvector-uncompressed"

    def setup(self) -> None:
        super().setup()
        # Both stores create their tables lazily; create them now so the storage setting applies to every row.
        self.vector_store._initialize()
        self.docstore._kvstore._initialize()
        for table, cols in (("data_ragdel", ("text", "metadata_")), ("data_docstore", ("value",))):
            for col in cols:
                self.conn.execute(f"ALTER TABLE {table} ALTER COLUMN {col} SET STORAGE EXTERNAL")

    def info(self) -> dict[str, str]:
        return {"sink": self.name, "store": self.pg.store + "; text, metadata_ and value STORAGE EXTERNAL"}


LLAMA_SINKS: dict[str, type[LlamaSink]] = {
    "memory": MemoryLlamaSink, "pgvector": PgLlamaSink, "pgvector-uncompressed": PgLlamaSinkUncompressed,
}


class LlamaSyncer:
    def __init__(self, config: Config, source: DeltaSource, sink: LlamaSink, state: Path) -> None:
        self.config = config
        self.source = source
        self.sink = sink
        self.state = state
        self._pipeline: IngestionPipeline | None = None

    @property
    def pipeline(self) -> IngestionPipeline:
        """Built on first use, after the sink's stores exist."""
        if self._pipeline is None:
            self._pipeline = IngestionPipeline(
                transformations=[SPLITTER, self.sink.embed_model],
                docstore=self.sink.docstore,
                vector_store=self.sink.vector_store,
                docstore_strategy=DocstoreStrategy(self.config.cleanup),
            )
        return self._pipeline

    def _offset(self) -> int:
        return json.loads(self.state.read_text())["next_version"] if self.state.exists() else 0

    def sync(self) -> str:
        c = self.config
        if c.path == "snapshot":
            nodes = self.pipeline.run(documents=to_li_docs(self.source.rows()))
            return f"pipeline.run({c.cleanup}): {len(nodes)} nodes written"
        start, end = self._offset(), self.source.version()
        if start > end:
            return "no new versions"
        changes = self.source.changes(start, end)
        upserts = [r for r in changes if r["_change_type"] in UPSERT_TYPES]
        deletes = sorted({r["doc_id"] for r in changes if r["_change_type"] == "delete"})
        nodes = self.pipeline.run(documents=to_li_docs(upserts))
        note = f"versions {start}..{end}: {len(upserts)} upserts, {len(deletes)} deletes; {len(nodes)} nodes written"
        if c.handle_deletes:
            for rid in deletes:
                self.sink.vector_store.delete(rid)
                if c.li_delete == "ref_doc":
                    # The pipeline stores whole input Documents without ref-doc info, so this finds nothing to delete
                    # (with the default raise_error=True it raises "not found" although get_document(rid) works).
                    self.sink.docstore.delete_ref_doc(rid, raise_error=False)
                else:
                    self.sink.docstore.delete_document(rid, raise_error=False)
            note += f"; deleted {len(deletes)} docs via vector_store.delete + docstore.delete_{c.li_delete}"
        elif deletes:
            note += "; deletes ignored"
        self.state.write_text(json.dumps({"next_version": end + 1}))
        return note
