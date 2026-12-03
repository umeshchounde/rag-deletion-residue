# rag-deletion-residue

Where do records deleted at the source survive in a RAG pipeline? This repo seeds synthetic records, deletes some of them at a Delta Lake table, syncs the delete through LangChain or LlamaIndex into Postgres/pgvector, and checks every layer for what is left. Findings are in **[REPORT.md](REPORT.md)**. Among them:

- With documented-but-misconfigured syncs (LangChain `incremental`/`scoped_full` cleanup, change-feed consumers that skip deletes, or a crash between the offset commit and the delete), semantic search still returned the deleted records (32/32 on two seeds, 31/31 on the third). In the two misconfigured syncs tested at the answer layer (C2, C4), a local LLM answering from the retrieved chunks still revealed every deleted record it had revealed before the delete.
- With Spark deletion vectors, deleted rows stayed in the live data file and in time travel until `REORG ... APPLY (PURGE)`.
- The Delta commit log kept deleted records' synthetic emails in the delete predicate until log cleanup actually removed the log files. With Spark, same-day log cleanup did not remove them (see REPORT.md).
- In LlamaIndex, `docstore.delete_ref_doc` doesn't remove documents that `IngestionPipeline` stored, and the ingestion cache keeps their text.
- In Postgres, dead tuples, WAL and planner statistics held deleted values after a correct delete.

All data is synthetic (fictional names, `@example.test` emails, random canary tokens). These are existence results from local runs, not rates. Much of it is documented behaviour; see the report for the limits. The cited run outputs are committed under `runs-lineage/` and `runs-answer/`. Licensed under Apache-2.0 (see [LICENSE](LICENSE)); citation details are in [CITATION.cff](CITATION.cff).

The harness package is `ragdel`. Its original per-store mode measures whether records deleted through a vector store's or RAG framework's delete API stay retrievable (through the API, similarity search or version history) or recoverable (from the store's files).

## Method

- Three classes of synthetic records, each with a unique canary token. Half are about 6 KB, to exercise overflow pages, TOAST and blobs:
  - `target`: inserted, then deleted. This is the measured quantity.
  - `keep`: inserted and never deleted. A probe that misses these is blind (false negatives).
  - `absent`: never inserted. A probe that finds these has false positives.
- Probes at each stage (baseline, after delete, after reopen, after each documented maintenance step):
  - get-by-id
  - exact-vector top-k search
  - natural-language top-k search with a question about the record (real embedding model only)
  - version/time-travel read, where the store supports it
  - raw byte scan of the store's files for the canary text and the embedding bytes (several encodings)
- A deleted record counts as clean only if the same probe detected it at baseline. Otherwise it is reported as inconclusive.
- Embedders: `hash` (default; deterministic, no downloads) or `bge-small` (BAAI/bge-small-en-v1.5 via fastembed,
  run locally after a one-time model download to `~/.cache/ragdel-models`).

## Requirements

- [uv](https://docs.astral.sh/uv/) and Python 3.12.
- Docker for the `pgvector`, `pgvector-uncompressed` and `weaviate` adapters, the Postgres lineage sinks and `scripts/pg_statistic_probe.py`.
- JDK 17+ for `--source spark` (`uv sync --extra spark`). On macOS, Homebrew's `openjdk@17` is picked up if `JAVA_HOME` is unset.
- Apple silicon for the answer-layer probe (`uv sync --extra llm`, mlx-lm). It downloads a ~1 GB model on first use.
- Everything else (unit tests, `--sink memory`, the file-based stores) runs without Docker or Java.

## Run

```sh
uv sync
uv run ragdel                          # all adapters (pgvector and weaviate need Docker)
uv run ragdel --stores chroma,lancedb --n 16
uv run ragdel --embedder bge-small     # real embedding model
uv run pytest -q
```

Results go to `runs/<timestamp>/summary.md` and `results.json` (`ragdel`), `runs-lineage/<timestamp>/` (`ragdel-lineage`) and `runs-answer/<timestamp>/` (`scripts/answer_layer_probe.py`). The raw scan reports file names only, never the surrounding bytes.

The Python interpreter matters. SQLite-backed stores leave different residue depending on the build's
`secure_delete` default, and each run records it.

## Adapters

chroma, langchain-chroma, langchain-faiss, llamaindex-default, llamaindex-docstore-delete, qdrant-local,
lancedb, milvus-lite, pgvector (Docker), pgvector-uncompressed (Docker; TOAST compression off so the byte
probe can see long values), weaviate (Docker; its cleanup step is idle time plus a restart, since it
has no user-facing purge call).

## Deletion lineage (`ragdel-lineage`)

Deletes synthetic records at the source and checks whether the delete reaches every downstream AI copy.

- **Pipeline:**
  - Source: a Delta Lake table written with delta-rs, with change data feed on.
  - Sync: LangChain `index()` with a `SQLRecordManager`, then langchain-postgres `PGVector`, with the record manager in the same Postgres 17 + pgvector container.
  - Chunking: records are split into 1,000-character chunks. Source columns, including the record's email, are copied into chunk metadata.
  - `--sink memory` swaps the Postgres sink for in-process LangChain stores, for tests.
- **Configs** (`src/ragdel/lineage/sync.py`):
  - C1: snapshot sync with `cleanup=full` (control).
  - C2, C3: snapshot sync with `incremental` or `scoped_full`. Documented LangChain behaviour: these modes only clean up sources that are present in the batch.
  - C4: a CDF consumer that ignores delete rows (documented misuse).
  - C5: a CDF consumer that applies deletes through record manager keys (control).
  - C6: C5 with at-most-once offsets, plus one crash after the offset commit. This is the textbook consumer bug.
  - C7: C5 with at-least-once offsets, plus one crash between the vector store delete and the record manager delete.
  - C8: C4 plus a full-snapshot reconciliation after each batch.
  - L1-L5 run the same source through a LlamaIndex `IngestionPipeline` with a docstore (`cleanup` is the `DocstoreStrategy`). They need `--configs`, since the default runs C1-C8, and they support `--sink memory` (SimpleVectorStore + SimpleDocumentStore) and `--sink pgvector` (PGVectorStore + PostgresDocumentStore).
    - L1: snapshot sync with `upserts_and_delete` (control).
    - L2: snapshot sync with `upserts` (documented misuse: nothing is ever deleted).
    - L3: CDF batches through `upserts_and_delete`. That strategy deletes every stored doc missing from the batch, so a delete-only batch removes all kept records (reported as `kept records lost`).
    - L4: CDF with deletes through `vector_store.delete` and `docstore.delete_ref_doc`. The pipeline stores whole input documents without ref-doc info, so `delete_ref_doc` finds nothing: by default it raises `ref_doc_id ... not found` although `get_document` returns the document, and with `raise_error=False` (used here, and inside the pipeline) it does nothing. The vectors go but the docstore keeps the full text and email.
    - L5: L4 with `docstore.delete_document` (control).
    - Metadata is excluded from the embedded text so the exact-vector probe matches; LlamaIndex prepends it by default.
- **Stages:**
  1. baseline
  2. after the source delete
  3. after two syncs
  4. after delta-rs `vacuum(0)`
  5. after a checkpoint and log cleanup with zero retention
  6. after Postgres `VACUUM`
  7. after Postgres `VACUUM FULL`
- **Probes:**
  - Logical: current source, Delta time travel, record manager keys, vector store rows, exact-vector search and semantic search (bge-small only).
  - Per layer: byte and decoded-parquet scans for four needles: the content canary, the record's email, the doc_id and the first chunk's vector bytes.
  - Layers: Delta live, removed, change-data, log and checkpoint files; Postgres heap, TOAST and index files for the embedding and record manager tables; `pg_wal`.
  - Each cell shows keep sensitivity. A probe that sees no kept records is reported as `blind`.

```sh
uv run ragdel-lineage --sink pgvector --embedder bge-small   # needs Docker
uv run ragdel-lineage --sink memory --configs C1,C5 --out runs-local   # no Docker; runs-local/ is git-ignored
uv run ragdel-lineage --sink pgvector-uncompressed            # chunk text stored without TOAST compression
uv sync --extra spark && uv run ragdel-lineage --source spark  # Spark + Delta with deletion vectors; needs JDK 17+
```

- **Sources:**
  - `delta-rs` (default): copy-on-write deletes.
  - `spark`: Spark 4.2 + delta-spark 4.4 with deletion vectors and change data feed on.
    - Deletes write a `deletion_vector_*.bin` bitmap, and the original data file stays live.
    - Its maintenance steps are, in order: `VACUUM RETAIN 0 HOURS`; `REORG TABLE ... APPLY (PURGE)`; VACUUM again; a checkpoint with log cleanup.
    - Log cleanup requires lowering `delta.deletedFileRetentionDuration` too, because Delta rejects a log retention below it.
    - Needs JDK 17+. If `JAVA_HOME` is unset, Homebrew's keg-only `openjdk@17` is used when present; otherwise Spark finds Java on `PATH`.
- **Sinks:**
  - `pgvector-uncompressed` sets `document` to `STORAGE EXTERNAL`, so the byte scan can see content in every chunk. For L1-L5 it sets `text`, `metadata_` (LlamaIndex keeps a node copy there) and the docstore `value` to `STORAGE EXTERNAL`.
  - The default `pgvector` sink compresses long chunks, which hides their content canary.

**More probes and tests:**
- Record-manager key needle: each record's LangChain `index()` key (UUIDv5 of a SHA-1 over chunk text and metadata) is recomputed and scanned for, since it is also the embedding row id.
- `scripts/answer_layer_probe.py` (Apple silicon): asks a local LLM about each record before and after the delete, answering from the top 3 retrieved chunks. `uv sync --extra llm && uv run python scripts/answer_layer_probe.py --seed 11`.
- `scripts/llamaindex_cache_probe.py`: checks whether a LlamaIndex ingestion cache keeps a document after it is deleted from the vector store and docstore.
- `scripts/pg_statistic_probe.py` (Docker): checks whether deleted values stay in Postgres planner statistics after DELETE and VACUUM FULL, and on disk after ANALYZE.
- Spark tests are slow and skipped by default: `RAGDEL_SPARK=1 uv run pytest tests/test_lineage.py` runs the deletion-vector test and `test_spark_log_cleanup_keeps_same_day_logs`.

**Scope limits:**
- delta-rs deletes are copy-on-write. The `spark` source covers deletion vectors, run locally with `local[1]`; Databricks runtimes are not covered.
- WAL and dead-tuple residue is ordinary Postgres behaviour. Backups, archives and replicas are not modelled.
- n=8 to 32 per class over a few seeds: these are existence results, not prevalence estimates.
- In our runs Spark stored an `IN (...)` delete predicate in the commit log with only the first 25 values (`spark.sql.debug.maxToStringFields`), and 25 or 26 of 32 deleted emails were in the log files depending on the seed (see REPORT.md). This was measured for `IN` lists only and is not a bound on what the log keeps.
- With the default `pgvector` sink, the content canary is visible only in uncompressed chunks; use `pgvector-uncompressed` (see the keep column).
