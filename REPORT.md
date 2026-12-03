# Where a deleted record survives in a RAG pipeline: results

This report covers the deletion-lineage part of the harness (`ragdel-lineage`). A record is deleted at the source table, the delete is synced into a vector index, and each layer is then checked for copies that remain. All data is synthetic. All runs were local, on one machine, on 2026-12-01 (answer-layer runs on 2026-12-03).

These are existence results from controlled runs, not estimates of how often this happens in real deployments. Much of what is measured is documented behaviour of the tools involved; each section says so where it applies. What the harness adds is a single, repeatable measurement of where copies stay, across layers that are usually looked at separately.

## Setup

**Pipeline**

- Source: a Delta Lake table with change data feed on, written either by delta-rs (copy-on-write deletes) or by Spark with deletion vectors on (merge-on-read deletes).
- Sync: either LangChain `index()` with a SQL record manager (configs C1-C8) or a LlamaIndex `IngestionPipeline` with a docstore (configs L1-L5). Each config is labelled:
  - **control**: a correct way to sync deletes;
  - **documented misuse**: behaviour the library documents;
  - **pitfall**: an easy-to-reach call that doesn't do what it seems to;
  - **fault**: a crash at a bad moment.
- Sink: Postgres with pgvector, with the record manager or docstore in the same database.

**Data and steps**

- Each run uses three classes of synthetic records, with n per class:
  - targets: deleted at the source;
  - keeps: never deleted;
  - absents: never inserted.
- Half of the records are long (about 6.3 KB, split into chunks) and half are short (about 160 bytes). Each target carries a unique canary token and a synthetic `@example.test` email.
- All targets are deleted in one statement, `DELETE ... WHERE user_email IN (...)`. Some log findings below depend on this.
- Order of steps: baseline, source delete, two syncs, then maintenance.
  - delta-rs source: `vacuum(0)`, then log cleanup with zero retention.
  - Spark source: `VACUUM RETAIN 0 HOURS`, `REORG TABLE ... APPLY (PURGE)`, `VACUUM` again, then log cleanup.
  - Sink: `VACUUM`, then `VACUUM FULL`.

**Probes**

- Logical: the current source, Delta time travel, record-manager or docstore keys, vector-store rows, exact-vector search, and semantic search.
- A deleted record is **still found** if it is gone from the current source but still present in any of these: record-manager or docstore keys, vector rows, exact search, or semantic search.
- Byte level: every file under the Delta table and the Postgres data directory is scanned, including decoded parquet. The needles are the content canary, the email, the doc id, the first chunk's vector bytes, and the LangChain record-manager key.
  - Hits are grouped by file type: Delta live, removed, change-data and log files; Postgres heap, TOAST and index files per table; `pg_wal`; and `pg_statistic`, the planner statistics catalog.
  - A file-level hit shows that a value is in that file, not which part of the file holds it.

**Controls**

- Keeps measure probe sensitivity. A probe that sees no keeps is reported as blind rather than clean.
- Absents measure false positives.

**Environment and versions**

- Host: macOS 26.5.1 (arm64) with Docker 29.5.2.
- Postgres: PostgreSQL 17.11 with pgvector 0.8.7, image `pgvector/pgvector:pg17@sha256:7d0a41464797aeb9862dfdc0bbf1526b82cfd324cdd8036df19e3545f4a9ccb8`.
- Python 3.12.4. OpenJDK 17.0.21.1.
- Delta: deltalake 1.7.0; pyspark 4.2.0 with delta-spark 4.4.1.
- LangChain: langchain-core 1.7.7, langchain-classic 1.0.8, langchain-postgres 0.0.19, langchain-text-splitters 1.1.3.
- LlamaIndex: llama-index-core 0.14.25, llama-index-vector-stores-postgres 0.10.0, llama-index-storage-docstore-postgres 0.6.0, llama-index-storage-kvstore-postgres 0.4.3.
- Other: psycopg 3.3.8, pyarrow 26.0.1, fastembed 0.9.1 with BAAI/bge-small-en-v1.5 embeddings.
- SQLAlchemy was 2.1.8 for the n=32 C runs and the Spark runs, and 2.0.58 for the L runs and `T150700Z`, because adding the LlamaIndex Postgres packages downgraded it. `uv.lock` pins 2.0.58, so it reproduces the L runs exactly and the C runs with a different SQLAlchemy.

## Results

### 1. Sync layer, LangChain `index()` (C1-C8)

Runs: n=32, seeds 11, 22 and 33, delta-rs source, uncompressed pgvector sink. The table was identical on all three seeds.

| config | how it syncs | class | deleted records still found after 2 syncs |
|---|---|---|---|
| C1 | snapshot, `cleanup="full"` | control | 0/32 |
| C2 | snapshot, `cleanup="incremental"` | documented misuse | 32/32 |
| C3 | snapshot, `cleanup="scoped_full"` | documented misuse | 32/32 |
| C4 | change feed, delete rows ignored | documented misuse | 32/32 |
| C5 | change feed, deletes applied through record-manager keys | control | 0/32 |
| C6 | C5 with at-most-once offsets, one crash after the offset commit | fault | 32/32 |
| C7 | C5 with at-least-once offsets, one crash between the two deletes | fault | 0/32 |
| C8 | C4 plus a full-snapshot reconciliation after each batch | control | 0/32 |

- **Semantic search.** In the failing configs, semantic search with a natural-language query still returned the deleted records: 32/32 on seeds 11 and 22, and 31/31 on seed 33, where one query had missed its record at baseline.
- **Controls.** Keep sensitivity was 32/32 and absent false positives were 0 on every logical probe.
- **Which results are known.** C2-C4 are documented LangChain behaviour: those cleanup modes only delete sources that are present in the batch. C6 is the standard at-most-once consumer bug. C7 recovers because at-least-once delivery replays the batch after the crash, so the second sync finishes the delete.

### 1b. Answer layer: does an LLM answer still reveal deleted records?

The probes above check retrieval. `scripts/answer_layer_probe.py` adds one more step:
- a local LLM answers one question per record from the top 3 retrieved chunks;
- the question asks for the record's reference code (its canary), which never appears in the question;
- each record is asked about before the delete and again after two syncs.

Setup: model `mlx-community/Qwen2.5-1.5B-Instruct-4bit` at revision `8b403126` (mlx-lm 0.32.2), delta-rs source, in-memory LangChain store, bge-small embeddings, n=16 per class, seeds 11, 22 and 33.

| config | class | targets revealed before the delete | targets revealed after, among those revealed before | keeps revealed after | absents revealed |
|---|---|---|---|---|---|
| C1 | control | 15/16, 16/16, 15/16 | 0/15, 0/16, 0/15 | 16/16 | 0/16 |
| C2 | documented misuse | 15/16, 16/16, 15/16 | 15/15, 16/16, 15/15 | 16/16 | 0/16 |
| C4 | documented misuse | 15/16, 16/16, 15/16 | 15/15, 16/16, 15/15 | 16/16 | 0/16 |
| C5 | control | 15/16, 16/16, 15/16 | 0/15, 0/16, 0/15 | 16/16 | 0/16 |

Per config, the cells list the results for seeds 11, 22 and 33; the keep and absent rates were the same on every seed.

- **When retrieval kept the deleted records** (C2, C4), the model's answer revealed every deleted record it had revealed before the delete.
- **The correct syncs** (C1, C5) revealed none.
- **Controls.** Kept records were revealed 16/16 and never-inserted records 0/16 on every seed, so this probe was sensitive. An absent record's code is in no stored chunk, so the absent check only rules out the model inventing a matching code.
- **One miss at baseline.** One target on each of seeds 11 and 33 wasn't revealed even before the delete. That's why the residue column counts only targets revealed at baseline.

### 2. Sync layer, LlamaIndex `IngestionPipeline` (L1-L5)

Runs: n=32, seeds 11, 22 and 33, uncompressed pgvector sink (PGVectorStore and PostgresDocumentStore). The table was identical on all three seeds.

| config | how it syncs | class | deleted records still found | kept records lost |
|---|---|---|---|---|
| L1 | snapshot, `UPSERTS_AND_DELETE` | control | 0/32 | 0/32 |
| L2 | snapshot, `UPSERTS` | documented misuse | 32/32 | 0/32 |
| L3 | change feed batches through `UPSERTS_AND_DELETE` | documented misuse | blind (everything deleted) | 32/32 |
| L4 | change feed, `vector_store.delete` + `docstore.delete_ref_doc(raise_error=False)` | pitfall | 32/32 (docstore) | 0/32 |
| L5 | change feed, `vector_store.delete` + `docstore.delete_document` | control | 0/32 | 0/32 |

- **L3** follows documented strategy behaviour: `UPSERTS_AND_DELETE` treats each run's input as the full set of documents. A change batch that holds only deletes is empty, so every stored document is removed, keeps included.
- **L4.** The pipeline stores its input documents without ref-doc info, so `delete_ref_doc` finds nothing: by default it raises "not found", and with `raise_error=False` it does nothing. The vectors are deleted, but the docstore row keeps the full text and email through `VACUUM FULL` (32/32). `delete_document` works (L5).
- **Ingestion cache.** This is measured by `scripts/llamaindex_cache_probe.py`, not by the lineage runs. After `vector_store.delete` and `docstore.delete_document`, the pipeline's ingestion cache still held the deleted document's transformed nodes, in 2 of 2 cache entries, with llama-index-core 0.14.25 and in-memory stores (`SimpleVectorStore`, `SimpleDocumentStore`, `MockEmbedding`). Cache keys are hashes of a whole batch's content, so there is no per-document key to delete. To remove the entries without clearing the cache, you would have to scan every entry or recompute the batch hashes.

### 3. Source layer, delta-rs (copy-on-write)

- **Emails in the delete commit.** The delete predicate, including the deleted records' emails, is written to the commit log. In all three n=32 runs, the delete commit (`_delta_log/00000000000000000001.json`) contained all 32 deleted emails. On seeds 11 and 33, one email was also already in the log before the delete, in the version-0 file statistics.
- **When they go.** The emails stayed through `vacuum(retention_hours=0)` and were gone after log cleanup with zero log retention.
- **Change data and time travel.** The change data feed wrote the deleted rows to `_change_data` files. `vacuum(0)` removed those files and the old data files. After that, time travel to the pre-delete version found nothing, so the time-travel probe is reported as blind from then on.

### 4. Source layer, Spark with deletion vectors (merge-on-read)

- **Deleted rows stay in the live data file.** In all three n=32 seeds, all 32 deleted rows were still in the live data file after the DELETE and after `VACUUM RETAIN 0 HOURS`, masked by a `deletion_vector_*.bin` file. Time travel to the pre-delete version returned all 32 after that vacuum. Only `REORG TABLE ... APPLY (PURGE)` followed by `VACUUM` removed them. This matches the documented Delta behaviour for deletion vectors.
- **No change data files.** The change data feed was served from the deletion vectors, so no `_change_data` files were written.
- **Emails in the log.** After log cleanup, the log files still held 26 of 32 deleted emails on seeds 11 and 33, and 25 of 32 on seed 22.
  - Spark stored the `IN (...)` predicate with only its first 25 values (`spark.sql.debug.maxToStringFields`, default 25; the stored text ends in "... 7 more fields"). This was measured for `IN` lists only and is not a bound on what the log keeps.
  - On seeds 11 and 33, one more email was in the log. Since the stored predicate has only 25 values, it came from file statistics; it also appears in `.crc` files written before the delete.
- **Log cleanup goes by file age.** With log retention set to zero, cleanup on the same day left the log files in place. After the log files' modification times were set back by three days, cleanup removed them (`test_spark_log_cleanup_keeps_same_day_logs`). So log entries that hold emails last at least as long as the configured log retention, counted from when they were written.
- **Downstream results** for C1 and C5 were the same as with delta-rs.

### 5. Sink layer, Postgres and pgvector

This is ordinary Postgres behaviour, listed because it is easy to overlook in a deletion review.

- **Dead tuples.** After a correct delete (C1, C5), the deleted chunk rows stay in the table's heap files as dead tuples through plain `VACUUM` (32/32) and are gone after `VACUUM FULL`. The same holds for the LangChain record-manager keys.
  - A key is a UUIDv5 of a SHA-1 over chunk text and metadata, and is also the embedding row's id, so anyone with the original text can recompute it.
- **WAL.** In these short runs `pg_wal` still held every deleted chunk (32/32) after `VACUUM FULL`, in every config, seed and source. On a busy server, WAL segments are recycled after checkpoints, so this shows how long WAL can hold deleted data, not a fixed retention.
- **TOAST compression.** With default column storage, the byte scan found the content canary for only 4 of 8 kept records (run `T150700Z`). That fits the long records' chunk text being compressed by TOAST. Setting the text columns to `STORAGE EXTERNAL` (the `pgvector-uncompressed` sink) raised it to 8/8. The other results in this report use that sink.
- **Planner statistics.** `pg_statistic` stores sampled column values for the query planner.
  - In the n=8 Spark run (T044004Z; listed there as `pg_other_base`, file `base/5/2619`, because this run predates the `pg_statistic` label), control C8 deleted every target correctly from the vector store. `pg_statistic` still held all 8 deleted records' emails and doc ids after `VACUUM FULL` of the tables. (In C2-C4 and C6 those rows were still live, so hits there are not leftovers.)
  - `scripts/pg_statistic_probe.py` (32 deleted and 32 kept ids, run twice with the same numbers):
    - After `ANALYZE`, `pg_stats` listed all 64 values. It still listed the 32 deleted ones after the DELETE and after `VACUUM FULL` of the table.
    - During the next 70 seconds, autovacuum re-analyzed the table, and `pg_stats` stopped listing them.
    - The old rows stayed as bytes in the `pg_statistic` file (32/32, then 30/32 after a manual `ANALYZE`) until `VACUUM FULL pg_statistic`. That needs a superuser or, in PostgreSQL 17, the `MAINTAIN` privilege on that catalog.

## Limits

- **Synthetic data only.** Each probe is a substring or byte match for known needles. A miss means something only where keep sensitivity shows the probe could see that layer.
- **Single machine, local runs.** Spark ran with `local[1]`. Managed Delta runtimes, object storage, backups, replicas, embedding-provider logs and the operating system's own copies are not covered.
- **Small samples.** n=8 to 32 per class over three seeds: these are existence results, not rates.
- **Answer layer.** It used one small local model, an in-memory store and plain prompting. Larger models, reranking, refusals or paraphrasing could change how often a retrieved record is repeated. The keep control is there to catch that. The `pg_statistic` probe ran twice with identical numbers; the cache probe ran once, with in-memory stores.
- **Defaults and settings.** Results depend on library versions and settings. The configs cover common ways of wiring a sync, not every possible one. The log findings depend on deleting by an `IN` list of emails.
- **A packaging workaround.** `PostgresDocumentStore.from_params` (0.6.0) fails against kvstore-postgres 0.4.3, so the harness builds the KV store directly.

## Reproduce

```sh
uv sync --extra spark   # Spark needs JDK 17+; the lineage runs need Docker
for seed in 11 22 33; do
  uv run ragdel-lineage --sink pgvector-uncompressed --embedder bge-small --n 32 --seed $seed                                   # C1-C8, delta-rs
  uv run ragdel-lineage --source spark --sink pgvector-uncompressed --embedder bge-small --n 32 --seed $seed --configs C1,C5     # Spark
  uv run ragdel-lineage --configs L1,L2,L3,L4,L5 --sink pgvector-uncompressed --embedder bge-small --n 32 --seed $seed          # LlamaIndex
done
uv run ragdel-lineage --sink pgvector --embedder bge-small --n 8 --seed 7                                        # compressed sink, C1-C8
uv run ragdel-lineage --source spark --sink pgvector-uncompressed --embedder bge-small --n 8 --seed 7            # Spark, C1-C8
uv run python scripts/pg_statistic_probe.py
uv run python scripts/llamaindex_cache_probe.py
uv sync --extra llm && for seed in 11 22 33; do uv run python scripts/answer_layer_probe.py --n 16 --seed $seed; done   # Apple silicon
RAGDEL_SPARK=1 uv run pytest tests/test_lineage.py
```

Each run writes `runs-lineage/<timestamp>/summary.md` and `results.json`. The cited runs are committed: `summary.md` and a gzipped `results.json` for each lineage run (the uncompressed files are about 9 MB each and are not committed), and `answer_layer.json` for each answer-layer run, which includes each record's outcome and the model's answer. The results above come from these runs (UTC, 2026-12-01):

- delta-rs, C1-C8, n=32: `T053105Z`, `T055207Z`, `T061240Z` (seeds 11, 22, 33).
- delta-rs, C1-C8, compressed sink, n=8, seed 7: `T150700Z`.
- Spark, C1 and C5, n=32: `T063313Z`, `T064409Z`, `T065501Z` (seeds 11, 22, 33).
- Spark, C1-C8, n=8: `T044004Z`. It ran before the record-manager key needle and the `--seed` option were added, so its output has no key results or seed field; the corpus default was already seed 7.
- LlamaIndex, L1-L5, n=32: `T072115Z`, `T073805Z`, `T075443Z` (seeds 11, 22, 33).
- Answer layer (`runs-answer/`), C1, C2, C4, C5, n=16, run on 2026-12-03: `T012829Z`, `T013510Z`, `T014253Z` (seeds 11, 22, 33).
