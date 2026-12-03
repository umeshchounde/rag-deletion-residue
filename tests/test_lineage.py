"""Lineage pipeline logic, run against in-memory LangChain stores and a temporary Delta table (no Docker)."""

from __future__ import annotations

import warnings

import pytest

from ragdel.data import make_corpus
from ragdel.embed import get_embedder
from ragdel.lineage.run import run_config, summarize
from ragdel.lineage.source import DeltaSource
from ragdel.lineage.sync import CONFIGS

warnings.filterwarnings("ignore", message="Using SHA-1")

EXPECTED_FAILURES = {
    "C1": 0, "C2": 4, "C3": 4, "C4": 4, "C5": 0, "C6": 4, "C7": 0, "C8": 0,
    "L1": 0, "L2": 4, "L3": 0, "L4": 4, "L5": 0,
}
# L3 feeds change batches to upserts_and_delete, which deletes every stored doc missing from the batch
EXPECTED_KEEP_LOST = {"L3": 4}


@pytest.mark.parametrize("cid", sorted(CONFIGS))
def test_propagation_matrix(tmp_path, cid):
    res = run_config(CONFIGS[cid], "memory", tmp_path / cid, n=4, k=3, embedder=get_embedder("hash"))
    assert res["error"] is None
    rows = {r["stage"]: r for r in summarize(res)}
    assert rows["baseline"]["propagation_failures"] == 0
    assert rows["after_source_delete"]["propagation_failures"] == 4  # nothing synced yet
    assert rows["after_sync_2"]["propagation_failures"] == EXPECTED_FAILURES[cid]
    assert rows["after_sync_2"]["keep_lost"] == EXPECTED_KEEP_LOST.get(cid, 0)
    if cid in EXPECTED_KEEP_LOST:
        return
    # controls: kept records stay findable everywhere logical
    for probe in ("source_current", "rm_keys", "vs_rows", "vs_exact_search"):
        assert rows["after_sync_2"]["logical"][probe]["keep"] == "4/4"
        assert rows["after_sync_2"]["logical"][probe]["absent_fp"] == 0


def test_llamaindex_pipeline_docstore_ignores_delete_ref_doc(tmp_path):
    """The pipeline stores whole input Documents without ref-doc info: delete_ref_doc is a no-op, delete_document works."""
    from ragdel.lineage.llama import LlamaSyncer, MemoryLlamaSink, to_li_docs

    records = [r for r in make_corpus(n_per_kind=2) if r.kind != "absent"]
    source = DeltaSource(tmp_path / "delta")
    source.seed(records)
    sink = MemoryLlamaSink(tmp_path / "sink", get_embedder("hash"))
    sink.setup()
    LlamaSyncer(CONFIGS["L4"], source, sink, tmp_path / "offset.json").pipeline.run(documents=to_li_docs(source.rows()))
    rid = records[0].rid
    assert sink.docstore.get_document(rid, raise_error=False) is not None
    sink.docstore.delete_ref_doc(rid, raise_error=False)
    assert sink.docstore.get_document(rid, raise_error=False) is not None
    sink.docstore.delete_document(rid, raise_error=False)
    assert sink.docstore.get_document(rid, raise_error=False) is None


def test_pg_sinks_classify_planner_statistics():
    from ragdel.lineage.llama import PgLlamaSink
    from ragdel.lineage.sink import PgSink

    for cls in (PgSink, PgLlamaSink):
        sink = cls.__new__(cls)
        sink._paths = {}
        assert sink.classify("base/5/2619") == "pg_statistic"
        assert sink.classify("base/5/26190") == "pg_other_base"


def test_cdf_reports_deletes_and_log_keeps_predicate(tmp_path):
    records = [r for r in make_corpus(n_per_kind=2) if r.kind != "absent"]
    source = DeltaSource(tmp_path / "delta")
    source.seed(records)
    target = next(r for r in records if r.kind == "target")
    source.delete_subjects([target.email])
    changes = source.changes(1, source.version())
    assert [(c["doc_id"], c["_change_type"]) for c in changes] == [(target.rid, "delete")]
    logs = b"".join(p.read_bytes() for p in (tmp_path / "delta" / "_delta_log").glob("*.json"))
    assert target.email.encode() in logs
    source._vacuum()
    logs = b"".join(p.read_bytes() for p in (tmp_path / "delta" / "_delta_log").glob("*.json"))
    assert target.email.encode() in logs  # vacuum removes data files, not the log
    source._expire_log()
    logs = b"".join(p.read_bytes() for p in (tmp_path / "delta" / "_delta_log").glob("*.json"))
    assert target.email.encode() not in logs


def test_time_travel_probe_reports_blind_after_vacuum(tmp_path):
    res = run_config(CONFIGS["C1"], "memory", tmp_path / "c1", n=4, k=3, embedder=get_embedder("hash"))
    rows = {r["stage"]: r for r in summarize(res)}
    assert rows["after_sync_2"]["logical"]["source_time_travel"]["blind"] is False
    assert rows["after_delta_vacuum_0h"]["logical"]["source_time_travel"]["blind"] is True


def test_classify_delta_side_files():
    src = DeltaSource(__import__("pathlib").Path("/unused"))
    live = {"part-0.parquet"}
    assert src.classify("deletion_vector_ab12.bin", live) == "delta_deletion_vector"
    assert src.classify(".part-0.parquet.crc", live) == "delta_other"
    assert src.classify("_delta_log/00000000000000000001.crc", live) == "delta_log_other"
    assert src.classify("_delta_log/00000000000000000002.checkpoint.parquet", live) == "delta_checkpoint"
    assert src.classify("part-0.parquet", live) == "delta_live_data"
    assert src.classify("part-1.parquet", live) == "delta_removed_data"


@pytest.mark.skipif(
    not __import__("os").environ.get("RAGDEL_SPARK"), reason="slow; needs the spark extra and a JDK (set RAGDEL_SPARK=1)"
)
def test_spark_deletion_vectors_keep_rows_in_live_file_until_purge(tmp_path):
    from ragdel.lineage.spark_source import SparkDeltaSource

    records = [r for r in make_corpus(n_per_kind=2) if r.kind != "absent"]
    source = SparkDeltaSource(tmp_path / "delta")
    source.seed(records)
    target = next(r for r in records if r.kind == "target")
    source.delete_subjects([target.email])
    assert target.rid not in {row["doc_id"] for row in source.rows()}
    assert any(p.name.startswith("deletion_vector_") for p in (tmp_path / "delta").iterdir())

    def live_text() -> str:
        import pyarrow.parquet as pq

        return "".join(str(pq.read_table(tmp_path / "delta" / f).to_pylist()) for f in source.live_files())

    assert target.canary in live_text()  # merge-on-read: the row is masked, not removed
    source._vacuum()
    assert target.canary in live_text()  # VACUUM does not touch live files
    source._purge()
    assert target.canary not in live_text()


def test_index_key_matches_record_manager(tmp_path):
    from ragdel.lineage.sink import MemorySink
    from ragdel.lineage.sync import Syncer, index_key

    records = [r for r in make_corpus(n_per_kind=2) if r.kind != "absent"]
    source = DeltaSource(tmp_path / "delta")
    source.seed(records)
    sink = MemorySink(tmp_path / "sink", get_embedder("hash"))
    sink.setup()
    Syncer(CONFIGS["C1"], source, sink, tmp_path / "offset.json").sync()
    for r in records:
        assert index_key(r) in sink.rm.list_keys(group_ids=[r.rid])


@pytest.mark.skipif(
    not __import__("os").environ.get("RAGDEL_SPARK"), reason="slow; needs the spark extra and a JDK (set RAGDEL_SPARK=1)"
)
def test_spark_log_cleanup_keeps_same_day_logs(tmp_path):
    """Log cleanup goes by file age: today's delete predicate survives zero retention; backdated files are removed."""
    import os
    import time

    from ragdel.lineage.spark_source import SparkDeltaSource

    def email_in_log(root, email):
        return any(email.encode() in p.read_bytes() for p in (root / "_delta_log").rglob("*") if p.is_file())

    for backdate in (False, True):
        root = tmp_path / f"t{backdate}"
        source = SparkDeltaSource(root)
        records = [r for r in make_corpus(n_per_kind=2) if r.kind != "absent"]
        target = next(r for r in records if r.kind == "target")
        source.seed(records)
        source.delete_subjects([target.email])
        source._purge()
        source._vacuum()
        if backdate:
            old = time.time() - 3 * 86400
            for p in (root / "_delta_log").rglob("*"):
                os.utime(p, (old, old))
        source._expire_log()
        assert email_in_log(root, target.email) is (not backdate)
