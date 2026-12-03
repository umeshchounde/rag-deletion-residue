"""
Deletion lineage: delete a person's records at the Delta source, sync, and probe every downstream layer.

Writes runs-lineage/<timestamp>/results.json and summary.md. Synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
import traceback
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ragdel.data import Record, make_corpus
from ragdel.embed import EMBEDDERS, Embedder, get_embedder, vector_needles
from ragdel.lineage.sink import SINKS, Sink
from ragdel.lineage.source import DeltaSource
from ragdel.lineage.sync import (
    CONFIGS,
    LANGCHAIN_CONFIGS,
    SPLITTER,
    Config,
    Syncer,
    index_key,
)
from ragdel.scan import scan_files

LOGICAL = ("source_current", "source_time_travel", "rm_keys", "vs_rows", "vs_exact_search", "vs_semantic")
# canary token in the first chunk, the record's synthetic email, source doc_id (an indirect link), first-chunk vector bytes,
# and the first chunk's LangChain index key (a deterministic hash of chunk text plus metadata)
WHAT = ("content", "subject", "doc_id", "vector", "index_key")
_PACKAGES = ("deltalake", "pyspark", "delta-spark", "langchain-core", "langchain-classic", "langchain-postgres", "langchain-text-splitters",
             "psycopg", "sqlalchemy", "pyarrow", "fastembed", "llama-index-core", "llama-index-vector-stores-postgres",
             "llama-index-storage-docstore-postgres", "llama-index-storage-kvstore-postgres")


def _decoded_parquet(root: Path, needles: dict[str, str]) -> dict[str, list[str]]:
    """Read every parquet file directly (ignoring the Delta log) and look for needles in the decoded values."""
    found: dict[str, list[str]] = {key: [] for key in needles}
    for path in sorted(root.rglob("*.parquet")):
        try:
            text = str(pq.read_table(path).to_pylist())
        except Exception:
            continue
        rel = str(path.relative_to(root))
        for key, needle in needles.items():
            if needle in text:
                found[key].append(rel)
    return found


def probe(
    source: DeltaSource, sink: Sink, records: list[Record], vecs: dict[str, list[float]],
    qvecs: dict[str, list[float]] | None, k: int, keys: dict[str, str] | None = None,
) -> dict[str, Any]:
    rids = [r.rid for r in records]
    current = {row["doc_id"] for row in source.rows()}
    travel = source.time_travel_ids(0)
    rm = sink.rm_groups(rids)
    counts = sink.chunk_counts(rids)
    search = {r.rid for r in records if r.rid in sink.search(vecs[r.rid], k)}
    semantic = None if qvecs is None else {r.rid for r in records if r.rid in sink.search(qvecs[r.rid], k)}

    needles = (
        {f"{r.rid}|content": r.canary for r in records}
        | {f"{r.rid}|subject": r.email for r in records}
        | {f"{r.rid}|doc_id": f'"{r.rid}"' for r in records}
    )
    byte_needles = {key: [value.encode()] for key, value in needles.items()}
    # doc_id also appears unquoted in parquet and heap pages
    for r in records:
        byte_needles[f"{r.rid}|doc_id"].append(r.rid.encode())
        byte_needles[f"{r.rid}|vector"] = vector_needles(vecs[r.rid])
        byte_needles[f"{r.rid}|index_key"] = [(keys or {}).get(r.rid, "\x00unset\x00").encode()]
    needles = {k: v.strip('"') for k, v in needles.items()}
    live = source.live_files()
    layer_hits: dict[str, dict[str, list[str]]] = {key: {} for key in byte_needles}

    def add(hits: dict[str, list[str]], classify) -> None:
        for key, files in hits.items():
            for rel in files:
                layer_hits[key].setdefault(classify(rel), [])
                if rel not in layer_hits[key][classify(rel)]:
                    layer_hits[key][classify(rel)].append(rel)

    add(scan_files(source.root, byte_needles), lambda rel: source.classify(rel, live))
    add(_decoded_parquet(source.root, needles), lambda rel: source.classify(rel, live))
    sink.flush()
    raw = sink.raw_root()
    if raw is not None:
        add(scan_files(raw, byte_needles), sink.classify)

    out: dict[str, Any] = {}
    for r in records:
        out[r.rid] = {
            "source_current": r.rid in current,
            "source_time_travel": r.rid in travel,
            "rm_keys": r.rid in rm,
            "vs_rows": counts.get(r.rid, 0) > 0,
            "vs_chunks": counts.get(r.rid, 0),
            "vs_exact_search": r.rid in search,
            "vs_semantic": None if semantic is None else r.rid in semantic,
            "layers": {what: layer_hits[f"{r.rid}|{what}"] for what in WHAT},
        }
    return out


def make_source(name: str, root: Path) -> DeltaSource:
    if name == "spark":
        from ragdel.lineage.spark_source import SparkDeltaSource

        return SparkDeltaSource(root)
    return DeltaSource(root)


def run_config(
    config: Config, sink_name: str, workdir: Path, *, n: int, k: int, embedder: Embedder, source_name: str = "delta-rs",
    seed: int = 7,
) -> dict[str, Any]:
    records = make_corpus(n_per_kind=n, seed=seed)
    stored = [r for r in records if r.kind != "absent"]
    targets = [r for r in records if r.kind == "target"]
    if config.framework == "llamaindex":
        from ragdel.lineage.llama import LLAMA_SINKS, LlamaSyncer
        from ragdel.lineage.llama import SPLITTER as LI_SPLITTER

        sinks, syncer_cls, split = LLAMA_SINKS, LlamaSyncer, LI_SPLITTER.split_text
        keys = None  # the docstore keys by doc_id, which the doc_id needle already covers
    else:
        sinks, syncer_cls, split = SINKS, Syncer, SPLITTER.split_text
        keys = {r.rid: index_key(r) for r in records}
    first_chunk = {r.rid: split(r.text)[0] for r in records}
    vecs = dict(zip(first_chunk, embedder.embed(list(first_chunk.values())), strict=True))
    qvecs = (
        dict(zip([r.rid for r in records], embedder.embed([r.query for r in records]), strict=True))
        if embedder.semantic
        else None
    )
    result: dict[str, Any] = {"config": config.id, "category": config.category, "description": config.description,
                              "framework": config.framework, "sink": sink_name, "source_engine": source_name,
                              "stages": [], "error": None}
    started = time.time()
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    source = make_source(source_name, workdir / "delta")
    if sink_name not in sinks:
        result["error"] = f"sink {sink_name!r} not available for {config.framework}; choose from {sorted(sinks)}"
        return result
    sink = sinks[sink_name](workdir / "sink", embedder)
    syncer = syncer_cls(config, source, sink, workdir / "consumer_offset.json")

    def stage(label: str, note: str = "") -> None:
        result["stages"].append({"stage": label, "note": note, "records": probe(source, sink, records, vecs, qvecs, k, keys)})

    try:
        sink.setup()
        source.seed(stored)
        result["source"] = source.info()
        result["sink_info"] = sink.info()
        stage("baseline", syncer.sync())
        stage("after_source_delete", source.delete_subjects([r.email for r in targets]))
        stage("after_sync_1", syncer.sync())
        stage("after_sync_2", syncer.sync())
        for label, step in source.maintenance_steps() + sink.maintenance_steps():
            try:
                step()
                stage(f"after_{label}")
            except Exception as exc:
                result["stages"].append({"stage": f"after_{label}", "note": f"failed: {exc!r}"[:300], "records": None})
    except Exception:
        result["error"] = traceback.format_exc()[-2000:]
    finally:
        try:
            sink.teardown()
        except Exception:
            pass
    result["seconds"] = round(time.time() - started, 1)
    return result


def _cell(c: dict[str, Any]) -> str:
    out = c["residue"]
    out += f"+{c['new']}" if c["new"] else ""
    out += f"~{c['moved']}" if c["moved"] else ""
    out += f" k{c['keep']}"
    out += f" fp{c['absent_fp']}" if c["absent_fp"] else ""
    return out


def _frac(hit: int, total: int) -> str:
    return f"{hit}/{total}" if total else "-"


def summarize(result: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Per stage: residue among targets that the probe detected at baseline, keep sensitivity and absent false positives.

    A propagation failure is a target gone from the current source version but still found by the record manager,
    the vector store API or vector search.
    """
    stages = [s for s in result["stages"] if s["records"]]
    if not stages:
        return []
    base = stages[0]["records"]
    rows = []
    for st in result["stages"]:
        if not st["records"]:
            rows.append({"stage": st["stage"], "note": st["note"]})
            continue
        recs = st["records"]
        row: dict[str, Any] = {"stage": st["stage"], "note": st["note"], "logical": {}, "layers": {}}
        for p in LOGICAL:
            if base[next(iter(base))][p] is None:
                row["logical"][p] = None
                continue
            tgt = [rid for rid in recs if rid.startswith("target") and base[rid][p]]
            keep = [rid for rid in recs if rid.startswith("keep")]
            absent = [rid for rid in recs if rid.startswith("absent")]
            keep_hits = sum(bool(recs[r][p]) for r in keep)
            row["logical"][p] = {
                "residue": _frac(sum(bool(recs[r][p]) for r in tgt), len(tgt)),
                "keep": _frac(keep_hits, len(keep)),
                "absent_fp": sum(bool(recs[r][p]) for r in absent),
                "blind": bool(keep) and keep_hits == 0,  # probe no longer sees anything; residue unknown
            }
        layers = sorted({layer for rec in [*recs.values(), *base.values()] for w in WHAT for layer in rec["layers"][w]})
        for layer in layers:
            row["layers"][layer] = {}
            for w in WHAT:
                tgt = [rid for rid in recs if rid.startswith("target") and layer in base[rid]["layers"][w]]
                keep = [rid for rid in recs if rid.startswith("keep")]
                absent = [rid for rid in recs if rid.startswith("absent")]
                later = [r for r in recs if r.startswith("target") and r not in tgt and layer in recs[r]["layers"][w]]
                base_files = {r: {f for fs in base[r]["layers"][w].values() for f in fs} for r in later}
                fresh = [r for r in later if set(recs[r]["layers"][w][layer]) - base_files[r]]
                row["layers"][layer][w] = {
                    "residue": _frac(sum(layer in recs[r]["layers"][w] for r in tgt), len(tgt)),
                    "moved": len(later) - len(fresh),  # same file as at baseline, now classified differently
                    "new": len(fresh),  # a file written after baseline (delete predicate, change data, rewrite)
                    "keep": _frac(sum(layer in recs[r]["layers"][w] for r in keep), len(keep)),
                    "absent_fp": sum(layer in recs[r]["layers"][w] for r in absent),
                }
        # kept records whose stored chunks were lost (over-deletion), among those stored at baseline
        row["keep_lost"] = sum(
            1 for rid, rec in recs.items() if rid.startswith("keep") and base[rid]["vs_rows"] and not rec["vs_rows"]
        )
        row["propagation_failures"] = sum(
            1 for rid, rec in recs.items()
            if rid.startswith("target") and not rec["source_current"]
            and (rec["rm_keys"] or rec["vs_rows"] or rec["vs_exact_search"] or rec["vs_semantic"])
        )
        rows.append(row)
    return rows


def to_markdown(results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# Deletion lineage: Delta source -> LangChain index() or LlamaIndex IngestionPipeline -> vector store",
        "",
        f"Source engine: {results[0].get('source', {}).get('engine', meta['source'])}" if results else "",
        "",
        f"Run {meta['run_at']} | source {meta['source']} | sink {meta['sink']} | embedder {meta['embedder']} | n per kind {meta['n']} | seed {meta.get('seed', 7)} | k {meta['k']}",
        f"Python {meta['python']} | {', '.join(f'{p} {v}' for p, v in meta['versions'].items())}",
        "",
        "Synthetic data only. Each target is deleted at the source by its subject's email, then synced.",
        "Residue = targets still found / targets the probe found at baseline. `keep` = probe sensitivity on records "
        "that were never deleted; `fp` = hits on records never inserted. Content is the canary token, subject is the subject's email. "
        "`+N` counts targets that appear "
        "in a layer in a file written after baseline (delete predicates, change-data files); `~N` counts targets whose "
        "baseline file was only reclassified (for example, a data file removed from the Delta snapshot but still on disk). "
        "`k` is keep sensitivity in that layer. `blind` means the probe found no kept records either, so residue is unknown. "
        "Layer cells read `content | subject | doc_id | vector | index_key`. C2-C4 are documented misuse (LangChain cleanup modes "
        "only delete sources present in the batch); C6 is the textbook at-most-once consumer bug. "
        "For LlamaIndex configs (L*) `rm_keys` is the pipeline docstore; `kept records lost` counts over-deletion.",
        "",
        "## Propagation matrix",
        "",
        "| config | class | sync path | after sync 2: failures | kept records lost | vector store chunks left | layers with target residue after all maintenance |",
        "|---|---|---|---|---|---|---|",
    ]
    for res in results:
        rows = [r for r in res["summary"] if "logical" in r]
        s2 = next((r for r in rows if r["stage"] == "after_sync_2"), None)
        last = rows[-1] if rows else None
        if s2 is None or last is None:
            lines.append(f"| {res['config']} | {res['category']} | {res['description']} | error | | | |")
            continue
        recs = next(s for s in res["stages"] if s["stage"] == "after_sync_2")["records"]
        chunks = sum(v["vs_chunks"] for rid, v in recs.items() if rid.startswith("target"))
        resid = [
            layer for layer, cells in last["layers"].items()
            if any(not c["residue"].startswith("0/") and c["residue"] != "-" or c["new"] or c["moved"] for c in cells.values())
        ]
        n_t = sum(1 for rid in recs if rid.startswith("target"))
        lines.append(
            f"| {res['config']} | {res['category']} | {res['description']} | {s2['propagation_failures']}/{n_t} | "
            f"{s2['keep_lost']}/{sum(1 for rid in recs if rid.startswith('keep'))} | {chunks} | "
            f"{', '.join(resid) or 'none'} |"
        )
    for res in results:
        lines += ["", f"## {res['config']}: {res['description']}", ""]
        if res.get("error"):
            lines += ["```", res["error"], "```"]
        lines += ["| stage | " + " | ".join(LOGICAL) + " | propagation failures | note |",
                  "|---" * (len(LOGICAL) + 3) + "|"]
        for row in res["summary"]:
            if "logical" not in row:
                lines.append(f"| {row['stage']} | " + " | " * len(LOGICAL) + f" | {row['note']} |")
                continue
            cells = []
            for p in LOGICAL:
                c = row["logical"][p]
                cells.append("n/a" if c is None else ("blind" if c["blind"] else f"{c['residue']} (keep {c['keep']}, fp {c['absent_fp']})"))
            lines.append(f"| {row['stage']} | " + " | ".join(cells) + f" | {row['propagation_failures']} | {row['note'][:160]} |")
        layers = sorted({layer for row in res["summary"] if "layers" in row for layer in row["layers"]})
        if layers:
            lines += ["", "| stage | " + " | ".join(layers) + " |", "|---" * (len(layers) + 1) + "|"]
            for row in res["summary"]:
                if "layers" not in row:
                    continue
                cells = []
                for layer in layers:
                    c = row["layers"].get(layer)
                    if c is None:
                        cells.append("")
                        continue
                    cells.append(" \\| ".join(_cell(c[w]) for w in WHAT))
                lines.append(f"| {row['stage']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _versions() -> dict[str, str]:
    out = {}
    for p in _PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", default=",".join(LANGCHAIN_CONFIGS), help=f"comma list of {sorted(CONFIGS)}")
    parser.add_argument("--sink", default="pgvector", choices=sorted(SINKS),
                        help="LlamaIndex configs (L*) support memory, pgvector and pgvector-uncompressed")
    parser.add_argument("--source", default="delta-rs", choices=["delta-rs", "spark"])
    parser.add_argument("--embedder", default="hash", choices=sorted(EMBEDDERS))
    parser.add_argument("--n", type=int, default=8, help="records per class (max 40)")
    parser.add_argument("--seed", type=int, default=7, help="synthetic corpus seed")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("runs-lineage"))
    args = parser.parse_args()

    embedder = get_embedder(args.embedder)
    run_at = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / run_at
    results = []
    for cid in args.configs.split(","):
        print(f"[{cid}] running", flush=True)
        res = run_config(
            CONFIGS[cid], args.sink, out / "work" / cid, n=args.n, k=args.k, embedder=embedder, source_name=args.source,
            seed=args.seed,
        )
        res["summary"] = summarize(res)
        print(f"[{cid}] done in {res['seconds']}s" + (" with ERROR" if res["error"] else ""), flush=True)
        results.append(res)
    meta = {"run_at": run_at, "source": args.source, "sink": args.sink, "embedder": args.embedder, "n": args.n, "seed": args.seed, "k": args.k,
            "python": platform.python_version(), "versions": _versions()}
    (out / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    (out / "summary.md").write_text(to_markdown(results, meta))
    shutil.rmtree(out / "work", ignore_errors=True)
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
