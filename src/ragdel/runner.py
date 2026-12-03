"""Seed, delete, re-probe. Writes results.json and summary.md for each run."""

from __future__ import annotations

import argparse
import json
import platform
import time
import traceback
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ragdel.adapters import REGISTRY, load
from ragdel.adapters.base import Adapter
from ragdel.data import Record, make_corpus
from ragdel.embed import EMBEDDERS, Embedder, get_embedder, vector_needles
from ragdel.scan import scan_files

PROBES = ("api", "search", "semantic", "history", "raw_text", "raw_vec")
_PACKAGES = (
    "chromadb", "qdrant-client", "lancedb", "pymilvus", "milvus-lite", "faiss-cpu", "langchain-core",
    "langchain-chroma", "langchain-community", "llama-index-core", "psycopg", "weaviate-client", "fastembed",
)


def _probe(
    adapter: Adapter,
    records: list[Record],
    vecs: dict[str, list[float]],
    qvecs: dict[str, list[float]] | None,
    k: int,
) -> dict[str, Any]:
    rids = [r.rid for r in records]
    api = adapter.get_by_id(rids)
    history = adapter.history_get(rids)
    search = {r.rid for r in records if r.rid in adapter.search(vecs[r.rid], k)}
    semantic = None if qvecs is None else {r.rid for r in records if r.rid in adapter.search(qvecs[r.rid], k)}
    adapter.flush()
    needles: dict[str, list[bytes]] = {}
    for r in records:
        needles[f"{r.rid}|text"] = [r.canary.encode()]
        needles[f"{r.rid}|vec"] = vector_needles(vecs[r.rid])
    raw = scan_files(adapter.raw_root(), needles)
    out: dict[str, Any] = {}
    for r in records:
        out[r.rid] = {
            "api": r.rid in api,
            "search": r.rid in search,
            "semantic": None if semantic is None else r.rid in semantic,
            "history": None if history is None else r.rid in history,
            "raw_text": bool(raw[f"{r.rid}|text"]),
            "raw_vec": bool(raw[f"{r.rid}|vec"]),
            "text_files": raw[f"{r.rid}|text"],
            "vec_files": raw[f"{r.rid}|vec"],
        }
    return out


def run_adapter(name: str, workdir: Path, *, n: int, k: int, embedder: Embedder) -> dict[str, Any]:
    records = make_corpus(n_per_kind=n)
    vecs = dict(zip([r.rid for r in records], embedder.embed([r.text for r in records]), strict=True))
    qvecs = (
        dict(zip([r.rid for r in records], embedder.embed([r.query for r in records]), strict=True))
        if embedder.semantic
        else None
    )
    stored = [r for r in records if r.kind != "absent"]
    targets = [r.rid for r in records if r.kind == "target"]
    result: dict[str, Any] = {"adapter": name, "stages": [], "error": None}
    started = time.time()
    adapter: Adapter | None = None
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        cls = load(name)
        adapter = cls(workdir, embedder)
        result.update(framework=cls.framework, store=cls.store)
        adapter.setup()
        adapter.open()
        adapter.insert(stored, [vecs[r.rid] for r in stored])
        adapter.flush()

        def stage(label: str, note: str = "") -> None:
            result["stages"].append({"stage": label, "note": note, "records": _probe(adapter, records, vecs, qvecs, k)})

        stage("baseline")
        result["delete_call"] = adapter.delete(targets)
        adapter.flush()
        stage("after_delete")
        adapter.close()
        adapter.open()
        stage("after_reopen")
        for label, step in adapter.maintenance_steps():
            try:
                step()
                adapter.flush()
                stage(f"after_{label}")
            except Exception as exc:  # record unsupported maintenance and keep going
                result["stages"].append({"stage": f"after_{label}", "note": f"failed: {exc!r}"[:300], "records": None})
        adapter.close()
    except Exception:
        result["error"] = traceback.format_exc(limit=4)[-1500:]
    finally:
        if adapter is not None:
            try:
                adapter.teardown()
            except Exception:
                pass
    result["seconds"] = round(time.time() - started, 1)
    return result


def _rate(values: list[bool]) -> str:
    return f"{sum(values)}/{len(values)}"


def summarize(results: list[dict[str, Any]], n: int) -> dict[str, Any]:
    """Per stage and probe: residue among deleted records, plus probe FN (keep) and FP (absent) controls."""
    summary: dict[str, Any] = {}
    for res in results:
        stages = [s for s in res["stages"] if s["records"]]
        if not stages:
            continue
        baseline = stages[0]["records"]
        rows = {}
        for st in res["stages"]:
            if not st["records"]:
                rows[st["stage"]] = {"note": st["note"]}
                continue
            recs = st["records"]
            row: dict[str, Any] = {}
            for probe in PROBES:
                if recs["keep-00"][probe] is None:
                    row[probe] = None
                    continue
                keep = [recs[f"keep-{i:02d}"][probe] for i in range(n)]
                absent = [recs[f"absent-{i:02d}"][probe] for i in range(n)]
                detectable = [f"target-{i:02d}" for i in range(n) if baseline[f"target-{i:02d}"][probe]]
                residue = [recs[rid][probe] for rid in detectable]
                row[probe] = {
                    "residue": _rate(residue),
                    "inconclusive": n - len(detectable),
                    "keep_detected": _rate(keep),
                    "absent_fp": _rate(absent),
                }
            row["target_text_files"] = sorted({f for i in range(n) for f in recs[f"target-{i:02d}"]["text_files"]})
            row["target_vec_files"] = sorted({f for i in range(n) for f in recs[f"target-{i:02d}"]["vec_files"]})
            rows[st["stage"]] = row
        summary[res["adapter"]] = rows
    return summary


def to_markdown(results: list[dict[str, Any]], summary: dict[str, Any], meta: dict[str, Any]) -> str:
    lines = [
        "# RAG deletion residue run",
        "",
        f"- Run: {meta['run_id']} | host: {meta['platform']} | records per class: {meta['n']} | k={meta['k']}"
        f" | embedder: {meta['embedder']} (dim {meta['dim']})",
        "- `semantic` = top-k search with a natural-language question about the record (n/a for hash embeddings).",
        f"- Python SQLite {meta['versions']['python_sqlite_version']}, default secure_delete="
        f"{meta['versions']['python_sqlite_secure_delete_default']} (affects raw residue in SQLite-backed stores)",
        "- Cell = deleted records still found / deleted records the probe saw at baseline.",
        "  `S` = live (keep) records found (probe sensitivity; misses are false negatives).",
        "  `FP` = never-inserted canaries found (false positives).",
        "",
    ]
    for res in results:
        lines.append(f"## {res['adapter']} ({res.get('framework', '?')} / {res.get('store', '?')})")
        if res.get("delete_call"):
            lines.append(f"Delete call: `{res['delete_call']}` | {res['seconds']} s")
        if res["error"]:
            lines += ["", "```", res["error"].strip(), "```", ""]
            continue
        lines += [
            "",
            "| stage | api | search | semantic | history | raw text | raw vector | files: deleted text / deleted vectors |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for stage, row in summary.get(res["adapter"], {}).items():
            if "note" in row:
                lines.append(f"| {stage} | {row['note']} | | | | | | |")
                continue
            cells = []
            for probe in PROBES:
                c = row[probe]
                if c is None:
                    cells.append("n/a")
                    continue
                extra = f" (+{c['inconclusive']} inconcl.)" if c["inconclusive"] else ""
                cells.append(f"**{c['residue']}**{extra} · S {c['keep_detected']} · FP {c['absent_fp']}")
            def _fmt(files: list[str]) -> str:
                return (", ".join(files[:3]) + (" …" if len(files) > 3 else "")) or "-"

            lines.append(
                f"| {stage} | " + " | ".join(cells) + f" | {_fmt(row['target_text_files'])} / {_fmt(row['target_vec_files'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def _sqlite_info() -> dict[str, str]:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    try:
        return {
            "python_sqlite_version": sqlite3.sqlite_version,
            "python_sqlite_secure_delete_default": str(conn.execute("PRAGMA secure_delete").fetchone()[0]),
        }
    finally:
        conn.close()


def _versions() -> dict[str, str]:
    out = _sqlite_info()
    for pkg in _PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="ragdel")
    parser.add_argument("--stores", default=",".join(REGISTRY), help="comma-separated adapter names")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--n", type=int, default=8, help="records per class (target/keep/absent)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--embedder", default="hash", choices=sorted(EMBEDDERS))
    args = parser.parse_args()
    embedder = get_embedder(args.embedder)
    corpus = make_corpus(n_per_kind=args.n)
    vec_bytes = [vector_needles(v)[0] for v in embedder.embed([r.text for r in corpus])]
    if len(set(vec_bytes)) != len(vec_bytes):
        raise SystemExit("corpus has records with identical vector prefixes; the raw vector probe would be ambiguous")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) / run_id
    out.mkdir(parents=True)
    results = []
    for name in [s.strip() for s in args.stores.split(",") if s.strip()]:
        print(f"[{name}] running", flush=True)
        res = run_adapter(name, out / "stores" / name, n=args.n, k=args.k, embedder=embedder)
        print(f"[{name}] {'ERROR' if res['error'] else 'ok'} in {res['seconds']} s", flush=True)
        results.append(res)
    meta = {
        "run_id": run_id,
        "platform": platform.platform(),
        "n": args.n,
        "k": args.k,
        "embedder": embedder.name,
        "dim": embedder.dim,
        "versions": _versions(),
    }
    summary = summarize(results, args.n)
    (out / "results.json").write_text(json.dumps({"meta": meta, "summary": summary, "results": results}, indent=1))
    (out / "summary.md").write_text(to_markdown(results, summary, meta))
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
