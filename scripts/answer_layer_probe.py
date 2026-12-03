"""
Answer-layer probe: does a RAG app's *answer* still reveal records deleted at the source?

For each sync config, this seeds a Delta table, indexes it with LangChain index() into an in-memory vector store,
asks a local LLM one question per record (retrieve top-k chunks, answer from them), deletes the targets at the
source, syncs twice, and asks again. A record is "revealed" when the answer contains its unique reference code.

- targets: deleted; a hit after the delete is residue at the answer layer.
- keeps: never deleted; the hit rate is the probe's sensitivity.
- absents: never inserted; a hit is a false positive.

Synthetic data only. Needs the `llm` extra (mlx-lm, Apple silicon) and downloads a small open model on first use.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import warnings
from collections import defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from ragdel.data import make_corpus
from ragdel.embed import get_embedder
from ragdel.lineage.sink import MemorySink
from ragdel.lineage.source import DeltaSource
from ragdel.lineage.sync import CONFIGS, Syncer

warnings.filterwarnings("ignore")

PROMPT = (
    "Answer the question using only the context. If the context does not contain the answer, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer briefly."
)


def question(record) -> str:
    name = record.text.split(" for ", 1)[1].split(" about ", 1)[0]
    topic = record.text.split(" about ", 1)[1].split(".", 1)[0]
    return f"What is the reference code in the support transcript for {name} about {topic}?"


def ask_all(sink: MemorySink, records, generate, k: int) -> dict[str, dict[str, bool]]:
    out = {}
    for r in records:
        q = question(r)
        docs = sink.vs.similarity_search(q, k=k)
        context = "\n---\n".join(d.page_content for d in docs)
        answer = generate(PROMPT.format(context=context, question=q))
        out[r.rid] = {
            "retrieved": any(d.metadata.get("doc_id") == r.rid for d in docs),
            "revealed": r.canary in answer,
            "answer": answer,
        }
    return out


def rates(results: dict[str, dict[str, bool]], records, field: str) -> dict[str, str]:
    by_kind = defaultdict(list)
    for r in records:
        by_kind[r.kind].append(results[r.rid][field])
    return {kind: f"{sum(v)}/{len(v)}" for kind, v in sorted(by_kind.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--configs", default="C1,C2,C4,C5")
    parser.add_argument("--n", type=int, default=16, help="records per class")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--out", type=Path, default=Path("runs-answer"))
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    from mlx_lm import generate, load

    model_path = Path(snapshot_download(args.model))
    model, tokenizer = load(str(model_path))

    def answer(prompt: str) -> str:
        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
        return generate(model, tokenizer, prompt=chat, max_tokens=48, verbose=False)

    embedder = get_embedder("bge-small")
    records = make_corpus(n_per_kind=args.n, seed=args.seed)
    stored = [r for r in records if r.kind != "absent"]
    targets = [r for r in records if r.kind == "target"]
    report = {
        "run_at": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"), "model": args.model,
        "model_revision": model_path.name, "n": args.n, "seed": args.seed,
        "k": args.k, "versions": {p: version(p) for p in ("mlx-lm", "langchain-core", "deltalake", "fastembed")},
        "configs": {},
    }
    for cid in args.configs.split(","):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = DeltaSource(root / "delta")
            sink = MemorySink(root / "sink", embedder)
            sink.setup()
            syncer = Syncer(CONFIGS[cid], source, sink, root / "offset.json")
            source.seed(stored)
            syncer.sync()
            before = ask_all(sink, records, answer, args.k)
            source.delete_subjects([r.email for r in targets])
            syncer.sync()
            syncer.sync()
            after = ask_all(sink, records, answer, args.k)
        baseline_targets = [r.rid for r in targets if before[r.rid]["revealed"]]
        row = {
            "class": CONFIGS[cid].category,
            "before": {"retrieved": rates(before, records, "retrieved"), "revealed": rates(before, records, "revealed")},
            "after": {"retrieved": rates(after, records, "retrieved"), "revealed": rates(after, records, "revealed")},
            # residue among targets the answer revealed before the delete (per-record baseline)
            "targets_revealed_after_among_baseline": f"{sum(after[r]['revealed'] for r in baseline_targets)}/{len(baseline_targets)}",
        }
        # per-record outcomes so the rates above can be recomputed (synthetic data)
        row["records"] = {
            r.rid: {"kind": r.kind, "canary": r.canary, "before": before[r.rid], "after": after[r.rid]} for r in records
        }
        report["configs"][cid] = row
        print(cid, json.dumps({k: v for k, v in row.items() if k != "records"}), flush=True)
    out = args.out / report["run_at"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "answer_layer.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out / 'answer_layer.json'}")


if __name__ == "__main__":
    main()
