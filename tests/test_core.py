from pathlib import Path

from ragdel.data import make_corpus
from ragdel.embed import get_embedder, hash_embed, vector_needles
from ragdel.runner import summarize
from ragdel.scan import scan_files


def test_corpus_is_deterministic_and_balanced():
    a, b = make_corpus(n_per_kind=4), make_corpus(n_per_kind=4)
    assert a == b
    assert [r.kind for r in a].count("target") == 4
    assert len({r.canary for r in a}) == len(a)
    assert all(r.canary in r.text for r in a)
    assert any(r.long for r in a) and not all(r.long for r in a)


def test_embedding_is_deterministic_unit_norm():
    v = hash_embed("x")
    assert v == hash_embed("x")
    assert abs(sum(x * x for x in v) - 1.0) < 1e-5


def test_hash_embedder_caches_and_matches_function():
    emb = get_embedder("hash")
    assert emb.embed(["a", "b", "a"]) == [hash_embed("a"), hash_embed("b"), hash_embed("a")]
    assert not emb.semantic


def test_corpus_names_unique_and_unique_text_first():
    corpus = make_corpus(n_per_kind=8)
    assert len({r.query for r in corpus}) == len(corpus)
    assert all(r.text.startswith("Synthetic support transcript") for r in corpus)


def test_scan_reports_files_not_contents(tmp_path: Path):
    vec = hash_embed("y")
    (tmp_path / "a.bin").write_bytes(b"prefix CNRY1 suffix")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(vector_needles(vec)[0])
    found = scan_files(tmp_path, {"t": [b"CNRY1"], "v": vector_needles(vec), "absent": [b"CNRY2"]})
    assert found == {"t": ["a.bin"], "v": ["sub/b.bin"], "absent": []}


def test_summary_marks_probe_blind_records_inconclusive():
    def recs(target_raw: bool, keep_raw: bool) -> dict:
        out = {}
        for kind, raw in (("target", target_raw), ("keep", keep_raw), ("absent", False)):
            out[f"{kind}-00"] = {
                "api": kind != "absent", "search": False, "semantic": None, "history": None,
                "raw_text": raw, "raw_vec": False, "text_files": [], "vec_files": [],
            }
        return out

    result = {
        "adapter": "fake",
        "stages": [
            {"stage": "baseline", "note": "", "records": recs(target_raw=False, keep_raw=False)},
            {"stage": "after_delete", "note": "", "records": recs(target_raw=False, keep_raw=False)},
        ],
    }
    row = summarize([result], 1)["fake"]["after_delete"]
    assert row["raw_text"]["inconclusive"] == 1
    assert row["raw_text"]["residue"] == "0/0"
    assert row["history"] is None
