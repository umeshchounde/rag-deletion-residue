"""Ways a downstream index is kept in sync with the Delta source (LangChain C1-C8, LlamaIndex L1-L5)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.indexing import index
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragdel.lineage.sink import Sink
from ragdel.lineage.source import DeltaSource

SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
UPSERT_TYPES = ("insert", "update_postimage")


def to_docs(rows: list[dict[str, Any]]) -> list[Document]:
    """Source rows to chunks. Columns go to metadata the way many loaders copy them."""
    docs = [
        Document(page_content=r["body"], metadata={"doc_id": r["doc_id"], "kind": r["kind"], "user_email": r["user_email"]})
        for r in rows
    ]
    return SPLITTER.split_documents(docs)


def index_key(record) -> str:
    """The record-manager key LangChain index() assigns to a record's first chunk (default sha1 key encoder)."""
    from langchain_core.indexing.api import _get_document_with_hash

    row = {"doc_id": record.rid, "kind": record.kind, "user_email": record.email, "body": record.text}
    return _get_document_with_hash(to_docs([row])[0], key_encoder="sha1").id


@dataclass(frozen=True)
class Config:
    id: str
    path: str  # "snapshot" or "cdf"
    cleanup: str  # LangChain index() cleanup mode
    category: str  # "control", "documented misuse" or "fault"
    handle_deletes: bool = False
    offset_before_work: bool = False  # at-most-once: commit the offset, then apply changes
    crash_once: str = ""  # "after_offset_commit" or "mid_delete"
    reconcile_full: bool = False  # after each CDF batch, re-index the current snapshot with cleanup=full
    description: str = ""
    framework: str = "langchain"  # "langchain" (index() + record manager) or "llamaindex" (IngestionPipeline)
    li_delete: str = ""  # LlamaIndex CDF deletes: "ref_doc" (docstore.delete_ref_doc) or "document" (delete_document)


CONFIGS: dict[str, Config] = {
    c.id: c
    for c in (
        Config("C1", "snapshot", "full", "control", description="re-read the current table each sync; cleanup=full"),
        Config("C2", "snapshot", "incremental", "documented misuse",
               description="re-read the current table each sync; cleanup=incremental"),
        Config("C3", "snapshot", "scoped_full", "documented misuse",
               description="re-read the current table each sync; cleanup=scoped_full"),
        Config("C4", "cdf", "incremental", "documented misuse",
               description="change data feed; consumer applies inserts and updates only"),
        Config("C5", "cdf", "incremental", "control", handle_deletes=True,
               description="change data feed; consumer also applies deletes via record manager keys"),
        Config("C6", "cdf", "incremental", "fault", handle_deletes=True, offset_before_work=True,
               crash_once="after_offset_commit",
               description="C5 with at-most-once offsets; one crash after the offset commit, before the deletes"),
        Config("C7", "cdf", "incremental", "fault", handle_deletes=True, crash_once="mid_delete",
               description="C5 with at-least-once offsets; one crash between vector store delete and record manager delete"),
        Config("C8", "cdf", "incremental", "control", reconcile_full=True,
               description="C4 plus a full-snapshot reconciliation (cleanup=full) after each batch"),
        # LlamaIndex IngestionPipeline; `cleanup` is the DocstoreStrategy value
        Config("L1", "snapshot", "upserts_and_delete", "control", framework="llamaindex",
               description="LlamaIndex: re-read the current table each sync; docstore strategy upserts_and_delete"),
        Config("L2", "snapshot", "upserts", "documented misuse", framework="llamaindex",
               description="LlamaIndex: re-read the current table each sync; docstore strategy upserts"),
        Config("L3", "cdf", "upserts_and_delete", "documented misuse", framework="llamaindex",
               description="LlamaIndex: change data feed batches through upserts_and_delete; deletes ignored"),
        Config("L4", "cdf", "upserts", "pitfall", framework="llamaindex", handle_deletes=True, li_delete="ref_doc",
               description="LlamaIndex: change data feed; deletes via vector_store.delete + docstore.delete_ref_doc"),
        Config("L5", "cdf", "upserts", "control", framework="llamaindex", handle_deletes=True, li_delete="document",
               description="LlamaIndex: change data feed; deletes via vector_store.delete + docstore.delete_document"),
    )
}
LANGCHAIN_CONFIGS = [c for c in CONFIGS if CONFIGS[c].framework == "langchain"]


class Syncer:
    def __init__(self, config: Config, source: DeltaSource, sink: Sink, state: Path) -> None:
        self.config = config
        self.source = source
        self.sink = sink
        self.state = state
        self.crashed = False

    def _offset(self) -> int:
        return json.loads(self.state.read_text())["next_version"] if self.state.exists() else 0

    def _commit(self, next_version: int) -> None:
        self.state.write_text(json.dumps({"next_version": next_version}))

    def sync(self) -> str:
        c = self.config
        if c.path == "snapshot":
            res = index(
                to_docs(self.source.rows()), self.sink.rm, self.sink.vs, cleanup=c.cleanup, source_id_key="doc_id"
            )
            return f"index(): {dict(res)}"

        start, end = self._offset(), self.source.version()
        if start > end:
            return "no new versions"
        changes = self.source.changes(start, end)
        upserts = [r for r in changes if r["_change_type"] in UPSERT_TYPES]
        deletes = sorted({r["doc_id"] for r in changes if r["_change_type"] == "delete"})
        res = index(to_docs(upserts), self.sink.rm, self.sink.vs, cleanup=c.cleanup, source_id_key="doc_id")
        note = f"versions {start}..{end}: {len(upserts)} upserts, {len(deletes)} deletes; index(): {dict(res)}"
        if c.offset_before_work:
            self._commit(end + 1)
        crash = c.crash_once and deletes and not self.crashed
        if crash and c.crash_once == "after_offset_commit":
            self.crashed = True
            return note + "; crashed after offset commit, deletes not applied"
        if c.handle_deletes and deletes:
            keys = self.sink.rm.list_keys(group_ids=deletes)
            if keys:
                self.sink.vs.delete(keys)
                if crash and c.crash_once == "mid_delete":
                    self.crashed = True
                    return note + f"; crashed after deleting {len(keys)} vectors, before record manager delete"
                self.sink.rm.delete_keys(keys)
            note += f"; deleted {len(keys)} chunk keys"
        elif deletes:
            note += "; deletes ignored"
        if c.reconcile_full:
            rec = index(to_docs(self.source.rows()), self.sink.rm, self.sink.vs, cleanup="full", source_id_key="doc_id")
            note += f"; reconcile: {dict(rec)}"
        if not c.offset_before_work:
            self._commit(end + 1)
        return note
