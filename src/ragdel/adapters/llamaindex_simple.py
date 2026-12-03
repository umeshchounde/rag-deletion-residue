from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import NodeRelationship, QueryBundle, RelatedNodeInfo, TextNode
from pydantic import PrivateAttr

from ragdel.adapters.base import Adapter
from ragdel.data import Record
from ragdel.embed import Embedder


class HarnessEmbedding(BaseEmbedding):
    _embedder: Any = PrivateAttr()

    def __init__(self, embedder: Embedder, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._embedder = embedder

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embedder.embed([query])[0]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embedder.embed([text])[0]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


def _node_id(rid: str) -> str:
    return f"{rid}-node0"


class LlamaIndexSimple(Adapter):
    """Default LlamaIndex setup: SimpleVectorStore plus docstore, persisted to a directory."""

    name = "llamaindex-default"
    framework = "llamaindex"
    store = "SimpleVectorStore + docstore (persist)"
    delete_from_docstore = False

    def open(self) -> None:
        self.emb = HarnessEmbedding(self.embedder)
        if (self.workdir / "docstore.json").exists():
            ctx = StorageContext.from_defaults(persist_dir=str(self.workdir))
            self.index = load_index_from_storage(ctx, embed_model=self.emb)
        else:
            self.index = None

    def close(self) -> None:
        self.index = None

    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None:
        nodes = []
        for r, v in zip(records, vectors, strict=True):
            node = TextNode(id_=_node_id(r.rid), text=r.text, embedding=v)
            node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=r.rid)
            nodes.append(node)
        if self.index is None:
            self.index = VectorStoreIndex(nodes=nodes, embed_model=self.emb)
        else:
            self.index.insert_nodes(nodes)

    def delete(self, rids: Sequence[str]) -> str:
        for rid in rids:
            if self.delete_from_docstore:
                self.index.delete_ref_doc(rid, delete_from_docstore=True)
            else:
                self.index.delete_ref_doc(rid)
        return f"index.delete_ref_doc(ref_doc_id{', delete_from_docstore=True' if self.delete_from_docstore else ''})"

    def get_by_id(self, rids: Sequence[str]) -> set[str]:
        docstore = self.index.docstore
        return {rid for rid in rids if docstore.document_exists(_node_id(rid))}

    def search(self, vector: list[float], k: int) -> list[str]:
        retriever = self.index.as_retriever(similarity_top_k=k)
        return [n.node.ref_doc_id for n in retriever.retrieve(QueryBundle(query_str="probe", embedding=vector))]

    def flush(self) -> None:
        self.index.storage_context.persist(persist_dir=str(self.workdir))


class LlamaIndexDocstoreDelete(LlamaIndexSimple):
    """Same setup, but deletes with delete_from_docstore=True."""

    name = "llamaindex-docstore-delete"
    delete_from_docstore = True
