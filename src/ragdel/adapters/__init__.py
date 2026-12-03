from __future__ import annotations

import importlib

from ragdel.adapters.base import Adapter

REGISTRY: dict[str, str] = {
    "chroma": "ragdel.adapters.chroma_native:ChromaNative",
    "qdrant-local": "ragdel.adapters.qdrant_local:QdrantLocal",
    "lancedb": "ragdel.adapters.lance:LanceDB",
    "milvus-lite": "ragdel.adapters.milvus_lite:MilvusLite",
    "pgvector": "ragdel.adapters.pgvector_docker:PgVectorDocker",
    "pgvector-uncompressed": "ragdel.adapters.pgvector_docker:PgVectorUncompressed",
    "weaviate": "ragdel.adapters.weaviate_docker:WeaviateDocker",
    "langchain-chroma": "ragdel.adapters.langchain_stores:LangChainChroma",
    "langchain-faiss": "ragdel.adapters.langchain_stores:LangChainFAISS",
    "llamaindex-default": "ragdel.adapters.llamaindex_simple:LlamaIndexSimple",
    "llamaindex-docstore-delete": "ragdel.adapters.llamaindex_simple:LlamaIndexDocstoreDelete",
}


def load(name: str) -> type[Adapter]:
    module, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(module), cls)
