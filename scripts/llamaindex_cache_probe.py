"""
Does a LlamaIndex IngestionPipeline's cache keep a document after it is deleted from the vector store and docstore?

Synthetic data only; no Docker needed. Prints the llama-index-core version and where the deleted text is found.
"""

from importlib.metadata import version

from llama_index.core import Document
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import SimpleVectorStore

CANARY = "CNRY-cache-probe-0001 alice.example@example.test"

pipeline = IngestionPipeline(
    transformations=[SentenceSplitter(), MockEmbedding(embed_dim=8)],
    docstore=SimpleDocumentStore(),
    vector_store=SimpleVectorStore(),
)
pipeline.run(documents=[Document(id_="doc-1", text=f"Note to remove. {CANARY}"), Document(id_="doc-2", text="Note to keep.")])

pipeline.vector_store.delete("doc-1")
pipeline.docstore.delete_document("doc-1")

cache = pipeline.cache.cache.get_all(collection=pipeline.cache.collection)
print("llama-index-core", version("llama-index-core"))
print("vector store still has doc-1:", "doc-1" in pipeline.vector_store.data.text_id_to_ref_doc_id.values())
print("docstore still has doc-1:", pipeline.docstore.get_document("doc-1", raise_error=False) is not None)
print(f"cache entries holding the deleted text: {sum(CANARY in str(v) for v in cache.values())} of {len(cache)}")
