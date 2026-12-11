"""Build and open a local Chroma index using LangChain integrations."""

from collections.abc import Iterable
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from research_assistant.ingestion import ChunkConfig

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


def create_embeddings() -> HuggingFaceEmbeddings:
    # Use the same model and normalized vectors for both passages and queries.
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu", "revision": MODEL_REVISION},
        encode_kwargs={"normalize_embeddings": True},
    )


def open_index(
    directory: str | Path,
    embeddings: Embeddings,
    *,
    strategy: str = "fixed",
    config: ChunkConfig = ChunkConfig(),
    create: bool = True,
) -> Chroma:
    # Separate chunking experiments and model revisions to keep results comparable.
    collection = f"minilm-{MODEL_REVISION[:8]}-{strategy}-{config.chunk_size}-{config.overlap}"
    return Chroma(
        collection_name=collection,
        persist_directory=str(directory),
        embedding_function=embeddings,
        create_collection_if_not_exists=create,
    )


def index_documents(index: Chroma, documents: Iterable[Document]) -> int:
    """Upsert by chunk ID so re-indexing a PDF does not add duplicate rows."""
    unique: dict[str, Document] = {}
    for document in documents:
        if not document.id:
            raise ValueError("Each indexed document needs a chunk ID.")
        unique[document.id] = document

    ids = list(unique)
    for start in range(0, len(ids), 64):
        batch_ids = ids[start:start + 64]
        index.add_documents([unique[chunk_id] for chunk_id in batch_ids], ids=batch_ids)
    return len(ids)
