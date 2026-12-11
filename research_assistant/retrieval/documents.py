"""Prepare page-aware chunks for LangChain retrieval."""

from collections.abc import Iterable
from dataclasses import asdict
from hashlib import sha256
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from research_assistant.ingestion import Chunk, ChunkConfig, Page


def chunks_to_documents(chunks: Iterable[Chunk]) -> list[Document]:
    """Keep the text in page_content and every other chunk field in metadata."""
    documents = []
    for chunk in chunks:
        metadata = asdict(chunk)
        text = metadata.pop("text")
        documents.append(Document(id=chunk.chunk_id, page_content=text, metadata=metadata))
    return documents


def split_pages_recursively(
    pages: Iterable[Page], config: ChunkConfig = ChunkConfig()
) -> list[Document]:
    """Prefer paragraph, line, and word breaks while keeping pages separate."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.overlap,
        add_start_index=True,
        strip_whitespace=False,
    )
    chunks = []
    for page in pages:
        for document in splitter.create_documents([page.text]):
            text = document.page_content
            if not text.strip():
                continue
            start = document.metadata["start_index"]
            end = start + len(text)
            if start < 0 or page.text[start:end] != text:
                raise ValueError(f"Cannot locate recursive chunk on page {page.page_number}.")
            identity = f"recursive:{page.document_id}:{page.page_number}:{start}:{end}:{text}"
            chunks.append(Chunk(
                chunk_id=sha256(identity.encode("utf-8")).hexdigest(),
                document_id=page.document_id,
                filename=page.filename,
                page_number=page.page_number,
                start=start,
                end=end,
                text=text,
            ))
    return chunks_to_documents(chunks)


def scholarly_documents(pages: Iterable[Page], config: ChunkConfig = ChunkConfig()) -> list[Document]:
    """Label the first text block after a standalone first-page Abstract heading."""
    pages = tuple(pages)
    documents = split_pages_recursively(pages, config)
    starts = {}
    for page in pages:
        if page.page_number == 1 and (match := re.search(r"(?:^|\n\n)abstract\n\n(?=\S)", page.text, re.I)):
            starts[page.document_id] = match.end()
    # Label the first chunk containing the abstract body while preserving offsets.
    for doc in documents:
        meta = doc.metadata
        start = starts.get(meta["document_id"])
        if start is not None and meta["page_number"] == 1 and meta["start"] <= start < meta["end"]:
            meta["section"] = "abstract"
            del starts[meta["document_id"]]
    return documents
