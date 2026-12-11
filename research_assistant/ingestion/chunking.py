"""Create overlapping character windows within one PDF page."""

from dataclasses import dataclass
from hashlib import sha256

from .models import Chunk, Page


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int = 800
    overlap: int = 100

    def __post_init__(self) -> None:
        if type(self.chunk_size) is not int or type(self.overlap) is not int:
            raise TypeError("Chunk size and overlap must be integers.")
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("Require 0 <= overlap < chunk_size.")


def chunk_page(page: Page, config: ChunkConfig = ChunkConfig()) -> tuple[Chunk, ...]:
    """Use exact character offsets into the extracted page text."""
    chunks: list[Chunk] = []
    start = 0
    while start < len(page.text):
        end = min(start + config.chunk_size, len(page.text))
        text = page.text[start:end]
        if text.strip():
            identity = f"{page.document_id}:{page.page_number}:{start}:{end}:{text}"
            chunks.append(Chunk(
                chunk_id=sha256(identity.encode("utf-8")).hexdigest(),
                document_id=page.document_id,
                filename=page.filename,
                page_number=page.page_number,
                start=start,
                end=end,
                text=text,
            ))
        if end == len(page.text):
            break
        start = end - config.overlap
    return tuple(chunks)
