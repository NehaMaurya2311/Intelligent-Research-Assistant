"""Records shared by extraction and chunking."""

from dataclasses import dataclass
from enum import StrEnum


class IngestionStatus(StrEnum):
    OK = "ok"
    PARTIAL = "partial"
    OCR_REQUIRED = "ocr_required"
    NO_TEXT = "no_text"
    EMPTY = "empty"
    ENCRYPTED = "encrypted"
    INVALID_PDF = "invalid_pdf"
    TOO_LARGE = "too_large"
    IO_ERROR = "io_error"


@dataclass(frozen=True)
class Page:
    document_id: str
    filename: str
    page_number: int
    text: str
    requires_ocr: bool


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class IngestionResult:
    filename: str
    status: IngestionStatus
    document_id: str | None = None
    pages: tuple[Page, ...] = ()
    chunks: tuple[Chunk, ...] = ()
    message: str = ""
