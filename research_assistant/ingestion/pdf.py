"""Validate and extract local PDFs with PyMuPDF."""

import logging
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

import pymupdf

from .chunking import ChunkConfig, chunk_page
from .models import IngestionResult, IngestionStatus, Page

logger = logging.getLogger(__name__)
DEFAULT_MAX_BYTES = 25 * 1024 * 1024


def _result(
    filename: str,
    status: IngestionStatus,
    message: str,
    document_id: str | None = None,
) -> IngestionResult:
    logger.warning("PDF %r [%s] %s", filename, status, message)
    return IngestionResult(filename, status, document_id, message=message)


def ingest_pdf(
    path: str | Path,
    config: ChunkConfig = ChunkConfig(),
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    layout: str = "sorted",
) -> IngestionResult:
    """Ingest one local file and report expected input failures as statuses."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")

    path = Path(path)
    filename = path.name
    if path.suffix.lower() != ".pdf":
        return _result(filename, IngestionStatus.INVALID_PDF, "Expected a .pdf file.")

    try:
        with path.open("rb") as source:
            data = source.read(max_bytes + 1)
    except (OSError, ValueError):
        return _result(filename, IngestionStatus.IO_ERROR, "Could not read the file.")

    return ingest_pdf_bytes(data, filename, config, max_bytes=max_bytes, layout=layout)


def ingest_pdf_bytes(
    data: bytes, filename: str, config: ChunkConfig = ChunkConfig(), *, max_bytes: int = DEFAULT_MAX_BYTES,
    layout: str = "sorted",
) -> IngestionResult:
    """Validate a PDF supplied in memory, using the same pipeline as local files."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    if layout not in {"sorted", "blocks"}:
        raise ValueError("Choose sorted or blocks PDF extraction.")
    if Path(filename).suffix.lower() != ".pdf":
        return _result(filename, IngestionStatus.INVALID_PDF, "Expected a .pdf file.")
    if len(data) > max_bytes:
        return _result(filename, IngestionStatus.TOO_LARGE, "File exceeds the size limit.")
    if not data:
        return _result(filename, IngestionStatus.EMPTY, "File contains zero bytes.")

    document_id = sha256(data).hexdigest()
    if b"%PDF-" not in data[:1024]:
        return _result(filename, IngestionStatus.INVALID_PDF, "Missing PDF header.", document_id)

    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass or (document.metadata or {}).get("encryption"):
                return _result(filename, IngestionStatus.ENCRYPTED, "Encrypted PDF.", document_id)
            if not document.is_pdf or document.is_repaired:
                return _result(filename, IngestionStatus.INVALID_PDF, "PDF failed validation.", document_id)
            if document.page_count == 0:
                return _result(filename, IngestionStatus.EMPTY, "PDF contains zero pages.", document_id)

            pages = []
            for page_number, pdf_page in enumerate(document, start=1):
                if layout == "blocks":
                    # Keep each text block together in PDF order. Compact visual
                    # padding so chunk capacity goes to words rather than indentation.
                    text = "\n\n".join(
                        " ".join(block[4].split()) for block in pdf_page.get_text("blocks", sort=False)
                        if block[6] == 0 and block[4].strip()
                    )
                else:
                    text = pdf_page.get_text("text", sort=True).strip()
                requires_ocr = not text and bool(pdf_page.get_image_info())
                pages.append(Page(document_id, filename, page_number, text, requires_ocr))
    except (pymupdf.FileDataError, RuntimeError, ValueError):
        return _result(filename, IngestionStatus.INVALID_PDF, "Could not parse PDF content.", document_id)

    chunks = tuple(chunk for page in pages for chunk in chunk_page(page, config))
    ocr_pages = [page.page_number for page in pages if page.requires_ocr]
    if ocr_pages:
        status = IngestionStatus.PARTIAL if chunks else IngestionStatus.OCR_REQUIRED
        message = f"Likely OCR needed on page(s): {', '.join(map(str, ocr_pages))}."
    elif not chunks:
        status = IngestionStatus.NO_TEXT
        message = "No extractable text or raster images found."
    else:
        status = IngestionStatus.OK
        message = "Ingestion complete."

    log = logger.info if status == IngestionStatus.OK else logger.warning
    log("PDF %r [%s] %d page(s), %d chunk(s). %s", filename, status, len(pages), len(chunks), message)
    return IngestionResult(filename, status, document_id, tuple(pages), chunks, message)


def ingest_pdfs(
    paths: Iterable[str | Path],
    config: ChunkConfig = ChunkConfig(),
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[IngestionResult, ...]:
    """Return one result per input in the original order."""
    return tuple(ingest_pdf(path, config, max_bytes=max_bytes) for path in paths)
