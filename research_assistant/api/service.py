"""Storage and pipeline coordination for a single local API worker."""

import os
import re
from dataclasses import replace
from pathlib import Path
from threading import RLock
from time import perf_counter

from langchain_core.runnables import RunnableLambda

from research_assistant.ingestion import ChunkConfig, IngestionStatus
from research_assistant.ingestion.pdf import ingest_pdf_bytes
from research_assistant.rag.papers import PaperEvidenceError, PaperOutputError, paper_report
from research_assistant.rag.pipeline import answer_question
from research_assistant.rag.providers import (
    ModelConfigurationError, initialize_model, model_error_kind, model_error_message,
)
from research_assistant.retrieval.advanced import SearchOptions, retrieve
from research_assistant.retrieval.documents import chunks_to_documents, scholarly_documents
from research_assistant.retrieval.index import create_embeddings, index_documents, open_index

from .schemas import DocumentInfo, GenerationRequest, UploadOutcome


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str, *, file: UploadOutcome | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.file = file


def setting(settings, name, default=None):
    return os.getenv(name) or settings.get(name) or default


def clean_filename(filename: str) -> str:
    # User-supplied filenames are display metadata. Never use them as paths.
    basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    stem, extension = os.path.splitext(basename)
    stem = re.sub(r"[^\w .()-]", "_", stem).strip(" .")[:120] or "document"
    extension = re.sub(r"[^a-zA-Z0-9.]", "_", extension)[:20]
    return stem + extension


class Library:
    def __init__(self, settings, index_factory=None):
        self.settings = settings
        self.lock = RLock()
        self._index = None
        self.layout = setting(settings, "API_PDF_LAYOUT", "sorted")
        if self.layout not in {"sorted", "blocks"}:
            raise ValueError("Set API_PDF_LAYOUT to sorted or blocks.")
        strategy = "blocks-recursive" if self.layout == "blocks" else "fixed"
        self._index_factory = index_factory or (lambda: open_index(
            Path(setting(settings, "RESEARCH_CHROMA_DIR", "data/chroma")), create_embeddings(), strategy=strategy,
        ))

    @property
    def index(self):
        with self.lock:
            if self._index is None:
                self._index = self._index_factory()
            return self._index

    def documents(self, selected: list[str] | None = None) -> list[DocumentInfo]:
        where = {"document_id": {"$in": selected}} if selected else None
        with self.lock:
            rows = self.index.get(where=where, include=["metadatas"])["metadatas"] or []
        by_id = {}
        for row in rows:
            doc_id = row["document_id"]
            info = by_id.setdefault(doc_id, {"filename": row["filename"], "pages": set(), "count": 0})
            info["pages"].add(row["page_number"])
            info["count"] += 1
        return [
            DocumentInfo(document_id=doc_id, filename=info["filename"],
                         indexed_pages=sorted(info["pages"]), chunk_count=info["count"])
            for doc_id, info in sorted(by_id.items())
        ]

    def require_documents(self, selected: list[str]) -> None:
        if not set(selected) <= {doc.document_id for doc in self.documents(selected)}:
            raise APIError(404, "document_not_found", "One or more selected documents are not indexed.")

    def delete(self, document_id: str) -> None:
        with self.lock:
            self.require_documents([document_id])
            self.index.delete(where={"document_id": document_id})

    def upload(self, filename: str, data: bytes, max_bytes: int) -> tuple[int, UploadOutcome]:
        safe_name = clean_filename(filename)
        if not filename.replace("\\", "/").rsplit("/", 1)[-1].lower().endswith(".pdf"):
            return 415, UploadOutcome(filename=safe_name, status="unsupported_type", message="Expected a PDF filename.")
        if len(data) > max_bytes:
            return 413, UploadOutcome(filename=safe_name, status="too_large", message="PDF exceeds the per-file limit.")
        # PyMuPDF requires serialized access in this threaded worker. Keep the
        # duplicate check and index write together so uploads preserve the first name.
        with self.lock:
            result = ingest_pdf_bytes(data, safe_name, ChunkConfig(), max_bytes=max_bytes, layout=self.layout)
            if result.status not in (IngestionStatus.OK, IngestionStatus.PARTIAL):
                return 422, UploadOutcome(
                    filename=safe_name, status=result.status, document_id=result.document_id,
                    ocr_pages=[page.page_number for page in result.pages if page.requires_ocr], message=result.message,
                )
            document_id = result.document_id
            existing = self.documents([document_id])
            if existing:
                return 200, UploadOutcome(
                    filename=existing[0].filename, document_id=document_id, status="duplicate",
                    indexed_chunks=existing[0].chunk_count, message="This PDF is already indexed.",
                )
            try:
                documents = (scholarly_documents(result.pages) if self.layout == "blocks"
                             else chunks_to_documents(result.chunks))
                count = index_documents(self.index, documents)
            except Exception:
                # A failed batch may already have written some chunks.
                self.index.delete(where={"document_id": document_id})
                raise
            return 201, UploadOutcome(
                filename=safe_name, status=result.status, document_id=document_id, indexed_chunks=count,
                ocr_pages=[page.page_number for page in result.pages if page.requires_ocr], message=result.message,
            )

    def generate(self, request: GenerationRequest, selected: list[str] | None, *, question: str | None = None):
        started = perf_counter()
        model_provider = request.provider or setting(self.settings, "LLM_PROVIDER", "groq").strip().lower()
        try:
            options = SearchOptions.from_settings(self.settings, mode=request.mode, top_k=request.top_k,
                                                  candidate_override=request.candidate_k)
        except ValueError:
            raise APIError(422, "invalid_retrieval", "Check the top-k, candidate count, and server retrieval settings.") from None
        if selected:
            self.require_documents(selected)

        def search(query, paper=None):
            with self.lock:
                return retrieve(
                    self.index, query, options, paper,
                    document_ids=selected if paper is None else None,
                ).documents

        try:
            model, provider, retries = initialize_model(
                self.settings, max_tokens=1024 if question is not None else 2400,
                provider_override=request.provider, model_override=request.model,
            )
            if question is not None:
                answer = answer_question(question, RunnableLambda(search), model, max_retries=retries)
                result = {
                    "status": answer.status, "answer": answer.answer, "citations": answer.citations,
                    "sources": {label: doc.model_dump() for label, doc in answer.sources.items()},
                }
                warnings = {
                    "invalid_citations": ["The generated answer failed citation validation."],
                    "insufficient_context": ["The retrieved passages did not support an answer."],
                }.get(answer.status, [])
            else:
                result = paper_report(selected, search, model, max_retries=retries)
                if len(selected) == 1:
                    complete = any(text is not None for field, text in result["summary"].items() if field != "title")
                else:
                    complete = bool(result["synthesis"]) and all(
                        row["cells"].get(doc_id) is not None for doc_id in selected
                        for row in result["comparison_table"]
                        if row["field"] in {"objectives", "methodology", "key_findings"}
                    )
                result["status"] = "complete" if complete else "incomplete"
                warnings = [] if complete else ["The report lacks supported findings or a cross-paper synthesis."]
        except ModelConfigurationError as error:
            raise APIError(503, "provider_not_configured", str(error)) from None
        except PaperEvidenceError:
            raise APIError(422, "insufficient_report_evidence",
                           "A selected paper has no searchable passage within the report budget.") from None
        except PaperOutputError:
            raise APIError(502, "invalid_report", "The model did not return a valid cited report.") from None
        except Exception as error:
            kind = model_error_kind(error)
            statuses = {"rate": 429, "quota": 429, "timeout": 504, "auth": 502, "model": 502,
                        "network": 502, "server": 502, "request": 502}
            if kind in statuses and model_provider in ("groq", "gemini", "openai", "anthropic", "ollama"):
                raise APIError(statuses[kind], f"provider_{kind}", model_error_message(error, model_provider)) from None
            raise
        return {
            **result, "warnings": warnings, "provider": provider,
            "model": getattr(model, "model_name", None) or getattr(model, "model", None) or request.model or "unknown",
            "retrieval": {
                "mode": options.mode, "top_k": options.top_k, "candidate_k": options.candidate_k,
                "semantic_weight": options.semantic_weight, "keyword_weight": options.keyword_weight,
                "rerank_model": options.rerank_model if options.mode == "hybrid-rerank" else None,
            },
            "latency_ms": round((perf_counter() - started) * 1000, 2),
        }
