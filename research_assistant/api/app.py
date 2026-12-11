"""Local FastAPI entry point for ResearchIQ."""

import json
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated

from dotenv import dotenv_values
from fastapi import FastAPI, File, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from research_assistant.ingestion.pdf import DEFAULT_MAX_BYTES
from research_assistant.rag.providers import PROVIDERS

from .schemas import (
    BenchmarkResponse, CompareRequest, ComparisonResponse, DocumentId, DocumentInfo, ErrorResponse,
    HealthResponse, ProviderAvailability, ProvidersResponse, QueryRequest, QueryResponse,
    SummaryRequest, SummaryResponse, UploadOutcome, UploadResponse,
)
from .service import APIError, Library, clean_filename, setting

ERRORS = {
    status: {"model": ErrorResponse, "description": description}
    for status, description in {
        400: "Malformed request", 403: "Local origin required", 404: "Resource unavailable",
        413: "Upload limit exceeded", 415: "Unsupported file extension", 422: "Validation failed",
        429: "Upstream rate limit", 500: "Internal error", 502: "Invalid report or upstream failure",
        503: "Provider not configured", 504: "Provider timeout",
    }.items()
}


def error_response(status, code, message, *, file=None):
    detail = {"code": code, "message": message}
    if file is not None:
        detail["file"] = file.model_dump(mode="json")
    return JSONResponse(status_code=status, content={"error": detail})


def create_app(settings=None, *, index_factory=None) -> FastAPI:
    settings = dotenv_values(".env", interpolate=False) if settings is None else settings
    library = Library(settings, index_factory)
    file_limit = int(setting(settings, "API_MAX_UPLOAD_BYTES", DEFAULT_MAX_BYTES))
    body_limit = int(setting(settings, "API_MAX_REQUEST_BYTES", 64 * 1024 * 1024))
    if file_limit < 1 or body_limit <= file_limit:
        raise ValueError("API request limit must be larger than the positive per-file upload limit.")
    benchmark_override = setting(settings, "API_BENCHMARK_DIR")
    benchmark_dir = Path(benchmark_override or "data/phase7")
    bundled_benchmarks = Path(__file__).resolve().parents[2] / "docs" / "benchmarks" / "phase7"
    application = FastAPI(
        title="ResearchIQ", version="0.8.0",
        description="Local PDF library and evidence-grounded research tools.",
        form_limits={"max_files": 8, "max_fields": 0},
    )
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @application.middleware("http")
    async def local_requests(request, call_next):
        origin = request.headers.get("origin")
        if request.method in {"POST", "DELETE"} and origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            return error_response(403, "origin_not_allowed", "Use the local API origin.")
        try:
            response = await call_next(request)
            # The body limiter and host guard can send plain-text responses
            # before a route runs. Keep those failures in the JSON contract.
            if response.headers.get("content-type", "").startswith("text/plain"):
                if response.status_code == 413:
                    return error_response(413, "too_large", "Request exceeds the total upload limit.")
                if response.status_code == 400:
                    return error_response(400, "malformed_request", "Check the local host and request format.")
            return response
        except Exception:
            # Avoid returning or logging upstream exception bodies and tracebacks.
            return error_response(500, "internal_error", "The request could not be completed.")

    @application.exception_handler(APIError)
    async def handle_application_error(request, error):
        return error_response(error.status, error.code, str(error), file=error.file)

    @application.exception_handler(RequestValidationError)
    async def handle_validation(request, error):
        return error_response(422, "invalid_request", "Check the request fields against the API schema.")

    @application.exception_handler(HTTPException)
    async def handle_http_error(request, error):
        code, message = {
            400: ("malformed_request", "Check the request format and multipart limits."),
            404: ("not_found", "The requested resource does not exist."),
            405: ("method_not_allowed", "This method is unavailable for the requested resource."),
            413: ("too_large", "Request exceeds the total upload limit."),
        }.get(error.status_code, ("request_failed", "The request could not be completed."))
        response = error_response(error.status_code, code, message)
        if error.headers:
            response.headers.update(error.headers)
        return response

    @application.get("/health", response_model=HealthResponse, summary="Check API liveness")
    def health():
        return HealthResponse()

    @application.get("/providers", response_model=ProvidersResponse, summary="Check provider configuration")
    def providers():
        configured = setting(settings, "LLM_PROVIDER", "groq").strip().lower()
        active = configured if configured in PROVIDERS else None
        return ProvidersResponse(default_provider=active, providers=[
            ProviderAvailability(
                provider=name, adapter_installed=find_spec(module) is not None,
                credentials_required=bool(key_name),
                credentials_configured=bool(setting(settings, key_name, "").strip()) if key_name else True,
                default_model_configured=name == "groq" or (
                    name == active and bool(setting(settings, "LLM_MODEL", "").strip())
                ),
            )
            for name, (module, _, key_name, _) in PROVIDERS.items()
        ])

    @application.post(
        "/documents/upload", response_model=UploadResponse, status_code=201, max_body_size=body_limit,
        responses={**{key: ERRORS[key] for key in (400, 403, 413, 415, 422, 500)},
                   200: {"model": UploadResponse}, 207: {"model": UploadResponse}},
        summary="Validate and index up to eight multipart PDFs",
    )
    def upload(response: Response, files: Annotated[list[UploadFile], File(min_length=1, max_length=8)]):
        outcomes = []
        for file in files:
            filename = file.filename or ""
            try:
                data = file.file.read(file_limit + 1)
                outcomes.append(library.upload(filename, data, file_limit))
            except Exception:
                outcomes.append((500, UploadOutcome(
                    filename=clean_filename(filename), status="index_failed", message="The PDF could not be indexed.",
                )))
        if len(outcomes) == 1 and outcomes[0][0] >= 400:
            status, file = outcomes[0]
            raise APIError(status, file.status, file.message, file=file)
        statuses = [status for status, _ in outcomes]
        response.status_code = 207 if any(status >= 400 for status in statuses) else max(statuses)
        return UploadResponse(files=[file for _, file in outcomes])

    @application.get("/documents", response_model=list[DocumentInfo], summary="List indexed PDFs")
    def documents():
        return library.documents()

    @application.get("/documents/{document_id}", response_model=DocumentInfo,
                     responses={404: ERRORS[404], 422: ERRORS[422]}, summary="Read indexed PDF metadata")
    def document(document_id: DocumentId):
        results = library.documents([document_id])
        if not results:
            raise APIError(404, "document_not_found", "The selected document is not indexed.")
        return results[0]

    @application.delete("/documents/{document_id}", status_code=204,
                        responses={404: ERRORS[404], 422: ERRORS[422]}, summary="Remove a PDF's indexed chunks")
    def delete(document_id: DocumentId):
        library.delete(document_id)

    generation_errors = {key: ERRORS[key] for key in (403, 404, 422, 429, 500, 502, 503, 504)}

    @application.post("/query", response_model=QueryResponse, responses=generation_errors,
                      summary="Answer a question with citations from the selected PDFs")
    def query(body: QueryRequest):
        return library.generate(body, body.document_ids, question=body.question)

    @application.post("/summarize", response_model=SummaryResponse, responses=generation_errors,
                      summary="Summarize one indexed paper")
    def summarize(body: SummaryRequest):
        return library.generate(body, [body.document_id])

    @application.post("/compare", response_model=ComparisonResponse, responses=generation_errors,
                      summary="Compare two or more indexed papers with cited findings")
    def compare(body: CompareRequest):
        return library.generate(body, body.document_ids)

    @application.get("/evaluation/results", response_model=BenchmarkResponse, responses={404: ERRORS[404]},
                     summary="Read saved Phase 7 benchmark results")
    def evaluation():
        saved = {}
        missing = []
        for benchmark in ("retrieval", "providers"):
            try:
                relative = Path(benchmark) / "results.json"
                path = benchmark_dir / relative
                if not benchmark_override and not path.is_file():
                    path = bundled_benchmarks / relative
                report = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(report, dict):
                    raise ValueError
                saved[benchmark] = report
            except (FileNotFoundError, ValueError):
                missing.append(benchmark)
        if not saved:
            raise APIError(404, "benchmark_unavailable", "No saved benchmark results are available.")
        return BenchmarkResponse(
            **saved, status="partial" if missing else "complete", missing=missing,
            limitations="Small synthetic corpus. Citation labels and schema validity are distinct from factual correctness.",
        )

    return application


app = create_app()
