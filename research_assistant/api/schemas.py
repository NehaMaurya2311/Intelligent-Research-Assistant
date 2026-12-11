"""Public contracts for the local ResearchIQ API."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from research_assistant.rag.papers import PaperSummary

DocumentId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
ProviderName = Literal["groq", "gemini", "openai", "anthropic", "ollama"]
RetrievalMode = Literal["semantic", "hybrid", "hybrid-rerank"]
EXAMPLE_ID = "e4458cd08f1a32113b1376fe7b8a6ec371bed9db1e6dfd85e665d5a46001d18c"


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: RetrievalMode = "semantic"
    top_k: int = Field(default=3, ge=1, le=20)
    candidate_k: int | None = Field(default=None, ge=1, le=100)
    provider: ProviderName | None = None
    model: Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[\w./:@-]{1,160}$")] | None = None

    @model_validator(mode="after")
    def check_candidates(self):
        if self.candidate_k is not None and (self.mode == "semantic" or self.candidate_k < self.top_k):
            raise ValueError("A candidate count requires hybrid retrieval and must be at least top_k.")
        return self


class QueryRequest(GenerationRequest):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "question": "What kept the ground from drying out?", "document_ids": [EXAMPLE_ID], "top_k": 3,
    }]})

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    document_ids: Annotated[list[DocumentId], Field(min_length=1, max_length=20)] | None = None

    @model_validator(mode="after")
    def check_document_ids(self):
        if self.document_ids and len(self.document_ids) != len(set(self.document_ids)):
            raise ValueError("Choose distinct document IDs.")
        return self


class SummaryRequest(GenerationRequest):
    document_id: DocumentId = Field(examples=[EXAMPLE_ID])


class CompareRequest(GenerationRequest):
    document_ids: list[DocumentId] = Field(min_length=2, max_length=20, examples=[[EXAMPLE_ID, "a" * 64]])

    @model_validator(mode="after")
    def check_document_ids(self):
        if len(self.document_ids) != len(set(self.document_ids)):
            raise ValueError("Choose distinct document IDs.")
        return self


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ProviderAvailability(BaseModel):
    provider: ProviderName
    adapter_installed: bool
    credentials_required: bool
    credentials_configured: bool
    default_model_configured: bool


class ProvidersResponse(BaseModel):
    default_provider: ProviderName | None
    providers: list[ProviderAvailability]


class DocumentInfo(BaseModel):
    document_id: DocumentId
    filename: str
    indexed_pages: list[int]
    chunk_count: int


class UploadOutcome(BaseModel):
    filename: str
    status: str
    document_id: DocumentId | None = None
    indexed_chunks: int = 0
    ocr_pages: list[int] = Field(default_factory=list)
    message: str


class UploadResponse(BaseModel):
    files: list[UploadOutcome]


class ErrorDetail(BaseModel):
    code: str
    message: str
    file: UploadOutcome | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class SourceMetadata(BaseModel):
    document_id: DocumentId
    filename: str
    page_number: int = Field(ge=1)
    chunk_id: str
    start: int
    end: int


class Source(BaseModel):
    id: str
    page_content: str
    metadata: SourceMetadata


class RetrievalInfo(BaseModel):
    mode: RetrievalMode
    top_k: int
    candidate_k: int
    semantic_weight: float
    keyword_weight: float
    rerank_model: str | None = None


class GeneratedResponse(BaseModel):
    sources: dict[str, Source]
    provider: ProviderName
    model: str
    retrieval: RetrievalInfo
    latency_ms: float
    warnings: list[str] = Field(default_factory=list)


class QueryResponse(GeneratedResponse):
    status: Literal["answered", "insufficient_context", "invalid_citations"]
    answer: str
    citations: list[str]


class Paper(BaseModel):
    paper: str
    document_id: DocumentId
    filename: str


class SummaryResponse(GeneratedResponse):
    status: Literal["complete", "incomplete"]
    papers: list[Paper]
    summary: PaperSummary


class ComparisonRow(BaseModel):
    field: str
    cells: dict[DocumentId, str | None]


class ComparisonResponse(GeneratedResponse):
    status: Literal["complete", "incomplete"]
    papers: list[Paper]
    comparison_table: list[ComparisonRow]
    similarities: list[str]
    differences: list[str]
    conflicting_findings: list[str]
    synthesis: list[str]


class BenchmarkResponse(BaseModel):
    status: Literal["complete", "partial"]
    retrieval: dict[str, Any] | None = None
    providers: dict[str, Any] | None = None
    missing: list[str]
    limitations: str
