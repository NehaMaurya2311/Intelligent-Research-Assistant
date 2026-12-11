"""Combine LangChain search results and optionally rerank the candidates."""

import math
import os
import re
from pathlib import Path
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter

from langchain_chroma import Chroma
from langchain_community.cross_encoders.huggingface import HuggingFaceCrossEncoder
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_core.documents import Document

MODES = ("semantic", "hybrid", "hybrid-rerank")
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
# Match only a standalone, explicitly labeled page marker. A passage that
# includes a footer alongside evidence must keep its original text and offsets.
PAGE_LABEL = re.compile(r"page\s+\d+(?:\s*(?:of|/)\s*\d+)?", re.IGNORECASE)
OVERVIEW_QUERY = re.compile(r"\b(?:main|key|primary)\s+(?:contribution|idea|objective|purpose|innovation)s?\b", re.I)


@dataclass(frozen=True)
class SearchOptions:
    mode: str
    top_k: int
    candidate_k: int
    semantic_weight: float
    keyword_weight: float
    rerank_model: str
    filter_page_labels: bool = True

    @classmethod
    def from_settings(
        cls, settings: Mapping[str, str | None], *, mode: str | None, top_k: int,
        candidate_override: int | None = None,
    ) -> "SearchOptions":
        def setting(name: str, default: str) -> str:
            return os.getenv(name) or settings.get(name) or default

        selected_mode = mode or setting("RESEARCH_RETRIEVAL_MODE", "semantic")
        if selected_mode not in MODES:
            raise ValueError("Choose semantic, hybrid, or hybrid-rerank retrieval.")
        if top_k < 1:
            raise ValueError("Top-k must be positive.")
        if selected_mode == "semantic":
            return cls(selected_mode, top_k, top_k, 1.0, 0.0, DEFAULT_RERANK_MODEL)
        candidate_k = (
            candidate_override if candidate_override is not None
            else int(setting("RESEARCH_CANDIDATE_K", str(max(12, top_k))))
        )
        semantic_weight = float(setting("RESEARCH_SEMANTIC_WEIGHT", "1"))
        keyword_weight = float(setting("RESEARCH_KEYWORD_WEIGHT", "1"))
        if not top_k <= candidate_k <= 1000:
            raise ValueError("Candidate count must be at least top-k and at most 1,000.")
        weights = (semantic_weight, keyword_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights) or not any(weights):
            raise ValueError("Use finite, nonnegative retrieval weights with at least one positive weight.")
        return cls(
            selected_mode, top_k, candidate_k, semantic_weight, keyword_weight,
            setting("RESEARCH_RERANK_MODEL", DEFAULT_RERANK_MODEL),
        )


@dataclass
class SearchResult:
    documents: list[Document] = field(default_factory=list)
    semantic: list[Document] = field(default_factory=list)
    keyword: list[tuple[Document, float]] = field(default_factory=list)
    fused: list[tuple[Document, float]] = field(default_factory=list)
    reranked: list[tuple[Document, float]] = field(default_factory=list)
    latency_ms: float = 0
    timings_ms: dict[str, float] = field(default_factory=dict)
    abstract: Document | None = None


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def find_abstract(index: Chroma, query: str, filters: dict) -> Document | None:
    # An overview question may name a paper whose title is far from its abstract
    # in the PDF. Route only an exact title match or a single explicitly scoped paper.
    if not OVERVIEW_QUERY.search(query):
        return None
    section = {"section": "abstract"}
    rows = index.get(where={"$and": [filters, section]} if filters else section,
                     include=["documents", "metadatas"])
    candidates = list(zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True))
    normalized_query = " " + " ".join(_tokens(query)) + " "
    matches = []
    for chunk_id, text, metadata in candidates:
        title = _tokens(Path(metadata["filename"]).stem)
        if len(title) >= 3 and " " + " ".join(title) + " " in normalized_query:
            matches.append((chunk_id, text, metadata))
    scope = filters.get("document_id")
    single_scope = isinstance(scope, str) or (isinstance(scope, dict) and len(scope.get("$in", [])) == 1)
    eligible = matches or (candidates if single_scope else [])
    if len(eligible) != 1:
        return None
    chunk_id, text, metadata = eligible[0]
    return Document(id=chunk_id, page_content=text, metadata=metadata)


def keyword_search(
    index: Chroma, query: str, count: int, filters: dict, *, filter_page_labels: bool = True,
) -> list[tuple[Document, float]]:
    # Chroma is the source of truth. A fresh filtered snapshot reflects adds and
    # deletes without a second index lifecycle to keep in sync.
    rows = index.get(where=filters or None, include=["documents", "metadatas"])
    documents = [
        Document(id=chunk_id, page_content=text, metadata=metadata or {})
        for chunk_id, text, metadata in zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True)
        if _tokens(text) and (not filter_page_labels or not PAGE_LABEL.fullmatch(text.strip()))
    ]
    query_tokens = _tokens(query)
    query_terms = set(query_tokens)
    if not documents or not query_terms:
        return []

    # BM25 ranks by word overlap, term rarity, and passage length.
    retriever = BM25Retriever.from_documents(documents, preprocess_func=_tokens, k=len(documents))
    scores = dict(zip((doc.id for doc in documents), retriever.vectorizer.get_scores(query_tokens), strict=True))
    # The retriever can return zero-overlap chunks when k exceeds the match count.
    return [
        (doc, float(scores[doc.id])) for doc in retriever.invoke(query)
        if query_terms.intersection(_tokens(doc.page_content))
    ][:count]


def reciprocal_rank_fusion(
    rankings: list[tuple[list[Document], float]],
) -> list[tuple[Document, float]]:
    documents: dict[str, Document] = {}
    scores: dict[str, float] = {}
    for ranking, weight in rankings:
        if weight == 0:
            continue
        seen: set[str] = set()
        for document in ranking:
            chunk_id = document.metadata["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            documents.setdefault(chunk_id, document)
            # Combine ranks on the same scale. Higher ranks add more to the score.
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (60 + len(seen))
    return [(documents[chunk_id], score) for chunk_id, score in
            sorted(scores.items(), key=lambda item: item[1], reverse=True)]


@lru_cache(maxsize=2)
def load_reranker(model_name: str) -> HuggingFaceCrossEncoder:
    return HuggingFaceCrossEncoder(model_name=model_name, model_kwargs={"device": "cpu"})


def retrieve(
    index: Chroma, query: str, options: SearchOptions, document_id: str | None = None,
    *, document_ids: list[str] | None = None,
) -> SearchResult:
    started = perf_counter()
    result = SearchResult()
    if document_ids is not None:
        if document_id is not None or not document_ids:
            raise ValueError("Supply either a single document ID or a nonempty list.")
        filters = {"document_id": {"$in": document_ids}}
    else:
        filters = {"document_id": document_id} if document_id else {}
    if options.semantic_weight:
        vector_started = perf_counter()
        limit = options.candidate_k
        while True:
            search_kwargs = {"k": limit, **({"filter": filters} if filters else {})}
            matches = index.as_retriever(search_type="similarity", search_kwargs=search_kwargs).invoke(query)
            result.semantic = [
                doc for doc in matches
                if not options.filter_page_labels or not PAGE_LABEL.fullmatch(doc.page_content.strip())
            ][:options.candidate_k]
            if len(result.semantic) == options.candidate_k or len(matches) < limit:
                break
            # Refill slots displaced by page labels, including in existing indexes.
            limit *= 2
        result.timings_ms["vector_with_query_embedding"] = (perf_counter() - vector_started) * 1000
    if options.mode == "semantic":
        result.documents = result.semantic
    else:
        if options.keyword_weight:
            keyword_started = perf_counter()
            result.keyword = keyword_search(
                index, query, options.candidate_k, filters, filter_page_labels=options.filter_page_labels,
            )
            result.timings_ms["bm25"] = (perf_counter() - keyword_started) * 1000
        result.fused = reciprocal_rank_fusion([
            (result.semantic, options.semantic_weight),
            ([doc for doc, _ in result.keyword], options.keyword_weight),
        ])[:options.candidate_k]
        if options.mode == "hybrid-rerank" and result.fused:
            # A cross-encoder reads each query and passage together, so it is only
            # run on the bounded candidate pool. Its scores are model outputs.
            pairs = [(query, doc.page_content) for doc, _ in result.fused]
            load_started = perf_counter()
            reranker = load_reranker(options.rerank_model)
            result.timings_ms["reranker_lookup_or_init"] = (perf_counter() - load_started) * 1000
            rerank_started = perf_counter()
            scores = reranker.score(pairs)
            result.timings_ms["rerank_inference"] = (perf_counter() - rerank_started) * 1000
            result.reranked = sorted(
                [(doc, float(score)) for (doc, _), score in zip(result.fused, scores, strict=True)],
                key=lambda pair: pair[1], reverse=True,
            )
        result.documents = [doc for doc, _ in (result.reranked or result.fused)[:options.top_k]]
    result.abstract = find_abstract(index, query, filters)
    if result.abstract:
        result.documents = [result.abstract, *[
            doc for doc in result.documents if doc.id != result.abstract.id
        ]][:options.top_k]
    result.latency_ms = round((perf_counter() - started) * 1000, 3)
    return result


def search_details(result: SearchResult) -> dict:
    return {
        "latency_ms": result.latency_ms,
        "overview_abstract": result.abstract.id if result.abstract else None,
        "semantic_ranking": [doc.model_dump() for doc in result.semantic],
        "keyword_ranking": [{"bm25_score": score, **doc.model_dump()} for doc, score in result.keyword],
        "fused_ranking": [{"rrf_score": score, **doc.model_dump()} for doc, score in result.fused],
        "reranked_ranking": [{"cross_encoder_score": score, **doc.model_dump()} for doc, score in result.reranked],
        "results": [doc.model_dump() for doc in result.documents],
    }
