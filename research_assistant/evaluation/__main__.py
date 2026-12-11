"""Run the synthetic retrieval, generation, or paired provider benchmark."""

import argparse
import hashlib
import math
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

from dotenv import dotenv_values
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from research_assistant.ingestion import ChunkConfig, chunk_page, ingest_pdf
from research_assistant.rag.papers import COMPARISON_FIELDS, SUMMARY_QUERIES, PaperOutputError, paper_report
from research_assistant.rag.pipeline import answer_question, validated_citations
from research_assistant.rag.providers import MODEL_TRACE, ModelConfigurationError, initialize_model, model_error_message
from research_assistant.retrieval.advanced import (
    DEFAULT_RERANK_MODEL, MODES, PAGE_LABEL, SearchOptions, load_reranker, retrieve,
)
from research_assistant.retrieval.documents import chunks_to_documents, scholarly_documents, split_pages_recursively
from research_assistant.retrieval.index import MODEL_NAME, MODEL_REVISION, create_embeddings, index_documents

from .metrics import DATASET, ROOT, evaluate_answer, evidence_hits, load_dataset, retrieval_metrics, timing_summary
from .reports import save_report


def make_index(corpus, embeddings, strategy, config):
    pages = [page for report in corpus.values() for page in report.pages]
    if strategy == "scholarly":
        documents = scholarly_documents(pages, config)
    elif strategy == "recursive":
        documents = split_pages_recursively(pages, config)
    else:
        documents = chunks_to_documents(chunk for page in pages for chunk in chunk_page(page, config))
    index = Chroma(collection_name=f"benchmark-{uuid4().hex}", embedding_function=embeddings)
    index_documents(index, documents)
    return index, documents


def retrieval_run(index, questions, options, cutoffs, documents):
    rows = []
    eligible = [doc for doc in documents if not options.filter_page_labels or not PAGE_LABEL.fullmatch(doc.page_content.strip())]
    for question in questions:
        search = retrieve(index, question["question"], options)
        evidence = question["evidence"]
        rows.append({
            "id": question["id"], "category": question["category"], "answerable": question["answerable"],
            "scores": {str(k): retrieval_metrics(search.documents, evidence, k) for k in cutoffs},
            "returned": [{
                **doc.metadata, "content": doc.page_content, "evidence_units": sorted(evidence_hits(doc, evidence)),
            } for doc in search.documents],
            "gold_chunks_by_evidence_unit": [
                [doc.id for doc in eligible if unit in evidence_hits(doc, evidence)]
                for unit in range(len(evidence))
            ],
            "retrieval_ms": search.latency_ms, "stage_ms": search.timings_ms,
        })
    aggregate = {}
    for k in cutoffs:
        rated = [r["scores"][str(k)] for r in rows if r["answerable"]]
        aggregate[str(k)] = {
            "n": len(rated), **({metric: mean(s[metric] for s in rated) for metric in rated[0]} if rated else {}),
        }
    return {
        "questions": rows, "aggregate": aggregate,
        "unanswerable": {"n": sum(not r["answerable"] for r in rows),
                         "returned_any": sum(not r["answerable"] and bool(r["returned"]) for r in rows)},
        "first_query_ms": rows[0]["retrieval_ms"],
        "cached_retrieval": timing_summary(r["retrieval_ms"] for r in rows[1:]),
        "cached_stages": {
            stage: timing_summary(r["stage_ms"][stage] for r in rows[1:] if stage in r["stage_ms"])
            for stage in sorted({stage for r in rows[1:] for stage in r["stage_ms"]})
        },
    }


def report_checks(report, paper_ids):
    sources = {label: Document.model_validate(doc) for label, doc in report["sources"].items()}
    checks = []
    if len(paper_ids) == 1:
        table = {field: {paper_ids[0]: text} for field, text in report["summary"].items()}
        complete = set(table) == set(SUMMARY_QUERIES)
        nulls = {field: table[field][paper_ids[0]] is None for field in ("evaluation_metrics", "future_research")}
        supported_filled = all(cells[paper_ids[0]] is not None for field, cells in table.items() if field not in nulls)
        synthesis = None
    else:
        table = {row["field"]: row["cells"] for row in report["comparison_table"]}
        complete = set(table) == set(COMPARISON_FIELDS) and all(set(cells) == set(paper_ids) for cells in table.values())
        nulls = {"clay_evaluation_metrics": table["evaluation_metrics"][paper_ids[-1]] is None}
        supported_filled = all(
            text is not None for field, cells in table.items() for paper_id, text in cells.items()
            if (field, paper_id) != ("evaluation_metrics", paper_ids[-1])
        )
        synthesis = bool(report["synthesis"])
    for field, cells in table.items():
        for paper_id, text in cells.items():
            if text is None:
                continue
            labels = validated_citations(text, sources)
            checks.append({
                "field": field, "paper_id": paper_id, "citations_valid": bool(labels),
                "ownership_correct": bool(labels) and all(sources[label].metadata["document_id"] == paper_id for label in labels),
            })
    cross_claims = []
    if synthesis is not None:
        for field in ("similarities", "differences", "conflicting_findings", "synthesis"):
            for claim in report[field]:
                labels = validated_citations(claim, sources)
                cross_claims.append({"field": field, "citations_valid": bool(labels),
                                     "cites_two_papers": len({sources[label].metadata["document_id"] for label in labels or ()}) >= 2})
    return {
        "schema_valid": True, "required_fields_complete": complete,
        "expected_supported_fields_present": supported_filled, "expected_nulls": nulls,
        "synthesis_present": synthesis, "cell_citations": checks, "cross_claims": cross_claims,
        "deterministic_checks_passed": complete and supported_filled and all(nulls.values()) and synthesis is not False
        and all(c["ownership_correct"] for c in checks)
        and all(c["cites_two_papers"] for c in cross_claims),
    }


def run_case(case_id, operation, provider, model_name, retries, options, cached_search):
    trace = []
    searches = []
    started = perf_counter()
    token = MODEL_TRACE.set(trace)
    try:
        result, checks = operation(lambda query, paper=None: cached_search(query, paper, searches))
        row = {"result": result, "checks": checks, "status": "returned"}
    except Exception as error:
        safe = str(error) if isinstance(error, PaperOutputError) else model_error_message(error, provider)
        row = {"status": "failed", "error": safe or "Benchmark operation did not return a valid result.",
               "checks": {"schema_valid": False} if case_id.startswith("report-") else {}}
    finally:
        MODEL_TRACE.reset(token)
    return {
        **row, "id": case_id, "provider": provider, "model": model_name, "retrieval": asdict(options),
        "max_retries": retries, "model_calls": trace, "retries": sum(item["retry"] > 0 for item in trace),
        "generation_ms": sum(item["call_ms"] for item in trace),
        "retry_delay_ms": sum(item["delay_ms"] for item in trace),
        "evidence": searches, "wall_with_cached_evidence_ms": (perf_counter() - started) * 1000,
    }


def generation_run(index, dataset, options, providers, output, report):
    cache = {}

    def cached_search(query, paper, searches):
        key = (query, paper)
        if key not in cache:
            cache[key] = retrieve(index, query, options, paper)
        result = cache[key]
        if searches is not None:
            searches.append({"query": query, "filter": paper, "chunks": [doc.id for doc in result.documents],
                             "shared_retrieval_ms": result.latency_ms, "stage_ms": result.timings_ms})
        return result.documents

    live_questions = [q for q in dataset["questions"] if q.get("live_case")]
    loam, clay = (dataset["documents"][key]["document_id"] for key in ("loam", "clay"))
    # Run retrieval once before either provider. Both receive byte-identical
    # evidence and neither provider's wall clock includes warming the index.
    for question in live_questions:
        cached_search(question["question"], None, None)
    for query in SUMMARY_QUERIES.values():
        cached_search(query, clay, None)
    for field in (*COMPARISON_FIELDS, "experimental_setup"):
        cached_search(SUMMARY_QUERIES[field], loam, None)
    tasks = []
    for question in live_questions:
        def ask(search, question=question):
            answer = answer_question(question["question"], RunnableLambda(search), model, max_retries=retries)
            return {
                "status": answer.status, "answer": answer.answer, "citations": answer.citations,
                "sources": {label: doc.model_dump() for label, doc in answer.sources.items()},
            }, evaluate_answer(question, answer)
        tasks.append((question["id"], ask))
    for task_id, ids in (("report-clay-summary", [clay]), ("report-loam-clay-comparison", [loam, clay])):
        def compare(search, ids=ids):
            result = paper_report(ids, search, model, max_retries=retries)
            return result, report_checks(result, ids)
        tasks.append((task_id, compare))

    settings = dotenv_values(".env", interpolate=False)
    for provider, model_name in providers:
        # Explicit settings win over the shell for these two fields alone. Restore
        # them even on failure so benchmark selection cannot change RAG defaults.
        previous = {key: os.environ.get(key) for key in ("LLM_PROVIDER", "LLM_MODEL")}
        model = None
        try:
            os.environ.update(LLM_PROVIDER=provider, LLM_MODEL=model_name)
            model_started = perf_counter()
            model, _, retries = initialize_model(settings, max_tokens=2000)
            report["model_initialization_ms"][f"{provider}/{model_name}"] = (perf_counter() - model_started) * 1000
        except ModelConfigurationError as error:
            report["provider_setup_errors"].append({"provider": provider, "model": model_name, "error": str(error)})
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        if model is None:
            save_report(report, output)
            continue
        for case_id, task in tasks:
            row = run_case(case_id, task, provider, model_name, retries, options, cached_search)
            row["shared_retrieval_ms"] = sum(item["shared_retrieval_ms"] for item in row["evidence"])
            row["end_to_end_ms"] = row["wall_with_cached_evidence_ms"] + row["shared_retrieval_ms"]
            report["live"].append(row)
            print(provider, case_id, row["status"], round(row["end_to_end_ms"]), flush=True)
            save_report(report, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("retrieval", "generation", "providers"))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--strategy", choices=("fixed", "recursive", "scholarly"), default="fixed")
    parser.add_argument("--extraction", choices=("sorted", "blocks"), default="sorted")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--semantic-weight", type=float, default=1)
    parser.add_argument("--keyword-weight", type=float, default=1)
    parser.add_argument("--matrix", action="store_true", help="Run the curated local ablations.")
    parser.add_argument("--provider", action="append", help="Explicit PROVIDER=MODEL, only Groq and Gemini.")
    parser.add_argument("--confirmed-free", action="store_true")
    args = parser.parse_args()
    if args.strategy == "scholarly" and args.extraction != "blocks":
        parser.error("Scholarly chunks require block extraction.")
    cutoffs = sorted(set(args.top_k))
    if not 1 <= cutoffs[0] <= cutoffs[-1] <= args.candidates <= 1000:
        parser.error("Require 1 <= top-k <= candidates <= 1000.")
    weights = (args.semantic_weight, args.keyword_weight)
    if not any(weights) or any(not math.isfinite(weight) or weight < 0 for weight in weights):
        parser.error("Use finite, nonnegative weights with at least one positive weight.")
    providers = []
    if args.task != "retrieval":
        for spec in args.provider or []:
            name, separator, model_name = spec.partition("=")
            if name not in {"groq", "gemini"} or not separator or not model_name.strip():
                parser.error("Choose groq=MODEL or gemini=MODEL for confirmed free accounts.")
            providers.append((name, model_name.strip()))
        if len(providers) != (1 if args.task == "generation" else 2) or len({p[0] for p in providers}) != len(providers) or not args.confirmed_free:
            parser.error("Supply the explicit model(s) and --confirmed-free for live tasks.")
        if args.matrix or len(args.mode or []) > 1:
            parser.error("Live tasks use one shared retrieval configuration.")

    dataset, corpus = load_dataset(args.dataset)
    if args.extraction == "blocks":
        corpus = {name: ingest_pdf(ROOT / row["file"], layout="blocks")
                  for name, row in dataset["documents"].items()}
    config = ChunkConfig(args.chunk_size, args.overlap)
    started = perf_counter()
    embeddings = create_embeddings()
    report = {
        "task": args.task, "dataset": dataset["name"], "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "extraction": args.extraction,
        "fixture_ids": {name: raw["document_id"] for name, raw in dataset["documents"].items()},
        "question_count": len(dataset["questions"]), "embedding_model": MODEL_NAME, "embedding_revision": MODEL_REVISION,
        "python": platform.python_version(), "platform": platform.platform(),
        "embedding_init_ms": (perf_counter() - started) * 1000, "cold_reranker_ms": None,
        "model_initialization_ms": {}, "provider_setup_errors": [], "retrieval": [], "live": [],
    }
    if (args.task == "retrieval" and (args.matrix or "hybrid-rerank" in (args.mode or MODES))) or "hybrid-rerank" in (args.mode or []):
        started = perf_counter()
        load_reranker(DEFAULT_RERANK_MODEL)
        report["cold_reranker_ms"] = (perf_counter() - started) * 1000
    modes = args.mode or (MODES if args.task == "retrieval" else ["semantic"])
    def options(mode):
        return SearchOptions(mode, cutoffs[-1], cutoffs[-1] if mode == "semantic" else args.candidates,
                             1 if mode == "semantic" else args.semantic_weight,
                             0 if mode == "semantic" else args.keyword_weight, DEFAULT_RERANK_MODEL)
    if args.task != "retrieval":
        report["chunking"] = {"strategy": args.strategy, **asdict(config)}
        started = perf_counter()
        index, _ = make_index(corpus, embeddings, args.strategy, config)
        report["index_ms"] = (perf_counter() - started) * 1000
        generation_run(index, dataset, options(modes[0]), providers, args.output, report)
    else:
        experiments = [(f"baseline-{mode}", args.strategy, config, options(mode)) for mode in modes]
        if args.matrix:
            hybrid = options("hybrid")
            for strategy in ("fixed", "recursive"):
                for mode in MODES:
                    experiments.append((f"{strategy}-160-{mode}", strategy, ChunkConfig(160, 30), options(mode)))
            experiments += [
                ("recursive-no-overlap", "recursive", ChunkConfig(160, 0), hybrid),
                ("recursive-weight-2-to-1", "recursive", ChunkConfig(160, 30),
                 replace(hybrid, semantic_weight=2, keyword_weight=1)),
                ("recursive-shallow-pool", "recursive", ChunkConfig(160, 30),
                 replace(options("hybrid-rerank"), candidate_k=cutoffs[-1])),
                ("recursive-short-filtered", "recursive", ChunkConfig(65, 10), hybrid),
                ("recursive-short-unfiltered", "recursive", ChunkConfig(65, 10), replace(hybrid, filter_page_labels=False)),
            ]
        indexes = {}
        for name, strategy, chunking, selected in experiments:
            key = (strategy, chunking)
            if key not in indexes:
                started = perf_counter()
                index, docs = make_index(corpus, embeddings, strategy, chunking)
                indexes[key] = (index, docs, (perf_counter() - started) * 1000)
            index, docs, index_ms = indexes[key]
            result = retrieval_run(index, dataset["questions"], selected, cutoffs, docs)
            report["retrieval"].append({
                **result, "name": name, "strategy": strategy, "chunking": asdict(chunking),
                "options": asdict(selected), "index_ms": index_ms, "indexed_chunks": len(docs),
                "page_label_chunks": sum(bool(PAGE_LABEL.fullmatch(doc.page_content.strip())) for doc in docs),
            })
            print(name, result["aggregate"], flush=True)
            save_report(report, args.output)
    save_report(report, args.output)


if __name__ == "__main__":
    main()
