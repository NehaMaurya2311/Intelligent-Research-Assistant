"""Replay the four Phase 9.1 cases against the public, fingerprinted PDFs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from langchain_core.runnables import RunnableLambda

from research_assistant.ingestion import ChunkConfig, ingest_pdf
from research_assistant.rag.pipeline import answer_question
from research_assistant.rag.providers import MODEL_TRACE, initialize_model, model_error_message
from research_assistant.retrieval.advanced import DEFAULT_RERANK_MODEL, MODES, SearchOptions, load_reranker, retrieve, search_details
from research_assistant.retrieval.index import create_embeddings

from .__main__ import make_index
from .metrics import ROOT, evaluate_answer, load_dataset, retrieval_metrics

DATASET = Path(__file__).with_name("research_papers_v1.json")
FREE_MODELS = {"groq": "openai/gpt-oss-20b", "gemini": "gemini-3.5-flash-lite"}
CASE_IDS = ("contribution", "bleu", "layers", "bitcoin")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", choices=("sorted", "blocks"), default="sorted")
    parser.add_argument("--mode", choices=MODES, default="hybrid-rerank")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--live", choices=tuple(FREE_MODELS), nargs="+")
    parser.add_argument("--case", choices=CASE_IDS, action="append", help="Replay only the selected case(s).")
    parser.add_argument("--confirmed-free", action="store_true")
    args = parser.parse_args()
    if args.live and not args.confirmed_free:
        parser.error("Confirm the selected accounts remain on their free plans before using --live.")
    if not 1 <= args.top_k <= args.candidates <= 100:
        parser.error("Require 1 <= top-k <= candidates <= 100.")
    # The JSON includes excerpts and raw responses. Require an ignored local destination.
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "data"):
        parser.error("Save diagnostics under the ignored data directory.")
    output.parent.mkdir(parents=True, exist_ok=True)

    dataset, corpus = load_dataset(DATASET)
    if args.layout == "blocks":
        corpus = {name: ingest_pdf(ROOT / info["file"], layout="blocks")
                  for name, info in dataset["documents"].items()}
    started = perf_counter()
    embeddings = create_embeddings()
    embedding_ms = (perf_counter() - started) * 1000
    strategy = "scholarly" if args.layout == "blocks" else "fixed"
    index, docs = make_index(corpus, embeddings, strategy, ChunkConfig())
    transformer = corpus["transformer"].document_id
    cases = [case for case in dataset["questions"] if case["id"] in (args.case or CASE_IDS)]
    options = SearchOptions(args.mode, args.top_k, args.top_k if args.mode == "semantic" else args.candidates,
                            1.0, 0.0 if args.mode == "semantic" else 1.0, DEFAULT_RERANK_MODEL)
    report = {"layout": args.layout, "embedding_init_ms": embedding_ms, "retrieval": [], "live": []}
    selected_results = {}
    for case in cases:
        for ids in (None, [transformer]):
            result = retrieve(index, case["question"], options, document_ids=ids)
            if ids:
                if not result.documents or any(doc.metadata["document_id"] not in ids for doc in result.documents):
                    raise RuntimeError("Scoped retrieval returned empty results or evidence outside the selected paper.")
                selected_results[case["id"]] = result
            report["retrieval"].append({
                "case": case["id"], "scope": ids, "timings_ms": result.timings_ms,
                "metrics": retrieval_metrics(result.documents, case["evidence"], args.top_k),
                **search_details(result),
            })
    # Measure what each tokenizer sees before any model call. The cross-encoder
    # takes a question and a passage, so the pair uses the shared length budget.
    embedding_model = embeddings._client
    report["embedding_truncation"] = {
        "limit": embedding_model.max_seq_length,
        "chunks_over_limit": sum(len(ids) > embedding_model.max_seq_length for ids in
                                 embedding_model.tokenizer([doc.page_content for doc in docs],
                                                           truncation=False)["input_ids"]),
        "chunk_count": len(docs),
    }
    if args.mode == "hybrid-rerank":
        reranker = load_reranker(options.rerank_model).client
        pairs = [(case["question"], doc.page_content)
                 for case in cases for doc, _ in selected_results[case["id"]].fused]
        ids = reranker.tokenizer([query for query, _ in pairs], [text for _, text in pairs],
                                 truncation=False)["input_ids"]
        report["reranker_truncation"] = {
            "limit": reranker.max_seq_length,
            "pairs_over_limit": sum(len(tokens) > reranker.max_seq_length for tokens in ids),
            "pair_count": len(ids),
        }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not args.live:
        return
    settings = dotenv_values(".env", interpolate=False)
    for provider in dict.fromkeys(args.live):
        try:
            model, _, _ = initialize_model(settings, max_tokens=1024, provider_override=provider,
                                           model_override=FREE_MODELS[provider])
        except Exception as error:
            report["live"].append({"provider": provider, "error": model_error_message(error, provider)})
            continue
        for case in cases:
            trace, diagnostics = [], []
            token = MODEL_TRACE.set(trace)
            search = selected_results[case["id"]]
            try:
                answer = answer_question(case["question"], RunnableLambda(lambda _: search.documents),
                                         model, diagnostics=diagnostics)
                row = {"answer": answer.answer, "citations": answer.citations,
                       "checks": evaluate_answer(case, answer),
                       "sources": {label: doc.model_dump() for label, doc in answer.sources.items()}}
            except Exception as error:
                row = {"error": model_error_message(error, provider)}
            finally:
                MODEL_TRACE.reset(token)
            report["live"].append({
                "provider": provider, "model": FREE_MODELS[provider], "case": case["id"],
                "response": row, "model_calls": trace, "diagnostics": diagnostics,
            })
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
