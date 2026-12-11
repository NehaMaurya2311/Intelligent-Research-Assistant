"""Ask a question, summarize a paper, or compare papers in an existing index."""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values
from langchain_core.runnables import RunnableLambda

from research_assistant.ingestion import ChunkConfig
from research_assistant.retrieval.advanced import MODES, SearchOptions, retrieve
from research_assistant.retrieval.index import create_embeddings, open_index

from .papers import PaperOutputError, paper_report
from .pipeline import answer_question, validate_question
from .providers import ModelConfigurationError, initialize_model, model_error_message


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--summarize", metavar="DOCUMENT_ID")
    tasks.add_argument("--compare", metavar="DOCUMENT_ID", nargs="+")
    parser.add_argument("--paper-output", choices=("auto", "json"))
    parser.add_argument("--store", type=Path)
    parser.add_argument("--strategy", choices=("fixed", "recursive"), default="fixed")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--document-id", help="Limit retrieval to one PDF fingerprint.")
    args = parser.parse_args()

    paper_ids = [args.summarize] if args.summarize is not None else args.compare
    if args.compare is not None and len(args.compare) < 2:
        parser.error("Comparison requires at least two distinct document IDs.")
    if paper_ids is not None and (
        args.question is not None or args.document_id is not None
        or any(not paper.strip() for paper in paper_ids) or len(set(paper_ids)) != len(paper_ids)
    ):
        parser.error("Select distinct, nonempty paper IDs without a question or --document-id.")
    try:
        question = validate_question(args.question) if paper_ids is None else None
        config = ChunkConfig(args.chunk_size, args.overlap)
        settings = dotenv_values(".env", interpolate=False)
        top_k = args.top_k if args.top_k is not None else int(
            os.getenv("RESEARCH_RAG_TOP_K") or settings.get("RESEARCH_RAG_TOP_K") or "3"
        )
        if not 1 <= top_k <= 20:
            raise ValueError("RAG top-k must be from 1 to 20.")
        options = SearchOptions.from_settings(settings, mode=args.mode, top_k=top_k)
        paper_output = args.paper_output or os.getenv("RESEARCH_PAPER_OUTPUT") or settings.get("RESEARCH_PAPER_OUTPUT") or "auto"
        if paper_ids is not None and paper_output not in ("auto", "json"):
            raise ValueError("Invalid paper output mode.")
    except ValueError:
        # Do not echo malformed environment values.
        parser.error("Check your question, chunk settings, and retrieval configuration.")
    except OSError:
        print("Could not read the local .env file.", file=sys.stderr)
        return 1

    directory = args.store or os.getenv("RESEARCH_CHROMA_DIR") or settings.get("RESEARCH_CHROMA_DIR") or "data/chroma"
    provider = "groq"
    try:
        model, provider, max_retries = initialize_model(settings, max_tokens=2400 if paper_ids is not None else 1024)
        index = open_index(directory, create_embeddings(), strategy=args.strategy, config=config, create=False)
        if paper_ids is not None:
            report = paper_report(
                paper_ids, lambda query, paper_id: retrieve(index, query, options, paper_id).documents,
                model, output_mode=paper_output, max_retries=max_retries,
            )
            print(json.dumps(report, indent=2))
            return 0
        retriever = RunnableLambda(lambda query: retrieve(index, query, options, args.document_id).documents)
        result = answer_question(question, retriever, model, max_retries=max_retries)
    except (PaperOutputError, ModelConfigurationError) as error:
        message = str(error)
    except Exception as error:
        # Exception details from provider clients can include sensitive request data.
        message = model_error_message(error, provider) or (
            "RAG failed. Check the index path, chunk settings, selected document IDs, and local embedding model."
        )
    else:
        print(json.dumps({
            "status": result.status,
            "answer": result.answer,
            "citations": result.citations,
            "sources": {label: doc.model_dump() for label, doc in result.sources.items()},
        }, indent=2))
        return int(result.status == "invalid_citations")
    print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
