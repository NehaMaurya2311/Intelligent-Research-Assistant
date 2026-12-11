"""Index local PDFs and search them by meaning."""

import argparse
import json
import logging
import os
from pathlib import Path

from dotenv import dotenv_values

from research_assistant.ingestion import ChunkConfig, IngestionStatus, ingest_pdfs

from .advanced import MODES, SearchOptions, retrieve, search_details
from .documents import chunks_to_documents, split_pages_recursively
from .index import create_embeddings, index_documents, open_index

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=os.getenv("RESEARCH_CHROMA_DIR", "data/chroma"))
    parser.add_argument("--strategy", choices=("fixed", "recursive"), default="fixed")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=100)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("index", help="Extract and index one or more PDFs.")
    add.add_argument("pdfs", nargs="+", type=Path)
    delete = commands.add_parser("delete", help="Delete all chunks for one PDF fingerprint.")
    delete.add_argument("document_id")
    search = commands.add_parser("search", help="Search an existing index.")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=3)
    search.add_argument("--document-id", help="Limit matches to one PDF fingerprint.")
    search.add_argument("--mode", choices=MODES)
    search.add_argument("--details", action="store_true", help="Show rankings, scores, and latency.")
    args = parser.parse_args()
    try:
        config = ChunkConfig(args.chunk_size, args.overlap)
    except ValueError as error:
        parser.error(str(error))
    if args.command == "search" and (args.top_k < 1 or not args.query.strip()):
        parser.error("Search requires a nonempty query and a positive top-k.")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        if args.command == "index":
            results = ingest_pdfs(args.pdfs, config)
            if args.strategy == "fixed":
                documents = chunks_to_documents(chunk for result in results for chunk in result.chunks)
            else:
                documents = split_pages_recursively(
                    (page for result in results for page in result.pages), config
                )
            if documents:
                index = open_index(args.store, create_embeddings(), strategy=args.strategy, config=config)
                print(f"Indexed {index_documents(index, documents)} unique chunks.")
            else:
                logger.error("No searchable text was found in the supplied PDFs.")
            return int(not documents or any(result.status != IngestionStatus.OK for result in results))

        index = open_index(
            args.store, create_embeddings(), strategy=args.strategy, config=config, create=False
        )
        if args.command == "delete":
            index.delete(where={"document_id": args.document_id})
            print("Deleted chunks matching the document ID.")
            return 0

        options = SearchOptions.from_settings(
            dotenv_values(".env", interpolate=False), mode=args.mode, top_k=args.top_k
        )
        result = retrieve(index, args.query, options, args.document_id)
        output = search_details(result) if args.details else [doc.model_dump() for doc in result.documents]
        print(json.dumps(output, indent=2))
        return 0
    except Exception as error:
        # At the CLI boundary, report failures from the model, disk, or vector store.
        logger.error("%s failed (%s): %s", args.command, type(error).__name__, error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
