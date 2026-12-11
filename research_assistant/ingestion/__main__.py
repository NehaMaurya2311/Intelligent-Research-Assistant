"""Display extracted text and chunk metadata for local PDFs."""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from .chunking import ChunkConfig
from .models import IngestionStatus
from .pdf import ingest_pdfs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="+", type=Path)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()
    try:
        config = ChunkConfig(args.chunk_size, args.overlap)
    except ValueError as error:
        parser.error(str(error))

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = ingest_pdfs(args.pdfs, config)
    print(json.dumps([asdict(result) for result in results], indent=2))
    return int(any(result.status != IngestionStatus.OK for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
