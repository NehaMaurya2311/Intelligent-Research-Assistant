import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from langchain_core.documents import Document

from research_assistant.ingestion import Chunk, ChunkConfig, Page, ingest_pdf
from research_assistant.retrieval.documents import chunks_to_documents, split_pages_recursively

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample-research.pdf"


class DocumentTests(unittest.TestCase):
    def test_adapter_preserves_every_chunk_field(self):
        chunk = Chunk("chunk-1", "document-1", "example.pdf", 2, 5, 11, "sample")
        document, = chunks_to_documents(iter([chunk]))
        self.assertIsInstance(document, Document)
        self.assertEqual(document.id, chunk.chunk_id)
        self.assertEqual({"text": document.page_content, **document.metadata}, asdict(chunk))
        self.assertEqual(chunks_to_documents([]), [])

    def test_recursive_chunks_keep_pages_and_exact_offsets(self):
        result = ingest_pdf(SAMPLE)
        config = ChunkConfig(45, 10)
        documents = split_pages_recursively(result.pages, config)
        self.assertEqual({doc.metadata["page_number"] for doc in documents}, {1, 2})
        self.assertEqual(len({doc.id for doc in documents}), len(documents))
        self.assertEqual(documents, split_pages_recursively(result.pages, config))
        fixed_ids = {chunk.chunk_id for chunk in ingest_pdf(SAMPLE, config).chunks}
        self.assertFalse(fixed_ids.intersection(doc.id for doc in documents))
        for doc in documents:
            meta = doc.metadata
            page = result.pages[meta["page_number"] - 1]
            self.assertEqual(doc.page_content, page.text[meta["start"]:meta["end"]])
            self.assertLessEqual(len(doc.page_content), config.chunk_size)
            self.assertEqual(meta["document_id"], result.document_id)
            self.assertEqual(meta["filename"], SAMPLE.name)
            self.assertEqual(meta["chunk_id"], doc.id)

    def test_recursive_split_prefers_word_breaks_and_skips_blank_pages(self):
        pages = [
            Page("id", "words.pdf", 1, "alpha beta gamma delta", False),
            Page("id", "words.pdf", 2, " \n ", False),
        ]
        documents = split_pages_recursively(pages, ChunkConfig(12, 0))
        self.assertEqual([doc.page_content.strip() for doc in documents], ["alpha beta", "gamma delta"])
        self.assertEqual([doc.metadata["page_number"] for doc in documents], [1, 1])


class PersistentIndexTests(unittest.TestCase):
    def run_in_process(self, code: str, directory: str) -> dict:
        # Separate processes prove persistence and release Chroma file handles on Windows.
        process = subprocess.run(
            [sys.executable, "-c", code, directory, str(SAMPLE)],
            capture_output=True, text=True, encoding="utf-8", cwd=ROOT, timeout=90,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads(process.stdout)

    def test_reopen_upsert_filter_and_citation_round_trip(self):
        setup = """
import json
import sys
from langchain_core.embeddings import DeterministicFakeEmbedding
from research_assistant.retrieval.index import open_index

index = open_index(sys.argv[1], DeterministicFakeEmbedding(size=16), create={create})
"""
        with tempfile.TemporaryDirectory() as directory:
            writer = self.run_in_process(setup.format(create=True) + """
from research_assistant.ingestion import ingest_pdf
from research_assistant.retrieval.documents import chunks_to_documents
from research_assistant.retrieval.index import index_documents
documents = chunks_to_documents(ingest_pdf(sys.argv[2]).chunks)
first_count = index_documents(index, documents + documents)
second_count = index_documents(index, documents)
print(json.dumps({"counts": [first_count, second_count], "expected": documents[0].model_dump()}))
""", directory)
            reader = self.run_in_process(setup.format(create=False) + """
from research_assistant.ingestion import ingest_pdf
from research_assistant.retrieval.documents import chunks_to_documents
target = chunks_to_documents(ingest_pdf(sys.argv[2]).chunks)[0]
retriever = index.as_retriever(search_kwargs={"k": 1, "filter": {
    "document_id": target.metadata["document_id"]
}})
excluded = index.as_retriever(search_kwargs={"filter": {"document_id": "unknown"}})
print(json.dumps({
    "ids": index.get()["ids"],
    "hits": [doc.model_dump() for doc in retriever.invoke(target.page_content)],
    "excluded": len(excluded.invoke(target.page_content)),
}))
""", directory)
        self.assertEqual(writer["counts"], [2, 2])
        self.assertEqual(len(reader["ids"]), 2)
        self.assertEqual(reader["hits"], [writer["expected"]])
        self.assertEqual(reader["excluded"], 0)
