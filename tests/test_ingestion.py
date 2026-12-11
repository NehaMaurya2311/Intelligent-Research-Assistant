import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import pymupdf

from research_assistant.ingestion import (
    ChunkConfig,
    IngestionStatus,
    Page,
    chunk_page,
    ingest_pdf,
    ingest_pdfs,
)


class ChunkingTests(unittest.TestCase):
    def test_exact_windows_and_boundaries(self):
        page = Page("document-id", "paper.pdf", 2, "abcdefghij", False)
        chunks = chunk_page(page, ChunkConfig(4, 2))
        self.assertEqual([chunk.text for chunk in chunks], ["abcd", "cdef", "efgh", "ghij"])
        self.assertEqual([(chunk.start, chunk.end) for chunk in chunks],
                         [(0, 4), (2, 6), (4, 8), (6, 10)])
        self.assertEqual(len({chunk.chunk_id for chunk in chunks}), 4)
        self.assertTrue(all(chunk.page_number == 2 for chunk in chunks))

    def test_empty_text_and_zero_overlap(self):
        self.assertEqual(chunk_page(Page("id", "paper.pdf", 1, "  ", False)), ())
        page = Page("id", "paper.pdf", 1, "abcde", False)
        self.assertEqual([c.text for c in chunk_page(page, ChunkConfig(3, 0))], ["abc", "de"])

    def test_invalid_config(self):
        for size, overlap in [(0, 0), (4, 4), (4, -1)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                ChunkConfig(size, overlap)
        with self.assertRaises(TypeError):
            ChunkConfig(4.5, 0)


class PDFIngestionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def make_pdf(self, name, *page_contents, **save_options):
        path = self.root / name
        with pymupdf.open() as document:
            for content in page_contents:
                page = document.new_page()
                if content == "scan":
                    # A raster-only page made by rendering synthetic text.
                    with pymupdf.open() as source:
                        source_page = source.new_page()
                        source_page.insert_text((72, 72), "Synthetic scanned text")
                        page.insert_image(page.rect, pixmap=source_page.get_pixmap())
                elif content:
                    page.insert_text((72, 72), content)
            document.save(path, **save_options)
        return path

    def test_batch_keeps_input_order_and_continues_after_failures(self):
        first = self.make_pdf("one.PDF", "Alpha evidence.", "Beta evidence.")
        second = self.make_pdf("two.pdf", "Gamma evidence.")
        corrupt = self.root / "corrupt.pdf"
        corrupt.write_bytes(b"%PDF-1.7\ntruncated")
        with self.assertLogs("research_assistant.ingestion.pdf", "WARNING"):
            results = ingest_pdfs([first, corrupt, second], ChunkConfig(10, 2))
        self.assertEqual([result.status for result in results],
                         [IngestionStatus.OK, IngestionStatus.INVALID_PDF, IngestionStatus.OK])
        self.assertEqual([result.filename for result in results], ["one.PDF", "corrupt.pdf", "two.pdf"])
        document = results[0]
        self.assertEqual(document.document_id, sha256(first.read_bytes()).hexdigest())
        self.assertEqual([page.page_number for page in document.pages], [1, 2])
        self.assertEqual([page.text for page in document.pages], ["Alpha evidence.", "Beta evidence."])
        self.assertEqual({chunk.page_number for chunk in document.chunks}, {1, 2})
        for chunk in document.chunks:
            page = document.pages[chunk.page_number - 1]
            self.assertEqual(chunk.text, page.text[chunk.start:chunk.end])
            self.assertEqual(chunk.document_id, document.document_id)
            self.assertEqual(chunk.filename, first.name)

    def test_same_bytes_keep_ids_when_renamed(self):
        original = self.make_pdf("original.pdf", "Same page text.", "Same page text.")
        renamed = self.root / "copy.pdf"
        renamed.write_bytes(original.read_bytes())
        first, second = ingest_pdfs([original, renamed])
        self.assertEqual(first.document_id, second.document_id)
        ids = [chunk.chunk_id for chunk in first.chunks]
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual(ids, [chunk.chunk_id for chunk in second.chunks])
        self.assertEqual(second.chunks[0].filename, "copy.pdf")

    def test_empty_blank_invalid_and_missing_inputs(self):
        empty = self.root / "empty.pdf"
        empty.touch()
        fake = self.root / "not-a-pdf.pdf"
        fake.write_text("plain text", encoding="utf-8")
        blank = self.make_pdf("blank.pdf", "")
        with self.assertLogs("research_assistant.ingestion.pdf", "WARNING"):
            results = ingest_pdfs([empty, blank, fake, self.root / "missing.pdf", self.root / "notes.txt"])
        self.assertEqual([result.status for result in results], [
            IngestionStatus.EMPTY, IngestionStatus.NO_TEXT, IngestionStatus.INVALID_PDF,
            IngestionStatus.IO_ERROR, IngestionStatus.INVALID_PDF,
        ])
        self.assertEqual(results[1].pages[0].text, "")
        self.assertFalse(results[1].pages[0].requires_ocr)

    def test_size_limit_includes_exact_boundary(self):
        path = self.make_pdf("limits.pdf", "Text.")
        size = path.stat().st_size
        with self.assertLogs("research_assistant.ingestion.pdf", "WARNING"):
            self.assertEqual(ingest_pdf(path, max_bytes=size - 1).status, IngestionStatus.TOO_LARGE)
        self.assertEqual(ingest_pdf(path, max_bytes=size).status, IngestionStatus.OK)
        with self.assertRaises(ValueError):
            ingest_pdf(path, max_bytes=0)

    def test_encrypted_pdfs_with_and_without_user_password(self):
        for user_password in ("read-secret", ""):
            with self.subTest(has_user_password=bool(user_password)):
                path = self.make_pdf(
                    f"locked-{bool(user_password)}.pdf", "Confidential text.",
                    encryption=pymupdf.PDF_ENCRYPT_AES_256,
                    owner_pw="owner-secret", user_pw=user_password,
                )
                with self.assertLogs("research_assistant.ingestion.pdf", "WARNING"):
                    result = ingest_pdf(path)
                self.assertEqual(result.status, IngestionStatus.ENCRYPTED)
                self.assertEqual(result.pages, ())

    def test_scan_only_and_mixed_documents(self):
        scan = self.make_pdf("image.pdf", "scan")
        mixed = self.make_pdf("mixed.pdf", "Readable text.", "", "scan", "More text.")
        with self.assertLogs("research_assistant.ingestion.pdf", "WARNING"):
            scan_result, mixed_result = ingest_pdfs([scan, mixed])
        self.assertEqual(scan_result.status, IngestionStatus.OCR_REQUIRED)
        self.assertTrue(scan_result.pages[0].requires_ocr)
        self.assertEqual(scan_result.chunks, ())
        self.assertEqual(mixed_result.status, IngestionStatus.PARTIAL)
        self.assertEqual([page.requires_ocr for page in mixed_result.pages], [False, False, True, False])
        self.assertEqual([chunk.page_number for chunk in mixed_result.chunks], [1, 4])

    def test_sample_fixture(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "sample-research.pdf"
        result = ingest_pdf(path, ChunkConfig(60, 10))
        self.assertEqual(result.status, IngestionStatus.OK)
        self.assertEqual(len(result.pages), 2)
        self.assertIn("soil moisture", result.pages[0].text)
        self.assertIn("citation", result.pages[1].text)
        self.assertGreater(len(result.chunks), 2)
