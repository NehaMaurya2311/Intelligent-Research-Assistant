import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pymupdf
from fastapi.testclient import TestClient
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from research_assistant.api.app import create_app
from research_assistant.rag.papers import COMPARISON_FIELDS, SUMMARY_QUERIES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MISSING_ID = "a" * 64


class APITests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", clear=True)
        env.start()
        self.addCleanup(env.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.index = Chroma(collection_name=f"test-api-{uuid4().hex}",
                            embedding_function=DeterministicFakeEmbedding(size=24))
        self.addCleanup(self.index.delete_collection)
        self.settings = {"API_BENCHMARK_DIR": directory.name, "GROQ_API_KEY": "secret-test-key"}
        self.app = create_app(self.settings, index_factory=lambda: self.index)
        self.client = self.enterContext(TestClient(self.app, base_url="http://localhost"))

    def send_pdf(self, name, data=None, client=None):
        if data is None:
            data = (EXAMPLES / name).read_bytes()
        return (client or self.client).post("/documents/upload", files={"files": (name, data, "application/pdf")})

    def add_papers(self):
        response = self.client.post("/documents/upload", files=[
            ("files", (name, (EXAMPLES / name).read_bytes(), "application/pdf"))
            for name in ("synthetic-loam-study.pdf", "synthetic-clay-study.pdf")
        ])
        self.assertEqual(response.status_code, 201, response.text)
        return [item["document_id"] for item in response.json()["files"]]

    def mock_model(self, reply):
        model = RunnableLambda(lambda prompt: AIMessage(content=reply(prompt) if callable(reply) else reply))
        model.model_name = "fixture-model"
        return patch("research_assistant.api.service.initialize_model", return_value=(model, "groq", 0))

    def test_health_swagger_and_openapi(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertIn("Swagger UI", self.client.get("/docs").text)
        paths = self.client.get("/openapi.json").json()["paths"]
        self.assertEqual(len(paths), 9)
        self.assertIn("multipart/form-data", paths["/documents/upload"]["post"]["requestBody"]["content"])

    def test_provider_availability_does_not_expose_credentials(self):
        response = self.client.get("/providers")
        body = response.json()
        self.assertEqual(body["default_provider"], "groq")
        providers = {row["provider"]: row for row in body["providers"]}
        self.assertEqual(set(providers), {"groq", "gemini", "openai", "anthropic", "ollama"})
        self.assertTrue(providers["groq"]["credentials_configured"])
        self.assertFalse(providers["openai"]["credentials_configured"])
        self.assertFalse(providers["ollama"]["credentials_required"])
        self.assertNotIn("secret-test-key", response.text)

    def test_duplicate_and_filename_sanitization(self):
        data = (EXAMPLES / "sample-research.pdf").read_bytes()
        created = self.send_pdf("../outside?.pdf", data)
        self.assertEqual(created.status_code, 201, created.text)
        file = created.json()["files"][0]
        self.assertEqual(file["filename"], "outside_.pdf")
        duplicate = self.send_pdf("different.pdf", data)
        self.assertEqual(duplicate.status_code, 200)
        self.assertEqual(duplicate.json()["files"][0]["status"], "duplicate")
        listing = self.client.get("/documents").json()
        self.assertEqual(len(listing), 1)
        self.assertEqual(listing[0]["filename"], file["filename"])
        self.assertEqual(listing[0]["indexed_pages"], [1, 2])
        self.assertEqual(self.client.get(f"/documents/{file['document_id']}").json(), listing[0])

    def test_invalid_empty_corrupt_and_unsupported_uploads(self):
        for name, data, code, status in [
            ("x.txt", b"text", 415, "unsupported_type"), ("x.pdf", b"", 422, "empty"),
            ("x.pdf", b"forged", 422, "invalid_pdf"), ("x.pdf", b"%PDF-1.7\ninvalid", 422, "invalid_pdf"),
        ]:
            with self.subTest(data=data):
                response = self.send_pdf(name, data)
                self.assertEqual(response.status_code, code, response.text)
                self.assertEqual(response.json()["error"]["code"], status)
        self.assertEqual(self.client.get("/documents").json(), [])

    def test_upload_size_limits(self):
        app = create_app({"API_MAX_UPLOAD_BYTES": "200", "API_MAX_REQUEST_BYTES": "500"}, index_factory=lambda: self.index)
        with TestClient(app, base_url="http://localhost") as client:
            per_file = self.send_pdf("big.pdf", b"x"*201, client)
            self.assertEqual(per_file.status_code, 413, per_file.text)
            self.assertEqual(per_file.json()["error"]["code"], "too_large")
            whole_request = self.send_pdf("big.pdf", b"x"*600, client)
            self.assertEqual(whole_request.status_code, 413, whole_request.text)
            self.assertEqual(whole_request.json()["error"]["code"], "too_large")
            # Content-Length is absent, so the streaming byte counter must enforce the cap.
            streamed = client.post("/documents/upload", headers={
                "Content-Type": "multipart/form-data; boundary=b",
            }, content=iter([
                b'--b\r\nContent-Disposition: form-data; name="files"; filename="big.pdf"\r\n\r\n',
                b"x" * 600, b"\r\n--b--\r\n",
            ]))
            self.assertEqual(streamed.status_code, 413, streamed.text)
            self.assertEqual(streamed.json()["error"]["code"], "too_large")

    def test_scan_requires_ocr_and_is_not_indexed(self):
        with pymupdf.open() as source, pymupdf.open() as scan:
            page = source.new_page()
            page.insert_text((72, 72), "Scanned fixture")
            scan_page = scan.new_page()
            scan_page.insert_image(scan_page.rect, pixmap=page.get_pixmap())
            response = self.send_pdf("scan.pdf", scan.tobytes())
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["file"]["ocr_pages"], [1])
        self.assertEqual(self.client.get("/documents").json(), [])

    def test_mixed_upload_returns_per_file_outcomes(self):
        response = self.client.post("/documents/upload", files=[
            ("files", ("sample.pdf", (EXAMPLES / "sample-research.pdf").read_bytes(), "application/pdf")),
            ("files", ("fake.pdf", b"not a PDF", "application/pdf")),
        ])
        self.assertEqual(response.status_code, 207)
        self.assertEqual([x["status"] for x in response.json()["files"]], ["ok", "invalid_pdf"])

    def test_hybrid_selected_documents_and_deletion(self):
        loam, clay = self.add_papers()
        with self.mock_model("The study reports findings [S1]."):
            first = self.client.post("/query", json={
                "question": "rainfall and soil moisture", "document_ids": [clay],
                "mode": "hybrid", "top_k": 2, "candidate_k": 4,
            })
            self.assertEqual(first.status_code, 200, first.text)
            result = first.json()
            self.assertEqual(result["model"], "fixture-model")
            self.assertEqual(result["retrieval"]["candidate_k"], 4)
            self.assertEqual({d["metadata"]["document_id"] for d in result["sources"].values()}, {clay})
            self.assertEqual(result["citations"], ["S1"])
            self.assertEqual(self.client.delete(f"/documents/{clay}").status_code, 204)
            self.assertEqual(self.client.get(f"/documents/{clay}").status_code, 404)
            self.assertEqual(self.client.post("/query", json={"question": "rainfall", "document_ids": [clay]}).status_code, 404)
            after = self.client.post("/query", json={"question": "soil moisture", "mode": "hybrid"})
            self.assertEqual({d["metadata"]["document_id"] for d in after.json()["sources"].values()}, {loam})

    def test_query_filters_a_multi_document_selection(self):
        loam, clay = self.add_papers()
        self.send_pdf("sample-research.pdf")
        with self.mock_model("Cited answer [S1]."):
            response = self.client.post("/query", json={"question": "soil moisture", "document_ids": [loam, clay], "top_k": 4})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual({d["metadata"]["document_id"] for d in response.json()["sources"].values()}, {loam, clay})

    @patch("research_assistant.retrieval.advanced.load_reranker")
    def test_query_scope_is_enforced_in_all_modes(self, load):
        load.return_value.score.side_effect = lambda pairs: list(range(len(pairs)))
        loam, clay = self.add_papers()
        with self.mock_model("The study reports findings [S1]."):
            for mode in ("semantic", "hybrid", "hybrid-rerank"):
                with self.subTest(mode=mode):
                    body = {"mode": mode, "question": "What are the soil moisture findings?", "top_k": 10}
                    scoped = self.client.post("/query", json={**body, "document_ids": [clay]})
                    entire = self.client.post("/query", json=body)
                    for response, expected in ((scoped, {clay}), (entire, {loam, clay})):
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertEqual({source["metadata"]["document_id"]
                                          for source in response.json()["sources"].values()}, expected)

    def test_blocks_upload_preserves_ids_pages_and_exact_offsets(self):
        from research_assistant.ingestion.pdf import ingest_pdf

        filename = "synthetic-loam-study.pdf"
        report = ingest_pdf(EXAMPLES / filename, layout="blocks")
        app = create_app({**self.settings, "API_PDF_LAYOUT": "blocks"}, index_factory=lambda: self.index)
        with TestClient(app, base_url="http://localhost") as client:
            response = self.send_pdf(filename, client=client)
            self.assertEqual(response.status_code, 201, response.text)
            self.assertEqual(response.json()["files"][0]["document_id"], report.document_id)
            rows = self.index.get(include=["documents", "metadatas"])
            for text, metadata in zip(rows["documents"], rows["metadatas"], strict=True):
                page = report.pages[metadata["page_number"] - 1]
                self.assertEqual(text, page.text[metadata["start"]:metadata["end"]])

    def test_summarize_and_compare_preserve_schemas_and_nulls(self):
        loam, clay = self.add_papers()
        def reply(prompt):
            groups = json.loads(prompt.to_messages()[-1].content.split("\n", 1)[1])
            labels = [group["passages"][0]["label"] for group in groups]
            if len(labels) == 1:
                return json.dumps({**dict.fromkeys(SUMMARY_QUERIES), "title": f"Clay study [{labels[0]}]"})
            paired = [f"Study evidence [{label}]" for label in labels]
            table = {field: paired for field in COMPARISON_FIELDS}
            table["evaluation_metrics"] = [paired[0], None]
            return json.dumps({
                **table, "similarities": [], "differences": [], "conflicting_findings": [],
                "synthesis": [f"Reported comparison: Both studies evaluated models [{labels[0]}] [{labels[1]}]."],
            })
        with self.mock_model(reply):
            summary = self.client.post("/summarize", json={"document_id": clay})
            compare = self.client.post("/compare", json={"document_ids": [loam, clay]})
        self.assertEqual(summary.status_code, 200, summary.text)
        self.assertIsNone(summary.json()["summary"]["evaluation_metrics"])
        self.assertEqual(compare.status_code, 200, compare.text)
        self.assertEqual(compare.json()["status"], "complete")
        row = next(row for row in compare.json()["comparison_table"] if row["field"] == "evaluation_metrics")
        self.assertIsNone(row["cells"][clay])

    def test_incomplete_comparison_is_flagged_and_invalid_report_is_rejected(self):
        loam, clay = self.add_papers()
        empty = {field: [None, None] for field in COMPARISON_FIELDS}
        empty.update(similarities=[], differences=[], conflicting_findings=[], synthesis=[])
        with self.mock_model(json.dumps(empty)):
            response = self.client.post("/compare", json={"document_ids": [loam, clay]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "incomplete")
        self.assertTrue(response.json()["warnings"])
        with self.mock_model("{}"):
            response = self.client.post("/compare", json={"document_ids": [loam, clay]})
        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(response.json()["error"]["code"], "invalid_report")

    def test_citation_rejection_suppresses_invalid_answer(self):
        self.send_pdf("sample-research.pdf")
        with self.mock_model("Invented evidence [S999]."):
            response = self.client.post("/query", json={"question": "soil moisture"})
        self.assertEqual(response.json()["status"], "invalid_citations")
        self.assertNotIn("Invented evidence", response.text)
        self.assertEqual(response.json()["citations"], [])

    def test_invalid_request_and_missing_credentials(self):
        for payload in ({"question": " ", "unexpected": "private-data"},
                        {"question": "ok", "mode": "hybrid", "top_k": 3, "candidate_k": 1},
                        {"question": "ok", "provider": "unsupported"}):
            response = self.client.post("/query", json=payload)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("private-data", response.text)
        self.assertEqual(self.client.post("/compare", json={"document_ids": [MISSING_ID]*2}).status_code, 422)
        missing = self.client.post("/query", json={"question": "ok", "provider": "openai", "model": "test"})
        self.assertEqual(missing.status_code, 503)
        self.assertIn("OPENAI_API_KEY", missing.json()["error"]["message"])

    def test_rate_limit_and_internal_errors_are_redacted(self):
        self.send_pdf("sample-research.pdf")
        class RateError(Exception):
            status_code = 429
        for error, status in [(RateError("secret upstream key"), 429), (RuntimeError("secret traceback"), 500)]:
            with patch("research_assistant.api.service.answer_question", side_effect=error), self.mock_model("unused"):
                response = self.client.post("/query", json={"question": "soil moisture"})
            self.assertEqual(response.status_code, status, response.text)
            self.assertNotIn("secret", response.text)

    def test_evaluation_returns_saved_reports_and_partial_status(self):
        self.assertEqual(self.client.get("/evaluation/results").status_code, 404)
        (self.root / "retrieval").mkdir()
        (self.root / "retrieval" / "results.json").write_text('{"retrieval":[{"aggregate":{"3":{"recall":0.75}}}]}')
        response = self.client.get("/evaluation/results")
        self.assertEqual(response.json()["status"], "partial")
        self.assertEqual(response.json()["retrieval"]["retrieval"][0]["aggregate"]["3"]["recall"], .75)
        (self.root / "providers").mkdir()
        (self.root / "providers" / "results.json").write_text('{"live":[]}')
        self.assertEqual(self.client.get("/evaluation/results").json()["status"], "complete")

    def test_cross_origin_mutation_is_rejected(self):
        response = self.client.post("/query", headers={"Origin": "https://elsewhere.example"}, json={"question": "ok"})
        self.assertEqual(response.status_code, 403)

    def test_request_model_override_does_not_change_default_provider(self):
        self.send_pdf("sample-research.pdf")
        self.settings["GOOGLE_API_KEY"] = "another-local-secret"
        def adapter(**kwargs):
            model = RunnableLambda(lambda _: AIMessage(content="A source-backed answer [S1]."))
            model.model_name = kwargs["model"]
            return model
        packages = {
            "langchain_google_genai": SimpleNamespace(ChatGoogleGenerativeAI=adapter),
            "langchain_groq": SimpleNamespace(ChatGroq=adapter),
        }
        with patch("research_assistant.rag.providers.import_module", side_effect=packages.__getitem__):
            gemini = self.client.post("/query", json={"question": "soil", "provider": "gemini", "model": "fixture-gemini"})
            default = self.client.post("/query", json={"question": "soil"})
        self.assertEqual((gemini.json()["provider"], gemini.json()["model"]), ("gemini", "fixture-gemini"))
        self.assertEqual((default.json()["provider"], default.json()["model"]), ("groq", "openai/gpt-oss-20b"))
        self.assertNotIn("LLM_MODEL", os.environ)
        self.assertNotIn("LLM_PROVIDER", os.environ)
