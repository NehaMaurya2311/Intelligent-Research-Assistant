"""Exercise the Streamlit workspace against mocked HTTP responses."""

import unittest
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

from research_assistant.ui import api_client
from research_assistant.ui.reports import comparison_csv, comparison_html


FIRST, SECOND = "a" * 64, "b" * 64
DOCUMENTS = [
    {"document_id": FIRST, "filename": "Loam.pdf", "indexed_pages": [1, 2], "chunk_count": 3},
    {"document_id": SECOND, "filename": "Clay.pdf", "indexed_pages": [1], "chunk_count": 1},
]
RESULT = {
    "status": "answered", "provider": "groq", "model": "mock", "latency_ms": 120,
    "retrieval": {"mode": "semantic", "top_k": 3}, "warnings": [],
    "answer": "Shade reduced heat. [S1]", "citations": ["S1"],
    "sources": {
        label: {"metadata": {"filename": doc["filename"], "document_id": doc["document_id"],
                             "page_number": 1, "chunk_id": label}, "page_content": "Fixture excerpt"}
        for label, doc in zip(("S1", "S2"), DOCUMENTS)
    },
}
COMPARISON = {
    "papers": DOCUMENTS, "comparison_table": [
        {"field": "methodology", "cells": {FIRST: "Trial [S1]", SECOND: None}},
    ],
    "synthesis": ["The studies used different conditions. [S1] [S2]"],
}


class FrontendTests(unittest.TestCase):
    def setUp(self):
        self.routes = {
            ("GET", "/health"): {"status": "ok"},
            ("GET", "/documents"): DOCUMENTS,
            ("GET", "/providers"): {"default_provider": "groq", "providers": [
                {"provider": "groq", "adapter_installed": True, "credentials_configured": True,
                 "default_model_configured": True},
                {"provider": "openai", "adapter_installed": False, "credentials_configured": False,
                 "default_model_configured": False},
            ]},
            ("GET", "/evaluation/results"): {"retrieval": {"question_count": 2, "fixture_ids": ["test"],
                "retrieval": [{"name": "fixed", "strategy": "fixed", "chunking": {"chunk_size": 500, "overlap": 80},
                    "options": {"mode": "semantic"}, "aggregate": {"3": {"precision": 0.3, "recall": 0.5,
                        "mrr": 0.8, "hit_rate": 0.7}}, "cached_retrieval": {"median_ms": 3}}]}},
            ("POST", "/query"): RESULT,
            ("POST", "/documents/upload"): {"files": [
                {"filename": "Loam.pdf", "status": "ok", "indexed_chunks": 3},
                {"filename": "Clay.pdf", "status": "duplicate"},
            ]},
            ("GET", f"/documents/{FIRST}"): DOCUMENTS[0],
            ("DELETE", f"/documents/{FIRST}"): None,
            ("POST", "/summarize"): {**RESULT, "status": "complete", "papers": DOCUMENTS[:1],
                                     "summary": {"title": "Loam [S1]", "datasets": None}},
            ("POST", "/compare"): {**RESULT, **COMPARISON, "status": "incomplete"},
        }
        self.http = self.enterContext(patch.object(api_client, "request", side_effect=self.respond))
        self.app = AppTest.from_file("../research_assistant/ui/app.py", default_timeout=15)

    def respond(self, method, path, **kwargs):
        response = self.routes[method, path]
        if isinstance(response, Exception):
            raise response
        return response

    def page(self, name):
        self.app.button(key=f"nav_{name}").click().run()
        self.assertFalse(self.app.exception)

    def test_offline_displays_recovery(self):
        self.routes["GET", "/health"] = api_client.APIError("Could not reach the backend.")
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.warning[0].value, "Could not reach the backend.")
        self.assertEqual(self.http.call_count, 1)

    def test_chat_source_selection_and_no_repeated_requests(self):
        self.app.run()
        self.page("ask_ai")
        self.app.multiselect(key="ask_documents").set_value([FIRST]).run()
        self.app.chat_input[0].set_value("What changed?").run()
        self.assertFalse(self.app.exception)
        self.assertIn("Cited sources", str([item.value for item in self.app.markdown]))
        self.assertIn("[S2] · Clay.pdf · page 1", [item.label for item in self.app.expander])
        self.http.assert_called_with("POST", "/query", json={
            "question": "What changed?", "provider": "groq", "mode": "semantic", "top_k": 3,
            "document_ids": [FIRST],
        })
        self.app.number_input(key="top_k").set_value(5).run()
        self.page("overview")
        self.page("ask_ai")
        self.assertIn("Shade reduced heat. [S1]", [item.value for item in self.app.markdown])
        self.assertEqual(sum(call.args == ("POST", "/query") for call in self.http.call_args_list), 1)
        self.app.selectbox(key="provider_select").set_value("openai").run()
        self.assertTrue(self.app.chat_input[0].proto.disabled)

    def test_selected_scope_and_abstention_are_preserved_across_modes(self):
        self.routes["POST", "/query"] = {
            **RESULT, "status": "insufficient_context", "citations": [], "answer": "Old abstention wording",
        }
        self.app.run()
        self.page("ask_ai")
        for mode in ("semantic", "hybrid", "hybrid-rerank"):
            with self.subTest(mode=mode):
                self.app.selectbox(key="retrieval_mode").set_value(mode).run()
                self.app.multiselect(key="ask_documents").set_value([FIRST, SECOND]).run()
                self.app.chat_input[0].set_value(f"Question about {mode}").run()
                payload = self.http.call_args.kwargs["json"]
                self.assertEqual(payload["mode"], mode)
                self.assertEqual(payload["document_ids"], [FIRST, SECOND])
        self.app.multiselect(key="ask_documents").set_value([]).run()
        self.app.chat_input[0].set_value("Whole library question").run()
        self.assertNotIn("document_ids", self.http.call_args.kwargs["json"])
        self.assertTrue(any("Insufficient supporting evidence was found" in node.value for node in self.app.info))
        self.assertNotIn("Old abstention wording", [node.value for node in self.app.markdown])

    def test_upload_details_and_confirmed_delete(self):
        self.app.run()
        self.page("document_library")
        self.app.file_uploader[0].set_value([
            ("Loam.pdf", b"%PDF-mock-a", "application/pdf"), ("Clay.pdf", b"%PDF-mock-b", "application/pdf"),
        ]).run()
        self.app.button(key="index_pdfs").click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("3 chunks indexed", self.app.success[0].value)
        self.assertTrue(any("Already indexed" in item.value for item in self.app.info))
        self.app.selectbox(key="library_document").set_value(FIRST).run()
        remove = next(button for button in self.app.button if button.label == "Remove document")
        self.assertTrue(remove.proto.disabled)
        self.app.checkbox[0].check().run()
        self.routes["GET", "/documents"] = DOCUMENTS[1:]
        next(button for button in self.app.button if button.label == "Remove document").click().run()
        self.assertFalse(self.app.exception)
        self.http.assert_any_call("DELETE", f"/documents/{FIRST}")

    def test_summary_comparison_and_saved_charts(self):
        self.app.run()
        self.page("summarize")
        self.app.selectbox(key="summary_document").set_value(FIRST).run()
        self.app.button(key="generate_summary").click().run()
        self.assertIn("*Not reported*", [item.value for item in self.app.markdown])
        self.page("compare_papers")
        self.app.multiselect(key="compare_documents").set_value([FIRST, SECOND]).run()
        self.app.button(key="generate_comparison").click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("Incomplete comparison", [item.value for item in self.app.warning])
        self.assertFalse(self.app.get("download_button"))
        self.assertIn("Not reported", comparison_html(COMPARISON))
        self.assertIn("Trial [S1],Not reported", comparison_csv(COMPARISON))
        self.page("evaluation")
        self.assertEqual(len(self.app.get("plotly_chart")), 5)
        self.assertIn("Retrieval quality at K=3", [item.value for item in self.app.subheader])


class APIClientTests(unittest.TestCase):
    def test_api_error_sanitizes_backend_detail(self):
        with patch.object(httpx.Client, "request", return_value=httpx.Response(
            429, json={"error": {"code": "provider_rate", "message": "internal detail"}},
        )):
            with self.assertRaisesRegex(api_client.APIError, "rate limit") as error:
                api_client.request("POST", "/query")
        self.assertNotIn("internal detail", str(error.exception))
