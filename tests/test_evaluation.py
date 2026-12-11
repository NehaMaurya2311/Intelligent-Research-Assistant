import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from research_assistant.evaluation.__main__ import report_checks, run_case
from research_assistant.evaluation.metrics import DATASET, evaluate_answer, load_dataset, retrieval_metrics
from research_assistant.evaluation.reports import save_report
from research_assistant.rag.papers import COMPARISON_FIELDS
from research_assistant.rag.pipeline import Answer, INSUFFICIENT_ANSWER
from research_assistant.rag.providers import invoke_model
from research_assistant.retrieval.advanced import SearchOptions

REFS = [
    {"document_id": "a", "page": 1, "quote": "lower reading"},
    {"document_id": "b", "page": 2, "quote": "outdoor rainfall"},
]


def document(chunk_id, paper, page, content):
    return Document(id=chunk_id, page_content=content,
                    metadata={"document_id": paper, "page_number": page, "chunk_id": chunk_id})


FIRST = document("first", "a", 1, "Lower\n reading")
SECOND = document("second", "b", 2, "Outdoor rainfall")
WRONG = document("wrong", "a", 1, "Only the expected page")


class EvaluationTests(unittest.TestCase):
    def test_precision_recall_mrr_and_hit_rate(self):
        scores = retrieval_metrics([WRONG, FIRST, SECOND], REFS, 3)
        self.assertEqual(scores, {"precision": 2/3, "recall": 1, "mrr": .5, "hit_rate": 1, "all_evidence": True})
        self.assertEqual(retrieval_metrics([FIRST, SECOND], REFS, 1)["recall"], .5)

    def test_duplicate_occupies_slot_without_credit(self):
        scores = retrieval_metrics([FIRST, FIRST, SECOND], REFS, 2)
        self.assertEqual((scores["precision"], scores["recall"]), (.5, .5))
        self.assertFalse(scores["all_evidence"])

    def test_empty_and_unanswerable_are_distinct(self):
        self.assertEqual(retrieval_metrics([], REFS, 3)["mrr"], 0)
        self.assertEqual(retrieval_metrics([], REFS, 3)["hit_rate"], 0)
        self.assertIsNone(retrieval_metrics([FIRST], [], 3))
        self.assertTrue(evaluate_answer({"answerable": False, "evidence": []},
                                       Answer("insufficient_context", INSUFFICIENT_ANSWER))["correct_abstention"])

    def test_citation_label_page_and_evidence_are_separate(self):
        row = {"answerable": True, "evidence": REFS, "exact_values": ["3.2", "4.7"]}
        scores = evaluate_answer(row, Answer("answered", "13.2 and 4.7 [S1]", {"S1": WRONG}))
        self.assertTrue(scores["citation_labels_valid"])
        self.assertEqual(scores["cited_expected_page_fraction"], 1)
        self.assertEqual(scores["cited_evidence_fraction"], 0)
        self.assertFalse(scores["exact_values_present"])
        self.assertFalse(evaluate_answer(row, Answer("answered", "Unknown [S2]", {"S1": FIRST}))["citation_labels_valid"])

    def test_dataset_validates_pdf_fingerprints_and_quote_locations(self):
        dataset, _ = load_dataset()
        self.assertEqual(len(dataset["questions"]), 36)
        dataset["questions"][0]["evidence"][0]["quote"] = "made up quotation"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(dataset), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "annotation"):
                load_dataset(path)
        self.assertTrue(DATASET.is_file())

    def test_schema_valid_comparison_can_still_be_incomplete(self):
        report = {
            "comparison_table": [{"field": field, "cells": {"a": "Known claim [S1]", "b": None}}
                                 for field in COMPARISON_FIELDS],
            "sources": {"S1": FIRST.model_dump()}, "synthesis": [],
            "similarities": [], "differences": [], "conflicting_findings": [],
        }
        checks = report_checks(report, ["a", "b"])
        self.assertTrue(checks["schema_valid"])
        self.assertTrue(checks["expected_nulls"]["clay_evaluation_metrics"])
        self.assertFalse(checks["deterministic_checks_passed"])

    def test_failed_provider_response_is_logged_without_raw_details(self):
        class PrivateFailure(Exception):
            status_code = 503

        def fail(_):
            raise PrivateFailure("secret response payload")

        options = SearchOptions("semantic", 1, 1, 1, 0, "unused")
        result = run_case(
            "report-error", lambda _: invoke_model(RunnableLambda(fail), {}, 0),
            "gemini", "mock", 0, options, None,
        )
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["checks"]["schema_valid"])
        self.assertEqual(result["model_calls"][0]["error"], "server")
        self.assertNotIn("secret response", str(result))

    def test_reports_are_machine_and_human_readable(self):
        scores = retrieval_metrics([FIRST], REFS, 1)
        report = {
            "dataset": "synthetic", "question_count": 1, "embedding_model": "test", "embedding_revision": "test",
            "embedding_init_ms": 1, "cold_reranker_ms": None,
            "retrieval": [{"name": "local", "aggregate": {"1": {"n": 1, **scores}}}], "live": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            save_report(report, directory)
            self.assertEqual(json.loads((Path(directory) / "results.json").read_text())["dataset"], "synthetic")
            self.assertIn("local,1,1,1.0,0.5", (Path(directory) / "retrieval.csv").read_text())
            self.assertIn("Manual review rubric", (Path(directory) / "report.md").read_text(encoding="utf-8"))
