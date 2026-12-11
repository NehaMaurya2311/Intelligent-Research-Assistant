import unittest
from unittest.mock import patch

from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

from research_assistant.ingestion import Chunk, Page
from research_assistant.retrieval.advanced import (
    SearchOptions,
    load_reranker,
    reciprocal_rank_fusion,
    retrieve,
)
from research_assistant.retrieval.documents import chunks_to_documents, scholarly_documents
from research_assistant.retrieval.index import index_documents

FIRST, SECOND, THIRD = chunks_to_documents([
    Chunk("a1", "paper-a", "a.pdf", 1, 0, 22, "Shaded plots, moisture"),
    Chunk("b1", "paper-b", "b.pdf", 2, 0, 19, "Moisture evaporates"),
    Chunk("c1", "paper-c", "c.pdf", 3, 0, 14, "Citation notes"),
])


class AdvancedRetrievalTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.index = Chroma(
            collection_name="advanced-retrieval-tests",
            embedding_function=DeterministicFakeEmbedding(size=16),
        )
        self.addCleanup(self.index.delete_collection)
        index_documents(self.index, [FIRST, SECOND, THIRD])

    def test_bm25_handles_punctuation_case_and_no_matches(self):
        options = SearchOptions.from_settings({"RESEARCH_SEMANTIC_WEIGHT": "0"}, mode="hybrid", top_k=3)
        result = retrieve(self.index, "SHADED!", options)
        self.assertEqual(result.documents, [FIRST])
        self.assertIsInstance(result.keyword[0][1], float)
        self.assertEqual(retrieve(self.index, "volcano", options).documents, [])
        self.assertEqual(retrieve(self.index, "???", options).documents, [])

    def test_named_overview_prefers_the_indexed_abstract_within_scope(self):
        page = Page("paper-d", "A New Soil Study.pdf", 1,
                    "A New Soil Study\n\nAbstract\n\nThis trial tested water retention.", False)
        abstract, = scholarly_documents([page])
        index_documents(self.index, [abstract])
        options = SearchOptions.from_settings({}, mode="semantic", top_k=1)
        question = "What is the main contribution of A New Soil Study?"
        result = retrieve(self.index, question, options)
        self.assertEqual(result.documents, [abstract])
        self.assertEqual(result.abstract, abstract)
        self.assertEqual(retrieve(self.index, question, options, document_ids=["paper-a"]).documents, [FIRST])
        self.assertIsNone(retrieve(self.index, "How much water was retained?", options).abstract)

    def test_rrf_weights_and_duplicate_invariance(self):
        base = reciprocal_rank_fusion([([FIRST, SECOND], 2), ([THIRD, SECOND], 1)])
        duplicates = reciprocal_rank_fusion([([FIRST, FIRST, SECOND], 2), ([THIRD, SECOND], 1)])
        self.assertEqual(duplicates, base)
        self.assertEqual([doc.id for doc, _ in base], ["b1", "a1", "c1"])
        self.assertAlmostEqual(base[0][1], 3 / 62)

    @patch("research_assistant.retrieval.advanced.load_reranker")
    def test_page_label_is_filtered_and_semantic_candidates_are_refilled(self, load):
        footer, = chunks_to_documents([
            Chunk("footer", "paper-a", "a.pdf", 1, 100, 111, " \nPAGE 1 / 2"),
        ])
        index_documents(self.index, [footer])
        load.return_value.score.return_value = [0.5]
        for mode in ("semantic", "hybrid", "hybrid-rerank"):
            with self.subTest(mode=mode):
                options = SearchOptions.from_settings({"RESEARCH_CANDIDATE_K": "1"}, mode=mode, top_k=1)
                result = retrieve(self.index, footer.page_content, options, "paper-a")
                self.assertEqual(result.semantic, [FIRST])
                self.assertEqual(result.keyword, [])
                self.assertEqual(result.documents, [FIRST])
        load.return_value.score.assert_called_once_with([(footer.page_content, FIRST.page_content)])

    def test_substantive_text_with_page_label_and_its_metadata_are_preserved(self):
        passage, = chunks_to_documents([
            Chunk("mixed", "paper-m", "m.pdf", 2, 10, 49, "Page 2\nCalcium levels rose after dosing."),
        ])
        index_documents(self.index, [passage])
        options = SearchOptions.from_settings({}, mode="hybrid", top_k=1)
        result = retrieve(self.index, "calcium", options, "paper-m")
        self.assertEqual(result.documents, [passage])
        self.assertEqual(result.keyword[0][0].model_dump(), passage.model_dump())

    def test_filter_and_mutations_apply_to_both_retrievers(self):
        options = SearchOptions.from_settings({}, mode="hybrid", top_k=3)
        initial = retrieve(self.index, "moisture", options, "paper-a")
        self.assertEqual(initial.semantic, [FIRST])
        self.assertEqual([doc for doc, _ in initial.keyword], [FIRST])
        self.index.delete(where={"document_id": "paper-a"})
        deleted = retrieve(self.index, "moisture", options, "paper-a")
        self.assertEqual(deleted.semantic, [])
        self.assertEqual(deleted.keyword, [])
        index_documents(self.index, [FIRST, FIRST])
        restored = retrieve(self.index, "moisture", options, "paper-a")
        self.assertEqual(restored.semantic, [FIRST])
        self.assertEqual([doc for doc, _ in restored.keyword], [FIRST])
        self.assertEqual(restored.documents, [FIRST])

    @patch("research_assistant.retrieval.advanced.load_reranker")
    def test_rerank_bounds_candidates_and_preserves_every_field(self, load):
        options = SearchOptions.from_settings({
            "RESEARCH_CANDIDATE_K": "2", "RESEARCH_RERANK_MODEL": "example/model",
        }, mode="hybrid-rerank", top_k=1)
        load.return_value.score.return_value = [-3.0, 2.0]
        result = retrieve(self.index, "moisture", options)
        load.assert_called_once_with("example/model")
        load.return_value.score.assert_called_once_with([
            ("moisture", doc.page_content) for doc, _ in result.fused
        ])
        self.assertEqual(len(result.fused), 2)
        self.assertEqual(result.documents, [result.fused[1][0]])
        self.assertEqual(result.reranked[0], (result.fused[1][0], 2.0))
        expected = {doc.id: doc for doc in (FIRST, SECOND, THIRD)}[result.documents[0].id]
        self.assertEqual(result.documents[0].model_dump(), expected.model_dump())

    @patch("research_assistant.retrieval.advanced.load_reranker")
    def test_model_is_lazy_for_other_modes_and_empty_candidates(self, load):
        for mode in ("semantic", "hybrid", "hybrid-rerank"):
            options = SearchOptions.from_settings({}, mode=mode, top_k=1)
            retrieve(self.index, "moisture", options, "missing" if mode == "hybrid-rerank" else None)
        load.assert_not_called()

    @patch("research_assistant.retrieval.advanced.HuggingFaceCrossEncoder")
    def test_model_is_cached_per_name_on_cpu(self, constructor):
        load_reranker.cache_clear()
        self.addCleanup(load_reranker.cache_clear)
        self.assertIs(load_reranker("example/model"), load_reranker("example/model"))
        constructor.assert_called_once_with(model_name="example/model", model_kwargs={"device": "cpu"})
