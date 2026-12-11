"""Score ranked evidence against PDF-grounded annotations."""

import json
import re
from pathlib import Path
from statistics import mean, median

from research_assistant.ingestion import ingest_pdf
from research_assistant.rag.pipeline import INSUFFICIENT_ANSWER, validated_citations

ROOT = Path(__file__).resolve().parents[2]
DATASET = Path(__file__).with_name("synthetic_v1.json")


def normalized(text):
    return " ".join(text.casefold().split())


def load_dataset(path=DATASET):
    dataset = json.loads(Path(path).read_text(encoding="utf-8"))
    corpus = {name: ingest_pdf(ROOT / row["file"]) for name, row in dataset["documents"].items()}
    for name, report in corpus.items():
        if report.document_id != dataset["documents"][name]["document_id"] or not report.pages:
            raise ValueError(f"Fixture {name} did not match the dataset fingerprint.")
    seen = set()
    for row in dataset["questions"]:
        if not all(row.get(key, "").strip() for key in ("id", "question", "category", "expected_answer")):
            raise ValueError("Each question requires a nonempty ID, text, category, and expected answer.")
        if row["id"] in seen:
            raise ValueError(f"Duplicate question ID {row['id']}.")
        seen.add(row["id"])
        if type(row["answerable"]) is not bool or row["answerable"] != bool(row["evidence"]):
            raise ValueError(f"Inconsistent answerability for {row['id']}.")
        refs = set()
        for item in row["evidence"]:
            report = corpus.get(item["document"])
            page = item["page"]
            quote = normalized(item["quote"])
            key = (item["document_id"], page, quote)
            if (
                report is None or report.document_id != item["document_id"] or not quote
                or type(page) is not int or not 1 <= page <= len(report.pages)
                or quote not in normalized(report.pages[page - 1].text) or key in refs
            ):
                raise ValueError(f"Invalid or duplicate source annotation for {row['id']}.")
            refs.add(key)
    if not seen:
        raise ValueError("The benchmark has no questions.")
    return dataset, corpus


def evidence_hits(document, evidence):
    text = normalized(document.page_content)
    return {
        position for position, ref in enumerate(evidence)
        if document.metadata.get("document_id") == ref["document_id"]
        and document.metadata.get("page_number") == ref["page"]
        and normalized(ref["quote"]) in text
    }


def retrieval_metrics(documents, evidence, k):
    if k < 1:
        raise ValueError("k must be positive.")
    if not evidence:
        return None
    seen = set()
    covered = set()
    relevant = 0
    first = 0
    for rank, doc in enumerate(documents[:k], 1):
        chunk_id = doc.metadata.get("chunk_id") or doc.id
        identity = chunk_id or (doc.metadata.get("document_id"), doc.metadata.get("page_number"), doc.page_content)
        if identity in seen:
            continue  # Duplicates occupy their actual slots and receive no credit.
        seen.add(identity)
        hits = evidence_hits(doc, evidence)
        if hits:
            covered.update(hits)
            relevant += 1
            first = first or rank
    return {
        "precision": relevant / k,
        "recall": len(covered) / len(evidence),
        "mrr": 1 / first if first else 0.0,
        "hit_rate": float(bool(first)),
        "all_evidence": len(covered) == len(evidence),
    }


def evaluate_answer(question, answer):
    labels = validated_citations(answer.answer, answer.sources) if answer.status == "answered" else None
    cited = [answer.sources[label] for label in labels or ()]
    hits = set().union(*(evidence_hits(doc, question["evidence"]) for doc in cited))
    annotated_pages = {(item["document_id"], item["page"]) for item in question["evidence"]}
    expected_numbers = question.get("exact_values") or (
        re.findall(r"\d+(?:\.\d+)?", question["expected_answer"]) if question.get("category") == "numerical" else []
    )
    return {
        "status": answer.status,
        "correct_abstention": (
            answer.status == "insufficient_context" and answer.answer == INSUFFICIENT_ANSWER
            if not question["answerable"] else None
        ),
        "citation_labels_valid": bool(labels) if answer.status == "answered" else (
            False if answer.status == "invalid_citations" else None
        ),
        "cited_expected_page_fraction": (
            mean((doc.metadata.get("document_id"), doc.metadata.get("page_number")) in annotated_pages for doc in cited)
            if cited and annotated_pages else None
        ),
        "cited_evidence_fraction": len(hits) / len(question["evidence"]) if question["answerable"] else None,
        "exact_values_present": (
            all(re.search(r"(?<![\w.])" + re.escape(value) + r"(?!\d|\.\d)", answer.answer)
                for value in expected_numbers) if expected_numbers else None
        ),
    }


def timing_summary(values):
    values = list(values)
    return {"n": len(values), "mean_ms": mean(values), "median_ms": median(values)} if values else None
