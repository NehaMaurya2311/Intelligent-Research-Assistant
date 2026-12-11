"""Write benchmark results in JSON, CSV, and Markdown."""

import csv
import json
from pathlib import Path
from statistics import mean, median


def save_report(report, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = [
        {"experiment": run["name"], "k": k, **scores}
        for run in report["retrieval"] for k, scores in run["aggregate"].items()
    ]
    if rows:
        with (destination / "retrieval.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if report["live"]:
        fields = ["provider", "model", "id", "status", "generation_ms", "retry_delay_ms", "end_to_end_ms", "retries", "error"]
        with (destination / "generation.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(report["live"])
    lines = [
        "# Synthetic RAG benchmark", "", f"Dataset: {report['dataset']} ({report['question_count']} questions).",
        f"Embedding model: `{report['embedding_model']}` at `{report['embedding_revision']}`.",
        f"Embedding initialization: {report['embedding_init_ms']:.1f} ms.",
    ]
    if report["cold_reranker_ms"] is not None:
        lines.append(f"Cold reranker initialization: {report['cold_reranker_ms']:.1f} ms.")
    if rows:
        lines += [
            "", "## Retrieval", "",
            "| Experiment | K | Precision | Recall | MRR@K | Hit rate | Full evidence |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {row['experiment']} | {row['k']} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['mrr']:.3f} | {row['hit_rate']:.3f} | {row['all_evidence']:.3f} |"
            for row in rows if row["n"]
        ]
        lines += [
            "", "Precision counts relevant returned chunks divided by K. Recall counts covered annotated evidence units divided by all units. "
            "MRR@K is the mean reciprocal rank of the first relevant chunk within K. Hit rate is the fraction with any hit. "
            "Full evidence requires all units. Hits require a matching document, page, and normalized quotation in one chunk.",
            "", "Duplicates consume slots without extra credit. Unanswerable questions are listed separately in JSON. "
            "Latency stages and the first query are recorded per configuration. The vector stage includes encoding the query.",
        ]
    if report["live"]:
        lines += ["", "## Generation and structured reports", "",
                  "| Provider | Model | Case | Outcome | Model ms | Retry ms | Wall ms |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: |"]
        for row in report["live"]:
            outcome = row.get("error") or row["checks"].get("status") or (
                "deterministic checks passed" if row["checks"].get("deterministic_checks_passed") else "incomplete checks"
            )
            lines.append(f"| {row['provider']} | {row['model']} | {row['id']} | {outcome} | "
                         f"{row['generation_ms']:.0f} | {row['retry_delay_ms']:.0f} | {row['end_to_end_ms']:.0f} |")
        lines += ["", "| Provider/model | Returned tasks | Mean model ms | Median model ms |",
                  "| --- | ---: | ---: | ---: |"]
        for key in report["model_initialization_ms"]:
            values = [row["generation_ms"] for row in report["live"]
                      if row["status"] == "returned" and f"{row['provider']}/{row['model']}" == key]
            if values:
                lines.append(f"| {key} | {len(values)} | {mean(values):.0f} | {median(values):.0f} |")
        lines += ["", "See JSON for shared retrieval timings, end-to-end wall time, call statuses, token usage when exposed, "
                  "citation checks, and explicit nulls. Report schema validity and citation ownership are structural checks."]
    lines += [
        "", "## Manual review rubric", "",
        "- Correctness and relevance: pass if the answer responds to the question and agrees with the expected answer. "
        "Partial means the core answer is right but incomplete. Fail means a substantive conflict or an irrelevant answer.",
        "- Faithfulness: independently check every material claim against the supplied context. "
        "Check dataset, test conditions, and scope. Flag generalized or numerical comparisons that the papers cannot establish.",
        "- Citation support: open each cited passage. Pass only when the citations jointly support all material facts. "
        "Matching a label, paper, or page alone is insufficient.",
        "- Missing information: check expected nulls and abstentions. Mark failed API calls as unavailable and incomplete reports as incomplete.",
        "", "This small synthetic corpus and live subset do not estimate general accuracy. A quote split across chunks can be missed by the strict citation coverage metric.",
    ]
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
