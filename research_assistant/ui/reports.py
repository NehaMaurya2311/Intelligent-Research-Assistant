"""Render cited answers and export structured reports without changing their content."""

import csv
import io
import json
import re
from html import escape

import streamlit as st

SOURCE_LABEL = re.compile(r"\[(S[1-9][0-9]*)\]")
FIELD_NAMES = {
    "title": "Research title", "objectives": "Research objectives",
    "problem_statement": "Problem statement", "methodology": "Methodology",
    "algorithms_and_techniques": "Algorithms and techniques", "datasets": "Datasets",
    "experimental_setup": "Experimental setup", "evaluation_metrics": "Evaluation metrics",
    "key_findings": "Key findings", "limitations": "Limitations",
    "conclusions": "Conclusions", "future_research": "Future research",
}
REPORT_GROUPS = {
    "synthesis": "Synthesis", "similarities": "Similarities",
    "differences": "Differences", "conflicting_findings": "Conflicting findings",
}


def label_for(field):
    return FIELD_NAMES.get(field, field.replace("_", " ").capitalize())


def cite_labels(texts):
    return list(dict.fromkeys(label for text in texts if text for label in SOURCE_LABEL.findall(text)))


def sources(result, cited):
    rows = result.get("sources") or {}
    cited_set = set(cited)
    for group, labels in (
        ("Cited sources", [label for label in cited if label in rows]),
        ("Other retrieved passages", [label for label in rows if label not in cited_set]),
    ):
        if not labels:
            continue
        st.markdown(f"**{group}**")
        for label in labels:
            source = rows[label]
            meta = source["metadata"]
            with st.expander(f"[{label}] · {meta['filename']} · page {meta['page_number']}", icon=":material/article:"):
                st.text(source["page_content"])
                st.caption(f"Document {meta['document_id']} · Chunk {meta['chunk_id']}")


def run_details(result):
    retrieval = result.get("retrieval") or {}
    details = [
        f"{result['provider'].capitalize()} · {result['model']}",
        f"{retrieval['mode']} · top-{retrieval['top_k']}" if retrieval else "",
        f"{result['latency_ms'] / 1000:.2f} s" if result.get("latency_ms") is not None else "",
    ]
    st.caption("   /   ".join(detail for detail in details if detail))
    if retrieval and retrieval["mode"] != "semantic":
        st.caption(
            f"Candidates: {retrieval['candidate_k']} · "
            f"Semantic / keyword weights: {retrieval['semantic_weight']} / {retrieval['keyword_weight']}"
            + (f" · Reranker: {retrieval['rerank_model']}" if retrieval.get("rerank_model") else "")
        )
    for warning in result.get("warnings", []):
        st.warning(warning)


def answer_view(result):
    if result["status"] == "invalid_citations":
        st.warning("Citation validation failed. The answer was withheld.")
    elif result["status"] == "insufficient_context":
        st.info("Insufficient supporting evidence was found in the retrieved passages to answer this question.")
    else:
        st.markdown(result["answer"])
    run_details(result)
    sources(result, result.get("citations", []))


def comparison_columns(result):
    papers = result["papers"]
    return [paper["filename"] for paper in papers], [
        [label_for(row["field"]), *[
            row["cells"].get(paper["document_id"]) for paper in papers
        ]]
        for row in result["comparison_table"]
    ]


def comparison_html(result):
    names, rows = comparison_columns(result)
    header = "".join(f'<th scope="col">{escape(col)}</th>' for col in ["Research dimension", *names])
    body = "".join("<tr>" + "".join(
        '<td class="rq-not-reported">Not reported</td>' if value is None else f"<td>{escape(value)}</td>"
        for value in row
    ) + "</tr>" for row in rows)
    return f'<div class="rq-table-wrap"><table class="rq-table"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def markdown_report(result):
    lines = []
    if "summary" in result:
        lines += ["# Paper summary", "", result["papers"][0]["filename"], ""]
        for field, value in result["summary"].items():
            lines += [f"## {label_for(field)}", "", value if value is not None else "Not reported", ""]
    else:
        names, rows = comparison_columns(result)

        def table_line(values):
            return "| " + " | ".join(
                ("Not reported" if value is None else value).replace("|", "\\|").replace("\n", " ")
                for value in values
            ) + " |"

        lines += ["# Paper comparison", "", table_line(["Dimension", *names]), table_line(["---"] * (len(names) + 1))]
        lines += [table_line(row) for row in rows] + [""]
        for field, title in REPORT_GROUPS.items():
            if result.get(field):
                lines += [f"## {title}", "", *[f"- {claim}" for claim in result[field]], ""]
    lines += ["## Evidence", ""]
    for label, source in result.get("sources", {}).items():
        meta = source["metadata"]
        lines += [f"### [{label}] {meta['filename']}, page {meta['page_number']}", "",
                  source["page_content"], ""]
    return "\n".join(lines)


def comparison_csv(result):
    names, rows = comparison_columns(result)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    for row in [["Research dimension", *names], *rows]:
        cells = ["Not reported" if value is None else value for value in row]
        # Prevent spreadsheet apps from treating untrusted text as a formula.
        writer.writerow(["'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value for value in cells])
    return output.getvalue()


def report_downloads(result, kind):
    if result["status"] != "complete":
        return
    columns = st.columns(3 if kind == "comparison" else 2)
    columns[0].download_button("Download Markdown", markdown_report(result), f"{kind}.md",
                               "text/markdown", on_click="ignore", icon=":material/download:")
    columns[1].download_button("Download JSON", json.dumps(result, indent=2), f"{kind}.json",
                               "application/json", on_click="ignore", icon=":material/download:")
    if kind == "comparison":
        columns[2].download_button("Download CSV", comparison_csv(result), "comparison.csv",
                                   "text/csv", on_click="ignore", icon=":material/download:")


def summary_view(result):
    st.subheader(result["papers"][0]["filename"])
    if result["status"] != "complete":
        st.warning("Incomplete summary")
    run_details(result)
    for field, value in result["summary"].items():
        with st.container(border=True):
            st.markdown(f"**{label_for(field)}**")
            st.markdown(value if value is not None else "*Not reported*")
    sources(result, cite_labels(result["summary"].values()))
    report_downloads(result, "summary")


def comparison_view(result):
    if result["status"] != "complete":
        st.warning("Incomplete comparison")
    run_details(result)
    st.caption("Read reported metrics with each study's dataset, methodology, and test conditions.")
    st.html(comparison_html(result))
    for field, title in REPORT_GROUPS.items():
        if result.get(field):
            st.subheader(title)
            for claim in result[field]:
                st.markdown(f"- {claim}")
    cells = [value for row in result["comparison_table"] for value in row["cells"].values()]
    claims = [claim for field in REPORT_GROUPS for claim in result.get(field, [])]
    sources(result, cite_labels([*cells, *claims]))
    report_downloads(result, "comparison")
