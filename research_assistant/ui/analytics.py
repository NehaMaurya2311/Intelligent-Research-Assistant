"""Show saved benchmark data from the backend without rerunning experiments."""

import plotly.graph_objects as go
import streamlit as st

METRICS = {
    "precision": "Precision", "recall": "Recall", "mrr": "MRR",
    "hit_rate": "Hit rate", "all_evidence": "Full evidence",
}
COLORS = ["#4F46E5", "#059669", "#6366F1", "#0E7490", "#9333EA", "#B45309"]


def retrieval_rows(report):
    rows = []
    for run in (report or {}).get("retrieval", []):
        median = (run.get("cached_retrieval") or {}).get("median_ms")
        for cutoff, scores in run["aggregate"].items():
            rows.append({
                "Configuration": run["name"], "Chunking": run["strategy"],
                "Chunk size": run["chunking"]["chunk_size"], "Overlap": run["chunking"]["overlap"],
                "Mode": run["options"]["mode"], "K": int(cutoff),
                "Median retrieval (ms)": median,
                **{label: scores.get(key) for key, label in METRICS.items()},
            })
    return rows


def provider_outcome(task):
    checks = task.get("checks") or {}
    if task["status"] == "failed":
        return "Failed"
    if task["id"].startswith("report-"):
        return "Complete" if checks.get("deterministic_checks_passed") else "Incomplete"
    if checks.get("correct_abstention") is not None:
        return "Complete" if checks["correct_abstention"] else "Abstention check failed"
    if checks.get("status") == "invalid_citations":
        return "Citation rejected"
    if checks.get("status") != "answered":
        return "Incomplete"
    if checks.get("exact_values_present") is False or checks.get("cited_evidence_fraction") != 1:
        return "Incomplete"
    return "Complete"


def provider_rows(report):
    return [{
        "Provider": task["provider"], "Model": task["model"], "Case": task["id"],
        "Outcome": provider_outcome(task), "Wall time (ms)": task.get("end_to_end_ms"),
        "Model time (ms)": task.get("generation_ms"),
        "Evidence coverage": (task.get("checks") or {}).get("cited_evidence_fraction"),
        "Valid citation labels": (task.get("checks") or {}).get("citation_labels_valid"),
        "Correct abstention": (task.get("checks") or {}).get("correct_abstention"),
        "Expected values present": (task.get("checks") or {}).get("exact_values_present"),
        "Note": task.get("error"),
    } for task in (report or {}).get("live", [])]


def figure(traces, *, x="", y="", height=390, percent_y=False, grouped=False):
    chart = go.Figure(traces)
    chart.update_layout(
        height=height, margin=dict(l=12, r=16, t=20, b=20),
        xaxis_title=x, yaxis_title=y, barmode="group" if grouped else "relative",
        legend=dict(orientation="h", y=1.12), colorway=COLORS,
    )
    if percent_y:
        chart.update_yaxes(tickformat=".0%", range=[0, 1.06])
    return chart


def plot(chart, key):
    st.plotly_chart(chart, width="stretch", key=key, config={"displaylogo": False})


def retrieval_dashboard(rows):
    if not rows:
        st.info("No saved retrieval configurations are available.")
        return
    names = list(dict.fromkeys(row["Configuration"] for row in rows))
    cutoffs = sorted({row["K"] for row in rows})
    left, right = st.columns([3, 1])
    chosen = left.multiselect("Retrieval configurations", names, default=names, key="evaluation_runs")
    cutoff = right.selectbox("Top-k", cutoffs, index=cutoffs.index(3) if 3 in cutoffs else 0)
    selected = [row for row in rows if row["Configuration"] in chosen]
    current = [row for row in selected if row["K"] == cutoff]
    if not current:
        st.info("Choose at least one configuration with results at this cutoff.")
        return

    quality, latency, chunking = st.tabs(["Retrieval quality", "Latency and trade-offs", "Chunking and data"])
    with quality:
        st.subheader(f"Retrieval quality at K={cutoff}")
        plot(figure([
            go.Bar(name=label, x=[row["Configuration"] for row in current], y=[row[label] for row in current])
            for label in ("Precision", "Recall", "MRR", "Hit rate")
        ], y="Score", percent_y=True, grouped=True, height=450), "retrieval_quality")
        st.subheader("Recall across top-k values")
        plot(figure([
            go.Scatter(
                name=name, mode="lines+markers",
                x=[row["K"] for row in points], y=[row["Recall"] for row in points],
            )
            for name in chosen
            if (points := sorted((row for row in selected if row["Configuration"] == name), key=lambda row: row["K"]))
        ], x="Top-k", y="Recall", percent_y=True), "recall_by_k")

    with latency:
        timed = [row for row in current if row["Median retrieval (ms)"] is not None]
        if not timed:
            st.info("No retrieval timings are recorded for these configurations.")
        else:
            st.subheader("Cached median retrieval time")
            plot(figure([go.Bar(
                x=[row["Median retrieval (ms)"] for row in timed],
                y=[row["Configuration"] for row in timed], orientation="h",
            )], x="Milliseconds", height=max(380, len(timed) * 28)), "retrieval_latency")
            st.subheader("Recall versus retrieval time")
            plot(figure([go.Scatter(
                x=[row["Median retrieval (ms)"] for row in timed], y=[row["Recall"] for row in timed],
                text=[row["Configuration"] for row in timed], mode="markers",
                marker={"size": 12}, hovertemplate="%{text}<br>%{x:.1f} ms · %{y:.1%}<extra></extra>",
            )], x="Cached median (ms)", y="Recall", percent_y=True), "quality_latency")
        st.caption("Saved medians measure retrieval with models already loaded. They are rank-run timings shared by the reported K values.")

    with chunking:
        st.subheader("Recall by chunking configuration")
        plot(figure([
            go.Bar(
                name=strategy,
                x=[f"{row['Chunk size']} / {row['Overlap']} · {row['Configuration']}" for row in current if row["Chunking"] == strategy],
                y=[row["Recall"] for row in current if row["Chunking"] == strategy],
            )
            for strategy in sorted({row["Chunking"] for row in current})
        ], x="Chunk size / overlap · experiment", y="Recall", percent_y=True, grouped=True, height=470), "chunking")
        st.dataframe(current, width="stretch", hide_index=True)


def provider_dashboard(report):
    rows = provider_rows(report)
    if not rows:
        st.info("No saved provider runs are available.")
        return
    st.subheader("Saved provider tasks")
    st.caption("Outcomes reflect deterministic checks. A completed check does not establish factual accuracy.")
    st.dataframe(rows, width="stretch", hide_index=True)
    complete = [task for task in report["live"] if provider_outcome(task) == "Complete"
                and task.get("end_to_end_ms") is not None]
    grouped = {}
    for task in complete:
        # Compare successful repeats only when both case and retrieval settings match.
        key = (task["id"], tuple(sorted((task.get("retrieval") or {}).items())))
        grouped.setdefault(key, []).append(task)
    comparable = [tasks for tasks in grouped.values()
                  if len(tasks) >= 2 and len({task["provider"] for task in tasks}) == len(tasks)]
    if not comparable:
        st.info("There are no matched, completed tasks with timing data across providers.")
        return
    plot(figure([
        go.Bar(name=model, x=[task["id"] for tasks in comparable for task in tasks if task["model"] == model],
               y=[task["end_to_end_ms"] for tasks in comparable for task in tasks if task["model"] == model])
        for model in sorted({task["model"] for tasks in comparable for task in tasks})
    ], y="Estimated end-to-end (ms)", grouped=True), "provider_timing")
    st.caption("Only matched completed tasks are charted. These are saved individual observations, including any retries.")


def evaluation_view(saved):
    retrieval = saved.get("retrieval") or {}
    providers = saved.get("providers") or {}
    stats = st.columns(3)
    dataset = retrieval or providers
    stats[0].metric("Benchmark questions", dataset.get("question_count", "—"))
    stats[1].metric("Fixture documents", len(dataset["fixture_ids"]) if "fixture_ids" in dataset else "—")
    stats[2].metric("Retrieval configurations", len(retrieval["retrieval"]) if "retrieval" in retrieval else "—")
    st.caption(dataset.get("dataset", "Saved benchmark"))
    st.caption("Synthetic fixtures · Retrieval recall measures evidence coverage. Answer checks are reported separately.")
    retrieval_view, providers_view = st.tabs(["Retrieval experiments", "Provider results"])
    with retrieval_view:
        retrieval_dashboard(retrieval_rows(retrieval))
    with providers_view:
        provider_dashboard(providers)
    if saved.get("missing"):
        st.info("Saved results unavailable for " + ", ".join(saved["missing"]) + ".")
    if saved.get("limitations"):
        st.caption(saved["limitations"])
