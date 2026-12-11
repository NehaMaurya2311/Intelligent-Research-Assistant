"""Streamlit entry point for the ResearchIQ workspace."""

from html import escape
from pathlib import Path

import streamlit as st

from research_assistant.ui import api_client as api
from research_assistant.ui.analytics import evaluation_view
from research_assistant.ui.reports import answer_view, comparison_view, summary_view

PAGES = {
    "Overview": ":material/dashboard:", "Ask AI": ":material/chat:",
    "Document Library": ":material/folder_open:", "Summarize": ":material/summarize:",
    "Compare Papers": ":material/compare_arrows:", "Evaluation": ":material/analytics:",
}
PROVIDER_NAMES = {
    "groq": "Groq", "gemini": "Google Gemini", "openai": "OpenAI",
    "anthropic": "Anthropic", "ollama": "Ollama",
}
MODES = {"semantic": "Semantic", "hybrid": "Hybrid", "hybrid-rerank": "Hybrid + reranking"}
STYLE = Path(__file__).with_name("workspace.css")


def heading(title, description):
    st.html(f'<div class="rq-heading"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>')


def refresh_workspace():
    # Cache reads per session. Ordinary widget reruns never repeat an upload or generation call.
    snapshot = {"online": False, "documents": None, "providers": None, "evaluation": None, "errors": {}}
    try:
        snapshot["online"] = api.request("GET", "/health").get("status") == "ok"
    except api.APIError as error:
        snapshot["errors"]["health"] = str(error)
    if snapshot["online"]:
        for name, route in (("documents", "/documents"), ("providers", "/providers"),
                            ("evaluation", "/evaluation/results")):
            try:
                snapshot[name] = api.request("GET", route)
            except api.APIError as error:
                snapshot["errors"][name] = str(error)
    st.session_state.workspace = snapshot


def refresh_resource(workspace, name, route):
    try:
        workspace[name] = api.request("GET", route)
        workspace["errors"].pop(name, None)
    except api.APIError as error:
        workspace["errors"][name] = str(error)
        if error.status is None:
            workspace["online"] = False


def navigate(page):
    st.session_state.active_page = page


def provider_ready(item):
    return item["adapter_installed"] and item["credentials_configured"]


def generation_settings(availability, online):
    provider = None
    model = ""
    enabled = False
    with st.expander("AI settings", icon=":material/tune:"):
        providers = {item["provider"]: item for item in (availability or {}).get("providers", [])}
        if providers:
            keys = list(providers)
            default = availability.get("default_provider")
            default = default if default in providers else ("groq" if "groq" in providers else keys[0])
            if st.session_state.get("provider_select") not in providers:
                st.session_state.provider_select = default
            provider = st.selectbox("Provider", keys, key="provider_select", format_func=lambda key: (
                PROVIDER_NAMES.get(key, key) + (" · configured" if provider_ready(providers[key]) else " · unavailable")
            ))
            selected = providers[provider]
            model = st.text_input("Model ID", max_chars=160, placeholder="Use backend default", key=f"model_{provider}").strip()
            if not provider_ready(selected):
                st.warning("This adapter or its credentials are unavailable on the backend.")
            elif not selected["default_model_configured"] and not model:
                st.info("Enter a model ID available to this provider on your backend.")
            else:
                enabled = True
            st.caption("Use only models covered by your account's confirmed free plan.")
        else:
            st.caption("Provider information is unavailable.")
    with st.expander("Advanced retrieval", icon=":material/settings:"):
        mode = st.selectbox("Retrieval mode", list(MODES), format_func=MODES.get, key="retrieval_mode")
        top_k = st.number_input("Final passages (top-k)", 1, 20, 3, key="top_k")
        options = {"mode": mode, "top_k": top_k}
        if mode != "semantic":
            candidate_k = st.number_input("Candidate count", 1, 100, 12, key="candidate_k")
            options["candidate_k"] = candidate_k
            if candidate_k < top_k:
                enabled = False
                st.warning("Candidate count must be at least top-k.")
    if provider is not None:
        options["provider"] = provider
    if model:
        options["model"] = model
    return options, enabled and online


def sidebar(workspace):
    with st.sidebar:
        st.html(
            '<div class="rq-brand"><div class="rq-brand-mark" aria-hidden="true">IQ</div>'
            '<div><div class="rq-brand-name">ResearchIQ</div>'
            '<div class="rq-brand-caption">Intelligent Research Assistant</div></div></div>'
        )
        for name, icon in PAGES.items():
            st.button(name, icon=icon, width="stretch", key=f"nav_{name.lower().replace(' ', '_')}",
                      type="primary" if st.session_state.active_page == name else "tertiary",
                      on_click=navigate, args=(name,))
        st.divider()
        count = workspace["documents"]
        online = workspace["online"]
        status = "Backend connected" if online else "Backend unavailable"
        if online and count is not None:
            status += f" · {len(count)} indexed"
        st.html(f'<div class="rq-status"><span class="rq-dot {"online" if online else ""}"></span>{escape(status)}</div>')
        st.button("Refresh connection", icon=":material/refresh:", width="stretch",
                  on_click=refresh_workspace, key="refresh_workspace")
        return generation_settings(workspace["providers"], online)


def overview(workspace):
    st.html(
        '<section class="rq-hero"><h1>Your research workspace</h1>'
        '<p class="rq-tagline">Research smarter. Discover deeper.</p>'
        '<p>Bring your papers together, ask questions with page-level evidence, and compare findings across studies.</p></section>'
    )
    documents = workspace["documents"]
    providers = workspace["providers"]
    benchmarks = workspace["evaluation"]
    metrics = (
        ("Indexed documents", len(documents) if documents is not None else "—"),
        ("Indexed pages", sum(len(item["indexed_pages"]) for item in documents) if documents is not None else "—"),
        ("Configured providers", sum(provider_ready(item) for item in providers["providers"]) if providers is not None else "—"),
        ("Saved benchmark sets", sum(benchmarks.get(key) is not None for key in ("retrieval", "providers")) if benchmarks else (
            0 if workspace["errors"].get("evaluation") == api.MESSAGES["benchmark_unavailable"] else "—"
        )),
    )
    for column, (label, value) in zip(st.columns(4), metrics, strict=True):
        column.html(f'<div class="rq-metric"><span>{label}</span><strong>{value}</strong></div>')
    st.subheader("Quick actions")
    actions = [
        ("Upload papers", "Document Library", "Add PDFs to your library."),
        ("Ask a question", "Ask AI", "Find an answer with citations."),
        ("Summarize a paper", "Summarize", "Extract key research details."),
        ("Compare papers", "Compare Papers", "Review papers side by side."),
        ("View evaluation", "Evaluation", "Inspect saved benchmark runs."),
    ]
    for column, (title, page, description) in zip(st.columns(5), actions, strict=True):
        with column.container(border=True):
            st.button(title, icon=PAGES[page], width="stretch", on_click=navigate, args=(page,))
            st.caption(description)
    st.subheader("How ResearchIQ works")
    st.write("Upload PDFs to build a searchable library. Select the papers you want to work with. ResearchIQ retrieves passages and shows the page behind each citation.")
    if documents == []:
        st.info("Your library is empty. Upload a research paper to get started.", icon=":material/folder_open:")


def document_label(doc):
    return f"{doc['filename']} · {doc['document_id'][:8]}"


def document_library(workspace):
    heading("Document Library", "Upload PDFs, inspect indexed pages, and manage your research library.")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.subheader("Upload papers")
        files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True,
                                 disabled=not workspace["online"], key="upload_files")
        if st.button("Index selected PDFs", type="primary", icon=":material/upload_file:",
                     disabled=not files or not workspace["online"], key="index_pdfs"):
            st.session_state.upload_result = []
            if len(files) > 8:
                st.warning("The backend accepts up to eight files per batch.")
            else:
                with st.spinner("Uploading and indexing PDFs…"):
                    try:
                        st.session_state.upload_result = api.upload_pdfs(files)["files"]
                    except api.APIError as error:
                        if error.file:
                            st.session_state.upload_result = [error.file]
                        else:
                            st.error(str(error))
                    refresh_resource(workspace, "documents", "/documents")
        for outcome in st.session_state.get("upload_result", []):
            name, status = outcome["filename"], outcome["status"]
            if status == "ok":
                st.success(f"{name} · {outcome['indexed_chunks']} chunks indexed")
            elif status == "duplicate":
                st.info(f"{name} · Already indexed")
            elif status == "partial":
                st.warning(f"{name} · {outcome['indexed_chunks']} chunks indexed. OCR needed on pages "
                           + ", ".join(map(str, outcome["ocr_pages"])))
            else:
                st.error(f"{name} · {api.MESSAGES.get(status, 'The backend could not index this file.')}")
    with right:
        st.subheader("Indexed documents")
        if st.button("Refresh library", icon=":material/refresh:", key="refresh_library", disabled=not workspace["online"]):
            refresh_resource(workspace, "documents", "/documents")
        if notice := st.session_state.pop("library_notice", None):
            st.success(notice)
        if workspace["errors"].get("documents"):
            st.error(workspace["errors"]["documents"])
        documents = workspace["documents"] or []
        if not documents:
            st.info("Uploaded and indexed papers will appear here.")
            return
        by_id = {doc["document_id"]: doc for doc in documents}
        selected = st.selectbox("Inspect a document", list(by_id), index=None,
                                format_func=lambda doc_id: document_label(by_id[doc_id]), key="library_document")
        st.dataframe([{
            "Filename": doc["filename"], "Indexed pages": len(doc["indexed_pages"]), "Chunks": doc["chunk_count"],
        } for doc in documents], width="stretch", hide_index=True)
        if selected is None:
            return
        detail_key = f"doc_details_{selected}"
        if detail_key not in st.session_state:
            try:
                st.session_state[detail_key] = api.request("GET", f"/documents/{selected}")
            except api.APIError as error:
                st.warning(str(error))
        if detail := st.session_state.get(detail_key):
            with st.container(border=True):
                st.markdown("**Document details**")
                st.text(detail["filename"])
                st.caption("Indexed pages: " + ", ".join(map(str, detail["indexed_pages"])))
                st.caption(f"Indexed chunks: {detail['chunk_count']}")
                st.code(selected, language=None, wrap_lines=True)
                st.caption("See the retrieved passages in answers and reports.")
        confirmed = st.checkbox("Confirm removal from the index", key=f"confirm_delete_{selected}")
        if st.button("Remove document", icon=":material/delete:", disabled=not confirmed or not workspace["online"]):
            try:
                api.request("DELETE", f"/documents/{selected}")
            except api.APIError as error:
                st.error(str(error))
            else:
                st.session_state.pop(detail_key, None)
                st.session_state.library_notice = "Document removed from the index."
                refresh_resource(workspace, "documents", "/documents")
                st.rerun()


def ask_ai(documents, options, enabled):
    heading("Ask AI", "Ask across your library and follow each citation back to the evidence.")
    left, right = st.columns([4, 1])
    by_id = {doc["document_id"]: doc for doc in documents}
    selected = left.multiselect("Search within documents", list(by_id),
                                format_func=lambda key: document_label(by_id[key]),
                                placeholder="All indexed documents", max_selections=20, key="ask_documents")
    if right.button("Clear chat", icon=":material/delete_sweep:", disabled=not st.session_state.chat):
        st.session_state.chat = []
    st.caption("Leave the selection empty to search all indexed documents. Chat history is displayed for this session. Each question is sent independently.")
    if not documents:
        st.info("Index a PDF in the Document Library to start asking questions.")
    elif not enabled:
        st.info("Check the backend connection and provider settings before asking a question.")

    example = None
    if not st.session_state.chat:
        suggestions = ["What are the main findings?", "What methodology did the study use?", "What limitations were reported?"]
        for index, (column, question) in enumerate(zip(st.columns(3), suggestions, strict=True)):
            if column.button(question, key=f"suggestion_{index}", disabled=not enabled or not documents, width="stretch"):
                example = question
    for entry in st.session_state.chat:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            if "error" in entry:
                st.error(entry["error"])
            else:
                answer_view(entry["result"])
    submitted = st.chat_input("Ask about your papers", max_chars=2000, disabled=not enabled or not documents, key="ask_question")
    if question := (submitted or example):
        payload = {"question": question, **options}
        if selected:
            payload["document_ids"] = selected
        entry = {"question": question}
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Finding passages and generating an answer…"):
                try:
                    entry["result"] = api.request("POST", "/query", json=payload)
                except api.APIError as error:
                    entry["error"] = str(error)
            if "result" in entry:
                answer_view(entry["result"])
            else:
                st.error(entry["error"])
        st.session_state.chat.append(entry)
        st.rerun()


def paper_page(documents, options, enabled, *, comparing=False):
    kind = "comparison" if comparing else "summary"
    if comparing:
        heading("Compare Papers", "Review methods, findings, and limitations side by side.")
    else:
        heading("Summarize", "Extract research details from a selected paper, with citations.")
    by_id = {doc["document_id"]: doc for doc in documents}
    label = lambda key: document_label(by_id[key])
    if comparing:
        selected = st.multiselect("Select papers to compare", list(by_id), format_func=label,
                                  max_selections=20, key="compare_documents")
        ready = len(selected) >= 2
        payload = {"document_ids": selected}
    else:
        selected = st.selectbox("Select a paper", list(by_id), index=None, format_func=label, key="summary_document")
        ready = selected is not None
        payload = {"document_id": selected}
    if not documents:
        st.info("Index a PDF in the Document Library to get started.")
    elif comparing and len(documents) < 2:
        st.info("Index at least two papers to use comparison.")
    elif not enabled:
        st.info("Check the backend connection and provider settings before generating a report.")
    if st.button(f"Generate {kind}", type="primary", icon=PAGES["Compare Papers" if comparing else "Summarize"],
                 disabled=not ready or not enabled, key=f"generate_{kind}"):
        with st.spinner(f"Generating {kind} from indexed evidence…"):
            try:
                st.session_state[f"{kind}_result"] = api.request(
                    "POST", "/compare" if comparing else "/summarize", json={**payload, **options},
                )
                st.session_state.pop(f"{kind}_error", None)
            except api.APIError as error:
                st.session_state[f"{kind}_error"] = str(error)
    if error := st.session_state.get(f"{kind}_error"):
        st.error(error)
    if result := st.session_state.get(f"{kind}_result"):
        if st.session_state.get(f"{kind}_error"):
            st.caption("Showing the previous report.")
        (comparison_view if comparing else summary_view)(result)


def main():
    st.set_page_config(page_title="ResearchIQ", page_icon=":material/biotech:", layout="wide",
                       initial_sidebar_state="expanded")
    st.html(STYLE)
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Overview"
        st.session_state.chat = []
    if "workspace" not in st.session_state:
        refresh_workspace()
    workspace = st.session_state.workspace
    options, enabled = sidebar(workspace)
    page = st.session_state.active_page
    if not workspace["online"]:
        st.warning(workspace["errors"].get("health", "The backend is unavailable. Start it and refresh the connection."))
    documents = workspace["documents"] or []
    if page == "Overview":
        overview(workspace)
    elif page == "Document Library":
        document_library(workspace)
    elif page == "Ask AI":
        ask_ai(documents, options, enabled)
    elif page == "Summarize":
        paper_page(documents, options, enabled)
    elif page == "Compare Papers":
        paper_page(documents, options, enabled, comparing=True)
    elif page == "Evaluation":
        heading("Evaluation", "Explore saved retrieval experiments and provider task outcomes.")
        if st.button("Refresh benchmark results", icon=":material/refresh:", disabled=not workspace["online"]):
            refresh_resource(workspace, "evaluation", "/evaluation/results")
        if workspace["errors"].get("evaluation"):
            st.info(workspace["errors"]["evaluation"])
        if workspace["evaluation"]:
            evaluation_view(workspace["evaluation"])
        else:
            st.info("Run the local evaluation CLI to create a benchmark report.")


if __name__ == "__main__":
    main()
