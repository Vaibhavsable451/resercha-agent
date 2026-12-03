import os

import httpx
import streamlit as st
from frontend.reports import build_markdown_report, build_pdf_report

API_BASE_URL = os.getenv("RESEARCH_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_ACCESS_TOKEN = os.getenv("RESEARCH_API_TOKEN", "")
API_HEADERS = {"X-API-Key": API_ACCESS_TOKEN} if API_ACCESS_TOKEN else {}

st.set_page_config(
    page_title="Research Agent",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 75% 0%, rgba(52, 94, 255, .13), transparent 34%),
            #0b1020;
    }
    [data-testid="stSidebar"] {
        background: #10172a;
        border-right: 1px solid rgba(148, 163, 184, .14);
    }
    .hero {
        padding: 1.4rem 0 1.2rem;
    }
    .eyebrow {
        color: #8ea5ff;
        text-transform: uppercase;
        letter-spacing: .14em;
        font-size: .75rem;
        font-weight: 700;
    }
    .hero h1 {
        font-size: clamp(2.2rem, 5vw, 3.5rem);
        letter-spacing: -.045em;
        margin: .35rem 0;
    }
    .hero p, .muted {
        color: #a7b2c8;
    }
    div[data-testid="stForm"] {
        background: rgba(18, 27, 47, .78);
        border: 1px solid rgba(148, 163, 184, .18);
        border-radius: 18px;
        padding: 1.2rem;
    }
    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
        border: 0;
        border-radius: 10px;
        background: linear-gradient(110deg, #647cff, #8365f5);
        font-weight: 700;
    }
    .status-dot {
        display: inline-block;
        width: .55rem;
        height: .55rem;
        border-radius: 50%;
        margin-right: .4rem;
        background: #34d399;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_error_message(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    return str(detail or f"API request failed ({response.status_code}).")


with st.sidebar:
    st.markdown("## 🔎 Research Agent")
    st.caption("Autonomous research, connected to your private tools.")
    try:
        health = httpx.get(
            f"{API_BASE_URL}/health",
            headers=API_HEADERS,
            timeout=5,
        )
        health.raise_for_status()
        st.markdown(
            '<span class="status-dot"></span>API connected',
            unsafe_allow_html=True,
        )
    except httpx.RequestError:
        st.error("API is offline")
    except httpx.HTTPStatusError:
        st.error("API health check failed")

    st.divider()
    st.markdown("**Research stack**")
    st.caption("Groq · GPT-OSS 120B")
    st.caption("Tavily web search")
    st.caption("Chroma local knowledge base")
    st.markdown(f"[API documentation]({API_BASE_URL}/docs)")
    st.caption(f"API: `{API_BASE_URL}`")

    st.divider()
    st.markdown("**Saved research**")
    history_query = st.text_input("Filter by question or answer", key="history_query")
    try:
        history_response = httpx.get(
            f"{API_BASE_URL}/history",
            params={"limit": 25, "q": history_query},
            headers=API_HEADERS,
            timeout=8,
        )
        history_response.raise_for_status()
        history_items = history_response.json()
    except httpx.RequestError:
        history_items = []
    except httpx.HTTPStatusError as error:
        history_items = []
        st.error(api_error_message(error.response))

    if history_items:
        history_by_id = {item["research_id"]: item for item in history_items}
        selected_history_id = st.selectbox(
            "Recent reports",
            options=list(history_by_id),
            format_func=lambda research_id: (
                f"#{research_id} · "
                f"{history_by_id[research_id]['question'][:48]}"
            ),
        )
        open_column, delete_column = st.columns(2)
        if open_column.button("Open", key="open_history"):
            try:
                saved = httpx.get(
                    f"{API_BASE_URL}/history/{selected_history_id}",
                    headers=API_HEADERS,
                    timeout=8,
                )
                saved.raise_for_status()
                st.session_state["research_result"] = saved.json()
                st.session_state["research_question"] = saved.json()["question"]
                st.rerun()
            except httpx.RequestError as error:
                st.error(f"Could not load saved research: {error}")
            except httpx.HTTPStatusError as error:
                st.error(api_error_message(error.response))
        if delete_column.button("Delete", key="delete_history"):
            try:
                deleted = httpx.delete(
                    f"{API_BASE_URL}/history/{selected_history_id}",
                    headers=API_HEADERS,
                    timeout=8,
                )
                deleted.raise_for_status()
                if st.session_state.get("research_result", {}).get(
                    "research_id"
                ) == selected_history_id:
                    st.session_state.pop("research_result", None)
                    st.session_state.pop("research_question", None)
                st.rerun()
            except httpx.RequestError as error:
                st.error(f"Could not delete saved research: {error}")
            except httpx.HTTPStatusError as error:
                st.error(api_error_message(error.response))
    else:
        st.caption("No saved reports yet.")

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">MCP-powered intelligence</div>
      <h1>Research, with evidence.</h1>
      <p>Ask a question. The agent searches the web, your knowledge base,
      and available MCP tools to build a sourced answer.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

research_tab, documents_tab, analytics_tab = st.tabs(
    ["✦  Research", "▤  Knowledge base", "📊  ML analytics"]
)

with research_tab:
    with st.form("research_form"):
        question = st.text_area(
            "What would you like to research?",
            placeholder="Compare recent approaches to long-duration energy storage...",
            height=130,
            max_chars=4000,
            label_visibility="collapsed",
        )
        research_mode = st.selectbox(
            "Research mode",
            ["Deep research", "Quick answer", "Critical review"],
            help="Deep research plans subquestions; critical review also seeks counter-evidence.",
        )
        mode_values = {
            "Deep research": "deep",
            "Quick answer": "quick",
            "Critical review": "critical",
        }
        settings_columns = st.columns(3)
        max_results = settings_columns[0].slider(
            "Search results",
            min_value=1,
            max_value=10,
            value=5,
        )
        search_depth = settings_columns[1].selectbox(
            "Search depth",
            ["basic", "advanced", "fast", "ultra-fast"],
        )
        time_range_label = settings_columns[2].selectbox(
            "Recency",
            ["Any time", "Past day", "Past week", "Past month", "Past year"],
        )
        time_ranges = {
            "Any time": None,
            "Past day": "day",
            "Past week": "week",
            "Past month": "month",
            "Past year": "year",
        }
        domain_columns = st.columns(2)
        include_domains_text = domain_columns[0].text_input(
            "Only search these domains",
            placeholder="who.int, nature.com",
        )
        exclude_domains_text = domain_columns[1].text_input(
            "Exclude domains",
            placeholder="example.com",
        )
        language_columns = st.columns(3)
        language = language_columns[0].selectbox(
            "Answer language",
            [
                "Automatic",
                "English",
                "Spanish",
                "French",
                "German",
                "Hindi",
                "Japanese",
                "Chinese",
            ],
        )
        use_knowledge_base = language_columns[1].checkbox(
            "Search my knowledge base",
            value=True,
        )
        use_mcp_tools = language_columns[2].checkbox(
            "Use configured MCP tools",
            value=True,
        )
        submitted = st.form_submit_button(
            "Run research  →",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if len(question.strip()) < 3:
            st.warning("Enter a research question with at least 3 characters.")
        else:
            try:
                with st.spinner("Searching sources and synthesizing findings..."):
                    response = httpx.post(
                        f"{API_BASE_URL}/research",
                        json={
                            "question": question.strip(),
                            "research_mode": mode_values[research_mode],
                            "max_results": max_results,
                            "search_depth": search_depth,
                            "time_range": time_ranges[time_range_label],
                            "include_domains": [
                                domain.strip()
                                for domain in include_domains_text.split(",")
                                if domain.strip()
                            ],
                            "exclude_domains": [
                                domain.strip()
                                for domain in exclude_domains_text.split(",")
                                if domain.strip()
                            ],
                            "language": None if language == "Automatic" else language,
                            "use_knowledge_base": use_knowledge_base,
                            "use_mcp_tools": use_mcp_tools,
                        },
                        headers=API_HEADERS,
                        timeout=180,
                    )
                response.raise_for_status()
                result = response.json()
                result["question"] = question.strip()
                st.session_state["research_result"] = result
                st.session_state["research_question"] = question.strip()
                st.rerun()
            except httpx.RequestError as error:
                st.error(f"Could not reach the research API: {error}")
            except httpx.HTTPStatusError as error:
                st.error(api_error_message(error.response))

    result = st.session_state.get("research_result")
    if result:
        st.markdown("### Research answer")
        if result.get("cache_hit"):
            st.caption("Served from the recent research cache.")
        previous_question = st.session_state.get("research_question")
        if previous_question:
            st.caption(f"Question: {previous_question}")
        st.markdown(result["answer"])

        analysis = result.get("analysis") or {}
        if analysis:
            with st.expander("AI plan and evidence quality"):
                metric_columns = st.columns(4)
                metric_columns[0].metric("Intent", analysis.get("intent", "unknown"))
                metric_columns[1].metric(
                    "Language",
                    analysis.get("detected_language", "unknown"),
                )
                metric_columns[2].metric(
                    "Evidence",
                    analysis.get("evidence_strength", "limited").title(),
                )
                metric_columns[3].metric(
                    "Citation coverage",
                    f"{analysis.get('citation_coverage', 0):.0%}",
                )
                if analysis.get("keywords"):
                    st.markdown("**Keyphrases**")
                    st.write(" · ".join(analysis["keywords"]))
                if analysis.get("entities"):
                    st.markdown("**Named entities**")
                    st.write(" · ".join(analysis["entities"]))
                if analysis.get("planned_queries"):
                    st.markdown("**Research plan**")
                    for planned_query in analysis["planned_queries"]:
                        st.markdown(f"- {planned_query}")

        report_columns = st.columns(2)
        report_id = result.get("research_id", "latest")
        report = build_markdown_report(result)
        report_columns[0].download_button(
            "Download Markdown",
            report,
            file_name=f"research-{report_id}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        report_columns[1].download_button(
            "Download PDF",
            build_pdf_report(result),
            file_name=f"research-{report_id}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        used_tools = result.get("tools_used", [])
        if used_tools:
            st.markdown("**Tools used**")
            st.write(" · ".join(used_tools))
        sources = result.get("sources", [])
        if sources:
            st.markdown("**Sources**")
            source_scores = {
                item["source"]: item.get("predicted_trust")
                for item in analysis.get("source_quality_scores", [])
            }
            for source_number, source in enumerate(sources, start=1):
                st.link_button(
                    f"Source {source_number} · {source}",
                    source,
                    use_container_width=True,
                )
                score = source_scores.get(source)
                if score is not None:
                    st.caption(f"Learned source-quality score: {score:.0%}")
                trusted_column, flag_column = st.columns(2)
                if trusted_column.button(
                    "Mark trustworthy",
                    key=f"trust_source_{result.get('research_id')}_{source_number}",
                ):
                    try:
                        feedback_response = httpx.post(
                            f"{API_BASE_URL}/source-feedback",
                            json={"url": source, "trusted": True},
                            headers=API_HEADERS,
                            timeout=8,
                        )
                        feedback_response.raise_for_status()
                        st.success("Feedback saved for the source domain.")
                        st.rerun()
                    except httpx.RequestError as error:
                        st.error(f"Could not reach the research API: {error}")
                    except httpx.HTTPStatusError as error:
                        st.error(api_error_message(error.response))
                if flag_column.button(
                    "Flag low quality",
                    key=f"flag_source_{result.get('research_id')}_{source_number}",
                ):
                    try:
                        feedback_response = httpx.post(
                            f"{API_BASE_URL}/source-feedback",
                            json={"url": source, "trusted": False},
                            headers=API_HEADERS,
                            timeout=8,
                        )
                        feedback_response.raise_for_status()
                        st.success("Feedback saved for the source domain.")
                        st.rerun()
                    except httpx.RequestError as error:
                        st.error(f"Could not reach the research API: {error}")
                    except httpx.HTTPStatusError as error:
                        st.error(api_error_message(error.response))

with documents_tab:
    st.markdown("### Add a source")
    st.markdown(
        '<p class="muted">Index text for future research. '
        "Embeddings are generated locally by Chroma.</p>",
        unsafe_allow_html=True,
    )
    with st.form("document_form"):
        uploaded_files = st.file_uploader(
            "Upload TXT, Markdown, or PDF files",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )
        source = st.text_input("Source for pasted text", placeholder="Project notes")
        document_text = st.text_area(
            "Document text",
            placeholder="Paste report text, notes, or other reference material...",
            height=260,
            max_chars=100_000,
        )
        index_submitted = st.form_submit_button(
            "Index documents",
            type="primary",
            use_container_width=True,
        )

    if index_submitted:
        if not uploaded_files and (not source.strip() or not document_text.strip()):
            st.warning("Upload at least one file or provide both a source and text.")
        elif uploaded_files or (source.strip() and document_text.strip()):
            try:
                indexed = []
                with st.spinner("Indexing documents..."):
                    for uploaded_file in uploaded_files or []:
                        response = httpx.post(
                            f"{API_BASE_URL}/documents/upload",
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type or "application/octet-stream",
                                )
                            },
                            headers=API_HEADERS,
                            timeout=180,
                        )
                        response.raise_for_status()
                        indexed.append(response.json())
                    if source.strip() and document_text.strip():
                        response = httpx.post(
                            f"{API_BASE_URL}/documents",
                            json={
                                "source": source.strip(),
                                "text": document_text.strip(),
                            },
                            headers=API_HEADERS,
                            timeout=180,
                        )
                        response.raise_for_status()
                        indexed.append(response.json())
                summary = ", ".join(
                    f"{item['source']} ({item['chunks_added']} chunks)"
                    for item in indexed
                )
                st.success(f"Indexed: {summary}")
                st.rerun()
            except httpx.RequestError as error:
                st.error(f"Could not reach the research API: {error}")
            except httpx.HTTPStatusError as error:
                st.error(api_error_message(error.response))

    st.markdown("### Indexed sources")
    try:
        documents_response = httpx.get(
            f"{API_BASE_URL}/documents",
            headers=API_HEADERS,
            timeout=8,
        )
        documents_response.raise_for_status()
        indexed_sources = documents_response.json()
    except httpx.RequestError:
        indexed_sources = []
    except httpx.HTTPStatusError as error:
        indexed_sources = []
        st.error(api_error_message(error.response))

    if indexed_sources:
        source_by_name = {item["source"]: item for item in indexed_sources}
        selected_source = st.selectbox("Choose a source", list(source_by_name))
        st.caption(f"{source_by_name[selected_source]['chunks']} indexed chunks")
        if st.button("Remove source", key="remove_document_source"):
            try:
                deleted = httpx.delete(
                    f"{API_BASE_URL}/documents",
                    params={"source": selected_source},
                    headers=API_HEADERS,
                    timeout=8,
                )
                deleted.raise_for_status()
                st.success(f"Removed {selected_source}.")
                st.rerun()
            except httpx.RequestError as error:
                st.error(f"Could not reach the research API: {error}")
            except httpx.HTTPStatusError as error:
                st.error(api_error_message(error.response))
    else:
        st.caption("No documents have been indexed yet.")

with analytics_tab:
    st.markdown("### Local topic discovery")
    st.caption(
        "NMF topic modeling over TF-IDF features; documents remain in the local Chroma store."
    )
    try:
        topics_response = httpx.get(
            f"{API_BASE_URL}/analytics/topics",
            params={"topic_count": 5},
            headers=API_HEADERS,
            timeout=30,
        )
        topics_response.raise_for_status()
        topic_model = topics_response.json()
    except httpx.RequestError as error:
        topic_model = None
        st.error(f"Could not reach the research API: {error}")
    except httpx.HTTPStatusError as error:
        topic_model = None
        st.error(api_error_message(error.response))

    if topic_model:
        st.metric("Indexed chunks analyzed", topic_model["document_chunks"])
        if topic_model["available"]:
            st.dataframe(topic_model["topics"], use_container_width=True, hide_index=True)
        else:
            st.info(topic_model["reason"])

    st.markdown("### Learned source-quality model")
    try:
        feedback_response = httpx.get(
            f"{API_BASE_URL}/source-feedback/status",
            headers=API_HEADERS,
            timeout=8,
        )
        feedback_response.raise_for_status()
        feedback_status = feedback_response.json()
        st.write(
            f"Human labels: {feedback_status['labels']} "
            f"({feedback_status['trusted_labels']} trusted, "
            f"{feedback_status['untrusted_labels']} flagged)"
        )
        if feedback_status["trained"]:
            st.success("Supervised logistic-regression model is trained.")
        else:
            st.info("Add at least four source labels, including trusted and flagged sources.")
    except httpx.RequestError as error:
        st.error(f"Could not reach the research API: {error}")
    except httpx.HTTPStatusError as error:
        st.error(api_error_message(error.response))
