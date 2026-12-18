"""Main chat interface, welcome screen, URL extraction input, and streaming response view."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import streamlit as st

from core.web_rag_pipeline import WebRAGPipeline
from database.chat_history import ConversationStore
from database.document_metadata import DocumentMetadataStore
from services.llm_service import LLMService
from ui.source_renderer import render_image_result, render_route_badge, render_sources_and_chunks


def _render_welcome_screen() -> None:
    st.markdown(
        """
        <div class="welcome-hero">
            <h1>Web-Enhanced RAG Intelligence</h1>
            <p style="color:#cbd5e1;font-size:0.98rem;margin:0;">
                Ask questions across your uploaded PDFs, chat with Groq, search the live web with Tavily,
                or extract real articles from URLs.
            </p>
            <div class="capability-grid">
                <div class="capability-card">
                    <h4>📄 Document RAG</h4>
                    <p>Upload PDFs with page-level citations, local embeddings, and OCR fallback.</p>
                </div>
                <div class="capability-card">
                    <h4>🌐 Live Web Search</h4>
                    <p>Intelligent routing to Tavily when your question needs current developments.</p>
                </div>
                <div class="capability-card">
                    <h4>🔗 Website Extraction</h4>
                    <p>Paste any article URL for clean extraction with Playwright JS fallback.</p>
                </div>
                <div class="capability-card">
                    <h4>🖼️ Explicit Visual Search</h4>
                    <p>Retrieves verified attributed images when you request them or enable Image Search.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_assistant_message(content: str, metadata: dict[str, Any] | None) -> None:
    meta = metadata or {}
    route = meta.get("route") or {}
    if route.get("mode"):
        render_route_badge(route["mode"], route.get("reason", ""))

    image_data = meta.get("image")
    if image_data and image_data.get("image_url"):
        col_answer, col_image = st.columns([2.2, 1], gap="large")
        with col_answer:
            st.markdown(content)
        with col_image:
            render_image_result(image_data)
    else:
        st.markdown(content)

    render_sources_and_chunks(meta)


def render_chat_interface(
    conv_store: ConversationStore,
    doc_store: DocumentMetadataStore,
    pipeline: WebRAGPipeline,
) -> None:
    """Render the main research chat area."""
    active_id = st.session_state.get("active_conv_id")
    conv = conv_store.get_conversation(active_id) if active_id else None
    if conv is None:
        conv = conv_store.create_conversation()
        st.session_state["active_conv_id"] = conv["id"]

    messages = conv.get("messages", [])
    if not messages:
        _render_welcome_screen()

    # Optional dedicated URL input bar
    with st.expander("🔗 Analyze a Website URL directly", expanded=False):
        url_col, btn_col = st.columns([4, 1])
        with url_col:
            target_url = st.text_input(
                "Website URL",
                placeholder="https://example.com/article",
                label_visibility="collapsed",
                key="direct_url_input",
            )
        with btn_col:
            analyze_url_clicked = st.button("Summarize URL", use_container_width=True)
    if analyze_url_clicked and target_url.strip():
        st.session_state["pending_prompt"] = f"Read this article and summarize it: {target_url.strip()}"

    # Render existing conversation messages
    for msg in messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                _render_assistant_message(msg["content"], msg.get("metadata"))
            else:
                st.markdown(msg["content"])

    # Handle failed-request retry button if present
    if st.session_state.get("last_failed_prompt"):
        col_err, col_retry = st.columns([4, 1])
        with col_err:
            st.error(st.session_state.get("last_failed_error", "Previous request failed."))
        with col_retry:
            if st.button("🔄 Retry", use_container_width=True, key="retry_failed_btn"):
                st.session_state["pending_prompt"] = st.session_state.pop("last_failed_prompt")
                st.session_state.pop("last_failed_error", None)
                st.rerun()

    # Chat input
    user_input = st.chat_input("Ask about your PDFs, chat with Groq, search the web, or paste a URL...")
    is_retry = False
    if not user_input and st.session_state.get("pending_prompt"):
        user_input = st.session_state.pop("pending_prompt")
        is_retry = bool(messages and messages[-1].get("role") == "user" and messages[-1].get("content") == user_input)

    if not user_input:
        return

    # Clear any previous failed state before starting a new request
    st.session_state.pop("last_failed_prompt", None)
    st.session_state.pop("last_failed_error", None)

    if not is_retry:
        conv_store.add_message(conv["id"], role="user", content=user_input)
        with st.chat_message("user"):
            st.markdown(user_input)

    # Configure Groq LLM from current UI settings
    pipeline.llm_service = LLMService(
        model=st.session_state.get("groq_model"),
        temperature=st.session_state.get("groq_temperature"),
        max_tokens=st.session_state.get("groq_max_tokens"),
    )

    has_documents = len(doc_store.list_documents()) > 0
    web_search_enabled = st.session_state.get("web_search_enabled", True)
    image_search_enabled = st.session_state.get("image_search_enabled", False)
    top_k = st.session_state.get("top_k", 5)

    with st.chat_message("assistant"):
        with st.status("Researching & routing query...", expanded=False) as status_box:
            execution = pipeline.prepare(
                query=user_input,
                chat_history=messages,
                has_documents=has_documents,
                web_search_enabled=web_search_enabled,
                image_search_enabled=image_search_enabled,
                top_k=top_k,
            )
            status_box.write(f"Route selected: **{execution.route.mode}** — {execution.route.reason}")
            if execution.pdf_chunks:
                status_box.write(f"Retrieved **{len(execution.pdf_chunks)}** PDF chunk(s).")
            if execution.web_results:
                status_box.write(f"Found **{len(execution.web_results)}** web result(s).")
            if execution.extracted_pages:
                status_box.write(f"Processed **{len(execution.extracted_pages)}** webpage(s).")
            if execution.image:
                status_box.write("Verified relevant visual match.")
            status_box.update(label="Research complete", state="complete", expanded=False)

        render_route_badge(execution.route.mode, execution.route.reason)

        image_dict = asdict(execution.image) if execution.image else None
        if image_dict and image_dict.get("image_url"):
            col_answer, col_image = st.columns([2.2, 1], gap="large")
            with col_image:
                render_image_result(image_dict)
            with col_answer:
                full_answer = st.write_stream(pipeline.stream_response(execution))
        else:
            full_answer = st.write_stream(pipeline.stream_response(execution))

        if execution.model_used:
            st.session_state["active_model_used"] = execution.model_used

        metadata = {
            "route": asdict(execution.route),
            "pdf_chunks": [asdict(c) for c in execution.pdf_chunks],
            "web_results": [asdict(w) for w in execution.web_results],
            "extracted_pages": [asdict(p) for p in execution.extracted_pages],
            "image": image_dict,
            "errors": list(dict.fromkeys(execution.errors)),
            "model_used": execution.model_used,
        }

        if execution.error_message:
            # Display error once, preserve retrieved context below, do not save error as assistant reply
            st.session_state["last_failed_prompt"] = user_input
            st.session_state["last_failed_error"] = execution.error_message
            st.error(execution.error_message)
            render_sources_and_chunks(metadata)
            if st.button("🔄 Retry", key="retry_inline_btn"):
                st.session_state["pending_prompt"] = user_input
                st.session_state.pop("last_failed_prompt", None)
                st.session_state.pop("last_failed_error", None)
                st.rerun()
            return

        render_sources_and_chunks(metadata)

    answer_text = full_answer if isinstance(full_answer, str) else str(full_answer)
    if answer_text.strip():
        conv_store.add_message(
            conv["id"],
            role="assistant",
            content=answer_text,
            metadata=metadata,
        )
