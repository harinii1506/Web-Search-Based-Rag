"""Sidebar UI for conversations, PDF management, LLM configuration, and search settings."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config.settings import settings
from database.chat_history import ConversationStore
from database.document_metadata import DocumentMetadataStore
from services.llm_service import LLMService
from services.pdf_processor import PDFProcessor
from services.retrieval_service import RetrievalService


def render_sidebar(
    conv_store: ConversationStore,
    doc_store: DocumentMetadataStore,
    pdf_processor: PDFProcessor,
    retrieval_service: RetrievalService,
) -> None:
    """Render the application sidebar with navigation, documents, and model settings."""
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-header">
                <div class="brand-title">⚡ Web-Enhanced RAG</div>
                <div class="brand-subtitle">Local PDFs + Live Web Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Conversation Controls
        col_new, col_clear = st.columns(2)
        with col_new:
            if st.button("＋ New Chat", use_container_width=True, type="primary"):
                new_conv = conv_store.create_conversation()
                st.session_state["active_conv_id"] = new_conv["id"]
                st.rerun()
        with col_clear:
            if st.button("Clear Chat", use_container_width=True):
                active_id = st.session_state.get("active_conv_id")
                if active_id:
                    conv_store.clear_conversation(active_id)
                    st.rerun()

        # Conversation History
        st.markdown("### Conversations")
        conversations = conv_store.list_conversations()
        if not conversations:
            st.caption("No saved conversations yet.")
        else:
            active_id = st.session_state.get("active_conv_id")
            for conv in conversations[:12]:
                is_active = conv["id"] == active_id
                c1, c2 = st.columns([5, 1])
                with c1:
                    label = f"💬 {conv.get('title', 'New Research')}"
                    if st.button(
                        label,
                        key=f"conv_select_{conv['id']}",
                        use_container_width=True,
                        type="secondary" if not is_active else "primary",
                    ):
                        st.session_state["active_conv_id"] = conv["id"]
                        st.rerun()
                with c2:
                    if st.button("✕", key=f"conv_del_{conv['id']}", help="Delete conversation"):
                        conv_store.delete_conversation(conv["id"])
                        if is_active:
                            remaining = conv_store.list_conversations()
                            if remaining:
                                st.session_state["active_conv_id"] = remaining[0]["id"]
                            else:
                                created = conv_store.create_conversation()
                                st.session_state["active_conv_id"] = created["id"]
                        st.rerun()

        st.divider()

        # PDF Document Upload & Management
        st.markdown("### Knowledge Base (PDFs)")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files:
            for uploaded in uploaded_files:
                file_bytes = uploaded.getvalue()
                file_hash = pdf_processor.compute_hash(file_bytes)
                if file_hash in st.session_state.get("processed_hashes", set()):
                    continue
                if doc_store.get_by_hash(file_hash):
                    st.session_state.setdefault("processed_hashes", set()).add(file_hash)
                    continue

                with st.spinner(f"Indexing {uploaded.name}..."):
                    result = pdf_processor.process_pdf(uploaded.name, file_bytes)
                    if result.error:
                        st.error(f"{uploaded.name}: {result.error}")
                    else:
                        save_path = Path(settings.uploads_dir) / f"{result.doc_id}_{uploaded.name}"
                        save_path.write_bytes(file_bytes)
                        retrieval_service.index_chunks(result.chunks)
                        doc_store.add_document(
                            doc_id=result.doc_id,
                            filename=result.filename,
                            file_hash=result.file_hash,
                            page_count=result.page_count,
                            chunk_count=len(result.chunks),
                            used_ocr=result.used_ocr,
                            file_path=str(save_path),
                        )
                        st.session_state.setdefault("processed_hashes", set()).add(file_hash)
                        ocr_note = " (OCR)" if result.used_ocr else ""
                        st.success(f"Indexed {uploaded.name}: {len(result.chunks)} chunks{ocr_note}")

        docs = doc_store.list_documents()
        total_chunks = retrieval_service.vector_store.total_chunks
        st.caption(f"Indexed: **{len(docs)}** PDF(s) · **{total_chunks}** chunks")

        for doc in docs:
            d1, d2 = st.columns([5, 1])
            with d1:
                ocr_tag = " [OCR]" if doc.get("used_ocr") else ""
                st.markdown(
                    f"📄 **{doc['filename']}**{ocr_tag}  \n"
                    f"<span style='font-size:0.75rem;color:#94a3b8;'>"
                    f"{doc['page_count']} pages · {doc['chunk_count']} chunks</span>",
                    unsafe_allow_html=True,
                )
            with d2:
                if st.button("🗑", key=f"del_doc_{doc['doc_id']}", help=f"Remove {doc['filename']}"):
                    retrieval_service.remove_document(doc["doc_id"])
                    removed = doc_store.remove_document(doc["doc_id"])
                    if removed and removed.get("file_hash"):
                        st.session_state.get("processed_hashes", set()).discard(removed["file_hash"])
                    if removed and removed.get("file_path"):
                        p = Path(removed["file_path"])
                        if p.exists():
                            p.unlink()
                    st.rerun()

        st.divider()

        # Search & Retrieval Settings
        st.markdown("### Search & Model Settings")
        st.session_state["web_search_enabled"] = st.toggle(
            "Enable Live Web Search",
            value=st.session_state.get("web_search_enabled", True),
            help="Permits intelligent routing to search the internet with Tavily when external info is needed.",
        )
        st.session_state["image_search_enabled"] = st.toggle(
            "Enable Image Search",
            value=st.session_state.get("image_search_enabled", False),
            help="Retrieve relevant visual context when enabled or explicitly requested in chat.",
        )

        st.session_state["top_k"] = st.slider(
            "Top-K PDF Chunks",
            min_value=1,
            max_value=12,
            value=st.session_state.get("top_k", settings.default_top_k),
        )

        with st.expander("Groq LLM Settings", expanded=False):
            llm = LLMService(
                model=st.session_state.get("groq_model", settings.groq_model),
                temperature=st.session_state.get("groq_temperature", settings.groq_temperature),
                max_tokens=st.session_state.get("groq_max_tokens", settings.groq_max_tokens),
            )
            ok, status_msg = llm.is_available()
            if ok:
                st.markdown('<span class="status-pill status-ok">● Groq API Ready</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="status-pill status-err">● Groq API Key Missing</span>', unsafe_allow_html=True)
                st.caption(status_msg)

            btn_refresh, btn_test = st.columns(2)
            force_refresh = False
            with btn_refresh:
                if st.button("Refresh Models", use_container_width=True):
                    force_refresh = True
                    st.session_state.pop("cached_groq_models", None)
            with btn_test:
                test_clicked = st.button("Test Groq", use_container_width=True)

            if force_refresh or "cached_groq_models" not in st.session_state:
                st.session_state["cached_groq_models"] = llm.list_models(force_refresh=force_refresh)

            models = list(st.session_state.get("cached_groq_models") or settings.groq_default_models)
            current_model = st.session_state.get("groq_model", settings.groq_model)
            if current_model not in models:
                current_model = models[0]
                st.session_state["groq_model"] = current_model

            selected_model = st.selectbox(
                "Selected Model",
                options=models,
                index=models.index(current_model),
            )
            if selected_model != st.session_state.get("groq_model"):
                st.session_state["groq_model"] = selected_model
                st.session_state["active_model_used"] = selected_model

            if test_clicked:
                with st.spinner("Testing Groq connection..."):
                    conn_ok, conn_msg = llm.verify_model(st.session_state["groq_model"])
                if conn_ok:
                    st.success(conn_msg)
                else:
                    st.error(conn_msg)

            st.session_state["groq_temperature"] = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.5,
                value=float(st.session_state.get("groq_temperature", settings.groq_temperature)),
                step=0.05,
            )
            st.session_state["groq_max_tokens"] = st.number_input(
                "Max Completion Tokens",
                min_value=128,
                max_value=32768,
                value=int(st.session_state.get("groq_max_tokens", settings.groq_max_tokens)),
                step=128,
            )
            st.caption("Relevant prompts and retrieved context are sent to the external Groq API.")

        displayed_model = st.session_state.get("active_model_used") or st.session_state.get(
            "groq_model", settings.groq_model
        )
        st.caption(f"Active LLM: `{displayed_model}` (Groq)")
