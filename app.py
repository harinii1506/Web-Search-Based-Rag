"""Streamlit entry point for the Web-Enhanced RAG Intelligence System."""

from __future__ import annotations

import streamlit as st

from config.settings import settings
from core.web_rag_pipeline import WebRAGPipeline
from database.chat_history import ConversationStore
from database.document_metadata import DocumentMetadataStore
from services.embedding_service import EmbeddingService
from services.image_search import ImageSearchService
from services.llm_service import LLMService
from services.pdf_processor import PDFProcessor
from services.query_router import QueryRouter
from services.retrieval_service import RetrievalService
from services.tavily_search import TavilySearchService
from services.vector_store import FAISSVectorStore
from services.website_extractor import WebsiteExtractorService
from ui.chat_interface import render_chat_interface
from ui.sidebar import render_sidebar
from ui.styles import inject_styles

st.set_page_config(
    page_title="Web-Enhanced RAG Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_shared_services() -> dict:
    """Initialize and cache heavy services once across Streamlit reruns."""
    embedding_service = EmbeddingService()
    vector_store = FAISSVectorStore()
    retrieval_service = RetrievalService(embedding_service=embedding_service, vector_store=vector_store)
    pdf_processor = PDFProcessor()
    search_service = TavilySearchService()
    extractor_service = WebsiteExtractorService()
    image_service = ImageSearchService()
    router = QueryRouter()
    llm_service = LLMService()
    pipeline = WebRAGPipeline(
        retrieval_service=retrieval_service,
        search_service=search_service,
        extractor_service=extractor_service,
        image_service=image_service,
        llm_service=llm_service,
        router=router,
    )
    return {
        "retrieval_service": retrieval_service,
        "pdf_processor": pdf_processor,
        "pipeline": pipeline,
        "conv_store": ConversationStore(),
        "doc_store": DocumentMetadataStore(),
    }


def _init_session_state(conv_store: ConversationStore) -> None:
    if "active_conv_id" not in st.session_state:
        existing = conv_store.list_conversations()
        if existing:
            st.session_state["active_conv_id"] = existing[0]["id"]
        else:
            st.session_state["active_conv_id"] = conv_store.create_conversation()["id"]

    st.session_state.setdefault("web_search_enabled", True)
    st.session_state.setdefault("image_search_enabled", False)
    st.session_state.setdefault("top_k", settings.default_top_k)
    st.session_state.setdefault("groq_model", settings.groq_model)
    st.session_state.setdefault("active_model_used", settings.groq_model)
    st.session_state.setdefault("groq_temperature", settings.groq_temperature)
    st.session_state.setdefault("groq_max_tokens", settings.groq_max_tokens)
    st.session_state.setdefault("processed_hashes", set())


def main() -> None:
    inject_styles()
    services = get_shared_services()
    conv_store: ConversationStore = services["conv_store"]
    doc_store: DocumentMetadataStore = services["doc_store"]
    pdf_processor: PDFProcessor = services["pdf_processor"]
    retrieval_service: RetrievalService = services["retrieval_service"]
    pipeline: WebRAGPipeline = services["pipeline"]

    _init_session_state(conv_store)

    render_sidebar(
        conv_store=conv_store,
        doc_store=doc_store,
        pdf_processor=pdf_processor,
        retrieval_service=retrieval_service,
    )
    render_chat_interface(
        conv_store=conv_store,
        doc_store=doc_store,
        pipeline=pipeline,
    )


if __name__ == "__main__":
    main()
