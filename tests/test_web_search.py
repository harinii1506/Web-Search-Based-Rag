"""Tests for live Tavily search, query routing, image retrieval, and context retention."""

from core.context_builder import ContextBuilder
from services.image_search import ImageSearchService
from services.query_router import QueryRouter
from services.tavily_search import TavilySearchService


def test_query_router_modes():
    router = QueryRouter()

    # Document RAG: no web search, no image search
    r_doc = router.route("Explain the Tamil Nadu Police Citizen Portal in my uploaded PDF.", has_documents=True)
    assert r_doc.mode == "document_only"
    assert not r_doc.should_search_images

    # General Chat: no PDFs, no web/image search needed
    r_chat = router.route("Hello, can you explain what RAG stands for?", has_documents=False)
    assert r_chat.mode == "general_chat"
    assert not r_chat.should_search_images

    # Web RAG: current external info
    r_web = router.route("What are the latest developments in AI agents?", has_documents=True)
    assert r_web.mode == "web_only"
    assert not r_web.should_search_images

    # Hybrid RAG: compare PDF with latest web info
    r_hybrid = router.route(
        "Compare the technology in my PDF with the latest industry developments.",
        has_documents=True,
    )
    assert r_hybrid.mode == "hybrid"

    # URL extraction
    r_url = router.route("Read this article and summarize it: https://example.com/post", has_documents=True)
    assert r_url.mode == "url_extract"
    assert r_url.extracted_urls == ["https://example.com/post"]

    # Explicit image request
    r_img = router.route("Show me an image of the James Webb Space Telescope", has_documents=True)
    assert r_img.should_search_images

    # Web search disabled
    r_disabled = router.route(
        "What are the latest developments in AI agents?",
        has_documents=True,
        web_search_enabled=False,
    )
    assert r_disabled.mode == "document_only"


def test_live_tavily_search_returns_real_results():
    service = TavilySearchService()
    resp = service.search("Model Context Protocol AI agents", max_results=3)
    assert resp.error is None
    assert len(resp.results) >= 1
    assert resp.results[0].url.startswith("http")
    assert resp.results[0].title


def test_image_retrieval_returns_one_valid_image():
    img_service = ImageSearchService()
    img = img_service.find_relevant_image("James Webb Space Telescope")
    assert img is not None
    assert img.image_url.startswith("http")
    assert img.width >= 100 and img.height >= 100
    assert img.attribution


def test_context_builder_retains_followup_history():
    builder = ContextBuilder()
    history = [
        {"role": "user", "content": "What is FAISS?"},
        {"role": "assistant", "content": "FAISS is a vector similarity search library."},
    ]
    msgs = builder.build_messages(
        mode="document_only",
        user_query="What did we just discuss about its purpose?",
        chat_history=history,
        pdf_chunks=[],
        web_results=[],
        extracted_pages=[],
    )
    assert any("FAISS is a vector similarity search library." in m["content"] for m in msgs)
