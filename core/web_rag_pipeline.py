"""Unified Web-Enhanced RAG pipeline orchestrating routing, retrieval, image search, and Groq LLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generator, Optional

from config.settings import settings
from core.context_builder import ContextBuilder
from services.image_search import ImageResult, ImageSearchService
from services.llm_service import LLMService, LLMUnavailableError
from services.query_router import QueryRouter, RouteDecision
from services.retrieval_service import RetrievalService
from services.tavily_search import TavilySearchService, WebSearchResult
from services.vector_store import RetrievedChunk
from services.website_extractor import ExtractedWebsite, WebsiteExtractorService


@dataclass
class ResearchExecution:
    """Holds retrieved evidence, routing metadata, image, and error state."""

    route: RouteDecision
    pdf_chunks: list[RetrievedChunk] = field(default_factory=list)
    web_results: list[WebSearchResult] = field(default_factory=list)
    extracted_pages: list[ExtractedWebsite] = field(default_factory=list)
    image: Optional[ImageResult] = None
    errors: list[str] = field(default_factory=list)
    error_message: Optional[str] = None
    model_used: str = ""
    messages: list[dict[str, str]] = field(default_factory=list)


class WebRAGPipeline:
    """Coordinates query routing, PDF RAG, Tavily search, URL extraction, image search, and Groq."""

    def __init__(
        self,
        retrieval_service: Optional[RetrievalService] = None,
        search_service: Optional[TavilySearchService] = None,
        extractor_service: Optional[WebsiteExtractorService] = None,
        image_service: Optional[ImageSearchService] = None,
        llm_service: Optional[LLMService] = None,
        router: Optional[QueryRouter] = None,
        context_builder: Optional[ContextBuilder] = None,
    ) -> None:
        self.retrieval_service = retrieval_service or RetrievalService()
        self.search_service = search_service or TavilySearchService()
        self.extractor_service = extractor_service or WebsiteExtractorService()
        self.image_service = image_service or ImageSearchService()
        self.llm_service = llm_service or LLMService()
        self.router = router or QueryRouter()
        self.context_builder = context_builder or ContextBuilder()

    def prepare(
        self,
        query: str,
        chat_history: list[dict[str, str]],
        has_documents: bool,
        web_search_enabled: bool = True,
        image_search_enabled: bool = False,
        top_k: Optional[int] = None,
        explicit_url: Optional[str] = None,
        active_doc_ids: Optional[list[str]] = None,
    ) -> ResearchExecution:
        """Run routing, retrieval/search/extraction, and gated image search before LLM generation."""
        route = self.router.route(
            query=query,
            has_documents=has_documents,
            web_search_enabled=web_search_enabled,
            image_search_enabled=image_search_enabled,
            explicit_url=explicit_url,
        )

        execution = ResearchExecution(route=route)
        k = top_k or settings.default_top_k

        if route.mode in ("document_only", "hybrid"):
            execution.pdf_chunks = self.retrieval_service.retrieve(
                query=query,
                top_k=k,
                doc_ids=active_doc_ids,
            )

        if route.mode in ("web_only", "hybrid"):
            search_resp = self.search_service.search(query=query, max_results=settings.tavily_max_results)
            if search_resp.error and search_resp.error not in execution.errors:
                execution.errors.append(search_resp.error)
            execution.web_results = search_resp.results

        if route.mode == "url_extract":
            for url in route.extracted_urls:
                page = self.extractor_service.extract(url)
                if page.error:
                    err = f"{url}: {page.error}"
                    if err not in execution.errors:
                        execution.errors.append(err)
                execution.extracted_pages.append(page)

        # Only trigger image search when explicitly requested or enabled by user
        if route.should_search_images:
            subject_hint: Optional[str] = None
            preferred_url: Optional[str] = None
            preferred_source: Optional[str] = None
            if execution.extracted_pages and not execution.extracted_pages[0].error:
                first_page = execution.extracted_pages[0]
                subject_hint = first_page.title
                if first_page.og_image:
                    preferred_url = first_page.og_image
                    preferred_source = first_page.final_url

            execution.image = self.image_service.find_relevant_image(
                user_query=query,
                subject_hint=subject_hint,
                preferred_url=preferred_url,
                preferred_source_url=preferred_source,
            )

        execution.messages = self.context_builder.build_messages(
            mode=route.mode,
            user_query=query,
            chat_history=chat_history,
            pdf_chunks=execution.pdf_chunks,
            web_results=execution.web_results,
            extracted_pages=execution.extracted_pages,
        )
        return execution

    def stream_response(self, execution: ResearchExecution) -> Generator[str, None, None]:
        """Stream LLM tokens for a prepared ResearchExecution, recording any error once."""
        try:
            for token in self.llm_service.stream_chat(execution.messages):
                yield token
            execution.model_used = self.llm_service.active_model
        except LLMUnavailableError as exc:
            execution.error_message = str(exc)

    def generate_response(self, execution: ResearchExecution) -> str:
        """Non-streaming response helper for a prepared ResearchExecution."""
        try:
            reply = self.llm_service.chat(execution.messages)
            execution.model_used = self.llm_service.active_model
            return reply
        except LLMUnavailableError as exc:
            execution.error_message = str(exc)
            return ""
