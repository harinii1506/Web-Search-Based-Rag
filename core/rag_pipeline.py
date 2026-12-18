"""Traditional Document RAG pipeline for PDF-only retrieval and generation."""

from __future__ import annotations

from typing import Generator, Optional

from core.context_builder import ContextBuilder
from services.llm_service import LLMService
from services.retrieval_service import RetrievalService
from services.vector_store import RetrievedChunk


class DocumentRAGPipeline:
    """Executes PDF retrieval and grounded LLM streaming."""

    def __init__(
        self,
        retrieval_service: Optional[RetrievalService] = None,
        llm_service: Optional[LLMService] = None,
        context_builder: Optional[ContextBuilder] = None,
    ) -> None:
        self.retrieval_service = retrieval_service or RetrievalService()
        self.llm_service = llm_service or LLMService()
        self.context_builder = context_builder or ContextBuilder()

    def retrieve(self, query: str, top_k: int = 5, doc_ids: Optional[list[str]] = None) -> list[RetrievedChunk]:
        return self.retrieval_service.retrieve(query=query, top_k=top_k, doc_ids=doc_ids)

    def stream_answer(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        chat_history: list[dict[str, str]],
    ) -> Generator[str, None, None]:
        messages = self.context_builder.build_messages(
            mode="document_only",
            user_query=query,
            chat_history=chat_history,
            pdf_chunks=chunks,
            web_results=[],
            extracted_pages=[],
        )
        return self.llm_service.stream_chat(messages)
