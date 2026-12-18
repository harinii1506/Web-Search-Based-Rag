"""Intelligent query routing between Document RAG, General Chat, Web Search, URL Extraction, and Hybrid mode."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

RouteMode = Literal["document_only", "web_only", "url_extract", "hybrid", "general_chat"]

URL_PATTERN = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)

DOCUMENT_SIGNALS = (
    "pdf",
    "document",
    "uploaded",
    "this file",
    "the file",
    "this paper",
    "the paper",
    "this report",
    "the report",
    "in my ",
    "from my ",
    "according to the",
    "architecture described",
    "summarize",
    "summary",
    "chapter",
    "section",
    "page ",
)

WEB_SIGNALS = (
    "latest",
    "recent",
    "current",
    "today",
    "news",
    "2025",
    "2026",
    "industry",
    "state of the art",
    "real-world",
    "internet",
    "online",
    "web",
    "search the web",
    "search online",
    "look up",
    "developments in",
    "trends in",
)

COMPARE_SIGNALS = (
    "compare",
    "comparison",
    "versus",
    " vs ",
    "difference between",
    "how does it stack up",
    "with the latest",
    "against current",
)

IMAGE_REQUEST_SIGNALS = (
    "show image",
    "show an image",
    "show me an image",
    "find image",
    "find an image",
    "search image",
    "image of",
    "images of",
    "picture of",
    "pictures of",
    "photo of",
    "photos of",
    "diagram of",
    "visual of",
    "show me a picture",
    "show me a photo",
)


@dataclass
class RouteDecision:
    """Routing outcome with extracted URLs, image flag, and human-readable explanation."""

    mode: RouteMode
    extracted_urls: list[str] = field(default_factory=list)
    should_search_images: bool = False
    reason: str = ""


class QueryRouter:
    """Determines the optimal retrieval strategy without unnecessary web or image searches."""

    @staticmethod
    def extract_urls(text: str) -> list[str]:
        """Extract unique HTTP/HTTPS URLs from text."""
        if not text:
            return []
        found = URL_PATTERN.findall(text)
        unique: list[str] = []
        for url in found:
            cleaned = url.rstrip(".,;:!?")
            if cleaned not in unique:
                unique.append(cleaned)
        return unique

    @staticmethod
    def wants_image(query: str, image_search_enabled: bool = False) -> bool:
        """Trigger image search only when explicitly requested or enabled by user."""
        if image_search_enabled:
            return True
        lower_q = (query or "").lower()
        return any(sig in lower_q for sig in IMAGE_REQUEST_SIGNALS)

    def route(
        self,
        query: str,
        has_documents: bool,
        web_search_enabled: bool = True,
        image_search_enabled: bool = False,
        explicit_url: Optional[str] = None,
    ) -> RouteDecision:
        """Select optimal mode: document_only, web_only, url_extract, hybrid, or general_chat."""
        should_search_images = self.wants_image(query, image_search_enabled=image_search_enabled)

        urls = self.extract_urls(query)
        if explicit_url and explicit_url.strip():
            exp = explicit_url.strip()
            if exp not in urls:
                urls.insert(0, exp)

        if urls:
            return RouteDecision(
                mode="url_extract",
                extracted_urls=urls,
                should_search_images=should_search_images,
                reason="Direct website URL detected for content extraction.",
            )

        lower_q = (query or "").lower()
        has_doc_signal = any(sig in lower_q for sig in DOCUMENT_SIGNALS)
        has_web_signal = any(sig in lower_q for sig in WEB_SIGNALS)
        has_compare_signal = any(sig in lower_q for sig in COMPARE_SIGNALS)

        if has_documents:
            if web_search_enabled and ((has_doc_signal and has_web_signal) or (has_compare_signal and has_web_signal)):
                return RouteDecision(
                    mode="hybrid",
                    should_search_images=should_search_images,
                    reason="Query combines uploaded PDF context with live web information.",
                )
            if web_search_enabled and has_web_signal and not has_doc_signal:
                return RouteDecision(
                    mode="web_only",
                    should_search_images=should_search_images,
                    reason="Query asks about current/external information; routing to live web search.",
                )
            return RouteDecision(
                mode="document_only",
                should_search_images=should_search_images,
                reason="Searching uploaded PDF documents only.",
            )

        # No PDF documents uploaded
        if web_search_enabled and has_web_signal:
            return RouteDecision(
                mode="web_only",
                should_search_images=should_search_images,
                reason="Query asks about current/external information; routing to live web search.",
            )

        return RouteDecision(
            mode="general_chat",
            should_search_images=should_search_images,
            reason="Conversational query handled directly by Groq.",
        )
