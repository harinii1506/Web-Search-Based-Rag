"""Dedicated Tavily live web search service with caching and error handling."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from tavily import TavilyClient

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class WebSearchResult:
    """Represents a single ranked web search result."""

    title: str
    url: str
    content: str
    score: float = 0.0
    raw_content: Optional[str] = None
    published_date: Optional[str] = None


@dataclass
class WebSearchResponse:
    """Structured response from the web search service."""

    query: str
    results: list[WebSearchResult] = field(default_factory=list)
    error: Optional[str] = None
    cached: bool = False


class TavilySearchService:
    """Handles live internet search via the Tavily API."""

    def __init__(self, api_key: Optional[str] = None, cache_ttl_seconds: int = 300) -> None:
        self._api_key = (api_key or settings.tavily_api_key or "").strip()
        self._cache_ttl = cache_ttl_seconds
        self._cache: dict[str, tuple[float, WebSearchResponse]] = {}
        self._client: Optional[TavilyClient] = None

    @property
    def is_configured(self) -> bool:
        """Return True if a non-empty Tavily API key is available."""
        return bool(self._api_key)

    def _get_client(self) -> TavilyClient:
        if not self._api_key:
            raise ValueError("Tavily API key is not configured. Set TAVILY_API_KEY in .env.")
        if self._client is None:
            self._client = TavilyClient(api_key=self._api_key)
        return self._client

    def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        search_depth: str = "advanced",
        include_raw_content: bool = False,
    ) -> WebSearchResponse:
        """Search the live web using Tavily and return ranked results."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return WebSearchResponse(query="", error="Search query cannot be empty.")

        limit = max_results or settings.tavily_max_results
        cache_key = f"{cleaned_query}|{limit}|{search_depth}|{include_raw_content}"

        cached_entry = self._cache.get(cache_key)
        if cached_entry is not None:
            ts, cached_response = cached_entry
            if time.time() - ts < self._cache_ttl:
                return WebSearchResponse(
                    query=cached_response.query,
                    results=cached_response.results,
                    error=cached_response.error,
                    cached=True,
                )

        if not self.is_configured:
            return WebSearchResponse(
                query=cleaned_query,
                error="Tavily API key is missing. Configure TAVILY_API_KEY in your .env file.",
            )

        try:
            client = self._get_client()
            raw_resp: dict[str, Any] = client.search(
                query=cleaned_query,
                max_results=limit,
                search_depth=search_depth,
                include_raw_content=include_raw_content,
                include_images=False,
            )

            raw_results = raw_resp.get("results", []) or []
            parsed_results: list[WebSearchResult] = []
            for item in raw_results:
                url = (item.get("url") or "").strip()
                if not url:
                    continue
                parsed_results.append(
                    WebSearchResult(
                        title=(item.get("title") or url).strip(),
                        url=url,
                        content=(item.get("content") or "").strip(),
                        score=float(item.get("score") or 0.0),
                        raw_content=item.get("raw_content"),
                        published_date=item.get("published_date"),
                    )
                )

            parsed_results.sort(key=lambda r: r.score, reverse=True)

            response = WebSearchResponse(query=cleaned_query, results=parsed_results)
            if not parsed_results:
                response.error = "No relevant web results were found for this query."

            self._cache[cache_key] = (time.time(), response)
            return response

        except TimeoutError:
            logger.warning("Tavily search timed out for query: %s", cleaned_query)
            return WebSearchResponse(
                query=cleaned_query,
                error="Web search timed out. Please try again.",
            )
        except Exception as exc:
            err_msg = str(exc)
            lower_err = err_msg.lower()
            if "rate limit" in lower_err or "429" in lower_err:
                friendly = "Tavily API rate limit reached. Please wait a moment and try again."
            elif "unauthorized" in lower_err or "401" in lower_err or "invalid api key" in lower_err:
                friendly = "Tavily API authentication failed. Please verify TAVILY_API_KEY in .env."
            else:
                friendly = f"Web search failed: {err_msg}"
            logger.exception("Tavily search error")
            return WebSearchResponse(query=cleaned_query, error=friendly)
