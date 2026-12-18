"""Builds bounded, deduplicated LLM message lists from retrieved context and chat history."""

from __future__ import annotations

from config.settings import settings
from core.prompt_templates import (
    SYSTEM_DOCUMENT_ONLY,
    SYSTEM_GENERAL_CHAT,
    SYSTEM_HYBRID,
    SYSTEM_URL_EXTRACT,
    SYSTEM_WEB_ONLY,
)
from services.query_router import RouteMode
from services.tavily_search import WebSearchResult
from services.vector_store import RetrievedChunk
from services.website_extractor import ExtractedWebsite


class ContextBuilder:
    """Formats retrieved context and conversation history within model context limits."""

    def __init__(self, max_context_chars: int | None = None) -> None:
        self.max_context_chars = max_context_chars or settings.max_context_chars

    @staticmethod
    def format_pdf_context(chunks: list[RetrievedChunk], budget: int) -> str:
        if not chunks:
            return "No relevant PDF chunks were retrieved."
        ranked = sorted(chunks, key=lambda c: c.score, reverse=True)
        parts: list[str] = []
        seen_texts: set[str] = set()
        used = 0
        for idx, c in enumerate(ranked, start=1):
            norm_text = c.text.strip()
            if not norm_text or norm_text in seen_texts:
                continue
            seen_texts.add(norm_text)
            block = f"[PDF {idx}] File: {c.filename} | Page: {c.page_number} | Score: {c.score:.3f}\n{norm_text}\n"
            if used + len(block) > budget and parts:
                break
            parts.append(block)
            used += len(block)
        return "\n".join(parts) if parts else "No relevant PDF chunks were retrieved."

    @staticmethod
    def format_web_context(results: list[WebSearchResult], budget: int) -> str:
        if not results:
            return "No web search results were retrieved."
        ranked = sorted(results, key=lambda r: r.score, reverse=True)
        parts: list[str] = []
        seen_urls: set[str] = set()
        used = 0
        for idx, r in enumerate(ranked, start=1):
            if r.url in seen_urls:
                continue
            seen_urls.add(r.url)
            snippet = (r.raw_content[:1500] if r.raw_content else r.content).strip()
            block = f"[Web {idx}] Title: {r.title}\nURL: {r.url}\nContent: {snippet}\n"
            if used + len(block) > budget and parts:
                break
            parts.append(block)
            used += len(block)
        return "\n".join(parts) if parts else "No web search results were retrieved."

    @staticmethod
    def format_extracted_pages(pages: list[ExtractedWebsite], budget: int) -> str:
        if not pages:
            return "No webpage content was extracted."
        parts: list[str] = []
        used = 0
        for idx, p in enumerate(pages, start=1):
            if p.error:
                block = f"[Page {idx}] URL: {p.url}\nExtraction Error: {p.error}\n"
            else:
                remaining = max(500, budget - used - 200)
                body = p.content[:remaining]
                block = (
                    f"[Page {idx}] Title: {p.title}\nURL: {p.final_url}\n"
                    f"Method: {p.method}\nContent:\n{body}\n"
                )
            if used + len(block) > budget and parts:
                break
            parts.append(block)
            used += len(block)
        return "\n".join(parts)

    def build_messages(
        self,
        mode: RouteMode,
        user_query: str,
        chat_history: list[dict[str, str]],
        pdf_chunks: list[RetrievedChunk],
        web_results: list[WebSearchResult],
        extracted_pages: list[ExtractedWebsite],
    ) -> list[dict[str, str]]:
        """Assemble system prompt, bounded recent conversation turns, and grounded context."""
        system_map = {
            "document_only": SYSTEM_DOCUMENT_ONLY,
            "web_only": SYSTEM_WEB_ONLY,
            "url_extract": SYSTEM_URL_EXTRACT,
            "hybrid": SYSTEM_HYBRID,
            "general_chat": SYSTEM_GENERAL_CHAT,
        }
        messages: list[dict[str, str]] = [{"role": "system", "content": system_map[mode]}]

        # Reserve space for response generation by capping history turns and context budget
        history_budget = min(4000, max(1000, self.max_context_chars // 4))
        context_budget = max(1000, self.max_context_chars - history_budget)

        recent_turns: list[dict[str, str]] = []
        used_history = 0
        for m in reversed((chat_history or [])[-6:]):
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if role not in ("user", "assistant") or not content:
                continue
            clipped = content[:1200]
            if used_history + len(clipped) > history_budget and recent_turns:
                break
            recent_turns.append({"role": role, "content": clipped})
            used_history += len(clipped)
        messages.extend(reversed(recent_turns))

        context_sections: list[str] = []
        if mode == "document_only":
            context_sections.append(
                "### RETRIEVED PDF CONTEXT\n" + self.format_pdf_context(pdf_chunks, context_budget)
            )
        elif mode == "web_only":
            context_sections.append(
                "### LIVE WEB SEARCH RESULTS\n" + self.format_web_context(web_results, context_budget)
            )
        elif mode == "url_extract":
            context_sections.append(
                "### EXTRACTED WEBPAGE CONTENT\n"
                + self.format_extracted_pages(extracted_pages, context_budget)
            )
        elif mode == "hybrid":
            half_budget = context_budget // 2
            context_sections.append(
                "### RETRIEVED PDF CONTEXT\n" + self.format_pdf_context(pdf_chunks, half_budget)
            )
            context_sections.append(
                "### LIVE WEB SEARCH RESULTS\n" + self.format_web_context(web_results, half_budget)
            )

        if context_sections:
            user_prompt = (
                "\n\n".join(context_sections)
                + f"\n\n### USER QUESTION\n{user_query}\n\n"
                + "Provide a clear, well-structured, and strictly cited response."
            )
        else:
            user_prompt = user_query
        messages.append({"role": "user", "content": user_prompt})
        return messages
