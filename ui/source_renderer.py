"""Renderers for the single relevant image, web sources, PDF citations, and retrieved chunks."""

from __future__ import annotations

import html
from typing import Any, Optional

import streamlit as st

ROUTE_LABELS = {
    "document_only": "📄 Document RAG",
    "web_only": "🌐 Live Web Search",
    "url_extract": "🔗 Website Extraction",
    "hybrid": "⚡ Hybrid (PDF + Web)",
    "general_chat": "💬 General Chat",
}


def render_route_badge(mode: str, reason: str = "") -> None:
    """Display a compact badge showing which RAG route was selected."""
    label = ROUTE_LABELS.get(mode, mode)
    title_attr = html.escape(reason) if reason else ""
    st.markdown(
        f'<span class="route-badge" title="{title_attr}">{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )


def render_image_result(image: Optional[dict[str, Any]]) -> None:
    """Render the single most relevant image with attribution when available."""
    if not image or not image.get("image_url"):
        return

    st.markdown('<div class="image-card">', unsafe_allow_html=True)
    st.image(image["image_url"], use_container_width=True)
    title = html.escape(str(image.get("title") or "Related Visual"))
    attribution = html.escape(str(image.get("attribution") or "Web Source"))
    source_url = str(image.get("source_url") or image["image_url"])
    st.markdown(
        f'<div class="image-caption">'
        f'<strong>{title}</strong><br/>'
        f'Source: <a href="{html.escape(source_url)}" target="_blank" rel="noopener noreferrer">{attribution}</a>'
        f"</div></div>",
        unsafe_allow_html=True,
    )


def render_sources_and_chunks(metadata: dict[str, Any]) -> None:
    """Render web sources, extracted pages, PDF references, and expandable retrieved chunks."""
    web_results = metadata.get("web_results") or []
    extracted_pages = metadata.get("extracted_pages") or []
    pdf_chunks = metadata.get("pdf_chunks") or []
    errors = list(dict.fromkeys(metadata.get("errors") or []))

    for err in errors:
        st.warning(err)

    if web_results:
        st.markdown("**Web Sources**")
        for idx, res in enumerate(web_results, start=1):
            title = html.escape(str(res.get("title") or res.get("url") or f"Source {idx}"))
            url = html.escape(str(res.get("url") or ""))
            snippet = html.escape(str(res.get("content") or "")[:220])
            st.markdown(
                f'<div class="source-card">'
                f'<a href="{url}" target="_blank" rel="noopener noreferrer">{idx}. {title}</a>'
                f'<div class="source-meta">{url}</div>'
                f'<div class="source-meta">{snippet}...</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    if extracted_pages:
        st.markdown("**Extracted Websites**")
        for page in extracted_pages:
            title = html.escape(str(page.get("title") or page.get("url")))
            url = html.escape(str(page.get("final_url") or page.get("url")))
            method = html.escape(str(page.get("method") or "requests"))
            if page.get("error"):
                st.error(f"{url}: {page['error']}")
            else:
                st.markdown(
                    f'<div class="source-card">'
                    f'<a href="{url}" target="_blank" rel="noopener noreferrer">{title}</a>'
                    f'<div class="source-meta">Extracted via {method} • {url}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

    if pdf_chunks:
        unique_refs: list[str] = []
        for chunk in pdf_chunks:
            ref = f"{chunk.get('filename')} (p. {chunk.get('page_number')})"
            if ref not in unique_refs:
                unique_refs.append(ref)
        st.markdown("**PDF References:** " + " · ".join(f"`{r}`" for r in unique_refs))

        with st.expander(f"View Retrieved Context ({len(pdf_chunks)} chunks)", expanded=False):
            for idx, chunk in enumerate(pdf_chunks, start=1):
                score = chunk.get("score", 0.0)
                st.markdown(
                    f"**Chunk {idx}** — `{chunk.get('filename')}` · Page {chunk.get('page_number')} · Score: `{score:.3f}`"
                )
                st.text(chunk.get("text", ""))
                if idx < len(pdf_chunks):
                    st.divider()
