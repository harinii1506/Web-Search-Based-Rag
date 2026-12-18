"""Independent automatic image retrieval service with strict relevance validation."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

import requests
from PIL import Image
from tavily import TavilyClient

from config.settings import settings
from services.website_extractor import validate_public_url

logger = logging.getLogger(__name__)

QUERY_STOPWORDS = {
    "show",
    "me",
    "an",
    "a",
    "the",
    "image",
    "images",
    "picture",
    "pictures",
    "photo",
    "photos",
    "diagram",
    "visual",
    "of",
    "for",
    "find",
    "search",
    "get",
    "give",
    "about",
    "with",
    "and",
    "or",
    "in",
    "on",
    "is",
    "are",
    "what",
    "how",
    "please",
}


@dataclass
class ImageResult:
    """Single validated image result with attribution metadata."""

    image_url: str
    source_url: str
    title: str
    attribution: str
    width: int = 0
    height: int = 0


class ImageSearchService:
    """Finds and validates the single most relevant real image when requested."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = (api_key or settings.tavily_api_key or "").strip()
        self._client: Optional[TavilyClient] = None

    def _get_tavily_client(self) -> Optional[TavilyClient]:
        if not self._api_key:
            return None
        if self._client is None:
            self._client = TavilyClient(api_key=self._api_key)
        return self._client

    @staticmethod
    def build_image_query(user_query: str, subject_hint: Optional[str] = None) -> str:
        """Extract a concise, relevant image search query from the user's request."""
        if subject_hint and subject_hint.strip():
            return subject_hint.strip()[:120]

        cleaned = re.sub(r"https?://\S+", "", user_query or "").strip()
        tokens = [
            tok
            for tok in re.findall(r"[A-Za-z0-9\-]+", cleaned)
            if tok.lower() not in QUERY_STOPWORDS and len(tok) > 1
        ]
        if tokens:
            return " ".join(tokens[:10])[:100]
        return re.sub(r"\s+", " ", cleaned).strip()[:100]

    @staticmethod
    def _is_relevant_candidate(candidate: dict[str, str], image_query: str) -> bool:
        """Verify candidate metadata shares meaningful terms with the image query."""
        query_tokens = {
            tok.lower()
            for tok in re.findall(r"[A-Za-z0-9]+", image_query)
            if tok.lower() not in QUERY_STOPWORDS and len(tok) > 2
        }
        if not query_tokens:
            return True

        haystack = " ".join(
            [
                candidate.get("title", ""),
                candidate.get("image_url", ""),
                candidate.get("source_url", ""),
            ]
        ).lower()
        return any(tok in haystack for tok in query_tokens)

    @staticmethod
    def _validate_image_url(image_url: str) -> tuple[bool, int, int]:
        """Verify that image_url is SSRF-safe, reachable, and decodes to a valid image >= 100x100."""
        ok, _ = validate_public_url(image_url)
        if not ok:
            return False, 0, 0

        try:
            resp = requests.get(
                image_url,
                headers={"User-Agent": settings.user_agent},
                timeout=6,
                stream=True,
            )
            if resp.status_code != 200:
                return False, 0, 0

            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "image/" not in content_type or "svg" in content_type:
                return False, 0, 0

            raw_bytes = resp.raw.read(3 * 1024 * 1024, decode_content=True)
            if not raw_bytes:
                return False, 0, 0

            with Image.open(io.BytesIO(raw_bytes)) as img:
                width, height = img.size
                if width < 100 or height < 100:
                    return False, 0, 0
                return True, width, height
        except Exception:
            return False, 0, 0

    def _search_tavily_images(self, image_query: str) -> list[dict[str, str]]:
        """Query Tavily for image candidates."""
        client = self._get_tavily_client()
        if client is None or not image_query:
            return []

        candidates: list[dict[str, str]] = []
        try:
            resp: dict[str, Any] = client.search(
                query=image_query,
                max_results=3,
                search_depth="basic",
                include_images=True,
                include_image_descriptions=True,
            )
            images = resp.get("images") or []
            web_results = resp.get("results") or []
            fallback_source = web_results[0].get("url", "") if web_results else ""

            for item in images:
                if isinstance(item, str):
                    candidates.append(
                        {
                            "image_url": item,
                            "source_url": fallback_source or item,
                            "title": image_query,
                            "attribution": urlparse(fallback_source or item).netloc,
                        }
                    )
                elif isinstance(item, dict):
                    url = (item.get("url") or "").strip()
                    if not url:
                        continue
                    desc = (item.get("description") or "").strip()
                    if not desc:
                        continue
                    candidates.append(
                        {
                            "image_url": url,
                            "source_url": fallback_source or url,
                            "title": desc,
                            "attribution": urlparse(fallback_source or url).netloc,
                        }
                    )
        except Exception as exc:
            logger.warning("Tavily image search failed: %s", type(exc).__name__)
        return candidates

    def _search_wikimedia_images(self, image_query: str) -> list[dict[str, str]]:
        """Fallback to Wikimedia Commons for real, attributed images."""
        if not image_query:
            return []
        candidates: list[dict[str, str]] = []
        try:
            params = {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": image_query,
                "gsrlimit": 5,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata",
            }
            resp = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params=params,
                headers={"User-Agent": settings.user_agent},
                timeout=6,
            )
            if resp.status_code != 200:
                return candidates

            pages = (resp.json().get("query") or {}).get("pages") or {}
            for page in pages.values():
                info_list = page.get("imageinfo") or []
                if not info_list:
                    continue
                info = info_list[0]
                img_url = (info.get("url") or "").strip()
                if not img_url or img_url.lower().endswith(".svg"):
                    continue
                meta = info.get("extmetadata") or {}
                artist = (meta.get("Artist") or {}).get("value", "Wikimedia Commons")
                clean_artist = re.sub(r"<[^>]+>", "", artist).strip() or "Wikimedia Commons"
                candidates.append(
                    {
                        "image_url": img_url,
                        "source_url": info.get("descriptionurl") or img_url,
                        "title": (page.get("title") or image_query).replace("File:", ""),
                        "attribution": f"Wikimedia Commons ({clean_artist[:60]})",
                    }
                )
        except Exception as exc:
            logger.warning("Wikimedia image search failed: %s", type(exc).__name__)
        return candidates

    def find_relevant_image(
        self,
        user_query: str,
        subject_hint: Optional[str] = None,
        preferred_url: Optional[str] = None,
        preferred_source_url: Optional[str] = None,
    ) -> Optional[ImageResult]:
        """Return the single most relevant validated image, or None if none is reliable."""
        image_query = self.build_image_query(user_query, subject_hint=subject_hint)
        if not image_query:
            return None

        candidates: list[dict[str, str]] = []
        if preferred_url:
            candidates.append(
                {
                    "image_url": preferred_url,
                    "source_url": preferred_source_url or preferred_url,
                    "title": subject_hint or image_query,
                    "attribution": urlparse(preferred_source_url or preferred_url).netloc,
                }
            )

        candidates.extend(self._search_tavily_images(image_query))
        if len(candidates) <= 1:
            candidates.extend(self._search_wikimedia_images(image_query))

        seen_urls: set[str] = set()
        seen_titles: set[str] = set()
        for candidate in candidates:
            img_url = candidate["image_url"]
            norm_title = candidate.get("title", "").strip().lower()
            if img_url in seen_urls or (norm_title and norm_title in seen_titles):
                continue
            seen_urls.add(img_url)
            if norm_title:
                seen_titles.add(norm_title)

            if not self._is_relevant_candidate(candidate, image_query):
                continue

            valid, width, height = self._validate_image_url(img_url)
            if valid:
                return ImageResult(
                    image_url=img_url,
                    source_url=candidate["source_url"],
                    title=candidate["title"],
                    attribution=candidate["attribution"] or "Web Source",
                    width=width,
                    height=height,
                )

        return None
