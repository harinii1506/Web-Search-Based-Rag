"""Real website access and content extraction with SSRF protection and Playwright fallback."""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from config.settings import settings

logger = logging.getLogger(__name__)

BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "0.0.0.0"}
STRIP_TAGS = ("script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "iframe")
JS_WALL_HINTS = (
    "enable javascript",
    "javascript is required",
    "please turn javascript on",
    "you need to enable javascript",
)


@dataclass
class ExtractedWebsite:
    """Extracted and cleaned content from a live webpage."""

    url: str
    final_url: str
    title: str
    content: str
    description: str = ""
    author: str = ""
    og_image: str = ""
    method: str = "requests"
    error: Optional[str] = None
    cached: bool = False


def _is_public_ip(ip_str: str) -> bool:
    """Return True only if ip_str is a globally routable public IP address."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return not (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_url(url: str) -> tuple[bool, str]:
    """Validate URL format and ensure it does not target private/local networks (SSRF protection)."""
    raw = (url or "").strip()
    if not raw:
        return False, "URL cannot be empty."

    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return False, "Only http and https URLs are supported."
    if not parsed.netloc or not parsed.hostname:
        return False, "Invalid URL: missing hostname."

    hostname = parsed.hostname.lower().strip(".")
    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(".local") or hostname.endswith(".internal"):
        return False, "Access to local or internal hostnames is blocked for security."

    try:
        addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        return False, f"Could not resolve hostname '{hostname}'."

    if not addr_info:
        return False, f"No network address resolved for '{hostname}'."

    for entry in addr_info:
        ip_addr = entry[4][0]
        if not _is_public_ip(ip_addr):
            return False, "Access to private, loopback, or reserved IP addresses is blocked."

    return True, ""


class WebsiteExtractorService:
    """Fetches, validates, and extracts clean article text from websites."""

    def __init__(self, cache_ttl_seconds: int = 600) -> None:
        self._cache_ttl = cache_ttl_seconds
        self._cache: dict[str, tuple[float, ExtractedWebsite]] = {}

    def _is_allowed_by_robots(self, url: str) -> bool:
        """Check robots.txt politely with a short timeout; fail open if robots.txt is absent."""
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        try:
            resp = requests.get(
                robots_url,
                headers={"User-Agent": settings.user_agent},
                timeout=3,
                allow_redirects=False,
            )
            if resp.status_code != 200:
                return True
            rp = RobotFileParser()
            rp.parse(resp.text.splitlines())
            return rp.can_fetch("*", url)
        except Exception:
            return True

    def _fetch_with_safe_redirects(self, url: str, max_redirects: int = 5) -> requests.Response:
        """Perform HTTP GET while validating every redirect target against SSRF rules."""
        current_url = url
        headers = {
            "User-Agent": settings.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        for _ in range(max_redirects + 1):
            ok, reason = validate_public_url(current_url)
            if not ok:
                raise ValueError(reason)

            resp = requests.get(
                current_url,
                headers=headers,
                timeout=settings.request_timeout,
                allow_redirects=False,
            )
            if resp.is_redirect or resp.is_permanent_redirect:
                location = resp.headers.get("Location")
                if not location:
                    return resp
                current_url = urljoin(current_url, location)
                continue
            return resp
        raise ValueError("Too many redirects while fetching the URL.")

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalize whitespace and drop empty lines."""
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
        non_empty = [line for line in lines if len(line) > 1]
        return "\n\n".join(non_empty)

    def _parse_html(self, html: str, url: str, final_url: str, method: str) -> ExtractedWebsite:
        """Extract title, metadata, and main readable content from HTML."""
        soup = BeautifulSoup(html, "lxml")

        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            title = og_title["content"].strip() or title

        description = ""
        desc_tag = soup.find("meta", attrs={"name": "description"}) or soup.find(
            "meta", property="og:description"
        )
        if desc_tag and desc_tag.get("content"):
            description = desc_tag["content"].strip()

        author = ""
        author_tag = soup.find("meta", attrs={"name": "author"})
        if author_tag and author_tag.get("content"):
            author = author_tag["content"].strip()

        og_image = ""
        img_tag = soup.find("meta", property="og:image")
        if img_tag and img_tag.get("content"):
            og_image = urljoin(final_url, img_tag["content"].strip())

        for tag_name in STRIP_TAGS:
            for tag in soup.find_all(tag_name):
                tag.decompose()

        main_container = soup.find("article") or soup.find("main") or soup.find("body") or soup
        raw_text = main_container.get_text(separator="\n")
        cleaned = self._clean_text(raw_text)

        return ExtractedWebsite(
            url=url,
            final_url=final_url,
            title=title or final_url,
            content=cleaned,
            description=description,
            author=author,
            og_image=og_image,
            method=method,
        )

    def _extract_with_playwright(self, url: str) -> ExtractedWebsite:
        """Fallback extraction using headless Chromium for JavaScript-heavy pages."""
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                context = browser.new_context(user_agent=settings.user_agent)
                page = context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=settings.request_timeout * 1000)
                page.wait_for_timeout(1500)
                final_url = page.url
                ok, reason = validate_public_url(final_url)
                if not ok:
                    return ExtractedWebsite(
                        url=url,
                        final_url=final_url,
                        title=url,
                        content="",
                        method="playwright",
                        error=reason,
                    )
                html = page.content()
                return self._parse_html(html, url=url, final_url=final_url, method="playwright")
            finally:
                browser.close()

    def extract(self, url: str) -> ExtractedWebsite:
        """Validate and extract readable content from a public website URL."""
        cleaned_url = (url or "").strip()
        cached_entry = self._cache.get(cleaned_url)
        if cached_entry is not None:
            ts, cached_page = cached_entry
            if time.time() - ts < self._cache_ttl:
                return ExtractedWebsite(
                    url=cached_page.url,
                    final_url=cached_page.final_url,
                    title=cached_page.title,
                    content=cached_page.content,
                    description=cached_page.description,
                    author=cached_page.author,
                    og_image=cached_page.og_image,
                    method=cached_page.method,
                    error=cached_page.error,
                    cached=True,
                )

        ok, reason = validate_public_url(cleaned_url)
        if not ok:
            return ExtractedWebsite(
                url=cleaned_url,
                final_url=cleaned_url,
                title=cleaned_url,
                content="",
                error=reason,
            )

        if not self._is_allowed_by_robots(cleaned_url):
            return ExtractedWebsite(
                url=cleaned_url,
                final_url=cleaned_url,
                title=cleaned_url,
                content="",
                error="Access disallowed by the website's robots.txt policy.",
            )

        try:
            resp = self._fetch_with_safe_redirects(cleaned_url)
            if resp.status_code in (401, 403, 429):
                return ExtractedWebsite(
                    url=cleaned_url,
                    final_url=resp.url,
                    title=cleaned_url,
                    content="",
                    error=f"Website blocked automated access (HTTP {resp.status_code}).",
                )
            if resp.status_code >= 400:
                return ExtractedWebsite(
                    url=cleaned_url,
                    final_url=resp.url,
                    title=cleaned_url,
                    content="",
                    error=f"Failed to fetch website (HTTP {resp.status_code}).",
                )

            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" not in content_type and "application/xhtml" not in content_type:
                return ExtractedWebsite(
                    url=cleaned_url,
                    final_url=resp.url,
                    title=cleaned_url,
                    content="",
                    error=f"Unsupported content type for webpage extraction: {content_type or 'unknown'}.",
                )

            extracted = self._parse_html(resp.text, url=cleaned_url, final_url=resp.url, method="requests")
            lower_content = extracted.content.lower()
            needs_js = len(extracted.content) < 250 or any(hint in lower_content for hint in JS_WALL_HINTS)

            if needs_js and settings.enable_playwright_fallback:
                try:
                    pw_extracted = self._extract_with_playwright(cleaned_url)
                    if not pw_extracted.error and len(pw_extracted.content) > len(extracted.content):
                        extracted = pw_extracted
                except Exception as pw_exc:
                    logger.warning("Playwright fallback failed for %s: %s", cleaned_url, pw_exc)

            if not extracted.content:
                extracted.error = "No readable article text could be extracted from this page."

            self._cache[cleaned_url] = (time.time(), extracted)
            return extracted

        except requests.Timeout:
            return ExtractedWebsite(
                url=cleaned_url,
                final_url=cleaned_url,
                title=cleaned_url,
                content="",
                error="Website request timed out.",
            )
        except ValueError as val_exc:
            return ExtractedWebsite(
                url=cleaned_url,
                final_url=cleaned_url,
                title=cleaned_url,
                content="",
                error=str(val_exc),
            )
        except requests.RequestException as req_exc:
            return ExtractedWebsite(
                url=cleaned_url,
                final_url=cleaned_url,
                title=cleaned_url,
                content="",
                error=f"Network error while accessing website: {req_exc}",
            )
