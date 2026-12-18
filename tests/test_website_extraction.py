"""Tests for website extraction, SSRF protection, and broken image handling."""

from services.image_search import ImageSearchService
from services.website_extractor import WebsiteExtractorService, validate_public_url


def test_ssrf_blocks_localhost_and_private_ips():
    for bad_url in (
        "http://localhost:8501",
        "http://127.0.0.1:11434/api/tags",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.1/admin",
        "ftp://example.com/file",
        "not-a-url",
    ):
        ok, reason = validate_public_url(bad_url)
        assert not ok, f"Expected SSRF/validation block for {bad_url}"
        assert reason


def test_live_website_extraction():
    extractor = WebsiteExtractorService()
    page = extractor.extract("https://example.com")
    assert page.error is None
    assert "Example Domain" in page.title
    assert len(page.content) > 50


def test_broken_image_url_rejected():
    valid, w, h = ImageSearchService._validate_image_url("https://example.com/does-not-exist-404.png")
    assert not valid
    assert w == 0 and h == 0
