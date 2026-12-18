"""Tests for PDF validation, extraction, cleaning, chunking, and empty PDF handling."""

import fitz

from services.pdf_processor import PDFProcessor


def _make_sample_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_pdf_validation_rejects_non_pdf_and_empty():
    ok, msg = PDFProcessor.validate_file("notes.txt", b"hello")
    assert not ok
    assert "PDF" in msg

    ok_empty, msg_empty = PDFProcessor.validate_file("empty.pdf", b"")
    assert not ok_empty
    assert "empty" in msg_empty.lower()


def test_pdf_extraction_preserves_page_numbers_and_chunks():
    pdf_bytes = _make_sample_pdf(
        [
            "Page one introduces the modular RAG architecture using FAISS and Sentence Transformers.",
            "Page two explains hybrid routing between local PDF documents and live Tavily web search.",
        ]
    )
    processor = PDFProcessor(chunk_size=120, chunk_overlap=20)
    result = processor.process_pdf("architecture.pdf", pdf_bytes)

    assert result.error is None
    assert result.page_count == 2
    assert len(result.chunks) >= 2
    pages = {c.page_number for c in result.chunks}
    assert pages == {1, 2}
    assert all(c.filename == "architecture.pdf" for c in result.chunks)


def test_empty_pdf_returns_clear_error():
    pdf_bytes = _make_sample_pdf([""])
    processor = PDFProcessor()
    result = processor.process_pdf("blank.pdf", pdf_bytes)
    assert result.error is not None
    assert len(result.chunks) == 0
