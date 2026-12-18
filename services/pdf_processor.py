"""PDF ingestion, validation, OCR fallback, cleaning, and boundary-aware chunking."""

from __future__ import annotations

import hashlib
import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
from PIL import Image

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class PDFChunk:
    """A single text chunk extracted from a PDF page with full provenance."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str


@dataclass
class PDFProcessResult:
    """Result of processing an uploaded PDF document."""

    doc_id: str
    filename: str
    file_hash: str
    page_count: int
    chunks: list[PDFChunk] = field(default_factory=list)
    used_ocr: bool = False
    error: Optional[str] = None


class PDFProcessor:
    """Extracts, cleans, and chunks text from PDF documents with OCR fallback."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

    @staticmethod
    def validate_file(filename: str, file_bytes: bytes) -> tuple[bool, str]:
        """Validate uploaded PDF extension, non-emptiness, and size limit."""
        ext = Path(filename).suffix.lower()
        if ext not in settings.allowed_extensions:
            return False, f"Unsupported file type '{ext}'. Only PDF files are allowed."
        if not file_bytes:
            return False, "Uploaded PDF file is empty."
        max_bytes = settings.max_file_size_mb * 1024 * 1024
        if len(file_bytes) > max_bytes:
            return False, f"File exceeds maximum allowed size of {settings.max_file_size_mb} MB."
        return True, ""

    @staticmethod
    def compute_hash(file_bytes: bytes) -> str:
        """Return SHA-256 hex digest of file contents."""
        return hashlib.sha256(file_bytes).hexdigest()

    @staticmethod
    def clean_text(text: str) -> str:
        """Clean extracted PDF text while preserving paragraph boundaries."""
        if not text:
            return ""
        # Join words hyphenated across line breaks
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse 3+ newlines into paragraph break
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Collapse runs of spaces/tabs
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
        cleaned = "\n".join(lines)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned

    def chunk_text(self, text: str) -> list[str]:
        """Split text into chunks respecting paragraph and sentence boundaries."""
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        chunks: list[str] = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            if end < text_len:
                window = text[start:end]
                # Prefer paragraph boundary, then sentence boundary, then space
                split_idx = window.rfind("\n\n")
                if split_idx < int(self.chunk_size * 0.4):
                    sentence_candidates = [
                        window.rfind(". "),
                        window.rfind("? "),
                        window.rfind("! "),
                        window.rfind(".\n"),
                    ]
                    best_sentence = max(sentence_candidates)
                    if best_sentence >= int(self.chunk_size * 0.4):
                        split_idx = best_sentence + 1
                    else:
                        space_idx = window.rfind(" ")
                        if space_idx >= int(self.chunk_size * 0.5):
                            split_idx = space_idx
                        else:
                            split_idx = len(window)
                end = start + split_idx

            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= text_len:
                break

            next_start = max(end - self.chunk_overlap, start + 1)
            start = next_start

        return chunks

    @staticmethod
    def _ocr_page(page: fitz.Page) -> tuple[str, Optional[str]]:
        """Run Tesseract OCR on a single rendered PDF page."""
        try:
            import pytesseract

            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            with Image.open(io.BytesIO(img_bytes)) as img:
                text = pytesseract.image_to_string(img)
            return text, None
        except Exception as exc:
            err_str = str(exc)
            if "tesseract" in err_str.lower() and ("not installed" in err_str.lower() or "not found" in err_str.lower()):
                return "", "PDF appears to be scanned, and Tesseract OCR is not installed on this system."
            return "", f"OCR fallback failed: {err_str}"

    def process_pdf(self, filename: str, file_bytes: bytes, doc_id: Optional[str] = None) -> PDFProcessResult:
        """Extract text from all pages, apply OCR fallback if scanned, and produce chunks."""
        valid, reason = self.validate_file(filename, file_bytes)
        file_hash = self.compute_hash(file_bytes) if file_bytes else ""
        resolved_doc_id = doc_id or file_hash[:16]

        if not valid:
            return PDFProcessResult(
                doc_id=resolved_doc_id,
                filename=filename,
                file_hash=file_hash,
                page_count=0,
                error=reason,
            )

        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            return PDFProcessResult(
                doc_id=resolved_doc_id,
                filename=filename,
                file_hash=file_hash,
                page_count=0,
                error=f"Could not open PDF '{filename}': {exc}",
            )

        try:
            page_count = len(doc)
            if page_count == 0:
                return PDFProcessResult(
                    doc_id=resolved_doc_id,
                    filename=filename,
                    file_hash=file_hash,
                    page_count=0,
                    error=f"PDF '{filename}' contains 0 pages.",
                )

            page_texts: list[tuple[int, str]] = []
            for idx in range(page_count):
                page = doc[idx]
                raw = page.get_text("text") or ""
                cleaned = self.clean_text(raw)
                page_texts.append((idx + 1, cleaned))

            total_chars = sum(len(t) for _, t in page_texts)
            used_ocr = False
            ocr_error: Optional[str] = None

            if total_chars < max(30, page_count * 20):
                ocr_pages: list[tuple[int, str]] = []
                for idx in range(page_count):
                    ocr_raw, err = self._ocr_page(doc[idx])
                    if err:
                        ocr_error = err
                        break
                    ocr_pages.append((idx + 1, self.clean_text(ocr_raw)))

                if not ocr_error and sum(len(t) for _, t in ocr_pages) > total_chars:
                    page_texts = ocr_pages
                    used_ocr = True

            chunks: list[PDFChunk] = []
            for page_num, page_text in page_texts:
                if not page_text:
                    continue
                for chunk_idx, chunk_str in enumerate(self.chunk_text(page_text)):
                    chunk_id = f"{resolved_doc_id}_p{page_num}_c{chunk_idx}"
                    chunks.append(
                        PDFChunk(
                            chunk_id=chunk_id,
                            doc_id=resolved_doc_id,
                            filename=filename,
                            page_number=page_num,
                            text=chunk_str,
                        )
                    )

            if not chunks:
                err_msg = ocr_error or f"No extractable text found in '{filename}'. The PDF may be empty or image-only."
                return PDFProcessResult(
                    doc_id=resolved_doc_id,
                    filename=filename,
                    file_hash=file_hash,
                    page_count=page_count,
                    used_ocr=used_ocr,
                    error=err_msg,
                )

            return PDFProcessResult(
                doc_id=resolved_doc_id,
                filename=filename,
                file_hash=file_hash,
                page_count=page_count,
                chunks=chunks,
                used_ocr=used_ocr,
            )
        finally:
            doc.close()
