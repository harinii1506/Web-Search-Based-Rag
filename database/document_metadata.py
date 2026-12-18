"""Persistent metadata store for uploaded and indexed PDF documents."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config.settings import settings


class DocumentMetadataStore:
    """Stores metadata about indexed PDFs so they persist across restarts and avoid duplicates."""

    def __init__(self, metadata_path: Optional[Path] = None) -> None:
        self.metadata_path = Path(metadata_path or (settings.vector_store_dir / "documents.json"))
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self._docs: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if not self.metadata_path.exists():
            return []
        try:
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self) -> None:
        tmp = self.metadata_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._docs, f, ensure_ascii=False, indent=2)
        tmp.replace(self.metadata_path)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all indexed document metadata records."""
        return list(self._docs)

    def get_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        """Find an existing document record by SHA-256 hash."""
        for doc in self._docs:
            if doc.get("file_hash") == file_hash:
                return doc
        return None

    def get_by_id(self, doc_id: str) -> Optional[dict[str, Any]]:
        """Find a document record by doc_id."""
        for doc in self._docs:
            if doc.get("doc_id") == doc_id:
                return doc
        return None

    def add_document(
        self,
        doc_id: str,
        filename: str,
        file_hash: str,
        page_count: int,
        chunk_count: int,
        used_ocr: bool = False,
        file_path: str = "",
    ) -> dict[str, Any]:
        """Add or update a document metadata record."""
        existing = self.get_by_id(doc_id)
        if existing:
            return existing
        record = {
            "doc_id": doc_id,
            "filename": filename,
            "file_hash": file_hash,
            "page_count": page_count,
            "chunk_count": chunk_count,
            "used_ocr": used_ocr,
            "file_path": file_path,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        self._docs.append(record)
        self._save()
        return record

    def remove_document(self, doc_id: str) -> Optional[dict[str, Any]]:
        """Remove a document record and return it if found."""
        for idx, doc in enumerate(self._docs):
            if doc.get("doc_id") == doc_id:
                removed = self._docs.pop(idx)
                self._save()
                return removed
        return None
