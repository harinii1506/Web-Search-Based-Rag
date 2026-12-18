"""Persistent FAISS vector store supporting document addition, removal, and similarity search."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from config.settings import settings
from services.pdf_processor import PDFChunk

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A retrieved PDF chunk with similarity score."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    score: float


class FAISSVectorStore:
    """Manages a persistent FAISS IndexFlatIP index and aligned chunk metadata."""

    def __init__(self, store_dir: Optional[Path] = None, dimension: int = 384) -> None:
        self.store_dir = Path(store_dir or settings.vector_store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.store_dir / "faiss.index"
        self.chunks_path = self.store_dir / "chunks.json"
        self.dimension = dimension

        self._index: Optional[faiss.IndexFlatIP] = None
        self._chunks: list[dict] = []
        self._load()

    def _load(self) -> None:
        """Load persisted FAISS index and chunk metadata if present."""
        if self.index_path.exists() and self.chunks_path.exists():
            try:
                self._index = faiss.read_index(str(self.index_path))
                self.dimension = self._index.d
                with open(self.chunks_path, "r", encoding="utf-8") as f:
                    self._chunks = json.load(f)
                if self._index.ntotal != len(self._chunks):
                    logger.warning("FAISS index count mismatch; resetting store.")
                    self._reset_empty()
                return
            except Exception as exc:
                logger.warning("Failed to load FAISS index, initializing empty store: %s", exc)
        self._reset_empty()

    def _reset_empty(self) -> None:
        self._index = faiss.IndexFlatIP(self.dimension)
        self._chunks = []

    def _persist(self) -> None:
        """Write FAISS index and chunk metadata to disk."""
        if self._index is None:
            return
        faiss.write_index(self._index, str(self.index_path))
        tmp_path = self.chunks_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._chunks, f, ensure_ascii=False, indent=2)
        tmp_path.replace(self.chunks_path)

    @property
    def total_chunks(self) -> int:
        """Return total number of indexed chunks."""
        return len(self._chunks)

    def add_chunks(self, chunks: list[PDFChunk], embeddings: np.ndarray) -> int:
        """Add chunks and their normalized embeddings to the index and persist."""
        if not chunks or len(embeddings) == 0:
            return 0
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of chunks must match number of embedding rows.")

        dim = int(embeddings.shape[1])
        if self._index is None or (self._index.ntotal == 0 and self.dimension != dim):
            self.dimension = dim
            self._index = faiss.IndexFlatIP(dim)

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        self._index.add(vectors)
        for chunk in chunks:
            self._chunks.append(asdict(chunk))

        self._persist()
        return len(chunks)

    def remove_document(self, doc_id: str, embedding_fn) -> int:
        """Remove all chunks belonging to doc_id and rebuild the FAISS index."""
        before = len(self._chunks)
        remaining = [c for c in self._chunks if c.get("doc_id") != doc_id]
        removed = before - len(remaining)
        if removed == 0:
            return 0

        self._chunks = remaining
        self._index = faiss.IndexFlatIP(self.dimension)
        if remaining:
            texts = [c["text"] for c in remaining]
            vectors = np.ascontiguousarray(embedding_fn(texts), dtype=np.float32)
            if vectors.shape[1] != self.dimension:
                self.dimension = int(vectors.shape[1])
                self._index = faiss.IndexFlatIP(self.dimension)
            self._index.add(vectors)

        self._persist()
        return removed

    def clear(self) -> None:
        """Clear all indexed vectors and metadata."""
        self._reset_empty()
        self._persist()

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        doc_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        """Return top-K most similar chunks, optionally filtered by document IDs."""
        if self._index is None or self._index.ntotal == 0 or top_k <= 0:
            return []

        q_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if q_vec.ndim == 1:
            q_vec = q_vec.reshape(1, -1)

        fetch_k = min(self._index.ntotal, max(top_k * 3, top_k)) if doc_ids else min(self._index.ntotal, top_k)
        scores, indices = self._index.search(q_vec, fetch_k)

        allowed_ids = set(doc_ids) if doc_ids else None
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            if allowed_ids is not None and chunk.get("doc_id") not in allowed_ids:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk["chunk_id"],
                    doc_id=chunk["doc_id"],
                    filename=chunk["filename"],
                    page_number=int(chunk["page_number"]),
                    text=chunk["text"],
                    score=float(score),
                )
            )
            if len(results) >= top_k:
                break

        results.sort(key=lambda c: c.score, reverse=True)
        return results
