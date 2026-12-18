"""Retrieval service coordinating query embedding and FAISS similarity search."""

from __future__ import annotations

from typing import Optional

from config.settings import settings
from services.embedding_service import EmbeddingService
from services.pdf_processor import PDFChunk
from services.vector_store import FAISSVectorStore, RetrievedChunk


class RetrievalService:
    """Provides document indexing, removal, and ranked top-K chunk retrieval."""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[FAISSVectorStore] = None,
    ) -> None:
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or FAISSVectorStore()

    def index_chunks(self, chunks: list[PDFChunk]) -> int:
        """Embed and store PDF chunks in the persistent vector index."""
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        embeddings = self.embedding_service.embed_texts(texts)
        return self.vector_store.add_chunks(chunks, embeddings)

    def remove_document(self, doc_id: str) -> int:
        """Remove a document's chunks from the vector store."""
        return self.vector_store.remove_document(doc_id, self.embedding_service.embed_texts)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        """Convert user query to embedding and retrieve ranked top-K chunks."""
        if self.vector_store.total_chunks == 0:
            return []
        k = top_k or settings.default_top_k
        query_vec = self.embedding_service.embed_query(query)
        return self.vector_store.search(query_vec, top_k=k, doc_ids=doc_ids)
