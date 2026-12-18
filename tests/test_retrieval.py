"""Tests for local embeddings, FAISS persistence, top-K retrieval, and document removal."""

from pathlib import Path

from services.embedding_service import EmbeddingService
from services.pdf_processor import PDFChunk
from services.retrieval_service import RetrievalService
from services.vector_store import FAISSVectorStore


def test_faiss_persistence_retrieval_and_removal(tmp_path: Path):
    emb = EmbeddingService()
    store = FAISSVectorStore(store_dir=tmp_path / "vec")
    retrieval = RetrievalService(embedding_service=emb, vector_store=store)

    chunks = [
        PDFChunk(
            chunk_id="doc1_p1_c0",
            doc_id="doc1",
            filename="rag_paper.pdf",
            page_number=1,
            text="FAISS provides fast dense vector similarity search for local RAG pipelines.",
        ),
        PDFChunk(
            chunk_id="doc2_p3_c0",
            doc_id="doc2",
            filename="cooking.pdf",
            page_number=3,
            text="Bake sourdough bread at 230 degrees Celsius with steam for 20 minutes.",
        ),
    ]
    added = retrieval.index_chunks(chunks)
    assert added == 2

    # Reload from disk to verify persistence (Acceptance Test 7)
    reloaded_store = FAISSVectorStore(store_dir=tmp_path / "vec")
    reloaded_retrieval = RetrievalService(embedding_service=emb, vector_store=reloaded_store)

    results = reloaded_retrieval.retrieve("How does FAISS similarity search work?", top_k=1)
    assert len(results) == 1
    assert results[0].filename == "rag_paper.pdf"
    assert results[0].page_number == 1

    removed = reloaded_retrieval.remove_document("doc1")
    assert removed == 1
    assert reloaded_store.total_chunks == 1
