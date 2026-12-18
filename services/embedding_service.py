"""Local Sentence-Transformers embedding service with model caching."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import settings

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


class EmbeddingService:
    """Generates normalized dense vector embeddings locally using Sentence Transformers."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.embedding_model

    def _get_model(self) -> SentenceTransformer:
        if self.model_name not in _MODEL_CACHE:
            logger.info("Loading embedding model: %s", self.model_name)
            _MODEL_CACHE[self.model_name] = SentenceTransformer(self.model_name)
        return _MODEL_CACHE[self.model_name]

    @property
    def dimension(self) -> int:
        """Return embedding vector dimensionality."""
        return int(self._get_model().get_sentence_embedding_dimension())

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 2D (1, dim) normalized float32 array."""
        cleaned = (query or "").strip()
        if not cleaned:
            return np.zeros((1, self.dimension), dtype=np.float32)
        return self.embed_texts([cleaned])
