"""Embedding provider backed by SentenceTransformers with explicit TF-IDF fallback."""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


class EmbeddingProvider:
    """Encodes texts into L2-normalized dense float32 vectors."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        allow_tfidf_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.allow_tfidf_fallback = allow_tfidf_fallback
        self.backend = "uninitialized"
        self._st_model = None
        self._tfidf: Optional[TfidfVectorizer] = None

    def _ensure_st_loaded(self) -> bool:
        if self._st_model is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name)
            self.backend = f"sentence_transformers:{self.model_name}"
            return True
        except Exception as exc:  # noqa: BLE001
            if not self.allow_tfidf_fallback:
                raise RuntimeError(
                    f"Failed to load SentenceTransformer '{self.model_name}' and fallback is disabled: {exc}"
                ) from exc
            logger.warning(
                "SentenceTransformer '%s' unavailable (%s); falling back to TF-IDF vectors.",
                self.model_name,
                exc,
            )
            self.backend = "tfidf_fallback"
            return False

    def fit_corpus(self, texts: List[str]) -> np.ndarray:
        """Fit (if using fallback) and encode all corpus texts."""
        if self._ensure_st_loaded():
            vecs = self._st_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=2048)
        mat = self._tfidf.fit_transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return mat / norms

    def encode_queries(self, queries: List[str]) -> np.ndarray:
        """Encode one or more query strings into normalized float32 vectors."""
        if self._st_model is not None:
            vecs = self._st_model.encode(
                queries,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        if self._tfidf is None:
            raise RuntimeError("EmbeddingProvider must call fit_corpus before encode_queries.")
        mat = self._tfidf.transform(queries).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return mat / norms


Embedder = EmbeddingProvider
