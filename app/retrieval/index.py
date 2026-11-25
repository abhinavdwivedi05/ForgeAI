"""Hybrid retriever combining FAISS dense search with BM25 lexical scoring."""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # noqa: BLE001
    faiss = None  # type: ignore

logger = logging.getLogger(__name__)

from app.ingestion.chunker import TextChunk
from app.retrieval.embeddings import EmbeddingProvider
from app.schemas.agent import RetrievalConfig


def _tokenize(text: str) -> List[str]:
    raw = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", text.lower())
    tokens: List[str] = []
    for tok in raw:
        tokens.append(tok)
        if "_" in tok or "-" in tok:
            for part in re.split(r"[_-]+", tok):
                if len(part) >= 2:
                    tokens.append(part)
    return tokens


@dataclass
class RetrievedChunk:
    """A retrieved chunk along with dense, lexical, and combined hybrid scores."""

    chunk: TextChunk
    score: float
    dense_score: float
    lexical_score: float


class _BM25Scorer:
    """Lightweight BM25 lexical scorer over indexed chunks."""

    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(t) for t in texts]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avg_len = sum(self.doc_lens) / max(1, len(self.doc_lens))
        self.doc_freqs: List[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]

        df: Dict[str, int] = {}
        for freqs in self.doc_freqs:
            for term in freqs:
                df[term] = df.get(term, 0) + 1
        n_docs = len(texts)
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        q_tokens = _tokenize(query)
        scores = np.zeros(len(self.doc_tokens), dtype=np.float32)
        if not q_tokens or not self.doc_tokens:
            return scores
        for i, freqs in enumerate(self.doc_freqs):
            dl = self.doc_lens[i]
            s = 0.0
            for term in q_tokens:
                if term not in freqs:
                    continue
                tf = freqs[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self.avg_len)))
                s += idf * ((tf * (self.k1 + 1.0)) / max(1e-6, denom))
            scores[i] = s
        return scores


class _NumpyFlatIPIndex:
    """Exact inner-product index fallback when FAISS native DLL is unavailable."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors: Optional[np.ndarray] = None

    def add(self, vectors: np.ndarray) -> None:
        self._vectors = np.asarray(vectors, dtype=np.float32)

    def search(self, query_vecs: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._vectors is None or len(self._vectors) == 0:
            return np.zeros((len(query_vecs), 0), dtype=np.float32), np.zeros((len(query_vecs), 0), dtype=np.int64)
        sims = np.asarray(query_vecs, dtype=np.float32) @ self._vectors.T
        top_k = min(k, self._vectors.shape[0])
        idx = np.argsort(-sims, axis=1)[:, :top_k]
        scores = np.take_along_axis(sims, idx, axis=1)
        return scores.astype(np.float32), idx.astype(np.int64)


class HybridRetriever:
    """FAISS dense + BM25 lexical hybrid retriever."""

    def __init__(
        self,
        chunks: List[TextChunk],
        config: RetrievalConfig,
        embedder: Optional[EmbeddingProvider] = None,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build HybridRetriever with zero chunks.")
        self.chunks = chunks
        self.config = config
        self.embedder = embedder or EmbeddingProvider(model_name=config.embedding_model)

        texts = [c.text for c in chunks]
        vectors = self.embedder.fit_corpus(texts)
        self.dim = vectors.shape[1]
        if faiss is not None:
            self.index = faiss.IndexFlatIP(self.dim)
            self.backend = "faiss"
        else:
            logger.warning("FAISS unavailable; using exact NumPy flat inner-product index.")
            self.index = _NumpyFlatIPIndex(self.dim)
            self.backend = "numpy_flat_ip"
        self.index.add(vectors)
        self.bm25 = _BM25Scorer(texts)

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        apply_threshold: bool = True,
    ) -> List[RetrievedChunk]:
        """Return top-k hybrid retrieved chunks filtered by min_score_threshold if enabled."""
        k = min(top_k or self.config.top_k, len(self.chunks))
        threshold = (
            self.config.min_score_threshold if min_score is None else min_score
        )
        alpha = self.config.hybrid_alpha

        q_vec = self.embedder.encode_queries([query])
        dense_raw, indices = self.index.search(q_vec, len(self.chunks))
        dense_by_idx = np.zeros(len(self.chunks), dtype=np.float32)
        for rank_pos, chunk_idx in enumerate(indices[0]):
            if chunk_idx >= 0:
                dense_by_idx[chunk_idx] = max(0.0, float(dense_raw[0][rank_pos]))

        bm25_raw = self.bm25.score_all(query)
        # Bounded saturation normalization avoids inflating single weak keyword hits to 1.0
        bm25_norm = bm25_raw / (bm25_raw + 4.0)

        # Combine normalized dense cosine similarity and normalized BM25 score
        combined = alpha * dense_by_idx + (1.0 - alpha) * bm25_norm
        ranked_indices = np.argsort(-combined)

        results: List[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(combined[idx])
            if apply_threshold and score < threshold:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(idx)],
                    score=round(score, 4),
                    dense_score=round(float(dense_by_idx[idx]), 4),
                    lexical_score=round(float(bm25_norm[idx]), 4),
                )
            )
            if len(results) >= k:
                break
        return results
