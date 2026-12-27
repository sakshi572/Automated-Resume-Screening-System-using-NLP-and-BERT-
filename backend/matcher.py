"""Semantic similarity matching with chunking and graceful TF-IDF fallback.

Primary engine: sentence-transformers/all-MiniLM-L6-v2
  - Long documents are split into overlapping word chunks so content beyond
    the transformer's token limit (256 tokens) is still represented.
  - Each chunk is encoded and L2-normalized, then mean-pooled and
    re-normalized before computing cosine similarity.

Fallback engine: TF-IDF cosine similarity (scikit-learn)
  - Automatically activates if sentence-transformers or its pretrained model
    weights cannot be loaded (e.g., offline environment).
  - Always reports which method was used so the UI stays transparent.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import (
    CHUNK_WORD_OVERLAP,
    CHUNK_WORD_SIZE,
    EMBEDDING_MODEL_NAME,
)

logger = logging.getLogger(__name__)

METHOD_SEMANTIC = EMBEDDING_MODEL_NAME
METHOD_TFIDF = "tfidf-fallback"


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_WORD_SIZE,
    overlap: int = CHUNK_WORD_OVERLAP,
) -> list[str]:
    """Split text into overlapping word windows so long resumes aren't truncated."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return chunks


class SemanticMatcher:
    """Loads sentence-transformers once and falls back to TF-IDF if unavailable."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        chunk_size: int = CHUNK_WORD_SIZE,
        chunk_overlap: int = CHUNK_WORD_OVERLAP,
        auto_load: bool = True,
        force_tfidf: bool = False,
    ) -> None:
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model: Any = None
        self.method: str = METHOD_TFIDF
        self.fallback_reason: str | None = None

        if force_tfidf:
            self.fallback_reason = "TF-IDF fallback explicitly requested."
        elif auto_load:
            self.load()

    def load(self) -> None:
        """Attempt to load the pretrained SentenceTransformer model once."""
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            self.model = SentenceTransformer(self.model_name)
            self.method = self.model_name
            self.fallback_reason = None
            logger.info("Loaded embedding model successfully.")
        except Exception as exc:
            self.model = None
            self.method = METHOD_TFIDF
            self.fallback_reason = f"Embedding model unavailable ({type(exc).__name__}: {exc})."
            logger.warning("Falling back to TF-IDF similarity: %s", self.fallback_reason)

    @property
    def is_semantic_available(self) -> bool:
        return self.model is not None

    def _embed_document(self, text: str) -> tuple[np.ndarray, int]:
        """Encode a document using overlapping chunks and mean-pooled unit vectors."""
        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        if not chunks:
            return np.zeros(1, dtype=np.float32), 0

        vectors = self.model.encode(
            chunks,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        mean_vec = np.mean(vectors, axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 0:
            mean_vec = mean_vec / norm
        return mean_vec, len(chunks)

    def _tfidf_similarity(self, jd_text: str, resume_text: str) -> float:
        try:
            vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"(?u)(?:\.[A-Za-z][A-Za-z0-9]*|[A-Za-z][A-Za-z0-9]*\+\+|[A-Za-z][A-Za-z0-9]*#|\b\w+\b)",
            )
            matrix = vectorizer.fit_transform([jd_text, resume_text])
            score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
            return max(0.0, min(1.0, score))
        except ValueError:
            return 0.0

    def compute_similarity(self, jd_text: str, resume_text: str) -> dict[str, Any]:
        """Return cosine similarity in [0, 1], method name, and chunk count."""
        jd_clean = (jd_text or "").strip()
        res_clean = (resume_text or "").strip()
        if not jd_clean or not res_clean:
            return {
                "score": 0.0,
                "method": self.method,
                "jd_chunks": 0,
                "resume_chunks": 0,
                "note": "Empty text provided; similarity set to 0.",
            }

        if self.model is not None:
            try:
                jd_vec, jd_chunks = self._embed_document(jd_clean)
                res_vec, res_chunks = self._embed_document(res_clean)
                raw_sim = float(np.dot(jd_vec, res_vec))
                # Clamp cosine similarity to [0, 1] for scoring
                score = max(0.0, min(1.0, raw_sim))
                return {
                    "score": round(score, 4),
                    "method": self.model_name,
                    "jd_chunks": jd_chunks,
                    "resume_chunks": res_chunks,
                    "note": (
                        f"Semantic cosine similarity via {self.model_name} "
                        f"({jd_chunks} JD chunk(s), {res_chunks} resume chunk(s))."
                    ),
                }
            except Exception as exc:
                logger.warning("Semantic encode failed at runtime, using TF-IDF: %s", exc)
                fallback_note = f"TF-IDF fallback used after runtime error: {type(exc).__name__}."
                return {
                    "score": round(self._tfidf_similarity(jd_clean, res_clean), 4),
                    "method": METHOD_TFIDF,
                    "jd_chunks": len(chunk_text(jd_clean, self.chunk_size, self.chunk_overlap)),
                    "resume_chunks": len(chunk_text(res_clean, self.chunk_size, self.chunk_overlap)),
                    "note": fallback_note,
                }

        score = self._tfidf_similarity(jd_clean, res_clean)
        return {
            "score": round(score, 4),
            "method": METHOD_TFIDF,
            "jd_chunks": len(chunk_text(jd_clean, self.chunk_size, self.chunk_overlap)),
            "resume_chunks": len(chunk_text(res_clean, self.chunk_size, self.chunk_overlap)),
            "note": self.fallback_reason or "TF-IDF cosine similarity fallback used.",
        }

    def status(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "semantic_loaded": self.is_semantic_available,
            "model_name": self.model_name,
            "fallback_reason": self.fallback_reason,
        }
