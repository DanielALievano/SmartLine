"""Cross-encoder reranker using sentence-transformers."""

from typing import List
from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    text: str
    score: float
    metadata: dict


class CrossEncoderReranker:
    """Reranks retrieved chunks using a cross-encoder model.

    A cross-encoder jointly encodes the (query, passage) pair, producing a
    relevance score that is generally more accurate than bi-encoder cosine
    similarity alone.

    Args:
        model_name: HuggingFace model ID for the cross-encoder.
        top_k: Number of top chunks to keep after reranking.
    """

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL, top_k: int = 3):
        self.model_name = model_name
        self.top_k = top_k
        self._model = None  # lazy load

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """Return the top-k most relevant chunks after cross-encoder scoring."""
        if not chunks:
            return []

        self._load_model()

        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self._model.predict(pairs)

        scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
        return [
            RetrievedChunk(text=chunk.text, score=float(score), metadata=chunk.metadata)
            for score, chunk in scored[: self.top_k]
        ]
