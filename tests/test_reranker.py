"""Tests for the cross-encoder reranker."""

from unittest.mock import MagicMock, patch
import pytest

from backend.reranking.cross_encoder_reranker import CrossEncoderReranker, RetrievedChunk


def make_chunks(n: int = 5) -> list:
    return [
        RetrievedChunk(text=f"Context passage {i}.", score=float(n - i), metadata={"chunk_index": i})
        for i in range(n)
    ]


class TestCrossEncoderReranker:
    def test_empty_input_returns_empty(self):
        reranker = CrossEncoderReranker()
        assert reranker.rerank("query", []) == []

    @patch("backend.reranking.cross_encoder_reranker.CrossEncoder")
    def test_rerank_returns_top_k(self, mock_ce_cls):
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9, 0.2, 0.7, 0.1, 0.5]
        mock_ce_cls.return_value = mock_model

        reranker = CrossEncoderReranker(top_k=3)
        reranker._model = mock_model  # bypass lazy load

        chunks = make_chunks(5)
        result = reranker.rerank("What is context?", chunks)

        assert len(result) == 3
        # Highest score first
        assert result[0].score >= result[1].score >= result[2].score

    @patch("backend.reranking.cross_encoder_reranker.CrossEncoder")
    def test_rerank_scores_updated(self, mock_ce_cls):
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.3, 0.8]
        mock_ce_cls.return_value = mock_model

        reranker = CrossEncoderReranker(top_k=2)
        reranker._model = mock_model

        chunks = make_chunks(2)
        result = reranker.rerank("query", chunks)

        scores = [r.score for r in result]
        assert scores == sorted(scores, reverse=True)
