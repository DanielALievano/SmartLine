"""Tests for the retrieval components (mocked Qdrant + OpenAI)."""

from unittest.mock import MagicMock, patch
import pytest

from backend.ingestion.fixed_chunker import FixedSizeChunker, Chunk
from backend.retrieval.cosine_retriever import CosineRetriever, RetrievedChunk
from backend.retrieval.hybrid_retriever import HybridRetriever


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_chunks(n: int = 3) -> list:
    chunker = FixedSizeChunker(chunk_size=50, overlap=0)
    text = " ".join(f"Sentence number {i}." for i in range(n * 10))
    return chunker.chunk(text)[:n]


# ---------------------------------------------------------------------------
# CosineRetriever
# ---------------------------------------------------------------------------

class TestCosineRetriever:
    @patch("backend.retrieval.cosine_retriever.QdrantClient")
    @patch("backend.retrieval.cosine_retriever.OpenAIEmbedding")
    def test_retrieve_returns_list(self, mock_embed_cls, mock_qdrant_cls):
        mock_embedder = MagicMock()
        mock_embedder.get_text_embedding.return_value = [0.1] * 1536
        mock_embed_cls.return_value = mock_embedder

        mock_client = MagicMock()
        hit = MagicMock()
        hit.payload = {"text": "some context", "doc_id": "d1", "chunk_index": 0}
        hit.score = 0.9
        mock_client.search.return_value = [hit]
        mock_qdrant_cls.return_value = mock_client

        retriever = CosineRetriever(top_k=1)
        results = retriever.retrieve("test query")

        assert len(results) == 1
        assert isinstance(results[0], RetrievedChunk)
        assert results[0].text == "some context"
        assert results[0].score == 0.9

    @patch("backend.retrieval.cosine_retriever.QdrantClient")
    @patch("backend.retrieval.cosine_retriever.OpenAIEmbedding")
    def test_index_chunks_calls_upsert(self, mock_embed_cls, mock_qdrant_cls):
        mock_embedder = MagicMock()
        mock_embedder.get_text_embedding.return_value = [0.0] * 1536
        mock_embed_cls.return_value = mock_embedder

        mock_client = MagicMock()
        mock_client.get_collections.return_value.collections = []
        mock_qdrant_cls.return_value = mock_client

        retriever = CosineRetriever()
        chunks = make_chunks(2)
        retriever.index_chunks(chunks)

        mock_client.upsert.assert_called_once()


# ---------------------------------------------------------------------------
# HybridRetriever — BM25 helpers
# ---------------------------------------------------------------------------

class TestHybridRetrieverBM25:
    def test_bm25_scores_length_matches_corpus(self):
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever._corpus = make_chunks(5)
        scores = retriever._bm25_scores("sentence number")
        assert len(scores) == 5

    def test_bm25_empty_corpus(self):
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever._corpus = []
        scores = retriever._bm25_scores("anything")
        assert scores == []

    def test_rrf_combines_rankings(self):
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.rrf_k = 60
        fused = retriever._rrf([0, 1, 2], [2, 0, 1])
        # doc 0 and 2 both get votes from position 0 in one list
        assert len(fused) == 3
        assert set(fused) == {0, 1, 2}
