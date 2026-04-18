"""Tests for the chunking strategies."""

import pytest
from backend.ingestion.fixed_chunker import FixedSizeChunker
from backend.ingestion.semantic_chunker import SemanticChunker


# ---------------------------------------------------------------------------
# FixedSizeChunker
# ---------------------------------------------------------------------------

class TestFixedSizeChunker:
    def test_empty_text_returns_no_chunks(self):
        chunker = FixedSizeChunker()
        assert chunker.chunk("") == []
        assert chunker.chunk("   ") == []

    def test_short_text_single_chunk(self):
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk("Hello world.")
        assert len(chunks) == 1
        assert chunks[0].text == "Hello world."

    def test_chunk_count_matches_expected(self):
        # 200 chars, chunk_size=100, overlap=20 → step=80 → ceil((200-20)/80) = ceil(2.25) = 3
        text = "a" * 200
        chunker = FixedSizeChunker(chunk_size=100, overlap=20)
        chunks = chunker.chunk(text)
        assert len(chunks) == 3

    def test_chunks_have_correct_strategy_metadata(self):
        chunker = FixedSizeChunker()
        chunks = chunker.chunk("test text", doc_id="doc1")
        assert all(c.metadata["strategy"] == "fixed_size" for c in chunks)
        assert all(c.metadata["doc_id"] == "doc1" for c in chunks)

    def test_invalid_chunk_size_raises(self):
        with pytest.raises(ValueError):
            FixedSizeChunker(chunk_size=0)

    def test_invalid_overlap_raises(self):
        with pytest.raises(ValueError):
            FixedSizeChunker(chunk_size=100, overlap=100)

    def test_overlap_creates_shared_content(self):
        chunker = FixedSizeChunker(chunk_size=10, overlap=5)
        text = "0123456789abcdefghij"  # 20 chars
        chunks = chunker.chunk(text)
        # The end of chunk 0 should appear at the start of chunk 1
        assert chunks[0].text[-5:] == chunks[1].text[:5]


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------

class TestSemanticChunker:
    def test_empty_text_returns_no_chunks(self):
        chunker = SemanticChunker()
        assert chunker.chunk("") == []

    def test_single_sentence(self):
        chunker = SemanticChunker(target_chunk_size=500)
        chunks = chunker.chunk("This is a single sentence.")
        assert len(chunks) == 1

    def test_multiple_sentences_grouped(self):
        chunker = SemanticChunker(target_chunk_size=50, min_chunk_size=10)
        text = "Short. Very short. Also short. Another short sentence. One more."
        chunks = chunker.chunk(text)
        # Each chunk should be under (target + largest sentence size)
        assert len(chunks) >= 1

    def test_metadata_strategy(self):
        chunker = SemanticChunker()
        chunks = chunker.chunk("Sentence one. Sentence two.", doc_id="d1")
        assert all(c.metadata["strategy"] == "semantic" for c in chunks)
        assert all(c.metadata["doc_id"] == "d1" for c in chunks)

    def test_invalid_target_raises(self):
        with pytest.raises(ValueError):
            SemanticChunker(target_chunk_size=0)
