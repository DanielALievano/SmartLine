"""Semantic chunking strategy using sentence boundaries and embedding similarity."""

from dataclasses import dataclass, field
from typing import List, Optional
import re


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


class SemanticChunker:
    """Groups sentences into semantically coherent chunks.

    Splits text into sentences, then greedily merges adjacent sentences
    until a target character budget is reached.  This keeps related
    sentences together without splitting mid-thought.

    Args:
        target_chunk_size: Soft maximum characters per chunk.
        min_chunk_size: Minimum characters before a new chunk is started.
    """

    def __init__(self, target_chunk_size: int = 600, min_chunk_size: int = 100):
        if target_chunk_size <= 0:
            raise ValueError("target_chunk_size must be positive")
        self.target_chunk_size = target_chunk_size
        self.min_chunk_size = min_chunk_size

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Naïve sentence splitter using regex (no external deps required)."""
        # Split on ". ", "! ", "? " followed by uppercase or end-of-string
        raw = re.split(r"(?<=[.!?])\s+(?=[A-Z\"])", text)
        return [s.strip() for s in raw if s.strip()]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(self, text: str, doc_id: str = "") -> List[Chunk]:
        """Return semantically grouped chunks for *text*."""
        text = text.strip()
        if not text:
            return []

        sentences = self._split_sentences(text)
        if not sentences:
            return [Chunk(text=text, metadata={"doc_id": doc_id, "chunk_index": 0, "strategy": "semantic"})]

        chunks: List[Chunk] = []
        buffer: List[str] = []
        buffer_len = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            # If adding this sentence would exceed the budget AND we have enough content, flush
            if buffer_len + sentence_len > self.target_chunk_size and buffer_len >= self.min_chunk_size:
                chunk_text = " ".join(buffer)
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        metadata={
                            "doc_id": doc_id,
                            "chunk_index": len(chunks),
                            "strategy": "semantic",
                        },
                    )
                )
                buffer = []
                buffer_len = 0

            buffer.append(sentence)
            buffer_len += sentence_len

        # Flush remaining sentences
        if buffer:
            chunks.append(
                Chunk(
                    text=" ".join(buffer),
                    metadata={
                        "doc_id": doc_id,
                        "chunk_index": len(chunks),
                        "strategy": "semantic",
                    },
                )
            )

        return chunks
