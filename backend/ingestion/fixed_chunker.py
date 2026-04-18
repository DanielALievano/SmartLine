"""Fixed-size chunking strategy with configurable overlap."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


class FixedSizeChunker:
    """Splits text into fixed-size windows with overlap.

    Args:
        chunk_size: Target number of characters per chunk.
        overlap: Number of characters to overlap between consecutive chunks.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, doc_id: str = "") -> List[Chunk]:
        """Return a list of Chunk objects for the given text."""
        text = text.strip()
        if not text:
            return []

        chunks: List[Chunk] = []
        step = self.chunk_size - self.overlap
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            chunks.append(
                Chunk(
                    text=chunk_text,
                    metadata={
                        "doc_id": doc_id,
                        "chunk_index": len(chunks),
                        "start_char": start,
                        "end_char": min(end, len(text)),
                        "strategy": "fixed_size",
                    },
                )
            )
            start += step

        return chunks
