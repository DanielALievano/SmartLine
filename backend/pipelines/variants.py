"""The 4 RAG pipeline variants assembled from modular components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from langchain_openai import ChatOpenAI

from backend.ingestion import FixedSizeChunker, SemanticChunker
from backend.retrieval import CosineRetriever, HybridRetriever
from backend.reranking import CrossEncoderReranker
from backend.evaluation.ragas_evaluator import EvalSample


_LLM_MODEL = "gpt-4o-mini"


def _generate_answer(query: str, contexts: List[str], llm_model: str = _LLM_MODEL) -> str:
    """Generate an answer from retrieved context using an LLM."""
    llm = ChatOpenAI(model=llm_model, temperature=0)
    context_str = "\n\n".join(contexts)
    prompt = (
        f"Answer the following question based only on the provided context.\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        f"Answer:"
    )
    response = llm.invoke(prompt)
    return response.content


class PipelineVariant(ABC):
    """Abstract base class for a RAG pipeline variant."""

    name: str

    @abstractmethod
    def ingest(self, text: str, doc_id: str = "") -> None:
        """Chunk and index a document."""

    @abstractmethod
    def run(self, question: str, ground_truth: str = "") -> EvalSample:
        """Run the pipeline for a single question and return an EvalSample."""


class BaselinePipeline(PipelineVariant):
    """Variant 1: Fixed-size chunking + cosine retrieval, no reranking."""

    name = "baseline"

    def __init__(self, qdrant_url: str = "http://localhost:6333"):
        self.chunker = FixedSizeChunker(chunk_size=512, overlap=64)
        self.retriever = CosineRetriever(
            qdrant_url=qdrant_url,
            collection_name="baseline",
            top_k=5,
        )

    def ingest(self, text: str, doc_id: str = "") -> None:
        chunks = self.chunker.chunk(text, doc_id=doc_id)
        self.retriever.index_chunks(chunks)

    def run(self, question: str, ground_truth: str = "") -> EvalSample:
        chunks = self.retriever.retrieve(question)
        contexts = [c.text for c in chunks]
        answer = _generate_answer(question, contexts)
        return EvalSample(question=question, answer=answer, contexts=contexts, ground_truth=ground_truth)


class BetterChunkingPipeline(PipelineVariant):
    """Variant 2: Semantic chunking + cosine retrieval, no reranking."""

    name = "better_chunking"

    def __init__(self, qdrant_url: str = "http://localhost:6333"):
        self.chunker = SemanticChunker(target_chunk_size=600, min_chunk_size=100)
        self.retriever = CosineRetriever(
            qdrant_url=qdrant_url,
            collection_name="better_chunking",
            top_k=5,
        )

    def ingest(self, text: str, doc_id: str = "") -> None:
        chunks = self.chunker.chunk(text, doc_id=doc_id)
        self.retriever.index_chunks(chunks)

    def run(self, question: str, ground_truth: str = "") -> EvalSample:
        chunks = self.retriever.retrieve(question)
        contexts = [c.text for c in chunks]
        answer = _generate_answer(question, contexts)
        return EvalSample(question=question, answer=answer, contexts=contexts, ground_truth=ground_truth)


class BetterRetrievalPipeline(PipelineVariant):
    """Variant 3: Fixed-size chunking + hybrid retrieval, no reranking."""

    name = "better_retrieval"

    def __init__(self, qdrant_url: str = "http://localhost:6333"):
        self.chunker = FixedSizeChunker(chunk_size=512, overlap=64)
        self.retriever = HybridRetriever(
            qdrant_url=qdrant_url,
            collection_name="better_retrieval",
            top_k=5,
        )

    def ingest(self, text: str, doc_id: str = "") -> None:
        chunks = self.chunker.chunk(text, doc_id=doc_id)
        self.retriever.index_chunks(chunks)

    def run(self, question: str, ground_truth: str = "") -> EvalSample:
        chunks = self.retriever.retrieve(question)
        contexts = [c.text for c in chunks]
        answer = _generate_answer(question, contexts)
        return EvalSample(question=question, answer=answer, contexts=contexts, ground_truth=ground_truth)


class FullPipeline(PipelineVariant):
    """Variant 4: Semantic chunking + hybrid retrieval + cross-encoder reranker."""

    name = "full_pipeline"

    def __init__(self, qdrant_url: str = "http://localhost:6333"):
        self.chunker = SemanticChunker(target_chunk_size=600, min_chunk_size=100)
        self.retriever = HybridRetriever(
            qdrant_url=qdrant_url,
            collection_name="full_pipeline",
            top_k=10,  # retrieve more, then rerank down
        )
        self.reranker = CrossEncoderReranker(top_k=3)

    def ingest(self, text: str, doc_id: str = "") -> None:
        chunks = self.chunker.chunk(text, doc_id=doc_id)
        self.retriever.index_chunks(chunks)

    def run(self, question: str, ground_truth: str = "") -> EvalSample:
        chunks = self.retriever.retrieve(question)
        reranked = self.reranker.rerank(question, chunks)
        contexts = [c.text for c in reranked]
        answer = _generate_answer(question, contexts)
        return EvalSample(question=question, answer=answer, contexts=contexts, ground_truth=ground_truth)
