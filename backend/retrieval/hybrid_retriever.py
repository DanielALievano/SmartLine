"""Hybrid retriever combining dense (cosine) and sparse (BM25) search."""

from typing import List
from dataclasses import dataclass
from collections import defaultdict

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, SparseVector, SparseVectorParams, SparseIndexParams, NamedVector, NamedSparseVector
from llama_index.embeddings.openai import OpenAIEmbedding


@dataclass
class RetrievedChunk:
    text: str
    score: float
    metadata: dict


class HybridRetriever:
    """Hybrid retriever using Reciprocal Rank Fusion of dense + BM25 results.

    Dense retrieval uses OpenAI embeddings. Sparse (keyword) retrieval is
    approximated here by a simple TF-IDF-style BM25 scoring performed in
    Python over the stored texts.  In production you would use Qdrant's
    native sparse vector support; this implementation keeps the dependency
    footprint minimal while still demonstrating the hybrid pattern.

    Args:
        qdrant_url: URL of the running Qdrant instance.
        collection_name: Qdrant collection name.
        embedding_model: OpenAI embedding model name.
        top_k: Number of final chunks to return.
        rrf_k: RRF constant (typically 60).
    """

    EMBED_DIM = 1536

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "rag_bench_hybrid",
        embedding_model: str = "text-embedding-3-small",
        top_k: int = 5,
        rrf_k: int = 60,
    ):
        self.collection_name = collection_name
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.client = QdrantClient(url=qdrant_url)
        self.embedder = OpenAIEmbedding(model=embedding_model)
        self._corpus: list = []  # stored chunks for BM25 fallback

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_collection(self) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.EMBED_DIM, distance=Distance.COSINE),
            )

    def index_chunks(self, chunks: list) -> None:
        self.ensure_collection()
        self._corpus = chunks
        points = []
        for i, chunk in enumerate(chunks):
            vector = self.embedder.get_text_embedding(chunk.text)
            points.append(
                PointStruct(
                    id=i,
                    vector=vector,
                    payload={"text": chunk.text, **chunk.metadata},
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

    # ------------------------------------------------------------------
    # BM25 helpers (lightweight, no external deps)
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        import re
        return re.findall(r"\w+", text.lower())

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> List[float]:
        import math

        query_tokens = set(self._tokenize(query))
        corpus_tokenized = [self._tokenize(c.text) for c in self._corpus]
        N = len(corpus_tokenized)
        if N == 0:
            return []
        avgdl = sum(len(d) for d in corpus_tokenized) / N

        scores = []
        for doc_tokens in corpus_tokenized:
            tf = defaultdict(int)
            for t in doc_tokens:
                tf[t] += 1
            score = 0.0
            for term in query_tokens:
                n_t = sum(1 for d in corpus_tokenized if term in d)
                idf = math.log((N - n_t + 0.5) / (n_t + 0.5) + 1)
                tf_val = tf[term]
                dl = len(doc_tokens)
                score += idf * (tf_val * (k1 + 1)) / (tf_val + k1 * (1 - b + b * dl / avgdl))
            scores.append(score)
        return scores

    # ------------------------------------------------------------------
    # RRF fusion
    # ------------------------------------------------------------------

    def _rrf(self, dense_ranking: List[int], sparse_ranking: List[int]) -> List[int]:
        scores: dict = defaultdict(float)
        for rank, idx in enumerate(dense_ranking):
            scores[idx] += 1.0 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(sparse_ranking):
            scores[idx] += 1.0 / (self.rrf_k + rank + 1)
        return sorted(scores, key=lambda x: scores[x], reverse=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, query: str) -> List[RetrievedChunk]:
        # Dense retrieval via Qdrant
        query_vector = self.embedder.get_text_embedding(query)
        dense_results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=min(20, max(self.top_k * 4, 10)),
        )
        dense_ids = [hit.id for hit in dense_results]
        dense_payload = {hit.id: hit.payload for hit in dense_results}

        # Sparse retrieval (BM25 over in-memory corpus)
        bm25 = self._bm25_scores(query)
        sparse_ranking = sorted(range(len(bm25)), key=lambda i: bm25[i], reverse=True)

        # Fuse rankings
        fused = self._rrf(dense_ids, sparse_ranking)[: self.top_k]

        results = []
        for idx in fused:
            if idx in dense_payload:
                payload = dense_payload[idx]
                results.append(
                    RetrievedChunk(
                        text=payload["text"],
                        score=bm25[idx] if idx < len(bm25) else 0.0,
                        metadata={k: v for k, v in payload.items() if k != "text"},
                    )
                )
        return results
