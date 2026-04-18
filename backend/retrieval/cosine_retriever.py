"""Dense cosine-similarity retriever backed by Qdrant."""

from typing import List, Optional
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from llama_index.embeddings.openai import OpenAIEmbedding


@dataclass
class RetrievedChunk:
    text: str
    score: float
    metadata: dict


class CosineRetriever:
    """Retrieves the top-k most similar chunks using cosine distance.

    Args:
        qdrant_url: URL of the running Qdrant instance.
        collection_name: Name of the Qdrant collection to query.
        embedding_model: OpenAI embedding model name.
        top_k: Number of chunks to return per query.
    """

    EMBED_DIM = 1536  # text-embedding-3-small

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "rag_bench",
        embedding_model: str = "text-embedding-3-small",
        top_k: int = 5,
    ):
        self.collection_name = collection_name
        self.top_k = top_k
        self.client = QdrantClient(url=qdrant_url)
        self.embedder = OpenAIEmbedding(model=embedding_model)

    def ensure_collection(self) -> None:
        """Create the Qdrant collection if it does not exist."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.EMBED_DIM, distance=Distance.COSINE),
            )

    def index_chunks(self, chunks: list) -> None:
        """Embed and upsert chunks into Qdrant."""
        self.ensure_collection()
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

    def retrieve(self, query: str) -> List[RetrievedChunk]:
        """Return top-k chunks most similar to *query*."""
        query_vector = self.embedder.get_text_embedding(query)
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=self.top_k,
        )
        return [
            RetrievedChunk(
                text=hit.payload["text"],
                score=hit.score,
                metadata={k: v for k, v in hit.payload.items() if k != "text"},
            )
            for hit in results
        ]
