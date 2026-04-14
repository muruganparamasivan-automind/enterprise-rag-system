"""
Vector Store - Qdrant-based dense retrieval with Claude embeddings (or OpenAI fallback).
"""

import os
import uuid
import anthropic
from typing import Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _get_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Get embeddings. Uses voyage-3 via Anthropic if available,
    otherwise falls back to a simple TF-IDF-like mock for local dev.
    """
    try:
        import voyageai
        vo = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
        result = vo.embed(texts, model="voyage-3", input_type="document")
        return result.embeddings
    except Exception:
        # Fallback: use sentence-transformers locally (free, no API key)
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-MiniLM-L6-v2")
            return model.encode(texts).tolist()
        except Exception as e:
            logger.warning(f"Embedding fallback failed: {e}. Using random vectors for dev.")
            import random
            return [[random.random() for _ in range(384)] for _ in texts]


class VectorStore:
    def __init__(self, collection_name: str = "enterprise_kb"):
        self.collection_name = collection_name
        self.client = self._init_client()
        self._ensure_collection()

    def _init_client(self):
        try:
            from qdrant_client import QdrantClient
            qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
            qdrant_api_key = os.getenv("QDRANT_API_KEY")

            if qdrant_api_key:
                client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
            else:
                # Local in-memory Qdrant for dev (no Docker needed)
                client = QdrantClient(":memory:")
            logger.info(f"Qdrant client initialized")
            return client
        except ImportError:
            logger.warning("qdrant-client not installed. Using mock store.")
            return None

    def _ensure_collection(self):
        if not self.client:
            return
        try:
            from qdrant_client.models import Distance, VectorParams
            existing = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in existing:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
                )
                logger.info(f"Created collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Collection init error: {e}")

    def upsert(self, chunks: list[dict]) -> int:
        """
        Upsert document chunks into the vector store.
        Each chunk: {id, content, metadata}
        """
        if not chunks:
            return 0

        if not self.client:
            logger.warning("No vector store client — skipping upsert")
            return 0

        try:
            from qdrant_client.models import PointStruct
            texts = [c["content"] for c in chunks]
            embeddings = _get_embeddings(texts)

            points = [
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=emb,
                    payload={"content": chunk["content"], "metadata": chunk.get("metadata", {}), "chunk_id": chunk["id"]}
                )
                for chunk, emb in zip(chunks, embeddings)
            ]

            self.client.upsert(collection_name=self.collection_name, points=points)
            logger.info(f"Upserted {len(points)} chunks into {self.collection_name}")
            return len(points)
        except Exception as e:
            logger.error(f"Upsert failed: {e}")
            return 0

    def search(self, query: str, top_k: int = 10, filters: Optional[dict] = None) -> list[dict]:
        """Dense vector search. Returns top_k most similar chunks."""
        if not self.client:
            return []

        try:
            query_emb = _get_embeddings([query])[0]

            from qdrant_client.models import Filter, FieldCondition, MatchValue
            qdrant_filter = None
            if filters:
                conditions = [FieldCondition(key=f"metadata.{k}", match=MatchValue(value=v)) for k, v in filters.items()]
                qdrant_filter = Filter(must=conditions)

            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_emb,
                limit=top_k,
                query_filter=qdrant_filter,
                with_payload=True
            )

            return [
                {
                    "id": str(r.payload.get("chunk_id", r.id)),
                    "content": r.payload.get("content", ""),
                    "metadata": r.payload.get("metadata", {}),
                    "score": r.score
                }
                for r in results
            ]
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []

    def delete_collection(self):
        if self.client:
            self.client.delete_collection(self.collection_name)
            logger.info(f"Deleted collection: {self.collection_name}")

    def count(self) -> int:
        if not self.client:
            return 0
        try:
            return self.client.count(self.collection_name).count
        except Exception:
            return 0
