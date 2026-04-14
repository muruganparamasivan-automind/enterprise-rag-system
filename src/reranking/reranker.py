"""
Reranker - Cross-encoder reranking to improve retrieval precision.
Uses a local cross-encoder model (no API cost) to reorder candidates.
"""

from src.utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)
            logger.info(f"Reranker loaded: {self.model_name}")
        except ImportError:
            logger.warning("sentence-transformers not installed. Reranker will use score passthrough.")
        except Exception as e:
            logger.warning(f"Reranker load failed: {e}. Using score passthrough.")

    def rerank(self, query: str, docs: list[dict], top_n: int = 4) -> list[dict]:
        """
        Rerank documents using cross-encoder scores.
        Falls back to original ordering if model unavailable.
        """
        if not docs:
            return []

        if not self.model:
            logger.info("No reranker model — returning top_n by original score")
            return docs[:top_n]

        try:
            pairs = [(query, doc["content"]) for doc in docs]
            scores = self.model.predict(pairs)

            scored_docs = [
                {**doc, "rerank_score": float(score)}
                for doc, score in zip(docs, scores)
            ]
            reranked = sorted(scored_docs, key=lambda x: x["rerank_score"], reverse=True)
            result = reranked[:top_n]
            logger.info(f"Reranked {len(docs)} → top {len(result)} docs")
            return result
        except Exception as e:
            logger.error(f"Reranking failed: {e}. Using original order.")
            return docs[:top_n]
