"""
Enterprise RAG Pipeline
Hybrid search (dense + sparse) with reranking and citation grounding.
"""

import anthropic
import os
from typing import Optional
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.reranking.reranker import Reranker
from src.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an expert enterprise assistant with access to a curated knowledge base.

Rules:
- Answer ONLY based on the provided context documents
- Always cite your sources using [Doc N] notation
- If the context doesn't contain enough information, say so clearly
- Be precise, professional, and structured in your responses
- For complex questions, structure your answer with clear sections"""


class RAGPipeline:
    def __init__(
        self,
        collection_name: str = "enterprise_kb",
        top_k: int = 10,
        rerank_top_n: int = 4,
        hybrid_alpha: float = 0.7,  # 0=sparse only, 1=dense only
    ):
        self.client = anthropic.Anthropic()
        self.vector_store = VectorStore(collection_name)
        self.bm25 = BM25Retriever()
        self.reranker = Reranker()
        self.top_k = top_k
        self.rerank_top_n = rerank_top_n
        self.hybrid_alpha = hybrid_alpha

    def query(
        self,
        question: str,
        model: str = "claude-opus-4-5",
        conversation_history: Optional[list] = None,
        filters: Optional[dict] = None,
    ) -> dict:
        """
        Full RAG query: retrieve → rerank → generate with citations.
        Returns dict with answer, sources, scores, tokens.
        """
        logger.info(f"RAG query: {question[:80]}...")

        # Step 1: Hybrid retrieval
        dense_results = self.vector_store.search(question, top_k=self.top_k, filters=filters)
        sparse_results = self.bm25.search(question, top_k=self.top_k)
        hybrid_results = self._merge_hybrid(dense_results, sparse_results)

        # Step 2: Rerank
        reranked = self.reranker.rerank(question, hybrid_results, top_n=self.rerank_top_n)

        # Step 3: Build context
        context_str, sources = self._build_context(reranked)

        # Step 4: Generate answer
        messages = conversation_history.copy() if conversation_history else []
        messages.append({
            "role": "user",
            "content": f"""Context documents:
{context_str}

Question: {question}

Answer based strictly on the context above. Cite sources as [Doc 1], [Doc 2], etc."""
        })

        response = self.client.messages.create(
            model=model,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=messages
        )

        answer = response.content[0].text
        logger.info(f"Generated answer ({response.usage.output_tokens} output tokens)")

        return {
            "answer": answer,
            "sources": sources,
            "reranked_docs": reranked,
            "tokens": {
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
            },
            "retrieval_stats": {
                "dense_retrieved": len(dense_results),
                "sparse_retrieved": len(sparse_results),
                "after_rerank": len(reranked),
            }
        }

    def _merge_hybrid(self, dense: list, sparse: list) -> list:
        """Reciprocal Rank Fusion for hybrid search merging."""
        scores = {}
        k = 60  # RRF constant

        for rank, doc in enumerate(dense):
            doc_id = doc["id"]
            scores[doc_id] = scores.get(doc_id, {"doc": doc, "score": 0})
            scores[doc_id]["score"] += self.hybrid_alpha * (1 / (k + rank + 1))

        for rank, doc in enumerate(sparse):
            doc_id = doc["id"]
            if doc_id not in scores:
                scores[doc_id] = {"doc": doc, "score": 0}
            scores[doc_id]["score"] += (1 - self.hybrid_alpha) * (1 / (k + rank + 1))

        merged = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in merged[:self.top_k]]

    def _build_context(self, docs: list) -> tuple[str, list]:
        """Format retrieved docs into context string with doc numbers."""
        context_parts = []
        sources = []

        for i, doc in enumerate(docs, 1):
            context_parts.append(
                f"[Doc {i}] Source: {doc.get('metadata', {}).get('source', 'Unknown')}\n"
                f"Title: {doc.get('metadata', {}).get('title', 'Untitled')}\n"
                f"Content: {doc.get('content', '')}\n"
            )
            sources.append({
                "doc_num": i,
                "source": doc.get("metadata", {}).get("source", "Unknown"),
                "title": doc.get("metadata", {}).get("title", "Untitled"),
                "score": doc.get("score", 0.0),
                "chunk_id": doc.get("id", "")
            })

        return "\n---\n".join(context_parts), sources
