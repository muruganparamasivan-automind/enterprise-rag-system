"""
BM25 Retriever - Sparse keyword-based retrieval to complement dense search.
Uses rank_bm25 library — no server needed.
"""

import json
import os
import pickle
from typing import Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)

INDEX_PATH = os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl")


class BM25Retriever:
    def __init__(self, index_path: str = INDEX_PATH):
        self.index_path = index_path
        self.bm25 = None
        self.corpus = []
        self.doc_ids = []
        self._load_index()

    def _load_index(self):
        if os.path.exists(self.index_path):
            try:
                with open(self.index_path, "rb") as f:
                    data = pickle.load(f)
                    self.bm25 = data["bm25"]
                    self.corpus = data["corpus"]
                    self.doc_ids = data["doc_ids"]
                logger.info(f"BM25 index loaded: {len(self.corpus)} docs")
            except Exception as e:
                logger.warning(f"Could not load BM25 index: {e}")

    def _save_index(self):
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "corpus": self.corpus, "doc_ids": self.doc_ids}, f)

    def index(self, chunks: list[dict]):
        """Build BM25 index from document chunks."""
        try:
            from rank_bm25 import BM25Okapi
            new_corpus = [c["content"] for c in chunks]
            new_ids = [c["id"] for c in chunks]

            self.corpus.extend(new_corpus)
            self.doc_ids.extend(new_ids)

            tokenized = [doc.lower().split() for doc in self.corpus]
            self.bm25 = BM25Okapi(tokenized)
            self._save_index()
            logger.info(f"BM25 index built: {len(self.corpus)} docs")
        except ImportError:
            logger.warning("rank_bm25 not installed. BM25 retrieval disabled.")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """BM25 keyword search. Returns top_k results."""
        if not self.bm25 or not self.corpus:
            return []

        try:
            tokenized_query = query.lower().split()
            scores = self.bm25.get_scores(tokenized_query)

            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

            return [
                {
                    "id": self.doc_ids[i],
                    "content": self.corpus[i],
                    "score": float(scores[i]),
                    "metadata": {}
                }
                for i in top_indices if scores[i] > 0
            ]
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            return []
