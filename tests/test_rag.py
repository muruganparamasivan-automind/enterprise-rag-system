"""Tests for Enterprise RAG System"""

import pytest
from unittest.mock import patch, MagicMock
from src.ingestion.ingester import DocumentIngester
from src.retrieval.bm25_retriever import BM25Retriever
from src.reranking.reranker import Reranker
import tempfile, os


class TestDocumentIngester:
    def setup_method(self):
        self.ingester = DocumentIngester()

    def test_ingest_text(self):
        result = self.ingester.ingest_text(
            "Artificial intelligence is transforming enterprise software in many ways.",
            title="AI Overview",
            source="test"
        )
        assert result["success"] is True
        assert result["chunks"] >= 1

    def test_ingest_txt_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("This is a test document about enterprise RAG systems. " * 20)
            path = f.name
        try:
            result = self.ingester.ingest_file(path)
            assert result["success"] is True
        finally:
            os.unlink(path)

    def test_unsupported_file(self):
        result = self.ingester.ingest_file("document.xyz")
        assert result["success"] is False

    def test_chunking(self):
        long_text = "word " * 2000
        chunks = self.ingester._chunk_text(long_text, {"source": "test", "title": "Test"})
        assert len(chunks) > 1
        for chunk in chunks:
            assert "id" in chunk
            assert "content" in chunk
            assert "metadata" in chunk


class TestBM25Retriever:
    def setup_method(self):
        self.retriever = BM25Retriever(index_path="/tmp/test_bm25.pkl")

    def test_index_and_search(self):
        chunks = [
            {"id": "1", "content": "Claude is an AI assistant made by Anthropic"},
            {"id": "2", "content": "Python is a popular programming language for data science"},
            {"id": "3", "content": "RAG systems combine retrieval with language model generation"},
        ]
        self.retriever.index(chunks)
        results = self.retriever.search("Claude AI assistant", top_k=2)
        assert len(results) >= 1

    def test_empty_search(self):
        results = BM25Retriever(index_path="/tmp/nonexistent_bm25.pkl").search("test query")
        assert results == []


class TestReranker:
    def test_reranker_fallback(self):
        reranker = Reranker.__new__(Reranker)
        reranker.model = None
        docs = [
            {"id": "1", "content": "doc 1", "score": 0.9},
            {"id": "2", "content": "doc 2", "score": 0.7},
            {"id": "3", "content": "doc 3", "score": 0.5},
        ]
        result = reranker.rerank("test query", docs, top_n=2)
        assert len(result) == 2
        assert result[0]["id"] == "1"
