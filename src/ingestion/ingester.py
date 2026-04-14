"""
Document Ingestion Pipeline
Loads PDF, TXT, DOCX, MD files → chunks → indexes into vector store + BM25.
"""

import os
import uuid
from pathlib import Path
from typing import Optional
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".csv"}


class DocumentIngester:
    def __init__(self, collection_name: str = "enterprise_kb", chunk_size: int = 512, chunk_overlap: int = 64):
        self.vector_store = VectorStore(collection_name)
        self.bm25 = BM25Retriever()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest_file(self, file_path: str, metadata: Optional[dict] = None) -> dict:
        """Ingest a single file into the knowledge base."""
        path = Path(file_path)
        if not path.exists():
            return {"success": False, "error": f"File not found: {file_path}"}

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return {"success": False, "error": f"Unsupported file type: {path.suffix}"}

        logger.info(f"Ingesting: {path.name}")
        text = self._extract_text(path)

        if not text.strip():
            return {"success": False, "error": "No text extracted from file"}

        base_metadata = {
            "source": str(path),
            "title": path.stem,
            "file_type": path.suffix.lower(),
            "file_size": path.stat().st_size,
            **(metadata or {})
        }

        chunks = self._chunk_text(text, base_metadata)
        vector_count = self.vector_store.upsert(chunks)
        self.bm25.index(chunks)

        logger.info(f"Ingested {len(chunks)} chunks from {path.name}")
        return {
            "success": True,
            "file": path.name,
            "chunks": len(chunks),
            "vector_indexed": vector_count,
            "metadata": base_metadata
        }

    def ingest_directory(self, dir_path: str, recursive: bool = True, metadata: Optional[dict] = None) -> dict:
        """Ingest all supported files in a directory."""
        path = Path(dir_path)
        if not path.exists():
            return {"success": False, "error": f"Directory not found: {dir_path}"}

        pattern = "**/*" if recursive else "*"
        files = [f for f in path.glob(pattern) if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS]

        results = []
        for file in files:
            result = self.ingest_file(str(file), metadata)
            results.append(result)

        successful = [r for r in results if r["success"]]
        total_chunks = sum(r.get("chunks", 0) for r in successful)

        return {
            "success": True,
            "files_processed": len(files),
            "files_successful": len(successful),
            "total_chunks": total_chunks,
            "results": results
        }

    def ingest_text(self, text: str, title: str, source: str = "manual", metadata: Optional[dict] = None) -> dict:
        """Ingest raw text directly."""
        base_metadata = {"source": source, "title": title, **(metadata or {})}
        chunks = self._chunk_text(text, base_metadata)
        vector_count = self.vector_store.upsert(chunks)
        self.bm25.index(chunks)
        return {"success": True, "chunks": len(chunks), "vector_indexed": vector_count}

    def _extract_text(self, path: Path) -> str:
        """Extract text from various file formats."""
        suffix = path.suffix.lower()
        try:
            if suffix == ".txt" or suffix == ".md":
                return path.read_text(encoding="utf-8", errors="ignore")
            elif suffix == ".pdf":
                return self._extract_pdf(path)
            elif suffix == ".docx":
                return self._extract_docx(path)
            elif suffix == ".csv":
                return self._extract_csv(path)
        except Exception as e:
            logger.error(f"Text extraction failed for {path}: {e}")
        return ""

    def _extract_pdf(self, path: Path) -> str:
        try:
            import pypdf
            reader = pypdf.PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            logger.warning("pypdf not installed. PDF extraction unavailable.")
            return ""

    def _extract_docx(self, path: Path) -> str:
        try:
            import docx
            doc = docx.Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs if p.text)
        except ImportError:
            logger.warning("python-docx not installed.")
            return ""

    def _extract_csv(self, path: Path) -> str:
        import csv
        rows = []
        with open(path, encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(", ".join(f"{k}: {v}" for k, v in row.items()))
        return "\n".join(rows)

    def _chunk_text(self, text: str, metadata: dict) -> list[dict]:
        """Sliding window chunking with overlap."""
        words = text.split()
        chunks = []
        start = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_text = " ".join(words[start:end])

            if len(chunk_text.strip()) > 50:
                chunks.append({
                    "id": str(uuid.uuid4()),
                    "content": chunk_text,
                    "metadata": {
                        **metadata,
                        "chunk_index": len(chunks),
                        "word_start": start,
                        "word_end": end
                    }
                })

            if end == len(words):
                break
            start += self.chunk_size - self.chunk_overlap

        return chunks
