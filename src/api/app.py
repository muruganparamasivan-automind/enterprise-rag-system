"""
Enterprise RAG System - FastAPI Backend
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import tempfile, os, shutil

from src.retrieval.rag_pipeline import RAGPipeline
from src.ingestion.ingester import DocumentIngester
from src.evaluation.evaluator import RAGEvaluator
from src.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Enterprise RAG System API",
    description="Production-grade RAG with hybrid search, reranking, and evaluation",
    version="1.0.0"
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

pipeline = RAGPipeline()
ingester = DocumentIngester()


class QueryRequest(BaseModel):
    question: str
    model: Optional[str] = "claude-opus-4-5"
    filters: Optional[dict] = None
    conversation_history: Optional[list] = None


class IngestTextRequest(BaseModel):
    text: str
    title: str
    source: Optional[str] = "api"
    metadata: Optional[dict] = None


class EvalRequest(BaseModel):
    questions: list[dict]  # [{question, ground_truth?}]
    output_path: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "docs_indexed": pipeline.vector_store.count()}


@app.post("/query")
def query(request: QueryRequest):
    """Run a RAG query and return answer with citations."""
    try:
        result = pipeline.query(
            question=request.question,
            model=request.model,
            conversation_history=request.conversation_history,
            filters=request.filters
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/text")
def ingest_text(request: IngestTextRequest):
    """Ingest raw text into the knowledge base."""
    result = ingester.ingest_text(request.text, request.title, request.source, request.metadata)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result.get("error"))
    return result


@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    source: str = Form(default="upload"),
    tags: str = Form(default="")
):
    """Upload and ingest a document file (PDF, TXT, DOCX, MD)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        metadata = {"source": source, "tags": tags, "original_name": file.filename}
        result = ingester.ingest_file(tmp_path, metadata)
        if not result["success"]:
            raise HTTPException(status_code=400, detail=result.get("error"))
        result["original_filename"] = file.filename
        return result
    finally:
        os.unlink(tmp_path)


@app.post("/evaluate")
def evaluate(request: EvalRequest):
    """Run evaluation harness on a set of questions."""
    evaluator = RAGEvaluator(pipeline)
    return evaluator.evaluate_dataset(request.questions, request.output_path)


@app.get("/stats")
def stats():
    """Return knowledge base statistics."""
    return {
        "vector_store": {"collection": pipeline.vector_store.collection_name, "doc_count": pipeline.vector_store.count()},
        "config": {"top_k": pipeline.top_k, "rerank_top_n": pipeline.rerank_top_n, "hybrid_alpha": pipeline.hybrid_alpha}
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8001, reload=True)
