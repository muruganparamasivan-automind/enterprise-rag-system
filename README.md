# Enterprise RAG System

> Production-grade Retrieval-Augmented Generation with hybrid search, cross-encoder reranking, citation grounding, and a built-in evaluation harness. Powered by Claude.

[![CI](https://github.com/muruganparamasivan-automind/enterprise-rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/muruganparamasivan-automind/enterprise-rag-system/actions)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![Claude](https://img.shields.io/badge/powered%20by-Claude%20API-orange)](https://anthropic.com)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## What makes this enterprise-grade?

Most RAG demos use naive single-vector search and skip evaluation entirely. This system implements what production AI teams actually build:

| Feature | Basic RAG | This System |
|---|---|---|
| Search | Dense only | **Hybrid (dense + BM25) with RRF fusion** |
| Reranking | None | **Cross-encoder reranking** |
| Citations | Optional | **Always-on [Doc N] citations** |
| Evaluation | None | **Built-in eval harness (faithfulness, hallucination)** |
| UI | None | **Streamlit chat + eval dashboard** |
| API | None | **FastAPI with async job support** |
| Memory | None | **Conversation history support** |

---

## Architecture

```
                    ┌─────────────────────────────────┐
                    │         User Interface           │
                    │   Streamlit Chat + Eval Board    │
                    └────────────┬────────────────────┘
                                 │
                    ┌────────────▼────────────────────┐
                    │         FastAPI Backend          │
                    │   /query  /ingest  /evaluate     │
                    └────────────┬────────────────────┘
                                 │
              ┌──────────────────▼──────────────────────┐
              │              RAG Pipeline                │
              │                                          │
              │  ┌──────────┐      ┌──────────────────┐ │
              │  │  Dense   │      │   Sparse (BM25)  │ │
              │  │ (Qdrant) │      │   rank_bm25      │ │
              │  └────┬─────┘      └────────┬─────────┘ │
              │       │    RRF Fusion        │           │
              │       └──────────┬───────────┘           │
              │                  │                        │
              │       ┌──────────▼───────────┐           │
              │       │  Cross-Encoder        │           │
              │       │  Reranker             │           │
              │       └──────────┬───────────┘           │
              │                  │                        │
              │       ┌──────────▼───────────┐           │
              │       │   Claude Generator   │           │
              │       │  (with citations)    │           │
              │       └──────────────────────┘           │
              └─────────────────────────────────────────┘
                                 │
                    ┌────────────▼────────────────────┐
                    │      Evaluation Harness          │
                    │  Faithfulness | Relevance        │
                    │  Context Precision | Hallucination│
                    └─────────────────────────────────┘
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/muruganparamasivan-automind/enterprise-rag-system.git
cd enterprise-rag-system
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY — everything else is optional
```

### 3. Launch Streamlit UI

```bash
streamlit run src/ui/streamlit_app.py
```

Open `http://localhost:8501` — upload documents, ask questions, run evals.

### 4. Launch REST API

```bash
uvicorn src.api.app:app --reload --port 8001
# Docs: http://localhost:8001/docs
```

---

## Usage examples

### Python SDK

```python
from src.ingestion.ingester import DocumentIngester
from src.retrieval.rag_pipeline import RAGPipeline

# Ingest your documents
ingester = DocumentIngester()
ingester.ingest_file("docs/company_policy.pdf")
ingester.ingest_directory("docs/knowledge_base/")

# Query with citations
rag = RAGPipeline(top_k=10, rerank_top_n=4, hybrid_alpha=0.7)
result = rag.query("What is our data retention policy?")

print(result["answer"])
# Output includes [Doc 1], [Doc 2] citations

for source in result["sources"]:
    print(f"  [{source['doc_num']}] {source['title']} — score: {source['score']:.3f}")
```

### Evaluation

```python
from src.evaluation.evaluator import RAGEvaluator

evaluator = RAGEvaluator()
results = evaluator.evaluate_dataset([
    {"question": "What is our refund policy?"},
    {"question": "How do I reset my password?", "ground_truth": "Go to Settings > Security"},
], output_path="data/eval_results")

print(results["summary"])
# {faithfulness: {mean: 0.91}, hallucination: {mean: 0.89}, ...}
```

### REST API

```bash
# Ingest text
curl -X POST http://localhost:8001/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Our refund policy is 30 days...", "title": "Refund Policy"}'

# Query
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'

# Evaluate
curl -X POST http://localhost:8001/evaluate \
  -H "Content-Type: application/json" \
  -d '{"questions": [{"question": "What is the refund policy?"}]}'
```

---

## Evaluation metrics

| Metric | Description | Good score |
|---|---|---|
| Faithfulness | Every claim grounded in context | > 0.85 |
| Answer Relevance | Answer addresses the question | > 0.85 |
| Context Precision | Retrieved docs are relevant | > 0.80 |
| Hallucination | No made-up information | > 0.90 |

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Required | Anthropic API key |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant instance (in-memory if not set) |
| `QDRANT_API_KEY` | — | Qdrant Cloud API key |
| `VOYAGE_API_KEY` | — | Better embeddings (optional) |
| `LOG_LEVEL` | `INFO` | Logging level |

---

## Project structure

```
enterprise-rag-system/
├── src/
│   ├── ingestion/
│   │   └── ingester.py         # PDF/TXT/DOCX/MD/CSV ingestion + chunking
│   ├── retrieval/
│   │   ├── rag_pipeline.py     # Hybrid search + generation orchestrator
│   │   ├── vector_store.py     # Qdrant dense retrieval
│   │   └── bm25_retriever.py   # BM25 sparse retrieval
│   ├── reranking/
│   │   └── reranker.py         # Cross-encoder reranking
│   ├── evaluation/
│   │   └── evaluator.py        # Claude-as-judge eval harness
│   ├── api/
│   │   └── app.py              # FastAPI REST backend
│   └── ui/
│       └── streamlit_app.py    # Streamlit chat UI + eval dashboard
├── tests/
├── data/sample_docs/           # Sample documents to get started
├── requirements.txt
└── .env.example
```

---

## Roadmap

- [ ] Multi-tenancy with namespace isolation
- [ ] Async streaming responses
- [ ] Langfuse observability integration
- [ ] PDF table extraction
- [ ] Self-query metadata filtering UI
- [ ] RAGAS integration for standardized eval

---

## Author

Built by [Murugan Paramasivan](https://github.com/muruganparamasivan-automind) — AI/Agentic AI Solution Leader

---

## License

MIT License
