"""
Enterprise RAG System - Streamlit UI
Chat interface with document upload, source citations, and eval dashboard.
"""

import streamlit as st
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.retrieval.rag_pipeline import RAGPipeline
from src.ingestion.ingester import DocumentIngester
from src.evaluation.evaluator import RAGEvaluator

st.set_page_config(
    page_title="Enterprise RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.source-card {background:#f8f9fa;border-left:3px solid #0066cc;padding:10px;margin:5px 0;border-radius:4px;font-size:13px;}
.metric-card {background:#ffffff;border:1px solid #e0e0e0;padding:15px;border-radius:8px;text-align:center;}
.score-good {color:#22c55e;font-weight:600;}
.score-mid {color:#f59e0b;font-weight:600;}
.score-bad {color:#ef4444;font-weight:600;}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/Enterprise%20RAG-v1.0-blue", use_container_width=False)
    st.title("⚙️ Configuration")

    collection = st.text_input("Collection name", value="enterprise_kb")
    top_k = st.slider("Retrieve top K", 5, 20, 10)
    rerank_n = st.slider("Rerank to top N", 2, 8, 4)
    hybrid_alpha = st.slider("Hybrid alpha (0=sparse, 1=dense)", 0.0, 1.0, 0.7, 0.1)

    st.divider()
    st.subheader("📁 Ingest Documents")

    uploaded = st.file_uploader("Upload files", type=["pdf", "txt", "md", "docx", "csv"], accept_multiple_files=True)
    if uploaded and st.button("Ingest Files", type="primary"):
        ingester = DocumentIngester(collection_name=collection)
        progress = st.progress(0)
        for i, f in enumerate(uploaded):
            import tempfile, shutil
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{f.name.split('.')[-1]}") as tmp:
                shutil.copyfileobj(f, tmp)
                result = ingester.ingest_file(tmp.name, {"original_name": f.name})
            progress.progress((i + 1) / len(uploaded))
            if result["success"]:
                st.success(f"✅ {f.name} → {result['chunks']} chunks")
            else:
                st.error(f"❌ {f.name}: {result.get('error')}")

    st.divider()
    st.subheader("📝 Ingest Text")
    paste_title = st.text_input("Title")
    paste_text = st.text_area("Paste text", height=120)
    if st.button("Ingest Text") and paste_text and paste_title:
        ingester = DocumentIngester(collection_name=collection)
        result = ingester.ingest_text(paste_text, paste_title)
        st.success(f"✅ Ingested {result['chunks']} chunks")

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Evaluation", "📈 Stats"])

# ── Tab 1: Chat ───────────────────────────────────────────────────────────────
with tab1:
    st.header("Enterprise Knowledge Base Chat")
    st.caption("Ask questions — answers are grounded in your documents with citations.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag" not in st.session_state:
        st.session_state.rag = None

    def get_pipeline():
        if st.session_state.rag is None:
            st.session_state.rag = RAGPipeline(collection_name=collection, top_k=top_k, rerank_top_n=rerank_n, hybrid_alpha=hybrid_alpha)
        return st.session_state.rag

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                    for src in msg["sources"]:
                        score = src.get('rerank_score', src.get('score', 0))
                        st.markdown(f"""<div class='source-card'>
                            <strong>[Doc {src['doc_num']}]</strong> {src['title']}<br>
                            <small>Source: {src['source']} | Score: {score:.3f}</small>
                        </div>""", unsafe_allow_html=True)

    if question := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base and generating answer..."):
                rag = get_pipeline()
                history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
                result = rag.query(question, conversation_history=history)

            st.markdown(result["answer"])

            col1, col2, col3 = st.columns(3)
            col1.metric("Sources found", len(result["sources"]))
            col2.metric("Input tokens", f"{result['tokens']['input']:,}")
            col3.metric("Output tokens", f"{result['tokens']['output']:,}")

            if result["sources"]:
                with st.expander(f"📚 Sources ({len(result['sources'])})"):
                    for src in result["sources"]:
                        score = result['reranked_docs'][result['sources'].index(src)].get('rerank_score', src.get('score', 0)) if result['reranked_docs'] else 0
                        st.markdown(f"""<div class='source-card'>
                            <strong>[Doc {src['doc_num']}]</strong> {src['title']}<br>
                            <small>Source: {src['source']} | Rerank score: {score:.3f}</small>
                        </div>""", unsafe_allow_html=True)

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"]
            })

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ── Tab 2: Evaluation ─────────────────────────────────────────────────────────
with tab2:
    st.header("RAG Evaluation Harness")
    st.caption("Measure faithfulness, relevance, context precision, and hallucination rate.")

    eval_input = st.text_area(
        "Enter evaluation questions (one per line, optionally: question | ground_truth)",
        height=150,
        placeholder="What is our refund policy?\nHow do I reset my password? | Go to Settings > Security > Reset Password"
    )

    if st.button("▶ Run Evaluation", type="primary") and eval_input:
        questions = []
        for line in eval_input.strip().splitlines():
            if "|" in line:
                q, gt = line.split("|", 1)
                questions.append({"question": q.strip(), "ground_truth": gt.strip()})
            else:
                questions.append({"question": line.strip()})

        with st.spinner(f"Evaluating {len(questions)} questions... (this takes ~30s per question)"):
            evaluator = RAGEvaluator(get_pipeline())
            eval_results = evaluator.evaluate_dataset(questions, output_path="data/eval_results")

        summary = eval_results["summary"]
        st.subheader("📊 Summary Metrics")
        cols = st.columns(4)
        metrics = [
            ("Faithfulness", "faithfulness", "Higher is better"),
            ("Answer Relevance", "answer_relevance", "Higher is better"),
            ("Context Precision", "context_precision", "Higher is better"),
            ("No Hallucination", "hallucination", "Higher = less hallucination"),
        ]
        for col, (label, key, hint) in zip(cols, metrics):
            score = summary.get(key, {}).get("mean", 0)
            css_class = "score-good" if score >= 0.8 else ("score-mid" if score >= 0.6 else "score-bad")
            col.markdown(f"""<div class='metric-card'>
                <div style='font-size:13px;color:#666'>{label}</div>
                <div class='{css_class}' style='font-size:28px'>{score:.2f}</div>
                <div style='font-size:11px;color:#999'>{hint}</div>
            </div>""", unsafe_allow_html=True)

        st.subheader("📋 Per-question Results")
        for r in eval_results["results"]:
            with st.expander(f"Q: {r['question'][:80]}"):
                st.markdown(f"**Answer:** {r['answer'][:500]}...")
                s = r.get("scores", {})
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Faithfulness", f"{s.get('faithfulness', 0):.2f}")
                c2.metric("Relevance", f"{s.get('answer_relevance', 0):.2f}")
                c3.metric("Precision", f"{s.get('context_precision', 0):.2f}")
                c4.metric("No Hallucination", f"{s.get('hallucination', 0):.2f}")
                st.caption(f"Reasoning: {s.get('reasoning', '')}")

# ── Tab 3: Stats ──────────────────────────────────────────────────────────────
with tab3:
    st.header("Knowledge Base Statistics")
    rag = get_pipeline()
    doc_count = rag.vector_store.count()

    c1, c2, c3 = st.columns(3)
    c1.metric("Documents indexed", doc_count)
    c2.metric("Collection", collection)
    c3.metric("Hybrid alpha", hybrid_alpha)

    st.divider()
    st.subheader("Pipeline Configuration")
    st.json({
        "retrieval": {"top_k": top_k, "hybrid_alpha": hybrid_alpha, "dense": "Qdrant + sentence-transformers", "sparse": "BM25 (rank_bm25)"},
        "reranking": {"model": "cross-encoder/ms-marco-MiniLM-L-6-v2", "top_n": rerank_n},
        "generation": {"model": "claude-opus-4-5", "max_tokens": 2048},
        "evaluation": {"judge": "claude-haiku-4-5", "metrics": ["faithfulness", "answer_relevance", "context_precision", "hallucination"]}
    })
