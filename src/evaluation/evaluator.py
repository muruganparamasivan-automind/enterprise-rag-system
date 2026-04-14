"""
RAG Evaluation Harness
Measures: faithfulness, answer relevance, context precision, hallucination rate.
Uses Claude as the judge model — no external eval API needed.
"""

import json
import csv
import os
from datetime import datetime
from typing import Optional
import anthropic
from src.retrieval.rag_pipeline import RAGPipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)

JUDGE_PROMPT = """You are an expert RAG evaluation judge. Evaluate the following RAG response strictly and objectively.

Question: {question}

Retrieved Context:
{context}

Generated Answer: {answer}

Score each dimension from 0.0 to 1.0:

1. FAITHFULNESS: Is every claim in the answer directly supported by the context? (1.0 = fully grounded, 0.0 = hallucinated)
2. ANSWER_RELEVANCE: Does the answer directly address the question? (1.0 = perfectly relevant)
3. CONTEXT_PRECISION: Are the retrieved context docs relevant to the question? (1.0 = all relevant)
4. HALLUCINATION: Does the answer contain information NOT in the context? (1.0 = no hallucination, 0.0 = heavy hallucination)

Respond ONLY with valid JSON:
{{
  "faithfulness": <float>,
  "answer_relevance": <float>,
  "context_precision": <float>,
  "hallucination": <float>,
  "reasoning": "<one sentence explanation>"
}}"""


class RAGEvaluator:
    def __init__(self, rag_pipeline: Optional[RAGPipeline] = None):
        self.client = anthropic.Anthropic()
        self.pipeline = rag_pipeline or RAGPipeline()
        self.results = []

    def evaluate_single(self, question: str, ground_truth: Optional[str] = None) -> dict:
        """Run RAG and evaluate a single question."""
        rag_result = self.pipeline.query(question)
        answer = rag_result["answer"]
        context = "\n\n".join(
            f"[Doc {s['doc_num']}] {s['title']}: {doc.get('content', '')[:300]}"
            for s, doc in zip(rag_result["sources"], rag_result["reranked_docs"])
        )

        scores = self._judge(question, context, answer)

        result = {
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
            "scores": scores,
            "sources_count": len(rag_result["sources"]),
            "tokens": rag_result["tokens"],
            "timestamp": datetime.utcnow().isoformat()
        }

        self.results.append(result)
        return result

    def evaluate_dataset(self, questions: list[dict], output_path: Optional[str] = None) -> dict:
        """
        Evaluate a full dataset of questions.
        questions: list of {question: str, ground_truth: str (optional)}
        """
        logger.info(f"Evaluating {len(questions)} questions...")
        all_results = []

        for i, item in enumerate(questions):
            logger.info(f"  [{i+1}/{len(questions)}] {item['question'][:60]}...")
            result = self.evaluate_single(item["question"], item.get("ground_truth"))
            all_results.append(result)

        summary = self._compute_summary(all_results)

        if output_path:
            self._save_results(all_results, summary, output_path)

        return {"summary": summary, "results": all_results}

    def _judge(self, question: str, context: str, answer: str) -> dict:
        """Use Claude as a judge to score the RAG response."""
        try:
            prompt = JUDGE_PROMPT.format(question=question, context=context[:3000], answer=answer)
            response = self.client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = response.content[0].text.strip()
            # Strip markdown if present
            if "```" in raw:
                raw = raw.split("```")[1].replace("json", "").strip()
            return json.loads(raw)
        except Exception as e:
            logger.error(f"Judge failed: {e}")
            return {"faithfulness": 0.0, "answer_relevance": 0.0, "context_precision": 0.0, "hallucination": 0.0, "reasoning": f"Eval error: {e}"}

    def _compute_summary(self, results: list[dict]) -> dict:
        """Compute aggregate metrics across all results."""
        metrics = ["faithfulness", "answer_relevance", "context_precision", "hallucination"]
        summary = {}
        for metric in metrics:
            scores = [r["scores"].get(metric, 0) for r in results if "scores" in r]
            summary[metric] = {
                "mean": round(sum(scores) / len(scores), 3) if scores else 0,
                "min": round(min(scores), 3) if scores else 0,
                "max": round(max(scores), 3) if scores else 0,
            }
        summary["total_questions"] = len(results)
        summary["avg_sources"] = round(sum(r.get("sources_count", 0) for r in results) / max(len(results), 1), 1)
        return summary

    def _save_results(self, results: list[dict], summary: dict, output_path: str):
        """Save evaluation results to JSON and CSV."""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        base = output_path.replace(".json", "").replace(".csv", "")

        with open(f"{base}.json", "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)

        with open(f"{base}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["question", "faithfulness", "answer_relevance", "context_precision", "hallucination", "reasoning"])
            for r in results:
                s = r.get("scores", {})
                writer.writerow([r["question"], s.get("faithfulness"), s.get("answer_relevance"), s.get("context_precision"), s.get("hallucination"), s.get("reasoning", "")])

        logger.info(f"Evaluation results saved to {base}.json and {base}.csv")
