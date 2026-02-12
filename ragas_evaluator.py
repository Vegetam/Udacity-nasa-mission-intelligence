from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from openai import AsyncOpenAI
from ragas.llms import llm_factory

# embedding_factory moved paths across versions; support both
try:
    from ragas.embeddings import embedding_factory  # type: ignore
except Exception:  # pragma: no cover
    from ragas.embeddings.base import embedding_factory  # type: ignore

from ragas.metrics.collections import AnswerRelevancy, Faithfulness

try:
    from ragas.metrics import RougeScore  # computation-based (no LLM)
except Exception:  # pragma: no cover
    RougeScore = None  # type: ignore


@dataclass
class EvalResult:
    metrics: Dict[str, float]
    error: Optional[str] = None


class RAGASEvaluator:
    def __init__(
        self,
        eval_llm_model: str = "gpt-4o-mini",
        eval_embedding_model: str = "text-embedding-3-small",
        openai_api_key: Optional[str] = None,
    ) -> None:
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")

        self.client = AsyncOpenAI(api_key=api_key)
        self.llm = llm_factory(eval_llm_model, client=self.client)
        self.embeddings = embedding_factory(
            provider="openai",
            model=eval_embedding_model,
            client=self.client,
        )

        # Core required metrics
        self._faithfulness = Faithfulness(llm=self.llm)
        self._relevancy = AnswerRelevancy(llm=self.llm, embeddings=self.embeddings)

        # Optional metrics
        # RougeScore in some ragas versions requires the extra dependency `rouge_score`.
        # We treat it as optional and never fail app startup if it's missing.
        self._rouge = None
        if RougeScore is not None:
            try:
                self._rouge = RougeScore()  # type: ignore
            except Exception:
                self._rouge = None

    def evaluate(
        self,
        question: str,
        contexts: List[str],
        answer: str,
        reference: Optional[str] = None,
    ) -> EvalResult:
        """Evaluate a single QA result.

        Inputs:
          - question: user question
          - contexts: list of retrieved chunks (raw text)
          - answer: model response
          - reference: optional expected answer text

        Returns structured metric dict, never crashes.
        """

        question = (question or "").strip()
        answer = (answer or "").strip()
        contexts = [c.strip() for c in (contexts or []) if c and c.strip()]

        # ---------------------------------------------------------------------
        # IMPORTANT: Truncate inputs before calling RAGAS metrics.
        # This prevents the judge model from generating huge JSON outputs and
        # hitting output token limits (finish_reason='length').
        #
        # You can override these with env vars if you want:
        #   RAGAS_MAX_ANSWER_CHARS, RAGAS_MAX_CONTEXT_CHARS, RAGAS_MAX_CONTEXTS
        # ---------------------------------------------------------------------
        MAX_ANSWER_CHARS = int(os.getenv("RAGAS_MAX_ANSWER_CHARS", "1200"))
        MAX_CONTEXT_CHARS = int(os.getenv("RAGAS_MAX_CONTEXT_CHARS", "2500"))
        MAX_CONTEXTS = int(os.getenv("RAGAS_MAX_CONTEXTS", "3"))

        # Also keep the question short-ish.
        question = question[:500]
        answer = answer[:MAX_ANSWER_CHARS]
        contexts = [c[:MAX_CONTEXT_CHARS] for c in contexts][:MAX_CONTEXTS]
        # ---------------------------------------------------------------------

        if not question:
            return EvalResult(metrics={}, error="Empty question")
        if not answer:
            return EvalResult(metrics={}, error="Empty answer")
        if not contexts:
            # Faithfulness needs contexts. We'll still compute relevancy.
            try:
                rel = self._relevancy.score(user_input=question, response=answer).value
            except Exception as e:
                return EvalResult(metrics={}, error=f"Evaluation failed: {e}")
            return EvalResult(metrics={"answer_relevancy": float(rel)}, error="No contexts provided")

        try:
            faith = self._faithfulness.score(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            ).value
            rel = self._relevancy.score(user_input=question, response=answer).value

            metrics: Dict[str, float] = {
                "faithfulness": float(faith),
                "answer_relevancy": float(rel),
            }

            if reference and self._rouge is not None:
                # ROUGE is async in some versions; try sync first, fallback to asyncio run.
                try:
                    rouge_val = self._rouge.score(response=answer, reference=reference).value  # type: ignore
                    metrics["rouge"] = float(rouge_val)
                except Exception:
                    # fallback: legacy single_turn_ascore
                    try:
                        from ragas.dataset_schema import SingleTurnSample
                        import asyncio

                        sample = SingleTurnSample(response=answer, reference=reference)
                        rouge_val = asyncio.run(self._rouge.single_turn_ascore(sample))  # type: ignore
                        # Some versions return MetricResult with .value
                        metrics["rouge"] = float(getattr(rouge_val, "value", rouge_val))
                    except Exception:
                        pass

            return EvalResult(metrics=metrics)
        except Exception as e:
            return EvalResult(metrics={}, error=f"Evaluation failed: {e}")


def _parse_eval_file(path: str) -> List[Tuple[str, Optional[str]]]:
    """Parse evaluation_dataset.txt.

    Format:
      Q: ...
      GT: ... (optional)

    Blank lines separate samples. Lines starting with # are ignored.
    """

    samples: List[Tuple[str, Optional[str]]] = []
    q: Optional[str] = None
    gt_lines: List[str] = []

    for raw in open(path, "r", encoding="utf-8", errors="ignore"):
        line = raw.strip()
        if not line or line.startswith("#"):
            if q and not line:
                gt = "\n".join(gt_lines).strip() or None
                samples.append((q, gt))
                q, gt_lines = None, []
            continue

        if line.lower().startswith("q:"):
            if q:
                gt = "\n".join(gt_lines).strip() or None
                samples.append((q, gt))
                gt_lines = []
            q = line[2:].strip()
        elif line.lower().startswith("gt:"):
            gt_lines.append(line[3:].strip())
        else:
            # Continuation line; attach to GT if present, else to question.
            if q and gt_lines:
                gt_lines.append(line)
            elif q:
                q += " " + line

    if q:
        gt = "\n".join(gt_lines).strip() or None
        samples.append((q, gt))

    return samples


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch evaluate the RAG pipeline using RAGAS metrics")
    p.add_argument("--dataset", default="evaluation_dataset.txt", help="Path to evaluation dataset")
    p.add_argument("--chroma-dir", default="chromadb")
    p.add_argument("--collection-name", default="nasa_missions")
    p.add_argument("--mission", default="All", choices=["All", "Apollo 11", "Apollo 13", "Challenger"])
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--answer-model", default="gpt-5.1-chat-latest")
    p.add_argument("--eval-llm-model", default="gpt-4o-mini")
    p.add_argument("--output", default="evaluation_results.json", help="Path to save evaluation results JSON")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    from rag_client import RAGClient
    from llm_client import LLMClient

    if not os.path.exists(args.dataset):
        raise SystemExit(f"Dataset not found: {args.dataset}")

    rag = RAGClient(chroma_dir=args.chroma_dir, collection_name=args.collection_name)
    llm = LLMClient(model=args.answer_model)
    evaluator = RAGASEvaluator(eval_llm_model=args.eval_llm_model)

    samples = _parse_eval_file(args.dataset)
    if not samples:
        print("No samples found in dataset")
        return 0

    rows: List[Dict[str, float]] = []
    detailed_results: List[Dict] = []

    for i, (question, gt) in enumerate(samples, start=1):
        chunks = rag.retrieve(question, top_k=args.top_k, mission=args.mission)
        context_str = rag.build_context(chunks)
        answer = llm.answer(question, context=context_str)

        contexts = [c.text for c in chunks]
        result = evaluator.evaluate(question, contexts=contexts, answer=answer, reference=gt)

        print(f"\n=== Sample {i} ===")
        print(f"Q: {question}")
        if gt:
            print("GT: (provided)")
        print(f"Retrieved: {len(chunks)} chunks")
        print(f"Answer (first 300 chars): {answer[:300]}{'...' if len(answer) > 300 else ''}")
        if result.error:
            print(f"Eval warning: {result.error}")
        print("Scores:")
        for k, v in result.metrics.items():
            print(f"  {k}: {v:.3f}")

        if result.metrics:
            rows.append(result.metrics)

        detailed_results.append({
            "sample": i,
            "question": question,
            "ground_truth": gt,
            "answer": answer,
            "retrieved_chunks": len(chunks),
            "scores": result.metrics,
            "error": result.error,
        })

    # Aggregate
    agg: Dict[str, float] = {}
    if rows:
        for k in rows[0].keys():
            vals = [r.get(k) for r in rows if r.get(k) is not None]
            if vals:
                agg[k] = sum(vals) / len(vals)

        print("\n=== Aggregate (mean) ===")
        for k, v in agg.items():
            print(f"{k}: {v:.3f}")

    # Save results to JSON
    output_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "dataset": args.dataset,
            "mission": args.mission,
            "top_k": args.top_k,
            "answer_model": args.answer_model,
            "eval_llm_model": args.eval_llm_model,
        },
        "results": detailed_results,
        "aggregate": agg,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
