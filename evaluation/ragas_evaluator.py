"""
RAGAS evaluation script.

Measures 5 metrics against the golden Q&A dataset:
  1. faithfulness        — Are all claims supported by retrieved context?
  2. answer_relevancy    — Does the answer address the question?
  3. context_precision   — Are relevant chunks ranked above irrelevant ones?
  4. context_recall      — Were all relevant passages retrieved?
  5. answer_correctness  — Does the answer match the ground truth?

Run:
    python -m evaluation.ragas_evaluator --dataset evaluation/golden_dataset/golden_qa_v1.json --output evaluation_results.json
    python -m evaluation.ragas_evaluator --dataset ... --output ... --limit 50   # CI fast mode
"""

import argparse
import json
import time
from pathlib import Path

import yaml
from datasets import Dataset
from dotenv import load_dotenv
from loguru import logger
from ragas import evaluate
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

load_dotenv()

METRICS = [faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness]


def run_rag_for_question(question: str, graph, settings: dict) -> dict:
    """Run the RAG pipeline for a single question and return evaluation-ready data."""
    result = graph.invoke({
        "question": question,
        "regulation_filter": None,
        "top_k": 5,
        "include_source_text": True,
        "latency_ms": {},
    })

    answer = result.get("final_answer") or ""
    if result.get("declined"):
        answer = "[DECLINED] " + (result.get("decline_reason") or "Insufficient evidence.")

    # Build contexts list from retrieved chunks
    contexts = [
        chunk.get("text", "")
        for chunk in result.get("reranked_chunks", [])
    ]

    return {
        "answer": answer,
        "contexts": contexts if contexts else [""],
    }


def main():
    parser = argparse.ArgumentParser(description="RAGAS evaluation")
    parser.add_argument("--dataset", required=True, help="Path to golden_qa_v1.json")
    parser.add_argument("--output", required=True, help="Path to save evaluation_results.json")
    parser.add_argument("--limit", type=int, help="Limit to first N questions (CI fast mode)")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}. Run generate_golden_qa.py first.")

    with open(dataset_path) as f:
        dataset_obj = json.load(f)

    qa_pairs = dataset_obj.get("eval_set", dataset_obj)
    if args.limit:
        qa_pairs = qa_pairs[: args.limit]
        logger.info(f"CI mode: evaluating {len(qa_pairs)} questions (limit={args.limit})")
    else:
        logger.info(f"Full evaluation: {len(qa_pairs)} questions")

    with open("config/settings.yaml") as f:
        settings = yaml.safe_load(f)

    from src.pipeline.rag_graph import build_rag_graph
    graph = build_rag_graph(settings)

    # Collect pipeline outputs for all questions
    questions, answers, ground_truths, contexts_list = [], [], [], []

    for qa in qa_pairs:
        question = qa["question"]
        ground_truth = qa["ground_truth"]
        logger.info(f"  Evaluating: {question[:70]}...")

        try:
            rag_output = run_rag_for_question(question, graph, settings)
            questions.append(question)
            answers.append(rag_output["answer"])
            ground_truths.append(ground_truth)
            contexts_list.append(rag_output["contexts"])
        except Exception as e:
            logger.warning(f"  Failed: {e}")
            questions.append(question)
            answers.append("")
            ground_truths.append(ground_truth)
            contexts_list.append([""])

        time.sleep(0.2)

    # Build RAGAS dataset
    eval_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })

    logger.info("Running RAGAS metrics...")
    eval_result = evaluate(eval_dataset, metrics=METRICS)
    scores = eval_result.to_pandas()

    # Compute overall averages
    overall_scores = {
        "faithfulness": float(scores["faithfulness"].mean()),
        "answer_relevancy": float(scores["answer_relevancy"].mean()),
        "context_precision": float(scores["context_precision"].mean()),
        "context_recall": float(scores["context_recall"].mean()),
        "answer_correctness": float(scores["answer_correctness"].mean()),
    }

    # Per-regulation breakdown
    per_regulation: dict[str, dict] = {}
    for qa, row in zip(qa_pairs, scores.itertuples()):
        reg = qa.get("regulation", "Unknown")
        if reg not in per_regulation:
            per_regulation[reg] = {m: [] for m in overall_scores.keys()}
        for metric in overall_scores.keys():
            val = getattr(row, metric, None)
            if val is not None:
                per_regulation[reg][metric].append(float(val))

    per_reg_averages = {
        reg: {m: sum(vals) / len(vals) if vals else 0.0 for m, vals in metrics.items()}
        for reg, metrics in per_regulation.items()
    }

    output = {
        "evaluation_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "questions_evaluated": len(questions),
        "dataset": str(dataset_path),
        "overall": overall_scores,
        "per_regulation": per_reg_averages,
        "individual_scores": scores.to_dict(orient="records"),
    }

    Path(args.output).write_text(json.dumps(output, indent=2))
    logger.success(f"\nEvaluation complete → {args.output}")
    logger.info("Overall scores:")
    for metric, score in overall_scores.items():
        logger.info(f"  {metric}: {score:.4f}")


if __name__ == "__main__":
    main()
