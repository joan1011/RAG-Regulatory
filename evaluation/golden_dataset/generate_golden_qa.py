"""
Auto-generates a golden evaluation dataset of Q&A pairs from ingested document chunks.

Strategy:
  1. Sample chunks from ChromaDB (stratified by regulation type)
  2. For each chunk, prompt Claude to generate a specific question + ground-truth answer
  3. Classify difficulty: EASY / MEDIUM / HARD
  4. Save as JSON with structure compatible with RAGAS EvaluationDataset

Target distribution:
  40% Basel III, 25% BaFIN/DORA, 20% PSD2, 15% KfW

Run:
    python -m evaluation.golden_dataset.generate_golden_qa --count 200 --output evaluation/golden_dataset/golden_qa_v1.json
"""

import argparse
import json
import random
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv
from loguru import logger
from tqdm import tqdm

load_dotenv()

GENERATION_PROMPT = """You are a regulatory compliance expert creating evaluation questions.

Given this passage from a financial regulatory document, generate ONE specific question
that can be answered using only this passage, along with the ground truth answer.

Focus on: specific thresholds, ratios, requirements, obligations, definitions, or timelines.
Avoid vague or general questions.

Passage:
---
{chunk_text}
---
Source: {source_name} (Authority: {authority}, Regulation: {regulation})

Respond in this exact JSON format:
{{
  "question": "...",
  "ground_truth": "...",
  "difficulty": "EASY|MEDIUM|HARD",
  "question_type": "threshold|definition|obligation|timeline|comparison|inference"
}}

Difficulty guide:
  EASY: Direct single-fact lookup (e.g. "What percentage...?")
  MEDIUM: Requires understanding a rule with conditions
  HARD: Requires reasoning across multiple sentences or understanding regulatory nuance

JSON only, no other text:"""


def sample_chunks_stratified(chroma, target_count: int) -> list[dict]:
    """Sample chunks stratified by regulation type."""
    all_chunks = chroma.get_all_chunks()
    if not all_chunks:
        raise RuntimeError("No chunks in ChromaDB. Run ingestion first.")

    # Group by regulation
    by_regulation: dict[str, list] = {}
    for chunk in all_chunks:
        reg = chunk["metadata"].get("regulation", "Other")
        by_regulation.setdefault(reg, []).append(chunk)

    # Target proportions
    proportions = {
        "Basel III": 0.40,
        "DORA": 0.12,
        "BDAI/AI Governance": 0.13,
        "PSD2": 0.20,
        "Annual Report": 0.15,
    }

    sampled = []
    for reg, proportion in proportions.items():
        target_n = int(target_count * proportion)
        available = by_regulation.get(reg, [])
        if available:
            n = min(target_n, len(available))
            sampled.extend(random.sample(available, n))

    # Fill remaining from any regulation
    if len(sampled) < target_count:
        remaining = [c for c in all_chunks if c not in sampled]
        extra_n = min(target_count - len(sampled), len(remaining))
        sampled.extend(random.sample(remaining, extra_n))

    random.shuffle(sampled)
    logger.info(f"Sampled {len(sampled)} chunks for Q&A generation")
    return sampled[:target_count]


def generate_qa_for_chunk(chunk: dict, llm_client) -> dict | None:
    """Generate a Q&A pair for a single chunk using the LLM."""
    meta = chunk["metadata"]
    prompt = GENERATION_PROMPT.format(
        chunk_text=chunk["text"][:2000],  # Limit chunk text length
        source_name=meta.get("source_name", "Unknown"),
        authority=meta.get("authority", "Unknown"),
        regulation=meta.get("regulation", "Unknown"),
    )

    result = llm_client.complete_json(prompt)
    if not result:
        return None

    return {
        "question": result.get("question", ""),
        "ground_truth": result.get("ground_truth", ""),
        "difficulty": result.get("difficulty", "MEDIUM"),
        "question_type": result.get("question_type", "definition"),
        "source_chunk_id": chunk["chunk_id"],
        "source_id": meta.get("source_id", ""),
        "source_name": meta.get("source_name", ""),
        "authority": meta.get("authority", ""),
        "regulation": meta.get("regulation", ""),
        "page_num": meta.get("page_num"),
        "section_path": meta.get("section_path", ""),
        "chunk_text": chunk["text"][:500],  # First 500 chars for reference
    }


def main():
    parser = argparse.ArgumentParser(description="Generate golden Q&A evaluation dataset")
    parser.add_argument("--count", type=int, default=200, help="Number of Q&A pairs to generate")
    parser.add_argument("--output", default="evaluation/golden_dataset/golden_qa_v1.json")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    random.seed(args.seed)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open("config/settings.yaml") as f:
        settings = yaml.safe_load(f)

    from src.embeddings.chroma_store import ChromaStore
    from src.generation.llm_client import LLMClient

    chroma = ChromaStore(settings)
    llm_client = LLMClient(settings)

    chunks = sample_chunks_stratified(chroma, args.count)
    logger.info(f"Generating {len(chunks)} Q&A pairs...")

    qa_pairs = []
    failed = 0

    for chunk in tqdm(chunks, desc="Generating Q&A"):
        try:
            qa = generate_qa_for_chunk(chunk, llm_client)
            if qa and qa["question"] and qa["ground_truth"]:
                qa_pairs.append(qa)
            else:
                failed += 1
            time.sleep(0.5)  # Rate limiting
        except Exception as e:
            logger.warning(f"Failed for chunk {chunk.get('chunk_id', '?')}: {e}")
            failed += 1

    # Shuffle and create train/eval split (80% eval, 20% held-out)
    random.shuffle(qa_pairs)
    split_idx = int(len(qa_pairs) * 0.8)
    eval_set = qa_pairs[:split_idx]
    held_out = qa_pairs[split_idx:]

    dataset = {
        "version": "v1",
        "total_count": len(qa_pairs),
        "eval_count": len(eval_set),
        "held_out_count": len(held_out),
        "generation_seed": args.seed,
        "eval_set": eval_set,
        "held_out_set": held_out,
        "stats": {
            "by_difficulty": {
                d: sum(1 for q in qa_pairs if q["difficulty"] == d)
                for d in ["EASY", "MEDIUM", "HARD"]
            },
            "by_regulation": {
                r: sum(1 for q in qa_pairs if q["regulation"] == r)
                for r in set(q["regulation"] for q in qa_pairs)
            },
        },
    }

    output_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False))
    logger.success(
        f"Golden dataset saved: {len(qa_pairs)} pairs "
        f"({len(eval_set)} eval + {len(held_out)} held-out) → {output_path}"
    )
    logger.info(f"Failed: {failed} chunks")


if __name__ == "__main__":
    main()
