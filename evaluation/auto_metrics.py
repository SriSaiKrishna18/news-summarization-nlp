"""
Automatic Evaluation Metrics — ROUGE, BERTScore, and novel n-gram computation.
Exports results to JSON/CSV with comparison tables.
"""

import os
import sys
import json
import logging
from typing import List, Dict, Optional
from statistics import mean

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import novel_ngrams_ratio


def compute_rouge(predictions: List[str], references: List[str]) -> Dict:
    """Compute ROUGE-1/2/L scores."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )

    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        for key in scores:
            scores[key].append(result[key].fmeasure)

    return {
        "rouge1_f": round(mean(scores["rouge1"]), 4),
        "rouge2_f": round(mean(scores["rouge2"]), 4),
        "rougeL_f": round(mean(scores["rougeL"]), 4),
        "rouge1_std": round(np.std(scores["rouge1"]), 4),
        "rouge2_std": round(np.std(scores["rouge2"]), 4),
        "rougeL_std": round(np.std(scores["rougeL"]), 4),
    }


def compute_bertscore(predictions: List[str], references: List[str]) -> Dict:
    """Compute BERTScore (semantic similarity)."""
    try:
        from bert_score import score as bert_score_fn

        P, R, F1 = bert_score_fn(predictions, references, lang="en", verbose=False)
        return {
            "bertscore_precision": round(P.mean().item(), 4),
            "bertscore_recall": round(R.mean().item(), 4),
            "bertscore_f1": round(F1.mean().item(), 4),
        }
    except ImportError:
        logger.warning("bert_score not installed")
        return {"bertscore_f1": None}


def compute_novelty(
    articles: List[str], predictions: List[str]
) -> Dict:
    """Compute novel n-gram ratios (measure of abstractiveness)."""
    novel_1 = [novel_ngrams_ratio(a, p, n=1) for a, p in zip(articles, predictions)]
    novel_2 = [novel_ngrams_ratio(a, p, n=2) for a, p in zip(articles, predictions)]
    novel_3 = [novel_ngrams_ratio(a, p, n=3) for a, p in zip(articles, predictions)]

    return {
        "novel_unigram_ratio": round(mean(novel_1), 4),
        "novel_bigram_ratio": round(mean(novel_2), 4),
        "novel_trigram_ratio": round(mean(novel_3), 4),
    }


def evaluate_all(
    predictions: List[str],
    references: List[str],
    articles: Optional[List[str]] = None,
) -> Dict:
    """
    Run all evaluation metrics.

    Args:
        predictions: Generated summaries
        references: Gold-standard summaries
        articles: Original articles (for novelty computation)

    Returns:
        Dict of all metric scores
    """
    logger.info(f"Evaluating {len(predictions)} predictions...")

    results = {}

    # ROUGE
    logger.info("  Computing ROUGE...")
    results.update(compute_rouge(predictions, references))

    # BERTScore
    logger.info("  Computing BERTScore...")
    results.update(compute_bertscore(predictions, references))

    # Novelty (if articles provided)
    if articles:
        logger.info("  Computing novelty metrics...")
        results.update(compute_novelty(articles, predictions))

    # Length statistics
    pred_lens = [len(p.split()) for p in predictions]
    ref_lens = [len(r.split()) for r in references]
    results["avg_prediction_words"] = round(mean(pred_lens), 1)
    results["avg_reference_words"] = round(mean(ref_lens), 1)

    logger.info("Evaluation complete")
    return results


def generate_comparison_table(
    system_results: Dict[str, Dict],
    output_path: str = "evaluation/comparison_table.json",
) -> str:
    """
    Generate a comparison table across multiple systems.

    Args:
        system_results: Dict of {system_name: metrics_dict}
        output_path: Where to save

    Returns:
        Formatted comparison string
    """
    import pandas as pd

    rows = []
    for system_name, metrics in system_results.items():
        row = {"System": system_name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)

    # Save
    from pathlib import Path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_json(output_path, indent=2)

    csv_path = output_path.replace(".json", ".csv")
    df.to_csv(csv_path, index=False)

    logger.info(f"Comparison table saved to {output_path} and {csv_path}")
    return df.to_string(index=False)


if __name__ == "__main__":
    # Example usage
    preds = ["AI is transforming healthcare rapidly.", "Climate change affects agriculture."]
    refs = ["Artificial intelligence is revolutionizing medical care.", "Global warming impacts farming."]
    articles = ["AI and machine learning are changing healthcare...", "Climate change and global warming..."]

    results = evaluate_all(preds, refs, articles)
    print("\nResults:")
    for k, v in results.items():
        print(f"  {k}: {v}")
