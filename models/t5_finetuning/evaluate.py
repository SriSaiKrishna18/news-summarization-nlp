"""
Evaluation Loop — Computes ROUGE-1/2/L, BERTScore, and novel n-gram ratios
on the test set using the fine-tuned model.
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from utils import novel_ngrams_ratio


def evaluate_model(
    model_path: str,
    dataset_path: str = "data/processed/news_summarization_dataset",
    output_path: str = "evaluation/results.json",
    max_samples: Optional[int] = None,
    batch_size: int = 8,
    device: str = "auto",
) -> Dict:
    """
    Run comprehensive evaluation on the test set.

    Args:
        model_path: Path to the fine-tuned model (merged or LoRA)
        dataset_path: Path to HuggingFace DatasetDict
        output_path: Where to save results JSON
        max_samples: Limit test samples (for quick eval)
        batch_size: Inference batch size
        device: 'cuda', 'cpu', or 'auto'

    Returns:
        Dictionary of evaluation metrics
    """
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from datasets import load_from_disk
    from rouge_score import rouge_scorer

    # Device selection
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Load model and tokenizer
    logger.info(f"Loading model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model = model.to(device)
    model.eval()

    # Load dataset
    logger.info(f"Loading test set from {dataset_path}")
    dataset = load_from_disk(dataset_path)
    test_data = dataset["test"]

    if max_samples:
        test_data = test_data.select(range(min(max_samples, len(test_data))))

    logger.info(f"Evaluating on {len(test_data)} test samples")

    # Generate predictions
    predictions = []
    references = []

    for i in range(0, len(test_data), batch_size):
        batch = test_data[i : i + batch_size]
        inputs = tokenizer(
            batch["input_text"],
            max_length=1024,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=150,
                min_length=30,
                num_beams=4,
                length_penalty=2.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        predictions.extend(decoded)
        references.extend(batch["target_text"])

        if (i // batch_size) % 10 == 0:
            logger.info(f"  Progress: {i}/{len(test_data)}")

    # ── Compute ROUGE ──
    logger.info("Computing ROUGE scores...")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rouge_results = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for key in rouge_results:
            rouge_results[key].append(scores[key].fmeasure)

    # ── Compute BERTScore ──
    logger.info("Computing BERTScore...")
    try:
        from bert_score import score as bert_score_fn
        P, R, F1 = bert_score_fn(predictions, references, lang="en", verbose=False)
        bertscore_f1 = F1.mean().item()
    except ImportError:
        logger.warning("bert_score not installed, skipping")
        bertscore_f1 = None

    # ── Compute Novel N-gram Ratios ──
    logger.info("Computing novel n-gram ratios...")
    # Use article text (without 'summarize:' prefix)
    articles = [t.replace("summarize: ", "", 1) for t in test_data["input_text"]]

    novel_1 = [novel_ngrams_ratio(a, p, n=1) for a, p in zip(articles, predictions)]
    novel_2 = [novel_ngrams_ratio(a, p, n=2) for a, p in zip(articles, predictions)]

    # ── Compile Results ──
    results = {
        "model": model_path,
        "test_samples": len(test_data),
        "rouge1_f": round(np.mean(rouge_results["rouge1"]), 4),
        "rouge2_f": round(np.mean(rouge_results["rouge2"]), 4),
        "rougeL_f": round(np.mean(rouge_results["rougeL"]), 4),
        "bertscore_f1": round(bertscore_f1, 4) if bertscore_f1 else None,
        "novel_unigram_ratio": round(np.mean(novel_1), 4),
        "novel_bigram_ratio": round(np.mean(novel_2), 4),
        "avg_prediction_length": round(np.mean([len(p.split()) for p in predictions]), 1),
        "avg_reference_length": round(np.mean([len(r.split()) for r in references]), 1),
    }

    # ── Save Results ──
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"\n{'='*50}")
    logger.info("EVALUATION RESULTS")
    logger.info(f"{'='*50}")
    for k, v in results.items():
        logger.info(f"  {k:25s}: {v}")
    logger.info(f"\nResults saved to {output_path}")

    # ── Save Predictions ──
    pred_path = Path(output_path).parent / "predictions.json"
    pred_data = [
        {"prediction": p, "reference": r, "article_preview": a[:300]}
        for p, r, a in zip(predictions, references, articles)
    ]
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(pred_data, f, indent=2, ensure_ascii=False)
    logger.info(f"Predictions saved to {pred_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned T5 model")
    parser.add_argument("--model", required=True, help="Path to fine-tuned model")
    parser.add_argument("--dataset", default="data/processed/news_summarization_dataset")
    parser.add_argument("--output", default="evaluation/results.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model,
        dataset_path=args.dataset,
        output_path=args.output,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        device=args.device,
    )
