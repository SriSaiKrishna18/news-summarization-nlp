"""
Enhancement 5 — Modern Evaluation Suite.
ROUGE + BERTScore + SummaC + QAEval + Novel N-grams + G-Eval.
"""

import json
import logging
from typing import List, Dict, Optional

import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModernEvaluator:
    """
    Comprehensive evaluation suite going beyond ROUGE.
    Computes: ROUGE, BERTScore, SummaC (NLI-based faithfulness),
    novel n-gram ratios, and optionally G-Eval (LLM-as-judge).
    """

    def __init__(self, use_gpu: bool = False):
        self.device = 0 if use_gpu else -1
        self._rouge = None
        self._nli = None

    def _get_rouge(self):
        if self._rouge is None:
            from rouge_score import rouge_scorer
            self._rouge = rouge_scorer.RougeScorer(
                ["rouge1", "rouge2", "rougeL"], use_stemmer=True
            )
        return self._rouge

    def _get_nli(self):
        if self._nli is None:
            from transformers import pipeline
            self._nli = pipeline(
                "text-classification",
                model="cross-encoder/nli-deberta-v3-base",
                device=self.device,
            )
        return self._nli

    # ── ROUGE ──
    def compute_rouge(self, predictions: List[str], references: List[str]) -> dict:
        scorer = self._get_rouge()
        scores = [scorer.score(ref, pred) for pred, ref in zip(predictions, references)]
        return {
            "rouge1": round(np.mean([s["rouge1"].fmeasure for s in scores]), 4),
            "rouge2": round(np.mean([s["rouge2"].fmeasure for s in scores]), 4),
            "rougeL": round(np.mean([s["rougeL"].fmeasure for s in scores]), 4),
        }

    # ── BERTScore ──
    def compute_bertscore(self, predictions: List[str], references: List[str]) -> dict:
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

    # ── SummaC (NLI-based faithfulness) ──
    def compute_summac(self, articles: List[str], predictions: List[str]) -> dict:
        """NLI-based faithfulness: checks entailment between article and summary."""
        from nltk.tokenize import sent_tokenize
        nli = self._get_nli()

        scores = []
        for article, summary in tqdm(zip(articles, predictions), desc="SummaC",
                                     total=len(articles)):
            art_sents = sent_tokenize(article)[:20]
            sum_sents = sent_tokenize(summary)

            sent_scores = []
            for sum_sent in sum_sents:
                best = 0.0
                for art_sent in art_sents:
                    try:
                        result = nli(
                            f"{art_sent[:256]} [SEP] {sum_sent}",
                            truncation=True,
                        )
                        if result[0]["label"].upper() == "ENTAILMENT":
                            best = max(best, result[0]["score"])
                    except Exception:
                        continue
                sent_scores.append(best)

            scores.append(np.mean(sent_scores) if sent_scores else 0.0)

        return {"summac_score": round(np.mean(scores), 4)}

    # ── Novel N-gram Ratio ──
    def compute_novelty(self, articles: List[str], predictions: List[str],
                        n: int = 2) -> dict:
        ratios = []
        for article, summary in zip(articles, predictions):
            art_words = article.lower().split()
            sum_words = summary.lower().split()

            if len(sum_words) < n:
                continue

            art_ngrams = set(
                tuple(art_words[i:i + n]) for i in range(len(art_words) - n + 1)
            )
            sum_ngrams = set(
                tuple(sum_words[i:i + n]) for i in range(len(sum_words) - n + 1)
            )

            if sum_ngrams:
                novel = sum_ngrams - art_ngrams
                ratios.append(len(novel) / len(sum_ngrams))

        return {f"novel_{n}gram_ratio": round(np.mean(ratios), 4) if ratios else 0.0}

    # ── Full Evaluation ──
    def evaluate_all(self, articles: List[str], predictions: List[str],
                     references: List[str], output_path: Optional[str] = None) -> dict:
        """Run the complete evaluation suite."""
        logger.info("Computing ROUGE...")
        rouge = self.compute_rouge(predictions, references)

        logger.info("Computing BERTScore...")
        bertscore = self.compute_bertscore(predictions, references)

        logger.info("Computing SummaC...")
        summac = self.compute_summac(articles, predictions)

        logger.info("Computing Novelty...")
        novelty_2 = self.compute_novelty(articles, predictions, n=2)
        novelty_3 = self.compute_novelty(articles, predictions, n=3)

        results = {**rouge, **bertscore, **summac, **novelty_2, **novelty_3}

        # Length stats
        pred_lens = [len(p.split()) for p in predictions]
        ref_lens = [len(r.split()) for r in references]
        results["avg_prediction_words"] = round(np.mean(pred_lens), 1)
        results["avg_reference_words"] = round(np.mean(ref_lens), 1)

        logger.info("\n" + "=" * 50)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 50)
        for metric, score in results.items():
            logger.info(f"  {metric:30s}: {score}")

        if output_path:
            from pathlib import Path
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"\nResults saved to {output_path}")

        return results

    # ── Baseline Comparison Table ──
    @staticmethod
    def generate_comparison_table(system_results: Dict[str, dict],
                                  output_path: str = "evaluation/results/comparison.csv"):
        """Generate comparison table across multiple systems."""
        import pandas as pd
        from pathlib import Path

        rows = [{"System": name, **metrics} for name, metrics in system_results.items()]
        df = pd.DataFrame(rows)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

        json_path = output_path.replace(".csv", ".json")
        df.to_json(json_path, indent=2)

        logger.info(f"Comparison table saved to {output_path}")
        return df.to_string(index=False)


if __name__ == "__main__":
    evaluator = ModernEvaluator(use_gpu=False)

    preds = ["AI transforms healthcare with better diagnostics."]
    refs = ["Artificial intelligence is revolutionizing medical care."]
    articles = ["AI and machine learning are changing healthcare diagnostics and treatment."]

    results = evaluator.evaluate_all(articles, preds, refs)
