"""
Enhancement 1 — Hallucination Detection Layer.
NLI-based sentence-level faithfulness auditor using DeBERTa.
Classifies each summary sentence as SUPPORTED, CONTRADICTED, or UNVERIFIED.
"""

import logging
from typing import List, Optional

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HallucinationDetector:
    """
    Audits a generated summary against its source article
    using NLI (Natural Language Inference) at the sentence level.
    """

    def __init__(self, model_name: str = "cross-encoder/nli-MiniLM2-L6-H768",
                 device: int = -1):
        """
        Args:
            model_name: NLI cross-encoder model
            device: -1 for CPU, 0 for GPU
        """
        self.model_name = model_name
        self.device = device
        self.nli = None
        self.chunk_size = 400  # words per premise chunk

    def _load(self):
        if self.nli is not None:
            return
        from transformers import pipeline
        logger.info(f"Loading NLI model: {self.model_name}")
        self.nli = pipeline(
            "text-classification",
            model=self.model_name,
            device=self.device,
        )
        logger.info("NLI model loaded")

    def _chunk_article(self, article_text: str) -> List[str]:
        """Split article into overlapping chunks for NLI comparison."""
        words = article_text.split()
        chunks = []
        step = self.chunk_size // 2  # 50% overlap
        for i in range(0, len(words), step):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
            if i + self.chunk_size >= len(words):
                break
        return chunks if chunks else [article_text]

    def _classify_sentence(self, sentence: str, article_chunks: List[str]) -> dict:
        """Run NLI between one summary sentence and all article chunks."""
        self._load()
        best_entailment = 0.0
        best_contradiction = 0.0

        for chunk in article_chunks:
            input_text = f"{chunk} [SEP] {sentence}"
            try:
                result = self.nli(input_text, truncation=True, max_length=512)
                # Parse scores - handle both list and dict formats
                scores = {}
                if isinstance(result, list):
                    items = result[0] if isinstance(result[0], list) else result
                    for item in items:
                        label = item["label"].upper()
                        scores[label] = item["score"]

                entail = scores.get("ENTAILMENT", 0.0)
                contra = scores.get("CONTRADICTION", 0.0)
                best_entailment = max(best_entailment, entail)
                best_contradiction = max(best_contradiction, contra)
            except Exception as e:
                logger.warning(f"NLI error for chunk: {e}")
                continue

        # Classification logic
        if best_entailment > 0.70:
            verdict = "SUPPORTED"
            confidence = best_entailment
        elif best_contradiction > 0.60:
            verdict = "CONTRADICTED"
            confidence = best_contradiction
        else:
            verdict = "UNVERIFIED"
            confidence = 1.0 - best_entailment

        return {
            "verdict": verdict,
            "confidence": round(confidence, 3),
            "entailment_score": round(best_entailment, 3),
            "contradiction_score": round(best_contradiction, 3),
        }

    def audit(self, article_text: str, summary: str) -> dict:
        """
        Full faithfulness audit of a summary against its source article.

        Returns:
            {
                "faithfulness_score": 0.87,
                "sentences": [...],
                "supported_count": 5,
                "contradicted_count": 0,
                "unverified_count": 1,
                "total_sentences": 6
            }
        """
        from nltk.tokenize import sent_tokenize

        sentences = sent_tokenize(summary)
        chunks = self._chunk_article(article_text)

        results = []
        for sent in sentences:
            if len(sent.split()) < 5:  # Skip very short sentences
                continue
            classification = self._classify_sentence(sent, chunks)
            classification["text"] = sent
            results.append(classification)

        supported = sum(1 for r in results if r["verdict"] == "SUPPORTED")
        contradicted = sum(1 for r in results if r["verdict"] == "CONTRADICTED")
        unverified = sum(1 for r in results if r["verdict"] == "UNVERIFIED")
        total = len(results)

        faithfulness_score = supported / total if total > 0 else 0.0

        return {
            "faithfulness_score": round(faithfulness_score, 3),
            "sentences": results,
            "supported_count": supported,
            "contradicted_count": contradicted,
            "unverified_count": unverified,
            "total_sentences": total,
        }

    def batch_audit(self, articles: List[str], summaries: List[str]) -> dict:
        """Audit a batch of article-summary pairs."""
        per_sample = []
        for i, (article, summary) in enumerate(zip(articles, summaries)):
            result = self.audit(article, summary)
            per_sample.append(result)
            if (i + 1) % 10 == 0:
                logger.info(f"  Audited {i+1}/{len(articles)}")

        scores = [s["faithfulness_score"] for s in per_sample]
        return {
            "total_samples": len(articles),
            "mean_faithfulness": round(np.mean(scores), 4),
            "pct_above_0_8": round(np.mean([s > 0.8 for s in scores]) * 100, 1),
            "pct_any_contradiction": round(
                np.mean([s["contradicted_count"] > 0 for s in per_sample]) * 100, 1
            ),
            "per_sample": per_sample,
        }


def filter_faithful_pairs(dataset, faithfulness_threshold: float = 0.75):
    """Filter training data to keep only faithful article-summary pairs."""
    detector = HallucinationDetector(
        model_name="cross-encoder/nli-MiniLM2-L6-H768", device=-1
    )
    faithful_indices = []
    for i, example in enumerate(dataset):
        audit = detector.audit(
            example.get("article_text", example.get("article", "")),
            example.get("summary", example.get("highlights", "")),
        )
        if audit["faithfulness_score"] >= faithfulness_threshold:
            faithful_indices.append(i)
        if (i + 1) % 50 == 0:
            logger.info(f"  Filtering: {i+1}/{len(dataset)}")

    logger.info(
        f"Retained {len(faithful_indices)}/{len(dataset)} faithful pairs "
        f"(threshold={faithfulness_threshold})"
    )
    return dataset.select(faithful_indices) if hasattr(dataset, "select") else [
        dataset[i] for i in faithful_indices
    ]


if __name__ == "__main__":
    detector = HallucinationDetector(device=-1)

    article = (
        "Apple released the new iPhone 15 Pro with a titanium design and "
        "A17 Pro chip. The device features USB-C connectivity and advanced "
        "camera capabilities including a 5x optical zoom."
    )
    good_summary = "Apple launched the iPhone 15 Pro featuring titanium design and A17 Pro chip."
    bad_summary = "Samsung released a new Galaxy phone with a foldable screen."

    print("== Good summary ==")
    r1 = detector.audit(article, good_summary)
    print(f"  Faithfulness: {r1['faithfulness_score']}")
    for s in r1["sentences"]:
        print(f"  {s['verdict']}: {s['text']}")

    print("\n== Bad summary (hallucinated) ==")
    r2 = detector.audit(article, bad_summary)
    print(f"  Faithfulness: {r2['faithfulness_score']}")
    for s in r2["sentences"]:
        print(f"  {s['verdict']}: {s['text']}")
