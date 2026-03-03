"""
Faithfulness Evaluation — NLI-based scoring to detect hallucinations.
Uses a cross-encoder NLI model to check if summaries are entailed by articles.
"""

import logging
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaithfulnessScorer:
    """
    Score summary faithfulness using Natural Language Inference (NLI).
    A summary is faithful if it is entailed by the source article (not hallucinated).
    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base"):
        """
        Args:
            model_name: NLI model from HuggingFace (cross-encoder recommended)
        """
        self.model_name = model_name
        self.pipeline = None

    def _load_pipeline(self):
        """Lazy-load the NLI pipeline."""
        if self.pipeline is not None:
            return

        from transformers import pipeline

        logger.info(f"Loading NLI model: {self.model_name}")
        self.pipeline = pipeline(
            "text-classification",
            model=self.model_name,
            top_k=None,  # Return all labels with scores
        )
        logger.info("NLI model loaded")

    def score_single(self, article: str, summary: str, max_article_len: int = 512) -> Dict:
        """
        Score faithfulness of a single article-summary pair.

        Args:
            article: Source article text
            summary: Generated summary
            max_article_len: Max characters of article to use (NLI models have input limits)

        Returns:
            Dict with 'is_faithful', 'entailment_score', 'contradiction_score', 'neutral_score'
        """
        self._load_pipeline()

        # Truncate article for NLI model input limits
        article_truncated = article[:max_article_len]

        # Format as premise-hypothesis pair
        input_text = f"{article_truncated} [SEP] {summary}"

        try:
            result = self.pipeline(input_text)

            # Parse scores
            scores = {}
            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], list):
                    result = result[0]
                for item in result:
                    label = item["label"].lower()
                    scores[label] = item["score"]

            entailment = scores.get("entailment", 0.0)
            contradiction = scores.get("contradiction", 0.0)
            neutral = scores.get("neutral", 0.0)

            return {
                "is_faithful": entailment > contradiction,
                "entailment_score": round(entailment, 4),
                "contradiction_score": round(contradiction, 4),
                "neutral_score": round(neutral, 4),
                "faithfulness_score": round(entailment, 4),
            }

        except Exception as e:
            logger.warning(f"NLI scoring failed: {e}")
            return {
                "is_faithful": None,
                "entailment_score": None,
                "contradiction_score": None,
                "neutral_score": None,
                "faithfulness_score": None,
            }

    def score_batch(
        self, articles: List[str], summaries: List[str],
        max_article_len: int = 512,
    ) -> Dict:
        """
        Score faithfulness for a batch of article-summary pairs.

        Returns:
            Dict with aggregate statistics and per-sample scores
        """
        self._load_pipeline()

        per_sample = []
        faithful_count = 0

        for i, (article, summary) in enumerate(zip(articles, summaries)):
            result = self.score_single(article, summary, max_article_len)
            per_sample.append(result)

            if result.get("is_faithful"):
                faithful_count += 1

            if (i + 1) % 50 == 0:
                logger.info(f"  Faithfulness scoring: {i+1}/{len(articles)}")

        # Aggregate
        faith_scores = [
            s["faithfulness_score"] for s in per_sample
            if s["faithfulness_score"] is not None
        ]

        return {
            "total_samples": len(articles),
            "faithful_count": faithful_count,
            "faithfulness_rate": round(faithful_count / max(len(articles), 1), 4),
            "avg_faithfulness_score": round(
                sum(faith_scores) / max(len(faith_scores), 1), 4
            ),
            "per_sample": per_sample,
        }


if __name__ == "__main__":
    scorer = FaithfulnessScorer()

    article = (
        "Apple released the new iPhone 15 Pro with a titanium design and "
        "A17 Pro chip. The device features USB-C connectivity and advanced "
        "camera capabilities including a 5x optical zoom."
    )
    summary_good = "Apple launched the iPhone 15 Pro featuring titanium design and A17 Pro chip."
    summary_bad = "Samsung released a new Galaxy phone with a foldable screen."

    print("Good summary:")
    print(scorer.score_single(article, summary_good))

    print("\nBad summary (hallucinated):")
    print(scorer.score_single(article, summary_bad))
