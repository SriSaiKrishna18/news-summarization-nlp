"""
Hybrid Summarization Pipeline — LexRank → T5 for combining extractive
ranking with abstractive generation. Supports extractive, abstractive,
and hybrid modes.
"""

import os
import sys
import logging
from typing import Optional

import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class SummarizationPipeline:
    """
    Hybrid LexRank + T5 summarization pipeline.

    Modes:
    - 'hybrid': LexRank extracts key sentences → T5 generates abstractive summary
    - 'abstractive': Direct T5 generation (from truncated article)
    - 'extractive': LexRank only (no T5)
    """

    def __init__(
        self,
        model_path: str = "models/checkpoints/merged_model",
        device: str = "auto",
        use_textrank: bool = False,
    ):
        """
        Args:
            model_path: Path to the fine-tuned (merged) model
            device: 'cuda', 'cpu', or 'auto'
            use_textrank: Use semantic TextRank instead of LexRank
        """
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model_path = model_path
        self.use_textrank = use_textrank
        self.model = None
        self.tokenizer = None

    def load_model(self):
        """Lazy-load the T5 model and tokenizer."""
        if self.model is not None:
            return

        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        logger.info(f"Loading model from {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        logger.info(f"Model loaded on {self.device}")

    def extract_key_content(
        self, article_text: str, n_sentences: int = 10
    ) -> str:
        """Extract key sentences using LexRank or TextRank."""
        if self.use_textrank:
            from models.text_ranking.textrank import extract_key_sentences_textrank
            return extract_key_sentences_textrank(article_text, n_sentences)
        else:
            from models.text_ranking.lexrank import extract_key_sentences
            return extract_key_sentences(article_text, n_sentences)

    def summarize(
        self,
        article_text: str,
        method: str = "hybrid",
        max_length: int = 150,
        min_length: int = 30,
        num_beams: int = 4,
        length_penalty: float = 2.0,
        no_repeat_ngram_size: int = 3,
        n_extract_sentences: int = 10,
    ) -> str:
        """
        Generate a summary using the specified method.

        Args:
            article_text: Full article text
            method: 'hybrid', 'abstractive', or 'extractive'
            max_length: Max summary token length
            min_length: Min summary token length
            num_beams: Beam search width
            length_penalty: Length penalty for beam search
            no_repeat_ngram_size: Block repeated n-grams
            n_extract_sentences: Number of sentences for extractive step

        Returns:
            Generated summary string
        """
        if method == "extractive":
            return self.extract_key_content(article_text, n_extract_sentences)

        # For hybrid and abstractive, we need the model
        self.load_model()

        if method == "hybrid":
            # Step 1: Extract key sentences
            key_content = self.extract_key_content(
                article_text, n_extract_sentences
            )
            input_text = f"summarize: {key_content}"
        else:
            # Abstractive: use raw article (truncated by tokenizer)
            input_text = f"summarize: {article_text}"

        # Step 2: T5 abstractive generation
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=1024,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                min_length=min_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                early_stopping=True,
            )

        summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return summary

    def summarize_batch(
        self,
        articles: list,
        method: str = "hybrid",
        batch_size: int = 4,
        **kwargs,
    ) -> list:
        """Summarize a batch of articles."""
        results = []
        for i in range(0, len(articles), batch_size):
            batch = articles[i : i + batch_size]
            for article in batch:
                summary = self.summarize(article, method=method, **kwargs)
                results.append(summary)

            if (i // batch_size) % 5 == 0 and i > 0:
                logger.info(f"  Batch progress: {i}/{len(articles)}")

        return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Summarize text using hybrid pipeline")
    parser.add_argument("--text", type=str, help="Article text to summarize")
    parser.add_argument("--model", default="models/checkpoints/merged_model")
    parser.add_argument("--method", default="hybrid",
                        choices=["hybrid", "abstractive", "extractive"])
    parser.add_argument("--max-length", type=int, default=150)
    args = parser.parse_args()

    if args.text:
        pipeline = SummarizationPipeline(model_path=args.model)
        summary = pipeline.summarize(args.text, method=args.method,
                                     max_length=args.max_length)
        print(f"\nMethod: {args.method}")
        print(f"Summary:\n{summary}")
