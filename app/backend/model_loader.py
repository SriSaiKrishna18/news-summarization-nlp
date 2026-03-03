"""
Model Loader — Singleton that manages the summarization pipeline.

Model: sshleifer/distilbart-cnn-12-6 (distilled BART, 306M params)
  - Purpose-built for news summarization (trained on CNN/DailyMail)
  - Much better quality than t5-small for long articles
  - ~300MB, runs on CPU

For long articles (>1024 tokens), the text is truncated to the first
~3000 tokens (letting the model's own 1024-token window handle it).
This keeps CPU inference under 30s per request.
"""

import os
import sys
import logging
from typing import Optional

import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


class ModelManager:
    """
    Singleton model manager for production inference.

    Uses distilbart-cnn-12-6 by default — a distilled BART model
    specifically trained for news summarization (CNN/DailyMail).
    """

    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if ModelManager._initialized:
            return
        ModelManager._initialized = True

        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.model_name = ""
        self.model_path = os.getenv("MODEL_PATH", "sshleifer/distilbart-cnn-12-6")

    def load(self):
        """Load model on first request (lazy loading)."""
        if self.model is not None:
            return

        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading model: {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.model_name = self.model_path

        logger.info(f"Model loaded: {self.model_name} on {self.device}")

    def generate(
        self,
        input_text: str,
        max_length: int = 150,
        min_length: int = 30,
        num_beams: int = 2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
    ) -> str:
        """Generate summary from input text.

        For articles that exceed 1024 tokens, the tokenizer's built-in
        truncation handles it. We use num_beams=2 for CPU speed.
        """
        self.load()

        # Tokenize with truncation (model max is 1024 tokens)
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=1024,
            truncation=True,
        )

        if self.device != "cpu":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                min_length=min(min_length, max_length - 10),
                num_beams=num_beams,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                early_stopping=True,
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def get_info(self) -> dict:
        """Get model metadata for health check."""
        return {
            "model_path": self.model_path,
            "model_name": self.model_name,
            "device": self.device,
            "loaded": self.model is not None,
        }


# Global singleton
model_manager = ModelManager()
