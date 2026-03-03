"""
Enhancement 6 — Domain-Specific Fine-Tuning.
Number preservation loss, domain classifier, and domain-adaptive summarizer.
"""

import re
import logging
from typing import List, Dict

import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_numbers(text: str) -> set:
    """Extract all numerical values from text."""
    patterns = [
        r"\$[\d,]+(?:\.\d+)?[BMK]?",           # Dollar amounts
        r"\d+(?:\.\d+)?%",                       # Percentages
        r"[\d,]+(?:\.\d+)?(?:\s+(?:billion|million|thousand))?",  # Large numbers
    ]
    numbers = set()
    for pattern in patterns:
        numbers.update(re.findall(pattern, text, re.IGNORECASE))
    return numbers


class NumberPreservationLoss(nn.Module):
    """
    Custom loss that penalizes dropping important numbers from the source article.
    Used in conjunction with standard cross-entropy during financial news fine-tuning.
    """

    def __init__(self, penalty_weight: float = 0.3):
        super().__init__()
        self.penalty_weight = penalty_weight

    def forward(self, article_texts: List[str], generated_texts: List[str]) -> torch.Tensor:
        penalties = []
        for article, generated in zip(article_texts, generated_texts):
            article_numbers = extract_numbers(article)
            generated_numbers = extract_numbers(generated)

            if not article_numbers:
                penalties.append(0.0)
                continue

            # Penalty = fraction of article numbers missing in generated text
            missing = article_numbers - generated_numbers
            penalty = len(missing) / len(article_numbers)
            penalties.append(penalty)

        return torch.tensor(penalties).mean() * self.penalty_weight


class DomainClassifier:
    """Zero-shot domain classifier using sentence embeddings."""

    DOMAINS = [
        "financial", "politics", "sports", "technology",
        "health", "entertainment", "general"
    ]

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name)

    def classify(self, text: str) -> str:
        """Classify article into a domain using cosine similarity to domain labels."""
        from sklearn.metrics.pairwise import cosine_similarity

        self._load()

        # Domain descriptions for zero-shot matching
        domain_descriptions = {
            "financial": "stock market earnings revenue profit loss investment banking",
            "politics": "government election policy legislation senator congress",
            "sports": "game score championship player team match tournament",
            "technology": "software AI startup chip device app platform",
            "health": "medical vaccine treatment hospital disease patient",
            "entertainment": "movie music celebrity show album concert",
            "general": "news event report update announcement",
        }

        text_emb = self.model.encode([text[:500]])
        domain_embs = self.model.encode(list(domain_descriptions.values()))

        sims = cosine_similarity(text_emb, domain_embs)[0]
        best_idx = sims.argmax()
        best_domain = list(domain_descriptions.keys())[best_idx]

        return best_domain

    def classify_with_scores(self, text: str) -> Dict[str, float]:
        """Classify and return all domain scores."""
        from sklearn.metrics.pairwise import cosine_similarity

        self._load()

        domain_descriptions = {
            "financial": "stock market earnings revenue profit loss investment banking",
            "politics": "government election policy legislation senator congress",
            "sports": "game score championship player team match tournament",
            "technology": "software AI startup chip device app platform",
            "health": "medical vaccine treatment hospital disease patient",
            "entertainment": "movie music celebrity show album concert",
            "general": "news event report update announcement",
        }

        text_emb = self.model.encode([text[:500]])
        domain_embs = self.model.encode(list(domain_descriptions.values()))
        sims = cosine_similarity(text_emb, domain_embs)[0]

        return {
            domain: round(float(sim), 3)
            for domain, sim in zip(domain_descriptions.keys(), sims)
        }


class DomainAdaptiveSummarizer:
    """
    Router that selects the appropriate LoRA adapter based on detected domain.
    Falls back to general adapter if domain-specific one isn't available.
    """

    def __init__(self, base_model_path: str, adapter_paths: Dict[str, str]):
        """
        Args:
            base_model_path: Path to base T5 model
            adapter_paths: {"financial": "path/to/fin_lora", "general": "path/to/gen"}
        """
        self.base_model_path = base_model_path
        self.adapter_paths = adapter_paths
        self.domain_classifier = DomainClassifier()
        self.loaded_models = {}

    def _load_model(self, domain: str):
        """Lazy-load model with domain-specific adapter."""
        if domain in self.loaded_models:
            return self.loaded_models[domain]

        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        adapter_path = self.adapter_paths.get(
            domain, self.adapter_paths.get("general")
        )

        if adapter_path is None:
            raise ValueError(f"No adapter for domain '{domain}' and no general fallback")

        try:
            from peft import PeftModel
            base_model = AutoModelForSeq2SeqLM.from_pretrained(self.base_model_path)
            model = PeftModel.from_pretrained(base_model, adapter_path)
            model = model.merge_and_unload()
        except (ImportError, Exception):
            # Fallback: load as merged model directly
            model = AutoModelForSeq2SeqLM.from_pretrained(adapter_path)

        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        model.eval()

        self.loaded_models[domain] = (model, tokenizer)
        return model, tokenizer

    def summarize(self, article_text: str, domain: str = None) -> dict:
        """Summarize with domain-appropriate adapter."""
        if domain is None:
            domain = self.domain_classifier.classify(article_text)

        model, tokenizer = self._load_model(domain)

        inputs = tokenizer(
            f"summarize: {article_text}",
            return_tensors="pt",
            max_length=512,
            truncation=True,
        )

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_length=150, num_beams=4,
                no_repeat_ngram_size=3, early_stopping=True,
            )

        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # For financial domain: check number preservation
        num_report = None
        if domain == "financial":
            src_nums = extract_numbers(article_text)
            gen_nums = extract_numbers(summary)
            preserved = src_nums & gen_nums
            num_report = {
                "source_numbers": list(src_nums),
                "preserved_numbers": list(preserved),
                "preservation_rate": round(
                    len(preserved) / max(len(src_nums), 1), 3
                ),
            }

        return {
            "summary": summary,
            "domain": domain,
            "adapter_used": self.adapter_paths.get(domain, "general"),
            "number_report": num_report,
        }


if __name__ == "__main__":
    # Test domain classifier
    classifier = DomainClassifier()

    texts = [
        "Apple reports Q4 revenue of $89.5B, beating estimates of $87.3B. EPS was $1.46.",
        "The Senate passed a bipartisan infrastructure bill after months of negotiations.",
        "Liverpool defeated Manchester City 3-1 in the Premier League match.",
    ]

    for text in texts:
        domain = classifier.classify(text)
        scores = classifier.classify_with_scores(text)
        print(f"  Domain: {domain} | Text: {text[:60]}...")
        print(f"  Scores: {scores}\n")
