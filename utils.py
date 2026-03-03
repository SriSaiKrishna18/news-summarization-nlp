"""
Shared utility functions used across multiple modules:
- EDA (eda/eda.py)
- Data cleaning (data/cleaning.py)
- Evaluation (evaluation/auto_metrics.py)
- Scraping (scraping/article_parser.py)
"""

import re
import unicodedata
from typing import List, Set, Tuple
from collections import Counter


# ──────────────────────────────────────────────
# Text Extraction Helpers
# ──────────────────────────────────────────────

def extract_first_n_sentences(text: str, n: int = 3) -> str:
    """Extract the first N sentences from text as a pseudo-summary."""
    sentences = split_sentences(text)
    return " ".join(sentences[:n])


def split_sentences(text: str) -> List[str]:
    """Split text into sentences using regex (fast, no external deps)."""
    # Handles abbreviations like Mr., Dr., U.S. reasonably well
    pattern = r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s'
    sentences = re.split(pattern, text.strip())
    return [s.strip() for s in sentences if s.strip()]


# ──────────────────────────────────────────────
# N-gram Analysis
# ──────────────────────────────────────────────

def get_ngrams(text: str, n: int = 2) -> List[Tuple[str, ...]]:
    """Generate n-grams from whitespace-tokenized text."""
    tokens = text.lower().split()
    return list(zip(*[tokens[i:] for i in range(n)]))


def novel_ngrams_ratio(article: str, summary: str, n: int = 2) -> float:
    """
    Measure abstractiveness: ratio of n-grams in summary NOT in article.
    Target: >30% novel bigrams → truly abstractive dataset.
    """
    art_ngrams: Set = set(get_ngrams(article, n))
    sum_ngrams: Set = set(get_ngrams(summary, n))
    if len(sum_ngrams) == 0:
        return 0.0
    novel = sum_ngrams - art_ngrams
    return len(novel) / len(sum_ngrams)


# ──────────────────────────────────────────────
# Text Cleaning Utilities
# ──────────────────────────────────────────────

def normalize_whitespace(text: str) -> str:
    """Collapse multiple whitespace/newlines into single spaces."""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def remove_html_entities(text: str) -> str:
    """Remove leftover HTML entities and tags."""
    import html
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', '', text)
    return text


def normalize_unicode(text: str) -> str:
    """Normalize Unicode characters to NFC form and fix mojibake."""
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except ImportError:
        pass
    return unicodedata.normalize('NFC', text)


def clean_text(text: str) -> str:
    """Apply all cleaning steps in sequence."""
    text = remove_html_entities(text)
    text = normalize_unicode(text)
    text = normalize_whitespace(text)
    return text


def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def special_char_ratio(text: str) -> float:
    """Fraction of non-alphanumeric, non-space characters."""
    if not text:
        return 0.0
    special = sum(1 for c in text if not c.isalnum() and not c.isspace())
    return special / len(text)


def is_truncated(text: str) -> bool:
    """Check if article appears truncated mid-sentence."""
    text = text.strip()
    if not text:
        return True
    # Check if text ends with sentence-ending punctuation
    return text[-1] not in '.!?"\')'


# ──────────────────────────────────────────────
# Compression & Quality Metrics
# ──────────────────────────────────────────────

def compression_ratio(article: str, summary: str) -> float:
    """Ratio of summary word count to article word count."""
    art_wc = word_count(article)
    if art_wc == 0:
        return 0.0
    return word_count(summary) / art_wc


def is_valid_pair(article: str, summary: str,
                  min_article_words: int = 150,
                  max_article_words: int = 2000,
                  min_summary_words: int = 20,
                  max_summary_words: int = 150,
                  min_compression: float = 0.05,
                  max_compression: float = 0.40) -> bool:
    """Validate an article-summary pair meets quality thresholds."""
    art_wc = word_count(article)
    sum_wc = word_count(summary)

    if not (min_article_words <= art_wc <= max_article_words):
        return False
    if not (min_summary_words <= sum_wc <= max_summary_words):
        return False

    cr = compression_ratio(article, summary)
    if not (min_compression <= cr <= max_compression):
        return False

    # Article and summary should not be identical
    if article.strip().lower() == summary.strip().lower():
        return False

    return True


# ──────────────────────────────────────────────
# Spam / Clickbait Detection
# ──────────────────────────────────────────────

CLICKBAIT_KEYWORDS = {
    "you won't believe", "shocking", "click here", "subscribe now",
    "limited time", "act now", "free money", "congratulations",
    "buy now", "order now", "sign up free", "miracle cure",
    "breaking:", "urgent:", "!!!",
}


def is_spam_or_clickbait(text: str) -> bool:
    """Basic keyword-based spam/clickbait detection."""
    text_lower = text.lower()
    return any(kw in text_lower for kw in CLICKBAIT_KEYWORDS)
