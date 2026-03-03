"""
Data Cleaning Pipeline — Multi-step cleaning from raw scraped articles to
a high-quality dataset ready for HuggingFace formatting.

Steps:
1. Language detection (English only)
2. Deduplication (MinHash near-duplicate removal)
3. Length filtering (article: 150–2000 words, summary: 20–150 words)
4. Quality filters (boilerplate, special chars, truncation)
5. Text normalization (Unicode, HTML entities, whitespace)
6. Content safety (spam/clickbait removal)
7. Final validation (compression ratio, non-identical pairs)
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import (
    clean_text, word_count, special_char_ratio, is_truncated,
    is_spam_or_clickbait, is_valid_pair, compression_ratio,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class DataCleaningPipeline:
    """Multi-step data cleaning pipeline with step-by-step statistics."""

    def __init__(self):
        self.step_stats: List[Dict] = []

    def _log_step(self, step_name: str, before: int, after: int):
        removed = before - after
        pct = (removed / before * 100) if before > 0 else 0
        self.step_stats.append({
            "step": step_name,
            "before": before,
            "after": after,
            "removed": removed,
            "removed_pct": round(pct, 2),
        })
        logger.info(f"  [{step_name}] {before} → {after} (removed {removed}, {pct:.1f}%)")

    # ── Step 1: Language Detection ──
    def filter_english(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep only English articles using langdetect."""
        before = len(df)
        try:
            from langdetect import detect, LangDetectException

            def is_english(text):
                try:
                    return detect(str(text)[:500]) == "en"
                except (LangDetectException, Exception):
                    return False

            mask = df["article_text"].apply(is_english)
            df = df[mask].reset_index(drop=True)
        except ImportError:
            logger.warning("langdetect not installed, skipping language filter")

        self._log_step("Language Detection (EN only)", before, len(df))
        return df

    # ── Step 2: Deduplication ──
    def deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove exact and near-duplicate articles using MinHash."""
        before = len(df)

        # Exact dedup by content_hash
        if "content_hash" in df.columns:
            df = df.drop_duplicates(subset=["content_hash"]).reset_index(drop=True)

        # Near-duplicate removal using MinHash (if datasketch available)
        try:
            from datasketch import MinHash, MinHashLSH

            lsh = MinHashLSH(threshold=0.8, num_perm=128)
            keep_indices = []

            for idx, row in df.iterrows():
                text = str(row.get("article_text", ""))
                m = MinHash(num_perm=128)
                for word in text.lower().split():
                    m.update(word.encode("utf-8"))

                # Check if near-duplicate exists
                try:
                    result = lsh.query(m)
                    if not result:
                        lsh.insert(str(idx), m)
                        keep_indices.append(idx)
                except Exception:
                    keep_indices.append(idx)

            df = df.loc[keep_indices].reset_index(drop=True)

        except ImportError:
            logger.warning("datasketch not installed, using exact dedup only")
            df = df.drop_duplicates(
                subset=["article_text"], keep="first"
            ).reset_index(drop=True)

        self._log_step("Deduplication", before, len(df))
        return df

    # ── Step 3: Length Filtering ──
    def filter_length(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter by article and summary word count."""
        before = len(df)

        df["_art_wc"] = df["article_text"].apply(word_count)
        df["_sum_wc"] = df["summary"].apply(word_count)

        mask = (
            (df["_art_wc"] >= 150) & (df["_art_wc"] <= 2000) &
            (df["_sum_wc"] >= 20) & (df["_sum_wc"] <= 150)
        )
        df = df[mask].reset_index(drop=True)

        # Update word counts
        df["word_count"] = df["_art_wc"]
        df["summary_word_count"] = df["_sum_wc"]
        df = df.drop(columns=["_art_wc", "_sum_wc"])

        self._log_step("Length Filtering", before, len(df))
        return df

    # ── Step 4: Quality Filters ──
    def filter_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove boilerplate, high special-char articles, and truncated text."""
        before = len(df)

        # Remove articles with >30% special characters
        mask_special = df["article_text"].apply(lambda x: special_char_ratio(x) <= 0.30)

        # Remove truncated articles
        mask_truncated = df["article_text"].apply(lambda x: not is_truncated(x))

        # Remove very short titles (likely garbage)
        mask_title = df["title"].apply(lambda x: len(str(x).strip()) > 10)

        df = df[mask_special & mask_truncated & mask_title].reset_index(drop=True)

        self._log_step("Quality Filters", before, len(df))
        return df

    # ── Step 5: Text Normalization ──
    def normalize_text(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize Unicode, HTML entities, and whitespace."""
        before = len(df)

        df["article_text"] = df["article_text"].apply(clean_text)
        df["summary"] = df["summary"].apply(clean_text)
        df["title"] = df["title"].apply(clean_text)

        # Remove any that became empty after cleaning
        mask = (
            (df["article_text"].str.len() > 0) &
            (df["summary"].str.len() > 0)
        )
        df = df[mask].reset_index(drop=True)

        self._log_step("Text Normalization", before, len(df))
        return df

    # ── Step 6: Content Safety ──
    def filter_spam(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove spam and clickbait articles."""
        before = len(df)

        mask = ~(
            df["article_text"].apply(is_spam_or_clickbait) |
            df["title"].apply(is_spam_or_clickbait)
        )
        df = df[mask].reset_index(drop=True)

        self._log_step("Content Safety Filter", before, len(df))
        return df

    # ── Step 7: Final Validation ──
    def validate_pairs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure valid article–summary pairs with proper compression ratio."""
        before = len(df)

        mask = df.apply(
            lambda row: is_valid_pair(row["article_text"], row["summary"]),
            axis=1,
        )
        df = df[mask].reset_index(drop=True)

        # Add compression ratio column
        df["compression_ratio"] = df.apply(
            lambda row: compression_ratio(row["article_text"], row["summary"]),
            axis=1,
        )

        self._log_step("Final Validation", before, len(df))
        return df

    # ── Full Pipeline ──
    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the complete cleaning pipeline."""
        logger.info(f"\n{'='*60}")
        logger.info(f"CLEANING PIPELINE — Starting with {len(df)} articles")
        logger.info(f"{'='*60}\n")

        df = self.filter_english(df)
        df = self.deduplicate(df)
        df = self.filter_length(df)
        df = self.filter_quality(df)
        df = self.normalize_text(df)
        df = self.filter_spam(df)
        df = self.validate_pairs(df)

        logger.info(f"\n{'='*60}")
        logger.info(f"CLEANING COMPLETE — {len(df)} articles remaining")
        logger.info(f"{'='*60}\n")

        return df

    def get_stats_report(self) -> pd.DataFrame:
        """Return a DataFrame summarizing each cleaning step."""
        return pd.DataFrame(self.step_stats)


def load_raw_articles(input_path: str) -> pd.DataFrame:
    """Load raw articles from JSON into a DataFrame."""
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    # Ensure required columns exist
    required = ["article_text", "summary", "title"]
    for col in required:
        if col not in df.columns:
            if col == "summary" and "rss_summary" in df.columns:
                df["summary"] = df["rss_summary"]
            else:
                df[col] = ""

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Data Cleaning Pipeline")
    parser.add_argument("--input", required=True, help="Path to raw articles JSON")
    parser.add_argument("--output", default="data/processed/cleaned_articles.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    df = load_raw_articles(args.input)
    pipeline = DataCleaningPipeline()
    df_clean = pipeline.run(df)

    # Save cleaned data
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_path, index=False)

    # Print cleaning report
    report = pipeline.get_stats_report()
    print("\nCleaning Pipeline Report:")
    print(report.to_string(index=False))
    print(f"\nSaved {len(df_clean)} cleaned articles to {output_path}")
