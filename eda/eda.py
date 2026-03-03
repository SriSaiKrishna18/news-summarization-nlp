"""
Exploratory Data Analysis — Generates all required EDA plots and statistics.

Produces:
- Word count distributions (articles vs summaries)
- Compression ratio distribution by source/category
- Summary length vs article length scatter
- Source and category distribution
- Word clouds
- Novelty analysis (novel n-grams ratio)
- Readability scores (Flesch-Kincaid)
- Baseline ROUGE scores (Lead-3 extractive)

All figures saved to data/eda/ directory.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import novel_ngrams_ratio, extract_first_n_sentences, word_count


def run_eda(
    input_path: str,
    output_dir: str = "data/eda",
    sample_size: Optional[int] = None,
):
    """
    Run full EDA on cleaned dataset and save plots.

    Args:
        input_path: Path to cleaned_articles.csv
        output_dir: Directory to save plots and reports
        sample_size: Optional sample size for expensive operations
    """
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", palette="husl")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info(f"Loading data from {input_path}")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} articles")

    # Ensure we have word counts
    if "word_count" not in df.columns:
        df["word_count"] = df["article_text"].apply(word_count)
    if "summary_word_count" not in df.columns:
        df["summary_word_count"] = df["summary"].apply(word_count)
    if "compression_ratio" not in df.columns:
        df["compression_ratio"] = df["summary_word_count"] / df["word_count"]

    stats = {}

    # ── 1. Dataset Statistics Table ──
    logger.info("Computing dataset statistics...")
    stats["total_articles"] = len(df)
    stats["avg_article_words"] = round(df["word_count"].mean(), 1)
    stats["avg_summary_words"] = round(df["summary_word_count"].mean(), 1)
    stats["median_article_words"] = round(df["word_count"].median(), 1)
    stats["median_summary_words"] = round(df["summary_word_count"].median(), 1)
    stats["avg_compression_ratio"] = round(df["compression_ratio"].mean(), 4)
    stats["num_sources"] = df["source"].nunique() if "source" in df.columns else 0
    stats["num_categories"] = df["category"].nunique() if "category" in df.columns else 0

    with open(out / "dataset_statistics.json", "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"  Stats saved → {out / 'dataset_statistics.json'}")

    # ── 2. Word Count Distributions ──
    logger.info("Plotting word count distributions...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(df["word_count"], bins=80, color="#4C72B0", edgecolor="white", alpha=0.85)
    axes[0].set_title("Article Word Count Distribution", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")
    axes[0].axvline(df["word_count"].median(), color="red", linestyle="--", label=f'Median: {df["word_count"].median():.0f}')
    axes[0].legend()

    axes[1].hist(df["summary_word_count"], bins=60, color="#55A868", edgecolor="white", alpha=0.85)
    axes[1].set_title("Summary Word Count Distribution", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Word Count")
    axes[1].set_ylabel("Frequency")
    axes[1].axvline(df["summary_word_count"].median(), color="red", linestyle="--", label=f'Median: {df["summary_word_count"].median():.0f}')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out / "word_count_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── 3. Compression Ratio Distribution ──
    logger.info("Plotting compression ratios...")
    fig, ax = plt.subplots(figsize=(10, 5))
    if "source" in df.columns and df["source"].nunique() > 1:
        for src in df["source"].unique()[:10]:  # Top 10 sources
            subset = df[df["source"] == src]
            ax.hist(subset["compression_ratio"], bins=40, alpha=0.5, label=src)
        ax.legend(fontsize=8)
    else:
        ax.hist(df["compression_ratio"], bins=60, color="#C44E52", edgecolor="white", alpha=0.85)
    ax.set_title("Compression Ratio Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Compression Ratio (summary_words / article_words)")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(out / "compression_ratio.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── 4. Summary vs Article Length Scatter ──
    logger.info("Plotting length scatter...")
    fig, ax = plt.subplots(figsize=(10, 7))
    sample = df.sample(min(5000, len(df)), random_state=42)
    scatter = ax.scatter(
        sample["word_count"], sample["summary_word_count"],
        alpha=0.3, s=8, c=sample["compression_ratio"],
        cmap="RdYlGn_r", edgecolors="none"
    )
    plt.colorbar(scatter, label="Compression Ratio")
    ax.set_title("Summary Length vs Article Length", fontsize=13, fontweight="bold")
    ax.set_xlabel("Article Word Count")
    ax.set_ylabel("Summary Word Count")
    plt.tight_layout()
    plt.savefig(out / "length_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── 5. Source & Category Distribution ──
    if "source" in df.columns:
        logger.info("Plotting source/category distributions...")
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        source_counts = df["source"].value_counts()
        axes[0].barh(source_counts.index, source_counts.values, color=sns.color_palette("husl", len(source_counts)))
        axes[0].set_title("Articles by Source", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Count")

        if "category" in df.columns:
            cat_counts = df["category"].value_counts()
            axes[1].pie(cat_counts.values, labels=cat_counts.index, autopct='%1.1f%%',
                        colors=sns.color_palette("husl", len(cat_counts)))
            axes[1].set_title("Articles by Category", fontsize=13, fontweight="bold")

        plt.tight_layout()
        plt.savefig(out / "source_category_distribution.png", dpi=150, bbox_inches="tight")
        plt.close()

    # ── 6. Word Clouds ──
    logger.info("Generating word clouds...")
    try:
        from wordcloud import WordCloud

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))

        # Article word cloud
        article_text = " ".join(df["article_text"].sample(min(5000, len(df)), random_state=42))
        wc_article = WordCloud(width=800, height=400, background_color="white",
                               colormap="viridis", max_words=150).generate(article_text)
        axes[0].imshow(wc_article, interpolation="bilinear")
        axes[0].set_title("Articles — Top Terms", fontsize=13, fontweight="bold")
        axes[0].axis("off")

        # Summary word cloud
        summary_text = " ".join(df["summary"].sample(min(5000, len(df)), random_state=42))
        wc_summary = WordCloud(width=800, height=400, background_color="white",
                               colormap="plasma", max_words=150).generate(summary_text)
        axes[1].imshow(wc_summary, interpolation="bilinear")
        axes[1].set_title("Summaries — Top Terms", fontsize=13, fontweight="bold")
        axes[1].axis("off")

        plt.tight_layout()
        plt.savefig(out / "word_clouds.png", dpi=150, bbox_inches="tight")
        plt.close()
    except ImportError:
        logger.warning("wordcloud not installed, skipping")

    # ── 7. Novelty Analysis (Abstractiveness) ──
    logger.info("Computing novelty analysis (novel n-grams)...")
    n_sample = sample_size or min(3000, len(df))
    sample_df = df.sample(n_sample, random_state=42)

    novel_1 = sample_df.apply(
        lambda r: novel_ngrams_ratio(str(r["article_text"]), str(r["summary"]), n=1), axis=1
    )
    novel_2 = sample_df.apply(
        lambda r: novel_ngrams_ratio(str(r["article_text"]), str(r["summary"]), n=2), axis=1
    )
    novel_3 = sample_df.apply(
        lambda r: novel_ngrams_ratio(str(r["article_text"]), str(r["summary"]), n=3), axis=1
    )

    stats["novel_unigram_ratio"] = round(novel_1.mean(), 4)
    stats["novel_bigram_ratio"] = round(novel_2.mean(), 4)
    stats["novel_trigram_ratio"] = round(novel_3.mean(), 4)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(novel_1, bins=50, alpha=0.6, label=f"Unigrams (mean={novel_1.mean():.3f})")
    ax.hist(novel_2, bins=50, alpha=0.6, label=f"Bigrams (mean={novel_2.mean():.3f})")
    ax.hist(novel_3, bins=50, alpha=0.6, label=f"Trigrams (mean={novel_3.mean():.3f})")
    ax.set_title("Novel N-gram Ratio (Abstractiveness)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Novel N-gram Ratio")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.axvline(0.3, color="red", linestyle="--", alpha=0.5, label="Target threshold (0.3)")
    plt.tight_layout()
    plt.savefig(out / "novelty_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── 8. Readability Scores ──
    logger.info("Computing readability scores...")
    try:
        import textstat

        read_sample = df.sample(min(2000, len(df)), random_state=42)
        article_fk = read_sample["article_text"].apply(textstat.flesch_kincaid_grade)
        summary_fk = read_sample["summary"].apply(textstat.flesch_kincaid_grade)

        stats["avg_article_readability_fk"] = round(article_fk.mean(), 2)
        stats["avg_summary_readability_fk"] = round(summary_fk.mean(), 2)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(article_fk, bins=40, alpha=0.6, label=f"Articles (mean FK={article_fk.mean():.1f})")
        ax.hist(summary_fk, bins=40, alpha=0.6, label=f"Summaries (mean FK={summary_fk.mean():.1f})")
        ax.set_title("Readability Scores (Flesch-Kincaid Grade)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Grade Level")
        ax.set_ylabel("Frequency")
        ax.legend()
        plt.tight_layout()
        plt.savefig(out / "readability_scores.png", dpi=150, bbox_inches="tight")
        plt.close()
    except ImportError:
        logger.warning("textstat not installed, skipping readability analysis")

    # ── Save updated stats ──
    with open(out / "dataset_statistics.json", "w") as f:
        json.dump(stats, f, indent=2)

    logger.info(f"\n{'='*50}")
    logger.info("EDA COMPLETE")
    logger.info(f"{'='*50}")
    logger.info(f"All plots saved to: {out}")
    logger.info(f"Statistics: {out / 'dataset_statistics.json'}")
    for k, v in stats.items():
        logger.info(f"  {k}: {v}")

    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run EDA on cleaned dataset")
    parser.add_argument("--input", required=True, help="Path to cleaned_articles.csv")
    parser.add_argument("--output-dir", default="data/eda", help="Output directory for plots")
    parser.add_argument("--sample-size", type=int, default=None,
                        help="Sample size for expensive operations")
    args = parser.parse_args()

    run_eda(args.input, args.output_dir, args.sample_size)
