"""
End-to-end pipeline runner: RSS data → parse articles → clean → build dataset → train.
Designed to run non-interactively on CPU with t5-small.
"""

import os
import sys
import json
import glob
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(__file__))


def main():
    # ── Step 1: Find latest RSS data ──
    logger.info("=" * 60)
    logger.info("STEP 1: Loading RSS data")
    logger.info("=" * 60)

    rss_files = sorted(glob.glob("data/raw/rss_raw_*.json"))
    if not rss_files:
        logger.error("No RSS data found. Run: python scraping/pipeline.py --skip-full-parse")
        return
    
    latest_rss = rss_files[-1]
    with open(latest_rss, "r", encoding="utf-8") as f:
        rss_articles = json.load(f)
    logger.info(f"Loaded {len(rss_articles)} RSS entries from {latest_rss}")

    # ── Step 2: Parse full articles ──
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Parsing full articles via newspaper3k")
    logger.info("=" * 60)

    from scraping.article_parser import parse_articles_from_rss
    
    # Limit to speed things up — parse max 200 articles
    max_parse = min(200, len(rss_articles))
    parsed = parse_articles_from_rss(rss_articles[:max_parse], max_articles=max_parse)
    logger.info(f"Successfully parsed {len(parsed)} articles")

    if len(parsed) < 5:
        logger.error("Too few articles parsed. Cannot proceed with training.")
        return

    # Save parsed articles
    parsed_path = "data/raw/parsed_articles.json"
    with open(parsed_path, "w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved parsed articles to {parsed_path}")

    # ── Step 3: Clean data ──
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Cleaning data")
    logger.info("=" * 60)

    import pandas as pd
    from data.cleaning import DataCleaningPipeline, load_raw_articles

    df = load_raw_articles(parsed_path)
    logger.info(f"Loaded {len(df)} articles for cleaning")

    pipeline = DataCleaningPipeline()
    
    # Relax some filters since we have limited data
    # Override length filter to be more lenient
    df_clean = pipeline.filter_english(df)
    df_clean = pipeline.deduplicate(df_clean)
    
    # Relaxed length filtering for small datasets
    before = len(df_clean)
    if "word_count" not in df_clean.columns:
        from utils import word_count
        df_clean["word_count"] = df_clean["article_text"].apply(word_count)
    if "summary_word_count" not in df_clean.columns:
        from utils import word_count
        df_clean["summary_word_count"] = df_clean["summary"].apply(word_count)
    
    mask = (
        (df_clean["word_count"] >= 50) & (df_clean["word_count"] <= 5000) &
        (df_clean["summary_word_count"] >= 10) & (df_clean["summary_word_count"] <= 500)
    )
    df_clean = df_clean[mask].reset_index(drop=True)
    pipeline._log_step("Relaxed Length Filter", before, len(df_clean))
    
    df_clean = pipeline.normalize_text(df_clean)
    df_clean = pipeline.filter_spam(df_clean)
    
    # Add compression ratio
    from utils import compression_ratio
    df_clean["compression_ratio"] = df_clean.apply(
        lambda r: compression_ratio(r["article_text"], r["summary"]), axis=1
    )

    logger.info(f"Cleaning complete: {len(df_clean)} articles remaining")

    if len(df_clean) < 5:
        logger.error("Too few articles after cleaning. Cannot proceed.")
        return

    # Save cleaned data
    clean_path = "data/processed/cleaned_articles.csv"
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(clean_path, index=False)
    logger.info(f"Saved cleaned data to {clean_path}")

    # Print cleaning report
    report = pipeline.get_stats_report()
    print("\nCleaning Pipeline Report:")
    print(report.to_string(index=False))

    # ── Step 4: Build HuggingFace dataset ──
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: Building HuggingFace dataset")
    logger.info("=" * 60)

    from data.dataset_builder import build_dataset

    # Adjust splits for small datasets
    n = len(df_clean)
    if n < 20:
        # Very small: 60/20/20
        train_r, val_r, test_r = 0.6, 0.2, 0.2
    else:
        train_r, val_r, test_r = 0.8, 0.1, 0.1

    dataset = build_dataset(
        input_path=clean_path,
        output_dir="data/processed/news_summarization_dataset",
        train_ratio=train_r,
        val_ratio=val_r,
        test_ratio=test_r,
    )

    # ── Step 5: Train model ──
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: Training t5-small with LoRA")
    logger.info("=" * 60)

    from models.t5_finetuning.train import train

    results = train(
        config_path="models/t5_finetuning/config.yaml",
        dataset_path="data/processed/news_summarization_dataset",
    )

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE!")
    logger.info("=" * 60)
    if results:
        for k, v in results.items():
            logger.info(f"  {k}: {v}")


if __name__ == "__main__":
    main()
