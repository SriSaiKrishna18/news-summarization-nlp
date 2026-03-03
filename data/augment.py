"""
Data Augmentation — Pull CNN/DailyMail from HuggingFace and merge with
our scraped data to build a properly-sized training dataset.

CNN/DailyMail is the gold-standard dataset for news summarization:
  - 300K+ article-summary pairs
  - High-quality human-written highlights
  - Same domain as our scraped data

We sample a manageable subset (3K train, 500 val, 500 test) to keep
CPU training feasible while giving the model enough signal to learn.
"""

import os
import sys
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_cnn_dailymail(
    train_size: int = 3000,
    val_size: int = 500,
    test_size: int = 500,
    seed: int = 42,
) -> dict:
    """
    Load CNN/DailyMail from HuggingFace and sample a subset.

    Returns:
        dict with 'train', 'validation', 'test' DataFrames
    """
    from datasets import load_dataset

    logger.info("Loading CNN/DailyMail from HuggingFace (streaming to save disk)...")
    dataset = load_dataset("cnn_dailymail", "3.0.0")

    splits = {}
    for split_name, size in [("train", train_size), ("validation", val_size), ("test", test_size)]:
        ds = dataset[split_name].shuffle(seed=seed).select(range(min(size, len(dataset[split_name]))))
        df = pd.DataFrame({
            "article_text": ds["article"],
            "summary": ds["highlights"],
            "title": ["" for _ in range(len(ds))],  # CNN/DM doesn't have titles
            "source": ["cnn_dailymail" for _ in range(len(ds))],
            "category": ["general" for _ in range(len(ds))],
        })
        # Compute word counts
        df["word_count"] = df["article_text"].apply(lambda x: len(x.split()))
        df["summary_word_count"] = df["summary"].apply(lambda x: len(x.split()))
        df["compression_ratio"] = df["summary_word_count"] / df["word_count"].clip(lower=1)

        splits[split_name] = df
        logger.info(f"  {split_name}: {len(df)} examples (avg article {df['word_count'].mean():.0f} words)")

    return splits


def load_scraped_data(csv_path: str = "data/processed/cleaned_articles.csv") -> pd.DataFrame:
    """Load our scraped and cleaned data."""
    if not os.path.exists(csv_path):
        logger.warning(f"Scraped data not found at {csv_path}")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} scraped articles from {csv_path}")

    # Ensure consistent columns
    required = ["article_text", "summary"]
    for col in required:
        if col not in df.columns:
            logger.warning(f"Missing column '{col}' in scraped data")
            return pd.DataFrame()

    if "word_count" not in df.columns:
        df["word_count"] = df["article_text"].apply(lambda x: len(str(x).split()))
    if "summary_word_count" not in df.columns:
        df["summary_word_count"] = df["summary"].apply(lambda x: len(str(x).split()))
    if "compression_ratio" not in df.columns:
        df["compression_ratio"] = df["summary_word_count"] / df["word_count"].clip(lower=1)
    if "source" not in df.columns:
        df["source"] = "scraped"
    if "category" not in df.columns:
        df["category"] = "general"
    if "title" not in df.columns:
        df["title"] = ""

    return df


def build_augmented_dataset(
    train_size: int = 3000,
    val_size: int = 500,
    test_size: int = 500,
    output_dir: str = "data/processed/augmented_dataset",
    seed: int = 42,
):
    """
    Build augmented dataset by merging CNN/DailyMail + scraped data.

    Saves as HuggingFace DatasetDict for direct use in training.
    """
    from datasets import Dataset, DatasetDict

    # 1. Load CNN/DailyMail
    cnn_splits = load_cnn_dailymail(train_size, val_size, test_size, seed)

    # 2. Load scraped data and merge into training set
    scraped_df = load_scraped_data()
    if len(scraped_df) > 0:
        logger.info(f"Merging {len(scraped_df)} scraped articles into training set")
        # Add scraped data to training split only
        cnn_splits["train"] = pd.concat(
            [cnn_splits["train"], scraped_df], ignore_index=True
        ).sample(frac=1, random_state=seed).reset_index(drop=True)

    # 3. Add T5-style formatted columns
    for split_name, df in cnn_splits.items():
        df["input_text"] = "summarize: " + df["article_text"].astype(str)
        df["target_text"] = df["summary"].astype(str)

    # 4. Build HuggingFace DatasetDict
    dataset_dict = DatasetDict({
        split: Dataset.from_pandas(df, preserve_index=False)
        for split, df in cnn_splits.items()
    })

    logger.info("\nAugmented dataset:")
    for split, ds in dataset_dict.items():
        logger.info(f"  {split:12s}: {len(ds):,} examples")

    # 5. Save to disk
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    dataset_dict.save_to_disk(str(output_path))
    logger.info(f"\nSaved to {output_path}")

    # 6. Print sample
    sample = dataset_dict["train"][0]
    logger.info(f"\nSample:")
    logger.info(f"  Input: {sample['input_text'][:150]}...")
    logger.info(f"  Target: {sample['target_text'][:150]}...")

    return dataset_dict


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build augmented training dataset")
    parser.add_argument("--train-size", type=int, default=3000,
                        help="CNN/DailyMail training samples (default: 3000)")
    parser.add_argument("--val-size", type=int, default=500,
                        help="Validation samples (default: 500)")
    parser.add_argument("--test-size", type=int, default=500,
                        help="Test samples (default: 500)")
    parser.add_argument("--output", default="data/processed/augmented_dataset")
    args = parser.parse_args()

    build_augmented_dataset(
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        output_dir=args.output,
    )
