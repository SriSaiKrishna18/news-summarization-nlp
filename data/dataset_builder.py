"""
Dataset Builder — Converts cleaned CSV/DataFrame into HuggingFace DatasetDict
with T5-style 'summarize:' prefix formatting and train/val/test splits.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_dataset(
    input_path: str,
    output_dir: str = "data/processed/news_summarization_dataset",
    train_ratio: float = 0.857,
    val_ratio: float = 0.071,
    test_ratio: float = 0.071,
    seed: int = 42,
    push_to_hub: bool = False,
    hub_name: Optional[str] = None,
):
    """
    Build a HuggingFace DatasetDict from cleaned articles CSV.

    Args:
        input_path: Path to cleaned_articles.csv
        output_dir: Where to save the HuggingFace dataset
        train_ratio: Training split ratio
        val_ratio: Validation split ratio
        test_ratio: Test split ratio
        seed: Random seed for reproducibility
        push_to_hub: Whether to push to HuggingFace Hub
        hub_name: Hub dataset name (e.g., 'username/news-summarization-custom')
    """
    from datasets import Dataset, DatasetDict

    # Load cleaned data
    logger.info(f"Loading cleaned data from {input_path}")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} articles")

    # Select and rename columns for the model
    columns_to_keep = [
        "article_text", "summary", "title", "source", "category",
        "word_count", "summary_word_count", "compression_ratio",
    ]
    available = [c for c in columns_to_keep if c in df.columns]
    df = df[available].copy()

    # Add T5-style prefix
    df["input_text"] = "summarize: " + df["article_text"]
    df["target_text"] = df["summary"]

    logger.info(f"Dataset size: {len(df)}")
    logger.info(f"Columns: {list(df.columns)}")

    # Convert to HuggingFace Dataset
    full_dataset = Dataset.from_pandas(df, preserve_index=False)

    # Split into train/val/test
    # First split: train+val vs test
    train_val_test = full_dataset.train_test_split(
        test_size=test_ratio, seed=seed
    )
    # Second split: train vs val
    val_relative = val_ratio / (train_ratio + val_ratio)
    train_val = train_val_test["train"].train_test_split(
        test_size=val_relative, seed=seed
    )

    dataset_dict = DatasetDict({
        "train": train_val["train"],
        "validation": train_val["test"],
        "test": train_val_test["test"],
    })

    logger.info(f"\nDataset splits:")
    for split, ds in dataset_dict.items():
        logger.info(f"  {split:12s}: {len(ds):,} examples")

    # Save to disk
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    dataset_dict.save_to_disk(str(output_path))
    logger.info(f"\nSaved dataset to {output_path}")

    # Optionally push to HuggingFace Hub
    if push_to_hub and hub_name:
        logger.info(f"Pushing to HuggingFace Hub: {hub_name}")
        dataset_dict.push_to_hub(hub_name, private=True)
        logger.info("Push complete!")

    # Print sample
    logger.info(f"\nSample from training set:")
    sample = dataset_dict["train"][0]
    logger.info(f"  Input (first 200 chars): {sample['input_text'][:200]}...")
    logger.info(f"  Target: {sample['target_text'][:200]}...")

    return dataset_dict


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build HuggingFace Dataset")
    parser.add_argument("--input", required=True,
                        help="Path to cleaned_articles.csv")
    parser.add_argument("--output", default="data/processed/news_summarization_dataset",
                        help="Output directory for HuggingFace dataset")
    parser.add_argument("--push-to-hub", action="store_true",
                        help="Push dataset to HuggingFace Hub")
    parser.add_argument("--hub-name", type=str, default=None,
                        help="HuggingFace Hub dataset name")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_dataset(
        input_path=args.input,
        output_dir=args.output,
        push_to_hub=args.push_to_hub,
        hub_name=args.hub_name,
        seed=args.seed,
    )
