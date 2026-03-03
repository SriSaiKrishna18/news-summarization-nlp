"""
Dataset Loader — T5 tokenization with padding, label masking,
and curriculum learning support (sort by article length).
"""

import os
import sys
import logging
from typing import Optional, Dict, Any

import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "models/t5_finetuning/config.yaml") -> Dict:
    """Load training configuration from YAML."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def get_tokenizer(model_name: str):
    """Load the T5 tokenizer."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer


def tokenize_function(examples: Dict, tokenizer, max_input_length: int = 1024,
                      max_target_length: int = 150) -> Dict:
    """
    Tokenize article-summary pairs for T5.
    - Input: 'summarize: {article_text}'
    - Target: summary
    - Pad token IDs in labels are replaced with -100 (ignored in loss).
    """
    model_inputs = tokenizer(
        examples["input_text"],
        max_length=max_input_length,
        truncation=True,
        padding="max_length",
    )

    # Tokenize targets
    labels = tokenizer(
        text_target=examples["target_text"],
        max_length=max_target_length,
        truncation=True,
        padding="max_length",
    )

    # Replace padding token ID with -100 so it's ignored in loss computation
    label_ids = labels["input_ids"]
    model_inputs["labels"] = [
        [(token if token != tokenizer.pad_token_id else -100) for token in label]
        for label in label_ids
    ]

    return model_inputs


def load_and_tokenize_dataset(
    config: Dict,
    tokenizer=None,
    dataset_path: Optional[str] = None,
):
    """
    Load dataset from disk and apply tokenization.

    Args:
        config: Training configuration dict
        tokenizer: Pre-loaded tokenizer (or will be created)
        dataset_path: Override path to HuggingFace DatasetDict

    Returns:
        Tokenized DatasetDict
    """
    from datasets import load_from_disk, DatasetDict

    # Load tokenizer
    if tokenizer is None:
        tokenizer = get_tokenizer(config["model"]["name"])

    # Load dataset
    ds_path = dataset_path or config.get("dataset", {}).get("path", "data/processed/news_summarization_dataset")
    logger.info(f"Loading dataset from: {ds_path}")
    dataset = load_from_disk(ds_path)

    max_input = config["model"]["max_input_length"]
    max_target = config["model"]["max_target_length"]

    logger.info(f"Tokenizing with max_input={max_input}, max_target={max_target}")

    # Get column names from first available split
    first_split = list(dataset.keys())[0]
    cols_to_remove = dataset[first_split].column_names

    # Tokenize each split independently (columns may differ between splits)
    from datasets import DatasetDict
    tokenized_splits = {}
    for split_name, split_ds in dataset.items():
        split_cols = split_ds.column_names
        tokenized_splits[split_name] = split_ds.map(
            lambda examples: tokenize_function(
                examples, tokenizer, max_input, max_target
            ),
            batched=True,
            remove_columns=split_cols,
            desc=f"Tokenizing {split_name}",
        )
    tokenized = DatasetDict(tokenized_splits)

    # Apply curriculum learning if enabled
    curriculum_cfg = config.get("curriculum", {})
    if curriculum_cfg.get("enabled", False):
        logger.info("Curriculum learning enabled: sorting training data by input length")
        tokenized["train"] = sort_by_length(tokenized["train"])

    logger.info(f"Dataset ready:")
    for split, ds in tokenized.items():
        logger.info(f"  {split}: {len(ds)} examples")

    return tokenized


def sort_by_length(dataset):
    """
    Sort dataset by input sequence length (ascending) for curriculum learning.
    Shorter articles first → gradually increase difficulty.
    """
    # Compute non-padded length for each example
    def compute_length(example):
        example["input_length"] = sum(
            1 for t in example["input_ids"] if t != 0
        )
        return example

    dataset = dataset.map(compute_length, desc="Computing lengths")
    dataset = dataset.sort("input_length")
    dataset = dataset.remove_columns(["input_length"])

    return dataset


if __name__ == "__main__":
    config = load_config()
    tokenizer = get_tokenizer(config["model"]["name"])
    print(f"Tokenizer loaded: {config['model']['name']}")
    print(f"Vocab size: {tokenizer.vocab_size}")
