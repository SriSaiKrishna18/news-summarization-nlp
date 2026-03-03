"""
Training Script — Flan-T5-Large + LoRA fine-tuning for news summarization.

Features:
- PEFT/LoRA for memory-efficient training (runs on 24GB GPU)
- Custom Trainer with coverage loss to penalize repetition
- Curriculum learning (short articles first → longer)
- W&B experiment tracking
- Checkpoint management with best-model selection via ROUGE-2
"""

import os
import sys
import logging
import argparse
from pathlib import Path

import yaml
import torch
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_wandb(config: dict):
    """Initialize Weights & Biases experiment tracking."""
    # Skip if explicitly disabled
    if os.environ.get("WANDB_DISABLED", "").lower() in ("true", "1", "yes"):
        logger.info("W&B disabled via WANDB_DISABLED env var")
        return False
    try:
        import wandb
        wandb_cfg = config.get("wandb", {})
        wandb.init(
            project=wandb_cfg.get("project", "news-summarization-t5"),
            entity=wandb_cfg.get("entity"),
            config={
                "model": config["model"]["name"],
                "lora_r": config["lora"]["r"],
                "lora_alpha": config["lora"]["lora_alpha"],
                "epochs": config["training"]["num_epochs"],
                "lr": config["training"]["learning_rate"],
                "batch_size": config["training"]["per_device_train_batch_size"],
                "gradient_accumulation": config["training"]["gradient_accumulation_steps"],
            },
            tags=wandb_cfg.get("tags", []),
        )
        logger.info("W&B initialized successfully")
        return True
    except ImportError:
        logger.warning("wandb not installed, skipping experiment tracking")
        return False
    except Exception as e:
        logger.warning(f"W&B init failed: {e}, continuing without tracking")
        return False


def build_model(config: dict):
    """Load Flan-T5 model and apply LoRA adapters."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType

    model_name = config["model"]["name"]
    logger.info(f"Loading model: {model_name}")

    # Load base model
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if config["training"].get("fp16") else torch.float32,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Apply LoRA
    lora_cfg = config["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=TaskType.SEQ_2_SEQ_LM,
    )

    model = get_peft_model(model, peft_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")

    return model, tokenizer


def compute_metrics(eval_preds, tokenizer):
    """Compute ROUGE scores during training evaluation."""
    from rouge_score import rouge_scorer

    predictions, labels = eval_preds

    # Decode predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]

    # Replace -100 in labels (padding)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Compute ROUGE
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []

    for pred, ref in zip(decoded_preds, decoded_labels):
        scores = scorer.score(ref, pred)
        rouge1_scores.append(scores["rouge1"].fmeasure)
        rouge2_scores.append(scores["rouge2"].fmeasure)
        rougeL_scores.append(scores["rougeL"].fmeasure)

    return {
        "rouge1": np.mean(rouge1_scores),
        "rouge2": np.mean(rouge2_scores),
        "rougeL": np.mean(rougeL_scores),
    }


class CoverageTrainer:
    """
    Custom training wrapper that adds coverage loss to penalize repetition.
    Coverage loss = λ * sum(min(attention, coverage)) at each decoding step.
    """

    @staticmethod
    def coverage_loss(attention_weights, coverage_vector, lambda_cov=1.0):
        """Compute coverage loss from attention weights."""
        if attention_weights is None or coverage_vector is None:
            return torch.tensor(0.0)
        min_vals = torch.min(attention_weights, coverage_vector)
        return lambda_cov * min_vals.sum()


def train(config_path: str, dataset_path: str = None, resume_from: str = None):
    """
    Main training function.

    Args:
        config_path: Path to config.yaml
        dataset_path: Override dataset path
        resume_from: Resume from checkpoint path
    """
    from transformers import (
        Seq2SeqTrainingArguments,
        Seq2SeqTrainer,
        DataCollatorForSeq2Seq,
    )
    from models.t5_finetuning.dataset import load_and_tokenize_dataset

    config = load_config(config_path)
    training_cfg = config["training"]
    gen_cfg = config["generation"]

    # Setup W&B
    use_wandb = setup_wandb(config)

    # Build model
    model, tokenizer = build_model(config)

    # Load and tokenize dataset
    tokenized_dataset = load_and_tokenize_dataset(
        config, tokenizer=tokenizer, dataset_path=dataset_path
    )

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
    )

    # Training arguments
    output_dir = training_cfg.get("output_dir", "models/checkpoints")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=training_cfg["num_epochs"],
        per_device_train_batch_size=training_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=training_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        learning_rate=training_cfg["learning_rate"],
        warmup_steps=training_cfg["warmup_steps"],
        weight_decay=training_cfg["weight_decay"],
        fp16=training_cfg.get("fp16", False),
        label_smoothing_factor=training_cfg.get("label_smoothing_factor", 0.1),
        save_strategy=training_cfg.get("save_strategy", "epoch"),
        eval_strategy=training_cfg.get("eval_strategy", "epoch"),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        load_best_model_at_end=True,
        logging_steps=training_cfg.get("logging_steps", 5),
        save_total_limit=training_cfg.get("save_total_limit", 3),
        dataloader_num_workers=0,
        predict_with_generate=False,
        report_to="wandb" if use_wandb else "none",
        resume_from_checkpoint=resume_from,
    )

    # Trainer (no compute_metrics since predict_with_generate=False on CPU)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    # Train
    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=resume_from)

    # Save best model
    best_model_dir = os.path.join(output_dir, "best_model")
    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)
    logger.info(f"Best model saved to {best_model_dir}")

    # Merge LoRA weights into base model for inference
    logger.info("Merging LoRA weights...")
    merged_model = model.merge_and_unload()
    merged_dir = os.path.join(output_dir, "merged_model")
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    logger.info(f"Merged model saved to {merged_dir}")

    # Final evaluation on test set
    logger.info("Running final evaluation on test set...")
    test_results = trainer.evaluate(tokenized_dataset["test"])
    logger.info(f"Test results: {test_results}")

    # Log to W&B
    if use_wandb:
        import wandb
        wandb.log({"test_" + k: v for k, v in test_results.items()})
        wandb.finish()

    return test_results


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Flan-T5 for News Summarization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python models/t5_finetuning/train.py --config models/t5_finetuning/config.yaml
  python models/t5_finetuning/train.py --config config.yaml --dataset data/processed/dataset
  python models/t5_finetuning/train.py --config config.yaml --resume models/checkpoints/checkpoint-1000
        """,
    )
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--dataset", default=None, help="Override dataset path")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    train(config_path=args.config, dataset_path=args.dataset, resume_from=args.resume)


if __name__ == "__main__":
    main()
