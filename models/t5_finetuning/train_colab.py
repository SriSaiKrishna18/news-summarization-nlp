"""
Google Colab / Kaggle GPU Training Script for News Summarization.

Run this in Colab with a T4 GPU for ~30 minute training (vs 10+ hours on CPU).

Usage:
  1. Upload this file to Google Colab
  2. Select Runtime > Change runtime type > T4 GPU
  3. Run all cells
  4. Download the trained model from 'merged_model/' folder

Or run locally with a GPU:
  python models/t5_finetuning/train_colab.py
"""

import os
import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def install_deps():
    """Install required packages (for Colab)."""
    os.system("pip install -q transformers datasets peft torch accelerate sentencepiece")
    logger.info("Dependencies installed")


def train(
    train_size: int = 3000,
    val_size: int = 500,
    num_epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 3e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    output_dir: str = "checkpoints",
    merged_output: str = "merged_model",
):
    """Full training pipeline: load data, fine-tune, merge, save."""
    import torch
    from datasets import load_dataset
    from transformers import (
        AutoTokenizer, AutoModelForSeq2SeqLM,
        Seq2SeqTrainingArguments, Seq2SeqTrainer,
        DataCollatorForSeq2Seq,
    )
    from peft import LoraConfig, get_peft_model, TaskType

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    if device == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # ── 1. Load CNN/DailyMail ──
    logger.info(f"Loading CNN/DailyMail (train={train_size}, val={val_size})...")
    dataset = load_dataset("cnn_dailymail", "3.0.0")
    train_ds = dataset["train"].shuffle(seed=42).select(range(train_size))
    val_ds = dataset["validation"].shuffle(seed=42).select(range(val_size))

    # ── 2. Load model + tokenizer ──
    model_name = "t5-small"
    logger.info(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # ── 3. Apply LoRA ──
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q", "v"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable:,} / {total:,} ({trainable/total:.2%})")

    # ── 4. Tokenize ──
    def tokenize(examples):
        inputs = tokenizer(
            ["summarize: " + a for a in examples["article"]],
            max_length=512, truncation=True, padding="max_length",
        )
        targets = tokenizer(
            text_target=examples["highlights"],
            max_length=150, truncation=True, padding="max_length",
        )
        inputs["labels"] = [
            [(t if t != tokenizer.pad_token_id else -100) for t in label]
            for label in targets["input_ids"]
        ]
        return inputs

    logger.info("Tokenizing...")
    train_tok = train_ds.map(tokenize, batched=True, remove_columns=train_ds.column_names,
                              desc="Tokenizing train")
    val_tok = val_ds.map(tokenize, batched=True, remove_columns=val_ds.column_names,
                          desc="Tokenizing val")

    # ── 5. Training ──
    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=2,
        learning_rate=learning_rate,
        warmup_steps=50,
        weight_decay=0.01,
        label_smoothing_factor=0.1,
        fp16=(device == "cuda"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=2 if device == "cuda" else 0,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    logger.info(f"Starting training: {num_epochs} epochs, batch={batch_size}...")
    trainer.train()

    # ── 6. Merge LoRA weights and save ──
    logger.info("Merging LoRA weights into base model...")
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_output)
    tokenizer.save_pretrained(merged_output)
    logger.info(f"Merged model saved to {merged_output}/")

    # ── 7. Quick test ──
    logger.info("Testing with sample article...")
    test_text = (
        "summarize: Apple has reported record quarterly revenue of 119 billion "
        "dollars driven by strong iPhone sales. CEO Tim Cook said the company "
        "saw double digit growth in emerging markets. Services revenue hit "
        "23 billion. Mac sales declined 5 percent year over year."
    )
    inputs = tokenizer(test_text, return_tensors="pt", max_length=512, truncation=True)
    if device == "cuda":
        merged = merged.to("cuda")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        outputs = merged.generate(**inputs, max_new_tokens=100, num_beams=4,
                                    no_repeat_ngram_size=3, early_stopping=True)
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    logger.info(f"Test summary: {summary}")

    # ── 8. Print model size ──
    size_mb = sum(os.path.getsize(os.path.join(merged_output, f))
                   for f in os.listdir(merged_output)) / 1e6
    logger.info(f"Model size: {size_mb:.1f} MB")
    logger.info("DONE! Download the merged_model/ folder and copy it to models/checkpoints/merged_model/")

    return merged, tokenizer


if __name__ == "__main__":
    # Check if running in Colab
    try:
        import google.colab
        install_deps()
    except ImportError:
        pass

    train()
