"""
Fine-tune DeBERTa-v3-large locally on Apple Silicon (M2) for binary
law-enforcement nonprofit classification.

Reads:  data/interim/filter_prompts/filter_prompts_train.csv
        data/interim/filter_prompts/filter_prompts_val.csv
        data/interim/filter_prompts/filter_prompts_test.csv

Writes: models/deberta-v3-large-finetuned/

Usage:
    python police_nonprofit_pipeline/modeling/finetune_filter_deberta.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJ_ROOT))

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from loguru import logger
from sklearn.metrics import classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR, MODELS_DIR

# ── Paths ─────────────────────────────────────────────────────────────────────

_FP        = INTERIM_DATA_DIR / "filter_prompts"
TRAIN_PATH = _FP / "filter_prompts_train.csv"
VAL_PATH   = _FP / "filter_prompts_val.csv"
TEST_PATH  = _FP / "filter_prompts_test.csv"
MODEL_DIR  = MODELS_DIR / "deberta-v3-large-finetuned"

# ── Config ────────────────────────────────────────────────────────────────────

BASE_MODEL = "microsoft/deberta-v3-large"
HF_REPO    = "police-nonprofit-filter-deberta-v3-large"

MAX_LENGTH   = 512
BATCH_SIZE   = 1
GRAD_ACCUM   = 32      # effective batch = 32
LR           = 2e-5
NUM_EPOCHS   = 5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
SEED         = 42


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    set_seed(SEED)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    logger.info("Loading data ...")
    train_df = pd.read_csv(TRAIN_PATH)
    val_df   = pd.read_csv(VAL_PATH)
    test_df  = pd.read_csv(TEST_PATH)

    # Class weights to handle imbalance (~86% positive)
    n_neg = (train_df["label"] == 0).sum()
    n_pos = (train_df["label"] == 1).sum()
    pos_weight = n_neg / n_pos
    logger.info(f"Class balance — neg: {n_neg}, pos: {n_pos}, pos_weight: {pos_weight:.3f}")

    logger.info(f"Loading tokenizer and model from {BASE_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def tokenize(batch):
        return tokenizer(batch["prompt"], truncation=True, max_length=MAX_LENGTH)

    def to_dataset(df: pd.DataFrame) -> Dataset:
        ds = Dataset.from_dict({"prompt": df["prompt"].tolist(), "label": df["label"].tolist()})
        return ds.map(tokenize, batched=True, remove_columns=["prompt"])

    train_ds = to_dataset(train_df)
    val_ds   = to_dataset(val_df)
    test_ds  = to_dataset(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )

    class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float).to(device)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits, labels, weight=class_weights
            )
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"f1": f1_score(labels, preds, average="binary")}

    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR),
        hub_model_id=HF_REPO,
        push_to_hub=True,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=False,        # not supported on MPS
        bf16=False,        # not supported on MPS
        use_mps_device=device.type == "mps",
        seed=SEED,
        logging_steps=20,
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training ...")
    trainer.train()

    # Test set evaluation
    test_results = trainer.predict(test_ds)
    preds = np.argmax(test_results.predictions, axis=-1)
    logger.info("\n── Test set results ──")
    print(classification_report(test_df["label"].tolist(), preds, target_names=["not_police", "police"]))

    # Save and push
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    logger.success(f"Model saved to {MODEL_DIR}")

    import time
    for attempt in range(1, 6):
        try:
            trainer.push_to_hub(commit_message="Add finetuned DeBERTa-v3-large for law enforcement nonprofit classification")
            logger.success(f"Model pushed to Hugging Face: {HF_REPO}")
            break
        except Exception as e:
            if attempt == 5:
                raise
            wait = 30 * attempt
            logger.warning(f"push_to_hub attempt {attempt} failed ({e}), retrying in {wait}s ...")
            time.sleep(wait)


if __name__ == "__main__":
    main()
