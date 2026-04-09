"""
Run inference on filter_prompts.csv using a fine-tuned DistilBERT classifier.

Reads:  data/interim/filter_prompts/filter_prompts.csv
Writes: data/processed/filter_prompts/filter_prompt_predictions.csv

The model is a DistilBERT sequence classifier fine-tuned for binary
law-enforcement nonprofit classification. Logits are passed through softmax to
produce a predicted label and a confidence score (prob of label 1).

Progress is checkpointed every CHECKPOINT_EVERY rows so the script can be
safely interrupted and resumed.

Usage:
    python police_nonprofit_pipeline/4-predict_police_nonprofit_filers.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import numpy as np
import pandas as pd
import torch
from loguru import logger
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR

# ── Paths ─────────────────────────────────────────────────────────────────────

INPUT_PATH      = INTERIM_DATA_DIR   / "filter_prompts" / "filter_prompts.csv"
OUTPUT_PATH     = PROCESSED_DATA_DIR / "filter_prompts" / "filter_prompt_predictions.csv"
CHECKPOINT_PATH = PROCESSED_DATA_DIR / "filter_prompts" / "filter_prompt_predictions_checkpoint.csv"

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_REPO       = "thedavidhackett/distilbert-base-uncased-police-nonprofit-classifier"
BATCH_SIZE       = 32
CHECKPOINT_EVERY = 500

PROMPT_HEADER = (
    "Return 1 if the nonprofit primarily supports, advocates for, or benefits "
    "law enforcement agencies/officers, aids crime prevention, or is sponsored "
    "by law enforcement. Return 0 otherwise."
)


# ── Inference ─────────────────────────────────────────────────────────────────

def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _predict_batch(
    prompts: list[str],
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> tuple[list[int], list[float]]:
    """Return (predicted_labels, prob_1_scores) for a batch of prompts."""
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits  # (batch, 2)

    probs = torch.softmax(logits.float().cpu(), dim=-1).numpy()
    prob_1 = probs[:, 1].tolist()
    preds  = np.argmax(probs, axis=-1).tolist()
    return preds, prob_1


# ── Main ──────────────────────────────────────────────────────────────────────

def predict(input_path: Path = INPUT_PATH, output_path: Path = OUTPUT_PATH) -> None:
    device = _get_device()
    logger.info(f"Using device: {device}")

    logger.info(f"Loading model {MODEL_REPO} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO)
    model.to(device)
    model.eval()

    logger.info(f"Reading {input_path} ...")
    df = pd.read_csv(input_path)
    logger.info(f"  {len(df):,} prompts loaded")

    # Resume from checkpoint if one exists
    done_ids: set[str] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if CHECKPOINT_PATH.exists():
        checkpoint = pd.read_csv(CHECKPOINT_PATH)
        done_ids = set(checkpoint["filter_prompt_id"])
        logger.info(f"  Resuming — {len(done_ids):,} rows already complete")

    remaining = df[~df["filter_prompt_id"].isin(done_ids)].reset_index(drop=True)
    logger.info(f"  {len(remaining):,} rows to process")

    results: list[dict] = []

    with tqdm(total=len(df), initial=len(done_ids), unit="row", desc="Predicting") as pbar:
        for start in range(0, len(remaining), BATCH_SIZE):
            batch = remaining.iloc[start : start + BATCH_SIZE]
            prompts = [f"{PROMPT_HEADER}\n{p}" for p in batch["prompt"]]

            preds, probs = _predict_batch(prompts, model, tokenizer, device)

            for i, row in enumerate(batch.itertuples(index=False)):
                results.append({
                    "filter_prompt_id": row.filter_prompt_id,
                    "prediction":       preds[i],
                    "prob_1":           round(probs[i], 4),
                })

            pbar.update(len(batch))

            processed = len(done_ids) + start + len(batch)
            if processed % CHECKPOINT_EVERY < BATCH_SIZE or start + BATCH_SIZE >= len(remaining):
                checkpoint_df = pd.concat(
                    [pd.read_csv(CHECKPOINT_PATH) if CHECKPOINT_PATH.exists() else pd.DataFrame(),
                     pd.DataFrame(results)],
                    ignore_index=True,
                )
                checkpoint_df.to_csv(CHECKPOINT_PATH, index=False)
                logger.info(f"  Checkpoint saved — {processed:,}/{len(df):,} rows complete")
                results = []

    # Assemble final output
    all_preds = pd.read_csv(CHECKPOINT_PATH)
    output = df.merge(all_preds, on="filter_prompt_id", how="left")
    output.to_csv(output_path, index=False)
    CHECKPOINT_PATH.unlink(missing_ok=True)
    logger.success(f"Wrote {len(output):,} rows → {output_path}")


if __name__ == "__main__":
    predict()
