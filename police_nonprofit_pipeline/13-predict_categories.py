"""
Run the DistilBERT category classifier on new composite records.

Reads:
  data/interim/composites/composites_v1.parquet     — new composite records (name, id)
  data/interim/orgs/cleaned_orgs_v4.parquet         — new orgs with composite_id (to join filers)
  data/interim/filer_matches_v2.parquet             — filer filings with mission statements

Writes:
  data/interim/composites/composites_v2.parquet     — composites_v1 with category_label and
                                                       category_score added

Label mapping (LabelEncoder alphabetical order used during training):
  LABEL_0 → Other Foundation
  LABEL_1 → Other Government
  LABEL_2 → Police Department
  LABEL_3 → Police Nonprofit
  LABEL_4 → Private Funder
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
import torch
from loguru import logger
from tqdm import tqdm
from transformers import pipeline

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR, INTERIM_ORGS_DIR
from police_nonprofit_pipeline.modeling.create_category_training_data import build_composite_texts

# ── Paths ──────────────────────────────────────────────────────────────────────

COMPOSITES_DIR   = INTERIM_DATA_DIR / "composites"
COMPOSITES_IN    = COMPOSITES_DIR / "composites_v1.parquet"
ORGS_IN          = INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet"
FILER_MATCHES_IN = INTERIM_DATA_DIR / "filer_matches_v2.parquet"
COMPOSITES_OUT   = COMPOSITES_DIR / "composites_v2.parquet"

MODEL_NAME            = "thedavidhackett/distilbert-category-classifier"
CLASSIFIER_BATCH_SIZE = 256
MAX_LENGTH            = 128

# Alphabetical LabelEncoder order used during training
LABEL_MAP = {
    "LABEL_0": "Other Foundation",
    "LABEL_1": "Other Government",
    "LABEL_2": "Police Department",
    "LABEL_3": "Police Nonprofit",
    "LABEL_4": "Private Funder",
}


# ── Device helpers ─────────────────────────────────────────────────────────────

def _get_device() -> str | int:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return 0
    return -1


def _get_torch_dtype(device: str | int) -> torch.dtype:
    if device == -1:
        return torch.float32
    return torch.float16


# ── Classifier ─────────────────────────────────────────────────────────────────

def _run_classifier(texts: pd.Series) -> pd.DataFrame:
    """Run the category classifier; return DataFrame with label and score columns."""
    device = _get_device()
    dtype  = _get_torch_dtype(device)
    logger.info(f"  Loading {MODEL_NAME} on device={device}, dtype={dtype} ...")
    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        device=device,
        torch_dtype=dtype,
        truncation=True,
        max_length=MAX_LENGTH,
    )
    logger.info(f"  Classifying {len(texts):,} composites ...")
    texts_list  = texts.tolist()
    predictions = []
    for i in tqdm(range(0, len(texts_list), CLASSIFIER_BATCH_SIZE),
                  desc="Classifying", unit="batch"):
        batch = texts_list[i : i + CLASSIFIER_BATCH_SIZE]
        predictions.extend(classifier(batch, batch_size=len(batch)))
    return pd.DataFrame(predictions, index=texts.index)


# ── Main ───────────────────────────────────────────────────────────────────────

def predict_categories(
    composites_in: Path    = COMPOSITES_IN,
    orgs_in: Path          = ORGS_IN,
    filer_matches_in: Path = FILER_MATCHES_IN,
    composites_out: Path   = COMPOSITES_OUT,
) -> None:

    logger.info("Loading composites ...")
    composites = pd.read_parquet(composites_in)
    logger.info(f"  {len(composites):,} new composites")

    logger.info("Building text prompts ...")
    orgs          = pd.read_parquet(orgs_in, columns=["id", "composite_id"])
    filer_matches = pd.read_parquet(filer_matches_in, columns=["id", "mission"])

    # Join filer missions to their composite_id via the orgs table, then
    # rename 'mission' → 'mission_raw' to match build_composite_texts expectations
    filers = (
        filer_matches
        .merge(orgs, on="id", how="inner")
        .rename(columns={"mission": "mission_raw"})
        [["composite_id", "mission_raw"]]
    )
    filers = filers[filers["composite_id"].isin(set(composites.index))]

    composites_for_text = composites[["name"]].reset_index()
    texts_df = build_composite_texts(composites_for_text, filers)
    # texts_df has columns: composite_id, text — index-align to composites
    texts_df = texts_df.set_index("composite_id")["text"].fillna("")
    logger.info(f"  {texts_df.ne('').sum():,} text prompts built")

    logger.info("Running classifier ...")
    preds = _run_classifier(texts_df)

    composites["category_label"] = preds["label"].map(LABEL_MAP)
    composites["category_score"] = preds["score"].values

    label_dist = composites["category_label"].value_counts().to_dict()
    logger.info(f"  Prediction distribution: {label_dist}")

    composites.to_parquet(composites_out)
    logger.success(f"Wrote {len(composites):,} composites → {composites_out}")


if __name__ == "__main__":
    predict_categories()
