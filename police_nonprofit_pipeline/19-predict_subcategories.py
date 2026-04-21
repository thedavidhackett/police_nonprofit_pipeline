"""
Run the DistilBERT subcategory classifier on Police Nonprofit composite records.

Only composites with category_label in {"Police Nonprofit", "Police Department"} that
have at least one filing in filer_matches are classified.
All other composites pass through with null sub_category / sub_category_score.

Reads:
  data/interim/composites/composites_v3.parquet     — composites with category_label
  data/interim/orgs/cleaned_orgs_v4.parquet         — orgs with composite_id (to join filers)
  data/interim/filer_matches_v3.parquet             — filer filings with mission statements

Writes:
  data/interim/composites/composites_v4.parquet     — composites_v3 with sub_category and
                                                       sub_category_score added

Label mapping (LabelEncoder alphabetical order used during training):
  LABEL_0 → academic
  LABEL_1 → association
  LABEL_2 → awareness
  LABEL_3 → charitable
  LABEL_4 → equipment
  LABEL_5 → family
  LABEL_6 → foundation
  LABEL_7 → recreation
  LABEL_8 → volunteer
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
from police_nonprofit_pipeline.modeling.create_subcategory_training_data import _build_texts

# ── Paths ──────────────────────────────────────────────────────────────────────

COMPOSITES_DIR   = INTERIM_DATA_DIR / "composites"
COMPOSITES_IN    = COMPOSITES_DIR / "composites_v3.parquet"
ORGS_IN          = INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet"
FILER_MATCHES_IN = INTERIM_DATA_DIR / "filer_matches_v3.parquet"
COMPOSITES_OUT   = COMPOSITES_DIR / "composites_v4.parquet"

MODEL_NAME            = "thedavidhackett/distilbert-subcategory-classifier"
CLASSIFIER_BATCH_SIZE = 256
MAX_LENGTH            = 128

POLICE_LABELS = {"Police Nonprofit", "Police Department"}

# Alphabetical LabelEncoder order used during training
LABEL_MAP = {
    "LABEL_0": "academic",
    "LABEL_1": "association",
    "LABEL_2": "awareness",
    "LABEL_3": "charitable",
    "LABEL_4": "equipment",
    "LABEL_5": "family",
    "LABEL_6": "foundation",
    "LABEL_7": "recreation",
    "LABEL_8": "volunteer",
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
    """Run the subcategory classifier; return DataFrame with label and score columns."""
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

def predict_subcategories(
    composites_in: Path    = COMPOSITES_IN,
    orgs_in: Path          = ORGS_IN,
    filer_matches_in: Path = FILER_MATCHES_IN,
    composites_out: Path   = COMPOSITES_OUT,
) -> None:

    logger.info("Loading composites ...")
    composites = pd.read_parquet(composites_in)
    logger.info(f"  {len(composites):,} total composites")

    logger.info("Loading orgs and filer matches ...")
    orgs          = pd.read_parquet(orgs_in, columns=["id", "composite_id"])
    filer_matches = pd.read_parquet(filer_matches_in, columns=["id", "mission", "batch_year"])

    # composite_ids that have at least one filing
    composites_with_filings = set(
        orgs.loc[orgs["id"].isin(set(filer_matches["id"])), "composite_id"]
    )

    # Restrict to police label AND has filings
    police_mask = (
        composites["category_label"].isin(POLICE_LABELS) &
        composites.index.isin(composites_with_filings)
    )
    police = composites[police_mask].copy()
    logger.info(
        f"  {len(police):,} Police Nonprofit / Department composites with filings to classify"
    )

    logger.info("Building text prompts ...")
    # Join filer missions to composite_id via the orgs table.
    # _build_texts expects columns: composite_id, mission_raw, batch_year
    filers = (
        filer_matches
        .merge(orgs, on="id", how="inner")
        .rename(columns={"mission": "mission_raw"})
        [["composite_id", "mission_raw", "batch_year"]]
    )
    filers = filers[filers["composite_id"].isin(set(police.index))]

    # _build_texts expects composites with columns 'id' and 'name'
    # composites_v3 index is named 'id', so reset_index() yields the 'id' column directly
    police_for_text = police[["name"]].reset_index()
    texts_df = _build_texts(police_for_text, filers)
    texts_df = texts_df.set_index("composite_id")["text"].fillna("")
    logger.info(f"  {texts_df.ne('').sum():,} text prompts built")

    logger.info("Running subcategory classifier ...")
    preds = _run_classifier(texts_df)

    police["sub_category"]       = preds["label"].map(LABEL_MAP)
    police["sub_category_score"] = preds["score"].values

    label_dist = police["sub_category"].value_counts().to_dict()
    logger.info(f"  Prediction distribution: {label_dist}")

    # Merge predictions back into all composites (non-police / no-filing get null columns)
    composites = composites.join(
        police[["sub_category", "sub_category_score"]], how="left"
    )

    composites.to_parquet(composites_out)
    logger.success(f"Wrote {len(composites):,} composites → {composites_out}")


if __name__ == "__main__":
    predict_subcategories()
