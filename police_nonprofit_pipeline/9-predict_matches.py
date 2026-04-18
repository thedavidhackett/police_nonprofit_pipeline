"""
Run the DistilBERT classifier on eligible pairs and any conflicting certain matches.

A "conflicting" certain match is one where the new org on the x side matches to
more than one distinct old composite via org_matches_v1.  Those edges are promoted
out of the certain-match set and scored by the classifier so that the clustering
step can use prediction scores to break the tie.

Reads:
  data/interim/org_pairs_and_matches/org_matches_v1.parquet  — certain matches (script 8)
  data/interim/org_pairs_and_matches/eligible_pairs.parquet  — candidate pairs (script 8)
  data/foundations_old/orgs.parquet                          — old orgs with composite_ids
  data/external/state_abbreviations.csv

Writes:
  data/interim/org_pairs_and_matches/org_matches_v2.parquet    — certain matches with conflicting edges removed
  data/interim/org_pairs_and_matches/predicted_eligible_pairs.parquet — eligible pairs + promoted certain matches, all scored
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
from transformers import pipeline

from police_nonprofit_pipeline.config import EXTERNAL_DATA_DIR, INTERIM_PAIRS_DIR

OLD_ORGS_PATH = _PROJ_ROOT / "data" / "foundations_old" / "orgs.parquet"

from police_nonprofit_pipeline.modeling.create_matching_training_data import create_prompts

# ── Paths ──────────────────────────────────────────────────────────────────────

MATCHES_IN        = INTERIM_PAIRS_DIR / "org_matches_v1.parquet"
ELIGIBLE_IN       = INTERIM_PAIRS_DIR / "eligible_pairs.parquet"
STATES_PATH       = EXTERNAL_DATA_DIR / "state_abbreviations.csv"

MATCHES_CLEAN_OUT = INTERIM_PAIRS_DIR / "org_matches_v2.parquet"
PREDICTED_OUT     = INTERIM_PAIRS_DIR / "predicted_eligible_pairs.parquet"

MODEL_NAME            = "thedavidhackett/distilbert-prompt-classifier"
CLASSIFIER_BATCH_SIZE = 256


# ── Identify and promote conflicting certain matches ──────────────────────────

def _split_conflicting_matches(
    matches: pd.DataFrame,
    old_orgs: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split org_matches_v1 into clean (non-conflicting) and conflicting subsets.

    Old orgs are always on the y side in org_matches_v1.  A new org is
    "conflicting" if its certain-match edges connect it to more than one distinct
    old composite_id.

    Returns:
      clean       — rows where id_x connects to at most one old composite
      conflicting — rows where id_x connects to two or more old composites
    """
    old_id_to_composite = dict(zip(old_orgs["id"], old_orgs["composite_id"]))

    annotated = matches.copy()
    annotated["composite_id_y"] = annotated["id_y"].map(old_id_to_composite)

    # Count distinct old composites per new org
    composites_per_new = (
        annotated.groupby("id_x")["composite_id_y"]
        .nunique()
        .rename("n_composites")
    )
    annotated = annotated.join(composites_per_new, on="id_x")

    conflicting_ids = set(composites_per_new[composites_per_new > 1].index)
    logger.info(
        f"  {len(conflicting_ids):,} new orgs match to multiple old composites — "
        f"promoting their certain-match edges to eligible pairs for scoring"
    )

    clean       = matches[~matches["id_x"].isin(conflicting_ids)].copy()
    conflicting = matches[ matches["id_x"].isin(conflicting_ids)].copy()
    logger.info(f"  org_matches_v2:    {len(clean):,} edges")
    logger.info(f"  promoted to classifier:  {len(conflicting):,} edges")
    return clean, conflicting


# ── DistilBERT classifier ──────────────────────────────────────────────────────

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


def _run_classifier(prompts: pd.Series) -> pd.DataFrame:
    """Run the matching classifier; return DataFrame with label and score columns."""
    device = _get_device()
    dtype  = _get_torch_dtype(device)
    logger.info(f"  Loading {MODEL_NAME} on device={device}, dtype={dtype} ...")
    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        device=device,
        dtype=dtype,
        truncation=True,
        max_length=512,
    )
    logger.info(f"  Classifying {len(prompts):,} pairs ...")
    prompts_list = prompts.tolist()
    predictions  = []
    for i in tqdm(range(0, len(prompts_list), CLASSIFIER_BATCH_SIZE),
                  desc="Classifying pairs", unit="batch"):
        batch = prompts_list[i : i + CLASSIFIER_BATCH_SIZE]
        predictions.extend(classifier(batch, batch_size=len(batch)))
    return pd.DataFrame(predictions, index=prompts.index)


def _predict_pairs(pairs: pd.DataFrame, states_path: Path) -> pd.DataFrame:
    """Add predicted_label (0/1) and prediction_score to all pairs."""
    states  = pd.read_csv(states_path)
    prompts = create_prompts(pairs.copy(), states)

    preds = _run_classifier(prompts)

    result = pairs.copy()
    result["predicted_label"]  = np.where(preds["label"] == "LABEL_1", 1, 0)
    result["prediction_score"] = preds["score"].values

    dist = result["predicted_label"].value_counts().to_dict()
    logger.info(f"  Prediction distribution: {dist}")
    return result


# ── Main ───────────────────────────────────────────────────────────────────────

def predict_matches(
    matches_in: Path        = MATCHES_IN,
    eligible_in: Path       = ELIGIBLE_IN,
    old_orgs_path: Path     = OLD_ORGS_PATH,
    states_path: Path       = STATES_PATH,
    matches_clean_out: Path = MATCHES_CLEAN_OUT,
    predicted_out: Path     = PREDICTED_OUT,
) -> None:

    logger.info("Loading certain matches and old orgs ...")
    matches  = pd.read_parquet(matches_in)
    old_orgs = pd.read_parquet(old_orgs_path, columns=["id", "composite_id"])

    logger.info("Identifying conflicting certain matches ...")
    clean_matches, conflicting = _split_conflicting_matches(matches, old_orgs)

    # Promoted certain matches lack city/state — fill with NA so create_prompts
    # falls back to name-only descriptions
    for col in ("city_x", "city_y", "state_x", "state_y"):
        if col not in conflicting.columns:
            conflicting[col] = pd.NA

    logger.info("Loading eligible pairs ...")
    eligible = pd.read_parquet(eligible_in)
    logger.info(f"  {len(eligible):,} eligible pairs")

    # Combine eligible pairs with promoted certain matches for classification
    to_score = pd.concat([eligible, conflicting], ignore_index=True)
    logger.info(f"  {len(to_score):,} total pairs to classify")

    logger.info("Running classifier ...")
    predicted = _predict_pairs(to_score, states_path)

    INTERIM_PAIRS_DIR.mkdir(parents=True, exist_ok=True)

    clean_matches.to_parquet(matches_clean_out, index=False)
    logger.success(f"Wrote {len(clean_matches):,} clean certain matches → {matches_clean_out}")

    predicted.to_parquet(predicted_out, index=False)
    logger.success(f"Wrote {len(predicted):,} scored pairs → {predicted_out}")


if __name__ == "__main__":
    predict_matches()
