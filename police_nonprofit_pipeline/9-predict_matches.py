"""
Apply labeled data from old_orgs to filter and classify new matching results.

Reads:
  data/interim/org_pairs_and_matches/org_matches_v1.parquet      — certain matches (script 8)
  data/interim/org_pairs_and_matches/eligible_pairs.parquet      — candidate pairs (script 8)
  data/interim/org_pairs_and_matches/labeled_matches_old.parquet — labeled certain matches (old orgs)
  data/interim/org_pairs_and_matches/labeled_pairs_old.parquet   — labeled candidate pairs (old orgs)

Writes:
  data/interim/org_pairs_and_matches/org_matches_v2.parquet          — org_matches_v1 with false matches removed
  data/interim/org_pairs_and_matches/labeled_eligible_pairs.parquet  — eligible pairs with a known true_match label
  data/interim/org_pairs_and_matches/predicted_eligible_pairs.parquet — unlabeled pairs with predicted_label and prediction_score

Steps:
  1. Build a canonical pair → true_match lookup from labeled_matches_old and labeled_pairs_old.
  2. For org_matches_v1: look up each pair and drop any row labeled true_match=False.
  3. For eligible_pairs: look up each pair and split into labeled (true_match known) and
     unlabeled (no prior label).
  4. Run the DistilBERT classifier on unlabeled eligible pairs to produce predicted_label
     and prediction_score.

Pairs are matched canonically using (xml_document_id, name_long, raw_record_type) per side,
with x/y order normalized so flipped pairs are still recognized.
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
from police_nonprofit_pipeline.modeling.create_matching_training_data import create_prompts

# ── Paths ──────────────────────────────────────────────────────────────────────

MATCHES_IN          = INTERIM_PAIRS_DIR / "org_matches_v1.parquet"
ELIGIBLE_IN         = INTERIM_PAIRS_DIR / "eligible_pairs.parquet"
LABELED_MATCHES_IN  = INTERIM_PAIRS_DIR / "labeled_matches_old.parquet"
LABELED_PAIRS_IN    = INTERIM_PAIRS_DIR / "labeled_pairs_old.parquet"
STATES_PATH         = EXTERNAL_DATA_DIR / "state_abbreviations.csv"

MATCHES_OUT            = INTERIM_PAIRS_DIR / "org_matches_v2.parquet"
LABELED_ELIGIBLE_OUT   = INTERIM_PAIRS_DIR / "labeled_eligible_pairs.parquet"
PREDICTED_ELIGIBLE_OUT = INTERIM_PAIRS_DIR / "predicted_eligible_pairs.parquet"

MODEL_NAME            = "thedavidhackett/distilbert-prompt-classifier"
CLASSIFIER_BATCH_SIZE = 256


# ── Canonical pair key ─────────────────────────────────────────────────────────

def _canonical_key(df: pd.DataFrame) -> pd.Series:
    """
    Return a Series of order-invariant pair tuples.

    Each element is a 2-tuple of (xml_document_id, name_long, raw_record_type)
    triples, sorted so that (A, B) and (B, A) produce the same key.
    """
    side_x = list(zip(
        df["xml_document_id_x"].astype(str).str.strip(),
        df["name_long_x"].astype(str).str.strip().str.upper(),
        df["raw_record_type_x"].astype(str).str.strip().str.upper(),
    ))
    side_y = list(zip(
        df["xml_document_id_y"].astype(str).str.strip(),
        df["name_long_y"].astype(str).str.strip().str.upper(),
        df["raw_record_type_y"].astype(str).str.strip().str.upper(),
    ))
    return pd.Series(
        [tuple(sorted([a, b])) for a, b in zip(side_x, side_y)],
        index=df.index,
    )


# ── Build label lookup ─────────────────────────────────────────────────────────

def _build_label_lookup(
    labeled_matches: pd.DataFrame,
    labeled_pairs: pd.DataFrame,
) -> dict:
    """
    Combine both labeled sources into a canonical_key → true_match dict.

    labeled_matches uses org_id_x/y; labeled_pairs uses id_x/y — both share
    the xml_document_id_x/y, name_long_x/y, raw_record_type_x/y columns needed
    for the canonical key.  If the same pair appears in both sources the
    labeled_matches value takes precedence (it is the higher-confidence label).
    """
    # labeled_pairs first (lower priority), then labeled_matches on top
    combined = pd.concat([labeled_pairs, labeled_matches], ignore_index=True)
    combined["_key"] = _canonical_key(combined)

    # last occurrence wins (labeled_matches rows are at the bottom)
    lookup = (
        combined.drop_duplicates(subset="_key", keep="last")
        .set_index("_key")["true_match"]
        .to_dict()
    )
    return lookup


# ── Step 1: filter org_matches_v1 ─────────────────────────────────────────────

def _filter_matches(
    matches: pd.DataFrame,
    lookup: dict,
) -> pd.DataFrame:
    """Drop rows from org_matches_v1 that are labeled as false matches."""
    keys = _canonical_key(matches)
    true_match = keys.map(lookup)  # NaN where pair is not in lookup

    labeled_false = true_match == False  # noqa: E712
    n_found  = true_match.notna().sum()
    n_dropped = labeled_false.sum()

    logger.info(f"  org_matches_v1: {len(matches):,} rows, {n_found:,} found in labeled data")
    logger.info(f"  Dropping {n_dropped:,} rows labeled true_match=False")

    return matches[~labeled_false].reset_index(drop=True)


# ── Step 2: split eligible_pairs ──────────────────────────────────────────────

def _split_eligible(
    eligible: pd.DataFrame,
    lookup: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split eligible_pairs into labeled and unlabeled sets.

    Returns:
      labeled   — rows with a known true_match value (column added)
      unlabeled — rows with no prior label
    """
    keys = _canonical_key(eligible)
    true_match = keys.map(lookup)

    is_labeled = true_match.notna()
    logger.info(
        f"  eligible_pairs: {len(eligible):,} rows, "
        f"{is_labeled.sum():,} already labeled, "
        f"{(~is_labeled).sum():,} unlabeled"
    )

    labeled = eligible[is_labeled].copy().reset_index(drop=True)
    labeled["true_match"] = true_match[is_labeled].values

    unlabeled = eligible[~is_labeled].copy().reset_index(drop=True)

    dist = labeled["true_match"].value_counts().to_dict()
    logger.info(f"  Labeled distribution: {dist}")

    return labeled, unlabeled


# ── Step 3: DistilBERT predictions ────────────────────────────────────────────

def _get_device() -> str | int:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return 0
    return -1


def _get_torch_dtype(device: str | int) -> torch.dtype:
    """Return float16 on GPU/MPS for ~2x throughput; float32 on CPU."""
    if device == -1:
        return torch.float32
    return torch.float16


def _run_classifier(prompts: pd.Series) -> pd.DataFrame:
    """Run the matching classifier; return DataFrame with label and score columns.

    Uses the pipeline's internal batching (batch_size parameter) rather than a
    manual loop — this lets the pipeline overlap tokenization and inference and
    gives ~5x throughput on MPS vs calling the pipeline on each slice manually.
    Iterating the pipeline lazily with tqdm still shows per-row progress.
    """
    device = _get_device()
    dtype = _get_torch_dtype(device)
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
    # Manual batching with explicit batch_size on each call.
    # In transformers 5.5+ passing a list without batch_size processes items
    # one at a time; passing batch_size=N triggers a true batched forward pass.
    # We also can't use a single eager call on the full list because the pipeline
    # blocks until all results are ready, making the script appear frozen.
    prompts_list = prompts.tolist()
    predictions = []
    for i in tqdm(range(0, len(prompts_list), CLASSIFIER_BATCH_SIZE),
                  desc="Classifying pairs", unit="batch"):
        batch = prompts_list[i : i + CLASSIFIER_BATCH_SIZE]
        predictions.extend(classifier(batch, batch_size=len(batch)))
    return pd.DataFrame(predictions, index=prompts.index)


def _predict_pairs(unlabeled: pd.DataFrame, states_path: Path) -> pd.DataFrame:
    """Add predicted_label (0/1) and prediction_score to unlabeled eligible pairs."""
    states = pd.read_csv(states_path)
    prompts = create_prompts(unlabeled.copy(), states)

    preds = _run_classifier(prompts)

    result = unlabeled.copy()
    result["predicted_label"] = np.where(preds["label"] == "LABEL_1", 1, 0)
    result["prediction_score"] = preds["score"].values

    dist = result["predicted_label"].value_counts().to_dict()
    logger.info(f"  Prediction distribution: {dist}")

    return result


# ── Main ───────────────────────────────────────────────────────────────────────

def predict_matches(
    matches_in: Path             = MATCHES_IN,
    eligible_in: Path            = ELIGIBLE_IN,
    labeled_matches_in: Path     = LABELED_MATCHES_IN,
    labeled_pairs_in: Path       = LABELED_PAIRS_IN,
    states_path: Path            = STATES_PATH,
    matches_out: Path            = MATCHES_OUT,
    labeled_eligible_out: Path   = LABELED_ELIGIBLE_OUT,
    predicted_eligible_out: Path = PREDICTED_ELIGIBLE_OUT,
) -> None:

    logger.info("Loading labeled data ...")
    labeled_matches = pd.read_parquet(labeled_matches_in)
    labeled_pairs   = pd.read_parquet(labeled_pairs_in)
    logger.info(
        f"  labeled_matches_old: {len(labeled_matches):,} rows "
        f"({labeled_matches['true_match'].sum():,} true / "
        f"{(~labeled_matches['true_match']).sum():,} false)"
    )
    logger.info(
        f"  labeled_pairs_old:   {len(labeled_pairs):,} rows "
        f"({labeled_pairs['true_match'].sum():,} true / "
        f"{(~labeled_pairs['true_match']).sum():,} false)"
    )

    logger.info("Building canonical pair → label lookup ...")
    lookup = _build_label_lookup(labeled_matches, labeled_pairs)
    logger.info(f"  {len(lookup):,} unique labeled pairs")

    logger.info("Step 1: Filtering org_matches_v1 ...")
    matches = pd.read_parquet(matches_in)
    filtered_matches = _filter_matches(matches, lookup)

    logger.info("Step 2: Splitting eligible_pairs ...")
    eligible = pd.read_parquet(eligible_in)
    labeled_eligible, unlabeled_eligible = _split_eligible(eligible, lookup)

    logger.info("Step 3: Predicting labels for unlabeled eligible pairs ...")
    predicted_eligible = _predict_pairs(unlabeled_eligible, states_path)

    INTERIM_PAIRS_DIR.mkdir(parents=True, exist_ok=True)

    filtered_matches.to_parquet(matches_out, index=False)
    logger.success(f"Wrote {len(filtered_matches):,} rows → {matches_out}")

    labeled_eligible.to_parquet(labeled_eligible_out, index=False)
    logger.success(f"Wrote {len(labeled_eligible):,} rows → {labeled_eligible_out}")

    predicted_eligible.to_parquet(predicted_eligible_out, index=False)
    logger.success(f"Wrote {len(predicted_eligible):,} rows → {predicted_eligible_out}")


if __name__ == "__main__":
    predict_matches()
