"""
Filter raw_filer_info to law-enforcement-related nonprofits by name and mission.

Reads:  data/processed/raw_filer_info.parquet
Writes: data/interim/filer_matches_v1.parquet

Pipeline:
  1. Keyword-match on name fields (name, trade_name, dba) and mission using
     the same term set for both
  2. Run mission-matched rows through a DistilBERT classifier; drop mission
     matches where label != 'YES' or score <= MISSION_SCORE_THRESHOLD
  3. Drop rows where neither matched_by_name nor matched_by_mission survives
  4. EIN expansion: pull in any raw_filer_info rows sharing an EIN with a
     matched row that weren't already included (marked matched_by_filer_ein=True)

Usage:
    python police_nonprofit_pipeline/3-filter_filers_by_name_mission.py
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

from police_nonprofit_pipeline.config import PROCESSED_DATA_DIR, INTERIM_DATA_DIR

# ── Paths ─────────────────────────────────────────────────────────────────────

INPUT_PATH  = PROCESSED_DATA_DIR / "raw_filer_info.parquet"
OUTPUT_PATH = INTERIM_DATA_DIR   / "filer_matches_v1.parquet"

# ── Config ────────────────────────────────────────────────────────────────────

MISSION_CLASSIFIER_REPO  = "thedavidhackett/distilbert-police-mission-statement"
MISSION_SCORE_THRESHOLD  = 0.98   # require high confidence to keep a mission match
CLASSIFIER_BATCH_SIZE    = 64

# ── Match terms ───────────────────────────────────────────────────────────────

_BASE_TERMS = [
    "POLICE",
    "SHERIFF",
    "LAW ENFORCEMENT",
    "TROOPER",
    "LAPD",
    "NYPD",
    "CPD",
    "BPD",
]

NAME_TERMS = _BASE_TERMS + [
    "POLICING",
    "PATROLMAN",
    "STATE PATROL",
    "PEACE OFFICERS",
    "HIGHWAY PATROL",
    r"\bCOPS\b",
    r"\bSWAT\b",
]

MISSION_TERMS = _BASE_TERMS + [
    "PATROLMAN",
    "STATE PATROL",
    "PEACE OFFICERS",
    "HIGHWAY PATROL",
    r"\bSWAT\b",
]

NAME_PATTERN    = "|".join(NAME_TERMS)
MISSION_PATTERN = "|".join(MISSION_TERMS)


# ── Mission classifier ────────────────────────────────────────────────────────

def _get_device() -> int:
    """Return device index for the HF pipeline (-1 = CPU, 0 = first GPU/MPS)."""
    if torch.backends.mps.is_available():
        return 0
    if torch.cuda.is_available():
        return 0
    return -1


def _classify_missions(missions: pd.Series) -> pd.DataFrame:
    """Run the mission classifier and return a DataFrame with label and score."""
    device = _get_device()
    logger.info(f"  Loading mission classifier on device {device} ...")
    classifier = pipeline(
        "text-classification",
        model=MISSION_CLASSIFIER_REPO,
        device=device,
        truncation=True,
        max_length=512,
    )
    logger.info(f"  Classifying {len(missions):,} mission statements ...")
    missions_list = missions.tolist()
    predictions = []
    for i in tqdm(range(0, len(missions_list), CLASSIFIER_BATCH_SIZE),
                  desc="Classifying missions", unit="batch"):
        predictions.extend(classifier(missions_list[i : i + CLASSIFIER_BATCH_SIZE]))
    return pd.DataFrame(predictions, index=missions.index)


# ── Main ──────────────────────────────────────────────────────────────────────

def filter_filers(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
) -> None:
    logger.info(f"Reading {input_path} ...")
    filers = pd.read_parquet(input_path)
    logger.info(f"  {len(filers):,} rows loaded")

    # ── 1. Keyword match on name and mission ──────────────────────────────────
    name       = filers["name"].fillna("").astype(str)
    trade_name = filers["trade_name"].fillna("").astype(str)
    dba        = filers["dba"].fillna("").astype(str)
    mission    = filers["mission"].fillna("").astype(str)

    filers["matched_by_name"] = (
        name.str.contains(NAME_PATTERN, regex=True, case=False)
        | trade_name.str.contains(NAME_PATTERN, regex=True, case=False)
        | dba.str.contains(NAME_PATTERN, regex=True, case=False)
    )
    filers["matched_by_mission"] = mission.str.contains(
        MISSION_PATTERN, regex=True, case=False
    )
    filers["matched_by_filer_ein"] = False

    logger.info(
        f"  Keyword matches — by name: {filers['matched_by_name'].sum():,}, "
        f"by mission: {filers['matched_by_mission'].sum():,}"
    )

    # ── 2. Filter mission matches with classifier ─────────────────────────────
    mission_matched_idx = filers.index[filers["matched_by_mission"]]
    missions_to_score   = filers.loc[mission_matched_idx, "mission"].fillna("")

    preds = _classify_missions(missions_to_score)
    preds["true_match"] = (preds["label"] == "YES") & (preds["score"] > MISSION_SCORE_THRESHOLD)

    logger.info(
        f"  Mission classifier: {preds['true_match'].sum():,}/{len(preds):,} "
        f"mission matches confirmed (label=YES, score>{MISSION_SCORE_THRESHOLD})"
    )

    # Flip matched_by_mission to False where classifier rejects
    filers.loc[mission_matched_idx[~preds["true_match"].values], "matched_by_mission"] = False

    # ── 3. Keep direct matches only ───────────────────────────────────────────
    direct_matches = filers[filers["matched_by_name"] | filers["matched_by_mission"]].copy()
    logger.info(
        f"  {len(direct_matches):,} direct matches after classifier filter "
        f"({direct_matches['matched_by_name'].sum():,} by name, "
        f"{direct_matches['matched_by_mission'].sum():,} by mission)"
    )

    # ── 4. EIN expansion ──────────────────────────────────────────────────────
    matched_eins = direct_matches["ein"].dropna().unique()
    ein_extras = filers[
        filers["ein"].isin(matched_eins)
        & ~(filers["matched_by_name"] | filers["matched_by_mission"])
    ].copy()
    ein_extras["matched_by_filer_ein"] = True
    logger.info(f"  {len(ein_extras):,} additional rows pulled in by EIN")

    matches = (
        pd.concat([direct_matches, ein_extras], ignore_index=True)
        .reset_index(drop=True)
    )
    logger.info(f"  {len(matches):,} total rows")

    # ── Write output ──────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(matches):,} rows → {output_path}")


if __name__ == "__main__":
    filter_filers()
