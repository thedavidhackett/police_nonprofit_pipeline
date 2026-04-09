"""
Drop predicted-negative filers from filer_matches_v1 and redo EIN expansion.

Reads:  data/processed/filter_prompts/filer_matches_v1.parquet
        data/processed/filter_prompts/filter_prompt_predictions.csv
Writes: data/processed/filter_prompts/filer_matches_v2.parquet

Pipeline:
  1. Join predictions onto filer_matches_v1 via filter_prompt_id
  2. Drop rows where prediction == 0
  3. Re-check EIN expansion: any rows dropped in step 2 that were pulled in via
     EIN (matched_by_filer_ein=True) should be reinstated if their EIN still has
     at least one surviving direct match (prediction=1)
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import PROCESSED_DATA_DIR

# ── Paths ─────────────────────────────────────────────────────────────────────

V1_PATH          = PROCESSED_DATA_DIR / "filter_prompts" / "filer_matches_v1.parquet"
PREDICTIONS_PATH = PROCESSED_DATA_DIR / "filter_prompts" / "filter_prompt_predictions.csv"
OUTPUT_PATH      = PROCESSED_DATA_DIR / "filter_prompts" / "filer_matches_v2.parquet"


def build_v2() -> None:
    # ── 1. Load v1 and join predictions ──────────────────────────────────────
    logger.info(f"Reading {V1_PATH} ...")
    v1 = pd.read_parquet(V1_PATH)
    logger.info(f"  {len(v1):,} rows in filer_matches_v1")

    logger.info(f"Reading {PREDICTIONS_PATH} ...")
    preds = pd.read_csv(PREDICTIONS_PATH)[["filter_prompt_id", "prediction", "prob_1"]]
    logger.info(f"  {len(preds):,} predictions loaded")

    v1 = v1.merge(preds, on="filter_prompt_id", how="left")
    missing = v1["prediction"].isna().sum()
    if missing:
        logger.warning(f"  {missing:,} rows have no prediction — they will be dropped")

    # ── 2. Drop predicted negatives ───────────────────────────────────────────
    confirmed = v1[v1["prediction"] == 1].copy()
    dropped   = v1[v1["prediction"] != 1].copy()
    logger.info(
        f"  Kept {len(confirmed):,} rows (prediction=1), "
        f"dropped {len(dropped):,} (prediction=0 or missing)"
    )

    # ── 3. Reinstate dropped EIN rows whose EIN still has a direct match ──────
    confirmed_eins = confirmed["ein"].dropna().unique()

    reinstate = dropped[
        dropped["matched_by_filer_ein"]
        & dropped["ein"].isin(confirmed_eins)
    ].copy()
    logger.info(f"  Reinstating {len(reinstate):,} EIN-pulled rows whose EIN still has a direct match")

    # ── 4. Assemble and write ─────────────────────────────────────────────────
    v2 = (
        pd.concat([confirmed, reinstate], ignore_index=True)
        .reset_index(drop=True)
    )
    logger.info(f"  filer_matches_v2: {len(v2):,} total rows")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    v2.to_parquet(OUTPUT_PATH, index=False)
    logger.success(f"Wrote {len(v2):,} rows → {OUTPUT_PATH}")


if __name__ == "__main__":
    build_v2()
