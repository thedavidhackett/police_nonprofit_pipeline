"""
Manual corrections to composites_v2: reassign composites that were misclassified
as Police Nonprofit by the category model to Private Funder.

Reads:
  data/interim/composites/composites_v2.parquet  — model-predicted composites

Writes:
  data/interim/composites/composites_v3.parquet  — composites with corrected labels
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR

COMPOSITES_DIR  = INTERIM_DATA_DIR / "composites"
COMPOSITES_IN   = COMPOSITES_DIR / "composites_v2.parquet"
COMPOSITES_OUT  = COMPOSITES_DIR / "composites_v3.parquet"


# ── Composites to reassign ─────────────────────────────────────────────────────
#
# These were predicted as Police Nonprofit but have no genuine police connection.
# Identified by reviewing low-confidence predictions (score < 0.80).
# Reassigned to Private Funder.

_REASSIGN_IDS = {
    "7f9b6a22-b76d-4d93-92f6-1d006a70a967",  # BEAUTIFY OUR BLUEWAYS (0.50)
    "8461b390-b91f-42ec-bcd2-4391767c0840",  # FLORIDA GOLF COURSE SUPERINTENDENTS (0.56)
    "82092429-f5b1-4b13-98c1-47eae0dfbabb",  # UAW REGION 1 A CAP (0.56)
    "45057ae6-b6ad-4cc3-89ce-baa950645d8b",  # CBN 700 CLUB (0.63)
    "9b3f11d8-d41b-42cb-b3b3-ba63cd739f87",  # CBN 700 CLUB duplicate (0.63)
    "32c65197-65f0-4953-9e4b-b10dc0109477",  # VALORES (0.71)
    "7f75a0d1-6a0f-4b85-8870-b51b4c2511e0",  # LEADERSHIP CARE FUND (0.71)
    "2205628b-f56b-449b-a5aa-115b8196ec91",  # FLINT DIAPER BAND DRIVE (0.74)
    "0bdd90b4-2fa7-4e9c-a4d2-bb82c65bf5ce",  # WALLEYES FOR WOUNDED HEROES (0.78)
}


# ── Main ───────────────────────────────────────────────────────────────────────

def manual_edits(
    composites_in: Path  = COMPOSITES_IN,
    composites_out: Path = COMPOSITES_OUT,
) -> None:

    composites = pd.read_parquet(composites_in)
    logger.info(f"Loaded {len(composites):,} composites from {composites_in}")

    to_reassign = composites.index.isin(_REASSIGN_IDS)
    logger.info(f"Reassigning {to_reassign.sum()} composites to Private Funder:")
    for cid in composites.index[to_reassign]:
        row = composites.loc[cid]
        logger.info(f"  {cid}  {row['name']}  (score={row['category_score']:.3f})")

    composites.loc[to_reassign, "category_label"] = "Private Funder"

    composites.to_parquet(composites_out)
    logger.success(f"Wrote {len(composites):,} composites → {composites_out}")


if __name__ == "__main__":
    manual_edits()
