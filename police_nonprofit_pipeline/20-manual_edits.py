"""
Manual corrections to composites_v4: fix sub_category mislabelings and two
category_label reassignments identified by reviewing model predictions.

Sub-category corrections (wrong label → right label):
  POLICE AGAINST RACISM                               academic    → awareness
  SOMERSET COUNTY SHERIFF SEARCH                      family      → volunteer
  LOGAN COUNTY SHERIFFS OFFICE BEHIND THE BADGE VOLUNTEERS  foundation → volunteer
  BLUE LINE FOUNDATION                                academic    → foundation
  WE FUND THE BLUE FOUNDATION                         family      → foundation
  NORTHWEST MONTANA SWAT FOUNDATION                   volunteer   → foundation
  HOOSICK FALLS POLICE BENEVOLENT ASSOCIATION         charitable  → association
  CHATHAM COUNTY POLICE ASSOCIATION I                 charitable  → association
  HOLLIS POLICE BENEVOLENT ASSOCIATION                charitable  → association

Category reassignments (Police Nonprofit → Other Foundation, sub_category cleared):
  DRIVESAFE NATIONAL ROAD SAFETY ASSOCIATION
  ATLANTAFULTON COUNTY PRE ARREST DIVERSION

Reads:
  data/interim/composites/composites_v4.parquet

Writes:
  data/interim/composites/composites_v5.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR

COMPOSITES_DIR = INTERIM_DATA_DIR / "composites"
COMPOSITES_IN  = COMPOSITES_DIR / "composites_v4.parquet"
COMPOSITES_OUT = COMPOSITES_DIR / "composites_v5.parquet"


# ── Sub-category corrections ───────────────────────────────────────────────────

_SUBCATEGORY_FIXES = {
    "be5c93cf-91c2-46eb-b847-d8cc36e2ab42": "awareness",    # POLICE AGAINST RACISM
    "82acfab0-0154-4cc5-a13e-d568b9d20efc": "volunteer",    # SOMERSET COUNTY SHERIFF SEARCH
    "b422f38d-73cb-4440-8732-b92520e15d23": "volunteer",    # LOGAN COUNTY SHERIFFS OFFICE BEHIND THE BADGE VOLUNTEERS
    "c0195841-87aa-45a2-acbd-89c08666d88f": "foundation",   # BLUE LINE FOUNDATION
    "3e1c4944-959b-467f-b2a6-907c7ee6a6b5": "foundation",   # WE FUND THE BLUE FOUNDATION
    "9ffd1a15-1175-476f-8b78-34dba984c79f": "foundation",   # NORTHWEST MONTANA SWAT FOUNDATION
    "02ea3418-c5de-4d20-bdcc-c26d647ece88": "association",  # HOOSICK FALLS POLICE BENEVOLENT ASSOCIATION
    "e175f6cf-e8a3-4232-8797-27e70304398c": "association",  # CHATHAM COUNTY POLICE ASSOCIATION I
    "471a62c4-d60a-4b15-a512-2fa7512d3cab": "association",  # HOLLIS POLICE BENEVOLENT ASSOCIATION
}

# ── Category reassignments (Police Nonprofit → Other Foundation) ───────────────
# Sub-category and score are cleared; these don't fit the Police Nonprofit model.

_REASSIGN_TO_OTHER_FOUNDATION = {
    "1f62d23e-a9b6-4bac-b0a2-f590e3e11746",  # DRIVESAFE NATIONAL ROAD SAFETY ASSOCIATION
    "cc6e9f8a-b4ef-43c1-9cb4-69c926d6fd59",  # ATLANTAFULTON COUNTY PRE ARREST DIVERSION
}


# ── Main ───────────────────────────────────────────────────────────────────────

def manual_edits(
    composites_in: Path  = COMPOSITES_IN,
    composites_out: Path = COMPOSITES_OUT,
) -> None:

    composites = pd.read_parquet(composites_in)
    logger.info(f"Loaded {len(composites):,} composites from {composites_in}")

    # Sub-category fixes
    logger.info(f"Applying {len(_SUBCATEGORY_FIXES)} sub-category corrections:")
    for cid, new_sub in _SUBCATEGORY_FIXES.items():
        old_sub = composites.at[cid, "sub_category"]
        composites.at[cid, "sub_category"] = new_sub
        logger.info(f"  {composites.at[cid, 'name']}  {old_sub} → {new_sub}")

    # Category reassignments
    logger.info(f"Reassigning {len(_REASSIGN_TO_OTHER_FOUNDATION)} composites to Other Foundation:")
    for cid in _REASSIGN_TO_OTHER_FOUNDATION:
        old_cat = composites.at[cid, "category_label"]
        composites.at[cid, "category_label"]    = "Other Foundation"
        composites.at[cid, "sub_category"]      = None
        composites.at[cid, "sub_category_score"] = None
        logger.info(f"  {composites.at[cid, 'name']}  {old_cat} → Other Foundation")

    composites.loc[composites.name.str.contains("SHERIFFS MEADOW|SHERIFF MEADOW"), 'category_label'] = 'Other Foundation'

    composites.to_parquet(composites_out)
    logger.success(f"Wrote {len(composites):,} composites → {composites_out}")


if __name__ == "__main__":
    manual_edits()
