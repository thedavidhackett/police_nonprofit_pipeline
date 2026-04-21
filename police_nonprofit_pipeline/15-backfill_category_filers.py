"""
Backfill filings for Police Nonprofit and Police Department composites that were
missed by the original name/mission/EIN matching steps.

For every EIN associated with a Police Nonprofit or Police Department composite
(across both new and old composites), we look up all raw filings in
raw_filer_info.parquet and add any that are not already in filer_matches_v2 or
foundations_old/filers.parquet.  New rows are flagged matched_by_category=True.

Reads:
  data/interim/composites/composites_v3.parquet        — new composites with category labels
  data/foundations_old/composites.parquet              — old composites with category labels
  data/interim/orgs/cleaned_orgs_v4.parquet            — new orgs (EIN → composite_id)
  data/foundations_old/orgs.parquet                    — old orgs (EIN → composite_id)
  data/processed/raw_filer_info.parquet                — all raw IRS filings
  data/interim/filer_matches_v2.parquet                — already-matched new filings
  data/foundations_old/filers.parquet                  — already-matched old filings

Writes:
  data/interim/filer_matches_v3.parquet                — filer_matches_v2 + backfilled rows
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR, INTERIM_ORGS_DIR

# ── Paths ──────────────────────────────────────────────────────────────────────

COMPOSITES_IN    = INTERIM_DATA_DIR / "composites" / "composites_v3.parquet"
OLD_COMPOSITES_IN = _PROJ_ROOT / "data" / "foundations_old" / "composites.parquet"
NEW_ORGS_IN      = INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet"
OLD_ORGS_IN      = _PROJ_ROOT / "data" / "foundations_old" / "orgs.parquet"
RAW_FILERS_IN    = _PROJ_ROOT / "data" / "processed" / "raw_filer_info.parquet"
FILER_MATCHES_IN = INTERIM_DATA_DIR / "filer_matches_v2.parquet"
OLD_FILERS_IN    = _PROJ_ROOT / "data" / "foundations_old" / "filers.parquet"
FILER_MATCHES_OUT = INTERIM_DATA_DIR / "filer_matches_v3.parquet"

POLICE_LABELS = {"Police Nonprofit", "Police Department"}

# Bool match columns that exist in filer_matches_v2
BOOL_MATCH_COLS = [
    "matched_by_name",
    "matched_by_mission",
    "matched_by_ein_name",
    "matched_by_ein_mission",
    "matched_by_recipient_name",
    "matched_by_cash_purpose",
    "matched_by_non_cash_purpose",
    "matched_by_recipient_ein",
    "matched_by_recipient_address",
]

# Object match columns (bool-ish but nullable)
OBJECT_MATCH_COLS = [
    "matched_by_ein_category",
    "matched_by_filer",
    "matched_by_recipient_ein_category",
    "matched_by_recipient_address_category",
    "match_is_new",
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_police_eins(
    new_composites: pd.DataFrame,
    old_composites: pd.DataFrame,
    new_orgs: pd.DataFrame,
    old_orgs: pd.DataFrame,
) -> set[str]:
    """Collect all EINs associated with Police Nonprofit / Police Department composites."""
    new_police_ids = set(new_composites[new_composites["category_label"].isin(POLICE_LABELS)].index)
    old_police_ids = set(
        old_composites.loc[old_composites["category_label"].isin(POLICE_LABELS), "id"]
    )
    all_police_ids = new_police_ids | old_police_ids
    logger.info(
        f"  {len(new_police_ids):,} new + {len(old_police_ids):,} old police composite IDs"
    )

    eins_from_new = set(
        new_orgs.loc[new_orgs["composite_id"].isin(all_police_ids), "ein"].dropna()
    )
    eins_from_old = set(
        old_orgs.loc[old_orgs["composite_id"].isin(old_police_ids), "ein"].dropna()
    )
    all_eins = eins_from_new | eins_from_old
    logger.info(
        f"  {len(eins_from_new):,} EINs from new orgs, "
        f"{len(eins_from_old):,} from old orgs → "
        f"{len(all_eins):,} unique police EINs"
    )
    return all_eins


def _build_backfill_rows(
    raw_filers: pd.DataFrame,
    police_eins: set[str],
    seen_xml_ids: set[str],
) -> pd.DataFrame:
    """Return raw filer rows for police EINs not already matched."""
    raw_police = raw_filers[raw_filers["ein"].isin(police_eins)]
    logger.info(f"  {len(raw_police):,} raw filings for police EINs")

    missed = raw_police[~raw_police["xml_document_id"].isin(seen_xml_ids)].copy()
    logger.info(
        f"  {len(missed):,} missed filings "
        f"({missed['batch_is_new'].sum():,} new batch, "
        f"{(~missed['batch_is_new']).sum():,} old batch)"
    )
    return missed


# ── Main ───────────────────────────────────────────────────────────────────────

def backfill_category_filers(
    composites_in: Path      = COMPOSITES_IN,
    old_composites_in: Path  = OLD_COMPOSITES_IN,
    new_orgs_in: Path        = NEW_ORGS_IN,
    old_orgs_in: Path        = OLD_ORGS_IN,
    raw_filers_in: Path      = RAW_FILERS_IN,
    filer_matches_in: Path   = FILER_MATCHES_IN,
    old_filers_in: Path      = OLD_FILERS_IN,
    filer_matches_out: Path  = FILER_MATCHES_OUT,
) -> None:

    logger.info("Loading composite labels ...")
    new_composites = pd.read_parquet(composites_in, columns=["category_label"])
    old_composites = pd.read_parquet(old_composites_in, columns=["id", "category_label"])

    logger.info("Loading org EIN tables ...")
    new_orgs = pd.read_parquet(new_orgs_in, columns=["ein", "composite_id"])
    old_orgs = pd.read_parquet(old_orgs_in, columns=["ein", "composite_id"])

    logger.info("Collecting police EINs ...")
    police_eins = _get_police_eins(new_composites, old_composites, new_orgs, old_orgs)

    logger.info("Loading existing matched filings ...")
    filer_matches = pd.read_parquet(filer_matches_in)
    old_filers    = pd.read_parquet(old_filers_in, columns=["xml_document_id"])
    seen_xml_ids  = set(filer_matches["xml_document_id"]) | set(old_filers["xml_document_id"])
    logger.info(f"  {len(seen_xml_ids):,} xml_document_ids already matched")

    logger.info("Scanning raw filings for missed police filings ...")
    raw_filers = pd.read_parquet(raw_filers_in)
    missed = _build_backfill_rows(raw_filers, police_eins, seen_xml_ids)

    if missed.empty:
        logger.info("No missed filings found — writing filer_matches_v2 unchanged as v3")
        filer_matches.to_parquet(filer_matches_out, index=False)
        return

    logger.info("Building backfill rows ...")
    # Add all match columns to raw rows (all False; matched_by_category=True)
    for col in BOOL_MATCH_COLS:
        missed[col] = False
    for col in OBJECT_MATCH_COLS:
        missed[col] = False
    missed["match_is_new"]       = True
    missed["matched_by_category"] = True

    # Ensure filer_matches also has matched_by_category (False for existing rows)
    if "matched_by_category" not in filer_matches.columns:
        filer_matches["matched_by_category"] = False

    # Align columns: use filer_matches column order, adding matched_by_category at the end
    all_cols = list(filer_matches.columns)
    if "matched_by_category" not in all_cols:
        all_cols.append("matched_by_category")
    missed = missed[all_cols]

    logger.info("Concatenating and deduplicating ...")
    combined = pd.concat([filer_matches, missed], ignore_index=True)

    before = len(combined)
    combined = combined.drop_duplicates(subset=["xml_document_id"])
    after = len(combined)
    if before != after:
        logger.warning(f"  Dropped {before - after:,} duplicate xml_document_ids after concat")

    logger.info(
        f"  {len(filer_matches):,} existing + {len(missed):,} new → "
        f"{len(combined):,} total rows"
    )

    combined.to_parquet(filer_matches_out, index=False)
    logger.success(f"Wrote {len(combined):,} filer rows → {filer_matches_out}")


if __name__ == "__main__":
    backfill_category_filers()
