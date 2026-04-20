"""
Create composite records for new orgs not already covered by existing composites.

Reads:
  data/interim/orgs/cleaned_orgs_v4.parquet          — new orgs with composite_ids (step 11)
  data/foundations_old/composites.parquet             — existing composite records
  data/interim/filer_matches_v2.parquet               — filer filings (fiscal_year_start, formation_year)
  data/interim/addresses/addresses_v2.parquet         — geocoded addresses (valid_address flag)

Writes:
  data/interim/composites/composites_v1.parquet       — new composite records only
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.composite_naming import render_composites
from police_nonprofit_pipeline.config import (
    INTERIM_ADDRESSES_DIR,
    INTERIM_DATA_DIR,
    INTERIM_ORGS_DIR,
)

# ── Paths ──────────────────────────────────────────────────────────────────────

ORGS_IN           = INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet"
OLD_COMPOSITES_IN = _PROJ_ROOT / "data" / "foundations_old" / "composites.parquet"
FILER_MATCHES_IN  = INTERIM_DATA_DIR / "filer_matches_v2.parquet"
ADDRESSES_IN      = INTERIM_ADDRESSES_DIR / "addresses_v2.parquet"

COMPOSITES_DIR = INTERIM_DATA_DIR / "composites"
COMPOSITES_OUT = COMPOSITES_DIR / "composites_v1.parquet"

FILER_EXTRA_COLS = ["id", "fiscal_year_start", "formation_year"]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _prep_render_inputs(
    new_orgs: pd.DataFrame,
    filer_matches: pd.DataFrame,
    addresses: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split new_orgs into the four inputs expected by render_composites.

    render_composites expects:
      orgs      — id, composite_id, consider_pd  (minimal base; detail cols come from filers/donors join)
      filers    — id, xml_document_id, fiscal_year_start, formation_year, + org detail cols
      donors    — id, xml_document_id, + org detail cols
      addresses — id (= address_id), score
    """
    # Columns that belong only in orgs_base; must not appear in filers/donors
    # to avoid pd.DataFrame.join raising on overlapping column names.
    BASE_ONLY = {"composite_id", "consider_pd"}

    keep_cols = [c for c in new_orgs.columns if c not in BASE_ONLY]

    # Minimal orgs base: id + composite_id + consider_pd (new orgs default to 0)
    orgs_base = new_orgs[["id", "composite_id"]].copy()
    orgs_base["consider_pd"] = 0.0

    filer_mask = new_orgs["raw_record_type"] == "FILER"

    # Filer rows: add fiscal_year_start and formation_year from filer_matches
    filers = new_orgs.loc[filer_mask, keep_cols].merge(
        filer_matches[FILER_EXTRA_COLS],
        on="id",
        how="left",
    )

    # Donor rows: no fiscal_year_start here; render_composites merges it from filers
    # via matching xml_document_id (each donation was reported in a filer's filing)
    donors = new_orgs.loc[~filer_mask, keep_cols].copy()

    # Addresses: rename address_id → id; derive score (1.0 = geocoded match, 0.0 = no match)
    addr = addresses.rename(columns={"address_id": "id"}).copy()
    addr["score"] = addr["match"].astype(float)

    return orgs_base, filers, donors, addr


# ── Main ───────────────────────────────────────────────────────────────────────

def create_composite_records(
    orgs_in: Path           = ORGS_IN,
    old_composites_in: Path = OLD_COMPOSITES_IN,
    filer_matches_in: Path  = FILER_MATCHES_IN,
    addresses_in: Path      = ADDRESSES_IN,
    composites_out: Path    = COMPOSITES_OUT,
) -> None:

    logger.info("Loading data ...")
    new_orgs       = pd.read_parquet(orgs_in)
    old_composites = pd.read_parquet(old_composites_in, columns=["id"])
    filer_matches  = pd.read_parquet(filer_matches_in, columns=FILER_EXTRA_COLS)
    addresses      = pd.read_parquet(addresses_in)
    logger.info(f"  {len(new_orgs):,} new orgs, {len(old_composites):,} existing composites")

    old_composite_ids = set(old_composites["id"])
    all_new_composite_ids = set(new_orgs["composite_id"])
    new_composite_ids = all_new_composite_ids - old_composite_ids
    existing_hit_count = len(all_new_composite_ids) - len(new_composite_ids)
    logger.info(
        f"  {len(new_composite_ids):,} new composite IDs "
        f"({existing_hit_count:,} already covered by old composites)"
    )

    orgs_to_render = new_orgs[new_orgs["composite_id"].isin(new_composite_ids)].copy()
    logger.info(f"  {len(orgs_to_render):,} org rows belong to new composites")

    logger.info("Preparing render inputs ...")
    orgs_base, filers, donors, addr = _prep_render_inputs(orgs_to_render, filer_matches, addresses)
    logger.info(
        f"  {len(filers):,} filer rows, {len(donors):,} donor rows, "
        f"{len(addr):,} address rows"
    )

    logger.info("Rendering composite records ...")
    composites = render_composites(orgs_base, filers, donors, addr)
    logger.info(f"  {len(composites):,} composite records rendered")

    COMPOSITES_DIR.mkdir(parents=True, exist_ok=True)
    composites.to_parquet(composites_out)
    logger.success(f"Wrote {len(composites):,} composites → {composites_out}")


if __name__ == "__main__":
    create_composite_records()
