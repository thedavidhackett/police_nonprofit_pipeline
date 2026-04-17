"""
Create org match pairs and apply score thresholds.

Reads:  data/interim/orgs/cleaned_orgs_v2.parquet
        data/interim/addresses/addresses_v2.parquet
        data/foundations_old/orgs.parquet              (already-clustered orgs from prior run)
        data/foundations_old/addresses.parquet
        data/external/city_master_list_v3   (GeoDataFrame / shapefile)
        data/external/counties_list_v2      (GeoDataFrame / shapefile; county_id → GEOID/CBSAFP)
Writes: data/interim/org_pairs_and_matches/eligible_pairs.parquet  — candidate pairs for manual review
        data/interim/org_pairs_and_matches/org_matches_v1.parquet  — certain/true matches

Pipeline (mirrors notebooks 7.1 and 7.5):

  Stage 1 — Prepare org comparison tables
    New orgs:  cleaned_orgs_v2 → addresses_v2 (has county_id) → city master list
               → counties shapefile (county_id → county_fips/cbsa).
    Old orgs:  foundations_old/orgs → foundations_old/addresses (has county_id) → city master list
               → counties shapefile (county_id → county_fips/cbsa).
    Both tables share the same COMPARISON_COLS schema.

  Stage 2 — Create match pairs
    Old orgs appear on the RIGHT side of every join only — old×old pairs are
    not generated because those orgs are already clustered in the old pipeline.
    New×new pairs are generated as before.  New×old pairs are generated for
    every blocking strategy.

    Seven blocking strategies (details unchanged from original):
    EIN-based (filer×filer, recipient×recipient, filer×recipient),
    exact_name_place, exact_place, state_cbsa, state_county.

  Stage 3 — Apply thresholds
    get_true_matches:  each pair type has a minimum score for certain matches.
    get_eligible_pairs: broader score window for pairs needing manual review.

Usage:
    python police_nonprofit_pipeline/8-create_pairs_and_match.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, INTERIM_ORGS_DIR, INTERIM_ADDRESSES_DIR, INTERIM_PAIRS_DIR
from police_nonprofit_pipeline.matching import (
    get_eligible_pairs,
    get_true_matches,
    get_unique_matches,
    get_unique_matches_and_score_similarity,
    get_unique_matches_and_score_similarity_chunked,
)

# ── Paths ──────────────────────────────────────────────────────────────────────

ORGS_PATH      = INTERIM_ORGS_DIR      / "cleaned_orgs_v2.parquet"
ADDRESSES_PATH = INTERIM_ADDRESSES_DIR / "addresses_v2.parquet"
CITY_PATH      = EXTERNAL_DATA_DIR     / "city_master_list_v3"
COUNTIES_PATH  = EXTERNAL_DATA_DIR     / "counties_list_v2"

OLD_ORGS_PATH      = _PROJ_ROOT / "data" / "foundations_old" / "orgs.parquet"
OLD_ADDRS_PATH     = _PROJ_ROOT / "data" / "foundations_old" / "addresses.parquet"

ELIGIBLE_OUT   = INTERIM_PAIRS_DIR / "eligible_pairs.parquet"
MATCHES_OUT    = INTERIM_PAIRS_DIR / "org_matches_v1.parquet"

# Columns kept in the orgs comparison table
COMPARISON_COLS = [
    "id", "xml_document_id", "name_long", "street", "ein",
    "raw_record_type", "city_name_long", "city_stabrv",
    "county_fips", "cbsa",
]

# Blocking columns used to deduplicate the orgs table before place-based matching
# (reduces cross-merge size)
DEDUP_COLS = ["name_long", "city_name_long", "city_stabrv", "ein"]


# ── Stage 1: prepare comparison table ─────────────────────────────────────────

def _load_county_info(counties_path: Path) -> pd.DataFrame:
    """Return a DataFrame mapping county_id → county_fips (5-digit GEOID) and cbsa."""
    counties = gpd.read_file(counties_path)[["id", "GEOID", "CBSAFP"]].rename(
        columns={"id": "county_id", "GEOID": "county_fips", "CBSAFP": "cbsa"}
    ).drop(columns=["geometry"], errors="ignore")
    counties["county_fips"] = counties["county_fips"].astype(str).str.zfill(5)
    return counties


def _load_orgs(
    orgs_path: Path,
    addresses_path: Path,
    city_path: Path,
    counties_path: Path,
) -> pd.DataFrame:
    logger.info("Loading orgs ...")
    orgs = pd.read_parquet(orgs_path)
    logger.info(f"  {len(orgs):,} org rows")

    logger.info("Loading addresses ...")
    addresses = pd.read_parquet(addresses_path, columns=["address_id", "city_id", "county_id"])

    logger.info("Loading city master list ...")
    cities = gpd.read_file(city_path)[["id", "NAME_LONG", "STABRV"]].rename(columns={
        "id":        "city_id",
        "NAME_LONG": "city_name_long",
        "STABRV":    "city_stabrv",
    })

    logger.info("Loading county→county_fips/CBSA crosswalk ...")
    county_info = _load_county_info(counties_path)

    orgs = (
        orgs
        .merge(addresses,   on="address_id",  how="left")
        .merge(cities,      on="city_id",     how="left")
        .merge(county_info, on="county_id",   how="left")
    )

    missing = [c for c in COMPARISON_COLS if c not in orgs.columns]
    if missing:
        raise ValueError(f"Missing expected columns after join: {missing}")

    return orgs[COMPARISON_COLS]


def _load_old_orgs(
    old_orgs_path: Path,
    old_addrs_path: Path,
    city_path: Path,
    counties_path: Path,
) -> pd.DataFrame:
    """Build the comparison table for old (already-clustered) orgs."""
    logger.info("Loading old orgs ...")
    orgs = pd.read_parquet(old_orgs_path)
    logger.info(f"  {len(orgs):,} old org rows")

    # Old pipeline stored xml_document_id as int; cast to string for consistency
    if "xml_document_id" in orgs.columns:
        orgs["xml_document_id"] = orgs["xml_document_id"].astype(str)

    logger.info("Loading old addresses ...")
    old_addrs = pd.read_parquet(
        old_addrs_path,
        columns=["id", "city_id", "county_id"],
    ).rename(columns={"id": "address_id"})

    logger.info("Loading city master list for old orgs ...")
    cities = gpd.read_file(city_path)[["id", "NAME_LONG", "STABRV"]].rename(columns={
        "id":        "city_id",
        "NAME_LONG": "city_name_long",
        "STABRV":    "city_stabrv",
    })

    logger.info("Loading county→county_fips/CBSA crosswalk for old orgs ...")
    county_info = _load_county_info(counties_path)

    orgs = (
        orgs
        .merge(old_addrs,   on="address_id", how="left")
        .merge(cities,      on="city_id",    how="left")
        .merge(county_info, on="county_id",  how="left")
    )

    missing = [c for c in COMPARISON_COLS if c not in orgs.columns]
    if missing:
        raise ValueError(f"Old orgs missing expected columns after join: {missing}")

    return orgs[COMPARISON_COLS]


# ── Pair deduplication helper ──────────────────────────────────────────────────

def _dedup_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate (id_x, id_y) pairs regardless of order."""
    if df.empty:
        return df
    x = df["id_x"].to_numpy(dtype=str)
    y = df["id_y"].to_numpy(dtype=str)
    min_id = np.where(x < y, x, y)
    max_id = np.where(x < y, y, x)
    dupes = pd.DataFrame({"a": min_id, "b": max_id}).duplicated()
    return df.loc[~dupes.values].copy()


# ── Stage 2: create match pairs ────────────────────────────────────────────────

def _create_pairs(new_orgs: pd.DataFrame, old_orgs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Generate candidate pairs.

    Old orgs appear on the RIGHT side only — old×old pairs are not generated.
    New×new and new×old pairs are generated for every blocking strategy.
    """
    all_orgs = pd.concat([new_orgs, old_orgs], ignore_index=True)

    new_filers     = new_orgs[new_orgs["raw_record_type"] == "FILER"]
    new_recipients = new_orgs[new_orgs["raw_record_type"] == "RECIPIENT"]
    all_filers     = all_orgs[all_orgs["raw_record_type"] == "FILER"]
    all_recipients = all_orgs[all_orgs["raw_record_type"] == "RECIPIENT"]
    old_filers     = old_orgs[old_orgs["raw_record_type"] == "FILER"]

    # Deduplicated subsets for place-based matching (reduces cross-merge size)
    new_orgs_sub   = new_orgs.drop_duplicates(subset=DEDUP_COLS)
    all_no_ein_sub = all_orgs.drop_duplicates(subset=DEDUP_COLS)
    all_no_ein_sub = all_no_ein_sub[all_no_ein_sub["ein"].isna()]

    logger.info("Creating EIN-based pairs ...")
    filer_ein = get_unique_matches_and_score_similarity(
        new_filers, all_filers, "ein", "id", "name_long"
    )
    logger.info(f"  filer_ein:           {len(filer_ein):,} pairs")

    recipient_ein = get_unique_matches_and_score_similarity(
        new_recipients, all_recipients, "ein", "id", "name_long"
    )
    logger.info(f"  recipient_ein:       {len(recipient_ein):,} pairs")

    # filer×recipient: two sub-joins to cover both cross directions with old orgs
    #   1. new_filer × all_recipients  (covers new_filer×new_recip and new_filer×old_recip)
    #   2. new_recipient × old_filers  (covers old_filer×new_recip)
    filer_recip_1 = get_unique_matches_and_score_similarity(
        new_filers, all_recipients, "ein", "id", "name_long"
    )
    filer_recip_2 = get_unique_matches_and_score_similarity(
        new_recipients, old_filers, "ein", "id", "name_long"
    )
    filer_recipient_ein = _dedup_pairs(
        pd.concat([filer_recip_1, filer_recip_2], ignore_index=True)
    )
    logger.info(f"  filer_recipient_ein: {len(filer_recipient_ein):,} pairs")

    logger.info("Creating exact name+place pairs (chunked by state) ...")
    exact_name_place_frames = []
    for state, chunk1 in new_orgs_sub.groupby("city_stabrv"):
        chunk2 = all_no_ein_sub[all_no_ein_sub["city_stabrv"] == state]
        if chunk2.empty:
            continue
        chunk_result = get_unique_matches(
            chunk1, chunk2, ["name_long", "city_name_long", "city_stabrv"], "id"
        )
        if not chunk_result.empty:
            exact_name_place_frames.append(chunk_result)
    exact_name_place = (
        pd.concat(exact_name_place_frames, ignore_index=True)
        if exact_name_place_frames else pd.DataFrame()
    )
    logger.info(f"  exact_name_place:    {len(exact_name_place):,} pairs")

    logger.info("Creating exact place pairs (chunked by state) ...")
    exact_place = get_unique_matches_and_score_similarity_chunked(
        new_orgs_sub, all_no_ein_sub, ["city_name_long", "city_stabrv"], "id", "name_long",
        chunk_col="city_stabrv", min_score=60,
    )
    logger.info(f"  exact_place:         {len(exact_place):,} pairs")

    logger.info("Creating state+CBSA pairs (chunked by state) ...")
    if all_orgs["cbsa"].notna().any():
        state_cbsa = get_unique_matches_and_score_similarity_chunked(
            new_orgs_sub, all_no_ein_sub, ["city_stabrv", "cbsa"], "id", "name_long",
            chunk_col="city_stabrv", min_score=60,
        )
        if not state_cbsa.empty and "city_name_long_x" in state_cbsa.columns:
            state_cbsa = state_cbsa[
                state_cbsa["city_name_long_x"] != state_cbsa["city_name_long_y"]
            ]
        logger.info(f"  state_cbsa:          {len(state_cbsa):,} pairs")
    else:
        state_cbsa = pd.DataFrame()
        logger.info("  state_cbsa:          skipped (no CBSA data)")

    logger.info("Creating state+county pairs (chunked by state) ...")
    new_no_cbsa_sub    = new_orgs_sub[new_orgs_sub["cbsa"].isna()]
    all_no_cbsa_no_ein = all_no_ein_sub[all_no_ein_sub["cbsa"].isna()]
    state_county = get_unique_matches_and_score_similarity_chunked(
        new_no_cbsa_sub, all_no_cbsa_no_ein, ["city_stabrv", "county_fips"], "id", "name_long",
        chunk_col="city_stabrv", min_score=60,
    )
    if not state_county.empty and "city_name_long_x" in state_county.columns:
        state_county = state_county[
            state_county["city_name_long_x"] != state_county["city_name_long_y"]
        ]
    logger.info(f"  state_county:        {len(state_county):,} pairs")

    return {
        "filer_ein":           filer_ein,
        "recipient_ein":       recipient_ein,
        "filer_recipient_ein": filer_recipient_ein,
        "exact_name_place":    exact_name_place,
        "exact_place":         exact_place,
        "state_cbsa":          state_cbsa,
        "state_county":        state_county,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def create_pairs_and_match(
    orgs_path: Path      = ORGS_PATH,
    addresses_path: Path = ADDRESSES_PATH,
    city_path: Path      = CITY_PATH,
    counties_path: Path  = COUNTIES_PATH,
    old_orgs_path: Path  = OLD_ORGS_PATH,
    old_addrs_path: Path = OLD_ADDRS_PATH,
    eligible_out: Path   = ELIGIBLE_OUT,
    matches_out: Path    = MATCHES_OUT,
) -> None:

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    logger.info("Stage 1: Building org comparison tables ...")
    new_orgs = _load_orgs(orgs_path, addresses_path, city_path, counties_path)
    logger.info(f"  {len(new_orgs):,} new org rows")

    old_orgs = _load_old_orgs(
        old_orgs_path, old_addrs_path, city_path, counties_path
    )
    logger.info(f"  {len(old_orgs):,} old org rows")
    logger.info(f"  {len(new_orgs) + len(old_orgs):,} total org rows ready for matching")

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    logger.info("Stage 2: Creating match pairs (new×new and new×old only) ...")
    all_pairs = _create_pairs(new_orgs, old_orgs)
    total_pairs = sum(len(df) for df in all_pairs.values())
    logger.info(f"  {total_pairs:,} total candidate pairs across all strategies")

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    logger.info("Stage 3: Applying score thresholds ...")

    true_matches = get_true_matches(all_pairs)
    logger.info(f"  {len(true_matches):,} true/certain matches")

    eligible = get_eligible_pairs(all_pairs)
    logger.info(f"  {len(eligible):,} eligible pairs for review")

    # ── Write outputs ─────────────────────────────────────────────────────────
    INTERIM_PAIRS_DIR.mkdir(parents=True, exist_ok=True)

    true_matches.to_parquet(matches_out, index=False)
    logger.success(f"Wrote {len(true_matches):,} true matches → {matches_out}")

    eligible.to_parquet(eligible_out, index=False)
    logger.success(f"Wrote {len(eligible):,} eligible pairs → {eligible_out}")


if __name__ == "__main__":
    create_pairs_and_match()
