"""
Create org match pairs and apply score thresholds.

Reads:  data/interim/orgs/cleaned_orgs_v2.parquet
        data/interim/addresses/addresses_v2.parquet
        data/external/city_master_list_v3   (GeoDataFrame / shapefile)
        data/external/counties_list_v2      (GeoDataFrame / shapefile; GEOID → CBSAFP crosswalk)
Writes: data/interim/org_pairs_and_matches/eligible_pairs.parquet  — candidate pairs for manual review
        data/interim/org_pairs_and_matches/org_matches_v1.parquet  — certain/true matches

Pipeline (mirrors notebooks 7.1 and 7.5):

  Stage 1 — Prepare org comparison table
    Join cleaned orgs → addresses → cities → CBSA to produce a table with
    name_long, ein, city_name_long, city_stabrv, county_fips, cbsa per org.

  Stage 2 — Create match pairs
    Seven blocking strategies, each producing a DataFrame of candidate pairs
    with a name-similarity match_score (0–100):

    EIN-based (filer×filer, recipient×recipient, filer×recipient):
      Block on EIN; score name_long similarity. Handled separately because
      EIN quality varies between filers (IRS-verified) and recipients
      (transcribed by the donor).

    exact_name_place:
      Block on (name_long, city_name_long, city_stabrv). At least one side
      must have a null EIN (otherwise already covered by EIN matching).
      Score is implicitly 100.

    exact_place:
      Block on (city_name_long, city_stabrv); at least one side has no EIN.
      Score name_long similarity.

    state_cbsa:
      Block on (city_stabrv, cbsa) for orgs in metro areas; at least one side
      has no EIN. Exclude pairs where both orgs are in the same city.
      Score name_long similarity.

    state_county:
      Same as state_cbsa but for orgs without a CBSA (more rural areas).
      Block on (city_stabrv, county_fips).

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

ELIGIBLE_OUT   = INTERIM_PAIRS_DIR / "eligible_pairs.parquet"
MATCHES_OUT    = INTERIM_PAIRS_DIR / "org_matches_v1.parquet"

# Columns kept in the orgs comparison table
COMPARISON_COLS = [
    "org_id", "xml_document_id", "name_long", "street", "ein",
    "raw_record_type", "city_name_long", "city_stabrv",
    "county_fips", "cbsa",
]

# Blocking columns used to deduplicate the orgs table before place-based matching
# (reduces cross-merge size)
DEDUP_COLS = ["name_long", "city_name_long", "city_stabrv", "ein"]


# ── Stage 1: prepare comparison table ─────────────────────────────────────────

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
    addresses = pd.read_parquet(addresses_path, columns=["address_id", "city_id", "statefp", "countyfp"])
    # Construct 5-digit county FIPS directly from geocoder output
    addresses["county_fips"] = (
        addresses["statefp"].fillna("") + addresses["countyfp"].fillna("")
    ).replace("", pd.NA)
    addresses = addresses.drop(columns=["statefp", "countyfp"])

    logger.info("Loading city master list ...")
    cities = gpd.read_file(city_path)[["id", "NAME_LONG", "STABRV"]].rename(columns={
        "id":        "city_id",
        "NAME_LONG": "city_name_long",
        "STABRV":    "city_stabrv",
    })

    logger.info("Loading county→CBSA crosswalk from counties shapefile ...")
    county_cbsa = pd.DataFrame(
        gpd.read_file(counties_path)[["GEOID", "CBSAFP"]]
    ).rename(columns={"GEOID": "county_fips", "CBSAFP": "cbsa"}).drop(columns=["geometry"], errors="ignore")

    orgs = (
        orgs
        .merge(addresses,   on="address_id",  how="left")
        .merge(cities,      on="city_id",     how="left")
        .merge(county_cbsa, on="county_fips", how="left")
    )

    missing = [c for c in COMPARISON_COLS if c not in orgs.columns]
    if missing:
        raise ValueError(f"Missing expected columns after join: {missing}")

    return orgs[COMPARISON_COLS]


# ── Stage 2: create match pairs ────────────────────────────────────────────────

def _create_pairs(orgs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    filers     = orgs[orgs["raw_record_type"] == "FILER"]
    recipients = orgs[orgs["raw_record_type"] == "RECIPIENT"]

    # Deduplicated subset for place-based matching (reduces cross-merge size)
    orgs_sub   = orgs.drop_duplicates(subset=DEDUP_COLS)
    no_ein_sub = orgs_sub[orgs_sub["ein"].isna()]

    logger.info("Creating EIN-based pairs ...")
    filer_ein = get_unique_matches_and_score_similarity(
        filers, filers, "ein", "org_id", "name_long"
    )
    logger.info(f"  filer_ein:           {len(filer_ein):,} pairs")

    recipient_ein = get_unique_matches_and_score_similarity(
        recipients, recipients, "ein", "org_id", "name_long"
    )
    logger.info(f"  recipient_ein:       {len(recipient_ein):,} pairs")

    filer_recipient_ein = get_unique_matches_and_score_similarity(
        filers, recipients, "ein", "org_id", "name_long"
    )
    logger.info(f"  filer_recipient_ein: {len(filer_recipient_ein):,} pairs")

    logger.info("Creating exact name+place pairs (chunked by state) ...")
    exact_name_place_frames = []
    for state, chunk1 in orgs_sub.groupby("city_stabrv"):
        chunk2 = no_ein_sub[no_ein_sub["city_stabrv"] == state]
        if chunk2.empty:
            continue
        chunk_result = get_unique_matches(
            chunk1, chunk2, ["name_long", "city_name_long", "city_stabrv"], "org_id"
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
        orgs_sub, no_ein_sub, ["city_name_long", "city_stabrv"], "org_id", "name_long",
        chunk_col="city_stabrv", min_score=60,
    )
    logger.info(f"  exact_place:         {len(exact_place):,} pairs")

    logger.info("Creating state+CBSA pairs (chunked by state) ...")
    if orgs["cbsa"].notna().any():
        state_cbsa = get_unique_matches_and_score_similarity_chunked(
            orgs_sub, no_ein_sub, ["city_stabrv", "cbsa"], "org_id", "name_long",
            chunk_col="city_stabrv", min_score=60,
        )
        # Exclude pairs where both orgs are already in the same city
        state_cbsa = state_cbsa[
            state_cbsa["city_name_long_x"] != state_cbsa["city_name_long_y"]
        ]
        logger.info(f"  state_cbsa:          {len(state_cbsa):,} pairs")
    else:
        state_cbsa = pd.DataFrame()
        logger.info("  state_cbsa:          skipped (no CBSA data)")

    logger.info("Creating state+county pairs (chunked by state) ...")
    no_cbsa_sub    = orgs_sub[orgs_sub["cbsa"].isna()]
    no_cbsa_no_ein = no_cbsa_sub[no_cbsa_sub["ein"].isna()]
    state_county = get_unique_matches_and_score_similarity_chunked(
        no_cbsa_sub, no_cbsa_no_ein, ["city_stabrv", "county_fips"], "org_id", "name_long",
        chunk_col="city_stabrv", min_score=60,
    )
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
    eligible_out: Path   = ELIGIBLE_OUT,
    matches_out: Path    = MATCHES_OUT,
) -> None:

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    logger.info("Stage 1: Building org comparison table ...")
    orgs = _load_orgs(orgs_path, addresses_path, city_path, counties_path)
    logger.info(f"  {len(orgs):,} org rows ready for matching")

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    logger.info("Stage 2: Creating match pairs ...")
    all_pairs = _create_pairs(orgs)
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
