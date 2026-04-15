"""
Create labeled org match pairs from old_orgs.csv for evaluation.

Reads:  data/external/old_orgs.csv
Writes: data/interim/org_pairs_and_matches/labeled_matches.parquet  — certain matches (above exact thresholds)
        data/interim/org_pairs_and_matches/labeled_pairs.parquet    — candidate pairs for review (eligible score range)

Applies the same seven blocking strategies as script 8, then uses the
composite_id column already present in old_orgs.csv to label each pair:
  true_match = True  if both orgs share the same composite_id
  true_match = False otherwise

labeled_matches columns:
  org_id_x/y, xml_document_id_x/y, raw_record_type_x/y, ein_x/y, name_long_x/y,
  match_basis, true_match

labeled_pairs columns:
  id_x/y, xml_document_id_x/y, raw_record_type_x/y, name_long_x/y, city_x/y, state_x/y,
  match_score, match_basis, true_match

Usage:
    python police_nonprofit_pipeline/modeling/create_labeled_pairs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, INTERIM_PAIRS_DIR
from police_nonprofit_pipeline.matching import (
    ELIGIBLE_THRESHOLDS,
    EXACT_THRESHOLDS,
    _filter_threshold,
    _normalize_city_cols,
    get_unique_matches,
    get_unique_matches_and_score_similarity,
    get_unique_matches_and_score_similarity_chunked,
)

# ── Paths ──────────────────────────────────────────────────────────────────────

INPUT_PATH   = EXTERNAL_DATA_DIR / "old_orgs.csv"
MATCHES_OUT  = INTERIM_PAIRS_DIR / "labeled_matches_old.parquet"
PAIRS_OUT    = INTERIM_PAIRS_DIR / "labeled_pairs_old.parquet"

COMPARISON_COLS = [
    "org_id", "xml_document_id", "name_long", "ein",
    "raw_record_type", "city_name_long", "city_stabrv",
    "county_fips", "cbsa",
]

DEDUP_COLS = ["name_long", "city_name_long", "city_stabrv", "ein"]

MATCHES_COLS = [
    "org_id_x", "xml_document_id_x", "raw_record_type_x", "ein_x", "name_long_x",
    "org_id_y", "xml_document_id_y", "raw_record_type_y", "ein_y", "name_long_y",
    "match_score", "match_basis", "true_match",
]

PAIRS_COLS = [
    "id_x", "xml_document_id_x", "raw_record_type_x", "name_long_x", "city_x", "state_x",
    "id_y", "xml_document_id_y", "raw_record_type_y", "name_long_y", "city_y", "state_y",
    "match_score", "match_basis", "true_match",
]


# ── Load and normalise ─────────────────────────────────────────────────────────

def _load(path: Path) -> pd.DataFrame:
    logger.info(f"Loading {path.name} ...")
    df = pd.read_csv(path)
    logger.info(f"  {len(df):,} rows")

    df = df.rename(columns={
        "id":              "org_id",
        "city_state_abrv": "city_stabrv",
    })

    # county_fips arrives as int (e.g. 34003); zero-pad to 5-digit string
    df["county_fips"] = (
        df["county_fips"]
        .astype("Int64")
        .astype(str)
        .str.zfill(5)
        .replace("<NA>", pd.NA)
    )

    # cbsa arrives as float (e.g. 35620.0); convert to plain integer string
    df["cbsa"] = (
        df["cbsa"]
        .astype("Int64")
        .astype(str)
        .replace("<NA>", pd.NA)
    )

    return df


# ── Pair creation (mirrors script 8) ──────────────────────────────────────────

def _create_pairs(orgs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    filers     = orgs[orgs["raw_record_type"] == "FILER"]
    recipients = orgs[orgs["raw_record_type"] == "RECIPIENT"]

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
        if not state_cbsa.empty and "city_name_long_x" in state_cbsa.columns:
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


# ── Labelling helpers ──────────────────────────────────────────────────────────

def _add_true_match(df: pd.DataFrame, composite_map: pd.Series) -> pd.DataFrame:
    df = df.copy()
    df["true_match"] = (
        df["org_id_x"].map(composite_map) == df["org_id_y"].map(composite_map)
    )
    return df


# ── Build labeled matches (mirrors get_true_matches) ──────────────────────────

def _build_labeled_matches(
    all_pairs: dict[str, pd.DataFrame],
    composite_map: pd.Series,
) -> pd.DataFrame:
    frames = []
    for key, threshold in EXACT_THRESHOLDS.items():
        df = all_pairs.get(key)
        if df is None or df.empty:
            continue
        if key == "exact_name_place":
            df = df.copy()
            df["match_score"] = 100
        filtered = _filter_threshold(df, low=threshold).copy()
        filtered["match_basis"] = key
        frames.append(filtered)

    if not frames:
        return pd.DataFrame(columns=MATCHES_COLS)

    matches = pd.concat(frames, ignore_index=True)
    # For exact_name_place, name_long is a blocking key so the merge produces a
    # single unsuffixed column instead of name_long_x/y. Fill the suffixed columns
    # from it so all rows share a consistent schema.
    if "name_long" in matches.columns:
        for suffix in ("_x", "_y"):
            col = f"name_long{suffix}"
            if col not in matches.columns:
                matches[col] = matches["name_long"]
            else:
                matches[col] = matches[col].fillna(matches["name_long"])
    matches = _add_true_match(matches, composite_map)
    matches = matches.drop_duplicates(subset=["org_id_x", "org_id_y"])
    present = [c for c in MATCHES_COLS if c in matches.columns]
    return matches[present]


# ── Build labeled pairs (mirrors get_eligible_pairs) ──────────────────────────

def _build_labeled_pairs(
    all_pairs: dict[str, pd.DataFrame],
    composite_map: pd.Series,
) -> pd.DataFrame:
    frames = []
    for key, (low, high) in ELIGIBLE_THRESHOLDS.items():
        df = all_pairs.get(key)
        if df is None or df.empty:
            continue
        filtered = _filter_threshold(_normalize_city_cols(df), low=low, high=high).copy()
        filtered["match_basis"] = key
        frames.append(filtered)

    if not frames:
        return pd.DataFrame(columns=PAIRS_COLS)

    pairs = pd.concat(frames, ignore_index=True)
    pairs = _add_true_match(pairs, composite_map)
    pairs = pairs.rename(columns={
        "org_id_x":         "id_x",
        "org_id_y":         "id_y",
        "city_name_long_x": "city_x",
        "city_name_long_y": "city_y",
        "city_stabrv_x":    "state_x",
        "city_stabrv_y":    "state_y",
    })
    present = [c for c in PAIRS_COLS if c in pairs.columns]
    return pairs[present]


# ── Main ───────────────────────────────────────────────────────────────────────

def create_labeled_pairs(
    input_path: Path  = INPUT_PATH,
    matches_out: Path = MATCHES_OUT,
    pairs_out: Path   = PAIRS_OUT,
) -> None:
    orgs = _load(input_path)

    composite_map = orgs.drop_duplicates("org_id").set_index("org_id")["composite_id"]

    # Trim to blocking columns only so merged pair DataFrames have no name/city/state
    # columns that would collide with the renamed output columns (name_x, city_x, state_x).
    orgs_cmp = orgs[COMPARISON_COLS].copy()

    logger.info("Creating match pairs ...")
    all_pairs = _create_pairs(orgs_cmp)
    total = sum(len(df) for df in all_pairs.values())
    logger.info(f"  {total:,} total candidate pairs")

    logger.info("Building labeled matches ...")
    matches = _build_labeled_matches(all_pairs, composite_map)
    logger.info(f"  {matches['true_match'].sum():,} true / {(~matches['true_match']).sum():,} false")

    logger.info("Building labeled pairs ...")
    pairs = _build_labeled_pairs(all_pairs, composite_map)
    logger.info(f"  {pairs['true_match'].sum():,} true / {(~pairs['true_match']).sum():,} false")

    INTERIM_PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(matches_out, index=False)
    logger.success(f"Wrote {len(matches):,} labeled matches → {matches_out}")
    pairs.to_parquet(pairs_out, index=False)
    logger.success(f"Wrote {len(pairs):,} labeled pairs → {pairs_out}")


if __name__ == "__main__":
    create_labeled_pairs()
