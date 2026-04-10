"""
Build donation_matches_v1 and filer_matches_v3 by scanning raw donations and
cross-referencing against confirmed filers.

Reads:  data/processed/raw_donation_info.parquet
        data/processed/raw_filer_info.parquet
        data/processed/filter_prompts/filer_matches_v2.parquet
Writes: data/interim/donation_matches_v1.parquet
        data/processed/filter_prompts/filer_matches_v3.parquet

Pipeline:
  Stage 1 — Filter donations
    Match raw donations by keyword on recipient_name, cash_purpose,
    non_cash_purpose. Also flag donations whose xml_document_id belongs to a
    confirmed filer.

  Stage 2 — Expand donations by recipient EIN / address
    From keyword-matched donations, collect unique recipient EINs and addresses.
    Find additional donations sharing those EINs or addresses, then filter with a
    broader keyword set to keep only relevant ones.

  Stage 3 — Find new filers from donation XML IDs
    For each donation match type, collect xml_document_ids and pull the
    corresponding filers from raw_filer_info (excluding already-known filers).

  Stage 4 — Find new filers by recipient EIN / address
    Match raw filers against keyword-matched donation recipient EINs and
    addresses. Filter candidates by name/mission keywords, then EIN-expand.

  Stage 5 — Pull donations for new filers
    Collect xml_document_ids for all new filers and pull their donations from
    raw_donation_info.

Usage:
    python police_nonprofit_pipeline/6-build_donation_matches.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import (
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
)
from police_nonprofit_pipeline.old.cleaning import clean_ein, clean_recipient_ein

warnings.filterwarnings("ignore", category=UserWarning)  # regex alternation warnings

# ── Paths ─────────────────────────────────────────────────────────────────────

DONATIONS_PATH    = PROCESSED_DATA_DIR / "raw_donation_info.parquet"
FILERS_PATH       = PROCESSED_DATA_DIR / "raw_filer_info.parquet"
FILER_MATCHES_PATH = INTERIM_DATA_DIR / "filer_matches_v2.parquet"

DONATION_OUT_PATH = INTERIM_DATA_DIR / "donation_matches_v1.parquet"
FILER_OUT_PATH    = INTERIM_DATA_DIR / "filer_matches_v3.parquet"

# ── Address columns ───────────────────────────────────────────────────────────

DONATION_ADDR_COLS = [
    "recipient_address_street",
    "recipient_address_city",
    "recipient_address_state",
    "recipient_address_zip",
]
FILER_ADDR_COLS = ["street", "city", "state", "zip"]

# ── Match terms ───────────────────────────────────────────────────────────────

# Core terms used for the initial donation filter (high precision)
CORE_TERMS = [
    "POLICE",
    "SHERIFF",
    "LAW ENFORCEMENT",
    "TROOPER",
    "LAPD",
    "NYPD",
    "CPD",
    "BPD",
    r"\bCOPS?\b",
    r"(00|HUNDRED)\s?CLUB",
    r"(CRIME|CNME)[ -]?STOPPERS?",
]

# Common OCR / transcription typos — matched with word boundaries on names only
TYPO_TERMS = [
    "POLICEA", "POLLCE", "POLICED", "POLICEFIRE", "POHCE", "POIICE",
    "POUCE", "POLLICE", "PLICE", "POLTCE", "POLICING", "PLOICE",
    "SHENFF", "SHENFFS", "SHENITS", "SHERRIFFS", "SHERRIFS", "SHEHFFS",
    "SHERINFFS", "SHERNFFS",
    "LAWENFORCEMENT", "LAW ENFORECMENT", "LAW ENFORECEMENT", "LAW ENORCEMANT",
]

# Broader purpose keywords — used to filter EIN/address-expanded donations
PURPOSE_EXPANSION_TERMS = [
    r"\bCOPS?\b",
    "OFFICER",
    "PATROL",
    "CRIME",
    "TACTICAL",
    r"\bVEST\b",
    r"\bK9\s?\b",
    "CANINE",
]

# Broader name keywords — used to filter EIN/address-expanded donations
NAME_EXPANSION_TERMS = [
    r"\bCOPS?\b",
    "OFFICER",
    "PATROL",
    "CHIEFS",
    "CRIME",
    "SHIELD",
    "BLUE",
    "TACTICAL",
    r"\bK9\s?\b",
    "CANINE",
    r"(00|HUNDRED)\s?CLUB",
    r"(CRIME|CNME)\s?STOPPERS?",
    r"\bPAL\b",
    r"\bFOP\b",
    r"\bPBA\b",
] + [rf"\b{t}\b" for t in TYPO_TERMS]

# Broader filer name terms — used to filter newly discovered filers
FILER_NAME_EXPANSION_TERMS = [
    "K9", "CANINE", "OFFICER", "PATROL", "00 CLUB", "HUNDRED CLUB",
    "CRIME", "BLUE", "CHIEFS", r"\bPAL\b", r"\bPBA\b", r"\bFOP\b", "TACTICAL",
] + [rf"\b{t}\b" for t in TYPO_TERMS]

# Broader filer mission terms — used to filter newly discovered filers
FILER_MISSION_EXPANSION_TERMS = [
    "K9", "CANINE", "OFFICER", "PATROL", "00 CLUB", "HUNDRED CLUB",
    r"\bPBA\b", r"\bFOP\b",
]

CORE_PATTERN               = "|".join(CORE_TERMS)
PURPOSE_EXPANSION_PATTERN  = "|".join(PURPOSE_EXPANSION_TERMS)
NAME_EXPANSION_PATTERN     = "|".join(NAME_EXPANSION_TERMS)
FILER_NAME_PATTERN         = "|".join(FILER_NAME_EXPANSION_TERMS)
FILER_MISSION_PATTERN      = "|".join(FILER_MISSION_EXPANSION_TERMS)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _address_key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Concatenate address columns into a single lookup key.
    Returns NaN for rows with any null address field."""
    complete = df[cols].notna().all(axis=1)
    key = df[cols].fillna("").agg("|".join, axis=1)
    return key.where(complete, other=pd.NA)


def _contains(series: pd.Series, pattern: str) -> pd.Series:
    return series.str.upper().fillna("").str.contains(pattern, regex=True)


def _prep_donation_eins(donations: pd.DataFrame, filer_xml_to_ein: pd.Series) -> pd.Series:
    """Clean and mask donation recipient EINs that equal the filer's own EIN."""
    eins = donations["recipient_ein"].pipe(clean_ein)
    eins = clean_recipient_ein(donations.assign(recipient_ein=eins), filer_xml_to_ein, "recipient_ein")
    return eins.mask(eins == "")


# ── Main ──────────────────────────────────────────────────────────────────────

def build_donation_matches() -> None:

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info("Loading raw donations ...")
    donations = pd.read_parquet(DONATIONS_PATH)
    logger.info(f"  {len(donations):,} raw donations loaded")

    logger.info("Loading raw filer info ...")
    filers = pd.read_parquet(FILERS_PATH)
    logger.info(f"  {len(filers):,} raw filers loaded")

    logger.info(f"Loading confirmed filer matches ...")
    filer_matches = pd.read_parquet(FILER_MATCHES_PATH)
    known_xmls = set(filer_matches["xml_document_id"].dropna())
    logger.info(f"  {len(filer_matches):,} confirmed filers, {len(known_xmls):,} unique xml_document_ids")

    # Build xml → ein map from raw filers for EIN cleaning
    filer_xml_to_ein = (
        filers[["xml_document_id", "ein"]]
        .drop_duplicates("xml_document_id")
        .set_index("xml_document_id")["ein"]
        .pipe(clean_ein)
    )

    # ── Stage 1: Filter donations by keyword + known filer XMLs ──────────────
    logger.info("Stage 1: Filtering donations by keyword and known filer XMLs ...")

    donations["matched_by_recipient_name"] = _contains(donations["recipient_name"], CORE_PATTERN)
    donations["matched_by_cash_purpose"]   = _contains(donations["cash_purpose"],   CORE_PATTERN)
    donations["matched_by_non_cash_purpose"] = _contains(donations["non_cash_purpose"], CORE_PATTERN)
    donations["matched_by_filer"]          = donations["xml_document_id"].isin(known_xmls)

    match_cols = ["matched_by_recipient_name", "matched_by_cash_purpose",
                  "matched_by_non_cash_purpose", "matched_by_filer"]
    donation_matches = donations[donations[match_cols].any(axis=1)].copy()
    logger.info(f"  {len(donation_matches):,} donations matched in stage 1")

    # ── Stage 2: Expand by keyword-matched recipient EIN / address ────────────
    logger.info("Stage 2: Expanding donations by recipient EIN and address ...")

    # Clean EINs on matched donations
    donation_matches["recipient_ein"] = _prep_donation_eins(donation_matches, filer_xml_to_ein)

    keyword_mask = donation_matches[
        ["matched_by_recipient_name", "matched_by_cash_purpose", "matched_by_non_cash_purpose"]
    ].any(axis=1)
    keyword_donations = donation_matches[keyword_mask]

    match_eins      = set(keyword_donations["recipient_ein"].dropna())
    match_addr_keys = set(
        _address_key(keyword_donations, DONATION_ADDR_COLS).dropna()
    )
    logger.info(f"  Searching {len(match_eins):,} EINs and {len(match_addr_keys):,} addresses")

    # Clean EINs on all donations for lookup
    donations["recipient_ein"] = _prep_donation_eins(donations, filer_xml_to_ein)
    donations["_addr_key"]     = _address_key(donations, DONATION_ADDR_COLS)

    ein_match  = donations["recipient_ein"].isin(match_eins)
    addr_match = donations["_addr_key"].isin(match_addr_keys)
    new_mask   = (ein_match | addr_match) & ~donations["id"].isin(set(donation_matches["id"]))

    new_donations = donations[new_mask].copy()
    new_donations["matched_by_recipient_ein"]     = ein_match[new_mask]
    new_donations["matched_by_recipient_address"] = addr_match[new_mask]

    # Filter new donations with broader keyword set for relevance
    purpose_relevant = (
        _contains(new_donations["cash_purpose"],     PURPOSE_EXPANSION_PATTERN) |
        _contains(new_donations["non_cash_purpose"], PURPOSE_EXPANSION_PATTERN)
    )
    name_relevant = _contains(new_donations["recipient_name"], NAME_EXPANSION_PATTERN)
    new_donations = new_donations[purpose_relevant | name_relevant]
    logger.info(f"  {len(new_donations):,} additional relevant donations found via EIN/address")

    donation_matches = pd.concat([donation_matches, new_donations], ignore_index=True)
    for col in [c for c in donation_matches.columns if c.startswith("matched_by")]:
        donation_matches[col] = donation_matches[col].fillna(False)
    donations.drop(columns=["_addr_key"], inplace=True)
    logger.info(f"  {len(donation_matches):,} total donation matches after stage 2")

    # ── Stage 3: Find new filers from donation XML IDs ────────────────────────
    logger.info("Stage 3: Finding new filers by donation xml_document_id ...")

    xml_by_type = {
        "matched_by_recipient_name":    set(donation_matches.loc[donation_matches["matched_by_recipient_name"],    "xml_document_id"]),
        "matched_by_cash_purpose":      set(donation_matches.loc[donation_matches["matched_by_cash_purpose"],      "xml_document_id"]),
        "matched_by_non_cash_purpose":  set(donation_matches.loc[donation_matches["matched_by_non_cash_purpose"],  "xml_document_id"]),
        "matched_by_recipient_ein":     set(donation_matches.loc[donation_matches.get("matched_by_recipient_ein",  pd.Series(False, index=donation_matches.index)), "xml_document_id"]),
        "matched_by_recipient_address": set(donation_matches.loc[donation_matches.get("matched_by_recipient_address", pd.Series(False, index=donation_matches.index)), "xml_document_id"]),
    }

    new_filers_xml = filers[~filers["xml_document_id"].isin(known_xmls)].copy()
    for col, xml_set in xml_by_type.items():
        new_filers_xml[col] = new_filers_xml["xml_document_id"].isin(xml_set)

    stage3_mask = new_filers_xml[[c for c in xml_by_type]].any(axis=1)
    new_filers_xml = new_filers_xml[stage3_mask].copy()
    logger.info(f"  {len(new_filers_xml):,} new filers found via donation xml_document_id")

    # ── Stage 4: Find new filers by recipient EIN / address ───────────────────
    logger.info("Stage 4: Finding new filers by recipient EIN and address ...")

    already_found_xmls = known_xmls | set(new_filers_xml["xml_document_id"].dropna())
    remaining_filers   = filers[~filers["xml_document_id"].isin(already_found_xmls)].copy()

    remaining_filers["_addr_key"] = _address_key(remaining_filers, FILER_ADDR_COLS)

    filer_ein_match  = remaining_filers["ein"].pipe(clean_ein).isin(match_eins)
    filer_addr_match = remaining_filers["_addr_key"].isin(match_addr_keys)
    filer_candidates = remaining_filers[filer_ein_match | filer_addr_match].copy()
    filer_candidates["matched_by_recipient_ein"]     = filer_ein_match[filer_candidates.index]
    filer_candidates["matched_by_recipient_address"] = filer_addr_match[filer_candidates.index]
    logger.info(f"  {len(filer_candidates):,} filer candidates by EIN/address")

    # Filter candidates by broader keyword set on name/mission
    combined_name = (
        filer_candidates["trade_name"].fillna("") + " " + filer_candidates["name"].fillna("")
    ).str.upper()
    mission = filer_candidates["mission"].fillna("").str.upper()

    name_relevant    = combined_name.str.contains(FILER_NAME_PATTERN,    regex=True)
    mission_relevant = mission.str.contains(FILER_MISSION_PATTERN, regex=True)
    filer_candidates = filer_candidates[name_relevant | mission_relevant].copy()
    filer_candidates["matched_by_name"]    = name_relevant[filer_candidates.index]
    filer_candidates["matched_by_mission"] = mission_relevant[filer_candidates.index]
    logger.info(f"  {len(filer_candidates):,} candidates after keyword filter")

    # EIN-expand: pull same-EIN filers not yet captured
    candidate_eins = set(filer_candidates["ein"].pipe(clean_ein).dropna())
    all_found_xmls = already_found_xmls | set(filer_candidates["xml_document_id"].dropna())

    ein_extras = filers[
        filers["ein"].pipe(clean_ein).isin(candidate_eins) &
        ~filers["xml_document_id"].isin(all_found_xmls)
    ].copy()
    ein_extras["matched_by_ein_name"]    = False
    ein_extras["matched_by_ein_mission"] = True
    logger.info(f"  {len(ein_extras):,} additional filers via EIN expansion")

    new_filers_recip = pd.concat([filer_candidates, ein_extras], ignore_index=True)
    new_filers_recip.drop(columns=["_addr_key"], errors="ignore", inplace=True)

    # ── Stage 5: Pull donations for all new filers ────────────────────────────
    logger.info("Stage 5: Pulling donations for newly discovered filers ...")

    all_new_filers = pd.concat([new_filers_xml, new_filers_recip], ignore_index=True)
    new_filer_xmls = set(all_new_filers["xml_document_id"].dropna())

    existing_donation_ids = set(donation_matches["id"])
    new_filer_donations = donations[
        donations["xml_document_id"].isin(new_filer_xmls) &
        ~donations["id"].isin(existing_donation_ids)
    ].copy()
    new_filer_donations["matched_by_filer"]              = True
    new_filer_donations["matched_by_recipient_name"]     = False
    new_filer_donations["matched_by_cash_purpose"]       = False
    new_filer_donations["matched_by_non_cash_purpose"]   = False
    logger.info(f"  {len(new_filer_donations):,} additional donations from new filers")

    donation_matches = pd.concat([donation_matches, new_filer_donations], ignore_index=True)
    for col in [c for c in donation_matches.columns if c.startswith("matched_by")]:
        donation_matches[col] = donation_matches[col].fillna(False)

    # ── Assemble filer_matches_v3 ─────────────────────────────────────────────
    for col in [c for c in all_new_filers.columns if c.startswith("matched_by")]:
        all_new_filers[col] = all_new_filers[col].fillna(False)

    filer_matches_v3 = pd.concat([filer_matches, all_new_filers], ignore_index=True)

    # ── Write outputs ─────────────────────────────────────────────────────────
    DONATION_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FILER_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    donation_matches.to_parquet(DONATION_OUT_PATH, index=False)
    logger.success(f"Wrote {len(donation_matches):,} donation matches → {DONATION_OUT_PATH}")

    filer_matches_v3.to_parquet(FILER_OUT_PATH, index=False)
    logger.success(f"Wrote {len(filer_matches_v3):,} filer matches → {FILER_OUT_PATH}")


if __name__ == "__main__":
    build_donation_matches()
