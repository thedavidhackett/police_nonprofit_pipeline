"""
Find law-enforcement-related donations and expand the filer match set.

Reads:  data/processed/raw_donation_info.parquet
        data/processed/raw_filer_info.parquet
        data/interim/filer_matches_v1.parquet
Writes: data/interim/donation_matches_v1.parquet
        data/interim/filer_matches_v2.parquet

Pipeline (mirrors notebooks 3.7 – 3.10):

  Stage 1 — Filter donations (3.7)
    Match raw donations by keyword on recipient_name, cash_purpose,
    non_cash_purpose. Also flag donations whose xml_document_id belongs to a
    confirmed filer.

  Stage 2 — Expand donations by recipient EIN / address (3.8)
    From keyword-matched donations, collect unique recipient EINs and addresses.
    Find additional donations sharing those EINs or addresses, then filter with
    a broader keyword set to keep only relevant ones.

  Stage 3 — Find new filers from donation XML IDs (3.9)
    For each donation match type, collect xml_document_ids and pull the
    corresponding filers from raw_filer_info (excluding already-known filers).

  Stage 4 — Find new filers by recipient EIN / address (3.10)
    Match raw filers against keyword-matched donation recipient EINs and
    addresses. Filter candidates by name/mission keywords, then EIN-expand.
    Pull donations for all newly discovered filers.

Usage:
    python police_nonprofit_pipeline/4-find_donations_and_donors.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from police_nonprofit_pipeline.old.cleaning import clean_ein, clean_recipient_ein

warnings.filterwarnings("ignore", category=UserWarning)  # regex alternation warnings

# ── Paths ─────────────────────────────────────────────────────────────────────

DONATIONS_PATH     = PROCESSED_DATA_DIR / "raw_donation_info.parquet"
FILERS_PATH        = PROCESSED_DATA_DIR / "raw_filer_info.parquet"
FILER_MATCHES_PATH = INTERIM_DATA_DIR   / "filer_matches_v1.parquet"

DONATION_OUT_PATH  = INTERIM_DATA_DIR   / "donation_matches_v1.parquet"
FILER_OUT_PATH     = INTERIM_DATA_DIR   / "filer_matches_v2.parquet"

# ── Address columns ───────────────────────────────────────────────────────────

DONATION_ADDR_COLS = [
    "recipient_address_street",
    "recipient_address_city",
    "recipient_address_state",
    "recipient_address_zip",
]
FILER_ADDR_COLS = ["street", "city", "state", "zip"]

# ── Match terms ───────────────────────────────────────────────────────────────

# Core terms for the initial donation keyword filter (3.7)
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

# OCR / transcription typos — word-boundary matched on names only (3.8)
TYPO_TERMS = [
    "POLICEA", "POLLCE", "POLICED", "POLICEFIRE", "POHCE", "POIICE",
    "POUCE", "POLLICE", "PLICE", "POLTCE", "POLICING", "PLOICE",
    "SHENFF", "SHENFFS", "SHENITS", "SHERRIFFS", "SHERRIFS", "SHEHFFS",
    "SHERINFFS", "SHERNFFS",
    "LAWENFORCEMENT", "LAW ENFORECMENT", "LAW ENFORECEMENT", "LAW ENORCEMANT",
]

# Broader purpose keywords for EIN/address-expanded donations (3.8)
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

# Broader name keywords for EIN/address-expanded donations (3.8)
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

# Name keywords for newly discovered filers (3.10)
FILER_NAME_EXPANSION_TERMS = [
    "K9", "CANINE", "OFFICER", "PATROL",
    "00 CLUB", "HUNDRED CLUB", "CRIME", "BLUE", "CHIEFS",
    r"\bPAL\b", r"\bPBA\b", r"\bFOP\b", "TACTICAL",
] + [rf"\b{t}\b" for t in TYPO_TERMS]

# Mission keywords for newly discovered filers (3.10)
FILER_MISSION_EXPANSION_TERMS = [
    "K9", "CANINE", "OFFICER", "PATROL",
    "00 CLUB", "HUNDRED CLUB",
    r"\bPBA\b", r"\bFOP\b",
]

CORE_PATTERN              = "|".join(CORE_TERMS)
PURPOSE_EXPANSION_PATTERN = "|".join(PURPOSE_EXPANSION_TERMS)
NAME_EXPANSION_PATTERN    = "|".join(NAME_EXPANSION_TERMS)
FILER_NAME_PATTERN        = "|".join(FILER_NAME_EXPANSION_TERMS)
FILER_MISSION_PATTERN     = "|".join(FILER_MISSION_EXPANSION_TERMS)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _contains(series: pd.Series, pattern: str) -> pd.Series:
    return series.str.upper().fillna("").str.contains(pattern, regex=True)


def _address_key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Single composite key for address lookup; NaN if any field is null or empty."""
    complete = (df[cols].notna() & (df[cols] != "")).all(axis=1)
    # Vectorized concatenation — avoid row-wise agg on large DataFrames
    key = df[cols[0]].fillna("")
    for col in cols[1:]:
        key = key + "|" + df[col].fillna("")
    return key.where(complete, other=pd.NA)


def _prep_eins(donations: pd.DataFrame, filers: pd.DataFrame) -> pd.Series:
    """Clean donation recipient EINs and mask any that equal the filer's own EIN."""
    eins = donations["recipient_ein"].pipe(clean_ein)
    eins = clean_recipient_ein(donations.assign(recipient_ein=eins), filers[["xml_document_id", "ein"]], "recipient_ein")
    return eins.mask(eins == "")


# ── Main ──────────────────────────────────────────────────────────────────────

def find_donations_and_donors() -> None:

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info("Loading raw donations ...")
    donations = pd.read_parquet(DONATIONS_PATH)
    logger.info(f"  {len(donations):,} raw donations")

    logger.info("Loading raw filer info ...")
    filers = pd.read_parquet(FILERS_PATH)
    logger.info(f"  {len(filers):,} raw filers")

    logger.info("Loading confirmed filer matches ...")
    filer_matches = pd.read_parquet(FILER_MATCHES_PATH)
    known_xmls = set(filer_matches["xml_document_id"].dropna())
    # Only use directly-matched filers (not EIN-expanded) to flag matched_by_filer
    # on donations — EIN-expanded rows can include large unrelated orgs that happen
    # to share an EIN, which would pull in millions of irrelevant donations.
    direct_match_xmls = set(
        filer_matches.loc[~filer_matches["matched_by_filer_ein"], "xml_document_id"].dropna()
    )
    logger.info(
        f"  {len(filer_matches):,} confirmed filers, {len(known_xmls):,} unique XMLs "
        f"({len(direct_match_xmls):,} direct matches)"
    )


    # ── Stage 1: Filter donations by keyword + known filer XMLs (3.7) ─────────
    logger.info("Stage 1: Filtering donations by keyword and known filer XMLs ...")

    donations["matched_by_recipient_name"]    = _contains(donations["recipient_name"], CORE_PATTERN)
    donations["matched_by_cash_purpose"]      = _contains(donations["cash_purpose"],   CORE_PATTERN)
    donations["matched_by_non_cash_purpose"]  = _contains(donations["non_cash_purpose"], CORE_PATTERN)
    donations["matched_by_filer"]             = donations["xml_document_id"].isin(direct_match_xmls)

    match_cols = [
        "matched_by_recipient_name", "matched_by_cash_purpose",
        "matched_by_non_cash_purpose", "matched_by_filer",
    ]
    donation_matches = donations[donations[match_cols].any(axis=1)].copy()
    logger.info(f"  {len(donation_matches):,} donations matched")

    # ── Stage 2: Expand by keyword-matched recipient EIN / address (3.8) ──────
    logger.info("Stage 2: Expanding donations by recipient EIN and address ...")

    donation_matches["recipient_ein"] = _prep_eins(donation_matches, filers)

    keyword_mask = donation_matches[[
        "matched_by_recipient_name", "matched_by_cash_purpose", "matched_by_non_cash_purpose",
    ]].any(axis=1)
    keyword_donations = donation_matches[keyword_mask]

    match_eins      = {e for e in keyword_donations["recipient_ein"].dropna() if e}
    match_addr_keys = {a for a in _address_key(keyword_donations, DONATION_ADDR_COLS).dropna() if a}
    logger.info(f"  Searching {len(match_eins):,} EINs and {len(match_addr_keys):,} addresses")

    # For the full-dataset scan we only need EIN format consistency for set
    # lookup — skip the expensive clean_recipient_ein cross-reference.
    ein_hit  = donations["recipient_ein"].pipe(clean_ein).isin(match_eins)
    donations["_addr_key"] = _address_key(donations, DONATION_ADDR_COLS)
    addr_hit = donations["_addr_key"].isin(match_addr_keys)
    new_mask = (ein_hit | addr_hit) & ~donations["id"].isin(set(donation_matches["id"]))

    new_donations = donations[new_mask].copy()
    new_donations["matched_by_recipient_ein"]     = ein_hit[new_mask]
    new_donations["matched_by_recipient_address"] = addr_hit[new_mask]

    # Filter with broader keywords for relevance
    purpose_relevant = (
        _contains(new_donations["cash_purpose"],     PURPOSE_EXPANSION_PATTERN) |
        _contains(new_donations["non_cash_purpose"], PURPOSE_EXPANSION_PATTERN)
    )
    name_relevant = _contains(new_donations["recipient_name"], NAME_EXPANSION_PATTERN)
    new_donations = new_donations[purpose_relevant | name_relevant]
    logger.info(f"  {len(new_donations):,} additional relevant donations via EIN/address")

    donation_matches = pd.concat([donation_matches, new_donations], ignore_index=True)
    for col in [c for c in donation_matches.columns if c.startswith("matched_by")]:
        donation_matches[col] = donation_matches[col].fillna(False)
    donations.drop(columns=["_addr_key"], inplace=True)
    logger.info(f"  {len(donation_matches):,} total donation matches after stage 2")

    # ── Stage 3: Find new filers from donation XML IDs (3.9) ──────────────────
    logger.info("Stage 3: Finding new filers by donation xml_document_id ...")

    def _xml_set(col: str) -> set:
        mask = donation_matches.get(col, pd.Series(False, index=donation_matches.index))
        return set(donation_matches.loc[mask, "xml_document_id"])

    xml_by_type = {
        "matched_by_recipient_name":    _xml_set("matched_by_recipient_name"),
        "matched_by_cash_purpose":      _xml_set("matched_by_cash_purpose"),
        "matched_by_non_cash_purpose":  _xml_set("matched_by_non_cash_purpose"),
        "matched_by_recipient_ein":     _xml_set("matched_by_recipient_ein"),
        "matched_by_recipient_address": _xml_set("matched_by_recipient_address"),
    }

    new_filers_xml = filers[~filers["xml_document_id"].isin(known_xmls)].copy()
    for col, xml_set in xml_by_type.items():
        new_filers_xml[col] = new_filers_xml["xml_document_id"].isin(xml_set)

    new_filers_xml = new_filers_xml[new_filers_xml[list(xml_by_type)].any(axis=1)].copy()
    logger.info(f"  {len(new_filers_xml):,} new filers found via donation XML IDs")

    # ── Stage 4: Find new filers by recipient EIN / address (3.10) ────────────
    logger.info("Stage 4: Finding new filers by recipient EIN and address ...")

    found_xmls     = known_xmls | set(new_filers_xml["xml_document_id"].dropna())
    remaining      = filers[~filers["xml_document_id"].isin(found_xmls)].copy()
    remaining["_addr_key"] = _address_key(remaining, FILER_ADDR_COLS)

    filer_ein_hit  = remaining["ein"].pipe(clean_ein).isin(match_eins)
    filer_addr_hit = remaining["_addr_key"].isin(match_addr_keys)
    candidates     = remaining[filer_ein_hit | filer_addr_hit].copy()
    candidates["matched_by_recipient_ein"]     = filer_ein_hit[candidates.index]
    candidates["matched_by_recipient_address"] = filer_addr_hit[candidates.index]
    logger.info(f"  {len(candidates):,} filer candidates by EIN/address")

    # Filter by broader name / mission keywords
    combined_name = (
        candidates["trade_name"].fillna("") + " " + candidates["name"].fillna("")
    ).str.upper()
    mission = candidates["mission"].fillna("").str.upper()

    name_relevant    = combined_name.str.contains(FILER_NAME_PATTERN,    regex=True)
    mission_relevant = mission.str.contains(FILER_MISSION_PATTERN, regex=True)
    candidates = candidates[name_relevant | mission_relevant].copy()
    candidates["matched_by_name"]    = name_relevant[candidates.index]
    candidates["matched_by_mission"] = mission_relevant[candidates.index]
    logger.info(f"  {len(candidates):,} candidates after keyword filter")

    # EIN-expand candidates
    candidate_eins = {e for e in candidates["ein"].pipe(clean_ein).dropna() if e}
    all_found_xmls = found_xmls | set(candidates["xml_document_id"].dropna())
    ein_extras = filers[
        filers["ein"].pipe(clean_ein).isin(candidate_eins) &
        ~filers["xml_document_id"].isin(all_found_xmls)
    ].copy()
    ein_extras["matched_by_ein_name"]    = False
    ein_extras["matched_by_ein_mission"] = True
    logger.info(f"  {len(ein_extras):,} additional filers via EIN expansion")

    new_filers_recip = pd.concat(
        [candidates, ein_extras], ignore_index=True
    ).drop(columns=["_addr_key"], errors="ignore")

    # Pull donations for all new filers
    all_new_filers = pd.concat([new_filers_xml, new_filers_recip], ignore_index=True)
    candidate_filer_xmls = set(new_filers_recip["xml_document_id"].dropna())

    existing_ids = set(donation_matches["id"])
    new_filer_donations = donations[
        donations["xml_document_id"].isin(candidate_filer_xmls) &
        ~donations["id"].isin(existing_ids)
    ].copy()
    new_filer_donations["matched_by_filer"]             = True
    new_filer_donations["matched_by_recipient_name"]    = False
    new_filer_donations["matched_by_cash_purpose"]      = False
    new_filer_donations["matched_by_non_cash_purpose"]  = False
    logger.info(f"  {len(new_filer_donations):,} additional donations from new filers")

    donation_matches = pd.concat([donation_matches, new_filer_donations], ignore_index=True)
    for col in [c for c in donation_matches.columns if c.startswith("matched_by")]:
        donation_matches[col] = donation_matches[col].fillna(False)

    # ── Assemble filer_matches_v2 ──────────────────────────────────────────────
    for col in [c for c in all_new_filers.columns if c.startswith("matched_by")]:
        all_new_filers[col] = all_new_filers[col].fillna(False)

    filer_matches_v2 = pd.concat([filer_matches, all_new_filers], ignore_index=True)

    # ── Write outputs ──────────────────────────────────────────────────────────
    DONATION_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FILER_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    donation_matches.to_parquet(DONATION_OUT_PATH, index=False)
    logger.success(f"Wrote {len(donation_matches):,} donation matches → {DONATION_OUT_PATH}")

    filer_matches_v2.to_parquet(FILER_OUT_PATH, index=False)
    logger.success(f"Wrote {len(filer_matches_v2):,} filer matches → {FILER_OUT_PATH}")


if __name__ == "__main__":
    find_donations_and_donors()
