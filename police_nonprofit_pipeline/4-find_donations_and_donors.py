"""
Find law-enforcement-related donations and expand the filer match set.

Reads:  data/processed/raw_donation_info.parquet   (all batches; batch_is_new flag)
        data/processed/raw_filer_info.parquet        (all batches; batch_is_new flag)
        data/interim/filer_matches_v1.parquet        (match_is_new flag)
        data/external/ein_blacklist.csv
        data/foundations_old/orgs.parquet            (xml_document_ids to exclude from new filer discovery)
        data/foundations_old/donations.parquet       (grant keys to exclude from new donation matches)
Writes: data/interim/donation_matches_v1.parquet
        data/interim/filer_matches_v2.parquet

Pipeline:

  Stage A — New donations for old-batch filers
    Old-batch filers (match_is_new=False) that matched by name, mission,
    ein_name, or ein_mission have new-batch donations (batch_is_new=True)
    pulled in.  These are marked matched_by_filer=True.

  Stage B — All donations for new filers
    New filers (match_is_new=True) from filer_matches_v1 have ALL their
    donations pulled in (both old and new batches).
    These are marked matched_by_filer=True.

  Stage 1 — Keyword filter on new-batch donations
    Match raw new-batch donations by keyword on recipient_name, cash_purpose,
    non_cash_purpose. Donations whose recipient EIN is in the blacklist are
    removed before further processing.

  Stage 2 — Expand donations by recipient EIN / address
    From keyword-matched donations, collect unique recipient EINs and addresses.
    Find additional donations (from all batches) sharing those EINs or addresses,
    then filter with a broader keyword set to keep only relevant ones.

  Stage 3 — Find new filers from donation XML IDs
    For each donation match type, collect xml_document_ids and pull the
    corresponding filers from raw_filer_info (excluding already-known filers).

  Stage 4 — Find new filers by recipient EIN / address
    Match ALL raw filers (both batches) against keyword-matched donation
    recipient EINs and addresses. Filter candidates by name/mission keywords,
    then EIN-expand. Pull all donations for newly discovered filers.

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
from police_nonprofit_pipeline.cleaning import clean_ein, clean_recipient_ein

warnings.filterwarnings("ignore", category=UserWarning)  # regex alternation warnings

# ── Paths ─────────────────────────────────────────────────────────────────────

DONATIONS_PATH     = PROCESSED_DATA_DIR / "raw_donation_info.parquet"
FILERS_PATH        = PROCESSED_DATA_DIR / "raw_filer_info.parquet"
FILER_MATCHES_PATH = INTERIM_DATA_DIR   / "filer_matches_v1.parquet"
BLACKLIST_PATH     = _PROJ_ROOT / "data" / "external" / "ein_blacklist.csv"

DONATION_OUT_PATH  = INTERIM_DATA_DIR   / "donation_matches_v1.parquet"
FILER_OUT_PATH     = INTERIM_DATA_DIR   / "filer_matches_v2.parquet"

OLD_ORGS_PATH      = _PROJ_ROOT / "data" / "foundations_old" / "orgs.parquet"
OLD_DONATIONS_PATH = _PROJ_ROOT / "data" / "foundations_old" / "donations.parquet"

# ── Address columns ───────────────────────────────────────────────────────────

DONATION_ADDR_COLS = [
    "recipient_address_street",
    "recipient_address_city",
    "recipient_address_state",
    "recipient_address_zip",
]
FILER_ADDR_COLS = ["street", "city", "state", "zip"]

# ── Match columns that qualify an old-batch filer for Stage A ─────────────────

OLD_FILER_STAGE_A_COLS = [
    "matched_by_name",
    "matched_by_mission",
    "matched_by_ein_name",
    "matched_by_ein_mission",
]

# ── Match terms ───────────────────────────────────────────────────────────────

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

TYPO_TERMS = [
    "POLICEA", "POLLCE", "POLICED", "POLICEFIRE", "POHCE", "POIICE",
    "POUCE", "POLLICE", "PLICE", "POLTCE", "POLICING", "PLOICE",
    "SHENFF", "SHENFFS", "SHENITS", "SHERRIFFS", "SHERRIFS", "SHEHFFS",
    "SHERINFFS", "SHERNFFS",
    "LAWENFORCEMENT", "LAW ENFORECMENT", "LAW ENFORECEMENT", "LAW ENORCEMANT",
]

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

FILER_NAME_EXPANSION_TERMS = [
    "K9", "CANINE", "OFFICER", "PATROL",
    "00 CLUB", "HUNDRED CLUB", "CRIME", "BLUE", "CHIEFS",
    r"\bPAL\b", r"\bPBA\b", r"\bFOP\b", "TACTICAL",
] + [rf"\b{t}\b" for t in TYPO_TERMS]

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
    key = df[cols[0]].fillna("")
    for col in cols[1:]:
        key = key + "|" + df[col].fillna("")
    return key.where(complete, other=pd.NA)


def _prep_eins(donations: pd.DataFrame, filers: pd.DataFrame) -> pd.Series:
    """Clean donation recipient EINs and mask any that equal the filer's own EIN."""
    eins = donations["recipient_ein"].pipe(clean_ein)
    eins = clean_recipient_ein(
        donations.assign(recipient_ein=eins),
        filers[["xml_document_id", "ein"]],
        "recipient_ein",
    )
    return eins.mask(eins == "")


def _load_blacklist(path: Path) -> set[str]:
    if not path.exists():
        logger.warning(f"Blacklist not found at {path} — blacklist step skipped")
        return set()
    bl = pd.read_csv(path)
    eins = bl["ein"].dropna().astype(str).str.strip().tolist()
    logger.info(f"  Loaded {len(eins):,} blacklisted EINs")
    return set(eins)


def _blank_donation_match_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all matched_by_* donation columns exist; fill missing with False."""
    for col in [
        "matched_by_recipient_name", "matched_by_cash_purpose",
        "matched_by_non_cash_purpose", "matched_by_filer",
        "matched_by_recipient_ein", "matched_by_recipient_address",
    ]:
        if col not in df.columns:
            df[col] = False
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def find_donations_and_donors() -> None:

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info("Loading raw donations ...")
    donations = pd.read_parquet(DONATIONS_PATH)
    logger.info(f"  {len(donations):,} raw donations "
                f"({donations['batch_is_new'].sum():,} new-batch)")

    logger.info("Loading raw filer info ...")
    filers = pd.read_parquet(FILERS_PATH)
    logger.info(f"  {len(filers):,} raw filers "
                f"({filers['batch_is_new'].sum():,} new-batch)")

    logger.info("Loading confirmed filer matches ...")
    filer_matches = pd.read_parquet(FILER_MATCHES_PATH)
    old_matches = filer_matches[~filer_matches["match_is_new"]]
    new_matches = filer_matches[filer_matches["match_is_new"]]
    logger.info(
        f"  {len(filer_matches):,} confirmed filers "
        f"({len(old_matches):,} old-batch, {len(new_matches):,} new)"
    )

    logger.info("Loading foundations_old orgs and donations (for deduplication) ...")
    old_org_xmls = set(
        pd.read_parquet(OLD_ORGS_PATH, columns=["xml_document_id"])
        ["xml_document_id"].astype(str)
    )
    _old_d = pd.read_parquet(OLD_DONATIONS_PATH, columns=["xml_document_id", "grant_id_raw"])
    old_donation_keys = set(zip(
        _old_d["xml_document_id"].astype(str),
        _old_d["grant_id_raw"].astype(str),
    ))
    del _old_d
    logger.info(f"  {len(old_org_xmls):,} old org xml_document_ids to exclude from filer discovery")
    logger.info(f"  {len(old_donation_keys):,} old donation (xml_document_id, grant_id) keys to exclude")

    # known_xmls: xml_document_ids already handled — either in filer_matches_v1 or
    # already in foundations_old.  Stages 3 & 4 use this to avoid re-discovering
    # old-pipeline filers.
    known_xmls = set(filer_matches["xml_document_id"].dropna()) | old_org_xmls

    logger.info("Loading EIN blacklist ...")
    blacklist = _load_blacklist(BLACKLIST_PATH)

    new_batch_donations = donations[donations["batch_is_new"]]

    # ── Stage A: new donations for old-batch filers ───────────────────────────
    logger.info("Stage A: pulling new-batch donations for old-batch filers ...")

    stage_a_cols = [c for c in OLD_FILER_STAGE_A_COLS if c in old_matches.columns]
    stage_a_filer_mask = old_matches[stage_a_cols].any(axis=1)
    stage_a_xmls = set(old_matches.loc[stage_a_filer_mask, "xml_document_id"].dropna())
    logger.info(f"  {len(stage_a_xmls):,} old-batch filer XMLs qualified for Stage A")

    stage_a = new_batch_donations[
        new_batch_donations["xml_document_id"].isin(stage_a_xmls)
    ].copy()
    stage_a = _blank_donation_match_cols(stage_a)
    stage_a["matched_by_filer"] = True
    logger.info(f"  {len(stage_a):,} new-batch donations from old-batch filers")

    # ── Stage B: all donations for new filers ─────────────────────────────────
    logger.info("Stage B: pulling all donations for new filers ...")

    new_filer_xmls = set(new_matches["xml_document_id"].dropna())
    stage_b = donations[donations["xml_document_id"].isin(new_filer_xmls)].copy()
    stage_b = _blank_donation_match_cols(stage_b)
    stage_b["matched_by_filer"] = True
    logger.info(f"  {len(stage_b):,} donations from new filers")

    already_matched_ids = set(stage_a["id"]) | set(stage_b["id"])

    # ── Stage 1: keyword filter on new-batch donations ────────────────────────
    logger.info("Stage 1: keyword-filtering new-batch donations ...")

    stage1_pool = new_batch_donations[
        ~new_batch_donations["id"].isin(already_matched_ids)
    ].copy()

    stage1_pool["matched_by_recipient_name"]   = _contains(stage1_pool["recipient_name"],   CORE_PATTERN)
    stage1_pool["matched_by_cash_purpose"]     = _contains(stage1_pool["cash_purpose"],     CORE_PATTERN)
    stage1_pool["matched_by_non_cash_purpose"] = _contains(stage1_pool["non_cash_purpose"], CORE_PATTERN)
    stage1_pool["matched_by_filer"]            = False

    keyword_match_cols = [
        "matched_by_recipient_name", "matched_by_cash_purpose", "matched_by_non_cash_purpose",
    ]
    keyword_matched = stage1_pool[stage1_pool[keyword_match_cols].any(axis=1)].copy()
    logger.info(f"  {len(keyword_matched):,} donations matched by keyword")

    # Blacklist filter: remove keyword-matched donations with a blacklisted recipient EIN
    if blacklist:
        cleaned_eins = keyword_matched["recipient_ein"].pipe(clean_ein)
        blacklisted = cleaned_eins.isin(blacklist)
        keyword_matched = keyword_matched[~blacklisted]
        logger.info(
            f"  {blacklisted.sum():,} donations removed by EIN blacklist; "
            f"{len(keyword_matched):,} remain"
        )

    donation_matches = pd.concat([stage_a, stage_b, keyword_matched], ignore_index=True)
    logger.info(f"  {len(donation_matches):,} total donation matches after Stage 1")

    # ── Stage 2: expand by keyword-matched recipient EIN / address ────────────
    logger.info("Stage 2: expanding donations by recipient EIN and address ...")

    # Clean EINs on keyword-matched subset only (expensive cross-reference)
    keyword_matched_with_eins = keyword_matched.copy()
    keyword_matched_with_eins["recipient_ein"] = _prep_eins(keyword_matched_with_eins, filers)

    match_eins = {
        e for e in keyword_matched_with_eins["recipient_ein"].dropna() if e
    }
    match_addr_keys = {
        a for a in _address_key(keyword_matched_with_eins, DONATION_ADDR_COLS).dropna() if a
    }
    logger.info(f"  Searching {len(match_eins):,} EINs and {len(match_addr_keys):,} addresses")

    # Search all donations (both batches) for EIN/address hits
    ein_hit  = donations["recipient_ein"].pipe(clean_ein).isin(match_eins)
    donations["_addr_key"] = _address_key(donations, DONATION_ADDR_COLS)
    addr_hit = donations["_addr_key"].isin(match_addr_keys)
    new_mask = (ein_hit | addr_hit) & ~donations["id"].isin(set(donation_matches["id"]))

    new_donations = donations[new_mask].copy()
    new_donations["matched_by_recipient_ein"]     = ein_hit[new_mask]
    new_donations["matched_by_recipient_address"] = addr_hit[new_mask]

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
    logger.info(f"  {len(donation_matches):,} total donation matches after Stage 2")

    # ── Stage 3: find new filers from donation XML IDs ────────────────────────
    logger.info("Stage 3: finding new filers by donation xml_document_id ...")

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

    # ── Stage 4: find new filers by recipient EIN / address ───────────────────
    logger.info("Stage 4: finding new filers by recipient EIN and address ...")

    # Search ALL filers (both old and new batches) not already known
    found_xmls = known_xmls | set(new_filers_xml["xml_document_id"].dropna())
    remaining  = filers[~filers["xml_document_id"].isin(found_xmls)].copy()
    remaining["_addr_key"] = _address_key(remaining, FILER_ADDR_COLS)

    filer_ein_hit  = remaining["ein"].pipe(clean_ein).isin(match_eins)
    filer_addr_hit = remaining["_addr_key"].isin(match_addr_keys)
    candidates     = remaining[filer_ein_hit | filer_addr_hit].copy()
    candidates["matched_by_recipient_ein"]     = filer_ein_hit[candidates.index]
    candidates["matched_by_recipient_address"] = filer_addr_hit[candidates.index]
    logger.info(
        f"  {len(candidates):,} filer candidates by EIN/address "
        f"({(~candidates['batch_is_new']).sum():,} from old batches)"
    )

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

    # EIN-expand candidates (searching all filers, both batches)
    candidate_eins = {e for e in candidates["ein"].pipe(clean_ein).dropna() if e}
    all_found_xmls = found_xmls | set(candidates["xml_document_id"].dropna())
    ein_extras = filers[
        filers["ein"].pipe(clean_ein).isin(candidate_eins) &
        ~filers["xml_document_id"].isin(all_found_xmls)
    ].copy()
    # Build per-EIN flags from candidates so expanded rows know why their EIN qualified
    cand_eins_by_name    = set(candidates.loc[candidates["matched_by_name"],    "ein"].pipe(clean_ein).dropna())
    cand_eins_by_mission = set(candidates.loc[candidates["matched_by_mission"], "ein"].pipe(clean_ein).dropna())
    ein_extras_cleaned   = ein_extras["ein"].pipe(clean_ein)
    ein_extras["matched_by_ein_name"]    = ein_extras_cleaned.isin(cand_eins_by_name)
    ein_extras["matched_by_ein_mission"] = ein_extras_cleaned.isin(cand_eins_by_mission)
    logger.info(f"  {len(ein_extras):,} additional filers via EIN expansion")

    new_filers_recip = pd.concat(
        [candidates, ein_extras], ignore_index=True
    ).drop(columns=["_addr_key"], errors="ignore")

    # Pull ALL donations for newly discovered filers (both batches)
    all_new_filers        = pd.concat([new_filers_xml, new_filers_recip], ignore_index=True)
    candidate_filer_xmls  = set(new_filers_recip["xml_document_id"].dropna())
    existing_ids          = set(donation_matches["id"])

    new_filer_donations = donations[
        donations["xml_document_id"].isin(candidate_filer_xmls) &
        ~donations["id"].isin(existing_ids)
    ].copy()
    new_filer_donations = _blank_donation_match_cols(new_filer_donations)
    new_filer_donations["matched_by_filer"] = True
    logger.info(f"  {len(new_filer_donations):,} additional donations from Stage 4 filers")

    donation_matches = pd.concat([donation_matches, new_filer_donations], ignore_index=True)
    for col in [c for c in donation_matches.columns if c.startswith("matched_by")]:
        donation_matches[col] = donation_matches[col].fillna(False)

    # ── Assemble filer_matches_v2 ──────────────────────────────────────────────
    for col in [c for c in all_new_filers.columns if c.startswith("matched_by")]:
        all_new_filers[col] = all_new_filers[col].fillna(False)

    filer_matches_v2 = pd.concat([filer_matches, all_new_filers], ignore_index=True)

    # ── Deduplicate against foundations_old ───────────────────────────────────
    # Drop old-batch donations whose (xml_document_id, grant_id) already exists
    # in foundations_old/donations.parquet — they were processed in the prior run.
    old_batch_mask = ~donation_matches["batch_is_new"]
    if old_batch_mask.any():
        donation_keys = list(zip(
            donation_matches.loc[old_batch_mask, "xml_document_id"].astype(str),
            donation_matches.loc[old_batch_mask, "grant_id"].astype(str),
        ))
        already_in_old = pd.Series(donation_keys).isin(old_donation_keys).values
        n_drop = already_in_old.sum()
        drop_idx = donation_matches.index[old_batch_mask][already_in_old]
        donation_matches = donation_matches.drop(index=drop_idx)
        logger.info(
            f"  Dropped {n_drop:,} old-batch donations already in foundations_old; "
            f"{len(donation_matches):,} remain"
        )

    # ── Write outputs ──────────────────────────────────────────────────────────
    DONATION_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FILER_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    donation_matches.to_parquet(DONATION_OUT_PATH, index=False)
    logger.success(f"Wrote {len(donation_matches):,} donation matches → {DONATION_OUT_PATH}")

    filer_matches_v2.to_parquet(FILER_OUT_PATH, index=False)
    logger.success(f"Wrote {len(filer_matches_v2):,} filer matches → {FILER_OUT_PATH}")


if __name__ == "__main__":
    find_donations_and_donors()
