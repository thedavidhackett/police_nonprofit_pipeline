"""
Deduplicate filer matches and produce a cleaned organization table.

Reads:  data/interim/filer_matches_v2.parquet
        data/interim/donation_matches_v1.parquet
Writes: data/interim/orgs/cleaned_orgs_v1.parquet

Pipeline (mirrors notebooks 4 and 5):

  Stage 1 — Deduplicate filers
    Remove duplicate filer rows by xml_document_id and by
    (ein, fiscal_year_start, fiscal_year_end, filing_type), then drop any
    donation rows whose xml_document_id is no longer present.

  Stage 2 — Normalize columns
    Select relevant columns from filers and donation recipients, rename to a
    shared schema, tag each row with raw_record_type (FILER / RECIPIENT), and
    concatenate into a single org table.

  Stage 3 — Clean fields
    EINs, string columns, states, zip codes, website URLs.
    Long-form name expansion requires external reference files in data/external/;
    the step is skipped with a warning if any file is absent.
    City name standardisation likewise requires city_abbreviations.csv.
    Manual corrections for known bad EINs, addresses, and name expansions are
    applied after automated cleaning.

Usage:
    python police_nonprofit_pipeline/5-dedupe_and_clean_orgs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import (
    EXTERNAL_DATA_DIR,
    INTERIM_DATA_DIR,
    INTERIM_ORGS_DIR,
)
from police_nonprofit_pipeline.cleaning import (
    LongFormNameGenerator,
    NameGenerator,
    clean_ein,
    clean_recipient_ein,
    clean_string_col,
    clean_website_url,
    clean_zipcode,
)

# ── Paths ──────────────────────────────────────────────────────────────────────

FILER_PATH    = INTERIM_DATA_DIR / "filer_matches_v2.parquet"
DONATION_PATH = INTERIM_DATA_DIR / "donation_matches_v1.parquet"
OUTPUT_PATH   = INTERIM_ORGS_DIR / "cleaned_orgs_v1.parquet"

ABRVS_PATH       = EXTERNAL_DATA_DIR / "abrvs.csv"
COUNTY_FIPS_PATH = EXTERNAL_DATA_DIR / "countyfips.txt"
STATE_ABRVS_PATH = EXTERNAL_DATA_DIR / "state_abbreviations.csv"
CITY_ABRVS_PATH  = EXTERNAL_DATA_DIR / "city_abbreviations.csv"

# ── Column mappings ────────────────────────────────────────────────────────────

# Maps source column → shared output column name.
# Only columns listed here are carried forward into cleaned_orgs.
FILER_COLS = {
    "id":              "id",
    "xml_document_id": "xml_document_id",
    "trade_name":      "name",
    "ein":             "ein",
    "street":          "street",
    "city":            "city",
    "state":           "state",
    "country":         "country",
    "zip":             "zip",
    "website":         "website",
}

DONATION_COLS = {
    "id":                        "id",
    "xml_document_id":           "xml_document_id",
    "recipient_name":            "name",
    "recipient_ein":             "ein",
    "recipient_address_street":  "street",
    "recipient_address_city":    "city",
    "recipient_address_state":   "state",
    "recipient_address_country": "country",
    "recipient_address_zip":     "zip",
}

# ── Stage 1: Deduplicate filers ────────────────────────────────────────────────

def _dedupe_filers(filers: pd.DataFrame) -> pd.DataFrame:
    assert not filers.duplicated().any(), "Unexpected exact duplicate rows in filers"

    filers = filers.copy()

    # Special case: two orgs share xml_document_id=232811; neither has donations.
    # Reassign the F990EZ row to a placeholder ID so subsequent dedup can proceed.
    mask_conflict = (filers["xml_document_id"] == 232811) & (filers["filing_type"] == "F990EZ")
    filers.loc[mask_conflict, "xml_document_id"] = "999999"

    n_xml_dupes = filers.duplicated(subset=["xml_document_id"], keep=False).sum()
    logger.info(f"  {n_xml_dupes:,} rows share an xml_document_id before dedup")

    # For the same (xml_document_id, filing_type) keep the most recently batched row;
    # when batch years match, prefer the later fiscal year end.
    # Later batches for 990s typically include one additional field; for 990EZs the
    # "earlier" row sometimes belongs to a different (irrelevant) org with the same ID.
    filers = (
        filers
        .sort_values(["batch_year", "fiscal_year_end"])
        .drop_duplicates(subset=["xml_document_id", "filing_type"], keep="last")
        .reset_index(drop=True)
    )

    # If xml_document_id still appears with two different filing types, keep F990.
    cross_type_dupes = filers.duplicated(subset="xml_document_id", keep=False)
    filers = filers[~(cross_type_dupes & (filers["filing_type"] == "F990EZ"))].copy()

    assert not filers.duplicated(subset=["xml_document_id"]).any(), \
        "xml_document_id duplicates remain after dedup"

    # Parse dates before year-level dedup.
    filers["fiscal_year_start"] = pd.to_datetime(filers["fiscal_year_start"], format="mixed", errors="coerce")
    filers["fiscal_year_end"]   = pd.to_datetime(filers["fiscal_year_end"],   format="mixed", errors="coerce")
    filers = filers.sort_values(["batch_year", "fiscal_year_end"])

    # For each (ein, fiscal_year_start, fiscal_year_end, filing_type) keep only the
    # last row — assumed to be an amended return superseding the earlier one.
    ein_fy_cols = ["ein", "fiscal_year_start", "fiscal_year_end", "filing_type"]
    ein_not_null = filers["ein"].notna()
    n_ein_dupes = filers[ein_not_null].duplicated(subset=ein_fy_cols, keep=False).sum()
    if n_ein_dupes:
        logger.info(
            f"  {n_ein_dupes:,} rows share (ein, fiscal year, filing_type) "
            f"— treating later filing as amendment and dropping earlier"
        )

    to_drop = filers[ein_not_null].duplicated(subset=ein_fy_cols, keep="last")
    filers = filers[~to_drop.reindex(filers.index, fill_value=False)].reset_index(drop=True)

    # Resolve cross-filing-type duplicates: same (ein, fiscal year) filed under
    # multiple form types (e.g. both F990 and PF990 in a transition year).
    # Prefer F990 > F990EZ > PF990 — F990 has the most fields.
    fy_cols = ["ein", "fiscal_year_start", "fiscal_year_end"]
    cross_type_mask = filers[filers["ein"].notna()].duplicated(subset=fy_cols, keep=False)
    if cross_type_mask.any():
        n_cross = cross_type_mask.sum()
        logger.info(
            f"  {n_cross:,} rows share (ein, fiscal year) across different filing types "
            f"— keeping preferred form type (F990 > F990EZ > PF990)"
        )
        type_rank = {"F990": 0, "F990EZ": 1, "PF990": 2}
        filers["_type_rank"] = filers["filing_type"].map(type_rank).fillna(99)
        filers = (
            filers
            .sort_values(["_type_rank"])
            .drop_duplicates(subset=fy_cols, keep="first")
            .drop(columns=["_type_rank"])
            .reset_index(drop=True)
        )

    assert not filers[filers["ein"].notna()].duplicated(
        subset=["ein", "fiscal_year_start", "fiscal_year_end"]
    ).any(), "EIN / fiscal-year duplicates remain after dedup"

    # Informational: flag overlapping fiscal years (no rows are dropped).
    filers_s = filers.sort_values("fiscal_year_start")
    next_start = filers_s.groupby("ein")["fiscal_year_start"].shift(-1)
    overlapping = (filers_s["fiscal_year_end"] > next_start).sum()
    if overlapping:
        logger.warning(
            f"  {overlapping:,} filer rows have fiscal years that overlap the next filing "
            f"for the same EIN — kept as-is; donations on these filings may be double-counted"
        )

    return filers


# ── Stage 2: Normalize columns ─────────────────────────────────────────────────

def _select_rename(df: pd.DataFrame, col_map: dict[str, str]) -> pd.DataFrame:
    """Select columns by col_map keys (skip missing), rename to values, add absent targets as NA."""
    present = {src: dst for src, dst in col_map.items() if src in df.columns}
    result  = df[list(present)].rename(columns=present)
    for dst in col_map.values():
        if dst not in result.columns:
            result[dst] = pd.NA
    return result.reset_index(drop=True)


# ── Stage 3 helpers ────────────────────────────────────────────────────────────

_STATE_CORRECTIONS: dict[str, str] = {
    "PW": "PA",  # data-entry error
    "MP": "MD",  # MP (N. Mariana Islands) used here as shorthand for Maryland
}


def _apply_manual_ein_fixes(orgs: pd.DataFrame) -> pd.DataFrame:
    """Correct specific known-bad EINs identified during data inspection."""
    orgs = orgs.copy()
    fixes = [
        (
            orgs["name_long"].isin(["BEVERLY HILLS EDUCATION FOUNDATION", "BEVERLY HILLS EDUCATION"])
            & (orgs["ein"] == "95-9999998"),
            "95-3625879",
        ),
        (
            (orgs["name_long"] == "OLYMPICS SOUTHERN CALIFORNIA") & (orgs["ein"] == "95-9999998"),
            "95-4538450",
        ),
        (
            (orgs["name_long"] == "MAPLE COUNSELING CENTER") & (orgs["ein"] == "95-9999998"),
            "95-2753118",
        ),
        (
            (orgs["name_long"] == "POLICE OFFICERS ASSISTANCE TRUST INC") & (orgs["ein"] == "23-7135845"),
            "65-0164129",
        ),
        (
            (orgs["name_long"] == "LAW ENFORCEMENT FOUNDATION")
            & (orgs["city"] == "DUBLIN")
            & (orgs["state"] == "OH")
            & orgs["street"].str.contains("RIVERSIDE DR", na=False),
            "31-1133054",
        ),
        (
            # EIN transcribed as "61-401254"; correct prefix is "06"
            (orgs["name_long"] == "CONNECTICUT STATE POLICE UNIONTROOPER MAGAZINE")
            & (orgs["ein"] == "61-401254"),
            "06-1401254",
        ),
        (
            (orgs["name_long"] == "SHERIFFS MEADOW FOUNDATION") & (orgs["ein"] == "46-111529"),
            "04-6111529",
        ),
        (
            (orgs["name_long"] == "SHADOW WARRIORS PROJECT") & (orgs["ein"] == "75-2890371"),
            "82-1934568",
        ),
    ]
    for mask, correct_ein in fixes:
        orgs.loc[mask, "ein"] = correct_ein
    return orgs


def _apply_manual_address_fixes(orgs: pd.DataFrame) -> pd.DataFrame:
    """Correct specific known-bad addresses identified during data inspection."""
    orgs = orgs.copy()

    # Meringoff Foundation listed the New York Foundation's address for their
    # NYC Police Foundation donation; correct to the NYC PF's actual address.
    mask = (
        (orgs["name_long"] == "NEW YORK CITY POLICE FOUNDATION")
        & (orgs["street"] == "150 W 30TH ST SUITE 1401")
        & (orgs["xml_document_id"] == 6239566)
    )
    orgs.loc[mask, ["street", "zip", "country"]] = ["555 FIFTH AVENUE 15TH FLOOR", "10017", "USA"]

    # Shadow Warriors Project: address missing from tabulated data; sourced from raw PDF.
    mask = (orgs["name_long"] == "SHADOW WARRIORS PROJECT") & (orgs["ein"] == "82-1934568")
    orgs.loc[mask, "street"]  = "15954 JACKSON CREEK PKWY ST B564"
    orgs.loc[mask, "city"]    = "MONUMENT"
    orgs.loc[mask, "state"]   = "CO"
    orgs.loc[mask, "zip"]     = "80132"
    orgs.loc[mask, "country"] = "USA"
    orgs.loc[mask, "website"] = "shadowwarriorsproject.org"

    mask = (orgs['street'].str.contains('WELLS FARGO BANK'))&(orgs['street'].str.contains('-'))

    orgs.loc[mask, 'street'] = orgs[mask].street.str.split('-', n=1, regex=False).str[1].str.strip()

    return orgs


def _apply_manual_name_fixes(orgs: pd.DataFrame) -> pd.DataFrame:
    """Fix known incorrect long-form name expansions."""
    orgs = orgs.copy()

    overrides = {
        "CAHP CREDIT UNION":                          "CALIFORNIA ASSOCIATION OF HIGHWAY PATROLMEN CREDIT UNION",
        "KIRKPATRICK FAMILY AFFILIATED FUND OF OC":   "KIRKPATRICK FAMILY AFFILIATED FUND OF OKLAHOMA CITY",
        "FT CARES FOUNDATION":                        "FIRST TRUST CARES FOUNDATION",
        "WA FOOTE MEMORIAL HOSPITAL":                 "WA FOOTE MEMORIAL HOSPITAL",
    }
    for name, name_long in overrides.items():
        orgs.loc[orgs["name"] == name, "name_long"] = name_long

    # OC Police Officers — only fix when city is Ocean City (not Orange County).
    orgs.loc[
        (orgs["name"] == "OC POLICE OFFICERS NON PROFIT") & (orgs["city"] == "OCEAN CITY"),
        "name_long",
    ] = "OCEAN CITY POLICE OFFICERS NON PROFIT"

    # NCSC used as ATTN address on Wyoming, MN police donations; strip NCSC from name.
    mask = (
        orgs["name"].str.contains("NATIONAL CHILD SAFETY COUNCIL", na=False)
        & orgs["name"].str.contains("WYOMING POLICE", na=False)
        & orgs["xml_document_id"].isin([1991886, 2336682, 4084803])
    )
    orgs.loc[mask, ["name", "name_long"]] = "WYOMING POLICE DEPARTMENT"

    return orgs


# ── Main ───────────────────────────────────────────────────────────────────────

def dedupe_and_clean(
    filer_path: Path = FILER_PATH,
    donation_path: Path = DONATION_PATH,
    output_path: Path = OUTPUT_PATH,
) -> None:

    logger.info(f"Reading {filer_path} ...")
    filers = pd.read_parquet(filer_path)
    logger.info(f"  {len(filers):,} filer rows")

    logger.info(f"Reading {donation_path} ...")
    donations = pd.read_parquet(donation_path)
    logger.info(f"  {len(donations):,} donation rows")

    # ── Stage 1: Deduplicate filers ───────────────────────────────────────────
    logger.info("Stage 1: Deduplicating filers ...")
    filers = _dedupe_filers(filers)
    logger.info(f"  {len(filers):,} filers after dedup")

    valid_xmls = set(filers["xml_document_id"].dropna())
    donations  = donations[donations["xml_document_id"].isin(valid_xmls)].copy()
    logger.info(f"  {len(donations):,} donations after dropping dangling xml_document_ids")

    # ── Stage 2: Normalize columns ────────────────────────────────────────────
    logger.info("Stage 2: Normalizing columns ...")
    filer_orgs    = _select_rename(filers,    FILER_COLS)
    donation_orgs = _select_rename(donations, DONATION_COLS)
    filer_orgs["raw_record_type"]    = "FILER"
    donation_orgs["raw_record_type"] = "RECIPIENT"

    # ── Stage 3: Clean fields ─────────────────────────────────────────────────
    logger.info("Stage 3: Cleaning EINs ...")
    filer_orgs["ein"]    = filer_orgs["ein"].pipe(clean_ein)
    donation_orgs["ein"] = donation_orgs["ein"].pipe(clean_ein)
    donation_orgs["ein"] = clean_recipient_ein(
        donation_orgs, filer_orgs[["xml_document_id", "ein"]]
    )

    all_orgs = pd.concat([filer_orgs, donation_orgs], ignore_index=True)

    logger.info("  Cleaning string columns (name, street, city, state, country) ...")
    for col in ["name", "street", "city", "state", "country"]:
        all_orgs[col] = clean_string_col(all_orgs[col], col)

    logger.info("  Correcting known bad state codes ...")
    for bad, good in _STATE_CORRECTIONS.items():
        n = (all_orgs["state"] == bad).sum()
        if n:
            logger.info(f"    {bad} → {good}  ({n:,} rows)")
            all_orgs.loc[all_orgs["state"] == bad, "state"] = good

    bad_ein_len = ~(all_orgs["ein"].str.len().isna() | (all_orgs["ein"].str.len() == 10))
    if bad_ein_len.any():
        logger.warning(f"  {bad_ein_len.sum():,} rows still have non-standard EIN lengths after cleaning")

    # Long-form name expansion (requires external reference files)
    if all(p.exists() for p in [ABRVS_PATH, COUNTY_FIPS_PATH, STATE_ABRVS_PATH]):
        logger.info("  Building long-form names ...")
        abrvs    = pd.read_csv(ABRVS_PATH)
        counties = pd.read_csv(COUNTY_FIPS_PATH, sep="|")
        states   = pd.read_csv(STATE_ABRVS_PATH)
        gen = LongFormNameGenerator(abrvs, counties, states)
        all_orgs["name_long"] = gen.create_long_form_name(all_orgs.fillna("")).replace("", pd.NA)
    else:
        missing = [p.name for p in [ABRVS_PATH, COUNTY_FIPS_PATH, STATE_ABRVS_PATH] if not p.exists()]
        logger.warning(
            f"  Skipping long-form name expansion — missing: {missing}. "
            f"name_long will equal name."
        )
        all_orgs["name_long"] = all_orgs["name"]

    logger.info("  Cleaning website URLs ...")
    all_orgs["website"] = (
        all_orgs["website"]
        .fillna("")
        .apply(clean_website_url)
        .replace("", pd.NA)
    )

    logger.info("  Applying manual corrections ...")
    all_orgs = _apply_manual_ein_fixes(all_orgs)
    all_orgs = _apply_manual_address_fixes(all_orgs)
    all_orgs = _apply_manual_name_fixes(all_orgs)

    logger.info("  Cleaning zip codes ...")
    all_orgs["zip"] = clean_zipcode(all_orgs["zip"])

    if CITY_ABRVS_PATH.exists():
        logger.info("  Standardising city names ...")
        city_gen = NameGenerator(pd.read_csv(CITY_ABRVS_PATH))
        all_orgs["city"] = all_orgs["city"].apply(
            lambda x: city_gen.replace_common_orc_misspellings(x) if pd.notna(x) else x
        )
    else:
        logger.warning(
            f"  Skipping city name standardisation — {CITY_ABRVS_PATH.name} not found"
        )

    # ── Write output ──────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_orgs.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(all_orgs):,} rows → {output_path}")


if __name__ == "__main__":
    dedupe_and_clean()
