"""
Extract supplemental data for filer filings in filer_matches_v3.

Board members are extracted for ALL filers.
Contractors, lobbying, related orgs, and contributors are extracted only
for Police Nonprofit and Police Department filers.

Sources (all in data/raw/):
  Board members:
    people/{batch}/F990/f990_Part_VII_A_Person.parquet
    people/{batch}/F990EZ/F990EZ_Part_IV_Officers.parquet
    people/{batch}/F990EZ/F990EZ_Part_VI_Employees.parquet
    people/{batch}/PF990/PF990_Part_VIII_Officers.parquet
    people/{batch}/PF990/PF990_Part_VIII_Employees.parquet

  Contractors:
    people/{batch}/F990/f990_Part_VII_B_Contractors.parquet
    people/{batch}/F990EZ/F990EZ_Part_VI_Contractors.parquet
    people/{batch}/PF990/PF990_PART_VIII_Contractors.parquet

  Lobbying:
    people/{batch}/F990/f990_Sched_C_Part_I_C_Org_Payments.parquet
    people/{batch}/F990EZ/F990EZ_Sched_C_Part_I_C_Org_Payments.parquet

  Related orgs:
    filers/{batch}/F990/f990_Sched_R_Part_II_Related_Orgs.parquet

  Contributors:
    donations/{batch}/PF990/PF990_SCHED_B_PART_I_Contributors.parquet

Reads:
  data/interim/filer_matches_v3.parquet       — all matched filings (xml_document_id)
  data/interim/composites/composites_v3.parquet  — category_label per new composite
  data/foundations_old/composites.parquet        — category_label per old composite
  data/interim/orgs/cleaned_orgs_v4.parquet      — new orgs (id, composite_id)
  data/foundations_old/orgs.parquet              — old orgs (id, composite_id)
  data/foundations_old/boards.parquet            — old board records (for dedup)

Writes:
  data/interim/board_members_v1.parquet
  data/interim/contractors_v1.parquet
  data/interim/lobbying_v1.parquet
  data/interim/related_orgs_v1.parquet
  data/interim/contributors_v1.parquet
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import (
    INTERIM_DATA_DIR,
    INTERIM_ORGS_DIR,
    RAW_DATA_DIR,
)

# ── Paths ──────────────────────────────────────────────────────────────────────

FILER_MATCHES_IN    = INTERIM_DATA_DIR / "filer_matches_v3.parquet"
NEW_COMPOSITES_IN   = INTERIM_DATA_DIR / "composites" / "composites_v3.parquet"
OLD_COMPOSITES_IN   = _PROJ_ROOT / "data" / "foundations_old" / "composites.parquet"
NEW_ORGS_IN         = INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet"
OLD_ORGS_IN         = _PROJ_ROOT / "data" / "foundations_old" / "orgs.parquet"

RAW_PEOPLE_DIR      = RAW_DATA_DIR / "people"
RAW_FILERS_DIR      = RAW_DATA_DIR / "filers"
RAW_DONATIONS_DIR   = RAW_DATA_DIR / "donations"

OLD_BOARDS_IN       = _PROJ_ROOT / "data" / "foundations_old" / "boards.parquet"

BOARD_OUT           = INTERIM_DATA_DIR / "board_members_v1.parquet"
CONTRACTORS_OUT     = INTERIM_DATA_DIR / "contractors_v1.parquet"
LOBBYING_OUT        = INTERIM_DATA_DIR / "lobbying_v1.parquet"
RELATED_ORGS_OUT    = INTERIM_DATA_DIR / "related_orgs_v1.parquet"
CONTRIBUTORS_OUT    = INTERIM_DATA_DIR / "contributors_v1.parquet"

POLICE_LABELS = {"Police Nonprofit", "Police Department"}

# Batch directories in order
BATCHES = [
    "2008-2013",
    "2014-2017",
    "2017-2019",
    "2018-2019",
    "2019",
    "2019-2021",
    "2021-2023",
    "2021-2025",
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _add_uuids(df: pd.DataFrame) -> pd.DataFrame:
    df.insert(0, "id", [str(uuid.uuid4()) for _ in range(len(df))])
    return df


def _load_parquet_if_exists(path: Path, **kwargs) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_parquet(path, **kwargs)


def _filter_and_load(
    path: Path,
    xml_ids: set[str],
    col_map: dict[str, str],
) -> pd.DataFrame | None:
    """
    Load a parquet file, keep only rows whose XML_DOCUMENT_ID is in xml_ids,
    and rename/select columns according to col_map.

    col_map maps source column names to output column names.
    Only the columns present in both the file and col_map are kept.
    """
    df = _load_parquet_if_exists(path)
    if df is None:
        return None

    # Uppercase XML_DOCUMENT_ID lookup to handle any case variation
    xml_col = next((c for c in df.columns if c.upper() == "XML_DOCUMENT_ID"), None)
    if xml_col is None:
        logger.warning(f"  No XML_DOCUMENT_ID column in {path.name} — skipping")
        return None

    df = df[df[xml_col].astype(str).isin(xml_ids)]
    if df.empty:
        return None

    # Rename and select
    available = {k: v for k, v in col_map.items() if k in df.columns}
    df = df[list(available.keys())].rename(columns=available)

    # Normalize column types that vary across batches:
    # - Numeric columns: coerce to float (older batches store as str, newer as float/int)
    # - String columns: cast to str so int/str mixed object cols don't confuse pyarrow
    _NUMERIC_COLS = {"cash_amount", "cash_passthrough", "comp", "total_contributions"}
    _STR_COLS = {"zip", "ein", "source_id", "name", "street", "city", "state",
                 "country", "service", "nonprofit_type", "parent_org_name",
                 "is_512b13", "title"}
    for col in df.columns:
        if col in _NUMERIC_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        elif col in _STR_COLS:
            nulls = df[col].isna()
            df[col] = df[col].astype(str)
            df.loc[nulls, col] = None

    return df


def _get_police_xml_ids(
    filer_matches: pd.DataFrame,
    new_composites: pd.DataFrame,
    old_composites: pd.DataFrame,
    new_orgs: pd.DataFrame,
    old_orgs: pd.DataFrame,
) -> set[str]:
    """Return xml_document_ids for Police Nonprofit / Police Department filers."""
    # New police composite ids
    new_police_ids = set(
        new_composites[new_composites["category_label"].isin(POLICE_LABELS)].index
    )
    # Old police composite ids
    old_police_ids = set(
        old_composites.loc[old_composites["category_label"].isin(POLICE_LABELS), "id"]
    )
    all_police_ids = new_police_ids | old_police_ids

    # Org ids (row ids in orgs table) associated with police composites
    police_org_ids = set(
        new_orgs.loc[new_orgs["composite_id"].isin(all_police_ids), "id"]
    ) | set(
        old_orgs.loc[old_orgs["composite_id"].isin(old_police_ids), "id"]
    )

    # filer_matches uses 'id' as the org id (links back to orgs table)
    police_xml_ids = set(
        filer_matches.loc[
            filer_matches["id"].isin(police_org_ids), "xml_document_id"
        ]
    )
    logger.info(
        f"  {len(new_police_ids):,} new + {len(old_police_ids):,} old police composite IDs "
        f"→ {len(police_xml_ids):,} police xml_document_ids"
    )
    return police_xml_ids


# ── Board members ──────────────────────────────────────────────────────────────

def _extract_board_f990(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    # 2008-2013 uses uppercase filename
    if batch == "2008-2013":
        path = RAW_PEOPLE_DIR / batch / "F990" / "F990_PART_VII_A_PERSON.parquet"
    else:
        path = RAW_PEOPLE_DIR / batch / "F990" / "f990_Part_VII_A_Person.parquet"

    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "PERSON_ID": "source_id",
        "NAME": "name",
        "TITLE": "title",
        "COMP_ORG": "comp_from_org",
        "COMP_RELATED_ORG": "comp_from_related_orgs",
        "COMP_OTHER": "comp_from_other",
        "POSITION_IND_TRUSTEE_CBX": "is_individual_trustee",
        "POSITION_INST_TRUSTEE_CBX": "is_institutional_trustee",
        "POSITION_OFFICER_CBX": "is_officer",
        "POSITION_KEY_EMPLOYEE_CBX": "is_key_employee",
        "POSITION_HIGHEST_COMP_CBX": "is_highest_compensated_employee",
        "POSITION_FORMER_CBX": "is_position_former",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["tax_section"] = "Part VII Officers and Employees"
        df["filing_type"] = "F990"
    return df


def _extract_board_f990ez_officers(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    # 2021-2023 batch has no officers file
    if batch == "2021-2023":
        return None
    path = RAW_PEOPLE_DIR / batch / "F990EZ" / "F990EZ_Part_IV_Officers.parquet"
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "OFFICER_ID": "source_id",
        "NAME": "name",
        "TITLE": "title",
        "COMP": "comp_from_org",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["tax_section"] = "Part IV Officers"
        df["filing_type"] = "F990EZ"
    return df


def _extract_board_f990ez_employees(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    path = RAW_PEOPLE_DIR / batch / "F990EZ" / "F990EZ_Part_VI_Employees.parquet"
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "EMPLOYEE_ID": "source_id",
        "NAME": "name",
        "TITLE": "title",
        "COMP": "comp_from_org",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["tax_section"] = "Part VI Employees"
        df["filing_type"] = "F990EZ"
    return df


def _extract_board_pf990_officers(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    # Only available starting 2014-2017
    if batch == "2008-2013":
        return None
    path = RAW_PEOPLE_DIR / batch / "PF990" / "PF990_Part_VIII_Officers.parquet"
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "officer_id": "source_id",
        "NAME": "name",
        "TITLE": "title",
        "COMP": "comp_from_org",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["tax_section"] = "Part VIII Officers"
        df["filing_type"] = "PF990"
    return df


def _extract_board_pf990_employees(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    if batch == "2008-2013":
        return None
    path = RAW_PEOPLE_DIR / batch / "PF990" / "PF990_Part_VIII_Employees.parquet"
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "employee_id": "source_id",
        "NAME": "name",
        "TITLE": "title",
        "COMP": "comp_from_org",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["tax_section"] = "Part VIII Employees"
        df["filing_type"] = "PF990"
    return df


def extract_board_members(xml_ids: set[str]) -> pd.DataFrame:
    """Extract board members for all filers."""
    frames = []
    for batch in BATCHES:
        batch_frames = [
            _extract_board_f990(batch, xml_ids),
            _extract_board_f990ez_officers(batch, xml_ids),
            _extract_board_f990ez_employees(batch, xml_ids),
            _extract_board_pf990_officers(batch, xml_ids),
            _extract_board_pf990_employees(batch, xml_ids),
        ]
        for df in batch_frames:
            if df is not None and not df.empty:
                df["batch"] = batch
                frames.append(df)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["xml_document_id", "source_id"])
    result = _add_uuids(result)
    return result


# ── Contractors ────────────────────────────────────────────────────────────────

def _extract_contractors_f990(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    if batch == "2008-2013":
        path = RAW_PEOPLE_DIR / batch / "F990" / "F990_PART_VII_B_CONTRACTORS.parquet"
    else:
        path = RAW_PEOPLE_DIR / batch / "F990" / "f990_Part_VII_B_Contractors.parquet"
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "CONTRACTOR_ID": "source_id",
        "NAME": "name",
        "CONTRACTOR_STREET": "street",
        "CITY": "city",
        "STATE": "state",
        "COUNTRY": "country",
        "ZIP": "zip",
        "SERVICE": "service",
        "COMP": "comp",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["filing_type"] = "F990"
    return df


def _extract_contractors_f990ez(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    path = RAW_PEOPLE_DIR / batch / "F990EZ" / "F990EZ_Part_VI_Contractors.parquet"
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "CONTRACTOR_ID": "source_id",
        "NAME": "name",
        "STREET": "street",
        "CITY": "city",
        "STATE": "state",
        "COUNTRY": "country",
        "ZIP": "zip",
        "SERVICE": "service",
        "COMP": "comp",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["filing_type"] = "F990EZ"
    return df


def _extract_contractors_pf990(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    if batch == "2008-2013":
        return None
    path = RAW_PEOPLE_DIR / batch / "PF990" / "PF990_PART_VIII_Contractors.parquet"
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "CONTRACTOR_ID": "source_id",
        "CONTR_NAME": "name",
        "CONTR_STREET": "street",
        "CONTR_CITY": "city",
        "CONTR_STATE": "state",
        "CONTR_COUNTRY": "country",
        "CONTR_ZIP": "zip",
        "CONTR_SERVICE": "service",
        "CONTR_COMP": "comp",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["filing_type"] = "PF990"
    return df


def extract_contractors(xml_ids: set[str]) -> pd.DataFrame:
    """Extract contractors for police-only filers."""
    frames = []
    for batch in BATCHES:
        batch_frames = [
            _extract_contractors_f990(batch, xml_ids),
            _extract_contractors_f990ez(batch, xml_ids),
            _extract_contractors_pf990(batch, xml_ids),
        ]
        for df in batch_frames:
            if df is not None and not df.empty:
                df["batch"] = batch
                frames.append(df)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["xml_document_id", "source_id"])
    result = _add_uuids(result)
    return result


# ── Lobbying ───────────────────────────────────────────────────────────────────

def _extract_lobbying_f990(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    if batch == "2008-2013":
        path = RAW_PEOPLE_DIR / batch / "F990" / "SCHED_C_PART_I_C_ORG_PAYMENTS.parquet"
    else:
        path = RAW_PEOPLE_DIR / batch / "F990" / "f990_Sched_C_Part_I_C_Org_Payments.parquet"
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "ORG_PAYMENT_ID": "source_id",
        "ORG_PAYMENT_NAME": "name",
        "ORG_PAYMENT_EIN": "ein",
        "ORG_PAYMENT_STREET": "street",
        "ORG_PAYMENT_CITY": "city",
        "ORG_PAYMENT_STATE": "state",
        "ORG_PAYMENT_COUNTRY": "country",
        "ORG_PAYMENT_ZIP": "zip",
        "ORG_PAYMENT_AMT_PAID": "cash_amount",
        "ORG_PAYMENT_CONTRIB_RECEIVED": "cash_passthrough",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["filing_type"] = "F990"
    return df


def _extract_lobbying_f990ez(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    if batch == "2008-2013":
        path = RAW_PEOPLE_DIR / batch / "F990EZ" / "F990EZ_Sched_C_Part_I_C_Org_Payments.parquet"
    else:
        path = RAW_PEOPLE_DIR / batch / "F990EZ" / "F990EZ_Sched_C_Part_I_C_Org_Payments.parquet"
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "ORG_PAYMENT_ID": "source_id",
        "ORG_PAYMENT_NAME": "name",
        "ORG_PAYMENT_EIN": "ein",
        "ORG_PAYMENT_STREET": "street",
        "ORG_PAYMENT_CITY": "city",
        "ORG_PAYMENT_STATE": "state",
        "ORG_PAYMENT_COUNTRY": "country",
        "ORG_PAYMENT_ZIP": "zip",
        "ORG_PAYMENT_AMT_PAID": "cash_amount",
        "ORG_PAYMENT_CONTRIB_RECEIVED": "cash_passthrough",
    }
    df = _filter_and_load(path, xml_ids, col_map)
    if df is not None:
        df["filing_type"] = "F990EZ"
    return df


def extract_lobbying(xml_ids: set[str]) -> pd.DataFrame:
    """Extract lobbying payments for police-only filers."""
    frames = []
    for batch in BATCHES:
        batch_frames = [
            _extract_lobbying_f990(batch, xml_ids),
            _extract_lobbying_f990ez(batch, xml_ids),
        ]
        for df in batch_frames:
            if df is not None and not df.empty:
                df["batch"] = batch
                frames.append(df)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["xml_document_id", "source_id"])
    result = _add_uuids(result)
    return result


# ── Related orgs ───────────────────────────────────────────────────────────────

def extract_related_orgs(xml_ids: set[str]) -> pd.DataFrame:
    """Extract related orgs (Schedule R) for police-only filers."""
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "RELATED_ORG_ID": "source_id",
        "REL_ORG_NAME": "name",
        "REL_ORG_EIN": "ein",
        "REL_ORG_ADDRESS1": "street",
        "REL_ORG_CITY": "city",
        "REL_ORG_STATE": "state",
        "REL_ORG_COUNTRY": "country",
        "REL_ORG_ZIP": "zip",
        "REL_ORG_PRIMARY_ACTIVITY": "service",
        "REL_ORG_EXEMPT_CODE": "nonprofit_type",
        "REL_ORG_SEC512_CBX": "is_512b13",
        "REL_ORG_CONTROLLING_ENTITY": "parent_org_name",
    }
    frames = []
    for batch in BATCHES:
        if batch == "2008-2013":
            path = RAW_FILERS_DIR / batch / "F990" / "SCHED_R_PART_II_RELATED_ORGS.parquet"
        else:
            path = RAW_FILERS_DIR / batch / "F990" / "f990_Sched_R_Part_II_Related_Orgs.parquet"
        df = _filter_and_load(path, xml_ids, col_map)
        if df is not None and not df.empty:
            df["batch"] = batch
            df["filing_type"] = "F990"
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["xml_document_id", "source_id"])
    result = _add_uuids(result)
    return result


# ── Contributors ───────────────────────────────────────────────────────────────

def extract_contributors(xml_ids: set[str]) -> pd.DataFrame:
    """Extract PF990 Schedule B contributors for police-only filers."""
    col_map = {
        "XML_DOCUMENT_ID": "xml_document_id",
        "Contributor_id": "source_id",
        "SCH_B_NAME": "name",
        "SCH_B_STREET": "street",
        "SCH_B_CITY": "city",
        "SCH_B_STATE": "state",
        "SCH_B_COUNTRY": "country",
        "SCH_B_ZIP": "zip",
        "SCH_B_TOTAL_CONTRIBUTIONS": "total_contributions",
    }
    frames = []
    for batch in BATCHES:
        if batch == "2008-2013":
            continue  # no PF990 contributors in this batch
        path = RAW_DONATIONS_DIR / batch / "PF990" / "PF990_SCHED_B_PART_I_Contributors.parquet"
        df = _filter_and_load(path, xml_ids, col_map)
        if df is not None and not df.empty:
            df["batch"] = batch
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["xml_document_id", "source_id"])
    result = _add_uuids(result)
    return result


# ── Main ───────────────────────────────────────────────────────────────────────

def extract_extra_data(
    filer_matches_in: Path    = FILER_MATCHES_IN,
    new_composites_in: Path   = NEW_COMPOSITES_IN,
    old_composites_in: Path   = OLD_COMPOSITES_IN,
    new_orgs_in: Path         = NEW_ORGS_IN,
    old_orgs_in: Path         = OLD_ORGS_IN,
    old_boards_in: Path       = OLD_BOARDS_IN,
    board_out: Path           = BOARD_OUT,
    contractors_out: Path     = CONTRACTORS_OUT,
    lobbying_out: Path        = LOBBYING_OUT,
    related_orgs_out: Path    = RELATED_ORGS_OUT,
    contributors_out: Path    = CONTRIBUTORS_OUT,
) -> None:

    logger.info("Loading filer matches ...")
    filer_matches = pd.read_parquet(filer_matches_in, columns=["id", "xml_document_id"])
    all_xml_ids = set(filer_matches["xml_document_id"])
    logger.info(f"  {len(all_xml_ids):,} total xml_document_ids")

    logger.info("Identifying police filer xml_document_ids ...")
    new_composites = pd.read_parquet(new_composites_in, columns=["category_label"])
    old_composites = pd.read_parquet(old_composites_in, columns=["id", "category_label"])
    new_orgs = pd.read_parquet(new_orgs_in, columns=["id", "composite_id"])
    old_orgs = pd.read_parquet(old_orgs_in, columns=["id", "composite_id"])
    police_xml_ids = _get_police_xml_ids(
        filer_matches, new_composites, old_composites, new_orgs, old_orgs
    )

    # ── Board members (all filers) ─────────────────────────────────────────────
    logger.info("Extracting board members (all filers) ...")
    board = extract_board_members(all_xml_ids)
    logger.info(f"  {len(board):,} board member rows before dedup")

    logger.info("Deduplicating against foundations_old/boards ...")
    old_boards = pd.read_parquet(old_boards_in, columns=["xml_document_id", "person_id"])
    old_keys = old_boards.assign(
        _xml=old_boards["xml_document_id"].astype(str),
        _pid=old_boards["person_id"].astype(str),
    )[["_xml", "_pid"]].drop_duplicates()

    before = len(board)
    board = board.assign(
        _xml=board["xml_document_id"].astype(str),
        _pid=board["source_id"].astype(str),
    )
    board = board.merge(old_keys, on=["_xml", "_pid"], how="left", indicator=True)
    board = board[board["_merge"] == "left_only"].drop(columns=["_xml", "_pid", "_merge"])
    logger.info(f"  Dropped {before - len(board):,} duplicates → {len(board):,} new rows")

    board.to_parquet(board_out, index=False)
    logger.success(f"Wrote {len(board):,} board member rows → {board_out}")

    # ── Contractors (police only) ──────────────────────────────────────────────
    logger.info("Extracting contractors (police only) ...")
    contractors = extract_contractors(police_xml_ids)
    logger.info(f"  {len(contractors):,} contractor rows")
    contractors.to_parquet(contractors_out, index=False)
    logger.success(f"Wrote {len(contractors):,} contractor rows → {contractors_out}")

    # ── Lobbying (police only) ─────────────────────────────────────────────────
    logger.info("Extracting lobbying payments (police only) ...")
    lobbying = extract_lobbying(police_xml_ids)
    logger.info(f"  {len(lobbying):,} lobbying rows")
    lobbying.to_parquet(lobbying_out, index=False)
    logger.success(f"Wrote {len(lobbying):,} lobbying rows → {lobbying_out}")

    # ── Related orgs (police only) ─────────────────────────────────────────────
    logger.info("Extracting related orgs (police only) ...")
    related_orgs = extract_related_orgs(police_xml_ids)
    logger.info(f"  {len(related_orgs):,} related org rows")
    related_orgs.to_parquet(related_orgs_out, index=False)
    logger.success(f"Wrote {len(related_orgs):,} related org rows → {related_orgs_out}")

    # ── Contributors (police only) ─────────────────────────────────────────────
    logger.info("Extracting contributors (police only) ...")
    contributors = extract_contributors(police_xml_ids)
    logger.info(f"  {len(contributors):,} contributor rows")
    contributors.to_parquet(contributors_out, index=False)
    logger.success(f"Wrote {len(contributors):,} contributor rows → {contributors_out}")


if __name__ == "__main__":
    extract_extra_data()
