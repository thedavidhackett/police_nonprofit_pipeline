"""
Build raw_filer_info.parquet from filer parquet files.

Reads:  data/raw/filers/{batch}/{form}/*.parquet
Writes: data/processed/raw_filer_info.parquet

New batch/year directories are picked up automatically. File and column
matching is case-insensitive, and _ListB variants are concatenated in
before the join without any extra configuration.
"""
from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pyarrow.parquet as pq
from loguru import logger

_PROJ_ROOT = Path(__file__).resolve().parents[1]
FILERS_DIR = _PROJ_ROOT / "data" / "raw" / "filers"
OUTPUT_PATH = _PROJ_ROOT / "data" / "processed" / "raw_filer_info.parquet"

# ── Column schemas ────────────────────────────────────────────────────────────
# Keys are source column names matched case-insensitively against the file.
# Values are output column names.

F990_HEADER = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "C_EIN": "ein",
    "C_ORG_NAME": "name",
    "ORGNAME": "trade_name",
    "DBA": "dba",
    "STREET": "street",
    "CITY": "city",
    "STATE": "state",
    "COUNTRY": "country",
    "ZIP": "zip",
    "PERIOD_BEGIN": "fiscal_year_start",
    "PERIOD_END": "fiscal_year_end",
    "WEB": "website",
    "TYPE": "type",
    "FORMATION_YEAR": "formation_year",
    "FINAL_RET_CBX": "is_last_return",
    "INIT_RET_CBX": "init_ret_cbx",
}

F990_PART_I = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "TOT_REV_CURRENT": "total_revenue",
    "CONTRIB_ALL_PRIOR": "contribution_revenue_prior_year",
    "SERVICE_REVENUE_PRIOR": "service_revenue_prior_year",
    "TOT_REV_PRIOR": "total_revenue_prior_year",
    "EXPENSES_TOTAL_PRIOR": "total_expenses_prior_year",
    "TOT_VOLUNTEERS": "total_volunteers",
}

F990_PART_III = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "PURPOSE": "mission",
}

F990_PART_V = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "ALL_YEAR_EMPLOYEES": "total_employees",
}

F990_PART_VIII = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "GOV_GRANTS": "government_grant_revenue",
    "CONTRIB_ALL": "contribution_revenue",
    "SERVICE_REVENUE": "service_revenue",
}

F990_PART_IX = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "EXPENSES_TOTAL": "total_expenses",
}

F990_PART_X = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "ASSETS_TOTAL_EOY": "total_assets",
    "LIABILITY_TOTAL_EOY": "total_liabilities",
}

F990EZ_HEADER = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "C_EIN": "ein",
    "C_ORG_NAME": "name",
    "ORGNAME": "trade_name",
    "STREET": "street",
    "CITY": "city",
    "STATE": "state",
    "COUNTRY": "country",
    "ZIP": "zip",
    "PERIOD_BEGIN": "fiscal_year_start",
    "PERIOD_END": "fiscal_year_end",
    "WEB": "website",
    "TYPE": "type",
    "FINAL_RET_CBX": "is_last_return",
    "INIT_RET_CBX": "init_ret_cbx",
}

F990EZ_PART_I = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "REVENUE_TOTAL": "total_revenue",
    "FUNCT_EXPENSES_TOTAL": "total_expenses",
    "CONTRIB_TOT": "contribution_revenue",
    "SERVICE_REVENUE": "service_revenue",
}

F990EZ_PART_II = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "ASSETS_TOTAL_EOY": "total_assets",
    "LIABILITY_TOTAL_EOY": "total_liabilities",
}

F990EZ_PART_III = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "PURPOSE": "mission",
}

PF990_HEADER = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "C_EIN": "ein",
    "C_ORG_NAME": "name",
    "ORGNAME": "trade_name",
    "STREET": "street",
    "CITY": "city",
    "STATE": "state",
    "COUNTRY": "country",
    "ZIP": "zip",
    "PERIOD_BEGIN": "fiscal_year_start",
    "PERIOD_END": "fiscal_year_end",
    "TYPE": "type",
    "FINAL_RETURN_CBX": "is_last_return",
    "INIT_RET_CBX": "init_ret_cbx",
}

PF990_PART_I = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "TOTAL_EXPENSES": "total_expenses",
    "CONTRIBUTIONS_RCVD": "contribution_revenue",
}

PF990_PART_II = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "TOTAL_ASSETS_FAIR_MARKET": "total_assets",
    "TOTAL_LIABILITIES": "total_liabilities",
}

CROSSWALK_COLS = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "EIN": "ein",
}

# ── Form schemas ──────────────────────────────────────────────────────────────
# List of (part_pattern, col_schema) pairs, header first (it anchors the join).
# part_pattern is matched case-insensitively as `_<pattern>(_|$)` in the stem.

FORM_SCHEMAS: dict[str, list[tuple[str, dict]]] = {
    "F990": [
        ("header",   F990_HEADER),
        ("part_i",   F990_PART_I),
        ("part_iii", F990_PART_III),
        ("part_v",   F990_PART_V),
        ("part_viii",F990_PART_VIII),
        ("part_ix",  F990_PART_IX),
        ("part_x",   F990_PART_X),
    ],
    "F990EZ": [
        ("header",   F990EZ_HEADER),
        ("part_i",   F990EZ_PART_I),
        ("part_ii",  F990EZ_PART_II),
        ("part_iii", F990EZ_PART_III),
    ],
    "PF990": [
        ("header",   PF990_HEADER),
        ("part_i",   PF990_PART_I),
        ("part_ii",  PF990_PART_II),
    ],
}


def normalize_form(form_dir: str) -> str | None:
    """Map a form directory name to a canonical schema key, or None to skip."""
    upper = form_dir.upper()
    if upper.startswith("F990EZ"):
        return "F990EZ"
    if upper == "F990":
        return "F990"
    if upper == "PF990":
        return "PF990"
    return None


def find_files(directory: Path, part: str) -> list[Path]:
    """Find parquet files for *part*, case-insensitively, including _ListB variants.

    Uses `_<part>(_|$)` so that e.g. 'part_i' doesn't match 'part_iii'.
    """
    pattern = re.compile(rf"_{re.escape(part)}(?:_|$)", re.IGNORECASE)
    return sorted(p for p in directory.glob("*.parquet") if pattern.search(p.stem))


def find_crosswalk(directory: Path) -> Path | None:
    for p in directory.glob("*.parquet"):
        if p.stem.upper() == "CROSSWALK":
            return p
    return None


def read_columns(filepath: Path, col_schema: dict[str, str]) -> pd.DataFrame:
    """Read only needed columns from a parquet file, matched case-insensitively."""
    file_cols_upper = {c.upper(): c for c in pq.read_schema(filepath).names}
    col_map = {
        file_cols_upper[key]: output
        for key, output in col_schema.items()
        if key in file_cols_upper
    }
    if not col_map:
        return pd.DataFrame()
    df = pd.read_parquet(filepath, columns=list(col_map.keys()))
    df = df.rename(columns=col_map)
    df["xml_document_id"] = df["xml_document_id"].astype(str)
    return df


def read_part(directory: Path, part: str, col_schema: dict[str, str]) -> pd.DataFrame | None:
    """Read and concatenate all files matching *part* (handles _ListB variants)."""
    files = find_files(directory, part)
    if not files:
        return None
    frames = [f for f in (read_columns(p, col_schema) for p in files) if not f.empty]
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


# ── Transformations ───────────────────────────────────────────────────────────

def create_nonprofit_type(df: pd.DataFrame) -> pd.DataFrame:
    if "type" not in df.columns:
        df["nonprofit_type"] = 3
        return df
    mask = df["type"].astype(str).str.isnumeric()
    df["nonprofit_type"] = pd.array([pd.NA] * len(df), dtype="Int64")
    df.loc[mask, "nonprofit_type"] = df.loc[mask, "type"].astype(int)
    return df.drop(columns=["type"])


def infer_formation_year(df: pd.DataFrame) -> pd.DataFrame:
    """Infer formation_year from init_ret_cbx when not already present."""
    if "formation_year" in df.columns or "init_ret_cbx" not in df.columns:
        return df
    df["formation_year"] = pd.NA
    mask = df["init_ret_cbx"].astype(str).str.upper() == "Y"
    if "fiscal_year_start" in df.columns:
        df.loc[mask, "formation_year"] = pd.to_datetime(
            df.loc[mask, "fiscal_year_start"], errors="coerce"
        ).dt.year
    return df


def transform_is_last_return(df: pd.DataFrame) -> pd.DataFrame:
    if "is_last_return" not in df.columns:
        return df
    df["is_last_return"] = (
        df["is_last_return"].astype(str).str.upper() == "Y"
    ).astype("Int8")
    return df


def add_uuids(df: pd.DataFrame) -> pd.DataFrame:
    df["id"] = [str(uuid4()) for _ in range(len(df))]
    return df


# ── Extraction ────────────────────────────────────────────────────────────────

def read_form_batch(directory: Path, form_type: str, batch_year: str) -> pd.DataFrame | None:
    """Read, join, and label filer data from one (batch, form) directory."""
    schema = FORM_SCHEMAS[form_type]

    parts = [
        df for part_name, col_schema in schema
        if (df := read_part(directory, part_name, col_schema)) is not None
    ]

    if not parts:
        logger.warning(f"No usable files found in {directory}")
        return None

    result = parts[0]
    for part in parts[1:]:
        result = result.merge(part, on="xml_document_id", how="left")

    # Backfill EIN from Crosswalk when absent (e.g. 2008-2013/F990)
    if "ein" not in result.columns or result["ein"].isna().all():
        cw_path = find_crosswalk(directory)
        if cw_path:
            crosswalk = read_columns(cw_path, CROSSWALK_COLS)
            result = result.merge(crosswalk, on="xml_document_id", how="left")

    result["batch_year"] = batch_year
    result["filing_type"] = form_type
    return result


def build_filer_info(
    filers_dir: Path = FILERS_DIR,
    output_path: Path = OUTPUT_PATH,
) -> None:
    all_frames = []

    for batch_dir in sorted(filers_dir.iterdir()):
        if not batch_dir.is_dir():
            continue
        batch_year = batch_dir.name

        for form_dir in sorted(batch_dir.iterdir()):
            if not form_dir.is_dir():
                continue
            form_type = normalize_form(form_dir.name)
            if form_type is None:
                logger.debug(f"Skipping unrecognized directory: {form_dir}")
                continue

            logger.info(f"Processing {batch_year}/{form_dir.name}")
            df = read_form_batch(form_dir, form_type, batch_year)
            if df is not None:
                logger.info(f"  → {len(df):,} rows")
                all_frames.append(df)

    if not all_frames:
        logger.error("No data extracted — check that parquet files exist in {filers_dir}")
        return

    logger.info(f"Concatenating {len(all_frames)} batches ...")
    result = pd.concat(all_frames, ignore_index=True)

    result = create_nonprofit_type(result)
    result = infer_formation_year(result)
    result = transform_is_last_return(result)
    result = add_uuids(result)
    result = result.drop(columns=["init_ret_cbx"], errors="ignore")

    # Coerce object columns with mixed types (e.g. datetime vs string across
    # batches) to nullable string so PyArrow can serialize them uniformly.
    for col in result.select_dtypes(include=["object", "str"]).columns:
        result[col] = result[col].where(result[col].isna(), result[col].astype(str))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(result):,} rows → {output_path}")


if __name__ == "__main__":
    build_filer_info()

