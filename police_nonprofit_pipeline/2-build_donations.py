"""
Build raw_donation_info.parquet from donation schedule parquet files.

Reads:  data/raw/donations/{batch}/{form}/*.parquet   (all batches)
        data/foundations_old/donations.parquet         (to identify old vs new batches)
Writes: data/processed/raw_donation_info.parquet       (all batches)

Writes incrementally (one section at a time) so memory usage is bounded
by a single section's data rather than the full dataset.

All batches are extracted.  A boolean column `batch_is_new` is set to True
for (batch_year, filing_type) pairs NOT already present in
foundations_old/donations.parquet, and False otherwise.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path
from uuid import uuid4

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from police_nonprofit_pipeline.extraction import (
    normalize_form,
    read_part,
)

DONATIONS_DIR = _PROJ_ROOT / "data" / "raw" / "donations"
OLD_DONATIONS = _PROJ_ROOT / "data" / "foundations_old" / "donations.parquet"
OUTPUT_PATH   = _PROJ_ROOT / "data" / "processed" / "raw_donation_info.parquet"

# ── Column schemas ────────────────────────────────────────────────────────────

SCHED_A = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "SUPPORTED_ORG_ID": "grant_id",
    "NAME": "recipient_name",
    "EIN": "recipient_ein",
    "AMOUNT": "cash_amount",
    "OTHER_SUPPORT": "non_cash_amount",
}

SCHED_F = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "ORG_GRANT_ID": "grant_id",
    "NAME": "recipient_name",
    "EIN": "recipient_ein",
    "CASH_GRANT": "cash_amount",
    "NON_CASH_ASSIST": "non_cash_amount",
    "PURPOSE": "cash_purpose",
    "NON_CASH_DESCR": "non_cash_purpose",
}

SCHED_I = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "GOV_GRANT_ID": "grant_id",
    "ORG_NAME": "recipient_name",
    "EIN": "recipient_ein",
    "ORG_CASH": "cash_amount",
    "ORG_NON_CASH": "non_cash_amount",
    "GRANT_PURPOSE": "cash_purpose",
    "ORG_DESCR_NON_CASH": "non_cash_purpose",
    "STREET": "recipient_address_street",
    "CITY": "recipient_address_city",
    "STATE": "recipient_address_state",
    "COUNTRY": "recipient_address_country",
    "ZIP": "recipient_address_zip",
}

PF990_XV = {
    "XML_DOCUMENT_ID": "xml_document_id",
    "PAID_GRANT_ID": "grant_id",
    "ORGNAME": "recipient_name",
    "EIN": "recipient_ein",
    "AMOUNT": "cash_amount",
    "GRANT_PURPOSE": "cash_purpose",
    "STREET": "recipient_address_street",
    "CITY": "recipient_address_city",
    "STATE": "recipient_address_state",
    "COUNTRY": "recipient_address_country",
    "ZIP": "recipient_address_zip",
    "GRANT_YEAR": "year",
}

# ── Form schemas ──────────────────────────────────────────────────────────────
# Each entry: (file_pattern, col_schema, section_label)
# Each section produces rows that are stacked vertically — no horizontal join.

FORM_SCHEMAS: dict[str, list[tuple[str, dict, str]]] = {
    "F990": [
        ("sched_a_part_i",  SCHED_A,  "Schedule A Part I Supported Orgs"),
        ("sched_f_part_ii", SCHED_F,  "Schedule F Part II Org Grant"),
        ("sched_i_part_ii", SCHED_I,  "Schedule I Part II Gov Grant"),
    ],
    "F990EZ": [
        ("sched_a",         SCHED_A,  "Schedule A Supported Orgs"),
    ],
    "PF990": [
        ("part_xv",         PF990_XV, "Part XV Grants Paid"),
    ],
}

# Fixed output schema — all columns are nullable strings so that sections
# with different column subsets can all be cast to it without type conflicts.
OUTPUT_SCHEMA = pa.schema([
    pa.field("xml_document_id",          pa.string()),
    pa.field("grant_id",                 pa.string()),
    pa.field("recipient_name",           pa.string()),
    pa.field("recipient_ein",            pa.string()),
    pa.field("cash_amount",              pa.string()),
    pa.field("non_cash_amount",          pa.string()),
    pa.field("cash_purpose",             pa.string()),
    pa.field("non_cash_purpose",         pa.string()),
    pa.field("recipient_address_street", pa.string()),
    pa.field("recipient_address_city",   pa.string()),
    pa.field("recipient_address_state",  pa.string()),
    pa.field("recipient_address_country",pa.string()),
    pa.field("recipient_address_zip",    pa.string()),
    pa.field("year",                     pa.string()),
    pa.field("batch_year",               pa.string()),
    pa.field("filing_type",              pa.string()),
    pa.field("filing_section",           pa.string()),
    pa.field("id",                       pa.string()),
    pa.field("batch_is_new",             pa.bool_()),
])

OUTPUT_COLS = [f.name for f in OUTPUT_SCHEMA]


def prepare_section(
    df: pd.DataFrame, batch_year: str, form_type: str, section_label: str,
    batch_is_new: bool = True,
) -> pa.Table:
    """Label, fill missing columns, coerce types, and convert to an Arrow table."""
    df["batch_year"] = batch_year
    df["filing_type"] = form_type
    df["filing_section"] = section_label
    df["id"] = [str(uuid4()) for _ in range(len(df))]

    string_cols = [c for c in OUTPUT_COLS if c != "batch_is_new"]
    for col in string_cols:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[string_cols]

    # Cast every string column to nullable string regardless of source dtype,
    # since the output schema is all-string and source files may have
    # integer/float columns (e.g. grant_id as int32).
    for col in df.columns:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str))

    # Set batch_is_new after string casting so it stays boolean
    df["batch_is_new"] = batch_is_new

    return pa.Table.from_pandas(df, schema=OUTPUT_SCHEMA, preserve_index=False)


def load_old_batch_pairs(old_donations_path: Path) -> set[tuple[str, str]]:
    """Return a set of (batch_year, filing_type) pairs already in the old donations file.
    These batches are marked batch_is_new=False but are still extracted."""
    if not old_donations_path.exists():
        logger.warning(f"Old donations file not found at {old_donations_path} — all batches marked new")
        return set()

    old = pd.read_parquet(old_donations_path, columns=["batch_year", "filing_type"])
    pairs: set[tuple[str, str]] = set()
    for batch_year, filing_type in old[["batch_year", "filing_type"]].drop_duplicates().itertuples(index=False):
        normalised = normalize_form(str(filing_type))
        pairs.add((str(batch_year), normalised if normalised is not None else str(filing_type)))

    logger.info(f"Loaded {len(pairs)} old (batch, filing) pairs from {old_donations_path.name} — will be marked batch_is_new=False")
    return pairs


def build_donations(
    donations_dir: Path = DONATIONS_DIR,
    old_donations: Path = OLD_DONATIONS,
    output_path: Path = OUTPUT_PATH,
) -> None:
    old_pairs = load_old_batch_pairs(old_donations)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = pq.ParquetWriter(output_path, OUTPUT_SCHEMA)
    total_rows = 0

    try:
        for batch_dir in sorted(donations_dir.iterdir()):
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

                is_new = (batch_year, form_type) not in old_pairs

                for part_pattern, col_schema, section_label in FORM_SCHEMAS[form_type]:
                    df = read_part(form_dir, part_pattern, col_schema)
                    if df is None or df.empty:
                        continue

                    logger.info(
                        f"{batch_year}/{form_dir.name} — {section_label}: {len(df):,} rows "
                        f"(batch_is_new={is_new})"
                    )
                    table = prepare_section(df, batch_year, form_type, section_label, batch_is_new=is_new)
                    writer.write_table(table)
                    total_rows += len(table)

                    del df, table
                    gc.collect()
    finally:
        writer.close()

    logger.success(f"Wrote {total_rows:,} rows → {output_path}")


if __name__ == "__main__":
    build_donations()
