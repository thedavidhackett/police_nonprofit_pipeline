"""
Shared utilities for extracting and reading parquet files.

Used by 1-build_filer_info.py and 2-build_donations.py.
"""
from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pyarrow.parquet as pq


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
    """Find parquet files for *part* case-insensitively, including _ListB variants.

    Matches on either:
    - suffix: ``_<part>(_|$)`` — e.g. f990_Sched_I_Part_II_Gov_Grant
    - prefix: ``^<part>(_|$)`` — e.g. SCHED_I_PART_II_GOV_GRANT (no form prefix)

    The boundary check (``_`` or end-of-stem) prevents false positives such as
    'part_i' matching 'part_iii'.
    """
    suffix_pat = re.compile(rf"_{re.escape(part)}(?:_|$)", re.IGNORECASE)
    prefix_pat = re.compile(rf"^{re.escape(part)}(?:_|$)", re.IGNORECASE)
    return sorted(
        p for p in directory.glob("*.parquet")
        if suffix_pat.search(p.stem) or prefix_pat.search(p.stem)
    )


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


def add_uuids(df: pd.DataFrame) -> pd.DataFrame:
    df["id"] = [str(uuid4()) for _ in range(len(df))]
    return df


def coerce_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce object columns with mixed types to nullable string before writing parquet.

    After concatenating DataFrames from multiple batches, columns like
    fiscal_year_start may contain a mix of datetime and string values.
    PyArrow can't serialize these, so we unify them as strings (preserving nulls).
    """
    for col in df.select_dtypes(include=["object", "str"]).columns:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str))
    return df
