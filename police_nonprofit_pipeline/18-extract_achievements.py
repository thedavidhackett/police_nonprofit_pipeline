"""
Extract achievement / program-service data for Police Nonprofit filers.

Reads achievement parquet files from data/raw/achievements/{batch}/{form}/,
filters to rows whose XML_DOCUMENT_ID belongs to a Police Nonprofit composite
(new or old), converts each form type to a unified long format, and combines
all into a single output file.

Form-type logic
---------------
F990  : One wide row per filing with slots A / B / C, each having
        SERVICE_, EXPENSES_, GRANT_, REVENUE_, CODE_ columns.
        Melted to one row per non-empty slot.

F990EZ: One wide row per filing with slots 28 / 29 / 30, each having
        SERVICE_, GRANT_, EXPENSES_ (note: EXPENSES_{n}a suffix), and
        FOREIGN_ (checkbox — dropped) columns.
        Melted to one row per non-empty slot.

PF990 : Already long — one row per activity with ACTIVITY and EXPENSES columns.

Unified output columns
----------------------
  xml_document_id  str
  service          str   — description text
  expenses         float
  grant            float — nullable (not available in PF990)
  revenue          float — nullable (F990 only)
  code             str   — nullable (F990 only, where present)
  fye              str   — fiscal-year-end date (where available)
  source_form      str   — F990 | F990EZ | PF990
  batch            str   — e.g. "2014-2017"

Reads:
  data/raw/achievements/{batch}/{form}/
  data/interim/composites/composites_v3.parquet
  data/foundations_old/composites.parquet
  data/interim/orgs/cleaned_orgs_v4.parquet
  data/foundations_old/orgs.parquet

Writes:
  data/interim/achievements_v1.parquet
"""
from __future__ import annotations

import sys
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

NEW_COMPOSITES_IN = INTERIM_DATA_DIR / "composites" / "composites_v3.parquet"
OLD_COMPOSITES_IN = _PROJ_ROOT / "data" / "foundations_old" / "composites.parquet"
NEW_ORGS_IN       = INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet"
OLD_ORGS_IN       = _PROJ_ROOT / "data" / "foundations_old" / "orgs.parquet"

RAW_ACHIEVEMENTS_DIR = RAW_DATA_DIR / "achievements"

ACHIEVEMENTS_OUT = INTERIM_DATA_DIR / "achievements_v1.parquet"

POLICE_LABEL = "Police Nonprofit"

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


# ── Police xml_document_id resolution ─────────────────────────────────────────

def _get_police_xml_ids(
    new_composites: pd.DataFrame,
    old_composites: pd.DataFrame,
    new_orgs: pd.DataFrame,
    old_orgs: pd.DataFrame,
) -> set[str]:
    """Return xml_document_ids for all Police Nonprofit orgs (new + old)."""
    # New composites index is the composite id
    new_police_ids = set(
        new_composites[new_composites["category_label"] == POLICE_LABEL].index
    )
    old_police_ids = set(
        old_composites.loc[old_composites["category_label"] == POLICE_LABEL, "id"]
    )

    # xml_document_ids from new orgs whose composite is a police nonprofit
    new_xml_ids = set(
        new_orgs.loc[
            new_orgs["composite_id"].isin(new_police_ids), "xml_document_id"
        ].astype(str)
    )
    # xml_document_ids from old orgs whose composite is a police nonprofit
    old_xml_ids = set(
        old_orgs.loc[
            old_orgs["composite_id"].isin(old_police_ids), "xml_document_id"
        ].astype(str)
    )

    all_xml_ids = new_xml_ids | old_xml_ids
    logger.info(
        f"  {len(new_police_ids):,} new + {len(old_police_ids):,} old police composite IDs "
        f"→ {len(new_xml_ids):,} new + {len(old_xml_ids):,} old xml_document_ids "
        f"= {len(all_xml_ids):,} unique"
    )
    return all_xml_ids


# ── F990 extraction ────────────────────────────────────────────────────────────

_F990_PATHS = {
    "2008-2013": "F990/F990_PART_III_ACHIEVEMENTS.parquet",
    "2014-2017": "F990/f990_Part_III_Achievements.parquet",
    "2018-2019": "F990/f990_Part_III_Achievements.parquet",
    "2019":      "F990/f990_Part_III_Achievements.parquet",
    "2019-2021": "F990/f990_Part_III_Achievements.parquet",
    "2021-2025": "F990/f990_Part_III_Achievements.parquet",
}


def _extract_f990(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    rel = _F990_PATHS.get(batch)
    if rel is None:
        return None
    path = RAW_ACHIEVEMENTS_DIR / batch / rel
    if not path.exists():
        return None

    df = pd.read_parquet(path)
    xml_col = next((c for c in df.columns if c.upper() == "XML_DOCUMENT_ID"), None)
    if xml_col is None:
        logger.warning(f"  No XML_DOCUMENT_ID in {path.name} — skipping")
        return None

    df = df[df[xml_col].astype(str).isin(xml_ids)].copy()
    if df.empty:
        return None

    # Normalise column names to uppercase for uniform access
    df.columns = df.columns.str.upper()

    fye_col_present = "FYE" in df.columns

    rows = []
    for slot in ["A", "B", "C"]:
        slot_data: dict[str, object] = {
            "xml_document_id": df["XML_DOCUMENT_ID"].astype(str),
        }
        if fye_col_present:
            slot_data["fye"] = df["FYE"]

        service_col = f"SERVICE_{slot}"
        if service_col not in df.columns:
            continue
        slot_data["service"] = df[service_col]

        for out_name, prefix in [
            ("expenses", "EXPENSES"),
            ("grant",    "GRANT"),
            ("revenue",  "REVENUE"),
        ]:
            col = f"{prefix}_{slot}"
            slot_data[out_name] = df[col] if col in df.columns else None

        code_col = f"CODE_{slot}"
        slot_data["code"] = df[code_col] if code_col in df.columns else None

        slot_df = pd.DataFrame(slot_data)
        rows.append(slot_df)

    if not rows:
        return None

    result = pd.concat(rows, ignore_index=True)
    result = result[result["service"].notna() & (result["service"].str.strip() != "")]
    result["source_form"] = "F990"
    result["batch"] = batch
    return result


# ── F990EZ extraction ──────────────────────────────────────────────────────────

_F990EZ_PATHS = {
    "2008-2013":      "F990EZ/F990EZ_Part_III_Achievements.parquet",
    "2008-2013-upd":  "F990EZ_UPDATED/F990EZ_Part_III_Achievements.parquet",
    "2014-2017":      "F990EZ/F990EZ_Part_III_Achievements.parquet",
    "2017-2019":      "F990EZ/F990EZ_Part_III_Achievements.parquet",
    "2019-2021":      "F990EZ/F990EZ_Part_III_Achievements.parquet",
    "2021-2025":      "F990EZ/F990EZ_Part_III_Achievements.parquet",
}

# The 2008-2013 batch has two F990EZ files: the base and the UPDATED one (which
# adds EINs). We load both and deduplicate on XML_DOCUMENT_ID so each filing
# appears only once.
_F990EZ_EXTRA = {
    "2008-2013": "F990EZ_UPDATED/F990EZ_Part_III_Achievements.parquet",
}


def _load_f990ez_for_batch(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    """Load and deduplicate F990EZ achievement rows for one batch."""
    paths = []
    rel = _F990EZ_PATHS.get(batch)
    if rel:
        paths.append(RAW_ACHIEVEMENTS_DIR / batch / rel)

    extra_rel = _F990EZ_EXTRA.get(batch)
    if extra_rel:
        paths.append(RAW_ACHIEVEMENTS_DIR / batch / extra_rel)

    frames = []
    for path in paths:
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df.columns = df.columns.str.upper()
        xml_col = next((c for c in df.columns if c.upper() == "XML_DOCUMENT_ID"), None)
        if xml_col is None:
            continue
        df = df[df[xml_col].astype(str).isin(xml_ids)].copy()
        if not df.empty:
            frames.append(df)

    if not frames:
        return None

    combined = pd.concat(frames, ignore_index=True)
    # Deduplicate: prefer rows with EIN (C_EIN not null) over those without
    if "C_EIN" in combined.columns:
        combined = combined.sort_values("C_EIN", na_position="last")
    combined = combined.drop_duplicates(subset=["XML_DOCUMENT_ID"])
    return combined


def _extract_f990ez(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    df = _load_f990ez_for_batch(batch, xml_ids)
    if df is None or df.empty:
        return None

    fye_col_present = "FYE" in df.columns

    rows = []
    for slot_num in [28, 29, 30]:
        slot_data: dict[str, object] = {
            "xml_document_id": df["XML_DOCUMENT_ID"].astype(str),
        }
        if fye_col_present:
            slot_data["fye"] = df["FYE"]

        service_col = f"SERVICE_{slot_num}"
        if service_col not in df.columns:
            continue
        slot_data["service"] = df[service_col]

        expenses_col = f"EXPENSES_{slot_num}A"
        grant_col    = f"GRANT_{slot_num}"
        slot_data["expenses"] = df[expenses_col] if expenses_col in df.columns else None
        slot_data["grant"]    = df[grant_col]    if grant_col    in df.columns else None
        # F990EZ has no REVENUE or CODE columns for achievements
        slot_data["revenue"]  = None
        slot_data["code"]     = None

        slot_df = pd.DataFrame(slot_data)
        rows.append(slot_df)

    if not rows:
        return None

    result = pd.concat(rows, ignore_index=True)
    result = result[result["service"].notna() & (result["service"].str.strip() != "")]
    result["source_form"] = "F990EZ"
    result["batch"] = batch
    return result


# ── PF990 extraction ───────────────────────────────────────────────────────────

_PF990_PATHS = {
    "2014-2017": "PF990/PF990_Part_IX_Activities.parquet",
    "2019-2021": "PF990/PF990_Part_IX_Activities.parquet",
    "2021-2025": "PF990/PF990_Part_IX_Activities.parquet",
}


def _extract_pf990(batch: str, xml_ids: set[str]) -> pd.DataFrame | None:
    rel = _PF990_PATHS.get(batch)
    if rel is None:
        return None
    path = RAW_ACHIEVEMENTS_DIR / batch / rel
    if not path.exists():
        return None

    df = pd.read_parquet(path)
    df.columns = df.columns.str.upper()

    xml_col = next((c for c in df.columns if c.upper() == "XML_DOCUMENT_ID"), None)
    if xml_col is None:
        logger.warning(f"  No XML_DOCUMENT_ID in {path.name} — skipping")
        return None

    df = df[df[xml_col].astype(str).isin(xml_ids)].copy()
    if df.empty:
        return None

    out = pd.DataFrame({
        "xml_document_id": df[xml_col].astype(str),
        "service":         df["ACTIVITY"] if "ACTIVITY" in df.columns else None,
        "expenses":        pd.to_numeric(df["EXPENSES"], errors="coerce") if "EXPENSES" in df.columns else None,
        "grant":           None,
        "revenue":         None,
        "code":            None,
    })
    if "FYE" in df.columns:
        out["fye"] = df["FYE"].values

    out = out[out["service"].notna() & (out["service"].str.strip() != "")]
    out["source_form"] = "PF990"
    out["batch"] = batch
    return out


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("Loading composite and org tables…")
    new_composites = pd.read_parquet(NEW_COMPOSITES_IN)
    old_composites = pd.read_parquet(OLD_COMPOSITES_IN)
    new_orgs       = pd.read_parquet(NEW_ORGS_IN)
    old_orgs       = pd.read_parquet(OLD_ORGS_IN)

    logger.info("Resolving police nonprofit xml_document_ids…")
    police_xml_ids = _get_police_xml_ids(
        new_composites, old_composites, new_orgs, old_orgs
    )

    all_frames: list[pd.DataFrame] = []

    for batch in BATCHES:
        logger.info(f"Processing batch {batch}…")

        for extractor, label in [
            (_extract_f990,   "F990"),
            (_extract_f990ez, "F990EZ"),
            (_extract_pf990,  "PF990"),
        ]:
            df = extractor(batch, police_xml_ids)
            if df is not None and not df.empty:
                logger.info(f"  {label}: {len(df):,} rows")
                all_frames.append(df)
            else:
                logger.info(f"  {label}: no rows")

    if not all_frames:
        logger.error("No achievement rows found — output not written.")
        return

    logger.info("Combining all frames…")
    result = pd.concat(all_frames, ignore_index=True)

    # Enforce consistent dtypes
    result["xml_document_id"] = result["xml_document_id"].astype(str)
    result["service"]         = result["service"].astype(str)
    for col in ["expenses", "grant", "revenue"]:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    for col in ["code", "fye", "source_form", "batch"]:
        if col in result.columns:
            nulls = result[col].isna()
            result[col] = result[col].astype(str)
            result.loc[nulls, col] = None

    # Canonical column order
    col_order = [
        "xml_document_id", "service", "expenses", "grant", "revenue",
        "code", "fye", "source_form", "batch",
    ]
    result = result[[c for c in col_order if c in result.columns]]

    logger.info(f"Total rows: {len(result):,}")
    logger.info(f"source_form counts:\n{result['source_form'].value_counts().to_string()}")
    logger.info(f"Writing → {ACHIEVEMENTS_OUT}")
    result.to_parquet(ACHIEVEMENTS_OUT, index=False)
    logger.success("Done.")


if __name__ == "__main__":
    main()
