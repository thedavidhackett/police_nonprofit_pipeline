"""
Combine foundations_old data with the latest interim outputs into unified
processed files, using the foundations_old column schema as the canonical
column names throughout.

For each entity type:
  - New columns that correspond to old columns are renamed to the old name.
  - Columns present only in old are added as null for new rows.
  - Columns present only in new are dropped.
  - Old and new DataFrames are then concatenated.

Special cases:
  - composites: new has a named index ('id'); reset to column before concat.
  - addresses:  new uses address_id/lat/lon; old uses id/latitude/longitude.
                Old 'Unnamed: 0' column is dropped.
  - filers:     new (filer_matches_v3, batch_is_new=True only) uses clean column
                names for what old calls *_raw; composite_id is recovered by
                joining through cleaned_orgs_v4.  Old 'Unnamed: 0' dropped.
  - donations:  new (donation_matches_v1) uses clean names for old *_raw cols;
                batch_is_new=False rows overlap with foundations_old but come
                from a different match pass — kept as-is (no dedup performed).
  - achievements: no foundations_old counterpart; written through unchanged.

Reads (new):
  data/interim/composites/composites_v6.parquet
  data/interim/orgs/cleaned_orgs_v4.parquet
  data/interim/addresses/addresses_v3.parquet
  data/interim/board_members_v1.parquet
  data/interim/contractors_v2.parquet
  data/interim/lobbying_v2.parquet
  data/interim/related_orgs_v1.parquet
  data/interim/contributors_v1.parquet
  data/interim/donation_matches_v1.parquet
  data/interim/filer_matches_v3.parquet
  data/interim/achievements_v1.parquet

Reads (old):
  data/foundations_old/{composites,orgs,addresses,boards,contractors,
                        lobbying,related_orgs,contributors,donations,
                        filers}.parquet

Writes (data/processed/foundations_new/):
  composites.parquet
  orgs.parquet
  addresses.parquet
  board_members.parquet
  contractors.parquet
  lobbying.parquet
  related_orgs.parquet
  contributors.parquet
  donations.parquet
  filers.parquet
  achievements.parquet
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
    PROCESSED_DATA_DIR,
)

OUT_DIR = PROCESSED_DATA_DIR / "foundations_new"

FOUNDATIONS_OLD = _PROJ_ROOT / "data" / "foundations_old"
INTERIM         = INTERIM_DATA_DIR
INTERIM_COMP    = INTERIM / "composites"
INTERIM_ADDR    = INTERIM / "addresses"


# ── Helpers ────────────────────────────────────────────────────────────────────

def _align_and_concat(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """
    Align new to the old column schema, then concatenate.

    Columns in old but not new → added to new as null.
    Columns in new but not old → dropped from new.

    For shared columns where dtypes differ, both sides are cast to object
    (string-compatible) to avoid pyarrow type conflicts on write.
    """
    for col in old.columns:
        if col not in new.columns:
            new[col] = None
    new = new[old.columns]

    combined = pd.concat([old, new], ignore_index=True)

    # After concat, object columns may contain mixed Python types (e.g. int + str
    # from different batches). Cast each object column to a uniform string type so
    # pyarrow can serialize cleanly, preserving nulls.
    for col in combined.select_dtypes("object").columns:
        if combined[col].map(type).nunique() > 1:
            nulls = combined[col].isna()
            combined[col] = combined[col].astype(str)
            combined.loc[nulls, col] = None

    return combined


# ── composites ─────────────────────────────────────────────────────────────────

def _combine_composites() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "composites.parquet")
    new = pd.read_parquet(INTERIM_COMP / "composites_v7.parquet")

    # Join geo_level for old police composites (produced by script 21)
    old_geo_path = INTERIM_COMP / "old_geo_levels.parquet"
    if old_geo_path.exists():
        old_geo = pd.read_parquet(old_geo_path)
        old = old.merge(old_geo, on="id", how="left")
    else:
        logger.warning(
            "old_geo_levels.parquet not found — run 21-predict_geography.py first. "
            "geo_level will be null for old composites."
        )
        old["geo_level"] = None

    # New index is named 'id'; reset to column
    new = new.reset_index()                          # → column 'id'
    new = new.rename(columns={"category_score": "score"})
    # sub_category_score has no old equivalent — dropped by _align_and_concat
    # low_confidence / geo_level not in new-only cols → handled by _align_and_concat

    return _align_and_concat(old, new)


# ── orgs ───────────────────────────────────────────────────────────────────────

def _combine_orgs() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "orgs.parquet")
    new = pd.read_parquet(INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet")
    # consider_pd not in new → added as null by _align_and_concat
    return _align_and_concat(old, new)


# ── addresses ──────────────────────────────────────────────────────────────────

def _combine_addresses() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "addresses.parquet")
    old = old.drop(columns=["Unnamed: 0"], errors="ignore")

    new = pd.read_parquet(INTERIM_ADDR / "addresses_v3.parquet")
    new = new.rename(columns={
        "address_id": "id",
        "lat":        "latitude",
        "lon":        "longitude",
    })
    # street/match/matchtype/parsed/tigerlineid/side/tract/block/geo_precision
    # → no old equivalents, dropped by _align_and_concat
    # score/geometry/cbsa_id → no new equivalents, added as null

    return _align_and_concat(old, new)


# ── board_members ──────────────────────────────────────────────────────────────

def _combine_board_members() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "boards.parquet")
    new = pd.read_parquet(INTERIM / "board_members_v1.parquet")

    new = new.rename(columns={
        "source_id": "person_id",
        "batch":     "batch_year",
    })
    # Old name_raw/title_raw/gender/etc. not in new → added as null
    return _align_and_concat(old, new)


# ── contractors ────────────────────────────────────────────────────────────────

def _combine_contractors() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "contractors.parquet")
    new = pd.read_parquet(INTERIM / "contractors_v2.parquet")

    new = new.rename(columns={
        "source_id": "contractor_id",
        "comp":      "compensation",
        "batch":     "batch_year",
    })
    # new 'street' has no old equivalent (old uses address_raw/address) → dropped
    # old address_raw/address/service_code/etc. → added as null
    return _align_and_concat(old, new)


# ── lobbying ───────────────────────────────────────────────────────────────────

def _combine_lobbying() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "lobbying.parquet")
    new = pd.read_parquet(INTERIM / "lobbying_v2.parquet")

    new = new.rename(columns={
        "source_id": "org_id",
        "batch":     "batch_year",
    })
    return _align_and_concat(old, new)


# ── related_orgs ───────────────────────────────────────────────────────────────

def _combine_related_orgs() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "related_orgs.parquet")
    new = pd.read_parquet(INTERIM / "related_orgs_v1.parquet")

    new = new.rename(columns={
        "source_id": "org_id",
        "batch":     "batch_year",
    })
    return _align_and_concat(old, new)


# ── contributors ───────────────────────────────────────────────────────────────

def _combine_contributors() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "contributors.parquet")
    new = pd.read_parquet(INTERIM / "contributors_v1.parquet")

    new = new.rename(columns={
        "source_id":           "org_id",
        "batch":               "batch_year",
        "total_contributions": "cash_amount",
    })
    return _align_and_concat(old, new)


# ── donations ──────────────────────────────────────────────────────────────────

def _combine_donations() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "donations.parquet")
    new = pd.read_parquet(INTERIM / "donation_matches_v1.parquet")

    new = new.rename(columns={
        "recipient_name":             "recipient_name_raw",
        "recipient_ein":              "recipient_ein_raw",
        "cash_amount":                "cash_amount_raw",
        "non_cash_amount":            "non_cash_amount_raw",
        "cash_purpose":               "cash_purpose_raw",
        "non_cash_purpose":           "non_cash_purpose_raw",
        "year":                       "year_raw",
        "grant_id":                   "grant_id_raw",
        "recipient_address_street":   "recipient_address_street_raw",
        "recipient_address_city":     "recipient_address_city_raw",
        "recipient_address_state":    "recipient_address_state_raw",
        "recipient_address_country":  "recipient_address_country_raw",
        "recipient_address_zip":      "recipient_address_zip_raw",
    })
    # batch_is_new/_addr_key → no old equivalent, dropped by _align_and_concat
    # composite_id/name/street/city/state/country/zip/website/ein/
    # name_long/address_id/consider_pd → old-only, added as null
    combined = _align_and_concat(old, new)
    before = len(combined)
    combined = combined.drop_duplicates(subset=["xml_document_id", "grant_id_raw"])
    logger.info(f"  donations: dropped {before - len(combined):,} duplicate rows")
    return combined


# ── filers ─────────────────────────────────────────────────────────────────────

def _combine_filers() -> pd.DataFrame:
    old = pd.read_parquet(FOUNDATIONS_OLD / "filers.parquet")

    new = pd.read_parquet(INTERIM / "filer_matches_v3.parquet")
    logger.info(f"  filers: {len(new):,} rows from filer_matches_v3")

    # Recover composite_id by joining through the new orgs table
    orgs = pd.read_parquet(INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet",
                           columns=["id", "composite_id"])
    new = new.merge(orgs.rename(columns={"id": "filer_id"}),
                    left_on="id", right_on="filer_id", how="left")
    logger.info(
        f"  filers: composite_id recovered for "
        f"{new['composite_id'].notna().sum():,} / {len(new):,} new rows"
    )

    new = new.rename(columns={
        "mission":            "mission_raw",
        "trade_name":         "trade_name_raw",
        "dba":                "dba_raw",
        "fiscal_year_start":  "fiscal_year_start_raw",
        "fiscal_year_end":    "fiscal_year_end_raw",
        "formation_year":     "formation_year_raw",
        "is_last_return":     "is_last_return_raw",
        "total_revenue":      "total_revenue_raw",
        "total_expenses":     "total_expenses_raw",
        "nonprofit_type":     "nonprofit_type_raw",
        "contribution_revenue": "contribution_revenue_raw",
        "contribution_revenue_prior_year": "contribution_revenue_prior_year_raw",
        "total_revenue_prior_year": "total_revenue_prior_year_raw",
        "total_expenses_prior_year": "total_expenses_prior_year_raw",
        "total_volunteers": "total_volunteers_raw",
        "total_employees": "total_employees_raw",
        "government_grant_revenue": "government_grant_revenue_raw",
        "service_revenue": "service_revenue_raw",
        "service_revenue_prior_year": "service_revenue_prior_year_raw",

    })
    # New-only financial cols / flags → no old equivalents, dropped
    # Old name_raw/ein_raw/street_raw/etc. → added as null

    combined = _align_and_concat(old, new)
    before = len(combined)
    combined = combined.drop_duplicates(subset=["xml_document_id"])
    logger.info(f"  filers: dropped {before - len(combined):,} duplicate rows")
    return combined


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tasks = [
        ("composites",   _combine_composites,   "composites.parquet"),
        ("orgs",         _combine_orgs,          "orgs.parquet"),
        ("addresses",    _combine_addresses,     "addresses.parquet"),
        ("board_members",_combine_board_members, "board_members.parquet"),
        ("contractors",  _combine_contractors,   "contractors.parquet"),
        ("lobbying",     _combine_lobbying,      "lobbying.parquet"),
        ("related_orgs", _combine_related_orgs,  "related_orgs.parquet"),
        ("contributors", _combine_contributors,  "contributors.parquet"),
        ("donations",    _combine_donations,     "donations.parquet"),
        ("filers",       _combine_filers,        "filers.parquet"),
    ]

    for name, fn, out_name in tasks:
        logger.info(f"Combining {name} ...")
        df = fn()
        out = OUT_DIR / out_name
        df.to_parquet(out, index=False)
        logger.success(f"  {name}: {len(df):,} rows → {out}")

    # Achievements: no foundations_old counterpart, pass through as-is
    logger.info("Copying achievements ...")
    ach = pd.read_parquet(INTERIM / "achievements_v1.parquet")
    out = OUT_DIR / "achievements.parquet"
    ach.to_parquet(out, index=False)
    logger.success(f"  achievements: {len(ach):,} rows → {out}")

    # cities / counties / cbsas: copy from foundations_old as-is
    for name in ("cities", "counties", "cbsas"):
        logger.info(f"Copying {name} ...")
        df = pd.read_parquet(FOUNDATIONS_OLD / f"{name}.parquet")
        out = OUT_DIR / f"{name}.parquet"
        df.to_parquet(out, index=False)
        logger.success(f"  {name}: {len(df):,} rows → {out}")

    # Apply final manual composite_id corrections to the combined orgs
    logger.info("Applying final orgs edits ...")
    orgs_path = OUT_DIR / "orgs.parquet"
    orgs = pd.read_parquet(orgs_path)
    _apply_final_orgs_edits(orgs)
    orgs.to_parquet(orgs_path, index=False)
    logger.success(f"  orgs after edits: {len(orgs):,} rows → {orgs_path}")


def _apply_final_orgs_edits(orgs: pd.DataFrame) -> None:
    """
    Manual composite_id corrections from final_edits.py, applied in-place.
    Each assignment redirects orgs matched by EIN or existing composite_id
    to the correct composite.
    """
    # fmt: off
    ein_fixes: list[tuple[str, str]] = [
        ("44-0540176", "84283e69-08a3-478c-878f-34b45cfaec30"),
        ("81-3899442", "52673bd3-51c6-47ea-95ec-40465c47bc24"),
        ("33-0363138", "e6c12ec0-bfab-477d-8ffb-e26e0ddf8119"),
        ("76-0455030", "0c51acd6-8639-4d8b-b21a-8e6a023faebc"),
        ("42-1633311", "92b6452e-3b5c-4fab-bb88-52b3d6f897c9"),
        ("82-2417033", "e84ec57c-87ab-4892-a486-08d0c5b542c9"),
        ("20-0235341", "198fb1bf-4bbd-4e03-8f1e-26db30a37590"),
        ("59-1127259", "7deff16a-1d76-4c57-b2f0-f30ae6894bed"),
        ("82-1902020", "6249c030-7999-423d-87b6-275aa007e008"),
        ("46-2975046", "e4117a15-f7e5-4591-86be-31e33ede0f58"),
        ("30-0056848", "b8354a14-8d61-4523-8403-ed793dbf5e06"),
        ("74-6000978", "dc2a7947-818c-41e1-9148-12f75950b0b3"),
        ("52-6057916", "77aea993-51f7-4811-8af1-6a47ca066e9b"),
        ("52-0999206", "0d1e230a-513f-48dd-b60b-bc2cd645bdd9"),
        ("51-0062049", "ced671c4-4e3c-4939-aaef-15e0c33ee53a"),
        ("51-0210787", "03c6f9f5-fcb7-4b34-8284-9903b5e7166d"),
        ("52-1183585", "258e43e5-1dbc-48e9-91bc-97dfd8d92ed4"),
    ]

    composite_id_fixes: list[tuple[str, str]] = [
        ("737d0df0-b9f4-481e-b12d-cb4312d2e105", "a51fb67e-6d3a-4128-a73a-0e65bba246ed"),
        ("b1463c86-6bf9-4f35-bbac-d85372cd9749", "8f10fc2c-1242-4b4d-ac53-824829bb765a"),
        ("0ce4ca6d-be57-42a8-9ce7-502609eb7b26", "49106769-e15b-44f7-8b24-7bc16223961e"),
        ("fedf89c4-3de1-4bd1-9475-c6d2f106b9a6", "36aaef04-fca3-4956-a07b-1a93bb427618"),
        ("6b440a00-d906-45da-990e-5f2010d586e5", "c6fc26bf-5842-45f0-9fd7-4540038b578d"),
        ("b9580708-853d-4588-bd16-a3e1255f5b4a", "352df590-ea0b-4205-b305-92e98eb8262c"),
        ("eb66451f-ca3f-4332-919d-d35a1c808e73", "0df0ac89-318c-46d0-85c2-78852140af4f"),
        ("c45e2c10-a5b8-43b1-8305-3665889c3ccd", "a65f52f0-eab1-49f1-81e7-f11bf3eba34f"),
    ]
    # fmt: on

    for ein, new_comp in ein_fixes:
        mask = orgs["ein"] == ein
        if mask.any():
            orgs.loc[mask, "composite_id"] = new_comp
            logger.info(f"  EIN {ein} → composite_id {new_comp} ({mask.sum()} rows)")
        else:
            logger.warning(f"  EIN {ein} not found in combined orgs")

    for old_comp, new_comp in composite_id_fixes:
        mask = orgs["composite_id"] == old_comp
        if mask.any():
            orgs.loc[mask, "composite_id"] = new_comp
            logger.info(f"  composite_id {old_comp} → {new_comp} ({mask.sum()} rows)")
        else:
            logger.warning(f"  composite_id {old_comp} not found in combined orgs")


if __name__ == "__main__":
    main()
