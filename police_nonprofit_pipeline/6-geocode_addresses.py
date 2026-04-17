"""
Assign stable IDs and geocode unique addresses from the cleaned org table.

Reads:  data/interim/orgs/cleaned_orgs_v1.parquet
        data/foundations_old/addresses.parquet   (already-geocoded addresses)
        data/external/counties_list_v2           (GEOID → county UUID crosswalk)
Writes: data/interim/orgs/cleaned_orgs_v2.parquet       — orgs with address_id
        data/interim/addresses/addresses_v1.parquet     — NEW addresses only, with geocode results

Pipeline:

  Stage 1 — Assign UUIDs
    Each unique address (street, city, state, zip) is matched against
    foundations_old/addresses.parquet by exact (street, city, state, zip).
    Matched addresses reuse the old address_id; unmatched addresses receive
    a new deterministic UUID5. The address_id is joined back onto the org table.

  Stage 2 — Geocode via Census API
    Only new (unmatched) addresses are submitted to the Census Geocoder batch
    API in chunks of 5,000. returntype='geographies' returns lat/lon plus
    statefp, countyfp, tract, and block for matched rows.

  Stage 3 — ZIP centroid fallback
    Unmatched rows are geocoded to the ZIP code centroid using pgeocode.
    statefp and countyfp are constructed from the pgeocode state abbreviation
    and county FIPS fields. Rows with no usable zip remain ungeocoded.

  Stage 4 — County ID lookup
    The raw statefp/countyfp from stages 2/3 are joined to the counties shapefile
    on GEOID to produce a county_id (UUID FK), matching the schema of
    foundations_old/addresses.parquet. statefp and countyfp are then dropped.

  All new address rows receive a geo_precision tag: ADDRESS | ZIP_CENTROID | UNGEOCODED.
  addresses_v1.parquet contains only the new addresses; the old and new files
  will be combined at the end of the pipeline.

Usage:
    python police_nonprofit_pipeline/6-geocode_addresses.py
"""
from __future__ import annotations

import numpy as np
import os
import sys
import tempfile
import uuid
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import censusgeocode as cg
import geopandas as gpd
import pandas as pd
import pgeocode
from loguru import logger
from tqdm import tqdm

from police_nonprofit_pipeline.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, INTERIM_ORGS_DIR, INTERIM_ADDRESSES_DIR

# ── Paths ──────────────────────────────────────────────────────────────────────

ORGS_PATH        = INTERIM_ORGS_DIR      / "cleaned_orgs_v1.parquet"
ORGS_OUT         = INTERIM_ORGS_DIR      / "cleaned_orgs_v2.parquet"
ADDRS_OUT        = INTERIM_ADDRESSES_DIR / "addresses_v1.parquet"
OLD_ADDRS_PATH   = _PROJ_ROOT / "data" / "foundations_old" / "addresses.parquet"
COUNTIES_PATH    = EXTERNAL_DATA_DIR     / "counties_list_v2"

ADDRESS_COLS = ["street", "city", "state", "zip"]
BATCH_SIZE   = 5000

# Standard US state abbreviation → 2-digit FIPS
STATE_FIPS = {
    'AL': '01', 'AK': '02', 'AZ': '04', 'AR': '05', 'CA': '06', 'CO': '08',
    'CT': '09', 'DE': '10', 'DC': '11', 'FL': '12', 'GA': '13', 'HI': '15',
    'ID': '16', 'IL': '17', 'IN': '18', 'IA': '19', 'KS': '20', 'KY': '21',
    'LA': '22', 'ME': '23', 'MD': '24', 'MA': '25', 'MI': '26', 'MN': '27',
    'MS': '28', 'MO': '29', 'MT': '30', 'NE': '31', 'NV': '32', 'NH': '33',
    'NJ': '34', 'NM': '35', 'NY': '36', 'NC': '37', 'ND': '38', 'OH': '39',
    'OK': '40', 'OR': '41', 'PA': '42', 'RI': '44', 'SC': '45', 'SD': '46',
    'TN': '47', 'TX': '48', 'UT': '49', 'VT': '50', 'VA': '51', 'WA': '53',
    'WV': '54', 'WI': '55', 'WY': '56', 'PR': '72', 'GU': '66', 'VI': '78',
}


# ── Stage 1: UUID assignment ───────────────────────────────────────────────────

def _make_uuid(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, key))


def _load_old_address_ids(old_path: Path) -> pd.DataFrame | None:
    """
    Load old addresses and return a DataFrame keyed on (street, city, state, zip)
    with an address_id column.  The old file uses 'address' for the street column
    and 'id' for the address_id.  Values are normalised for matching.
    """
    if not old_path.exists():
        logger.warning(f"Old addresses not found at {old_path} — all addresses will be geocoded")
        return None

    old = pd.read_parquet(old_path, columns=["id", "address", "city", "state", "zip"])
    old = old.rename(columns={"id": "address_id", "address": "street"})
    for col in ADDRESS_COLS:
        old[col] = old[col].fillna("").str.strip().str.upper()
    old = old.drop_duplicates(subset=ADDRESS_COLS)
    logger.info(f"  Loaded {len(old):,} old addresses for lookup")
    return old[ADDRESS_COLS + ["address_id"]]


def assign_uuids(
    orgs: pd.DataFrame,
    old_addrs_path: Path = OLD_ADDRS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Return (orgs_with_ids, new_addresses, all_addresses).

    new_addresses  — unique addresses not found in foundations_old; these need geocoding.
    all_addresses  — all unique addresses with their address_id (old or new).
    """
    orgs = orgs.copy()

    # All unique addresses in the current data (normalised to match old file)
    addresses = orgs[ADDRESS_COLS].drop_duplicates().copy()
    for col in ADDRESS_COLS:
        addresses[col] = addresses[col].fillna("").str.strip().str.upper()

    # Match against old addresses
    old_ids = _load_old_address_ids(old_addrs_path)
    if old_ids is not None:
        addresses = addresses.merge(old_ids, on=ADDRESS_COLS, how="left")
        n_known = addresses["address_id"].notna().sum()
        logger.info(f"  {n_known:,} addresses matched in old file; "
                    f"{addresses['address_id'].isna().sum():,} are new")
    else:
        addresses["address_id"] = pd.NA
        n_known = 0

    # Assign new UUIDs for addresses not in the old file
    new_mask = addresses["address_id"].isna()
    new_key = (
        addresses.loc[new_mask, "street"].fillna("") + "|" +
        addresses.loc[new_mask, "city"].fillna("")   + "|" +
        addresses.loc[new_mask, "state"].fillna("")  + "|" +
        addresses.loc[new_mask, "zip"].fillna("")
    )
    addresses.loc[new_mask, "address_id"] = new_key.apply(_make_uuid)

    new_addresses = addresses[new_mask].copy()
    logger.info(f"  {len(new_addresses):,} new addresses to geocode")

    orgs = orgs.merge(addresses[ADDRESS_COLS + ["address_id"]], on=ADDRESS_COLS, how="left")

    return orgs, new_addresses, addresses


# ── Stage 2: Census batch geocoding ───────────────────────────────────────────

CHECKPOINT_DIR = INTERIM_DATA_DIR / "geocode_checkpoint"


def _checkpoint_path(start: int) -> Path:
    return CHECKPOINT_DIR / f"batch_{start:07d}.parquet"


def _geocode_census(addresses: pd.DataFrame) -> pd.DataFrame:
    """Submit addresses to the Census Geocoder API in batches of BATCH_SIZE.

    Each completed batch is saved to CHECKPOINT_DIR / batch_NNNNNNN.parquet.
    On re-run, any batch whose checkpoint file already exists is skipped and
    loaded from disk instead of re-submitted to the API.
    """
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    all_frames = []
    n_cached = 0

    with tqdm(total=len(addresses), unit="addr", desc="Census geocoding") as pbar:
        for start in range(0, len(addresses), BATCH_SIZE):
            batch = addresses.iloc[start : start + BATCH_SIZE]
            ckpt  = _checkpoint_path(start)

            if ckpt.exists():
                all_frames.append(pd.read_parquet(ckpt))
                n_cached += len(batch)
                pbar.update(len(batch))
                continue

            with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
                tmp_path = f.name
                batch[["address_id"] + ADDRESS_COLS].fillna("").to_csv(
                    f, index=False, header=False
                )

            try:
                result = cg.addressbatch(tmp_path, returntype="geographies")
            finally:
                os.unlink(tmp_path)

            batch_df = pd.DataFrame(result).rename(columns={"id": "address_id"})
            batch_df.to_parquet(ckpt, index=False)
            all_frames.append(batch_df)
            pbar.update(len(batch))

    if n_cached:
        logger.info(f"  Loaded {n_cached:,} addresses from checkpoint (already geocoded)")

    return pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()


# ── Stage 3: ZIP centroid fallback ────────────────────────────────────────────

def _fallback_zip_centroid(unmatched: pd.DataFrame) -> pd.DataFrame:
    """Fill lat/lon and FIPS codes from ZIP centroid for Census-unmatched rows."""
    nomi = pgeocode.Nominatim("us")

    unique_zips = unmatched["zip"].dropna().unique()
    zip_info = nomi.query_postal_code(unique_zips)[
        ["postal_code", "latitude", "longitude", "state_code", "county_code"]
    ].copy()

    zip_info["statefp"]  = zip_info["state_code"].map(STATE_FIPS)
    # county_code is the 3-digit county FIPS within the state, stored as float
    zip_info["countyfp"] = (
        zip_info["county_code"].dropna().astype(int).astype(str).str.zfill(3)
    )
    zip_info = zip_info.rename(columns={"postal_code": "zip"}).set_index("zip")

    result = unmatched.copy()
    # Assign directly to lat/lon — unmatched already has those columns from the
    # Census response (as None); overwriting avoids duplicate column names.
    result["lat"]      = result["zip"].map(zip_info["latitude"])
    result["lon"]      = result["zip"].map(zip_info["longitude"])
    result["statefp"]  = result["zip"].map(zip_info["statefp"])
    result["countyfp"] = result["zip"].map(zip_info["countyfp"])
    result["matchtype"] = np.where(result["lat"].notna(), "ZIP_CENTROID", "No_Zip")
    return result


# ── Stage 4: county UUID lookup ───────────────────────────────────────────────

def _add_county_ids(addresses: pd.DataFrame, counties_path: Path) -> pd.DataFrame:
    """Replace statefp/countyfp with county_id (UUID FK) from the counties shapefile.

    If statefp/countyfp are absent (e.g. empty new_addresses DataFrame) the
    county_id column is added as all-NA and the function returns unchanged.
    """
    if "statefp" not in addresses.columns or "countyfp" not in addresses.columns:
        addresses = addresses.copy()
        addresses["county_id"] = pd.NA
        return addresses

    county_fips = (
        addresses["statefp"].fillna("") + addresses["countyfp"].fillna("")
    ).replace("", pd.NA)

    counties = gpd.read_file(counties_path)[["id", "GEOID"]]
    counties["GEOID"] = counties["GEOID"].astype(str).str.zfill(5)
    fips_to_id = counties.set_index("GEOID")["id"].to_dict()

    result = addresses.copy()
    result["county_id"] = county_fips.map(fips_to_id)
    result = result.drop(columns=["statefp", "countyfp"])
    return result


# ── Main ───────────────────────────────────────────────────────────────────────

def geocode_addresses(
    orgs_path: Path        = ORGS_PATH,
    orgs_out: Path         = ORGS_OUT,
    addrs_out: Path        = ADDRS_OUT,
    old_addrs_path: Path   = OLD_ADDRS_PATH,
    counties_path: Path    = COUNTIES_PATH,
) -> None:

    logger.info(f"Reading {orgs_path} ...")
    orgs = pd.read_parquet(orgs_path)
    logger.info(f"  {len(orgs):,} org rows")

    # ── Stage 1: UUIDs ───────────────────────────────────────────────────────
    logger.info("Stage 1: Assigning UUIDs ...")
    orgs, new_addresses, all_addresses = assign_uuids(orgs, old_addrs_path)
    logger.info(f"  {len(all_addresses):,} unique addresses total "
                f"({len(new_addresses):,} new)")

    if new_addresses.empty:
        logger.info("  No new addresses to geocode — skipping stages 2 and 3")
        addresses_out = new_addresses.copy()
    else:
        # ── Stage 2: Census geocoding ─────────────────────────────────────────
        logger.info("Stage 2: Geocoding new addresses via Census API ...")
        geocoded = _geocode_census(new_addresses)

        matched   = geocoded[geocoded["match"] == True].copy()
        unmatched = geocoded[geocoded["match"] == False].copy()
        logger.info(f"  {len(matched):,} matched  |  {len(unmatched):,} unmatched")

        matched["geo_precision"] = "ADDRESS"

        # ── Stage 3: ZIP centroid fallback ────────────────────────────────────
        logger.info("Stage 3: ZIP centroid fallback for unmatched rows ...")
        unmatched = unmatched.merge(new_addresses[["address_id", "zip"]], on="address_id", how="left")
        unmatched = _fallback_zip_centroid(unmatched)
        unmatched = unmatched.drop(columns=["zip"])
        unmatched["geo_precision"] = unmatched["matchtype"].map({
            "ZIP_CENTROID": "ZIP_CENTROID",
            "No_Zip":       "UNGEOCODED",
        })

        geocoded_full = pd.concat([matched, unmatched], ignore_index=True)

        precision_counts = geocoded_full["geo_precision"].value_counts()
        for label, n in precision_counts.items():
            logger.info(f"  {label}: {n:,}")

        # Merge geocode results back onto new addresses only
        addresses_out = new_addresses.merge(geocoded_full, on="address_id", how="left")

    # ── Stage 4: county UUID lookup ───────────────────────────────────────────
    logger.info("Stage 4: Joining county_id from counties shapefile ...")
    addresses_out = _add_county_ids(addresses_out, counties_path)
    n_county = addresses_out["county_id"].notna().sum()
    logger.info(f"  {n_county:,} / {len(addresses_out):,} addresses have a county_id")

    # ── Write outputs ─────────────────────────────────────────────────────────
    INTERIM_ORGS_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_ADDRESSES_DIR.mkdir(parents=True, exist_ok=True)

    orgs.to_parquet(orgs_out, index=False)
    logger.success(f"Wrote {len(orgs):,} org rows → {orgs_out}")

    addresses_out.to_parquet(addrs_out, index=False)
    logger.success(f"Wrote {len(addresses_out):,} new address rows → {addrs_out}")


if __name__ == "__main__":
    geocode_addresses()
