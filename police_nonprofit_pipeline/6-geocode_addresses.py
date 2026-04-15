"""
Assign stable IDs and geocode unique addresses from the cleaned org table.

Reads:  data/interim/orgs/cleaned_orgs_v1.parquet
Writes: data/interim/orgs/cleaned_orgs_v2.parquet       — orgs with org_id and address_id
        data/interim/addresses/addresses_v1.parquet     — unique addresses with geocode results

Pipeline:

  Stage 1 — Assign UUIDs
    Each org row receives a deterministic org_id (keyed on id + raw_record_type).
    Each unique address (street, city, state, zip) receives a deterministic
    address_id. The address_id is joined back onto the org table.

  Stage 2 — Geocode via Census API
    Unique addresses are submitted to the Census Geocoder batch API in chunks
    of 5,000. returntype='geographies' returns lat/lon plus statefp, countyfp,
    tract, and block for matched rows.

  Stage 3 — ZIP centroid fallback
    Unmatched rows are geocoded to the ZIP code centroid using pgeocode.
    statefp and countyfp are constructed from the pgeocode state abbreviation
    and county FIPS fields. Rows with no usable zip remain ungeocoded.

  All rows receive a geo_precision tag: ADDRESS | ZIP_CENTROID | UNGEOCODED.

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
import pandas as pd
import pgeocode
from loguru import logger
from tqdm import tqdm

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR, INTERIM_ORGS_DIR, INTERIM_ADDRESSES_DIR

# ── Paths ──────────────────────────────────────────────────────────────────────

ORGS_PATH    = INTERIM_ORGS_DIR      / "cleaned_orgs_v1.parquet"
ORGS_OUT     = INTERIM_ORGS_DIR      / "cleaned_orgs_v2.parquet"
ADDRS_OUT    = INTERIM_ADDRESSES_DIR / "addresses_v1.parquet"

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


def assign_uuids(orgs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (orgs_with_ids, unique_addresses_with_ids)."""
    orgs = orgs.copy()

    # Org UUID: id is only unique within each source table, combine with record type
    orgs["org_id"] = (
        orgs["id"].astype(str) + "|" + orgs["raw_record_type"]
    ).apply(_make_uuid)

    # Address UUID: keyed on the four address fields
    addresses = orgs[ADDRESS_COLS].drop_duplicates().copy()
    addresses["address_id"] = (
        addresses["street"].fillna("") + "|" +
        addresses["city"].fillna("")   + "|" +
        addresses["state"].fillna("")  + "|" +
        addresses["zip"].fillna("")
    ).apply(_make_uuid)

    orgs = orgs.merge(addresses[ADDRESS_COLS + ["address_id"]], on=ADDRESS_COLS, how="left")

    return orgs, addresses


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


# ── Main ───────────────────────────────────────────────────────────────────────

def geocode_addresses(
    orgs_path: Path = ORGS_PATH,
    orgs_out: Path  = ORGS_OUT,
    addrs_out: Path = ADDRS_OUT,
) -> None:

    logger.info(f"Reading {orgs_path} ...")
    orgs = pd.read_parquet(orgs_path)
    logger.info(f"  {len(orgs):,} org rows")

    # ── Stage 1: UUIDs ───────────────────────────────────────────────────────
    logger.info("Stage 1: Assigning UUIDs ...")
    orgs, addresses = assign_uuids(orgs)
    logger.info(f"  {len(addresses):,} unique addresses")

    # ── Stage 2: Census geocoding ─────────────────────────────────────────────
    logger.info("Stage 2: Geocoding via Census API ...")
    geocoded = _geocode_census(addresses)

    matched   = geocoded[geocoded["match"] == True].copy()
    unmatched = geocoded[geocoded["match"] == False].copy()
    logger.info(f"  {len(matched):,} matched  |  {len(unmatched):,} unmatched")

    matched["geo_precision"] = "ADDRESS"

    # ── Stage 3: ZIP centroid fallback ────────────────────────────────────────
    logger.info("Stage 3: ZIP centroid fallback for unmatched rows ...")
    unmatched = unmatched.merge(addresses[["address_id", "zip"]], on="address_id", how="left")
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

    # Merge geocode results back onto addresses to produce the final address table
    addresses_out = addresses.merge(geocoded_full, on="address_id", how="left")

    # ── Write outputs ─────────────────────────────────────────────────────────
    INTERIM_ORGS_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_ADDRESSES_DIR.mkdir(parents=True, exist_ok=True)

    orgs.to_parquet(orgs_out, index=False)
    logger.success(f"Wrote {len(orgs):,} org rows → {orgs_out}")

    addresses_out.to_parquet(addrs_out, index=False)
    logger.success(f"Wrote {len(addresses_out):,} address rows → {addrs_out}")


if __name__ == "__main__":
    geocode_addresses()
