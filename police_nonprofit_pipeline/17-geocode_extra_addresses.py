"""
Geocode addresses from contractors and lobbying records and join city IDs.

Follows the same pipeline as scripts 6 and 7 but applied to contractor and
lobbying address columns.  Existing address IDs are reused when the address
already appears in either foundations_old/addresses.parquet or
addresses_v2.parquet; only truly new addresses are submitted to the geocoder.

Reads:
  data/interim/contractors_v1.parquet
  data/interim/lobbying_v1.parquet
  data/foundations_old/addresses.parquet      — old geocoded addresses
  data/interim/addresses/addresses_v2.parquet — new geocoded addresses from step 6-7
  data/external/counties_list_v2              — GEOID → county UUID crosswalk
  data/external/city_master_list_v3           — city boundaries + NAME_LONG/STABRV

Writes:
  data/interim/contractors_v2.parquet    — contractors with address_id
  data/interim/lobbying_v2.parquet       — lobbying with address_id
  data/interim/addresses/addresses_v3.parquet — new addresses with geocode + city_id
"""
from __future__ import annotations

import os
import sys
import tempfile
import uuid
import warnings
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import censusgeocode as cg
import geopandas as gpd
import numpy as np
import pandas as pd
import pgeocode
from loguru import logger
from rapidfuzz import fuzz, process
from sklearn.neighbors import BallTree
from tqdm import tqdm

from police_nonprofit_pipeline.config import (
    EXTERNAL_DATA_DIR,
    INTERIM_DATA_DIR,
    INTERIM_ADDRESSES_DIR,
)

# ── Paths ──────────────────────────────────────────────────────────────────────

CONTRACTORS_IN   = INTERIM_DATA_DIR      / "contractors_v1.parquet"
LOBBYING_IN      = INTERIM_DATA_DIR      / "lobbying_v1.parquet"
OLD_ADDRS_IN     = _PROJ_ROOT / "data" / "foundations_old" / "addresses.parquet"
NEW_ADDRS_IN     = INTERIM_ADDRESSES_DIR / "addresses_v2.parquet"
COUNTIES_PATH    = EXTERNAL_DATA_DIR     / "counties_list_v2"
CITY_MASTER_PATH = EXTERNAL_DATA_DIR     / "city_master_list_v3"

CONTRACTORS_OUT  = INTERIM_DATA_DIR      / "contractors_v2.parquet"
LOBBYING_OUT     = INTERIM_DATA_DIR      / "lobbying_v2.parquet"
ADDRS_OUT        = INTERIM_ADDRESSES_DIR / "addresses_v3.parquet"

CHECKPOINT_DIR   = INTERIM_DATA_DIR / "geocode_checkpoint_extra"
ADDRESS_COLS     = ["street", "city", "state", "zip"]
BATCH_SIZE       = 5_000

# SUMLEV codes: 061 = township, 170 = consolidated city
SUMLEV_TOWNSHIP    = "061"
SUMLEV_CONSOLIDATED = "170"

K_NEAREST       = 3
MAX_DIST_METRES = 16_000
FUZZY_MIN_SCORE = 80
FUZZY_LIMIT     = 3
CRS_GEO         = "EPSG:4326"
CRS_PROJECTED   = "ESRI:102008"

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


def _load_known_addresses() -> pd.DataFrame:
    """
    Build a combined lookup of already-geocoded address IDs from
    foundations_old/addresses.parquet and addresses_v2.parquet.
    Returns a DataFrame with columns [street, city, state, zip, address_id],
    normalised to uppercase for matching.
    """
    frames = []

    if OLD_ADDRS_IN.exists():
        old = pd.read_parquet(OLD_ADDRS_IN, columns=["id", "address", "city", "state", "zip"])
        old = old.rename(columns={"id": "address_id", "address": "street"})
        frames.append(old[ADDRESS_COLS + ["address_id"]])
        logger.info(f"  Loaded {len(old):,} addresses from foundations_old")

    if NEW_ADDRS_IN.exists():
        new = pd.read_parquet(NEW_ADDRS_IN, columns=["address_id", "street", "city", "state", "zip"])
        frames.append(new[ADDRESS_COLS + ["address_id"]])
        logger.info(f"  Loaded {len(new):,} addresses from addresses_v2")

    if not frames:
        return pd.DataFrame(columns=ADDRESS_COLS + ["address_id"])

    combined = pd.concat(frames, ignore_index=True)
    for col in ADDRESS_COLS:
        combined[col] = combined[col].fillna("").str.strip().str.upper()
    combined = combined.drop_duplicates(subset=ADDRESS_COLS)
    logger.info(f"  {len(combined):,} unique known addresses total")
    return combined


def assign_address_ids(
    df: pd.DataFrame,
    known: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Match df's address columns against known addresses; assign UUIDs to new ones.

    Returns (df_with_ids, new_addresses) where new_addresses are the unique
    addresses not found in known and need geocoding.
    """
    df = df.copy()

    # Normalise address columns for matching (keep originals too)
    addrs = df[ADDRESS_COLS].copy()
    for col in ADDRESS_COLS:
        addrs[col] = addrs[col].fillna("").str.strip().str.upper()

    unique_addrs = addrs.drop_duplicates()

    if not known.empty:
        unique_addrs = unique_addrs.merge(known, on=ADDRESS_COLS, how="left")
        n_known = unique_addrs["address_id"].notna().sum()
        logger.info(
            f"  {n_known:,} addresses matched in known file; "
            f"{unique_addrs['address_id'].isna().sum():,} are new"
        )
    else:
        unique_addrs["address_id"] = pd.NA

    new_mask = unique_addrs["address_id"].isna()
    new_key = (
        unique_addrs.loc[new_mask, "street"].fillna("") + "|" +
        unique_addrs.loc[new_mask, "city"].fillna("")   + "|" +
        unique_addrs.loc[new_mask, "state"].fillna("")  + "|" +
        unique_addrs.loc[new_mask, "zip"].fillna("")
    )
    unique_addrs.loc[new_mask, "address_id"] = new_key.apply(_make_uuid)
    new_addresses = unique_addrs[new_mask].copy()
    logger.info(f"  {len(new_addresses):,} new addresses to geocode")

    # Join address_ids back onto df using normalised address columns
    df_norm = df.copy()
    for col in ADDRESS_COLS:
        df_norm[col] = df_norm[col].fillna("").str.strip().str.upper()
    df_with_ids = df_norm.merge(unique_addrs[ADDRESS_COLS + ["address_id"]], on=ADDRESS_COLS, how="left")

    # Restore original (non-normalised) address columns from the input
    for col in ADDRESS_COLS:
        df_with_ids[col] = df[col].values

    return df_with_ids, new_addresses


# ── Stage 2: Census batch geocoding ───────────────────────────────────────────

def _checkpoint_path(start: int) -> Path:
    return CHECKPOINT_DIR / f"batch_{start:07d}.parquet"


def _geocode_census(addresses: pd.DataFrame) -> pd.DataFrame:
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
    nomi = pgeocode.Nominatim("us")

    unique_zips = unmatched["zip"].dropna().unique()
    zip_info = nomi.query_postal_code(unique_zips)[
        ["postal_code", "latitude", "longitude", "state_code", "county_code"]
    ].copy()

    zip_info["statefp"]  = zip_info["state_code"].map(STATE_FIPS)
    zip_info["countyfp"] = (
        zip_info["county_code"].dropna().astype(int).astype(str).str.zfill(3)
    )
    zip_info = zip_info.rename(columns={"postal_code": "zip"}).set_index("zip")

    result = unmatched.copy()
    result["lat"]      = result["zip"].map(zip_info["latitude"])
    result["lon"]      = result["zip"].map(zip_info["longitude"])
    result["statefp"]  = result["zip"].map(zip_info["statefp"])
    result["countyfp"] = result["zip"].map(zip_info["countyfp"])
    result["matchtype"] = np.where(result["lat"].notna(), "ZIP_CENTROID", "No_Zip")
    return result


# ── Stage 4: County UUID lookup ───────────────────────────────────────────────

def _add_county_ids(addresses: pd.DataFrame) -> pd.DataFrame:
    if "statefp" not in addresses.columns or "countyfp" not in addresses.columns:
        addresses = addresses.copy()
        addresses["county_id"] = pd.NA
        return addresses

    county_fips = (
        addresses["statefp"].fillna("") + addresses["countyfp"].fillna("")
    ).replace("", pd.NA)

    counties = gpd.read_file(COUNTIES_PATH)[["id", "GEOID"]]
    counties["GEOID"] = counties["GEOID"].astype(str).str.zfill(5)
    fips_to_id = counties.set_index("GEOID")["id"].to_dict()

    result = addresses.copy()
    result["county_id"] = county_fips.map(fips_to_id)
    result = result.drop(columns=["statefp", "countyfp"])
    return result


# ── Stage 5: City join (mirrors 7-join_cities_to_addresses.py) ────────────────

def _spatial_join(addresses_gdf: gpd.GeoDataFrame, cities: gpd.GeoDataFrame) -> pd.Series:
    result = addresses_gdf.sjoin(cities[["city_id", "geometry"]], how="left")
    return result.groupby("address_id").apply(
        lambda g: list(g["city_id"].dropna().unique())
    )


def _name_join(addresses: pd.DataFrame, cities: gpd.GeoDataFrame) -> pd.Series:
    merged = addresses[["address_id", "city", "state"]].merge(
        cities[["city_id", "NAME_LONG", "STABRV"]],
        left_on=["city", "state"],
        right_on=["NAME_LONG", "STABRV"],
        how="left",
    )
    return merged.groupby("address_id").apply(
        lambda g: list(g["city_id"].dropna().unique())
    )


def _pick_best_match(row: pd.Series, use_sumlev: bool = True) -> str | float:
    spatial = row["spatial_matches"]
    name    = row["name_matches"]
    both    = list(set(spatial) & set(name))

    if len(both) == 1:
        return both[0]
    if len(spatial) == 1:
        return spatial[0]
    if len(spatial) == 0 and len(name) == 1:
        return name[0]

    if use_sumlev:
        for match_list, sumlev_list in [
            (spatial, row["spatial_sumlevs"]),
            (name,    row["name_sumlevs"]),
        ]:
            idxs = [i for i, sl in enumerate(sumlev_list) if sl != SUMLEV_TOWNSHIP]
            if len(idxs) > 1:
                idxs = [i for i, sl in enumerate(sumlev_list) if sl == SUMLEV_CONSOLIDATED]
            if len(idxs) == 1:
                return match_list[idxs[0]]

    return np.nan


def _run_round(
    addresses: pd.DataFrame,
    spatial_matches: pd.Series,
    name_matches: pd.Series,
    cities_indexed: gpd.GeoDataFrame,
    use_sumlev: bool,
) -> pd.DataFrame:
    matches = pd.DataFrame({
        "spatial_matches": spatial_matches,
        "name_matches":    name_matches,
    }).reindex(addresses["address_id"])

    for col in ("spatial_matches", "name_matches"):
        matches[col] = matches[col].apply(lambda x: x if isinstance(x, list) else [])

    def _get_sumlevs(ids: list) -> list:
        return [cities_indexed.loc[cid, "SUMLEV"] for cid in ids if cid in cities_indexed.index]

    if use_sumlev:
        matches["spatial_sumlevs"] = matches["spatial_matches"].apply(_get_sumlevs)
        matches["name_sumlevs"]    = matches["name_matches"].apply(_get_sumlevs)
    else:
        matches["spatial_sumlevs"] = matches["spatial_matches"].apply(lambda _: [])
        matches["name_sumlevs"]    = matches["name_matches"].apply(lambda _: [])

    matches["match"] = matches.apply(lambda r: _pick_best_match(r, use_sumlev), axis=1)
    return matches


def _k_nearest_cities(
    addresses_gdf: gpd.GeoDataFrame,
    city_centroids: gpd.GeoDataFrame,
) -> pd.Series:
    addr_proj     = addresses_gdf.to_crs(CRS_PROJECTED)
    centroid_proj = city_centroids.to_crs(CRS_PROJECTED)

    src_coords  = np.column_stack([addr_proj.geometry.x,     addr_proj.geometry.y])
    tree_coords = np.column_stack([centroid_proj.geometry.x, centroid_proj.geometry.y])

    tree = BallTree(tree_coords, leaf_size=15, metric="euclidean")
    distances, indices = tree.query(src_coords, k=K_NEAREST)

    city_id_arr = centroid_proj["city_id"].values
    result: dict[str, list] = {}
    for addr_id, dists, idxs in zip(addresses_gdf["address_id"], distances, indices):
        result[addr_id] = [
            city_id_arr[i] for i, d in zip(idxs, dists) if d <= MAX_DIST_METRES
        ]
    return pd.Series(result, name="spatial_matches")


def _fuzzy_name_join(
    addresses: pd.DataFrame,
    cities: gpd.GeoDataFrame,
) -> pd.Series:
    def _match_row(row: pd.Series) -> list:
        if not row["city"]:
            return []
        candidates = cities.loc[cities["STABRV"] == row["state"], ["city_id", "NAME_LONG"]]
        if candidates.empty:
            return []
        hits = process.extract(
            row["city"],
            candidates["NAME_LONG"].tolist(),
            scorer=fuzz.WRatio,
            limit=FUZZY_LIMIT,
            score_cutoff=FUZZY_MIN_SCORE,
        )
        return candidates["city_id"].iloc[[h[2] for h in hits]].tolist()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matched = addresses.apply(_match_row, axis=1)

    matched.index = addresses["address_id"]
    return matched.rename("name_matches")


def _join_cities(addresses: pd.DataFrame) -> pd.DataFrame:
    """Spatial + name join to city master list, with k-nearest fallback."""
    logger.info(f"  Reading city master list from {CITY_MASTER_PATH} ...")
    cities = gpd.read_file(CITY_MASTER_PATH).rename(columns={"id": "city_id"})
    cities_indexed = cities.set_index("city_id")
    cities_geo = cities.to_crs(CRS_GEO)

    has_coords = addresses["lat"].notna() & addresses["lon"].notna()
    addresses_gdf = gpd.GeoDataFrame(
        addresses[has_coords],
        geometry=gpd.points_from_xy(
            addresses.loc[has_coords, "lon"], addresses.loc[has_coords, "lat"]
        ),
        crs=CRS_GEO,
    )
    logger.info(f"  {len(addresses_gdf):,} / {len(addresses):,} addresses have coordinates")

    # Round 1: spatial + exact name
    spatial_m1 = _spatial_join(addresses_gdf, cities_geo)
    name_m1    = _name_join(addresses, cities)
    matches1   = _run_round(addresses, spatial_m1, name_m1, cities_indexed, use_sumlev=True)
    matched1   = matches1[matches1["match"].notna()]
    unmatched_ids = matches1[matches1["match"].isna()].index
    logger.info(f"  Round 1: {len(matched1):,} matched, {len(unmatched_ids):,} unmatched")

    # Round 2: k-nearest + fuzzy
    unmatched_df  = addresses[addresses["address_id"].isin(unmatched_ids)]
    unmatched_gdf = addresses_gdf[addresses_gdf["address_id"].isin(unmatched_ids)]

    city_centroids = gpd.GeoDataFrame(
        cities[["city_id"]],
        geometry=cities.to_crs(CRS_PROJECTED).geometry.centroid,
        crs=CRS_PROJECTED,
    )
    spatial_m2 = _k_nearest_cities(unmatched_gdf, city_centroids)
    name_m2    = _fuzzy_name_join(unmatched_df, cities)
    matches2   = _run_round(unmatched_df, spatial_m2, name_m2, cities_indexed, use_sumlev=False)
    logger.info(f"  Round 2: {matches2['match'].notna().sum():,} additional matches")

    all_matches = (
        pd.concat([matched1, matches2])[["match"]]
        .rename(columns={"match": "city_id"})
    )
    addresses_out = addresses.merge(
        all_matches.reset_index().rename(columns={"index": "address_id"}),
        on="address_id",
        how="left",
    )
    n_city = addresses_out["city_id"].notna().sum()
    logger.info(f"  {n_city:,} / {len(addresses_out):,} addresses have a city_id")
    return addresses_out


# ── Main ───────────────────────────────────────────────────────────────────────

def geocode_extra_addresses(
    contractors_in: Path  = CONTRACTORS_IN,
    lobbying_in: Path     = LOBBYING_IN,
    contractors_out: Path = CONTRACTORS_OUT,
    lobbying_out: Path    = LOBBYING_OUT,
    addrs_out: Path       = ADDRS_OUT,
) -> None:

    logger.info("Loading contractors and lobbying ...")
    contractors = pd.read_parquet(contractors_in)
    lobbying    = pd.read_parquet(lobbying_in)
    logger.info(f"  {len(contractors):,} contractor rows, {len(lobbying):,} lobbying rows")

    # ── Stage 1: Assign address IDs ──────────────────────────────────────────
    logger.info("Stage 1: Assigning address IDs ...")
    known = _load_known_addresses()

    contractors, new_c = assign_address_ids(contractors, known)
    lobbying, new_l    = assign_address_ids(lobbying, known)

    # Combine new addresses from both sources; deduplicate
    new_addresses = pd.concat([new_c, new_l], ignore_index=True).drop_duplicates(
        subset=ADDRESS_COLS
    )
    logger.info(f"  {len(new_addresses):,} unique new addresses across contractors + lobbying")

    if new_addresses.empty:
        logger.info("  No new addresses — skipping geocoding stages")
        addresses_out = new_addresses.copy()
        addresses_out["geo_precision"] = pd.Series(dtype=str)
        addresses_out["lat"]   = pd.Series(dtype=float)
        addresses_out["lon"]   = pd.Series(dtype=float)
        addresses_out["county_id"] = pd.Series(dtype=str)
        addresses_out["city_id"]   = pd.Series(dtype=str)
    else:
        # ── Stage 2: Census geocoding ─────────────────────────────────────────
        logger.info("Stage 2: Geocoding via Census API ...")
        geocoded = _geocode_census(new_addresses)

        matched   = geocoded[geocoded["match"] == True].copy()
        unmatched = geocoded[geocoded["match"] == False].copy()
        logger.info(f"  {len(matched):,} matched  |  {len(unmatched):,} unmatched")
        matched["geo_precision"] = "ADDRESS"

        # ── Stage 3: ZIP centroid fallback ────────────────────────────────────
        logger.info("Stage 3: ZIP centroid fallback ...")
        unmatched = unmatched.merge(
            new_addresses[["address_id", "zip"]], on="address_id", how="left"
        )
        unmatched = _fallback_zip_centroid(unmatched)
        unmatched = unmatched.drop(columns=["zip"])
        unmatched["geo_precision"] = unmatched["matchtype"].map({
            "ZIP_CENTROID": "ZIP_CENTROID",
            "No_Zip":       "UNGEOCODED",
        })

        geocoded_full = pd.concat([matched, unmatched], ignore_index=True)
        for label, n in geocoded_full["geo_precision"].value_counts().items():
            logger.info(f"  {label}: {n:,}")

        addresses_out = new_addresses.merge(geocoded_full, on="address_id", how="left")

        # ── Stage 4: County IDs ───────────────────────────────────────────────
        logger.info("Stage 4: Joining county_id ...")
        addresses_out = _add_county_ids(addresses_out)
        logger.info(
            f"  {addresses_out['county_id'].notna().sum():,} / "
            f"{len(addresses_out):,} addresses have a county_id"
        )

        # ── Stage 5: City IDs ─────────────────────────────────────────────────
        logger.info("Stage 5: Joining city_id ...")
        addresses_out = _join_cities(addresses_out)

    # ── Write outputs ─────────────────────────────────────────────────────────
    INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_ADDRESSES_DIR.mkdir(parents=True, exist_ok=True)

    contractors.to_parquet(contractors_out, index=False)
    logger.success(f"Wrote {len(contractors):,} rows → {contractors_out}")

    lobbying.to_parquet(lobbying_out, index=False)
    logger.success(f"Wrote {len(lobbying):,} rows → {lobbying_out}")

    addresses = pd.read_parquet(NEW_ADDRS_IN)

    pd.concat([addresses, addresses_out]).to_parquet(addrs_out, index=False)
    logger.success(f"Wrote {len(addresses_out):,} new address rows → {addrs_out}")


if __name__ == "__main__":
    geocode_extra_addresses()
