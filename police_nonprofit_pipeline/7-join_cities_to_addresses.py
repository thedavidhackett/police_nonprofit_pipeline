"""
Join geocoded addresses to the city master list.

Reads:  data/interim/addresses/addresses_v1.parquet
        data/external/city_master_list_v3  (GeoDataFrame / shapefile)
Writes: data/interim/addresses/addresses_v2.parquet  — addresses with city_id

Pipeline:

  Round 1 — All addresses
    Spatial join: point-in-polygon against city boundaries.
    Name join:    exact match on (city, state) → (NAME_LONG, STABRV).
    Both produce a list of candidate city IDs per address.
    pick_best_match selects one city using this priority:
      1. Unique city that matched both spatially and by name.
      2. Unique spatial match.
      3. Unique name match (only when there is no spatial match).
      4. Among multiple spatial matches, prefer non-township (SUMLEV != 061),
         then prefer consolidated city (SUMLEV == 170).

  Round 2 — Addresses unmatched after Round 1
    K-nearest centroid: up to 3 city centroids within 16 km (ESRI:102008).
    Fuzzy name match:   rapidfuzz within-state search, top 3, min score 80.
    Same pick_best_match logic without the SUMLEV tie-breaker.

  Addresses that remain unmatched after both rounds receive a null city_id.

Usage:
    python police_nonprofit_pipeline/7-join_cities_to_addresses.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger
from rapidfuzz import fuzz, process
from sklearn.neighbors import BallTree

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR, EXTERNAL_DATA_DIR, INTERIM_ADDRESSES_DIR

# ── Paths ──────────────────────────────────────────────────────────────────────

ADDRESSES_PATH   = INTERIM_ADDRESSES_DIR / "addresses_v1.parquet"
CITY_MASTER_PATH = EXTERNAL_DATA_DIR    / "city_master_list_v3"
OUTPUT_PATH      = INTERIM_ADDRESSES_DIR / "addresses_v2.parquet"

# SUMLEV codes: 061 = township, 170 = consolidated city
SUMLEV_TOWNSHIP         = "061"
SUMLEV_CONSOLIDATED     = "170"

# K-nearest fallback parameters
K_NEAREST        = 3
MAX_DIST_METRES  = 16_000  # ~10 miles
FUZZY_MIN_SCORE  = 80
FUZZY_LIMIT      = 3

CRS_GEO          = "EPSG:4326"
CRS_PROJECTED    = "ESRI:102008"  # North America Albers Equal Area — distances in metres


# ── Round 1: spatial + name matching ──────────────────────────────────────────

def _spatial_join(addresses_gdf: gpd.GeoDataFrame, cities: gpd.GeoDataFrame) -> pd.Series:
    """Point-in-polygon join. Returns a Series mapping address_id → list of city_ids."""
    result = addresses_gdf.sjoin(cities[["city_id", "geometry"]], how="left")
    return (
        result.groupby("address_id")
        .apply(lambda g: list(g["city_id"].dropna().unique()))
    )


def _name_join(addresses: pd.DataFrame, cities: gpd.GeoDataFrame) -> pd.Series:
    """Exact (city, state) → (NAME_LONG, STABRV) join.
    Returns a Series mapping address_id → list of city_ids."""
    merged = addresses[["address_id", "city", "state"]].merge(
        cities[["city_id", "NAME_LONG", "STABRV"]],
        left_on=["city", "state"],
        right_on=["NAME_LONG", "STABRV"],
        how="left",
    )
    return (
        merged.groupby("address_id")
        .apply(lambda g: list(g["city_id"].dropna().unique()))
    )


def pick_best_match(row: pd.Series, use_sumlev: bool = True) -> str | float:
    """Select the single best city_id from spatial and name candidate lists."""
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
            # Prefer non-township places
            idxs = [i for i, sl in enumerate(sumlev_list) if sl != SUMLEV_TOWNSHIP]
            # If still ambiguous, narrow to consolidated cities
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
    """Build matches_df and apply pick_best_match. Returns DataFrame with 'match' column."""
    matches = pd.DataFrame({
        "spatial_matches": spatial_matches,
        "name_matches":    name_matches,
    }).reindex(addresses["address_id"])

    # Addresses with no matches in either series get NaN from reindex; replace with []
    for col in ("spatial_matches", "name_matches"):
        matches[col] = matches[col].apply(lambda x: x if isinstance(x, list) else [])

    matches["matched_both"] = matches.apply(
        lambda r: list(set(r["spatial_matches"]) & set(r["name_matches"])), axis=1
    )

    def _get_sumlevs(ids: list) -> list:
        return [cities_indexed.loc[cid, "SUMLEV"] for cid in ids if cid in cities_indexed.index]

    if use_sumlev:
        matches["spatial_sumlevs"] = matches["spatial_matches"].apply(_get_sumlevs)
        matches["name_sumlevs"]    = matches["name_matches"].apply(_get_sumlevs)
    else:
        matches["spatial_sumlevs"] = matches["spatial_matches"].apply(lambda _: [])
        matches["name_sumlevs"]    = matches["name_matches"].apply(lambda _: [])

    matches["match"] = matches.apply(lambda r: pick_best_match(r, use_sumlev), axis=1)
    return matches


# ── Round 2: k-nearest centroid + fuzzy name ──────────────────────────────────

def _k_nearest_cities(
    addresses_gdf: gpd.GeoDataFrame,
    city_centroids: gpd.GeoDataFrame,
    k: int = K_NEAREST,
    max_dist: float = MAX_DIST_METRES,
) -> pd.Series:
    """BallTree k-nearest centroid search in a projected CRS.
    Returns a Series mapping address_id → list of city_ids within max_dist."""
    addr_proj    = addresses_gdf.to_crs(CRS_PROJECTED)
    centroid_proj = city_centroids.to_crs(CRS_PROJECTED)

    src_coords  = np.column_stack([addr_proj.geometry.x,    addr_proj.geometry.y])
    tree_coords = np.column_stack([centroid_proj.geometry.x, centroid_proj.geometry.y])

    tree = BallTree(tree_coords, leaf_size=15, metric="euclidean")
    distances, indices = tree.query(src_coords, k=k)

    # Map back to city_ids, filtering by max_dist
    city_id_arr = centroid_proj["city_id"].values
    result: dict[str, list] = {}
    for addr_id, dists, idxs in zip(
        addresses_gdf["address_id"], distances, indices
    ):
        result[addr_id] = [
            city_id_arr[i] for i, d in zip(idxs, dists) if d <= max_dist
        ]
    return pd.Series(result, name="spatial_matches")


def _fuzzy_name_join(
    addresses: pd.DataFrame,
    cities: gpd.GeoDataFrame,
    limit: int = FUZZY_LIMIT,
    min_score: int = FUZZY_MIN_SCORE,
) -> pd.Series:
    """Fuzzy city-name match within state using rapidfuzz.
    Returns a Series mapping address_id → list of city_ids."""
    city_lookup = cities.set_index("city_id")[["NAME_LONG", "STABRV"]]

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
            limit=limit,
            score_cutoff=min_score,
        )
        # hits → [(match_str, score, list_index), ...]
        return candidates["city_id"].iloc[[h[2] for h in hits]].tolist()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matched = addresses.apply(_match_row, axis=1)

    matched.index = addresses["address_id"]
    return matched.rename("name_matches")


# ── Main ───────────────────────────────────────────────────────────────────────

def join_cities(
    addresses_path: Path = ADDRESSES_PATH,
    city_path: Path      = CITY_MASTER_PATH,
    output_path: Path    = OUTPUT_PATH,
) -> None:

    logger.info(f"Reading addresses from {addresses_path} ...")
    addresses = pd.read_parquet(addresses_path)
    logger.info(f"  {len(addresses):,} addresses")

    logger.info(f"Reading city master list from {city_path} ...")
    cities = gpd.read_file(city_path)
    cities = cities.rename(columns={"id": "city_id"})
    cities_indexed = cities.set_index("city_id")
    logger.info(f"  {len(cities):,} cities  (CRS: {cities.crs})")

    # Build GeoDataFrame for addresses that have coordinates
    has_coords = addresses["lat"].notna() & addresses["lon"].notna()
    addresses_gdf = gpd.GeoDataFrame(
        addresses[has_coords],
        geometry=gpd.points_from_xy(addresses.loc[has_coords, "lon"], addresses.loc[has_coords, "lat"]),
        crs=CRS_GEO,
    )
    logger.info(f"  {len(addresses_gdf):,} addresses with coordinates")

    cities_geo = cities.to_crs(CRS_GEO)

    # ── Round 1 ───────────────────────────────────────────────────────────────
    logger.info("Round 1: spatial join and name join ...")

    spatial_m1 = _spatial_join(addresses_gdf, cities_geo)
    name_m1    = _name_join(addresses, cities)

    matches1 = _run_round(addresses, spatial_m1, name_m1, cities_indexed, use_sumlev=True)
    matched1 = matches1[matches1["match"].notna()]
    unmatched_ids = matches1[matches1["match"].isna()].index

    logger.info(
        f"  Round 1: {len(matched1):,} matched, {len(unmatched_ids):,} unmatched"
    )

    # ── Round 2 ───────────────────────────────────────────────────────────────
    logger.info("Round 2: k-nearest centroid and fuzzy name match for unmatched addresses ...")

    unmatched_df  = addresses[addresses["address_id"].isin(unmatched_ids)]
    unmatched_gdf = addresses_gdf[addresses_gdf["address_id"].isin(unmatched_ids)]

    city_centroids = gpd.GeoDataFrame(
        cities[["city_id"]],
        geometry=cities.to_crs(CRS_PROJECTED).geometry.centroid,
        crs=CRS_PROJECTED,
    )

    spatial_m2 = _k_nearest_cities(unmatched_gdf, city_centroids)
    name_m2    = _fuzzy_name_join(unmatched_df, cities)

    matches2 = _run_round(unmatched_df, spatial_m2, name_m2, cities_indexed, use_sumlev=False)
    logger.info(f"  Round 2: {matches2['match'].notna().sum():,} additional matches")

    # ── Combine and join back ─────────────────────────────────────────────────
    all_matches = (
        pd.concat([matched1, matches2])
        [["match"]]
        .rename(columns={"match": "city_id"})
    )

    addresses_out = addresses.merge(
        all_matches.reset_index().rename(columns={"index": "address_id"}),
        on="address_id",
        how="left",
    )

    n_with_city = addresses_out["city_id"].notna().sum()
    logger.info(
        f"  {n_with_city:,} / {len(addresses_out):,} addresses have a city_id "
        f"({n_with_city / len(addresses_out):.1%})"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    addresses_out.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(addresses_out):,} rows → {output_path}")


if __name__ == "__main__":
    join_cities()
