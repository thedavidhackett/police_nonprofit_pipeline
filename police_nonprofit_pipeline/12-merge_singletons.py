"""
Merge singletons into existing clusters using three complementary signals.

  1. EIN-based singleton ↔ singleton merges
     All singletons sharing the same real EIN are collapsed together.
     FILER–FILER pairs are merged directly (IRS-verified EINs are reliable).
     Any pair involving a RECIPIENT requires name similarity ≥ RECIP_SIM_THRESHOLD
     to guard against the common case of garbage EINs on recipient records.

  2. EIN-based singleton → existing multi-org cluster
     A singleton whose EIN already appears in a multi-org cluster is merged into
     that cluster, subject to the same name-similarity threshold.

  3. Exact name + city + state for no-EIN singletons
     A singleton with no real EIN whose (name_long, city, state) exactly matches
     an org in an existing multi-org cluster is merged into that cluster.
     City must be non-null to avoid spurious matches on blank fields.

Reads:  data/interim/orgs/cleaned_orgs_v4.parquet
Writes: data/interim/orgs/cleaned_orgs_v5.parquet
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger
from rapidfuzz import fuzz

from police_nonprofit_pipeline.config import INTERIM_ORGS_DIR

# ── Paths ──────────────────────────────────────────────────────────────────────

ORGS_IN  = INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet"
ORGS_OUT = INTERIM_ORGS_DIR / "cleaned_orgs_v5.parquet"

# ── Config ─────────────────────────────────────────────────────────────────────

PLACEHOLDER_EIN     = "00-0000000"
RECIP_SIM_THRESHOLD = 70   # minimum token_sort_ratio for RECIPIENT EIN merges


# ── Helpers ────────────────────────────────────────────────────────────────────

def _real_ein(series: pd.Series) -> pd.Series:
    """Boolean mask: EIN is present and not a known placeholder."""
    return series.notna() & ~series.isin([PLACEHOLDER_EIN, "11-1111111", "11-2222222"])


def _max_sim(name: str, cluster_names: list[str]) -> float:
    """Highest token_sort_ratio between name and any name in the cluster."""
    if not cluster_names:
        return 0.0
    return max(fuzz.token_sort_ratio(name, cn) for cn in cluster_names)


def _refresh_singletons(orgs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute cluster sizes and return (singleton_df, non_singleton_df)."""
    cluster_size = orgs.groupby("composite_id").size()
    orgs["_cluster_size"] = orgs["composite_id"].map(cluster_size)
    return orgs[orgs["_cluster_size"] == 1], orgs[orgs["_cluster_size"] > 1]


# ── Step 1: EIN singleton → singleton ─────────────────────────────────────────

def _merge_singleton_ein_groups(orgs: pd.DataFrame) -> pd.DataFrame:
    """
    For each EIN that appears in two or more singleton clusters, merge those
    clusters.  FILER–FILER pairs are merged unconditionally.  Any pair involving
    a RECIPIENT must pass a name-similarity check.
    """
    orgs = orgs.copy()
    singletons, _ = _refresh_singletons(orgs)

    real = singletons[_real_ein(singletons["ein"])].copy()
    ein_groups = real.groupby("ein")

    n_merged = 0
    for ein, grp in ein_groups:
        if len(grp) < 2:
            continue

        all_filer = (grp["raw_record_type"] == "FILER").all()
        names = grp["name_long"].tolist()

        if not all_filer:
            # Require every pair to pass the similarity threshold
            ok = True
            for i, row_i in grp.iterrows():
                others = [n for j, n in zip(grp.index, names) if j != i]
                if _max_sim(row_i["name_long"], others) < RECIP_SIM_THRESHOLD:
                    ok = False
                    break
            if not ok:
                continue

        new_id = str(uuid.uuid4())
        for cid in grp["composite_id"].unique():
            orgs.loc[orgs["composite_id"] == cid, "composite_id"] = new_id
        n_merged += len(grp["composite_id"].unique()) - 1

    logger.info(f"  Singleton EIN groups merged: {n_merged:,} clusters collapsed")
    return orgs


# ── Step 2: EIN singleton → existing cluster ──────────────────────────────────

def _merge_singletons_into_clusters(orgs: pd.DataFrame) -> pd.DataFrame:
    """
    For each singleton whose EIN already appears in a multi-org cluster, merge
    the singleton into that cluster if the name similarity is sufficient.
    FILER singletons use a lower threshold (EINs are reliable); RECIPIENTs use
    RECIP_SIM_THRESHOLD.
    """
    orgs = orgs.copy()
    singletons, non_singletons = _refresh_singletons(orgs)

    # EIN → composite_id for non-singleton clusters (one per EIN after step 1)
    ns_ein_to_cid: dict[str, str] = (
        non_singletons[_real_ein(non_singletons["ein"])]
        .groupby("ein")["composite_id"]
        .first()
        .to_dict()
    )
    # EIN → names in that cluster (for similarity check)
    ns_ein_to_names: dict[str, list[str]] = (
        non_singletons[_real_ein(non_singletons["ein"])]
        .groupby("ein")["name_long"]
        .apply(list)
        .to_dict()
    )

    candidates = singletons[_real_ein(singletons["ein"]) & singletons["ein"].isin(ns_ein_to_cid)]

    n_merged = 0
    # Batch merges: collect source→target to avoid loop side-effects
    merges: dict[str, str] = {}

    for _, row in candidates.iterrows():
        ein = row["ein"]
        target = ns_ein_to_cid[ein]
        threshold = RECIP_SIM_THRESHOLD if row["raw_record_type"] == "RECIPIENT" else 60
        if _max_sim(row["name_long"], ns_ein_to_names[ein]) >= threshold:
            merges[row["composite_id"]] = target
            n_merged += 1

    for source, target in merges.items():
        orgs.loc[orgs["composite_id"] == source, "composite_id"] = target

    logger.info(f"  Singletons merged into existing clusters: {n_merged:,}")
    return orgs


# ── Step 3: exact name + city + state for no-EIN singletons ───────────────────

def _merge_by_name_city_state(orgs: pd.DataFrame) -> pd.DataFrame:
    """
    No-EIN singletons whose (name_long, city, state) exactly matches an org in
    a multi-org cluster are merged into that cluster.  City must be non-null.
    """
    orgs = orgs.copy()
    singletons, non_singletons = _refresh_singletons(orgs)

    no_ein_singletons = singletons[
        (~_real_ein(singletons["ein"])) &
        singletons["city"].notna() &
        singletons["name_long"].notna()
    ]

    # (name_long, city, state) → composite_id from non-singleton orgs
    ns_key_to_cid: dict[tuple, str] = {}
    for row in non_singletons[["name_long", "city", "state", "composite_id"]].itertuples(index=False):
        key = (row.name_long, row.city, row.state)
        if key not in ns_key_to_cid:
            ns_key_to_cid[key] = row.composite_id

    keys = list(zip(
        no_ein_singletons["name_long"],
        no_ein_singletons["city"],
        no_ein_singletons["state"],
    ))
    targets = [ns_key_to_cid.get(k) for k in keys]

    match_mask = pd.Series([t is not None for t in targets], index=no_ein_singletons.index)
    matched = no_ein_singletons[match_mask]
    matched_targets = [t for t in targets if t is not None]

    orgs.loc[matched.index, "composite_id"] = matched_targets
    logger.info(f"  No-EIN singletons merged by exact name+city+state: {len(matched):,}")

    return orgs


# ── Main ───────────────────────────────────────────────────────────────────────

def merge_singletons(
    orgs_in: Path  = ORGS_IN,
    orgs_out: Path = ORGS_OUT,
) -> None:
    orgs = pd.read_parquet(orgs_in)
    orgs["_cluster_size"] = 0  # placeholder; refreshed inside each step

    n_before = orgs["composite_id"].nunique()
    s_before = (orgs.groupby("composite_id").size() == 1).sum()
    logger.info(f"Loaded {len(orgs):,} orgs | {n_before:,} clusters | {s_before:,} singletons")

    logger.info("Step 1: EIN-based singleton → singleton merges ...")
    orgs = _merge_singleton_ein_groups(orgs)
    s1 = (orgs.groupby("composite_id").size() == 1).sum()
    logger.info(f"  → {orgs['composite_id'].nunique():,} clusters | {s1:,} singletons remaining")

    logger.info("Step 2: EIN-based singleton → existing cluster merges ...")
    orgs = _merge_singletons_into_clusters(orgs)
    s2 = (orgs.groupby("composite_id").size() == 1).sum()
    logger.info(f"  → {orgs['composite_id'].nunique():,} clusters | {s2:,} singletons remaining")

    logger.info("Step 3: Exact name+city+state merges for no-EIN singletons ...")
    orgs = _merge_by_name_city_state(orgs)
    s3 = (orgs.groupby("composite_id").size() == 1).sum()
    logger.info(f"  → {orgs['composite_id'].nunique():,} clusters | {s3:,} singletons remaining")

    orgs = orgs.drop(columns=["_cluster_size"])

    n_after = orgs["composite_id"].nunique()
    logger.info(
        f"Net change: {n_before:,} → {n_after:,} clusters  |  "
        f"{s_before:,} → {s3:,} singletons  ({s_before - s3:,} resolved)"
    )

    INTERIM_ORGS_DIR.mkdir(parents=True, exist_ok=True)
    orgs.to_parquet(orgs_out, index=False)
    logger.success(f"Wrote {len(orgs):,} orgs → {orgs_out}")


if __name__ == "__main__":
    merge_singletons()
