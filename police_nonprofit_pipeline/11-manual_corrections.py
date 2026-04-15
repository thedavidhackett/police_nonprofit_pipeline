"""
Apply manual and rule-based corrections to cleaned_orgs_v3.parquet.

Corrections applied in order:
  1. Split over-merged clusters — any cluster with multiple distinct real EINs
     is split into one sub-cluster per EIN group; orgs with no real EIN within
     that cluster form their own sub-cluster.
  2. Force-merge by EIN — orgs sharing specified EINs are collapsed into one
     cluster (handles cases where low name-similarity scores prevented the
     matcher from joining obvious duplicates, e.g. CANGRESS = LA CAN).
  3. Police department EIN rule — RECIPIENT orgs that look like government
     agencies and carry a real EIN are merged into the FILER cluster that holds
     the same EIN.  Government agencies are not 501(c) entities; when one
     appears in the data with an EIN it is using the associated nonprofit's EIN.

Reads:  data/interim/orgs/cleaned_orgs_v3.parquet
Writes: data/interim/orgs/cleaned_orgs_v4.parquet
"""
from __future__ import annotations

import re
import sys
import uuid
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import INTERIM_ORGS_DIR

# ── Paths ──────────────────────────────────────────────────────────────────────

ORGS_IN  = INTERIM_ORGS_DIR / "cleaned_orgs_v3.parquet"
ORGS_OUT = INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet"

# ── Constants ──────────────────────────────────────────────────────────────────

PLACEHOLDER_EIN = "00-0000000"

# EINs where all orgs should be forced into one cluster.
# Key: EIN string.  Value: human-readable reason for the correction.
FORCE_MERGE_EINS: dict[str, str] = {
    "02-0661629": "CANGRESS = LA COMMUNITY ACTION NETWORK (confirmed same org)",
}

# Matches government-agency-sounding names
_GOVT_RE = re.compile(
    r"\b("
    r"POLICE\s+(DEPARTMENT|DEPT|DIVISION|BUREAU|PRECINCT)|"
    r"SHERIFF.{0,2}S?\s*(OFFICE|DEPARTMENT|DEPT|DEPT)?|"
    r"CONSTABLE|"
    r"HIGHWAY\s+PATROL|"
    r"STATE\s+POLICE|"
    r"DEPARTMENT\s+OF\s+(PUBLIC\s+SAFETY|CORRECTIONS?)|"
    r"FIRE\s+(DEPARTMENT|DEPT)"
    r")\b",
    re.IGNORECASE,
)

# If any of these words appear, the org is a nonprofit, not a govt agency
_NONPROFIT_RE = re.compile(
    r"\b("
    r"FOUNDATION|FUND|ASSOCIATION|ASSOC|CHARITY|CHARITIES|ALLIANCE|"
    r"SOCIETY|LEAGUE|COUNCIL|INSTITUTE|BENEVOLENT|FRATERNAL|"
    r"BROTHERHOOD|AUXILIARY|TRUST|ENDOWMENT"
    r")\b",
    re.IGNORECASE,
)


def _is_govt_agency(name: str | float) -> bool:
    if not isinstance(name, str):
        return False
    return bool(_GOVT_RE.search(name)) and not bool(_NONPROFIT_RE.search(name))


# ── Step 1: split multi-EIN clusters ──────────────────────────────────────────

def _split_multi_ein_clusters(orgs: pd.DataFrame) -> pd.DataFrame:
    """
    For each cluster that contains more than one distinct real EIN, assign a
    fresh composite_id to each EIN sub-group.  Orgs with no real EIN in the
    same cluster are grouped together and also get a new composite_id.

    Vectorized: builds a (composite_id, ein_key) → new_composite_id mapping
    in one pass rather than scanning the full DataFrame per cluster.
    """
    orgs = orgs.copy()

    real_ein_mask = orgs["ein"].notna() & (orgs["ein"] != PLACEHOLDER_EIN)
    ein_counts = (
        orgs[real_ein_mask]
        .groupby("composite_id")["ein"]
        .nunique()
    )
    multi_ein_clusters = set(ein_counts[ein_counts > 1].index)
    logger.info(f"  Multi-EIN clusters to split: {len(multi_ein_clusters):,}")

    # Work only on the rows that belong to multi-EIN clusters
    in_multi = orgs["composite_id"].isin(multi_ein_clusters)
    sub = orgs.loc[in_multi, ["composite_id", "ein"]].copy()

    # Normalise EIN: null / placeholder → sentinel so no-EIN orgs group together
    sub["ein_key"] = sub["ein"].fillna("__NO_EIN__")
    sub.loc[sub["ein_key"] == PLACEHOLDER_EIN, "ein_key"] = "__NO_EIN__"

    # Assign one new UUID per (composite_id, ein_key) combination
    group_keys = sub[["composite_id", "ein_key"]].drop_duplicates()
    group_keys["new_composite_id"] = [str(uuid.uuid4()) for _ in range(len(group_keys))]

    sub = sub.merge(group_keys, on=["composite_id", "ein_key"], how="left")
    orgs.loc[in_multi, "composite_id"] = sub["new_composite_id"].values

    total_new = len(group_keys) - len(multi_ein_clusters)
    logger.info(f"  Net new clusters from splits: {total_new:,}")
    return orgs


# ── Step 2: force-merge specified EINs ────────────────────────────────────────

def _force_merge_eins(orgs: pd.DataFrame) -> pd.DataFrame:
    """
    For each EIN in FORCE_MERGE_EINS, collapse all orgs that carry that EIN
    into one cluster (one new composite_id).
    """
    orgs = orgs.copy()

    for ein, reason in FORCE_MERGE_EINS.items():
        mask = orgs["ein"] == ein
        if not mask.any():
            logger.warning(f"  Force-merge EIN {ein}: no orgs found — skipping")
            continue

        # Collect the distinct cluster ids before merging
        old_clusters = orgs.loc[mask, "composite_id"].unique()
        new_id = str(uuid.uuid4())

        # Merge all clusters that contain at least one org with this EIN
        for old_cid in old_clusters:
            orgs.loc[orgs["composite_id"] == old_cid, "composite_id"] = new_id

        n_orgs = (orgs["composite_id"] == new_id).sum()
        logger.info(
            f"  Force-merged EIN {ein}: {len(old_clusters)} clusters "
            f"→ 1 ({n_orgs:,} orgs total). Reason: {reason}"
        )

    return orgs


# ── Step 3: police department EIN rule ────────────────────────────────────────

def _apply_police_dept_rule(orgs: pd.DataFrame) -> pd.DataFrame:
    """
    For each RECIPIENT org that looks like a government agency and carries a
    real EIN, find the FILER cluster with the same EIN and merge them.

    After the split step the only remaining cross-cluster EIN mismatches are
    cases where name-similarity matching failed to link the police dept to its
    associated nonprofit.
    """
    orgs = orgs.copy()

    # Build EIN → composite_id map for FILER clusters (post-split, each EIN
    # should now belong to at most one FILER cluster)
    filer_ein_to_cluster: dict[str, str] = (
        orgs[
            (orgs["raw_record_type"] == "FILER") &
            orgs["ein"].notna() &
            (orgs["ein"] != PLACEHOLDER_EIN)
        ]
        .groupby("ein")["composite_id"]
        .first()
        .to_dict()
    )

    is_recipient = orgs["raw_record_type"] == "RECIPIENT"
    has_real_ein = orgs["ein"].notna() & (orgs["ein"] != PLACEHOLDER_EIN)
    is_govt = orgs["name_long"].apply(_is_govt_agency)

    govt_recipients = orgs[is_recipient & has_real_ein & is_govt]
    logger.info(f"  Govt-agency RECIPIENTs with real EIN: {len(govt_recipients):,}")

    # Collect source→target cluster merges (batch to avoid iteration side-effects)
    merges: dict[str, str] = {}
    for _, row in govt_recipients.iterrows():
        ein = row["ein"]
        target = filer_ein_to_cluster.get(ein)
        if target is None:
            continue
        source = row["composite_id"]
        if source == target:
            continue
        # Follow any previously queued merge chain
        while source in merges:
            source = merges[source]
        if source != target:
            merges[source] = target

    logger.info(f"  Cluster merges queued: {len(merges):,}")
    for source, target in merges.items():
        orgs.loc[orgs["composite_id"] == source, "composite_id"] = target

    return orgs


# ── Main ───────────────────────────────────────────────────────────────────────

def manual_corrections(
    orgs_in: Path  = ORGS_IN,
    orgs_out: Path = ORGS_OUT,
) -> None:
    orgs = pd.read_parquet(orgs_in)
    n_clusters_before = orgs["composite_id"].nunique()
    logger.info(f"Loaded {len(orgs):,} orgs in {n_clusters_before:,} clusters")

    logger.info("Step 1: Splitting multi-EIN clusters ...")
    orgs = _split_multi_ein_clusters(orgs)
    logger.info(f"  → {orgs['composite_id'].nunique():,} clusters after split")

    logger.info("Step 2: Force-merging specified EINs ...")
    orgs = _force_merge_eins(orgs)
    logger.info(f"  → {orgs['composite_id'].nunique():,} clusters after force-merge")

    logger.info("Step 3: Applying police department EIN rule ...")
    orgs = _apply_police_dept_rule(orgs)
    n_clusters_after = orgs["composite_id"].nunique()
    logger.info(f"  → {n_clusters_after:,} clusters after police dept rule")

    logger.info(
        f"Net cluster change: {n_clusters_before:,} → {n_clusters_after:,} "
        f"({n_clusters_after - n_clusters_before:+,})"
    )

    INTERIM_ORGS_DIR.mkdir(parents=True, exist_ok=True)
    orgs.to_parquet(orgs_out, index=False)
    logger.success(f"Wrote {len(orgs):,} orgs → {orgs_out}")


if __name__ == "__main__":
    manual_corrections()
