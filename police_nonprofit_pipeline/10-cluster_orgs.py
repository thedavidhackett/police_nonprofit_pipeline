"""
Assign composite IDs to new orgs using match signals against old orgs and each other.

Reads:
  data/interim/org_pairs_and_matches/org_matches_v2.parquet     — certain matches with conflicting edges removed
  data/interim/org_pairs_and_matches/predicted_eligible_pairs.parquet — model-predicted pairs (predicted_label==1)
  data/interim/orgs/cleaned_orgs_v2.parquet                           — new orgs to assign
  data/foundations_old/orgs.parquet                                   — old orgs with existing composite_ids

Writes:
  data/interim/orgs/cleaned_orgs_v3.parquet — cleaned_orgs_v2 with composite_id added

Clustering logic:

  Edges are split into new×old and new×new based on whether each org ID appears
  in the old orgs table.

  Step 1 — Assign new orgs that match old composites:
    For each new org, sum edge scores across all its new×old edges grouped by old
    composite_id.  The new org is assigned to the old composite with the highest
    total score.  This is done per-org, not per-cluster, so two new orgs that
    match each other but each score higher for different old composites are split
    into those composites independently (the new×new edge between them is ignored).

  Step 2 — Cluster remaining new orgs:
    New orgs with no old composite connection are clustered among themselves using
    connected components on new×new edges.  Each component gets a fresh UUID.
    Singletons (no edges at all) also get a fresh UUID.
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import networkx as nx
import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import INTERIM_ORGS_DIR, INTERIM_PAIRS_DIR

# ── Paths ──────────────────────────────────────────────────────────────────────

MATCHES_IN         = INTERIM_PAIRS_DIR / "org_matches_v2.parquet"
PREDICTED_PAIRS_IN = INTERIM_PAIRS_DIR / "predicted_eligible_pairs.parquet"
ORGS_IN            = INTERIM_ORGS_DIR  / "cleaned_orgs_v2.parquet"
OLD_ORGS_IN        = _PROJ_ROOT / "data" / "foundations_old" / "orgs.parquet"
ORGS_OUT           = INTERIM_ORGS_DIR  / "cleaned_orgs_v3.parquet"

CERTAIN_MATCH_SCORE = 1.0


# ── Collect scored edges ───────────────────────────────────────────────────────

def _collect_edges(
    matches_in: Path,
    predicted_pairs_in: Path,
) -> pd.DataFrame:
    """Return a DataFrame of all confirmed match edges with columns id_x, id_y, score."""
    frames = []

    matches = pd.read_parquet(matches_in, columns=["id_x", "id_y"])
    matches["score"] = CERTAIN_MATCH_SCORE
    frames.append(matches)
    logger.info(f"  org_matches_v2:   {len(matches):,} edges (score=1.0)")

    predicted = pd.read_parquet(
        predicted_pairs_in, columns=["id_x", "id_y", "predicted_label", "prediction_score"]
    )
    predicted = predicted[predicted["predicted_label"] == 1].copy()
    predicted = predicted.rename(columns={"prediction_score": "score"})[["id_x", "id_y", "score"]]
    frames.append(predicted)
    logger.info(f"  predicted_eligible (1): {len(predicted):,} edges")

    edges = pd.concat(frames, ignore_index=True)
    # Deduplicate, keeping highest score for any duplicate pair
    edges = (
        edges
        .groupby(["id_x", "id_y"], as_index=False)["score"]
        .max()
    )
    logger.info(f"  Unique edges after dedup: {len(edges):,}")
    return edges


# ── Step 1: assign new orgs to old composites ─────────────────────────────────

def _assign_to_old_composites(
    edges: pd.DataFrame,
    new_ids: set[str],
    old_id_to_composite: dict[str, str],
) -> dict[str, str]:
    """
    For each new org, sum scores to each old composite and assign to the best one.

    Returns a dict mapping new_org_id → old composite_id for every new org that
    has at least one edge to an old org.
    """
    # Keep only edges that cross the new/old boundary
    is_x_new = edges["id_x"].isin(new_ids)
    is_y_new = edges["id_y"].isin(new_ids)
    cross = edges[(is_x_new & ~is_y_new) | (~is_x_new & is_y_new)].copy()

    if cross.empty:
        return {}

    # Normalise so new org is always in 'new_id' and old org is in 'old_id'
    cross["new_id"] = cross["id_x"].where(is_x_new[cross.index], cross["id_y"])
    cross["old_id"] = cross["id_y"].where(is_x_new[cross.index], cross["id_x"])
    cross["composite_id"] = cross["old_id"].map(old_id_to_composite)

    # Drop edges where the old org has no composite (shouldn't happen but be safe)
    cross = cross.dropna(subset=["composite_id"])

    # Sum scores per (new_org, old_composite) and pick the best composite per new org
    scored = (
        cross.groupby(["new_id", "composite_id"])["score"]
        .sum()
        .reset_index()
    )
    best = scored.loc[scored.groupby("new_id")["score"].idxmax()]

    assigned = dict(zip(best["new_id"], best["composite_id"]))
    logger.info(f"  {len(assigned):,} new orgs assigned to an old composite")
    return assigned


# ── Step 2: cluster remaining new orgs ────────────────────────────────────────

def _cluster_new_orgs(
    new_ids: set[str],
    unassigned_ids: set[str],
    edges: pd.DataFrame,
) -> dict[str, str]:
    """
    Run connected components on new×new edges for orgs not assigned to an old composite.
    Returns a dict mapping org_id → fresh composite_id UUID.
    """
    # Keep only new×new edges among unassigned orgs
    mask = edges["id_x"].isin(unassigned_ids) & edges["id_y"].isin(unassigned_ids)
    new_new_edges = list(zip(edges.loc[mask, "id_x"], edges.loc[mask, "id_y"]))

    g = nx.Graph()
    g.add_nodes_from(unassigned_ids)
    g.add_edges_from(new_new_edges)

    components = list(nx.connected_components(g))
    singletons = sum(1 for c in components if len(c) == 1)
    logger.info(
        f"  {len(unassigned_ids):,} unassigned new orgs → "
        f"{len(components):,} clusters ({len(components) - singletons:,} multi-org, "
        f"{singletons:,} singletons)"
    )

    mapping: dict[str, str] = {}
    for component in components:
        cid = str(uuid.uuid4())
        for org_id in component:
            mapping[org_id] = cid
    return mapping


# ── Main ───────────────────────────────────────────────────────────────────────

def cluster_orgs(
    matches_in: Path         = MATCHES_IN,
    predicted_pairs_in: Path = PREDICTED_PAIRS_IN,
    orgs_in: Path            = ORGS_IN,
    old_orgs_in: Path        = OLD_ORGS_IN,
    orgs_out: Path           = ORGS_OUT,
) -> None:

    logger.info("Loading orgs ...")
    new_orgs = pd.read_parquet(orgs_in)
    logger.info(f"  {len(new_orgs):,} new orgs")

    old_orgs = pd.read_parquet(old_orgs_in, columns=["id", "composite_id"])
    logger.info(f"  {len(old_orgs):,} old orgs")

    new_ids         = set(new_orgs["id"])
    old_id_to_composite = dict(zip(old_orgs["id"], old_orgs["composite_id"]))

    logger.info("Collecting match edges ...")
    edges = _collect_edges(matches_in, predicted_pairs_in)

    logger.info("Step 1: Assigning new orgs to old composites ...")
    assigned = _assign_to_old_composites(edges, new_ids, old_id_to_composite)

    logger.info("Step 2: Clustering remaining new orgs ...")
    unassigned_ids = new_ids - set(assigned)
    new_clusters   = _cluster_new_orgs(new_ids, unassigned_ids, edges)

    composite_map = {**assigned, **new_clusters}
    new_orgs["composite_id"] = new_orgs["id"].map(composite_map)

    logger.info(f"  {len(assigned):,} new orgs joined an old composite, {len(new_clusters):,} got a fresh composite")

    INTERIM_ORGS_DIR.mkdir(parents=True, exist_ok=True)
    new_orgs.to_parquet(orgs_out, index=False)
    logger.success(f"Wrote {len(new_orgs):,} orgs → {orgs_out}")


if __name__ == "__main__":
    cluster_orgs()
