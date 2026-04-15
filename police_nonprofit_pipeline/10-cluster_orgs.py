"""
Cluster organizations into identity groups using all available match signals,
then write a new cleaned_orgs file with a composite_id column.

Reads:
  data/interim/org_pairs_and_matches/org_matches_v2.parquet          — certain matches
  data/interim/org_pairs_and_matches/labeled_eligible_pairs.parquet  — human-labeled pairs (uses true_match==True)
  data/interim/org_pairs_and_matches/predicted_eligible_pairs.parquet — model-predicted pairs (uses predicted_label==1)
  data/interim/orgs/cleaned_orgs_v2.parquet

Writes:
  data/interim/orgs/cleaned_orgs_v3.parquet — cleaned_orgs_v2 with composite_id added

Clustering logic:
  Build an undirected graph where nodes are org_ids and edges are confirmed
  matches. Connected components are clusters: if A–B and A–C, then A, B, and C
  share a composite_id even if B–C was never directly compared. Orgs with no
  matches form singleton clusters with their own composite_id.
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

MATCHES_IN           = INTERIM_PAIRS_DIR / "org_matches_v2.parquet"
LABELED_PAIRS_IN     = INTERIM_PAIRS_DIR / "labeled_eligible_pairs.parquet"
PREDICTED_PAIRS_IN   = INTERIM_PAIRS_DIR / "predicted_eligible_pairs.parquet"
ORGS_IN              = INTERIM_ORGS_DIR  / "cleaned_orgs_v2.parquet"
ORGS_OUT             = INTERIM_ORGS_DIR  / "cleaned_orgs_v3.parquet"


# ── Collect edges ──────────────────────────────────────────────────────────────

def _collect_edges(
    matches_in: Path,
    labeled_pairs_in: Path,
    predicted_pairs_in: Path,
) -> list[tuple[str, str]]:
    """Return all (org_id_a, org_id_b) edges from every confirmed-match source."""
    edges: list[tuple[str, str]] = []

    # Certain matches — all rows are true matches
    matches = pd.read_parquet(matches_in, columns=["org_id_x", "org_id_y"])
    edges.extend(zip(matches["org_id_x"], matches["org_id_y"]))
    logger.info(f"  org_matches_v2:           {len(matches):,} edges")

    # Human-labeled eligible pairs — keep only true matches
    labeled = pd.read_parquet(labeled_pairs_in, columns=["id_x", "id_y", "true_match"])
    labeled = labeled[labeled["true_match"] == True]  # noqa: E712
    edges.extend(zip(labeled["id_x"], labeled["id_y"]))
    logger.info(f"  labeled_eligible (true):  {len(labeled):,} edges")

    # Model-predicted eligible pairs — keep only predicted matches
    predicted = pd.read_parquet(predicted_pairs_in, columns=["id_x", "id_y", "predicted_label"])
    predicted = predicted[predicted["predicted_label"] == 1]
    edges.extend(zip(predicted["id_x"], predicted["id_y"]))
    logger.info(f"  predicted_eligible (1):   {len(predicted):,} edges")

    logger.info(f"  Total edges before dedup: {len(edges):,}")
    edges = list({tuple(sorted(e)) for e in edges})  # deduplicate, ignore direction
    logger.info(f"  Unique undirected edges:  {len(edges):,}")
    return edges


# ── Build graph and find clusters ─────────────────────────────────────────────

def _cluster(org_ids: pd.Series, edges: list[tuple[str, str]]) -> pd.Series:
    """
    Build an undirected graph over all org_ids, add match edges, find connected
    components, and return a Series mapping org_id → composite_id (UUID string).
    """
    g = nx.Graph()
    g.add_nodes_from(org_ids)
    g.add_edges_from(edges)

    components = list(nx.connected_components(g))
    logger.info(f"  {len(org_ids):,} orgs → {len(components):,} clusters")

    singletons = sum(1 for c in components if len(c) == 1)
    multi = len(components) - singletons
    logger.info(f"  {multi:,} multi-org clusters, {singletons:,} singletons")

    mapping: dict[str, str] = {}
    for component in components:
        cid = str(uuid.uuid4())
        for org_id in component:
            mapping[org_id] = cid

    return pd.Series(org_ids).map(mapping)


# ── Main ───────────────────────────────────────────────────────────────────────

def cluster_orgs(
    matches_in: Path         = MATCHES_IN,
    labeled_pairs_in: Path   = LABELED_PAIRS_IN,
    predicted_pairs_in: Path = PREDICTED_PAIRS_IN,
    orgs_in: Path            = ORGS_IN,
    orgs_out: Path           = ORGS_OUT,
) -> None:
    logger.info("Collecting match edges ...")
    edges = _collect_edges(matches_in, labeled_pairs_in, predicted_pairs_in)

    logger.info("Loading orgs ...")
    orgs = pd.read_parquet(orgs_in)
    logger.info(f"  {len(orgs):,} orgs")

    logger.info("Clustering ...")
    orgs["composite_id"] = _cluster(orgs["org_id"], edges)

    INTERIM_ORGS_DIR.mkdir(parents=True, exist_ok=True)
    orgs.to_parquet(orgs_out, index=False)
    logger.success(f"Wrote {len(orgs):,} orgs → {orgs_out}")


if __name__ == "__main__":
    cluster_orgs()
