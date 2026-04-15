"""
Utilities for creating and filtering org match pairs.

Core functions:
  get_unique_matches                       — inner-merge on blocking columns, deduplicate pairs
  get_unique_matches_and_score_similarity  — above + rapidfuzz name-similarity score
  get_true_matches                         — filter each match type by its exact threshold
  get_eligible_pairs                       — filter each match type by its eligible score range
  cluster_pairs_nx                         — assign composite IDs via connected-component analysis
"""
from __future__ import annotations

from uuid import uuid4

import networkx as nx
import numpy as np
import pandas as pd
from rapidfuzz import fuzz


# ── Pair creation ──────────────────────────────────────────────────────────────

def get_unique_matches(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    matching_cols: str | list[str],
    id_col: str,
) -> pd.DataFrame:
    """Inner-merge df1 and df2 on matching_cols; return deduplicated, non-self pairs.

    Deduplication treats (A, B) and (B, A) as the same pair by canonicalising
    to (min_id, max_id) via numpy, which is faster than building Python strings.
    """
    cols = [matching_cols] if isinstance(matching_cols, str) else list(matching_cols)
    merged = (
        df1.dropna(subset=cols)
        .merge(df2.dropna(subset=cols), on=cols, how="inner")
    )
    merged = merged[merged[f"{id_col}_x"] != merged[f"{id_col}_y"]].copy()

    x = merged[f"{id_col}_x"].to_numpy(dtype=str)
    y = merged[f"{id_col}_y"].to_numpy(dtype=str)
    min_id = np.where(x < y, x, y)
    max_id = np.where(x < y, y, x)
    dupes  = pd.DataFrame({"a": min_id, "b": max_id}).duplicated()
    return merged.loc[~dupes.values].copy()


def get_unique_matches_and_score_similarity(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    matching_cols: str | list[str],
    id_col: str,
    comparison_col: str,
    min_score: int = 0,
) -> pd.DataFrame:
    """get_unique_matches + rapidfuzz ratio name-similarity score (0–100).

    The match_score is computed from fuzz.ratio on comparison_col_x vs _y.
    Pairs scoring below min_score are dropped immediately, which reduces
    memory when used inside chunked loops.
    """
    result = get_unique_matches(df1, df2, matching_cols, id_col)
    if not result.empty:
        result["match_score"] = [
            fuzz.ratio(str(x), str(y))
            for x, y in zip(
                result[f"{comparison_col}_x"], result[f"{comparison_col}_y"]
            )
        ]
        criteria = (result[[f"{comparison_col}_x", f"{comparison_col}_y"]].fillna("") == "").any(axis=1)
        result.loc[criteria, "match_score"] = 0
        if min_score > 0:
            result = result[(result["match_score"] >= min_score)]
    else:
        result["match_score"] = pd.Series(dtype=float)
    return result


def get_unique_matches_and_score_similarity_chunked(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    matching_cols: str | list[str],
    id_col: str,
    comparison_col: str,
    chunk_col: str,
    min_score: int = 0,
) -> pd.DataFrame:
    """Same as get_unique_matches_and_score_similarity, but processes one value of
    chunk_col at a time to avoid building a single massive cross-merge in memory.

    Since chunking is by a blocking key column, a given pair can only appear in
    one chunk — no cross-chunk deduplication is needed.
    """
    cols = [matching_cols] if isinstance(matching_cols, str) else list(matching_cols)
    chunk_values = df1[chunk_col].dropna().unique()

    frames: list[pd.DataFrame] = []
    for val in chunk_values:
        chunk1 = df1[df1[chunk_col] == val]
        chunk2 = df2[df2[chunk_col] == val]
        if chunk2.empty:
            continue
        chunk_result = get_unique_matches_and_score_similarity(
            chunk1, chunk2, cols, id_col, comparison_col, min_score=min_score
        )
        if not chunk_result.empty:
            frames.append(chunk_result)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


# ── Score thresholds (determined empirically in notebook 7.2) ─────────────────

# Minimum score to treat as a certain/true match for each pair type.
EXACT_THRESHOLDS: dict[str, int] = {
    "filer_ein":           83,
    "recipient_ein":       90,
    "filer_recipient_ein": 84,
    "exact_place":         88,
    "exact_name_place":    99,
}

# (low, high) range for candidate pairs that require manual review.
# Pairs above 'high' are true matches; pairs below 'low' are noise.
ELIGIBLE_THRESHOLDS: dict[str, tuple[int, int]] = {
    "filer_ein":           (0,  83),
    "recipient_ein":       (0,  90),
    "filer_recipient_ein": (0,  84),
    "exact_place":         (60, 88),
    "state_cbsa":          (60, 100),
    "state_county":        (60, 100),
}


# ── Internal helpers ───────────────────────────────────────────────────────────

def _filter_threshold(df: pd.DataFrame, low: int = 0, high: int = 100) -> pd.DataFrame:
    return df.loc[(df["match_score"] > low) & (df["match_score"] <= high)]


def _normalize_city_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure city_name_long_x/y and city_stabrv_x/y are present.

    For match types where a city column is a blocking key (exact_place,
    exact_name_place), the merge produces a single unsuffixed column rather
    than _x/_y variants. This fills the suffixed columns from the unsuffixed
    one so all pair DataFrames share a consistent schema before concatenation.
    """
    df = df.copy()
    for base in ("city_name_long", "city_stabrv"):
        for suffix in ("_x", "_y"):
            col = f"{base}{suffix}"
            if col not in df.columns:
                df[col] = pd.NA
            if base in df.columns:
                df[col] = df[col].fillna(df[base])
    return df


# ── Match filtering ────────────────────────────────────────────────────────────

def get_true_matches(all_pairs: dict[str, pd.DataFrame], id_col: str = "org_id") -> pd.DataFrame:
    """Filter each match type by its exact threshold; return deduped pairs.

    Expected keys: filer_ein, recipient_ein, filer_recipient_ein,
                   exact_place, exact_name_place

    Returns columns: id_x, id_y, match_basis, name_long_x/y, xml_document_id_x/y,
                     raw_record_type_x/y (when present in input data)
    """
    id_x, id_y = f"{id_col}_x", f"{id_col}_y"
    frames = []
    for key, threshold in EXACT_THRESHOLDS.items():
        df = all_pairs.get(key)
        if df is None or df.empty:
            continue
        if key == "exact_name_place":
            df = df.copy()
            df["match_score"] = 100
        filtered = _filter_threshold(df, low=threshold).copy()
        filtered["match_basis"] = key
        frames.append(filtered)

    if not frames:
        return pd.DataFrame(columns=[id_x, id_y, "match_basis"])

    result = pd.concat(frames)
    out_cols = [id_x, id_y, "match_basis"]
    for c in [
        "name_long_x", "name_long_y",
        "xml_document_id_x", "xml_document_id_y",
        "raw_record_type_x", "raw_record_type_y",
    ]:
        if c in result.columns:
            out_cols.append(c)
    return result[out_cols].drop_duplicates(subset=[id_x, id_y])


def get_eligible_pairs(all_pairs: dict[str, pd.DataFrame], id_col: str = "org_id") -> pd.DataFrame:
    """Filter each match type by its eligible score range; return a unified pairs table.

    Expected keys: filer_ein, recipient_ein, filer_recipient_ein, exact_place,
                   state_cbsa, state_county

    Returns columns: id_x, name_long_x, city_x, state_x, id_y, name_long_y, city_y, state_y,
                     match_score, match_basis, xml_document_id_x/y, raw_record_type_x/y
                     (when present in input data)
    """
    id_x, id_y = f"{id_col}_x", f"{id_col}_y"
    frames = []
    for key, (low, high) in ELIGIBLE_THRESHOLDS.items():
        df = all_pairs.get(key)
        if df is None or df.empty:
            continue
        filtered = _filter_threshold(_normalize_city_cols(df), low=low, high=high).copy()
        filtered["match_basis"] = key
        frames.append(filtered)

    if not frames:
        return pd.DataFrame(columns=[id_x, "name_long_x", "city_x", "state_x",
                                     id_y, "name_long_y", "city_y", "state_y",
                                     "match_score", "match_basis"])

    eligible = pd.concat(frames, ignore_index=True).rename(columns={
        id_x:               "id_x",
        id_y:               "id_y",
        "city_name_long_x": "city_x",
        "city_name_long_y": "city_y",
        "city_stabrv_x":    "state_x",
        "city_stabrv_y":    "state_y",
    })
    base_cols = ["id_x", "name_long_x", "city_x", "state_x",
                 "id_y", "name_long_y", "city_y", "state_y",
                 "match_score", "match_basis"]
    extra = [c for c in [
        "xml_document_id_x", "xml_document_id_y",
        "raw_record_type_x", "raw_record_type_y",
    ] if c in eligible.columns]
    return eligible[base_cols + extra]


# ── Clustering ────────────────────────────────────────────────────────────────

def cluster_pairs_nx(left: pd.Series, right: pd.Series) -> dict[str, str]:
    """Assign a composite UUID to each connected component of matched org pairs.

    Uses networkx so that chains (A–B, B–C → one composite) and other
    non-trivial structures are handled correctly.

    params:
        left, right — Series of org IDs; NaN means the other side is a singleton

    Returns a dict mapping org_id → composite_id (UUID string).
    """
    G = nx.Graph()
    for x, y in zip(left, right):
        if pd.notna(x) and pd.notna(y):
            G.add_edge(x, y)
        elif pd.notna(x):
            G.add_node(x)
        elif pd.notna(y):
            G.add_node(y)

    composite_ids: dict[str, str] = {}
    for component in nx.connected_components(G):
        cid = str(uuid4())
        for node in component:
            composite_ids[node] = cid
    return composite_ids
