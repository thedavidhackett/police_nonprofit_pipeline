"""
Filter raw_filer_info to law-enforcement-related nonprofits by name and mission.

Reads:  data/processed/raw_filer_info.parquet
        data/foundations_old/filers.parquet     (known filers — EIN lookup)
        data/external/ein_blacklist.csv          (EINs to exclude from classifier)
Writes: data/interim/filer_matches_v1.parquet

Pipeline:

  Part A — already-known EINs:
    NEW-batch rows whose EIN appears in foundations_old/filers.parquet are
    extracted without re-running any filtering.  Old-batch rows for these EINs
    are skipped because they already exist in foundations_old.  All matched_by_*
    columns are carried over from the old file (OR-aggregated per EIN so that a
    given EIN is marked True if *any* old row had that flag set).

  Part B — new EINs:
    1. Keyword-match on name fields (name, trade_name, dba) and mission —
       run only on rows where batch_is_new=True so that old-batch rows for
       previously-unmatched EINs are not re-classified.
    2. Blacklist filter: remove mission-matched rows whose EIN is in
       data/external/ein_blacklist.csv before running the classifier.
    3. Run remaining mission-matched rows through a DistilBERT classifier;
       drop mission matches where label != 'YES' or score <= MISSION_SCORE_THRESHOLD.
    4. Drop rows where neither matched_by_name nor matched_by_mission survives.
    5. EIN expansion: pull in ALL raw_filer_info rows (new AND old batches)
       sharing an EIN with a matched row (marked matched_by_filer_ein=True).
       This ensures old-batch rows for newly-discovered EINs are included.

Usage:
    python police_nonprofit_pipeline/3-filter_filers_by_name_mission.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
import torch
from loguru import logger
from tqdm import tqdm
from transformers import pipeline

from police_nonprofit_pipeline.config import PROCESSED_DATA_DIR, INTERIM_DATA_DIR

# ── Paths ─────────────────────────────────────────────────────────────────────

INPUT_PATH       = PROCESSED_DATA_DIR / "raw_filer_info.parquet"
OLD_FILERS_PATH  = _PROJ_ROOT / "data" / "foundations_old" / "filers.parquet"
BLACKLIST_PATH   = _PROJ_ROOT / "data" / "external" / "ein_blacklist.csv"
OUTPUT_PATH      = INTERIM_DATA_DIR   / "filer_matches_v1.parquet"

# ── Config ────────────────────────────────────────────────────────────────────

MISSION_CLASSIFIER_REPO  = "thedavidhackett/distilbert-police-mission-statement"
MISSION_SCORE_THRESHOLD  = 0.98   # require high confidence to keep a mission match
CLASSIFIER_BATCH_SIZE    = 128

# All matched_by_* columns found in the old filers file.
# These are carried over to Part A rows (OR-aggregated per EIN).
# Part B rows get these set to False/NA as appropriate.
OLD_MATCHED_BY_COLS = [
    "matched_by_name",
    "matched_by_mission",
    "matched_by_ein_name",
    "matched_by_ein_mission",
    "matched_by_recipient_name",
    "matched_by_cash_purpose",
    "matched_by_non_cash_purpose",
    "matched_by_recipient_ein",
    "matched_by_recipient_address",
    "matched_by_ein_category",
    "matched_by_filer",
    "matched_by_recipient_ein_category",
    "matched_by_recipient_address_category",
]

# ── Match terms ───────────────────────────────────────────────────────────────

_BASE_TERMS = [
    "POLICE",
    "SHERIFF",
    "LAW ENFORCEMENT",
    "TROOPER",
    "LAPD",
    "NYPD",
    "CPD",
    "BPD",
]

NAME_TERMS = _BASE_TERMS + [
    "POLICING",
    "PATROLMAN",
    "STATE PATROL",
    "PEACE OFFICERS",
    "HIGHWAY PATROL",
    r"\bCOPS\b",
    r"\bSWAT\b",
]

MISSION_TERMS = _BASE_TERMS + [
    "PATROLMAN",
    "STATE PATROL",
    "PEACE OFFICERS",
    "HIGHWAY PATROL",
    r"\bSWAT\b",
]

NAME_PATTERN    = "|".join(NAME_TERMS)
MISSION_PATTERN = "|".join(MISSION_TERMS)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_old_ein_flags(old_path: Path) -> pd.DataFrame | None:
    """
    Return a DataFrame indexed by EIN with one boolean column per matched_by_*
    column in the old filers file.  Each value is True if *any* row for that
    EIN had the flag set.  Returns None if the old file doesn't exist.
    """
    if not old_path.exists():
        logger.warning(f"Old filers file not found at {old_path} — Part A skipped")
        return None

    old = pd.read_parquet(old_path)
    cols_needed = ["ein"] + [c for c in OLD_MATCHED_BY_COLS if c != "matched_by_filer_ein"]
    available = [c for c in cols_needed if c in old.columns]
    old = old[available].copy()

    # Coerce matched_by columns to bool; missing cols will be added as False
    for col in OLD_MATCHED_BY_COLS:
        if col == "matched_by_filer_ein":
            continue
        if col in old.columns:
            old[col] = old[col].fillna(False).astype(bool)
        else:
            old[col] = False

    # Drop rows with null EIN
    old = old[old["ein"].notna() & (old["ein"] != "")]

    # OR-aggregate per EIN
    agg = old.groupby("ein")[[c for c in OLD_MATCHED_BY_COLS if c != "matched_by_filer_ein"]].any()
    logger.info(f"  Loaded {len(agg):,} distinct EINs from old filers file")
    return agg


def _load_blacklist(blacklist_path: Path) -> set[str]:
    """Return the set of EINs in the blacklist CSV."""
    if not blacklist_path.exists():
        logger.warning(f"Blacklist file not found at {blacklist_path} — blacklist step skipped")
        return set()
    bl = pd.read_csv(blacklist_path)
    eins = bl["ein"].dropna().astype(str).str.strip().tolist()
    logger.info(f"  Loaded {len(eins):,} blacklisted EINs from {blacklist_path.name}")
    return set(eins)


# ── Mission classifier ────────────────────────────────────────────────────────

def _get_device() -> str | int:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return 0
    return -1


def _classify_missions(missions: pd.Series) -> pd.DataFrame:
    """Run the mission classifier and return a DataFrame with label and score."""
    device = _get_device()
    dtype  = torch.float16 if str(device) == "mps" else None

    logger.info(f"  Loading mission classifier on device={device} ...")
    kwargs: dict = dict(
        model=MISSION_CLASSIFIER_REPO,
        device=device,
        truncation=True,
        max_length=512,
    )
    if dtype is not None:
        kwargs["dtype"] = dtype

    classifier = pipeline("text-classification", **kwargs)

    logger.info(f"  Classifying {len(missions):,} mission statements ...")
    missions_list = missions.tolist()
    predictions: list[dict] = []
    for i in tqdm(range(0, len(missions_list), CLASSIFIER_BATCH_SIZE),
                  desc="Classifying missions", unit="batch"):
        batch = missions_list[i : i + CLASSIFIER_BATCH_SIZE]
        predictions.extend(classifier(batch, batch_size=len(batch)))

    return pd.DataFrame(predictions, index=missions.index)


# ── Main ──────────────────────────────────────────────────────────────────────

def filter_filers(
    input_path: Path       = INPUT_PATH,
    old_filers_path: Path  = OLD_FILERS_PATH,
    blacklist_path: Path   = BLACKLIST_PATH,
    output_path: Path      = OUTPUT_PATH,
) -> None:
    logger.info(f"Reading {input_path} ...")
    filers = pd.read_parquet(input_path)
    logger.info(f"  {len(filers):,} rows loaded")

    # ── Part A: extract rows for already-known EINs ───────────────────────────
    logger.info("Part A: extracting rows for EINs already in old filers file ...")
    ein_flags = _load_old_ein_flags(old_filers_path)

    if ein_flags is not None:
        known_eins = set(ein_flags.index)
        # Only new-batch rows for known EINs — old-batch rows are already in foundations_old
        part_a_mask = filers["ein"].isin(known_eins) & filers["batch_is_new"]
        part_a = filers[part_a_mask].copy()

        # Carry over all matched_by columns from the old file (OR per EIN)
        for col in OLD_MATCHED_BY_COLS:
            part_a[col] = part_a["ein"].map(ein_flags[col]).fillna(False).astype(bool)

        part_a["match_is_new"] = False
        logger.info(f"  Part A: {len(part_a):,} rows (new-batch filings for known EINs)")

        # Part B gets rows whose EIN is NOT in the old pipeline at all
        part_b_filers = filers[~filers["ein"].isin(known_eins)].copy()
    else:
        part_a = pd.DataFrame(columns=filers.columns)
        part_a["match_is_new"] = pd.Series(dtype=bool)
        part_b_filers = filers.copy()

    logger.info(f"  Part B input: {len(part_b_filers):,} rows (EINs not in old pipeline; "
                f"{part_b_filers['batch_is_new'].sum():,} from new batches)")

    # Initialise all matched_by columns to False for Part B rows
    for col in OLD_MATCHED_BY_COLS:
        part_b_filers[col] = False

    # ── Part B: keyword match (new-batch rows only) ───────────────────────────
    logger.info("Part B step 1: keyword matching on new-batch rows ...")
    new_mask   = part_b_filers["batch_is_new"]
    new_rows   = part_b_filers[new_mask]

    name       = new_rows["name"].fillna("").astype(str)
    trade_name = new_rows["trade_name"].fillna("").astype(str)
    dba        = new_rows["dba"].fillna("").astype(str)
    mission    = new_rows["mission"].fillna("").astype(str)

    part_b_filers.loc[new_mask, "matched_by_name"] = (
        name.str.contains(NAME_PATTERN, regex=True, case=False)
        | trade_name.str.contains(NAME_PATTERN, regex=True, case=False)
        | dba.str.contains(NAME_PATTERN, regex=True, case=False)
    ).values
    part_b_filers.loc[new_mask, "matched_by_mission"] = mission.str.contains(
        MISSION_PATTERN, regex=True, case=False
    ).values

    logger.info(
        f"  Keyword matches (new batches) — by name: {part_b_filers['matched_by_name'].sum():,}, "
        f"by mission: {part_b_filers['matched_by_mission'].sum():,}"
    )

    # ── Part B: blacklist filter before classifier ────────────────────────────
    logger.info("Part B step 2: applying EIN blacklist ...")
    blacklist = _load_blacklist(blacklist_path)

    if blacklist:
        mission_matched_idx = part_b_filers.index[part_b_filers["matched_by_mission"]]
        blacklisted = part_b_filers.loc[mission_matched_idx, "ein"].isin(blacklist)
        blacklisted_idx = mission_matched_idx[blacklisted.values]
        part_b_filers.loc[blacklisted_idx, "matched_by_mission"] = False
        logger.info(
            f"  {blacklisted.sum():,} mission-matched rows removed by EIN blacklist; "
            f"{(~blacklisted).sum():,} remain"
        )

    # ── Part B: mission classifier ────────────────────────────────────────────
    logger.info("Part B step 3: mission classifier ...")
    mission_matched_idx = part_b_filers.index[part_b_filers["matched_by_mission"]]
    missions_to_score   = part_b_filers.loc[mission_matched_idx, "mission"].fillna("")

    if len(missions_to_score) > 0:
        preds = _classify_missions(missions_to_score)
        preds["true_match"] = (preds["label"] == "YES") & (preds["score"] > MISSION_SCORE_THRESHOLD)

        logger.info(
            f"  Mission classifier: {preds['true_match'].sum():,}/{len(preds):,} "
            f"confirmed (label=YES, score>{MISSION_SCORE_THRESHOLD})"
        )

        # Flip matched_by_mission to False where classifier rejects
        part_b_filers.loc[mission_matched_idx[~preds["true_match"].values], "matched_by_mission"] = False
    else:
        logger.info("  No mission-matched rows to classify")

    # ── Part B: keep direct matches only ─────────────────────────────────────
    direct_matches = part_b_filers[
        part_b_filers["matched_by_name"] | part_b_filers["matched_by_mission"]
    ].copy()
    logger.info(
        f"  {len(direct_matches):,} direct matches after classifier filter "
        f"({direct_matches['matched_by_name'].sum():,} by name, "
        f"{direct_matches['matched_by_mission'].sum():,} by mission)"
    )

    # ── Part B: EIN expansion ─────────────────────────────────────────────────
    # Expand against ALL of part_b_filers (new + old batches) so that old-batch
    # rows for newly-discovered EINs are included.  Part A EINs are already handled.
    #
    # Build per-EIN flags from direct matches so we know *why* each EIN qualified.
    ein_matched_by_name = (
        direct_matches[direct_matches["matched_by_name"]]
        ["ein"].dropna().unique()
    )
    ein_matched_by_mission = (
        direct_matches[direct_matches["matched_by_mission"]]
        ["ein"].dropna().unique()
    )
    matched_eins = direct_matches["ein"].dropna().unique()

    ein_extras = part_b_filers[
        part_b_filers["ein"].isin(matched_eins)
        & ~(part_b_filers["matched_by_name"] | part_b_filers["matched_by_mission"])
    ].copy()
    ein_extras["matched_by_ein_name"]    = ein_extras["ein"].isin(ein_matched_by_name)
    ein_extras["matched_by_ein_mission"] = ein_extras["ein"].isin(ein_matched_by_mission)

    direct_matches["match_is_new"] = True
    ein_extras["match_is_new"] = True
    logger.info(
        f"  {len(ein_extras):,} additional rows pulled in by EIN expansion "
        f"({(~ein_extras['batch_is_new']).sum():,} from old batches; "
        f"{ein_extras['matched_by_ein_name'].sum():,} by ein_name, "
        f"{ein_extras['matched_by_ein_mission'].sum():,} by ein_mission)"
    )

    # ── Combine and write ─────────────────────────────────────────────────────
    matches = pd.concat([part_a, direct_matches, ein_extras], ignore_index=True)
    logger.info(f"  Total: {len(matches):,} rows (Part A: {len(part_a):,}, "
                f"Part B direct: {len(direct_matches):,}, "
                f"Part B EIN expansion: {len(ein_extras):,})")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(matches):,} rows → {output_path}")


if __name__ == "__main__":
    filter_filers()
