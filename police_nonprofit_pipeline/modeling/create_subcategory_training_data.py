"""
Build a training dataset for the Police Nonprofit sub-category classifier.

For each Police Nonprofit composite that has a sub_category label and at
least one filing:
  - Selects the representative mission statement:
      1. Most frequent non-null mission across all filings.
      2. Ties broken by most recent batch_year.
      3. Further ties broken by longest string.
  - Builds a text field from the composite name plus the mission (if any).
  - Uses sub_category as the classification label.

Reads:
  data/foundations_old/composites.parquet   — id, name, category_label, sub_category
  data/foundations_old/filers.parquet       — composite_id, mission_raw, batch_year

Writes:
  data/processed/subcategory_train.csv  (local + Drive)
  data/processed/subcategory_val.csv    (local + Drive)
  data/processed/subcategory_test.csv   (local + Drive)
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from police_nonprofit_pipeline.config import PROCESSED_DATA_DIR

COMPOSITES_IN = _PROJ_ROOT / "data" / "foundations_old" / "composites.parquet"
FILERS_IN     = _PROJ_ROOT / "data" / "foundations_old" / "filers.parquet"
TRAIN_OUT     = PROCESSED_DATA_DIR / "subcategory_train.csv"
VAL_OUT       = PROCESSED_DATA_DIR / "subcategory_val.csv"
TEST_OUT      = PROCESSED_DATA_DIR / "subcategory_test.csv"

TRAIN_SIZE  = 0.80
VAL_SIZE    = 0.10
TEST_SIZE   = 0.10
RANDOM_SEED = 42


# ── Google Drive ───────────────────────────────────────────────────────────────

def _copy_to_drive(local_path: Path) -> None:
    sync_dir = os.environ.get("GOOGLE_DRIVE_SYNC_DIR")
    if not sync_dir:
        logger.warning("GOOGLE_DRIVE_SYNC_DIR not set in .env — skipping Drive sync")
        return
    dest = Path(sync_dir) / local_path.name
    shutil.copy2(local_path, dest)
    logger.info(f"  Synced {local_path.name} → {dest}")


# ── Mission selection ──────────────────────────────────────────────────────────

def _select_mission(group: pd.DataFrame) -> str | None:
    """
    From a DataFrame of filer rows for one composite, return the representative
    mission statement.

    Selection rule:
      1. Most frequent non-null, non-empty mission.
      2. Ties broken by most recent batch_year (alphabetical sort suffices for
         range strings like "2019-2021").
      3. Further ties broken by longest string.

    Returns None if all missions are null/empty.
    """
    valid = group[["mission_raw", "batch_year"]].copy()
    valid = valid[valid["mission_raw"].notna()]
    valid = valid[valid["mission_raw"].str.strip() != ""]
    if valid.empty:
        return None

    counts = valid["mission_raw"].value_counts()
    max_count = counts.iloc[0]
    candidates = counts[counts == max_count].index.tolist()

    if len(candidates) == 1:
        return candidates[0]

    # Tiebreak 1: most recent batch_year among rows containing a candidate mission
    candidate_set = set(candidates)
    rows_for_candidates = valid[valid["mission_raw"].isin(candidate_set)]
    latest_by_mission = (
        rows_for_candidates.groupby("mission_raw")["batch_year"]
        .max()
    )
    max_batch = latest_by_mission.max()
    candidates = latest_by_mission[latest_by_mission == max_batch].index.tolist()

    if len(candidates) == 1:
        return candidates[0]

    # Tiebreak 2: longest string
    return max(candidates, key=len)


# ── Text building ──────────────────────────────────────────────────────────────

def _build_texts(
    composites: pd.DataFrame,
    filers: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build classifier text prompts from composite names and filer mission statements.

    Args:
        composites: DataFrame with columns 'id' and 'name'.
        filers:     DataFrame with columns 'composite_id', 'mission_raw', 'batch_year'.

    Returns:
        DataFrame with columns composite_id and text (name\nmission or just name).
    """
    missions = (
        filers.groupby("composite_id")
        .apply(_select_mission)
        .rename("mission")
        .reset_index()
    )

    df = composites[["id", "name"]].merge(
        missions, left_on="id", right_on="composite_id", how="left"
    )
    df["text"] = df.apply(
        lambda row: f"{row['name']}\n{row['mission']}"
        if pd.notna(row.get("mission"))
        else row["name"],
        axis=1,
    )
    return df[["id", "text"]].rename(columns={"id": "composite_id"})


# ── Main ───────────────────────────────────────────────────────────────────────

def build_training_data(
    composites_in: Path = COMPOSITES_IN,
    filers_in: Path     = FILERS_IN,
    train_out: Path     = TRAIN_OUT,
    val_out: Path       = VAL_OUT,
    test_out: Path      = TEST_OUT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    logger.info("Loading composites ...")
    composites = pd.read_parquet(composites_in, columns=["id", "name", "category_label", "sub_category"])
    logger.info(f"  {len(composites):,} composites loaded")

    labeled = composites[
        (composites["category_label"] == "Police Nonprofit") &
        composites["sub_category"].notna()
    ].copy()
    logger.info(f"  {len(labeled):,} Police Nonprofit composites with a sub_category")
    logger.info(f"  Label distribution: {labeled['sub_category'].value_counts().to_dict()}")

    logger.info("Loading filers and selecting missions ...")
    filers = pd.read_parquet(
        filers_in, columns=["composite_id", "mission_raw", "batch_year"]
    )
    filers = filers[filers["composite_id"].isin(set(labeled["id"]))]

    composites_with_mission = (
        filers.groupby("composite_id")["mission_raw"]
        .apply(lambda s: s.dropna().str.strip().ne("").any())
        .sum()
    )
    logger.info(
        f"  {composites_with_mission:,} / {len(labeled):,} composites have at "
        f"least one mission statement"
    )

    logger.info("Building text prompts ...")
    texts = _build_texts(labeled, filers)

    logger.info("Assembling dataset ...")
    df = labeled[["id", "sub_category"]].merge(
        texts, left_on="id", right_on="composite_id"
    )
    df = df.rename(columns={"sub_category": "label"})[["composite_id", "text", "label"]]
    logger.info(f"  {len(df):,} rows  |  label distribution: {df['label'].value_counts().to_dict()}")

    logger.info("Splitting into train / val / test ...")
    train, temp = train_test_split(
        df,
        test_size=(VAL_SIZE + TEST_SIZE),
        stratify=df["label"],
        random_state=RANDOM_SEED,
    )
    val, test = train_test_split(
        temp,
        test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        stratify=temp["label"],
        random_state=RANDOM_SEED,
    )
    logger.info(f"  train={len(train):,}, val={len(val):,}, test={len(test):,}")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split, path, name in [
        (train, train_out, "train"),
        (val,   val_out,   "val"),
        (test,  test_out,  "test"),
    ]:
        split = split.reset_index(drop=True)
        split.to_csv(path, index=False)
        logger.success(f"Wrote {len(split):,} rows → {path}")

    logger.info("Syncing to Google Drive ...")
    for path in (train_out, val_out, test_out):
        _copy_to_drive(path)

    return train, val, test


if __name__ == "__main__":
    build_training_data()
