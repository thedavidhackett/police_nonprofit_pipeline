"""
Build a training dataset for the composite category classifier.

For each composite:
  - Selects the representative mission statement from its filer records:
    most frequent non-null mission; ties broken by longest string.
  - Builds a text field from the composite name plus the mission (if any).
  - Uses category_label as the classification label.

Composites with no filer missions are still included; their text is the name only.
Composites with a null category_label are excluded.

Reads:
  data/foundations_old/composites.parquet   — id, name, category_label
  data/foundations_old/filers.parquet       — composite_id, mission_raw

Writes:
  data/processed/category_train.csv — composite_id, text, label  (local + Drive)
  data/processed/category_val.csv   — composite_id, text, label  (local + Drive)
  data/processed/category_test.csv  — composite_id, text, label  (local + Drive)

Google Drive setup (one-time):
  1. Install the Google Drive desktop app and sign in.
  2. Add to .env:
       GOOGLE_DRIVE_SYNC_DIR=/Users/<you>/Library/CloudStorage/GoogleDrive-your@email.com/My Drive

Exported for reuse:
  build_composite_texts(composites, filers) -> DataFrame[composite_id, text]
    Builds the text prompts from composite names and filer mission statements.
    Can be called independently to produce a prediction-ready DataFrame for new composites.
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
TRAIN_OUT     = PROCESSED_DATA_DIR / "category_train.csv"
VAL_OUT       = PROCESSED_DATA_DIR / "category_val.csv"
TEST_OUT      = PROCESSED_DATA_DIR / "category_test.csv"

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

def _select_mission(missions: pd.Series) -> str | None:
    """
    From a Series of mission strings for one composite, return the representative one.

    Selection rule:
      1. Most frequent value (mode).
      2. If there are multiple modes, take the longest string.
    Returns None if all values are null/empty.
    """
    valid = missions.dropna()
    valid = valid[valid.str.strip() != ""]
    if valid.empty:
        return None

    counts = valid.value_counts()
    max_count = counts.iloc[0]
    candidates = counts[counts == max_count].index.tolist()

    if len(candidates) == 1:
        return candidates[0]

    # Tie-break: longest string
    return max(candidates, key=len)


# ── Public prompt-building function ───────────────────────────────────────────

def build_composite_texts(
    composites: pd.DataFrame,
    filers: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build classifier text prompts from composite names and filer mission statements.

    Args:
        composites: DataFrame with columns 'id' and 'name'.
        filers:     DataFrame with columns 'composite_id' and 'mission_raw'.

    Returns:
        DataFrame with columns:
          composite_id — the composite's id
          text         — composite name, optionally followed by a newline and the
                         most representative mission statement
    """
    missions = (
        filers.groupby("composite_id")["mission_raw"]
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


# ── Training dataset builder ───────────────────────────────────────────────────

def build_training_data(
    composites_in: Path = COMPOSITES_IN,
    filers_in: Path     = FILERS_IN,
    train_out: Path     = TRAIN_OUT,
    val_out: Path       = VAL_OUT,
    test_out: Path      = TEST_OUT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    logger.info("Loading composites ...")
    composites = pd.read_parquet(composites_in, columns=["id", "name", "category_label"])
    logger.info(f"  {len(composites):,} composites loaded")

    labeled = composites.dropna(subset=["category_label"])
    logger.info(f"  {len(labeled):,} composites have a category_label")

    logger.info("Loading filers and selecting missions ...")
    filers = pd.read_parquet(filers_in, columns=["composite_id", "mission_raw"])
    filers = filers[filers["composite_id"].isin(set(labeled["id"]))]

    texts = build_composite_texts(labeled, filers)
    composites_with_missions = (
        filers.groupby("composite_id")["mission_raw"]
        .apply(lambda s: s.dropna().str.strip().ne("").any())
        .sum()
    )
    logger.info(f"  {composites_with_missions:,} composites have at least one mission statement")

    logger.info("Building dataset ...")
    df = labeled[["id", "category_label"]].merge(
        texts, left_on="id", right_on="composite_id"
    )
    df = df.rename(columns={"category_label": "label"})[["composite_id", "text", "label"]]
    logger.info(f"  Label distribution: {df['label'].value_counts().to_dict()}")

    logger.info("Splitting into train / val / test ...")
    train, temp = train_test_split(
        df, test_size=(VAL_SIZE + TEST_SIZE), stratify=df["label"], random_state=RANDOM_SEED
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
