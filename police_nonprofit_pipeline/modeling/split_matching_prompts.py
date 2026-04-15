"""
Split matching_prompts_labeled.csv into train, validation, and test sets
and sync them to Google Drive via the mounted desktop app.

Reads:  data/interim/org_pairs_and_matches/matching_prompts_labeled.csv
Writes: data/interim/org_pairs_and_matches/matching_prompts_train.csv  (local + Drive)
        data/interim/org_pairs_and_matches/matching_prompts_val.csv    (local + Drive)
        data/interim/org_pairs_and_matches/matching_prompts_test.csv   (local + Drive)

Google Drive setup (one-time):
  1. Install the Google Drive desktop app and sign in.
  2. Add to .env:
       GOOGLE_DRIVE_SYNC_DIR=/Users/<you>/Library/CloudStorage/GoogleDrive-your@email.com/My Drive

Files are written locally and copied to the mounted Drive folder, where the
desktop app syncs them automatically.

Splits are stratified by label to preserve class balance across sets.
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

from police_nonprofit_pipeline.config import INTERIM_PAIRS_DIR

INPUT_PATH = INTERIM_PAIRS_DIR / "matching_prompts_labeled.csv"
TRAIN_PATH = INTERIM_PAIRS_DIR / "matching_prompts_train.csv"
VAL_PATH   = INTERIM_PAIRS_DIR / "matching_prompts_val.csv"
TEST_PATH  = INTERIM_PAIRS_DIR / "matching_prompts_test.csv"

TRAIN_SIZE  = 0.80
VAL_SIZE    = 0.10
TEST_SIZE   = 0.10
RANDOM_SEED = 42

# ── Google Drive ──────────────────────────────────────────────────────────────

def _copy_to_drive(local_path: Path) -> None:
    sync_dir = os.environ.get("GOOGLE_DRIVE_SYNC_DIR")
    if not sync_dir:
        logger.warning("GOOGLE_DRIVE_SYNC_DIR not set in .env — skipping Drive sync")
        return
    dest = Path(sync_dir) / local_path.name
    shutil.copy2(local_path, dest)
    logger.info(f"  Synced {local_path.name} → {dest}")


# ── Split ─────────────────────────────────────────────────────────────────────

def split_prompts(input_path: Path = INPUT_PATH) -> None:
    logger.info(f"Reading {input_path} ...")
    df = pd.read_csv(input_path, index_col=0)
    logger.info(f"  {len(df):,} rows loaded")

    # Normalise label column to lowercase stripped strings
    raw_labels = df["label"].astype(str).str.strip().str.lower()
    invalid = raw_labels[~raw_labels.isin({"yes", "no"})]
    if not invalid.empty:
        logger.warning(
            f"  {len(invalid)} invalid label(s) found and dropped: "
            + ", ".join(f"'{v}'" for v in invalid.unique())
        )
        df = df[~df.index.isin(invalid.index)]
        raw_labels = raw_labels[~raw_labels.index.isin(invalid.index)]
    df["label"] = raw_labels

    logger.info(f"  Label distribution: {df['label'].value_counts().to_dict()}")

    train, temp = train_test_split(
        df, test_size=(VAL_SIZE + TEST_SIZE), stratify=df["label"], random_state=RANDOM_SEED
    )
    val, test = train_test_split(
        temp,
        test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        stratify=temp["label"],
        random_state=RANDOM_SEED,
    )

    logger.info(f"  Split → train={len(train):,}, val={len(val):,}, test={len(test):,}")

    for split, path, name in [
        (train, TRAIN_PATH, "train"),
        (val,   VAL_PATH,   "val"),
        (test,  TEST_PATH,  "test"),
    ]:
        split = split.reset_index(drop=True)
        dist = split["label"].value_counts().to_dict()
        split.to_csv(path, index=False)
        logger.success(f"Wrote {len(split):,} rows → {path}  (labels: {dist})")

    logger.info("Syncing to Google Drive ...")
    for path in (TRAIN_PATH, VAL_PATH, TEST_PATH):
        _copy_to_drive(path)
    logger.success("All files synced to Google Drive")


if __name__ == "__main__":
    split_prompts()
