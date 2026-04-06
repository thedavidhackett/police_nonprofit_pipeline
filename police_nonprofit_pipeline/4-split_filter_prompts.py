"""
Split filter_prompts_sample_labeled.csv into train, validation, and test sets.

Reads:  data/interim/filter_prompts/filter_prompts_sample_labeled.csv
Writes: data/interim/filter_prompts/filter_prompts_train.csv
        data/interim/filter_prompts/filter_prompts_val.csv
        data/interim/filter_prompts/filter_prompts_test.csv

The prompt text is updated with a revised instruction header before splitting.
Splits are stratified by label to preserve class balance across sets.
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from police_nonprofit_pipeline.config import INTERIM_DATA_DIR

_FP = INTERIM_DATA_DIR / "filter_prompts"

INPUT_PATH = _FP / "filter_prompts_sample_labeled.csv"
TRAIN_PATH = _FP / "filter_prompts_train.csv"
VAL_PATH   = _FP / "filter_prompts_val.csv"
TEST_PATH  = _FP / "filter_prompts_test.csv"

TRAIN_SIZE = 0.70
VAL_SIZE   = 0.15
TEST_SIZE  = 0.15
RANDOM_SEED = 42

PROMPT_HEADER = (
    "Return 1 if the nonprofit primarily supports, advocates for, or benefits "
    "law enforcement agencies/officers, aids crime prevention, or is sponsored "
    "by law enforcement. Return 0 otherwise."
)


def _prepend_header(prompt: str) -> str:
    return f"{PROMPT_HEADER}\n{prompt}"


def split_prompts(input_path: Path = INPUT_PATH) -> None:
    logger.info(f"Reading {input_path} ...")
    df = pd.read_csv(input_path)
    logger.info(f"  {len(df):,} rows loaded")

    # Coerce label column — "11" is treated as a data-entry error for "1"
    raw_labels = df["label"].astype(str).str.strip()
    invalid = raw_labels[~raw_labels.isin({"0", "1"})]
    if not invalid.empty:
        logger.warning(
            f"  {len(invalid)} invalid label(s) found and coerced to 1: "
            + ", ".join(f"'{v}'" for v in invalid.unique())
        )
    df["label"] = raw_labels.replace({v: "1" for v in invalid.unique()}).astype(int)

    logger.info(f"  Label distribution: {df['label'].value_counts().to_dict()}")

    df["prompt"] = df["prompt"].apply(_prepend_header)

    # Train / temp split, then split temp into val / test
    train, temp = train_test_split(
        df, test_size=(VAL_SIZE + TEST_SIZE), stratify=df["label"], random_state=RANDOM_SEED
    )
    val, test = train_test_split(
        temp,
        test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        stratify=temp["label"],
        random_state=RANDOM_SEED,
    )

    logger.info(
        f"  Split → train={len(train):,}, val={len(val):,}, test={len(test):,}"
    )

    for split, path, name in [
        (train, TRAIN_PATH, "train"),
        (val,   VAL_PATH,   "val"),
        (test,  TEST_PATH,  "test"),
    ]:
        split = split.reset_index(drop=True)
        dist = split["label"].value_counts().to_dict()
        split.to_csv(path, index=False)
        logger.success(f"Wrote {len(split):,} rows → {path}  (labels: {dist})")


if __name__ == "__main__":
    split_prompts()
