"""
Filter raw_filer_info to nonprofits related to law enforcement by name and mission.

Reads:  data/processed/raw_filer_info.parquet
Writes: data/processed/filter_prompts/filer_matches_v1.parquet
        data/interim/filter_prompts/filter_prompts.csv
        data/interim/filter_prompts/filter_prompts_sample.csv

Matches are flagged across three text fields (trade_name, name, dba) using a
broader term list, and separately across the mission field using a slightly
narrower list that excludes terms prone to false positives in free text (e.g.
bare "COPS"). A filter_prompt_id (deterministic UUID) links each match row to
its prompt in the prompts file.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from uuid import UUID

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import PROCESSED_DATA_DIR, INTERIM_DATA_DIR

INPUT_PATH   = PROCESSED_DATA_DIR / "raw_filer_info.parquet"
OUTPUT_PATH  = INTERIM_DATA_DIR / "filer_matches_v1.parquet"
PROMPTS_PATH = INTERIM_DATA_DIR   / "filter_prompts" / "filter_prompts.csv"
SAMPLE_PATH  = INTERIM_DATA_DIR   / "filter_prompts" / "filter_prompts_sample.csv"

SAMPLE_SIZE = 1000
SAMPLE_SEED = 42

# ── Match terms ───────────────────────────────────────────────────────────────

# Shared base terms used in both name and mission matching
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

# Additional terms for name fields — includes word-boundary variants that work
# well in structured names but can be noisy in free-form mission text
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

NAME_PATTERN = "|".join(NAME_TERMS)
MISSION_PATTERN = "|".join(MISSION_TERMS)

# ── Prompt ────────────────────────────────────────────────────────────────────

def _prompt_uuid(prompt: str) -> str:
    """Return a deterministic UUID (v5, SHA-1) derived from the prompt text."""
    return str(UUID(bytes=hashlib.sha1(prompt.encode()).digest()[:16], version=5))


def _create_prompt(row: pd.Series) -> str:
    lines = []
    for label, field in [("Trade Name", "trade_name"), ("Name", "name"), ("Mission", "mission")]:
        if row[field]:
            lines.append(f"{label}: {row[field]}")
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def filter_filers(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    prompts_path: Path = PROMPTS_PATH,
    sample_path: Path = SAMPLE_PATH,
) -> None:
    logger.info(f"Reading {input_path} ...")
    filers = pd.read_parquet(input_path)
    logger.info(f"  {len(filers):,} rows loaded")

    name_fields = filers["trade_name"].fillna("").astype(str)
    legal_name  = filers["name"].fillna("").astype(str)
    dba         = filers["dba"].fillna("").astype(str)
    mission     = filers["mission"].fillna("").astype(str)

    filers["matched_by_name"] = (
        name_fields.str.contains(NAME_PATTERN, regex=True, case=False)
        | legal_name.str.contains(NAME_PATTERN, regex=True, case=False)
        | dba.str.contains(NAME_PATTERN, regex=True, case=False)
    )
    filers["matched_by_mission"] = mission.str.contains(
        MISSION_PATTERN, regex=True, case=False
    )

    matches = (
        filers[filers["matched_by_name"] | filers["matched_by_mission"]]
        .reset_index(drop=True)
        .copy()
    )
    logger.info(
        f"  {len(matches):,} matches "
        f"({matches['matched_by_name'].sum():,} by name, "
        f"{matches['matched_by_mission'].sum():,} by mission)"
    )

    for col in ("trade_name", "name", "mission"):
        matches[col] = matches[col].fillna("").astype(str)

    matches["prompt"] = matches.apply(_create_prompt, axis=1)
    matches["filter_prompt_id"] = matches["prompt"].map(_prompt_uuid)

    # ── Prompts file (unique prompts only) ────────────────────────────────────
    prompts = (
        matches[["filter_prompt_id", "prompt"]]
        .drop_duplicates(subset="filter_prompt_id")
        .reset_index(drop=True)
    )
    logger.info(f"  {len(prompts):,} unique prompts ({len(matches) - len(prompts):,} duplicates dropped)")

    # ── Sample (deterministic) ────────────────────────────────────────────────
    sample = prompts.sample(n=min(SAMPLE_SIZE, len(prompts)), random_state=SAMPLE_SEED)

    # ── Write outputs ─────────────────────────────────────────────────────────
    for p in (output_path, prompts_path, sample_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    matches.drop(columns="prompt").to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(matches):,} rows → {output_path}")

    prompts.to_csv(prompts_path, index=False)
    logger.success(f"Wrote {len(prompts):,} prompts → {prompts_path}")

    sample.to_csv(sample_path, index=False)
    logger.success(f"Wrote {len(sample):,} sample prompts → {sample_path}")


if __name__ == "__main__":
    filter_filers()
