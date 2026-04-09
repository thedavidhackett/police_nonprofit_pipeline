"""
Filter raw_filer_info to nonprofits related to law enforcement by name and mission.

Reads:  data/processed/raw_filer_info.parquet
        data/external/abrvs.csv
Writes: data/processed/filter_prompts/filer_matches_v1.parquet
        data/interim/filter_prompts/filter_prompts.csv
        data/interim/filter_prompts/filter_prompts_sample.csv

Pipeline:
  1. Match on raw name (name, trade_name, dba) and mission text
  2. Pull in any additional rows from the same EINs not already matched
     (marked matched_by_filer_ein=True)
  3. Clean: consolidate name cols → name_clean (uppercased, punctuation
     stripped, abbreviations expanded); uppercase mission
  4. Build prompts from name_clean and mission

A filter_prompt_id (deterministic UUID) links each match row to its prompt.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from uuid import UUID

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import PROCESSED_DATA_DIR, INTERIM_DATA_DIR, EXTERNAL_DATA_DIR

INPUT_PATH   = PROCESSED_DATA_DIR / "raw_filer_info.parquet"
OUTPUT_PATH  = INTERIM_DATA_DIR / "filer_matches_v1.parquet"
PROMPTS_PATH = INTERIM_DATA_DIR   / "filter_prompts" / "filter_prompts.csv"
SAMPLE_PATH  = INTERIM_DATA_DIR   / "filter_prompts" / "filter_prompts_sample.csv"
ABRVS_PATH   = EXTERNAL_DATA_DIR  / "abrvs.csv"

SAMPLE_SIZE = 2000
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

# ── Cleaning ─────────────────────────────────────────────────────────────────

def _load_abbreviations(path: Path) -> list[tuple[str, str]]:
    """Load abbreviations sorted longest-first to prevent partial replacements."""
    abrvs = pd.read_csv(path)
    pairs = list(zip(
        abrvs.iloc[:, 0].astype(str).str.strip().str.upper(),
        abrvs.iloc[:, 1].astype(str).str.strip().str.upper(),
    ))
    return sorted(pairs, key=lambda x: len(x[0]), reverse=True)


def _build_abrv_replacer(pairs: list[tuple[str, str]]):
    """Return a function that expands all abbreviations in a string."""
    compiled = [
        (re.compile(rf"\b{re.escape(abrv)}\b"), full)
        for abrv, full in pairs
    ]
    def replace(text: str) -> str:
        for pattern, full in compiled:
            text = pattern.sub(full, text)
        return text
    return replace


def _clean_name(series: pd.Series, replacer) -> pd.Series:
    """Uppercase, strip punctuation, and expand abbreviations."""
    return (
        series
        .str.upper()
        .str.replace(r"[^\w\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .map(replacer)
    )


# ── Prompt ────────────────────────────────────────────────────────────────────

def _prompt_uuid(prompt: str) -> str:
    """Return a deterministic UUID (v5, SHA-1) derived from the prompt text."""
    return str(UUID(bytes=hashlib.sha1(prompt.encode()).digest()[:16], version=5))


def _create_prompt(row: pd.Series) -> str:
    lines = []
    for label, field in [("Name", "name_clean"), ("Mission", "mission")]:
        if row[field]:
            lines.append(f"{label}: {row[field]}")
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def filter_filers(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    prompts_path: Path = PROMPTS_PATH,
    sample_path: Path = SAMPLE_PATH,
    abrvs_path: Path = ABRVS_PATH,
) -> None:
    logger.info(f"Reading {input_path} ...")
    filers = pd.read_parquet(input_path)
    logger.info(f"  {len(filers):,} rows loaded")

    # ── 1. Match on raw fields ────────────────────────────────────────────────
    name       = filers["name"].fillna("").astype(str)
    trade_name = filers["trade_name"].fillna("").astype(str)
    dba        = filers["dba"].fillna("").astype(str)
    mission    = filers["mission"].fillna("").astype(str)

    filers["matched_by_name"] = (
        name.str.contains(NAME_PATTERN, regex=True, case=False)
        | trade_name.str.contains(NAME_PATTERN, regex=True, case=False)
        | dba.str.contains(NAME_PATTERN, regex=True, case=False)
    )
    filers["matched_by_mission"] = mission.str.contains(
        MISSION_PATTERN, regex=True, case=False
    )
    filers["matched_by_filer_ein"] = False

    direct_matches = filers[filers["matched_by_name"] | filers["matched_by_mission"]]
    logger.info(
        f"  {len(direct_matches):,} direct matches "
        f"({filers['matched_by_name'].sum():,} by name, "
        f"{filers['matched_by_mission'].sum():,} by mission)"
    )

    # ── 2. Pull in same-EIN rows not already matched ──────────────────────────
    matched_eins = direct_matches["ein"].dropna().unique()
    ein_extras = filers[
        filers["ein"].isin(matched_eins)
        & ~(filers["matched_by_name"] | filers["matched_by_mission"])
    ].copy()
    ein_extras["matched_by_filer_ein"] = True
    logger.info(f"  {len(ein_extras):,} additional rows pulled in by EIN")

    matches = (
        pd.concat([direct_matches, ein_extras], ignore_index=True)
        .reset_index(drop=True)
        .copy()
    )
    logger.info(f"  {len(matches):,} total rows after EIN expansion")

    # ── 3. Clean ──────────────────────────────────────────────────────────────
    logger.info(f"Loading abbreviations from {abrvs_path} ...")
    replacer = _build_abrv_replacer(_load_abbreviations(abrvs_path))

    # Consolidate: name → trade_name → dba, use first non-empty
    raw_name       = matches["name"].fillna("").astype(str)
    raw_trade_name = matches["trade_name"].fillna("").astype(str)
    raw_dba        = matches["dba"].fillna("").astype(str)
    consolidated   = raw_name.where(raw_name != "", raw_trade_name).where(
        raw_name.where(raw_name != "", raw_trade_name) != "", raw_dba
    )

    matches["name_clean"] = _clean_name(consolidated, replacer)
    matches["mission"]    = matches["mission"].fillna("").astype(str).str.upper()

    # ── 4. Prompts ────────────────────────────────────────────────────────────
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
