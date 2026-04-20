"""
Apply manual corrections to cleaned_orgs_v3.parquet.

Corrections applied in order:

  1. Split multi-EIN clusters
     Any cluster containing more than one distinct real EIN is split into one
     sub-cluster per EIN group.  Orgs with no EIN in such a cluster form their
     own sub-cluster.
     This handles the Union League of Philadelphia being merged with the Police
     Athletic League of Philadelphia (different EINs, joined by name+place match).

  2. Split City of Phoenix government cluster
     EIN 86-6000256 (City of Phoenix) caused an entire cluster of unrelated city
     departments to be merged together via the Phoenix Police Department entry.
     This step splits them by department using name keywords, keeping rows from
     the same department together.

  3. Force-merge known same-org EIN groups
     Step 1 over-splits clusters where an org has two EINs due to reincorporation,
     a one-digit typo, or a government dept with multiple EINs.  This step
     reassigns all rows in each known EIN group to a single composite_id.

Reads:  data/interim/orgs/cleaned_orgs_v3.parquet
Writes: data/interim/orgs/cleaned_orgs_v4.parquet
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

import pandas as pd
from loguru import logger

from police_nonprofit_pipeline.config import INTERIM_ORGS_DIR

# ── Paths ──────────────────────────────────────────────────────────────────────

ORGS_IN  = INTERIM_ORGS_DIR / "cleaned_orgs_v3.parquet"
ORGS_OUT = INTERIM_ORGS_DIR / "cleaned_orgs_v4.parquet"

PLACEHOLDER_EIN     = "00-0000000"
CITY_OF_PHOENIX_EIN = "86-6000256"


# ── Step 1: split multi-EIN clusters ──────────────────────────────────────────

def _split_multi_ein_clusters(orgs: pd.DataFrame) -> pd.DataFrame:
    """
    For each cluster with more than one distinct real EIN, assign a fresh
    composite_id to each EIN sub-group.  Orgs with no real EIN in such a
    cluster are grouped together and also get a new composite_id.
    """
    orgs = orgs.copy()

    real_ein_mask = orgs["ein"].notna() & (orgs["ein"] != PLACEHOLDER_EIN)
    ein_counts = (
        orgs[real_ein_mask]
        .groupby("composite_id")["ein"]
        .nunique()
    )
    multi_ein_clusters = set(ein_counts[ein_counts > 1].index)
    logger.info(f"  Multi-EIN clusters to split: {len(multi_ein_clusters):,}")

    in_multi = orgs["composite_id"].isin(multi_ein_clusters)
    sub = orgs.loc[in_multi, ["composite_id", "ein"]].copy()
    sub["ein_key"] = sub["ein"].fillna("__NO_EIN__")
    sub.loc[sub["ein_key"] == PLACEHOLDER_EIN, "ein_key"] = "__NO_EIN__"

    group_keys = sub[["composite_id", "ein_key"]].drop_duplicates()
    group_keys["new_composite_id"] = [str(uuid.uuid4()) for _ in range(len(group_keys))]

    sub = sub.merge(group_keys, on=["composite_id", "ein_key"], how="left")
    orgs.loc[in_multi, "composite_id"] = sub["new_composite_id"].values

    net_new = len(group_keys) - len(multi_ein_clusters)
    logger.info(f"  Net new clusters from splits: {net_new:,}")
    return orgs


# ── Step 2: split City of Phoenix government cluster ──────────────────────────

# Ordered rules: first matching keyword determines the department bucket.
# Rows that match no rule each become their own singleton.
_PHOENIX_DEPT_RULES: list[tuple[str, list[str]]] = [
    ("police",  ["POLICE"]),
    ("fire",    ["FIRE"]),
    ("housing", ["HOUSING"]),
    ("senior",  ["SENIOR"]),
    ("family",  ["FAMILY"]),
]


def _phoenix_dept_label(name: str) -> str:
    name_upper = str(name).upper()
    for label, keywords in _PHOENIX_DEPT_RULES:
        if any(kw in name_upper for kw in keywords):
            return label
    return f"other_{uuid.uuid4()}"  # unrecognised → singleton


def _split_phoenix_cluster(orgs: pd.DataFrame) -> pd.DataFrame:
    """
    Split the City of Phoenix cluster (EIN 86-6000256) into sub-clusters by
    department keyword.  All rows from the same department share a new composite_id.
    """
    orgs = orgs.copy()

    phoenix_mask = orgs["ein"] == CITY_OF_PHOENIX_EIN
    n = phoenix_mask.sum()
    if n == 0:
        logger.info("  No City of Phoenix rows found — skipping")
        return orgs

    logger.info(f"  Splitting {n:,} City of Phoenix rows by department ...")

    dept_to_cid: dict[str, str] = {}
    new_cids = []
    for name in orgs.loc[phoenix_mask, "name_long"]:
        label = _phoenix_dept_label(name)
        if label not in dept_to_cid:
            dept_to_cid[label] = str(uuid.uuid4())
        new_cids.append(dept_to_cid[label])

    orgs.loc[phoenix_mask, "composite_id"] = new_cids

    for label, cid in dept_to_cid.items():
        count = (orgs["composite_id"] == cid).sum()
        logger.info(f"    {label}: {count:,} rows")

    return orgs


# ── Step 3: force-merge known same-org EIN groups ─────────────────────────────

# Each frozenset is a group of EINs that belong to a single real-world org.
# Causes: reincorporation (new EIN), one-digit typos, or government depts with
# multiple EINs.  Step 1 splits these apart; this step puts them back together.
_EIN_MERGE_GROUPS: list[frozenset[str]] = [
    # EIN typos — clearly same org
    frozenset({"52-1127259", "59-1127259"}),        # American Federation of Police & Concerned Citizens
    # 27-3295358 / 27-3296358 (The 3000 Club) already land in one cluster — no merge needed.

    # Reincorporated / renamed nonprofits
    frozenset({"20-1683944", "22-2512874"}),        # CT State Police Academy Alumni Association
    frozenset({"22-2488219", "46-2457099"}),        # Torrington Police Activities/Athletic League
    frozenset({"58-1661440", "87-3284101"}),        # Palo Alto Police Foundation
    # 51-0198509 is a Tides Foundation fiscal sponsorship EIN shared across APTP,
    # Sean Monterrosa Project, and Tides itself — cannot safely merge on it.
    frozenset({"23-7375550", "92-0088033"}),        # Alaska Peace Officers Association
    frozenset({"81-0841163", "82-0472093"}),        # Ada County Sheriff Employees Association
    frozenset({"54-1865566", "84-1899588"}),        # Major County Sheriffs of America
    # 31-1593896 / 94-3200061 (San Mateo PAL) already land in one cluster — no merge needed.
    frozenset({"62-1283048", "82-3570045"}),        # Community Police Relations Foundation
    frozenset({"04-2691338", "45-5638555"}),        # Carlisle Police Association
    frozenset({"47-4875823", "47-4895748", "65-0813782"}),  # North Miami Beach Police Athletic League

    # Government departments with multiple EINs
    # 88-0133451 / 88-6000318 (Washoe County Sheriff) already land in one cluster — no merge needed.
    # 20-1790610 also appears on Lowndes County SO and USPCA Foundation — EIN collision, skip.
    frozenset({"59-6000509", "59-6000515"}),        # Bay County Sheriffs Office
    frozenset({"59-6000708", "59-6000713"}),        # Leon County Sheriffs Office
    frozenset({"30-6002710", "31-6000056"}),        # Springfield Police Department/Division
    # 86-0806196 also appears on Concho Volunteer Fire and Copper Canyon Fire — EIN collision, skip.

    # Singletons that share an EIN with a multi-org cluster — same org, split by
    # the pipeline (e.g. filer vs. recipient rows landed in different clusters).
    frozenset({"23-7179241"}),                      # One Hundred Club of San Mateo County
    frozenset({"75-1666060"}),                      # Amarillo Crime Stoppers
    frozenset({"56-1677858"}),                      # Pitt Greenville Crime Stoppers Program
    frozenset({"22-3140048"}),                      # Cape May County Association of Police Chiefs
    frozenset({"30-0056848"}),                      # Detroit Public Safety Foundation
    frozenset({"36-4929668"}),                      # Minneapolis Police Foundation
    frozenset({"88-0687510"}),                      # 5th Police District Advisory Council
    frozenset({"84-2908035"}),                      # Griffith Blue Heart Nonprofit
    frozenset({"45-5016850"}),                      # Sheriffs and You Foundation
    frozenset({"47-6006423"}),                      # City of York Police Department
    # 13-5596811 (Police Athletic League NY) already lands in one cluster — no merge needed.
    frozenset({"27-0926740"}),                      # Colorado Springs / Police Foundation of Colorado Springs
    frozenset({"23-1073193"}),                      # Marietta Police Athletic League
    frozenset({"95-3498487"}),                      # Orange County Sheriffs Advisory Council + OC Peace Officers Memorial
    frozenset({"42-1554287"}),                      # Corpus Christi Police Athletic Association/League
    frozenset({"23-7585560"}),                      # FOP Lodge / Hendricks County FOP Lodge 132
    frozenset({"41-2250114"}),                      # District of Columbia Police Foundation
    frozenset({"31-1439914"}),                      # FOP Charitable Foundation / FOP Legal Plan
    frozenset({"20-0740342"}),                      # Police Benevolent Association Charity Fund / Palm Beach County PBA
]


def _force_merge_ein_groups(orgs: pd.DataFrame) -> pd.DataFrame:
    """
    For each EIN group in _EIN_MERGE_GROUPS, assign all rows a single composite_id.
    Uses the lexicographically first existing composite_id among the group's rows
    so no new UUIDs are created.
    """
    orgs = orgs.copy()
    n_merges = 0
    for ein_group in _EIN_MERGE_GROUPS:
        mask = orgs["ein"].isin(ein_group)
        if not mask.any():
            continue
        cids = orgs.loc[mask, "composite_id"].dropna().unique()
        if len(cids) <= 1:
            continue  # already one cluster (or no rows)
        canonical = sorted(cids)[0]
        orgs.loc[mask, "composite_id"] = canonical
        n_merges += 1
        names = orgs.loc[mask, "name_long"].dropna().unique()[:2]
        logger.info(f"  Merged {len(cids)} clusters → {canonical[:8]}… ({', '.join(names)})")
    logger.info(f"  {n_merges} EIN groups force-merged")
    return orgs


# ── Main ───────────────────────────────────────────────────────────────────────

def manual_corrections(
    orgs_in: Path  = ORGS_IN,
    orgs_out: Path = ORGS_OUT,
) -> None:
    orgs = pd.read_parquet(orgs_in)
    n_before = orgs["composite_id"].nunique()
    logger.info(f"Loaded {len(orgs):,} orgs in {n_before:,} clusters")

    logger.info("Step 1: Splitting multi-EIN clusters ...")
    orgs = _split_multi_ein_clusters(orgs)
    logger.info(f"  → {orgs['composite_id'].nunique():,} clusters")

    logger.info("Step 2: Splitting City of Phoenix government cluster ...")
    orgs = _split_phoenix_cluster(orgs)
    logger.info(f"  → {orgs['composite_id'].nunique():,} clusters")

    logger.info("Step 3: Force-merging known same-org EIN groups ...")
    orgs = _force_merge_ein_groups(orgs)
    n_after = orgs["composite_id"].nunique()
    logger.info(f"  → {n_after:,} clusters")

    logger.info(f"Net cluster change: {n_before:,} → {n_after:,} ({n_after - n_before:+,})")

    logger.info("Other changes")

    orgs.loc[orgs.ein == '76-0485830', 'composite_id'] = 'f3ec08a0-53f9-4ab0-85cb-f329d3bc803d'
    orgs.loc[orgs.ein == '81-5090586', 'composite_id'] = '11b518f0-5f0d-4175-b156-615262c875fd'
    orgs.loc[orgs.ein == '13-2711338', 'composite_id'] = '71446e1c-d032-4c4f-b989-e5c3808c9f5e'
    orgs.loc[orgs.ein == '81-3899442', 'composite_id'] = '52673bd3-51c6-47ea-95ec-40465c47bc24'
    orgs.loc[(all_orgs.name.str.contains("LOS ANGELES COUNTY SHERIFF DEP")), 'composite_id'] = '3e42396d-a6bd-4e57-9ead-6d0f94b91f8b'
    orgs.loc[orgs.ein == '91-1962947', 'composite_id'] = 'db3e2c97-643b-420f-a265-2ce8f73ac4c'
    orgs.loc[orgs.ein == '33-0363138', 'composite_id'] = 'e6c12ec0-bfab-477d-8ffb-e26e0ddf8119'
    orgs.loc[orgs.ein == '76-0455030', 'composite_id'] = '0c51acd6-8639-4d8b-b21a-8e6a023faebc' 
    orgs.loc[orgs.ein == '23-3009913', 'composite_id'] = 'ad8f5dd4-1f51-4002-97ca-7ba59c9698e4'
    orgs.loc[orgs.ein == '82-2417033', 'composite_id'] = 'e84ec57c-87ab-4892-a486-08d0c5b542c9'
    orgs.loc[orgs.ein == '13-5596811', 'composite_id'] = 'a51fb67e-6d3a-4128-a73a-0e65bba246ed'
    orgs.loc[orgs.ein == '13-6400434', 'composite_id'] = '630955a4-ac83-4ee1-9445-05764a554d66'
    orgs.loc[orgs.name_long == 'NEW YORK POLICE DEPARTMENT FOUNDATION', 'composite_id'] = '71446e1c-d032-4c4f-b989-e5c3808c9f5e'
    orgs.loc[orgs.ein == '90-1022249', 'composite_id'] = '2dbcb1e8-d80a-4ca5-aa46-acfc531c0b3e'
    orgs.loc[orgs.ein == '20-0235341', 'composite_id'] = '198fb1bf-4bbd-4e03-8f1e-26db30a37590'
    orgs.loc[orgs.ein == '61-1639641', 'composite_id'] = 'bc7bfa83-654a-4bd9-9f54-bcb9bbc0af3c'
    orgs.loc[orgs.ein == '44-6000197', 'composite_id'] = '49106769-e15b-44f7-8b24-7bc16223961e'
    orgs.loc[orgs.ein == '20-1683944', 'composite_id'] = '6d8716d8-736c-47fd-b519-fe61f71f7798'
    orgs.loc[orgs.ein == '59-1127259', 'composite_id'] = '7deff16a-1d76-4c57-b2f0-f30ae6894bed'
    orgs.loc[orgs.ein == '59-1127259', 'composite_id'] = '7deff16a-1d76-4c57-b2f0-f30ae6894bed'
    orgs.loc[orgs.name_long == 'CHICAGO POLICE DEPARTMENT', 'composite_id'] = '0113e41f-db66-4dbc-9034-8b11abe9cebd'
    orgs.loc[orgs.ein == '82-1902020', 'composite_id'] = '6249c030-7999-423d-87b6-275aa007e008'
    orgs.loc[orgs.ein == '46-2975046', 'composite_id'] = 'e4117a15-f7e5-4591-86be-31e33ede0f58'
    orgs.loc[(orgs.name_long == "ANTIOCH POLICE DEPARTMENT"), 'composite_id'] = '1c06008e-3b7c-481e-bbfd-171d6eb61b25'
    orgs.loc[orgs.ein == '59-6000793', 'composite_id'] = '0fe7df3e-20e3-47e9-8b8d-898ee361e080'
    orgs.loc[orgs.ein == '52-6002033', 'composite_id'] = '924ac949-d825-40c5-bff9-5012e31db220'
    orgs.loc[orgs.ein == '62-1725360', 'composite_id'] = '30fc56ec-4ed1-4e70-9d08-2de912244333'
    orgs.loc[orgs.ein == '65-0219961', 'composite_id'] = '92ef4616-605c-4d63-aeb3-f2010fa83766'
    orgs.loc[orgs.ein == '63-6001261', 'composite_id'] = 'fc1e6ec6-c026-4e42-b1c8-68e241877258'
    orgs.loc[orgs.ein == '68-0609065', 'composite_id'] = '5f7567a6-bc64-4652-9f3f-69af6663d671'
    orgs.loc[orgs.ein == '64-0777692', 'composite_id'] = '474d179a-37cf-4d96-a3cb-223b7bd26253'
    orgs.loc[orgs.ein == '65-0400164', 'composite_id'] = '490e6b03-7dc8-42ab-a7df-1ac5199a3821'
    orgs.loc[orgs.ein == '61-6375186', 'composite_id'] = 'e751b582-faaa-4e9c-95b1-9da3c88f05ff'
    orgs.loc[orgs.ein == '68-0459342', 'composite_id'] = '20d061d8-81c6-4594-a175-8e51e688b013'
    orgs.loc[orgs.ein == '68-0355961', 'composite_id'] = '0c7877ec-2312-4f01-8e6a-c96444773821'
    orgs.loc[orgs.ein == '68-0310851', 'composite_id'] = '9647567a-b249-435c-9f05-18c0f0dd9dde'
    orgs.loc[orgs.ein == '68-0293129', 'composite_id'] = 'ddeff1bc-46bb-4566-b575-045f6fe34fc9'
    orgs.loc[orgs.ein == '62-1142561', 'composite_id'] = '023526c7-21f5-4837-a002-e0a99844adaf'
    orgs.loc[orgs.ein == '68-0242276', 'composite_id'] = '5f75ec0a-6ba1-4309-88fc-073bc4242ccc'
    orgs.loc[orgs.ein == '65-0813782', 'composite_id'] = 'dab57909-75cb-48fd-92af-e82947948c7a'
    orgs.loc[orgs.ein == '72-0423621', 'composite_id'] = '743b255a-5c29-4385-90cd-a17f87530c34'
    orgs.loc[orgs.ein == '74-6065414', 'composite_id'] = '1d828c72-6e15-4ef7-9964-fb58382fe7ed'
    orgs.loc[orgs.ein == '75-6000568', 'composite_id'] = 'd2711ef8-48e2-4910-8ed8-24cfffddb2d3'
    orgs.loc[orgs.ein == '77-0048388', 'composite_id'] = '001f86f7-61bb-4ae1-9bbb-80a5775a2567'
    orgs.loc[orgs.ein == '77-0273721', 'composite_id'] = '4e94a5b9-2764-44e8-bef3-5dd291ebb675'
    orgs.loc[orgs.ein == '72-0636846', 'composite_id'] = 'ab092851-a32a-4faa-99a8-b7f2250f0336'
    orgs.loc[orgs.ein == '73-6005109', 'composite_id'] = '16125a47-78d6-4a9c-9956-80fc765298ea'
    orgs.loc[orgs.ein == '74-0896297', 'composite_id'] = 'c16f84ab-81ef-450a-b8d3-6725a8c06220'
    orgs.loc[orgs.ein == '74-2652689', 'composite_id'] = 'f2f8d489-a69b-4a9d-965a-14e5f60665d5'
    orgs.loc[orgs.ein == '74-2751548', 'composite_id'] = '32562116-5b41-453f-8aa4-95199042d631'
    orgs.loc[orgs.ein == '74-6000531', 'composite_id'] = '8874756a-8337-4877-9609-8fa1e318291b'
    orgs.loc[orgs.ein == '54-1182145', 'composite_id'] = '67d65e10-9666-4479-9389-6465dc7988ef'
    orgs.loc[orgs.ein == '54-1383928', 'composite_id'] = 'e9e9bc4b-64e7-4a47-93bc-fe504f7dd039'
    orgs.loc[orgs.ein == '54-1865566', 'composite_id'] = '7af1f06d-ae99-48be-a200-9c0b0c45321e'
    orgs.loc[orgs.ein == '54-2062181', 'composite_id'] = '1de85de8-3f7e-4b2c-9ace-b8366f382083'
    orgs.loc[orgs.ein == '54-6048597', 'composite_id'] = '9358c359-71b9-4167-9979-f6c18aeb91ce'
    orgs.loc[orgs.ein == '55-6151925', 'composite_id'] = '6c24deed-5984-4012-ae53-0f84ef590a41'
    orgs.loc[orgs.ein == '56-2158345', 'composite_id'] = 'a4402385-75a0-43b9-bddb-8ffc5e494f3b'
    orgs.loc[orgs.ein == '56-2618866', 'composite_id'] = '7ee0dacd-dca9-4a55-9437-5fd370a4253c'
    orgs.loc[orgs.ein == '51-0175740', 'composite_id'] = '30a651c3-7f75-4af4-b77c-ea49390a082a'
    orgs.loc[orgs.ein == '51-0481709', 'composite_id'] = '7b9f0aeb-177e-4162-8fa8-6b54ec0e59c9'
    orgs.loc[orgs.ein == '52-0906599', 'composite_id'] = 'f6eebdd3-29ed-4394-8ce5-3f4eada97bbd'
    orgs.loc[orgs.ein == '52-1127259', 'composite_id'] = '7deff16a-1d76-4c57-b2f0-f30ae6894bed'
    orgs.loc[orgs.ein == '52-1139564', 'composite_id'] = '99cc62b7-94f2-4e59-94e9-ceba273dac78'
    orgs.loc[orgs.ein == '57-0403293', 'composite_id'] = '6a665980-0d79-42f7-94c3-aeeefff80753'
    orgs.loc[orgs.ein == '59-3308040', 'composite_id'] = '6b8affa9-f3c6-4217-9ff4-1893d31f63d3'
    orgs.loc[orgs.ein == '59-3395571', 'composite_id'] = '69cd2a16-4e01-4174-8a83-3cfe3414c1ac'
    orgs.loc[orgs.ein == '59-3486687', 'composite_id'] = 'e39aae27-afd2-4bac-b771-5dda5eb752b6'
    orgs.loc[orgs.ein == '59-3526441', 'composite_id'] = '69cd2a16-4e01-4174-8a83-3cfe3414c1ac'
    orgs.loc[orgs.ein == '59-3526441', 'composite_id'] = '69cd2a16-4e01-4174-8a83-3cfe3414c1ac'
















    











































    INTERIM_ORGS_DIR.mkdir(parents=True, exist_ok=True)
    orgs.to_parquet(orgs_out, index=False)
    logger.success(f"Wrote {len(orgs):,} orgs → {orgs_out}")


if __name__ == "__main__":
    manual_corrections()
