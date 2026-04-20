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
    orgs.loc[orgs.name_long.str.contains("LOS ANGELES COUNTY SHERIFF DEP", na=False), 'composite_id'] = '3e42396d-a6bd-4e57-9ead-6d0f94b91f8b'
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
    orgs.loc[orgs.ein == '02-0459302', 'composite_id'] = 'f0f72049-73b9-4de1-889c-235bd9f3d836'
    orgs.loc[orgs.ein == '03-0419743', 'composite_id'] = 'a9503ea2-06a9-4f8c-8944-41257d86769f'
    orgs.loc[orgs.ein == '03-0509931', 'composite_id'] = 'a58fcf84-64be-47f7-9216-ca6bc9749f7e'
    orgs.loc[orgs.ein == '04-2374190', 'composite_id'] = '329ee46f-25f6-4fbd-9532-d6ff03fd79be'
    orgs.loc[orgs.ein == '04-2595447', 'composite_id'] = '2b40fd3b-370d-4cbe-a8f2-05e2771f42e9'
    orgs.loc[orgs.ein == '04-2691338', 'composite_id'] = '74c386fa-e7be-4721-bce8-08e85afeb5d8'
    orgs.loc[orgs.ein == '04-2790704', 'composite_id'] = 'bc757a0a-4dd0-4917-ac74-6ce0535f955f'
    orgs.loc[orgs.ein == '04-3469677', 'composite_id'] = '356f1a12-c4f2-4722-adb4-15164ea66525'
    orgs.loc[orgs.ein == '05-0487100', 'composite_id'] = '008d91d9-60eb-4127-95bb-92a78f3c36a2'
    orgs.loc[orgs.ein == '05-0583011', 'composite_id'] = 'df230879-610f-4db2-a3dc-d8c025c96e8d'
    orgs.loc[orgs.ein == '05-6000522', 'composite_id'] = '77c8bf1c-b3e6-4ac6-b13b-596b79a5ba22'
    orgs.loc[orgs.ein == '06-1661424', 'composite_id'] = '0f72bded-783b-4653-a326-dbdae66c2740'
    orgs.loc[orgs.ein == '06-6001900', 'composite_id'] = '65c72d5d-f66e-4731-8fc4-5480c662d16a'
    orgs.loc[orgs.ein == '06-6001999', 'composite_id'] = '97b271b5-2f02-4d8a-9219-b301b3015f3f'
    orgs.loc[orgs.ein == '06-6068607', 'composite_id'] = 'c488b986-de75-4aa4-8068-e1969db3a926'
    orgs.loc[orgs.ein == '06-6069059', 'composite_id'] = '0a13c03c-8cc2-4fa3-b8c4-645387effa31'
    orgs.loc[orgs.ein == '11-3207926', 'composite_id'] = 'b857eba3-6447-4b6d-8474-d3fb658d6630'
    orgs.loc[orgs.ein == '11-3831019', 'composite_id'] = 'fceab4ea-06e2-4180-b1d2-7ad51a15c440'
    orgs.loc[orgs.ein == '11-6110951', 'composite_id'] = '8cb2778c-9011-4f68-9eb6-bfbef7af22f7'
    orgs.loc[orgs.ein == '13-1818723', 'composite_id'] = '1aa0932f-8d6f-41f1-98a2-9d340627bb96'
    orgs.loc[orgs.ein == '13-2954537', 'composite_id'] = 'f95036eb-1e21-4c74-a5be-f8f1e4e775d8'
    orgs.loc[orgs.ein == '13-2977629', 'composite_id'] = 'e25526ad-2d09-4280-8a1b-95f200453a3f'
    orgs.loc[orgs.ein == '13-3120746', 'composite_id'] = 'd23417bd-bdd4-4b05-8279-cb67ef34c5dc'
    orgs.loc[orgs.ein == '13-3185696', 'composite_id'] = 'bf902ff1-79ac-4a6e-b297-528cbf7d78bd'
    orgs.loc[orgs.ein == '13-3188574', 'composite_id'] = 'a158d083-7331-4a90-b0d1-e5ef9a955dc7'
    orgs.loc[orgs.ein == '13-3262876', 'composite_id'] = '872b43b3-f73f-40f1-b175-65671a144e33'
    orgs.loc[orgs.ein == '13-3665501', 'composite_id'] = 'bfeb544b-997d-4725-8b7b-48a90f5dd5a9'
    orgs.loc[orgs.ein == '13-3969389', 'composite_id'] = '954016da-7966-4875-8a0f-b6805a5b2ad7'
    orgs.loc[orgs.ein == '13-4036498', 'composite_id'] = '0a51ed75-18a8-4068-a7f9-972c49d7324e'
    orgs.loc[orgs.ein == '13-4261116', 'composite_id'] = '4d20b443-cbc1-4594-a2f3-64298fcc5089'
    orgs.loc[orgs.ein == '13-5562324', 'composite_id'] = 'b6f9b8d6-7306-429c-a1d0-11a8c252516d'
    orgs.loc[orgs.ein == '13-5626345', 'composite_id'] = '69bc2d68-4be0-4045-9bad-7eeb9556c8ef'
    orgs.loc[orgs.ein == '16-1515987', 'composite_id'] = 'a81cba5a-7c58-4712-8fd1-7481089f8a2e'
    orgs.loc[orgs.ein == '20-1110274', 'composite_id'] = '1d828c72-6e15-4ef7-9964-fb58382fe7ed'
    orgs.loc[orgs.ein == '20-1281813', 'composite_id'] = 'add7c186-4291-4754-94e5-8db5cf8833e0'
    orgs.loc[orgs.ein == '20-1977299', 'composite_id'] = '269d33cb-8a70-4ce6-93a6-92d0507a7abe'
    orgs.loc[orgs.ein == '20-2297979', 'composite_id'] = '9e9951d7-24fc-43af-993c-f0a085939db5'
    orgs.loc[orgs.ein == '20-3318879', 'composite_id'] = 'cd9630ef-7565-422f-8710-20b150d2d9cc'
    orgs.loc[orgs.ein == '20-3980687', 'composite_id'] = '80032fed-d3da-4a0d-976f-a1dc9c4e15cc'
    orgs.loc[orgs.ein == '20-5122966', 'composite_id'] = 'b1a63a8f-a288-4967-b010-85f3a74638e4'
    orgs.loc[orgs.ein == '20-5305449', 'composite_id'] = 'e152463f-691a-4311-99fe-642488d5bdb8'
    orgs.loc[orgs.ein == '20-5495808', 'composite_id'] = 'be6a0849-3807-483a-9778-2e83c33512c1'
    orgs.loc[orgs.ein == '20-5599045', 'composite_id'] = '1edc466f-ea6e-4dd3-b25b-45bf01b58c4b'
    orgs.loc[orgs.ein == '20-8219397', 'composite_id'] = 'b261d8a1-13bc-45ed-a12d-d982fcba1002'
    orgs.loc[orgs.ein == '20-8788385', 'composite_id'] = '24c3e2bd-4a0c-411f-b1b8-47234dc38106'
    orgs.loc[orgs.ein == '22-2488219', 'composite_id'] = '4e2b325f-40b5-4d31-90ce-a51770dbe838'
    orgs.loc[orgs.ein == '22-2512874', 'composite_id'] = '0d80027f-9497-4f8e-995d-3ab5574176f9'
    orgs.loc[orgs.ein == '22-3054392', 'composite_id'] = '040e5554-2af5-4e9e-bef6-51c36c54a1a4'
    orgs.loc[orgs.ein == '22-3084639', 'composite_id'] = '329ee46f-25f6-4fbd-9532-d6ff03fd79be'
    orgs.loc[orgs.ein == '22-3128393', 'composite_id'] = 'a51fb67e-6d3a-4128-a73a-0e65bba246ed'
    orgs.loc[orgs.ein == '22-3138571', 'composite_id'] = 'a8d3396c-543b-4191-8bf0-992922b96818'
    orgs.loc[orgs.ein == '22-3188823', 'composite_id'] = '9fd710b6-ed0a-441e-a835-51d948e8f6ae'
    orgs.loc[orgs.ein == '22-3283269', 'composite_id'] = '040e5554-2af5-4e9e-bef6-51c36c54a1a4'
    orgs.loc[orgs.ein == '22-3298616', 'composite_id'] = '9ff277ff-b6ed-4f66-b181-f1b95d0be001'
    orgs.loc[orgs.ein == '23-1073193', 'composite_id'] = 'e5c95b28-92fb-4be6-b278-f5a0d351183e'
    orgs.loc[orgs.ein == '23-1507837', 'composite_id'] = 'e68ddd06-5ece-49f7-ab95-54ae238dc7d8'
    orgs.loc[orgs.ein == '23-2093134', 'composite_id'] = 'e68ddd06-5ece-49f7-ab95-54ae238dc7d8'
    orgs.loc[orgs.ein == '23-2745202', 'composite_id'] = '7ea599b5-c98f-416b-999f-d33aca227a84'
    orgs.loc[orgs.ein == '23-6245803', 'composite_id'] = '8553ab02-a982-42ee-b5f3-b0a014f7936a'
    orgs.loc[orgs.ein == '23-7005940', 'composite_id'] = '03c9a8a7-c70a-4804-be8d-be53fb4e9fdf'
    orgs.loc[orgs.ein == '23-7025013', 'composite_id'] = 'c9f06c3d-1fe4-4cca-96f8-b23f1bb5eaf7'
    orgs.loc[orgs.ein == '23-7106953', 'composite_id'] = 'cb0e97c7-b967-4dc7-a75e-f10bdbac303f'
    orgs.loc[orgs.ein == '23-7143599', 'composite_id'] = '50644d6a-92f8-4848-ad8c-249491fe51d5'
    orgs.loc[orgs.ein == '23-7164399', 'composite_id'] = '706d6ec1-ae48-4424-9296-bb91deee8ec8'
    orgs.loc[orgs.ein == '23-7270505', 'composite_id'] = 'd76e77e1-0ff3-4aeb-ad4f-309c492ac54a'
    orgs.loc[orgs.ein == '23-7296962', 'composite_id'] = '683cfa83-2b7d-4bf1-a1ed-189eed4dcd86'
    orgs.loc[orgs.ein == '23-7335353', 'composite_id'] = '5ef68994-d7f8-4868-9e36-19ee972199e5'
    orgs.loc[orgs.ein == '23-7375550', 'composite_id'] = 'c115b0fb-8751-4c60-a976-2857763aed01'
    orgs.loc[orgs.ein == '23-7585963', 'composite_id'] = '6b5117be-55a9-4354-b508-548b7ed4c8d3'
    orgs.loc[orgs.ein == '24-6001546', 'composite_id'] = 'cbfc31b6-6284-4238-bcba-abd755b5bc32'
    orgs.loc[orgs.ein == '25-1433604', 'composite_id'] = '66bca6d5-cc8e-47d1-870c-11d500144d11'
    orgs.loc[orgs.ein == '26-0639425', 'composite_id'] = '6db80ffe-9e32-4043-9848-6a3117deca6e'
    orgs.loc[orgs.ein == '26-0750402', 'composite_id'] = '6b343870-dadb-4b5e-b463-fbe418029b1e'
    orgs.loc[orgs.ein == '26-1184406', 'composite_id'] = 'c2facf97-bba0-4a01-a81f-3c8b0874e5c9'
    orgs.loc[orgs.ein == '26-3499345', 'composite_id'] = 'e348c2c3-fd50-48b0-a04a-9a84c4eb02c6'
    orgs.loc[orgs.ein == '26-3704742', 'composite_id'] = '507fc856-3b95-4159-b460-841c6a165a67'
    orgs.loc[orgs.ein == '26-4326267', 'composite_id'] = '9d78137c-2f0f-44db-b545-7c1159e9a148'
    orgs.loc[orgs.ein == '27-0292787', 'composite_id'] = 'c1793af3-1d86-46c3-9a1a-1f5fc98b064b'
    orgs.loc[orgs.ein == '27-0326382', 'composite_id'] = 'ac86ebd7-64ab-467e-aea2-17321cd55eed'
    orgs.loc[orgs.ein == '27-0872182', 'composite_id'] = '623e0aa0-8402-4d84-ab6a-837363f51be0'
    orgs.loc[orgs.ein == '27-1389973', 'composite_id'] = '7a31db67-c3f9-42d0-9249-73a9548f165b'
    orgs.loc[orgs.ein == '27-2202978', 'composite_id'] = 'ae81b726-1996-4503-99e6-253784ffd623'
    orgs.loc[orgs.ein == '27-2412812', 'composite_id'] = '3c68c339-1161-410e-8632-1d5f29bc73de'
    orgs.loc[orgs.ein == '27-2615023', 'composite_id'] = '221384d9-8696-4f12-a7e2-9385e5353dba'
    orgs.loc[orgs.ein == '27-3659405', 'composite_id'] = 'e22422fe-f24d-41de-860d-c698ab866693'
    orgs.loc[orgs.ein == '27-4116873', 'composite_id'] = 'd652a104-3e5e-427f-a929-086ed551147a'
    orgs.loc[orgs.ein == '30-0056848', 'composite_id'] = 'b8354a14-8d61-4523-8403-ed793dbf5e06'
    orgs.loc[orgs.ein == '31-1044298', 'composite_id'] = 'd302db7e-b30e-4300-b941-6dbe302c00c7'
    orgs.loc[orgs.ein == '31-1226140', 'composite_id'] = '8fcabf80-7e4f-4744-8e9c-c35c8ce3c46b'
    orgs.loc[orgs.ein == '31-1231909', 'composite_id'] = 'b3f243c6-8952-49c0-905a-d3e5df7a2d6d'
    orgs.loc[orgs.ein == '31-1439914', 'composite_id'] = 'cf45697c-0947-46d1-8735-74d1a37d2059'
    orgs.loc[orgs.ein == '31-1630844', 'composite_id'] = 'a158d083-7331-4a90-b0d1-e5ef9a955dc7'
    orgs.loc[orgs.ein == '31-6000056', 'composite_id'] = '6c42fcbd-0320-4193-afe4-2ad47ac593fd'
    orgs.loc[orgs.ein == '31-6027287', 'composite_id'] = 'd302db7e-b30e-4300-b941-6dbe302c00c7'
    orgs.loc[orgs.ein == '32-0361565', 'composite_id'] = '095e9f66-ca96-45de-95e8-f493cc8b1d8f'
    orgs.loc[orgs.ein == '33-0062485', 'composite_id'] = '8aa0b356-e451-4fec-9748-010353cc11c3'
    orgs.loc[orgs.ein == '33-0785173', 'composite_id'] = 'e3c8e152-e0c1-481d-baa2-ce462f9bb192'
    orgs.loc[orgs.ein == '33-1052498', 'composite_id'] = '935d8e25-b8f7-4286-b8a6-d63a62d3bdf4'
    orgs.loc[orgs.ein == '34-6001795', 'composite_id'] = '2287dbb4-cb87-4101-a029-1a405cde59d1'
    orgs.loc[orgs.ein == '35-1150654', 'composite_id'] = '2b3882fd-c95d-4bdf-88ed-0dcee837296e'
    orgs.loc[orgs.ein == '35-1570869', 'composite_id'] = '96a2a9b4-6540-4701-8c3a-235274f41f4e'
    orgs.loc[orgs.ein == '35-1706364', 'composite_id'] = '2b3882fd-c95d-4bdf-88ed-0dcee837296e'
    orgs.loc[orgs.ein == '35-2071975', 'composite_id'] = 'f70fa0a5-9e4e-44d3-901f-d30aff4b064e'
    orgs.loc[orgs.ein == '35-2278731', 'composite_id'] = 'be41660a-9cff-424b-b5af-adac422007b1'
    orgs.loc[orgs.ein == '35-2332138', 'composite_id'] = '1d31be97-5f23-4962-8133-180028f272d4'
    orgs.loc[orgs.ein == '35-2423027', 'composite_id'] = 'ade95e6e-949b-4028-84a4-57cf9a847742'
    orgs.loc[orgs.ein == '35-6000124', 'composite_id'] = '9b48add8-8b14-4cf3-a8cd-c8690afc0452'
    orgs.loc[orgs.ein == '35-6000140', 'composite_id'] = '3dfb3331-d333-466f-956d-50171b7937d5'
    orgs.loc[orgs.ein == '35-6000945', 'composite_id'] = 'fe4b7e94-059f-446d-8938-3423e9a1b74a'
    orgs.loc[orgs.ein == '35-6001060', 'composite_id'] = 'dbde2e27-68ea-4f3c-a683-c849245167c7'
    orgs.loc[orgs.ein == '35-6029151', 'composite_id'] = '809d3913-cdef-4bdf-ba9c-08fa748676c1'
    orgs.loc[orgs.ein == '36-2484473', 'composite_id'] = '0113e41f-db66-4dbc-9034-8b11abe9cebd'
    orgs.loc[orgs.ein == '36-3789990', 'composite_id'] = '326a3dd9-ad8f-4fe4-87f9-8b0c4c50a608'
    orgs.loc[orgs.ein == '36-4177115', 'composite_id'] = '4953b9e4-4cd4-41d4-bf4b-82884b28b51e'
    orgs.loc[orgs.ein == '36-4313845', 'composite_id'] = '0b6a42a7-bd6e-45c2-8721-bb91d0e2568e'
    orgs.loc[orgs.ein == '36-4929668', 'composite_id'] = 'add7c186-4291-4754-94e5-8db5cf8833e0'
    orgs.loc[orgs.ein == '36-6006548', 'composite_id'] = 'a929d1a6-36be-4c83-9c43-ca5f75c389c2'
    orgs.loc[orgs.ein == '36-6088568', 'composite_id'] = '653ff38a-b749-47a9-b5dc-ab53af0c93a8'
    orgs.loc[orgs.ein == '38-3245831', 'composite_id'] = '659fb9b8-aa80-494f-bd98-d66e2d8a9471'
    orgs.loc[orgs.ein == '38-6004851', 'composite_id'] = '917ac33b-7282-40f4-8480-7d949dfa6af2'
    orgs.loc[orgs.ein == '41-1791700', 'composite_id'] = '1176d558-bc36-4c5f-8c73-bb5dadd0ea5d'
    orgs.loc[orgs.ein == '41-2250114', 'composite_id'] = 'b673637e-be6b-4580-b04a-32f37a8c551b'
    orgs.loc[orgs.ein == '42-1554287', 'composite_id'] = '1c672178-0579-44f4-ae84-b8652acf63cf'
    orgs.loc[orgs.ein == '42-1748215', 'composite_id'] = '577faa99-b73d-455c-85b1-9974a876405b'
    orgs.loc[orgs.ein == '42-6004571', 'composite_id'] = 'bacb162f-df23-4eda-963b-7af8c7973826'
    orgs.loc[orgs.ein == '43-1595274', 'composite_id'] = '3a7bc9e0-68d1-40a8-b9bb-f9f1fc456309'
    orgs.loc[orgs.ein == '43-1965846', 'composite_id'] = 'd0fcb1dd-c602-46c8-992b-081c237ca53a'
    orgs.loc[orgs.ein == '43-6032561', 'composite_id'] = '863251a5-f69b-4a30-b5f4-b65489aa763d'
    orgs.loc[orgs.ein == '44-0540176', 'composite_id'] = '84283e69-08a3-478c-878f-34b45cfaec30'
    orgs.loc[orgs.ein == '45-2295055', 'composite_id'] = '5e1ab583-2df0-4ac4-a2a3-b9e24a2e2e27'
    orgs.loc[orgs.ein == '45-2780795', 'composite_id'] = '27eef5b3-be3a-4fa1-9298-3e97c5dbad1c'
    orgs.loc[orgs.ein == '45-3813436', 'composite_id'] = 'ef38ea76-e4a3-45fa-8282-376ccba3f475'
    orgs.loc[orgs.ein == '45-3860271', 'composite_id'] = 'ef38ea76-e4a3-45fa-8282-376ccba3f475'
    orgs.loc[orgs.ein == '45-4193021', 'composite_id'] = 'e634a6b1-27f5-4d12-92ba-69337cfe2c88'
    orgs.loc[orgs.ein == '45-5501690', 'composite_id'] = '8fc20edb-bae2-4093-b284-455dc6822439'
    orgs.loc[orgs.ein == '46-0538027', 'composite_id'] = '430e7e11-c4c1-4509-b197-7315d55e5998'
    orgs.loc[orgs.ein == '46-0679479', 'composite_id'] = 'd5343021-66de-48e5-8c29-95a762ca2530'
    orgs.loc[orgs.ein == '46-2161880', 'composite_id'] = '58f2b550-e2f0-45d6-949a-b0ff0849c3ae'
    orgs.loc[orgs.ein == '46-2287604', 'composite_id'] = '55e08b71-e8b4-473a-9694-3993b222a3a1'
    orgs.loc[orgs.ein == '46-2457099', 'composite_id'] = '4e2b325f-40b5-4d31-90ce-a51770dbe838'
    orgs.loc[orgs.ein == '46-2970120', 'composite_id'] = '4e2aeb22-41c8-4125-b2dd-64795bc96c51'
    orgs.loc[orgs.ein == '46-3322480', 'composite_id'] = '729cdd7c-dfb2-4a20-84ae-4d2e69240132'
    orgs.loc[orgs.ein == '46-3450708', 'composite_id'] = '5f6b1bbe-522e-49cc-9f41-5b1734f8866c'
    orgs.loc[orgs.ein == '46-3645573', 'composite_id'] = 'fa04dbd8-bc56-4b44-b824-fcce7511c8ba'
    orgs.loc[orgs.ein == '46-4255386', 'composite_id'] = '70fb27b8-d17c-4a50-8521-b0c898cb107c'
    orgs.loc[orgs.ein == '46-5583357', 'composite_id'] = 'c144d4c5-451b-4f37-9809-ad378a7ac6f8'
    orgs.loc[orgs.ein == '46-5673059', 'composite_id'] = '03c9a8a7-c70a-4804-be8d-be53fb4e9fdf'
    orgs.loc[orgs.ein == '47-0645958', 'composite_id'] = '326a3dd9-ad8f-4fe4-87f9-8b0c4c50a608'
    orgs.loc[orgs.ein == '47-0843276', 'composite_id'] = '3226603d-b3d0-44b7-a19e-9478da639d84'
    orgs.loc[orgs.ein == '47-2426458', 'composite_id'] = '577faa99-b73d-455c-85b1-9974a876405b'
    orgs.loc[orgs.ein == '47-2913955', 'composite_id'] = 'f4ffec44-c5cf-4397-a16e-7cf4b6441d71'
    orgs.loc[orgs.ein == '47-3000392', 'composite_id'] = '983ba75f-6c18-4e50-b01e-5023d02fb952'
    orgs.loc[orgs.ein == '47-3014496', 'composite_id'] = 'c7e47945-4290-477b-8d57-8cc577dad7f7'
    orgs.loc[orgs.ein == '47-3468336', 'composite_id'] = '6e4236f5-2bfd-4a77-ad7e-9f637e153625'
    orgs.loc[orgs.ein == '47-4895748', 'composite_id'] = 'dab57909-75cb-48fd-92af-e82947948c7a'
    orgs.loc[orgs.ein == '47-5088455', 'composite_id'] = '2b392636-f3fe-40f3-8ac0-ad1051f56e2b'
    orgs.loc[orgs.ein == '47-5466069', 'composite_id'] = '870b6e79-da89-43c3-b1b8-404784bc5aaf'
    orgs.loc[orgs.ein == '47-5520793', 'composite_id'] = '067e05c2-1ee9-45e1-8b9a-60ffe446e0d2'
    orgs.loc[orgs.ein == '47-6006304', 'composite_id'] = 'bd3e165d-fa24-4df7-97e1-091a20f948c2'
    orgs.loc[orgs.ein == '51-0062049', 'composite_id'] = 'ced671c4-4e3c-4939-aaef-15e0c33ee53a'
    orgs.loc[orgs.ein == '52-1183585', 'composite_id'] = 'e668ded7-f148-4458-b787-0dbbe4ba87a3'
    orgs.loc[orgs.ein == '52-1333483', 'composite_id'] = '08f00100-f101-4d49-8cb5-272fd07b3057'
    orgs.loc[orgs.ein == '52-1334352', 'composite_id'] = '5e422b96-8677-4643-8feb-76e86348daeb'
    orgs.loc[orgs.ein == '52-1354370', 'composite_id'] = '91ab7e74-0c29-4885-914a-0d1ee8d7e676'
    orgs.loc[orgs.ein == '52-1382926', 'composite_id'] = 'a65f52f0-eab1-49f1-81e7-f11bf3eba34f'
    orgs.loc[orgs.ein == '52-6001574', 'composite_id'] = '72e85bba-f3c4-407b-8a2b-42b57155a8ff'
    orgs.loc[orgs.ein == '52-6057916', 'composite_id'] = '5f6713e3-88ab-4ab6-b4f1-a4666b6a8875'
    orgs.loc[orgs.ein == '54-1642231', 'composite_id'] = '0b504b7d-f3dc-4d4b-a429-2513a76a822a'
    orgs.loc[orgs.ein == '56-6000349', 'composite_id'] = '4522a6c6-25a8-4366-9070-ab66b8b59a36'
    orgs.loc[orgs.ein == '57-1003451', 'composite_id'] = 'd47de81f-8f06-4f46-a684-777556bb4052'
    orgs.loc[orgs.ein == '58-1521475', 'composite_id'] = 'ba3b6396-1795-48bc-bc41-5f656cbad273'
    orgs.loc[orgs.ein == '58-1544781', 'composite_id'] = 'ba3b6396-1795-48bc-bc41-5f656cbad273'
    orgs.loc[orgs.ein == '58-6001498', 'composite_id'] = '44be988b-fde0-4561-8275-fff3f33ee922'
    orgs.loc[orgs.ein == '59-1453946', 'composite_id'] = '10ca8bdb-b081-4e3a-92fb-7084d25a1ffa'
    orgs.loc[orgs.ein == '59-1544689', 'composite_id'] = 'fe519f1b-a7ca-45ef-86bd-0ce47560ce16'
    orgs.loc[orgs.ein == '59-2293239', 'composite_id'] = '86f332c4-c505-4666-91b3-1873d28bc0b0'
    orgs.loc[orgs.ein == '59-3581556', 'composite_id'] = '10ca8bdb-b081-4e3a-92fb-7084d25a1ffa'
    orgs.loc[orgs.ein == '59-3814672', 'composite_id'] = '3b0142b3-7d78-4776-849d-3dc08b18779c'
    orgs.loc[orgs.ein == '59-6000325', 'composite_id'] = '10299f4b-6255-4a96-b3d9-b170a6cf8bdc'
    orgs.loc[orgs.ein == '59-6000515', 'composite_id'] = 'f6416195-df61-4ebe-8478-3c4498b57560'
    orgs.loc[orgs.ein == '59-6000665', 'composite_id'] = 'f280f944-6e3f-4184-a8db-7175b23a9b4a'
    orgs.loc[orgs.ein == '61-1498961', 'composite_id'] = 'c3a1ee91-89bb-4085-91c1-f4feee53076f'
    orgs.loc[orgs.ein == '62-0694743', 'composite_id'] = '10cdb76a-6555-4ab5-8e8b-6451fa396661'
    orgs.loc[orgs.ein == '74-3261052', 'composite_id'] = 'f5bf9877-f82d-4252-9bb3-386467a01e91'
    orgs.loc[orgs.ein == '74-6000978', 'composite_id'] = '28f6ec07-3b4c-488d-9946-3123dff02aed'
    orgs.loc[orgs.ein == '75-2337949', 'composite_id'] = '6b440a00-d906-45da-990e-5f2010d586e5'
    orgs.loc[orgs.ein == '75-2464453', 'composite_id'] = 'b9580708-853d-4588-bd16-a3e1255f5b4a'
    orgs.loc[orgs.ein == '75-2556207', 'composite_id'] = 'c0da8e14-038d-4133-a9c3-b9da8ebf9623'
    orgs.loc[orgs.ein == '76-0321848', 'composite_id'] = 'eb66451f-ca3f-4332-919d-d35a1c808e73'
    orgs.loc[orgs.ein == '77-0405821', 'composite_id'] = '34c87f32-9bf2-4eca-9150-a9e3fdaa1ad7'
    orgs.loc[orgs.ein == '77-0451403', 'composite_id'] = '47564491-cbdc-4d6f-bf7c-e8957d0cf0e9'
    orgs.loc[orgs.ein == '77-0492359', 'composite_id'] = '2060bf72-eb7f-4bd2-a979-6c49a917d521'
    orgs.loc[orgs.ein == '77-0495708', 'composite_id'] = '4d2eaf2a-8d6f-4205-8ac7-a8a988adf61f'
    orgs.loc[orgs.ein == '80-0544886', 'composite_id'] = '1f4ddd06-9fa2-4307-a9c5-d871ef68ec64'
    orgs.loc[orgs.ein == '81-0606836', 'composite_id'] = 'cfc2ba5b-c357-4870-a07d-7afc90ea8f11'
    orgs.loc[orgs.ein == '81-0841163', 'composite_id'] = '8ae07f56-6aee-441d-916f-3d6870a500d8'
    orgs.loc[orgs.ein == '81-1513695', 'composite_id'] = '01f76b47-f818-4d1e-8be4-092aca0e4273'
    orgs.loc[orgs.ein == '81-3731441', 'composite_id'] = 'b612b90e-5600-4ad6-8da9-532fc266ee48'
    orgs.loc[orgs.ein == '81-4438674', 'composite_id'] = '335fc9d3-8efb-4fbd-973d-a97dfd1cc05e'
    orgs.loc[orgs.ein == '81-5397381', 'composite_id'] = '07cd4397-d27a-4584-96b1-787d9ceb1c72'
    orgs.loc[orgs.ein == '82-0472093', 'composite_id'] = '8ae07f56-6aee-441d-916f-3d6870a500d8'
    orgs.loc[orgs.ein == '82-0611524', 'composite_id'] = '9b5afe4b-c4ae-4bb9-a3a1-38a41619e55a'
    orgs.loc[orgs.ein == '82-0918836', 'composite_id'] = 'fe519f1b-a7ca-45ef-86bd-0ce47560ce16'
    orgs.loc[orgs.ein == '82-1976074', 'composite_id'] = '8813bfd5-7c70-4d15-b71a-1ea559c111d6'
    orgs.loc[orgs.ein == '82-2242601', 'composite_id'] = '79ae60d8-472a-43b1-a872-e245cd79249e'
    orgs.loc[orgs.ein == '82-2744999', 'composite_id'] = '08f4d985-837c-433c-92b2-178e1f0321b6'
    orgs.loc[orgs.ein == '82-3570045', 'composite_id'] = 'b2c7d36a-ef77-4b7f-b7f1-c987fef010d9'
    orgs.loc[orgs.ein == '82-3863196', 'composite_id'] = 'b2138455-a224-40a1-ab48-816f3261ca04'
    orgs.loc[orgs.ein == '82-4234100', 'composite_id'] = '5314de5f-3636-4226-855d-2eb2b9594a24'
    orgs.loc[orgs.ein == '82-4255910', 'composite_id'] = '28ecb22e-cf09-441a-ba11-a5e6d99792f3'
    orgs.loc[orgs.ein == '82-5207325', 'composite_id'] = '50787cab-3cec-4f47-ac0b-adf30139ea78'
    orgs.loc[orgs.ein == '82-5334255', 'composite_id'] = '44d8fac5-6b82-4ebf-a93d-322dfe23d6bb'
    orgs.loc[orgs.ein == '83-0257548', 'composite_id'] = '474d179a-37cf-4d96-a3cb-223b7bd26253'
    orgs.loc[orgs.ein == '83-0410537', 'composite_id'] = '8f10fc2c-1242-4b4d-ac53-824829bb765a'
    orgs.loc[orgs.ein == '83-1575536', 'composite_id'] = 'd0fcb1dd-c602-46c8-992b-081c237ca53a'
    orgs.loc[orgs.ein == '83-3054768', 'composite_id'] = '68514317-7e0f-4fd5-b244-4e3157fcd89c'
    orgs.loc[orgs.ein == '83-3422322', 'composite_id'] = '3226603d-b3d0-44b7-a19e-9478da639d84'
    orgs.loc[orgs.ein == '83-3442642', 'composite_id'] = '8b7e2331-a2c4-4519-99d0-cbdad219923f'
    orgs.loc[orgs.ein == '84-0855371', 'composite_id'] = 'c2636a32-14d9-438b-9afd-2259b1f2a431'
    orgs.loc[orgs.ein == '84-1187590', 'composite_id'] = '9a3de146-556f-4fca-b79c-edfc1ea3a622'
    orgs.loc[orgs.ein == '84-1305294', 'composite_id'] = '46306b2a-0ae1-4401-96a1-21b2a90e4c2d'
    orgs.loc[orgs.ein == '84-1660426', 'composite_id'] = '31cfea23-2eef-4c31-b9e2-60f02eef8a69'
    orgs.loc[orgs.ein == '84-1899588', 'composite_id'] = '7af1f06d-ae99-48be-a200-9c0b0c45321e'
    orgs.loc[orgs.ein == '84-2208967', 'composite_id'] = '187ca0b4-57c7-4962-8c3a-0974ca0df660'
    orgs.loc[orgs.ein == '84-2236932', 'composite_id'] = 'bda58308-7556-43f5-b4bf-e6c680cb2d7f'
    orgs.loc[orgs.ein == '84-2433106', 'composite_id'] = '44be988b-fde0-4561-8275-fff3f33ee922'
    orgs.loc[orgs.ein == '84-3029659', 'composite_id'] = '706d6ec1-ae48-4424-9296-bb91deee8ec8'
    orgs.loc[orgs.ein == '84-4688867', 'composite_id'] = '583ef7bc-26fa-4439-a622-00ac40c3d1c5'
    orgs.loc[orgs.ein == '84-6000564', 'composite_id'] = '56b42e18-aeff-4415-b496-972ce072fc26'
    orgs.loc[orgs.ein == '84-6000566', 'composite_id'] = '691f57a1-7b50-48a5-b81c-6d1c1bde22fb'
    orgs.loc[orgs.ein == '84-6000779', 'composite_id'] = '28abf46b-c63a-433b-bfa8-79043977258a'
    orgs.loc[orgs.ein == '86-0330782', 'composite_id'] = '58f2b550-e2f0-45d6-949a-b0ff0849c3ae'
    orgs.loc[orgs.ein == '86-0839215', 'composite_id'] = '1c90a9da-7520-4261-be3e-005d34bacdc1'
    orgs.loc[orgs.ein == '86-1014450', 'composite_id'] = '8f22ea26-b465-4173-8a86-982d70c102c1'
    orgs.loc[orgs.ein == '86-1843438', 'composite_id'] = '0a8259fc-ae74-44a4-933c-33effd0a32e4'
    orgs.loc[orgs.ein == '86-1843539', 'composite_id'] = '0a8259fc-ae74-44a4-933c-33effd0a32e4'
    orgs.loc[orgs.ein == '86-2883695', 'composite_id'] = '83042ff7-a478-404c-93db-fb05f7631c81'
    orgs.loc[orgs.ein == '86-2948219', 'composite_id'] = '19b05308-406b-4333-bb6e-d7b9ebff78c5'
    orgs.loc[orgs.ein == '86-6000247', 'composite_id'] = 'a8dcf6ff-48a0-432b-993d-18f5f87bac48'
    orgs.loc[orgs.ein == '86-6000259', 'composite_id'] = 'f282aa21-119e-4615-a924-8eba25b9b2de'
    orgs.loc[orgs.ein == '87-0452849', 'composite_id'] = '1704c38b-4df2-4159-95a9-ae774e6d43d7'
    orgs.loc[orgs.ein == '87-0459426', 'composite_id'] = '1704c38b-4df2-4159-95a9-ae774e6d43d7'
    orgs.loc[orgs.ein == '87-2219596', 'composite_id'] = '75e6d491-aa84-449f-be3f-2076be50a938'
    orgs.loc[orgs.ein == '87-2835270', 'composite_id'] = '3ce1eb36-b101-4fea-a353-509130c0f6e2'
    orgs.loc[orgs.ein == '87-3093725', 'composite_id'] = 'b2c4767f-86a5-4f4f-9427-a5f163967e82'
    orgs.loc[orgs.ein == '88-0133451', 'composite_id'] = '6f5ea72a-dd21-4bc7-bfe8-10721e71c654'
    orgs.loc[orgs.ein == '88-0471320', 'composite_id'] = '335fb13f-938f-441a-b022-e162975825a6'
    orgs.loc[orgs.ein == '88-3315842', 'composite_id'] = 'bad4d517-5bdc-401f-aa62-4d8b31297c0c'
    orgs.loc[orgs.ein == '90-0148993', 'composite_id'] = '5e21c584-4764-4be5-9c79-654c4f409b3d'
    orgs.loc[orgs.ein == '91-1616445', 'composite_id'] = '13943454-02b2-46dc-a5ae-a79d9aa16e73'
    orgs.loc[orgs.ein == '91-2171529', 'composite_id'] = '4c710fed-f067-4874-b638-a85426fd7ac6'
    orgs.loc[orgs.ein == '91-6001127', 'composite_id'] = 'c336a61c-d3e4-492b-8d92-224081e21152'
    orgs.loc[orgs.ein == '92-0088033', 'composite_id'] = 'c115b0fb-8751-4c60-a976-2857763aed01'
    orgs.loc[orgs.ein == '92-1286943', 'composite_id'] = '3709776a-8f4c-40a2-9dfb-b6818fdb7ff6'
    orgs.loc[orgs.ein == '92-6035811', 'composite_id'] = '7f6460f7-eef5-4c94-84d3-75063e23c04a'
    orgs.loc[orgs.ein == '94-0355930', 'composite_id'] = '309e7d5c-26fe-4861-b1b4-cf4f35cd8a84'
    orgs.loc[orgs.ein == '94-2450780', 'composite_id'] = '309e7d5c-26fe-4861-b1b4-cf4f35cd8a84'
    orgs.loc[orgs.ein == '94-2826455', 'composite_id'] = '538e8c00-8e67-4c3e-8128-efbe56251572'
    orgs.loc[orgs.ein == '94-3197237', 'composite_id'] = '1abccd8d-1a46-46f0-83d7-6929eadfeb43'
    orgs.loc[orgs.ein == '94-3200061', 'composite_id'] = '1a80406a-c87e-4a33-9142-3f61b9d066c9'
    orgs.loc[orgs.ein == '94-3220436', 'composite_id'] = '9585fedd-9d1e-476d-9500-1d217d73f7c8'
    orgs.loc[orgs.ein == '94-3258924', 'composite_id'] = '8f30b157-d420-405b-a358-074f7fd19fc0'
    orgs.loc[orgs.ein == '94-3421627', 'composite_id'] = '63d434b3-1fe0-4809-968c-5bd2dab287f2'
    orgs.loc[orgs.ein == '95-3112965', 'composite_id'] = '3cac4a95-a3aa-4881-9fc6-0302660c5805'
    orgs.loc[orgs.ein == '95-3195097', 'composite_id'] = 'ba966284-6283-4596-bb11-dcddff72f229'
    orgs.loc[orgs.ein == '95-3708284', 'composite_id'] = 'f808da22-851f-4e02-8049-dd8ef07d8f9e'
    orgs.loc[orgs.ein == '95-3736952', 'composite_id'] = '53eefe95-caca-429b-b57a-97286253ad8e'
    orgs.loc[orgs.ein == '95-3755649', 'composite_id'] = '2c221ab8-09b6-4ebb-8c60-1a8950a66fe8'
    orgs.loc[orgs.ein == '95-3777596', 'composite_id'] = '492de32c-4206-454c-8569-be3b9dd2da90'
    orgs.loc[orgs.ein == '95-3778272', 'composite_id'] = '2c6e01e0-e596-45bb-b3a0-2856bd95f2d4'
    orgs.loc[orgs.ein == '95-3779314', 'composite_id'] = '0b51a1d7-e469-42d8-a8f4-1128b7b2992d'
    orgs.loc[orgs.ein == '95-4047797', 'composite_id'] = 'c0c4970b-7926-4ede-94e7-edaa73392ab8'
    orgs.loc[orgs.ein == '95-4242541', 'composite_id'] = 'a358a372-f72a-45de-bf2f-e177edf3f58c'
    orgs.loc[orgs.ein == '95-4249048', 'composite_id'] = 'e2f0b344-cea8-4330-a692-18e950864345'
    orgs.loc[orgs.ein == '95-4303734', 'composite_id'] = '3e42396d-a6bd-4e57-9ead-6d0f94b91f8b'
    orgs.loc[orgs.ein == '95-4569172', 'composite_id'] = '92ef4616-605c-4d63-aeb3-f2010fa83766'
    orgs.loc[orgs.ein == '95-4596172', 'composite_id'] = '92ef4616-605c-4d63-aeb3-f2010fa83766'
    orgs.loc[orgs.ein == '95-6000735', 'composite_id'] = '53eefe95-caca-429b-b57a-97286253ad8e'
    orgs.loc[orgs.ein == '95-6000751', 'composite_id'] = '63a212cb-4996-4dd9-a50a-4053d801d504'
    orgs.loc[orgs.ein == '95-6078706', 'composite_id'] = 'debbac82-f025-450d-9506-53b6e70aabcb'
    orgs.loc[orgs.ein == '95-6102219', 'composite_id'] = '893378cb-9a90-48b8-b4f2-8de64fbd2120'
    orgs.loc[orgs.ein == '95-6530738', 'composite_id'] = 'ae20443c-a6b8-45a7-8496-785f7482684a'
    

    INTERIM_ORGS_DIR.mkdir(parents=True, exist_ok=True)
    orgs.to_parquet(orgs_out, index=False)
    logger.success(f"Wrote {len(orgs):,} orgs → {orgs_out}")


if __name__ == "__main__":
    manual_corrections()
