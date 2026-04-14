import re
import string
from urllib.parse import urlparse, ParseResult

import pandas as pd


# ── EIN cleaning ──────────────────────────────────────────────────────────────

def clean_ein(ein: pd.Series) -> pd.Series:
    EIN_LEN = 10
    ein = ein.str.strip()
    bad_eins_mask = ein.str.contains('.0', regex=False).fillna(False)
    bad_eins = ein.loc[bad_eins_mask]
    ein.loc[bad_eins_mask] = bad_eins.str.replace('.0', '', regex=False).astype(str)
    bad_eins_mask = ~ein.str.contains('-').fillna(True) & (ein.str.len() == EIN_LEN)
    assert ~bad_eins_mask.any(), "None to fix in this case."
    bad_eins_mask = ~ein.str.contains('-').fillna(True) & (ein.str.len() > EIN_LEN)
    assert ~bad_eins_mask.any(), "None to fix in this case."
    bad_eins_mask = ~ein.str.contains('-').fillna(True) & (ein.str.len() < EIN_LEN)
    bad_eins = ein.loc[bad_eins_mask]
    ein.loc[bad_eins_mask] = bad_eins.str[0:2] + "-" + bad_eins.str[2:]
    # Nullify anything that doesn't look like a valid EIN (e.g. bare '-', '00-0000000')
    valid = ein.str.match(r'^\d{2}-\d{7}$', na=False)
    return ein.where(valid, other=pd.NA)


def clean_recipient_ein(donation_orgs, filer_orgs, recipient_col='ein'):
    filer_eins = filer_orgs.drop_duplicates('xml_document_id').set_index('xml_document_id')['ein']
    filer_eins = donation_orgs['xml_document_id'].map(filer_eins)
    incorrect_ein_mask = (donation_orgs[recipient_col].str.replace('-', '') == filer_eins.str.replace('-', ''))
    eins = donation_orgs[recipient_col].mask(incorrect_ein_mask)
    return eins


# ── String cleaning ────────────────────────────────────────────────────────────

def strip_punctuation(col: pd.Series, colname: str) -> pd.Series:
    """Convert some punctuation to whitespace, others to empty strings."""
    if colname in ('street', 'address'):
        # Preserve dashes and slashes in street names for geocoding.
        to_white = '+;:,'
        to_empty = string.punctuation.replace('-', '').replace('/', '')
    else:
        to_white = '+;:/-,'
        to_empty = string.punctuation
    return (
        col.str.translate(str.maketrans(to_white, ' ' * len(to_white)))
           .str.translate(str.maketrans('', '', to_empty))
    )


def clean_string_col(col: pd.Series, name: str) -> pd.Series:
    col = col.fillna('')
    if name == 'name':
        # Handle C/O and K-9 separately to avoid side-effecting abbreviation expansion.
        care_of = col.str.contains(r'\bC/O\b', case=False, regex=True)
        canine  = col.str.contains(r'\bK-9\b', case=False, regex=True)
        col = col.pipe(strip_punctuation, colname=name)
        col = col.mask(care_of, col.str.replace(r'\bC O\b', ' C/O ', case=False, regex=True))
        col = col.mask(canine,  col.str.replace(r'\bK 9\b', ' K9 ',  case=False, regex=True))
    else:
        col = col.pipe(strip_punctuation, colname=name)
    result = col.str.strip().str.upper().str.replace(r'\s+', ' ', regex=True)
    if name == 'street':
        # Normalise all variants of "P.O." to "PO":
        # strip_punctuation turns "P.O." → "P O"; also catch "P 0" (zero) and "P0".
        result = result.str.replace(r'\bP ?[O0]\b', 'PO', regex=True)
        # Remove "C/O" (care-of) — strip_punctuation preserves "/" in street fields.
        result = (
            result
            .str.replace(r'\bC/O\b', '', regex=True)
            .str.replace(r'\s+', ' ', regex=True)
            .str.strip()
        )
    return result.replace('', pd.NA)


# ── Zip code cleaning ──────────────────────────────────────────────────────────

def clean_zipcode(zips: pd.Series) -> pd.Series:
    """Clean US zip codes; returns 5-digit strings, NaN for unrecognised.

    ZIP+4 codes (e.g. '12345-6789') are truncated to the 5-digit base zip.
    """
    zips = zips.fillna('').astype(str).str.replace('.0', '', regex=False)

    # Take only the base (pre-dash) portion — drops plus4 from dashed ZIP+4s
    zip5 = zips.str.split('-').str[0]

    # Discard codes that are too short or 6 digits (foreign postal codes)
    zip5 = zip5.mask(zip5.str.len() < 5, '')
    zip5 = zip5.mask(zip5.str.len() == 6, '')

    # Undashed 9-digit: take first 5
    zip5 = zip5.mask(zip5.str.len() == 9, zip5.str[:5])

    # Discard anything non-numeric
    zip5 = zip5.mask(~zip5.str.isnumeric() & (zip5 != ''), '')

    return zip5.mask(zip5 == '', other=pd.NA)


# ── Website cleaning ───────────────────────────────────────────────────────────

def clean_website_url(url: str) -> str:
    url_obj: ParseResult = urlparse(url.lower())
    return (url_obj.netloc + url_obj.path).replace('www.', '')


# ── Name generation ────────────────────────────────────────────────────────────

class NameGenerator:
    """Replace abbreviations and common OCR misspellings using a lookup table."""

    def __init__(self, abrvs_df: pd.DataFrame) -> None:
        self.abrvs = dict(zip(abrvs_df['abbreviation'], abrvs_df['long_form']))
        self.orc_pattern = r'\b({})\b'.format(
            '|'.join(sorted(re.escape(k) for k in self.abrvs))
        )

    def replace_common_orc_misspellings(self, name: str) -> str:
        return re.sub(
            self.orc_pattern,
            lambda m: self.abrvs.get(m.group(0), m.group(0)),
            name,
            flags=re.IGNORECASE,
        )


class LongFormNameGenerator(NameGenerator):
    """Expand state/county abbreviations in org names to their full forms."""

    def __init__(
        self,
        abrvs_df: pd.DataFrame,
        county_fips: pd.DataFrame,
        state_df: pd.DataFrame,
    ) -> None:
        super().__init__(abrvs_df)

        # States where abbreviation is only expanded for in-state orgs
        instate_and_nas = ['MD', 'MS', 'SC', 'TN', 'VA', 'AL', 'MA', 'MI', 'NC', 'NH', 'AK', 'AR', 'ID']
        instate         = ['CO', 'IN', 'LA', 'OR', 'DE', 'HI', 'MT', 'ME', 'NE', 'PR', 'GU', 'VI', 'SD']

        state_df = state_df.copy()
        state_df['STRATEGY'] = 'ALL'
        state_df.loc[state_df['ABBREVIATION'].isin(instate),         'STRATEGY'] = 'INSTATE'
        state_df.loc[state_df['ABBREVIATION'].isin(instate_and_nas), 'STRATEGY'] = 'INSTATE_AND_NAS'
        self.state_df = state_df

        counties_by_state: dict[str, list] = {}
        for state in county_fips['STATE'].unique():
            counties_by_state[state] = (
                county_fips[county_fips['STATE'] == state]['COUNTYNAME']
                .str.upper().str.replace(' COUNTY', '', regex=False).tolist()
            )
        counties_by_state['ALL'] = (
            county_fips['COUNTYNAME'].str.upper().str.replace(' COUNTY', '', regex=False).unique().tolist()
        )
        self.counties_by_state = counties_by_state

    def _has_county_name(self, row: pd.Series) -> bool:
        state = row['state']
        name  = str(row['name'])
        if state == 'CO':
            return False
        if pd.isna(state):
            state = 'ALL'
        return any(county in name for county in self.counties_by_state.get(state, []))

    def create_long_form_name(self, df: pd.DataFrame) -> pd.Series:
        new_col = df['name'].apply(self.replace_common_orc_misspellings)

        for _, row in self.state_df.iterrows():
            criteria = df['name'].notna()
            if row['STRATEGY'] == 'INSTATE':
                criteria = (df['state'] == row['ABBREVIATION']).fillna(False)
            elif row['STRATEGY'] == 'INSTATE_AND_NAS':
                criteria = (
                    (df['state'] == row['ABBREVIATION']) | df['state'].isna() | (df['state'] == '')
                ).fillna(False)
            new_col = new_col.mask(
                criteria,
                new_col.where(~criteria).fillna('').str.replace(
                    rf'\b{row["ABBREVIATION"]}\b', row['NAME'], regex=True
                ).where(criteria, new_col),
            )
            new_col.loc[criteria] = new_col.loc[criteria].str.replace(
                rf'\b{row["ABBREVIATION"]}\b', row['NAME'], regex=True
            )

        has_co     = df['name'].str.contains(r'\bCO\b', regex=True)
        not_in_co  = df['state'] != 'CO'
        has_county = df.apply(self._has_county_name, axis=1)
        new_col.loc[has_co & has_county & not_in_co] = (
            new_col[has_co & has_county & not_in_co].str.replace(r'\bCO\b', 'COUNTY', regex=True)
        )

        in_ca        = df['state'] == 'CA'
        city_not_la  = ~df['city'].str.contains(r'\bLA\b', regex=True)
        new_col.loc[in_ca & city_not_la] = new_col[in_ca & city_not_la].str.replace(r'\bLA\b', 'LOS ANGELES', regex=True)
        new_col.loc[in_ca] = new_col[in_ca].str.replace(r'\bSD\b', 'SAN DIEGO', regex=True)

        in_new_england = df['state'].isin(['CT', 'ME', 'MA', 'NH', 'RI', 'VT'])
        new_col.loc[in_new_england] = new_col[in_new_england].str.replace(r'\bNE\b', 'NEW ENGLAND', regex=True)

        in_fl = df['state'] == 'FL'
        new_col.loc[in_fl] = new_col[in_fl].str.replace(r'\bJAX\b', 'JACKSONVILLE', regex=True)

        return new_col.str.replace(r'\bINC\b', '', regex=True).str.strip()
