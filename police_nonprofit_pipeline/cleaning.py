import pandas as pd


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
    return ein


def clean_recipient_ein(donation_orgs, filer_orgs, recipient_col='ein'):
    filer_eins = filer_orgs.drop_duplicates('xml_document_id').set_index('xml_document_id')['ein']
    filer_eins = donation_orgs['xml_document_id'].map(filer_eins)
    incorrect_ein_mask = (donation_orgs[recipient_col].str.replace('-', '') == filer_eins.str.replace('-', ''))
    eins = donation_orgs[recipient_col].mask(incorrect_ein_mask)
    return eins
