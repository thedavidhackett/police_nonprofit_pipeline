import pandas as pd
import numpy as np

# The logic for representing a composite follows these principles:
#
# ## Selecting Name
# - Most frequent filer name
# - Most recent filer name
# - Most frequent recipient name
# - Most recent recipient name
# 
# ## Selecting EIN
# - Most frequent filer ein
# - Most recent filer ein
# - Recipient EIN if more than 4 and no alternatives
# 
# ## Selecting Address
# - Most frequent filer address (excluding non-valid addresses)
# - Most recent filer address (exluding non-valid addresses)
# - Most frequent recipient address (excluding non-valid addresses)
# - Most recent recipient address (excluding non-valid addresses)
# - Most recent non-valid address
# 
# ## Select Website
# - Most frequent filer website
# - Most recent filer website
# 
# ## Select Formation Year
# - Most frequent filer formation year
# - Oldest formation year
# 

def render_composites(orgs, filers, donors, addresses):
    """
    Constructs a human-readable "string representation" of a group of composited orgs.

    NOTE: This function is based on notebook 8.9-create-composite-records
          but that notebook has a bug that assigns the 'name' column to other columns.
          For reproducibility sake, we will leave 8.9's code as is.
    """
    filers = filers.assign(
        fiscal_year_start = pd.to_datetime(
            filers['fiscal_year_start'], errors='coerce', format='mixed'
        )
    )

    donors = donors.merge(filers.loc[:, ['xml_document_id', 'fiscal_year_start']],
                           on='xml_document_id', how='left').set_index('id')

    addresses['valid_address'] = addresses.score > 0

    orgs = orgs.set_index('id')
    filers = filers.set_index('id')

    orgs = orgs.join(pd.concat([donors.drop(columns=['xml_document_id']),
                                 filers.drop(columns=['xml_document_id'])]))
    
    # Construct better human-readable for police-related composites
    consider_pd_share = orgs.groupby('composite_id').consider_pd.mean()
    composites_needing_renaming = consider_pd_share[consider_pd_share == 1].index.tolist()
    mask = orgs.composite_id.isin(composites_needing_renaming)
    orgs.loc[mask, 'name_long'] = orgs.loc[mask, 'name_long'] + ' ' + 'POLICE'
    orgs.loc[mask, 'consider_pd'] = 0

    orgs = orgs.merge(addresses.loc[:,['id', 'valid_address']].rename(columns={'id': 'address_id'}),
                       how='left', on='address_id')

    comp_groups = orgs.groupby('composite_id')

    composite_names = comp_groups.apply(select_name)
    composite_eins = comp_groups.apply(select_ein)
    composite_addresses = comp_groups.apply(select_address)
    composite_websites = comp_groups.apply(select_website)
    composite_formation_year = comp_groups.apply(select_formation_year)
    composite_df = pd.DataFrame(
        {
            'name': composite_names, 
            'ein': composite_eins, 
            'address_id': composite_addresses, 
            'website': composite_websites, 
            'formation_year': composite_formation_year
        }
    )
    composite_df.index.rename('id', inplace=True)

    return composite_df


def get_filers(rows):
    return rows[rows.raw_record_type == 'FILER']

def get_mode_or_most_recent(rows, col):
    mode = rows[col].mode()
    if len(mode) == 1:
        return mode.values[0]
    elif len(mode) == 0:
        return np.nan

    modal_rows = rows.loc[rows[col].isin(mode)]
    if modal_rows.fiscal_year_start.isna().all():
        # Can't define most recent. Just take first value.
        return mode.values[0]
    else:
        # Take most recent (first most recent in case of ties).
        idx = modal_rows.fiscal_year_start.idxmax()
        return rows.loc[idx, col]

def select_name(rows):
    candidates = rows.loc[(rows.consider_pd != 1)&rows.name_long.notna()]
    filers = get_filers(candidates)
    if len(filers) > 0:
        return get_mode_or_most_recent(filers, 'name_long')

    if len(candidates) > 0:
        return get_mode_or_most_recent(candidates, 'name_long')

    return np.nan

def select_ein(rows):
    candidates = rows[rows.ein.notna()]

    filers = get_filers(candidates)
    if len(filers) > 0:
        return get_mode_or_most_recent(filers, 'ein')

    unique_eins = candidates.ein.unique().tolist()
    if len(candidates) > 4 & len(unique_eins) == 1:
        return unique_eins[0]

    return np.nan

def select_address(rows):
    candidates = rows.loc[rows.valid_address.fillna(False)]
    filers = get_filers(candidates)
    if len(filers) > 0:
        return get_mode_or_most_recent(filers, 'address_id')

    if len(candidates) > 0:
        return get_mode_or_most_recent(candidates, 'address_id')

    return get_mode_or_most_recent(rows, 'address_id')

def select_website(rows):
    candidates = rows.loc[rows.website.notna()]
    filers = get_filers(candidates)

    if len(filers) > 0:
        return get_mode_or_most_recent(filers, 'website')

    return np.nan

def select_formation_year(rows):
    candidates = rows.loc[rows.formation_year.notna()]
    filers = get_filers(candidates)
    if len(filers) > 0:
        mode = filers.formation_year.mode()
        if len(mode) == 1:
            return mode.values[0]

        return filers.formation_year.min()

