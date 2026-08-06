import pandas as pd
from police_nonprofit_pipeline.propublica import query
from tqdm import tqdm
from police_nonprofit_pipeline.config import INTERIM_DATA_DIR, EXTERNAL_DATA_DIR
PROPUBLICA_JSON_FOLDER = EXTERNAL_DATA_DIR / 'propublica' 


def get_propublica_info():
    composites = pd.read_parquet(INTERIM_DATA_DIR / 'composites/composites_v6.parquet')

    eins_to_query = composites.ein.dropna().unique()

    # Hit propublica API
    ein_jsons = {}
    for ein in tqdm(eins_to_query):
        ein_jsons[ein] = query(ein, PROPUBLICA_JSON_FOLDER)

    org_info = []
    for idx, org in ein_jsons.items():
        if 'organization' in org:
            info = org['organization']
            info['ein'] = idx
            org_info.append(info)

    org_info = pd.DataFrame.from_records(org_info)

    org_cols = [
        'ein', 
        'ntee_code', 
        'exemption_number',
        'subsection_code',
        'affiliation_code',
        'classification_codes',
        'foundation_code', 
        'activity_codes', 
        'organization_code', 
        'ruling_date'
        ] 

    composites.merge(
        org_info[org_cols].drop_duplicates(),
        how='left'
    ).to_parquet(INTERIM_DATA_DIR / 'composites/composites_v7.parquet', index=False)

if __name__ == '__main__':
    get_propublica_info()


