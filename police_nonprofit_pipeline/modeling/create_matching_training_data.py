import pandas as pd
import numpy as np
from police_nonprofit_pipeline.config import INTERIM_PAIRS_DIR, EXTERNAL_DATA_DIR


def _get_org_description(row, suffix):

    name_col = f'name_long_{suffix}'
    city_col = f'city_{suffix}'
    state_col = f'state_full_{suffix}'
    org_description = row[name_col]

    if pd.notna(row[city_col]):
        org_description = org_description + ' in ' + row[city_col]
        if pd.notna(row[state_col]):
            org_description =  org_description + ', ' + row[state_col]
    else:
        if pd.notna(row[state_col]):
            org_description = ' in ' + row[state_col]

    return org_description.lower()


def create_prompts(pairs, states):
    states_dict = dict(zip(states.ABBREVIATION, states.NAME))


    pairs['state_full_x'] = pairs.state_x.map(states_dict)
    pairs['state_full_y'] = pairs.state_y.map(states_dict) 



    prompts = 'organization 1 is ' + \
        pairs.apply(lambda x : _get_org_description(x, 'x'), axis=1) +\
        '. organization 2 is ' +\
        pairs.apply(lambda x : _get_org_description(x, 'y'), axis=1) +\
        '. are these the same organization?'
    
    return prompts


if __name__ == '__main__':
    pairs_labeled = pd.read_parquet(
        INTERIM_PAIRS_DIR / 'labeled_pairs_old.parquet', 
        columns=[
            'xml_document_id_x', 
            'xml_document_id_y', 
            'raw_record_type_x', 
            'raw_record_type_y',
            'name_long_x',
            'name_long_y',
            'city_x',
            'city_y',
            'state_x',
            'state_y',
            'true_match'
        ]
    )

    states = pd.read_csv(EXTERNAL_DATA_DIR / 'state_abbreviations.csv')

    pairs_labeled['prompt'] = create_prompts(pairs_labeled, states)
    pairs_labeled['label'] = np.where(pairs_labeled.true_match == 1, 'yes', 'no')

    pairs_labeled[['prompt', 'label']].to_csv(INTERIM_PAIRS_DIR / 'matching_prompts_labeled.csv')


