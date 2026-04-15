import pandas as pd
from police_nonprofit_pipeline.config import INTERIM_PAIRS_DIR


pairs = pd.read_parquet(INTERIM_PAIRS_DIR / 'eligible_pairs.parquet')
pairs_labeled = pd.read_parquet(
    INTERIM_PAIRS_DIR / 'labeled_pairs_old.parquet', 
    columns=[
        'xml_document_id_x', 
        'xml_document_id_y', 
        'raw_record_type_x', 
        'raw_record_type_y',
        'name_long_x',
        'name_long_y',
        'true_match'
    ]
)


pairs_labeled.xml_document_id_x = pairs_labeled.xml_document_id_x.astype(str)
pairs_labeled.xml_document_id_y = pairs_labeled.xml_document_id_y.astype(str)

merged = pairs.merge(pairs_labeled, how='left')

needed_cols = ['name_long_x', 'city_x', 'state_x', 'name_long_y', 'city_y', 'state_y', 'true_match']

merged.loc[merged.true_match.notna(), needed_cols].to_csv(INTERIM_PAIRS_DIR / 'old_training_data.csv', index=False)

merged.loc[merged.true_match.isna(), needed_cols].sample(5000, random_state=4152026).to_csv(INTERIM_PAIRS_DIR / 'new_training_data.csv', index=False)


