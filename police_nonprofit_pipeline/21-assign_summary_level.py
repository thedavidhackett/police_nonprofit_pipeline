
import pandas as pd
import geopandas as gpd
from police_nonprofit_pipeline.config import INTERIM_DATA_DIR, EXTERNAL_DATA_DIR, DATA_DIR


def assign_summary_levels():
    composites = pd.read_parquet(INTERIM_DATA_DIR / 'composites/composites_v5.parquet').reset_index()

    new_addresses = pd.read_parquet(
        INTERIM_DATA_DIR / 'addresses/addresses_v3.parquet',
        columns=['city', 'state', 'county_id', 'city_id', 'address_id']
    )

    old_addresses = pd.read_parquet(
        DATA_DIR / 'foundations_old/addresses.parquet',
        columns=['city', 'state', 'county_id', 'city_id', 'id']
    ).rename(columns={'id': 'address_id'})

    counties = pd.read_parquet(
        DATA_DIR / 'foundations_old/counties.parquet',
        columns = ['NAME', 'id']
    ).rename(columns={
        'id': 'county_id',
        'NAME': 'county_name'
    })

    cities = pd.read_parquet(
        DATA_DIR / 'foundations_old/cities.parquet', 
        columns=['id', 'NAME_LONG']
    ).rename(
        columns = {
            'id': 'city_id',
            'NAME_LONG': 'geocoded_city'
        }
    )

    state_abrvs = pd.read_csv(EXTERNAL_DATA_DIR / 'state_abbreviations.csv')

    addresses = pd.concat([new_addresses, old_addresses])

    df = composites[
        composites.category_label.isin(
            ['Police Nonprofit', 'Police Department']
        )
    ].merge(
        addresses, 
        how='left'
    ).merge(
        counties, 
        how='left'
    ).merge(
        cities,
        how='left'
    )


    state_abrvs_dict = dict(zip(state_abrvs.ABBREVIATION, state_abrvs.NAME))
    df['full_state'] = df.state.map(state_abrvs_dict)

    police_nonprofit = df.category_label == 'Police Nonprofit'
    police_department = df.category_label == 'Police Department'
    county_in_name = df.name.str.contains("COUNTY")
    sheriff_in_name = df.name.str.contains("SHERIFF")
    parish_in_name = df.name.str.contains('PARISH')
    state_in_name = df.name.str.contains("STATE")
    troopers_in_name = df.name.str.contains('TROOPERS')
    us_national_in_name = df.name.str.contains(r'\bUS\b|UNITED STATES|\bNATIONAL', regex=True)
    full_state_name_in_name = df.apply(lambda x :x.full_state in x['name'] if pd.notna(x.full_state) else False, axis=1)
    city_name_in_name = df.apply(lambda x : x.city in x['name'] if pd.notna(x.city) else False, axis=1)
    geocoded_city_name_in_name = df.apply(lambda x : x.geocoded_city in x['name'] if pd.notna(x.geocoded_city) else False, axis=1)
    new_york_in_name = df.name.str.contains("NEW YORK")
    state_names = r'|'.join(map(lambda x : fr'\b{x}\b', state_abrvs_dict.values()))
    contains_a_state_name = df.name.str.contains(state_names, regex=True)
    county_name_in_name = df.apply(lambda x : x.county_name.upper() in x['name'] if pd.notna(x.county_name) else False, axis=1)
    police_dept_in_name = df.name.str.contains('POLICE DEPARTMENT')
    direction_states = ['NORTH CAROLINA', 'SOUTH CAROLINA', 'WEST VIRGINIA', 'SOUTH DAKOTA', 'NORTH DAKOTA']
    has_state_with_direction = df.name.str.contains(fr'{"|".join(direction_states)}', regex=True)
    directions = [
        'NORTHERN',
        'WESTERN',
        'EASTERN',
        'SOUTHERN',
        'NORTHEAST',
        'NORTHWEST',
        'SOUTHEAST',
        'SOUTHWEST',
        'CENTRAL'
    ]
    direction_names = r'|'.join(map(lambda x : fr'\b{x}\b', directions))
    has_direction = df.name.str.contains(direction_names, regex=True)


    df.loc[police_nonprofit&county_in_name, "sum_level"] = 'county'
    df.loc[police_department&(county_in_name|sheriff_in_name), 'sum_level'] = 'county'
    df.loc[parish_in_name, 'sum_level'] = 'county'
    df.loc[us_national_in_name, 'sum_level'] = 'national'
    df.loc[state_in_name&df.sum_level.isna(), 'sum_level'] = 'state'
    df.loc[troopers_in_name&df.sum_level.isna(), 'sum_level'] = 'state' 
    df.loc[df.sum_level.isna()&sheriff_in_name&full_state_name_in_name, 'sum_level'] = 'state'
    df.loc[df.sum_level.isna()&sheriff_in_name&contains_a_state_name, 'sum_level'] = 'state'
    df.loc[sheriff_in_name&df.sum_level.isna(), 'sum_level'] = 'county'
    df.loc[df.sum_level.isna()&(city_name_in_name|geocoded_city_name_in_name)&~new_york_in_name, 'sum_level'] = 'city'
    df.loc[df.sum_level.isna()&county_name_in_name&~new_york_in_name&~contains_a_state_name, 'sum_level'] = 'county'
    df.loc[df.sum_level.isna()&police_dept_in_name, 'sum_level'] = 'city'
    df.loc[df.sum_level.isna()&df.name.str.contains(r'CENTRAL TEXAS|CENTRAL INDIANA', regex=True), 'sum_level'] = 'city'
    df.loc[df.sum_level.isna()&has_direction&~has_state_with_direction, 'sum_level'] = 'regional'
    df.loc[df.sum_level.isna()&df.name.str.contains('CITY|TOWN|MUNICIPAL|VILLE|VILLAGE'), 'sum_level'] = 'city'
    df.loc[df.sum_level.isna()&df.name.str.contains("NYPD|KCPD"), 'sum_level'] = 'city'
    df.loc[df.sum_level.isna()&df.name.str.contains("VALLEY"), 'sum_level'] = 'regional'

    abbrv_directions = [
        "EAST",
        "NORTH",
        "WEST",
        "SOUTH",
        "MID",
    ]

    abbrv_direction_names = r'|'.join(map(lambda x : fr'\b{x}\b', abbrv_directions))
    has_abbrv_direction = df.name.str.contains(abbrv_direction_names, regex=True)
    df.loc[df.sum_level.isna()&contains_a_state_name&~new_york_in_name&~has_abbrv_direction&~df.name.str.contains('HOWELL|FAIRFIELD'), 'sum_level'] = 'state'
    df.loc[df.sum_level.isna()&has_abbrv_direction&df.name.str.contains('DAKOTA|CAROLINA|VIRGINIA'), 'sum_level'] = 'state'
    df.loc[df.sum_level.isna()&df.name.str.contains('METRO'), 'sum_level'] = 'city'

    df.loc[df.sum_level.isna(), 'sum_level'] = 'other_or_unknown'

    composites.merge(
        df.loc[:, ['id', 'sum_level']],
        how='left'
    ).to_parquet(INTERIM_DATA_DIR / 'composites/composites_v6.parquet')

if __name__ == '__main__':
    assign_summary_levels()


