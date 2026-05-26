"""
Scrape Propublica Nonprofit Explorer API for nonprofit data.
"""

import os
import requests
import json
from ratelimit import limits, sleep_and_retry

def query(ein, output_folder):
    """
    Requests JSON-formatted data about an organization.
    (The rate limits are a guess.)
    Params:
        ein - the non-hyphenated tax identification number
        output_folder - location to save downloaded data
    """
    if isinstance(ein, str):
        ein = int(ein.replace('-',''))
    else:
        ein = int(ein)
    filepath = os.path.join(output_folder, f'ein-{ein}.json')
    blacklist_file = os.path.join(output_folder, 'blacklist.csv')
    if not os.path.exists(filepath):
        resp = _api_query(ein)
        if resp.status_code == 200:
            with open(filepath, 'w') as fp:
                json.dump(resp.json(), fp)
        else:
            with open(blacklist_file, 'a') as fp:
                fp.write(f"{ein},{resp.status_code}\n")
        return resp.json()
    else:
        with open(filepath, 'r') as fp:
            return json.load(fp)

@sleep_and_retry
@limits(calls=20, period=2)
def _api_query(ein):
    url = f'https://projects.propublica.org/nonprofits/api/v2/organizations/{ein}.json'
    return requests.get(url)
        