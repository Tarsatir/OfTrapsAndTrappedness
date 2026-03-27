#!/usr/bin/env python3
"""
One-time helper: fetch AROPE rates from the Eurostat JSON API and save
to data/csv/arope.csv.  Run this once to populate the bundled CSV;
after that the pipeline works fully offline.

Usage:
    python scripts/fetch_arope.py
"""

import os
import pandas as pd
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AROPE_CSV = os.path.join(BASE, "data", "csv", "arope.csv")


def fetch_arope_eurostat(year=2019):
    """Fetch AROPE (% of total population) from Eurostat JSON API."""
    url = (
        "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
        "ilc_peps01n"
        f"?format=JSON&lang=en&unit=PC&age=TOTAL&sex=T&time={year}"
    )
    print(f"Fetching AROPE data for {year} from Eurostat...")
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    geo_index = data["dimension"]["geo"]["category"]["index"]
    values = data["value"]
    geo_pos = data["id"].index("geo")
    n_dims = len(data["id"])

    arope = {}
    for geo_code, geo_idx in geo_index.items():
        flat_idx = 0
        stride = 1
        for d in range(n_dims - 1, -1, -1):
            dim_name = data["id"][d]
            dim_size = len(data["dimension"][dim_name]["category"]["index"])
            if d == geo_pos:
                flat_idx += geo_idx * stride
            stride *= dim_size
        str_idx = str(flat_idx)
        if str_idx in values:
            arope[geo_code] = values[str_idx]
    return arope


def main():
    for year in [2019, 2018, 2020]:
        try:
            arope_data = fetch_arope_eurostat(year)
            if len(arope_data) > 10:
                rows = [{"country": k, "arope": v, "year": year}
                        for k, v in sorted(arope_data.items())]
                df = pd.DataFrame(rows)
                df.to_csv(AROPE_CSV, index=False)
                print(f"Saved {len(rows)} countries for {year} → {AROPE_CSV}")
                return
        except Exception as e:
            print(f"  Failed for {year}: {e}")

    raise RuntimeError("Could not fetch AROPE from Eurostat for any year")


if __name__ == "__main__":
    main()
