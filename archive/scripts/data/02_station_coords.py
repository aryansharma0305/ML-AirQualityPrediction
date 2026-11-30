"""Attach latitude/longitude to the Kaggle CPCB stations.

stations.csv from Kaggle has no coordinates, but ERA5 and FIRMS alignment need them.
Source: data.gov.in "Real time Air Quality Index from various locations" (CPCB, MoEFCC),
which lists every live CAAQMS station with lat/lon. Station names are matched after
normalisation; unmatched stations are written out for manual fill-in.

Output: dataset/metadata/stations_with_coords.csv
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "dataset" / "raw"
OUT = ROOT / "dataset" / "metadata"
OUT.mkdir(parents=True, exist_ok=True)

# Public sample key published on data.gov.in (rate-limited); override with env DATAGOV_KEY.
import os
KEY = os.environ.get("DATAGOV_KEY", "579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b")
URL = "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"


def fetch_live_stations() -> pd.DataFrame:
    cache = RAW / "station_coords_datagov" / "datagov_aqi_stations.csv"
    if cache.exists():
        return pd.read_csv(cache)
    rows, offset = [], 0
    while True:
        for attempt in range(6):
            r = requests.get(URL, params={"api-key": KEY, "format": "json", "limit": 10, "offset": offset},
                             headers={"User-Agent": "curl/8.5.0"}, timeout=120)
            if r.ok:
                break
            time.sleep(15 * (attempt + 1))
        r.raise_for_status()
        recs = r.json().get("records", [])
        if not recs:
            break
        rows += recs
        offset += len(recs)
        print(f"  fetched {offset} records", file=sys.stderr)
        time.sleep(2)  # sample key: 10 records/call, rate-limited
    df = pd.DataFrame(rows)[["state", "city", "station", "latitude", "longitude"]].drop_duplicates("station")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def norm(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\s*-\s*[a-z]+\s*$", "", s)  # drop trailing agency e.g. " - DPCC"
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def main():
    kag = pd.read_csv(RAW / "cpcb_kaggle" / "stations.csv", encoding="utf-8-sig")
    from archive.scripts.data.qc import raw_csv
    used = pd.read_csv(raw_csv(RAW / "cpcb_kaggle" / "station_hour.csv"), usecols=["StationId"]).StationId.unique()
    kag = kag[kag.StationId.isin(used)].copy()

    live = fetch_live_stations()
    live["key"] = live.station.map(norm)
    lookup = dict(zip(live.key, zip(live.station, live.latitude, live.longitude)))

    out = []
    for _, r in kag.iterrows():
        k = norm(r.StationName)
        match, how = lookup.get(k), "exact"
        if match is None:
            # No fuzzy matching: every fuzzy candidate we tried was a *different* station
            # (e.g. Kacheripady -> Kariavattom, 200 km away). Unmatched stations get
            # Nominatim-geocoded coordinates via dataset/metadata/station_coord_overrides.csv.
            how = "unmatched"
        out.append({**r.to_dict(),
                    "matched_name": match[0] if match else None,
                    "latitude": float(match[1]) if match else None,
                    "longitude": float(match[2]) if match else None,
                    "match_method": how})
    res = pd.DataFrame(out)

    # Fallback: city centroid (Open-Meteo geocoder, GeoNames-based) for stations no longer in the live feed.
    for city in res.loc[res.latitude.isna(), "City"].unique():
        g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": city, "count": 10, "country_code": "IN"}, timeout=60).json()
        hit = (g.get("results") or [None])[0]
        if hit:
            m = res.latitude.isna() & (res.City == city)
            res.loc[m, ["latitude", "longitude", "match_method"]] = [hit["latitude"], hit["longitude"], "city_centroid"]
        time.sleep(1)

    # Manual overrides (StationId,latitude,longitude,note) take precedence if the file exists.
    ov = ROOT / "dataset" / "metadata" / "station_coord_overrides.csv"
    if ov.exists():
        o = pd.read_csv(ov).set_index("StationId")
        m = res.StationId.isin(o.index)
        res.loc[m, "latitude"] = res.loc[m, "StationId"].map(o.latitude)
        res.loc[m, "longitude"] = res.loc[m, "StationId"].map(o.longitude)
        res.loc[m, "match_method"] = "manual"

    res.to_csv(OUT / "stations_with_coords.csv", index=False)
    print(res.match_method.value_counts().to_string())
    print(res[res.match_method != "exact"][["StationId", "StationName", "City", "matched_name"]].to_string())


if __name__ == "__main__":
    main()
