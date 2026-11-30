"""Download hourly ERA5 meteorology for every station's nearest 0.25-degree grid cell.

Source: ECMWF ERA5 reanalysis (Copernicus C3S, CC BY 4.0), served through the
Open-Meteo Historical Weather API with `models=era5` (no account needed). The API
snaps each coordinate to the nearest ERA5 grid point; we do the same snapping up
front so stations sharing a cell are downloaded once.

If you get a Copernicus CDS key later, the same variables can be pulled from the CDS
dataset "reanalysis-era5-single-levels-timeseries"; the station->cell mapping is identical.

Inputs : dataset/metadata/stations_with_coords.csv
Outputs: dataset/raw/era5_openmeteo/era5_<lat>_<lon>.csv   (one file per grid cell, UTC)
         dataset/metadata/station_era5_cell.csv           (StationId -> grid cell)
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dataset" / "raw" / "era5_openmeteo"
META = ROOT / "dataset" / "metadata"
OUT.mkdir(parents=True, exist_ok=True)

START, END = "2015-01-01", "2020-07-31"
VARS = [
    "temperature_2m",          # 2t   (degC)
    "dew_point_2m",            # 2d   (degC) -> derive RH
    "surface_pressure",        # sp   (hPa)
    "precipitation",           # tp   (mm)
    "wind_speed_10m",          # from 10u/10v (m/s)
    "wind_direction_10m",      # from 10u/10v (deg, meteorological "from")
    "boundary_layer_height",   # blh  (m)
    "cloud_cover",             # tcc  (%)
    "shortwave_radiation",     # ssrd (W/m2)
]
URL = "https://archive-api.open-meteo.com/v1/archive"


def snap(x: float) -> float:
    return round(x * 4) / 4


def main():
    st = pd.read_csv(META / "stations_with_coords.csv").dropna(subset=["latitude", "longitude"])
    st["cell_lat"] = st.latitude.map(snap)
    st["cell_lon"] = st.longitude.map(snap)
    st["era5_file"] = st.apply(lambda r: f"era5_{r.cell_lat:.2f}_{r.cell_lon:.2f}.csv", axis=1)
    st[["StationId", "StationName", "City", "latitude", "longitude", "cell_lat", "cell_lon", "era5_file"]] \
        .to_csv(META / "station_era5_cell.csv", index=False)

    cells = st.drop_duplicates("era5_file")
    print(f"{len(st)} stations -> {len(cells)} unique ERA5 cells", file=sys.stderr)

    for i, r in enumerate(cells.itertuples(), 1):
        path = OUT / r.era5_file
        if path.exists() or path.with_name(path.name + ".gz").exists():
            continue
        params = {"latitude": r.cell_lat, "longitude": r.cell_lon, "start_date": START, "end_date": END,
                  "hourly": ",".join(VARS), "models": "era5", "timezone": "GMT", "wind_speed_unit": "ms"}
        for attempt in range(20):
            resp = requests.get(URL, params=params, timeout=300)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = 65 if "minute" in resp.text.lower() else 300
                print(f"  [{i}/{len(cells)}] {resp.status_code}, waiting {wait}s: {resp.text[:120]}", file=sys.stderr)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        j = resp.json()
        df = pd.DataFrame(j["hourly"]).rename(columns={"time": "datetime_utc"})
        df.insert(1, "grid_lat", j["latitude"])
        df.insert(2, "grid_lon", j["longitude"])
        df.to_csv(path, index=False)
        print(f"  [{i}/{len(cells)}] {r.era5_file}: {len(df)} rows (grid {j['latitude']},{j['longitude']})",
              file=sys.stderr)
        time.sleep(15)


if __name__ == "__main__":
    main()
