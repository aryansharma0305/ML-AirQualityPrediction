"""Download the primary CPCB dataset (Kaggle) and NASA FIRMS VIIRS active fires for India.

- Kaggle "Air Quality Data in India (2015-2020)" by rohanrao, version 12, via kagglehub
  (public dataset; worked without credentials, otherwise put kaggle.json in ~/.kaggle/).
- FIRMS VIIRS S-NPP 375 m yearly country files (public, no login):
  https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/<year>/viirs-snpp_<year>_India.csv

Outputs: dataset/raw/cpcb_kaggle/*.csv, dataset/raw/firms_viirs/viirs-snpp_<year>_India.csv
"""
import shutil
from pathlib import Path

import kagglehub
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "dataset" / "raw"


def kaggle():
    dst = RAW / "cpcb_kaggle"
    dst.mkdir(parents=True, exist_ok=True)
    src = Path(kagglehub.dataset_download("rohanrao/air-quality-data-in-india/versions/12"))
    for f in src.glob("*.csv"):
        shutil.copy2(f, dst / f.name)
        print("copied", f.name)


def firms(years=range(2015, 2021)):
    dst = RAW / "firms_viirs"
    dst.mkdir(parents=True, exist_ok=True)
    for y in years:
        out = dst / f"viirs-snpp_{y}_India.csv"
        if out.exists():
            continue
        url = f"https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_India.csv"
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(out, "wb") as fh:
                shutil.copyfileobj(r.raw, fh)
        print("downloaded", out.name)


if __name__ == "__main__":
    kaggle()
    firms()
