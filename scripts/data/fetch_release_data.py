"""Download the large data files that live in the GitHub Release (not in git) and verify them.

The repo itself contains the code, the gzipped raw data, the metadata and the 250k-row samples.
The full tables (>100 MB, GitHub's per-file limit) are attached to the release tagged `data-v1`.
dataset/metadata/release_assets.csv lists each file, where it goes, its size and its SHA-256.

Usage (repo root):
  .venv/bin/python scripts/data/fetch_release_data.py            # all assets
  .venv/bin/python scripts/data/fetch_release_data.py ffill      # only names containing "ffill"
For a private repo, set GITHUB_TOKEN to a token with read access first.

Maintainer side (after rebuilding the tables): `--write-manifest` recomputes release_assets.csv.
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "dataset" / "metadata" / "release_assets.csv"
TAG = "data-v1"
ASSETS = {  # asset name -> folder it belongs in
    "station_hour_features_ffill.parquet": "dataset/processed",
    "station_hour_features_profile.parquet": "dataset/processed",
    "station_hour_features_none.parquet": "dataset/processed",
    "station_hour_features_complete.parquet": "dataset/processed",
    "station_day_features.csv": "dataset/processed",
    "station_hour_clean.parquet": "dataset/interim",
    "era5_cell_day.parquet": "dataset/interim",
    "firms_station_day.parquet": "dataset/interim",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_slug() -> str:
    url = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    slug = url.removesuffix(".git").split("github.com")[-1].lstrip(":/")
    if not slug:
        sys.exit("could not read the GitHub repo from `git remote get-url origin`")
    return slug


def write_manifest():
    rows = []
    for name, folder in ASSETS.items():
        p = ROOT / folder / name
        rows.append({"asset": name, "folder": folder, "bytes": p.stat().st_size, "sha256": sha256(p)})
        print(f"{name:45s} {p.stat().st_size / 1e6:8.1f} MB")
    pd.DataFrame(rows).to_csv(MANIFEST, index=False)
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


def fetch(pattern: str | None):
    man = pd.read_csv(MANIFEST)
    if pattern:
        man = man[man.asset.str.contains(pattern)]
    base = f"https://github.com/{repo_slug()}/releases/download/{TAG}"
    headers = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"} if os.environ.get("GITHUB_TOKEN") else {}
    for r in man.itertuples():
        dest = ROOT / r.folder / r.asset
        if dest.exists() and dest.stat().st_size == r.bytes and sha256(dest) == r.sha256:
            print(f"ok (already present)  {r.asset}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        print(f"downloading {r.asset} ({r.bytes / 1e6:.0f} MB) ...", flush=True)
        with requests.get(f"{base}/{r.asset}", headers=headers, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)
        if sha256(tmp) != r.sha256:
            tmp.unlink()
            sys.exit(f"checksum mismatch for {r.asset}; download removed")
        tmp.replace(dest)
        print(f"ok  {r.asset}")


if __name__ == "__main__":
    if "--write-manifest" in sys.argv:
        write_manifest()
    else:
        fetch(next((a for a in sys.argv[1:] if not a.startswith("-")), None))
