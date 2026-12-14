"""Download a dated snapshot of the Y Combinator company directory.

The directory is published as one JSON file by the yc-oss project
(https://github.com/yc-oss/api), built from YC's public startup directory.
It changes every day, so we save a copy with the download date in the
file name. All notebooks read that saved copy, so results do not change
between runs.

Usage, from the repository root:
    python src/get_data.py
"""

from datetime import date
from pathlib import Path

import requests

SOURCE_URL = "https://raw.githubusercontent.com/yc-oss/api/main/companies/all.json"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download_snapshot(url=SOURCE_URL, out_dir=RAW_DIR):
    """Save the directory JSON as data/raw/yc_companies_<today>.json and return the path."""
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"yc_companies_{date.today().isoformat()}.json"
    out_path.write_bytes(response.content)
    return out_path


if __name__ == "__main__":
    path = download_snapshot()
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
