"""Extract Munich listings from the Kaggle ImmoScout24 file (immo_data.csv).

The full file has about 268,000 rows and long free-text columns, so it is read in chunks
and only the needed columns are kept.

Usage:
    python -m src.extract_kaggle --input data/raw/immo_data.csv
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

from src import config


def _open(path: Path):
    """Accept the CSV itself or the zip Kaggle hands out."""
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path)
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        return zf.open(name)
    return path


def extract_munich(path: Path, chunksize: int = 50_000) -> pd.DataFrame:
    """Return all Munich rows (regio1 == Bayern, regio2 == München) with the kept columns."""
    header = pd.read_csv(_open(path), nrows=0).columns
    missing = {"regio1", "regio2", "baseRent", "livingSpace"} - set(header)
    if missing:
        raise ValueError(
            f"{path} does not look like immo_data.csv: missing columns {sorted(missing)}"
        )
    usecols = [c for c in config.KAGGLE_COLUMNS if c in header]

    parts = []
    for chunk in pd.read_csv(_open(path), usecols=usecols, chunksize=chunksize, low_memory=False):
        mask = (chunk["regio1"].astype(str).str.strip() == config.MUNICH_STATE) & (
            chunk["regio2"].astype(str).str.strip() == config.MUNICH_CITY
        )
        parts.append(chunk.loc[mask])
    df = pd.concat(parts, ignore_index=True)

    if df.empty:
        seen = pd.read_csv(_open(path), usecols=["regio2"])["regio2"]
        hint = sorted(v for v in seen.dropna().unique() if "nchen" in str(v))
        raise ValueError(
            "No Munich rows found. regio2 values containing 'nchen': "
            f"{hint[:20]} — adjust MUNICH_CITY in src/config.py."
        )

    df["scrape_date"] = pd.to_datetime(df["date"].map(config.SCRAPE_DATES))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=config.KAGGLE_FILE)
    ap.add_argument("--output", type=Path, default=config.PROCESSED / "munich_listings_raw.csv")
    args = ap.parse_args()

    df = extract_munich(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Munich listings: {len(df):,} rows -> {args.output}")
    print(df["date"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
