"""Run the whole data stage: extract Munich, clean, join Destatis, run EDA.

Usage:
    python -m src.pipeline                       # uses the default file names in data/raw/
    python -m src.pipeline --kaggle path/to/immo_data.csv \
        --zensus path/to/Zensus2022_..._100m-Gitter.csv \
        --districts path/to/stadtbezirke.geojson \
        --genesis path/to/61111-..._flat.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import config
from src.clean import clean_listings
from src.eda import run_eda
from src.extract_destatis import (extract_zensus, filter_genesis, read_genesis_flat,
                                  zensus_district_summary)
from src.extract_kaggle import extract_munich
from src.extract_munich_opendata import district_features


def _first(pattern: str) -> Path | None:
    hits = sorted(config.RAW.glob(pattern))
    return hits[0] if hits else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaggle", type=Path, default=_first("immo_data*.csv") or _first("*.zip"))
    ap.add_argument("--zensus", type=Path, default=_first("*Nettokaltmiete*100m*.csv"))
    ap.add_argument("--districts", type=Path, default=_first("*stadtbezirk*.geojson") or _first("*.geojson"))
    ap.add_argument("--genesis", type=Path, default=_first("*flat*.csv"))
    ap.add_argument("--genesis-match", nargs="+", default=["Nettokaltmiete"])
    ap.add_argument("--population", type=Path, default=_first("*bevolkerung*bezirk*.csv") or _first("*bevoelkerung*.csv"))
    ap.add_argument("--households", type=Path, default=_first("*privathaushalte*.csv"))
    args = ap.parse_args()

    if args.kaggle is None:
        raise SystemExit("Put immo_data.csv in data/raw/ or pass --kaggle.")
    config.PROCESSED.mkdir(parents=True, exist_ok=True)

    print(f"1/4  Extracting Munich from {args.kaggle.name}")
    raw = extract_munich(args.kaggle)
    raw.to_csv(config.PROCESSED / "munich_listings_raw.csv", index=False)
    print(f"     {len(raw):,} Munich listings")

    print("2/4  Cleaning")
    clean, log, unmatched = clean_listings(raw)
    clean.to_csv(config.PROCESSED / "munich_listings_clean.csv", index=False)
    log.to_frame().to_csv(config.PROCESSED / "cleaning_log.csv", index=False)
    unmatched.to_csv(config.PROCESSED / "unmatched_neighbourhoods.csv", index=False)
    print(log.to_frame().to_string(index=False))
    print(f"     {len(clean):,} clean listings in {clean['district_no'].nunique()} districts")
    if len(unmatched):
        print(f"     {len(unmatched)} neighbourhood labels unmatched "
              "(see data/processed/unmatched_neighbourhoods.csv)")

    zensus_summary = None
    if args.zensus:
        print(f"3/4  Zensus 2022 rents from {args.zensus.name}")
        cells = extract_zensus(args.zensus, args.districts)
        cells.to_csv(config.PROCESSED / "munich_zensus2022_rent_grid.csv", index=False)
        print(f"     {len(cells):,} grid cells")
        c = cells.dropna(subset=["rent_sqm"])
        if "flats" in c and c["flats"].sum() > 0:
            avg = (c["rent_sqm"] * c["flats"]).sum() / c["flats"].sum()
            print(f"     flat-weighted average {avg:.2f} €/m² "
                  f"(published Zensus figure for Munich: {config.ZENSUS_2022_MUNICH_AVG_RENT} €/m²)")
        if "district_no" in cells:
            zensus_summary = zensus_district_summary(cells)
            zensus_summary.to_csv(config.PROCESSED / "munich_zensus2022_rent_by_district.csv", index=False)
        else:
            print("     no district GeoJSON given: grid kept, but not split by district")
    else:
        print("3/4  No Zensus file found, skipping")

    if args.genesis:
        g = filter_genesis(read_genesis_flat(args.genesis), args.genesis_match)
        g.to_csv(config.PROCESSED / "genesis_rent_index.csv", index=False)
        print(f"     GENESIS rows kept: {len(g):,}")

    if args.population or args.households:
        feats = district_features(args.population, args.households)
        feats.to_csv(config.PROCESSED / "munich_district_features.csv", index=False)
        print(f"     district features: {', '.join(c for c in feats.columns if c != 'district_no')}")

    print("4/4  EDA")
    summary = run_eda(clean, zensus_summary)
    print(summary.to_string(index=False))
    print(f"Figures in {config.FIGURES}")


if __name__ == "__main__":
    main()
