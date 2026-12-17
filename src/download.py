"""Download every raw input into data/raw/.

Usage:
    python -m src.download            # skips files that are already there
    python -m src.download --force    # downloads again
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from src import config

KAGGLE_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
              "corrieaar/apartment-rental-offers-in-germany")
ZENSUS_URL = ("https://www.destatis.de/static/DE/zensus/gitterdaten/"
              "Durchschnittliche_Nettokaltmiete_und_Anzahl_der_Wohnungen.zip")
DISTRICTS_URL = ("https://geoportal.muenchen.de/geoserver/gsm_wfs/ows?service=WFS&version=1.0.0"
                 "&request=GetFeature&typeName=gsm_wfs:vablock_stadtbezirk"
                 "&outputFormat=application/json&srsName=EPSG:4326")
POPULATION_URL = ("https://opendata.muenchen.de/dataset/e3f5dbd2-39cc-40cd-bc91-4bb49a0b1802/resource/"
                  "a641ce6a-4e01-4f4b-9976-1ae6a47e3762/download/bevolkerung_bezirke_neu.csv")
HOUSEHOLDS_URL = ("https://opendata.muenchen.de/dataset/cb0e5a0b-2a87-4a29-9b70-69e1db4fb529/resource/"
                  "c62cd985-c4ae-40f6-a84e-9faa9c61e46b/download/privathaushalte_stadtbezirke2024.csv")


def _get(url: str, dest: Path) -> None:
    print(f"  downloading {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "munich-rent-forecast/1.0"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def _extract(zip_path: Path, member_suffix: str, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(member_suffix))
        with zf.open(name) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    raw = config.RAW
    raw.mkdir(parents=True, exist_ok=True)

    jobs = [
        (raw / "immo_data.csv", KAGGLE_URL, "immo_data.csv"),
        (raw / "Zensus2022_Durchschn_Nettokaltmiete_Anzahl_der_Wohnungen_100m-Gitter.csv",
         ZENSUS_URL, "100m-Gitter.csv"),
        (raw / "stadtbezirke.geojson", DISTRICTS_URL, None),
        (raw / "bevolkerung_bezirke_neu.csv", POPULATION_URL, None),
        (raw / "privathaushalte_stadtbezirke2024.csv", HOUSEHOLDS_URL, None),
    ]
    for dest, url, member in jobs:
        if dest.exists() and not args.force:
            print(f"  {dest.name} already there")
            continue
        if member is None:
            _get(url, dest)
        else:
            tmp = raw / (dest.stem + ".zip")
            _get(url, tmp)
            _extract(tmp, member, dest)
            tmp.unlink()
    print("Done. Now run: python -m src.pipeline")


if __name__ == "__main__":
    main()
