"""Extract Munich data from Destatis files.

Two kinds of file are supported:

1. Zensus 2022 grid data, "Durchschnittliche Nettokaltmiete in Gitterzellen" (100 m grid CSV,
   inside the zip from destatis.de / zensus2022.de). Cells are cut to Munich's bounding box and,
   if a district boundary GeoJSON is given, assigned to the 25 Stadtbezirke.

2. Any GENESIS-Online table exported as "flat CSV" (ffcsv), for example the consumer price
   index for net cold rents (statistic 61111) from Destatis or the Bavarian GENESIS. Rows are
   kept when their labels match a filter such as "Bayern" or "Nettokaltmiete".

Usage:
    python -m src.extract_destatis zensus --input data/raw/<zensus_100m>.csv [--districts data/raw/stadtbezirke.geojson]
    python -m src.extract_destatis genesis --input data/raw/<table>_flat.csv --match Nettokaltmiete
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.districts import STADTBEZIRKE, normalise

# ---------------------------------------------------------------- Zensus 2022 grid


def _find_col(columns, *patterns: str) -> str | None:
    for pat in patterns:
        for c in columns:
            if re.search(pat, c, flags=re.I):
                return c
    return None


def read_zensus_grid(path: Path) -> pd.DataFrame:
    """Read a Zensus 2022 grid CSV into columns x, y (EPSG:3035 cell centres), rent_sqm, flats."""
    df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8", low_memory=False)
    if df.shape[1] == 1:  # some exports use commas
        df = pd.read_csv(path, sep=",", encoding="utf-8", low_memory=False)

    xcol = _find_col(df.columns, r"^x_mp", r"x_mp")
    ycol = _find_col(df.columns, r"^y_mp", r"y_mp")
    idcol = _find_col(df.columns, r"gitter_id")
    rentcol = _find_col(df.columns, r"miete")
    flatcol = _find_col(df.columns, r"anzahl.*wohnung", r"wohnungen")
    if rentcol is None:
        raise ValueError(f"No rent column found in {path}: {list(df.columns)}")

    out = pd.DataFrame(index=df.index)
    if xcol and ycol:
        out["x"] = pd.to_numeric(df[xcol], errors="coerce")
        out["y"] = pd.to_numeric(df[ycol], errors="coerce")
    elif idcol:
        # IDs look like CRS3035RES100mN2689100E4337000 (lower-left corner); move to the centre.
        nums = df[idcol].astype(str).str.extract(r"RES(\d+)mN(\d+)E(\d+)").astype(float)
        out["x"] = nums[2] + nums[0] / 2
        out["y"] = nums[1] + nums[0] / 2
    else:
        raise ValueError(f"No coordinate or grid-ID column found in {path}: {list(df.columns)}")

    if idcol:
        out["grid_id"] = df[idcol]
    rent = df[rentcol]
    if not pd.api.types.is_numeric_dtype(rent):
        rent = rent.astype(str).str.replace(",", ".", regex=False)
    out["rent_sqm"] = pd.to_numeric(rent, errors="coerce")  # suppressed cells ("–") become NaN
    if flatcol:
        out["flats"] = pd.to_numeric(df[flatcol], errors="coerce")
    return out


def munich_bbox_3035() -> tuple[float, float, float, float]:
    from pyproj import Transformer

    b = config.MUNICH_BBOX_WGS84
    t = Transformer.from_crs(4326, 3035, always_xy=True)
    xs, ys = t.transform(
        [b["lon_min"], b["lon_max"], b["lon_min"], b["lon_max"]],
        [b["lat_min"], b["lat_min"], b["lat_max"], b["lat_max"]],
    )
    return min(xs), max(xs), min(ys), max(ys)


def assign_districts(cells: pd.DataFrame, geojson: Path) -> pd.Series:
    """District number for each cell centre, from a GeoJSON of the 25 Stadtbezirke."""
    from pyproj import Transformer
    from shapely import STRtree, points
    from shapely.geometry import shape

    gj = json.loads(Path(geojson).read_text(encoding="utf-8"))
    polys, nums = [], []
    for feat in gj["features"]:
        props = feat.get("properties", {})
        num = _district_number(props)
        if num is not None:
            polys.append(shape(feat["geometry"]))
            nums.append(num)
    if not polys:
        raise ValueError(f"No district names or numbers recognised in {geojson}")

    # Bring cell centres into the GeoJSON's CRS (WGS84 unless the file says otherwise).
    crs = gj.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
    epsg = int(re.findall(r"(\d{4,5})$", crs)[0]) if re.findall(r"(\d{4,5})$", crs) else 4326
    if epsg == 3035:
        px, py = cells["x"].to_numpy(), cells["y"].to_numpy()
    else:
        t = Transformer.from_crs(3035, epsg, always_xy=True)
        px, py = t.transform(cells["x"].to_numpy(), cells["y"].to_numpy())

    pts = points(px, py)
    tree = STRtree(polys)
    pt_idx, poly_idx = tree.query(pts, predicate="within")
    result = np.full(len(cells), np.nan)
    result[pt_idx] = np.array(nums)[poly_idx]
    return pd.Series(result, index=cells.index).astype("Int64")


def _district_number(props: dict) -> int | None:
    names = {normalise(n): k for k, n in STADTBEZIRKE.items()}
    for key, val in props.items():
        if val is None:
            continue
        if re.search(r"nummer|nr|number|bez_nr|sb_nummer", key, re.I):
            try:
                n = int(str(val).lstrip("0") or 0)
                if n in STADTBEZIRKE:
                    return n
            except ValueError:
                pass
        if isinstance(val, str) and normalise(val) in names:
            return names[normalise(val)]
    return None


def extract_zensus(path: Path, districts_geojson: Path | None = None) -> pd.DataFrame:
    cells = read_zensus_grid(path)
    xmin, xmax, ymin, ymax = munich_bbox_3035()
    inside = cells["x"].between(xmin, xmax) & cells["y"].between(ymin, ymax)
    cells = cells.loc[inside].copy()
    if districts_geojson:
        cells["district_no"] = assign_districts(cells, districts_geojson)
        cells = cells.loc[cells["district_no"].notna()].copy()
        cells["district"] = cells["district_no"].map(STADTBEZIRKE)
    return cells.reset_index(drop=True)


def zensus_district_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Average existing rent per district, weighted by flats where the file has counts."""
    c = cells.dropna(subset=["rent_sqm", "district_no"])
    w = c["flats"] if "flats" in c and c["flats"].notna().any() else pd.Series(1.0, index=c.index)
    c = c.assign(_w=w.fillna(0), _wr=w.fillna(0) * c["rent_sqm"])
    g = c.groupby(["district_no", "district"], as_index=False).agg(
        cells=("rent_sqm", "size"), weight=("_w", "sum"), wr=("_wr", "sum"),
        median_cell_rent=("rent_sqm", "median"),
    )
    g["zensus_rent_sqm"] = g["wr"] / g["weight"].replace(0, np.nan)
    return g.drop(columns=["weight", "wr"]).sort_values("district_no")


# ---------------------------------------------------------------- GENESIS flat CSV

GERMAN_MONTHS = {
    "januar": 1, "februar": 2, "maerz": 3, "april": 4, "mai": 5, "juni": 6, "juli": 7,
    "august": 8, "september": 9, "oktober": 10, "november": 11, "dezember": 12,
}


def read_genesis_flat(path: Path) -> pd.DataFrame:
    """Read a GENESIS-Online 'flat' CSV export into a tidy frame."""
    df = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig", low_memory=False)
    if "value" not in df.columns:
        raise ValueError(
            f"{path} is not a GENESIS flat CSV (no 'value' column). "
            "Export the table as 'CSV (flat)' in GENESIS-Online."
        )
    df["value"] = pd.to_numeric(df["value"].str.replace(",", ".", regex=False), errors="coerce")
    return df


def filter_genesis(df: pd.DataFrame, patterns: list[str]) -> pd.DataFrame:
    """Keep rows whose label columns match every pattern (case-insensitive)."""
    label_cols = [c for c in df.columns if c.endswith("_label") or c.endswith("attribute_label")]
    text = df[label_cols].fillna("").agg(" | ".join, axis=1)
    mask = pd.Series(True, index=df.index)
    for p in patterns:
        mask &= text.str.contains(p, case=False, regex=True)
    out = df.loc[mask].copy()
    out["period"] = _period(out)
    return out


def _period(df: pd.DataFrame) -> pd.Series:
    """Build a date from 'time' (year) plus a month column when the table is monthly."""
    year = pd.to_numeric(df.get("time"), errors="coerce")
    month = pd.Series(np.nan, index=df.index)
    for c in df.columns:
        if c.endswith("attribute_label"):
            m = df[c].fillna("").map(lambda s: GERMAN_MONTHS.get(normalise(s)))
            if m.notna().any():
                month = m
                break
    has_month = month.notna()
    out = pd.to_datetime(year.astype("Int64").astype(str) + "-01-01", errors="coerce")
    out[has_month] = pd.to_datetime(
        year[has_month].astype(int).astype(str) + "-" + month[has_month].astype(int).astype(str) + "-01"
    )
    return out


# ---------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract Munich data from Destatis files")
    sub = ap.add_subparsers(dest="kind", required=True)

    z = sub.add_parser("zensus", help="Zensus 2022 100 m grid rent CSV")
    z.add_argument("--input", type=Path, required=True)
    z.add_argument("--districts", type=Path, help="GeoJSON of Munich's 25 Stadtbezirke")

    g = sub.add_parser("genesis", help="GENESIS-Online flat CSV")
    g.add_argument("--input", type=Path, required=True)
    g.add_argument("--match", nargs="+", default=["Nettokaltmiete"],
                   help="Patterns every kept row must match, e.g. Nettokaltmiete Bayern")
    g.add_argument("--name", default="genesis_munich")

    args = ap.parse_args()
    config.PROCESSED.mkdir(parents=True, exist_ok=True)

    if args.kind == "zensus":
        cells = extract_zensus(args.input, args.districts)
        out = config.PROCESSED / "munich_zensus2022_rent_grid.csv"
        cells.to_csv(out, index=False)
        print(f"Zensus grid cells in Munich: {len(cells):,} -> {out}")
        print(f"Mean of cell rents: {cells['rent_sqm'].mean():.2f} €/m² "
              f"(Zensus city average: {config.ZENSUS_2022_MUNICH_AVG_RENT} €/m²)")
        if "district_no" in cells:
            summ = zensus_district_summary(cells)
            summ.to_csv(config.PROCESSED / "munich_zensus2022_rent_by_district.csv", index=False)
            print(summ.to_string(index=False))
    else:
        df = filter_genesis(read_genesis_flat(args.input), args.match)
        out = config.PROCESSED / f"{args.name}.csv"
        df.to_csv(out, index=False)
        print(f"GENESIS rows kept: {len(df):,} -> {out}")


if __name__ == "__main__":
    main()
