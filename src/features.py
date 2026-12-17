"""Turn clean listings into model features.

I build two feature sets:

- LISTING features describe the flat itself and the time it was listed.
- DISTRICT features describe where it is: the district's existing rent level (Zensus 2022),
  density, household structure and distance to the centre (Marienplatz).

The out-of-time model uses listing features plus a district indicator. The spatial model
leaves the district indicator out and must explain location through district features,
so that it can be tested on districts it has never seen.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MARIENPLATZ = (11.5755, 48.1374)  # lon, lat

NUMERIC = [
    "log_living_space", "noRooms", "space_per_room", "floor", "numberOfFloors",
    "building_age", "months_since_start", "picturecount",
]
BOOLEAN = ["newlyConst", "balcony", "hasKitchen", "lift", "cellar", "garden", "recently_refurbished"]
CATEGORICAL = ["condition", "interiorQual", "typeOfFlat", "heatingType"]
DISTRICT_NUMERIC = [
    "zensus_rent_sqm", "density_per_ha", "share_one_person", "avg_household_size", "km_to_centre",
]


def listing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Listing-level features; missing values are kept as NaN (handled per model)."""
    out = pd.DataFrame(index=df.index)
    year = df["scrape_date"].dt.year
    out["log_living_space"] = np.log(df["livingSpace"])
    out["noRooms"] = df["noRooms"]
    out["space_per_room"] = df["livingSpace"] / df["noRooms"]
    out["floor"] = df["floor"].clip(-1, 30)
    out["numberOfFloors"] = df["numberOfFloors"].clip(0, 30)
    out["building_age"] = (year - df["yearConstructed"]).clip(lower=0)
    start = df["scrape_date"].min()
    out["months_since_start"] = ((df["scrape_date"].dt.year - start.year) * 12
                                 + df["scrape_date"].dt.month - start.month)
    out["picturecount"] = df["picturecount"]
    for c in BOOLEAN[:-1]:
        out[c] = df[c].astype(float)
    refurb = df["lastRefurbish"].where(df["lastRefurbish"] <= year)  # drop impossible years
    out["recently_refurbished"] = ((year - refurb) <= 5).astype(float)
    for c in CATEGORICAL:
        out[c] = df[c].fillna("missing").astype("category")
    return out


def district_centroid_distance(geojson: Path) -> pd.DataFrame:
    """Distance in km from each district's centroid to Marienplatz."""
    from pyproj import Transformer
    from shapely.geometry import shape

    from src.extract_destatis import _district_number

    gj = json.loads(Path(geojson).read_text(encoding="utf-8"))
    t = Transformer.from_crs(4326, 3035, always_xy=True)
    cx, cy = t.transform(*MARIENPLATZ)
    rows = {}
    for feat in gj["features"]:
        num = _district_number(feat.get("properties", {}))
        if num is None:
            continue
        geom = shape(feat["geometry"])
        rows.setdefault(num, []).append(geom)
    out = []
    for num, geoms in rows.items():
        from shapely.ops import unary_union

        c = unary_union(geoms).centroid
        x, y = t.transform(c.x, c.y)
        out.append({"district_no": num, "km_to_centre": round(float(np.hypot(x - cx, y - cy)) / 1000, 2)})
    return pd.DataFrame(out)


def district_table(zensus: pd.DataFrame, opendata: pd.DataFrame, distances: pd.DataFrame) -> pd.DataFrame:
    t = zensus[["district_no", "zensus_rent_sqm"]].merge(opendata, on="district_no", how="outer")
    t = t.merge(distances, on="district_no", how="outer")
    t["district_no"] = t["district_no"].astype(int)
    return t


def model_frame(listings: pd.DataFrame, districts: pd.DataFrame) -> pd.DataFrame:
    """Listings with listing features, district features, target and grouping columns."""
    feats = listing_features(listings)
    keys = listings[["district_no", "district", "scrape_date", "date", "rent_sqm", "log_rent_sqm"]].copy()
    keys["district_no"] = keys["district_no"].astype(int)
    frame = pd.concat([keys, feats], axis=1)
    return frame.merge(districts[["district_no"] + DISTRICT_NUMERIC], on="district_no", how="left")
