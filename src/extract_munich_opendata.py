"""District-level socio-economic features from Munich's open-data portal (opendata.muenchen.de).

Inputs (CSV, one row per Stadtbezirk):
- "Bevölkerung in den Stadtbezirken": population, area, population density
- "Privathaushalte in den Stadtbezirken": households by size

Output: one row per district with population, density, households, average household size
and the share of one-person households.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.districts import STADTBEZIRKE


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"stadtbezirksnummer": "district_no"})
    df["district_no"] = pd.to_numeric(df["district_no"], errors="coerce").astype("Int64")
    for c in df.columns:
        if c not in ("district_no", "stadtbezirk") and not pd.api.types.is_numeric_dtype(df[c]):
            # Some cells use spaces (incl. non-breaking) as thousand separators, e.g. "101 901".
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"[\s  ]", "", regex=True),
                                  errors="coerce")
    return df[df["district_no"].isin(STADTBEZIRKE)]


def district_features(population_csv: Path | None, households_csv: Path | None) -> pd.DataFrame:
    out = pd.DataFrame({"district_no": pd.array(list(STADTBEZIRKE), dtype="Int64")})
    if population_csv:
        p = _read(population_csv)
        out = out.merge(
            p[["district_no", "bevölkerung", "fläche in ha", "einwohnerdichte"]].rename(columns={
                "bevölkerung": "population", "fläche in ha": "area_ha",
                "einwohnerdichte": "density_per_ha"}),
            on="district_no", how="left")
    if households_csv:
        h = _read(households_csv)
        sizes = {"haushalte_mit_1_person": 1, "haushalte_mit_2_personen": 2, "haushalte_mit_3_personen": 3,
                 "haushalte_mit_4_personen": 4, "haushalte_mit_5_personen_und_mehr": 5}
        persons = sum(h[c] * n for c, n in sizes.items())  # 5+ counted as 5: a slight underestimate
        h = h.assign(households=h["haushalte_zusammen"],
                     avg_household_size=(persons / h["haushalte_zusammen"]).round(2),
                     share_one_person=(h["haushalte_mit_1_person"] / h["haushalte_zusammen"]).round(3))
        out = out.merge(h[["district_no", "households", "avg_household_size", "share_one_person"]],
                        on="district_no", how="left")
    return out
