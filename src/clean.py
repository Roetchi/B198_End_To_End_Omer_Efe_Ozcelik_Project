"""Clean Munich listings and add the target (cold rent per m²) and the district.

I log every rule here with the number of rows it removes, so my report can show
the effect of each cleaning step.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config
from src.districts import add_district


@dataclass
class CleanLog:
    steps: list[tuple[str, int, int]] = field(default_factory=list)

    def add(self, name: str, before: int, after: int) -> None:
        self.steps.append((name, before, before - after))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps, columns=["step", "rows_before", "rows_removed"])


def _drop(df: pd.DataFrame, mask: pd.Series, name: str, log: CleanLog) -> pd.DataFrame:
    before = len(df)
    out = df.loc[mask].copy()
    log.add(name, before, len(out))
    return out


def clean_listings(df: pd.DataFrame, dedupe: bool = True) -> tuple[pd.DataFrame, CleanLog, pd.DataFrame]:
    """Return (clean listings, cleaning log, unmatched neighbourhood labels)."""
    log = CleanLog()
    lo, hi = config.LIMITS["living_space"]
    df = _drop(df, df["livingSpace"].between(lo, hi), f"living space {lo}–{hi} m²", log)
    lo, hi = config.LIMITS["base_rent"]
    df = _drop(df, df["baseRent"].between(lo, hi), f"cold rent {lo}–{hi} €", log)

    df["rent_sqm"] = df["baseRent"] / df["livingSpace"]
    lo, hi = config.LIMITS["rent_sqm"]
    df = _drop(df, df["rent_sqm"].between(lo, hi), f"rent per m² {lo}–{hi} €", log)

    if dedupe and "scoutId" in df:
        # A flat listed in several scrape rounds appears once per round; keep its first listing.
        df = df.sort_values("scrape_date")
        df = _drop(df, ~df.duplicated("scoutId", keep="first"), "duplicate listings (same scoutId)", log)

    lo, hi = config.LIMITS["year_constructed"]
    if "yearConstructed" in df:
        df.loc[~df["yearConstructed"].between(lo, hi), "yearConstructed"] = np.nan
    if "noRooms" in df:
        df.loc[(df["noRooms"] <= 0) | (df["noRooms"] > 15), "noRooms"] = np.nan

    df, unmatched = add_district(df, "regio3")
    df = _drop(df, df["district_no"].notna(), "neighbourhood not matched to a district", log)

    df["log_rent_sqm"] = np.log(df["rent_sqm"])
    df["quarter"] = df["scrape_date"].dt.to_period("Q").astype(str)
    return df.reset_index(drop=True), log, unmatched
