"""First exploratory analysis of the clean Munich listings.

Writes summary tables to data/processed/ and figures to reports/figures/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config

INK, ACCENT, MUTED, GRID = "#1C2430", "#B44D1C", "#8A8F98", "#E3DED3"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def district_summary(df: pd.DataFrame, zensus: pd.DataFrame | None = None) -> pd.DataFrame:
    g = (
        df.groupby(["district_no", "district"], as_index=False)
        .agg(listings=("rent_sqm", "size"),
             median_rent_sqm=("rent_sqm", "median"),
             mean_rent_sqm=("rent_sqm", "mean"),
             median_living_space=("livingSpace", "median"))
        .sort_values("district_no")
    )
    if zensus is not None and not zensus.empty:
        g = g.merge(zensus[["district_no", "zensus_rent_sqm"]], on="district_no", how="left")
        g["asking_to_existing_ratio"] = g["median_rent_sqm"] / g["zensus_rent_sqm"]
    return g.round(2)


def plot_district_rents(summary: pd.DataFrame, path: Path) -> None:
    s = summary.sort_values("median_rent_sqm")
    labels = s["district"].replace(
        {"Thalkirchen-Obersendling-Forstenried-Fürstenried-Solln": "Thalkirchen-…-Solln"})
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.barh(labels, s["median_rent_sqm"], color=ACCENT, height=0.65,
            label="Median asking rent (ImmoScout24, 2018–20)")
    if "zensus_rent_sqm" in s and s["zensus_rent_sqm"].notna().any():
        ax.scatter(s["zensus_rent_sqm"], labels, color=INK, zorder=3, s=22,
                   label="Average existing rent (Zensus 2022)")
    ax.set_xlabel("Cold rent, € per m²", color=INK)
    ax.set_title("Cold rent per m² by Munich district", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_rent_distribution(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["rent_sqm"], bins=50, color=ACCENT)
    ax.axvline(df["rent_sqm"].median(), color=INK, linewidth=1.2)
    ax.text(df["rent_sqm"].median(), ax.get_ylim()[1] * 0.95,
            f"  median {df['rent_sqm'].median():.2f} €/m²", color=INK, fontsize=9, va="top")
    ax.set_xlabel("Cold rent, € per m²", color=INK)
    ax.set_ylabel("Listings", color=INK)
    ax.set_title("Distribution of asking rents in Munich", loc="left", color=INK, fontsize=12)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_rent_vs_size(df: pd.DataFrame, path: Path) -> None:
    sample = df.sample(min(len(df), 5000), random_state=0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(sample["livingSpace"], sample["rent_sqm"], s=6, alpha=0.35, color=ACCENT)
    ax.set_xlabel("Living space, m²", color=INK)
    ax.set_ylabel("Cold rent, € per m²", color=INK)
    ax.set_title("Smaller flats cost more per m²", loc="left", color=INK, fontsize=12)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_eda(df: pd.DataFrame, zensus: pd.DataFrame | None = None) -> pd.DataFrame:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    summary = district_summary(df, zensus)
    summary.to_csv(config.PROCESSED / "munich_rent_by_district.csv", index=False)
    by_round = (df.groupby("scrape_date")["rent_sqm"].agg(["size", "median"])
                .rename(columns={"size": "listings", "median": "median_rent_sqm"}).round(2))
    by_round.to_csv(config.PROCESSED / "munich_rent_by_scrape_round.csv")
    plot_district_rents(summary, config.FIGURES / "rent_by_district.png")
    plot_rent_distribution(df, config.FIGURES / "rent_distribution.png")
    plot_rent_vs_size(df, config.FIGURES / "rent_vs_living_space.png")
    return summary
