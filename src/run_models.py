"""Run every modelling experiment and write tables and figures for the report.

Needs the outputs of `python -m src.pipeline` and the district GeoJSON in data/raw/.

Usage:
    python -m src.run_models
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import shape
from shapely.ops import polylabel

from src import config, models
from src.eda import ACCENT, GRID, INK, MUTED, _style
from src.extract_destatis import _district_number
from src.features import district_centroid_distance, district_table, model_frame

READABLE = {
    "log_living_space": "Living space", "zensus_rent_sqm": "District existing rent (Zensus)",
    "picturecount": "Number of photos", "share_one_person": "Share of one-person households",
    "heatingType": "Heating type", "condition": "Condition", "building_age": "Building age",
    "interiorQual": "Interior quality", "hasKitchen": "Fitted kitchen", "numberOfFloors": "Floors in building",
    "space_per_room": "Space per room", "typeOfFlat": "Type of flat", "noRooms": "Rooms",
    "cellar": "Cellar", "lift": "Lift", "floor": "Floor", "density_per_ha": "Population density",
    "km_to_centre": "Distance to centre", "avg_household_size": "Average household size",
    "balcony": "Balcony", "garden": "Garden", "newlyConst": "New build",
    "months_since_start": "Listing date", "recently_refurbished": "Refurbished in last 5 years",
}


def _geoms() -> dict[int, list]:
    gj = json.loads((config.RAW / "stadtbezirke.geojson").read_text(encoding="utf-8"))
    out: dict[int, list] = {}
    for f in gj["features"]:
        n = _district_number(f.get("properties", {}))
        if n is not None:
            out.setdefault(n, []).append(shape(f["geometry"]))
    return out


def plot_map(values: pd.Series, title: str, label: str, path, fmt="{:.1f}") -> None:
    geoms = _geoms()
    base = matplotlib.colormaps["Oranges"]
    cmap = matplotlib.colors.ListedColormap(base(np.linspace(0.15, 1.0, 256)))
    lo, hi = values.min(), values.max()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    patches, colours = [], []
    for num, gs in geoms.items():
        for g in gs:
            polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
            for p in polys:
                patches.append(MplPolygon(np.asarray(p.exterior.coords), closed=True))
                colours.append(cmap((values.get(num, lo) - lo) / (hi - lo)))
    ax.add_collection(PatchCollection(patches, facecolor=colours, edgecolor="#FBFBF8", linewidth=0.8))
    for num, gs in geoms.items():
        c = polylabel(max(gs, key=lambda g: g.area), tolerance=1e-4)
        v = values.get(num)
        dark = v is not None and (v - lo) / (hi - lo) > 0.55
        small = num in (1, 8)
        ax.text(c.x, c.y, f"{num}\n{fmt.format(v)}", ha="center", va="center", fontsize=5.5 if small else 7,
                color="#FBFBF8" if dark else INK, linespacing=1.0)
    ax.autoscale_view()
    ax.set_aspect(1 / np.cos(np.radians(48.14)))
    ax.axis("off")
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(lo, hi))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(label, color=INK, fontsize=9)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_district_forecast(g: pd.DataFrame, path) -> None:
    g = g.sort_values("actual")
    labels = g["district"].replace({"Thalkirchen-Obersendling-Forstenried-Fürstenried-Solln": "Thalkirchen-…-Solln"})
    y = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.hlines(y, g[["actual", "lgbm"]].min(axis=1), g[["actual", "lgbm"]].max(axis=1), color=GRID, linewidth=2)
    ax.scatter(g["naive"], y, color=MUTED, s=20, marker="|", label="Naive (earlier district median)", zorder=2)
    ax.scatter(g["lgbm"], y, color=ACCENT, s=26, label="LightGBM forecast", zorder=3)
    ax.scatter(g["actual"], y, color=INK, s=26, label="Actual median, Feb 2020", zorder=4)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Median cold rent, € per m²", color=INK)
    ax.set_title("District medians in Feb 2020: forecast vs actual", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=3)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_shap(imp: pd.DataFrame, path, top: int = 12) -> None:
    s = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.barh(s["feature"].map(READABLE).fillna(s["feature"]), s["mean_abs_shap"] * 100, color=ACCENT, height=0.65)
    ax.set_xlabel("Mean absolute SHAP value (≈ % effect on rent per m²)", color=INK)
    ax.set_title("What drives rent per m² (LightGBM, district features)", loc="left", color=INK, fontsize=12)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    P, F = config.PROCESSED, config.FIGURES
    listings = pd.read_csv(P / "munich_listings_clean.csv", parse_dates=["scrape_date"])
    districts = district_table(
        pd.read_csv(P / "munich_zensus2022_rent_by_district.csv"),
        pd.read_csv(P / "munich_district_features.csv"),
        district_centroid_distance(config.RAW / "stadtbezirke.geojson"),
    )
    districts.to_csv(P / "district_table.csv", index=False)
    frame = model_frame(listings, districts)
    print(f"Model frame: {len(frame):,} listings, {frame.shape[1]} columns")

    oot, test = models.out_of_time(frame)
    oot.round(3).to_csv(P / "results_out_of_time.csv", index=False)
    test.to_csv(P / "predictions_feb2020.csv", index=False)
    print("\nOut-of-time test (train Sep18–Oct19, test Feb20)\n", oot.round(3).to_string(index=False))

    dist_m, dist_g = models.district_forecast(test)
    dist_m.round(3).to_csv(P / "results_district_forecast.csv", index=False)
    dist_g.round(2).to_csv(P / "district_forecast_feb2020.csv", index=False)
    print("\nDistrict-level forecast, Feb 2020\n", dist_m.round(3).to_string(index=False))

    sp = models.spatial_cv(frame)
    sp.round(3).to_csv(P / "results_spatial_cv.csv", index=False)
    print("\nSpatial cross-validation (unseen districts)\n", sp.round(3).to_string(index=False))

    imp, _ = models.shap_importance(frame, spatial=True)
    imp.round(4).to_csv(P / "shap_importance.csv", index=False)
    print("\nTop SHAP features\n", imp.head(10).round(4).to_string(index=False))

    by_district = pd.read_csv(P / "munich_rent_by_district.csv")
    seg = models.district_segments(districts, by_district)
    seg.round(3).to_csv(P / "district_segments.csv", index=False)
    print("\nDistrict segments\n", seg[["segment", "district", "median_rent_sqm", "asking_to_existing_ratio",
                                         "km_to_centre"]].to_string(index=False))

    F.mkdir(parents=True, exist_ok=True)
    plot_district_forecast(dist_g, F / "district_forecast_feb2020.png")
    plot_shap(imp, F / "shap_importance.png")
    plot_map(by_district.set_index("district_no")["median_rent_sqm"],
             "Median asking rent by district, 2018–20", "€ per m²", F / "map_median_rent.png")
    plot_map(by_district.set_index("district_no")["asking_to_existing_ratio"],
             "Asking rent ÷ existing rent (Zensus 2022)", "Ratio", F / "map_asking_existing_ratio.png",
             fmt="{:.2f}")
    print(f"\nFigures in {F}")


if __name__ == "__main__":
    main()
