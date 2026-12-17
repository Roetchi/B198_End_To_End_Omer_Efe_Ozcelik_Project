import pandas as pd
import pytest

from src.clean import clean_listings
from src.districts import STADTBEZIRKE, match_district
from src.eda import run_eda
from src.extract_destatis import (extract_zensus, filter_genesis, read_genesis_flat,
                                  read_zensus_grid, zensus_district_summary)
from src.extract_kaggle import extract_munich


@pytest.mark.parametrize("label, expected", [
    ("Maxvorstadt", 3),
    ("Schwabing_West", 4),
    ("Schwabing", 12),
    ("Berg_am_Laim", 14),
    ("Laim", 25),
    ("Sendling", 6),
    ("Sendling_Westpark", 7),
    ("Neuperlach", 16),
    ("Glockenbachviertel", 2),
    ("Thalkirchen_Obersendling_Forstenried_Fürstenried_Solln", 19),
    ("Altstadt-Lehel", 1),
    ("Milbertshofen_Am_Hart", 11),
    ("Unknown_Place", None),
])
def test_match_district(label, expected):
    assert match_district(label) == expected


def test_all_official_names_match_themselves():
    for num, name in STADTBEZIRKE.items():
        assert match_district(name) == num


def test_extract_munich_keeps_only_the_city(kaggle_csv):
    df = extract_munich(kaggle_csv)
    assert set(df["regio2"]) == {"München"}
    assert "description" not in df.columns
    assert df["scrape_date"].notna().all()
    assert len(df) == 123  # 120 + duplicate + 2 implausible


def test_clean_listings(kaggle_csv):
    clean, log, unmatched = clean_listings(extract_munich(kaggle_csv))
    removed = dict(zip(log.to_frame()["step"], log.to_frame()["rows_removed"]))
    assert removed["living space 10–400 m²"] == 1
    assert removed["cold rent 100–20000 €"] == 1
    assert removed["duplicate listings (same scoutId)"] == 1
    assert "Unknown_Place" in set(unmatched["regio3"])
    assert clean["district_no"].notna().all()
    assert clean["rent_sqm"].between(5, 60).all()
    assert not clean["scoutId"].duplicated().any()


def test_zensus_grid_and_districts(zensus_csv, districts_geojson):
    grid = read_zensus_grid(zensus_csv)
    assert len(grid) == 5 and grid["rent_sqm"].isna().sum() == 1

    in_city = extract_zensus(zensus_csv)
    assert len(in_city) == 4  # Berlin cell dropped by the bounding box

    cells = extract_zensus(zensus_csv, districts_geojson)
    assert set(cells["district_no"]) == {3}
    summary = zensus_district_summary(cells)
    # Flat-weighted mean of 15.20 (40 flats) and 14.80 (10 flats); suppressed cell ignored.
    assert summary.loc[0, "zensus_rent_sqm"] == pytest.approx((15.2 * 40 + 14.8 * 10) / 50)


def test_genesis_flat(genesis_flat_csv):
    df = filter_genesis(read_genesis_flat(genesis_flat_csv), ["Nettokaltmiete", "Bayern"])
    assert len(df) == 6
    assert df["period"].min() == pd.Timestamp("2019-01-01")
    assert df["period"].max() == pd.Timestamp("2020-03-01")
    assert df["value"].iloc[0] == pytest.approx(100.1)


def test_eda_end_to_end(kaggle_csv, zensus_csv, districts_geojson, tmp_outputs):
    clean, _, _ = clean_listings(extract_munich(kaggle_csv))
    zs = zensus_district_summary(extract_zensus(zensus_csv, districts_geojson))
    summary = run_eda(clean, zs)
    assert (tmp_outputs / "figures" / "rent_by_district.png").exists()
    assert (tmp_outputs / "processed" / "munich_rent_by_district.csv").exists()
    row = summary.set_index("district_no").loc[3]
    assert row["asking_to_existing_ratio"] > 0


def test_pipeline_cli(kaggle_csv, zensus_csv, districts_geojson, genesis_flat_csv, tmp_outputs, monkeypatch):
    import sys

    from src import pipeline

    monkeypatch.setattr(sys, "argv", [
        "pipeline", "--kaggle", str(kaggle_csv), "--zensus", str(zensus_csv),
        "--districts", str(districts_geojson), "--genesis", str(genesis_flat_csv),
    ])
    pipeline.main()
    out = tmp_outputs / "processed"
    for name in ("munich_listings_clean.csv", "cleaning_log.csv", "munich_zensus2022_rent_by_district.csv",
                 "genesis_rent_index.csv", "munich_rent_by_district.csv"):
        assert (out / name).exists(), name


def test_district_features(opendata_csvs):
    from src.extract_munich_opendata import district_features

    f = district_features(*opendata_csvs)
    assert len(f) == 25
    row = f.iloc[0]
    assert row["population"] == 1000 and row["share_one_person"] == 0.5
    assert row["avg_household_size"] == pytest.approx((50 + 60 + 30 + 20 + 25) / 100)
