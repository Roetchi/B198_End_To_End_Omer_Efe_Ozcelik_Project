"""Small made-up input files for the tests. They imitate the layout of the real files
only; none of the numbers are real data."""
import json

import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer

from src import config

TO_3035 = Transformer.from_crs(4326, 3035, always_xy=True)


@pytest.fixture
def kaggle_csv(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    hoods = ["Maxvorstadt", "Schwabing_West", "Berg_am_Laim", "Laim", "Neuperlach", "Unknown_Place"]
    for i in range(120):
        rows.append({
            "regio1": "Bayern", "regio2": "München", "regio3": hoods[i % len(hoods)],
            "scoutId": 1000 + i, "geo_plz": 80331, "date": ["Sep18", "May19", "Oct19", "Feb20"][i % 4],
            "baseRent": float(rng.uniform(600, 2500)), "livingSpace": float(rng.uniform(30, 120)),
            "noRooms": 2, "yearConstructed": 1970, "description": "long text " * 20,
        })
    # Same flat listed again in a later round (duplicate scoutId).
    rows.append({**rows[0], "date": "Feb20"})
    # Implausible rows that cleaning must remove.
    rows.append({**rows[1], "scoutId": 9001, "livingSpace": 2.0})
    rows.append({**rows[1], "scoutId": 9002, "baseRent": 50_000.0})
    # Other places that must not be extracted.
    rows.append({**rows[2], "scoutId": 9003, "regio1": "Berlin", "regio2": "Berlin"})
    rows.append({**rows[2], "scoutId": 9004, "regio2": "München_Kreis"})
    path = tmp_path / "immo_data.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def zensus_csv(tmp_path):
    pts = [  # (lon, lat, rent, flats)
        (11.570, 48.150, "15,20", 40),   # Maxvorstadt-ish, inside the test polygon
        (11.571, 48.151, "14,80", 10),   # inside the test polygon
        (11.650, 48.110, "12,10", 25),   # in Munich bbox, outside the polygon
        (13.400, 52.520, "8,00", 30),    # Berlin: outside the bbox
        (11.572, 48.149, "–", 5),        # suppressed value
    ]
    rows = []
    for lon, lat, rent, flats in pts:
        x, y = TO_3035.transform(lon, lat)
        x0, y0 = int(x // 100 * 100), int(y // 100 * 100)
        rows.append({
            "GITTER_ID_100m": f"CRS3035RES100mN{y0}E{x0}",
            "x_mp_100m": x0 + 50, "y_mp_100m": y0 + 50,
            "durchschnMieteQM": rent, "AnzahlWohnungen": flats,
        })
    path = tmp_path / "Zensus2022_Durchschn_Nettokaltmiete_100m-Gitter.csv"
    pd.DataFrame(rows).to_csv(path, sep=";", index=False)
    return path


@pytest.fixture
def districts_geojson(tmp_path):
    square = [[11.560, 48.140], [11.580, 48.140], [11.580, 48.160], [11.560, 48.160], [11.560, 48.140]]
    gj = {"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"name": "Maxvorstadt", "sb_nummer": "03"},
        "geometry": {"type": "Polygon", "coordinates": [square]},
    }]}
    path = tmp_path / "stadtbezirke.geojson"
    path.write_text(json.dumps(gj), encoding="utf-8")
    return path


@pytest.fixture
def genesis_flat_csv(tmp_path):
    rows = []
    for year in (2019, 2020):
        for i, month in enumerate(["Januar", "Februar", "März"], start=1):
            for item, base in (("Nettokaltmiete", 100), ("Nahrungsmittel", 100)):
                rows.append({
                    "statistics_code": "61111", "time": str(year),
                    "1_variable_attribute_label": "Bayern",
                    "2_variable_attribute_label": month,
                    "3_variable_attribute_label": item,
                    "value": f"{base + (year - 2019) * 2 + i * 0.1:.1f}".replace(".", ","),
                })
    path = tmp_path / "61111-0010_flat.csv"
    pd.DataFrame(rows).to_csv(path, sep=";", index=False)
    return path


@pytest.fixture
def tmp_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(config, "FIGURES", tmp_path / "figures")
    (tmp_path / "processed").mkdir()
    return tmp_path


@pytest.fixture
def opendata_csvs(tmp_path):
    from src.districts import STADTBEZIRKE
    pop = pd.DataFrame({"stadtbezirksnummer": list(STADTBEZIRKE), "stadtbezirk": list(STADTBEZIRKE.values()),
                        "bevölkerung": 1000, "bevölkerung in prozent": 4.0, "fläche in ha": 100.0,
                        "fläche in prozent": 4.0, "einwohnerdichte": 10})
    hh = pd.DataFrame({"stadtbezirksnummer": list(STADTBEZIRKE), "stadtbezirk": list(STADTBEZIRKE.values()),
                       "haushalte_zusammen": 100, "haushalte_mit_1_person": 50, "haushalte_mit_2_personen": 30,
                       "haushalte_mit_3_personen": 10, "haushalte_mit_4_personen": 5,
                       "haushalte_mit_5_personen_und_mehr": 5})
    p1, p2 = tmp_path / "bevolkerung_bezirke_neu.csv", tmp_path / "privathaushalte_stadtbezirke2024.csv"
    pop.to_csv(p1, index=False, encoding="utf-8-sig")
    hh.to_csv(p2, index=False, encoding="utf-8-sig")
    return p1, p2
