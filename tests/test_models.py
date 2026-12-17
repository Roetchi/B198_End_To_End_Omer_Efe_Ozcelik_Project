"""Model tests on a small made-up dataset with a known structure: rent per m² falls with size,
rises with a district premium and rises over time."""
import numpy as np
import pandas as pd
import pytest

from src import models
from src.features import CATEGORICAL, listing_features, model_frame


@pytest.fixture
def listings():
    rng = np.random.default_rng(1)
    n = 800
    rounds = {"Sep18": "2018-09-01", "May19": "2019-05-01", "Oct19": "2019-10-01", "Feb20": "2020-02-01"}
    date = rng.choice(list(rounds), n)
    district = rng.integers(1, 11, n)
    space = rng.uniform(25, 130, n)
    months = pd.to_datetime(pd.Series(date).map(rounds))
    log_rent = (3.0 - 0.25 * np.log(space / 70) + 0.04 * district
                + 0.004 * ((months.dt.year - 2018) * 12 + months.dt.month - 9) + rng.normal(0, 0.08, n))
    rent = np.exp(log_rent)
    return pd.DataFrame({
        "scrape_date": months, "date": date, "district_no": district, "district": [f"D{d}" for d in district],
        "livingSpace": space, "noRooms": np.clip(np.round(space / 30), 1, 6), "floor": rng.integers(0, 6, n),
        "numberOfFloors": 6, "yearConstructed": rng.integers(1900, 2019, n), "picturecount": rng.integers(0, 30, n),
        "newlyConst": False, "balcony": True, "hasKitchen": rng.random(n) > 0.5, "lift": True, "cellar": True,
        "garden": False, "lastRefurbish": np.nan, "condition": rng.choice(["well_kept", None], n),
        "interiorQual": "normal", "typeOfFlat": "apartment", "heatingType": "central_heating",
        "rent_sqm": rent, "log_rent_sqm": np.log(rent),
    })


@pytest.fixture
def districts():
    return pd.DataFrame({"district_no": range(1, 11), "zensus_rent_sqm": 10 + 0.4 * np.arange(1, 11),
                         "density_per_ha": 50.0, "share_one_person": 0.5, "avg_household_size": 1.8,
                         "km_to_centre": np.arange(10, 0, -1, dtype=float)})


def test_listing_features(listings):
    f = listing_features(listings)
    assert f["months_since_start"].min() == 0 and f["months_since_start"].max() == 17
    assert all(str(f[c].dtype) == "category" for c in CATEGORICAL)
    assert (f["condition"] == "missing").any()


def test_metrics():
    m = models.metrics(np.array([10.0, 20.0]), np.array([12.0, 18.0]))
    assert m["MAE"] == pytest.approx(2.0) and m["MAPE_%"] == pytest.approx(15.0)


def test_models_beat_naive_out_of_time(listings, districts):
    frame = model_frame(listings, districts)
    res, test = models.out_of_time(frame)
    mae = res.set_index("model")["MAE"]
    assert set(test["date"]) == {"Feb20"}
    assert mae["Ridge regression"] < mae["District median (naive)"]
    assert mae["LightGBM"] < mae["District median (naive)"]


def test_spatial_cv_uses_unseen_districts(listings, districts):
    frame = model_frame(listings, districts)
    res = models.spatial_cv(frame).set_index("model")
    assert res.loc["Ridge regression (district features)", "MAE"] < res.loc["City median (naive)", "MAE"]


def test_shap_ranks_living_space_high(listings, districts):
    imp, shap = models.shap_importance(model_frame(listings, districts))
    assert "log_living_space" in imp["feature"].head(3).tolist()
    assert shap.shape[0] == len(listings)
