"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

# Kaggle "Apartment rental offers in Germany" (ImmoScout24 scrape)
# https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany
KAGGLE_FILE = RAW / "immo_data.csv"
MUNICH_STATE = "Bayern"
MUNICH_CITY = "München"

# The four scrape rounds in the Kaggle file, mapped to the first day of the month.
SCRAPE_DATES = {
    "Sep18": "2018-09-01",
    "May19": "2019-05-01",
    "Oct19": "2019-10-01",
    "Feb20": "2020-02-01",
}

# Columns I keep from the 49 in immo_data.csv (I drop the free-text columns to save memory).
KAGGLE_COLUMNS = [
    "scoutId", "regio1", "regio2", "regio3", "geo_plz", "date",
    "baseRent", "totalRent", "serviceCharge", "heatingCosts",
    "livingSpace", "noRooms", "floor", "numberOfFloors",
    "yearConstructed", "lastRefurbish", "newlyConst",
    "condition", "interiorQual", "typeOfFlat", "heatingType",
    "energyEfficiencyClass", "balcony", "hasKitchen", "lift",
    "cellar", "garden", "petsAllowed", "picturecount",
]

# Munich bounding box (WGS84) used to cut the Zensus 2022 grid down to the city.
# I then assign grid cells to districts exactly if a district GeoJSON is supplied.
MUNICH_BBOX_WGS84 = {"lon_min": 11.36, "lon_max": 11.73, "lat_min": 48.06, "lat_max": 48.25}

# My plausibility limits for cleaning (explained in my report).
LIMITS = {
    "living_space": (10, 400),      # m²
    "base_rent": (100, 20_000),     # € per month, cold
    "rent_sqm": (5, 60),            # € per m²
    "year_constructed": (1800, 2021),
}

# Sanity check: Zensus 2022 average existing net cold rent for Munich (€/m²).
ZENSUS_2022_MUNICH_AVG_RENT = 12.89
