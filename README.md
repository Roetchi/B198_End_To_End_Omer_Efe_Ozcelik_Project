# Munich rent forecast

B198 End-to-End Project, Gisma University of Applied Sciences. Author: Ömer Efe Özçelik (GH1040263)

In this project I forecast cold rent per m² (Kaltmiete) for each of the 25 districts (Stadtbezirke) of Munich. This repo contains the entire process:

1. I fetch the underlying data,
2. isolate the Munich entries,
3. clean them,
4. assign each entry to a district,
5. create features around this,
6. train and test models on this, and
7. then produce all tables and figures used in the resulting report.

## Research questions

1. What characteristics of a district (type, location, socio-economic profile etc) best account for the variation in rent per m2 across Munich?
2. Can ML predict rent per m2 at district level for the next few quarters (1-4)?

## Data

I only use publicly available data. `python -m src.download` downloads it into `data/raw/`. I don't check these into git as the file on Kaggle is 285MB.

| File | Source | What I use |
| --- | --- | --- |
| `immo_data.csv` | Kaggle, [Apartment rental offers in Germany](https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany) (ImmoScout24 scrape, Sep 2018 – Feb 2020) | 4,383 listings with `regio1 = Bayern` and `regio2 = München` |
| `Zensus2022_Durchschn_Nettokaltmiete_Anzahl_der_Wohnungen_100m-Gitter.csv` | Destatis, [Zensus 2022 grid data](https://www.destatis.de/DE/Themen/Gesellschaft-Umwelt/Bevoelkerung/Zensus2022/_publikationen.html), "Durchschnittliche Nettokaltmiete und Anzahl der Wohnungen" | 13,608 cells of 100 m with the average existing rent and number of flats |
| `stadtbezirke.geojson` | City of Munich geoportal, [Stadtbezirke](https://opendata.muenchen.de/dataset/vablock_stadtbezirke_opendata) (WFS) | Boundaries of the 25 districts |
| `bevolkerung_bezirke_neu.csv` | [opendata.muenchen.de](https://opendata.muenchen.de/dataset/bevoelkerung-stadtbezirken), population by district (31 Dec 2024) | Population, area, population density |
| `privathaushalte_stadtbezirke2024.csv` | [opendata.muenchen.de](https://opendata.muenchen.de/dataset/privathaushalte-in-den-stadtbezirken), households by district (2024) | Households, average size, share of one-person households |
| GENESIS table 61111 (optional) | GENESIS-Online, net cold rent index, exported as **CSV (flat)** | Monthly rent trend for Bavaria |

## How to run it

```bash
pip install -r requirements.txt
python -m src.download          # about 380 MB
python -m src.pipeline          # extract, clean, district features, EDA
python -m src.run_models        # models, evaluation, SHAP, segments, figures
pytest                          # my tests run on small made-up files, no download needed
```

## What I found in the data

- **Number of listings:** There are 4383 in the Kaggle file. I filter this down to 4345 based on some criteria (I've logged the 38 I remove in cleaning_log.csv). I've associated each of these with a district based on the neighborhood listed.
- **I test this association:** I've associated the relevant census grid cells with districts and looked at the average rent for those cells. This is 12.88 €/m2. The Zensus 2022 figure for Munich is 12.89 €/m2 so this seems reasonable.
- **Median asking rent:** This is 21.54 €/m2. Varies widely by district, from 17.62 €/m2 in Aubing-Lochhausen-Langwied to 27.50 €/m2 in Altstadt-Lehel.
- **Comparison to rent on existing leases:** Asking rents appear to be between 1.38 and 1.96 times the census figure. On average (median) 1.65x. There is a huge variation in this factor by district.
- **Historical:** The median above has moved from 20.00 €/m2 (Sep 2018) to 22.92 €/m2 (Feb 2020) over the 4 stages of scraping these listings. I haven't tried to account for the different types of flats listed at these different times.
- **Flat size:** Smaller flats obviously cost significantly more per m2. Some tiny flats hit the ceiling at 60 €/m2 which I suspect are furnished, but can't tell from the data.

## Model results

I want to predict log(cold rent per m2). I report results in € per m2 (back transformed).

Test out of sample. I train on Sep 18, May 19 and Oct 19 (3022 listings) and test on Feb 20 (1323 listings).

| Model | MAE | RMSE | MAPE | R² |
| --- | --- | --- | --- | --- |
| District median (naive) | 5.74 | 8.05 | 22.4% | 0.02 |
| Ridge regression | 3.83 | 5.28 | 16.2% | 0.58 |
| LightGBM | 3.30 | 4.64 | 13.9% | 0.67 |

At district level, median result for each district in Feb 2020. MAE is 1.30 €/m2 (5.6%) compared to 1.99 €/m2 for a naive forecast. It forecasts too low in 20 of 25 districts as tree models can't extrapolate an existing trend beyond the sample period.

I do cross-validation by grouping five folds by district, so each test fold holds only districts the model has not seen. MAE for LightGBM including district features is 3.24 €/m2 (R2 is 0.64). Median for the city is 5.71 €/m2.

Key predictors (SHAP): amount of living space, current rent level of the district, number of photos, % 1 person households, type, age and condition of building and heating.

## What my code produces

`python -m src.pipeline` writes these tables to `data/processed/`:

- `munich_listings_raw.csv`: all Munich listings with the 29 columns I use, plus the scrape date
- `munich_listings_clean.csv`: the cleaned listings, with `rent_sqm`, `log_rent_sqm`, `district_no`, `district` and `quarter`
- `cleaning_log.csv`: how many rows each cleaning rule removed
- `unmatched_neighbourhoods.csv`: neighbourhood names I couldn't match to a district (empty on the current data). New names can be added to `EXTRA_ALIASES` in `src/districts.py`.
- `munich_zensus2022_rent_by_district.csv`: average existing rent per district, weighted by number of flats
- `munich_rent_by_district.csv`: median asking rent per district next to the Zensus existing rent, with their ratio
- `munich_rent_by_scrape_round.csv`: median rent for each of the four scrape rounds
- `munich_district_features.csv`: population, density and household figures for each district

`python -m src.run_models` writes these tables:

- `results_out_of_time.csv`: model errors on the Feb 2020 listings
- `results_district_forecast.csv`: model errors on the district medians for Feb 2020
- `results_spatial_cv.csv`: model errors on unseen districts
- `shap_importance.csv`: average SHAP value for each feature
- `district_segments.csv`: the K-means segment of each district

The two commands write these charts to `reports/figures/`:

- `rent_by_district.png`
- `rent_distribution.png`
- `rent_vs_living_space.png`
- `map_median_rent.png`
- `map_asking_existing_ratio.png`
- `district_forecast_feb2020.png`
- `shap_importance.png`

## Layout

```
src/
  config.py                   paths, column list, cleaning limits
  download.py                 fetches all raw inputs
  districts.py                the 25 Stadtbezirke and neighbourhood matching
  extract_kaggle.py           Munich rows from immo_data.csv
  extract_destatis.py         Zensus 2022 grid + GENESIS flat CSV
  extract_munich_opendata.py  district population and households
  clean.py                    cleaning rules with a log
  eda.py                      summary tables and charts
  pipeline.py                 runs the data stage
  features.py                 listing and district features
  models.py                   baselines, ridge, LightGBM, out-of-time test, spatial CV, SHAP, K-means
  run_models.py               runs all experiments, writes results and figures
tests/                        pytest, on small made-up files
data/raw/                     downloads (not committed)
data/processed/               result tables (the three large intermediate files are not committed)
reports/figures/              charts
```
