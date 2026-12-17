"""Models and evaluation for cold rent per m² in Munich.

Experiments
-----------
1. Out-of-time test (RQ2): train on the first three scrape rounds (Sep 2018, May 2019, Oct 2019),
   test on the last (Feb 2020), 4–17 months after the training listings.
   Models: naive district median, ridge regression, LightGBM. All use the district as a feature.
2. District-level forecast (RQ2): aggregate the out-of-time predictions to a median per district
   and compare with the actual Feb 2020 medians.
3. Spatial cross-validation (RQ1): GroupKFold over districts, so each test fold holds districts the
   model has never seen. I replace the district indicator with district features.
4. Explanation (RQ1): SHAP values from LightGBM, and K-means segments of districts.

All my models predict log(€/m²); I report errors in €/m² after transforming back.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import BOOLEAN, CATEGORICAL, DISTRICT_NUMERIC, NUMERIC

TEST_ROUND = "Feb20"
SEED = 42
LGB_PARAMS = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=SEED, verbose=-1,
)


# ------------------------------------------------------------------ metrics

def metrics(y_true_sqm: np.ndarray, y_pred_sqm: np.ndarray) -> dict:
    err = y_pred_sqm - y_true_sqm
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true_sqm - y_true_sqm.mean()) ** 2)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(np.mean(np.abs(err) / y_true_sqm) * 100),
        "R2": float(1 - ss_res / ss_tot),
    }


# ------------------------------------------------------------------ models

def _columns(spatial: bool) -> tuple[list[str], list[str]]:
    numeric = NUMERIC + BOOLEAN + (DISTRICT_NUMERIC if spatial else [])
    categorical = CATEGORICAL + ([] if spatial else ["district_cat"])
    return numeric, categorical


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    X = frame.copy()
    X["district_cat"] = X["district_no"].astype(str).astype("category")
    return X


def ridge_model(spatial: bool = False):
    numeric, categorical = _columns(spatial)
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), categorical),
    ])
    return make_pipeline(pre, RidgeCV(alphas=np.logspace(-2, 3, 30))), numeric + categorical


def lgbm_model(spatial: bool = False):
    numeric, categorical = _columns(spatial)
    return lgb.LGBMRegressor(**LGB_PARAMS), numeric + categorical


def _fit_predict(kind: str, train: pd.DataFrame, test: pd.DataFrame, spatial: bool) -> np.ndarray:
    model, cols = (ridge_model if kind == "Ridge" else lgbm_model)(spatial)
    Xtr, Xte = _prepare(train)[cols], _prepare(test)[cols]
    if kind == "LightGBM":
        # Align category levels between train and test.
        for c in Xtr.select_dtypes("category"):
            cats = Xtr[c].cat.categories.union(Xte[c].cat.categories)
            Xtr[c] = Xtr[c].cat.set_categories(cats)
            Xte[c] = Xte[c].cat.set_categories(cats)
    model.fit(Xtr, train["log_rent_sqm"])
    return np.exp(model.predict(Xte))


# ------------------------------------------------------------------ experiments

def out_of_time(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on earlier rounds, test on the last; returns (metrics table, test predictions)."""
    train = frame[frame["date"] != TEST_ROUND]
    test = frame[frame["date"] == TEST_ROUND].copy()

    naive = train.groupby("district_no")["rent_sqm"].median()
    test["pred_naive"] = test["district_no"].map(naive)
    test["pred_ridge"] = _fit_predict("Ridge", train, test, spatial=False)
    test["pred_lgbm"] = _fit_predict("LightGBM", train, test, spatial=False)

    rows = []
    for name, col in (("District median (naive)", "pred_naive"),
                      ("Ridge regression", "pred_ridge"), ("LightGBM", "pred_lgbm")):
        rows.append({"model": name, **metrics(test["rent_sqm"].to_numpy(), test[col].to_numpy())})
    return pd.DataFrame(rows), test


def district_forecast(test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Median predicted vs actual rent per district in the test round."""
    g = test.groupby(["district_no", "district"]).agg(
        listings=("rent_sqm", "size"), actual=("rent_sqm", "median"),
        naive=("pred_naive", "median"), ridge=("pred_ridge", "median"), lgbm=("pred_lgbm", "median"),
    ).reset_index()
    rows = []
    for name, col in (("District median (naive)", "naive"), ("Ridge regression", "ridge"), ("LightGBM", "lgbm")):
        err = g[col] - g["actual"]
        rows.append({"model": name, "MAE": err.abs().mean(), "mean_error": err.mean(),
                     "MAPE_%": (err.abs() / g["actual"]).mean() * 100})
    return pd.DataFrame(rows), g


def spatial_cv(frame: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """GroupKFold by district: every test fold contains only unseen districts."""
    gkf = GroupKFold(n_splits=n_splits)
    preds = {k: np.zeros(len(frame)) for k in ("Ridge", "LightGBM")}
    naive = np.zeros(len(frame))
    for tr_idx, te_idx in gkf.split(frame, groups=frame["district_no"]):
        tr, te = frame.iloc[tr_idx], frame.iloc[te_idx]
        naive[te_idx] = tr["rent_sqm"].median()  # no location knowledge: city-wide median
        for k in preds:
            preds[k][te_idx] = _fit_predict(k, tr, te, spatial=True)
    y = frame["rent_sqm"].to_numpy()
    rows = [{"model": "City median (naive)", **metrics(y, naive)}]
    rows += [{"model": f"{'Ridge regression' if k == 'Ridge' else k} (district features)", **metrics(y, p)}
             for k, p in preds.items()]
    return pd.DataFrame(rows)


def shap_importance(frame: pd.DataFrame, spatial: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean |SHAP| per feature from LightGBM fitted on all rows (TreeSHAP via pred_contrib)."""
    model, cols = lgbm_model(spatial)
    X = _prepare(frame)[cols]
    model.fit(X, frame["log_rent_sqm"])
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    shap = pd.DataFrame(contrib, columns=cols, index=frame.index)
    imp = shap.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index()
    return imp.rename(columns={"index": "feature"}), shap


def district_segments(districts: pd.DataFrame, by_district: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """K-means on standardised district profiles (rent level, asking/existing gap, structure)."""
    t = districts.merge(by_district[["district_no", "district", "median_rent_sqm",
                                     "asking_to_existing_ratio"]], on="district_no")
    cols = ["median_rent_sqm", "asking_to_existing_ratio", "density_per_ha", "share_one_person", "km_to_centre"]
    Z = (t[cols] - t[cols].mean()) / t[cols].std()
    t["segment"] = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(Z)
    # Number segments by rent level, 1 = most expensive.
    order = t.groupby("segment")["median_rent_sqm"].mean().sort_values(ascending=False).index
    t["segment"] = t["segment"].map({s: i + 1 for i, s in enumerate(order)})
    return t.sort_values(["segment", "median_rent_sqm"], ascending=[True, False])
