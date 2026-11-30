"""Feature engineering for the apartment price model.

Shared by the notebooks and the training script, so every experiment builds
features the same way.

Target: log(final_price). Prices are right-skewed and errors scale with price
(a 200k miss on a 2M flat is much worse than on a 20M one), so the model learns
relative error. Predictions are exp()'d back to SEK.

Leakage rules:
  * Never use columns derived from the selling price: sqm_price,
    price_change_pct (= final vs asking).
  * asking_price is known before the sale, but whether to use it depends on the
    use case (valuing a listed home vs. any home). Off by default, see
    `use_asking_price`.
  * Neighbourhood price features only look at sales from earlier calendar months.
"""

from typing import List, Optional

import numpy as np
import pandas as pd

# T-Centralen, a natural "city centre" reference point.
CENTER_LAT, CENTER_LON = 59.3313, 18.0597
KM_PER_DEG_LAT = 111.32
KM_PER_DEG_LON = 111.32 * np.cos(np.radians(CENTER_LAT))
EARTH_RADIUS_KM = 6371.0

TARGET = "log_price"
NEVER_FEATURES = {"sqm_price", "price_change_pct", "final_price", TARGET}


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str, "brf_orgnr": str})
    df["sold_date"] = pd.to_datetime(df["sold_date"])
    df = df.sort_values("sold_timestamp").reset_index(drop=True)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that can't be modelled or are obvious data errors."""
    df = df.copy()
    n0 = len(df)
    df = df[df["final_price"].notna() & df["living_area"].notna() & (df["living_area"] > 0)]
    sqm = df["final_price"] / df["living_area"]
    # kr/m² outside this range in innerstad is almost certainly a typo or a non-market sale
    df = df[(sqm > 30_000) & (sqm < 400_000)]
    df = df[(df["living_area"] >= 10) & (df["living_area"] <= 400)]
    df = df.drop_duplicates("id")
    df.attrs["n_dropped"] = n0 - len(df)
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ location

def _xy_km(lat, lon):
    return (lon - CENTER_LON) * KM_PER_DEG_LON, (lat - CENTER_LAT) * KM_PER_DEG_LAT


def location_features(df: pd.DataFrame, rotations=(15, 30, 45, 60)) -> pd.DataFrame:
    """Coordinates as km from the centre, plus rotated axes.

    Trees split on one axis at a time, so they cut the map into north-south and
    east-west rectangles. Rotated copies of the coordinates let them make
    diagonal cuts too, which usually lowers error on spatial data for free.
    """
    x, y = _xy_km(df["lat"], df["lon"])
    out = pd.DataFrame(index=df.index)
    out["x_km"], out["y_km"] = x, y
    out["dist_center_km"] = np.hypot(x, y)
    out["bearing"] = np.degrees(np.arctan2(y, x))
    for a in rotations:
        r = np.radians(a)
        out[f"rot{a}_x"] = x * np.cos(r) - y * np.sin(r)
        out[f"rot{a}_y"] = x * np.sin(r) + y * np.cos(r)
    return out


def neighbour_price_features(df: pd.DataFrame, k: int = 20, lookback_months: int = 12) -> pd.DataFrame:
    """Median log kr/m² of the k nearest earlier sales, and how far away they are.

    For a sale in month M this uses only sales from the `lookback_months` before
    M (never the same month), so it's computable at prediction time and can't
    leak the target. The first months of data get NaN, which XGBoost handles.
    """
    from sklearn.neighbors import BallTree

    log_sqm = np.log(df["final_price"] / df["living_area"])
    coords = np.radians(df[["lat", "lon"]].to_numpy())
    month = df["sold_date"].dt.to_period("M")
    out = pd.DataFrame(index=df.index, columns=["nbr_log_sqm_median", "nbr_dist_km"], dtype=float)

    for m in sorted(month.unique()):
        target_idx = np.flatnonzero(month == m)
        pool = np.flatnonzero((month < m) & (month >= m - lookback_months))
        if len(pool) < k:
            continue
        tree = BallTree(coords[pool], metric="haversine")
        dist, ind = tree.query(coords[target_idx], k=k)
        vals = log_sqm.to_numpy()[pool][ind]
        out.iloc[target_idx, 0] = np.median(vals, axis=1)
        out.iloc[target_idx, 1] = dist[:, -1] * EARTH_RADIUS_KM  # distance to k-th neighbour
    return out


# ----------------------------------------------------------------- the rest

def apartment_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["living_area"] = df["living_area"]
    out["log_living_area"] = np.log(df["living_area"])
    out["supplemental_area"] = df["supplemental_area"].fillna(0)
    out["rooms"] = df["rooms"]
    out["area_per_room"] = df["living_area"] / df["rooms"]
    out["monthly_fee"] = df["monthly_fee"]
    out["fee_per_sqm"] = df["monthly_fee"] / df["living_area"]

    # Detail-page fields: NaN where the page wasn't fetched; XGBoost learns a
    # default direction for missing values.
    if "floor" in df:
        out["floor"] = df["floor"]
        out["floors_in_building"] = df["floors_in_building"]
        out["rel_floor"] = df["floor"] / df["floors_in_building"]
        out["is_top_floor"] = (df["floor"] == df["floors_in_building"]).astype(float).where(df["floors_in_building"].notna())
        out["is_ground_floor"] = (df["floor"] <= 0.5).astype(float).where(df["floor"].notna())
    if "construction_year" in df:
        out["construction_year"] = df["construction_year"]
    if "tenure" in df:
        out["is_tenant_ownership"] = (df["tenure"] == "TENANT_OWNERSHIP").astype(float).where(df["tenure"].notna())
    return out


def time_features(df: pd.DataFrame, origin: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Months since the start of the data (market trend) and month of year (season).

    Trees can't extrapolate: for dates after the training data, the model uses
    the last trend level it saw. Fine for short horizons; for long ones,
    consider de-trending the target with a price index instead.
    """
    origin = origin or pd.Timestamp("2023-11-01")
    out = pd.DataFrame(index=df.index)
    out["months_since_start"] = (df["sold_date"] - origin).dt.days / 30.44
    out["month_of_year"] = df["sold_date"].dt.month
    return out


def build(df: pd.DataFrame, use_asking_price: bool = False, neighbours: bool = True) -> pd.DataFrame:
    """Return a frame with all model features plus TARGET."""
    parts = [apartment_features(df), location_features(df), time_features(df)]
    if neighbours:
        parts.append(neighbour_price_features(df))
    X = pd.concat(parts, axis=1)
    if use_asking_price:
        X["log_asking_price"] = np.log(df["asking_price"])
    X[TARGET] = np.log(df["final_price"])
    return X


def feature_columns(X: pd.DataFrame) -> List[str]:
    return [c for c in X.columns if c not in NEVER_FEATURES]


def time_split(df: pd.DataFrame, valid_months: int = 3, test_months: int = 3):
    """Boolean masks (train, valid, test): the last months are held out, in order.

    A random split would let the model see sales from the same week and building
    as the ones it's tested on, which overstates accuracy.
    """
    end = df["sold_date"].max()
    test_start = end - pd.DateOffset(months=test_months)
    valid_start = test_start - pd.DateOffset(months=valid_months)
    train = df["sold_date"] < valid_start
    valid = (df["sold_date"] >= valid_start) & (df["sold_date"] < test_start)
    test = df["sold_date"] >= test_start
    return train.to_numpy(), valid.to_numpy(), test.to_numpy()


def report(y_true_log, y_pred_log) -> dict:
    """Errors in SEK terms, from log-space predictions."""
    t, p = np.exp(y_true_log), np.exp(y_pred_log)
    ape = np.abs(p - t) / t
    return {
        "MdAPE_%": 100 * np.median(ape),
        "MAPE_%": 100 * np.mean(ape),
        "within_5%": 100 * np.mean(ape <= 0.05),
        "within_10%": 100 * np.mean(ape <= 0.10),
        "MAE_kSEK": np.mean(np.abs(p - t)) / 1000,
    }
