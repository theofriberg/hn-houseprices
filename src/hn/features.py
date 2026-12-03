"""Feature engineering for the apartment price model.

Shared by the notebooks and the training script, so every experiment builds
features the same way.

Target: log(final_price). Prices are right-skewed and errors scale with price
(a 200k miss on a 2M flat is much worse than on a 20M one), so the model learns
relative error. Predictions are exp()'d back to SEK.

De-trending (optional, recommended): with a monthly price index (see
`fit_price_index`), the target becomes log(price) - index(month), i.e. the price
at a fixed market level, and neighbour prices are adjusted the same way. Trees
can't extrapolate a rising market; the index carries the market level instead,
and can be refreshed monthly without retraining the model. The level used for
each row is in the `index_level` column: prediction = exp(model + index_level).

Leakage rules:
  * Never use columns derived from the selling price: sqm_price,
    price_change_pct (= final vs asking).
  * asking_price is known before the sale, but whether to use it depends on the
    use case (valuing a listed home vs. any home). Off by default, see
    `use_asking_price`.
  * Neighbourhood price features only look at sales from earlier calendar months.
"""

import re
from typing import List, Optional

import numpy as np
import pandas as pd

# T-Centralen, a natural "city centre" reference point.
CENTER_LAT, CENTER_LON = 59.3313, 18.0597
KM_PER_DEG_LAT = 111.32
KM_PER_DEG_LON = 111.32 * np.cos(np.radians(CENTER_LAT))
EARTH_RADIUS_KM = 6371.0

TARGET = "log_price"
INDEX_LEVEL = "index_level"
NEVER_FEATURES = {"sqm_price", "price_change_pct", "final_price", TARGET, INDEX_LEVEL}


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str, "brf_orgnr": str}, low_memory=False)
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


# ------------------------------------------------------------- price index

def fit_price_index(df: pd.DataFrame, cell_km: float = 0.5, min_cell_sales: int = 5,
                    min_month_sales: int = 200) -> pd.Series:
    """Monthly log price index, adjusted for what sold (hedonic time-dummy regression).

    Fits log(price) ~ month + log(living area) + rooms + fee/m² + location cell
    (a ~`cell_km` grid) by least squares. The month coefficients are the market
    level for a comparable apartment in a comparable place. A plain median kr/m²
    per month would instead move whenever the mix of sold apartments changes.

    Fit it only on sales that would be known at prediction time. Returns a Series
    indexed by monthly Period, 0 at the first month with `min_month_sales` sales;
    0.05 means prices ~5% higher than then. `.attrs["n_sales"]` has counts.
    """
    d = df[df["final_price"].notna() & df["living_area"].notna() & df["lat"].notna()]
    y = np.log(d["final_price"].to_numpy())
    month = d["sold_date"].dt.to_period("M")
    months = sorted(month.unique())
    M = pd.get_dummies(pd.Categorical(month, categories=months)).to_numpy(float)

    x, yk = _xy_km(d["lat"], d["lon"])
    cell = (np.floor(x / cell_km).astype(int).astype(str) + "_"
            + np.floor(yk / cell_km).astype(int).astype(str))
    cell = cell.where(cell.map(cell.value_counts()) >= min_cell_sales, "other")
    C = pd.get_dummies(cell).to_numpy(float)

    fee_sqm = d["monthly_fee"] / d["living_area"]
    num = np.column_stack([
        np.log(d["living_area"]),
        d["rooms"].fillna(d["rooms"].median()),
        fee_sqm.fillna(fee_sqm.median()),
        fee_sqm.isna().astype(float),
    ])
    # Month and cell dummies each sum to 1, so the split of the constant between
    # them is arbitrary; lstsq picks one, and differences between months are
    # unaffected. We normalise to a reference month below.
    coef = np.linalg.lstsq(np.hstack([M, C, num]), y, rcond=None)[0]
    counts = month.value_counts()
    idx = pd.Series(coef[: len(months)], index=pd.PeriodIndex(months, freq="M"), name="log_index")
    ref = next((m for m in months if counts[m] >= min_month_sales), months[0])
    idx = idx - idx[ref]
    idx.attrs["n_sales"] = counts.reindex(months).to_dict()
    return idx


def index_level(df: pd.DataFrame, index: pd.Series, drift_months: int = 0) -> np.ndarray:
    """Index level for each row's month.

    Months after the index's last month use the last level (carry forward), or,
    with `drift_months` > 0, extend the linear trend of that many final months.
    Months before the first use the first level.
    """
    months = df["sold_date"].dt.to_period("M")
    last = index.index.max()
    rng = pd.period_range(min(months.min(), index.index.min()), max(months.max(), last), freq="M")
    full = index.reindex(rng).ffill().bfill()
    if drift_months > 0:
        tail = index.iloc[-drift_months:]
        slope = np.polyfit(np.arange(len(tail)), tail.to_numpy(), 1)[0]
        after = full.index > last
        full[after] = index[last] + slope * np.array([(m - last).n for m in full.index[after]])
    return months.map(full).astype(float).to_numpy()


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


def neighbour_price_features(df: pd.DataFrame, ks=(5, 20, 100), dist_k: int = 20,
                             lookback_months: int = 12, index: Optional[pd.Series] = None) -> pd.DataFrame:
    """Median log kr/m² of the k nearest earlier sales, at several scales.

    k=5 reads the block, k=20 the neighbourhood, k=100 the wider area; the model
    uses the differences between them too. Also returns the distance to the
    `dist_k`-th neighbour, a measure of how dense the sales are around a home.
    (Rolling evaluation: adding k=5 and k=100 to k=20 lowered median error from
    6.55% to 6.45%.)

    For a sale in month M this uses only sales from the `lookback_months` before
    M (never the same month), so it's computable at prediction time and can't
    leak the target. The first months of data get NaN, which XGBoost handles.

    With `index`, each neighbour's price is first moved to a fixed market level
    (its month's index subtracted), so a sale from 11 months ago counts at the
    same level as last month's.
    """
    from sklearn.neighbors import BallTree

    ks = sorted(ks)
    log_sqm = np.log(df["final_price"] / df["living_area"]).to_numpy()
    if index is not None:
        log_sqm = log_sqm - index_level(df, index)
    has_price = np.isfinite(log_sqm)  # rows being valued have no price; never neighbours
    coords = np.radians(df[["lat", "lon"]].to_numpy())
    month = df["sold_date"].dt.to_period("M")
    cols = [f"nbr{k}_log_sqm_median" for k in ks]
    out = pd.DataFrame(np.nan, index=df.index, columns=cols + ["nbr_dist_km"])

    for m in sorted(month.unique()):
        target_idx = np.flatnonzero(month == m)
        pool = np.flatnonzero((month < m) & (month >= m - lookback_months) & has_price)
        if len(pool) < ks[-1]:
            continue
        tree = BallTree(coords[pool], metric="haversine")
        dist, ind = tree.query(coords[target_idx], k=ks[-1])  # sorted nearest first
        vals = log_sqm[pool][ind]
        for k, col in zip(ks, cols):
            out.iloc[target_idx, out.columns.get_loc(col)] = np.median(vals[:, :k], axis=1)
        out.iloc[target_idx, out.columns.get_loc("nbr_dist_km")] = dist[:, dist_k - 1] * EARTH_RADIUS_KM
    return out


# ----------------------------------------------------------------- the rest

_ADDR_FLOOR_RE = r"(\d+(?:[.,]\d+)?)\s*(?:tr|trp|trappor?)\b"


def address_floor(street_address: pd.Series) -> pd.Series:
    """Floor from the address suffix: 'Hagagatan 16, 3 tr' -> 3, '..., BV' -> 0.

    Where both exist, it equals the detail page's floor for 94% of sales (99%
    within one floor), and it covers many sales whose detail page wasn't fetched.
    """
    s = street_address.fillna("").astype(str)
    floor = s.str.extract(_ADDR_FLOOR_RE, flags=re.IGNORECASE)[0].str.replace(",", ".").astype(float)
    ground = s.str.contains(r"\b(?:bv|bottenv)", case=False, regex=True)
    return floor.mask(ground, 0.0)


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
        floor = df["floor"]
        if "street_address" in df:  # detail page first, then the address
            floor = floor.fillna(address_floor(df["street_address"]))
        out["floor"] = floor
        out["floors_in_building"] = df["floors_in_building"]
        out["rel_floor"] = floor / df["floors_in_building"]
        out["is_top_floor"] = (floor == df["floors_in_building"]).astype(float).where(df["floors_in_building"].notna())
        out["is_ground_floor"] = (floor <= 0.5).astype(float).where(floor.notna())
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


def build(df: pd.DataFrame, index: Optional[pd.Series] = None, season: bool = False,
          use_asking_price: bool = False, neighbours: bool = True, drift_months: int = 0) -> pd.DataFrame:
    """Return a frame with all model features, TARGET and INDEX_LEVEL.

    Without `index`: target is log(price) and the time features carry the trend.
    With `index`: target is log(price) - index level and the time features are
    dropped (the index holds trend and season); `season=True` keeps month of year.
    Either way, a model's prediction in SEK is exp(prediction + X[INDEX_LEVEL]).
    """
    parts = [apartment_features(df), location_features(df)]
    if index is None:
        parts.append(time_features(df))
    elif season:
        parts.append(time_features(df)[["month_of_year"]])
    if neighbours:
        parts.append(neighbour_price_features(df, index=index))
    X = pd.concat(parts, axis=1)
    level = np.zeros(len(df)) if index is None else index_level(df, index, drift_months)
    if use_asking_price:
        X["log_asking_price"] = np.log(df["asking_price"]) - level
    X[INDEX_LEVEL] = level
    X[TARGET] = np.log(df["final_price"]) - level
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
        # median prediction/actual - 1: negative = predicts too low
        "bias_%": 100 * (np.median(p / t) - 1),
    }
