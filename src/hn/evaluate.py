"""Rolling (walk-forward) evaluation, the standard test for model changes.

The last `n_windows` × `window_months` of data are split into consecutive
windows. For each window, a model is trained on everything before it (with the
final `es_months` before the window used for early stopping), then predicts the
window. Averaging over several windows is much less noisy than one 3-month test
set, and nothing from a window or later is ever used to predict it.

Prediction modes compared for a de-trended model:
  * "no index":         the original setup, time features carry the trend.
  * "index, frozen":    index fitted on sales before the window and carried
                        forward unchanged for the whole window (worst case).
  * "index, frozen + drift": as frozen, but the last 6 months' index trend is
                        extended through the window.
  * "index, monthly refresh": the same trained model, but each month's
                        prediction uses an index refitted on all sales up to
                        the previous month (what a deployed model would do).
"""

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb

from . import features as F

DEFAULT_PARAMS = dict(
    n_estimators=5000, learning_rate=0.03, max_depth=6, min_child_weight=3,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
    tree_method="hist", early_stopping_rounds=200, eval_metric="mae",
)


def windows(df: pd.DataFrame, n_windows: int = 3, window_months: int = 3) -> List[tuple]:
    end = df["sold_date"].max() + pd.Timedelta(days=1)
    starts = [end - pd.DateOffset(months=window_months * i) for i in range(n_windows, 0, -1)]
    return [(s, s + pd.DateOffset(months=window_months) if i < n_windows - 1 else end)
            for i, s in enumerate(starts)]


def fit_models(X: pd.DataFrame, cols: Sequence[str], train: np.ndarray, es: np.ndarray,
               seeds: Sequence[int] = (0, 1), params: Optional[dict] = None) -> list:
    params = {**DEFAULT_PARAMS, **(params or {})}
    models = []
    for s in seeds:
        m = xgb.XGBRegressor(**params, random_state=s)
        m.fit(X.loc[train, cols], X.loc[train, F.TARGET],
              eval_set=[(X.loc[es, cols], X.loc[es, F.TARGET])], verbose=False)
        models.append(m)
    return models


def predict_log(models: list, X: pd.DataFrame, cols: Sequence[str], rows: np.ndarray) -> np.ndarray:
    """Log price predictions (index level added back), averaged over models."""
    rel = np.mean([m.predict(X.loc[rows, cols]) for m in models], axis=0)
    return rel + X.loc[rows, F.INDEX_LEVEL].to_numpy()


def evaluate_window(df: pd.DataFrame, start, stop, es_months: int = 2, seeds=(0, 1),
                    params: Optional[dict] = None, season: bool = False,
                    modes: Sequence[str] = ("no index", "index, frozen", "index, frozen + drift",
                                            "index, monthly refresh"),
                    drift_months: int = 6) -> Dict[str, np.ndarray]:
    """Log-price predictions for the rows in [start, stop), per mode, plus "actual"."""
    dates = df["sold_date"]
    ev = ((dates >= start) & (dates < stop)).to_numpy()
    es = ((dates >= start - pd.DateOffset(months=es_months)) & (dates < start)).to_numpy()
    train = (dates < start - pd.DateOffset(months=es_months)).to_numpy()
    out = {"actual": np.log(df.loc[ev, "final_price"].to_numpy())}

    if "no index" in modes:
        X = F.build(df)
        cols = F.feature_columns(X)
        out["no index"] = predict_log(fit_models(X, cols, train, es, seeds, params), X, cols, ev)

    if not any(m.startswith("index") for m in modes):
        return out
    index = F.fit_price_index(df[dates < start])
    X = F.build(df, index=index, season=season)
    cols = F.feature_columns(X)
    models = fit_models(X, cols, train, es, seeds, params)
    if "index, frozen" in modes:
        out["index, frozen"] = predict_log(models, X, cols, ev)
    if "index, frozen + drift" in modes:
        Xd = X.copy()
        Xd[F.INDEX_LEVEL] = F.index_level(df, index, drift_months=drift_months)
        out["index, frozen + drift"] = predict_log(models, Xd, cols, ev)
    if "index, monthly refresh" in modes:
        pred = np.full(len(df), np.nan)
        month = dates.dt.to_period("M")
        for m in sorted(month[ev].unique()):
            rows = ev & (month == m).to_numpy()
            idx_m = F.fit_price_index(df[dates < m.start_time])
            Xm = F.build(df, index=idx_m, season=season)
            pred[rows] = predict_log(models, Xm, cols, rows)
        out["index, monthly refresh"] = pred[ev]
    return out


def rolling_evaluate(df: pd.DataFrame, n_windows: int = 3, window_months: int = 3,
                     **kwargs) -> pd.DataFrame:
    """Error metrics per mode: pooled over all windows, plus MdAPE per window."""
    per_window, pooled = {}, {}
    for i, (start, stop) in enumerate(windows(df, n_windows, window_months)):
        res = evaluate_window(df, start, stop, **kwargs)
        actual = res.pop("actual")
        for mode, pred in res.items():
            pooled.setdefault(mode, ([], []))
            pooled[mode][0].append(actual)
            pooled[mode][1].append(pred)
            per_window.setdefault(mode, {})[f"MdAPE_w{i + 1}"] = F.report(actual, pred)["MdAPE_%"]
    rows = {}
    for mode, (a, p) in pooled.items():
        r = F.report(np.concatenate(a), np.concatenate(p))
        rows[mode] = {k: r[k] for k in ("MdAPE_%", "within_10%", "bias_%")} | per_window[mode]
    return pd.DataFrame(rows).T
