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

Training data is de-noised by default with `residual_filter()` (drops sales
whose price is >42% above / >30% below an out-of-fold prediction); pass
`train_filter=None` to train on everything.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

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


def oof_residuals(X: pd.DataFrame, cols: Sequence[str], rows: np.ndarray, n_folds: int = 5,
                  n_estimators: int = 600, seed: int = 0) -> np.ndarray:
    """Out-of-fold log residuals (actual - predicted) for `rows`, NaN elsewhere.

    Random K folds over the rows; each fold is predicted by a model trained on
    the others. Independent of the main model's hyperparameters, so it can be
    computed once and reused for any filter threshold.
    """
    resid = np.full(len(X), np.nan)
    idx = np.flatnonzero(rows)
    folds = np.random.default_rng(seed).permutation(len(idx)) % n_folds
    for k in range(n_folds):
        fit_rows, hold = idx[folds != k], idx[folds == k]
        m = xgb.XGBRegressor(n_estimators=n_estimators, learning_rate=0.05, max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", random_state=seed)
        m.fit(X.iloc[fit_rows][cols], X.iloc[fit_rows][F.TARGET])
        resid[hold] = X.iloc[hold][F.TARGET].to_numpy() - m.predict(X.iloc[hold][cols])
    return resid


def residual_filter(threshold: float = 0.35, n_folds: int = 5, n_estimators: int = 600,
                    seed: int = 0) -> Callable:
    """Training-row filter: drop sales whose price is far from what a model
    trained on the other sales predicts (cross-validated noise filtering).

    Out-of-fold predictions (see `oof_residuals`) over the candidate training
    rows; rows with |log residual| > `threshold` are dropped. 0.35 means more
    than 1.42x the prediction (42% above) or below 0.70x (30% below). Mostly data
    errors and sales on unusual terms; ~0.5% of rows. Single pass: flag once,
    then the real model trains on the rest. Only ever applied to training /
    early-stopping rows, never to evaluation rows.

    Rolling evaluation (index, frozen; 11k detail pages): median error
    5.95% -> 5.87%, within 10% 73.6% -> 74.1%, better in all three windows.
    Stricter thresholds (0.25, 0.18) remove legitimate sales and help less;
    pseudo-Huber / absolute-error losses were worse than no filtering.
    The number dropped in the last call is in `.n_dropped`.
    """
    def f(df, X, cols, rows):
        resid = oof_residuals(X, cols, rows, n_folds, n_estimators, seed)
        keep = ~(np.abs(resid) > threshold)  # NaN (rows not checked) -> keep
        f.n_dropped = int((~keep).sum())
        return keep
    f.n_dropped = 0
    return f


# The default de-noising filter for training data.
DEFAULT_TRAIN_FILTER = residual_filter(0.35)


def predict_log(models: list, X: pd.DataFrame, cols: Sequence[str], rows: np.ndarray) -> np.ndarray:
    """Log price predictions (index level added back), averaged over models."""
    rel = np.mean([m.predict(X.loc[rows, cols]) for m in models], axis=0)
    return rel + X.loc[rows, F.INDEX_LEVEL].to_numpy()


def evaluate_window(df: pd.DataFrame, start, stop, es_months: int = 2, seeds=(0, 1),
                    params: Optional[dict] = None, season: bool = False,
                    modes: Sequence[str] = ("no index", "index, frozen", "index, frozen + drift",
                                            "index, monthly refresh"),
                    drift_months: int = 6,
                    train_filter: Optional[Callable] = DEFAULT_TRAIN_FILTER) -> Dict[str, np.ndarray]:
    """Log-price predictions for the rows in [start, stop), per mode, plus "actual".

    `train_filter(df, X, cols, rows) -> keep mask` drops training and
    early-stopping rows (default: `residual_filter(0.35)`; None = keep all).
    Evaluation rows are never dropped.
    """
    dates = df["sold_date"]
    ev = ((dates >= start) & (dates < stop)).to_numpy()
    es0 = ((dates >= start - pd.DateOffset(months=es_months)) & (dates < start)).to_numpy()
    train0 = (dates < start - pd.DateOffset(months=es_months)).to_numpy()
    out = {"actual": np.log(df.loc[ev, "final_price"].to_numpy())}

    def masks(X, cols):
        if train_filter is None:
            return train0, es0
        keep = train_filter(df, X, cols, train0 | es0)
        return train0 & keep, es0 & keep

    if "no index" in modes:
        X = F.build(df)
        cols = F.feature_columns(X)
        train, es = masks(X, cols)
        out["no index"] = predict_log(fit_models(X, cols, train, es, seeds, params), X, cols, ev)

    if not any(m.startswith("index") for m in modes):
        return out
    index = F.fit_price_index(df[dates < start])
    X = F.build(df, index=index, season=season)
    cols = F.feature_columns(X)
    train, es = masks(X, cols)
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


@dataclass
class Window:
    """One evaluation window with everything that doesn't depend on the model's
    hyperparameters precomputed (features, index, de-noise residuals), so many
    hyperparameter trials can reuse it. Prediction mode: "index, frozen"."""
    X: pd.DataFrame
    cols: List[str]
    train: np.ndarray
    es: np.ndarray
    ev: np.ndarray
    resid: Optional[np.ndarray]  # OOF residuals over train | es, None = no de-noising

    @property
    def actual(self) -> np.ndarray:
        return (self.X.loc[self.ev, F.TARGET] + self.X.loc[self.ev, F.INDEX_LEVEL]).to_numpy()

    def masks(self, threshold: Optional[float]):
        if self.resid is None or threshold is None:
            return self.train, self.es
        keep = ~(np.abs(self.resid) > threshold)
        return self.train & keep, self.es & keep

    def fit_predict(self, params: Optional[dict] = None, threshold: Optional[float] = 0.35,
                    seeds: Sequence[int] = (0,)):
        """Train on the window's past and predict it. Returns (log predictions,
        number of trees each model used after early stopping)."""
        train, es = self.masks(threshold)
        models = fit_models(self.X, self.cols, train, es, seeds, params)
        return predict_log(models, self.X, self.cols, self.ev), [m.best_iteration + 1 for m in models]


def prepare_window(df: pd.DataFrame, start, stop, es_months: int = 2, season: bool = False,
                   denoise: bool = True) -> Window:
    """Build the window [start, stop): index fitted on sales before `start`,
    training rows before the last `es_months` months, those months for early
    stopping. Same split as `evaluate_window`."""
    dates = df["sold_date"]
    ev = ((dates >= start) & (dates < stop)).to_numpy()
    es = ((dates >= start - pd.DateOffset(months=es_months)) & (dates < start)).to_numpy()
    train = (dates < start - pd.DateOffset(months=es_months)).to_numpy()
    X = F.build(df, index=F.fit_price_index(df[dates < start]), season=season)
    cols = F.feature_columns(X)
    resid = oof_residuals(X, cols, train | es) if denoise else None
    return Window(X, cols, train, es, ev, resid)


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
        rows[mode] = {k: r[k] for k in ("MdAPE_%", "MAPE_%", "within_10%", "bias_%")} | per_window[mode]
    return pd.DataFrame(rows).T
