"""Tune, evaluate and train the price model, then save it to models/<timestamp>/.

    uv run --group ml hn-train                   # default params (or the study's best, if one exists)
    uv run --group ml hn-train --trials 60       # run 60 more Optuna trials first (resumable)
    uv run --group ml hn-train --no-tune         # ignore any study, use DEFAULT_PARAMS

How the data is used (oldest left, newest right):

    | training history ............ | tuning windows (3 x 3 mo) | holdout (3 mo) |

  1. Tuning: each trial trains on everything before a tuning window and
     predicts it ("index, frozen" mode, one seed). The objective is the mean
     |log error| pooled over the windows. The holdout is never seen here.
  2. Holdout: the chosen settings are trained on everything before the holdout
     and scored on it once. This is the number to quote; the tuning score is
     optimistic because the settings were picked to suit those windows.
  3. Final model: trained on all data, including the holdout, with the tree
     count taken from early stopping in step 1 (x1.1 for the extra data).

The study lives in models/tuning.db. Everything per window that doesn't depend
on the hyperparameters (features, price index, de-noise residuals) is computed
once per run and shared by all trials.
"""

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from . import evaluate as E
from . import features as F
from . import interval as I

DEFAULT_DATA = Path("data/stockholm_innerstad_lagenheter.csv")
DEFAULT_OUT = Path("models")
DEFAULT_THRESHOLD = 0.35

# Hyperparameters searched (learning rate is fixed; early stopping picks the
# number of trees). The de-noise threshold is tuned alongside them.
DEFAULT_TRIAL = dict(max_depth=6, min_child_weight=3.0, subsample=0.8, colsample_bytree=0.8,
                     reg_lambda=1.0, reg_alpha=1e-3, gamma=0.0, denoise_threshold=DEFAULT_THRESHOLD)
# Columns the model needs from past sales at prediction time (neighbour features).
REFERENCE_COLUMNS = ["sold_date", "lat", "lon", "final_price", "living_area"]


def suggest(trial) -> dict:
    return dict(
        max_depth=trial.suggest_int("max_depth", 3, 10),
        min_child_weight=trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        gamma=trial.suggest_float("gamma", 0.0, 0.5),
        denoise_threshold=trial.suggest_float("denoise_threshold", 0.25, 0.6),
    )


def split_settings(settings: dict):
    """(xgboost params, de-noise threshold) from a flat settings dict."""
    params = dict(settings)
    return params, params.pop("denoise_threshold", DEFAULT_THRESHOLD)


def score(wins: List[E.Window], settings: dict, trial=None, keep_predictions: bool = False):
    """Pooled error over the tuning windows. Reports after each window so a
    pruner can stop a bad trial early."""
    import optuna

    params, threshold = split_settings(settings)
    actual, pred, known, trees = [], [], [], []
    for i, w in enumerate(wins):
        p, n = w.fit_predict(params, threshold)
        actual.append(w.actual)
        pred.append(p)
        known.append(I.floor_known(w.X.loc[w.ev]))
        trees += n
        mae = float(np.mean(np.abs(np.concatenate(pred) - np.concatenate(actual))))
        if trial is not None:
            trial.report(mae, i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    rep = F.report(np.concatenate(actual), np.concatenate(pred))
    out = {"log_mae": mae, "MdAPE_%": rep["MdAPE_%"], "within_10%": rep["within_10%"],
           "bias_%": rep["bias_%"], "n_trees": int(round(np.mean(trees)))}
    if not keep_predictions:
        return out
    return out, {"pred": np.concatenate(pred), "actual": np.concatenate(actual), "known": np.concatenate(known)}


def tune(wins, n_trials: int, storage: Path, study_name: str, fingerprint: str, seed: int = 0):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        storage=f"sqlite:///{storage}", study_name=study_name, direction="minimize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=15),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=0))
    old = study.user_attrs.get("data")
    if old and old != fingerprint:
        print(f"WARNING: study '{study_name}' was run on different data ({old}); "
              f"scores are not comparable. Use --study to start a new one.")
    study.set_user_attr("data", fingerprint)
    if not study.trials:
        study.enqueue_trial(DEFAULT_TRIAL)  # trial 0 = current defaults, the baseline to beat

    def objective(trial):
        res = score(wins, suggest(trial), trial)
        for k, v in res.items():
            trial.set_user_attr(k, v)
        return res["log_mae"]

    def log(study, trial):
        if trial.state.name == "PRUNED":
            print(f"  trial {trial.number:3d}  pruned after {len(trial.intermediate_values)} window(s)")
        elif trial.state.name == "COMPLETE":
            a = trial.user_attrs
            best = " *" if study.best_trial.number == trial.number else ""
            print(f"  trial {trial.number:3d}  log MAE {trial.value:.4f}  MdAPE {a['MdAPE_%']:.2f}%  "
                  f"trees {a['n_trees']}{best}")

    if n_trials > 0:
        print(f"Tuning: {n_trials} trials (study '{study_name}', {len(study.trials)} done before)")
        study.optimize(objective, n_trials=n_trials, callbacks=[log])
    return study


def fingerprint(path: Path, df: pd.DataFrame) -> str:
    h = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return f"{len(df)} rows, {df.sold_date.min():%Y-%m-%d}..{df.sold_date.max():%Y-%m-%d}, sha {h}"


def fit_final(df: pd.DataFrame, params: dict, threshold: Optional[float], n_trees: int, seeds):
    import xgboost as xgb

    index = F.fit_price_index(df)
    X = F.build(df, index=index)
    cols = F.feature_columns(X)
    rows = np.ones(len(df), dtype=bool)
    keep = rows if threshold is None else ~(np.abs(E.oof_residuals(X, cols, rows)) > threshold)
    p = {**E.DEFAULT_PARAMS, **params, "n_estimators": n_trees, "early_stopping_rounds": None}
    models = []
    for s in seeds:
        m = xgb.XGBRegressor(**p, random_state=s)
        m.fit(X.loc[keep, cols], X.loc[keep, F.TARGET], verbose=False)
        models.append(m)
    return models, index, cols, int((~keep).sum())


def save(out_dir: Path, models, index, cols, df, meta: dict):
    out_dir.mkdir(parents=True)
    for i, m in enumerate(models):
        m.get_booster().save_model(str(out_dir / f"model_{i}.json"))
    index.rename_axis("month").to_frame().to_csv(out_dir / "price_index.csv")
    df[REFERENCE_COLUMNS].to_csv(out_dir / "reference_sales.csv", index=False)
    (out_dir / "model.json").write_text(json.dumps({"feature_columns": cols, **meta}, indent=2, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--trials", type=int, default=0, help="Optuna trials to run now (default 0)")
    ap.add_argument("--study", default="xgb", help="study name in <out>/tuning.db")
    ap.add_argument("--no-tune", action="store_true", help="ignore the study and use DEFAULT_PARAMS")
    ap.add_argument("--holdout-months", type=int, default=3)
    ap.add_argument("--windows", type=int, default=3, help="number of tuning windows")
    ap.add_argument("--window-months", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=2, help="models averaged in the holdout and final model")
    ap.add_argument("--no-save", action="store_true", help="tune/evaluate only")
    args = ap.parse_args(argv)

    t0 = time.time()
    df = F.clean(F.load(args.data))
    fp = fingerprint(args.data, df)
    print(f"Data: {fp}")
    end = df["sold_date"].max() + pd.Timedelta(days=1)
    holdout_start = end - pd.DateOffset(months=args.holdout_months)
    tune_df = df[df["sold_date"] < holdout_start].reset_index(drop=True)
    seeds = tuple(range(args.seeds))

    # ---- 1. tuning windows (prepared once, reused by every trial)
    print(f"Preparing {args.windows} tuning windows before {holdout_start:%Y-%m-%d} ...")
    wins = [E.prepare_window(tune_df, s, e) for s, e in E.windows(tune_df, args.windows, args.window_months)]

    args.out.mkdir(parents=True, exist_ok=True)
    db = args.out / "tuning.db"
    study = None
    if not args.no_tune and (args.trials > 0 or db.exists()):
        study = tune(wins, args.trials, db, args.study, fp)
        done = [t for t in study.trials if t.state.name == "COMPLETE"]
        if not done:
            study = None
    if study is not None:
        best = study.best_trial
        settings = {**DEFAULT_TRIAL, **best.params}
        tuning = dict(best.user_attrs, trial=best.number, n_complete=len(done))
        base = next((t for t in done if t.number == 0), None)
        print(f"Best: trial {best.number} of {len(done)} complete: log MAE {best.value:.4f}, "
              f"MdAPE {tuning['MdAPE_%']:.2f}%"
              + (f" (defaults: {base.value:.4f}, {base.user_attrs['MdAPE_%']:.2f}%)" if base else ""))
    else:
        settings = dict(DEFAULT_TRIAL)
    print("Settings:", json.dumps(settings))
    print("Scoring them on the tuning windows ...")
    scored, oot = score(wins, settings, keep_predictions=True)
    if study is None:
        tuning = scored
    print(f"Tuning windows: log MAE {scored['log_mae']:.4f}, MdAPE {scored['MdAPE_%']:.2f}%")
    params, threshold = split_settings(settings)

    # ---- 2. holdout, scored once
    print(f"Holdout {holdout_start:%Y-%m-%d}..{end:%Y-%m-%d} ...")
    res = E.evaluate_window(df, holdout_start, end, params=params, seeds=seeds,
                            modes=("index, frozen", "index, monthly refresh"),
                            train_filter=E.residual_filter(threshold))
    actual = res.pop("actual")
    holdout = {mode: F.report(actual, pred) for mode, pred in res.items()}
    print(pd.DataFrame(holdout).T[["MdAPE_%", "MAPE_%", "within_10%", "bias_%"]].round(2).to_string())

    # ---- prediction intervals: calibrated on the tuning windows, checked on
    # the holdout, then refitted on both for the saved model
    ho = (df["sold_date"] >= holdout_start).to_numpy()
    ho_known = I.floor_known(F.apartment_features(df[ho]))
    ho_pred = res["index, frozen"]
    cov = I.coverage(I.fit(oot["pred"], oot["actual"], oot["known"]), ho_pred, actual, ho_known)
    interval = I.fit(np.concatenate([oot["pred"], ho_pred]), np.concatenate([oot["actual"], actual]),
                     np.concatenate([oot["known"], ho_known]))
    holdout["interval_coverage"] = cov
    print(f"95% interval: holdout coverage {100 * cov:.1f}% (calibrated on the tuning windows); "
          f"range " + ", ".join(f"{100 * np.expm1(g['lo']):+.0f}/{100 * np.expm1(g['hi']):+.0f}%"
                                for g in interval["groups"]))

    # ---- 3. final model on everything
    n_trees = int(round(tuning["n_trees"] * 1.1))
    print(f"Final model on all {len(df)} sales, {n_trees} trees x {len(seeds)} seeds ...")
    models, index, cols, n_dropped = fit_final(df, params, threshold, n_trees, seeds)
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"), "data": fp,
        "settings": settings, "params": {**E.DEFAULT_PARAMS, **params, "n_estimators": n_trees},
        "n_models": len(models), "n_denoised": n_dropped, "season": False,
        "tuning": tuning, "holdout": {"start": holdout_start, "end": end, **holdout},
        "interval": interval,
    }
    if not args.no_save:
        out_dir = args.out / datetime.now().strftime("%Y%m%d-%H%M%S")
        save(out_dir, models, index, cols, df, meta)
        print(f"Saved {out_dir}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
