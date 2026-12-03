"""Load a trained model (see train.py) and value apartments.

    from hn.predict import Model
    m = Model.load()                      # newest models/<timestamp>/
    m.predict(pd.DataFrame([{"lat": 59.336, "lon": 18.07, "living_area": 55, "rooms": 2,
                             "monthly_fee": 3200, "floor": 3, "floors_in_building": 5}]))

    uv run --group ml hn-predict --lat 59.336 --lon 18.07 --area 55 --rooms 2 --fee 3200 --floor 3

Features are built by the same code as in training. Neighbour prices come from
the saved reference sales; the market level from the saved price index (carried
forward for dates after it ends). Values are for `date` (default today), at the
market level of the newest month in the training data.
"""

import argparse
import json
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from . import features as F

# Inputs the features read. Missing ones become NaN (detail-page fields are
# allowed to be missing, as in training).
INPUT_COLUMNS = ["lat", "lon", "living_area", "rooms", "monthly_fee", "supplemental_area",
                 "floor", "floors_in_building", "construction_year", "tenure"]
REQUIRED = ["lat", "lon", "living_area"]


class Model:
    def __init__(self, models, index: pd.Series, reference: pd.DataFrame, meta: dict):
        self.models, self.index, self.reference, self.meta = models, index, reference, meta
        self.cols = meta["feature_columns"]

    @classmethod
    def load(cls, path: Union[str, Path, None] = None, models_dir: Union[str, Path] = "models") -> "Model":
        import xgboost as xgb

        if path is None:
            runs = sorted(p for p in Path(models_dir).iterdir() if (p / "model.json").exists())
            if not runs:
                raise FileNotFoundError(f"no trained model in {models_dir}/ (run hn-train)")
            path = runs[-1]
        path = Path(path)
        meta = json.loads((path / "model.json").read_text())
        models = []
        for i in range(meta["n_models"]):
            b = xgb.Booster()
            b.load_model(str(path / f"model_{i}.json"))
            models.append(b)
        idx = pd.read_csv(path / "price_index.csv")
        index = pd.Series(idx["log_index"].to_numpy(), index=pd.PeriodIndex(idx["month"], freq="M"))
        ref = pd.read_csv(path / "reference_sales.csv", parse_dates=["sold_date"])
        m = cls(models, index, ref, meta)
        m.path = path
        return m

    def features(self, homes: pd.DataFrame, date=None) -> pd.DataFrame:
        missing = [c for c in REQUIRED if c not in homes or homes[c].isna().any()]
        if missing:
            raise ValueError(f"missing required input: {missing}")
        q = homes.copy()
        for c in INPUT_COLUMNS:
            if c not in q:
                q[c] = np.nan
            elif c != "tenure":
                q[c] = pd.to_numeric(q[c]).astype(float)  # None -> NaN
        if "sold_date" not in q:
            q["sold_date"] = pd.Timestamp(date).normalize() if date is not None else pd.Timestamp.today().normalize()
        q["final_price"] = np.nan
        # Only the reference sales the neighbour features can look at.
        first = q["sold_date"].min().to_period("M") - 12
        ref = self.reference[self.reference["sold_date"].dt.to_period("M") >= first]
        both = pd.concat([ref, q], ignore_index=True)
        X = F.build(both, index=self.index, season=self.meta.get("season", False))
        return X.iloc[len(ref):].set_index(homes.index)

    def predict(self, homes: pd.DataFrame, date=None) -> np.ndarray:
        """Predicted price in SEK for each row of `homes`."""
        import xgboost as xgb

        X = self.features(homes, date)
        d = xgb.DMatrix(X[self.cols])
        rel = np.mean([b.predict(d) for b in self.models], axis=0)
        return np.exp(rel + X[F.INDEX_LEVEL].to_numpy())


def main(argv=None):
    ap = argparse.ArgumentParser(description="Value one apartment with the newest trained model.")
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--area", type=float, required=True, help="living area, m²")
    ap.add_argument("--rooms", type=float)
    ap.add_argument("--fee", type=float, help="monthly fee, SEK")
    ap.add_argument("--floor", type=float)
    ap.add_argument("--floors-in-building", type=float)
    ap.add_argument("--construction-year", type=float)
    ap.add_argument("--date", help="valuation date, default today")
    ap.add_argument("--model", help="model directory, default the newest in models/")
    a = ap.parse_args(argv)
    home = pd.DataFrame([{
        "lat": a.lat, "lon": a.lon, "living_area": a.area, "rooms": a.rooms, "monthly_fee": a.fee,
        "floor": a.floor, "floors_in_building": a.floors_in_building, "construction_year": a.construction_year,
    }])
    m = Model.load(a.model)
    price = m.predict(home, a.date)[0]
    print(f"{price / 1e6:.2f} MSEK ({price / a.area:,.0f} kr/m²)  [model {m.path.name}]")


if __name__ == "__main__":
    main()
