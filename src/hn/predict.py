"""Load a trained model (see train.py) and value apartments.

    from hn.predict import Model
    m = Model.load()                      # newest models/<timestamp>/
    m.predict(pd.DataFrame([{"lat": 59.336, "lon": 18.07, "living_area": 55, "rooms": 2,
                             "monthly_fee": 3200, "floor": 3, "floors_in_building": 5}]))

    uv run --group ml hn-predict https://www.hemnet.se/bostad/lagenhet-2rum-...-12345678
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


def value_listing(url: str, model: "Model", client=None) -> dict:
    """Fetch a for-sale listing, validate it and predict its final price.
    Raises listing.NotSupported if it's outside what the model covers."""
    from . import listing

    row, warnings = listing.fetch(url, client)
    price = float(model.predict(pd.DataFrame([row]))[0])
    return {**row, "predicted_price": price, "warnings": warnings}


def _typical_error(model: "Model") -> Optional[float]:
    h = model.meta.get("holdout", {})
    r = h.get("index, monthly refresh") or h.get("index, frozen")
    return r["MdAPE_%"] / 100 if r else None


def _fmt(x, unit="", nd=0):
    return "-" if x is None or pd.isna(x) else f"{x:,.{nd}f}{unit}".replace(",", " ")


def print_valuation(r: dict, model: "Model"):
    floor = _fmt(r.get("floor"))
    if r.get("floors_in_building") is not None and not pd.isna(r.get("floors_in_building")):
        floor += f" of {_fmt(r['floors_in_building'])}"
    print(f"{r.get('street_address') or '?'}, {r.get('district') or ''}")
    print(f"  {_fmt(r['living_area'], ' m²', 1 if r['living_area'] % 1 else 0)}, "
          f"{_fmt(r.get('rooms'), ' rooms', 1 if (r.get('rooms') or 0) % 1 else 0)}, floor {floor}, "
          f"fee {_fmt(r.get('monthly_fee'), ' kr/month')}, built {_fmt(r.get('construction_year')).replace(' ', '')}")
    for w in r.get("warnings", []):
        print(f"  note: {w}")
    price, ask = r["predicted_price"], r.get("asking_price")
    print(f"\n  Predicted final price: {price / 1e6:.2f} MSEK ({_fmt(price / r['living_area'], ' kr/m²')})")
    err = _typical_error(model)
    if err:
        print(f"  Typical error ±{100 * err:.1f}% -> half of sales land within "
              f"{price * (1 - err) / 1e6:.2f}-{price * (1 + err) / 1e6:.2f} MSEK")
    if ask:
        print(f"  Asking price: {ask / 1e6:.2f} MSEK (prediction {100 * (price / ask - 1):+.1f}% vs asking)")
    else:
        print("  Asking price: not given (price on request)")
    print(f"  [model {model.path.name}]")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Predict the final price of a for-sale listing (URL), or of an apartment given by hand.")
    ap.add_argument("url", nargs="?", help="listing URL (…/bostad/lagenhet-…-<id>)")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--area", type=float, help="living area, m²")
    ap.add_argument("--rooms", type=float)
    ap.add_argument("--fee", type=float, help="monthly fee, SEK")
    ap.add_argument("--floor", type=float)
    ap.add_argument("--floors-in-building", type=float)
    ap.add_argument("--construction-year", type=float)
    ap.add_argument("--date", help="valuation date, default today (manual mode)")
    ap.add_argument("--model", help="model directory, default the newest in models/")
    a = ap.parse_args(argv)
    m = Model.load(a.model)

    if a.url:
        from .client import BlockedError
        from .listing import NotSupported
        try:
            r = value_listing(a.url, m)
        except NotSupported as e:
            raise SystemExit(f"Can't value this listing: {e}")
        except BlockedError as e:
            raise SystemExit(f"Couldn't fetch the listing: {e}")
        print_valuation(r, m)
        return

    if a.lat is None or a.lon is None or a.area is None:
        ap.error("give a listing URL, or --lat, --lon and --area")
    home = pd.DataFrame([{
        "lat": a.lat, "lon": a.lon, "living_area": a.area, "rooms": a.rooms, "monthly_fee": a.fee,
        "floor": a.floor, "floors_in_building": a.floors_in_building, "construction_year": a.construction_year,
    }])
    price = m.predict(home, a.date)[0]
    print(f"{price / 1e6:.2f} MSEK ({price / a.area:,.0f} kr/m²)  [model {m.path.name}]")


if __name__ == "__main__":
    main()
