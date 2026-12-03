import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

from hn import cli
from hn.parse import (
    area_from_slug, parse_area, parse_detail_page, parse_floor, parse_number,
    parse_search_page, parse_year,
)
from hn.records import card_to_row, detail_to_row, strip_personal

FIX = Path(__file__).parent / "fixtures"


def test_parse_search_page():
    res = parse_search_page((FIX / "sold_search.html").read_text())
    assert res["total"] == 252015
    assert len(res["cards"]) == 50
    row = card_to_row(res["cards"][0])
    assert row["id"] == "3473812676025391661"
    assert row["final_price"] == 6_790_000
    assert row["asking_price"] is None  # "Pris på förfrågan"
    assert row["living_area"] == 48 and row["rooms"] == 2
    assert row["monthly_fee"] == 3563 and row["sqm_price"] == 141_458
    assert row["housing_form"] == "APARTMENT"
    assert row["area_slug"] == "norrmalm"
    assert row["sold_date"] == "2026-11-30"
    assert row["street_address"] == "Exempelgatan 1"  # fixtures are anonymised
    assert row["lat"] == 59.337
    ts = [float(c["soldAt"]) for c in res["cards"]]
    assert ts == sorted(ts, reverse=True)  # newest first, which the list stage relies on


def test_parse_detail_page():
    d = parse_detail_page((FIX / "sold_detail.html").read_text())
    row = detail_to_row(d)
    assert row["construction_year"] == 1872
    assert row["floor"] == 2
    assert row["tenure"] == "TENANT_OWNERSHIP"
    assert row["district"] == "Norrmalm"
    assert "inom tullarna" in row["district_all"]
    assert row["brf_name"] == "BRF Rörstrand 7"
    assert row["detail_fee"] == 3563


def test_strip_personal_removes_broker_contact():
    d = parse_detail_page((FIX / "sold_detail.html").read_text())
    dumped = json.dumps(strip_personal(d))
    assert "@" not in dumped and "phoneNumber" not in dumped and '"broker"' not in dumped


def test_scrub_dataset(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("scrub", Path(__file__).parents[1] / "scripts" / "scrub_dataset.py")
    scrub = importlib.util.module_from_spec(spec); spec.loader.exec_module(scrub)
    src = tmp_path / "in.csv"
    src.write_text(
        "id,street_address,sold_date,final_price,lat,amenities,brf_name,brf_orgnr,broker_name\n"
        "1,Gatan 1,2026-11-30,6790000,59.3369675,balkong,BRF X,7696032775,Anna A\n"
        "2,Gatan 2,2025-01-02,4500000,59.31,ring 070-123 45 67,BRF Y,7696032775,Bo B\n"
        "3,Gatan 3,2025-01-03,4500000,59.31,mejla a.b@ex.se,BRF Z,7696032775,\n"
        "4,Gatan 4,2025-01-04,4500000,59.31,pnr 19800101-1234,BRF Z,7696032775,\n")
    out = tmp_path / "out.csv"
    assert scrub.main([str(src), "-o", str(out)]) == 0
    rows = list(csv.DictReader(out.open()))
    # only the person-name column goes; BRF data, address, exact coords and dates stay
    assert list(rows[0]) == ["id", "street_address", "sold_date", "final_price", "lat",
                             "amenities", "brf_name", "brf_orgnr"]
    assert rows[0]["sold_date"] == "2026-11-30" and rows[0]["lat"] == "59.3369675"
    assert rows[0]["brf_name"] == "BRF X" and rows[0]["brf_orgnr"] == "7696032775"
    assert rows[0]["final_price"] == "6790000" and rows[0]["amenities"] == "balkong"
    assert [r["amenities"] for r in rows[1:]] == ["", "", ""]
    assert scrub.main([str(src), "-o", str(src)]) == 1  # never overwrites its input


def test_formatters():
    assert parse_number("1\xa0450\xa0000\xa0kr") == 1_450_000
    assert parse_number("2,5\xa0rum") == 2.5
    assert parse_number("+11\xa0%") == 11 and parse_number("-3\xa0%") == -3
    assert parse_number("Pris på förfrågan") is None
    assert parse_area("148+100\xa0m²") == (148, 100)
    assert parse_area("1\xa0187\xa0m²") == (1187, None)
    assert parse_floor("3 av 5") == (3, 5)
    assert parse_floor("BV av 4") == (0, 4)
    assert parse_floor("1,5") == (1.5, None)
    assert parse_year("1929-1930") == 1929
    assert area_from_slug("lagenhet-2-5rum-vasastan-stockholms-kommun-x-1-9") == "vasastan"
    assert area_from_slug("lagenhet-1,5rum-hammarby-sjostad-stockholms-kommun-x-1-9") == "hammarby-sjostad"


# ---------------------------------------------------------------- list stage

def _page_html(cards, total):
    payload = json.dumps({"__typename": "SoldListingResults", "total": total, "x": cards})
    payload = payload.replace(", ", ",").replace(": ", ":")
    return "<script>self.__next_f.push(%s)</script>" % json.dumps([1, payload])


class FakeClient:
    """Serves synthetic sales: one sale per 1,000 kr of price, one per hour of age."""

    def __init__(self, now_ts, n_sales=6000):
        self.n_requests = 0
        self.sales = [
            {"__typename": "SaleCard", "id": str(i), "slug": f"lagenhet-2rum-x-stockholms-kommun-y-{i}",
             "soldAt": str(float(now_ts - i * 3600 * 6)), "finalPrice": f"{1_000_000 + i * 1000} kr",
             "housingForm": {"__typename": "HousingForm", "symbol": "APARTMENT" if i % 10 else "VILLA"}}
            for i in range(n_sales)
        ]

    def search_page(self, location_id, item_type, lo, hi, page):
        self.n_requests += 1
        hits = [s for s in self.sales if lo <= parse_number(s["finalPrice"]) <= (hi or float("inf"))]
        hits.sort(key=lambda s: -float(s["soldAt"]))
        if page > cli.MAX_PAGES:
            return _page_html([], len(hits))
        return _page_html(hits[(page - 1) * 50: page * 50], len(hits))


def test_list_stage_splits_bands_and_respects_cutoff(tmp_path, monkeypatch):
    import time
    now = time.time()
    client = FakeClient(now)
    # Squash all price bands into one wide band so splitting is exercised.
    monkeypatch.setattr(cli, "initial_bands", lambda: [(0, 10_000_000_000)])
    monkeypatch.setattr(cli, "MAX_PAGES", 5)  # 250 results per band before split
    store = cli.Store(tmp_path)
    args = SimpleNamespace(location_id="1", item_type="x", years=1.0, name="out")
    cli.run_list(client, store, args)

    cutoff = store.load_progress()["config"]["cutoff_ts"]
    expected = {s["id"] for s in client.sales
                if float(s["soldAt"]) >= cutoff and s["housingForm"]["symbol"] == "APARTMENT"}
    assert set(store.load_cards()) == expected

    # Resume: nothing left to do, so no new requests.
    before = client.n_requests
    cli.run_list(client, store, args)
    assert client.n_requests == before

    out = cli.run_export(store, args)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == len(expected)
    assert rows[0]["sold_timestamp"] >= rows[-1]["sold_timestamp"]


def test_open_top_band():
    bands = cli.initial_bands()
    assert bands[-1][1] is None  # no huge selling_price_max (the site 500s on it)
    assert all(b[0] == a[1] + 1 for a, b in zip(bands, bands[1:]))  # contiguous, no gaps


def test_details_stage_skips_failing_pages_and_retries_later(tmp_path):
    from hn.client import BlockedError
    detail_html = (FIX / "sold_detail.html").read_text()

    class DetailClient:
        n_requests = 0
        def __init__(self, bad):
            self.bad = bad
        def get(self, url, max_retries=None):
            if url.endswith(self.bad):
                raise BlockedError("HTTP 500")
            return detail_html

    store = cli.Store(tmp_path)
    store.append_cards([{"id": str(i), "slug": f"s{i}", "soldAt": str(1e9 + i)} for i in range(3)])
    args = SimpleNamespace(max_details=-1)
    cli.run_details(DetailClient(bad="s1"), store, args)
    recs = store.load_details()
    assert recs["0"]["detail"] and recs["2"]["detail"] and recs["1"]["error"]
    cli.run_details(DetailClient(bad="nothing"), store, args)  # next run retries only the failure
    assert store.load_details()["1"]["detail"]


# ------------------------------------------------------------------ features

def _synthetic_sales(n=6000, seed=0):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    month = rng.integers(0, 12, n)
    # Mix shift: later months sell bigger flats further out, which a plain
    # median kr/m² would mistake for a price change.
    area = rng.uniform(25, 120, n) * (1 + 0.02 * month)
    lat = 59.33 + rng.normal(0, 0.01, n) + 0.0005 * month
    lon = 18.06 + rng.normal(0, 0.02, n)
    true_index = 0.01 * month  # +1% per month
    log_sqm = 11.6 - 0.15 * np.log(area / 50) - 3 * (lat - 59.33) + true_index + rng.normal(0, 0.05, n)
    df = pd.DataFrame({
        "sold_date": pd.to_datetime({"year": 2025, "month": month + 1, "day": rng.integers(1, 29, n)}),
        "final_price": np.exp(log_sqm) * area, "living_area": area,
        "rooms": np.round(area / 25), "monthly_fee": area * 50.0, "lat": lat, "lon": lon,
        "supplemental_area": np.nan,
    })
    return df, true_index, month


def test_price_index_recovers_trend_despite_mix_shift():
    import numpy as np
    from hn.features import fit_price_index, index_level
    df, true_index, month = _synthetic_sales()
    idx = fit_price_index(df)
    err = np.abs(idx.to_numpy() - 0.01 * np.arange(12))
    assert err.max() < 0.01
    # a plain median kr/m² per month is fooled by the mix shift
    naive = np.log(df.final_price / df.living_area).groupby(month).median().to_numpy()
    naive_err = np.abs((naive - naive[0]) - 0.01 * np.arange(12))
    assert naive_err.max() > 3 * err.max()
    # carry forward and drift for months after the index ends
    future = df.iloc[:1].assign(sold_date=pd_ts("2026-03-15"))
    assert abs(index_level(future, idx)[0] - idx.iloc[-1]) < 1e-12
    assert abs(index_level(future, idx, drift_months=6)[0] - (idx.iloc[-1] + 0.03)) < 0.01


def pd_ts(s):
    import pandas as pd
    return pd.Timestamp(s)


def test_build_with_index_detrends_target():
    import numpy as np
    from hn.features import INDEX_LEVEL, TARGET, build, fit_price_index
    df, _, _ = _synthetic_sales()
    df = df.sort_values("sold_date").reset_index(drop=True)
    idx = fit_price_index(df)
    X = build(df, index=idx)
    assert "months_since_start" not in X and "month_of_year" not in X
    assert np.allclose(X[TARGET] + X[INDEX_LEVEL], np.log(df["final_price"]))
    assert "month_of_year" in build(df, index=idx, season=True)


def test_train_save_load_predict(tmp_path):
    """Smoke test of the whole pipeline on synthetic data: tune 2 trials,
    holdout, final fit, save, load, predict."""
    import numpy as np
    from hn import train
    from hn.predict import Model
    df, _, _ = _synthetic_sales(n=3000)
    df = df.assign(id=[str(i) for i in range(len(df))],
                   sold_timestamp=df["sold_date"].astype("int64") // 10**9)
    csv_path = tmp_path / "sales.csv"
    df.to_csv(csv_path, index=False)
    out = tmp_path / "models"
    train.main(["--data", str(csv_path), "--out", str(out), "--trials", "2", "--holdout-months", "2",
                "--windows", "2", "--window-months", "1", "--seeds", "1"])
    run = next(p for p in out.iterdir() if p.is_dir())
    m = Model.load(run)
    homes = df.iloc[:5][["lat", "lon", "living_area", "rooms", "monthly_fee"]].assign(floor=None)
    pred = m.predict(homes, date="2025-12-20")
    assert pred.shape == (5,) and np.all(np.isfinite(pred))
    # same ballpark as the synthetic market level for December
    expect = np.exp(11.6 - 0.15 * np.log(homes.living_area / 50) - 3 * (homes.lat - 59.33) + 0.11) * homes.living_area
    assert np.median(np.abs(np.log(pred / expect))) < 0.15
    assert (out / "tuning.db").exists()
    # value a listing URL end to end (fake page, synthetic model)
    from hn.predict import value_listing
    r = value_listing(URL, m, _PageClient(_listing_page(coordinates={"lat": 59.33, "long": 18.06})))
    assert np.isfinite(r["predicted_price"]) and r["predicted_price"] > 0
    assert r["low"] < r["predicted_price"] < r["high"]
    iv = m.predict_interval(homes, date="2025-12-20")
    assert (iv["low"] < iv["price"]).all() and (iv["price"] < iv["high"]).all()


def test_interval_groups_and_coverage():
    import numpy as np
    from hn import interval as I
    rng = np.random.default_rng(0)
    n = 4000
    pred = rng.normal(15.5, 0.5, n)
    known = rng.random(n) < 0.8
    # error spread grows with price, and is wider when the floor is unknown
    sd = 0.05 + 0.05 * (pred > 15.5) + 0.05 * ~known
    actual = pred + rng.normal(0, sd)
    spec = I.fit(pred[:2000], actual[:2000], known[:2000])
    assert len(spec["groups"]) == 5  # 4 price bands + unknown floor
    assert abs(I.coverage(spec, pred[2000:], actual[2000:], known[2000:]) - 0.95) < 0.02
    widths = [g["hi"] - g["lo"] for g in spec["groups"]]
    assert widths[3] > widths[0] and widths[4] > widths[0]


# ------------------------------------------------------------------ listings

def _listing_page(**overrides):
    """A minimal for-sale listing page with fake data, in the flight format."""
    listing = {
        "__typename": "ActivePropertyListing", "id": "123", "streetAddress": "Exempelgatan 1, 2 tr",
        "housingForm": {"__typename": "HousingForm", "symbol": "APARTMENT"},
        "tenure": {"__typename": "Tenure", "symbol": "TENANT_OWNERSHIP"},
        "districts": [{"__typename": "Location", "id": "473433", "fullName": "Vasastaden"},
                      {"__typename": "Location", "id": "898741", "fullName": "Stockholm - inom tullarna"}],
        "coordinates": {"__typename": "GeometryPoint", "lat": 59.345, "long": 18.052},
        "livingArea": 65, "supplementalArea": None, "numberOfRooms": 2,
        "fee": {"__typename": "Money", "amount": 4177},
        "askingPrice": {"__typename": "Money", "amount": 8390000},
        "formattedFloor": "3 av 5, hiss finns", "legacyConstructionYear": "1905",
        "isNewConstruction": False, "isProject": False, "isUpcoming": False,
    }
    listing.update(overrides)
    payload = json.dumps([1, json.dumps({"listing": listing}, separators=(",", ":"))])
    return f"<html><script>self.__next_f.push({payload})</script></html>"


class _PageClient:
    def __init__(self, html):
        self.html = html

    def get(self, url, max_retries=None):
        return self.html


URL = "https://www.hemnet.se/bostad/lagenhet-2rum-vasastan-stockholms-kommun-exempelgatan-1-123"


def test_listing_fetch_and_validate():
    import pytest
    from hn import listing
    row, warnings = listing.fetch(URL, _PageClient(_listing_page()))
    assert row["living_area"] == 65 and row["rooms"] == 2 and row["monthly_fee"] == 4177
    assert row["floor"] == 3 and row["floors_in_building"] == 5 and row["construction_year"] == 1905
    assert row["lat"] == 59.345 and row["lon"] == 18.052 and row["asking_price"] == 8390000
    assert warnings == []
    bad = [
        _listing_page(housingForm={"symbol": "VILLA"}),
        _listing_page(districts=[{"id": "1", "fullName": "Bromma"}]),
        _listing_page(tenure={"symbol": "OWNED"}),
        "<html>nothing here</html>",
    ]
    for html in bad:
        with pytest.raises(listing.NotSupported):
            listing.fetch(URL, _PageClient(html))
    with pytest.raises(listing.NotSupported):
        listing.check_url("https://www.hemnet.se/salda/lagenhet-2rum-vasastan-123")
    _, warnings = listing.fetch(URL, _PageClient(_listing_page(isNewConstruction=True)))
    assert warnings
    # price on request, floor only in the address, no construction year
    row, warnings = listing.fetch(URL, _PageClient(_listing_page(
        askingPrice=None, formattedFloor=None, legacyConstructionYear=None)))
    assert row["asking_price"] is None and row["floor"] == 2  # "Exempelgatan 1, 2 tr"
    assert any("construction year" in w for w in warnings) and not any("floor" in w for w in warnings)
    # tenure "Information saknas": predicted as unknown, with a note
    row, warnings = listing.fetch(URL, _PageClient(_listing_page(tenure={"symbol": "UNKNOWN"})))
    assert row["tenure"] is None and any("tenure not stated" in w for w in warnings)


def test_address_floor():
    import pandas as pd
    from hn.features import address_floor
    got = address_floor(pd.Series(["Gatan 16, 3 tr", "Gatan 18", "Gatan 5, BV", "Gatan 1, 2,5 tr", None]))
    assert got.fillna(-1).tolist() == [3.0, -1, 0.0, 2.5, -1]
