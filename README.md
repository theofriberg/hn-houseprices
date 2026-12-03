# hn-pricing

Scrapes closing prices (slutpriser) for **apartments in Stockholms innerstad**
("Stockholm - inom tullarna") from a large Swedish property listing portal, to build a price
regression model.

## Dataset

The current scrape covers **27,051 apartment sales** from 2023-11-30 to 2026-11-30.
The median sale is 5.6 MSEK for 51 m². The data itself is not part of this repo (`data/` is
git-ignored). The CSV has these columns:

| Group | Columns |
|---|---|
| Listing | `id`, `url`, `street_address`, `area_slug`, `location_description`, `housing_form`, `listing_product` |
| Sale | `sold_date`, `sold_timestamp`, `final_price`, `asking_price`, `price_change_pct`, `sqm_price` |
| Apartment | `living_area`, `supplemental_area`, `rooms`, `monthly_fee`, `land_area` |
| Location | `lat`, `lon` |
| Broker | `broker_agency` (the agency only, no personal data) |
| Detail page | `tenure`, `district`, `district_all`, `floor`, `floors_in_building`, `construction_year`, `construction_year_raw`, `running_costs_yearly`, `brf_name`, `brf_orgnr`, `times_viewed`, `amenities`, `n_sales_in_history`, `detail_living_area`, `detail_rooms`, `detail_fee` |

The search-result columns are filled for every row. The detail-page columns are only filled for
listings whose detail page has been fetched (one extra request each), about 1,000 so far.

## Run

```sh
uv run hn-scrape all                        # last 3 years, details for up to 2000 listings
uv run hn-scrape list --years 3             # only the search-result stage
uv run hn-scrape details --max-details 5000
uv run hn-scrape export                     # rebuild the CSV from what's stored
uv run --group dev pytest                   # offline tests (no network)
```

Every stage resumes where it left off (state in `data/raw/`). Output: `data/stockholm_innerstad_lagenheter.csv`.

## How it works

- Requests use `curl_cffi` with a Chrome fingerprint (plain HTTP clients get a Cloudflare 403),
  ~2 s apart with jitter and exponential backoff. The run stops cleanly if it keeps being blocked.
- Data is read from the Next.js flight payload embedded in each page (`SaleCard` objects on
  search pages, `SoldPropertyListing` on detail pages).
- A search returns at most 50 pages × 50 results, so the scraper splits searches by selling-price
  band (and halves any band that hits the limit). Results are newest first, so each band stops
  once it reaches sales older than the cutoff.
- Broker names, emails and phone numbers are removed before anything is written to disk.
- Test fixtures in `tests/fixtures/` are trimmed and anonymised (fake addresses, rounded
  coordinates, no broker data).

## Modelling

```sh
uv sync --group ml
uv run jupyter lab notebooks/
```

- `src/hn/features.py`: feature engineering, cleaning, monthly price index (the target is
  de-trended with it), time-based split and error report (shared by notebooks and training code).
- `src/hn/evaluate.py`: rolling evaluation over consecutive 3-month windows, the standard test
  for model changes.
- `src/hn/train.py`: tuning, holdout evaluation and the final model (see below).
- `src/hn/predict.py`: loads a saved model and values apartments.
- `notebooks/01_feature_engineering.ipynb`: data exploration, feature checks, baseline XGBoost,
  feature ablation, error analysis.

### Training

```sh
uv run --group ml hn-train --trials 60   # Optuna search, then holdout + final model
uv run --group ml hn-train               # reuse the best settings found so far (or defaults)
uv run --group ml hn-predict <listing-url>   # value a for-sale listing (…/bostad/…)
uv run --group ml hn-predict --lat 59.3365 --lon 18.0735 --area 55 --rooms 2 --fee 3200 --floor 3
```

With a listing URL, `hn-predict` fetches the page (one request) and checks that the listing is an
apartment (bostadsrätt) inside the tullar, the area the model is trained on. If it is, it prints the
predicted final price, the typical error range from the holdout and the difference from the asking price.

Each prediction comes with a 95% interval: the 2.5% and 97.5% quantiles of the model's errors on
months it wasn't trained on (split conformal), taken separately for four price bands and for homes
with unknown floor, since their errors are wider. Errors are skewed upwards, so the interval is too
(roughly −15% / +20%). Calibrated on the tuning windows, it covered 96% of holdout sales.

The last 3 months are a holdout that tuning never sees. Hyperparameters (and the de-noise
threshold) are tuned with Optuna on three 3-month rolling windows before it; the objective is
mean |log error|. The chosen settings are scored once on the holdout, then the final model is
trained on all data. The study is stored in `models/tuning.db`, so tuning resumes across runs.
Each run saves a directory `models/<timestamp>/` with the models (XGBoost JSON), the price index,
the reference sales used for neighbour features, the settings and the metrics. `models/` is
git-ignored because it contains data.

Clear notebook outputs before committing (they show addresses from the data):
`uv run jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`.
