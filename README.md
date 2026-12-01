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
- `notebooks/01_feature_engineering.ipynb`: data exploration, feature checks, baseline XGBoost,
  feature ablation, error analysis.

Clear notebook outputs before committing (they show addresses from the data):
`uv run jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`.
