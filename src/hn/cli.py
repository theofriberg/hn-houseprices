"""Scrape Hemnet sold apartments in Stockholm innerstad into a CSV.

Stages (each resumable; re-running skips work already done):

  list     Walk the sold-search results, split into price bands so that no band
           needs more than Hemnet's 50-page (2,500 result) limit. Results come
           newest-sold first, so each band stops as soon as it reaches sales
           older than the cutoff.
  details  Fetch each listing's detail page (floor, construction year, BRF,
           district, ...). One request per listing, so it's capped by
           --max-details per run.
  export   Merge everything into data/<name>.csv.
  all      list + details + export.
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .client import BlockedError, Client
from .parse import parse_detail_page, parse_number, parse_search_page
from .records import ALL_COLUMNS, BASE_URL, card_to_row, detail_to_row, strip_personal

# Hemnet location id for "Stockholm - inom tullarna" (Stockholms innerstad).
INNERSTAD_LOCATION_ID = "898741"
# Hemnet's legacy item-type slug for apartments (bostadsrätt-lägenheter).
APARTMENT_ITEM_TYPE = "bostadsratt"

PAGE_SIZE = 50
MAX_PAGES = 50
MIN_BAND_WIDTH = 10_000


def initial_bands():
    edges = [0, 1_000_000]
    edges += list(range(1_250_000, 10_000_001, 250_000))
    edges += list(range(11_000_000, 20_000_001, 1_000_000))
    edges += [25_000_000, 35_000_000]
    bands = [(lo if i == 0 else lo + 1, hi) for i, (lo, hi) in enumerate(zip(edges, edges[1:]))]
    # Top band is open-ended (no max): a huge selling_price_max makes the site return HTTP 500.
    return bands + [(edges[-1] + 1, None)]


def _fmt_band(lo, hi):
    return f"{lo:>11,}-{'' if hi is None else format(hi, ','):<14}"


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.raw = root / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.cards_path = self.raw / "cards.jsonl"
        self.details_path = self.raw / "details.jsonl"
        self.progress_path = self.raw / "progress.json"

    # cards ---------------------------------------------------------------
    def load_cards(self) -> dict:
        cards = {}
        if self.cards_path.exists():
            with self.cards_path.open() as f:
                for line in f:
                    c = json.loads(line)
                    cards[c["id"]] = c
        return cards

    def append_cards(self, cards):
        with self.cards_path.open("a") as f:
            for c in cards:
                f.write(json.dumps(strip_personal(c), ensure_ascii=False) + "\n")

    # details -------------------------------------------------------------
    def load_details(self) -> dict:
        out = {}
        if self.details_path.exists():
            with self.details_path.open() as f:
                for line in f:
                    rec = json.loads(line)
                    out[rec["id"]] = rec
        return out

    def append_detail(self, rec):
        with self.details_path.open("a") as f:
            f.write(json.dumps(strip_personal(rec), ensure_ascii=False) + "\n")

    # progress ------------------------------------------------------------
    def load_progress(self) -> dict:
        if self.progress_path.exists():
            return json.loads(self.progress_path.read_text())
        return {}

    def save_progress(self, p: dict):
        tmp = self.progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(p, indent=1))
        tmp.replace(self.progress_path)


# -------------------------------------------------------------------- list

def run_list(client: Client, store: Store, args) -> None:
    progress = store.load_progress()
    config = {"location_id": args.location_id, "item_type": args.item_type,
              "cutoff_ts": progress.get("config", {}).get("cutoff_ts")}
    if config["cutoff_ts"] is None or progress.get("config", {}).get("years") != args.years:
        cutoff = datetime.now(timezone.utc) - timedelta(days=round(365.25 * args.years))
        config["cutoff_ts"] = int(cutoff.timestamp())
    config["years"] = args.years
    if progress.get("config") != config:
        progress = {"config": config, "done_bands": []}
    cutoff_ts = config["cutoff_ts"]
    done = set(progress["done_bands"])
    known = set(store.load_cards())
    print(f"Listing sales since {datetime.fromtimestamp(cutoff_ts, timezone.utc).date()} "
          f"({len(known)} already stored, {len(done)} bands done)")

    stack = list(reversed(initial_bands()))
    first_request = True
    while stack:
        lo, hi = stack.pop()
        key = f"{lo}-{hi}"
        if key in done:
            continue
        page, n_new, n_skipped_type = 1, 0, 0
        needs_split = False
        while True:
            html = client.search_page(args.location_id, args.item_type, lo, hi, page)
            res = parse_search_page(html)
            cards = res["cards"]
            if first_request:
                print(f"  first page OK: {len(cards)} cards; band total (all time) = {res['total']}")
                first_request = False
            if page == 1 and res["total"] == 0:
                break
            fresh = []
            for c in cards:
                ts = parse_number(c.get("soldAt")) or 0
                if ts < cutoff_ts or c["id"] in known:
                    continue
                if (c.get("housingForm") or {}).get("symbol") != "APARTMENT":
                    n_skipped_type += 1
                    continue
                fresh.append(c)
                known.add(c["id"])
            store.append_cards(fresh)
            n_new += len(fresh)
            oldest = min((parse_number(c.get("soldAt")) or 0 for c in cards), default=0)
            if len(cards) < PAGE_SIZE or oldest < cutoff_ts:
                break
            if page >= MAX_PAGES:
                needs_split = True
                break
            page += 1

        if needs_split and hi is not None and hi - lo > MIN_BAND_WIDTH:
            mid = (lo + hi) // 2
            print(f"  band {_fmt_band(lo, hi)} hit the {MAX_PAGES}-page limit -> splitting")
            stack += [(mid + 1, hi), (lo, mid)]
        else:
            if needs_split:
                print(f"  ! band {lo}-{hi} is at the page limit but too narrow to split; some sales may be missing")
            print(f"  band {_fmt_band(lo, hi)} pages={page:<2} new={n_new:<5} total stored={len(known)}"
                  + (f" (skipped {n_skipped_type} non-apartments)" if n_skipped_type else ""), flush=True)
        done.add(key)
        progress["done_bands"] = sorted(done)
        store.save_progress(progress)
    print(f"List stage done: {len(known)} sales stored, {client.n_requests} requests")


# ----------------------------------------------------------------- details

def run_details(client: Client, store: Store, args) -> None:
    cards = store.load_cards()
    have = store.load_details()
    # Re-try earlier failures (e.g. HTTP 500); only a fetched page or a 404 counts as done.
    done = {i for i, r in have.items() if r.get("detail") or r.get("error") == "404"}
    todo = [c for c in cards.values() if c["id"] not in done and c.get("slug")]
    todo.sort(key=lambda c: -(parse_number(c.get("soldAt")) or 0))  # newest first
    limit = len(todo) if args.max_details < 0 else min(args.max_details, len(todo))
    print(f"Details: {len(done)} already fetched, {len(todo)} remaining, fetching {limit} this run")
    t0 = time.monotonic()
    consecutive_failures = 0
    for i, c in enumerate(todo[:limit], 1):
        rec = {"id": c["id"], "detail": None, "error": None}
        try:
            rec["detail"] = parse_detail_page(client.get(BASE_URL + c["slug"], max_retries=3))
            if rec["detail"] is None:
                rec["error"] = "no SoldPropertyListing in page"
        except LookupError:
            rec["error"] = "404"
        except BlockedError as e:
            # One broken listing page shouldn't end the run; many in a row means we're blocked.
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise
            rec["error"] = str(e)
        else:
            consecutive_failures = 0
        store.append_detail(rec)
        if i % 25 == 0 or i == limit:
            rate = (time.monotonic() - t0) / i
            print(f"  {i}/{limit}  (~{rate * (limit - i) / 60:.0f} min left)", flush=True)


# ------------------------------------------------------------------ export

def run_export(store: Store, args) -> Path:
    cards = store.load_cards()
    details = store.load_details()
    cutoff = store.load_progress().get("config", {}).get("cutoff_ts", 0)
    rows = []
    for c in cards.values():
        row = card_to_row(c)
        if row["housing_form"] != "APARTMENT" or (row["sold_timestamp"] or 0) < cutoff:
            continue
        row.update(detail_to_row((details.get(c["id"]) or {}).get("detail")))
        rows.append(row)
    rows.sort(key=lambda r: -(r["sold_timestamp"] or 0))
    out = store.root / f"{args.name}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    n_det = sum(1 for r in rows if r["tenure"] is not None or r["construction_year"] is not None)
    print(f"Wrote {len(rows)} rows ({n_det} with detail-page features) to {out}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["list", "details", "export", "all"])
    p.add_argument("--years", type=float, default=3, help="how far back to collect sales (default 3)")
    p.add_argument("--max-details", type=int, default=2000,
                   help="max detail pages to fetch this run; -1 = all (default 2000)")
    p.add_argument("--delay", type=float, default=2.0, help="seconds between requests (default 2)")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--name", default="stockholm_innerstad_lagenheter", help="output CSV name")
    p.add_argument("--location-id", default=INNERSTAD_LOCATION_ID)
    p.add_argument("--item-type", default=APARTMENT_ITEM_TYPE,
                   help="Hemnet item_types[] filter; '' to disable (non-apartments are dropped anyway)")
    args = p.parse_args(argv)

    store = Store(args.data_dir)
    client = Client(delay=args.delay)
    try:
        if args.stage in ("list", "all"):
            run_list(client, store, args)
        if args.stage in ("details", "all"):
            run_details(client, store, args)
    except BlockedError as e:
        print(f"\nStopped: {e}\nProgress is saved; re-run later to resume.", file=sys.stderr)
        run_export(store, args)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nInterrupted; progress is saved.", file=sys.stderr)
    run_export(store, args)


if __name__ == "__main__":
    main()
