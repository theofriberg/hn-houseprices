#!/usr/bin/env python3
"""Remove direct personal data from a scraped sales CSV before sharing it.

"Direct personal data" means things that identify a person on their own:
names of people, email addresses, phone numbers and personnummer. Everything
else (addresses, BRF names, coordinates, dates, prices) is kept as-is.

By default this script:
  * drops columns that hold people's names or contact details, e.g.
    broker_name, broker_email, broker_phone, seller/buyer (see PERSON_COLUMNS;
    only those present in the file are touched)
  * blanks any cell, in any column, that looks like an email address,
    Swedish phone number or personnummer (a safety net in case such data
    slipped into a free-text column)

The scraper already strips broker names/emails/phones before saving, so on
its own output this is a second check.

Optional, stricter steps: --drop-columns, --coord-decimals, --month-only.

Usage:
  python scripts/scrub_dataset.py data/stockholm_innerstad_lagenheter.csv
  python scripts/scrub_dataset.py in.csv -o out.csv --drop-columns street_address url
  python scripts/scrub_dataset.py in.csv --check   # only report what would be scrubbed
"""

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

# Columns that would hold a person's name or contact details.
PERSON_COLUMNS = [
    "broker", "broker_name", "broker_email", "broker_phone", "broker_phone_number",
    "agent", "agent_name", "seller", "seller_name", "buyer", "buyer_name",
    "owner", "owner_name", "contact", "contact_name", "email", "phone", "phone_number",
]

PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    # 07x-xxx xx xx, +46 7x..., 08-xxx xx xx; at least 8 digits with optional separators
    "phone": re.compile(r"(?<![\d.])(?:\+46|0046|0)[\s-]?\d{1,3}(?:[\s-]?\d){6,8}(?![\d.])"),
    # YYMMDD-XXXX or YYYYMMDD-XXXX
    "personnummer": re.compile(r"(?<!\d)(?:19|20)?\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[-+]\d{4}(?!\d)"),
}

# Columns that hold plain numbers or codes: skip the pattern check so that a long
# number (e.g. a price) is never mistaken for a phone number.
NUMERIC_HINT = re.compile(r"^-?\d+(?:\.\d+)?$")


def find_pii(value: str):
    if not value or NUMERIC_HINT.match(value):
        return None
    for name, pat in PATTERNS.items():
        if pat.search(value):
            return name
    return None


def round_coord(value: str, decimals: int) -> str:
    try:
        return f"{round(float(value), decimals):.{decimals}f}"
    except ValueError:
        return value


def scrub(rows, fieldnames, drop, coord_decimals, month_only):
    out_fields = [f for f in fieldnames if f not in drop]
    stats = Counter()
    out_rows = []
    for row in rows:
        new = {}
        for f in out_fields:
            v = row.get(f) or ""
            kind = find_pii(v)
            if kind:
                stats[f"blanked {kind} in '{f}'"] += 1
                v = ""
            elif f in ("lat", "lon") and coord_decimals is not None and v:
                v = round_coord(v, coord_decimals)
            elif f == "sold_date" and month_only and len(v) >= 7:
                v = v[:7]
            new[f] = v
        out_rows.append(new)
    return out_fields, out_rows, stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, help="default: <input>_scrubbed.csv")
    p.add_argument("--drop-columns", nargs="*", default=[],
                   help="extra columns to remove, e.g. street_address url")
    p.add_argument("--keep-columns", nargs="*", default=[],
                   help="person-data columns to keep anyway")
    p.add_argument("--coord-decimals", type=int, default=-1,
                   help="round lat/lon to this many decimals (3 = ~100 m); default: unchanged")
    p.add_argument("--month-only", action="store_true", help="coarsen sold_date to YYYY-MM")
    p.add_argument("--check", action="store_true", help="report only, write nothing")
    args = p.parse_args(argv)

    with args.input.open(newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    drop = (set(PERSON_COLUMNS) | set(args.drop_columns)) - set(args.keep_columns)
    coord = None if args.coord_decimals < 0 else args.coord_decimals
    out_fields, out_rows, stats = scrub(rows, fieldnames, drop, coord, args.month_only)

    dropped = [f for f in fieldnames if f in drop]
    print(f"{len(rows)} rows, {len(fieldnames)} -> {len(out_fields)} columns")
    print(f"dropped columns: {', '.join(dropped) or '(none)'}")
    print(f"lat/lon: {'unchanged' if coord is None else f'rounded to {coord} decimals'}; "
          f"sold_date: {'month only' if args.month_only else 'unchanged'}")
    for k, n in sorted(stats.items()):
        print(f"  {k}: {n} cells")
    if not stats:
        print("  no email/phone/personnummer-like values found")

    if args.check:
        return 0
    out = args.output or args.input.with_name(args.input.stem + "_scrubbed.csv")
    if out.resolve() == args.input.resolve():
        print("Refusing to overwrite the input file; pass a different -o.", file=sys.stderr)
        return 1
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields)
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
