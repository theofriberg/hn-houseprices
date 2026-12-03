"""Fetch a for-sale listing, check the model covers it, and turn it into model inputs."""

import re
from typing import List, Optional, Tuple

import pandas as pd

from .features import address_floor
from .parse import _money, parse_listing_page, parse_number
from .records import detail_to_row

INNER_CITY_ID = "898741"  # "Stockholm - inom tullarna", the area the training data covers
LISTING_URL_RE = re.compile(r"^https://(www\.)?hemnet\.se/bostad/[\w%,.-]+-\d+/?$")


UNKNOWN_TENURE = (None, "UNKNOWN")  # "Information saknas"


class NotSupported(ValueError):
    """The listing is outside what the model was trained on."""


def check_url(url: str) -> str:
    url = url.strip().split("?")[0].split("#")[0]
    if not LISTING_URL_RE.match(url):
        raise NotSupported(f"not a for-sale listing URL (expected https://www.hemnet.se/bostad/...): {url}")
    return url


def check(d: dict) -> Tuple[List[str], List[str]]:
    """(errors, warnings). Errors mean the model doesn't cover this listing."""
    errors, warnings = [], []
    housing = (d.get("housingForm") or {}).get("symbol")
    if housing != "APARTMENT":
        errors.append(f"not an apartment (housing form: {housing})")
    tenure = (d.get("tenure") or {}).get("symbol")
    if tenure in UNKNOWN_TENURE:
        # Treated like sales without a detail page in training (tenure NaN).
        fee = "it has a monthly fee, as bostadsrätter do" if d.get("fee") else "and no monthly fee given"
        warnings.append(f"tenure not stated: assumed bostadsrätt ({fee})")
    elif tenure == "SHARE_OF_ASSOCIATION":
        warnings.append("andel i förening: only ~1% of the training sales")
    elif tenure != "TENANT_OWNERSHIP":
        errors.append(f"not a bostadsrätt (tenure: {tenure})")
    district_ids = {str(x.get("id")) for x in d.get("districts") or [] if isinstance(x, dict)}
    if INNER_CITY_ID not in district_ids:
        names = ", ".join(x.get("fullName", "") for x in d.get("districts") or [] if isinstance(x, dict))
        errors.append(f"not in Stockholms innerstad (districts: {names or 'none'})")
    coords = d.get("coordinates") or {}
    if coords.get("lat") is None or coords.get("long") is None:
        errors.append("no coordinates")
    area = parse_number(d.get("livingArea"))
    if not area:
        errors.append("no living area")
    elif not 10 <= area <= 400:
        errors.append(f"living area {area} m² outside the training range (10-400)")
    if d.get("isNewConstruction") or d.get("isProject") or d.get("isProjectUnit"):
        warnings.append("new construction: the training data is almost all resales")
    if d.get("isUpcoming"):
        warnings.append("upcoming listing: details may be incomplete")
    if d.get("fee") is None:
        warnings.append("no monthly fee given")
    return errors, warnings


def to_row(d: dict) -> dict:
    """Model inputs (same names as the dataset columns) plus a few display fields."""
    coords = d.get("coordinates") or {}
    det = detail_to_row(d)
    floor = det["floor"]
    if floor is None:  # same fallback as in training: the address, e.g. "..., 3 tr"
        f = address_floor(pd.Series([d.get("streetAddress")]))[0]
        floor = None if pd.isna(f) else float(f)
    return {
        "id": d.get("id"),
        "street_address": d.get("streetAddress"),
        "district": det["district"],
        "lat": coords.get("lat"),
        "lon": coords.get("long"),
        "living_area": parse_number(d.get("livingArea")),
        "supplemental_area": parse_number(d.get("supplementalArea")),
        "rooms": parse_number(d.get("numberOfRooms")),
        "monthly_fee": _money(d.get("fee")),
        "asking_price": _money(d.get("askingPrice")),
        "floor": floor,
        "floors_in_building": det["floors_in_building"],
        "construction_year": det["construction_year"],
        "tenure": None if det["tenure"] in UNKNOWN_TENURE else det["tenure"],
    }


def fetch(url: str, client=None) -> Tuple[dict, List[str]]:
    """Fetch and validate a listing. Returns (row, warnings); raises NotSupported."""
    url = check_url(url)
    if client is None:
        from .client import Client
        client = Client(delay=0)
    try:
        html = client.get(url, max_retries=2)
    except LookupError:
        raise NotSupported(f"listing not found (removed or sold?): {url}")
    d = parse_listing_page(html)
    if d is None:
        raise NotSupported("no for-sale listing on that page (sold, removed, or a project page?)")
    errors, warnings = check(d)
    if errors:
        raise NotSupported("; ".join(errors))
    row = to_row(d)
    missing = [name for name, key in [("floor", "floor"), ("construction year", "construction_year")]
               if row[key] is None]
    if missing:
        warnings.append(f"{' and '.join(missing)} not given: predicted without "
                        f"{'them' if len(missing) > 1 else 'it'}, so less certain")
    return row, warnings
