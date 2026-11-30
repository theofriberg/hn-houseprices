"""Turn raw Hemnet objects into flat rows for the dataset.

Broker names, emails and phone numbers are deliberately dropped (personal data).
"""

from datetime import datetime, timezone
from typing import Optional

from .parse import (
    _money, _names, area_from_slug, parse_area, parse_floor, parse_number, parse_year,
)

BASE_URL = "https://www.hemnet.se/salda/"

CARD_COLUMNS = [
    "id", "url", "street_address", "area_slug", "location_description",
    "sold_date", "sold_timestamp", "final_price", "asking_price", "price_change_pct",
    "sqm_price", "living_area", "supplemental_area", "rooms", "monthly_fee",
    "land_area", "housing_form", "lat", "lon", "broker_agency", "listing_product",
]

DETAIL_COLUMNS = [
    "tenure", "district", "district_all", "floor", "floors_in_building",
    "construction_year", "construction_year_raw", "running_costs_yearly",
    "brf_name", "brf_orgnr", "times_viewed", "amenities", "n_sales_in_history",
    "detail_living_area", "detail_rooms", "detail_fee",
]

ALL_COLUMNS = CARD_COLUMNS + DETAIL_COLUMNS


def card_to_row(card: dict) -> dict:
    sold_ts = parse_number(card.get("soldAt"))
    living, supplemental = parse_area(card.get("livingArea"))
    land, _ = parse_area(card.get("landArea"))
    coords = card.get("coordinates") or {}
    housing = card.get("housingForm") or {}
    slug = card.get("slug") or ""
    return {
        "id": card.get("id"),
        "url": BASE_URL + slug if slug else None,
        "street_address": card.get("streetAddress"),
        "area_slug": area_from_slug(slug),
        "location_description": card.get("locationDescription"),
        "sold_date": (datetime.fromtimestamp(sold_ts, tz=timezone.utc).date().isoformat()
                      if sold_ts else None),
        "sold_timestamp": int(sold_ts) if sold_ts else None,
        "final_price": parse_number(card.get("finalPrice")),
        "asking_price": parse_number(card.get("askingPrice")),
        "price_change_pct": parse_number(card.get("priceChange")),
        "sqm_price": parse_number(card.get("squareMeterPrice")),
        "living_area": living,
        "supplemental_area": supplemental,
        "rooms": parse_number(card.get("rooms")),
        "monthly_fee": parse_number(card.get("fee")),
        "land_area": land,
        "housing_form": housing.get("symbol"),
        "lat": coords.get("lat"),
        "lon": coords.get("long"),
        "broker_agency": card.get("brokerAgencyName"),
        "listing_product": card.get("product"),
    }


def detail_to_row(d: Optional[dict]) -> dict:
    if not d:
        return {c: None for c in DETAIL_COLUMNS}
    floor, floors_total = parse_floor(d.get("formattedFloor"))
    districts = _names(d.get("districts"))
    brf = d.get("brf") or {}
    tenure = d.get("tenure") or {}
    running = d.get("runningCosts")
    return {
        "tenure": tenure.get("symbol"),
        # districts: most specific first (e.g. "Norrmalm"), then broader ones
        # such as "Stockholm - inom tullarna".
        "district": districts[0] if districts else None,
        "district_all": "; ".join(districts) or None,
        "floor": floor,
        "floors_in_building": floors_total,
        "construction_year": parse_year(d.get("legacyConstructionYear")),
        "construction_year_raw": d.get("legacyConstructionYear"),
        "running_costs_yearly": _money(running) if isinstance(running, dict) else parse_number(running),
        "brf_name": brf.get("name"),
        "brf_orgnr": brf.get("registrationNumber"),
        "times_viewed": parse_number(d.get("timesViewed")),
        "amenities": "; ".join(_names(d.get("relevantAmenities"))) or None,
        "n_sales_in_history": len(d.get("saleHistory") or []) or None,
        "detail_living_area": parse_number(d.get("livingArea")),
        "detail_rooms": parse_number(d.get("numberOfRooms")),
        "detail_fee": _money(d.get("fee")),
    }


def strip_personal(obj):
    """Remove broker personal fields before anything is written to disk."""
    if isinstance(obj, dict):
        return {
            k: strip_personal(v) for k, v in obj.items()
            if k not in {"broker", "brokerName", "brokerThumbnail", "email", "phoneNumber"}
        }
    if isinstance(obj, list):
        return [strip_personal(v) for v in obj]
    return obj
