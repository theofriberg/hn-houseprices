"""Extract sold-listing data from Hemnet HTML pages.

Hemnet is a Next.js App Router site: the data is embedded in the page as a
React Server Components "flight" payload, pushed in chunks via
`self.__next_f.push([1, "<text>"])`. Listing objects inside that text are
plain JSON tagged with `"__typename"`, so we locate them by typename and
decode the enclosing object.
"""

import json
import re
from typing import Iterator, List, Optional

_FLIGHT_RE = re.compile(r"self\.__next_f\.push\((\[.*?\])\)</script>", re.S)
_DECODER = json.JSONDecoder()


def flight_payload(html: str) -> str:
    parts = []
    for chunk in _FLIGHT_RE.findall(html):
        arr = json.loads(chunk)
        if len(arr) > 1 and isinstance(arr[1], str):
            parts.append(arr[1])
    return "".join(parts)


def _objects_of_type(buf: str, typename: str) -> Iterator[dict]:
    """Yield every JSON object in `buf` whose __typename is `typename`."""
    for m in re.finditer(r'"__typename":"%s"' % re.escape(typename), buf):
        depth, j = 0, m.start()
        while j >= 0:  # walk back to the '{' that opens this object
            c = buf[j]
            if c == "}":
                depth += 1
            elif c == "{":
                if depth == 0:
                    break
                depth -= 1
            j -= 1
        if j < 0:
            continue
        try:
            obj, _ = _DECODER.raw_decode(buf, j)
        except ValueError:
            continue
        yield obj


def is_challenge_page(html: str) -> bool:
    return "<title>Just a moment...</title>" in html or "challenges.cloudflare.com" in html[:5000]


def parse_search_page(html: str) -> dict:
    """Return {"total": int|None, "cards": [SaleCard dicts, deduplicated, in page order]}."""
    buf = flight_payload(html)
    cards, seen = [], set()
    for obj in _objects_of_type(buf, "SaleCard"):
        if obj.get("id") and obj["id"] not in seen:
            seen.add(obj["id"])
            cards.append(obj)
    m = re.search(r'"__typename":"SoldListingResults","total":(\d+)', buf)
    return {"total": int(m.group(1)) if m else None, "cards": cards}


def parse_detail_page(html: str) -> Optional[dict]:
    buf = flight_payload(html)
    best = None
    for obj in _objects_of_type(buf, "SoldPropertyListing"):
        # The page can contain several partial copies; keep the richest one.
        if best is None or len(obj) > len(best):
            best = obj
    return best


# ---------------------------------------------------------------- formatting

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def _clean(s: str) -> str:
    return s.replace("\xa0", " ").replace(" ", " ").replace(" ", " ")


def parse_number(s) -> Optional[float]:
    """'6 790 000 kr' -> 6790000.0, '2,5 rum' -> 2.5, '+11 %' -> 11.0, 'Pris på förfrågan' -> None."""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    s = _clean(str(s))
    m = re.search(r"[-+]?\d[\d ]*(?:,\d+)?", s)
    if not m:
        return None
    txt = m.group(0).replace(" ", "").replace(",", ".").lstrip("+")
    try:
        return float(txt)
    except ValueError:
        return None


def parse_area(s) -> tuple:
    """'48 m²' -> (48.0, None); '148+100 m²' -> (148.0, 100.0)."""
    if s is None:
        return None, None
    s = _clean(str(s))
    nums = [float(x.replace(",", ".")) for x in _NUM_RE.findall(s.replace(" ", ""))]
    if not nums:
        return None, None
    return nums[0], (nums[1] if len(nums) > 1 and "+" in s else None)


def area_from_slug(slug: str) -> Optional[str]:
    """'lagenhet-2rum-norrmalm-stockholms-kommun-wallingatan-16-347...' -> 'norrmalm'."""
    m = re.search(r"-\d+(?:[-,]\d+)?rum-(.+?)-stockholms-kommun-", slug or "")
    return m.group(1) if m else None


def parse_floor(s) -> tuple:
    """'2' -> (2, None); '3 av 5' -> (3, 5); 'BV av 4' -> (0, 4)."""
    if s is None:
        return None, None
    s = _clean(str(s)).lower()
    nums = [float(x.replace(",", ".")) for x in _NUM_RE.findall(s)]
    floor = None
    if s.strip().startswith(("bv", "bottenvåning", "entréplan")):
        floor = 0.0
    elif nums:
        floor = nums.pop(0)
    total = nums[0] if nums and "av" in s else None
    return floor, total


def parse_year(s) -> Optional[int]:
    """'1872' -> 1872; '1929-1930' -> 1929 (first year)."""
    if s is None:
        return None
    m = re.search(r"(1[5-9]\d\d|20\d\d)", str(s))
    return int(m.group(1)) if m else None


def _money(obj) -> Optional[float]:
    if isinstance(obj, dict):
        return parse_number(obj.get("amount"))
    return None


def _names(items) -> List[str]:
    out = []
    for it in items or []:
        if isinstance(it, dict):
            out.append(it.get("fullName") or it.get("name") or it.get("title") or "")
        else:
            out.append(str(it))
    return [x for x in out if x]


def parse_listing_page(html: str) -> Optional[dict]:
    """The for-sale listing on a /bostad/ page (ActivePropertyListing), or None."""
    buf = flight_payload(html)
    best = None
    for obj in _objects_of_type(buf, "ActivePropertyListing"):
        if best is None or len(obj) > len(best):
            best = obj
    return best
