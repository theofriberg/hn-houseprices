"""Polite HTTP client for hemnet.se: fixed delay with jitter, retries, block detection."""

import random
import time
from typing import Optional
from urllib.parse import urlencode

from curl_cffi import requests

from .parse import is_challenge_page

SEARCH_URL = "https://www.hemnet.se/salda/bostader"


class BlockedError(RuntimeError):
    """Raised when Hemnet/Cloudflare keeps serving a challenge page or 403s."""


class Client:
    def __init__(self, delay: float = 2.0, max_retries: int = 4):
        self.delay = delay
        self.max_retries = max_retries
        self.session = requests.Session(impersonate="chrome")
        self.session.headers.update({"Accept-Language": "sv-SE,sv;q=0.9,en;q=0.8"})
        self._last = 0.0
        self.n_requests = 0

    def _wait(self):
        pause = self.delay * random.uniform(0.75, 1.5) - (time.monotonic() - self._last)
        if pause > 0:
            time.sleep(pause)

    def get(self, url: str, max_retries: Optional[int] = None) -> str:
        max_retries = max_retries or self.max_retries
        for attempt in range(1, max_retries + 1):
            self._wait()
            self._last = time.monotonic()
            self.n_requests += 1
            try:
                r = self.session.get(url, timeout=30)
            except Exception as e:  # network hiccup
                err = f"{type(e).__name__}: {e}"
            else:
                if r.status_code == 200 and not is_challenge_page(r.text):
                    return r.text
                if r.status_code == 404:
                    raise LookupError(url)
                err = f"HTTP {r.status_code}" + (" (challenge page)" if is_challenge_page(r.text) else "")
            if attempt == max_retries:
                break
            backoff = min(300, 15 * 2 ** (attempt - 1))
            print(f"  ! {err} on attempt {attempt}/{max_retries}; sleeping {backoff}s", flush=True)
            time.sleep(backoff)
        raise BlockedError(f"Giving up on {url}: {err}")

    def search_page(self, location_id: str, item_type: Optional[str],
                    price_min: int, price_max: Optional[int], page: int) -> str:
        params = [("location_ids[]", location_id)]
        if item_type:
            params.append(("item_types[]", item_type))
        params.append(("selling_price_min", price_min))
        if price_max is not None:
            params.append(("selling_price_max", price_max))
        if page > 1:
            params.append(("page", page))
        return self.get(SEARCH_URL + "?" + urlencode(params))
