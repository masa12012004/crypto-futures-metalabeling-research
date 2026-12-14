"""
Minimal, dependency-light REST client for Delta Exchange (v2 API).

Public endpoints (e.g. GET /v2/products) need no credentials. Signing is
implemented anyway so the same client can be reused for private endpoints
(orders, positions, wallet) without a rewrite.

Signature scheme (per Delta docs):
    payload   = method + timestamp + path + query_string + body
    signature = HMAC-SHA256(api_secret, payload).hexdigest()
Signatures expire in ~5 seconds, so the timestamp is generated per request.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from typing import Any, Dict, Iterator, Optional
from urllib.parse import urlencode

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)


class DeltaAPIError(RuntimeError):
    """Raised when Delta returns success=false or a non-2xx response."""


class DeltaRestClient:
    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        timeout: int = 20,
        max_retries: int = 3,
        user_agent: str = "python-delta-futures-fetcher/1.0",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or None
        self.api_secret = api_secret or None
        self.timeout = timeout

        self.session = requests.Session()
        retry = Retry(
            total=max_retries,
            backoff_factor=0.8,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=10)
        self.session.mount("https://", adapter)
        self.session.headers.update(
            {"Accept": "application/json", "User-Agent": user_agent}
        )

    # ------------------------------------------------------------------ auth
    @property
    def authenticated(self) -> bool:
        return bool(self.api_key and self.api_secret)

    def _sign(self, method: str, path: str, query_string: str, body: str = "") -> Dict[str, str]:
        timestamp = str(int(time.time()))
        payload = f"{method}{timestamp}{path}{query_string}{body}"
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return {
            "api-key": self.api_key,
            "timestamp": timestamp,
            "signature": signature,
        }

    # --------------------------------------------------------------- request
    def request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        auth: bool = False,
    ) -> Dict[str, Any]:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        # The signed query string must byte-for-byte match what is sent.
        query_string = f"?{urlencode(params)}" if params else ""
        url = f"{self.base_url}{path}{query_string}"

        headers: Dict[str, str] = {}
        if auth:
            if not self.authenticated:
                raise DeltaAPIError(
                    "DELTA_API_KEY / DELTA_API_SECRET are required for this endpoint."
                )
            headers.update(self._sign(method, path, query_string))

        resp = self.session.request(method, url, headers=headers, timeout=self.timeout)
        if resp.status_code >= 400:
            raise DeltaAPIError(f"HTTP {resp.status_code} for {path}: {resp.text[:500]}")

        data = resp.json()
        if isinstance(data, dict) and data.get("success") is False:
            raise DeltaAPIError(f"API error for {path}: {data.get('error')}")
        return data

    # -------------------------------------------------------------- products
    def iter_products(
        self,
        contract_types: Optional[str] = None,
        states: Optional[str] = None,
        page_size: int = 100,
        auth: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        """Cursor-paginate GET /v2/products and yield each product dict."""
        after: Optional[str] = None
        seen = 0
        while True:
            payload = self.request(
                "GET",
                "/v2/products",
                params={
                    "contract_types": contract_types,
                    "states": states,
                    "page_size": page_size,
                    "after": after,
                },
                auth=auth,
            )
            batch = payload.get("result") or []
            for product in batch:
                seen += 1
                yield product

            after = (payload.get("meta") or {}).get("after")
            log.debug("fetched %d products so far (next cursor=%s)", seen, after)
            if not after or not batch:
                return

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "DeltaRestClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
