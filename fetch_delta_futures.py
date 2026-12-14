#!/usr/bin/env python3
"""
Fetch every crypto futures contract listed on Delta Exchange.

Usage
-----
    python fetch_delta_futures.py                       # live perpetual + dated futures
    python fetch_delta_futures.py --states live,upcoming
    python fetch_delta_futures.py --contract-types perpetual_futures
    python fetch_delta_futures.py --all-contract-types  # includes options, spot, etc.
    python fetch_delta_futures.py --format json --out products.json
    python fetch_delta_futures.py --symbol-filter BTC

Configuration comes from a .env file next to this script (see .env.example).
GET /v2/products is a public endpoint; API keys are optional here but are
loaded and used to sign the request when present, so the same setup works
for the private endpoints you will add later.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from delta_client import DeltaAPIError, DeltaRestClient

HERE = Path(__file__).resolve().parent

# Futures-style contract types on Delta. Options / spot / MOVE are excluded
# unless --all-contract-types is passed.
FUTURES_CONTRACT_TYPES = (
    "perpetual_futures",
    "futures",
    "interest_rate_swaps",
    "spreads",
)

# Columns kept for the tabular (CSV / table) output.
FLAT_FIELDS = (
    "id",
    "symbol",
    "description",
    "contract_type",
    "state",
    "underlying_asset",
    "quoting_asset",
    "settling_asset",
    "tick_size",
    "contract_value",
    "initial_margin",
    "maintenance_margin",
    "maker_commission_rate",
    "taker_commission_rate",
    "max_leverage_notional",
    "launch_time",
    "settlement_time",
)


def flatten(product: Dict[str, Any]) -> Dict[str, Any]:
    """Pull the nested asset objects up into scalar columns."""

    def sym(key: str) -> str:
        node = product.get(key) or {}
        return node.get("symbol", "") if isinstance(node, dict) else str(node)

    row = {f: product.get(f) for f in FLAT_FIELDS}
    row["underlying_asset"] = sym("underlying_asset")
    row["quoting_asset"] = sym("quoting_asset")
    row["settling_asset"] = sym("settling_asset")
    return row


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fetch Delta Exchange futures contracts.")
    p.add_argument(
        "--contract-types",
        default=",".join(FUTURES_CONTRACT_TYPES),
        help="Comma-separated contract types (default: all futures-style types).",
    )
    p.add_argument(
        "--all-contract-types",
        action="store_true",
        help="Do not filter by contract type (returns options and spot too).",
    )
    p.add_argument(
        "--states",
        default="live",
        help="Comma-separated states: live, upcoming, expired, settled (default: live).",
    )
    p.add_argument("--symbol-filter", default=None, help="Keep symbols containing this substring (case-insensitive).")
    p.add_argument("--page-size", type=int, default=100)
    p.add_argument("--format", choices=("table", "csv", "json"), default="table")
    p.add_argument("--out", default=None, help="Write output to this file instead of stdout.")
    p.add_argument("--raw", action="store_true", help="With --format json, dump the full unflattened payload.")
    p.add_argument("--sign", action="store_true", help="Sign the request with the API key even though it is public.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )
    log = logging.getLogger("delta")

    load_dotenv(HERE / ".env")

    base_url = os.getenv("DELTA_BASE_URL", "https://api.india.delta.exchange").strip()
    api_key = (os.getenv("DELTA_API_KEY") or "").strip()
    api_secret = (os.getenv("DELTA_API_SECRET") or "").strip()

    if args.sign and not (api_key and api_secret):
        log.error("--sign requested but DELTA_API_KEY / DELTA_API_SECRET are not set in .env")
        return 2

    log.info("Base URL: %s (credentials %s)", base_url, "loaded" if api_key else "not set")

    contract_types = None if args.all_contract_types else args.contract_types

    try:
        with DeltaRestClient(base_url, api_key, api_secret) as client:
            products = list(
                client.iter_products(
                    contract_types=contract_types,
                    states=args.states,
                    page_size=args.page_size,
                    auth=args.sign,
                )
            )
    except DeltaAPIError as exc:
        log.error("%s", exc)
        return 1

    if args.symbol_filter:
        needle = args.symbol_filter.upper()
        products = [p for p in products if needle in str(p.get("symbol", "")).upper()]

    products.sort(key=lambda p: (str(p.get("contract_type")), str(p.get("symbol"))))
    log.info("Fetched %d contracts.", len(products))
    if not products:
        return 0

    rows = [flatten(p) for p in products]

    if args.format == "json":
        payload = json.dumps(products if args.raw else rows, indent=2, default=str)
        _emit_text(payload, args.out)
    elif args.format == "csv":
        _emit_csv(rows, args.out)
    else:
        _emit_text(_as_table(rows), args.out)

    if args.out:
        log.info("Wrote %s", Path(args.out).resolve())
    return 0


def _emit_text(text: str, out: str | None) -> None:
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")


def _emit_csv(rows: List[Dict[str, Any]], out: str | None) -> None:
    handle = open(out, "w", newline="", encoding="utf-8") if out else sys.stdout
    try:
        writer = csv.DictWriter(handle, fieldnames=list(FLAT_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if out:
            handle.close()


def _as_table(rows: List[Dict[str, Any]]) -> str:
    cols = ("symbol", "contract_type", "underlying_asset", "settling_asset", "tick_size", "state")
    widths = {c: max(len(c), *(len(str(r.get(c) or "")) for r in rows)) for c in cols}
    line = "  ".join(c.ljust(widths[c]) for c in cols)
    sep = "  ".join("-" * widths[c] for c in cols)
    body = [
        "  ".join(str(r.get(c) or "").ljust(widths[c]) for c in cols) for r in rows
    ]
    return "\n".join([line, sep, *body, "", f"{len(rows)} contracts"])


if __name__ == "__main__":
    raise SystemExit(main())
