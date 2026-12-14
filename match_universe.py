#!/usr/bin/env python3
"""
Cross-reference the CoinDCX universe (coindcx_config.UNIVERSE_META) against the
contracts actually listed on Delta Exchange.

Matching is done on the BASE ASSET, not the ticker string, because the two
venues use different quote conventions (CoinDCX `B-BTC_USDT`, Delta `BTCUSD`)
and both apply size multipliers to cheap tokens (`1000PEPE`, `1MBABYDOGE`).
A naive string join silently drops every multiplier name; matching on the
stripped base and comparing multipliers separately does not.

    python match_universe.py                       # summary to stdout
    python match_universe.py --out matched.csv     # tradeable intersection
    python match_universe.py --tier TIER_A         # restrict to a config tier
    python match_universe.py --min-vol 10          # >= 10M USDT/24h on CoinDCX
    python match_universe.py --show-missing        # what CoinDCX has, Delta lacks
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

from delta_client import DeltaAPIError, DeltaRestClient

HERE = Path(__file__).resolve().parent

# Size-multiplier prefixes used by both venues, longest first so 1000000 wins
# over 1000. `1M` means one million, not "1 * M-something".
MULTIPLIER_RE = re.compile(r"^(1000000|10000|1000|100|1M)(?=[A-Z0-9])")


def split_multiplier(symbol: str) -> Tuple[str, str]:
    """'1000PEPE' -> ('PEPE', '1000');  'BTC' -> ('BTC', '1')."""
    m = MULTIPLIER_RE.match(symbol)
    if not m:
        return symbol, "1"
    mult = m.group(1)
    return symbol[m.end():], "1000000" if mult == "1M" else mult


def load_coindcx_config(path: Path):
    if not path.exists():
        raise SystemExit(f"coindcx_config.py not found at {path}")
    spec = importlib.util.spec_from_file_location("coindcx_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Match the CoinDCX universe to Delta listings.")
    p.add_argument("--config", default=str(HERE / "coindcx_config.py"))
    p.add_argument("--tier", default=None, help="TIER_A | TIER_B | TIER_C | TIER_D | MAJORS")
    p.add_argument("--min-vol", type=float, default=0.0, help="Min CoinDCX 24h volume, millions USDT.")
    p.add_argument("--exclude-stables", action="store_true", default=True)
    p.add_argument("--include-stables", dest="exclude_stables", action="store_false")
    p.add_argument("--out", default=None, help="Write the matched intersection to this CSV.")
    p.add_argument("--show-missing", action="store_true", help="List CoinDCX symbols with no Delta contract.")
    p.add_argument("--show-extra", action="store_true", help="List Delta contracts absent from the config.")
    p.add_argument("--states", default="live")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )
    log = logging.getLogger("match")

    cfg = load_coindcx_config(Path(args.config))
    meta: Dict[str, tuple] = cfg.UNIVERSE_META

    if args.tier:
        try:
            symbols = list(getattr(cfg, args.tier))
        except AttributeError:
            log.error("No such tier %r in the config.", args.tier)
            return 2
    else:
        symbols = list(meta)

    stables = set(getattr(cfg, "STABLECOINS", []))
    if args.exclude_stables:
        symbols = [s for s in symbols if s not in stables]
    symbols = [s for s in symbols if meta[s][3] >= args.min_vol]

    load_dotenv(HERE / ".env")
    base_url = os.getenv("DELTA_BASE_URL", "https://api.india.delta.exchange").strip()

    try:
        with DeltaRestClient(
            base_url,
            os.getenv("DELTA_API_KEY"),
            os.getenv("DELTA_API_SECRET"),
        ) as client:
            delta_products = list(
                client.iter_products(
                    contract_types="perpetual_futures,futures", states=args.states
                )
            )
    except DeltaAPIError as exc:
        log.error("%s", exc)
        return 1

    # base asset -> delta contract info
    delta_by_base: Dict[str, dict] = {}
    for p in delta_products:
        raw = (p.get("underlying_asset") or {}).get("symbol", "")
        base, mult = split_multiplier(str(raw))
        delta_by_base[base] = {
            "delta_symbol": p.get("symbol"),
            "delta_underlying": raw,
            "delta_multiplier": mult,
            "contract_type": p.get("contract_type"),
            "tick_size": p.get("tick_size"),
            "contract_value": p.get("contract_value"),
            "initial_margin": p.get("initial_margin"),
        }

    rows, missing = [], []
    for s in symbols:
        base, mult = split_multiplier(s)
        lev, px, chg, vol = meta[s]
        hit = delta_by_base.get(base)
        if not hit:
            missing.append((s, vol))
            continue
        rows.append(
            {
                "base_asset": base,
                "coindcx_symbol": s,
                "coindcx_pair": f"B-{s}_USDT",
                "coindcx_multiplier": mult,
                "coindcx_vol_musdt": vol,
                "coindcx_max_leverage": lev,
                "multiplier_match": mult == hit["delta_multiplier"],
                **hit,
            }
        )

    rows.sort(key=lambda r: -r["coindcx_vol_musdt"])
    matched_bases = {r["base_asset"] for r in rows}
    extra = [
        v["delta_symbol"]
        for k, v in delta_by_base.items()
        if k not in {split_multiplier(s)[0] for s in meta}
    ]

    log.info(
        "CoinDCX considered: %d | matched on Delta: %d | missing: %d | Delta-only: %d",
        len(symbols), len(rows), len(missing), len(extra),
    )

    mismatched = [r for r in rows if not r["multiplier_match"]]
    if mismatched:
        log.warning("MULTIPLIER MISMATCH - contract sizes differ, do not compare prices directly:")
        for r in mismatched:
            log.warning(
                "  %s (x%s) vs %s (x%s)",
                r["coindcx_symbol"], r["coindcx_multiplier"],
                r["delta_symbol"], r["delta_multiplier"],
            )

    if args.show_missing:
        print("\nOn CoinDCX, not on Delta (by 24h volume):")
        for s, vol in sorted(missing, key=lambda x: -x[1]):
            print(f"  {s:<14} {vol:>10.2f}M")

    if args.show_extra:
        print(f"\nOn Delta, not in the CoinDCX config ({len(extra)}):")
        for s in sorted(extra):
            print(f"  {s}")

    if args.out:
        fields = [
            "base_asset", "coindcx_symbol", "coindcx_pair", "delta_symbol",
            "delta_underlying", "coindcx_multiplier", "delta_multiplier",
            "multiplier_match", "coindcx_vol_musdt", "coindcx_max_leverage",
            "contract_type", "tick_size", "contract_value", "initial_margin",
        ]
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        log.info("Wrote %s (%d rows)", Path(args.out).resolve(), len(rows))
    else:
        for r in rows[:40]:
            print(
                f"  {r['coindcx_symbol']:<14} -> {r['delta_symbol']:<16} "
                f"{r['coindcx_vol_musdt']:>9.1f}M"
            )
        if len(rows) > 40:
            print(f"  ... {len(rows) - 40} more (use --out to write them all)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
