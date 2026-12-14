# -*- coding: utf-8 -*-
r"""
===========================================================================
 CoinDCX 1-minute history downloader  --  CONFIG
===========================================================================
 UNIVERSE: the complete CoinDCX USDT perpetual futures board, 498
 instruments, captured 2026-09-16 17:24-17:29 IST from the exchange screen
 (sorted by 24h volume, BTC 15.88B down to ETHW 439K).

 The full board is listed on purpose. Selecting the universe up front --
 by recent performance, by a volume cut, by anything -- bakes that choice
 into every backtest downstream, and a choice made with knowledge of how
 the sample ended is look-ahead however carefully the parameters are
 refit. See PIPELINE.md section 5, where exactly that defect turned a
 +12.7% stat-arb result into -14.6%.

 So: download everything, then filter INSIDE each training window using
 UNIVERSE_META and the helpers below. A filter applied inside the
 walk-forward is a model decision and is tested out-of-sample. The same
 filter applied here, once, is an assumption that never gets tested.

 COST OF THE FULL PULL
   498 pairs x 90 days of 1m candles is roughly 7.5 GB of CSV plus a
   similar amount of JSON cache, and about 3,000 API calls. Budget ~15 GB
   of disk and 30-60 minutes. If that is too much, pull in tiers:

     python fetch_coindcx_1m.py --pairs $(python -c "import coindcx_config
        as c; print(' '.join(c.TIER_A))")

   TIER_A alone is 128 pairs and roughly 1.9 GB.
===========================================================================
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
LOG_DIR = os.path.join(BASE_DIR, "logs")


# ---------------------------------------------------------------------------
# 1. UNIVERSE METADATA
# ---------------------------------------------------------------------------
# symbol -> (max_leverage, last_price_usdt, change_24h_pct, vol_24h_musdt)
# Snapshot values, 2026-09-16. Price and change go stale within minutes and
# are kept only for reference; LEVERAGE and VOLUME are the two that matter,
# because they are stable properties of the contract and they decide
# tradability. Volume is in MILLIONS of USDT.
UNIVERSE_META = {
    "BTC": (100, 76191.6, -0.92, 15880.0),
    "ETH": (100, 2418.62, -2.27, 13450.0),
    "ZEC": (100, 1226.72, 8.77, 2380.0),
    "XRP": (100, 1.2953, -7.29, 2360.0),
    "SOL": (100, 97.99, -2.67, 2290.0),
    "XAU": (100, 4353.08, 1.53, 1680.0),
    "CL": (30, 98.75, 0.94, 1140.0),
    "LSK": (7, 0.6751, 77.92, 895.24),
    "HYPE": (30, 79.348, 0.49, 799.86),
    "XAG": (30, 64.98, 2.62, 596.27),
    "DOGE": (100, 0.08017, -2.74, 517.93),
    "AKE": (30, 0.028795, 20.23, 499.56),
    "BZ": (30, 102.11, 1.06, 469.52),
    "AIN": (7, 0.02533, -85.74, 415.16),
    "BNB": (100, 715.03, -0.54, 393.02),
    "ARB": (50, 0.16514, 21.57, 386.53),
    "UNI": (30, 6.374, -4.77, 309.72),
    "SUI": (100, 0.6915, -2.1, 281.74),
    "1000PEPE": (100, 0.0033585, -2.18, 244.85),
    "SYN": (30, 0.1867, 134.25, 239.63),
    "BR": (7, 0.53943, 91.36, 224.7),
    "ENA": (50, 0.14429, 2.49, 204.87),
    "ADA": (50, 0.1947, -4.56, 204.52),
    "NEAR": (30, 2.471, 4.31, 201.04),
    "PONS": (30, 0.5911, -7.34, 180.05),
    "LINK": (100, 10.866, -4.36, 170.04),
    "XLM": (30, 0.17634, -8.76, 166.47),
    "POWER": (30, 0.14335, -9.71, 148.67),
    "FIL": (30, 0.807, -7.46, 145.49),
    "PUMP": (30, 0.003646, 1.25, 134.03),
    "TAO": (30, 218.56, -2.48, 124.61),
    "AVAX": (50, 7.318, -1.99, 116.38),
    "TRUMP": (30, 1.874, -4.49, 114.32),
    "USELESS": (30, 0.23512, 16.11, 113.28),
    "SAGA": (30, 0.02026, -0.69, 106.82),
    "WLD": (30, 0.3687, -1.36, 102.81),
    "AAVE": (100, 120.38, -5.19, 96.53),
    "ONDO": (50, 0.3291, -4.97, 94.65),
    "LIT": (30, 4.3269, -1.68, 88.83),
    "MARSCOIN": (30, 0.09993, 11.98, 86.82),
    "VTHO": (30, 0.0006912, -5.26, 80.34),
    "BCH": (100, 219.02, -1.17, 79.32),
    "BTW": (7, 0.78338, 7.76, 70.13),
    "PAXG": (100, 4349.69, 1.52, 65.61),
    "DASH": (30, 54.11, 2.7, 65.41),
    "LTC": (100, 50.85, -2.86, 63.78),
    "INJ": (100, 5.403, -8.55, 54.69),
    "OP": (50, 0.09398, -5.01, 52.04),
    "DOT": (50, 0.9612, -2.72, 51.21),
    "TRX": (30, 0.33502, -1.04, 50.96),
    "ASTER": (30, 0.6782, -1.24, 50.75),
    "XMR": (30, 505.5, -1.81, 47.02),
    "HBAR": (30, 0.07444, -3.32, 46.98),
    "PENGU": (30, 0.006857, -1.83, 43.87),
    "1000SHIB": (50, 0.00488, -4.95, 43.77),
    "APT": (50, 0.5332, -6.57, 41.98),
    "IOST": (7, 0.0008382, 8.86, 41.57),
    "VVV": (30, 22.961, 4.24, 40.58),
    "CRV": (30, 0.3115, -7.26, 35.47),
    "UAI": (30, 0.33, -13.99, 35.04),
    "XPL": (30, 0.08247, 1.6, 35.04),
    "ASTR": (30, 0.006292, -9.09, 34.17),
    "CROSS": (30, 0.1307, 0.52, 33.91),
    "RAYSOL": (30, 1.3624, -1.05, 33.84),
    "FET": (30, 0.1528, -2.67, 33.63),
    "ON": (30, 0.1491, 3.4, 33.0),
    "CVC": (7, 0.0281, -4.55, 31.08),
    "TUT": (7, 0.01979, 1.59, 30.91),
    "ETC": (50, 7.212, -2.24, 30.41),
    "FARTCOIN": (30, 0.1375, -2.62, 30.18),
    "POL": (30, 0.09448, -2.23, 28.16),
    "CAP": (30, 0.05794, -9.21, 28.12),
    "TIA": (50, 0.3305, -3.25, 27.62),
    "PENDLE": (30, 2.2398, -3.69, 26.28),
    "FF": (30, 0.1357, -6.25, 26.24),
    "ETHFI": (50, 0.5947, -2.98, 25.72),
    "ICP": (30, 2.531, -0.86, 25.57),
    "STEEM": (30, 0.05724, 1.38, 25.24),
    "LAB": (30, 0.04854, -3.36, 25.21),
    "COPPER": (10, 6.523, 1.84, 22.68),
    "ZRO": (30, 0.9686, 3.65, 22.47),
    "LDO": (100, 0.3338, -6.55, 22.25),
    "ATOM": (30, 1.506, -4.56, 22.21),
    "VIRTUAL": (30, 0.5934, -1.61, 21.98),
    "JUP": (30, 0.2136, -7.17, 21.24),
    "ACE": (30, 0.1527, -5.3, 20.73),
    "WLFI": (30, 0.05703, -0.05, 20.28),
    "REZ": (30, 0.003571, -2.75, 20.06),
    "ARK": (30, 0.1526, 4.81, 19.75),
    "WIF": (50, 0.1787, -0.17, 19.67),
    "MON": (30, 0.02231, 0.54, 18.81),
    "1000BONK": (50, 0.002523, -4.9, 18.71),
    "PLAY": (30, 0.02816, -20.52, 18.24),
    "HEMI": (30, 0.0066, -0.42, 18.01),
    "LA": (30, 0.06648, 1.26, 17.63),
    "MTL": (30, 0.2909, 1.64, 17.52),
    "G": (30, 0.004207, 7.84, 17.47),
    "EIGEN": (30, 0.1949, -1.96, 17.2),
    "ZEN": (30, 6.546, 5.19, 17.11),
    "CHIP": (30, 0.03809, -5.88, 16.69),
    "FLOCK": (30, 0.06573, -6.26, 16.51),
    "T": (30, 0.004342, -7.71, 15.52),
    "SEI": (30, 0.042, -3.29, 15.44),
    "RENDER": (30, 1.307, -3.83, 14.32),
    "ALGO": (30, 0.08828, -6.2, 14.28),
    "4": (7, 0.023477, 14.68, 14.11),
    "AERO": (30, 0.5295, -3.46, 13.76),
    "JTO": (30, 0.4074, -7.49, 13.67),
    "CAKE": (30, 2.1878, -3.65, 13.41),
    "ZIL": (30, 0.003082, 5.33, 13.1),
    "RIVER": (30, 1.233, -0.4, 12.99),
    "BOME": (30, 0.0008743, 2.92, 12.89),
    "SOPH": (7, 0.003788, -2.35, 12.8),
    "ORDI": (100, 3.932, -2.96, 12.72),
    "POWR": (30, 0.0627, -0.1, 12.44),
    "HEI": (7, 0.12495, 10.47, 12.4),
    "ZKC": (30, 0.03825, -14.01, 11.93),
    "PUNDIX": (30, 0.11775, 5.25, 11.91),
    "SAND": (30, 0.03332, -4.0, 11.86),
    "STX": (30, 0.2376, -8.05, 11.49),
    "COTI": (30, 0.016665, -0.61, 11.2),
    "MINA": (30, 0.08183, -7.24, 11.11),
    "CYS": (30, 0.1297, 0.23, 11.09),
    "BEAT": (30, 0.0827, 0.85, 10.8),
    "SKYAI": (30, 0.0568, 9.19, 10.73),
    "BTR": (30, 0.05291, 5.53, 10.62),
    "TLM": (30, 0.001348, -1.53, 10.19),
    "KAITO": (30, 0.2846, -3.03, 10.03),
    "VET": (30, 0.007244, -1.48, 9.87),
    "PROM": (30, 5.334, -3.68, 9.71),
    "PYTH": (30, 0.05244, -2.4, 9.7),
    "HIVE": (30, 0.0507, -1.59, 9.68),
    "RE": (30, 0.4344, -0.5, 9.63),
    "BLESS": (7, 0.008724, 1.25, 9.11),
    "BANK": (7, 0.02704, -0.81, 9.11),
    "AR": (30, 2.498, -7.38, 9.11),
    "GALA": (100, 0.00162, -2.99, 8.92),
    "ZAMA": (30, 0.04692, 2.96, 8.67),
    "MORPHO": (30, 2.1096, -1.64, 8.5),
    "ONG": (30, 0.07654, -0.43, 8.36),
    "SPX": (30, 0.4773, -2.11, 8.32),
    "MMT": (30, 0.1287, -15.05, 8.31),
    "EDGE": (30, 0.6119, -0.63, 8.29),
    "RAVE": (30, 0.1666, -10.04, 8.21),
    "GIGGLE": (30, 33.82, -1.02, 7.89),
    "ARC": (30, 0.07747, -3.54, 7.87),
    "DEXE": (7, 1.746, -3.21, 7.72),
    "DYM": (30, 0.01469, 2.23, 7.65),
    "GRAM": (30, 1.312, -2.02, 7.55),
    "STRK": (30, 0.02699, -2.98, 7.55),
    "CHZ": (30, 0.01364, -3.4, 7.2),
    "EGLD": (30, 3.805, -5.21, 7.15),
    "KAS": (30, 0.03227, -4.98, 6.97),
    "PEOPLE": (30, 0.007421, -4.32, 6.92),
    "H": (7, 0.08868, 7.47, 6.75),
    "MUBARAK": (30, 0.02886, -1.6, 6.57),
    "SKY": (30, 0.05877, -5.39, 6.34),
    "IOTA": (30, 0.03876, -6.51, 6.25),
    "SENT": (30, 0.01509, 1.21, 6.17),
    "USDC": (30, 1.000217, 0.05, 6.11),
    "MET": (30, 0.1976, -2.47, 6.08),
    "RONIN": (30, 0.04849, -11.84, 6.03),
    "1000FLOKI": (50, 0.02324, -3.53, 6.02),
    "ZK": (30, 0.008939, -3.62, 5.99),
    "ORCA": (30, 1.308, -6.17, 5.86),
    "ENS": (30, 5.337, -5.04, 5.82),
    "NEIRO": (30, 7.981e-05, -2.03, 5.67),
    "HOME": (30, 0.005438, 3.38, 5.53),
    "SKR": (30, 0.01788, 1.49, 5.53),
    "AXS": (30, 0.9037, -2.24, 5.45),
    "KAVA": (30, 0.06587, -0.3, 5.44),
    "FORM": (30, 0.238, 1.97, 5.38),
    "1000LUNC": (7, 0.04807, -3.2, 5.38),
    "ARX": (30, 0.1636, -0.12, 5.37),
    "VELVET": (7, 0.0507, -0.59, 5.36),
    "CLO": (30, 0.06986, -8.48, 5.35),
    "SUSHI": (30, 0.2052, -3.66, 5.29),
    "AVAAI": (30, 0.009691, -3.29, 5.28),
    "AXL": (30, 0.0415, -8.55, 5.26),
    "DYDX": (30, 0.1052, -4.19, 5.21),
    "TRB": (30, 16.453, -1.09, 5.2),
    "KOMA": (7, 0.018688, 3.6, 5.12),
    "THETA": (30, 0.1785, -3.2, 5.07),
    "KITE": (30, 0.09992, -6.49, 4.97),
    "PNUT": (30, 0.04405, -2.05, 4.96),
    "ZORA": (30, 0.007357, -3.6, 4.95),
    "HUMA": (30, 0.023761, 3.04, 4.9),
    "EDEN": (7, 0.04586, -2.51, 4.9),
    "NOT": (30, 0.0004321, -4.06, 4.86),
    "BICO": (30, 0.01849, -2.12, 4.79),
    "RED": (30, 0.1313, -4.44, 4.78),
    "POLYX": (30, 0.03809, -5.48, 4.77),
    "GPS": (30, 0.010735, 0.65, 4.76),
    "0G": (30, 0.1848, -1.96, 4.73),
    "MAGMA": (30, 0.24169, 0.88, 4.69),
    "PIEVERSE": (30, 1.2091, 2.62, 4.68),
    "OPN": (30, 0.04368, -2.69, 4.66),
    "ALLO": (7, 0.20293, -6.2, 4.58),
    "STBL": (30, 0.0243, -8.37, 4.57),
    "RIF": (30, 0.07837, -3.48, 4.56),
    "KAT": (30, 0.004253, -1.07, 4.51),
    "BIO": (30, 0.02495, -0.08, 4.5),
    "GRIFFAIN": (30, 0.012908, 7.54, 4.45),
    "W": (30, 0.008915, -6.86, 4.42),
    "BERA": (30, 0.1773, -2.26, 4.38),
    "HOLO": (30, 0.05605, -4.11, 4.36),
    "APE": (50, 0.1232, -2.61, 4.32),
    "PORTAL": (7, 0.01832, -2.03, 4.26),
    "RVN": (30, 0.002041, -3.54, 4.24),
    "B": (30, 0.1965, -3.25, 4.19),
    "TREE": (30, 0.04047, -4.62, 4.17),
    "JASMY": (30, 0.00363, -3.87, 4.16),
    "JST": (30, 0.1161, 0.28, 4.16),
    "CC": (30, 0.09115, -3.97, 4.15),
    "DOS": (30, 0.1969, -4.69, 4.13),
    "APR": (30, 0.1565, 3.51, 4.12),
    "MIRA": (30, 0.04445, -6.54, 4.06),
    "KNC": (30, 0.1312, -8.51, 4.03),
    "ID": (30, 0.03221, -0.19, 4.01),
    "SLX": (30, 0.05904, -5.43, 3.99),
    "RUNE": (30, 0.4904, -2.89, 3.98),
    "PLUME": (30, 0.01227, -3.69, 3.98),
    "SAHARA": (30, 0.008181, -3.93, 3.97),
    "EUL": (30, 1.297, 2.68, 3.88),
    "GRT": (30, 0.01752, -1.46, 3.88),
    "CFX": (30, 0.04473, -3.35, 3.85),
    "UB": (30, 0.12888, 1.35, 3.84),
    "AIO": (30, 0.03776, -3.43, 3.83),
    "QNT": (30, 59.9, -4.56, 3.79),
    "AIGENSYN": (30, 0.01859, -4.08, 3.78),
    "XTZ": (30, 0.2467, -4.67, 3.76),
    "ESPORTS": (7, 0.00936, -4.59, 3.61),
    "ROBO": (30, 0.0081, -3.46, 3.6),
    "MOVR": (30, 0.7631, -2.81, 3.48),
    "SIGN": (30, 0.010637, 4.25, 3.47),
    "SYRUP": (30, 0.19974, -2.27, 3.45),
    "CFG": (30, 0.1015, -0.68, 3.43),
    "TRIA": (30, 0.003418, -1.64, 3.39),
    "MANA": (30, 0.07186, -1.68, 3.36),
    "IO": (30, 0.1205, -6.15, 3.35),
    "TAC": (30, 0.001723, -10.07, 3.28),
    "XVG": (30, 0.0027, 1.16, 3.25),
    "BABY": (30, 0.01071, -0.19, 3.24),
    "ALT": (30, 0.006277, -3.42, 3.23),
    "API3": (30, 0.223, -3.63, 3.21),
    "GLM": (30, 0.1105, -5.14, 3.18),
    "GAS": (30, 1.222, -1.93, 3.09),
    "GRASS": (30, 0.3215, 0.44, 3.09),
    "VANA": (30, 0.9177, -5.19, 3.08),
    "COMP": (30, 19.0, -1.04, 3.06),
    "OPEN": (30, 0.1374, 0.73, 3.02),
    "TURBO": (30, 0.0008745, -0.94, 3.0),
    "PHA": (30, 0.02613, -7.6, 3.0),
    "BSB": (7, 0.091, 0.08, 2.99),
    "INIT": (30, 0.06782, -3.32, 2.99),
    "MOVE": (30, 0.007594, -5.59, 2.98),
    "BB": (30, 0.00773, -2.28, 2.98),
    "BMT": (30, 0.01765, 1.91, 2.91),
    "CELO": (30, 0.07749, -4.63, 2.87),
    "DRIFT": (30, 0.01126, 0.81, 2.87),
    "NEO": (30, 2.08, -3.7, 2.87),
    "GRVT": (30, 0.1672, -1.76, 2.86),
    "BIRB": (30, 0.05932, -13.56, 2.83),
    "MEGA": (30, 0.03388, -1.6, 2.83),
    "DOGS": (30, 4.495e-05, -7.15, 2.79),
    "BASED": (30, 0.06056, -3.87, 2.78),
    "SPK": (30, 0.01795, -1.32, 2.76),
    "AWE": (30, 0.06371, 0.78, 2.72),
    "NAORIS": (30, 0.03136, -14.74, 2.7),
    "SQD": (30, 0.02749, -12.4, 2.68),
    "ENJ": (30, 0.02457, -2.62, 2.67),
    "PIPPIN": (30, 0.01676, -1.7, 2.65),
    "CYBER": (30, 0.2675, -5.38, 2.63),
    "EVAA": (30, 0.4397, -8.09, 2.61),
    "OPG": (30, 0.1013, -2.13, 2.59),
    "GWEI": (30, 0.02025, -5.33, 2.59),
    "ONT": (30, 0.04873, -3.41, 2.58),
    "SIREN": (7, 0.02429, -2.25, 2.57),
    "ROSE": (30, 0.006313, -4.71, 2.54),
    "SOMI": (30, 0.1559, 6.34, 2.51),
    "AVNT": (30, 0.0946, -4.21, 2.49),
    "LPT": (30, 1.321, -3.29, 2.48),
    "MITO": (30, 0.01369, -2.7, 2.48),
    "ILV": (30, 3.214, -6.7, 2.47),
    "BLUR": (30, 0.01651, -2.54, 2.46),
    "WAL": (30, 0.02656, -3.7, 2.44),
    "YFI": (30, 2019.0, -4.9, 2.44),
    "EPIC": (30, 0.3448, -1.57, 2.44),
    "S": (30, 0.02545, -1.96, 2.44),
    "MELANIA": (30, 0.09643, -5.14, 2.43),
    "SNX": (30, 0.1984, -3.6, 2.41),
    "1INCH": (30, 0.0879, -3.14, 2.39),
    "WAXP": (30, 0.004933, -6.2, 2.39),
    "DUSK": (30, 0.06691, -4.04, 2.36),
    "MOODENG": (30, 0.03786, -2.6, 2.36),
    "NIL": (30, 0.04037, -2.49, 2.35),
    "ANKR": (30, 0.004386, -4.84, 2.33),
    "TST": (30, 0.01489, -1.59, 2.3),
    "DOOD": (7, 0.001546, -3.19, 2.3),
    "CTR": (30, 0.011574, 1.43, 2.28),
    "MEME": (30, 0.0005077, -1.99, 2.27),
    "SOLV": (30, 0.004843, 3.11, 2.23),
    "NOM": (30, 0.001523, -2.68, 2.22),
    "AIXBT": (30, 0.01895, -1.97, 2.22),
    "KAIA": (30, 0.02704, -4.59, 2.2),
    "IMX": (30, 0.1173, -3.69, 2.19),
    "A": (30, 0.07606, -4.88, 2.14),
    "ENSO": (7, 0.9283, 1.99, 2.12),
    "PARTI": (30, 0.02138, -3.43, 2.11),
    "ONE": (30, 0.0006668, -2.94, 2.09),
    "FOGO": (30, 0.006021, -3.92, 2.09),
    "GMT": (30, 0.007069, -4.06, 2.08),
    "BEAMX": (30, 0.001546, -3.91, 2.08),
    "ARPA": (30, 0.009274, -4.74, 2.04),
    "ME": (30, 0.06066, -5.85, 2.04),
    "US": (30, 0.016718, 5.46, 2.04),
    "LINEA": (30, 0.00247, -2.26, 2.03),
    "ZBT": (30, 0.07588, -2.05, 2.02),
    "RLC": (30, 0.2704, -0.88, 2.0),
    "ACH": (30, 0.00507, 0.3, 2.0),
    "MANTRA": (30, 0.003947, -1.6, 1.99),
    "ATH": (30, 0.004237, -2.89, 1.95),
    "PROVE": (30, 0.1827, -3.59, 1.95),
    "ZRX": (30, 0.1076, -1.28, 1.94),
    "THE": (30, 0.06525, -2.03, 1.93),
    "ESP": (30, 0.081, -3.74, 1.93),
    "ERA": (30, 0.05587, -3.07, 1.92),
    "LUNA2": (30, 0.04374, -3.1, 1.92),
    "XPIN": (30, 0.000835, -1.76, 1.9),
    "TWT": (30, 0.5053, -3.49, 1.88),
    "AEVO": (50, 0.02074, -4.38, 1.87),
    "BIGTIME": (30, 0.007099, 0.48, 1.87),
    "BAT": (30, 0.07104, -4.12, 1.85),
    "XAN": (30, 0.011482, -2.27, 1.85),
    "QTUM": (30, 0.8601, -3.42, 1.83),
    "COW": (30, 0.1292, -3.15, 1.82),
    "IOTX": (30, 0.002853, -8.32, 1.81),
    "ICNT": (30, 0.0843, -7.16, 1.81),
    "MASK": (30, 0.4217, -3.98, 1.8),
    "ALICE": (30, 0.1252, -2.11, 1.8),
    "MYX": (30, 0.05709, -3.48, 1.78),
    "COOKIE": (30, 0.009783, -3.62, 1.77),
    "1000XEC": (30, 0.00709, -3.15, 1.74),
    "LIGHT": (30, 0.1649, -1.26, 1.74),
    "KSM": (30, 3.743, -2.27, 1.74),
    "ARKM": (30, 0.097, -2.12, 1.74),
    "GMX": (30, 7.001, -4.07, 1.73),
    "MERL": (30, 0.02322, 1.98, 1.72),
    "RESOLV": (30, 0.01592, -4.56, 1.71),
    "PRL": (30, 0.1082, -2.78, 1.69),
    "2Z": (30, 0.04587, -2.67, 1.66),
    "HYPER": (30, 0.06564, -4.08, 1.64),
    "SKL": (30, 0.003495, -4.19, 1.64),
    "TNSR": (30, 0.03331, -1.36, 1.63),
    "POPCAT": (30, 0.04368, -4.61, 1.63),
    "AVA": (30, 0.1595, -0.25, 1.61),
    "KMNO": (30, 0.02504, 0.93, 1.58),
    "YGG": (30, 0.02179, -1.27, 1.58),
    "BROCCOLI714": (30, 0.01757, -0.45, 1.57),
    "ANIME": (7, 0.002838, -3.27, 1.56),
    "HMSTR": (30, 0.000157, -0.88, 1.55),
    "STO": (30, 0.0374, -3.08, 1.54),
    "WOO": (30, 0.01035, -4.17, 1.54),
    "NIGHT": (30, 0.01995, -0.75, 1.53),
    "AKT": (30, 0.4948, -5.5, 1.53),
    "COAI": (30, 0.2935, 2.84, 1.52),
    "Q": (30, 0.024715, 1.55, 1.5),
    "BRETT": (30, 0.00474, 0.17, 1.49),
    "HANA": (30, 0.01486, -9.83, 1.49),
    "1000SATS": (30, 9.82e-06, -4.19, 1.48),
    "JELLYJELLY": (30, 0.05595, 0.14, 1.47),
    "1MBABYDOGE": (30, 0.0003581, -2.56, 1.47),
    "BSV": (30, 16.05, -3.89, 1.46),
    "RSR": (30, 0.001356, -3.9, 1.46),
    "1000RATS": (30, 0.04044, -1.58, 1.46),
    "TAIKO": (7, 0.07759, -1.45, 1.45),
    "SPACE": (30, 0.004302, -8.23, 1.45),
    "ORDER": (30, 0.03165, -7.16, 1.44),
    "PIXEL": (30, 0.004591, -2.94, 1.43),
    "ELSA": (30, 0.04905, -3.08, 1.42),
    "TAG": (30, 0.000764, 7.0, 1.41),
    "XAI": (30, 0.006792, -3.11, 1.41),
    "METIS": (30, 2.807, -4.91, 1.39),
    "ZKP": (30, 0.04193, -4.57, 1.38),
    "EDU": (30, 0.04832, -1.08, 1.38),
    "FIDA": (30, 0.01866, -2.05, 1.37),
    "O": (30, 0.5378, -1.16, 1.36),
    "STABLE": (30, 0.02697, -2.18, 1.35),
    "FLUX": (30, 0.05336, -5.51, 1.33),
    "FLOW": (30, 0.02622, -4.34, 1.31),
    "ARIA": (30, 0.03028, -3.17, 1.3),
    "CTSI": (30, 0.02425, -3.0, 1.3),
    "SCR": (30, 0.02081, -2.16, 1.29),
    "GENIUS": (30, 0.3034, 0.6, 1.29),
    "CATI": (30, 0.06207, -3.02, 1.28),
    "NEWT": (30, 0.04052, -5.35, 1.28),
    "AUCTION": (30, 3.231, -4.49, 1.28),
    "LAYER": (30, 0.06697, -1.34, 1.27),
    "AT": (30, 0.1472, -1.74, 1.27),
    "SOON": (30, 0.177, -0.67, 1.25),
    "MANTA": (30, 0.05603, -4.17, 1.25),
    "AIOT": (30, 0.04669, -1.87, 1.24),
    "ACU": (30, 0.11715, -4.69, 1.24),
    "INX": (30, 0.005794, -3.19, 1.23),
    "DIA": (30, 0.1167, -5.66, 1.22),
    "NMR": (30, 8.721, -1.36, 1.21),
    "NXPC": (30, 0.2097, -1.04, 1.21),
    "SSV": (30, 2.767, -0.61, 1.21),
    "CKB": (30, 0.0010678, -5.99, 1.21),
    "GUN": (30, 0.002505, -4.02, 1.2),
    "STG": (30, 0.1448, -3.34, 1.2),
    "ACT": (30, 0.009261, -1.04, 1.2),
    "SHELL": (30, 0.01992, -1.14, 1.19),
    "BARD": (30, 0.1183, -3.98, 1.19),
    "MAGIC": (30, 0.04162, -2.94, 1.18),
    "PTB": (30, 0.0006409, -4.95, 1.18),
    "CHILLGUY": (30, 0.01155, -2.64, 1.17),
    "BANANAS31": (30, 0.007237, -2.24, 1.17),
    "WET": (30, 0.05593, -7.49, 1.17),
    "LISTA": (30, 0.06989, -5.09, 1.16),
    "IN": (30, 0.02957, -4.77, 1.16),
    "BREV": (30, 0.07153, -3.66, 1.16),
    "DEEP": (30, 0.01434, -2.78, 1.15),
    "ALCH": (30, 0.0339, -3.8, 1.14),
    "GOAT": (30, 0.01539, -1.91, 1.13),
    "USUAL": (30, 0.01083, -5.17, 1.13),
    "LUMIA": (30, 0.07065, -2.5, 1.12),
    "KGEN": (30, 0.1557, -1.33, 1.12),
    "LYN": (30, 0.03279, -4.74, 1.12),
    "PROMPT": (30, 0.01917, -4.86, 1.11),
    "SWARMS": (30, 0.006837, -4.15, 1.09),
    "PHAROS": (30, 0.5039, 0.04, 1.08),
    "ZEREBRO": (30, 0.029901, 2.4, 1.07),
    "SUN": (30, 0.016582, -1.89, 1.05),
    "SUPER": (30, 0.11224, -2.87, 1.05),
    "ASR": (30, 0.819, -2.03, 1.05),
    "VELODROME": (30, 0.02281, -3.8, 1.05),
    "BNT": (30, 0.2986, -2.19, 1.04),
    "TOWNS": (30, 0.001718, -5.5, 1.04),
    "ZETA": (30, 0.03316, -4.55, 1.04),
    "FLUID": (30, 1.087, -5.89, 1.03),
    "M": (30, 1.1078, -0.2, 1.02),
    "KERNEL": (30, 0.03836, -4.98, 1.01),
    "C98": (30, 0.0135, -2.46, 1.01),
    "HOT": (30, 0.0003637, -2.18, 1.0),
    "WCT": (30, 0.03487, -4.73, 0.99861),
    "CETUS": (30, 0.01972, -2.95, 0.99576),
    "CGPT": (30, 0.01847, -4.55, 0.98735),
    "RARE": (30, 0.01129, -3.09, 0.98596),
    "BLUAI": (30, 0.011098, -4.75, 0.97865),
    "YB": (30, 0.07819, -2.57, 0.97655),
    "SXT": (30, 0.007715, -4.93, 0.96595),
    "OG": (30, 2.696, 2.12, 0.95783),
    "F": (30, 0.003102, -4.11, 0.95203),
    "ZEST": (30, 0.12535, -2.81, 0.9503),
    "JCT": (30, 0.001566, -0.76, 0.94788),
    "BEL": (30, 0.11315, -3.04, 0.94681),
    "1000000MOG": (30, 0.096, -4.1, 0.93746),
    "1000CAT": (30, 0.001951, -2.55, 0.93196),
    "SAFE": (30, 0.09063, -4.45, 0.91795),
    "DATAIP": (30, 0.1811, -2.79, 0.90264),
    "FHE": (30, 0.01967, -2.43, 0.89597),
    "MOCA": (30, 0.008711, -7.77, 0.88189),
    "MEW": (30, 0.0003839, -4.07, 0.8523),
    "RECALL": (30, 0.03917, -6.16, 0.83263),
    "TA": (30, 0.05094, -3.28, 0.83234),
    "BAND": (30, 0.1785, -3.82, 0.81196),
    "C": (30, 0.05493, -3.5, 0.7899),
    "CHR": (30, 0.01507, -3.89, 0.77659),
    "MAVIA": (7, 0.0282, -3.23, 0.76858),
    "SPELL": (30, 8.02e-05, -2.08, 0.76794),
    "FIGHT": (30, 0.003234, -2.85, 0.75971),
    "GTC": (30, 0.07389, -2.76, 0.75608),
    "USTC": (30, 0.005073, -3.35, 0.75278),
    "BAN": (7, 0.0678, -0.88, 0.74269),
    "MAV": (30, 0.009921, -3.23, 0.73449),
    "SAPIEN": (30, 0.07066, -3.93, 0.73287),
    "CLANKER": (30, 11.11, -3.14, 0.7291),
    "UMA": (30, 0.3507, -2.53, 0.71849),
    "ALPINE": (30, 0.3152, -1.99, 0.70571),
    "OGN": (30, 0.01701, -2.86, 0.70302),
    "TURTLE": (30, 0.03862, -2.72, 0.69079),
    "LQTY": (30, 0.2024, -3.89, 0.68181),
    "HAEDAL": (30, 0.01802, -3.17, 0.66518),
    "SFP": (30, 0.2671, -2.87, 0.66461),
    "XVS": (30, 2.918, -3.57, 0.66378),
    "BANANA": (30, 3.706, -1.57, 0.66325),
    "JOE": (30, 0.02759, -5.84, 0.65419),
    "TRUTH": (30, 0.013747, -3.91, 0.64496),
    "SONIC": (30, 0.02063, -7.11, 0.64245),
    "SANTOS": (30, 0.4706, -3.09, 0.62671),
    "DOLO": (30, 0.02314, -2.77, 0.61479),
    "RPL": (30, 1.601, -5.32, 0.57743),
    "SLP": (30, 0.0005883, -4.2, 0.56058),
    "FRAX": (30, 0.2565, -3.53, 0.54338),
    "CARV": (30, 0.03447, -4.57, 0.51982),
    "IRYS": (30, 0.01333, -2.63, 0.45769),
    "ETHW": (30, 0.2457, -1.88, 0.43861),
}


def _pair(sym):
    """CoinDCX futures pair string for a bare symbol."""
    return "B-%s_USDT" % sym


# ---------------------------------------------------------------------------
# 2. ASSET-CLASS TAGS
# ---------------------------------------------------------------------------
# Tokenised COMMODITIES, not crypto. Gold, silver, WTI, Brent, copper.
#
# These deserve attention rather than exclusion. Phase 1 found ONE factor
# explaining 36%% of variance across an all-crypto universe -- 18 contracts
# behaving like one position in 18 costumes. A gold or crude perp is driven
# by something else entirely, so these are the only instruments on the board
# with a real chance of being genuinely uncorrelated with crypto beta. That
# makes them disproportionately valuable to a market-neutral book.
#
# Two cautions. Their underlyings trade on exchanges with SESSION HOURS, so
# expect structured gaps and weekend behaviour a 24/7 crypto model does not
# anticipate. And XAU/XAG/BZ/CL carry a 0.01%% fee tier on CoinDCX, which is
# five times cheaper than the 0.05%% default -- the Phase 1 cost model should
# use the real per-symbol fee for these, not the blanket taker rate.
COMMODITIES = ["XAU", "CL", "XAG", "BZ", "COPPER"]

# STABLECOINS. Near-zero variance by design.
#
# These must be excluded from any correlation, cointegration or
# volatility-scaled calculation. A series with ~0 variance divides to
# infinity in a z-score, and it will appear "cointegrated" with literally
# every other series because its own deviation never grows. Left in, they
# would silently dominate a pair-selection scan with garbage.
STABLECOINS = ["USDC", "STABLE", "USTC", "FRAX"]

# Contracts CoinDCX caps at 7x or 10x while the board default is 30x.
# The exchange is saying it considers these unusually risky -- typically a
# recent listing, a token event, or thin real depth behind the quoted size.
# Not a reason to drop them, but a reason to size them differently and to
# distrust any backtest statistic that leans on one of them.
LOW_LEVERAGE_FLAGGED = ["LSK", "AIN", "BR", "BTW", "IOST", "CVC", "TUT", "COPPER", "4", "SOPH", "HEI", "BLESS", "BANK", "DEXE", "H", "1000LUNC", "VELVET", "KOMA", "EDEN", "ALLO", "PORTAL", "ESPORTS", "BSB", "SIREN", "DOOD", "ENSO", "ANIME", "TAIKO", "MAVIA", "BAN"]


# ---------------------------------------------------------------------------
# 3. LIQUIDITY TIERS
# ---------------------------------------------------------------------------
# Cut on 24h traded value, which is the stable property. Stablecoins are
# removed from every tier. Use these to stage the download, or as the
# starting universe for a filter you then re-derive inside each fold.
_M = UNIVERSE_META
_tradeable = [s for s in _M if s not in STABLECOINS]

TIER_A = sorted([s for s in _tradeable if _M[s][3] >= 10.0],
                key=lambda s: -_M[s][3])      # >= 10M USDT/24h
TIER_B = sorted([s for s in _tradeable if 3.0 <= _M[s][3] < 10.0],
                key=lambda s: -_M[s][3])      # 3-10M
TIER_C = sorted([s for s in _tradeable if 1.0 <= _M[s][3] < 3.0],
                key=lambda s: -_M[s][3])      # 1-3M
TIER_D = sorted([s for s in _tradeable if _M[s][3] < 1.0],
                key=lambda s: -_M[s][3])      # < 1M, likely untradeable

MAJORS = ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK",
          "DOT", "LTC", "BCH", "TRX", "XLM", "SUI", "NEAR", "APT", "ATOM"]


def pairs_for(symbols):
    """Bare symbols -> CoinDCX pair strings."""
    return [_pair(s) for s in symbols]


def filter_universe(min_vol_musdt=0.0, max_vol_musdt=None,
                    min_leverage=0, exclude_stables=True,
                    exclude_commodities=False, only=None):
    """Build a symbol list from the snapshot metadata.

    Convenience for staging downloads and for exploratory work. It is NOT a
    substitute for filtering inside the walk-forward: everything here is
    computed from a single 2026-09-16 snapshot, so any universe it returns
    carries that date's information. Fine for deciding what to download,
    wrong for deciding what a strategy may trade.
    """
    out = []
    for s, (lev, px, chg, vol) in _M.items():
        if exclude_stables and s in STABLECOINS:
            continue
        if exclude_commodities and s in COMMODITIES:
            continue
        if vol < min_vol_musdt:
            continue
        if max_vol_musdt is not None and vol >= max_vol_musdt:
            continue
        if lev < min_leverage:
            continue
        if only and s not in only:
            continue
        out.append(s)
    return sorted(out, key=lambda s: -_M[s][3])


# ---------------------------------------------------------------------------
# 4. PAIRS TO DOWNLOAD  -- the whole board
# ---------------------------------------------------------------------------
PAIRS = [
    "B-BTC_USDT",             # 15880M 100x
    "B-ETH_USDT",             # 13450M 100x
    "B-ZEC_USDT",             #  2380M 100x
    "B-XRP_USDT",             #  2360M 100x
    "B-SOL_USDT",             #  2290M 100x
    "B-XAU_USDT",             #  1680M 100x  # COMMODITY
    "B-CL_USDT",              #  1140M  30x  # COMMODITY
    "B-LSK_USDT",             #   895M   7x  # 7x flagged
    "B-HYPE_USDT",            #   800M  30x
    "B-XAG_USDT",             #   596M  30x  # COMMODITY
    "B-DOGE_USDT",            #   518M 100x
    "B-AKE_USDT",             #   500M  30x
    "B-BZ_USDT",              #   470M  30x  # COMMODITY
    "B-AIN_USDT",             #   415M   7x  # 7x flagged
    "B-BNB_USDT",             #   393M 100x
    "B-ARB_USDT",             #   387M  50x
    "B-UNI_USDT",             #   310M  30x
    "B-SUI_USDT",             #   282M 100x
    "B-1000PEPE_USDT",        #   245M 100x
    "B-SYN_USDT",             #   240M  30x
    "B-BR_USDT",              #   225M   7x  # 7x flagged
    "B-ENA_USDT",             #   205M  50x
    "B-ADA_USDT",             #   205M  50x
    "B-NEAR_USDT",            #   201M  30x
    "B-PONS_USDT",            #   180M  30x
    "B-LINK_USDT",            #   170M 100x
    "B-XLM_USDT",             #   166M  30x
    "B-POWER_USDT",           #   149M  30x
    "B-FIL_USDT",             #   145M  30x
    "B-PUMP_USDT",            #   134M  30x
    "B-TAO_USDT",             #   125M  30x
    "B-AVAX_USDT",            #   116M  50x
    "B-TRUMP_USDT",           #   114M  30x
    "B-USELESS_USDT",         #   113M  30x
    "B-SAGA_USDT",            #   107M  30x
    "B-WLD_USDT",             #   103M  30x
    "B-AAVE_USDT",            #    97M 100x
    "B-ONDO_USDT",            #    95M  50x
    "B-LIT_USDT",             #    89M  30x
    "B-MARSCOIN_USDT",        #    87M  30x
    "B-VTHO_USDT",            #    80M  30x
    "B-BCH_USDT",             #    79M 100x
    "B-BTW_USDT",             #    70M   7x  # 7x flagged
    "B-PAXG_USDT",            #    66M 100x
    "B-DASH_USDT",            #    65M  30x
    "B-LTC_USDT",             #    64M 100x
    "B-INJ_USDT",             #    55M 100x
    "B-OP_USDT",              #    52M  50x
    "B-DOT_USDT",             #    51M  50x
    "B-TRX_USDT",             #    51M  30x
    "B-ASTER_USDT",           #    51M  30x
    "B-XMR_USDT",             #    47M  30x
    "B-HBAR_USDT",            #    47M  30x
    "B-PENGU_USDT",           #    44M  30x
    "B-1000SHIB_USDT",        #    44M  50x
    "B-APT_USDT",             #    42M  50x
    "B-IOST_USDT",            #    42M   7x  # 7x flagged
    "B-VVV_USDT",             #    41M  30x
    "B-CRV_USDT",             #    35M  30x
    "B-UAI_USDT",             #    35M  30x
    "B-XPL_USDT",             #    35M  30x
    "B-ASTR_USDT",            #    34M  30x
    "B-CROSS_USDT",           #    34M  30x
    "B-RAYSOL_USDT",          #    34M  30x
    "B-FET_USDT",             #    34M  30x
    "B-ON_USDT",              #    33M  30x
    "B-CVC_USDT",             #    31M   7x  # 7x flagged
    "B-TUT_USDT",             #    31M   7x  # 7x flagged
    "B-ETC_USDT",             #    30M  50x
    "B-FARTCOIN_USDT",        #    30M  30x
    "B-POL_USDT",             #    28M  30x
    "B-CAP_USDT",             #    28M  30x
    "B-TIA_USDT",             #    28M  50x
    "B-PENDLE_USDT",          #    26M  30x
    "B-FF_USDT",              #    26M  30x
    "B-ETHFI_USDT",           #    26M  50x
    "B-ICP_USDT",             #    26M  30x
    "B-STEEM_USDT",           #    25M  30x
    "B-LAB_USDT",             #    25M  30x
    "B-COPPER_USDT",          #    23M  10x  # COMMODITY
    "B-ZRO_USDT",             #    22M  30x
    "B-LDO_USDT",             #    22M 100x
    "B-ATOM_USDT",            #    22M  30x
    "B-VIRTUAL_USDT",         #    22M  30x
    "B-JUP_USDT",             #    21M  30x
    "B-ACE_USDT",             #    21M  30x
    "B-WLFI_USDT",            #    20M  30x
    "B-REZ_USDT",             #    20M  30x
    "B-ARK_USDT",             #    20M  30x
    "B-WIF_USDT",             #    20M  50x
    "B-MON_USDT",             #    19M  30x
    "B-1000BONK_USDT",        #    19M  50x
    "B-PLAY_USDT",            #    18M  30x
    "B-HEMI_USDT",            #    18M  30x
    "B-LA_USDT",              #    18M  30x
    "B-MTL_USDT",             #    18M  30x
    "B-G_USDT",               #    17M  30x
    "B-EIGEN_USDT",           #    17M  30x
    "B-ZEN_USDT",             #    17M  30x
    "B-CHIP_USDT",            #    17M  30x
    "B-FLOCK_USDT",           #    17M  30x
    "B-T_USDT",               #    16M  30x
    "B-SEI_USDT",             #    15M  30x
    "B-RENDER_USDT",          #    14M  30x
    "B-ALGO_USDT",            #    14M  30x
    "B-4_USDT",               #    14M   7x  # 7x flagged
    "B-AERO_USDT",            #    14M  30x
    "B-JTO_USDT",             #    14M  30x
    "B-CAKE_USDT",            #    13M  30x
    "B-ZIL_USDT",             #    13M  30x
    "B-RIVER_USDT",           #    13M  30x
    "B-BOME_USDT",            #    13M  30x
    "B-SOPH_USDT",            #    13M   7x  # 7x flagged
    "B-ORDI_USDT",            #    13M 100x
    "B-POWR_USDT",            #    12M  30x
    "B-HEI_USDT",             #    12M   7x  # 7x flagged
    "B-ZKC_USDT",             #    12M  30x
    "B-PUNDIX_USDT",          #    12M  30x
    "B-SAND_USDT",            #    12M  30x
    "B-STX_USDT",             #    11M  30x
    "B-COTI_USDT",            #    11M  30x
    "B-MINA_USDT",            #    11M  30x
    "B-CYS_USDT",             #    11M  30x
    "B-BEAT_USDT",            #    11M  30x
    "B-SKYAI_USDT",           #    11M  30x
    "B-BTR_USDT",             #    11M  30x
    "B-TLM_USDT",             #    10M  30x
    "B-KAITO_USDT",           #    10M  30x
    "B-VET_USDT",             #    10M  30x
    "B-PROM_USDT",            #    10M  30x
    "B-PYTH_USDT",            #    10M  30x
    "B-HIVE_USDT",            #    10M  30x
    "B-RE_USDT",              #    10M  30x
    "B-BLESS_USDT",           #     9M   7x  # 7x flagged
    "B-BANK_USDT",            #     9M   7x  # 7x flagged
    "B-AR_USDT",              #     9M  30x
    "B-GALA_USDT",            #     9M 100x
    "B-ZAMA_USDT",            #     9M  30x
    "B-MORPHO_USDT",          #     8M  30x
    "B-ONG_USDT",             #     8M  30x
    "B-SPX_USDT",             #     8M  30x
    "B-MMT_USDT",             #     8M  30x
    "B-EDGE_USDT",            #     8M  30x
    "B-RAVE_USDT",            #     8M  30x
    "B-GIGGLE_USDT",          #     8M  30x
    "B-ARC_USDT",             #     8M  30x
    "B-DEXE_USDT",            #     8M   7x  # 7x flagged
    "B-DYM_USDT",             #     8M  30x
    "B-GRAM_USDT",            #     8M  30x
    "B-STRK_USDT",            #     8M  30x
    "B-CHZ_USDT",             #     7M  30x
    "B-EGLD_USDT",            #     7M  30x
    "B-KAS_USDT",             #     7M  30x
    "B-PEOPLE_USDT",          #     7M  30x
    "B-H_USDT",               #     7M   7x  # 7x flagged
    "B-MUBARAK_USDT",         #     7M  30x
    "B-SKY_USDT",             #     6M  30x
    "B-IOTA_USDT",            #     6M  30x
    "B-SENT_USDT",            #     6M  30x
    "B-USDC_USDT",            #     6M  30x  # STABLECOIN
    "B-MET_USDT",             #     6M  30x
    "B-RONIN_USDT",           #     6M  30x
    "B-1000FLOKI_USDT",       #     6M  50x
    "B-ZK_USDT",              #     6M  30x
    "B-ORCA_USDT",            #     6M  30x
    "B-ENS_USDT",             #     6M  30x
    "B-NEIRO_USDT",           #     6M  30x
    "B-HOME_USDT",            #     6M  30x
    "B-SKR_USDT",             #     6M  30x
    "B-AXS_USDT",             #     5M  30x
    "B-KAVA_USDT",            #     5M  30x
    "B-FORM_USDT",            #     5M  30x
    "B-1000LUNC_USDT",        #     5M   7x  # 7x flagged
    "B-ARX_USDT",             #     5M  30x
    "B-VELVET_USDT",          #     5M   7x  # 7x flagged
    "B-CLO_USDT",             #     5M  30x
    "B-SUSHI_USDT",           #     5M  30x
    "B-AVAAI_USDT",           #     5M  30x
    "B-AXL_USDT",             #     5M  30x
    "B-DYDX_USDT",            #     5M  30x
    "B-TRB_USDT",             #     5M  30x
    "B-KOMA_USDT",            #     5M   7x  # 7x flagged
    "B-THETA_USDT",           #     5M  30x
    "B-KITE_USDT",            #     5M  30x
    "B-PNUT_USDT",            #     5M  30x
    "B-ZORA_USDT",            #     5M  30x
    "B-HUMA_USDT",            #     5M  30x
    "B-EDEN_USDT",            #     5M   7x  # 7x flagged
    "B-NOT_USDT",             #     5M  30x
    "B-BICO_USDT",            #     5M  30x
    "B-RED_USDT",             #     5M  30x
    "B-POLYX_USDT",           #     5M  30x
    "B-GPS_USDT",             #     5M  30x
    "B-0G_USDT",              #     5M  30x
    "B-MAGMA_USDT",           #     5M  30x
    "B-PIEVERSE_USDT",        #     5M  30x
    "B-OPN_USDT",             #     5M  30x
    "B-ALLO_USDT",            #     5M   7x  # 7x flagged
    "B-STBL_USDT",            #     5M  30x
    "B-RIF_USDT",             #     5M  30x
    "B-KAT_USDT",             #     5M  30x
    "B-BIO_USDT",             #     4M  30x
    "B-GRIFFAIN_USDT",        #     4M  30x
    "B-W_USDT",               #     4M  30x
    "B-BERA_USDT",            #     4M  30x
    "B-HOLO_USDT",            #     4M  30x
    "B-APE_USDT",             #     4M  50x
    "B-PORTAL_USDT",          #     4M   7x  # 7x flagged
    "B-RVN_USDT",             #     4M  30x
    "B-B_USDT",               #     4M  30x
    "B-TREE_USDT",            #     4M  30x
    "B-JASMY_USDT",           #     4M  30x
    "B-JST_USDT",             #     4M  30x
    "B-CC_USDT",              #     4M  30x
    "B-DOS_USDT",             #     4M  30x
    "B-APR_USDT",             #     4M  30x
    "B-MIRA_USDT",            #     4M  30x
    "B-KNC_USDT",             #     4M  30x
    "B-ID_USDT",              #     4M  30x
    "B-SLX_USDT",             #     4M  30x
    "B-RUNE_USDT",            #     4M  30x
    "B-PLUME_USDT",           #     4M  30x
    "B-SAHARA_USDT",          #     4M  30x
    "B-EUL_USDT",             #     4M  30x
    "B-GRT_USDT",             #     4M  30x
    "B-CFX_USDT",             #     4M  30x
    "B-UB_USDT",              #     4M  30x
    "B-AIO_USDT",             #     4M  30x
    "B-QNT_USDT",             #     4M  30x
    "B-AIGENSYN_USDT",        #     4M  30x
    "B-XTZ_USDT",             #     4M  30x
    "B-ESPORTS_USDT",         #     4M   7x  # 7x flagged
    "B-ROBO_USDT",            #     4M  30x
    "B-MOVR_USDT",            #     3M  30x
    "B-SIGN_USDT",            #     3M  30x
    "B-SYRUP_USDT",           #     3M  30x
    "B-CFG_USDT",             #     3M  30x
    "B-TRIA_USDT",            #     3M  30x
    "B-MANA_USDT",            #     3M  30x
    "B-IO_USDT",              #     3M  30x
    "B-TAC_USDT",             #     3M  30x
    "B-XVG_USDT",             #     3M  30x
    "B-BABY_USDT",            #     3M  30x
    "B-ALT_USDT",             #     3M  30x
    "B-API3_USDT",            #     3M  30x
    "B-GLM_USDT",             #     3M  30x
    "B-GAS_USDT",             #     3M  30x
    "B-GRASS_USDT",           #     3M  30x
    "B-VANA_USDT",            #     3M  30x
    "B-COMP_USDT",            #     3M  30x
    "B-OPEN_USDT",            #     3M  30x
    "B-TURBO_USDT",           #     3M  30x
    "B-PHA_USDT",             #     3M  30x
    "B-BSB_USDT",             #     3M   7x  # 7x flagged
    "B-INIT_USDT",            #     3M  30x
    "B-MOVE_USDT",            #     3M  30x
    "B-BB_USDT",              #     3M  30x
    "B-BMT_USDT",             #     3M  30x
    "B-CELO_USDT",            #     3M  30x
    "B-DRIFT_USDT",           #     3M  30x
    "B-NEO_USDT",             #     3M  30x
    "B-GRVT_USDT",            #     3M  30x
    "B-BIRB_USDT",            #     3M  30x
    "B-MEGA_USDT",            #     3M  30x
    "B-DOGS_USDT",            #     3M  30x
    "B-BASED_USDT",           #     3M  30x
    "B-SPK_USDT",             #     3M  30x
    "B-AWE_USDT",             #     3M  30x
    "B-NAORIS_USDT",          #     3M  30x
    "B-SQD_USDT",             #     3M  30x
    "B-ENJ_USDT",             #     3M  30x
    "B-PIPPIN_USDT",          #     3M  30x
    "B-CYBER_USDT",           #     3M  30x
    "B-EVAA_USDT",            #     3M  30x
    "B-OPG_USDT",             #     3M  30x
    "B-GWEI_USDT",            #     3M  30x
    "B-ONT_USDT",             #     3M  30x
    "B-SIREN_USDT",           #     3M   7x  # 7x flagged
    "B-ROSE_USDT",            #     3M  30x
    "B-SOMI_USDT",            #     3M  30x
    "B-AVNT_USDT",            #     2M  30x
    "B-LPT_USDT",             #     2M  30x
    "B-MITO_USDT",            #     2M  30x
    "B-ILV_USDT",             #     2M  30x
    "B-BLUR_USDT",            #     2M  30x
    "B-WAL_USDT",             #     2M  30x
    "B-YFI_USDT",             #     2M  30x
    "B-EPIC_USDT",            #     2M  30x
    "B-S_USDT",               #     2M  30x
    "B-MELANIA_USDT",         #     2M  30x
    "B-SNX_USDT",             #     2M  30x
    "B-1INCH_USDT",           #     2M  30x
    "B-WAXP_USDT",            #     2M  30x
    "B-DUSK_USDT",            #     2M  30x
    "B-MOODENG_USDT",         #     2M  30x
    "B-NIL_USDT",             #     2M  30x
    "B-ANKR_USDT",            #     2M  30x
    "B-TST_USDT",             #     2M  30x
    "B-DOOD_USDT",            #     2M   7x  # 7x flagged
    "B-CTR_USDT",             #     2M  30x
    "B-MEME_USDT",            #     2M  30x
    "B-SOLV_USDT",            #     2M  30x
    "B-NOM_USDT",             #     2M  30x
    "B-AIXBT_USDT",           #     2M  30x
    "B-KAIA_USDT",            #     2M  30x
    "B-IMX_USDT",             #     2M  30x
    "B-A_USDT",               #     2M  30x
    "B-ENSO_USDT",            #     2M   7x  # 7x flagged
    "B-PARTI_USDT",           #     2M  30x
    "B-ONE_USDT",             #     2M  30x
    "B-FOGO_USDT",            #     2M  30x
    "B-GMT_USDT",             #     2M  30x
    "B-BEAMX_USDT",           #     2M  30x
    "B-ARPA_USDT",            #     2M  30x
    "B-ME_USDT",              #     2M  30x
    "B-US_USDT",              #     2M  30x
    "B-LINEA_USDT",           #     2M  30x
    "B-ZBT_USDT",             #     2M  30x
    "B-RLC_USDT",             #     2M  30x
    "B-ACH_USDT",             #     2M  30x
    "B-MANTRA_USDT",          #     2M  30x
    "B-ATH_USDT",             #     2M  30x
    "B-PROVE_USDT",           #     2M  30x
    "B-ZRX_USDT",             #     2M  30x
    "B-THE_USDT",             #     2M  30x
    "B-ESP_USDT",             #     2M  30x
    "B-ERA_USDT",             #     2M  30x
    "B-LUNA2_USDT",           #     2M  30x
    "B-XPIN_USDT",            #     2M  30x
    "B-TWT_USDT",             #     2M  30x
    "B-AEVO_USDT",            #     2M  50x
    "B-BIGTIME_USDT",         #     2M  30x
    "B-BAT_USDT",             #     2M  30x
    "B-XAN_USDT",             #     2M  30x
    "B-QTUM_USDT",            #     2M  30x
    "B-COW_USDT",             #     2M  30x
    "B-IOTX_USDT",            #     2M  30x
    "B-ICNT_USDT",            #     2M  30x
    "B-MASK_USDT",            #     2M  30x
    "B-ALICE_USDT",           #     2M  30x
    "B-MYX_USDT",             #     2M  30x
    "B-COOKIE_USDT",          #     2M  30x
    "B-1000XEC_USDT",         #     2M  30x
    "B-LIGHT_USDT",           #     2M  30x
    "B-KSM_USDT",             #     2M  30x
    "B-ARKM_USDT",            #     2M  30x
    "B-GMX_USDT",             #     2M  30x
    "B-MERL_USDT",            #     2M  30x
    "B-RESOLV_USDT",          #     2M  30x
    "B-PRL_USDT",             #     2M  30x
    "B-2Z_USDT",              #     2M  30x
    "B-HYPER_USDT",           #     2M  30x
    "B-SKL_USDT",             #     2M  30x
    "B-TNSR_USDT",            #     2M  30x
    "B-POPCAT_USDT",          #     2M  30x
    "B-AVA_USDT",             #     2M  30x
    "B-KMNO_USDT",            #     2M  30x
    "B-YGG_USDT",             #     2M  30x
    "B-BROCCOLI714_USDT",     #     2M  30x
    "B-ANIME_USDT",           #     2M   7x  # 7x flagged
    "B-HMSTR_USDT",           #     2M  30x
    "B-STO_USDT",             #     2M  30x
    "B-WOO_USDT",             #     2M  30x
    "B-NIGHT_USDT",           #     2M  30x
    "B-AKT_USDT",             #     2M  30x
    "B-COAI_USDT",            #     2M  30x
    "B-Q_USDT",               #     2M  30x
    "B-BRETT_USDT",           #     1M  30x
    "B-HANA_USDT",            #     1M  30x
    "B-1000SATS_USDT",        #     1M  30x
    "B-JELLYJELLY_USDT",      #     1M  30x
    "B-1MBABYDOGE_USDT",      #     1M  30x
    "B-BSV_USDT",             #     1M  30x
    "B-RSR_USDT",             #     1M  30x
    "B-1000RATS_USDT",        #     1M  30x
    "B-TAIKO_USDT",           #     1M   7x  # 7x flagged
    "B-SPACE_USDT",           #     1M  30x
    "B-ORDER_USDT",           #     1M  30x
    "B-PIXEL_USDT",           #     1M  30x
    "B-ELSA_USDT",            #     1M  30x
    "B-TAG_USDT",             #     1M  30x
    "B-XAI_USDT",             #     1M  30x
    "B-METIS_USDT",           #     1M  30x
    "B-ZKP_USDT",             #     1M  30x
    "B-EDU_USDT",             #     1M  30x
    "B-FIDA_USDT",            #     1M  30x
    "B-O_USDT",               #     1M  30x
    "B-STABLE_USDT",          #     1M  30x  # STABLECOIN
    "B-FLUX_USDT",            #     1M  30x
    "B-FLOW_USDT",            #     1M  30x
    "B-ARIA_USDT",            #     1M  30x
    "B-CTSI_USDT",            #     1M  30x
    "B-SCR_USDT",             #     1M  30x
    "B-GENIUS_USDT",          #     1M  30x
    "B-CATI_USDT",            #     1M  30x
    "B-NEWT_USDT",            #     1M  30x
    "B-AUCTION_USDT",         #     1M  30x
    "B-LAYER_USDT",           #     1M  30x
    "B-AT_USDT",              #     1M  30x
    "B-SOON_USDT",            #     1M  30x
    "B-MANTA_USDT",           #     1M  30x
    "B-AIOT_USDT",            #     1M  30x
    "B-ACU_USDT",             #     1M  30x
    "B-INX_USDT",             #     1M  30x
    "B-DIA_USDT",             #     1M  30x
    "B-NMR_USDT",             #     1M  30x
    "B-NXPC_USDT",            #     1M  30x
    "B-SSV_USDT",             #     1M  30x
    "B-CKB_USDT",             #     1M  30x
    "B-GUN_USDT",             #     1M  30x
    "B-STG_USDT",             #     1M  30x
    "B-ACT_USDT",             #     1M  30x
    "B-SHELL_USDT",           #     1M  30x
    "B-BARD_USDT",            #     1M  30x
    "B-MAGIC_USDT",           #     1M  30x
    "B-PTB_USDT",             #     1M  30x
    "B-CHILLGUY_USDT",        #     1M  30x
    "B-BANANAS31_USDT",       #     1M  30x
    "B-WET_USDT",             #     1M  30x
    "B-LISTA_USDT",           #     1M  30x
    "B-IN_USDT",              #     1M  30x
    "B-BREV_USDT",            #     1M  30x
    "B-DEEP_USDT",            #     1M  30x
    "B-ALCH_USDT",            #     1M  30x
    "B-GOAT_USDT",            #     1M  30x
    "B-USUAL_USDT",           #     1M  30x
    "B-LUMIA_USDT",           #     1M  30x
    "B-KGEN_USDT",            #     1M  30x
    "B-LYN_USDT",             #     1M  30x
    "B-PROMPT_USDT",          #     1M  30x
    "B-SWARMS_USDT",          #     1M  30x
    "B-PHAROS_USDT",          #     1M  30x
    "B-ZEREBRO_USDT",         #     1M  30x
    "B-SUN_USDT",             #     1M  30x
    "B-SUPER_USDT",           #     1M  30x
    "B-ASR_USDT",             #     1M  30x
    "B-VELODROME_USDT",       #     1M  30x
    "B-BNT_USDT",             #     1M  30x
    "B-TOWNS_USDT",           #     1M  30x
    "B-ZETA_USDT",            #     1M  30x
    "B-FLUID_USDT",           #     1M  30x
    "B-M_USDT",               #     1M  30x
    "B-KERNEL_USDT",          #     1M  30x
    "B-C98_USDT",             #     1M  30x
    "B-HOT_USDT",             #     1M  30x
    "B-WCT_USDT",             #   999K  30x
    "B-CETUS_USDT",           #   996K  30x
    "B-CGPT_USDT",            #   987K  30x
    "B-RARE_USDT",            #   986K  30x
    "B-BLUAI_USDT",           #   979K  30x
    "B-YB_USDT",              #   977K  30x
    "B-SXT_USDT",             #   966K  30x
    "B-OG_USDT",              #   958K  30x
    "B-F_USDT",               #   952K  30x
    "B-ZEST_USDT",            #   950K  30x
    "B-JCT_USDT",             #   948K  30x
    "B-BEL_USDT",             #   947K  30x
    "B-1000000MOG_USDT",      #   937K  30x
    "B-1000CAT_USDT",         #   932K  30x
    "B-SAFE_USDT",            #   918K  30x
    "B-DATAIP_USDT",          #   903K  30x
    "B-FHE_USDT",             #   896K  30x
    "B-MOCA_USDT",            #   882K  30x
    "B-MEW_USDT",             #   852K  30x
    "B-RECALL_USDT",          #   833K  30x
    "B-TA_USDT",              #   832K  30x
    "B-BAND_USDT",            #   812K  30x
    "B-C_USDT",               #   790K  30x
    "B-CHR_USDT",             #   777K  30x
    "B-MAVIA_USDT",           #   769K   7x  # 7x flagged
    "B-SPELL_USDT",           #   768K  30x
    "B-FIGHT_USDT",           #   760K  30x
    "B-GTC_USDT",             #   756K  30x
    "B-USTC_USDT",            #   753K  30x  # STABLECOIN
    "B-BAN_USDT",             #   743K   7x  # 7x flagged
    "B-MAV_USDT",             #   734K  30x
    "B-SAPIEN_USDT",          #   733K  30x
    "B-CLANKER_USDT",         #   729K  30x
    "B-UMA_USDT",             #   718K  30x
    "B-ALPINE_USDT",          #   706K  30x
    "B-OGN_USDT",             #   703K  30x
    "B-TURTLE_USDT",          #   691K  30x
    "B-LQTY_USDT",            #   682K  30x
    "B-HAEDAL_USDT",          #   665K  30x
    "B-SFP_USDT",             #   665K  30x
    "B-XVS_USDT",             #   664K  30x
    "B-BANANA_USDT",          #   663K  30x
    "B-JOE_USDT",             #   654K  30x
    "B-TRUTH_USDT",           #   645K  30x
    "B-SONIC_USDT",           #   642K  30x
    "B-SANTOS_USDT",          #   627K  30x
    "B-DOLO_USDT",            #   615K  30x
    "B-RPL_USDT",             #   577K  30x
    "B-SLP_USDT",             #   561K  30x
    "B-FRAX_USDT",            #   543K  30x  # STABLECOIN
    "B-CARV_USDT",            #   520K  30x
    "B-IRYS_USDT",            #   458K  30x
    "B-ETHW_USDT",            #   439K  30x
]

assert len(PAIRS) == 498, "universe size changed unexpectedly"


# ---------------------------------------------------------------------------
# 5. WHAT / HOW MUCH TO DOWNLOAD
# ---------------------------------------------------------------------------
MARKET = "futures"

# 90 days is what Phases 1-2 ran on, and it was the binding constraint on
# every conclusion: 56 out-of-sample days gives a standard error of ~2.55 on
# an annualised Sharpe, so nothing could clear a multiple-testing bar
# regardless of quality. Raise this to 365 if CoinDCX retains the history --
# it does more for the project than any modelling change.
DAYS_BACK = 90

CHUNK_MINUTES = 25000


# ---------------------------------------------------------------------------
# 6. SPEED / POLITENESS
# ---------------------------------------------------------------------------
# 498 pairs is ~3,000 requests. Keep WORKERS and THROTTLE_RPS modest: a ban
# midway through a multi-hour pull costs far more than it saves. The cache
# makes the run resumable, so a stop is cheap and a ban is not.
WORKERS = 4
REQUEST_TIMEOUT = 60
MAX_RETRIES = 6
SLEEP_BETWEEN = 0.05
THROTTLE_RPS = 8


# ---------------------------------------------------------------------------
# 7. OUTPUT SHAPE
# ---------------------------------------------------------------------------
WRITE_COMBINED = False   # 498 pairs stacked would be ~65M rows. Do not.
FILL_GAPS = False
FLOAT_FMT = "{:.12g}"
