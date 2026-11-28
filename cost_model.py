"""
Measured trading cost, instead of an assumed one.

- The daily Massive bars (2024-10 -> 2026-09) hold trade prices only, no bid/ask, so any backtest
  on them needs a cost model. This builds one from the Yahoo snapshots, which do have bid/ask.
- Cost unit = half-spread / mid, the share of the mid price given up on one side of one leg.
- Reported per bucket of (days to expiry, |log(strike/spot)|, mid price, open interest), because
  the spread on a cheap far-out weekly is a different animal from a liquid 30-day near-the-money.
- Writes data/market/spread_cost.csv: the median and 75th percentile per bucket, for backtests to
  join on. The 75th percentile is the conservative number; the median is what a patient order gets.
"""
import glob

import numpy as np
import pandas as pd

DTE_BINS = [0, 2, 7, 21, 45, 90, 10_000]
MONEY_BINS = [0, 0.01, 0.03, 0.06, 0.12, 10]
PRICE_BINS = [0, 0.25, 1, 3, 10, 1e9]
OI_BINS = [-1, 0, 100, 1000, 1e12]


def load():
    files = sorted(glob.glob("data/yahoo/*.csv.gz")) + sorted(glob.glob("data/yahoo_broad/*.csv.gz"))
    q = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    q["expiration"] = pd.to_datetime(q["expiration"])
    q["asof"] = pd.to_datetime(q["snapshot_time"].str.slice(0, 10))
    q["dte"] = (q["expiration"] - q["asof"]).dt.days
    q["mid"] = (q["bid"] + q["ask"]) / 2
    q["half"] = (q["ask"] - q["bid"]) / 2
    q = q[(q["bid"] > 0) & (q["ask"] > q["bid"]) & (q["mid"] > 0.02) & q["dte"].between(0, 400)]
    q["cost"] = q["half"] / q["mid"]
    q["absm"] = np.abs(np.log(q["strike"] / q["spot"]))
    return q


def table(q):
    q = q.assign(
        dte_b=pd.cut(q["dte"], DTE_BINS, right=False),
        m_b=pd.cut(q["absm"], MONEY_BINS, right=False),
        p_b=pd.cut(q["mid"], PRICE_BINS, right=False),
        oi_b=pd.cut(q["open_interest"].fillna(0), OI_BINS),
    )
    g = q.groupby(["dte_b", "m_b", "p_b"], observed=True)["cost"]
    out = g.agg(n="size", median="median", p75=lambda s: s.quantile(0.75)).reset_index()
    return q, out[out["n"] >= 30]


if __name__ == "__main__":
    q = load()
    print(f"{len(q):,} quotes, {q['asof'].nunique()} days, {q['ticker'].nunique()} tickers")
    q, out = table(q)
    for col, name in [("dte_b", "days to expiry"), ("m_b", "|log moneyness|"), ("p_b", "mid price"), ("oi_b", "open interest")]:
        s = q.groupby(col, observed=True)["cost"].agg(n="size", median="median", p75=lambda x: x.quantile(0.75))
        print(f"\nhalf-spread / mid by {name}:")
        print(s.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nliquid core (dte 7-45, |m| < 0.06, mid > $1, OI > 100):")
    core = q[(q["dte"].between(7, 45)) & (q["absm"] < 0.06) & (q["mid"] > 1) & (q["open_interest"].fillna(0) > 100)]
    print(f"  {len(core):,} quotes, median {core['cost'].median():.3f}, p75 {core['cost'].quantile(0.75):.3f}")
    out.to_csv("data/market/spread_cost.csv", index=False)
    print(f"\nwrote data/market/spread_cost.csv ({len(out)} buckets)")
