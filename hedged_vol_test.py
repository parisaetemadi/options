"""
D4 of HYPOTHESES.md re-run on the full Databento panel (2013-2026) instead of the two-year Massive
one, with real bid/ask instead of a modelled spread.

- The rule is unchanged from its pre-registration: SELL the near-the-money pair on SPY, QQQ and IWM in
  the nearest expiry with 21-45 days left, hedge the delta to zero at every close, hold to expiry.
- Nothing is fitted here and no parameter is searched. The only change is the sample: round 3 could
  not reject zero on 201 overlapping trades, so the same rule is measured on about six times as many.
- Costs are the real quotes: sell at the bid, buy at the ask, $0.70 per contract each way, 0.02% of
  traded notional per stock hedge. Half-spread fills are shown for information and decide nothing.
- Deltas come from Black-Scholes at the entry implied vol along the stock's real path, as in
  check_edge.py: the exit quote of a pair that moved deep in the money is often missing.
- Reported with the tail next to the mean (median, 5th percentile, worst trades), because a
  short-vol rule lives or dies on its tail and round 3's did not survive its own.

Run:  python hedged_vol_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from pricing import implied_vol_many

ROOT = Path(__file__).parent
TICKERS = ["SPY", "QQQ", "IWM"]
VEGA = 1000.0
COMMISSION = 0.70
HEDGE_COST = 0.0002
DTE_LO, DTE_HI = 21, 45
MAX_SPREAD = 0.5


# ---- data -------------------------------------------------------------------
def quotes():
    files = sorted((ROOT / "data" / "databento" / "quotes").glob("*/*/*.parquet"))
    cols = ["date", "ticker", "type", "strike", "expiration", "spot", "bid", "ask"]
    q = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    q = q[q["ticker"].isin(TICKERS)].copy()
    q["mid"] = (q["bid"] + q["ask"]) / 2
    q = q[(q["bid"] > 0) & (q["ask"] > q["bid"]) & (q["mid"] >= 0.05)
          & ((q["ask"] - q["bid"]) / q["mid"] <= MAX_SPREAD)]
    q["date"] = pd.to_datetime(q["date"])
    q["expiration"] = pd.to_datetime(q["expiration"])
    q["dte"] = (q["expiration"] - q["date"]).dt.days
    return q[q["dte"].between(1, 400)].reset_index(drop=True)


def underlying():
    s = pd.read_csv(ROOT / "data" / "databento" / "underlying.csv")
    s["date"] = pd.to_datetime(s["date"])
    return {t: g.set_index("date")["close"].sort_index() for t, g in s.groupby("ticker")}


def splits():
    sp = pd.read_csv(ROOT / "data" / "events" / "splits.csv")
    sp["date"] = pd.to_datetime(sp["date"])
    return {t: set(g["date"]) for t, g in sp.groupby("ticker")}


# ---- one trade --------------------------------------------------------------
def bs_vega(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * np.sqrt(T))
    return S * norm.pdf(d1) * np.sqrt(T) / 100


def pair_on(day_rows, tbill):
    """The OTM put just below the spot and the OTM call just above, nearest expiry in the dte band."""
    d = day_rows[day_rows["dte"].between(DTE_LO, DTE_HI)]
    if d.empty:
        return None
    exp = d.loc[d["dte"].idxmin(), "expiration"]
    d = d[d["expiration"] == exp]
    pu = d[(d["type"] == "put") & (d["strike"] <= d["spot"])]
    ca = d[(d["type"] == "call") & (d["strike"] >= d["spot"])]
    if pu.empty or ca.empty:
        return None
    pu, ca = pu.loc[pu["strike"].idxmax()], ca.loc[ca["strike"].idxmin()]
    T = max(int(ca["dte"]), 1) / 365
    iv = implied_vol_many([ca["mid"], pu["mid"]], [ca["spot"]] * 2, [ca["strike"], pu["strike"]],
                          [T] * 2, tbill, ["call", "put"])
    if not np.isfinite(iv).all():
        return None
    vega = sum(bs_vega(ca["spot"], k, T, tbill, v)
               for k, v in ((ca["strike"], iv[0]), (pu["strike"], iv[1])))
    if vega <= 0:
        return None
    return dict(exp=exp, dte=int(ca["dte"]), spot=float(ca["spot"]), iv=float(np.mean(iv)),
                vega=float(vega), k_call=float(ca["strike"]), k_put=float(pu["strike"]),
                c_bid=float(ca["bid"]), c_ask=float(ca["ask"]), c_mid=float(ca["mid"]),
                p_bid=float(pu["bid"]), p_ask=float(pu["ask"]), p_mid=float(pu["mid"]))


def hedge_pnl(leg, contracts, path, tbill, costs):
    """P&L of holding +(dc + dp - 1) of stock against the short pair, rebalanced at every close."""
    pnl, prev_h, prev_S = 0.0, 0.0, None
    for dt, S in path.items():
        T = max((leg["exp"] - dt).days, 0) / 365
        if prev_S is not None:
            pnl += prev_h * (S - prev_S) * 100 * contracts
        if T <= 0:
            h = 0.0
        else:
            sT = leg["iv"] * np.sqrt(T)
            dc = (np.log(S / leg["k_call"]) + (tbill + leg["iv"] ** 2 / 2) * T) / sT
            dp = (np.log(S / leg["k_put"]) + (tbill + leg["iv"] ** 2 / 2) * T) / sT
            h = norm.cdf(dc) + norm.cdf(dp) - 1
        pnl -= costs * abs(h - prev_h) * S * 100 * contracts * HEDGE_COST
        prev_h, prev_S = h, S
    return pnl


def one_trade(leg, spot_path, tbill, fill):
    """fill = share of the half-spread paid (1.0 = sell at the bid / buy at the ask, 0.5 = mid-ish)."""
    n = VEGA / leg["vega"] / 100
    credit = sum(m - fill * (m - b) for m, b in ((leg["c_mid"], leg["c_bid"]),
                                                 (leg["p_mid"], leg["p_bid"])))
    pnl = credit * 100 * n - COMMISSION * 2 * n
    S = spot_path.iloc[-1]
    intrinsic = max(S - leg["k_call"], 0) + max(leg["k_put"] - S, 0)
    pnl -= intrinsic * 100 * n
    if intrinsic > 0:
        pnl -= COMMISSION * 2 * n
    return pnl + hedge_pnl(leg, n, spot_path, tbill, 1.0)


# ---- run --------------------------------------------------------------------
def nw_t(x, lags):
    x = np.asarray(x, float)
    n = len(x)
    if n < 10:
        return np.nan
    e = x - x.mean()
    var = e @ e / n
    for L in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return x.mean() / np.sqrt(max(var, 1e-12) / n)


def run(fill):
    q = quotes()
    spots, spl = underlying(), splits()
    rates = pd.read_csv(ROOT / "data" / "market" / "vix_rates.csv")
    rates["date"] = pd.to_datetime(rates["date"])
    tb = rates.set_index("date")["tbill"].sort_index().ffill()

    out = []
    for tk, g in q.groupby("ticker", observed=True):
        s = spots.get(tk)
        if s is None:
            continue
        days = pd.DatetimeIndex(sorted(g["date"].unique()))
        iso = days.isocalendar()
        entries = pd.DatetimeIndex(sorted(
            pd.Series(days.values, index=range(len(days)))
            .groupby([iso["year"].values, iso["week"].values]).min().values))
        for day in entries:
            leg = pair_on(g[g["date"] == day], float(tb.asof(day)))
            if not leg:
                continue
            path = s.loc[(s.index >= day) & (s.index <= leg["exp"])]
            if len(path) < 2:
                continue
            if spl.get(tk) and any(day <= d <= leg["exp"] for d in spl[tk]):
                continue
            out.append((day, tk, one_trade(leg, path, float(tb.asof(day)), fill), leg["dte"]))
    return pd.DataFrame(out, columns=["date", "ticker", "pnl", "dte"])


def report(name, d):
    byday = d.groupby("date")["pnl"].sum()
    lags = int(np.ceil(d["dte"].median() / 7)) + 1
    mid = byday.index[len(byday) // 2]
    h1, h2 = byday[byday.index < mid].mean(), byday[byday.index >= mid].mean()
    print(f"{name}\n  {len(d):,} trades {d['date'].min().date()}..{d['date'].max().date()}  "
          f"mean ${d['pnl'].mean():+,.0f}  median ${d['pnl'].median():+,.0f}  "
          f"win {(d['pnl'] > 0).mean():.0%}  t {nw_t(byday.values, lags):+.2f}\n"
          f"  halves ${h1:+,.0f} / ${h2:+,.0f}   5th pct ${d['pnl'].quantile(0.05):,.0f}  "
          f"worst ${d['pnl'].min():,.0f}  total ${d['pnl'].sum():+,.0f}")
    return d


if __name__ == "__main__":
    full = run(1.0)
    report("D4, full bid/ask (the number that decides)", full)
    print("\nby year:")
    y = full.assign(yr=full["date"].dt.year).groupby("yr")["pnl"].agg(["size", "mean", "sum"])
    print(y.to_string(float_format=lambda v: f"{v:,.0f}"))
    print("\nby ticker:")
    print(full.groupby("ticker")["pnl"].agg(["size", "mean", "median"])
          .to_string(float_format=lambda v: f"{v:,.0f}"))
    print("\nworst 8 trades:")
    print(full.nsmallest(8, "pnl").to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
    if "--half" in sys.argv:
        print()
        report("D4 at half the spread (information only, decides nothing)", run(0.5))
