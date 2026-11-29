"""
R4 of HYPOTHESES.md re-run on the full Databento panel (2013-2026) instead of the two-year Massive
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


def _delta(kind, S, K, T, r, iv):
    d1 = (np.log(S / K) + (r + iv ** 2 / 2) * T) / (iv * np.sqrt(T))
    return norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1


def hedge_pnl(book, exp, contracts, path, tbill, costs):
    """Stock P&L of hedging a book's delta to zero at every close.

    book = [(kind, strike, iv, qty)], qty signed (-1 sold, +1 bought) in units of `contracts`. The
    hedge holds minus the book's delta, so it covers the wings as well as the pair: hedging only the
    short legs leaves the wings' delta naked, which is not what R5 pre-registered.
    """
    pnl, prev_h, prev_S = 0.0, 0.0, None
    for dt, S in path.items():
        T = max((exp - dt).days, 0) / 365
        if prev_S is not None:
            pnl += prev_h * (S - prev_S) * 100 * contracts
        h = 0.0 if T <= 0 else -sum(q * _delta(k, S, K, T, tbill, iv) for k, K, iv, q in book)
        pnl -= costs * abs(h - prev_h) * S * 100 * contracts * HEDGE_COST
        prev_h, prev_S = h, S
    return pnl


def short_pair_book(leg):
    return [("call", leg["k_call"], leg["iv"], -1.0), ("put", leg["k_put"], leg["iv"], -1.0)]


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
    return pnl + hedge_pnl(short_pair_book(leg), leg["exp"], n, spot_path, tbill, 1.0)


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
    sd = d["pnl"].std()
    print(f"{name}\n  {len(d):,} trades {d['date'].min().date()}..{d['date'].max().date()}  "
          f"mean ${d['pnl'].mean():+,.0f}  median ${d['pnl'].median():+,.0f}  "
          f"sd ${sd:,.0f}  mean/sd {d['pnl'].mean() / sd:+.3f}  "
          f"win {(d['pnl'] > 0).mean():.0%}  t {nw_t(byday.values, lags):+.2f}\n"
          f"  halves ${h1:+,.0f} / ${h2:+,.0f}   5th pct ${d['pnl'].quantile(0.05):,.0f}  "
          f"worst ${d['pnl'].min():,.0f}  total ${d['pnl'].sum():+,.0f}")
    return d


if __name__ == "__main__":
    full = run(1.0)
    report("R4, full bid/ask (the number that decides)", full)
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
        report("R4 at half the spread (information only, decides nothing)", run(0.5))


# ---- round 4 ----------------------------------------------------------------
# - R5 is R4 with bought wings: the same short pair, plus a put at or below 0.95 x spot and a call at
#   or above 1.05 x spot, so a March-2020 move costs a known amount instead of $53,772.
# - R6 is R4 with a VIX floor, chosen on 2013-2019 and confirmed once on 2020-2026, because the
#   quintile table that suggested it was seen first.
WING_LO, WING_HI = 0.95, 1.05


def wings_on(day_rows, leg, tbill):
    """The put at the first strike <= 0.95 x spot and the call at the first >= 1.05 x spot."""
    d = day_rows[day_rows["expiration"] == leg["exp"]]
    pu = d[(d["type"] == "put") & (d["strike"] <= WING_LO * leg["spot"])]
    ca = d[(d["type"] == "call") & (d["strike"] >= WING_HI * leg["spot"])]
    if pu.empty or ca.empty:
        return None
    pu, ca = pu.loc[pu["strike"].idxmax()], ca.loc[ca["strike"].idxmin()]
    T = max(leg["dte"], 1) / 365
    iv = implied_vol_many([ca["mid"], pu["mid"]], [leg["spot"]] * 2,
                          [ca["strike"], pu["strike"]], [T] * 2, tbill, ["call", "put"])
    if not np.isfinite(iv).all():
        return None
    return dict(k_put=float(pu["strike"]), k_call=float(ca["strike"]),
                p_ask=float(pu["ask"]), c_ask=float(ca["ask"]),
                p_mid=float(pu["mid"]), c_mid=float(ca["mid"]),
                c_iv=float(iv[0]), p_iv=float(iv[1]))


def one_trade_capped(leg, wing, spot_path, tbill, fill):
    """R5: the short pair plus bought wings, delta-hedged, held to expiry."""
    n = VEGA / leg["vega"] / 100
    credit = sum(m - fill * (m - b) for m, b in ((leg["c_mid"], leg["c_bid"]),
                                                 (leg["p_mid"], leg["p_bid"])))
    debit = sum(m + fill * (a - m) for m, a in ((wing["c_mid"], wing["c_ask"]),
                                                (wing["p_mid"], wing["p_ask"])))
    pnl = (credit - debit) * 100 * n - COMMISSION * 4 * n
    S = spot_path.iloc[-1]
    short_in = max(S - leg["k_call"], 0) + max(leg["k_put"] - S, 0)
    wing_in = max(S - wing["k_call"], 0) + max(wing["k_put"] - S, 0)
    pnl += (wing_in - short_in) * 100 * n
    pnl -= COMMISSION * 2 * n * ((short_in > 0) + (wing_in > 0))
    book = short_pair_book(leg) + [("call", wing["k_call"], wing["c_iv"], 1.0),
                                   ("put", wing["k_put"], wing["p_iv"], 1.0)]
    return pnl + hedge_pnl(book, leg["exp"], n, spot_path, tbill, 1.0)


def run4(fill=1.0):
    """Both round-4 rules in one pass over the panel, alongside R4 for comparison."""
    q = quotes()
    spots, spl = underlying(), splits()
    rates = pd.read_csv(ROOT / "data" / "market" / "vix_rates.csv")
    rates["date"] = pd.to_datetime(rates["date"])
    tb = rates.set_index("date")["tbill"].sort_index().ffill()
    vx = rates.set_index("date")["vix"].sort_index().ffill()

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
            rows = g[g["date"] == day]
            r = float(tb.asof(day))
            leg = pair_on(rows, r)
            if not leg:
                continue
            path = s.loc[(s.index >= day) & (s.index <= leg["exp"])]
            if len(path) < 2:
                continue
            if spl.get(tk) and any(day <= d <= leg["exp"] for d in spl[tk]):
                continue
            wing = wings_on(rows, leg, r)
            n = VEGA / leg["vega"] / 100           # contracts the $1,000-vega sizing implies
            # stored per CONTRACT as well, so any account size can be applied afterwards:
            # P&L is linear in contracts, hedge included, so pnl / n is the one-contract P&L.
            r4 = one_trade(leg, path, r, fill)
            r5 = one_trade_capped(leg, wing, path, r, fill) if wing else np.nan
            out.append((day, tk, leg["dte"], float(vx.asof(day)), leg["spot"], leg["vega"], n,
                        r4, r5, r4 / n, r5 / n,
                        # worst case of ONE capped contract: the strike gap less the net credit
                        (leg["k_put"] - wing["k_put"]) * 100 if wing else np.nan,
                        (wing["k_call"] - leg["k_call"]) * 100 if wing else np.nan))
    return pd.DataFrame(out, columns=["date", "ticker", "dte", "vix", "spot", "vega", "contracts",
                                      "r4", "r5", "r4_1c", "r5_1c", "put_gap", "call_gap"])
