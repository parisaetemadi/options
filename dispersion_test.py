"""
Round 3 of HYPOTHESES.md: the three vega-neutral relative-value rules (D1 dispersion, D2 calendar,
D3 index-vs-index), each run once at measured median spreads and again at the stress 75th percentile.

- Every trade here is vega-neutral by construction: the losing rounds 1-2 were all outright bets.
- Legs are ATM straddles from panel.py; cost per leg comes from cost_model.py's measured buckets.
- Held to expiry and settled on the underlying's close, so the entry spread is paid once (D2's long
  leg is an exception: it is sold on the short leg's expiry day and pays a second spread).
- P&L is summed per entry date and judged with a Newey-West t-stat, because overlapping holds make a
  plain t-stat too generous.

Run:  python dispersion_test.py
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import cost_model
import panel

VEGA = 1000.0        # $ per vol point per side
COMMISSION = 0.70
SINGLES = ["AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]


# ---- shared machinery -------------------------------------------------------
def bs_vega(S, K, T, r, sigma, q):
    d1 = (np.log(S / K) + (r - q + sigma ** 2 / 2) * T) / (sigma * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T) / 100


def cost_table():
    q = cost_model.load()
    q, _ = cost_model.table(q)
    g = q.groupby(["dte_b", "m_b", "p_b"], observed=True)["cost"]
    t = g.agg(n="size", median="median", p75=lambda s: s.quantile(0.75)).reset_index()
    return t[t["n"] >= 30]


COST = cost_table()
COST_MED = {(str(r.dte_b), str(r.m_b), str(r.p_b)): r.median for r in COST.itertuples()}
COST_P75 = {(str(r.dte_b), str(r.m_b), str(r.p_b)): r.p75 for r in COST.itertuples()}
FALLBACK = (COST["median"].median(), COST["p75"].median())


def leg_cost(dte, absm, mid, stress):
    """Measured half-spread / mid for this leg's bucket. stress=None -> zero cost (diagnostic)."""
    if stress is None:
        return 0.0
    kb = (str(pd.cut([dte], cost_model.DTE_BINS, right=False)[0]),
          str(pd.cut([absm], cost_model.MONEY_BINS, right=False)[0]),
          str(pd.cut([mid], cost_model.PRICE_BINS, right=False)[0]))
    d = COST_P75 if stress else COST_MED
    return d.get(kb, FALLBACK[1] if stress else FALLBACK[0])


def spot_series():
    s = pd.read_csv("data/stocks/ohlc_yahoo.csv")[["ticker", "date", "close"]]
    s["date"] = pd.to_datetime(s["date"])
    return {t: g.set_index("date")["close"].sort_index() for t, g in s.groupby("ticker")}


SPOT = spot_series()
ALL_DAYS = pd.DatetimeIndex(sorted(SPOT["SPY"].index))


def settle_price(ticker, expiration):
    s = SPOT.get(ticker)
    if s is None:
        return np.nan
    upto = s.loc[:expiration]
    return upto.iloc[-1] if len(upto) else np.nan


def atm_straddle(p, ticker, date, lo, hi):
    """The near-the-money pair in the nearest expiry with dte in [lo, hi].

    The daily data keeps out-of-the-money strikes only, so no two legs share a strike: the pair is
    the OTM put with the highest strike at or below the forward and the OTM call with the lowest
    strike at or above it, as in strategy_search.panel_for.
    """
    d = p[(p["ticker"] == ticker) & (p["date"] == date) & p["dte"].between(lo, hi)
          & p["iv"].between(0.03, 3) & (p["close"] > 0.02)]
    if d.empty:
        return None
    exp = d.loc[d["dte"].idxmin(), "expiration"]
    d = d[d["expiration"] == exp]
    pu = d[(d["type"] == "put") & (d["logm"] <= 0)]
    c = d[(d["type"] == "call") & (d["logm"] >= 0)]
    if pu.empty or c.empty:
        return None
    pu, c = pu.loc[pu["strike"].idxmax()], c.loc[c["strike"].idxmin()]
    if abs(pu["logm"]) > 0.05 or abs(c["logm"]) > 0.05:
        return None
    iv = (c["iv"] + pu["iv"]) / 2
    vega = sum(bs_vega(r["spot"], r["strike"], r["T"], r["tbill"], r["iv"], r["div_yield"])
               for r in (c, pu))
    return dict(ticker=ticker, exp=exp, dte=int(c["dte"]), spot=float(c["spot"]),
                div_yield=float(c["div_yield"]),
                k_call=float(c["strike"]), k_put=float(pu["strike"]), iv=float(iv),
                vega=float(vega), mid=float(c["close"] + pu["close"]),
                c_mid=float(c["close"]), p_mid=float(pu["close"]),
                c_absm=float(abs(c["logm"])), p_absm=float(abs(pu["logm"])))


def straddle_entry_cash(leg, contracts, side, stress):
    """Cash received (side=-1 sold) or paid (side=+1 bought), after measured spread + commission."""
    cash = 0.0
    for mid, absm in ((leg["c_mid"], leg["c_absm"]), (leg["p_mid"], leg["p_absm"])):
        c = leg_cost(leg["dte"], absm, mid, stress)
        px = mid * (1 - c) if side < 0 else mid * (1 + c)
        cash += -side * px * 100 * contracts
    if stress is not None:
        cash -= COMMISSION * 2 * abs(contracts)
    return cash


def straddle_expiry_cash(leg, contracts, side, stress):
    """Value of the pair at its own expiry, settled on the underlying's close."""
    S = settle_price(leg["ticker"], leg["exp"])
    intrinsic = max(S - leg["k_call"], 0) + max(leg["k_put"] - S, 0)
    cash = side * intrinsic * 100 * contracts
    if intrinsic > 0 and stress is not None:
        cash -= COMMISSION * 2 * abs(contracts)
    return cash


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


def entry_days(p):
    days = pd.DatetimeIndex(sorted(p["date"].unique()))
    iso = days.isocalendar()
    first = pd.Series(days.values, index=range(len(days))).groupby(
        [iso["year"].values, iso["week"].values]).min()
    return pd.DatetimeIndex(sorted(first.values))


# ---- the three rules --------------------------------------------------------
def d1(p, days, stress):
    out = []
    for day in days:
        short = atm_straddle(p, "QQQ", day, 21, 45)
        if not short:
            continue
        longs = [atm_straddle(p, t, day, 21, 45) for t in SINGLES]
        longs = [l for l in longs if l and l["exp"] == short["exp"]]
        if len(longs) < 4:
            continue
        n_s = VEGA / short["vega"] / 100
        pnl = straddle_entry_cash(short, n_s, -1, stress) + \
            straddle_expiry_cash(short, n_s, -1, stress)
        for l in longs:
            n_l = (VEGA / len(longs)) / l["vega"] / 100
            pnl += straddle_entry_cash(l, n_l, +1, stress) + straddle_expiry_cash(l, n_l, +1, stress)
        out.append((day, pnl, short["dte"]))
    return out


def d3(p, days, stress):
    out = []
    for day in days:
        short = atm_straddle(p, "SPY", day, 21, 45)
        long = atm_straddle(p, "IWM", day, 21, 45)
        if not (short and long and short["exp"] == long["exp"]):
            continue
        n_s, n_l = VEGA / short["vega"] / 100, VEGA / long["vega"] / 100
        pnl = straddle_entry_cash(short, n_s, -1, stress) + straddle_expiry_cash(short, n_s, -1, stress) \
            + straddle_entry_cash(long, n_l, +1, stress) + straddle_expiry_cash(long, n_l, +1, stress)
        out.append((day, pnl, short["dte"]))
    return out


def d2(p, days, stress):
    """Short the 5-10 day straddle to its expiry; the long 21-45 day leg is sold that same day."""
    out = []
    for day in days:
        for tk in ["SPY", "QQQ", "IWM"]:
            short = atm_straddle(p, tk, day, 5, 10)
            long = atm_straddle(p, tk, day, 21, 45)
            if not (short and long):
                continue
            n_s, n_l = VEGA / short["vega"] / 100, VEGA / long["vega"] / 100
            pnl = straddle_entry_cash(short, n_s, -1, stress) + straddle_expiry_cash(short, n_s, -1, stress) \
                + straddle_entry_cash(long, n_l, +1, stress)
            exit_day = settle_day(short["exp"])
            ex = p[(p["ticker"] == tk) & (p["date"] == exit_day) & (p["expiration"] == long["exp"])
                   & p["iv"].between(0.03, 3)]
            cs = ex[(ex["type"] == "call") & (ex["strike"] == long["k_call"])]
            ps = ex[(ex["type"] == "put") & (ex["strike"] == long["k_put"])]
            if cs.empty or ps.empty:                       # value it instead, minus a full extra spread
                S = settle_price(tk, short["exp"])
                from pricing import bs_price
                dte2 = max((long["exp"] - exit_day).days, 1)
                T2 = dte2 / 365
                v = bs_price("call", S, long["k_call"], T2, 0.04, long["iv"]) + \
                    bs_price("put", S, long["k_put"], T2, 0.04, long["iv"])
                c = leg_cost(dte2, 0.0, v / 2, stress)
                pnl += v * (1 - 2 * c) * 100 * n_l - COMMISSION * 2 * n_l
            else:
                for row in (cs.iloc[0], ps.iloc[0]):
                    c = leg_cost(int(row["dte"]), abs(row["logm"]), row["close"], stress)
                    pnl += row["close"] * (1 - c) * 100 * n_l
                pnl -= COMMISSION * 2 * n_l
            out.append((day, pnl, short["dte"]))
    return out


def settle_day(expiration):
    upto = ALL_DAYS[ALL_DAYS <= expiration]
    return upto[-1] if len(upto) else expiration


def report(name, trades):
    if not trades:
        print(f"{name}: no trades")
        return
    df = pd.DataFrame(trades, columns=["date", "pnl", "dte"])
    byday = df.groupby("date")["pnl"].sum()
    lags = int(np.ceil(df["dte"].median() / 7)) + 1
    mid = byday.index[len(byday) // 2]
    h1, h2 = byday[byday.index < mid].mean(), byday[byday.index >= mid].mean()
    print(f"{name}: {len(df)} trades, ${df['pnl'].mean():+.0f}/trade "
          f"(sd ${df['pnl'].std():,.0f}), win {(df['pnl'] > 0).mean():.0%}, "
          f"t {nw_t(byday.values, lags):+.2f}, halves ${h1:+.0f} / ${h2:+.0f}, "
          f"total ${df['pnl'].sum():+,.0f}")
    return byday


def d4(p, days, stress):
    """D4: short the index pair, delta-hedged daily at the entry implied vol, held to expiry."""
    out = []
    for day in days:
        for tk in ["SPY", "QQQ", "IWM"]:
            leg = atm_straddle(p, tk, day, 21, 45)
            if not leg:
                continue
            n = VEGA / leg["vega"] / 100
            pnl = straddle_entry_cash(leg, n, -1, stress) + straddle_expiry_cash(leg, n, -1, stress)
            pnl += hedge_pnl(leg, n, stress)
            out.append((day, pnl, leg["dte"]))
    return out


def hedge_pnl(leg, contracts, stress):
    """P&L of hedging a SHORT pair's delta to zero at every close, at the entry implied vol."""
    s = SPOT[leg["ticker"]]
    path = s.loc[(s.index >= leg["exp"] - pd.Timedelta(days=400)) & (s.index <= leg["exp"])]
    path = path.loc[path.index >= pd.Timestamp(leg["exp"]) - pd.Timedelta(days=leg["dte"])]
    if len(path) < 2:
        return 0.0
    r, q, iv = 0.04, leg["div_yield"], leg["iv"]
    pnl, prev_h, prev_S = 0.0, 0.0, None
    for dt, S in path.items():
        T = max((leg["exp"] - dt).days, 0) / 365
        if prev_S is not None:
            pnl += prev_h * (S - prev_S) * 100 * contracts
        if T <= 0:
            h = 0.0
        else:
            sT = iv * np.sqrt(T)
            dc = (np.log(S / leg["k_call"]) + (r - q + iv ** 2 / 2) * T) / sT
            dp = (np.log(S / leg["k_put"]) + (r - q + iv ** 2 / 2) * T) / sT
            # a short pair has delta -(dc + dp - 1), so the hedge holds +(dc + dp - 1) of stock
            h = norm.cdf(dc) + norm.cdf(dp) - 1
        if stress is not None:
            pnl -= abs(h - prev_h) * S * 100 * contracts * 0.0002
        prev_h, prev_S = h, S
    return pnl


if __name__ == "__main__":
    p = panel.load()
    days = entry_days(p)
    print(f"panel {p['date'].min().date()} .. {p['date'].max().date()}, {len(days)} weekly entry days\n")
    for label, stress in [("NO COST AT ALL (diagnostic: is there an edge to pay for?)", None),
                          ("MEASURED MEDIAN SPREAD", False),
                          ("STRESS: 75th-PCT SPREAD", True)]:
        print(f"--- {label} ---")
        report("D1 dispersion  QQQ short / 5 singles long", d1(p, days, stress))
        report("D2 calendar    1w short / 1m long, index  ", d2(p, days, stress))
        report("D3 SPY short / IWM long                   ", d3(p, days, stress))
        report("D4 delta-hedged short index pair           ", d4(p, days, stress))
        print()
