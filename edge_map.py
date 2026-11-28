"""
Where, if anywhere, is there premium in this data? A measurement, not a strategy.

- Eight pre-registered rules have failed in this repo, every one a fixed trade. None first asked
  the prior question: for each ticker and each horizon, do options price MORE movement than happens?
  That gap is the only thing a seller can be paid for; without it no amount of timing helps.
- Per (date, ticker): ATM implied vol at ~1w / ~1m / ~3m, and the close-to-close realized vol over
  the matching window afterwards. Premium = log(IV / RV), averaged over the sample.
- Also: index premium vs the average single-name premium. A persistent wedge there is the
  dispersion trade (short index vol, long single-name vol) -- untested in this repo.
- Prints tables only; nothing here decides a trade.
"""
import numpy as np
import pandas as pd

import panel

HORIZONS = {"1w": (5, 4, 10), "1m": (21, 18, 45), "3m": (63, 55, 100)}
INDEX = ["SPY", "QQQ", "IWM"]


def atm_iv(p):
    """ATM implied vol per (date, ticker, horizon): volume-weighted over |logm| < 0.03."""
    a = p[(p["logm"].abs() < 0.03) & p["iv"].between(0.03, 3)].copy()
    out = []
    for name, (_, lo, hi) in HORIZONS.items():
        w = a[a["dte"].between(lo, hi)].copy()
        w["wt"] = w["volume"].clip(upper=w["volume"].quantile(0.99))
        g = w.groupby(["date", "ticker"]).apply(
            lambda d: np.average(d["iv"], weights=d["wt"]) if d["wt"].sum() > 0 else np.nan,
            include_groups=False)
        out.append(g.rename(f"iv_{name}"))
    return pd.concat(out, axis=1).reset_index()


def realized(days):
    s = pd.read_csv("data/stocks/ohlc_yahoo.csv")[["ticker", "date", "close"]]
    s["date"] = pd.to_datetime(s["date"])
    s = s.sort_values(["ticker", "date"])
    s["r"] = np.log(s["close"] / s.groupby("ticker")["close"].shift(1))
    out = s[["ticker", "date"]].copy()
    for name, (h, _, _) in days.items():
        fwd = s.groupby("ticker")["r"].transform(
            lambda c: c.shift(-1).rolling(h).std().shift(-(h - 1)))
        out[f"rv_{name}"] = fwd * np.sqrt(252)
    return out


if __name__ == "__main__":
    p = panel.load()
    iv = atm_iv(p)
    rv = realized(HORIZONS)
    d = iv.merge(rv, on=["ticker", "date"], how="inner")

    rows = []
    for t, g in d.groupby("ticker"):
        row = {"ticker": t}
        for h in HORIZONS:
            m = g[[f"iv_{h}", f"rv_{h}"]].dropna()
            m = m[m[f"rv_{h}"] > 0.01]
            row[f"n_{h}"] = len(m)
            row[f"prem_{h}"] = np.log(m[f"iv_{h}"] / m[f"rv_{h}"]).mean() if len(m) else np.nan
        rows.append(row)
    tab = pd.DataFrame(rows).set_index("ticker")
    print("mean log(IV / realized vol over the matching window)   >0 = options expensive\n")
    print(tab.to_string(float_format=lambda v: f"{v:.3f}"))

    idx = tab.loc[[t for t in INDEX if t in tab.index], [f"prem_{h}" for h in HORIZONS]].mean()
    sng = tab.loc[[t for t in tab.index if t not in INDEX], [f"prem_{h}" for h in HORIZONS]].mean()
    print("\ndispersion wedge (index premium - single-name premium):")
    print(pd.DataFrame({"index": idx, "single names": sng, "wedge": idx - sng})
          .to_string(float_format=lambda v: f"{v:.3f}"))

    print("\npremium by year (1m horizon):")
    d["yr"] = d["date"].dt.year
    m = d.dropna(subset=["iv_1m", "rv_1m"])
    m = m[m["rv_1m"] > 0.01]
    piv = m.assign(prem=np.log(m["iv_1m"] / m["rv_1m"])).pivot_table(
        index="ticker", columns="yr", values="prem", aggfunc="mean")
    print(piv.to_string(float_format=lambda v: f"{v:.3f}"))
