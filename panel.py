"""
One tidy option panel from the committed Massive daily bars, so research can run without the
(gitignored) Databento quotes.

- Massive bars give trade OHLC/volume per contract per day, no bid/ask. The close is used as the
  price and treated as a mid; trading cost comes from cost_model.py's measured spreads instead.
- Adds: underlying close, days to expiry, forward moneyness, implied vol, Black-Scholes delta.
- Only rows with volume > 0 are kept: a stale print from a contract nobody traded is not a price.
- Caches to models/panel.parquet (gitignored) -- rebuild with `python panel.py`.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from pricing import implied_vol_many

ROOT = Path(__file__).parent
OUT = ROOT / "models" / "panel.parquet"
TICKERS = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]


def _parse(c):
    """O:NVDA241115P00190000 -> ticker, yymmdd, P/C, strike*1000"""
    body = c.str.slice(2)
    tk = body.str.extract(r"^([A-Z]+)", expand=False)
    rest = body.str.replace(r"^[A-Z]+", "", regex=True)
    return tk, rest.str.slice(0, 6), rest.str.slice(6, 7), rest.str.slice(7).astype(float) / 1000


def build():
    bars = pd.concat([pd.read_csv(ROOT / "data" / "massive" / "bars" / f"{t}.csv") for t in TICKERS],
                     ignore_index=True)
    bars = bars[bars["volume"] > 0].copy()
    tk, ymd, cp, strike = _parse(bars["contract"])
    bars["ticker"], bars["type"], bars["strike"] = tk, np.where(cp == "C", "call", "put"), strike
    bars["expiration"] = pd.to_datetime("20" + ymd, format="%Y%m%d")
    bars["date"] = pd.to_datetime(bars["date"])
    bars["dte"] = (bars["expiration"] - bars["date"]).dt.days

    und = pd.read_csv(ROOT / "data" / "stocks" / "ohlc_yahoo.csv")[["ticker", "date", "close"]]
    und["date"] = pd.to_datetime(und["date"])
    bars = bars.merge(und.rename(columns={"close": "spot"}), on=["ticker", "date"], how="inner")

    rates = pd.read_csv(ROOT / "data" / "market" / "vix_rates.csv")
    rates["date"] = pd.to_datetime(rates["date"])
    bars = bars.merge(rates, on="date", how="left")
    bars["tbill"] = bars["tbill"].ffill()

    dy = pd.read_csv(ROOT / "data" / "events" / "div_yield.csv")
    dy["date"] = pd.to_datetime(dy["date"])
    bars = pd.merge_asof(bars.sort_values("date"), dy.sort_values("date"), on="date", by="ticker",
                         direction="backward")
    bars["div_yield"] = bars["div_yield"].fillna(0.0)

    bars = bars[bars["dte"].between(1, 400)].copy()
    bars["T"] = bars["dte"] / 365
    bars["iv"] = implied_vol_many(bars["close"], bars["spot"], bars["strike"], bars["T"],
                                  bars["tbill"].values, bars["type"].values, bars["div_yield"].values)
    fwd = bars["spot"] * np.exp((bars["tbill"] - bars["div_yield"]) * bars["T"])
    bars["logm"] = np.log(bars["strike"] / fwd)
    sT = bars["iv"] * np.sqrt(bars["T"])
    d1 = (-bars["logm"]) / sT + sT / 2
    bars["delta"] = np.where(bars["type"] == "call", norm.cdf(d1), norm.cdf(d1) - 1) * \
        np.exp(-bars["div_yield"] * bars["T"])
    keep = ["date", "ticker", "type", "strike", "expiration", "dte", "T", "spot", "close", "vwap",
            "volume", "trades", "tbill", "div_yield", "iv", "logm", "delta", "vix"]
    return bars[keep].sort_values(["date", "ticker", "expiration", "strike"]).reset_index(drop=True)


def load():
    if not OUT.exists():
        OUT.parent.mkdir(exist_ok=True)
        build().to_parquet(OUT, index=False)
    return pd.read_parquet(OUT)


if __name__ == "__main__":
    p = build()
    OUT.parent.mkdir(exist_ok=True)
    p.to_parquet(OUT, index=False)
    print(f"{len(p):,} option-days  {p['date'].min().date()} .. {p['date'].max().date()}")
    print(f"IV solved on {p['iv'].notna().mean():.1%} of rows")
    print(p.groupby("ticker").agg(rows=("iv", "size"), iv_ok=("iv", lambda s: s.notna().mean()),
                                  med_iv=("iv", "median")).to_string(float_format=lambda v: f"{v:.3f}"))
