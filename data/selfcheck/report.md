# Daily self-check -- 2026-11-29

Written by `daily_update.py` from the GitHub job; nobody asked for it. It re-measures,
it does not decide: no rule goes live, and no parameter is retuned, on this file's say-so.

## The premium every short-vol rule here lives on

Mean log(1-month ATM implied vol / the realized vol that followed), remeasured today:

| | premium | n |
|---|---:|---:|
| IWM | +0.145 | 438 |
| QQQ | +0.107 | 432 |
| SPY | +0.127 | 438 |
| AAPL | +0.062 | 438 |
| AMZN | +0.061 | 438 |
| MSFT | +0.047 | 436 |
| NVDA | +0.075 | 437 |
| TSLA | -0.016 | 429 |

Index average +0.127, single names +0.046, wedge +0.081.

## Live paper rules

| Rule | Trades | Mean | Median | sd | mean/sd | Won | t | Bar | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| iron-fly-1115 | 78 | $-46 | $+20 | $250 | -0.182 | 55% | -2.07 | - | retired 2026-11-28, kept here so its record stays visible |
| put-spread-monthly | 5 | $-1,348 | $-13 | $1,909 | -0.706 | 20% | n/a | 2.6 | below bar |

No rule has crossed its pre-registered bar. Nothing changes.

---

History: `data/selfcheck/history.csv`, one row per rule per run.
Premium by ticker and horizon: `data/selfcheck/premium.csv`.
