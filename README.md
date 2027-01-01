# Options

> **Purpose.** Research toward pricing options well enough to trade them. Black-Scholes, scheduled quote downloads, neural-net pricing experiments and backtests.

Goal: build a model that prices options well enough to trade them.

**Current state: data collection only.** Yahoo quotes are stored in the Cloudflare R2 bucket `options-data`
(free up to 10 GB; uploads stop at 9.5). Paper trading and the daily self-check are paused, and the website no longer shows any of it.
The jobs need the repository secrets `R2_ENDPOINT`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`; without them, or if an upload fails, they commit to git.

## Files

| File | What it does |
|---|---|
| `pricing.py` | Black-Scholes prices and implied volatility, shared by every script |
| `download_massive.py` | Downloads ~2 years of daily option prices from Massive (free plan, 5 calls/min). Runs by itself on GitHub every 6 hours |
| `snapshot_yahoo.py` | Saves real option quotes (bid/ask/volume/open interest) from Yahoo every weekday afternoon. Runs by itself on GitHub |
| `live_iv_model.py` | Pulls today's option quotes from Yahoo and trains one neural net on all tickers (run during market hours) |
| `daily_update.py` | The daily self-check: refits, re-measures the premium, re-scores every live rule on the newest data, writes `data/selfcheck/report.md`. Paused (manual run only); it never promotes a rule or retunes a parameter |
| `account.py` | What a real $1,000 account can trade: per-contract risk, whether each rule fits, and the compounded equity curve where it does |
| `panel.py` | One tidy option panel from the committed Massive bars (IV, delta, moneyness) so research runs without the gitignored Databento quotes |
| `cost_model.py` | Measures half-spread / mid from 1.84M Yahoo quotes by expiry, moneyness and price -> `data/market/spread_cost.csv`. Backtests use this instead of an assumed cost |
| `edge_map.py` | Where premium exists at all: ATM implied vol vs realized vol per ticker and horizon, and the index-vs-single-name wedge |
| `dispersion_test.py` | Rules R1-R4 of HYPOTHESES.md: dispersion, calendar and delta-hedged short index vol, at zero / measured / stress spreads |
| `restore_r2.py` | Pulls the gitignored panels (data/databento, data/massive/bars) back from the R2 bucket, so a fresh clone can backtest. Takes key prefixes |
| `hedged_vol_test.py` | R4 on the full Databento history with real bid/ask: delta-hedged short index vol, 2013-2026 |
| `learn_bs_neural_net.py` | Practice: a neural net learns the Black-Scholes formula on made-up data |
| `data/massive/` | Daily option prices from Massive, past ~2 years (written by the GitHub job) |
| `data/yahoo/` | One file per day of Yahoo quotes, from now on (written by the GitHub job) |

Tickers: SPY, QQQ, IWM, AAPL, MSFT, NVDA, AMZN, TSLA.

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put your Massive key in `.env` as `MASSIVE_API_KEY=...` (never committed).

## Agent rules

- Commit straight to `main` and push — no branches, no PRs, no merges, never watch a PR.
- One commit per session. Test it yourself before committing; don't report untested work.
- Don't ask permission for deploys, settings, or deleting what's been replaced.
- Save tokens: bullets over prose, read only the files named, targeted edits, batched tool calls.
- Comments: one bullet list per file or section, never a comment per chunk of code.
- Full detail: [CLAUDE.md](CLAUDE.md)
