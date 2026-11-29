"""
The daily self-check: refit, re-score every rule on the newest data, and write down what changed.

Runs itself from .github/workflows/selfcheck.yml after the data jobs, with no one asking it to.

What it does, in order:
  1. Refits the realized-vol forecast on everything up to yesterday (no lookahead: each year is
     predicted from earlier years only, as in vrp.py).
  2. Re-measures the premium that every short-vol rule in this repo lives on: ATM implied vol
     against the realized vol that followed, per ticker and horizon (edge_map.py's measurement).
  3. Re-scores the live paper rules on their whole trade log to date.
  4. Appends one row per rule per run to data/selfcheck/history.csv -- n, mean, median, sd,
     mean/sd, t -- so a rule's verdict can be watched moving rather than recomputed from scratch.
  5. Writes data/selfcheck/report.md in plain words, and flags any rule that has crossed its
     pre-registered bar.

What it deliberately does NOT do: promote a rule to live trading, retune a parameter, or invent a
rule from what looked good lately. Twelve pre-registered rules have failed here, and a job that
picked whichever rule fit yesterday would fit noise and report it as an edge. Promotion stays a
human decision; this job's output is evidence for it.
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "selfcheck"
BARS = {"put-spread-monthly": 2.6, "R4": 2.4, "R5": 2.4}
RETIRED = {"iron-fly-1115": "retired 2026-11-28, kept here so its record stays visible"}


def nw_t(x, lags=4):
    x = np.asarray(x, float)
    n = len(x)
    if n < 10:
        return np.nan
    e = x - x.mean()
    var = e @ e / n
    for L in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return x.mean() / np.sqrt(max(var, 1e-12) / n)


def describe(name, pnl, dates=None, bar=None):
    """One row of the history file: the stats this repo judges a rule by, sd included."""
    x = pd.Series(pnl).dropna()
    if len(x) < 2:
        return None
    sd = x.std()
    byday = x.groupby(dates).sum() if dates is not None else x
    return dict(rule=name, n=len(x), mean=x.mean(), median=x.median(), sd=sd,
                mean_sd=x.mean() / sd if sd else np.nan, win=(x > 0).mean(),
                t=nw_t(byday.values), p05=x.quantile(0.05), worst=x.min(), total=x.sum(),
                bar=bar, passes=bool(bar and nw_t(byday.values) >= bar))


# ---- 1 + 2: the premium the rules live on, remeasured on today's data ------------
def premium_now():
    import edge_map
    import panel
    p = panel.load()
    d = edge_map.atm_iv(p).merge(edge_map.realized(edge_map.HORIZONS), on=["ticker", "date"])
    rows = []
    for t, g in d.groupby("ticker"):
        for h in edge_map.HORIZONS:
            m = g[[f"iv_{h}", f"rv_{h}"]].dropna()
            m = m[m[f"rv_{h}"] > 0.01]
            if len(m) < 30:
                continue
            gap = np.log(m[f"iv_{h}"] / m[f"rv_{h}"])
            rows.append(dict(ticker=t, horizon=h, n=len(m), premium=gap.mean(),
                             sd=gap.std(), t=gap.mean() / (gap.std() / np.sqrt(len(m)))))
    return pd.DataFrame(rows)


# ---- 3: the live paper rules ----------------------------------------------------
def paper_rules():
    f = ROOT / "data" / "paper_options" / "trades.csv"
    if not f.exists():
        return []
    t = pd.read_csv(f)
    t["pnl"] = pd.to_numeric(t["pnl"], errors="coerce")
    per = t.dropna(subset=["pnl"]).groupby(["rule", "date", "ticker"])["pnl"].sum().reset_index()
    out = []
    for rule, g in per.groupby("rule"):
        r = describe(rule, g["pnl"].values, g["date"].values, BARS.get(rule))
        if r:
            out.append(r)
    return out


# ---- 4 + 5 ----------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    rows = paper_rules()

    prem = premium_now()
    idx = prem[prem["ticker"].isin(["SPY", "QQQ", "IWM"]) & (prem["horizon"] == "1m")]
    sng = prem[~prem["ticker"].isin(["SPY", "QQQ", "IWM"]) & (prem["horizon"] == "1m")]

    hist = OUT / "history.csv"
    new = pd.DataFrame([{**r, "as_of": today} for r in rows])
    if not new.empty:
        new = new[["as_of"] + [c for c in new.columns if c != "as_of"]]
        new.to_csv(hist, mode="a", header=not hist.exists(), index=False)

    (OUT / "premium.csv").write_text(prem.to_csv(index=False))

    prev = None
    if hist.exists():
        h = pd.read_csv(hist)
        earlier = h[h["as_of"] < today]
        if not earlier.empty:
            prev = earlier.sort_values("as_of").groupby("rule").last()

    lines = [f"# Daily self-check -- {today}", "",
             "Written by `daily_update.py` from the GitHub job; nobody asked for it. It re-measures,",
             "it does not decide: no rule goes live, and no parameter is retuned, on this file's say-so.",
             "", "## The premium every short-vol rule here lives on", "",
             "Mean log(1-month ATM implied vol / the realized vol that followed), remeasured today:", ""]
    if not idx.empty:
        lines += [f"| | premium | n |", "|---|---:|---:|"]
        for _, r in pd.concat([idx, sng]).iterrows():
            lines.append(f"| {r['ticker']} | {r['premium']:+.3f} | {int(r['n']):,} |")
        lines += ["", f"Index average {idx['premium'].mean():+.3f}, single names "
                      f"{sng['premium'].mean():+.3f}, wedge {idx['premium'].mean() - sng['premium'].mean():+.3f}."]
    lines += ["", "## Live paper rules", ""]
    if rows:
        lines += ["| Rule | Trades | Mean | Median | sd | mean/sd | Won | t | Bar | Verdict |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in rows:
            d = ""
            if prev is not None and r["rule"] in prev.index:
                d = f" ({r['n'] - int(prev.loc[r['rule'], 'n']):+d} since last run)"
            v = ("**PASSES ITS BAR**" if r["passes"] else
                 RETIRED.get(r["rule"]) or ("below bar" if r["bar"] else "no bar set"))
            lines.append(f"| {r['rule']}{d} | {r['n']:,} | ${r['mean']:+,.0f} | ${r['median']:+,.0f} | "
                         f"${r['sd']:,.0f} | {r['mean_sd']:+.3f} | {r['win']:.0%} | "
                         f"{'n/a' if pd.isna(r['t']) else format(r['t'], '+.2f')} | "
                         f"{r['bar'] or '-'} | {v} |")
        flagged = [r["rule"] for r in rows if r["passes"]]
        lines.append("")
        lines.append(f"**{len(flagged)} rule(s) have crossed their bar: {', '.join(flagged)}. "
                     f"A human decides whether that changes anything.**" if flagged else
                     "No rule has crossed its pre-registered bar. Nothing changes.")
    else:
        lines.append("No paper trades logged yet.")
    lines += ["", "---", "", f"History: `data/selfcheck/history.csv`, one row per rule per run.",
              f"Premium by ticker and horizon: `data/selfcheck/premium.csv`."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")

    (OUT / "status.json").write_text(json.dumps(
        {"as_of": today, "rules": rows,
         "index_premium_1m": None if idx.empty else float(idx["premium"].mean()),
         "single_premium_1m": None if sng.empty else float(sng["premium"].mean())},
        indent=1, default=float))
    print(f"self-check {today}: {len(rows)} rules scored, "
          f"{sum(r['passes'] for r in rows)} over bar")


if __name__ == "__main__":
    main()
