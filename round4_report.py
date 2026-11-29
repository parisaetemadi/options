"""
Verdicts for round 4 of HYPOTHESES.md, from the trades hedged_vol_test.run4 saved.

- R5 (capped tail) is judged on the whole panel: nothing about it was chosen by looking.
- R6 (VIX floor) picks its floor on 2013-2019 by t-stat and is then run ONCE on 2020-2026, because
  the quintile table that suggested a floor had already been seen. Only the 2020-2026 column counts.
- R4 is carried alongside as the uncapped baseline, so the wings can be read as a difference.
- Every line carries the per-trade standard deviation and mean/sd beside the mean, because round 3's
  real finding was that these P&Ls are too noisy to judge on the mean alone.

Run:  python round4_report.py        (after hedged_vol_test.run4 has written models/round4_trades.parquet)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from hedged_vol_test import nw_t

TRADES = Path(__file__).parent / "models" / "round4_trades.parquet"
SELECT_END = "2020-01-01"
FLOORS = [13, 15, 17, 20]


def stats(d, col):
    x = d.dropna(subset=[col])
    if len(x) < 10:
        return None
    byday = x.groupby("date")[col].sum()
    lags = int(np.ceil(x["dte"].median() / 7)) + 1
    mid = byday.index[len(byday) // 2]
    sd = x[col].std()
    return dict(n=len(x), mean=x[col].mean(), median=x[col].median(), sd=sd,
                mean_sd=x[col].mean() / sd if sd else np.nan,
                win=(x[col] > 0).mean(), t=nw_t(byday.values, lags),
                h1=byday[byday.index < mid].mean(), h2=byday[byday.index >= mid].mean(),
                p05=x[col].quantile(0.05), worst=x[col].min(), total=x[col].sum())


def line(name, s):
    if s is None:
        print(f"{name}: too few trades")
        return
    print(f"{name}\n  {s['n']:,} trades  mean ${s['mean']:+,.0f}  median ${s['median']:+,.0f}  "
          f"sd ${s['sd']:,.0f}  mean/sd {s['mean_sd']:+.3f}  "
          f"win {s['win']:.0%}  t {s['t']:+.2f}\n  halves ${s['h1']:+,.0f} / ${s['h2']:+,.0f}   "
          f"5th pct ${s['p05']:,.0f}  worst ${s['worst']:,.0f}  total ${s['total']:+,.0f}")


if __name__ == "__main__":
    d = pd.read_parquet(TRADES)
    print(f"{len(d):,} entries {d['date'].min().date()}..{d['date'].max().date()}, "
          f"wings priced on {d['r5'].notna().mean():.1%}\n")

    print("=== baseline and R5, whole panel ===")
    line("R4  uncapped (baseline)", stats(d, "r4"))
    line("R5  with bought wings  ", stats(d, "r5"))

    both = d.dropna(subset=["r5"])
    print(f"\n  wings cost ${both['r4'].mean() - both['r5'].mean():+,.0f}/trade in mean and buy back "
          f"${both['r5'].min() - both['r4'].min():+,.0f} on the worst trade")
    print("\n  R5 by year:")
    print(both.assign(yr=both["date"].dt.year).groupby("yr")["r5"]
          .agg(["size", "mean", "sum"]).to_string(float_format=lambda v: f"{v:,.0f}"))

    print("\n=== R6: VIX floor, chosen on 2013-2019, confirmed once on 2020-2026 ===")
    sel, conf = d[d["date"] < SELECT_END], d[d["date"] >= SELECT_END]
    rows = []
    for f in FLOORS:
        s = stats(sel[sel["vix"] >= f], "r4")
        rows.append({"floor": f, **({k: s[k] for k in ("n", "mean", "sd", "mean_sd", "t")} if s else {})})
    tab = pd.DataFrame(rows).set_index("floor")
    print("  selection years only (2013-2019), R4 entries with VIX >= floor:")
    print(tab.to_string(float_format=lambda v: f"{v:,.2f}"))
    best = int(tab["t"].idxmax())
    print(f"\n  chosen floor: VIX >= {best}  (highest t in the selection years)")
    line(f"  CONFIRMATION 2020-2026, VIX >= {best}", stats(conf[conf["vix"] >= best], "r4"))
    line("  (for contrast) 2020-2026, every entry", stats(conf, "r4"))
    line(f"  (also shown) 2020-2026, VIX >= {best} WITH wings", stats(conf[conf["vix"] >= best], "r5"))
