"""
What a real $1,000 account can actually trade, and what it would have done.

- Every backtest in this repo so far sized positions at $1,000 of VEGA, which on SPY is 10-20
  contracts, tens of thousands of dollars of premium and single trades losing $53,772. No one with
  $1,000 can hold that, so those means say nothing about a $1,000 account.
- This re-reads the same trades per CONTRACT (P&L is linear in contracts, the delta hedge included)
  and asks three questions in order:
    1. Feasibility: what does ONE contract of each rule risk, and how often does that fit?
    2. Hedging: a daily stock hedge on SPY needs hundreds of dollars a share, so can $1,000 hedge?
    3. If anything fits: the compounded equity curve, its drawdown and its return.
- Sizing rule, fixed here and not searched: take the largest whole number of contracts whose
  worst case is at most RISK_FRAC of current equity, and skip the entry when that is zero.
- R4 is uncapped, so its worst case is unbounded and no account can size it by this rule. That is
  reported, not worked around.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TRADES = Path(__file__).parent / "models" / "round4_trades.parquet"
START = 1_000.0
RISK_FRAC = 0.25


def load():
    d = pd.read_parquet(TRADES).sort_values("date").reset_index(drop=True)
    d["worst_1c"] = d[["put_gap", "call_gap"]].max(axis=1)
    return d


def feasibility(d):
    print(f"=== 1. What one contract risks (R5, wings 5% out) ===")
    w = d["worst_1c"].dropna()
    print(f"  worst case per contract: median ${w.median():,.0f}  "
          f"range ${w.min():,.0f}..${w.max():,.0f}")
    print(f"  by ticker (median):")
    print(d.groupby("ticker")["worst_1c"].median().to_string(float_format=lambda v: f"${v:,.0f}"))
    budget = START * RISK_FRAC
    print(f"\n  a ${START:,.0f} account risking {RISK_FRAC:.0%} per trade has ${budget:,.0f} to put up")
    print(f"  entries where ONE contract fits that: {(w <= budget).mean():.1%}")
    for acct in (1_000, 2_500, 5_000, 10_000, 25_000, 100_000):
        ok = (w <= acct * RISK_FRAC).mean()
        print(f"    account ${acct:>7,.0f} -> {ok:5.1%} of entries affordable")

    print(f"\n=== 2. Can the delta hedge be held at all ===")
    print(f"  one contract is 100 shares, so a hedge of h delta needs 100 x h x spot of stock.")
    print(f"  median spot ${d['spot'].median():,.0f}: even |h| = 0.05 is "
          f"${0.05 * 100 * d['spot'].median():,.0f} of stock per contract.")
    print(f"  R4 and R5 both hedge daily, so neither is holdable on ${START:,.0f} "
          f"whatever the option risk is.")


def equity_curve(d, col, start=START, risk_frac=RISK_FRAC):
    """Compound one rule, sizing each entry by the worst case as a share of current equity."""
    eq, rows, skipped = start, [], 0
    for day, g in d.dropna(subset=[col, "worst_1c"]).groupby("date"):
        for _, t in g.iterrows():
            n = int((eq * risk_frac) // t["worst_1c"])
            if n < 1:
                skipped += 1
                continue
            eq += n * t[col]
            rows.append({"date": day, "ticker": t["ticker"], "n": n, "pnl": n * t[col], "equity": eq})
            if eq <= 0:
                return pd.DataFrame(rows), skipped, True
    return pd.DataFrame(rows), skipped, False


if __name__ == "__main__":
    d = load()
    print(f"{len(d):,} entries {d['date'].min().date()}..{d['date'].max().date()}\n")
    feasibility(d)

    print(f"\n=== 3. ${START:,.0f} compounded into R5, {RISK_FRAC:.0%} of equity at risk per trade ===")
    curve, skipped, broke = equity_curve(d, "r5_1c")
    if curve.empty:
        print(f"  no entry was ever affordable: {skipped:,} skipped, the account never trades.")
    else:
        final = curve["equity"].iloc[-1]
        peak = curve["equity"].cummax()
        yrs = (curve["date"].iloc[-1] - curve["date"].iloc[0]).days / 365.25
        print(f"  {len(curve):,} trades taken, {skipped:,} skipped as unaffordable")
        print(f"  ${START:,.0f} -> ${final:,.0f} over {yrs:.1f} years"
              + (f"  (RUINED)" if broke else f"  ({(final / START) ** (1 / yrs) - 1:+.1%} a year)"))
        print(f"  worst drawdown {((curve['equity'] - peak) / peak).min():.1%}, "
              f"per-trade sd ${curve['pnl'].std():,.0f}, mean ${curve['pnl'].mean():+,.0f}")

    print(f"\n  for scale, the same rule one contract at a time with no sizing rule:")
    for col, name in (("r5_1c", "R5 per contract"), ("r4_1c", "R4 per contract")):
        x = d[col].dropna()
        sd = x.std()
        print(f"    {name}: mean ${x.mean():+,.0f}  median ${x.median():+,.0f}  sd ${sd:,.0f}  "
              f"mean/sd {x.mean() / sd:+.3f}  worst ${x.min():,.0f}")
