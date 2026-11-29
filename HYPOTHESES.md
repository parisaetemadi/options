# Pre-registered hypotheses (written 2026-10-18, before any of these tests were run)

> **Purpose.** The tradeable hypotheses this repo tests, and what each one measured.

Five ideas, each from published research and none tested in this repo before. Each is tested
**once**, with the exact rules below, by `hypotheses_test.py`. No parameter is changed after seeing
results. A failed idea is dropped. Any variant tried later counts as a new idea and is checked only on
future (paper) data.

Earlier tests, so these don't repeat them: earnings/Fed/CPI/jobs trades held *through* the news
(event_trades.py), volatility risk premium sell/buy (vrp.py, vol_longshort.py), selling near-the-money
options to expiry (option_strategies.py), intraday move rules, time-of-day straddles, the 11:15 iron fly,
and the calm-day filter (intraday_test.py, iron_fly_test.py, calm_filter_test.py). All failed.

## Rules for all five

- Costs: buy at the ask, sell at the bid, IBKR $0.70 per contract to open and $0.70 to close.
  Half-spread fills are shown for information only and never decide anything.
- One contract per leg. No stock hedging (options only). Every position has a capped loss: bought
  options, or sold options covered by bought ones of the same type.
- In-the-money options are missing from the daily data (it keeps out-of-the-money strikes only).
  Their quotes are rebuilt from the same-strike put or call with put-call parity, as in
  strategy_search.panel_for. A quote still missing at the exit is valued with Black-Scholes at the
  entry implied volatility, minus a full extra spread. Trades over a stock split are skipped.
- "Near-the-money pair" = the out-of-the-money put with the highest strike at or below the stock and
  the out-of-the-money call with the lowest strike at or above it, same expiry, both with a bid > 0.
- Statistic: the t-stat of P&L summed by entry date (Newey-West when holding periods overlap).
- **Pass** = t >= 2.6 at full costs (5 tests: Bonferroni for 5% two-sided), **and** average P&L > 0 in
  both halves of the entry dates (split at the median date). Anything else fails.

## H1. Pre-earnings volatility run-up (Gao, Xing & Zhang 2018)
Implied volatility rises in the days before earnings, so options bought a week before and sold just
*before* the news gain from it, without taking the earnings move.
- Universe: the 34 stocks in data/events/earnings.csv, rows with type == "earnings", 2013-2026.
- Exit: the close of the trading day before reaction_day (the last close before the news).
  Entry: the close 5 trading days before the exit.
- Expiry: the nearest one on or after reaction_day (so it still contains the event), >= 7 days at entry.
- BUY the near-the-money pair at entry, sell it at the exit.

## H2. Weekend decay (Jones & Shemesh 2018)
Options lose value over weekends that the Friday price doesn't fully reflect, so selling on Friday and
buying back on Monday earns that decay.
- Tickers: SPY, QQQ, IWM, NVDA, TSLA. Daily data 2013-2026.
- Entry: the close of the last trading day of each week. Exit: the next trading day's close.
- Expiry: the nearest with >= 7 days to go at entry.
- SELL the near-the-money pair, BUY wings: the put with the highest strike <= 0.95 x stock and the call
  with the lowest strike >= 1.05 x stock (iron condor; loss capped).

## H3. Overnight decay (Muravyev & Ni 2020)
Option returns are negative overnight and positive during the day: options are too expensive at the
close relative to the next morning.
- Intraday 15-min data: SPY, QQQ (May 2023-Sep 2026) and NVDA, TSLA (Sep 2025-Sep 2026), pooled.
- Entry: the 15:45 snapshot. Exit: the 9:45 snapshot of the next trading day.
- Expiry: the nearest one after today.
- SELL the at-the-money call and put (strike nearest the put-call parity stock price, both with a bid),
  BUY the call at the first strike >= 1.01 x stock and the put at the last strike <= 0.99 x stock
  (iron fly, as in iron_fly_test.py). A missing exit quote is valued at expiry value from the 9:45
  parity price; a bought option with no bid sells for $0.

## H4. Index put spreads (Bondarenko 2014: index puts are overpriced)
Out-of-the-money index puts cost more than they pay out on average; a put spread keeps the loss capped.
- Tickers: SPY, QQQ, IWM. Daily data 2013-2026.
- Entry: the first trading day after each standard monthly expiry (3rd Friday). Expiry: the next
  standard monthly expiry. One trade per ticker per month, no overlap.
- SELL the put with the strike nearest 0.95 x stock, BUY the put with the strike nearest 0.90 x stock
  (strictly lower). Hold to expiry, settled at intrinsic value from the close on the last trading day
  on or before expiry. Commission to open; if the sold put ends in the money, also $0.70 x 2 to close.
- Statistic: t-stat of P&L summed by entry month.

## H5. Pre-Fed volatility run-up (the H1 idea on scheduled Fed decisions)
- Tickers: SPY, QQQ, IWM. Fed decision days = data/events/macro.csv type == "fomc", up to 2026-09.
- Exit: the close of the trading day before the decision. Entry: the close 5 trading days before that.
- Expiry: the nearest one on or after the decision day, >= 7 days at entry.
- BUY the near-the-money pair at entry, sell it at the exit.

## Amendment 1 (2026-10-18, before any valid result was seen)
The daily data keeps only options with >= 7 days to expiry, so an option expiring right after the news
(H1, H5) or within the week (H2) is already missing on the exit day. The first run valued 100% of those
exits by formula, which is meaningless; that output was discarded. Fix, applied the same to every trade:
**the expiry is the nearest one with at least 7 days left on the exit day** (H1/H5: and on or after the
news day, which that already implies). Nothing else changes. H3 and H4 don't need exit quotes from the
daily data and are unaffected (H4 had already run: t 2.22, FAIL).

## Results (2026-10-18, `python hypotheses_test.py`, full bid/ask + $0.70/contract each way)

| | Idea | Trades | $/trade | Won | t | Halves ($/trade) | Verdict |
|---|---|---|---|---|---|---|---|
| H1 | Pre-earnings run-up | 1,601 | -73.5 | 37% | -3.11 | -35 / -112 | FAIL |
| H2 | Weekend iron condor | 3,370 | -43.4 | 33% | -16.3 | -33 / -54 | FAIL |
| H3 | Overnight iron fly | 1,797 | -16.2 | 50% | -6.98 | -13 / -19 | FAIL |
| H4 | Index put spread, monthly | 482 | +41.9 | 91% | 2.22 | +13 / +70 | FAIL (t < 2.6) |
| H5 | Pre-Fed run-up | 321 | -36.6 | 34% | -1.69 | -12 / -61 | FAIL |

None passes. H2 at half-spread fills is still -$24/trade: the weekend decay is already in Friday's
prices, and the spread (4 legs, twice) is the loss. H4 is the only positive one: the known premium in
index puts, but it's carried by the good years and gave back $4,607 in one month (entered 2025-03-24,
the April 2025 tariff drop; then -$4,184 Apr 2022, -$3,095 Feb 2020; losses capped at the spread width). Under the rules above it is dropped. It can only be re-judged on *future*
months, unchanged.

## Paper trading H4 (2026-10-18)
H4 is paper-traded unchanged from 2026-10-19 (paper_options.py "put-spread-monthly", entry at the
first snapshot from 15:45 New York time = the close; Yahoo quotes; expiry value from the stock's last
price on expiry day). Its net credit counts toward the $1,000/day premium cap per rule.

---

# Round 2: news (GDELT), pre-registered 2026-10-18 before any test was run

Data: GDELT daily article counts, share of all news, and average tone per company (fetch_gdelt.py,
2017-01 -> today), with the daily Databento option quotes. GDELT day D (UTC) is complete at 8pm New York,
after the close, so **day D's news is used from the close of the first trading day after D**.
Same costs, liquidity, parity and split rules as round 1. Expiry: the nearest with >= 7 days left on
the exit day. One trade per ticker per entry day. **Pass = t >= 2.4** (3 tests, Bonferroni) **and**
average > 0 in both halves of the entry dates.

## N1. News-attention spikes (Barber & Odean 2008; Da, Engelberg & Gao 2011)
A burst of news coverage is followed by bigger moves than options price in.
- Spike: share_D >= 3 x the median share of the previous 60 days (D excluded), and count_D >= 20.
- The 34 stocks. BUY the near-the-money pair at the close of the first trading day after D, sell it at the next close.

## N2. Very negative news tone (Tetlock 2007: negative media words predict lower next-day returns)
- Shock: tone_D <= the 5th percentile of the stock's tone over its previous 250 days (D excluded, at
  least 100 days), and count_D >= the median count of the previous 60 days.
- The 34 stocks. BUY the near-the-money put (highest strike <= stock, bid > 0) at the close of the first
  trading day after D, sell it at the next close.

## N3. Market-stress news spikes
- Topic: (recession OR tariffs OR "trade war" OR selloff OR "market crash"), fixed in fetch_gdelt.py.
- Spike: its share_D >= 2 x the median share of the previous 60 days.
- SPY, QQQ, IWM. BUY the near-the-money pair at the close of the first trading day after D, sell it at the next close.

## Round 2 results (2026-10-19, `python news_test.py`, 35 GDELT names complete 2017-01 .. 2026-10)

| | Idea | Trades | $/trade | Won | t | Halves | Verdict |
|---|---|---|---|---|---|---|---|
| N1 | News-attention spike, buy pair | 3,524 | -81.8 | 23% | -6.42 | -102 / -61 | FAIL |
| N2 | Very negative tone, buy put | 3,908 | -43.7 | 34% | -3.53 | -60 / -27 | FAIL |
| N3 | Market-stress news spike, buy SPY/QQQ/IWM pair | 277 | -13.7 | 33% | -0.72 | -4 / -24 | FAIL |

None passes; all three lose even at half-spread fills (-$46, -$30, -$5). By the next close, a news burst
is already in option prices (if anything, options are bid up after big news and then deflate).

## Agent rules

- Commit straight to `main` and push — no branches, no PRs, no merges, never watch a PR.
- One commit per session. Test it yourself before committing; don't report untested work.
- Don't ask permission for deploys, settings, or deleting what's been replaced.
- Save tokens: bullets over prose, read only the files named, targeted edits, batched tool calls.
- Comments: one bullet list per file or section, never a comment per chunk of code.
- Full detail: [CLAUDE.md](CLAUDE.md)

---

# Round 3: term structure and dispersion, pre-registered 2026-11-28 before any P&L was run

> **Naming.** Rules are numbered **R1, R2, ...** - R for Rule. The older labels H1-H5 (round 1) and
> N1-N3 (round 2, news) are left as they were published; everything from round 3 on is an R.

Rounds 1-2 tested eight fixed trades; all failed. Before writing a ninth, `edge_map.py` measured the
prior question on the committed Massive panel (8 tickers, 2024-10 .. 2026-09): for each ticker and
horizon, mean log(ATM implied vol / realized vol over the matching window).

| horizon | SPY | QQQ | IWM | AAPL | MSFT | NVDA | AMZN | TSLA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 week | .213 | .200 | .253 | .247 | .237 | .277 | .174 | .253 |
| 1 month | .127 | .107 | .145 | .062 | .047 | .075 | .061 | -.016 |
| 3 months | .088 | .073 | .089 | -.015 | -.019 | .073 | .011 | .054 |

Two facts fall out, and neither has been traded in this repo:

1. **Index vol is dear, single-name vol is not.** At one month the index premium averages .127 and the
   single-name premium .046 - a wedge of .081, and .063 at three months. The index 1-month premium is
   positive in every one of 2024, 2025, 2026; the single names flip sign year to year. That wedge is
   implied correlation, and the trade for it is dispersion: short index vol, long single-name vol.
2. **The premium is steepest at one week** (.17-.28 everywhere) and shrinks with maturity. The trade
   for that is a calendar: short the near expiry, long the next one.

Every rule below is therefore **vega-neutral and relative** - no net long or short volatility, no net
direction. That is the one structural difference from rounds 1-2, where every losing trade was an
outright bet paying the spread on both sides of a single expiry.

## Rules for all three

- Panel: `panel.py` (Massive daily bars, volume > 0 only, close treated as the mid).
- Costs: **measured, not assumed.** `cost_model.py` fits half-spread / mid from 1.84M Yahoo quotes by
  (days to expiry, |log moneyness|, mid price); each leg pays its own bucket's **median** at full
  cost and its **75th percentile** as the stress case, plus $0.70 per contract per trade.
- Legs: the ATM straddle = the call and put at the strike nearest the forward, both traded that day,
  implied vol in [.03, 3]. Sized to equal vega per name; fractional contracts, commission scaled.
- Held to expiry, settled at the underlying's close on the last trading day on or before expiry, so
  the spread is paid once. $0.70 x 2 extra if a leg finishes in the money.
- Entry: the first trading day of each week. Expiry: the nearest with 21-45 days left.
- Statistic: Newey-West t-stat of P&L summed by entry date. **Pass = t >= 2.4** (3 tests, Bonferroni
  for 5% two-sided) **and** average P&L > 0 in both halves of the entry dates **and** still positive
  at the stress (75th percentile) spread.

## R1. Dispersion: short index vol, long single-name vol
SELL the QQQ ATM straddle, BUY the ATM straddle on each of AAPL, MSFT, NVDA, AMZN, TSLA, each long
name carrying 1/5 of the short vega. Net vega 0 at entry.

## R2. Calendar: short the near expiry, long the next
SELL the ATM straddle in the nearest expiry with 5-10 days left, BUY the ATM straddle in the nearest
with 21-45 days left, vega-matched. SPY, QQQ, IWM only (the index names, where the premium is
year-in year-out). The short leg is held to its own expiry; the long leg is sold that same day and
pays a second spread.

## R3. Dispersion within the index names (control for R1's single-name basket)
SELL the SPY ATM straddle, BUY the IWM ATM straddle, vega-matched. If R1 works only because
single-name vol is cheap, this should not work; if it works too, the wedge is broader than one basket.

## Amendment (2026-11-28, written after the zero-cost diagnostic, before R4 was run)

The round 3 rules were run with costs switched off first, to ask whether there was any edge to pay
for. There was not enough sample to tell: R1 earned +$574/trade with a per-trade standard deviation of
$14,859 (t 0.15), R3 +$680 against $8,679 (t 0.58). A ratio near 1:20 needs some 2,700 trades for
t = 2; this panel yields 39 and 67. **The terminal payoff of an unhedged pair is too noisy to measure
an edge on two years of data, whatever the rule.** That, and not any particular signal, is why
rounds 1-3 are indistinguishable from zero except where cost makes the loss deterministic.

So the structure has to change, not the signal. A **delta-hedged** short position earns roughly
vega x (implied vol - realized vol), which is the quantity `edge_map.py` already measures at .127 for
the index names with 438 observations, and its P&L standard deviation is a fraction of the payoff
version's. One further rule, pre-registered here before being run:

## R4. Delta-hedged short index vol
SELL the near-the-money pair on SPY, QQQ and IWM (nearest expiry with 21-45 days), hedge the position
delta to zero at every close with the underlying (0.02% of traded notional per hedge), hold to expiry.
Deltas come from Black-Scholes at the entry implied vol along the stock's real path. Same cost model,
same pass bar (t >= 2.4 at the measured median spread, positive in both halves, positive at the
stress spread). This is a fourth test in round 3; the Bonferroni bar is not reopened for it, which
makes t >= 2.4 slightly generous and is noted as such.

## Round 3 results (2026-11-28, `python dispersion_test.py`, Massive panel 2024-10 .. 2026-09)

$1,000 of vega per side per trade. Costs measured by `cost_model.py`, not assumed.

| | Idea | Trades | $/trade, no cost | $/trade, median spread | $/trade, stress spread | Won | t | Halves | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| R1 | Dispersion, QQQ vs 5 singles | 39 | +574 | -331 | -1,377 | 41% | -0.09 | +3,284 / -3,766 | FAIL |
| R2 | Calendar, 1w vs 1m index | 3 | +168 | -825 | -2,005 | 67% | n/a | n/a | NO DATA |
| R3 | SPY vs IWM | 67 | +680 | -56 | -848 | 49% | -0.05 | -1,899 / +1,732 | FAIL |
| R4 | Delta-hedged short index pair | 201 | +1,290 | **+623** | **+242** | 64% | +0.56 | -1,806 / +5,283 | FAIL (t, halves) |

All four fail the pre-registered bar. What they show is worth more than that:

- **R1 and R3 are not refuted, they are unmeasurable.** Even with costs switched off the per-trade
  standard deviation is 20-26x the mean. The dispersion wedge of .081 may well be there; two years of
  monthly pairs cannot see it. Only a few thousand trades, or a much lower-variance structure, could.
- **R2 is untestable on this panel**: the 5-10 day expiry band has traded quotes on 3 entry days.
- **R4 is the first thing in this repo that is positive after real costs**, and it is the structure
  the amendment predicted: hedging the delta cut the noise ratio from 26 to 8.9, and its gross
  +$1,290/trade matches `edge_map.py`'s .127 premium on about $1,000 of vega (.127 x ~17 vol = ~2.2
  vol points = ~$2,200 gross before hedge slippage) - two independent measurements agreeing.
  It still fails: t +0.56, and it loses money in the first half.

### R4 in detail (median spread)

| | 2024 | 2025 | 2026 |
|---|---:|---:|---:|
| trades | 24 | 107 | 70 |
| $/trade | -1,384 | +427 | +1,610 |

Median trade +$1,692, mean +$623, 5th percentile -$11,168. Worst five: QQQ 2026-05-26 -$19,242,
QQQ 2025-03-10 -$17,530, QQQ 2025-03-24 -$16,938, SPY 2025-03-10 -$16,009, QQQ 2025-03-17 -$15,661 -
the March 2025 tariff selloff, four of the five. It wins two trades in three and gives it all back in
the fifth. **The tail is the entire problem, not the edge**, which is the opposite of the diagnosis in
rounds 1-2 (where cost was the problem).

### What this changes about how to test

1. Stop testing payoff-at-expiry rules on two years. The noise swamps any edge that exists.
2. Measure in vol space first (`edge_map.py`), then only build trades where the premium is already
   visible with hundreds of observations.
3. Judge any new short-vol rule on its tail, not its mean: median, 5th percentile and worst trade
   belong next to the t-stat.
4. The next thing to try on R4 is **capping the tail**, not finding a better entry signal: wings, or
   sizing down on a stress signal. That is a new idea and only earns a verdict on future data.

---

# R4 on the full history (2026-11-28)

The two-year Massive panel could not reject zero, so the same rule, unchanged, was run on the
Databento panel restored from the R2 backup (`restore_r2.py`): SPY, QQQ and IWM, 2013-04 to 2026-09,
3,395 trading days, real bid/ask instead of a modelled spread. `python hedged_vol_test.py`.

| | R4, full bid/ask, 2013-2026 |
|---|---|
| Trades | 2,115 |
| Mean | **+$154** |
| Median | **+$944** |
| Per-trade sd | **$5,600** |
| Mean / sd | **+0.028** |
| Won | 59% |
| t (Newey-West) | **+0.53** |
| Halves | -$479 / +$1,401 |
| 5th percentile | -$9,023 |
| Worst trade | -$53,772 (SPY, 2020-03-09) |
| Total | +$325,857 |

| Year | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $/trade | -312 | -575 | -186 | -52 | +663 | **-1,825** | +1,224 | -46 | +1,596 | **-1,696** | +1,043 | -191 | +1,238 | +1,566 |

**FAIL**, on t and on halves alike. The verdict matters more than the pass mark, because this is no
longer a power problem: 2,115 trades, ten times round 3's sample, and t is still 0.53.

- The premium is real and it is not an artefact: the median trade makes $944 and 59% win, in a rule
  with no fitted parameter, over thirteen years.
- **The tail takes essentially all of it.** The mean is a sixth of the median. The eight worst trades
  (six of them March 2020, two the April 2025 tariff drop) lose more than $300,000 between them,
  against a $325,857 total. 2018 and 2022 alone give back $554,667.
- That is what selling index volatility *is*: payment for carrying crash risk, and at retail spreads
  the payment and the crashes come out about even. Rounds 1-2 lost to costs; round 3 could not
  measure; R4 can be measured and is honestly, structurally, about zero after the tail.

## What is worth doing next, and what is not

Not worth doing: another entry signal for an uncapped short-vol position. The problem is not *when*
you sell, it is what happens on the 1% of days that pay for everything.

Worth doing, each a new idea earning a verdict only on future data:
1. **Cap the tail in the structure**: the same hedged short pair with bought wings, so March 2020
   costs a known amount instead of $53,772. The wings cost premium; the question is whether they cost
   less than the tail, which this table now gives a 13-year baseline to measure against.
2. **Size on the tail, not the signal**: scale the position down when the VIX term structure inverts
   or realized vol jumps, rather than trying to forecast the direction of vol.
3. Re-run R1/R3 dispersion on this panel. Round 3 said they were unmeasurable on two years; the
   restored history has the sample that test needed, for the single-name groups (`extra`, `more`).

### How concentrated, and does anything condition it

| | |
|---|---|
| Worst 5 trades | -$221,589 |
| Worst 10 | -$349,451 |
| Worst 20 (1% of trades) | **-$543,483** vs a +$325,857 total |
| Mean excluding the worst 1% | +$424 (vs +$154) |
| Mean excluding 2018, 2020 and 2022 | +$540 |

Mean P&L by the VIX at entry, descriptive only - no rule is claimed from it:

| VIX quintile at entry | 9.3-13.1 | 13.1-15.1 | 15.1-17.3 | 17.3-22.0 | 22.0-82.7 |
|---|---:|---:|---:|---:|---:|
| trades | 423 | 426 | 420 | 423 | 423 |
| mean | -210 | -296 | +538 | +303 | +441 |
| median | +397 | +717 | +1,119 | +1,368 | +1,772 |

Selling index vol into a calm market is the half that loses; the median rises monotonically with the
VIX at entry. That is the shape idea 2 above would have to exploit, and it is the first conditioning
variable in this repo that looks like it has a reason behind it rather than a fit. It is **not** a
result: it was found by looking, so it only earns a verdict pre-registered, on data not used here.

---

# Round 4, pre-registered 2026-11-28 before any P&L was run

R4's 13-year table says the premium is real (median +$944 over 2,115 trades) and the tail takes all
of it (worst 1% of trades: -$543,483 against a +$325,857 total). Two rules follow from that, and only
from that. Same panel, same costs (sell at the bid, buy at the ask, $0.70/contract each way, 0.02%
per stock hedge), same statistic, **pass = t >= 2.4** (2 tests) and positive in both halves.

## R5. The same trade with its tail capped
SELL the near-the-money pair on SPY, QQQ and IWM (nearest expiry with 21-45 days), **BUY the put at
the first strike at or below 0.95 x spot and the call at the first strike at or above 1.05 x spot**,
same expiry, delta-hedge the whole position to zero at every close, hold to expiry. Sized to $1,000
of vega on the short pair, so R5 and R4 are the same bet with and without insurance. The wings cost
premium; the question this answers is whether they cost less than the tail does.

## R6. The same trade, only when volatility is not already cheap
R4's P&L by VIX quintile was looked at before this rule was written, so it does not get a free pass:
the VIX floor is **chosen on 2013-2019 only** (grid: 13, 15, 17, 20) by t-stat, and the single chosen
floor is then run **once** on 2020-2026. Nothing is re-tuned after that, and the 2020-2026 number is
the only one that counts.

## Round 4 results (2026-11-28, `python hedged_vol_test.py` then `python round4_report.py`)

Same panel as the R4 table above, full bid/ask, $1,000 of vega on the short pair.

| | R4 uncapped (baseline) | R5 with wings |
|---|---:|---:|
| Trades | 2,115 | 1,720 |
| Mean | +$154 | **-$378** |
| Median | +$944 | -$241 |
| Per-trade sd | $5,600 | **$3,750** |
| Mean / sd | +0.028 | **-0.101** |
| Won | 59% | 47% |
| t | +0.53 | **-2.32** |
| Halves | -$479 / +$1,401 | -$1,548 / -$357 |
| 5th percentile | -$9,023 | -$6,776 |
| Worst trade | -$53,772 | **-$20,719** |
| Total | +$325,857 | -$649,774 |

**R5 FAILS, and it fails in the most informative way available: the wings work and are not worth it.**
They do exactly what they were bought to do - the worst trade improves by $33,053 and the 5th
percentile by $2,247 - and they cost $691 per trade to do it. Over 1,720 trades that is about $1.19M
of premium paid to remove a tail worth a few hundred thousand. R5's t of -2.32 is the only
statistically solid number this repo has produced, and what it establishes is a *loss*.

That closes the loop with H4 and with `edge_map.py`: out-of-the-money index puts are dear (H4's
+$42/trade, Bondarenko 2014), which is the same fact as "the tail insurance R5 needs is overpriced".
R4 is paid for carrying crash risk and hands it back in crashes; R5 pays that premium away and bleeds
steadily instead. Both are near-fair. There is no free side of this trade at retail spreads.

The standard deviations say the same thing from the other side, and say why each verdict is as firm as
it is. The wings cut the per-trade sd by a third, $5,600 -> $3,750, so R5 really is the tamer trade -
and it is tamer around a *negative* mean, which is why 1,720 trades are enough to call it (mean/sd
-0.101) while R4's 2,115 are not (mean/sd +0.028, which needs roughly 5,000 trades to reach t = 2).
Noise, not signal, is what every verdict in this repo has turned on.

| | R6: VIX floor |
|---|---|
| Selection 2013-2019 (floors 13 / 15 / 17 / 20) | t -0.56 / -0.33 / -0.07 / **+0.48** -> VIX >= 20 chosen |
| **Confirmation 2020-2026, VIX >= 20** | 438 trades, mean +$366, median +$1,882, sd $8,704, mean/sd +0.042, **t +0.39** |
| Same years, every entry (no filter) | 1,056 trades, mean +$460, sd $6,732, mean/sd **+0.068**, **t +0.92** |

**R6 FAILS.** The filter is worse than no filter on the confirmation years, on mean and on t alike:
the VIX quintile table that suggested it was a description of 2013-2026, not a rule that survives
being chosen on one half and tested on the other.

### Correction to the first R5 run

The first R5 pass hedged only the short pair and left the bought wings' delta naked, which is not what
R5 specifies. It reported mean -$829 and a worst trade of -$83,803 - a *worse* tail than uncapped,
which is what gave the bug away, since wings cannot widen a tail. `hedge_pnl` now takes a signed book
and hedges the whole position. Only the corrected numbers above are results.

### Where this leaves the repo

Twelve pre-registered rules, none passed. The useful part is that the failures now have one
explanation instead of twelve: at retail spreads the index volatility premium is real, measurable
(`edge_map.py`: .127 at one month, positive every year) and almost exactly equal to the cost of the
risk it pays for. Selling it uncapped is a coin flip with a fat left tail (R4); capping it costs more
than the tail (R5); timing it does not survive out of sample (R6, and vrp.py before it).

Anything further in this direction needs a structural edge, not another signal: a cheaper fill than
the quoted spread, or a leg nobody else wants to hold. Both are worth more thought than another
backtest of the same shape.

---

# Sizing: what $1,000 can actually trade (2026-11-28, `python account.py`)

Every table above sized positions at $1,000 of **vega**, which on SPY is 10-20 contracts and tens of
thousands of dollars of premium, with single trades losing $53,772. Nobody with $1,000 holds that, so
those means never described a $1,000 account. The same trades, re-read per contract:

| | R4 per contract | R5 per contract |
|---|---:|---:|
| Mean | +$16 | -$12 |
| Median | +$36 | -$9 |
| Per-trade sd | $364 | $271 |
| Mean / sd | +0.044 | -0.045 |
| Worst | -$4,116 | -$2,644 |

**At $1,000 neither rule is tradeable at all, and not because of the edge.** Two hard constraints:

1. **One contract risks more than the account.** R5's worst case per contract is a median $1,100
   (IWM $850, QQQ $1,500, SPY $2,100; range $350-$4,200). Risking a quarter of a $1,000 account puts
   up $250, which fits **0.0%** of the 1,720 entries. Compounding $1,000 into R5 takes no trade, ever.
2. **The delta hedge costs more than the account.** One contract is 100 shares, so hedging even 0.05
   of delta is about $1,045 of stock at the median spot. R4 and R5 both hedge at every close, so
   $1,000 cannot hold either whatever the option risk is.

| Account | Share of R5 entries affordable at 25% risk per trade |
|---|---:|
| $1,000 | **0.0%** |
| $2,500 | 13.9% |
| $5,000 | 55.4% |
| $10,000 | 86.0% |
| $25,000 | 100.0% |

So the honest reading of the whole file changes shape at $1,000: the binding constraint is capital,
not signal. The index-volatility family needs roughly $5,000 to trade half the time and $25,000 to
trade always, and its per-contract edge (+$16 on $364 of sd) is too thin to compound a small account
even where it fits.

What does fit $1,000 is a **narrow** defined-risk spread: SPY strikes are $1 apart, so a $1-wide
vertical risks about $100 a contract, a tenth of R5's wings. That is the only structure in reach, it
has never been tested here at that width, and the thing to measure first is whether $1.40 of
commission per contract round trip plus the spread leaves anything of a credit that small. That is a
new idea and gets pre-registered before it is run, not after.
