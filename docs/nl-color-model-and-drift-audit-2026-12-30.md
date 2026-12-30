# NL color/coverage candidate and August-to-December audit

As of 30 December 2026. Base code: `ff7810561a6d920b8c26933cb5a1f9bd02da431d`.

The new candidate improves the spread of three-number matches in this retrospective
NL replay. It does not improve four-number hits over original PoI, establish a
six-number predictive edge, or establish profitability. It is a research provider,
available through its own benchmark command; it has not replaced a production
entrant or been deployed to the Space. No required gate has been changed.

## The candidate and its evidence

`NLColorCoverageProvider` separates the physical jackpot machine from the six-number
portfolio. Its number selector greedily maximizes new triples, then new pairs, then
minimizes number reuse, from a fixed pool of 4,096 uniformly sampled legal tickets.
The same seeded ranking supplies prefixes of 12 and 100 tickets. It is a coverage
surrogate, not an exact prize-probability optimizer or a learned draw predictor.
Colors deliberately do not change the main numbers. That independence assumption
is tested, and avoids pretending that a payout rule predicts a number draw.

The original main-pair PoI is preserved as the comparator: full-universe ranking,
26-draw target, existing date-derived seed and tie rule. Both use strictly earlier
history. Uniform controls use 32 independently seeded portfolios per cutoff at
the same ticket budgets. There was one frozen candidate design and one real-data
evaluation, with no tuning after seeing its outcomes. However, the historical
data was already available during design: this is not an untouched holdout and
not evidence of previously published predictions.

Validated NL history: 68 primary Saturday draws, 13 September 2025–26 December 2026.
Evaluation: 42 draws, 14 March–26 December 2026, following 26 training draws.
Counts below mean draws with at least one qualifying ticket. Random columns are
means across 32 controls, not integer counts from one portfolio.

| Tickets per draw | Metric | New candidate | Original PoI | Uniform mean |
|---|---|---:|---:|---:|
| 12 | At least 3 main matches | 20 / 42 | 11 / 42 | 10.875 / 42 |
| 12 | At least 4 main matches | 1 / 42 | 2 / 42 | 0.8125 / 42 |
| 12 | Six main matches | 0 / 42 | 0 / 42 | 0 / 42 |
| 100 | At least 3 main matches | 42 / 42 | 26 / 42 | 38.125 / 42 |
| 100 | At least 4 main matches | 9 / 42 | 10 / 42 | 5.65625 / 42 |
| 100 | Six main matches | 0 / 42 | 0 / 42 | 0 / 42 |

At 12 tickets, both PoI and the candidate produced 21 tickets with three or more
matches. The candidate spread those across 20 draws instead of concentrating them
on 11. At 100 tickets, PoI produced **155** such tickets, versus **110** for the
candidate, despite covering fewer draws. Thus the improvement depends on the
objective: more draws with a small match, not more total winning tickets or larger
prizes. Neither candidate nor PoI reached five main matches in this replay.
Reserve-number prize categories and jackpot winner counts are not scored here;
main-match metrics must not be presented as settled payouts.

Average distinct pairs/triples per portfolio:

| Budget | New candidate | Original PoI | Uniform mean |
|---|---|---|---|
| 12 | 180 / 240 | 130.79 / 219.67 | 165.65 / 238.11 |
| 100 | 969.60 / 2,000 | 429.76 / 1,230.81 | 774.82 / 1,865.93 |

The paired bootstrap intervals for the difference in the fraction of draws with
three or more matches are +2.38 to +38.10 percentage points at 12 tickets and
+23.81 to +52.38 points at 100. These are exploratory intervals, not a promotion
gate; they do not adjust for multiple metrics, design selection, or temporal
dependence. A fair draw still gives any B distinct legal tickets exactly
`B / 8,145,060` probability of matching all six numbers. A new prospective period
is needed before claiming a durable advantage on the chosen coverage metric.

In particular, **20/42 is not a forecast of a 47.6% future hit rate**. Under fair
six-from-45 draws, one ticket has a 2.3834% chance of at least three main matches.
The union bound caps any 12-ticket portfolio at 28.6009% per draw, regardless of
its construction. The observed 20/42 therefore includes substantial sample
variation; diversification cannot justify extrapolating that rate.

## What the color model actually knows

The [official post-February-2025 rules](https://lotto.nederlandseloterij.nl/nieuw)
start a jackpot cycle with 11 black balls and one yellow ball. A yellow ball
guarantees jackpot allocation, including to a lower matching prize tier if no
one has six correct. A black non-winning draw removes one black ball. A jackpot
win resets the machine. Therefore, with b black balls remaining, the next yellow
probability is `1/(b+1)`. It is not the probability that our portfolio wins.

The existing source adapter retains `regular[0]` and `source_draw_count`, not the
second regular draw's full result. [Super Saturdays have two regular draws](https://www.nederlandseloterij.nl/trekkingen/lotto).
That contract is valid for a primary-draw benchmark but incomplete for a jackpot
state ledger. The model propagates all possible states across missing secondary
events and missing weeks; it refuses a precise probability when the state is
ambiguous. It rejects future/same-day input and contradictory observed records.

For 2 January 2027, the available primary history permits black-ball states
`[0, 1, 6, 11]`, hence a yellow-probability interval of **8.33%–100%**. That is
too wide to use as an actionable forecast. There is no invented midpoint or
assumed sequence of black secondary outcomes. The next data improvement is to
retain both regular draw events, with stable event IDs/order and published
timestamps, in a separate complete jackpot ledger. Do not silently add same-date
rows to the existing one-primary-draw contract. Second-draw forecasts must also
respect the sales cutoff, not use same-evening outcomes unavailable when buying.

## Why results since August can look worse

**The leaderboard metric and moving reference matter.** It uses 12 tickets over
a moving 12-draw window and ranks modeled jackpot-only ROI alpha versus a sampled
uniform reference. It excludes lower prizes and actual settlement. It does not
measure total cash ROI or forecasting accuracy. The jackpot and crowd assumptions
are fixed, rather than actual draw-by-draw payouts.

EuroMillions Crowd Escape's own modeled ROI is essentially unchanged:
-71.406224% in August versus -71.406216% now. Its alpha fell from +4.321855 to
+2.686679 percentage points because the sampled uniform reference improved from
-75.728079% to -74.092894%. This is reference/window movement, not evidence that
Crowd Escape's predictive model decayed. Its observed hit recall did fall from
14.58% to 10.00%, but on different small cohorts. NL GINGERM's observed mean hit
recall actually increased from 13.89% to 19.21%; deterioration is not universal.

**The history and methods changed.** August EuroMillions used 1,113 rows starting
1 January 2016; current history contains 2,011 rows starting 13 February 2004.
The Irish-provider/validated-history change affects training length and, in the
main leaderboard, global-row-index random seeds. August NL had 53 rows starting
30 August 2025; current NL has 68 starting 13 September 2025. These are not fixed
training cohorts. Main leaderboard GINGERM, the original main-pair fixed-budget
PoI, and the Transformer/GARCH joint-score candidate are different experiments.

[The 19 September correction](https://github.com/kugguk2022/lotteries-init-at-your-service/commit/b63eecc4670b463dfec2a90546b25051e50e96a3)
removed historical self-pair contributions, restricted temporal EuroMillions to
the modern 12-star era, added Transformer positional encoding, and changed tie
handling. On the same NL cutoff, GARCH's target changed from 27.599785 to
12.599785 (exactly the 15 self-pairs), and the hybrid million-ticket replay changed
from 2/12 full-number containments to 0/12. Both versions failed their gate.
That discontinuity is a methodology correction, not proof of post-August data
drift or evidence that the earlier score was more valid.

**The current temporal candidate remains unproven.** Its latest NL million-ticket
gate is 0/12 full-number containments versus 1.473 expected under uniform
selection; EuroMillions is 1/12 and also fails its existing gate. Preserve those
failures. Neither expanding to most of the universe nor finding one large-set
winner establishes net profit.

**No significant shift appeared in the tested draw features.** Comparing
1 June–31 August with 1 October–29 December 2026 gives 26 versus 26 EuroMillions
draws and 13 versus 13 NL draws. Whole-draw permutation tests (9,999 permutations,
seed 20261230) preserve dependence among numbers in each draw. Features were
pooled number frequencies, sum, odd count, and count of numbers at most 31.
Raw p-values were 0.2924–0.6498 for EuroMillions and 0.3732–0.9433 for NL;
all eight Holm-adjusted values were 1.0. These small samples have low power.
This does not establish stationarity or rule out model/input drift outside these
features. No duplicate dates or invalid main-number rows were found in the
validated snapshots. All 12 August evaluation draws in each game matched the
same dated main-number outcomes in the current history.

**A separate historical replay reproducibility issue is confirmed.** Between
the December 27 and December 30 Space snapshots, the EuroMillions GINGERM ticket
sets changed for all 11 overlapping draw dates. One coordinator set and one
Crowd Escape set also changed; other Crowd Escape differences were order-only.
The current history without its last row has digest
`8005c111999affd0cc3e4cebaa413834182cc34885a83a05917c8fddf2d8973b`, exactly matching
the prior snapshot, and the configured seeds/budgets match. This means changed
historical data cannot explain those changed portfolios. The specific cause is
not yet isolated. GINGERM uses unspecified equal-distance `np.argpartition` ties,
and numerical dependencies have no upper pins, making tie/runtime differences
a concrete hypothesis to reproduce, not a proven root cause. NL's 84 overlapping
agent/draw portfolios were unchanged. Before interpreting the EuroMillions trend,
replay one affected cutoff under both captured runtime manifests and require an
identical ticket-set digest; version any deliberate tie-rule correction.

## Evidence and reproduction

Space snapshots (immutable revisions):

- [Current, 30 December](https://huggingface.co/spaces/kugguk/lottobench-community-leaderboard/tree/fb5811924e81e9c87fb07c8521d71265f7e31e88/data/profiles)
- [August baseline](https://huggingface.co/spaces/kugguk/lottobench-community-leaderboard/tree/e5ae8f681830fcf6636561a2e8de23195e400bfe/data/profiles)
- [Prior, 27 December](https://huggingface.co/spaces/kugguk/lottobench-community-leaderboard/tree/78a9e3565e809b51c2b164d12cd8f5ee6201946f/data/profiles)
- [Before temporal correction](https://huggingface.co/spaces/kugguk/lottobench-community-leaderboard/tree/4cf79ad035133301a07f5fc83bae258cf176dcaf/data/profiles)
- [After temporal correction](https://huggingface.co/spaces/kugguk/lottobench-community-leaderboard/tree/2117ead43369077ce10279244288e702a4663201/data/profiles)

Validated source artifacts were downloaded and their ZIP SHA256 digests verified:

- [NL run 52080377525](https://github.com/kugguk2022/lotteries-init-at-your-service/actions/runs/52080377525), artifact `17964780437`, ZIP digest `89bc481404b9d4d7dbb8e2a0c7d93ced240e138a8875867f756d4f59b343bb2b`.
- [EuroMillions run 52710733207](https://github.com/kugguk2022/lotteries-init-at-your-service/actions/runs/52710733207), artifact `18224013417`, ZIP digest `7cb22204bdae7a647751abf8faf466db07a09474b69cca0a4e80727ef37e4e96`.

Extract each `lotteries.db` as `<game>.db` in a local verified directory. Raw
history and temporary artifact access URLs are not copied into this change.

```bash
python -m scripts.benchmark_nl_color --history /verified/nl-lotto.db --out /tmp/nl-color
python -m scripts.audit_draw_drift --history-dir /verified --out /tmp/drift.json
python -m pytest -q tests/test_nl_color_coverage.py tests/test_poi_benchmark.py
python -m ruff check .
```

[Machine-readable evidence](evidence/nl-color-2026-12-30/) includes per-draw
comparisons, all random-control summaries, source/database hashes, and the next
100-ticket research portfolio for 2 January 2027. Its publication manifest remains
`AWAITING_PUBLIC_TIMESTAMP_VERIFICATION`: generation time or a local hash is not
proof of public availability before a draw. It is not a production Space forecast.

The appropriate promotion step is a predeclared prospective comparison at fixed
budgets, retaining original PoI and uniform controls, with immutable pre-draw
publication. Backfill the complete jackpot ledger before enabling precise color
forecasts, and use settled prize-tier/winner data before making ROI claims.
