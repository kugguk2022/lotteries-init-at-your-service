# Experiments

This directory preserves the repository's historical lottery-specific research. It contains
EuroMillions HMM, GARCH, branch, scraper, and agent experiments; Totoloto and EuroDreams
prototypes; and regression tests for the research code. It is intentionally excluded from the
`lottobench` wheel and from the default core test run.

The code here is primarily a reproducibility archive and hypothesis playground, **not** a supported
LottoBench API and not evidence that a lottery draw can be predicted.

## Purpose and status

The archived programs explore how to represent and test research ideas:

- normalize and cache published draw history;
- derive descriptive features such as pair co-occurrence (PoI);
- compare forecasting and regression baselines;
- run historical backtests and paper-settled portfolio simulations;
- preserve old R and Python implementations for provenance.

Some modules are maintained for historical reference only. In particular, the R scripts use
hard-coded paths and were exploratory analyses, not validated forecasting systems.

## Setup and test commands

Install the heavier research dependencies and run the isolated experiment suite from the repository
root:

```bash
make setup-experiments
make test-experiments
```

Older modules use historical top-level package names. Run them from `experiments/`:

```bash
cd experiments
python -m euromillions.get_draws --help
python -m euromillions.arithmetic_branch --help
python -m euromillions.diagnostics3 --help
```

The PoI island-GA study has a separate input contract and is documented in
[POI_ISLAND_GA_EXPERIMENT.md](POI_ISLAND_GA_EXPERIMENT.md).

## Experiment map

| Area | Representative files | What they explore |
| --- | --- | --- |
| EuroMillions core and labs | `euromillions/get_draws.py`, `euromillions/arithmetic_branch.py`, `euromillions/diagnostics3.py` | History fetching, PoI features, branch analysis, GLM diagnostics |
| HMM and volatility | `euromillions/branch_hmm_v3.py`, `branch_hmm_v4.py`, `garchx.py`, `garchx_glm.py` | Latent-state ideas and volatility/residual modelling |
| Backtests and ROI | `euromillions/split_backtest.py`, `euromillions/roi.py`, `euromillions/garch_return_benchmark.py` | Walk-forward evaluation and paper-settled return reports |
| Causal PoI agent | `euromillions_agent/phase2_sobol.py`, `euromillions_agent/lotto_lab.py` | No-look-ahead pair features and portfolio baselines |
| Legacy R prototypes | `euromillions/euromillions_legacy_check.r`, `totoloto/totoloto.r` | Pair frequency, Euler phi, and Möbius calculations from the original work |

## Euler's totient function

Euler's totient, written $\varphi(n)$, counts the positive integers at most $n$ that are coprime
with $n$. For example:

```text
phi(1) = 1
phi(6) = 2       {1, 5}
phi(10) = 4      {1, 3, 7, 9}
```

The most useful normalized form in this archive is:

$$
r(n)=\frac{\varphi(n)}{n}
=\prod_{p\mid n}\left(1-\frac1p\right)
$$

This ratio is near $1$ for numbers with no repeated small prime factors and is smaller for highly
composite numbers. In `euromillions/arithmetic_branch.py`, the totient ratio is computed from the
PoI feature (or a modulus-reduced version of it), then thresholded into upper and lower branches.
The script also compares neighboring PoI values using $\gcd(n,m)$:

```text
gcd(n, m) = 1  -> the values are coprime
gcd(n, m) > 1  -> the values share a common divisor
```

That arithmetic construction is a **feature-engineering and descriptive segmentation heuristic**.
It does not establish that prime/composite structure causes draw behavior. It can, however, provide
a stable and interpretable branch variable for an ablation: compare a totient/GCD model with a
random or ordinary time baseline using exactly the same data split and scoring rule.

The legacy R scripts treat Euler phi more directly as a function of the draw-index row
$i$, for example `g[i] <- eulersPhi(i)`. That is a deterministic sequence from the row position,
not a lottery-derived measurement. If it correlates with a historical series, the result can be
spurious and is only a function of coincident index patterns. The causal implementation in
`euromillions_agent/phase2_sobol.py` intentionally replaces this with draw-index `g` plus a
strictly trailing PoI baseline `g1`; see `test_causal_poi.py` for the no-look-ahead regression
tests.

## Möbius function

The Möbius function $\mu(n)$ is:

```text
mu(n) = 0                         if n has a squared prime factor
mu(n) = (-1)^k                    if n is square-free with k distinct prime factors
mu(1) = 1
```

It acts as an inclusion-exclusion coefficient in divisor sums and underlies Möbius inversion:

$$
g(n)=\sum_{d\mid n} f(d)
\quad\Longleftrightarrow\quad
f(n)=\sum_{d\mid n}\mu(d)g(n/d)
$$

In the archived R scripts, `moebius(i)` is called while Euler phi is generated, but the Möbius
value is not retained or used as a model input. Most occurrences are line-level residue from
exploratory work, not a complete Möbius inference pipeline.

The technically meaningful uses of $\mu(n)$ in lottery research would be:

1. **Divisor conditioning**: partitioning or sieving aggregate counts by square-free divisors;
2. **Inclusion-exclusion**: converting overlapping pair, union, or coverage counts into
   disjoint count estimates;
3. **Kernel or feature construction**: adding a square-free/divisibility signature when it is
   independently plausible and forward-testable.

No Möbius feature should be promoted from these scripts to a prediction claim without a
pre-registered feature, a pure training-only fit, and a holdout comparison. The function itself
does not infer next draws and no `mu(n)` formula changes the independent, uniform combination
probability of a properly conducted lottery draw.

## What inferential power is—and is not—claimed

### Potential inference power

These functions can answer arithmetic questions and support model diagnostics:

- whether a derived integer shares factors with a modulus or previous value;
- how a sequence changes across a totient-ratio threshold;
- whether a divisor-sum representation or inclusion-exclusion identity is algebraically valid;
- whether a branch or feature improves a **measured backtest objective** over a matched control.

### No demonstrated predictive power

Euler phi and Möbius are deterministic number-theoretic transforms. Applying them to a draw index
or a historical aggregate does not create new probabilistic evidence about the next draw. They
cannot overturn the fair-draw model unless data and forward validation produce a stable effect
outside the chance and multiple-comparison floor.

Required checks include:

- strict time-based or other non-overlapping train/test splits;
- no look-ahead in PoI counts or derived features;
- seeded, out-of-sample evaluation across multiple periods;
- matched ticket budgets and identical prize/ticket assumptions;
- permutation or Monte Carlo baselines;
- correction for search over thresholds and features;
- result stability by draw, tier, and full-history window;
- honest reporting of paper ROI versus realized ROI.

The strongest evidence from this archive would be a **small, reproducible, forward-tested effect**
that survives those controls. It would still describe a market or implementation anomaly, not
prove a causal mechanism for an independent random draw.

## Legacy versus promoted code

Promote reusable work into `lotteries_core/` behind the provider protocol only after:

1. defining a causal, leak-free feature contract;
2. adding a forward-only test and an ablation control;
3. documenting data provenance and provider boundaries;
4. comparing against a uniform or frequency baseline;
5. passing the core test suite and distribution checks.

Do not move an experiment to a supported API solely because it produced a favorable historical
paper result. Keep historical scripts in this directory until the evidence and interface are both
stable.
