"""NL research candidate: jackpot-state bounds and diversified number coverage.

Rules effective 2025-02-01: https://lotto.nederlandseloterij.nl/nieuw
Color controls jackpot allocation, not the distribution of the six main numbers.
Missing secondary Super Saturday events widen the state set; they are never invented.
No learned predictive edge or cash ROI is asserted by this provider.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from ..protocol import GameSpec, InferenceProvider, ProviderResult

VERSION = "nl-color-coverage-v1"
ALL_STATES = frozenset(range(12))  # black balls remaining; one yellow always remains


def unknown_event(states: set[int] | frozenset[int]) -> set[int]:
    """An unobserved draw either resets the machine or removes one black ball."""
    return {11} | {b - 1 for b in states if b > 0}


def jackpot_state(history: pd.DataFrame, target_date: str) -> dict:
    """Infer possible states immediately before a future primary Saturday draw.

    Input is the existing one-primary-draw-per-week history contract. Observed
    colors are allowed only strictly before target_date. Unobserved secondary
    draws and missing weeks are propagated conservatively. This is not a
    probability distribution over possible states: only a probability interval.
    """
    target = pd.Timestamp(target_date)
    if target < pd.Timestamp("2025-02-01") or target.dayofweek != 5:
        raise ValueError("Target must be a Saturday under the post-2025 NL rules")
    states = set(ALL_STATES)
    missing = 0
    previous = None
    if not history.empty:
        dates = pd.to_datetime(history.draw_date, errors="raise")
        if dates.duplicated().any() or not dates.is_monotonic_increasing:
            raise ValueError("History must have unique, increasing primary draw dates")
        if (dates >= target).any() or (dates < pd.Timestamp("2025-02-01")).any():
            raise ValueError("History must precede target and use the post-2025 rules")
    for row in history.to_dict("records"):
        date = pd.Timestamp(row["draw_date"])
        if date.dayofweek != 5:
            raise ValueError("Expected a primary Saturday draw")
        if previous is not None and (date - previous).days != 7:
            states = set(ALL_STATES)
        color, won = row.get("jackpot_color"), row.get("jackpot_won")
        if color not in ("black", "yellow") or won not in (0, 1, False, True):
            states = unknown_event(states)
            missing += 1
        elif color == "yellow":
            if not won:
                raise ValueError("Yellow guarantees a jackpot; contradictory record")
            states = {11}
        else:
            possible = {b for b in states if b > 0}
            if not possible:
                raise ValueError("Impossible black draw with no black balls remaining")
            states = {11} if won else {b - 1 for b in possible}
        count = row.get("source_draw_count")
        if count == 2:
            states = unknown_event(states)
            missing += 1
        elif count != 1:
            # Unknown completeness cannot justify a precise next-color claim.
            states = set(ALL_STATES)
            missing += 1
        previous = date
    if previous is not None and (target - previous).days != 7:
        states = set(ALL_STATES)
    return {
        "target_draw_date": target.strftime("%Y-%m-%d"),
        "history_cutoff": None if previous is None else previous.strftime("%Y-%m-%d"),
        "possible_black_balls": sorted(states),
        "yellow_probability_interval": [1 / (max(states) + 1), 1 / (min(states) + 1)],
        "exact": len(states) == 1,
        "unobserved_events_or_completeness_flags": missing,
        "scope": "next_primary_draw_only; not jackpot-win probability for these tickets",
    }


class NLColorCoverageProvider(InferenceProvider):
    """Greedy triple/pair coverage with a separate physical jackpot-state forecast.

    Fixed uniform candidate pool, seeded tie order, no outcome-fitted parameters.
    Maximize new triples, then new pairs, then minimize number reuse. This is a
    coverage surrogate, not an exact optimizer of prize probability. Colors do
    not alter the numbers: independence is an explicit, testable assumption.
    """

    name = "nl_color_coverage"
    description = "NL jackpot-state bounds and diversified number coverage; research candidate"

    def __init__(self, target_date: str, pool_size: int = 4096) -> None:
        if not isinstance(pool_size, int) or not 1 <= pool_size <= 16384:
            raise ValueError("pool_size must be an integer in 1..16384")
        self.target_date = target_date
        self.pool_size = pool_size
        self.state = jackpot_state(pd.DataFrame(), target_date)

    def fit(self, history: pd.DataFrame) -> NLColorCoverageProvider:
        self.state = jackpot_state(history, self.target_date)
        return self

    def propose(self, spec: GameSpec, budget: int, rng: np.random.Generator) -> ProviderResult:
        if (spec.main_n, spec.main_k, spec.star_k) != (45, 6, 0):
            raise ValueError("NL candidate requires six numbers from 45 with no star pool")
        if not isinstance(budget, int) or not 1 <= budget <= min(1000, self.pool_size):
            raise ValueError("Research budget must be in 1..min(1000, pool_size)")
        pool = self._sample_distinct_tickets(spec, self.pool_size, rng)
        mains = np.array([ticket[0] for ticket in pool], dtype=int) - 1
        pairs = np.array([mains[:, a] * 45 + mains[:, b]
                          for a, b in combinations(range(6), 2)]).T
        triples = np.array([mains[:, a] * 2025 + mains[:, b] * 45 + mains[:, c]
                            for a, b, c in combinations(range(6), 3)]).T
        seen_pairs, seen_triples = np.zeros(2025, bool), np.zeros(91125, bool)
        used_numbers = np.zeros(45, dtype=int)
        available = np.ones(len(pool), bool)
        chosen, scores = [], []
        for _ in range(budget):
            new_triples = (~seen_triples[triples]).sum(axis=1)
            new_pairs = (~seen_pairs[pairs]).sum(axis=1)
            reuse = used_numbers[mains].sum(axis=1)
            indexes = np.flatnonzero(available)
            order = np.lexsort((indexes, reuse[indexes], -new_pairs[indexes],
                                -new_triples[indexes]))
            index = indexes[order[0]]
            chosen.append(pool[index])
            scores.append(float(new_triples[index]))
            available[index] = False
            seen_pairs[pairs[index]] = True
            seen_triples[triples[index]] = True
            used_numbers[mains[index]] += 1
        return ProviderResult(chosen, np.array(scores), diagnostics={
            "version": VERSION, "jackpot_state": self.state,
            "unique_pairs": int(seen_pairs.sum()), "unique_triples": int(seen_triples.sum()),
            "pool_size": self.pool_size, "number_forecast_uses_color": False,
            "fair_draw_full_match_probability": budget / spec.n_tickets(),
            "realized_roi": None, "promotion_status": "research_only",
        })
