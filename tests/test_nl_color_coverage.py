from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lotteries_core.protocol import GameSpec
from lotteries_core.providers.nl_color_coverage import NLColorCoverageProvider, jackpot_state

SPEC = GameSpec("nl-lotto", 45, 6)


def rows(events):
    return pd.DataFrame([dict(draw_date=date, jackpot_color=color, jackpot_won=won,
                              source_draw_count=count) for date, color, won, count in events])


def test_reset_depletion_and_black_win():
    frame = rows([("2026-10-10", "yellow", 1, 1), ("2026-10-17", "black", 0, 1)])
    state = jackpot_state(frame, "2026-10-24")
    assert state["possible_black_balls"] == [10]
    assert state["yellow_probability_interval"] == [1 / 11, 1 / 11]
    frame.loc[1, "jackpot_won"] = 1
    assert jackpot_state(frame, "2026-10-24")["possible_black_balls"] == [11]


def test_missing_secondary_draw_is_not_treated_as_observed_black():
    frame = rows([("2026-10-31", "yellow", 1, 2)])
    state = jackpot_state(frame, "2026-11-07")
    assert state["possible_black_balls"] == [10, 11]
    assert not state["exact"]
    assert state["yellow_probability_interval"] == [1 / 12, 1 / 11]


def test_missing_week_unknown_count_and_future_target():
    frame = rows([("2026-10-10", "yellow", 1, 1)])
    assert len(jackpot_state(frame, "2026-10-24")["possible_black_balls"]) == 12
    frame.loc[0, "source_draw_count"] = None
    assert not jackpot_state(frame, "2026-10-17")["exact"]
    with pytest.raises(ValueError, match="precede"):
        jackpot_state(frame, "2026-10-10")
    with pytest.raises(ValueError, match="Saturday"):
        jackpot_state(frame, "2026-10-18")


def test_inconsistent_records_fail_closed():
    frame = rows([("2026-10-10", "yellow", 0, 1)])
    with pytest.raises(ValueError, match="contradictory"):
        jackpot_state(frame, "2026-10-17")
    frame = pd.DataFrame([dict(draw_date=d.strftime("%Y-%m-%d"), jackpot_color="black",
                               jackpot_won=0, source_draw_count=1)
                          for d in pd.date_range("2026-01-03", periods=12, freq="7D")])
    with pytest.raises(ValueError, match="Impossible"):
        jackpot_state(frame, "2026-03-28")


def test_budget_prefixes_legality_reproducibility_and_color_independence():
    p = NLColorCoverageProvider("2026-10-17", pool_size=128)
    a = p.fit(rows([("2026-10-10", "yellow", 1, 1)])).propose(
        SPEC, 12, np.random.default_rng(42))
    b = p.fit(rows([("2026-10-10", "black", 0, 1)])).propose(
        SPEC, 20, np.random.default_rng(42))
    assert a.tickets == b.tickets[:12]
    assert len(set(b.tickets)) == 20
    for ticket in b.tickets:
        SPEC.validate_ticket(ticket)
    assert a.diagnostics["jackpot_state"] != b.diagnostics["jackpot_state"]
    assert a.diagnostics["realized_roi"] is None
    with pytest.raises(ValueError):
        p.propose(GameSpec.euromillions(), 12, np.random.default_rng(42))
    with pytest.raises(ValueError):
        p.propose(SPEC, 1001, np.random.default_rng(42))


def test_replay_does_not_use_target_numbers_or_color(tmp_path, monkeypatch):
    from scripts import benchmark_nl_color as benchmark

    # Keep this leakage test small; exact original-PoI ranking has its own tests.
    class Ranking:
        def decode(self):
            return np.tile(np.arange(1, 7), (100, 1)), np.empty((100, 0))

    monkeypatch.setattr(benchmark, "rank_poi", lambda *a, **k: Ranking())
    monkeypatch.setattr(benchmark, "RANDOM_REPLICATES", 2)
    monkeypatch.setattr(benchmark, "NLColorCoverageProvider",
                        lambda target: NLColorCoverageProvider(target, pool_size=128))
    frame = pd.DataFrame([
        dict(draw_date=d.strftime("%Y-%m-%d"), jackpot_color="yellow", jackpot_won=1,
             source_draw_count=1, **{f"ball_{j}": j for j in range(1, 7)})
        for d in pd.date_range("2026-01-03", periods=28, freq="7D")])
    benchmark.build(frame, tmp_path / "before", holdout=2)
    frame.loc[27, "ball_6"] = 45
    frame.loc[27, ["jackpot_color", "jackpot_won"]] = ["black", 0]
    benchmark.build(frame, tmp_path / "after", holdout=2)
    a = pd.read_csv(tmp_path / "before/nl_color_replay.csv")
    b = pd.read_csv(tmp_path / "after/nl_color_replay.csv")
    assert list(a.ticket_sha256) == list(b.ticket_sha256)
    assert list(a.yellow_probability_min) == list(b.yellow_probability_min)
    assert (a.train_cutoff < a.draw_date).all()


def test_match_counts_and_coverage_are_independently_checkable():
    from scripts.benchmark_nl_color import metrics

    tickets = [((1, 2, 3, 4, 5, 6), ()), ((1, 2, 3, 7, 8, 9), ())]
    result = metrics(tickets, {1, 2, 3, 4, 5, 45})
    assert result["best_main_hits"] == 5
    assert result["tickets_ge3"] == 2
    assert result["any_6"] == 0
    assert result["unique_pairs"] == 30 - 3
    assert result["unique_triples"] == 40 - 1
