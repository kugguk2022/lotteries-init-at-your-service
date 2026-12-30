"""Whole-draw permutation diagnostics for June-August versus October-December 2026.

Usage: python -m scripts.audit_draw_drift --history-dir /verified/databases --out drift.json
Expected databases: euromillions.db and nl-lotto.db. These diagnostics are low-power
distribution checks, not tests of predictive skill or evidence that a draw is biased.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lotteries_core.storage import read_history


def audit(directory: Path) -> dict:
    output, tests = {}, []
    for game, n, k in [("euromillions", 50, 5), ("nl-lotto", 45, 6)]:
        frame = read_history(directory / f"{game}.db", game=game)
        frame["draw_date"] = pd.to_datetime(frame.draw_date).dt.strftime("%Y-%m-%d")
        cols = [f"ball_{i + 1}" for i in range(k)]
        numbers = frame[cols].to_numpy(dtype=float)
        if (not np.isfinite(numbers).all() or not (numbers == np.floor(numbers)).all()
                or frame.draw_date.duplicated().any()
                or any(len(set(row)) != k or min(row) < 1 or max(row) > n for row in numbers)):
            raise ValueError(f"Invalid or duplicate main draws: {game}")
        reference = frame[frame.draw_date.between("2026-06-01", "2026-08-31")]
        current = frame[frame.draw_date.between("2026-10-01", "2026-12-29")]
        if min(len(reference), len(current)) < 2:
            raise ValueError(f"Insufficient observations: {game}")
        pooled = pd.concat([reference, current])[cols].to_numpy(dtype=int)
        features = np.eye(n)[pooled - 1].sum(axis=1)
        scalars = np.c_[pooled.sum(axis=1), (pooled % 2 == 1).sum(axis=1),
                        (pooled <= 31).sum(axis=1)]

        def statistic(x, y):
            return np.r_[((features[x].mean(0) - features[y].mean(0)) ** 2).sum(),
                         np.abs(scalars[x].mean(0) - scalars[y].mean(0))]

        nr = len(reference)
        observed = statistic(np.arange(nr), np.arange(nr, len(pooled)))
        rng = np.random.default_rng(20261230)
        counts = np.zeros(4)
        for _ in range(9999):
            indexes = rng.permutation(len(pooled))
            counts += statistic(indexes[:nr], indexes[nr:]) >= observed - 1e-14
        details = []
        for feature, p_value, stat in zip(
                ["number_marginals", "main_sum", "odd_count", "numbers_le31"],
                (counts + 1) / 10000, observed):
            row = dict(game=game, feature=feature, p_raw=float(p_value), statistic=float(stat))
            tests.append(row)
            details.append(row)
        output[game] = dict(rows=len(frame), cutoff=frame.draw_date.max(),
                            reference_draws=len(reference), current_draws=len(current), tests=details)
    last = 0.0
    for rank, row in enumerate(sorted(tests, key=lambda x: x["p_raw"])):
        last = max(last, min(1.0, (len(tests) - rank) * row["p_raw"]))
        row["p_holm"] = last
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.history_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
