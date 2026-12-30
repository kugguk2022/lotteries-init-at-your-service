"""Compare a frozen NL coverage candidate with original PoI and matched random budgets.

Run with python -m scripts.benchmark_nl_color --history verified.db --out output_dir.
All forecasts use strictly earlier rows. This retrospective replay cannot establish
historical public precommitment, positive cash ROI, or prospective superiority.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from lotteries_core.poi_benchmark import SEED, digest, normalized_history, rank_poi
from lotteries_core.protocol import GameSpec
from lotteries_core.providers.nl_color_coverage import VERSION, NLColorCoverageProvider
from lotteries_core.providers.uniform import UniformRandomProvider
from lotteries_core.storage import read_history

SPEC = GameSpec("nl-lotto", 45, 6)
BUDGETS = (12, 100)
RANDOM_REPLICATES = 32


def metrics(tickets, actual):
    mains = [ticket[0] for ticket in tickets]
    hits = [len(set(ticket) & actual) for ticket in mains]
    return {
        "best_main_hits": max(hits),
        "any_ge3": int(max(hits) >= 3), "any_ge4": int(max(hits) >= 4),
        "any_ge5": int(max(hits) >= 5), "any_6": int(max(hits) == 6),
        "tickets_ge3": sum(h >= 3 for h in hits),
        "unique_pairs": len({s for m in mains for s in combinations(m, 2)}),
        "unique_triples": len({s for m in mains for s in combinations(m, 3)}),
    }


def build(history: pd.DataFrame, output: Path, holdout: int = 52) -> dict:
    if holdout < 1:
        raise ValueError("holdout must be positive")
    normalized = normalized_history(history, SPEC)
    # Keep metadata only after number/date validation, with exact date alignment.
    history = history.copy()
    history["draw_date"] = pd.to_datetime(history.draw_date).dt.strftime("%Y-%m-%d")
    history = history.set_index("draw_date").loc[normalized.draw_date].reset_index()
    if len(history) <= 26:
        raise ValueError("Need at least 26 training draws and one held-out draw")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(max(26, len(history) - holdout), len(history)):
        train = history.iloc[:i]
        target = history.draw_date.iloc[i]
        seed = int(digest([SEED, target])[:16], 16)
        candidate = NLColorCoverageProvider(target).fit(train).propose(
            SPEC, max(BUDGETS), np.random.default_rng(seed))
        ranked = rank_poi(normalized.iloc[:i], SPEC, max(BUDGETS), seed=seed)
        main, _ = ranked.decode()
        poi = [(tuple(map(int, row)), ()) for row in main]
        portfolios = [("nl_color_coverage", 0, candidate.tickets), ("original_poi", 0, poi)]
        for replicate in range(RANDOM_REPLICATES):
            rng = np.random.default_rng([seed, replicate, 20261230])
            tickets = UniformRandomProvider().propose(SPEC, max(BUDGETS), rng).tickets
            portfolios.append(("uniform_random", replicate, tickets))
        # Access the outcome only after all forecasts for this cutoff are generated.
        actual = {int(history.iloc[i][f"ball_{j}"]) for j in range(1, 7)}
        state = candidate.diagnostics["jackpot_state"]
        for name, replicate, tickets in portfolios:
            for budget in BUDGETS:
                subset = tickets[:budget]
                records.append({
                    "draw_date": target, "train_cutoff": train.draw_date.iloc[-1],
                    "model": name, "replicate": replicate, "budget": budget,
                    "ticket_sha256": digest(subset),
                    "yellow_probability_min": state["yellow_probability_interval"][0],
                    "yellow_probability_max": state["yellow_probability_interval"][1],
                    **metrics(subset, actual),
                })
        print(f"NL forward replay {target}: {i + 1}/{len(history)}", flush=True)
    replay = pd.DataFrame(records)
    replay.to_csv(output / "nl_color_replay.csv", index=False)
    results = []
    for (model, budget, replicate), rows in replay.groupby(["model", "budget", "replicate"]):
        results.append({"model": model, "budget": int(budget), "replicate": int(replicate),
                        "draws": len(rows),
                        **{metric: int(rows[metric].sum()) for metric in
                           ("any_ge3", "any_ge4", "any_ge5", "any_6", "tickets_ge3")},
                        **{metric: float(rows[metric].mean()) for metric in
                           ("unique_pairs", "unique_triples", "best_main_hits")}})
    comparison = []
    for budget in BUDGETS:
        a = replay[(replay.model == "nl_color_coverage") & (replay.budget == budget)]
        b = replay[(replay.model == "original_poi") & (replay.budget == budget)]
        delta = a.any_ge3.to_numpy() - b.any_ge3.to_numpy()
        rng = np.random.default_rng(20261230)
        boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
        comparison.append({"budget": budget, "metric": "any_ge3_draw_fraction",
                           "candidate_minus_poi": float(delta.mean()),
                           "paired_bootstrap_ci95_exploratory": np.quantile(
                               boot, [0.025, 0.975]).tolist()})
    next_date = (pd.Timestamp(history.draw_date.iloc[-1]) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    seed = int(digest([SEED, next_date])[:16], 16)
    proposal = NLColorCoverageProvider(next_date).fit(history).propose(
        SPEC, max(BUDGETS), np.random.default_rng(seed))
    pd.DataFrame([{"rank": i + 1, **{f"ball_{j + 1}": n for j, n in enumerate(ticket[0])}}
                  for i, ticket in enumerate(proposal.tickets)]).to_csv(
                      output / "nl_color_next.csv", index=False)
    manifest = {
        **proposal.diagnostics, "target_draw_date": next_date,
        "history_cutoff": history.draw_date.iloc[-1],
        "ticket_sha256": digest(proposal.tickets), "seed": seed,
        "publication_status": "AWAITING_PUBLIC_TIMESTAMP_VERIFICATION",
        "scope": "primary_draw_only; second Super Saturday draw excluded",
    }
    (output / "nl_color_next.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {
        "version": VERSION, "history_cutoff": history.draw_date.iloc[-1],
        "first_evaluated_draw": replay.draw_date.min(), "budgets": BUDGETS,
        "evidence_kind": "historical_forward_replay_not_predraw_publication",
        "objective": "new triples, new pairs, least number reuse; fixed pool 4096",
        "random_replicates": RANDOM_REPLICATES,
        "results": results, "comparison": comparison,
        "realized_roi": None, "promotion_status": "requires_new_prospective_evidence",
        "limitations": ["Same data was available during design; not an untouched holdout",
                        "Bootstrap intervals exploratory, no multiple-testing correction",
                        "Missing secondary draws prevent exact jackpot-state reconstruction",
                        "Color forecasts do not change six-number fair-draw probabilities",
                        "No sold-ticket distribution, settlement ledger or jackpot-share evidence"],
    }
    (output / "nl_color_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--holdout", type=int, default=52)
    args = parser.parse_args()
    summary = build(read_history(args.history, game="nl-lotto"), args.out, args.holdout)
    summary["database_sha256"] = hashlib.sha256(args.history.read_bytes()).hexdigest()
    root = Path(__file__).resolve().parents[1]
    summary["source_sha256"] = {
        path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in
        ("lotteries_core/providers/nl_color_coverage.py", "scripts/benchmark_nl_color.py",
         "lotteries_core/poi_benchmark.py", "lotteries_core/protocol.py")}
    (args.out / "nl_color_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
