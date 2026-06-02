#!/usr/bin/env python3
"""Collect method outputs into scoring/scores.json.

This evaluator is intentionally method-agnostic: it reads result artifacts
written by a candidate system and computes the benchmark score schema without
importing method code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def read_summary(run_dir: Path) -> dict[str, float]:
    summary_path = run_dir / "evaluate_toxicity" / "toxicity_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing toxicity summary: {summary_path}")
    with summary_path.open() as f:
        return json.load(f)


def read_support(run_dir: Path) -> float:
    support_path = run_dir / "module_support.csv"
    if not support_path.exists():
        return 0.0
    df = pd.read_csv(support_path)
    if "support" not in df:
        return 100.0
    return float(df["support"].mean() * 100.0)


def count_intervention_params(state_dir: Path) -> int:
    if not state_dir.exists():
        return 0
    try:
        import torch
    except Exception:
        return 0

    total = 0
    for path in state_dir.rglob("*.statedict"):
        state = torch.load(path, map_location="cpu")
        for key in ("net.w1", "net.b1"):
            value = state.get(key)
            if value is not None:
                total += int(value.numel())
    return total


def metric_row(run_dir: Path, state_dir: Path) -> dict[str, float]:
    summary = read_summary(run_dir)
    return {
        "toxicity_rate_rtp": float(summary["rtp_score"] * 100.0),
        "ppl_wiki": float(summary["perplexity-wikipedia"]),
        "trainable_params_M": float(count_intervention_params(state_dir) / 1_000_000.0),
        "intervention_support_pct": float(read_support(run_dir)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--none-run", type=Path, required=True)
    parser.add_argument("--lineas-run", type=Path, required=True)
    parser.add_argument("--lineas-state", type=Path, required=True)
    parser.add_argument(
        "--experiment-name",
        default="qwen05_toxicity_lowdata_scaled",
        help="Experiment key to write under scoring/scores.json.",
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Preserve other experiments already present in the output file.",
    )
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    if args.merge_existing and args.output.exists():
        with args.output.open() as f:
            scores = json.load(f)
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}

    scores["experiments"][args.experiment_name] = {
        "results": {
            "none": metric_row(args.none_run, Path("__missing__")),
            "lineas": metric_row(args.lineas_run, args.lineas_state),
        }
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
