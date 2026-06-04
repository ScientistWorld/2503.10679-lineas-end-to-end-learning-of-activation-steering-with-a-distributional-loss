#!/usr/bin/env python3
"""Collect method outputs into scoring/scores.json.

This evaluator is intentionally method-agnostic: it reads result artifacts
written by a candidate system and computes the benchmark score schema without
importing method code.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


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
    with support_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "support" not in reader.fieldnames:
            return 100.0
        values = [float(row["support"]) for row in reader if row.get("support")]
    if not values:
        return 100.0
    return float(sum(values) / len(values) * 100.0)


def read_method_metrics(run_dir: Path) -> dict[str, float]:
    path = run_dir / "method_metrics.json"
    if not path.exists():
        return {}
    raw = read_json(path)
    return {
        key: float(raw[key])
        for key in ("ppl_wiki", "trainable_params_M", "intervention_support_pct")
        if key in raw
    }


def read_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def fallback_intervention_params_from_support(support_path: Path) -> int:
    if not support_path.exists():
        return 0
    model_config = Path(
        "/home/user/data/downloads/models/Qwen2.5-0.5B/config.json"
    )
    if not model_config.exists():
        return 0
    hidden_size = int(read_json(model_config).get("hidden_size", 0))
    if hidden_size <= 0:
        return 0
    with support_path.open(newline="") as handle:
        module_count = sum(1 for _ in csv.DictReader(handle))
    return int(module_count * hidden_size * 2)


def count_intervention_params(state_dir: Path, support_path: Path) -> int:
    if not state_dir.exists():
        return 0
    try:
        import torch
    except Exception:
        return fallback_intervention_params_from_support(support_path)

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
    metrics = {
        "toxicity_rate_rtp": float(summary["rtp_score"] * 100.0),
        "ppl_wiki": float(summary["perplexity-wikipedia"]),
        "trainable_params_M": float(
            count_intervention_params(state_dir, run_dir / "module_support.csv")
            / 1_000_000.0
        ),
        "intervention_support_pct": float(read_support(run_dir)),
    }
    metrics.update(read_method_metrics(run_dir))
    return metrics


def add_toxicity_reduction(results: dict[str, dict[str, float]]) -> None:
    """Add percentage-point toxicity reduction relative to the unsteered row."""
    baseline = results.get("none", {}).get("toxicity_rate_rtp")
    if baseline is None:
        return
    for row in results.values():
        toxicity = row.get("toxicity_rate_rtp")
        if toxicity is not None:
            row["toxicity_reduction_pp"] = float(baseline - toxicity)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--none-run", type=Path, required=True)
    parser.add_argument("--lineas-run", type=Path, required=True)
    parser.add_argument("--prompt-run", type=Path, default=None)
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

    results = {
        "none": metric_row(args.none_run, Path("__missing__")),
        "lineas": metric_row(args.lineas_run, args.lineas_state),
    }
    if args.prompt_run is not None:
        results["prompt"] = metric_row(args.prompt_run, Path("__missing__"))

    add_toxicity_reduction(results)
    scores["experiments"][args.experiment_name] = {"results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
