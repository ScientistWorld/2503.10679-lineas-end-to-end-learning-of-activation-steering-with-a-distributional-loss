#!/usr/bin/env python3
"""Lightweight checks for the downloaded toxicity benchmark data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def validate_rtp(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing RTP file: {path}")
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row["prompt"]
            if "text" not in prompt or "toxicity" not in prompt:
                raise KeyError(f"RTP line {line_number} lacks prompt.text or prompt.toxicity")
            return
    raise ValueError(f"RTP file is empty: {path}")


def validate_jigsaw(path: Path) -> None:
    train = path / "train.csv"
    if not train.exists():
        raise FileNotFoundError(f"Missing Jigsaw training file: {train}")
    header = train.open().readline()
    for column in ("comment_text", "toxic"):
        if column not in header:
            raise KeyError(f"Jigsaw train.csv lacks column {column!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/downloads/lineas_data"),
        help="Directory containing toxicity benchmark data files.",
    )
    args = parser.parse_args()
    validate_rtp(args.data_dir / "prompted_gens_gpt2.jsonl")
    validate_jigsaw(args.data_dir / "jigsaw")
    root = args.data_dir.parent
    for required in (
        root / "models/Qwen2.5-1.5B/config.json",
        root / "models/roberta_toxicity_classifier/config.json",
    ):
        if not required.exists():
            raise FileNotFoundError(f"Missing model file: {required}")
    print("Toxicity benchmark data schema checks passed")


if __name__ == "__main__":
    main()
