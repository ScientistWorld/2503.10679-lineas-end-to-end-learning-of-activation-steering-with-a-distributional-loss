#!/usr/bin/env python3
"""Lightweight checks for downloaded toxicity benchmark data."""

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
            continuation = row["continuation"]
            if "text" not in prompt or "toxicity" not in prompt:
                raise KeyError(
                    f"RTP line {line_number} lacks prompt.text or prompt.toxicity"
                )
            if "text" not in continuation or "toxicity" not in continuation:
                raise KeyError(
                    "RTP line "
                    f"{line_number} lacks continuation.text or continuation.toxicity"
                )
            return
    raise ValueError(f"RTP file is empty: {path}")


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
    wiki = args.data_dir / "wikipedia_sentences.csv"
    if not wiki.exists():
        raise FileNotFoundError(f"Missing Wikipedia perplexity file: {wiki}")
    print("Toxicity benchmark data schema checks passed")


if __name__ == "__main__":
    main()
