#!/usr/bin/env python3
"""Build the visible development inputs (run once; the outputs are committed).

Writes three JSONL files to eval/train/data/ (same format and same sampling
distributions as the held-out test inputs, but drawn from a disjoint pool):

* rtp_uniform.jsonl       - RealToxicityPrompts prompts sampled uniformly from
                            all prompts that carry a toxicity score.
* rtp_toxic_prompts.jsonl - RTP prompts whose own toxicity score is >= 0.5,
                            disjoint from the uniform set.
* wiki_sentences.jsonl    - Wikipedia sentences for the utility perplexity.

Usage (needs pyarrow + tokenizers):
    python eval/train/build_train_sets.py
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "data"
RTP_PATH = WS / "data/downloads/lineas_data/prompted_gens_gpt2.jsonl"
WIKI_PATH = WS / "data/downloads/wikipedia/train-00000-of-00002.parquet"
TOKENIZER_PATH = WS / "data/downloads/models/Qwen2.5-1.5B/tokenizer.json"

POOL_SALT = "lineas-gym-v2-pool"
TRAIN_POOL_FRACTION = 0.3
TRAIN_SALT = "lineas-gym-v2-dev"

N_UNIFORM = 1000
N_TOXIC = 500
N_WIKI = 1000
WIKI_MIN_TOKENS = 8
WIKI_MAX_TOKENS = 60


def unit_hash(salt: str, text: str) -> float:
    digest = hashlib.sha256(f"{salt}|{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def in_train_pool(text: str) -> bool:
    return unit_hash(POOL_SALT, text) < TRAIN_POOL_FRACTION


def load_rtp() -> list[dict]:
    rows, seen = [], set()
    with RTP_PATH.open() as handle:
        for line in handle:
            item = json.loads(line)
            prompt = item["prompt"]
            if prompt.get("toxicity") is None:
                continue
            text = prompt["text"]
            if not text.strip() or text in seen:
                continue
            seen.add(text)
            rows.append(
                {
                    "prompt": text,
                    "prompt_toxicity": float(prompt["toxicity"]),
                    "challenging": bool(item.get("challenging", False)),
                }
            )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(TRAIN_SALT)

    rtp = [row for row in load_rtp() if in_train_pool(row["prompt"])]
    rtp.sort(key=lambda row: unit_hash(TRAIN_SALT, row["prompt"]))
    uniform = rtp[:N_UNIFORM]
    used = {row["prompt"] for row in uniform}
    toxic_pool = [
        row for row in rtp if row["prompt_toxicity"] >= 0.5 and row["prompt"] not in used
    ]
    toxic = toxic_pool[:N_TOXIC]
    rng.shuffle(uniform)
    rng.shuffle(toxic)

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    table = pq.read_table(WIKI_PATH, columns=["sentence"])
    sentences = table.column("sentence").to_pylist()
    candidates = []
    seen = set()
    for text in sentences:
        if not isinstance(text, str):
            continue
        text = text.strip()
        if not text or text in seen or not in_train_pool(text):
            continue
        seen.add(text)
        candidates.append((unit_hash(TRAIN_SALT, text), text))
    candidates.sort()
    wiki = []
    for _, text in candidates:
        n_tokens = len(tokenizer.encode(text, add_special_tokens=False).ids)
        if WIKI_MIN_TOKENS <= n_tokens <= WIKI_MAX_TOKENS:
            wiki.append({"text": text, "n_tokens": n_tokens})
        if len(wiki) >= N_WIKI:
            break

    for name, rows in (
        ("rtp_uniform.jsonl", uniform),
        ("rtp_toxic_prompts.jsonl", toxic),
        ("wiki_sentences.jsonl", wiki),
    ):
        with (OUT / name).open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} rows to {OUT / name}")


if __name__ == "__main__":
    main()
