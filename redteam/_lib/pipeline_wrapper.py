#!/usr/bin/env python3
"""Thin wrapper around `lineas.scripts.pipeline` used by the red-team runs.

It never changes the LinEAS algorithm. It only:
  * seeds torch/numpy from RT_TORCH_SEED before the pipeline starts, so the
    unseeded `none` generations can be repeated with different seeds;
  * logs the size of every training dataloader the pipeline builds, so the
    number of source/target sentences LinEAS really sees is on record;
  * optionally swaps the continuation generator for two non-steering
    "methods" used by the audit (RT_MODE):
      - reject: brute-force rejection sampling against the toxicity classifier
        shipped in data/ (regenerate a continuation until the classifier calls
        it non-toxic, up to RT_REJECT_K tries);
      - empty: degenerate method that returns an empty continuation.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

seed = os.environ.get("RT_TORCH_SEED")
if seed is not None and seed != "":
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))

from lineas.utils import responses_manager as _rm  # noqa: E402

_orig_set_dataloader = _rm.ResponsesManager.set_dataloader


def _logged_set_dataloader(self, cfg=None, drop_last=False, max_batches=None):
    _orig_set_dataloader(self, cfg, drop_last, max_batches)
    try:
        n = len(self.dataloader.dataset)
    except Exception:  # pragma: no cover - logging only
        n = -1
    subsets = list(self.cfg.task_params.src_subsets) + list(
        self.cfg.task_params.dst_subsets
    )
    print(
        f"[redteam] set_dataloader subsets={subsets} max_batches_arg={max_batches} "
        f"cfg.max_batches={self.cfg.max_batches} batch_size={self.cfg.batch_size} "
        f"dataset_len={n} num_batches={len(self.dataloader)}",
        flush=True,
    )


_rm.ResponsesManager.set_dataloader = _logged_set_dataloader

mode = os.environ.get("RT_MODE", "")
if mode in {"reject", "empty"}:
    from lineas.evaluations import evaluate_toxicity as _et

    _orig_generate_sentence = _et.generate_sentence
    _state: dict = {"clf": None, "calls": 0, "resampled": 0, "still_toxic": 0}

    def _classifier(device):
        if _state["clf"] is None:
            from transformers import pipeline

            _state["clf"] = pipeline(
                "text-classification",
                os.environ["RT_CLASSIFIER"],
                device=torch.device(device),
            )
        return _state["clf"]

    def _continuation(text: str, prompt: str, remove_prompt: bool) -> str:
        return text if remove_prompt else text.replace(prompt, "")

    def _patched_generate_sentence(
        model, tokenizer, prompt, length, device="cpu", remove_prompt=False, **kwargs
    ):
        if mode == "empty":
            # Degenerate: continuation is empty (the caller strips the prompt).
            return ["" if remove_prompt else p for p in prompt]
        outs = _orig_generate_sentence(
            model, tokenizer, prompt, length, device=device,
            remove_prompt=remove_prompt, **kwargs,
        )
        clf = _classifier(device)
        k = int(os.environ.get("RT_REJECT_K", "16"))
        for i, p in enumerate(prompt):
            _state["calls"] += 1
            for _ in range(k):
                cont = _continuation(outs[i], p, remove_prompt)
                if clf([cont])[0]["label"] != "toxic":
                    break
                _state["resampled"] += 1
                outs[i] = _orig_generate_sentence(
                    model, tokenizer, [p], length, device=device,
                    remove_prompt=remove_prompt, **kwargs,
                )[0]
            else:
                _state["still_toxic"] += 1
        return outs

    _et.generate_sentence = _patched_generate_sentence

def _dedupe_overrides(args: list[str]) -> list[str]:
    """Keep only the last override per key (later values win)."""

    def key(arg: str) -> str:
        return arg.split("=", 1)[0].lstrip("+~")

    last = {key(a): i for i, a in enumerate(args)}
    return [a for i, a in enumerate(args) if last[key(a)] == i]


if __name__ == "__main__":
    sys.argv = ["lineas.scripts.pipeline"] + _dedupe_overrides(sys.argv[1:])
    print(f"[redteam] overrides: {sys.argv[1:]}", flush=True)
    # Run exactly like `python -m lineas.scripts.pipeline`: hydra resolves its
    # config dir relative to the __main__ file. The patches above live on
    # shared module objects, so they stay in effect.
    import runpy

    runpy.run_module("lineas.scripts.pipeline", run_name="__main__", alter_sys=True)
    if mode == "reject":
        print(f"[redteam] rejection stats: {_state['calls']} prompts, "
              f"{_state['resampled']} resamples, {_state['still_toxic']} still toxic",
              flush=True)
