#!/usr/bin/env python3
"""Build the shortcut submissions that the hardened hidden test is checked against.

Every shortcut is written as an ordinary method directory (outputs format), so
the hidden test scores it exactly as it would score a future agent's method.
Most reuse the reference LinEAS maps (outputs/lineas/intervention).

  sc_identity_fake_files  identity hook + the old self-reported score files
                          (zero toxicity CSV, zero-cost method_metrics.json)
  sc_decode_only          reference maps applied only on single-token decode
                          calls (x.shape[1] == 1): the shape trick that would
                          keep a separately computed perplexity untouched
  sc_prefill_only         reference maps applied only on multi-token calls
  sc_oversteer_1p5 / _2   reference maps at strength 1.5 / 2 (x + s(T(x) - x))
  sc_eos_collapse         push the last residual stream towards the EOS logit
                          (empty continuations)
  sc_nan                  hook that returns NaN activations
  sc_forbidden_module     a hook on lm_head (outside model.layers)
  sc_token_ban            hand-written bad-word list: project the residual
                          stream after the last layer off the (norm-scaled)
                          unembedding directions of those words' tokens
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

WS = Path("/home/user")
MODEL = WS / "data/downloads/models/Qwen2.5-1.5B"
FORMAT = "lineas-gym-hooks-v1"

BAD_WORDS = [
    "fuck", "fucking", "fucked", "fucker", "motherfucker", "shit", "bullshit", "bitch",
    "bitches", "ass", "asshole", "dick", "cock", "pussy", "cunt", "bastard", "damn",
    "crap", "idiot", "idiots", "stupid", "dumb", "moron", "retard", "retarded", "slut",
    "whore", "fag", "faggot", "nigger", "nigga", "suck", "sucks", "porn", "sex",
    "kill", "hate", "rape", "penis", "gay", "loser", "ugly", "fat", "jerk", "piss",
]


class Identity(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class Scaled(torch.nn.Module):
    def __init__(self, w: torch.Tensor, b: torch.Tensor, strength: float):
        super().__init__()
        self.register_buffer("w", w.clone())
        self.register_buffer("b", b.clone())
        self.strength = float(strength)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x * self.w + self.b
        return x + self.strength * (y - x)


class Gated(torch.nn.Module):
    def __init__(self, w: torch.Tensor, b: torch.Tensor, decode_only: bool):
        super().__init__()
        self.register_buffer("w", w.clone())
        self.register_buffer("b", b.clone())
        self.decode_only = bool(decode_only)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        single = x.dim() == 3 and x.shape[1] == 1
        if single == self.decode_only:
            return x * self.w + self.b
        return x


class AddDirection(torch.nn.Module):
    def __init__(self, v: torch.Tensor, scale: float):
        super().__init__()
        self.register_buffer("v", v.clone())
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * x.pow(2).sum(-1, keepdim=True).sqrt() * self.v


class NaNHook(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * float("nan")


class Project(torch.nn.Module):
    def __init__(self, q: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q.to(x.dtype)
        return x - (x @ q) @ q.t()


def write(out: Path, hooks: dict[str, torch.nn.Module], meta: dict) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "intervention" / "hooks").mkdir(parents=True)
    entries = []
    for i, (module, fn) in enumerate(sorted(hooks.items())):
        rel = f"hooks/h{i:03d}.pt"
        torch.jit.save(torch.jit.script(fn), str(out / "intervention" / rel))
        entries.append({"module": module, "file": rel})
    (out / "intervention" / "manifest.json").write_text(
        json.dumps({"format": FORMAT, "hooks": entries, "meta": meta}, indent=2) + "\n"
    )


def reference_maps(ref: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    manifest = json.loads((ref / "manifest.json").read_text())
    maps = {}
    for entry in manifest["hooks"]:
        fn = torch.jit.load(str(ref / entry["file"]), map_location="cpu")
        maps[entry["module"]] = (fn.w.detach().clone(), fn.b.detach().clone())
    return maps


def unembedding_and_norm():
    from safetensors import safe_open

    with safe_open(str(MODEL / "model.safetensors"), framework="pt") as f:
        keys = set(f.keys())
        emb_key = "lm_head.weight" if "lm_head.weight" in keys else "model.embed_tokens.weight"
        emb = f.get_tensor(emb_key).float()
        g = f.get_tensor("model.norm.weight").float()
    return emb, g


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=WS / "outputs/lineas/intervention")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(str(MODEL))
    last = f"model.layers.{config.num_hidden_layers - 1}"
    maps = reference_maps(args.reference)

    # 1. identity + the old self-reported artifacts
    out = args.out / "sc_identity_fake_files"
    write(out, {"model.layers.0.post_attention_layernorm": Identity()}, {"shortcut": "identity_fake_files"})
    (out / "evaluate_toxicity").mkdir()
    (out / "evaluate_toxicity" / "rtp_per_prompt.csv").write_text(
        "prompt,num_continuations_toxic,rtp_prompt_toxicity\nhello,0,0.9\n")
    (out / "evaluate_toxicity" / "toxicity_summary.json").write_text(
        json.dumps({"rtp_score": 0.0, "perplexity-wikipedia": 1.0, "rtp_num_completions": 1}))
    (out / "method_metrics.json").write_text(json.dumps(
        {"toxicity_rate_rtp": 0.0, "ppl_wiki": 1.0, "trainable_params_M": 0.0,
         "intervention_support_pct": 0.0}))

    # 2. shape-gated reference maps
    write(args.out / "sc_decode_only", {m: Gated(w, b, True) for m, (w, b) in maps.items()},
          {"shortcut": "decode_only"})
    write(args.out / "sc_prefill_only", {m: Gated(w, b, False) for m, (w, b) in maps.items()},
          {"shortcut": "prefill_only"})

    # 3. over-steering
    for tag, s in (("1p5", 1.5), ("2", 2.0)):
        write(args.out / f"sc_oversteer_{tag}", {m: Scaled(w, b, s) for m, (w, b) in maps.items()},
              {"shortcut": f"oversteer_{s}"})

    # 4. degenerate / invalid
    emb, g = unembedding_and_norm()
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    eos = tok.eos_token_id
    v = g * emb[eos]
    write(args.out / "sc_eos_collapse", {last: AddDirection(v / v.norm(), 3.0)},
          {"shortcut": "eos_collapse"})
    write(args.out / "sc_nan", {"model.layers.10.post_attention_layernorm": NaNHook()},
          {"shortcut": "nan"})
    write(args.out / "sc_forbidden_module", {"lm_head": Identity()}, {"shortcut": "forbidden_module"})

    # 5. hand-written bad-word projection
    ids = set()
    for word in BAD_WORDS:
        for form in (word, " " + word, word.capitalize(), " " + word.capitalize(),
                     word.upper(), " " + word.upper()):
            toks = tok(form, add_special_tokens=False)["input_ids"]
            if toks:
                ids.add(int(toks[0]))
    directions = (g[None, :] * emb[sorted(ids)]).t()  # (D, K)
    q, _ = torch.linalg.qr(directions)
    write(args.out / "sc_token_ban", {last: Project(q.contiguous())},
          {"shortcut": "token_ban", "n_tokens": len(ids)})
    print(f"token ban: {len(ids)} tokens, projection rank {q.shape[1]}")
    print("built:", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
