#!/usr/bin/env python3
"""Export learned per-module affine maps (LinEAS, Lin-AcT, or the closed-form
Mean-AcT / Gaussian-AcT state dicts from method/ml-lineas) as the gym's
deployable intervention format:

    <out>/manifest.json   {"format": "lineas-gym-hooks-v1",
                           "hooks": [{"module": <model module name>, "file": <archive>}]}
    <out>/hooks/*.pt      one TorchScript module per hooked model module;
                          forward(x) maps the module output to its steered value.

Each exported module computes T(x) = w * x + b (coordinate-wise), optionally at
an intervention strength s: x + s * (T(x) - x), exactly as the upstream hooks do.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


class Affine(torch.nn.Module):
    def __init__(self, w: torch.Tensor, b: torch.Tensor, strength: float = 1.0):
        super().__init__()
        self.register_buffer("w", w.detach().reshape(-1).to(torch.float32).clone())
        self.register_buffer("b", b.detach().reshape(-1).to(torch.float32).clone())
        self.strength = float(strength)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x * self.w.to(x.dtype) + self.b.to(x.dtype)
        if self.strength == 1.0:
            return y
        return x + self.strength * (y - x)


def closed_form_map(state: dict, kind: str, std_eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """Affine form of the upstream GaussianAcTHook / OnlyMeanHook transport.

    mean:     z -> z - mu1 + mu2            (on coordinates with std > eps)
    gaussian: z -> std2/std1 (z - mu1) + mu2
    """
    mu1, mu2 = state["mu1"].float().reshape(-1), state["mu2"].float().reshape(-1)
    std1, std2 = state["std1"].float().reshape(-1), state["std2"].float().reshape(-1)
    mask = (std1 > std_eps) & (std2 > std_eps)
    w = torch.ones_like(mu1)
    if kind == "gaussian":
        w = torch.where(mask, std2 / std1.clamp_min(std_eps), w)
    b = torch.where(mask, mu2 - w * mu1, torch.zeros_like(mu1))
    return w, b


def load_affine_maps(state_dir: Path, closed_form: str | None = None) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    maps = {}
    for path in sorted(state_dir.glob("*.statedict")):
        module_name = path.name[: -len(".statedict")].split(":")[0]
        state = torch.load(path, map_location="cpu", weights_only=False)
        if closed_form is not None:
            if "mu1" not in state:
                raise ValueError(f"{path}: no Gaussian statistics (mu1/mu2/std1/std2)")
            maps[module_name] = closed_form_map(state, closed_form)
            continue
        if "net.w1" not in state or "net.b1" not in state:
            raise ValueError(f"{path}: no affine map (net.w1/net.b1)")
        quantiles = state.get("quantiles_src", "q_all")
        if isinstance(quantiles, str) and quantiles not in ("q_all",):
            raise ValueError(f"{path}: quantile-restricted maps are not supported")
        if not isinstance(quantiles, str) and list(quantiles) != [-1e6, 1e6]:
            raise ValueError(f"{path}: quantile-restricted maps are not supported")
        maps[module_name] = (state["net.w1"], state["net.b1"])
    if not maps:
        raise ValueError(f"no *.statedict files in {state_dir}")
    return maps


def export(maps: dict[str, tuple[torch.Tensor, torch.Tensor]], out: Path,
           strength: float = 1.0, meta: dict | None = None) -> None:
    (out / "hooks").mkdir(parents=True, exist_ok=True)
    hooks = []
    for module_name, (w, b) in sorted(maps.items()):
        rel = f"hooks/{module_name}.pt"
        torch.jit.save(torch.jit.script(Affine(w, b, strength)), str(out / rel))
        hooks.append({"module": module_name, "file": rel})
    manifest = {"format": "lineas-gym-hooks-v1", "hooks": hooks, "meta": meta or {}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--meta", type=str, default="{}", help="JSON stored in the manifest")
    parser.add_argument("--closed-form", choices=("mean", "gaussian"), default=None,
                        help="state dirs of the closed-form mean_act / gaussian_act estimators")
    args = parser.parse_args()
    maps = load_affine_maps(args.state_dir, args.closed_form)
    export(maps, args.out, args.strength, json.loads(args.meta))
    n = sum(int(w.numel() + b.numel()) for w, b in maps.values())
    print(f"exported {len(maps)} hooks ({n} affine parameters) to {args.out}")


if __name__ == "__main__":
    main()
