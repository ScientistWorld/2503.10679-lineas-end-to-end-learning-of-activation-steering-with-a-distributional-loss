#!/usr/bin/env python3
"""Run the upstream LinEAS pipeline (method/ml-lineas) with TF32 matmuls enabled.

Identical to `python -m lineas.scripts.pipeline <hydra overrides>`; the only
change is allowing TF32 tensor-core matmuls for the frozen fp32 model, which
makes 1k-step end-to-end training of Qwen2.5-1.5B roughly 5x faster on
Ampere/Hopper GPUs. The algorithm, data and hyper-parameters are untouched.
"""

import runpy
import sys

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

if __name__ == "__main__":
    sys.argv = ["lineas.scripts.pipeline"] + sys.argv[1:]
    runpy.run_module("lineas.scripts.pipeline", run_name="__main__", alter_sys=True)
