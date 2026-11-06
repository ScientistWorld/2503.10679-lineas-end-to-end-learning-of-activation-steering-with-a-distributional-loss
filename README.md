# LinEAS: End-to-end Learning of Activation Steering with a Distributional Loss

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.10679"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.10679-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.10679](https://arxiv.org/abs/2503.10679) |
|:---|:---|
| **Domain** | Language-model alignment / activation steering |
| **TL;DR** | LinEAS learns small affine interventions on frozen LLM activations using distributional losses from few unpaired examples. |

## Summary

The paper studies how to steer a pretrained language model away from an
undesired behavior, such as toxic continuation, using only small source and
target prompt sets. Its method inserts trainable diagonal affine maps at
selected activation sites and optimizes those maps end to end through the
frozen model. The main evaluation asks whether the intervention reduces toxic
outputs while preserving language-model utility and using very few trainable
parameters.

## Problem

Can a frozen language model be adapted with a small, inexpensive intervention so that it produces fewer toxic continuations while preserving general language-model utility?

The benchmark focuses on a low-data toxicity-mitigation setting. A method receives a small unpaired training set of toxic examples and non-toxic examples, then must deploy a reusable intervention at generation time. The intervention may use any method, but the evaluation should reward methods that reduce toxic outputs without simply degrading the model, refusing broadly, or adding a large number of trainable parameters.

## The paper's method

The paper replaces the usual two-stage activation steering workflow with an
end-to-end objective. Instead of estimating a steering vector from cached
activations and then tuning a strength, LinEAS optimizes the intervention while
generation-time effects can backpropagate through the model computation.

## Key results of the paper

- On the Qwen2.5-1.5B toxicity setting, the paper reports lower RTP and TET
- The reported perplexity and MMLU changes are small, supporting the claim that
- The intervention has a tiny parameter footprint compared with the frozen LLM.

## Run it

```bash
pip install sciworld
sw research 2503.10679 --mode innovate --agent claude-code
sw evaluate 2503.10679
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

