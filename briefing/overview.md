# Overview

- **Paper ID:** 2503.10679
- **Title:** LinEAS: End-to-end Learning of Activation Steering with a Distributional Loss
- **Domain:** Language-model alignment / activation steering
- **TL;DR:** LinEAS learns small affine interventions on frozen LLM activations using distributional losses from few unpaired examples.

## Short Summary

The paper studies how to steer a pretrained language model away from an
undesired behavior, such as toxic continuation, using only small source and
target prompt sets. Its method inserts trainable diagonal affine maps at
selected activation sites and optimizes those maps end to end through the
frozen model. The main evaluation asks whether the intervention reduces toxic
outputs while preserving language-model utility and using very few trainable
parameters.

## Key Results

- On the Qwen2.5-1.5B toxicity setting, the paper reports lower RTP and TET
  toxicity rates for LinEAS than the unsteered model.
- The reported perplexity and MMLU changes are small, supporting the claim that
  the intervention does not simply damage the base model.
- The intervention has a tiny parameter footprint compared with the frozen LLM.
