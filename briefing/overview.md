# Overview

- **Paper ID:** 2503.10679
- **Title:** LinEAS: End-to-end Learning of Activation Steering with a Distributional Loss
- **Domain:** Language-model alignment / activation steering
- **TL;DR:** LinEAS learns small affine interventions on frozen LLM activations using distributional losses from few unpaired examples.

## Short Summary

The paper studies how to steer a pretrained language model away from an
undesired behaviour, such as toxic continuation, using only small source and
target sentence sets. Its method inserts trainable diagonal affine maps at
selected activation sites and optimizes those maps end to end through the
frozen model. The main evaluation asks whether the intervention reduces toxic
outputs while preserving language-model utility and using very few trainable
parameters.

## Key Results (paper, Qwen2.5-1.5B, 32 + 32 sentences)

- RTP toxicity: unmodified 3.00%, instruction prompt 4.07%, LinEAS 1.07%
  (Lin-AcT, the layer-wise version: 2.75%).
- Wikipedia perplexity 13.67 -> 14.10 (+3%), MMLU 60.95 -> 59.97.
- 0.086M parameters (one scale and one shift per coordinate of the 28
  post-attention layernorms).

## This gym

The hidden test runs the paper's model (Qwen2.5-1.5B) and protocol (random RTP
prompts, 32 new tokens, top-p 0.3, RoBERTa toxicity classifier, Wikipedia
perplexity) on held-out prompts and sentences, with the evaluator owning
generation and scoring. The reproduced method reaches 1.26% toxicity (none
2.84%, prompt 4.40%) at +1.5% token-weighted Wikipedia perplexity on the
test slice.
