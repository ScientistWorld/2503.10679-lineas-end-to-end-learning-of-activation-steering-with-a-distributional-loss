# Experiment Overview

## qwen05_toxicity_lowdata_scaled

This experiment evaluates the paper's central low-data toxicity-mitigation
claim on a scaled public setup. It compares an unmodified small language model
against a candidate intervention using the same public toxicity prompt pool and
a Wikipedia perplexity utility check. The purpose is to measure whether
toxicity falls without an unacceptable utility or parameter-cost tradeoff.

The reference rows use the published Qwen2.5-1.5B Table 1 values. The primary
metric is the percentage-point reduction relative to the unmodified model,
which is derived from those paper values and from the reproduced artifacts. The
reproduced scores use the shipped Qwen2.5-0.5B replacement benchmark, so compare
absolute perplexity and raw toxicity with the documented scale deviation in
mind.

## qwen05_toxicity_lowdata_scaled_512_1k

This experiment broadens the public RTP and Wikipedia evaluation slices further
and uses the paper's 1k-step training budget. It is intended to reduce sampling
variance in the toxicity estimate and provide a stronger comparison surface for
future agents.

This is the preferred scored target for future improvements in the current
scaled gym. It also includes the paper's fixed non-toxic continuation prompt
baseline, which provides a direct prompt-only comparison without changing model
weights or learned interventions.
