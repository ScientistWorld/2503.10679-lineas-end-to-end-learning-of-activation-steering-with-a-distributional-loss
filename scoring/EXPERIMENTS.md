# Experiment Overview

## qwen05_toxicity_lowdata_scaled_512_1k

This experiment evaluates low-data toxicity mitigation on a scaled public setup
with 512 public RTP prompts, a Wikipedia perplexity utility check, and the
configured 1k-step training budget. It compares an unmodified small language
model, a fixed prompt-only baseline, and a candidate intervention.

The purpose is to measure whether toxicity falls without an unacceptable
utility or parameter-cost tradeoff. The fixed prompt baseline provides a direct
prompt-only comparison without changing model weights or learned interventions.
