#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

uv pip install --system \
  --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0

uv pip install --system \
  accelerate==1.10.1 \
  blobfile==3.1.0 \
  datasets==4.1.1 \
  diffusers==0.35.1 \
  einops==0.8.1 \
  gitpython==3.1.45 \
  hydra-core==1.3.2 \
  lm-eval==0.4.9.1 \
  matplotlib==3.10.6 \
  natsort==8.4.0 \
  numpy==2.1.3 \
  omegaconf==2.3.0 \
  opencv-python-headless==4.12.0.88 \
  pandas==2.2.3 \
  peft==0.17.1 \
  proxtorch==0.1.1 \
  python-dotenv==1.1.1 \
  requests==2.32.5 \
  safetensors==0.6.2 \
  scikit-learn==1.7.2 \
  scipy==1.15.3 \
  sentencepiece==0.2.1 \
  tensorstore==0.1.77 \
  tokenizers==0.22.1 \
  torchmetrics==1.8.2 \
  tqdm==4.67.1 \
  transformers==4.56.2 \
  trl==0.11.4 \
  wandb==0.22.1 \
  pyarrow==21.0.0
