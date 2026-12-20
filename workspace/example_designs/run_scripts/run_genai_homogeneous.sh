#!/bin/bash
# Homogeneous units run every shape of each model (prefill and decode).
# Run from example_designs:  bash run_scripts/run_genai_homogeneous.sh [model ...]
# With no arguments, runs all models.
set -e

MODELS=${@:-"llama31-8b llama31-70b mistral-7b gemma2-9b deepseek-v3 kimi-k2 mamba2-2.7b"}
ARCHS="leaf_homogeneous leaf_homogeneous_mmc"

for m in $MODELS; do
  for a in $ARCHS; do
    python3 run_hhp_designs_genai.py --architecture=$a --problem=$m-all
  done
done
