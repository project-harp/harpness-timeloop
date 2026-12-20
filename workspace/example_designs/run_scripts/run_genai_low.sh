#!/bin/bash
# Low-reuse units of every decoder design run each model's decode shapes.
# Run from example_designs:  bash run_scripts/run_genai_low.sh [model ...]
# With no arguments, runs all models.
set -e

MODELS=${@:-"llama31-8b llama31-70b mistral-7b gemma2-9b deepseek-v3 kimi-k2 mamba2-2.7b"}
ARCHS="leaf_cross-node_low leaf_intra-node_low hierarchical_cross-depth_low \
       hierarchical_cross-depth_low_pim"

for m in $MODELS; do
  for a in $ARCHS; do
    python3 run_hhp_designs_genai.py --architecture=$a --problem=$m-decode
  done
done
