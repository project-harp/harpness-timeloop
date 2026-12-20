#!/bin/bash
# Low-reuse units of every encoder design run each model's low shapes
# (attention and element-wise ops).
# Run from example_designs:  bash run_scripts/run_encoder_low.sh [model ...]
# With no arguments, runs all encoder models.
set -e

MODELS=${@:-"bert-large"}
ARCHS="leaf_cross-node_low leaf_intra-node_low hierarchical_cross-depth_low"

for m in $MODELS; do
  for a in $ARCHS; do
    python3 run_hhp_designs_encoder.py --architecture=$a --problem=$m-low
  done
done
