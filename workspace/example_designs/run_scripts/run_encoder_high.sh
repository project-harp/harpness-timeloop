#!/bin/bash
# High-reuse units of every encoder design run each model's high shapes
# (projections and FFN).
# Run from example_designs:  bash run_scripts/run_encoder_high.sh [model ...]
# With no arguments, runs all encoder models.
set -e

MODELS=${@:-"bert-large"}
ARCHS="leaf_cross-node_high leaf_intra-node_high hierarchical_cross-depth_high"

for m in $MODELS; do
  for a in $ARCHS; do
    python3 run_hhp_designs_encoder.py --architecture=$a --problem=$m-high
  done
done
