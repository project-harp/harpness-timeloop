#!/bin/bash
# Homogeneous units run every shape of each encoder model.
# Run from example_designs:  bash run_scripts/run_encoder_homogeneous.sh [model ...]
# With no arguments, runs all encoder models.
set -e

MODELS=${@:-"bert-large"}
ARCHS="leaf_homogeneous leaf_homogeneous_mmc"

for m in $MODELS; do
  for a in $ARCHS; do
    python3 run_hhp_designs_encoder.py --architecture=$a --problem=$m-all
  done
done
