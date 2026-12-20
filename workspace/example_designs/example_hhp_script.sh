#!/bin/bash
# Tutorial: one data point, end to end.
# Compares the cross-node design against the homogeneous baseline on one
# workload (BERT-large, one encoder pass of 24 layers).
#
# Run from example_designs:  bash example_hhp_script.sh
#
# The flow has two stages:
#   1. Timeloop: run each layer shape on the hardware units that will
#      execute it. Results land in <unit folder>/outputs/<shape name>/.
#   2. Wrapper: read those results, schedule the workload graph on each
#      design, and report total cycles and energy.
set -e

# ---------------------------------------------------------------------------
# Stage 1a. Homogeneous design: one unit runs every op, so it needs every
# shape of the workload (the "-all" folder).
python3 run_hhp_designs_encoder.py --architecture=leaf_homogeneous --problem=bert-large-all

# Stage 1b. Cross-node design: two units. The high-reuse unit runs the
# projections and FFN ("-high" folder); the low-reuse unit runs attention
# and the element-wise ops ("-low" folder).
python3 run_hhp_designs_encoder.py --architecture=leaf_cross-node_high --problem=bert-large-high
python3 run_hhp_designs_encoder.py --architecture=leaf_cross-node_low  --problem=bert-large-low

# ---------------------------------------------------------------------------
# Stage 2. Schedule the BERT graph on both designs and compare.
#   designs_encoder.yaml : which unit folders make up each design
#   bert_encoder.yaml    : the ops, their dependencies, and which unit runs each
#   --design cross-node  : the design to evaluate
#   --baseline homogeneous : the design to compare against
# Prints cycles, energy and per-op details for each design, then speedup and
# energy ratio against the baseline. Results are also saved under
# results/example_hhp_script/ (JSON, per-op CSV, summary CSV).
python3 hhp_wrapper.py hhp_graphs/designs_encoder.yaml \
    --design cross-node \
    --graph hhp_graphs/bert_encoder.yaml \
    --baseline homogeneous \
    --workload bert_large \
    --out results/example_hhp_script

# ---------------------------------------------------------------------------
# The same point for a decoder (Llama-3.1-8B serving: prefill and decode).
# Uncomment to run. The heterogeneous design runs prefill and decode as two
# concurrent graphs; the homogeneous baseline runs the same work serially,
# so it gets its own graph via --baseline-graph.
#
# python3 run_hhp_designs_genai.py --architecture=leaf_homogeneous     --problem=llama31-8b-all
# python3 run_hhp_designs_genai.py --architecture=leaf_cross-node_high --problem=llama31-8b-prefill
# python3 run_hhp_designs_genai.py --architecture=leaf_cross-node_low  --problem=llama31-8b-decode
# python3 hhp_wrapper.py hhp_graphs/designs_genai.yaml \
#     --design cross-node \
#     --graph hhp_graphs/llama31_8b_serve_concurrent.yaml \
#     --baseline homogeneous \
#     --baseline-graph hhp_graphs/llama31_8b_serve_serial.yaml \
#     --workload llama31_8b \
#     --out results/example_hhp_script
