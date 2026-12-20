#!/bin/bash
# Every statistic Harpness produces for one decoder model, on every decoder design.
# Run from example_designs:  bash run_scripts/run_model_all_stats.sh [model]
# Default model: llama31-8b. Model names as in layer_shapes/ (e.g. llama31-70b).
#
# Stage 1 runs Timeloop for the model on every decoder unit (this is the slow part;
# skip it with SKIP_TIMELOOP=1 if the runs are already done).
# Stage 2 runs the wrapper four ways: unfused and fused attention, each for the
# leaf/hierarchical designs and for the compound design.
# Stage 3 flattens all wrapper results into CSVs (collect_stats.py).
#
# Results go to results/<model>/:
#   <tag>_<design>.json      everything the wrapper computes for one design
#   <tag>_<design>_ops.csv   per-op cycles, energy, utilization, throttling, DRAM accesses
#   <tag>_summary.csv        speedup, energy, TTFT and ITL vs the homogeneous baseline
#   overview.csv             one row per design and run: cycles, energy, serving
#                            metrics, per-graph finish, per-unit busy cycles
#   energy_breakdown.csv     energy per design, unit and component (MAC, buffers, DRAM,
#                            idle leakage)
#   segments.csv, token_times.csv   schedule of each graph segment, and every token's
#                            finish cycle
set -e

MODEL=${1:-llama31-8b}
TAG=$(echo "$MODEL" | sed 's/-/_/g; s/\./p/g')     # llama31-8b -> llama31_8b
G=hhp_graphs
OUT=results/$MODEL

if [ ! -f "$G/${TAG}_serve_concurrent.yaml" ]; then
  echo "no graph $G/${TAG}_serve_concurrent.yaml for model $MODEL" >&2
  exit 1
fi

# Stage 1. Timeloop.
if [ -z "$SKIP_TIMELOOP" ]; then
  bash run_scripts/run_genai_high.sh "$MODEL"
  bash run_scripts/run_genai_low.sh "$MODEL"
  bash run_scripts/run_genai_homogeneous.sh "$MODEL"
fi

# Stage 2. Wrapper. --idle-leakage also charges leakage for idle unit cycles
# (reported as its own component, so it can be left out when reading the CSVs).
DESIGNS="homogeneous homogeneous_mmc cross-node intra-node cross-depth cross-depth_pim"
for FUSED in "" "--fused"; do
  SUFFIX=${FUSED:+_fused}
  python3 hhp_wrapper.py $G/designs_genai.yaml --design $DESIGNS \
      --graph $G/${TAG}_serve_concurrent.yaml \
      --baseline-graph $G/${TAG}_serve_serial.yaml \
      --baseline homogeneous --workload ${TAG}${SUFFIX} \
      --idle-leakage --out $OUT $FUSED
  if [ -f "$G/${TAG}_serve_compound.yaml" ]; then
    python3 hhp_wrapper.py $G/designs_genai.yaml --design compound \
        --graph $G/${TAG}_serve_compound.yaml \
        --baseline-graph $G/${TAG}_serve_serial.yaml \
        --baseline homogeneous --workload ${TAG}_compound${SUFFIX} \
        --idle-leakage --out $OUT $FUSED
  fi
done

# Stage 3. Flatten everything into CSVs.
python3 collect_stats.py $OUT
echo "All results in $OUT"
