# Harpness

Harpness models heterogeneous and hierarchical processors (HHPs) for LLMs by composing
**unmodified** Timeloop and Accelergy runs. Each operation of a model is mapped by the
Timeloop mapper on the sub-accelerator that executes it; Harpness then schedules the
operations of a whole model (dependencies, overlap of concurrent graphs such as prefill and
decode, attention fusion) and reports latency, energy by unit and memory level, and serving
metrics (TTFT, inter-token latency).

This repository is a fork of
[timeloop-accelergy-exercises](https://github.com/Accelergy-Project/timeloop-accelergy-exercises);
Harpness uses Timeloop v0.4 and Accelergy as released, unmodified.

## Quick start

Everything runs inside the Timeloop/Accelergy Docker image. `docker-compose.yaml` pins the
exact image Harpness was tested on (by digest), so changes to the upstream `latest` tags do
not affect it. From the repository root:

```
docker compose pull                        # first time only: download the pinned image (a few GB)
sh run_docker.sh                           # arm64 (Apple silicon): start the container and open a shell
# x86 (Intel, AMD): first run
#   export HARPNESS_IMAGE=timeloopaccelergy/timeloop-accelergy-pytorch@sha256:4cf9fa1b52a90eee67c6585872fc47e90e83c2ca8e067244e4d1f4ca84e8dce8
# then the two commands above.
```

`run_docker.sh` runs `docker compose up -d` and then `docker compose exec tutorial bash`;
the two commands can also be run by hand.

**Harpness has been tested only on arm64 (Apple silicon).** The x86 image is the upstream
build pinned on the same date; it has not been tested with Harpness.

**Harpness is command-line only.** Run every command from a shell inside the container
(`run_docker.sh` opens one); it has not been tested through Jupyter notebooks.

Then, inside the container:

```
cd /home/workspace/example_designs
bash example_hhp_script.sh        # one data point: BERT-large, homogeneous vs cross-node
```

A full decoder workload takes two stages:

```
# 1. Timeloop runs: prefill shapes on high-reuse units, decode shapes on low-reuse units,
#    all shapes on the homogeneous unit
bash run_scripts/run_genai_high.sh llama31-8b
bash run_scripts/run_genai_low.sh llama31-8b
bash run_scripts/run_genai_homogeneous.sh llama31-8b

# 2. Compose the runs into model-level results
python3 hhp_wrapper.py hhp_graphs/designs_genai.yaml --all \
    --graph hhp_graphs/llama31_8b_serve_concurrent.yaml \
    --baseline-graph hhp_graphs/llama31_8b_serve_serial.yaml \
    --baseline homogeneous --workload llama31_8b --out results --fused
```

The wrapper prints a speedup and energy table and writes `results/<workload>_summary.csv`
plus per-design JSON files (energy by component, serving metrics, per-op cycles).

**Every statistic for one model, in one command:**

```
bash run_scripts/run_model_all_stats.sh llama31-8b     # any decoder model in layer_shapes/
```

This runs the model on every decoder unit, runs the wrapper on every decoder design (unfused
and with `--fused`, with `--idle-leakage`; the compound design on its own graph), and writes
CSV tables to `results/<model>/` with `collect_stats.py`:

| File | Contents |
|---|---|
| `overview.csv` | Per design: cycles, energy, TTFT, ITL (mean, max), tokens, per-graph finish, per-unit busy cycles |
| `energy_breakdown.csv` | Energy per design, unit and component (MAC, each buffer, DRAM, idle leakage) |
| `*_ops.csv` | Per op: cycles, energy, utilization, bandwidth throttling, DRAM accesses |
| `*_summary.csv` | Speedup, energy, TTFT and ITL relative to the homogeneous baseline |
| `segments.csv`, `token_times.csv` | Start and end of each prefill and decode segment; finish cycle of every token |

The Timeloop stage takes the longest; if those runs are already done, skip it with
`SKIP_TIMELOOP=1 bash run_scripts/run_model_all_stats.sh llama31-8b`.

**Plots.** `hhp_plots.py` draws figures (PDF and PNG) from any folder of wrapper results
written with `--baseline` and `--out`:

```
python3 hhp_plots.py --results results/llama31-8b --out results/llama31-8b/figures
```

| Figure | Shows |
|---|---|
| `main_figure` | Latency, energy by memory level and unit, and EDP per design, relative to homogeneous |
| `speedup_heatmap`, `energy_heatmap` | Workloads x designs, speedup and energy relative to homogeneous |
| `ttft_heatmap`, `itl_max_heatmap` | Time to first token and worst inter-token stall relative to homogeneous |
| `speedup_bars` | Speedup per design, one group per workload |
| `energy_breakdown` | Energy by memory level and unit, one panel per workload |
| `summary.csv` | The numbers behind the figures |

Put results of several models in one folder (same `--out`) to get one group or heatmap row
per model. Figures for chunked prefill (`<model>_8k`, `<model>_8k_chunked`) and bandwidth
splits (`_split*`) are drawn when those results are present; others are skipped.

## Examples

Each design's units are listed in `hhp_graphs/designs_genai.yaml`. High-reuse units run the
`<model>-prefill` shapes, low-reuse units the `<model>-decode` shapes, homogeneous units
`<model>-all`. Run Timeloop for a design's units first, then the wrapper.

**Llama-3.1-8B latency and energy on one design (cross-depth):**

```
python3 run_hhp_designs_genai.py --architecture=hierarchical_cross-depth_high --problem=llama31-8b-prefill
python3 run_hhp_designs_genai.py --architecture=hierarchical_cross-depth_low  --problem=llama31-8b-decode
python3 hhp_wrapper.py hhp_graphs/designs_genai.yaml --design cross-depth \
    --graph hhp_graphs/llama31_8b_serve_concurrent.yaml --workload llama31_8b --out results
```

Prints total cycles, energy, TTFT and inter-token latency (in cycles) and per-op details.

**A group of designs against the homogeneous baseline:**

```
python3 run_hhp_designs_genai.py --architecture=leaf_homogeneous     --problem=llama31-8b-all
python3 run_hhp_designs_genai.py --architecture=leaf_cross-node_high --problem=llama31-8b-prefill
python3 run_hhp_designs_genai.py --architecture=leaf_cross-node_low  --problem=llama31-8b-decode
# (plus the cross-depth runs above)
python3 hhp_wrapper.py hhp_graphs/designs_genai.yaml --design cross-node cross-depth \
    --graph hhp_graphs/llama31_8b_serve_concurrent.yaml \
    --baseline homogeneous --baseline-graph hhp_graphs/llama31_8b_serve_serial.yaml \
    --workload llama31_8b --out results
```

Adds a table of speedup, energy, TTFT and ITL relative to the baseline
(`results/llama31_8b_summary.csv`).

**Compound design** (three units, its own graph):

```
python3 run_hhp_designs_genai.py --architecture=compound_gemm_high --problem=llama31-8b-prefill
python3 run_hhp_designs_genai.py --architecture=compound_attn_high --problem=llama31-8b-prefill
python3 run_hhp_designs_genai.py --architecture=hierarchical_cross-depth_low --problem=llama31-8b-decode
python3 hhp_wrapper.py hhp_graphs/designs_genai.yaml --design compound \
    --graph hhp_graphs/llama31_8b_serve_compound.yaml --workload llama31_8b_compound --out results
```

**Variations:** add `--fused` for fused attention (use a distinct `--workload`, e.g.
`llama31_8b_fused`), `--idle-leakage` to charge leakage while a unit is idle; swap
`llama31-8b`/`llama31_8b` for another model (e.g. `mistral-7b`/`mistral_7b`).

**Changing parameters: a cross-depth design with a bigger, faster low-reuse unit.**
Copy the unit, edit its `arch.yaml`, add a design entry, run:

```
cd hhp_units_genai
cp -R hierarchical_cross-depth_low my_cd_low && rm -rf my_cd_low/outputs
# DRAM bandwidth share (four lines): 1536 -> 2048
sed -i 's/_bandwidth: 1536/_bandwidth: 2048/' my_cd_low/arch.yaml
# PE array 64 x 128 -> 128 x 128 (array size and its spatial pin together)
sed -i 's/meshX: 64/meshX: 128/; s/C=64/C=128/' my_cd_low/arch.yaml
# L2 size: edit `depth:` under L2 the same way
cd ..
```

Add to `hhp_graphs/designs_genai.yaml` under `designs:`

```
  my-cross-depth:
    units: {high: hierarchical_cross-depth_high, low: my_cd_low}
```

then run the new unit and compare:

```
python3 run_hhp_designs_genai.py --architecture=my_cd_low --problem=llama31-8b-decode
python3 hhp_wrapper.py hhp_graphs/designs_genai.yaml --design cross-depth my-cross-depth \
    --graph hhp_graphs/llama31_8b_serve_concurrent.yaml \
    --baseline homogeneous --baseline-graph hhp_graphs/llama31_8b_serve_serial.yaml \
    --workload llama31_8b --out results
```

(The cross-depth and homogeneous runs from the examples above are reused.) The same
pattern works for any attribute in a unit's `arch.yaml`: buffer `depth`, `n_banks`, RF size,
`meshX`/`meshY` with the matching `factors_only` pins, and the four DRAM bandwidth lines.

**One shape on one unit** (plain Timeloop output in `<unit>/outputs/<shape>/`):

```
python3 run_hhp_designs_genai.py --architecture=leaf_cross-node_low --problem=llama31-8b-decode/L8_Q_d.yaml
```

## Layout

| Path | Contents |
|---|---|
| `hhp_units_encoder/`, `hhp_units_genai/` | One folder per sub-accelerator unit (`arch.yaml`: memories, array, bandwidth share, spatial mapping constraints). Timeloop results land in `<unit>/outputs/<shape>/`. |
| `layer_shapes/<model>-{prefill,decode,all}/` | Timeloop problem files, one per operation shape. |
| `hhp_graphs/designs_*.yaml` | Configurations: which units form each design (e.g. `cross-depth: {high: ..., low: ...}`). |
| `hhp_graphs/<model>_serve_*.yaml` | Workload graphs: layers of operations with dependencies and unit assignment, composed into a model. |
| `hhp_wrapper.py` | The composition step (never runs Timeloop itself). |
| `run_hhp_designs_*.py`, `run_scripts/` | Run the Timeloop mapper for a set of shapes on a set of units; `run_scripts/run_model_all_stats.sh` runs everything for one model. |
| `collect_stats.py` | Flattens the wrapper's JSON results in a folder into CSV tables. |
| `hhp_plots.py` | Figures from a folder of wrapper results. |

See `hhp_graphs/README.md` for the graph format (ops, `deps`, `count`, `segments`, `tag`, `step`).

## Defining a configuration

A configuration is a set of units in `designs_*.yaml`. A unit is a Timeloop architecture:

- **Position in the hierarchy:** where the PE array sits (below L1 for leaf-only units, below
  L2/LLB for hierarchical cross-depth units, behind DRAM for PIM).
- **Resources:** array size (PEs), buffer sizes, and the unit's share of DRAM bandwidth.
- **Spatial mapping constraints:** which problem dimensions are spread across the array
  (exact pins keep the mapper from settling on partially filled arrays).

To change the bandwidth split, PE split or buffer split, copy the units of a design, change
the bandwidth, array or buffer attributes in their `arch.yaml`, and add a new design entry
pointing to the copies. Homogeneous baselines use one unit for everything
(`unit_map: {low: high}`, `monolithic: true`).

## Modeling assumptions

- DRAM bandwidth is statically partitioned between units; each unit's `arch.yaml` holds its share.
- DRAM is an aggregate bandwidth limit (no bank-level timing or refresh).
- Energy is the dynamic energy reported by Timeloop and Accelergy.
- `--fused` removes the DRAM round-trips of attention intermediates (scores, softmax).
- Hand-off between units is free; layers do not overlap; placement is fixed per op in the graph.

## Citation and questions

If you use Harpness, please cite our paper and the Timeloop and Accelergy papers listed in the
top-level `README.md`:

```BibTeX
@misc{harpness,
  author       = {Garg, Raveesh and Pellauer, Michael and Krishna, Tushar},
  title        = {Characterizing the Design Space of Heterogeneous and Hierarchical Processors for {LLMs}},
  year         = {2026},
  howpublished = {arXiv preprint},
}
```

For questions or problems, open a GitHub issue.
