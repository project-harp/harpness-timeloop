# Workload graphs for the HHP wrapper

How to write a workload graph for `hhp_wrapper.py`, and which workloads are done.

**Run everything from `example_designs`.** Timeloop scripts, the run scripts in `run_scripts/` (`bash run_scripts/<name>.sh`: `run_encoder_*` and `run_genai_*`, each for high, low and homogeneous units) and the wrapper (`python3 hhp_wrapper.py hhp_graphs/...`) all assume it as the working directory.

## How to run

All commands run from `example_designs`.

**Quick start: one data point.** `example_hhp_script.sh` runs BERT-large on the homogeneous and cross-node designs, then compares them. It is commented step by step and includes a commented-out Llama-3.1-8B version.

```
bash example_hhp_script.sh
```

**Full runs.** Two stages.

1. Timeloop runs, per hardware family and unit role. Each script takes optional model names; with none it runs all of them.

   | Script | Runs | On |
   |---|---|---|
   | `run_scripts/run_encoder_high.sh` | `<model>-high` shapes | encoder high units |
   | `run_scripts/run_encoder_low.sh` | `<model>-low` shapes | encoder low units |
   | `run_scripts/run_encoder_homogeneous.sh` | `<model>-all` shapes | encoder homogeneous units |
   | `run_scripts/run_genai_high.sh` | `<model>-prefill` shapes | decoder high units |
   | `run_scripts/run_genai_low.sh` | `<model>-decode` shapes | decoder low units |
   | `run_scripts/run_genai_homogeneous.sh` | `<model>-all` shapes | decoder homogeneous units |

   ```
   bash run_scripts/run_encoder_high.sh                 # bert-large
   bash run_scripts/run_genai_low.sh deepseek-v3        # one decoder model
   ```

   A single shape on a single unit:

   ```
   python3 run_hhp_designs_genai.py --architecture=leaf_cross-node_low --problem=deepseek-v3-decode/DS3_L_d.yaml
   ```

2. Wrapper, per workload. Encoder workloads use one graph for every design:

   ```
   python3 hhp_wrapper.py hhp_graphs/designs_encoder.yaml --all \
       --graph hhp_graphs/bert_encoder.yaml --baseline homogeneous \
       --workload bert_large --out results
   ```

   Decoder workloads use the concurrent serve graph for heterogeneous designs and the serial one for the homogeneous baseline:

   ```
   python3 hhp_wrapper.py hhp_graphs/designs_genai.yaml --all \
       --graph hhp_graphs/llama31_8b_serve_concurrent.yaml \
       --baseline-graph hhp_graphs/llama31_8b_serve_serial.yaml \
       --baseline homogeneous --workload llama31_8b --out results
   ```

   `--all` runs every design in the designs file; `--design A B` runs only those. With `--baseline`, a speedup and energy table is printed and saved as `results/<workload>_summary.csv`.

The `-all` layer-shape folders are copies of `-prefill` plus `-decode` (decoders). After editing a shape, refresh them, e.g. `cp layer_shapes/<model>-prefill/*.yaml layer_shapes/<model>-decode/*.yaml layer_shapes/<model>-all/`.

## What the wrapper does

1. Reads a design config (units, and the graph file it uses).
2. For each op in the graph, finds the Timeloop result of that op on the unit it is assigned to: `<unit outputs dir>/<stats name>/timeloop-mapper.stats.txt`.
3. Schedules the ops: each unit runs one op at a time; an op starts when its dependencies have finished and its unit is free; ops are placed in the order listed.
4. Reports the makespan (performance) and the summed energy, broken down by unit and component.

The wrapper never runs Timeloop and never reads layer shapes. Every op needs a finished Timeloop run on its unit before the wrapper is run.

## Files

- **One graph file per workload and phase**, e.g. `bert_encoder.yaml`, `gemma2_9b_serve_concurrent.yaml`. It holds `layers:` (templates) and `graphs:`.
- **One designs file per hardware family**, e.g. `designs_encoder.yaml`. It lists every design's unit folders; `unit_map: {low: high}` and `monolithic: true` mark the homogeneous baseline. The graph is chosen on the command line:

  ```
  python3 hhp_wrapper.py hhp_graphs/designs_encoder.yaml --all \
      --graph hhp_graphs/bert_encoder.yaml --baseline homogeneous \
      --workload bert_large --out results
  ```

  For serving, add `--baseline-graph <serve_serial file>`: monolithic designs run that graph, the others run `--graph` (the concurrent file).
- **Hardware families:** BERT designs in `hhp_units_encoder` (`designs_encoder.yaml`, run with `run_hhp_designs_encoder.py`); every decoder workload shares the designs in `hhp_units_genai` (`designs_genai.yaml`, run with `run_hhp_designs_genai.py`). Layer-shape files for decoder workloads carry a model prefix (`L8_`, `L70_`, ...) because their outputs share arch folders.
- **Outputs per workload:** if a family's unit folders hold results for several workloads, set `outputs: outputs/{workload}` in its designs file; `--workload` fills it in. Otherwise `outputs: outputs`.
- **Results:** with `--baseline` and `--out`, one `<workload>_summary.csv` (speedup and energy ratio per design), plus per-design JSON and op CSVs.
- Paths in a designs file are relative to it. The older one-config-per-design form still works.

## Writing a layer

```yaml
layers:
  decoder:
    ops:
      - {name: Q,    deps: [],           unit: high, stats: q_proj}
      - {name: QK,   deps: [Q, K],       unit: low,  stats: qk, count: 32}
```

- **`name`**: unique within the layer; used in `deps`.
- **`deps`**: ops in the same layer that must finish first. Empty means the op starts when the previous layer has finished.
- **`unit`**: `high` or `low`, set by hand. Leaving it out makes the wrapper choose by `allocation.threshold`, which needs runs on both units.
- **`stats`**: the Timeloop output folder name. Ops with the same shape share one run by sharing a name (e.g. K and V both `kv_proj`; FC1a and FC1b both `fc1`).
- **`count`**: how many times that Timeloop problem runs for this op. For attention ops, the number of heads if each problem is one head; the number of KV groups if one problem covers a group; the number of active experts for MoE expert ops.
- **Order**: list ops in dependency order.

## Op structure per model family

- **Attention:** Q, K, V projections; QK^T; softmax; AttnV; output projection (Zo).
  - Grouped-query: K and V projections are smaller than Q (d → KV heads × head dim).
  - Sliding window: QK^T and AttnV use the window W instead of the full length S, so they need their own runs (`qk_local` etc.). When S ≤ W the shapes match the full-attention ones.
  - RoPE: an element-wise op on Q and K after their projections, before QK^T, in every decoder (BERT has none).
  - MLA (DeepSeek): Q and KV are compressed to latents; RoPE uses separate decoupled parts. Prefill is non-absorbed (expand the KV latent to per-head K and V, then normal attention). Decode is absorbed (fold the K up-projection into the query, attend all heads over the shared 576-wide cached latent, then apply the V up-projection).
- **FFN, plain (BERT):** FFN1 → GELU → FFN2.
- **FFN, gated (SwiGLU: Llama, Mistral, Mixtral, DeepSeek, Kimi; GeGLU: Gemma-2):** FC1a (gate) and FC1b (up) in parallel, same shape and one run; then the activation-and-multiply op; then FC2.
- **MoE:** a router op, then routed-expert ops and shared-expert ops as separate ops with separate files, so each can be placed on its own unit. Routed experts: P = tokens per expert (tokens in the step × active / total, assuming even routing), `count` = experts used in the step. Shared expert: P = all tokens in the step, `count` 1.
- **Element-wise ops** (softmax, GELU, activation-and-multiply) are Timeloop runs on the low unit. Timeloop costs their exp, divide and activation as MACs, so their compute energy is approximate; their data movement is modelled properly.
- **State-space (Mamba-2):** no attention or FFN. Prefill uses the chunked SSD algorithm (input projection, depthwise conv, intra-chunk C·Bᵀ, decay mask, intra-chunk output, chunk states, inter-chunk scan, state-to-output, gate, output projection). Decode is recurrent: the state update writes the fixed-size state and the read-out reads it, each modelled so the state traffic is counted.
- **Ignored for now:** layer norm and residual adds.

## Composing layers into a model

```yaml
graphs:
  - name: llama31_8b
    pattern: [decoder]
    repeat: 32                      # all layers alike

  - name: gemma2_9b
    pattern: [local, global]
    repeat: 21                      # alternating, 42 layers

  - name: deepseek_v2_lite
    segments:                       # dense prefix, then MoE
      - {pattern: [dense], repeat: 1}
      - {pattern: [moe],   repeat: 26}
```

Each layer starts after the previous layer has fully finished. The old form (`ops:` and `repeat:` directly on the graph) still works; `bert_encoder.yaml` uses it.

## Prefill and decode: one graph or two

| Case | Graphs | Why |
|---|---|---|
| One request, any design | **One graph**: prefill layers, then decode steps, as `segments` | Decode depends on its own prefill |
| Homogeneous baseline | **One graph**, always, run monolithically | One unit; no concurrency |
| Heterogeneous design, serving several requests (inter-cascade) | **Two graphs**: prefill of new requests on high, decode of in-flight requests on low, running concurrently | Independent streams that can overlap |

- **Fair comparison:** the same total work. Homogeneous runs prefill (batch B) then decode (batch A) as one graph; heterogeneous runs them as two concurrent graphs. Both read the same layer templates; only `graphs:` differs.
- **Concurrent graphs should use disjoint units.** The graph files are written that way; the wrapper does not check it. If two graphs share a unit, the later graph's ops queue behind all of the earlier graph's ops on that unit (no interleaving), so check the `unit` fields when writing a multi-graph file.
- **Not yet supported:** interleaving within one unit (chunked prefill, continuous batching).

## Runs needed per unit

Each unit's run list is the set of distinct `stats` names the graph assigns to it. The homogeneous unit needs all of them. Add new shapes to that unit's list in the batch script; there is no separate step per op.

## Modelling assumptions

- Bandwidth is statically partitioned between sub-accelerators (each unit's arch file holds its share).
- Hand-off between units is free.
- Layers do not overlap.
- Placement is fixed by hand per op.

## Included workloads

BERT-large (`bert_encoder.yaml`), Llama-3.1-8B and 70B, Mistral-7B, Gemma-2-9B, DeepSeek-V3, Kimi-K2 and Mamba-2 2.7B (`<model>_serve_concurrent.yaml` and `<model>_serve_serial.yaml`). Layer shapes are in `layer_shapes/<model>-{prefill,decode,all}`; decoder shape files carry a model prefix (`L8_`, `L70_`, `M7_`, `G9_`, `DS3_`, `K2_`, `MB2_`).
