"""Multi-operation wrapper for HHP designs.

Takes a workload graph, assigns each operation to a sub-accelerator, picks up
the per-operation Timeloop results, schedules the graph and totals energy.

    python3 hhp_wrapper.py config.yaml [--baseline base.yaml] [--idle-leakage]
                           [--out results_dir]

    python3 hhp_wrapper.py designs.yaml (--design NAME | --all)
                           --graph graph.yaml [--baseline NAME]
                           [--baseline-graph serial.yaml] [--workload W]
                           [--idle-leakage] [--out results_dir]

Designs file: every design of one hardware family in one file; the graph is
chosen on the command line. Paths are relative to the designs file.

    root: ../hhp_units_llama          # folder holding the design folders
    outputs: outputs/{workload}       # results dir inside each unit folder;
                                      # {workload} is filled from --workload
    designs:
      homogeneous: {units: {high: leaf_homogeneous}, unit_map: {low: high},
                    monolithic: true} # uses --baseline-graph if given
      cross-node:  {units: {high: leaf_cross-node_high,
                            low: leaf_cross-node_low}}

With --baseline, a summary table (speedup and energy ratio per design) is
printed and, with --out, saved as <workload>_summary.csv.

Config (YAML, or JSON if PyYAML is missing); paths are relative to the config:

    units:                      # name -> Timeloop outputs dir of that design
      high: hhp_units_encoder/leaf_cross-node_high/outputs
      low:  hhp_units_encoder/leaf_cross-node_low/outputs
    allocation:                 # only used for ops without an explicit unit
      high: high                # unit for high-reuse ops
      low: low                  # unit for low-reuse ops
      threshold: 60             # "Optimal Op per Byte" at or above -> high
    graphs:                     # independent graphs run concurrently
      - name: encoder
        repeat: 24              # graph is chained this many times
        ops:
          - {name: A, deps: []}
          - {name: D, deps: [A], unit: high, count: 2, stats: D_alt}
          - {name: K, deps: [D], unit: low,
             stats: some/other/run/K/timeloop-mapper.stats.txt}

A unit's outputs dir may be null if every op on it gives a stats file path.

Instead of `graphs`, a config may give `graph_file: path.yaml` (relative to
the config), a file holding the `graphs` list, so designs share one graph.

Layer patterns: instead of `ops`, a graph may build its layers from named
templates under a top-level `layers:` key (in the graph file or config).
Each layer starts after the previous layer has fully finished.

    layers:
      dense: {ops: [...]}
      moe:   {ops: [...]}
    graphs:
      - name: model_a
        pattern: [dense]                # one layer type, 40 times
        repeat: 40
      - name: model_b
        segments:                       # prefix, then a repeating block
          - {pattern: [dense], repeat: 1}
          - {pattern: [swa, swa, swa, dense], repeat: 10}

Each unit runs one operation at a time. An operation starts when its
dependencies have finished and its unit is free.

Multiple graphs are meant to run concurrently on disjoint units
(inter-cascade partitioning); the graph files are written that way. This is
not enforced. Graphs are scheduled one after another, so if two graphs do
share a unit, the later graph's ops queue behind all of the earlier graph's
ops on it instead of interleaving.
"""
import argparse
import csv
import json
import os
import re
import sys

STATS_FILE = "timeloop-mapper.stats.txt"


def load_config(path):
    text = open(path).read()
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        return json.loads(text)


def parse_stats(path):
    """Read one timeloop-mapper.stats.txt into a flat dict."""
    text = open(path).read()
    summary = text[text.rindex("Summary Stats"):]

    def grab(pattern, src=summary):
        m = re.search(pattern, src)
        if not m:
            raise ValueError(f"{path}: could not find {pattern!r}")
        return float(m.group(1))

    computes = grab(r"Computes\s*=\s*([\d.eE+-]+)")
    unit = re.search(r"^(fJ|pJ)/Compute", summary, re.M)
    if not unit:
        raise ValueError(f"{path}: no energy-per-compute block")
    to_pj = 1e-3 if unit.group(1) == "fJ" else 1.0
    block = summary[unit.end():]
    energy = {}
    for name, val in re.findall(r"^\s+(\S.*?)\s*=\s*([\d.eE+-]+)\s*$", block, re.M):
        energy[name] = float(val) * computes * to_pj
    total = energy.pop("Total")

    cycles = grab(r"Cycles:\s*([\d.eE+-]+)")
    leakage = sum(float(v) for v in
                  re.findall(r"Leakage energy \(total\)\s*:\s*([\d.eE+-]+)", text))
    throttling = [float(v) for v in
                  re.findall(r"Bandwidth throttling\s*:\s*([\d.eE+-]+)", text)]
    return {
        "cycles": cycles,
        "energy_pJ": total,
        "energy_by_component_pJ": energy,
        "utilization": grab(r"Utilization:\s*([\d.eE+-]+)%") / 100,
        "throttling": min(throttling) if throttling else 1.0,
        "leak_pJ_per_cycle": leakage / cycles if cycles else 0.0,
        "op_per_byte": grab(r"Optimal Op per Byte\s*:\s*([\d.eE+-]+)", text),
        "levels": parse_levels(text),
    }


# Value must start with a digit (optionally signed): spec lines such as
# "Shared bandwidth : -" are skipped, not parsed.
_FIELD = re.compile(r"^\s+([A-Za-z][^:]*?)\s*:\s*([-+]?\d[\d.]*(?:[eE][-+]?\d+)?)")
_TENSOR = re.compile(r"^\s+(Weights|Inputs|Outputs):\s*$")


def parse_levels(text):
    """Per-level SPECS, STATS and per-tensor stats from the 'Buffer and
    Arithmetic Levels' part of a stats file, innermost level first:
    [{"name": "MAC"|"RF"|...|"DRAM", "specs": {...}, "stats": {...},
      "tensors": {"Weights": {...}, "Inputs": {...}, "Outputs": {...}}}]"""
    body = text[:text.find("\nNetworks")] if "\nNetworks" in text else text
    levels = []
    for chunk in re.split(r"^=== ", body, flags=re.M)[1:]:
        name, _, rest = chunk.partition(" ===")
        lv = {"name": name.strip(), "specs": {}, "stats": {}, "tensors": {}}
        section, tensor = "specs", None
        for line in rest.splitlines():
            s = line.strip()
            if s == "STATS":
                section = "stats"
                continue
            m = _TENSOR.match(line)
            if m and section == "stats":
                tensor = lv["tensors"].setdefault(m.group(1), {})
                continue
            m = _FIELD.match(line)
            if not m:
                continue
            key, val = m.group(1), float(m.group(2))
            if section == "specs":
                lv["specs"][key] = val
            elif tensor is not None:
                tensor[key] = val
            else:
                lv["stats"][key] = val
        levels.append(lv)
    return levels


def _accesses(t):
    return sum(t.get(k, 0.0) for k in ("Scalar reads (per-instance)",
                                       "Scalar fills (per-instance)",
                                       "Scalar updates (per-instance)"))


_ONCHIP_WARNED = set()

# With --fused, ops with these names get these onchip lists unless they give
# their own `onchip:` (use `onchip: []` to opt out). All decoder graphs name
# the attention chain QK -> smax -> AttnV; the BERT graph calls it softmax.
DEFAULT_ONCHIP = {"QK": ["Outputs"], "smax": ["Inputs", "Outputs"],
                  "softmax": ["Inputs", "Outputs"], "AttnV": ["Inputs"]}


def apply_onchip(op_name, stats, onchip):
    """Fused-op correction (e.g. fused attention), used with --fused.

    Timeloop maps one op at a time and backs every tensor in DRAM, so a chain
    such as QK^T -> softmax -> AttnV is modelled unfused: the intermediate
    tensors go to DRAM and back. An op's `onchip:` field lists the tensors a
    fused kernel keeps on chip instead, by Timeloop data-space name:
        QK^T (L):     onchip: [Outputs]           # scores
        softmax (SM): onchip: [Inputs, Outputs]   # scores, probabilities
        AttnV (A):    onchip: [Inputs]            # probabilities
    (K and V are the Weights of L and A and are still read from DRAM.)

    Correction:
      1. Energy (exact under the assumption): for each listed tensor, remove
         its DRAM accesses and energy (per-tensor breakdown in the stats
         file) and charge the same number of accesses at the next level
         inward that holds the tensor (L2 in every design), at that level's
         per-access energy for the tensor.
      2. Cycles (roofline bound): min(original cycles,
           max(compute cycles of the mapping, remaining DRAM accesses / DRAM
           bandwidth)). On-chip buffer bandwidths are unspecified ("-") in
           the arch files, so they add no bound. Finer fused-tiling effects
           (e.g. K/V re-reads per query tile) are ignored.
    Only valid when the fused ops run on the same unit.
    """
    if not onchip:
        return stats
    levels = stats.get("levels") or []
    names = [l["name"] for l in levels]
    if "DRAM" not in names:
        if op_name not in _ONCHIP_WARNED:
            _ONCHIP_WARNED.add(op_name)
            print(f"warning: op {op_name}: no DRAM level in stats; not fused",
                  file=sys.stderr)
        return stats
    di = names.index("DRAM")
    dram = levels[di]
    bw = dram["specs"].get("Shared bandwidth") or dram["specs"].get("Read bandwidth")
    compute = next((l["stats"]["Cycles"] for l in levels
                    if "Computes (total)" in l["stats"]), stats["cycles"])
    energy = dict(stats["energy_by_component_pJ"])
    removed, moved_to = 0.0, {}
    for t in onchip:
        td = dram["tensors"].get(t)
        if not td:
            continue
        acc = _accesses(td)
        inner = next((l for l in reversed(levels[:di]) if t in l["tensors"]), None)
        per = inner["tensors"][t].get("Energy (per-scalar-access)", 0.0) if inner else 0.0
        energy["DRAM"] = energy.get("DRAM", 0.0) - td.get("Energy (total)", 0.0)
        if inner:
            energy[inner["name"]] = energy.get(inner["name"], 0.0) + acc * per
            moved_to[t] = inner["name"]
        removed += acc
    total_acc = sum(_accesses(td) for td in dram["tensors"].values())
    remaining = total_acc - removed
    bound = max(compute, remaining / bw) if bw else compute
    cycles = min(stats["cycles"], bound)
    return dict(stats, cycles=cycles, energy_pJ=sum(energy.values()),
                energy_by_component_pJ=energy,
                fused={"onchip": list(onchip), "moved_to": moved_to,
                       "dram_accesses_removed": removed,
                       "dram_accesses_remaining": remaining,
                       "cycles_unfused": stats["cycles"],
                       "energy_unfused_pJ": stats["energy_pJ"]})


def dram_of(s):
    """DRAM accesses of an op's stats (after any fused correction or blend)."""
    if "dram_accesses" in s:
        return s["dram_accesses"]
    if "fused" in s:
        return s["fused"]["dram_accesses_remaining"]
    return sum(_accesses(t) for l in s.get("levels", []) if l["name"] == "DRAM"
               for t in l["tensors"].values())


def blend(a, b, w):
    """Linear interpolation (1 - w) * a + w * b of two ops' stats."""
    lin = lambda x, y: (1 - w) * x + w * y
    comps = set(a["energy_by_component_pJ"]) | set(b["energy_by_component_pJ"])
    return {
        "cycles": lin(a["cycles"], b["cycles"]),
        "energy_pJ": lin(a["energy_pJ"], b["energy_pJ"]),
        "energy_by_component_pJ": {c: lin(a["energy_by_component_pJ"].get(c, 0.0),
                                          b["energy_by_component_pJ"].get(c, 0.0))
                                   for c in comps},
        "utilization": lin(a["utilization"], b["utilization"]),
        "throttling": lin(a["throttling"], b["throttling"]),
        "leak_pJ_per_cycle": lin(a["leak_pJ_per_cycle"], b["leak_pJ_per_cycle"]),
        "op_per_byte": lin(a["op_per_byte"], b["op_per_byte"]),
        "dram_accesses": lin(dram_of(a), dram_of(b)),
        "levels": [],
    }


def design_config(designs_path, name, graph, workload=None):
    """Build a single-design config from a designs file (see docstring)."""
    spec = load_config(designs_path)
    base = os.path.dirname(os.path.abspath(designs_path))
    root = os.path.join(base, spec.get("root", "."))
    pattern = spec.get("outputs", "outputs")
    if "{workload}" in pattern and not workload:
        raise ValueError(f"{designs_path} stores outputs per workload; "
                         "give --workload")
    pattern = pattern.replace("{workload}", workload or "")
    if name not in spec["designs"]:
        raise ValueError(f"unknown design {name}; "
                         f"choose from {list(spec['designs'])}")
    d = spec["designs"][name]
    cfg = {k: v for k, v in d.items() if k != "units"}
    cfg["units"] = {u: os.path.join(root, p, pattern) for u, p in d["units"].items()}
    cfg["graph_file"] = os.path.abspath(graph)
    return cfg, base


class Wrapper:
    def __init__(self, config_path=None, cfg=None, root=None, fused=False):
        """Either a config file path, or a config dict and its root dir.
        fused=True applies each op's `onchip:` list (apply_onchip);
        otherwise `onchip:` is ignored (main results are unfused)."""
        self.fused = fused
        if config_path:
            cfg = load_config(config_path)
            root = os.path.dirname(os.path.abspath(config_path))
        self.cfg = cfg
        self.root = root
        self.units = {u: os.path.join(self.root, p) if p else None
                      for u, p in self.cfg["units"].items()}
        self.alloc = self.cfg.get("allocation", {})
        # e.g. {low: high} runs every low op on the high unit (homogeneous)
        self.unit_map = self.cfg.get("unit_map", {})
        # Per-unit DRAM energy scale, applied after the runs (post-processing):
        # e.g. {low: 0.78} for a PIM unit whose DRAM reads skip the off-chip I/O
        # (FGDRAM MICRO'17 Table 3). Cycles and every other component unchanged.
        self.dram_scale = self.cfg.get("dram_energy_scale", {}) or {}
        if "graphs" in self.cfg:
            spec = self.cfg
        else:
            spec = load_config(os.path.join(self.root, self.cfg["graph_file"]))
        self.graphs = spec["graphs"]
        self.layers = {**spec.get("layers", {}), **self.cfg.get("layers", {})}
        self._cache = {}

    @staticmethod
    def _expand(pattern):
        """[a, b*3] -> [a, b, b, b]"""
        out = []
        for item in pattern:
            name, _, k = str(item).partition("*")
            out += [name.strip()] * (int(k) if k.strip() else 1)
        return out

    def segment_plan(self, graph):
        """The graph as a list of (segment, layers): `layers` is one pass of
        the segment's pattern as [(layer name, ops)], run segment["repeat"]
        times. A segment also carries its optional `tag` and `step`."""
        def meta(src, repeat):
            return {"repeat": int(repeat), "tag": src.get("tag"),
                    "step": int(src["step"]) if src.get("step") else 0}
        if "ops" in graph:
            return [(meta(graph, graph.get("repeat", 1)),
                     [(graph["name"], graph["ops"])])]
        segments = graph.get("segments") or [
            {"pattern": graph["pattern"], "repeat": graph.get("repeat", 1),
             "tag": graph.get("tag"), "step": graph.get("step")}]
        plan = []
        for seg in segments:
            layers = []
            for name in self._expand(seg["pattern"]):
                if name not in self.layers:
                    raise ValueError(f"graph {graph['name']}: unknown layer {name}")
                layers.append((name, self.layers[name]["ops"]))
            m = meta(seg, seg.get("repeat", 1))
            if m["step"] and m["repeat"] % m["step"]:
                print(f"warning: graph {graph['name']}: repeat {m['repeat']} is "
                      f"not a multiple of step {m['step']}", file=sys.stderr)
            plan.append((m, layers))
        return plan

    def layer_sequence(self, graph):
        """The graph's layers in execution order, as (layer name, ops)."""
        return [l for seg, layers in self.segment_plan(graph)
                for _ in range(seg["repeat"]) for l in layers]

    def stats_path(self, unit, stats_name):
        """A stats value ending in .txt is a file path (relative to the
        config); anything else is an output folder name under the unit."""
        if stats_name.endswith(".txt"):
            return os.path.join(self.root, stats_name)
        if self.units[unit] is None:
            raise ValueError(f"unit {unit} has no outputs dir; give the op a "
                             "stats file path")
        return os.path.join(self.units[unit], stats_name, STATS_FILE)

    def stats(self, unit, stats_name):
        key = (unit, stats_name)
        if key not in self._cache:
            path = self.stats_path(unit, stats_name)
            s = None
            if os.path.exists(path):
                text = open(path).read()
                if "Summary Stats" not in text:
                    # A failed Timeloop run (e.g. no valid mapping) can leave
                    # an empty or partial stats file: treat it as missing.
                    print(f"warning: incomplete stats, treated as missing: {path}",
                          file=sys.stderr)
                else:
                    s = parse_stats(path)   # real parse errors still raise
            self._cache[key] = s
        return self._cache[key]

    def allocate(self, op):
        """Pick the unit for an op: explicit, else wherever it was run, else
        by reuse (Timeloop's optimal op-per-byte) against the threshold."""
        stats_name = op.get("stats", op["name"])
        if "unit" in op:
            return op["unit"]
        if stats_name.endswith(".txt"):
            raise ValueError(f"op {op['name']} gives a stats file; give it a unit")
        found = [u for u in self.units if self.units[u] and self.stats(u, stats_name)]
        if not found:
            raise FileNotFoundError(f"no Timeloop output for op {op['name']}")
        if len(found) == 1:
            return found[0]
        if "threshold" not in self.alloc:
            raise ValueError(f"op {op['name']} has results on {found}; "
                             "give it a unit or set allocation.threshold")
        reuse = self.stats(found[0], stats_name)["op_per_byte"]
        return self.alloc["high" if reuse >= self.alloc["threshold"] else "low"]

    def run(self, idle_leakage=False):
        unit_free = {u: 0.0 for u in self.units}
        unit_busy = {u: 0.0 for u in self.units}
        unit_leak = {u: [] for u in self.units}
        energy = {}
        rows = {}
        graph_finish = {}
        segments = []      # one entry per graph segment, with start/end cycle
        token_times = []   # finish cycle of every generated token (see step)

        def run_layer(graph, layer, ops, prev_end):
            """Schedule one layer; returns the cycle its last op finishes."""
            names = {o["name"] for o in ops}
            has_successor = {d for o in ops for d in o.get("deps", [])}
            sinks = names - has_successor
            finish = {}
            for op in ops:  # ops must be listed in dependency order
                unit = self.allocate(op)
                unit = self.unit_map.get(unit, unit)
                s = self.stats(unit, op.get("stats", op["name"]))
                if s is None:
                    raise FileNotFoundError(
                        f"op {op['name']} has no output on unit {unit}")
                # Fused-op correction, only with --fused (see apply_onchip).
                onchip = op["onchip"] if "onchip" in op else DEFAULT_ONCHIP.get(op["name"])
                if self.fused:
                    s = apply_onchip(op["name"], s, onchip)
                # `interp: [other_stats, w]`: cost = (1 - w) * stats + w * other,
                # for shapes interpolated between two measured ones (e.g. chunk
                # attention between sampled chunks; cost is linear in key count).
                if "interp" in op:
                    other, w = op["interp"]
                    s2 = self.stats(unit, other)
                    if s2 is None:
                        raise FileNotFoundError(
                            f"op {op['name']} interp target {other} has no output on unit {unit}")
                    if self.fused:
                        s2 = apply_onchip(op["name"], s2, onchip)
                    s = blend(s, s2, float(w))
                count = op.get("count", 1)
                deps = op.get("deps", [])
                ready = max([finish[d] for d in deps], default=prev_end)
                start = max(ready, unit_free[unit])
                duration = s["cycles"] * count
                finish[op["name"]] = unit_free[unit] = start + duration
                unit_busy[unit] += duration
                unit_leak[unit].append(s["leak_pJ_per_cycle"])
                f_dram = float(self.dram_scale.get(unit, 1.0))
                if f_dram != 1.0:   # post-run DRAM energy scale for this unit
                    comp_e = dict(s["energy_by_component_pJ"])
                    d = comp_e.get("DRAM", 0.0)
                    comp_e["DRAM"] = d * f_dram
                    s = dict(s, energy_by_component_pJ=comp_e,
                             energy_pJ=s["energy_pJ"] - d * (1.0 - f_dram))
                for comp, e in s["energy_by_component_pJ"].items():
                    key = f"{unit}.{comp}"
                    energy[key] = energy.get(key, 0.0) + e * count
                row = rows.setdefault((graph["name"], layer, op["name"]), {
                    "graph": graph["name"], "layer": layer,
                    "op": op["name"], "unit": unit,
                    "cycles_each": s["cycles"], "energy_each_pJ": s["energy_pJ"],
                    "utilization": s["utilization"],
                    "throttling": s["throttling"],
                    "op_per_byte": s["op_per_byte"],
                    "dram_accesses": dram_of(s),
                    "interpolated": "interp" in op,
                    "executions": 0})
                row["executions"] += count
            return max(finish[n] for n in sinks)

        for graph in self.graphs:
            prev_end = 0.0
            for seg, layers in self.segment_plan(graph):
                seg_start = prev_end
                for r in range(seg["repeat"]):
                    for layer, ops in layers:
                        prev_end = run_layer(graph, layer, ops, prev_end)
                    # `step: N` = every N passes of the pattern emit one token
                    if seg["step"] and (r + 1) % seg["step"] == 0:
                        token_times.append(prev_end)
                segments.append({"graph": graph["name"], "tag": seg["tag"],
                                 "start": seg_start, "end": prev_end,
                                 "layers": len(layers) * seg["repeat"]})
            graph_finish[graph["name"]] = prev_end

        # Serving metrics. TTFT: end of the last segment tagged prefill (the
        # new request's prompt). ITL: gaps between generated tokens of the
        # in-flight request, the first measured from cycle 0 (so a decode
        # stuck behind a prefill shows as one long first gap).
        prefill_ends = [s["end"] for s in segments if s["tag"] == "prefill"]
        token_times.sort()
        gaps = [b - a for a, b in zip([0.0] + token_times[:-1], token_times)]
        serving = {
            "ttft_cycles": max(prefill_ends) if prefill_ends else None,
            "tokens": len(token_times),
            "itl_mean_cycles": token_times[-1] / len(token_times) if token_times else None,
            "itl_max_cycles": max(gaps) if gaps else None,
        }

        makespan = max(graph_finish.values())
        if idle_leakage:
            for u in self.units:
                if unit_leak[u]:
                    rate = sum(unit_leak[u]) / len(unit_leak[u])
                    energy[f"{u}.idle_leakage"] = rate * (makespan - unit_busy[u])
        return {
            "fused": self.fused,
            "cycles": makespan,
            "energy_pJ": sum(energy.values()),
            "graph_cycles": graph_finish,
            "unit_busy_cycles": unit_busy,
            "energy_by_component_pJ": energy,
            "serving": serving,
            "segments": segments,
            "token_times": token_times,
            "ops": list(rows.values()),
        }


def _num(v, spec=".0f"):
    return "-" if v is None else format(v, spec)


def report(name, r):
    print(f"\n== {name} ==")
    print(f"cycles: {r['cycles']:.0f}   energy: {r['energy_pJ'] / 1e6:.3f} uJ")
    sv = r.get("serving", {})
    if sv.get("ttft_cycles") is not None or sv.get("tokens"):
        print(f"  TTFT: {_num(sv['ttft_cycles'])}   tokens: {sv['tokens']}   "
              f"ITL mean: {_num(sv['itl_mean_cycles'])}   "
              f"ITL max: {_num(sv['itl_max_cycles'])}   (cycles)")
    for g, c in r["graph_cycles"].items():
        print(f"  graph {g}: finishes at {c:.0f}")
    for u, b in r["unit_busy_cycles"].items():
        share = b / r["cycles"] if r["cycles"] else 0
        print(f"  unit {u}: busy {b:.0f} cycles ({share:.0%})")
    print(f"  {'layer':<10}{'op':<10}{'unit':<8}{'cycles':>12}{'util':>7}"
          f"{'throttle':>10}{'runs':>8}")
    for o in r["ops"]:
        print(f"  {o['layer']:<10}{o['op']:<10}{o['unit']:<8}{o['cycles_each']:>12.0f}"
              f"{o['utilization']:>7.2f}{o['throttling']:>10.2f}{o['executions']:>8}")


def save(out_dir, name, r):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(r, f, indent=2)
    with open(os.path.join(out_dir, f"{name}_ops.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r["ops"][0].keys()))
        w.writeheader()
        w.writerows(r["ops"])


def run_designs(args):
    """Designs-file mode: one or all designs against one graph."""
    designs = load_config(args.config)["designs"]
    if not args.graph:
        sys.exit("--graph is required with a designs file")
    if not (args.all or args.design):
        sys.exit("give --design NAME or --all")

    def run_one(name):
        graph = args.graph
        if designs[name].get("monolithic") and args.baseline_graph:
            graph = args.baseline_graph
        cfg, root = design_config(args.config, name, graph, args.workload)
        return Wrapper(cfg=cfg, root=root, fused=args.fused).run(args.idle_leakage)

    names = list(designs) if args.all else list(args.design)
    if args.baseline and args.baseline not in names:
        names.append(args.baseline)
    results = {}
    for n in names:
        try:
            results[n] = run_one(n)
        except FileNotFoundError as e:
            # A design with incomplete Timeloop results is skipped, not fatal,
            # so the other designs still get compared. The baseline is required.
            if n == args.baseline:
                raise
            print(f"warning: skipping design {n}: {e}", file=sys.stderr)
    tag = args.workload or os.path.splitext(os.path.basename(args.graph))[0]
    for n, r in results.items():
        report(n, r)
        if args.out:
            save(args.out, f"{tag}_{n}", r)

    if args.baseline:
        base = results[args.baseline]

        def ratio(r, key):  # design / baseline, lower is better for latency
            a, b = r["serving"][key], base["serving"][key]
            return a / b if a is not None and b else None

        rows = [{"workload": tag, "design": n, "cycles": r["cycles"],
                 "energy_pJ": r["energy_pJ"],
                 "speedup": base["cycles"] / r["cycles"],
                 "energy_ratio": r["energy_pJ"] / base["energy_pJ"],
                 "ttft_cycles": r["serving"]["ttft_cycles"],
                 "itl_mean_cycles": r["serving"]["itl_mean_cycles"],
                 "itl_max_cycles": r["serving"]["itl_max_cycles"],
                 "ttft_ratio": ratio(r, "ttft_cycles"),
                 "itl_mean_ratio": ratio(r, "itl_mean_cycles"),
                 "itl_max_ratio": ratio(r, "itl_max_cycles")}
                for n, r in results.items()]
        print(f"\n{'design':<28}{'speedup':>10}{'energy':>10}{'TTFT':>10}"
              f"{'ITL mean':>10}{'ITL max':>10}  (vs {args.baseline}; "
              "latency columns are design/baseline)")
        for row in rows:
            print(f"{row['design']:<28}{row['speedup']:>10.3f}"
                  f"{row['energy_ratio']:>10.3f}{_num(row['ttft_ratio'], '.3f'):>10}"
                  f"{_num(row['itl_mean_ratio'], '.3f'):>10}"
                  f"{_num(row['itl_max_ratio'], '.3f'):>10}")
        if args.out:
            with open(os.path.join(args.out, f"{tag}_summary.csv"), "w",
                      newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="a design config, or a designs file")
    ap.add_argument("--baseline", help="config (or, with a designs file, "
                    "design name) to compare against")
    ap.add_argument("--idle-leakage", action="store_true",
                    help="charge leakage for cycles a unit sits idle")
    ap.add_argument("--out", help="directory for JSON and CSV results")
    ap.add_argument("--design", nargs="+",
                    help="designs file: one or more designs to run")
    ap.add_argument("--all", action="store_true",
                    help="designs file: run every design")
    ap.add_argument("--graph", help="designs file: graph file to run")
    ap.add_argument("--baseline-graph", help="designs file: graph for "
                    "monolithic designs (e.g. the serial serve graph)")
    ap.add_argument("--workload", help="designs file: fills {workload} in "
                    "the outputs pattern; also names the result files")
    ap.add_argument("--fused", action="store_true",
                    help="apply ops' onchip: lists (fused attention); give a "
                    "distinct --workload, e.g. llama31_8b_fused")
    args = ap.parse_args()

    if "designs" in load_config(args.config):
        run_designs(args)
        sys.exit(0)

    name = os.path.splitext(os.path.basename(args.config))[0]
    result = Wrapper(args.config, fused=args.fused).run(args.idle_leakage)
    report(name, result)
    if args.out:
        save(args.out, name, result)

    if args.baseline:
        base_name = os.path.splitext(os.path.basename(args.baseline))[0]
        base = Wrapper(args.baseline, fused=args.fused).run(args.idle_leakage)
        report(base_name, base)
        if args.out:
            save(args.out, base_name, base)
        print(f"\nspeedup over {base_name}: {base['cycles'] / result['cycles']:.3f}")
        print(f"energy vs {base_name}: {result['energy_pJ'] / base['energy_pJ']:.3f}")
    sys.exit(0)
