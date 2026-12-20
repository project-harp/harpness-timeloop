"""Flatten hhp_wrapper.py results (the per-design JSON files written with --out)
into CSV tables.

    python3 collect_stats.py results/llama31-8b

Reads every <tag>_<design>.json in the folder and writes there:
    overview.csv          one row per JSON: cycles, energy, serving metrics,
                          per-graph finish cycle, per-unit busy cycles and share
    energy_breakdown.csv  energy per JSON, unit and component, with its share
    segments.csv          start and end cycle of every graph segment (prefill,
                          decode, ...)
    token_times.csv       finish cycle of every generated token
"""
import csv
import glob
import json
import os
import sys


def write(path, rows):
    if not rows:
        return
    fields = []
    for r in rows:                      # union of keys, first-seen order
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main(folder):
    files = sorted(f for f in glob.glob(os.path.join(folder, "*.json")))
    if not files:
        sys.exit(f"no wrapper JSON files in {folder}")
    overview, energy, segments, tokens = [], [], [], []
    for path in files:
        run = os.path.splitext(os.path.basename(path))[0]
        r = json.load(open(path))
        if "ops" not in r or "serving" not in r:
            continue                    # not a wrapper result
        sv = r["serving"]
        row = {"run": run, "fused": r.get("fused"),
               "cycles": r["cycles"], "energy_pJ": r["energy_pJ"],
               "ttft_cycles": sv.get("ttft_cycles"), "tokens": sv.get("tokens"),
               "itl_mean_cycles": sv.get("itl_mean_cycles"),
               "itl_max_cycles": sv.get("itl_max_cycles")}
        for g, c in r["graph_cycles"].items():
            row[f"graph_{g}_finish_cycles"] = c
        for u, b in r["unit_busy_cycles"].items():
            row[f"unit_{u}_busy_cycles"] = b
            row[f"unit_{u}_busy_share"] = b / r["cycles"] if r["cycles"] else None
        overview.append(row)

        total = r["energy_pJ"]
        for key, e in sorted(r["energy_by_component_pJ"].items()):
            unit, _, comp = key.partition(".")
            energy.append({"run": run, "unit": unit, "component": comp,
                           "energy_pJ": e, "share": e / total if total else None})
        for s in r.get("segments", []):
            segments.append({"run": run, **s})
        for i, t in enumerate(r.get("token_times", []), 1):
            tokens.append({"run": run, "token": i, "finish_cycle": t})

    write(os.path.join(folder, "overview.csv"), overview)
    write(os.path.join(folder, "energy_breakdown.csv"), energy)
    write(os.path.join(folder, "segments.csv"), segments)
    write(os.path.join(folder, "token_times.csv"), tokens)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
