#!/usr/bin/env python3
"""Make bandwidth-ALLOCATION variants of the split decoder designs.

    python3 run_scripts/make_split_variants.py                 # high share 12.5%, 50%, 87.5%
    python3 run_scripts/make_split_variants.py 12.5 50 75
    python3 run_scripts/make_split_variants.py 12.5 50 --dry-run

The total DRAM bandwidth stays fixed (2,048 words/cycle, the homogeneous
design's); only its split between the high and low unit changes. For each
share s (percent to the high unit) and each split design (cross-node,
intra-node, cross-depth) this copies
    hhp_units_genai/<unit>/arch.yaml  ->  hhp_units_genai/<unit>_split<s>/arch.yaml
with the high unit's four DRAM bandwidths set to s% of the total and the low
unit's to the rest. Nothing else changes. The homogeneous design is not
copied (it always has the full bandwidth), so it is the baseline for every
split. Default designs = 25% (512 / 1,536). The older cross-node_part0
(12.5%) exists for Llama-3.1-8B only.

Existing folders are left alone unless --force. Rewrites
hhp_graphs/designs_genai_split.yaml with one design group per share found.
"""
import argparse
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UNITS = os.path.join(ROOT, "hhp_units_genai")
DESIGNS_OUT = os.path.join(ROOT, "hhp_graphs", "designs_genai_split.yaml")
TOTAL = 2048
DESIGNS = {"cross-node": ("leaf_cross-node_high", "leaf_cross-node_low"),
           "intra-node": ("leaf_intra-node_high", "leaf_intra-node_low"),
           "cross-depth": ("hierarchical_cross-depth_high", "hierarchical_cross-depth_low")}
BW_RE = re.compile(r"^(\s*(?:read|write|rw|shared)_bandwidth:\s*)([0-9.eE+-]+)\s*$")


def tag(s):
    return "split" + ("%g" % s).replace(".", "p")


def set_dram_bandwidth(text, value):
    out, in_dram, n, old = [], False, 0, []
    for line in text.splitlines(keepends=True):
        st = line.strip()
        if st.startswith("- !"):
            in_dram = False
        if st == "class: DRAM":
            in_dram = True
        m = BW_RE.match(line.rstrip("\r\n")) if in_dram else None
        if m:
            old.append(float(m.group(2)))
            line = m.group(1) + ("%g" % value) + "\n"
            n += 1
        out.append(line)
    if n != 4:
        raise ValueError(f"expected 4 DRAM bandwidth lines, found {n}")
    return "".join(out), old[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("shares", nargs="*", type=float, default=[12.5, 50.0, 87.5])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for s in a.shares:
        if not 0 < s < 100:
            sys.exit("shares are percent to the high unit, between 0 and 100")
        hi, lo = TOTAL * s / 100, TOTAL * (100 - s) / 100
        if not (hi.is_integer() and lo.is_integer()):
            sys.exit(f"share {s}% gives non-integer bandwidths {hi} / {lo}")
        for d, units in DESIGNS.items():
            for unit, bw in zip(units, (hi, lo)):
                src = os.path.join(UNITS, unit, "arch.yaml")
                dst_dir = os.path.join(UNITS, f"{unit}_{tag(s)}")
                rel = os.path.relpath(dst_dir, ROOT)
                if os.path.exists(os.path.join(dst_dir, "arch.yaml")) and not a.force:
                    print(f"keep    {rel} (exists)")
                    continue
                new, old = set_dram_bandwidth(open(src).read(), bw)
                print(f"{'would ' if a.dry_run else ''}write {rel}/arch.yaml  DRAM bandwidth "
                      f"{old:g} -> {bw:g}")
                if not a.dry_run:
                    os.makedirs(dst_dir, exist_ok=True)
                    open(os.path.join(dst_dir, "arch.yaml"), "w").write(new)

    tags = sorted({os.path.basename(p)[len("leaf_cross-node_high_"):]
                   for p in glob.glob(os.path.join(UNITS, "leaf_cross-node_high_split*"))})
    lines = ["# Bandwidth-allocation designs, written by run_scripts/make_split_variants.py.",
             "# Do not edit by hand. Total bandwidth fixed at 2,048; homogeneous is the",
             "# baseline for every share.",
             "root: ../hhp_units_genai", "outputs: outputs", "designs:",
             "  homogeneous:", "    units: {high: leaf_homogeneous}",
             "    unit_map: {low: high}", "    monolithic: true"]
    for t in tags:
        for d, (hi_u, lo_u) in DESIGNS.items():
            lines += [f"  {d}_{t}:", f"    units: {{high: {hi_u}_{t}, low: {lo_u}_{t}}}"]
    print(f"{'would ' if a.dry_run else ''}write {os.path.relpath(DESIGNS_OUT, ROOT)} "
          f"(groups: {', '.join(tags) or 'none yet'})")
    if not a.dry_run:
        open(DESIGNS_OUT, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
