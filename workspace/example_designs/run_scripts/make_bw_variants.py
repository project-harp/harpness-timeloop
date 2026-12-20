#!/usr/bin/env python3
"""Make DRAM-bandwidth variants of the default decoder designs (sensitivity sweep).

    python3 run_scripts/make_bw_variants.py                  # factors 0.5 and 2
    python3 run_scripts/make_bw_variants.py 0.5 2 4
    python3 run_scripts/make_bw_variants.py 0.5 2 --dry-run  # only print

For each factor f and each default unit (3 high, 3 low, homogeneous) this copies
    hhp_units_genai/<unit>/arch.yaml
to
    hhp_units_genai/<unit>_bwx<f>/arch.yaml        (0.5 is written 0p5)
with the four DRAM bandwidth values (read, write, rw, shared) multiplied by f.
Nothing else changes, so the high/low split is kept and the total scales.
mapping.yaml / problem.yaml are copied too if a unit has them.

Existing variant folders are left untouched unless --force. Afterwards it
rewrites hhp_graphs/designs_genai_bwsweep.yaml with one design group per
variant found on disk, for the wrapper.

Bandwidth points already covered elsewhere: default = 1x (2048 words/cycle
in total), the _low_bw designs = 0.25x.
"""
import argparse
import glob
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # example_designs
UNITS = os.path.join(ROOT, "hhp_units_genai")
DESIGNS_OUT = os.path.join(ROOT, "hhp_graphs", "designs_genai_bwsweep.yaml")

# design name -> (high unit, low unit); None = monolithic homogeneous design
DESIGNS = {
    "homogeneous": ("leaf_homogeneous", None),
    "cross-node": ("leaf_cross-node_high", "leaf_cross-node_low"),
    "intra-node": ("leaf_intra-node_high", "leaf_intra-node_low"),
    "cross-depth": ("hierarchical_cross-depth_high", "hierarchical_cross-depth_low"),
}
EXTRA_FILES = ("mapping.yaml", "problem.yaml")
BW_RE = re.compile(r"^(\s*(?:read|write|rw|shared)_bandwidth:\s*)([0-9.eE+-]+)\s*$")


def tag(f):
    """0.5 -> bwx0p5, 2 -> bwx2"""
    return "bwx" + ("%g" % f).replace(".", "p")


def fmt(v):
    return str(int(v)) if float(v).is_integer() else "%g" % v


def scale_dram_bandwidth(text, f):
    """Multiply the DRAM component's four bandwidth values by f."""
    out, in_dram, n = [], False, 0
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("- !"):        # next node: leave the DRAM block
            in_dram = False
        if s == "class: DRAM":
            in_dram = True
        m = BW_RE.match(line.rstrip("\r\n")) if in_dram else None
        if m:
            line = m.group(1) + fmt(float(m.group(2)) * f) + "\n"
            n += 1
        out.append(line)
    if n != 4:
        raise ValueError(f"expected 4 DRAM bandwidth lines, found {n}")
    return "".join(out)


def make_variant(unit, f, force, dry):
    src_dir = os.path.join(UNITS, unit)
    dst_dir = os.path.join(UNITS, f"{unit}_{tag(f)}")
    rel = os.path.relpath(dst_dir, ROOT)
    if os.path.exists(os.path.join(dst_dir, "arch.yaml")) and not force:
        print(f"keep    {rel} (exists; --force to rewrite)")
        return
    text = open(os.path.join(src_dir, "arch.yaml")).read()
    new = scale_dram_bandwidth(text, f)
    old_bw = [m.group(2) for m in map(BW_RE.match, text.splitlines()) if m]
    new_bw = [m.group(2) for m in map(BW_RE.match, new.splitlines()) if m]
    print(f"{'would ' if dry else ''}write {rel}/arch.yaml  "
          f"DRAM bandwidth {old_bw[0]} -> {new_bw[0]}")
    if dry:
        return
    os.makedirs(dst_dir, exist_ok=True)
    with open(os.path.join(dst_dir, "arch.yaml"), "w") as fh:
        fh.write(new)
    for name in EXTRA_FILES:
        p = os.path.join(src_dir, name)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(dst_dir, name))


def write_designs_file(dry):
    tags = sorted({os.path.basename(p)[len("leaf_homogeneous_"):]
                   for p in glob.glob(os.path.join(UNITS, "leaf_homogeneous_bwx*"))})
    lines = [
        "# DRAM-bandwidth sweep designs, written by run_scripts/make_bw_variants.py.",
        "# Do not edit by hand; rerun the script. One group per bandwidth factor,",
        "# each with its own homogeneous baseline (homogeneous_<tag>).",
        "root: ../hhp_units_genai",
        "outputs: outputs",
        "designs:",
    ]
    for t in tags:
        for d, (hi, lo) in DESIGNS.items():
            if lo is None:
                lines += [f"  {d}_{t}:",
                          f"    units: {{high: {hi}_{t}}}",
                          "    unit_map: {low: high}",
                          "    monolithic: true"]
            else:
                lines += [f"  {d}_{t}:",
                          f"    units: {{high: {hi}_{t}, low: {lo}_{t}}}"]
        lines.append("")
    rel = os.path.relpath(DESIGNS_OUT, ROOT)
    print(f"{'would ' if dry else ''}write {rel} (groups: {', '.join(tags) or 'none'})")
    if not dry:
        with open(DESIGNS_OUT, "w") as fh:
            fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("factors", nargs="*", type=float, default=[0.5, 2.0])
    ap.add_argument("--force", action="store_true", help="rewrite existing variants")
    ap.add_argument("--dry-run", action="store_true", help="only print what would happen")
    args = ap.parse_args()
    if any(f <= 0 for f in args.factors):
        sys.exit("factors must be positive")
    if 1.0 in args.factors:
        print("note: factor 1 is the default designs; skipped")
    units = [u for pair in DESIGNS.values() for u in pair if u]
    for f in args.factors:
        if f == 1.0:
            continue
        for u in units:
            make_variant(u, f, args.force, args.dry_run)
    write_designs_file(args.dry_run)


if __name__ == "__main__":
    main()
