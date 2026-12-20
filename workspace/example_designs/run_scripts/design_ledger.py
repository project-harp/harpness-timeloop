"""Design ledger: what every design ACTUALLY runs with, read from the files (read-only).

    python3 run_scripts/design_ledger.py > logs/design_ledger.md

For every design in hhp_graphs/designs_genai.yaml and designs_encoder.yaml: the unit
folders it uses and, per unit, MACs, DRAM bandwidth, L2 / L1 / RF sizes, the spatial
limits (factors_only, permutation), plus design-level settings (monolithic, unit_map,
dram_energy_scale). Nothing is restated by hand; every value comes from the arch files.
"""
import os
import sys

import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


class L(yaml.SafeLoader):
    pass


for tag in ("!Container", "!Component", "!Parallel", "!Hierarchical"):
    L.add_constructor(tag, lambda loader, node: loader.construct_mapping(node, deep=True))


def unit_info(path):
    a = yaml.load(open(path), Loader=L)["architecture"]["nodes"]
    macs, out = 1, {"dram_bw": None, "mem": [], "limits": []}
    for n in a:
        name, attrs = n.get("name"), n.get("attributes", {}) or {}
        sp = n.get("spatial") or {}
        if sp:
            macs *= int(sp.get("meshX", 1)) * int(sp.get("meshY", 1))
        if name == "DRAM":
            out["dram_bw"] = attrs.get("read_bandwidth")
        elif "depth" in attrs and "width" in attrs and name not in ("DRAM",):
            kb = attrs["depth"] * attrs["width"] / 8 / 1024
            out["mem"].append(f"{name} {kb:,.1f} KiB")
        lim = ((n.get("constraints") or {}).get("spatial") or {})
        if lim:
            s = f"{name}{'[' + str(sp.get('meshX', 1)) + 'x' + str(sp.get('meshY', 1)) + ']' if sp else ''}: {lim.get('factors_only')}"
            if lim.get("permutation"):
                s += f" perm {lim['permutation']} split {lim.get('split')}"
            out["limits"].append(s)
    out["macs"] = macs
    return out


def ledger(designs_file):
    spec = yaml.safe_load(open(os.path.join(ROOT, designs_file)))
    root = os.path.normpath(os.path.join(ROOT, os.path.dirname(designs_file), spec.get("root", ".")))
    print(f"\n## {designs_file}  (units in {os.path.relpath(root, ROOT)})\n")
    for d, cfg in spec["designs"].items():
        extra = {k: v for k, v in cfg.items() if k != "units"}
        print(f"### {d}" + (f"  {extra}" if extra else ""))
        total_macs, total_bw = 0, 0
        for role, folder in cfg["units"].items():
            p = os.path.join(root, folder, "arch.yaml")
            if not os.path.exists(p):
                print(f"- **{role}**: {folder}  MISSING arch.yaml")
                continue
            u = unit_info(p)
            total_macs += u["macs"]
            total_bw += u["dram_bw"] or 0
            print(f"- **{role}**: `{folder}`  MACs {u['macs']:,}  DRAM BW {u['dram_bw']}  "
                  f"{'; '.join(u['mem'])}")
            for s in u["limits"]:
                print(f"    - {s}")
        print(f"- total MACs {total_macs:,}, sum of DRAM BW {total_bw}\n")


if __name__ == "__main__":
    for f in ("hhp_graphs/designs_genai.yaml", "hhp_graphs/designs_encoder.yaml"):
        ledger(f)
