"""Audit array use across EVERY design and workload, baseline included (read-only).

    python3 run_scripts/audit_util.py results_check            # summary table
    python3 run_scripts/audit_util.py results_check --ops      # + worst ops

From each <workload>_<design>_ops.csv written by hhp_wrapper.py. An op is
FLAGGED when it is compute-bound (no bandwidth stall: throttling >= 0.99),
has real reuse (op_per_byte >= 4, i.e. not element-wise), and uses < 80% of
its array. For each workload / design / phase (prefill, decode):
  share  = flagged ops' cycles / all op cycles in that phase (busy time)
  excess = flagged cycles x (1 - util / 0.95) / all cycles   (rough upper
           estimate of time lost; memory time may cap the real saving)
"""
import csv
import glob
import os
import sys
from collections import defaultdict

d = sys.argv[1] if len(sys.argv) > 1 else "results_check"
show_ops = "--ops" in sys.argv
UTIL_MAX, OPB_MIN, THR_MIN, REF = 0.80, 4.0, 0.99, 0.95


def phase(r):
    t = (r["graph"] + " " + r["layer"]).lower()
    if "pre" in t or "prefill" in t or "encoder" in t:
        return "prefill"
    if "dec" in t:
        return "decode"
    return r["graph"]


rows_out, worst = [], []
for f in sorted(glob.glob(os.path.join(d, "*_ops.csv"))):
    name = os.path.basename(f)[:-len("_ops.csv")]
    tot, flg, exc = defaultdict(float), defaultdict(float), defaultdict(float)
    for r in csv.DictReader(open(f)):
        ph = phase(r)
        cyc = float(r["cycles_each"]) * float(r["executions"])
        tot[ph] += cyc
        u, thr, opb = float(r["utilization"]), float(r["throttling"]), float(r["op_per_byte"])
        if thr >= THR_MIN and opb >= OPB_MIN and u < UTIL_MAX:
            flg[ph] += cyc
            exc[ph] += cyc * max(0.0, 1 - u / REF)
            worst.append((cyc * max(0.0, 1 - u / REF), name, ph, r["op"], r["unit"], u))
    for ph in sorted(tot):
        if tot[ph]:
            rows_out.append((name, ph, flg[ph] / tot[ph], exc[ph] / tot[ph]))

print(f"{'workload_design':42s} {'phase':8s} {'flagged':>8s} {'excess':>8s}")
for name, ph, s, e in rows_out:
    mark = "  <==" if e >= 0.05 else ""
    print(f"{name:42s} {ph:8s} {s:8.1%} {e:8.1%}{mark}")
print("\nflagged = share of that phase's busy cycles in compute-bound ops below 80% array use")
print("excess  = rough share of that phase's time lost to under-fill (upper estimate); <== marks >= 5%")
if show_ops:
    print("\nworst ops (by estimated cycles lost):")
    for lost, name, ph, op, unit, u in sorted(worst, reverse=True)[:30]:
        print(f"  {name:38s} {ph:8s} {op:8s} {unit:5s} util {u:5.1%}")
