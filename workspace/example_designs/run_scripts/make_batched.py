"""6 Dec: batched-decode study (B = 32) for Llama-3.1-8B and DeepSeek-V3.

    python3 run_scripts/make_batched.py [--batch 32]

Serving window at batch B: B prefills (one per request that arrives; in steady state
B requests finish every 1000 decode steps when each generates 1000 tokens) and 1000
decode steps of batch B, for every configuration. B = 1 is the main evaluation.

Decode shapes are derived from the batch-1 decode files (layer_shapes/<model>-decode):
  attention over each request's own KV cache (L, A):  G *= B (G = B if absent)
  softmax (SM):                                       P *= B
  everything else (projections, FFN, element-wise,
  MLA ABS/VUP, router, shared expert):                P *= B
  DeepSeek routed experts (E1, EACT, E2): B x 8 / 256 tokens per expert; if that is
  >= 1, all 256 experts are active with P = B*8/256 tokens each, else B*8 experts
  with 1 token. At B = 32: 256 experts x 1 token -> shape unchanged, batch-1 results
  reused, only the graph count changes (8 -> 256).
Prefill shapes and results are unchanged (reused).
Writes layer_shapes/<model>-decode-b<B>/ and hhp_graphs/<g>_b<B>_serve_{concurrent,serial}.yaml.
"""
import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
LS = os.path.join(ROOT, "layer_shapes")
GR = os.path.join(ROOT, "hhp_graphs")

MODELS = {   # graph name: (decode folder, stats prefix)
    "llama31_8b": ("llama31-8b-decode", "L8"),
    "deepseek_v3": ("deepseek-v3-decode", "DS3"),
    # 9 Dec: Mamba-2. SU/SY act on each request's own state (like L/A on its own KV
    # cache): G *= B. IN, CONV, GATE, OUT share weights across requests: P *= B.
    "mamba2_2p7b": ("mamba2-2.7b-decode", "MB2"),
}
PER_REQUEST = ("L", "A", "SU", "SY")   # scaled along G (independent per request)
EXPERT_OPS = {"E1", "EACT", "E2"}
ROUTED, TOP_K = 256, 8


def scale(op, inst, B):
    inst = dict(inst)
    if op in PER_REQUEST:
        inst["G"] = inst.get("G", 1) * B
    else:
        inst["P"] = inst.get("P", 1) * B
    return inst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    # 9 Dec: --models picks which to (re)write; default keeps the original two
    ap.add_argument("--models", default="llama31_8b,deepseek_v3")
    a = ap.parse_args()
    B = a.batch
    for g in a.models.split(","):
        folder, pre = MODELS[g]
        src = os.path.join(LS, folder)
        dst = os.path.join(LS, f"{folder}-b{B}")
        os.makedirs(dst, exist_ok=True)
        newname = {}      # old stats name -> new stats name (unchanged shapes keep theirs)
        expert_count, expert_p = None, None
        if pre == "DS3":
            per = B * TOP_K / ROUTED
            if per >= 1:
                expert_count, expert_p = ROUTED, int(per)
            else:
                expert_count, expert_p = B * TOP_K, 1
        for f in sorted(os.listdir(src)):
            m = re.match(rf"{pre}_(\w+)_d\.yaml$", f)
            if not m:
                continue
            op = m.group(1)
            text = open(os.path.join(src, f)).read()
            mi = re.search(r"instance:\s*\{([^}]*)\}", text)
            inst = {k.strip(): int(v) for k, v in (kv.split(":") for kv in mi.group(1).split(","))}
            if op in EXPERT_OPS and expert_p is not None:
                new = dict(inst, P=inst.get("P", 1) * expert_p)
                if new == inst:
                    print(f"  {pre}_{op}_d: shape unchanged at B={B} (reused, count {expert_count})")
                    continue
            else:
                new = scale(op, inst, B)
            name = f"{pre}B{B}_{op}_d"
            body = ", ".join(f"{k}: {v}" for k, v in new.items())
            out = text[:mi.start()] + f"instance: {{{body}}}" + text[mi.end():]
            out = out.replace("{{include_text('../problem_base.yaml')}}\n",
                              "{{include_text('../problem_base.yaml')}}\n"
                              f"# BATCH {B} (6 Dec, make_batched.py): derived from {pre}_{op}_d.\n", 1)
            open(os.path.join(dst, name + ".yaml"), "w").write(out)
            newname[f"{pre}_{op}_d"] = name
            print(f"  wrote {name}: {new}")

        # graphs: same layer templates, decode stats renamed, B prefills per window
        conc = open(os.path.join(GR, f"{g}_serve_concurrent.yaml")).read()
        start = re.search(r"^layers:", conc, re.M).start()
        layers = conc[start:conc.index("\ngraphs:")]
        for old, new in newname.items():
            layers = re.sub(rf"stats: {old}\b", f"stats: {new}", layers)
        if expert_count is not None:
            layers = re.sub(r"(stats: DS3_(?:E1|EACT|E2)_d,\s*count:\s*)\d+", rf"\g<1>{expert_count}", layers)
        if pre == "L8":
            pre_pat, dec_pat, dec_rep, step = '[prefill]', '[decode]', 32000, 32
            pre_rep = 32 * B
        elif pre == "MB2":
            pre_pat, dec_pat, dec_rep, step = '[prefill]', '[decode]', 64000, 64
            pre_rep = 64 * B
        else:
            pre_pat, dec_pat, dec_rep, step = '["dense_pre*3", "moe_pre*58"]', '["dense_dec*3", "moe_dec*58"]', 1000, 1
            pre_rep = B
        head = (f"# {g} serving at batch {B} (make_batched.py, 6 Dec): {B} prefills (one per\n"
                f"# arriving request) + 1000 decode steps of batch {B}. Decode stats from\n"
                f"# layer_shapes/{folder}-b{B}; prefill stats unchanged.\n\n")
        cg = (f"\ngraphs:\n  - name: prefill\n    segments:\n"
              f"      - {{pattern: {pre_pat}, repeat: {pre_rep}, tag: prefill}}\n"
              f"  - name: decode\n    segments:\n"
              f"      - {{pattern: {dec_pat}, repeat: {dec_rep}, tag: decode, step: {step}}}\n")
        sg = (f"\ngraphs:\n  - name: serve\n    segments:\n"
              f"      - {{pattern: {pre_pat}, repeat: {pre_rep}, tag: prefill}}\n"
              f"      - {{pattern: {dec_pat}, repeat: {dec_rep}, tag: decode, step: {step}}}\n")
        open(os.path.join(GR, f"{g}_b{B}_serve_concurrent.yaml"), "w").write(head + layers + cg)
        open(os.path.join(GR, f"{g}_b{B}_serve_serial.yaml"), "w").write(head + layers + sg)
        print(f"  wrote {g}_b{B}_serve_concurrent.yaml / _serial.yaml")


if __name__ == "__main__":
    main()
