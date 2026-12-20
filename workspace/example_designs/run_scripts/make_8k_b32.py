"""10 Dec: Llama-3.1-8B at batch 32 with an 8k prompt (decode context 8,704).

    python3 run_scripts/make_8k_b32.py

Decode attention from layer_shapes/llama31-8b-8k-low (batch 1, context 8,704), scaled to
batch 32 with the make_batched.py rules: L, A -> G *= 32 (each request's own KV cache);
SM -> P *= 32. Decode projections, RoPE and activation reuse the batch-32 shapes
(L8B32_*_d; they do not depend on context). Prefill reuses the 8k prefill shapes
(L8K_*_p). Window as in the 3k batch-32 study: 32 prefills + 1,000 decode steps of
batch 32. Writes layer_shapes/llama31-8b-8k-decode-b32/ and
hhp_graphs/llama31_8b_8k_b32_serve_{concurrent,serial}.yaml.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
LS, GR = os.path.join(ROOT, "layer_shapes"), os.path.join(ROOT, "hhp_graphs")
B = 32
src, dst = os.path.join(LS, "llama31-8b-8k-low"), os.path.join(LS, "llama31-8b-8k-decode-b32")
os.makedirs(dst, exist_ok=True)

for op in ("L", "SM", "A"):
    text = open(os.path.join(src, f"L8K_{op}_d.yaml")).read()
    mi = re.search(r"instance:\s*\{([^}]*)\}", text)
    inst = {k.strip(): int(v) for k, v in (kv.split(":") for kv in mi.group(1).split(","))}
    if op in ("L", "A"):
        inst["G"] = inst.get("G", 1) * B
    else:
        inst["P"] = inst.get("P", 1) * B
    body = ", ".join(f"{k}: {v}" for k, v in inst.items())
    out = text[:mi.start()] + f"instance: {{{body}}}" + text[mi.end():]
    out = out.replace("{{include_text('../problem_base.yaml')}}\n",
                      "{{include_text('../problem_base.yaml')}}\n"
                      f"# BATCH {B} (10 Dec, make_8k_b32.py): derived from L8K_{op}_d.\n", 1)
    open(os.path.join(dst, f"L8KB{B}_{op}_d.yaml"), "w").write(out)
    print(f"  wrote L8KB{B}_{op}_d: {inst}")

conc = open(os.path.join(GR, "llama31_8b_8k_serve_concurrent.yaml")).read()
layers = conc[re.search(r"^layers:", conc, re.M).start():conc.index("\ngraphs:")]
for op in ("L", "SM", "A"):
    layers = re.sub(rf"stats: L8K_{op}_d\b", f"stats: L8KB{B}_{op}_d", layers)
for op in ("Q", "K", "ROPE", "F1", "ACT", "F2"):
    layers = re.sub(rf"stats: L8_{op}_d\b", f"stats: L8B{B}_{op}_d", layers)
assert "L8_" not in layers.split("decode8k")[1], "unconverted decode stats"
head = (f"# Llama-3.1-8B, 8k prompt, batch {B} (make_8k_b32.py, 10 Dec): {B} prefills + 1000\n"
        f"# decode steps of batch {B} at context 8704. Run the wrapper with --fused.\n\n")
cg = ("\ngraphs:\n  - name: prefill\n    segments:\n"
      f"      - {{pattern: [prefill8k], repeat: {32 * B}, tag: prefill}}\n"
      "  - name: decode\n    segments:\n"
      "      - {pattern: [decode8k], repeat: 32000, tag: decode, step: 32}\n")
sg = ("\ngraphs:\n  - name: serve\n    segments:\n"
      f"      - {{pattern: [prefill8k], repeat: {32 * B}, tag: prefill}}\n"
      "      - {pattern: [decode8k], repeat: 32000, tag: decode, step: 32}\n")
open(os.path.join(GR, f"llama31_8b_8k_b{B}_serve_concurrent.yaml"), "w").write(head + layers + cg)
open(os.path.join(GR, f"llama31_8b_8k_b{B}_serve_serial.yaml"), "w").write(head + layers + sg)
print("  wrote llama31_8b_8k_b32_serve_concurrent.yaml / _serial.yaml")
