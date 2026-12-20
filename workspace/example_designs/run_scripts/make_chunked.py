#!/usr/bin/env python3
"""Write layer shapes and graphs for the 8k chunked-prefill study.

    python3 run_scripts/make_chunked.py --dry-run     # print shapes and sizes only
    python3 run_scripts/make_chunked.py               # write files
    python3 run_scripts/make_chunked.py --force       # overwrite existing files

Scenario:
  - new request: prompt 8,192 tokens, chunk 512 (16 chunks);
  - in-flight request: decode context 8,704 (= 8,192 + 512), 500 tokens;
  - chunked: each iteration fuses one 512-token chunk with one decode token
    of the in-flight request (linear ops at 513 tokens); 16 iterations emit
    16 tokens, then 484 decode-only tokens;
  - HARP designs use attention offload: fused linear ops and the chunk's
    attention on high, the decode token's attention on low, concurrently;
  - non-chunked baseline at the same 8k: full prefill, then decode
    (serial for homogeneous, concurrent prefill/decode for HARP);
  - run the wrapper with --fused (long context must be fused).

Writes only NEW files, never read by run_batch.sh:
  layer_shapes/<model>-8k-high/   run on the 3 high units + homogeneous
  layer_shapes/<model>-8k-low/    run on the 3 low units + homogeneous
  hhp_graphs/<g>_8k_serve_serial.yaml, _8k_serve_concurrent.yaml, _8k_chunked.yaml

Every shape's three tensors (Weights C*M*G, Inputs C*P*G, Outputs M*P*G) are
summed and checked against the DRAM depth (2,000,000,000 words); a shape
that would not fit stops the script.

Models: llama31-8b, deepseek-v3, mamba2-2.7b (default: all three).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # example_designs
SHAPES = os.path.join(ROOT, "layer_shapes")
GRAPHS = os.path.join(ROOT, "hhp_graphs")
DRAM_DEPTH = 2_000_000_000

PROMPT, CHUNK, CTX, TOKENS = 8192, 512, 8704, 500
N_CHUNKS = PROMPT // CHUNK                         # 16
FUSED_P = CHUNK + 1                                # 512 chunk tokens + 1 decode token
ONCHIP = {"QK": "[Outputs]", "smax": "[Inputs, Outputs]", "AttnV": "[Inputs]"}
# Chunk attention is run in Timeloop only for these chunks (decided 26 Nov to
# save time); the graphs interpolate the others linearly in key count between
# the nearest sampled chunks (cycles are exactly linear in keys for these
# compute-bound shapes; energy per MAC within mapper noise).
SAMPLED = (1, 4, 8, 12, 16)


def chunk_ref(i):
    """(measured chunk a, interpolation target b or None, weight w) for chunk i:
    cost(i) = (1 - w) * cost(a) + w * cost(b)."""
    if i in SAMPLED:
        return i, None, 0.0
    a = max(s for s in SAMPLED if s < i)
    b = min(s for s in SAMPLED if s > i)
    return a, b, (i - a) / (b - a)


def tensor_sizes(d):
    C, M, P, G = d.get("C", 1), d.get("M", 1), d.get("P", 1), d.get("G", 1)
    R = d.get("R", 1)
    return C * M * R * G, C * P * G, M * P * G     # Weights, Inputs, Outputs


class Shapes:
    def __init__(self):
        self.items = []                            # (folder, name, dims, comment)

    def add(self, folder, name, dims, comment):
        w, i, o = tensor_sizes(dims)
        if w + i + o > DRAM_DEPTH:
            sys.exit(f"{folder}/{name}: tensors {w + i + o:,} > DRAM depth {DRAM_DEPTH:,}")
        self.items.append((folder, name, dims, comment))
        return name

    def write(self, dry, force):
        print(f"{'folder/name':<40}{'C':>7}{'M':>7}{'P':>8}{'G':>5}   W+I+O (M words)")
        for folder, name, dims, comment in self.items:
            w, i, o = tensor_sizes(dims)
            print(f"{folder + '/' + name:<40}{dims.get('C', 1):>7}{dims.get('M', 1):>7}"
                  f"{dims.get('P', 1):>8}{dims.get('G', 1):>5}   {(w + i + o) / 1e6:9.1f}")
            if dry:
                continue
            d = os.path.join(SHAPES, folder)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, name + ".yaml")
            if os.path.exists(path) and not force:
                continue
            inst = ", ".join(f"{k}: {v}" for k, v in dims.items())
            body = "".join(f"# {line}\n" for line in comment.splitlines())
            with open(path, "w") as fh:
                fh.write("{{include_text('../problem_base.yaml')}}\n" + body +
                         "problem:\n  <<<: *problem_base\n  instance: {" + inst + "}\n")
        print(f"{len(self.items)} shapes" + (" (dry run, nothing written)" if dry else ""))


def op(name, deps, unit, stats, count=None, onchip=None, interp=None):
    s = f"      - {{name: {name}, deps: [{', '.join(deps)}], unit: {unit}, stats: {stats}"
    if count:
        s += f", count: {count}"
    if onchip:
        s += f", onchip: {onchip}"
    if interp:
        s += f", interp: [{interp[0]}, {interp[1]:.4g}]"
    return s + "}"


def write_graph(path, header, layers, graphs, dry, force):
    rel = os.path.relpath(path, ROOT)
    if dry:
        print(f"would write {rel}")
        return
    if os.path.exists(path) and not force:
        print(f"keep  {rel} (exists; --force to rewrite)")
        return
    lines = ["".join(f"# {l}\n" for l in header.splitlines()), "layers:"]
    for lname, ops in layers:
        lines += [f"  {lname}:", "    ops:"] + ops + [""]
    lines.append("graphs:")
    lines += graphs
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"write {rel}")


# ---------------------------------------------------------------------------
# Llama-3.1-8B: d 4096, 32 query heads, 8 KV heads (4 per group, folded into
# P), head dim 128, FFN 14336, 32 layers. Same conventions as
# layer_shapes/llama31-8b-*: element-wise ops as reduction-free matrix ops
# (C = 1, M = width, P = rows).
# ---------------------------------------------------------------------------
def llama31_8b(sh):
    H, L, D, KV, HD, FF, NL = "llama31-8b-8k-high", "llama31-8b-8k-low", 4096, 8, 128, 14336, 32
    QPG = 32 // KV                                 # query heads per KV group
    pre = "L8K_"
    # chunk iteration, fused linear ops (512 chunk tokens + 1 decode token)
    t = f"chunked prefill iteration ({CHUNK} chunk tokens + 1 decode token = {FUSED_P})"
    sh.add(H, pre + "Q_c", {"C": D, "M": D, "P": FUSED_P}, f"Llama-3.1-8B {t}, Q (and output) projection 4096 -> 4096")
    sh.add(H, pre + "K_c", {"C": D, "M": KV * HD, "P": FUSED_P}, f"Llama-3.1-8B {t}, K (and V) projection 4096 -> 8 KV heads x 128")
    sh.add(H, pre + "ROPE_c", {"C": 1, "M": (32 + KV) * HD, "P": FUSED_P},
           f"Llama-3.1-8B {t}, RoPE on Q and K, element-wise (C = 1, M = 40 heads x 128)")
    sh.add(H, pre + "F1_c", {"C": D, "M": FF, "P": FUSED_P}, f"Llama-3.1-8B {t}, FFN gate or up 4096 -> 14336")
    sh.add(H, pre + "ACT_c", {"C": 1, "M": FF, "P": FUSED_P}, f"Llama-3.1-8B {t}, SiLU(gate) * up, element-wise")
    sh.add(H, pre + "F2_c", {"C": FF, "M": D, "P": FUSED_P}, f"Llama-3.1-8B {t}, FFN down 14336 -> 4096")
    # chunk attention, chunk i attends to keys 1 .. 512 i (causal mask within
    # the chunk ignored: the chunk's own 512 keys counted in full)
    for i in SAMPLED:
        k = CHUNK * i
        c = f"Llama-3.1-8B chunked prefill, chunk {i} of {N_CHUNKS}: {CHUNK} queries over {k} keys"
        sh.add(H, f"{pre}L_c{i:02d}", {"C": HD, "M": k, "P": QPG * CHUNK, "G": KV},
               c + f", QK^T (G = 8 KV groups, 4 query heads folded into P)")
        sh.add(H, f"{pre}SM_c{i:02d}", {"C": 1, "M": k, "P": 32 * CHUNK},
               c + ", softmax, element-wise (M = keys, P = 32 heads x queries)")
        sh.add(H, f"{pre}A_c{i:02d}", {"C": k, "M": HD, "P": QPG * CHUNK, "G": KV}, c + ", AttnV")
    # non-chunked 8k prefill; attention split into 2 halves (count 2) to fit DRAM
    t = f"8k prefill ({PROMPT} tokens, not chunked)"
    sh.add(H, pre + "Q_p", {"C": D, "M": D, "P": PROMPT}, f"Llama-3.1-8B {t}, Q (and output) projection")
    sh.add(H, pre + "K_p", {"C": D, "M": KV * HD, "P": PROMPT}, f"Llama-3.1-8B {t}, K (and V) projection")
    sh.add(H, pre + "ROPE_p", {"C": 1, "M": (32 + KV) * HD, "P": PROMPT}, f"Llama-3.1-8B {t}, RoPE, element-wise")
    sh.add(H, pre + "F1_p", {"C": D, "M": FF, "P": PROMPT}, f"Llama-3.1-8B {t}, FFN gate or up")
    sh.add(H, pre + "ACT_p", {"C": 1, "M": FF, "P": PROMPT}, f"Llama-3.1-8B {t}, SiLU(gate) * up, element-wise")
    sh.add(H, pre + "F2_p", {"C": FF, "M": D, "P": PROMPT}, f"Llama-3.1-8B {t}, FFN down")
    sh.add(H, pre + "L_p", {"C": HD, "M": PROMPT, "P": QPG * PROMPT, "G": KV // 2},
           f"Llama-3.1-8B {t}, QK^T for 4 of the 8 KV groups (run with count 2 to fit DRAM)")
    sh.add(H, pre + "SM_p", {"C": 1, "M": PROMPT, "P": 16 * PROMPT},
           f"Llama-3.1-8B {t}, softmax for 16 of the 32 heads (count 2), element-wise")
    sh.add(H, pre + "A_p", {"C": PROMPT, "M": HD, "P": QPG * PROMPT, "G": KV // 2},
           f"Llama-3.1-8B {t}, AttnV for 4 of the 8 KV groups (count 2)")
    # decode attention at context 8704 (decode linear ops reuse L8_*_d)
    c = f"Llama-3.1-8B decode at context {CTX}"
    sh.add(L, pre + "L_d", {"C": HD, "M": CTX, "P": QPG, "G": KV}, c + ", QK^T (G = 8, 4 query heads in P)")
    sh.add(L, pre + "SM_d", {"C": 1, "M": CTX, "P": 32}, c + ", softmax, element-wise (P = 32 heads)")
    sh.add(L, pre + "A_d", {"C": CTX, "M": HD, "P": QPG, "G": KV}, c + ", AttnV")

    def attn(u, sfx, cnt=None, prefix="", isfx=None, w=0.0):
        n = lambda x: prefix + x
        ip = lambda kind: [pre + kind + isfx, w] if isfx else None
        return [op(n("QK"), [n("rope")] if not prefix else ["rope"], u, pre + "L_" + sfx, cnt,
                   ONCHIP["QK"] if prefix else None, ip("L_")),
                op(n("smax"), [n("QK")], u, pre + "SM_" + sfx, cnt,
                   ONCHIP["smax"] if prefix else None, ip("SM_")),
                op(n("AttnV"), [n("smax"), "V"], u, pre + "A_" + sfx, cnt,
                   ONCHIP["AttnV"] if prefix else None, ip("A_"))]

    def chunk_attn(i):
        a, b, w = chunk_ref(i)
        return attn("high", f"c{a:02d}", isfx=f"c{b:02d}" if b else None, w=w)

    def block(u, lin, attn_ops, zo_deps):
        """One layer: projections, rope, attention ops, output proj, FFN."""
        q, k = lin["Q"], lin["K"]
        return ([op("Q", [], u, q), op("K", [], u, k), op("V", [], u, k),
                 op("rope", ["Q", "K"], u, lin["ROPE"])] + attn_ops +
                [op("Zo", zo_deps, u, q),
                 op("FC1a", ["Zo"], u, lin["F1"]), op("FC1b", ["Zo"], u, lin["F1"]),
                 op("act", ["FC1a", "FC1b"], u, lin["ACT"]), op("FC2", ["act"], u, lin["F2"])])

    dec_lin = {"Q": "L8_Q_d", "K": "L8_K_d", "ROPE": "L8_ROPE_d", "F1": "L8_F1_d",
               "ACT": "L8_ACT_d", "F2": "L8_F2_d"}
    pre_lin = {x: pre + x + "_p" for x in ("Q", "K", "ROPE", "F1", "ACT", "F2")}
    chk_lin = {x: pre + x + "_c" for x in ("Q", "K", "ROPE", "F1", "ACT", "F2")}
    decode8k = ("decode8k", block("low", dec_lin, attn("low", "d"), ["AttnV"]))
    prefill8k = ("prefill8k", block("high", pre_lin, attn("high", "p", 2), ["AttnV"]))
    chunks = [(f"chunk{i:02d}",
               block("high", chk_lin, chunk_attn(i) + attn("low", "d", prefix="d"),
                     ["AttnV", "dAttnV"]))
              for i in range(1, N_CHUNKS + 1)]

    common = (f"Llama-3.1-8B, 8k chunked-prefill study (written by run_scripts/make_chunked.py;\n"
              f"do not edit by hand). Prompt {PROMPT} tokens; in-flight decode at context {CTX},\n"
              f"{TOKENS} tokens. Shapes: layer_shapes/llama31-8b-8k-high (L8K_*_c, _cNN, _p) and\n"
              f"-8k-low (L8K_*_d); decode linear ops reuse L8_*_d. Run the wrapper with --fused.\n"
              f"Use with designs_genai.yaml.")
    dec_seg = lambda n: f"{{pattern: [decode8k], repeat: {n * NL}, tag: decode, step: {NL}}}"
    write_graph(os.path.join(GRAPHS, "llama31_8b_8k_serve_serial.yaml"),
                common + "\nNon-chunked, homogeneous baseline: prefill, then decode (monolithic).",
                [prefill8k, decode8k],
                ["  - name: serve", "    segments:",
                 f"      - {{pattern: [prefill8k], repeat: {NL}, tag: prefill}}",
                 f"      - {dec_seg(TOKENS)}"], *flags)
    write_graph(os.path.join(GRAPHS, "llama31_8b_8k_serve_concurrent.yaml"),
                common + "\nNon-chunked, HARP designs: prefill on high and decode on low, concurrently.",
                [prefill8k, decode8k],
                ["  - name: prefill", "    segments:",
                 f"      - {{pattern: [prefill8k], repeat: {NL}, tag: prefill}}",
                 "  - name: decode", "    segments:", f"      - {dec_seg(TOKENS)}"], *flags)
    write_graph(os.path.join(GRAPHS, "llama31_8b_8k_chunked.yaml"),
                common + "\nChunked: 16 iterations, each one 512-token chunk fused with one decode\n"
                "token (linear ops at 513 tokens on high; chunk attention on high; the decode\n"
                "token's attention, dQK/dsmax/dAttnV, on low: attention offload), then the\n"
                "remaining decode-only tokens on low. On the homogeneous design (unit_map\n"
                "low -> high) everything runs on its one unit. Use as both --graph and\n"
                "--baseline-graph.",
                chunks + [decode8k],
                ["  - name: serve", "    segments:"] +
                [f"      - {{pattern: [chunk{i:02d}], repeat: {NL}, tag: prefill, step: {NL}}}"
                 for i in range(1, N_CHUNKS + 1)] +
                [f"      - {dec_seg(TOKENS - N_CHUNKS)}"], *flags)


# ---------------------------------------------------------------------------
# DeepSeek-V3: d 7168, 61 layers (3 dense + 58 MoE), 128 heads, Q latent 1536,
# KV latent 512 + 64 RoPE = 576, head dim 128 (+64 RoPE in QK), experts 2048
# wide, 256 routed (8 active) + 1 shared, dense FFN 18432. Conventions as in
# layer_shapes/deepseek-v3-*: prefill attention non-absorbed (here with the
# prefix's expanded K/V cached), decode absorbed over the 576-wide latent.
# ---------------------------------------------------------------------------
def deepseek_v3(sh):
    H, L, pre = "deepseek-v3-8k-high", "deepseek-v3-8k-low", "D3K_"
    D, QL, KVL, NH, FF, EW, NE, ACT_E = 7168, 1536, 576, 128, 18432, 2048, 256, 8
    ND, NM = 3, 58

    def linear_set(tag, P, desc, kvb_P):
        e_tok = max(1, round(P * ACT_E / NE))
        s = {}
        for k, dims, what in [
            ("QA", {"C": D, "M": QL}, "Q down-projection 7168 -> 1536"),
            ("QB", {"C": QL, "M": NH * 192}, "Q up-projection 1536 -> 128 heads x 192"),
            ("KVA", {"C": D, "M": KVL}, "KV down-projection 7168 -> 576 (cached latent + RoPE key)"),
            ("ROPE", {"C": 1, "M": NH * 64 + 64}, "RoPE on decoupled parts (128 x 64 + 64), element-wise"),
            ("D", {"C": NH * 128, "M": D}, "output projection 128 x 128 -> 7168"),
            ("RT", {"C": D, "M": NE}, "MoE router 7168 -> 256"),
            ("S1", {"C": D, "M": EW}, "shared expert gate or up 7168 -> 2048"),
            ("SACT", {"C": 1, "M": EW}, "shared expert SiLU(gate) * up, element-wise"),
            ("S2", {"C": EW, "M": D}, "shared expert down 2048 -> 7168"),
            ("F1", {"C": D, "M": FF}, "dense FFN gate or up 7168 -> 18432"),
            ("ACT", {"C": 1, "M": FF}, "dense FFN SiLU(gate) * up, element-wise"),
            ("F2", {"C": FF, "M": D}, "dense FFN down 18432 -> 7168")]:
            s[k] = sh.add(H, f"{pre}{k}_{tag}", dict(dims, P=P), f"DeepSeek-V3 {desc}, {what}")
        s["KVB"] = sh.add(H, f"{pre}KVB_{tag}", {"C": 512, "M": NH * 256, "P": kvb_P},
                          f"DeepSeek-V3 {desc}, KV up-projection 512 -> 128 heads x (128 K + 128 V), "
                          f"{kvb_P} new tokens")
        for k, dims, what in [("E1", {"C": D, "M": EW}, "gate or up 7168 -> 2048"),
                              ("EACT", {"C": 1, "M": EW}, "SiLU(gate) * up, element-wise"),
                              ("E2", {"C": EW, "M": D}, "down 2048 -> 7168")]:
            s[k] = sh.add(H, f"{pre}{k}_{tag}", dict(dims, P=e_tok),
                          f"DeepSeek-V3 {desc}, one routed expert's {what}; {P} tokens x 8 / 256 "
                          f"~ {e_tok} per expert (even routing), run with count 256")
        return s

    chk = linear_set("c", FUSED_P, f"chunked prefill iteration ({CHUNK} chunk + 1 decode token)", CHUNK)
    for i in SAMPLED:
        k = CHUNK * i
        c = f"DeepSeek-V3 chunked prefill, chunk {i} of {N_CHUNKS}: {CHUNK} queries over {k} keys"
        sh.add(H, f"{pre}L_c{i:02d}", {"C": 192, "M": k, "P": CHUNK, "G": NH},
               c + ", QK^T non-absorbed (head dim 192, G = 128 heads)")
        sh.add(H, f"{pre}SM_c{i:02d}", {"C": 1, "M": k, "P": NH * CHUNK},
               c + ", softmax, element-wise (P = 128 heads x queries)")
        sh.add(H, f"{pre}A_c{i:02d}", {"C": k, "M": 128, "P": CHUNK, "G": NH}, c + ", AttnV non-absorbed")
    full = linear_set("p", PROMPT, f"8k prefill ({PROMPT} tokens, not chunked)", PROMPT)
    t = f"DeepSeek-V3 8k prefill ({PROMPT} tokens, not chunked)"
    sh.add(H, pre + "L_p", {"C": 192, "M": PROMPT, "P": PROMPT, "G": NH // 8},
           t + ", QK^T for 16 of the 128 heads (run with count 8 to fit DRAM)")
    sh.add(H, pre + "SM_p", {"C": 1, "M": PROMPT, "P": (NH // 8) * PROMPT},
           t + ", softmax for 16 of the 128 heads (count 8), element-wise")
    sh.add(H, pre + "A_p", {"C": PROMPT, "M": 128, "P": PROMPT, "G": NH // 8},
           t + ", AttnV for 16 of the 128 heads (count 8)")
    c = f"DeepSeek-V3 decode (absorbed) at context {CTX}"
    sh.add(L, pre + "L_d", {"C": 576, "M": CTX, "P": NH}, c + ", QK^T over the cached 576-wide latent, 128 heads in P")
    sh.add(L, pre + "SM_d", {"C": 1, "M": CTX, "P": NH}, c + ", softmax, element-wise")
    sh.add(L, pre + "A_d", {"C": CTX, "M": 512, "P": NH}, c + ", AttnV over the 512-wide latent")

    dec = {k: f"DS3_{k}_d" for k in ("QA", "QB", "KVA", "ROPE", "ABS", "VUP", "D", "RT", "E1",
                                     "EACT", "E2", "S1", "SACT", "S2", "F1", "ACT", "F2")}

    def ffn(u, s, moe, e_count):
        if not moe:
            return [op("FC1a", ["Zo"], u, s["F1"]), op("FC1b", ["Zo"], u, s["F1"]),
                    op("act", ["FC1a", "FC1b"], u, s["ACT"]), op("FC2", ["act"], u, s["F2"])]
        return [op("router", ["Zo"], u, s["RT"]),
                op("E1a", ["router"], u, s["E1"], e_count), op("E1b", ["router"], u, s["E1"], e_count),
                op("eact", ["E1a", "E1b"], u, s["EACT"], e_count), op("E2", ["eact"], u, s["E2"], e_count),
                op("S1a", ["Zo"], u, s["S1"]), op("S1b", ["Zo"], u, s["S1"]),
                op("sact", ["S1a", "S1b"], u, s["SACT"]), op("S2", ["sact"], u, s["S2"])]

    def proj(u, s):
        return [op("QA", [], u, s["QA"]), op("QB", ["QA"], u, s["QB"]), op("KVA", [], u, s["KVA"]),
                op("rope", ["QB", "KVA"], u, s["ROPE"])]

    def prefill_attn(u, l, sm, a, cnt=None, interp=None):
        """interp = (l2, sm2, a2, w): interpolate toward another chunk's shapes."""
        ip = (lambda k: [interp[k], interp[3]]) if interp else (lambda k: None)
        return [op("KVB", ["KVA"], u, chk["KVB"] if l.endswith(tuple(f"c{i:02d}" for i in range(1, 17)))
                   else full["KVB"]),
                op("QK", ["rope", "KVB"], u, l, cnt, None, ip(0)),
                op("smax", ["QK"], u, sm, cnt, None, ip(1)),
                op("AttnV", ["smax", "KVB"], u, a, cnt, None, ip(2))]

    def decode_attn(u, p=""):
        oc = (lambda k: ONCHIP[k]) if p else (lambda k: None)
        return [op(p + "ABS", ["QB"], u, dec["ABS"]),
                op(p + "QK", [p + "ABS", "rope"], u, pre + "L_d", None, oc("QK")),
                op(p + "smax", [p + "QK"], u, pre + "SM_d", None, oc("smax")),
                op(p + "AttnV", [p + "smax", "KVA"], u, pre + "A_d", None, oc("AttnV")),
                op(p + "VUP", [p + "AttnV"], u, dec["VUP"])]

    def dec_layer(moe):
        return (proj("low", dec) + decode_attn("low") + [op("Zo", ["VUP"], "low", dec["D"])] +
                ffn("low", dec, moe, 8))

    def pre_layer(moe):
        return (proj("high", full) + prefill_attn("high", pre + "L_p", pre + "SM_p", pre + "A_p", 8) +
                [op("Zo", ["AttnV"], "high", full["D"])] + ffn("high", full, moe, 256))

    def chunk_layer(i, moe):
        a, b, w = chunk_ref(i)
        interp = (f"{pre}L_c{b:02d}", f"{pre}SM_c{b:02d}", f"{pre}A_c{b:02d}", w) if b else None
        return (proj("high", chk) +
                prefill_attn("high", f"{pre}L_c{a:02d}", f"{pre}SM_c{a:02d}", f"{pre}A_c{a:02d}",
                             interp=interp) +
                decode_attn("low", "d") + [op("Zo", ["AttnV", "dVUP"], "high", chk["D"])] +
                ffn("high", chk, moe, 256))

    dec_layers = [("dense_dec8k", dec_layer(False)), ("moe_dec8k", dec_layer(True))]
    pre_layers = [("dense_pre8k", pre_layer(False)), ("moe_pre8k", pre_layer(True))]
    chunk_layers = [l for i in range(1, N_CHUNKS + 1)
                    for l in ((f"dense_c{i:02d}", chunk_layer(i, False)),
                              (f"moe_c{i:02d}", chunk_layer(i, True)))]
    common = (f"DeepSeek-V3, 8k chunked-prefill study (written by run_scripts/make_chunked.py;\n"
              f"do not edit by hand). Prompt {PROMPT} tokens; in-flight decode at context {CTX},\n"
              f"{TOKENS} tokens. Shapes: layer_shapes/deepseek-v3-8k-high (D3K_*_c, _cNN, _p) and\n"
              f"-8k-low (D3K_*_d); other decode ops reuse DS3_*_d. 3 dense + 58 MoE layers per\n"
              f"token, in model order. Run the wrapper with --fused. Use with designs_genai.yaml.")
    per_tok = f'["dense_dec8k*{ND}", "moe_dec8k*{NM}"]'
    dec_seg = lambda n: f"{{pattern: {per_tok}, repeat: {n}, tag: decode, step: 1}}"
    pre_seg = f'{{pattern: ["dense_pre8k*{ND}", "moe_pre8k*{NM}"], repeat: 1, tag: prefill}}'
    write_graph(os.path.join(GRAPHS, "deepseek_v3_8k_serve_serial.yaml"),
                common + "\nNon-chunked, homogeneous baseline: prefill, then decode (monolithic).",
                pre_layers + dec_layers,
                ["  - name: serve", "    segments:", f"      - {pre_seg}", f"      - {dec_seg(TOKENS)}"],
                *flags)
    write_graph(os.path.join(GRAPHS, "deepseek_v3_8k_serve_concurrent.yaml"),
                common + "\nNon-chunked, HARP designs: prefill on high and decode on low, concurrently.",
                pre_layers + dec_layers,
                ["  - name: prefill", "    segments:", f"      - {pre_seg}",
                 "  - name: decode", "    segments:", f"      - {dec_seg(TOKENS)}"], *flags)
    write_graph(os.path.join(GRAPHS, "deepseek_v3_8k_chunked.yaml"),
                common + "\nChunked: 16 iterations, each a 512-token chunk fused with one decode token\n"
                "(fused linear ops, experts and chunk attention on high; the decode token's\n"
                "absorbed attention dABS..dVUP on low: attention offload), then the remaining\n"
                "decode-only tokens on low. Homogeneous (unit_map low -> high) runs all on one\n"
                "unit. Use as both --graph and --baseline-graph.",
                chunk_layers + dec_layers,
                ["  - name: serve", "    segments:"] +
                [f'      - {{pattern: ["dense_c{i:02d}*{ND}", "moe_c{i:02d}*{NM}"], repeat: 1, '
                 f'tag: prefill, step: 1}}' for i in range(1, N_CHUNKS + 1)] +
                [f"      - {dec_seg(TOKENS - N_CHUNKS)}"], *flags)


# ---------------------------------------------------------------------------
# Mamba-2 2.7B: d 2560, 64 layers, inner 5120, 80 heads x 64, state 128,
# 1 group, conv kernel 4, SSD chunk 256. Conventions as in
# layer_shapes/mamba2-2.7b-*. A 512-token chunk is two SSD chunks with the
# state carried in, so no shape depends on the chunk index. Decode is
# context-independent: the decode token reuses MB2_*_d (no -8k-low folder).
# ---------------------------------------------------------------------------
def mamba2_2p7b(sh):
    H, pre, NL, NHD = "mamba2-2.7b-8k-high", "M2K_", 64, 80

    def ssd_set(tag, P, n_ssd, desc):
        """IN, CONV, SSD ops over n_ssd 256-token chunks, GATE, OUT."""
        s = {}
        for k, dims, what in [
            ("IN", {"C": 2560, "M": 10576}, "input projection 2560 -> z, x, B, C, dt = 10576"),
            ("GATE", {"C": 1, "M": 5120}, "y * SiLU(z), element-wise"),
            ("OUT", {"C": 5120, "M": 2560}, "output projection 5120 -> 2560")]:
            s[k] = sh.add(H, f"{pre}{k}_{tag}", dict(dims, P=P[k] if isinstance(P, dict) else P),
                          f"Mamba-2 2.7B {desc}, {what}")
        toks = n_ssd * 256
        s["CONV"] = sh.add(H, f"{pre}CONV_{tag}", {"C": 1, "M": 1, "P": toks, "R": 4, "G": 5376},
                           f"Mamba-2 2.7B {desc}, causal depthwise conv (kernel 4) over 5376 channels, {toks} tokens")
        s["CB"] = sh.add(H, f"{pre}CB_{tag}", {"C": 128, "M": 256, "P": 256, "G": n_ssd},
                         f"Mamba-2 2.7B {desc}, SSD intra-chunk C x B^T, {n_ssd} chunks of 256 (G)")
        s["MASK"] = sh.add(H, f"{pre}MASK_{tag}", {"C": 1, "M": 256, "P": 256 * NHD * n_ssd},
                           f"Mamba-2 2.7B {desc}, SSD decay mask, element-wise, 80 heads x {n_ssd} chunks")
        s["YD"] = sh.add(H, f"{pre}YD_{tag}", {"C": 256, "M": 64, "P": 256, "G": n_ssd * NHD},
                         f"Mamba-2 2.7B {desc}, SSD intra-chunk output, G = {n_ssd} chunks x 80 heads")
        s["ST"] = sh.add(H, f"{pre}ST_{tag}", {"C": 256, "M": 64, "P": 128, "G": n_ssd * NHD},
                         f"Mamba-2 2.7B {desc}, SSD chunk states, G = {n_ssd} x 80")
        s["SCAN"] = sh.add(H, f"{pre}SCAN_{tag}", {"C": 1, "M": 128, "P": 64 * NHD * n_ssd},
                           f"Mamba-2 2.7B {desc}, SSD inter-chunk state carry, element-wise "
                           f"(incoming state included)")
        s["YO"] = sh.add(H, f"{pre}YO_{tag}", {"C": 128, "M": 64, "P": 256, "G": n_ssd * NHD},
                         f"Mamba-2 2.7B {desc}, SSD state to output, G = {n_ssd} x 80")
        return s

    chk = ssd_set("c", {"IN": FUSED_P, "GATE": FUSED_P, "OUT": FUSED_P}, CHUNK // 256,
                  f"chunked prefill iteration ({CHUNK} chunk + 1 decode token; SSD over the chunk only)")
    full = ssd_set("p", PROMPT, PROMPT // 256, f"8k prefill ({PROMPT} tokens, not chunked)")
    dec = {k: f"MB2_{k}_d" for k in ("IN", "CONV", "SU", "SY", "GATE", "OUT")}

    def ssd(u, s, decode_deps=()):
        return [op("IN", [], u, s["IN"]), op("CONV", ["IN"], u, s["CONV"]),
                op("CB", ["CONV"], u, s["CB"]), op("MASK", ["CB"], u, s["MASK"]),
                op("YD", ["MASK"], u, s["YD"]), op("ST", ["CONV"], u, s["ST"]),
                op("SCAN", ["ST"], u, s["SCAN"]), op("YO", ["SCAN"], u, s["YO"])]

    decode = ("decode", [op("IN", [], "low", dec["IN"]), op("CONV", ["IN"], "low", dec["CONV"]),
                         op("SU", ["CONV"], "low", dec["SU"]), op("SY", ["SU"], "low", dec["SY"]),
                         op("GATE", ["SY"], "low", dec["GATE"]), op("OUT", ["GATE"], "low", dec["OUT"])])
    prefill = ("prefill8k", ssd("high", full) + [op("GATE", ["YD", "YO"], "high", full["GATE"]),
                                                 op("OUT", ["GATE"], "high", full["OUT"])])
    chunk = ("chunk", ssd("high", chk) +
             [op("dCONV", ["IN"], "low", dec["CONV"]), op("dSU", ["dCONV"], "low", dec["SU"]),
              op("dSY", ["dSU"], "low", dec["SY"]),
              op("GATE", ["YD", "YO", "dSY"], "high", chk["GATE"]),
              op("OUT", ["GATE"], "high", chk["OUT"])])
    common = (f"Mamba-2 2.7B, 8k chunked-prefill study (written by run_scripts/make_chunked.py;\n"
              f"do not edit by hand). Prompt {PROMPT} tokens; in-flight decode, {TOKENS} tokens\n"
              f"(decode is context-independent, reuses MB2_*_d). Shapes:\n"
              f"layer_shapes/mamba2-2.7b-8k-high (M2K_*_c, M2K_*_p). Use with designs_genai.yaml.")
    dec_seg = lambda n: f"{{pattern: [decode], repeat: {n * NL}, tag: decode, step: {NL}}}"
    write_graph(os.path.join(GRAPHS, "mamba2_2p7b_8k_serve_serial.yaml"),
                common + "\nNon-chunked, homogeneous baseline: prefill, then decode (monolithic).",
                [prefill, decode],
                ["  - name: serve", "    segments:",
                 f"      - {{pattern: [prefill8k], repeat: {NL}, tag: prefill}}",
                 f"      - {dec_seg(TOKENS)}"], *flags)
    write_graph(os.path.join(GRAPHS, "mamba2_2p7b_8k_serve_concurrent.yaml"),
                common + "\nNon-chunked, HARP designs: prefill on high and decode on low, concurrently.",
                [prefill, decode],
                ["  - name: prefill", "    segments:",
                 f"      - {{pattern: [prefill8k], repeat: {NL}, tag: prefill}}",
                 "  - name: decode", "    segments:", f"      - {dec_seg(TOKENS)}"], *flags)
    write_graph(os.path.join(GRAPHS, "mamba2_2p7b_8k_chunked.yaml"),
                common + "\nChunked: 16 iterations of 64 layers, each a 512-token chunk fused with one\n"
                "decode token (IN, SSD, GATE, OUT on high; the decode token's conv and state\n"
                "update dCONV/dSU/dSY on low, concurrently), then the remaining decode-only\n"
                "tokens on low. Homogeneous (unit_map low -> high) runs all on one unit. Use as\n"
                "both --graph and --baseline-graph.",
                [chunk, decode],
                ["  - name: serve", "    segments:",
                 f"      - {{pattern: [chunk], repeat: {N_CHUNKS * NL}, tag: prefill, step: {NL}}}",
                 f"      - {dec_seg(TOKENS - N_CHUNKS)}"], *flags)


MODELS = {"llama31-8b": llama31_8b, "deepseek-v3": deepseek_v3, "mamba2-2.7b": mamba2_2p7b}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("models", nargs="*", default=list(MODELS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    flags = (args.dry_run, args.force)
    sh = Shapes()
    for m in args.models:
        if m not in MODELS:
            sys.exit(f"unknown model {m}; choose from {list(MODELS)}")
        MODELS[m](sh)
    sh.write(*flags)
