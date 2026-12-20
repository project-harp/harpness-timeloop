"""Paper figures from the wrapper's saved results.

    python3 hhp_plots.py [--results results] [--out figures]

Reads only what run_scripts/run_wrapper_all.sh saves in results/:
  <tag>_summary.csv          speedup and energy ratio per design
  <tag>_<design>.json        full result, including energy by component
Tags are workload names, with _lowbw for the low-bandwidth design group and
_parity for the BERT parity graph.

Writes to figures/ (PDF for the paper, PNG for a quick look):
  speedup_heatmap[_lowbw]    workloads x designs, speedup over homogeneous
  energy_heatmap[_lowbw]     workloads x designs, energy relative to homogeneous
  speedup_bars[_lowbw]       grouped bars, one group per workload
  energy_breakdown[_lowbw]   energy by memory level, one panel per workload
  summary[_lowbw].csv        the numbers behind the figures (table view)
and prints the parity comparison.

Colours: categorical slots in fixed order, one per design and the same design
always the same colour (low-bandwidth variants share their design's colour).
Heatmaps use a diverging blue (better) / red (worse) scale with a grey midpoint
at 1.0, on a log scale so 2x and 0.5x are equally far from it.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

# Hold switch: while logs/HOLD_WRAPPER exists, do nothing (Timeloop results
# still incomplete). Remove it to run: rm logs/HOLD_WRAPPER
# For test plots on other data: HHP_IGNORE_HOLD=1 python3 hhp_plots.py --results results_test --out figures_test
if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "logs", "HOLD_WRAPPER")) and not os.environ.get("HHP_IGNORE_HOLD"):
    sys.exit("plots skipped: logs/HOLD_WRAPPER exists")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch
except ImportError:
    sys.exit("matplotlib is needed; run this inside the Timeloop container")

# Reference palette (categorical slots in their validated order) and chrome.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, MUTED = "#ffffff", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, MID = "#e1e0d9", "#c3c2b7", "#f0efec"
GOOD, BAD = "#2a78d6", "#e34948"

DESIGNS = ["cross-node", "intra-node", "cross-depth", "cross-node_part0"]
DESIGN_LABELS = {"cross-node": "Cross-node", "intra-node": "Intra-node",
                 "cross-depth": "Cross-depth",
                 "cross-node_part0": "Cross-node (12.5/87.5 BW)"}
WORKLOADS = ["bert_large", "llama31_8b", "llama31_70b", "mistral_7b",
             "gemma2_9b", "deepseek_v3", "kimi_k2", "mamba2_2p7b"]
WORKLOAD_LABELS = {"bert_large": "BERT-large", "llama31_8b": "Llama-3.1-8B",
                   "llama31_70b": "Llama-3.1-70B", "mistral_7b": "Mistral-7B",
                   "gemma2_9b": "Gemma-2-9B", "deepseek_v3": "DeepSeek-V3",
                   "kimi_k2": "Kimi K2", "mamba2_2p7b": "Mamba-2 2.7B"}
LEVELS = ["DRAM", "L2", "L1", "RF", "MAC", "Leakage", "Other"]
# Energy breakdown: high-reuse unit solid (bottom), low-reuse unit hatched (top).
# The homogeneous design has one unit, reported as "high". The compound design
# splits prefill into "high" (GEMMs) and "attn" (attention / SSD core), dotted;
# the legend lists only the units that appear.
UNITS = ["high", "attn", "low"]
UNIT_HATCH = {"high": None, "attn": "....", "low": "////"}
UNIT_LABELS = {"high": "High-reuse unit", "attn": "Prefill attention unit (dotted)",
               "low": "Low-reuse unit (hatched)"}

COL_W, FULL_W = 3.5, 7.16  # inches: one column, full width (IEEE two-column)


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 7,
        "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "text.color": INK, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def base_design(name):
    return name.replace("_low_bw", "")


def design_colour(name):
    b = base_design(name)
    return SERIES[DESIGNS.index(b)] if b in DESIGNS else MUTED


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


def load_summaries(results):
    """{tag: {design: row}} from every <tag>_summary.csv."""
    tables = {}
    for path in sorted(glob.glob(os.path.join(results, "*_summary.csv"))):
        tag = os.path.basename(path)[: -len("_summary.csv")]
        with open(path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in ("cycles", "energy_pJ", "speedup", "energy_ratio"):
                r[k] = float(r[k])
            # serving metrics (absent or empty for BERT / older results)
            for k in ("ttft_cycles", "itl_mean_cycles", "itl_max_cycles",
                      "ttft_ratio", "itl_mean_ratio", "itl_max_ratio"):
                r[k] = _num(r.get(k))
        tables[tag] = {r["design"]: r for r in rows}
    return tables


def group(tables, suffix):
    """Workload -> {design: row} for one design group, baseline removed."""
    out = {}
    for tag, rows in tables.items():
        if suffix:
            if not tag.endswith(suffix):
                continue
            wl = tag[: -len(suffix)]
        else:
            wl = tag
        # Only the eight main workloads; other studies (_parity, _fused, _8k,
        # _8k_chunked, _bwx...) have their own tags and stay out of these figures.
        if wl not in WORKLOADS:
            continue
        out[wl] = {d: r for d, r in rows.items() if not d.startswith("homogeneous")}
    return out


def ordered(group_rows):
    wls = [w for w in WORKLOADS if w in group_rows] + \
          sorted(w for w in group_rows if w not in WORKLOADS)
    present = {d for rows in group_rows.values() for d in rows}
    ds = [d for d in present if base_design(d) in DESIGNS]
    ds.sort(key=lambda d: DESIGNS.index(base_design(d)))
    ds += sorted(present - set(ds))
    return wls, ds


def heatmap(group_rows, metric, title, out, name, higher_is_better):
    wls, ds = ordered(group_rows)
    if not wls or not ds:
        return
    vals = [[group_rows[w].get(d, {}).get(metric) for d in ds] for w in wls]
    logs = [abs(math.log2(v)) for row in vals for v in row if v]
    lim = max(logs + [0.25])
    colours = [BAD, MID, GOOD] if higher_is_better else [GOOD, MID, BAD]
    cmap = LinearSegmentedColormap.from_list("div", colours)
    grid = [[math.log2(v) if v else float("nan") for v in row] for row in vals]

    fig, ax = plt.subplots(figsize=(COL_W, 0.28 * len(wls) + 0.9))
    im = ax.imshow(grid, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            if v is None:
                ax.text(j, i, "n/a", ha="center", va="center", color=MUTED)
                continue
            dark = abs(math.log2(v)) > 0.6 * lim
            txt = f"{v:.2f}×" if v >= 0.1 else f"{v:.3f}×"   # keep small ratios readable
            ax.text(j, i, txt, ha="center", va="center",
                    color="#ffffff" if dark else INK)
    ax.set_xticks(range(len(ds)))
    ax.set_xticklabels([DESIGN_LABELS.get(base_design(d), d) for d in ds],
                       rotation=20, ha="right")
    ax.set_yticks(range(len(wls)))
    ax.set_yticklabels([WORKLOAD_LABELS.get(w, w) for w in wls])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    # evenly spaced power-of-two ticks over the whole range (at most ~5)
    step = max(1, math.ceil(lim / 2))
    top = int(math.floor(lim / step)) * step
    ticks = list(range(-top, top + 1, step)) if top else [0]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{2 ** t:g}×" if t >= 0 else f"1/{2 ** -t:g}×" for t in ticks])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, colors=MUTED)
    save(fig, out, name)


def bars(group_rows, out, name, title):
    wls, ds = ordered(group_rows)
    if not wls or not ds:
        return
    n = len(ds)
    width = 0.8 / n
    # ~0.85 in per workload group; full page width only with all workloads
    fig, ax = plt.subplots(figsize=(max(COL_W, min(FULL_W, 0.85 * len(wls) + 0.6)), 1.9))
    for j, d in enumerate(ds):
        xs = [i - 0.4 + width * (j + 0.5) for i in range(len(wls))]
        ys = [group_rows[w].get(d, {}).get("speedup", float("nan")) for w in wls]
        ax.bar(xs, ys, width, color=design_colour(d), edgecolor=SURFACE,
               linewidth=0.8, label=DESIGN_LABELS.get(base_design(d), d), zorder=2)
    ax.axhline(1.0, color=INK2, linewidth=0.7, zorder=3)
    ax.text(len(wls) - 0.45, 1.0, " homogeneous", va="bottom", ha="right",
            color=INK2, fontsize=6)
    ax.set_xticks(range(len(wls)))
    ax.set_xticklabels([WORKLOAD_LABELS.get(w, w) for w in wls])
    ax.set_ylabel("Speedup over homogeneous")
    ax.yaxis.grid(True, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=n, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title(title, loc="left", color=INK, pad=16)
    save(fig, out, name)


def level_of(component):
    c = component.lower()
    if "leak" in c:
        return "Leakage"
    for lvl in ("DRAM", "L2", "L1", "RF", "MAC"):
        if c == lvl.lower() or c.startswith(lvl.lower()):
            return lvl
    return "Other"


def energy_breakdown(results, tables, suffix, out, name, title):
    tags = [t for t in tables if (t.endswith(suffix) if suffix
                                  else not (t.endswith("_lowbw") or t.endswith("_parity")))]
    wls = [w for w in WORKLOADS if (w + suffix) in tags]
    if not wls:
        return
    ncols = min(4, len(wls))
    nrows = math.ceil(len(wls) / ncols)
    # ~1.75 in per panel; full page width only when the row is full
    width = min(FULL_W, 1.75 * ncols + 0.45)
    fig, axes = plt.subplots(nrows, ncols, figsize=(max(width, COL_W), 1.6 * nrows + 0.4),
                             squeeze=False, sharey=True)
    used = set()
    units_seen = set()
    ymax = 0.0
    for k, w in enumerate(wls):
        ax = axes[k // ncols][k % ncols]
        tag = w + suffix
        designs = sorted(tables[tag], key=lambda d: (not d.startswith("homogeneous"),
                         DESIGNS.index(base_design(d)) if base_design(d) in DESIGNS else 99))
        base_total = None
        stacks = []
        for d in designs:
            path = os.path.join(results, f"{tag}_{d}.json")
            if not os.path.exists(path):
                stacks.append({})
                continue
            with open(path) as f:
                comp = json.load(f)["energy_by_component_pJ"]
            by = {}                                    # (unit, level) -> pJ
            for key, e in comp.items():
                unit, _, c = key.partition(".")
                if not c:
                    unit, c = "high", unit
                k2 = (unit if unit in UNITS else "high", level_of(c))
                by[k2] = by.get(k2, 0.0) + e
            if d.startswith("homogeneous"):
                base_total = sum(by.values())
            stacks.append(by)
        base_total = base_total or max((sum(s.values()) for s in stacks), default=1) or 1
        for i, s in enumerate(stacks):
            bottom = 0.0
            # high-reuse unit first (solid), low-reuse unit on top (hatched)
            for unit in UNITS:
                for li, lvl in enumerate(LEVELS):
                    v = s.get((unit, lvl), 0.0) / base_total
                    if v <= 0:
                        continue
                    ax.bar(i, v, 0.7, bottom=bottom, color=SERIES[li], edgecolor=SURFACE,
                           hatch=UNIT_HATCH[unit], linewidth=0.6,
                           label=lvl if lvl not in used else None, zorder=2)
                    used.add(lvl)
                    units_seen.add(unit)
                    bottom += v
            if s:
                ax.text(i, bottom + 0.015, f"{bottom:.2f}", ha="center", va="bottom",
                        fontsize=6, color=INK)
            ymax = max(ymax, bottom)
        ax.set_xticks(range(len(designs)))
        ax.set_xticklabels([("Homog." if d.startswith("homogeneous")
                             else DESIGN_LABELS.get(base_design(d), d)) for d in designs],
                           rotation=30, ha="right")
        ax.tick_params(axis="x", length=0)
        ax.yaxis.grid(True, zorder=0)
        ax.set_title(WORKLOAD_LABELS.get(w, w), loc="left", color=INK)
    for k in range(len(wls), nrows * ncols):
        axes[k // ncols][k % ncols].set_visible(False)
    for r in range(nrows):
        axes[r][0].set_ylabel("Energy (homogeneous = 1)")
    handles, labels = [], []
    for ax in axes.flat:
        h, lab = ax.get_legend_handles_labels()
        for hh, ll in zip(h, lab):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    axes[0][0].set_ylim(0, max(ymax, 1.0) * 1.12)
    order = [labels.index(l) for l in LEVELS if l in labels]
    unit_keys = [Patch(facecolor=MUTED, edgecolor=SURFACE, hatch=UNIT_HATCH[u], label=UNIT_LABELS[u])
                 for u in UNITS if u in units_seen]
    fig.legend([handles[i] for i in order] + unit_keys,
               [labels[i] for i in order] + [p.get_label() for p in unit_keys],
               ncol=len(order) + len(unit_keys), frameon=False, loc="upper left",
               bbox_to_anchor=(0.0, 1.02))
    fig.suptitle(title, x=0.0, ha="left", y=1.08, fontsize=7, color=INK)
    fig.tight_layout()
    save(fig, out, name)


# --- 8k chunked-prefill study -------------------------------------------------
# Tags <model>_8k (not chunked) and <model>_8k_chunked (chunked, 512-token
# chunks), each with homogeneous, cross-node and cross-depth. Everything is
# normalised to homogeneous, not chunked, of the same model.
CHUNK_DESIGNS = ["homogeneous", "cross-node", "cross-depth"]
SCENARIOS = [("_8k", "not chunked"), ("_8k_chunked", "chunked")]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def stack_of(path):
    """{(unit, level): pJ} from a wrapper result JSON."""
    with open(path) as f:
        comp = json.load(f)["energy_by_component_pJ"]
    by = {}
    for key, e in comp.items():
        unit, _, c = key.partition(".")
        if not c:
            unit, c = "high", unit
        k = (unit if unit in UNITS else "high", level_of(c))
        by[k] = by.get(k, 0.0) + e
    return by


def _design_label(d):
    return "Homog." if d == "homogeneous" else DESIGN_LABELS.get(d, d)


def _design_colour(d):
    return SERIES[DESIGNS.index(d)] if d in DESIGNS else MUTED


def chunked_figures(results, tables, out):
    models = [w for w in WORKLOADS if (w + "_8k") in tables or (w + "_8k_chunked") in tables]
    if not models:
        return
    print(f"chunked prefill: {len(models)} models")
    n = len(models)
    width = max(COL_W, min(FULL_W, 2.3 * n + 0.5))
    rows = []

    # 1. Total time: per design, not chunked (solid) next to chunked (hatched)
    fig, axes = plt.subplots(1, n, figsize=(width, 2.1), squeeze=False, sharey=True)
    ymax = 0.0
    for k, w in enumerate(models):
        ax = axes[0][k]
        base = tables.get(w + "_8k", {}).get("homogeneous")
        for i, d in enumerate(CHUNK_DESIGNS):
            for j, (sfx, lab) in enumerate(SCENARIOS):
                r = tables.get(w + sfx, {}).get(d)
                if not r:
                    continue
                rows.append([w, lab, d, r["cycles"], r["energy_pJ"], r.get("ttft_cycles", ""),
                             r.get("itl_mean_cycles", ""), r.get("itl_max_cycles", ""),
                             (r["cycles"] / base["cycles"]) if base else "",
                             (r["energy_pJ"] / base["energy_pJ"]) if base else ""])
                if not base:
                    continue
                v = r["cycles"] / base["cycles"]
                x = i + (j - 0.5) * 0.38
                ax.bar(x, v, 0.36, color=_design_colour(d), edgecolor=SURFACE,
                       hatch="////" if j else None, linewidth=0.6, zorder=2)
                ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, color=INK)
                ymax = max(ymax, v)
        ax.set_xticks(range(len(CHUNK_DESIGNS)))
        ax.set_xticklabels([_design_label(d) for d in CHUNK_DESIGNS], rotation=20, ha="right")
        ax.tick_params(axis="x", length=0)
        ax.yaxis.grid(True, zorder=0)
        ax.set_title(WORKLOAD_LABELS.get(w, w), loc="left", color=INK)
    axes[0][0].set_ylim(0, max(ymax, 1.0) * 1.15)
    axes[0][0].set_ylabel("Total time\n(homog., not chunked = 1)")
    keys = [Patch(facecolor=MUTED, edgecolor=SURFACE, label="Not chunked"),
            Patch(facecolor=MUTED, edgecolor=SURFACE, hatch="////", label="Chunked (512 tokens)")]
    fig.legend(handles=keys, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.04))
    fig.suptitle("8k prompt: total time, not chunked vs chunked", x=0.0, ha="left", y=1.11,
                 fontsize=7, color=INK)
    fig.tight_layout()
    save(fig, out, "chunked_latency")

    # 2. Energy by level and unit (same encoding as energy_breakdown)
    fig, axes = plt.subplots(1, n, figsize=(width, 2.3), squeeze=False, sharey=True)
    ymax, used = 0.0, set()
    for k, w in enumerate(models):
        ax = axes[0][k]
        base = tables.get(w + "_8k", {}).get("homogeneous")
        labels, i = [], 0
        for d in CHUNK_DESIGNS:
            for sfx, lab in SCENARIOS:
                path = os.path.join(results, f"{w}{sfx}_{d}.json")
                labels.append(f"{_design_label(d)}\n{lab}")
                if base and os.path.exists(path):
                    s = stack_of(path)
                    bottom = 0.0
                    for unit in UNITS:
                        for li, lvl in enumerate(LEVELS):
                            v = s.get((unit, lvl), 0.0) / base["energy_pJ"]
                            if v <= 0:
                                continue
                            ax.bar(i, v, 0.7, bottom=bottom, color=SERIES[li], edgecolor=SURFACE,
                                   hatch=UNIT_HATCH[unit], linewidth=0.6,
                                   label=lvl if lvl not in used else None, zorder=2)
                            used.add(lvl)
                            bottom += v
                    ax.text(i, bottom + 0.015, f"{bottom:.2f}", ha="center", va="bottom",
                            fontsize=5.5, color=INK)
                    ymax = max(ymax, bottom)
                i += 1
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=5.5)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.grid(True, zorder=0)
        ax.set_title(WORKLOAD_LABELS.get(w, w), loc="left", color=INK)
    axes[0][0].set_ylim(0, max(ymax, 1.0) * 1.12)
    axes[0][0].set_ylabel("Energy\n(homog., not chunked = 1)")
    handles, names = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in names:
                handles.append(h)
                names.append(l)
    order = [names.index(l) for l in LEVELS if l in names]
    unit_keys = [Patch(facecolor=MUTED, edgecolor=SURFACE, hatch=UNIT_HATCH[u], label=UNIT_LABELS[u])
                 for u in UNITS if u != "attn"]   # no compound design in the chunked study
    fig.legend([handles[i] for i in order] + unit_keys,
               [names[i] for i in order] + [p.get_label() for p in unit_keys],
               ncol=len(order) + 2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.04))
    fig.suptitle("8k prompt: energy by memory level and unit, not chunked vs chunked",
                 x=0.0, ha="left", y=1.11, fontsize=7, color=INK)
    fig.tight_layout()
    save(fig, out, "chunked_energy")

    # 3. The numbers behind both, plus TTFT / ITL (cycles)
    path = os.path.join(out, "chunked_summary.csv")
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["workload", "scenario", "design", "cycles", "energy_pJ", "ttft_cycles",
                     "itl_mean_cycles", "itl_max_cycles", "time_vs_homog_not_chunked",
                     "energy_vs_homog_not_chunked"])
        wr.writerows(rows)
    print("  wrote chunked_summary.csv")


def chunked_fusion_figure(tables, out):
    """8k study: total time and energy of all six configurations (3 designs x
    chunked or not), unfused (solid) vs fused (hatched), relative to
    homogeneous, not chunked, UNFUSED of the same model."""
    models = [w for w in WORKLOADS if (w + "_8k_unfused") in tables and (w + "_8k") in tables]
    if not models:
        return
    print(f"chunked fusion sensitivity: {len(models)} models")
    n = len(models)
    width = max(COL_W, min(FULL_W, 2.6 * n + 0.6))
    fig, axes = plt.subplots(2, n, figsize=(width, 3.6), squeeze=False, sharey="row")
    rows = []
    for k, w in enumerate(models):
        base = tables[w + "_8k_unfused"].get("homogeneous")
        labels, x = [], 0
        for d in CHUNK_DESIGNS:
            for scen, lab in (("_8k", "not ch."), ("_8k_chunked", "chunked")):
                labels.append(f"{_design_label(d)}\n{lab}")
                vals = {}
                for f, (fsfx, hatch) in enumerate((("_unfused", None), ("", "////"))):
                    r = tables.get(w + scen + fsfx, {}).get(d)
                    if not (r and base):
                        continue
                    t = r["cycles"] / base["cycles"]
                    e = r["energy_pJ"] / base["energy_pJ"]
                    vals[f] = (t, e)
                    for row, v in ((0, t), (1, e)):
                        axes[row][k].bar(x + (f - 0.5) * 0.4, v, 0.38, color=_design_colour(d),
                                         edgecolor=SURFACE, hatch=hatch, linewidth=0.5, zorder=2)
                if 0 in vals and 1 in vals:
                    rows.append([w, lab, d, f"{vals[0][0]:.4f}", f"{vals[1][0]:.4f}",
                                 f"{vals[0][1]:.4f}", f"{vals[1][1]:.4f}"])
                x += 1
        for row in (0, 1):
            ax = axes[row][k]
            ax.axhline(1.0, color=INK2, linewidth=0.7, zorder=3)
            ax.yaxis.grid(True, zorder=0)
            ax.tick_params(axis="x", length=0)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels if row else [""] * len(labels), rotation=35, ha="right",
                               fontsize=5.5)
        axes[0][k].set_title(WORKLOAD_LABELS.get(w, w), loc="left", color=INK)
    axes[0][0].set_ylabel("Total time\n(homog., not ch., unfused = 1)")
    axes[1][0].set_ylabel("Energy\n(homog., not ch., unfused = 1)")
    keys = ([Patch(facecolor=_design_colour(d), label=_design_label(d)) for d in CHUNK_DESIGNS] +
            [Patch(facecolor=MUTED, edgecolor=SURFACE, label="Unfused"),
             Patch(facecolor=MUTED, edgecolor=SURFACE, hatch="////", label="Fused attention")])
    fig.legend(handles=keys, ncol=len(keys), frameon=False, loc="upper left",
               bbox_to_anchor=(0.0, 1.03), fontsize=6)
    fig.suptitle("8k prompt: fused-attention sensitivity", x=0.0, ha="left", y=1.07,
                 fontsize=7, color=INK)
    fig.tight_layout()
    save(fig, out, "chunked_fusion")
    with open(os.path.join(out, "chunked_fusion_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        # all relative to homogeneous, not chunked, unfused of the same model
        wr.writerow(["workload", "scenario", "design", "time_unfused", "time_fused",
                     "energy_unfused", "energy_fused"])
        wr.writerows(rows)
    print("  wrote chunked_fusion_summary.csv")


# --- fused-attention sensitivity --------------------------------------------
def fused_figure(tables, out):
    """Speedup and energy of every design (homogeneous included), unfused (solid)
    and fused (hatched), all relative to homogeneous UNFUSED of the same workload,
    so fusion's effect on each design, the baseline too, is visible."""
    wls = [w for w in WORKLOADS if w in tables and (w + "_fused") in tables
           and "homogeneous" in tables[w]]
    if not wls:
        return
    print(f"fused attention: {len(wls)} workloads")
    ds = ["homogeneous"] + [d for d in DESIGNS if any(d in tables[w] for w in wls)]
    rows = []

    def rel(w, sfx, d, metric):
        r, base = tables[w + sfx].get(d), tables[w]["homogeneous"]
        if not r:
            return None
        if metric == "speedup":
            return base["cycles"] / r["cycles"]
        return r["energy_pJ"] / base["energy_pJ"]

    fig, axes = plt.subplots(1, 2, figsize=(max(COL_W, min(FULL_W, 1.3 * len(wls) + 1.2)), 2.0))
    for ax, metric, ylab in ((axes[0], "speedup", "Speedup over\nhomog. unfused"),
                             (axes[1], "energy", "Energy vs\nhomog. unfused")):
        n = len(ds) * 2
        width = 0.8 / n
        for j, d in enumerate(ds):
            for f, (sfx, hatch) in enumerate((("", None), ("_fused", "////"))):
                xs, ys = [], []
                for i, w in enumerate(wls):
                    v = rel(w, sfx, d, metric)
                    xs.append(i - 0.4 + width * (2 * j + f + 0.5))
                    ys.append(v if v is not None else float("nan"))
                ax.bar(xs, ys, width, color=_design_colour(d), edgecolor=SURFACE, hatch=hatch,
                       linewidth=0.5, zorder=2)
        ax.axhline(1.0, color=INK2, linewidth=0.7, zorder=3)
        ax.set_xticks(range(len(wls)))
        ax.set_xticklabels([WORKLOAD_LABELS.get(w, w) for w in wls], rotation=30, ha="right")
        ax.set_ylabel(ylab)
        ax.yaxis.grid(True, zorder=0)
        ax.tick_params(axis="x", length=0)
    for w in wls:
        for d in ds:
            su, sf = rel(w, "", d, "speedup"), rel(w, "_fused", d, "speedup")
            eu, ef = rel(w, "", d, "energy"), rel(w, "_fused", d, "energy")
            if None not in (su, sf, eu, ef):
                rows.append([w, d, f"{su:.4f}", f"{sf:.4f}", f"{eu:.4f}", f"{ef:.4f}"])
    keys = ([Patch(facecolor=_design_colour(d), label=_design_label(d)) for d in ds] +
            [Patch(facecolor=MUTED, edgecolor=SURFACE, label="Unfused"),
             Patch(facecolor=MUTED, edgecolor=SURFACE, hatch="////", label="Fused attention")])
    fig.legend(handles=keys, ncol=len(keys), frameon=False, loc="upper left",
               bbox_to_anchor=(0.0, 1.06), fontsize=6)
    fig.suptitle("Fused-attention sensitivity", x=0.0, ha="left", y=1.13, fontsize=7, color=INK)
    fig.tight_layout()
    save(fig, out, "fused_sensitivity")
    with open(os.path.join(out, "fused_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        # all values relative to homogeneous unfused of the same workload
        wr.writerow(["workload", "design", "speedup_unfused", "speedup_fused",
                     "energy_unfused", "energy_fused"])
        wr.writerows(rows)
    print("  wrote fused_summary.csv")


# --- bandwidth allocation -----------------------------------------------------
# High-unit share of the fixed total DRAM bandwidth -> tag suffix and design
# suffix. 25% is the main result (no suffix).
SHARES = [(12.5, "_split12p5"), (25.0, ""), (50.0, "_split50"), (87.5, "_split87p5")]


def split_figures(tables, out):
    models = [w for w in WORKLOADS if any((w + s) in tables for _, s in SHARES if s)]
    if not models:
        return
    print(f"bandwidth allocation: {len(models)} models")
    ds = ["cross-node", "intra-node", "cross-depth"]
    n = len(models)
    width = max(COL_W, min(FULL_W, 2.2 * n + 0.5))
    rows = []
    for metric, ylab, name in (("speedup", "Speedup over homogeneous", "split_speedup"),
                               ("energy_ratio", "Energy vs homogeneous", "split_energy"),
                               ("ttft_ratio", "TTFT vs homogeneous", "split_ttft"),
                               ("itl_mean_ratio", "Mean ITL vs homogeneous", "split_itl")):
        fig, axes = plt.subplots(1, n, figsize=(width, 1.9), squeeze=False, sharey=True)
        any_data = False
        for k, w in enumerate(models):
            ax = axes[0][k]
            for d in ds:
                xs, ys = [], []
                for share, sfx in SHARES:
                    r = tables.get(w + sfx, {}).get(d + sfx)
                    if r and r.get(metric) is not None:
                        xs.append(share)
                        ys.append(r[metric])
                        if metric == "speedup":
                            rows.append([w, share, d, r["speedup"], r["energy_ratio"],
                                         r.get("ttft_ratio"), r.get("itl_mean_ratio"),
                                         r.get("itl_max_ratio")])
                if xs:
                    any_data = True
                    ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.2,
                            color=_design_colour(d), label=DESIGN_LABELS.get(d, d), zorder=3)
            ax.axhline(1.0, color=INK2, linewidth=0.7, zorder=2)
            ax.axvline(25.0, color=GRID, linewidth=0.8, linestyle="--", zorder=1)
            ax.set_xticks([s for s, _ in SHARES])
            ax.set_xticklabels([f"{s:g}" for s, _ in SHARES])
            ax.set_xlabel("High-unit share of DRAM bandwidth (%)")
            ax.yaxis.grid(True, zorder=0)
            ax.set_title(WORKLOAD_LABELS.get(w, w), loc="left", color=INK)
        if not any_data:
            plt.close(fig)
            continue
        axes[0][0].set_ylabel(ylab)
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, ncol=len(l), frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.06))
        fig.suptitle(f"Bandwidth allocation: {ylab.lower()} (dashed: default 25%)",
                     x=0.0, ha="left", y=1.13, fontsize=7, color=INK)
        fig.tight_layout()
        save(fig, out, name)
    with open(os.path.join(out, "split_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["workload", "high_share_pct", "design", "speedup", "energy_ratio",
                     "ttft_ratio", "itl_mean_ratio", "itl_max_ratio"])
        wr.writerows(rows)
    print("  wrote split_summary.csv")


# --- Main figure (Fig. 1): speedup / energy / EDP, 8 workloads x 5 bars -------
# One full-width figure, three rows sharing the x axis. Each workload gets its
# own group of five narrow bars (homogeneous, cross-node, intra-node,
# cross-depth, PIM) with a gap between groups. Short labels under every bar.
# Missing designs (e.g. PIM before it is run) leave an empty slot so every
# group has the same spacing.
# 1 Dec (user): two homogeneous baselines, UP (M x C x P, prefill-optimised;
# the normalisation baseline) and UD (M x M x C, decode-optimised). A design
# without results leaves an empty slot.
MAIN_DESIGNS = ["homogeneous", "homogeneous_mmc", "cross-node", "intra-node", "cross-depth",
                "cross-depth_pim", "cross-depth_pims"]
MAIN_SHORT = {"homogeneous": "HM", "homogeneous_mmc": "HW", "cross-node": "CN",
              "intra-node": "IN", "cross-depth": "CD", "cross-depth_pim": "PIM",
              "cross-depth_pims": "PIMS"}
# 5 Dec (user): extra space before the PIMS bar (~0.75 character of the 4.4 pt
# code labels at fig1's scale) so "PIMS" does not run into "PIM".
PIMS_PAD = 0.0       # 5 Dec (user): PIMS bar at normal spacing next to PIM
PIMS_LABEL_OFF = 0.10  # its "PIMS" code is shifted right instead, so it clears "PIM"
MAIN_GAP = 0.30      # 8 Dec (user): 0.25 a little tight; was 0.35 (0.20 made PIMS look like the next group)
MAIN_CODE_FS = 4.3   # 8 Dec: bar-code font (was 4.0; 4.6 collided at gap 0.30)
MAIN_BAR_FRAC = 0.78 # 8 Dec: bar width as a fraction of its slot (was 0.70)
MAIN_CAP = 1.5       # 10 Dec (user): latency/EDP soft cap (as uploaded)
MAIN_NAME_FS, MAIN_AXIS_FS, MAIN_TICK_FS = 6.5, 7.0, 6.5   # 8 Dec (user): only the config codes grow
# 1 Dec (user): legend names follow the taxonomy (attachment + class).
MAIN_LONG = {"homogeneous": "leaf-only, homogeneous",
             "homogeneous_mmc": "leaf-only, homogeneous (weight-parallel)",
             "cross-node": "leaf-only, cross-node",
             "intra-node": "leaf-only, intra-node",
             "cross-depth": "hierarchical, cross-depth (on-chip L2)",
             "cross-depth_pim": "hierarchical, cross-depth (in DRAM)",
             "cross-depth_pims": "PIM with a 64x64 array"}
MAIN_BAR = INK2   # one colour for every design; bars are identified by their labels
WORKLOAD_SHORT = {"bert_large": "BERT-L", "llama31_8b": "Llama-8B", "llama31_70b": "Llama-70B",
                  "mistral_7b": "Mistral-7B", "gemma2_9b": "Gemma-9B", "deepseek_v3": "DeepSeek-V3",
                  "kimi_k2": "Kimi-K2", "mamba2_2p7b": "Mamba-2.7B"}


def main_figure(results, tables, suffix, out, name, label):
    wls = [w for w in WORKLOADS if (w + suffix) in tables]
    if not wls:
        return
    # 2 Dec (user): PIM is fixed to the Duplex spec and is not part of the
    # resource-partitioning studies, so the low-BW figure has no PIM slot.
    MAIN_DESIGNS = [d for d in globals()["MAIN_DESIGNS"]
                    if not (suffix == "_lowbw" and d.startswith("cross-depth_pim"))]
    pad = PIMS_PAD if "cross-depth_pims" in MAIN_DESIGNS else 0.0
    xoff = lambda d: pad if d == "cross-depth_pims" else 0.0

    def dn(d):  # design name inside this group's results
        return d + "_low_bw" if suffix == "_lowbw" else d

    # bw = slot per bar; bars fill BAR_FRAC of their slot, leaving a gap between
    # bars of the same workload. The figure is drawn wider than the column and
    # scaled down by LaTeX (\includegraphics[width=\textwidth]).
    # slot ~0.14 in, bar ~0.10 in (two medium letters) at the final 8.4 in width
    bw, gap, BAR_FRAC = 0.24, MAIN_GAP, MAIN_BAR_FRAC
    LEG_FS = 6   # one font size for both legend lines
    step = len(MAIN_DESIGNS) * bw + gap + pad
    # 10 Dec (user): shorter latency/EDP rows with the cap, as uploaded (was 4.6 in, 1:1.35:1)
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(8.4, 4.25), sharex=True,
                                  gridspec_kw={"height_ratios": [0.88, 1.35, 0.88], "hspace": 0.10})
    ticks, ticklabels, used, units_seen = [], [], set(), set()
    ymax_b = 0.0
    for k, w in enumerate(wls):
        rows = tables[w + suffix]
        homog = rows.get(dn("homogeneous"))
        x0 = k * step
        missing = []   # 8 Dec (user): slots without results get an "N/A" mark, not a blank
        for j, d in enumerate(MAIN_DESIGNS):
            x = x0 + j * bw + xoff(d)
            ticks.append(x + (PIMS_LABEL_OFF if d == "cross-depth_pims" else 0.0))
            ticklabels.append(MAIN_SHORT[d])
            r = rows.get(dn(d))
            if not r:
                missing.append(x)
                continue
            # 1 Dec (user): row (a) is latency (= 1 / speedup), so all three rows read
            # "lower is better" and (c) = (a) x (b).
            # 10 Dec (user): latency/EDP rows soft-capped at MAIN_CAP (as uploaded): taller
            # bars run to the top edge (cap x 1.12), value printed just above the frame
            for ax_, v_ in ((a, 1.0 / r["speedup"]), (c, r["energy_ratio"] / r["speedup"])):
                top = MAIN_CAP * 1.12
                ax_.bar(x, min(v_, top), bw * BAR_FRAC, color=MAIN_BAR, zorder=2)
                if v_ > top:
                    ax_.text(x, top, f"{v_:.1f}", ha="center", va="bottom", clip_on=False,
                             fontsize=MAIN_CODE_FS, color=INK)
            path = os.path.join(results, f"{w}{suffix}_{dn(d)}.json")
            if homog and os.path.exists(path):
                s, bottom = stack_of(path), 0.0
                for unit in UNITS:
                    for li, lvl in enumerate(LEVELS):
                        v = s.get((unit, lvl), 0.0) / homog["energy_pJ"]
                        if v <= 0:
                            continue
                        b.bar(x, v, bw * BAR_FRAC, bottom=bottom, color=SERIES[li], edgecolor=SURFACE,
                              hatch=UNIT_HATCH[unit], linewidth=0.3, zorder=2,
                              label=lvl if lvl not in used else None)
                        used.add(lvl)
                        units_seen.add(unit)
                        bottom += v
                ymax_b = max(ymax_b, bottom)
        if missing:   # one centred "N/A" over the empty slots (e.g. PIM, PIMS for BERT), every row
            for ax in (a, b, c):
                ax.text(sum(missing) / len(missing), 0.04, "N/A", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=MAIN_CODE_FS + 1, color=MUTED)
        c.text(x0 + ((len(MAIN_DESIGNS) - 1) * bw + pad) / 2, -0.17, WORKLOAD_SHORT.get(w, w),
               transform=c.get_xaxis_transform(), ha="center", va="top", fontsize=MAIN_NAME_FS, color=INK)

    for ax, ylab in ((a, "Latency\n(lower is better)"),
                     (b, "Energy\n(HM = 1)"),
                     (c, "EDP\n(lower is better)")):
        ax.set_ylabel(ylab, fontsize=MAIN_AXIS_FS)
        ax.tick_params(axis="y", labelsize=MAIN_TICK_FS)
        ax.yaxis.grid(True, zorder=0)
        ax.axhline(1.0, color=INK2, linewidth=0.6, linestyle="--", zorder=3)
    b.set_ylim(0, max(ymax_b, 1.0) * 1.08)
    a.set_ylim(0, MAIN_CAP * 1.12)   # 10 Dec (user): soft cap, as uploaded
    c.set_ylim(0, MAIN_CAP * 1.12)
    # bar codes under EVERY row: horizontal, first letter at the left edge of each bar
    c.set_xticks([])
    for ax in (a, b, c):
        for x, lab in zip(ticks, ticklabels):
            # 3 Dec: centred under the bar; left-aligned codes collided with 6 bars/group
            ax.text(x, -0.025, lab, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=MAIN_CODE_FS, color=INK2)
    c.set_xlim(-bw, (len(wls) - 1) * step + len(MAIN_DESIGNS) * bw + pad)
    for ax, tag in ((a, "(a)"), (b, "(b)"), (c, "(c)")):
        ax.text(-0.065, 1.0, tag, transform=ax.transAxes, fontsize=MAIN_AXIS_FS, color=INK, va="top")

    # legend for row b only (levels + units); designs are labelled under the bars
    hb, lb = b.get_legend_handles_labels()
    order = [lb.index(x) for x in LEVELS if x in lb]
    unit_keys = [Patch(facecolor=MUTED, edgecolor=SURFACE, hatch=UNIT_HATCH[u], label=UNIT_LABELS[u])
                 for u in UNITS if u in units_seen]
    keys = [hb[i] for i in order] + unit_keys
    fig.legend(keys, [lb[i] for i in order] + [p.get_label() for p in unit_keys],
               ncol=len(keys), frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.040),
               fontsize=LEG_FS, handlelength=1.2, columnspacing=0.9, handletextpad=0.4)
    # bar-code legend, two centred lines (homogeneous baselines, then het designs)
    codes = [f"{MAIN_SHORT[d]} = {MAIN_LONG[d]}" for d in MAIN_DESIGNS]
    homog = [c for d, c in zip(MAIN_DESIGNS, codes) if d.startswith("homogeneous")]
    het = [c for d, c in zip(MAIN_DESIGNS, codes) if not d.startswith("homogeneous")]
    fig.text(0.5, 1.0, "   ".join(homog) + "\n" + "   ".join(het),
             ha="center", va="bottom", fontsize=LEG_FS, color=INK, linespacing=1.4)
    # No title (the paper caption explains Hom/CN/IN/CD-B/CD-PIM); tight top margin.
    fig.subplots_adjust(top=0.99)
    save(fig, out, name)


def write_table(group_rows, out, name):
    wls, ds = ordered(group_rows)
    if not wls:
        return
    path = os.path.join(out, f"{name}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "design", "speedup", "energy_ratio", "cycles", "energy_pJ"])
        for wl in wls:
            for d in ds:
                r = group_rows[wl].get(d)
                if r:
                    w.writerow([wl, d, f"{r['speedup']:.4f}", f"{r['energy_ratio']:.4f}",
                                f"{r['cycles']:.0f}", f"{r['energy_pJ']:.0f}"])
    print(f"  wrote {name}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    tables = load_summaries(args.results)
    if not tables:
        sys.exit(f"no *_summary.csv in {args.results}/; run run_scripts/run_wrapper_all.sh first")
    os.makedirs(args.out, exist_ok=True)
    style()
    # 2 Dec (user): the low-bandwidth study is Llama-8B, DeepSeek-V3, Mamba only;
    # BERT's low-BW results stay in results/ but are not plotted.
    tables.pop("bert_large_lowbw", None)

    for suffix, label in (("", "default bandwidth"), ("_lowbw", "low bandwidth")):
        rows = group(tables, suffix)
        if not rows:
            continue
        print(f"{label}: {len(rows)} workloads")
        tail = suffix
        heatmap(rows, "speedup", f"Speedup over homogeneous ({label})",
                args.out, f"speedup_heatmap{tail}", higher_is_better=True)
        heatmap(rows, "energy_ratio", f"Energy relative to homogeneous ({label}, lower is better)",
                args.out, f"energy_heatmap{tail}", higher_is_better=False)
        bars(rows, args.out, f"speedup_bars{tail}", f"Speedup over homogeneous ({label})")
        # serving metrics (decoders; BERT shows n/a)
        heatmap(rows, "ttft_ratio", f"Time to first token vs homogeneous ({label}, lower is better)",
                args.out, f"ttft_heatmap{tail}", higher_is_better=False)
        heatmap(rows, "itl_max_ratio",
                f"Worst-case inter-token stall vs homogeneous ({label}, lower is better)",
                args.out, f"itl_max_heatmap{tail}", higher_is_better=False)
        energy_breakdown(args.results, tables, suffix, args.out,
                         f"energy_breakdown{tail}",
                         f"Energy by memory level and unit ({label}; homogeneous = 1)")
        write_table(rows, args.out, f"summary{tail}")
        main_figure(args.results, tables, suffix, args.out, f"main_figure{tail}", label)

    # All results are with on-chip attention intermediates (decided 26 Nov), so
    # the fused-vs-unfused figures (fused_figure, chunked_fusion_figure) are not
    # drawn; they still work if <g>_fused / <g>_8k_unfused results are made.
    split_figures(tables, args.out)
    chunked_figures(args.results, tables, args.out)

    for tag, rows in tables.items():
        if tag.endswith("_parity"):
            print(f"parity ({tag}):")
            for d, r in rows.items():
                print(f"  {d:<20} speedup {r['speedup']:.3f}  energy {r['energy_ratio']:.3f}")


if __name__ == "__main__":
    main()
