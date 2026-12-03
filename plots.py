"""Figures and summary tables, drawn from results/results.csv (and the saved checkpoints).

    python plots.py            redraw everything in results/figures/ and results/summary.md
    python main.py --figures-only   does the same

Each figure answers one experiment's question; make_all() skips a figure when the rows it
needs are not in the CSV (for example when E6 was skipped).
"""

import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")           # write files; never open a window
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))

# ---- one visual system for every figure --------------------------------------------------
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, MAGENTA, GRAY = "#257de0", "#f47230", "#00b894", "#ee7fac", "#9c9c9c"
# a color belongs to an entity and keeps it in every figure
PRECISION_COLOR = {"fp16": AQUA, "int8": BLUE, "int4": ORANGE}
MODE_COLOR = {"activation": BLUE, "weight": ORANGE, "random": GRAY}
SIZE_COLOR = {"small": BLUE, "medium": ORANGE, "large": AQUA}

COMPONENT_LABEL = {
    "token_embedding": "token embedding", "position_embedding": "position embedding",
    "W_qkv": "attention W_qkv", "W_o": "attention W_o", "mlp": "MLP (fc1, fc2)",
    "output_head": "output head",
}
GRANULARITY_LABEL = {"per_tensor": "per-tensor", "per_channel": "per-channel"}


def use_style():
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 8,
        "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 8, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.major.size": 0, "ytick.major.size": 0, "text.color": INK,
        "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 1.8,
        "lines.markersize": 6, "lines.markeredgecolor": "white", "lines.markeredgewidth": 1.2,
        "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    })


# ---- loading --------------------------------------------------------------------------------

NUMERIC = {"protect_fraction", "ppl", "ppl_fp32", "rel_ppl", "rel_ppl_lo", "rel_ppl_hi", "top1_agreement",
           "kl", "storage_mb", "compression", "bits_per_weight", "scales_mb", "protected_mb",
           "quantized_weights", "peak_mem_mb", "transient_mem_mb", "tok_s_cpu", "tok_s_gpu", "eval_tokens"}


def load_results(out_dir):
    """Read results.csv into a list of dicts with numeric columns converted (blank -> None)."""
    path = os.path.join(out_dir, "results.csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in NUMERIC:
            row[key] = float(row[key]) if row.get(key) not in (None, "") else None
    return rows


def select(rows, **conditions):
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def granularity_label(row):
    if row["granularity"] == "group":
        return f"group-{int(float(row['group_size']))}"
    return GRANULARITY_LABEL.get(row["granularity"], row["precision"].upper())


def pct(value):
    return 100.0 * value


def save(fig, out_dir, name):
    path = os.path.join(out_dir, "figures", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  figure: {path}")


def label_bars(ax, bars, texts, horizontal=False, pad=2):
    """Write a value at the tip of each bar (few bars only), in ink, never in the bar color."""
    for bar, text in zip(bars, texts):
        if horizontal:
            ax.annotate(text, (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(pad, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=7, color=INK)
        else:
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, pad),
                        textcoords="offset points", va="bottom", ha="center", fontsize=7, color=INK)


# ---- E1 -------------------------------------------------------------------------------------

def fig_precision(rows, out_dir):
    """E1: what each precision costs and buys on the baseline model (four small panels)."""
    e1 = select(rows, experiment="E1")
    if not e1:
        return
    names = [r["config"].split()[0] for r in e1]
    panels = [
        ("Stored size (MB)", [r["storage_mb"] for r in e1], "{:.2f}"),
        ("Peak inference memory (MB)", [r["peak_mem_mb"] for r in e1], "{:.1f}"),
        ("Perplexity change vs FP32 (%)", [round(pct(r["rel_ppl"]), 2) + 0.0 for r in e1], "{:+.2f}"),
        ("Generation speed, CPU (tokens/s)", [r["tok_s_cpu"] for r in e1], "{:.0f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for ax, (title, values, fmt) in zip(axes, panels):
        bars = ax.bar(names, values, width=0.55, color=BLUE)
        label_bars(ax, bars, [fmt.format(v) for v in values])
        ax.set_title(title, fontsize=7.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(min(0, min(values) * 1.2), max(values) * 1.18)
    fig.tight_layout(w_pad=1.2)
    save(fig, out_dir, "fig_e1_precision.png")


# ---- E2 / E6 --------------------------------------------------------------------------------

GRANULARITY_ORDER = ["per-tensor", "per-channel", "group-128", "group-64", "group-32"]


def _format_pct(value):
    """Compact signed percentage for point labels: +0.011%, +6.1%, +51%, +1.5M%."""
    magnitude = abs(value)
    if magnitude >= 1e6:
        return f"{value / 1e6:+.1f}M%"
    if magnitude >= 1e4:
        return f"{value / 1e3:+.0f}k%"
    if magnitude >= 100:
        return f"{value:+,.0f}%"
    if magnitude >= 10:
        return f"{value:+.1f}%"
    if magnitude >= 1:
        return f"{value:+.2f}%"
    return f"{value:+.3f}%"


def fig_granularity(rows, out_dir):
    """E2 (and E6 if present): perplexity change for each way of sharing scales, from one scale
    per tensor to one per 32 weights. One panel per model; the tick labels also give the scale
    overhead in bits per weight. The y axis is logarithmic above 0.01% and linear below."""
    panels = [("E2", "Our GPT (4.2M parameters), BookSum"),
              ("E6", "Pretrained GPT-2 small (124M), WikiText-2")]
    panels = [(exp, title) for exp, title in panels
              if [r for r in select(rows, experiment=exp, components="", protect_mode="") if r["granularity"]]]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 2.7), squeeze=False)
    x = np.arange(len(GRANULARITY_ORDER))
    for ax, (exp, title) in zip(axes[0], panels):
        sel = [r for r in select(rows, experiment=exp, components="", protect_mode="") if r["granularity"]]
        by_key = {(r["precision"], granularity_label(r)): r for r in sel}
        for precision in ("int4", "int8"):
            y = [pct(by_key[(precision, g)]["rel_ppl"]) for g in GRANULARITY_ORDER]
            ax.plot(x, y, marker="o", color=PRECISION_COLOR[precision], label=precision.upper())
            for xi, yi in zip(x, y):
                ax.annotate(_format_pct(yi), (xi, yi), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=6.5, color=INK)
        overhead = [by_key[("int4", g)]["bits_per_weight"] - 4 for g in GRANULARITY_ORDER]
        ax.set_xticks(x, [f"{g}\n+{o:.2f} bit" for g, o in zip(GRANULARITY_ORDER, overhead)], fontsize=6.8)
        ax.set_yscale("symlog", linthresh=0.01, linscale=0.4)
        ax.set_ylim(0, ax.get_ylim()[1] * 4)
        ax.set_xlim(-0.45, len(x) - 0.55)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        ax.legend(loc="center right")
    axes[0][0].set_ylabel("perplexity change vs FP32 (%)")
    fig.tight_layout(w_pad=1.5)
    save(fig, out_dir, "fig_e2_granularity.png")


# ---- E3 -------------------------------------------------------------------------------------

def fig_sensitivity(rows, out_dir):
    """E3: perplexity change when only one group of matrices is stored in INT4."""
    e3 = [r for r in select(rows, experiment="E3") if r["precision"] == "int4"]
    if not e3:
        return
    components = list(dict.fromkeys(r["components"] for r in e3))
    total = sum(select(e3, components=c, granularity="per_channel")[0]["quantized_weights"] for c in components)
    labels = []
    for c in components:
        share = select(e3, components=c, granularity="per_channel")[0]["quantized_weights"] / total
        labels.append(f"{COMPONENT_LABEL[c]}  ({100 * share:.0f}% of weights)")

    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    y = np.arange(len(components))[::-1]
    height = 0.34
    for offset, granularity, color in ((height / 2 + 0.02, "per_channel", BLUE), (-height / 2 - 0.02, "per_tensor", ORANGE)):
        values = [pct(select(e3, components=c, granularity=granularity)[0]["rel_ppl"]) for c in components]
        bars = ax.barh(y + offset, values, height=height, color=color,
                       label=f"INT4, {GRANULARITY_LABEL[granularity]} scale")
        label_bars(ax, bars, [f"{v:+.2f}%" for v in values], horizontal=True)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("perplexity change vs FP32 (%), one component in INT4, the rest in FP32")
    ax.margins(x=0.16)
    ax.legend(loc="lower right")
    save(fig, out_dir, "fig_e3_sensitivity.png")


# ---- E4 -------------------------------------------------------------------------------------

OUR_FAMILIES = [("W_qkv input", "mha.W_qkv", BLUE), ("W_o input", "mha.W_o", ORANGE), ("fc1 input", "fc1", AQUA),
                ("fc2 input", "fc2", MAGENTA), ("output head input", "output", GRAY)]
GPT2_FAMILIES = [("W_qkv input", "c_attn", BLUE), ("W_o input", "attn_proj", ORANGE), ("fc1 input", "c_fc", AQUA),
                 ("fc2 input", "mlp_proj", MAGENTA), ("output head input", "wte", GRAY)]


def fig_outliers(rows, out_dir, experiment, scores_file, families, filename, model_title, log_y=False):
    """E4 (our model) and its repeat on GPT-2 in E6.
    Left: are there outlier input channels at all? Each matrix's per-channel calibration score
    (max |activation|) is divided by that matrix's median score, and the channels are sorted.
    Right: perplexity change of per-channel INT4 when a share of every linear layer's input
    channels is kept in FP16, chosen by activation, by weight norm, or at random."""
    sel = [r for r in select(rows, experiment=experiment, components="", granularity="per_channel")
           if r["precision"] == "int4"]
    scores_path = os.path.join(out_dir, scores_file)
    protected = [r for r in sel if r["protect_mode"] in MODE_COLOR]
    if not protected or not os.path.exists(scores_path):
        return
    fig, (ax2, ax) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.05]))

    stats = torch.load(scores_path)
    for label, suffix, color in families:
        ratios = np.concatenate([(v / v.median()).numpy() for name, v in stats.items() if name.endswith(suffix)])
        ratios = np.sort(ratios)[::-1]
        rank = (np.arange(len(ratios)) + 0.5) / len(ratios) * 100
        ax2.plot(rank, ratios, color=color, label=label, linewidth=1.5)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    top = max(line.get_ydata().max() for line in ax2.get_lines())
    if top < 8:                                   # no outliers: a narrow range needs explicit ticks
        ax2.set_ylim(0.18, 5)
        ax2.set_yticks([0.25, 0.5, 1, 2, 4])
    else:
        ax2.set_ylim(bottom=min(ax2.get_ylim()[0], 0.05))
    ax2.set_xlabel("input channels, largest score first (top % of channels)")
    ax2.set_ylabel("max |activation| / layer median")
    ax2.set_title(f"{model_title}: calibration scores")
    ax2.legend(loc="lower left")

    base = pct([r for r in sel if r["protect_mode"] in ("", "none")][0]["rel_ppl"])
    fractions = sorted({r["protect_fraction"] for r in protected})
    x = np.arange(len(fractions) + 1)
    for mode in ("random", "weight", "activation"):
        per_fraction = [[pct(r["rel_ppl"]) for r in protected if r["protect_mode"] == mode and r["protect_fraction"] == f]
                        for f in fractions]
        mean = [base] + [float(np.mean(v)) for v in per_fraction]
        label = {"activation": "activation", "weight": "weight norm",
                 "random": f"random ({len(per_fraction[0])} draws)"}[mode]
        if mode == "random":
            low = [base] + [min(v) for v in per_fraction]
            high = [base] + [max(v) for v in per_fraction]
            ax.fill_between(x, low, high, color=GRAY, alpha=0.25, linewidth=0)
        ax.plot(x, mean, marker="o", color=MODE_COLOR[mode], label=label)
        if mode == "activation":
            for i, (xi, yi) in enumerate(zip(x, mean)):
                ax.annotate(_format_pct(yi), (xi, yi), xytext=(0, 7) if (log_y and i == 0) else (0, -11),
                            textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, ["0%"] + [f"{pct(f):g}%" for f in fractions])
    ax.set_xlim(-0.3, len(x) - 0.7)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("input channels kept in FP16 (per linear layer)")
    ax.set_ylabel("perplexity change vs FP32 (%)")
    ax.set_title("INT4 per-channel + protected channels")
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(1, ax.get_ylim()[1] * 3)
    else:
        ax.set_ylim(0, base * 1.12)
    ax.legend(loc="lower left", title="channels chosen by", alignment="left")
    ax.get_legend().get_title().set_fontsize(7.5)
    fig.tight_layout(w_pad=2)
    save(fig, out_dir, filename)


# ---- E5 -------------------------------------------------------------------------------------

def fig_model_size(rows, out_dir):
    """E5: relative perplexity change of each quantized format on the three model sizes."""
    e5 = select(rows, experiment="E5")
    sizes = [s for s in ("small", "medium", "large") if select(e5, model=s)]
    if len(sizes) < 2:
        return
    series = [("INT4 per-tensor", MAGENTA), ("INT4 per-channel", ORANGE), ("INT8 per-channel", BLUE), ("FP16", AQUA)]
    fig, ax = plt.subplots(figsize=(3.9, 2.7))
    x = np.arange(len(sizes))
    for config, color in series:
        y = [pct(select(e5, model=s, config=config)[0]["rel_ppl"]) for s in sizes]
        ax.plot(x, y, marker="o", color=color, label=config)
        ax.annotate(f"{y[-1]:+.2f}%", (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ticks = []
    for s in sizes:
        row = select(e5, model=s, config="FP32")[0]
        weights = select(e5, model=s, config="FP16")[0]["quantized_weights"]
        ticks.append(f"{s} ({weights / 1e6:.1f}M)\nFP32 ppl {row['ppl']:.1f}")
    ax.set_xticks(x, ticks)
    ax.set_yscale("symlog", linthresh=0.01, linscale=0.4)
    ax.set_ylim(-0.004, ax.get_ylim()[1] * 2.5)
    ax.set_ylabel("perplexity change vs own FP32 (%)")
    ax.set_xlim(-0.25, len(sizes) - 1 + 0.55)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, out_dir, "fig_e5_model_size.png")


# ---- supporting figures ------------------------------------------------------------------------

def fig_weight_histogram(out_dir, checkpoint, matrix="layers.0.mha.W_qkv"):
    """Why a coarse scale hurts at 4 bits: (left) the weights of one matrix against the 15
    levels of a per-tensor INT4 grid; (right) how often each integer code is used when the
    scale is shared by the whole tensor, by a row, or by 32 weights."""
    if not os.path.exists(checkpoint):
        return
    from gpt import load_checkpoint
    from quant import quantizer
    from quant.convert import get_linear_weight

    weight = get_linear_weight(load_checkpoint(checkpoint), matrix).detach()
    absmax = weight.abs().max().item()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.3))

    ax.hist(weight.flatten().numpy(), bins=201, range=(-absmax, absmax), color=BLUE, linewidth=0)
    ax.set_yscale("log")
    step = absmax / 7
    for level in range(-7, 8):
        ax.axvline(level * step, color=INK, linewidth=0.5, alpha=0.55, ymax=0.06)
    inside = (weight.abs() < step / 2).float().mean().item()
    ax.set_title(f"FP32 weights of {matrix} ({weight.shape[0]}x{weight.shape[1]})")
    ax.set_xlabel("weight value (ticks: the 15 per-tensor INT4 levels)")
    ax.set_ylabel("count (log scale)")
    ax.annotate(f"{100 * inside:.0f}% of weights\nround to 0", (0, 1), xycoords=("data", "axes fraction"),
                xytext=(38, -6), textcoords="offset points", va="top", fontsize=7, color=INK)

    codes_axis = np.arange(-7, 8)
    width = 0.27
    for i, (label, granularity, group, color) in enumerate([
            ("per-tensor", "per_tensor", None, BLUE), ("per-channel", "per_channel", None, ORANGE),
            ("group-32", "group", 32, AQUA)]):
        codes, _ = quantizer.quantize(weight, 4, granularity, group)
        share = np.array([(codes == c).float().mean().item() for c in codes_axis]) * 100
        ax2.bar(codes_axis + (i - 1) * (width + 0.02), share, width=width, color=color, label=label)
    ax2.set_xticks(codes_axis)
    ax2.set_xlabel("INT4 code")
    ax2.set_ylabel("share of weights (%)")
    ax2.set_title("Use of the 15 codes, by scale granularity")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right")
    fig.tight_layout(w_pad=2)
    save(fig, out_dir, "fig_weight_histogram.png")


def fig_training(out_dir):
    """Validation loss of the three FP32 models; the dot marks the checkpoint that was kept."""
    log_dir = os.path.join(out_dir, "training")
    fig, ax = plt.subplots(figsize=(3.9, 2.5))
    drawn = 0
    for size, color in SIZE_COLOR.items():
        log_path = os.path.join(log_dir, f"{size}_log.csv")
        if not os.path.exists(log_path):
            continue
        with open(log_path, newline="") as f:
            points = [(float(r["tokens"]) / 1e6, float(r["val_loss"])) for r in csv.DictReader(f) if r["val_loss"]]
        with open(os.path.join(log_dir, f"{size}_summary.json")) as f:
            summary = json.load(f)
        tokens, loss = zip(*points)
        ax.plot(tokens, loss, color=color, label=f"{size} ({summary['parameters'] / 1e6:.1f}M parameters)")
        best = int(np.argmin(loss))
        ax.plot(tokens[best], loss[best], marker="o", color=color)
        ax.annotate(f"{loss[best]:.3f}", (tokens[best], loss[best]), xytext=(0, -11), textcoords="offset points",
                    ha="center", fontsize=7, color=INK)
        drawn += 1
    if not drawn:
        plt.close(fig)
        return
    ax.set_xlabel("training tokens processed (millions)")
    ax.set_ylabel("validation loss (nats per token)")
    ax.set_ylim(top=min(ax.get_ylim()[1], 5.0))
    ax.legend(loc="upper right")
    save(fig, out_dir, "fig_training.png")


def fig_architecture(out_dir):
    """Block diagram: where the quantized weights sit in the GPT, and what happens to one weight
    matrix offline (quantize) and on every forward pass (dequantize)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(1.5, 48)
    ax.axis("off")
    quant_fill, fp32_fill, store_fill = "#cce3fd", "#efefef", "#fde3d3"

    def box(x, y, w, h, text, fill, size=6.8, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", linewidth=0.8,
                                    edgecolor=AXIS, facecolor=fill))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight)

    def arrow(x0, y0, x1, y1, style="-|>"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, linewidth=0.9,
                                     color=MUTED, shrinkA=0, shrinkB=0))

    def plus(x, y):
        ax.text(x, y, "+", ha="center", va="center", fontsize=8, color=INK,
                bbox=dict(boxstyle="circle,pad=0.12", facecolor="white", edgecolor=MUTED, linewidth=0.8))

    # ---- top row: the model, left to right
    y, h = 32, 6
    mid = y + h / 2
    ax.text(0, 46.5, "The assignment GPT (pre-norm). Blue = weight matrices that are quantized; "
            "gray = kept in FP32.", fontsize=7.5, weight="bold", va="center")
    ax.text(2, mid, "token\nids", ha="center", va="center", fontsize=6.8)
    box(5.5, y + 3.7, 16, 4.4, "token embedding", quant_fill)
    box(5.5, y - 2.1, 16, 4.4, "position embedding", quant_fill)
    arrow(4, mid + 0.6, 5.5, y + 5.9)
    arrow(21.5, y + 5.9, 23.4, mid + 0.9)
    arrow(21.5, y + 0.1, 23.4, mid - 0.9)
    plus(24.5, mid)
    # transformer block
    ax.add_patch(FancyBboxPatch((27.5, y - 4.6), 49.5, h + 9.6, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=0.8, edgecolor=MUTED, facecolor="none"))
    ax.text(52.2, y + h + 3.2, "transformer block  \u00d7 L", ha="center", va="center", fontsize=7, color=MUTED)
    arrow(25.7, mid, 29, mid)
    box(29, y, 6, h, "Layer\nNorm", fp32_fill)
    arrow(35, mid, 36.5, mid)
    box(36.5, y, 13.5, h, "causal attention\nW_qkv, W_o", quant_fill)
    arrow(50, mid, 51.3, mid)
    plus(52.5, mid)
    arrow(53.7, mid, 55, mid)
    box(55, y, 6, h, "Layer\nNorm", fp32_fill)
    arrow(61, mid, 62.5, mid)
    box(62.5, y, 9, h, "MLP\nfc1, fc2", quant_fill)
    arrow(71.5, mid, 72.8, mid)
    plus(74, mid)
    # residual connections: the stream skips each LayerNorm + sublayer and is added back
    for x0, x1 in ((28.3, 52.5), (54.3, 74)):
        ax.plot([x0, x0, x1], [mid, y - 2.6, y - 2.6], color=MUTED, linewidth=0.9)
        arrow(x1, y - 2.6, x1, mid - 1.3)
    arrow(75.2, mid, 80, mid)
    box(80, y, 6, h, "Layer\nNorm", fp32_fill)
    arrow(86, mid, 87.5, mid)
    box(87.5, y, 8, h, "output\nhead", quant_fill)
    arrow(95.5, mid, 97.3, mid)
    ax.text(98.8, mid, "logits", ha="center", va="center", fontsize=6.8, rotation=90)

    # ---- bottom rows: one weight matrix
    ax.text(0, 23.2, "One weight matrix W (rows = output channels)", fontsize=7.5, weight="bold", va="center")
    y2, h2 = 13.6, 6.6
    m2 = y2 + h2 / 2
    ax.text(0, m2, "Offline, once\n(no retraining)", fontsize=6.8, color=MUTED, va="center")
    box(13, y2, 11, h2, "trained W\nFP32", fp32_fill)
    arrow(24, m2, 26.5, m2)
    box(26.5, y2, 21, h2, "scale s = absmax / qmax\nper tensor, row, or group", "white")
    arrow(47.5, m2, 50, m2)
    box(50, y2, 19.5, h2, "codes q =\nclamp(round(W / s))", "white")
    arrow(69.5, m2, 72, m2)
    box(72, y2, 28, h2, "stored: INT8 or packed INT4 codes\n+ FP32 scales (+ FP16 columns, E4)", store_fill)

    y3 = 2.4
    m3 = y3 + h2 / 2
    ax.text(0, m3, "Every forward\npass", fontsize=6.8, color=MUTED, va="center")
    arrow(86, y2, 86, y3 + h2)
    box(72, y3, 28, h2, "dequantize:  W\u0302 = q \u00b7 s   (FP32)", store_fill)
    arrow(72, m3, 69.5, m3)
    box(42.5, y3, 27, h2, "same FP32 code as the baseline\ny = x W\u0302\u1d40 + b", fp32_fill)
    arrow(42.5, m3, 40, m3)
    box(13, y3, 27, h2, "FP32 activations; the only change\nis the rounding error W\u0302 \u2212 W", "white")
    save(fig, out_dir, "fig_architecture.png")


# ---- tables --------------------------------------------------------------------------------

def _table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines) + "\n"


def _quality_cells(r):
    return [f"{r['ppl']:.2f}", f"{pct(r['rel_ppl']):+.2f}% [{pct(r['rel_ppl_lo']):+.2f}, {pct(r['rel_ppl_hi']):+.2f}]",
            f"{pct(r['top1_agreement']):.1f}%", f"{r['kl']:.1e}"]


def write_summary(rows, out_dir):
    """results/summary.md: one table per experiment, the numbers quoted in the report."""
    quality = ["perplexity", "change vs FP32 [95% CI]", "top-1 agreement", "KL (nats)"]
    out = ["# Results summary\n", "Generated by plots.py from results.csv. Perplexity change is "
           "PPL_quantized / PPL_FP32 - 1 with a paired bootstrap 95% interval over test windows.\n"]

    e1 = select(rows, experiment="E1")
    if e1:
        out.append("\n## E1 precision sweep (baseline model, per-channel scales)\n")
        out.append(_table(["format"] + quality + ["stored MB", "compression", "peak memory MB", "tok/s CPU", "tok/s GPU"],
                          [[r["config"]] + _quality_cells(r) + [f"{r['storage_mb']:.2f}", f"{r['compression']:.2f}x",
                            f"{r['peak_mem_mb']:.2f}", f"{r['tok_s_cpu']:.0f}",
                            f"{r['tok_s_gpu']:.0f}" if r["tok_s_gpu"] else "-"] for r in e1]))
    for exp, title in (("E2", "E2 scale granularity (baseline model)"), ("E6", "E6 pretrained GPT-2 small on WikiText-2 (storage estimated)")):
        sel = select(rows, experiment=exp)
        if sel:
            out.append(f"\n## {title}\n")
            out.append(_table(["format"] + quality + ["bits/weight", "stored MB", "compression"],
                              [[r["config"]] + _quality_cells(r) + [f"{r['bits_per_weight']:.2f}", f"{r['storage_mb']:.2f}",
                                f"{r['compression']:.2f}x"] for r in sel if not r["components"] and not r["protect_mode"]]))
            single = [r for r in sel if r["components"]]
            if single:
                out.append("\nOne component at a time (the rest FP32):\n\n")
                out.append(_table(["format: component"] + quality, [[r["config"]] + _quality_cells(r) for r in single]))
            protected = [r for r in sel if r["protect_mode"]]
            if protected:
                out.append("\nOutlier-aware variant (input channels of every linear layer kept in FP16):\n\n")
                out.append(_table(["format"] + quality + ["bits/weight", "stored MB"],
                                  [[r["config"]] + _quality_cells(r) + [f"{r['bits_per_weight']:.2f}", f"{r['storage_mb']:.2f}"]
                                   for r in protected]))
    e3 = select(rows, experiment="E3")
    if e3:
        out.append("\n## E3 layer sensitivity (INT4 on one component, the rest FP32)\n")
        out.append(_table(["component", "scale", "weights quantized"] + quality + ["stored MB"],
                          [[r["components"], GRANULARITY_LABEL[r["granularity"]], f"{int(r['quantized_weights']):,}"]
                           + _quality_cells(r) + [f"{r['storage_mb']:.2f}"] for r in e3]))
    e4 = select(rows, experiment="E4")
    if e4:
        out.append("\n## E4 outlier-aware INT4 (per-channel INT4 + input channels kept in FP16)\n")
        body = []
        for fraction in sorted({r["protect_fraction"] for r in e4}):
            for mode in ("none", "activation", "weight", "random"):
                sel = select(e4, protect_mode=mode, protect_fraction=fraction)
                if not sel:
                    continue
                rel = [pct(r["rel_ppl"]) for r in sel]
                spread = f" (range {min(rel):+.2f} to {max(rel):+.2f}, {len(sel)} draws)" if len(sel) > 1 else ""
                body.append([f"{pct(fraction):g}%", mode, f"{np.mean([r['ppl'] for r in sel]):.2f}",
                             f"{np.mean(rel):+.2f}%{spread}", f"{pct(np.mean([r['top1_agreement'] for r in sel])):.1f}%",
                             f"{sel[0]['storage_mb']:.3f}", f"{sel[0]['bits_per_weight']:.2f}"])
        out.append(_table(["protected", "chosen by", "perplexity", "change vs FP32", "top-1 agreement",
                           "stored MB", "bits/weight"], body))
    e5 = select(rows, experiment="E5")
    if e5:
        out.append("\n## E5 model size (each model against its own FP32 version)\n")
        out.append(_table(["model", "format"] + quality + ["stored MB", "tok/s CPU", "tok/s GPU"],
                          [[r["model"], r["config"]] + _quality_cells(r) + [f"{r['storage_mb']:.2f}", f"{r['tok_s_cpu']:.0f}",
                            f"{r['tok_s_gpu']:.0f}" if r["tok_s_gpu"] else "-"] for r in e5]))
    path = os.path.join(out_dir, "summary.md")
    with open(path, "w") as f:
        f.write("".join(out))
    print(f"  tables: {path}")


def make_all(out_dir=None):
    out_dir = out_dir or os.path.join(ROOT, "results")
    use_style()
    rows = load_results(out_dir)
    fig_precision(rows, out_dir)
    fig_granularity(rows, out_dir)
    fig_sensitivity(rows, out_dir)
    fig_outliers(rows, out_dir, "E4", "e4_activation_scores.pt", OUR_FAMILIES, "fig_e4_outliers.png", "Our GPT")
    fig_outliers(rows, out_dir, "E6", "e6_activation_scores.pt", GPT2_FAMILIES, "fig_e6_outliers.png",
                 "GPT-2 small", log_y=True)
    fig_model_size(rows, out_dir)
    checkpoint_dir = os.path.join(out_dir, "checkpoints") if os.path.basename(out_dir) == "results_quick" \
        else os.path.join(ROOT, "checkpoints")
    fig_weight_histogram(out_dir, os.path.join(checkpoint_dir, "gpt_medium.pt"))
    fig_training(out_dir)
    fig_architecture(out_dir)
    if rows:
        write_summary(rows, out_dir)


if __name__ == "__main__":
    make_all(sys.argv[1] if len(sys.argv) > 1 else None)
