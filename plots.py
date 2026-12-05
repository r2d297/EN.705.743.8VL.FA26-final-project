"""Figures and summary tables, drawn from results/results.csv (and the saved checkpoints).

    python plots.py                 redraw everything in results/figures/ and results/summary.md
    python plots.py results_quick   the same for another results directory
    python main.py --figures-only   does the same as the first line

This is the last step of the pipeline. main.py runs the experiments (experiments.py), writes
their rows to <out_dir>/results.csv and then calls make_all(). No model is evaluated here: the
results are only read back from disk, so the figures can be redrawn without rerunning an
experiment. The one computation on weights is in fig_weight_histogram(), which loads the
baseline checkpoint and quantizes a single matrix on the CPU.

Each figure answers one experiment's question:

    fig_e1_precision.png       E1   size, memory, perplexity change and speed per precision
    fig_e2_granularity.png     E2   perplexity change against scale granularity (+ E6 panel)
    fig_e3_sensitivity.png     E3   INT4 applied to one group of weight matrices at a time
    fig_e4_outliers.png        E4   outlier input channels, and the effect of protecting them
    fig_e6_outliers.png        E6   the same two panels for pretrained GPT-2
    fig_e5_model_size.png      E5   perplexity change on the small / medium / large models
    fig_size_quality.png       E1-4 stored size against perplexity change, all in one plot
    fig_weight_histogram.png   -    one weight matrix against the INT4 grid (background to E2)
    fig_training.png           -    validation loss of the FP32 models during training
    fig_architecture.png       -    block diagram of the model and of the quantization steps

Inputs besides results.csv, all optional: e4_activation_scores.pt / e6_activation_scores.pt
(calibration scores saved by E4 and E6), the baseline checkpoint gpt_medium.pt (weight
histogram) and training/<size>_log.csv with <size>_summary.json (written by train.py).
A fig_* function returns without drawing when the rows or files it needs are missing (for
example when E6 was not run), so make_all() can be called on a results.csv that holds only
some of the experiments and still produces every figure the data supports.

Throughout, "perplexity change" is the CSV column rel_ppl = PPL_quantized / PPL_FP32 - 1,
shown in percent: 0 means the quantized model predicts the held-out text exactly as well as
the FP32 model it was derived from.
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

# the repository root: the default results/ and checkpoints/ directories are resolved against
# it, not against the current working directory
ROOT = os.path.dirname(os.path.abspath(__file__))

# ---- one visual system for every figure --------------------------------------------------
# neutrals: text, secondary text (axis labels, tick labels), grid lines, axis lines
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# data colors
BLUE, ORANGE, AQUA, MAGENTA, GRAY = "#257de0", "#f47230", "#00b894", "#ee7fac", "#9c9c9c"
# One fixed color per precision (fig_granularity), per channel-selection mode of E4 and E6
# (fig_outliers) and per model size (fig_training). Figures that compare something else
# (scale granularities, families of matrices) assign their colors locally.
PRECISION_COLOR = {"fp16": AQUA, "int8": BLUE, "int4": ORANGE}
MODE_COLOR = {"activation": BLUE, "weight": ORANGE, "random": GRAY}
SIZE_COLOR = {"small": BLUE, "medium": ORANGE, "large": AQUA}

# display names of the six groups of weight matrices (quant.COMPONENTS), keyed by the value
# of the `components` column in the single-component rows of E3
COMPONENT_LABEL = {
    "token_embedding": "token embedding", "position_embedding": "position embedding",
    "W_qkv": "attention W_qkv", "W_o": "attention W_o", "mlp": "MLP (fc1, fc2)",
    "output_head": "output head",
}
# display names of the two granularities without a group size; group-wise scales are named by
# granularity_label(), which appends the group size
GRANULARITY_LABEL = {"per_tensor": "per-tensor", "per_channel": "per-channel"}


def use_style():
    """Set the matplotlib defaults shared by every figure (make_all() calls this once).

    Left-aligned bold titles, no top and right spines, a light grid drawn behind the data, no
    major tick marks, frameless legends, and white marker edges so that a marker stays
    distinct from the line passing through it. Files are saved at 220 dpi and cropped to the
    drawn content plus a 0.05 inch margin (savefig.bbox = "tight"), so the size of a saved
    image follows what was drawn and is only roughly the figsize.
    """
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


# ---- loading and shared helpers ---------------------------------------------------------------

# The columns of results.csv (experiments.FIELDS) that load_results() converts to numbers; the
# csv module returns every cell as text. The other columns (experiment, model, config,
# precision, granularity, group_size, components, protect_mode, seed) stay strings: select()
# is given string values for them and granularity_label() converts group_size itself.
NUMERIC = {"protect_fraction", "ppl", "ppl_fp32", "rel_ppl", "rel_ppl_lo", "rel_ppl_hi",
           "rel_ppl_book_lo", "rel_ppl_book_hi", "top1_agreement",
           "kl", "storage_mb", "compression", "bits_per_weight", "scales_mb", "protected_mb",
           "quantized_weights", "peak_mem_mb", "transient_mem_mb", "tok_s_cpu", "tok_s_gpu", "eval_tokens"}


def load_results(out_dir):
    """Read results.csv into a list of dicts with numeric columns converted (blank -> None).

    param out_dir : directory that holds results.csv (results/, or results_quick/ after a
                    --quick run)

    returns one dict per CSV row, keyed by column name, in file order (main.write_results()
    sorts the rows by experiment and keeps the run order inside each experiment). A cell is
    blank when an experiment did not measure that quantity, e.g. generation speed outside E1
    and E5; it becomes None and not 0, so a missing measurement cannot be mistaken for a
    value. Returns [] when the file does not exist, which makes every figure that needs the
    CSV skip itself.
    """
    path = os.path.join(out_dir, "results.csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in NUMERIC:
            # row.get(): a CSV written before a column was added has no such key at all
            row[key] = float(row[key]) if row.get(key) not in (None, "") else None
    return rows


def select(rows, **conditions):
    """Rows whose columns equal the given values, in their original order.

    param rows       : result rows from load_results()
    param conditions : column=value pairs that must all hold. Values are compared with ==, so
                       a text column needs a string, and "" selects the rows where the column
                       is blank. fig_granularity() passes components="" for the rows with
                       every component quantized and protect_mode="" for those without
                       protected channels (E4 marks its unprotected row "none", not blank).

    returns a new list, empty when nothing matches
    """
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def granularity_label(row):
    """Display name of a row's scale granularity: "per-tensor", "per-channel" or "group-<n>".

    These are the names listed in GRANULARITY_ORDER. group_size is read from the CSV as text;
    int(float(...)) accepts both "32" and "32.0". A row without a granularity (FP32, FP16)
    falls back to its precision in upper case.
    """
    if row["granularity"] == "group":
        return f"group-{int(float(row['group_size']))}"
    return GRANULARITY_LABEL.get(row["granularity"], row["precision"].upper())


def pct(value):
    """Fraction -> percent (rel_ppl, top1_agreement and protect_fraction are fractions)."""
    return 100.0 * value


def save(fig, out_dir, name):
    """Write a figure to <out_dir>/figures/<name>, creating the directory, and close it.

    param fig     : the matplotlib figure
    param out_dir : results directory
    param name    : file name including the extension, which selects the format

    Resolution and cropping come from the savefig.* settings of use_style(). The figure is
    closed because pyplot keeps every figure it created in memory until it is closed.
    """
    path = os.path.join(out_dir, "figures", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  figure: {path}")


def label_bars(ax, bars, texts, horizontal=False, pad=2):
    """Write a value at the tip of each bar (few bars only), in ink, never in the bar color.

    param ax         : the axes the bars were drawn in
    param bars       : the container returned by ax.bar() or ax.barh()
    param texts      : one already formatted string per bar, in the same order
    param horizontal : True for barh() bars, False for vertical bars
    param pad        : gap between the tip and the text, in points and not in data units, so
                       that it looks the same in every panel whatever the axis range

    The text is placed beyond the tip of the bar: above (vertical bars) or to the right
    (horizontal bars) for a non-negative value, below or to the left for a negative one.
    """
    for bar, text in zip(bars, texts):
        if horizontal:
            negative = bar.get_width() < 0
            ax.annotate(text, (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                        xytext=(-pad if negative else pad, 0), textcoords="offset points",
                        va="center", ha="right" if negative else "left", fontsize=7, color=INK)
        else:
            negative = bar.get_height() < 0
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, -pad if negative else pad), textcoords="offset points",
                        va="top" if negative else "bottom", ha="center", fontsize=7, color=INK)


# ---- E1 -------------------------------------------------------------------------------------

def fig_precision(rows, out_dir):
    """E1: what each precision costs and buys on the baseline model (four small panels).

    One bar per E1 row (FP32, FP16, INT8 and INT4, the integer formats with per-channel
    scales) and one panel per quantity: bytes stored in the state_dict, peak tensor memory
    while generating on the CPU, perplexity change relative to FP32, and CPU generation
    speed. The quantities have different units, so every panel has its own y axis and the
    exact value is printed at the tip of each bar.

    param rows    : all result rows from load_results()
    param out_dir : results directory; the file goes to <out_dir>/figures/

    Skipped when the CSV has no E1 rows.
    """
    e1 = select(rows, experiment="E1")
    if not e1:
        return
    # "INT8 per-channel" -> "INT8": the precision alone identifies an E1 row
    names = [r["config"].split()[0] for r in e1]
    # (panel title, one value per row, number format of the bar labels)
    panels = [
        ("Stored size (MB)", [r["storage_mb"] for r in e1], "{:.2f}"),
        ("Peak inference memory (MB)", [r["peak_mem_mb"] for r in e1], "{:.1f}"),
        # a tiny negative change rounds to -0.0, which "{:+.2f}" prints as "-0.00"; adding 0.0
        # turns it into +0.0
        ("Perplexity change vs FP32 (%)", [round(pct(r["rel_ppl"]), 2) + 0.0 for r in e1], "{:+.2f}"),
        ("Generation speed, CPU (tokens/s)", [r["tok_s_cpu"] for r in e1], "{:.0f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for ax, (title, values, fmt) in zip(axes, panels):
        bars = ax.bar(names, values, width=0.55, color=BLUE)
        label_bars(ax, bars, [fmt.format(v) for v in values])
        ax.set_title(title, fontsize=7.5)
        ax.grid(axis="x", visible=False)      # x holds categories: no vertical grid lines
        # Bars start at 0 so that their heights can be compared; 18% headroom keeps the label
        # of the tallest bar inside the axes. The lower limit moves below 0 only when a value
        # is negative (a quantized model can score marginally better than its FP32 original):
        # then 15% of the plotted range is added below the lowest value, which is the room the
        # label under that bar needs.
        low, high = min(values), max(values)
        ax.set_ylim(0 if low >= 0 else low - 0.15 * (high - low), high * 1.18)
    fig.tight_layout(w_pad=1.2)
    save(fig, out_dir, "fig_e1_precision.png")


# ---- E2 / E6 --------------------------------------------------------------------------------

# x positions of fig_granularity, from the coarsest way of sharing a scale (one per matrix) to
# the finest (one per 32 weights). The names are what granularity_label() returns for the
# five settings of experiments.GRANULARITIES.
GRANULARITY_ORDER = ["per-tensor", "per-channel", "group-128", "group-64", "group-32"]


def _format_pct(value):
    """Compact signed percentage for point labels: +0.011%, +6.10%, +51.0%, +510%, +51k%, +1.5M%.

    param value : a number that is already in percent

    returns the value with fewer decimals the larger it is, switching to thousands (k) from
    10,000% and to millions (M) from 1,000,000%, so that a label stays about the same width
    whether the perplexity changed by a hundredth of a percent or by many times.
    """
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
    overhead in bits per weight. The y axis is linear between -0.01% and +0.01% and
    logarithmic beyond.

    Weights that share a scale are rounded with the same step, absmax / qmax over them, so
    splitting a group never makes a step larger; the price is more FP32 scales to store. The
    x axis runs from the coarsest to the finest option (GRANULARITY_ORDER), with one line for
    INT4 and one for INT8.

    param rows    : all result rows from load_results()
    param out_dir : results directory; the file goes to <out_dir>/figures/

    A panel is drawn only for an experiment that has rows (E6 is optional); the figure is
    skipped when neither E2 nor E6 has any.
    """
    panels = [("E2", "Our GPT (4.2M parameters), BookSum"),
              ("E6", "Pretrained GPT-2 small (124M), WikiText-2")]
    # The rows of the granularity sweep are the ones with every component quantized
    # (components=""), no protected channels (protect_mode="") and a granularity, which FP32
    # and FP16 rows do not have. For E2 that is every row; E6 also holds the other kinds.
    panels = [(exp, title) for exp, title in panels
              if [r for r in select(rows, experiment=exp, components="", protect_mode="") if r["granularity"]]]
    if not panels:
        return
    # squeeze=False: axes is 2-D even for a single panel, so the loop below needs no special case
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 2.7), squeeze=False)
    x = np.arange(len(GRANULARITY_ORDER))
    for ax, (exp, title) in zip(axes[0], panels):
        sel = [r for r in select(rows, experiment=exp, components="", protect_mode="") if r["granularity"]]
        by_key = {(r["precision"], granularity_label(r)): r for r in sel}
        lowest = 0.0                      # most negative plotted value, for the lower axis limit
        for precision in ("int4", "int8"):
            y = [pct(by_key[(precision, g)]["rel_ppl"]) for g in GRANULARITY_ORDER]
            lowest = min(lowest, min(y))
            ax.plot(x, y, marker="o", color=PRECISION_COLOR[precision], label=precision.upper())
            for xi, yi in zip(x, y):
                ax.annotate(_format_pct(yi), (xi, yi), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=6.5, color=INK)
        # bits_per_weight counts codes and scales together, so subtracting the 4 bits of an
        # INT4 code leaves the cost of the scales. The same overhead applies to the INT8 line:
        # the number of scales depends on the granularity, not on the bit width.
        overhead = [by_key[("int4", g)]["bits_per_weight"] - 4 for g in GRANULARITY_ORDER]
        ax.set_xticks(x, [f"{g}\n+{o:.2f} bit" for g, o in zip(GRANULARITY_ORDER, overhead)], fontsize=6.8)
        # The two precisions and the five granularities can differ by orders of magnitude,
        # which calls for a log axis, but a log axis cannot show a change of 0. symlog is
        # linear between -linthresh and +linthresh (0.01, in the plotted unit: percent) and
        # logarithmic beyond; linscale=0.4 draws the stretch from 0 to linthresh as tall as
        # 0.4 decades of the logarithmic part.
        ax.set_yscale("symlog", linthresh=0.01, linscale=0.4)
        # On a log axis headroom is a factor, not an offset: 4 times the autoscaled top leaves
        # room for the labels written above the highest points. The axis starts at 0, or at
        # twice the most negative value if a quantized model came out marginally better than
        # FP32 (a point outside the axes would be dropped together with its label).
        ax.set_ylim(min(0.0, 2 * lowest), ax.get_ylim()[1] * 4)
        ax.set_xlim(-0.45, len(x) - 0.55)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        ax.legend(loc="center right")
    # both panels show the same quantity: one y label, on the leftmost panel
    axes[0][0].set_ylabel("perplexity change vs FP32 (%)")
    fig.tight_layout(w_pad=1.5)
    save(fig, out_dir, "fig_e2_granularity.png")


# ---- E3 -------------------------------------------------------------------------------------

def fig_sensitivity(rows, out_dir):
    """E3: perplexity change when only one group of matrices is stored in INT4.

    One pair of horizontal bars per component (token embedding, position embedding, W_qkv,
    W_o, the MLP matrices, output head): INT4 with per-channel scales and INT4 with
    per-tensor scales, every other matrix left in FP32. A bar therefore shows how much the
    perplexity changes when the rounding error is confined to that component. Each tick
    label also gives the component's share of the weights, so that its sensitivity can be
    read against its size.

    param rows    : all result rows from load_results()
    param out_dir : results directory; the file goes to <out_dir>/figures/

    The mixed-precision follow-up row of E3 (precision "mixed") is not drawn; it is listed in
    summary.md. Skipped when the CSV has no INT4 rows of E3.
    """
    e3 = [r for r in select(rows, experiment="E3") if r["precision"] == "int4"]
    if not e3:
        return
    # unique component names in order of first appearance, i.e. the order of quant.COMPONENTS
    # (from the embeddings to the output head)
    components = list(dict.fromkeys(r["components"] for r in e3))
    # With a single component quantized, quantized_weights is the size of that component, so
    # the sum over the components is the number of weights in all weight matrices.
    total = sum(select(e3, components=c, granularity="per_channel")[0]["quantized_weights"] for c in components)
    labels = []
    for c in components:
        share = select(e3, components=c, granularity="per_channel")[0]["quantized_weights"] / total
        labels.append(f"{COMPONENT_LABEL[c]}  ({100 * share:.0f}% of weights)")

    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    # reversed: barh() counts y upward, and the first component belongs at the top
    y = np.arange(len(components))[::-1]
    height = 0.34
    # two bars per component, 0.04 apart: per-channel above its tick position, per-tensor below
    for offset, granularity, color in ((height / 2 + 0.02, "per_channel", BLUE), (-height / 2 - 0.02, "per_tensor", ORANGE)):
        values = [pct(select(e3, components=c, granularity=granularity)[0]["rel_ppl"]) for c in components]
        bars = ax.barh(y + offset, values, height=height, color=color,
                       label=f"INT4, {GRANULARITY_LABEL[granularity]} scale")
        label_bars(ax, bars, [f"{v:+.2f}%" for v in values], horizontal=True)
    ax.set_yticks(y, labels)
    # the component names are printed in ink like other text, not in the muted tick color
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("perplexity change vs FP32 (%), one component in INT4, the rest in FP32")
    # 16% of the data range added at both ends of the x axis, so the value printed after the
    # longest bar stays inside the axes
    ax.margins(x=0.16)
    ax.legend(loc="lower right")
    save(fig, out_dir, "fig_e3_sensitivity.png")


# ---- E4 -------------------------------------------------------------------------------------

# Families of weight matrices for the left panel of fig_outliers, as (legend label, name
# suffix, color). A family is every matrix whose key in the saved score file ends with the
# suffix, i.e. the same matrix taken from every transformer block (the output head is a
# single matrix). The keys of our model are those of quant.convert.linear_weight_names()
# ("layers.0.mha.W_qkv", ..., "output"), the keys of GPT-2 those of quant.hf_gpt2
# ("h.0.c_attn", ..., "wte"). "wte" is GPT-2's tied token embedding / output head matrix; its
# recorded activations are the inputs of the output head. Both lists use the same labels and
# colors, so the E4 and E6 figures can be read side by side.
OUR_FAMILIES = [("W_qkv input", "mha.W_qkv", BLUE), ("W_o input", "mha.W_o", ORANGE), ("fc1 input", "fc1", AQUA),
                ("fc2 input", "fc2", MAGENTA), ("output head input", "output", GRAY)]
GPT2_FAMILIES = [("W_qkv input", "c_attn", BLUE), ("W_o input", "attn_proj", ORANGE), ("fc1 input", "c_fc", AQUA),
                 ("fc2 input", "mlp_proj", MAGENTA), ("output head input", "wte", GRAY)]


def fig_outliers(rows, out_dir, experiment, scores_file, families, filename, model_title, log_y=False):
    """E4 (our model) and its repeat on GPT-2 in E6.
    Left: are there outlier input channels at all? Each matrix's per-channel calibration score
    (max |activation|) is divided by that matrix's median score, and the channels are sorted.
    Right: perplexity change of per-channel INT4 when a share of every linear layer's input
    channels is kept in FP16, chosen by activation, by weight norm, or at random.

    The two panels belong together. The outlier-aware variant assumes that a few input
    channels carry much larger activations than the rest, so that the rounding error of the
    weight columns they multiply is amplified; the left panel checks whether such channels
    exist in this model, the right panel what protecting them is worth. Weight-norm and random
    selection protect the same number of channels and serve as controls: they separate the
    effect of choosing the right channels from the effect of spending extra bits.

    param rows        : all result rows from load_results()
    param out_dir     : results directory; it holds the score file and receives the figure
    param experiment  : "E4" or "E6", the experiment whose rows are drawn
    param scores_file : file in out_dir written by that experiment with torch.save():
                        {matrix name: float tensor (in_features,)}, the largest |activation|
                        seen in each input channel of that matrix during calibration
    param families    : OUR_FAMILIES or GPT2_FAMILIES, how the matrices are grouped into lines
    param filename    : name of the PNG file
    param model_title : model name for the title of the left panel
    param log_y       : True draws the right panel on a logarithmic y axis, meant for
                        perplexity changes that span orders of magnitude (make_all() passes
                        True for the GPT-2 figure); False draws a linear axis that includes 0

    Skipped when the experiment has no rows with protected channels or the score file does
    not exist.
    """
    # All matrices quantized, INT4, per-channel scales. For E4 that is every row; for E6 it
    # leaves out the other formats, the one-component rows and the group-32 protected row.
    sel = [r for r in select(rows, experiment=experiment, components="", granularity="per_channel")
           if r["precision"] == "int4"]
    scores_path = os.path.join(out_dir, scores_file)
    # the unprotected reference row has protect_mode "none" (E4) or "" (E6) and is not in here
    protected = [r for r in sel if r["protect_mode"] in MODE_COLOR]
    if not protected or not os.path.exists(scores_path):
        return
    # ax2 is the left panel (calibration scores), ax the right panel (perplexity change)
    fig, (ax2, ax) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.05]))

    stats = torch.load(scores_path)
    for label, suffix, color in families:
        # Each matrix's scores are divided by its own median before pooling the blocks: the
        # ratio does not depend on the activation magnitude of a layer, and 1x is a typical
        # channel of that matrix. Shape: (in_features,) per matrix -> (matrices * in_features,).
        ratios = np.concatenate([(v / v.median()).numpy() for name, v in stats.items() if name.endswith(suffix)])
        ratios = np.sort(ratios)[::-1]
        # x = position of a channel in the sorted list, as a percentage of all channels of the
        # family. The + 0.5 keeps the first channel away from 0, which a log axis cannot show.
        rank = (np.arange(len(ratios)) + 0.5) / len(ratios) * 100
        ax2.plot(rank, ratios, color=color, label=label, linewidth=1.5)
    # Log-log: outliers, where they exist, are a small share of the channels (the far left of
    # the x axis) with scores many times the median (far up the y axis). Linear axes would
    # squeeze both into a corner.
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    top = max(line.get_ydata().max() for line in ax2.get_lines())
    if top < 8:
        # No score reaches 8x the median of its matrix. A log axis that spans less than a
        # decade has too few decade ticks, so powers of two are labelled and the range is
        # 0.18x to 5x, widened if a curve goes beyond it.
        bottom = min(line.get_ydata().min() for line in ax2.get_lines())
        ax2.set_ylim(min(0.18, 0.85 * bottom), max(5, 1.15 * top))
        ax2.set_yticks([0.25, 0.5, 1, 2, 4])
    else:
        # keep the autoscaled top, but let the axis reach down to 0.05x at least
        ax2.set_ylim(bottom=min(ax2.get_ylim()[0], 0.05))
    ax2.set_xlabel("input channels, largest score first (top % of channels)")
    ax2.set_ylabel("max |activation| / layer median")
    ax2.set_title(f"{model_title}: calibration scores")
    ax2.legend(loc="lower left")

    # per-channel INT4 without protected channels: the common starting point of all three lines
    base = pct([r for r in sel if r["protect_mode"] in ("", "none")][0]["rel_ppl"])
    fractions = sorted({r["protect_fraction"] for r in protected})
    # Evenly spaced positions, not proportional to the fraction: 0 is "nothing protected",
    # then one position per protected fraction.
    x = np.arange(len(fractions) + 1)
    plotted = [base]                      # every plotted value, for the axis limits below
    # drawn in this order so that the activation line, the method under test, ends up on top
    for mode in ("random", "weight", "activation"):
        # one list per fraction: a single value for "activation" and "weight", one value per
        # seed for "random"
        per_fraction = [[pct(r["rel_ppl"]) for r in protected if r["protect_mode"] == mode and r["protect_fraction"] == f]
                        for f in fractions]
        mean = [base] + [float(np.mean(v)) for v in per_fraction]
        plotted += [value for v in per_fraction for value in v]
        label = {"activation": "activation", "weight": "weight norm",
                 "random": f"random ({len(per_fraction[0])} draws)"}[mode]
        if mode == "random":
            # The band spans the best and the worst random draw, so the other two lines can be
            # compared with the whole spread of the random control and not only with its mean.
            low = [base] + [min(v) for v in per_fraction]
            high = [base] + [max(v) for v in per_fraction]
            ax.fill_between(x, low, high, color=GRAY, alpha=0.25, linewidth=0)
        ax.plot(x, mean, marker="o", color=MODE_COLOR[mode], label=label)
        if mode == "activation":
            # Values are printed for this line only, below its points. On the log axis the
            # first label goes above the point instead, into the headroom added further down.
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
        # A log axis cannot show values <= 0, so the lower limit is taken from the positive
        # values only: a change of 1%, or half the smallest value if that is lower. The top
        # gets a factor 3 of headroom above the autoscaled limit.
        ax.set_yscale("log")
        positive = [value for value in plotted if value > 0]
        ax.set_ylim(min(1.0, 0.5 * min(positive)) if positive else 1.0, ax.get_ylim()[1] * 3)
    else:
        # From 0 to 12% above the largest plotted value, normally the unprotected one, so the
        # height of a point can be read as the part of the unprotected perplexity change that
        # is left. The lower limit moves below 0 only if a result is negative.
        ax.set_ylim(min(0.0, 1.12 * min(plotted)), 1.12 * max(plotted))
    ax.legend(loc="lower left", title="channels chosen by", alignment="left")
    ax.get_legend().get_title().set_fontsize(7.5)
    fig.tight_layout(w_pad=2)
    save(fig, out_dir, filename)


# ---- E5 -------------------------------------------------------------------------------------

def fig_model_size(rows, out_dir):
    """E5: relative perplexity change of each quantized format on the three model sizes.

    One line per format (INT4 per-tensor, INT4 per-channel, INT8 per-channel, FP16) and one
    x position per model size. Every model is compared with its own FP32 version, so a line
    shows how the cost of a format changes with model size, not which model predicts better;
    the tick labels add each model's weight count and FP32 perplexity for that context.

    param rows    : all result rows from load_results()
    param out_dir : results directory; the file goes to <out_dir>/figures/

    Skipped when fewer than two model sizes have E5 rows (E5 leaves out a size that has no
    checkpoint): a single point per line would show no trend.
    """
    e5 = select(rows, experiment="E5")
    sizes = [s for s in ("small", "medium", "large") if select(e5, model=s)]
    if len(sizes) < 2:
        return
    # (value of the `config` column, color); the precision colors are those of PRECISION_COLOR,
    # with magenta added for the second INT4 variant
    series = [("INT4 per-tensor", MAGENTA), ("INT4 per-channel", ORANGE), ("INT8 per-channel", BLUE), ("FP16", AQUA)]
    fig, ax = plt.subplots(figsize=(3.9, 2.7))
    x = np.arange(len(sizes))
    lowest = 0.0                          # smallest plotted value, for the lower axis limit
    for config, color in series:
        y = [pct(select(e5, model=s, config=config)[0]["rel_ppl"]) for s in sizes]
        lowest = min(lowest, min(y))
        ax.plot(x, y, marker="o", color=color, label=config)
        # only the last point of each line is labelled, to the right of it
        ax.annotate(f"{y[-1]:+.2f}%", (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ticks = []
    for s in sizes:
        row = select(e5, model=s, config="FP32")[0]
        # The weight count comes from the FP16 row: there every weight matrix is held in a
        # QuantizedWeight and counted, whereas the FP32 row has no quantized weights at all.
        # It is the number of weights in the matrices; biases and LayerNorm are not included.
        weights = select(e5, model=s, config="FP16")[0]["quantized_weights"]
        ticks.append(f"{s} ({weights / 1e6:.1f}M)\nFP32 ppl {row['ppl']:.1f}")
    ax.set_xticks(x, ticks)
    # The scale of fig_granularity: linear between -0.01% and +0.01%, logarithmic beyond, so
    # that formats whose changes differ by orders of magnitude share one plot. The lower limit
    # is -0.004 (percent, inside the linear part), which keeps a change of 0 or marginally
    # below it inside the axes, and moves further down if a line goes lower than that; the
    # factor 2.5 at the top is headroom.
    ax.set_yscale("symlog", linthresh=0.01, linscale=0.4)
    ax.set_ylim(min(-0.004, 2 * lowest), ax.get_ylim()[1] * 2.5)
    ax.set_ylabel("perplexity change vs own FP32 (%)")
    # extra room on the right for the value printed after the last point of each line
    ax.set_xlim(-0.25, len(sizes) - 1 + 0.55)
    ax.grid(axis="x", visible=False)
    # legend outside the axes, to the right, where it cannot cover a line
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, out_dir, "fig_e5_model_size.png")


# ---- E1-E4 together ----------------------------------------------------------------------------

def _labelled_points(ax, points, color, marker, label, line=True, first_marker=True):
    """Draw one series of fig_size_quality() and write a short text next to each point.

    param ax     : the axes
    param points : list of (x, y, text, (dx, dy), ha) in the order the line passes through
                   them; (dx, dy) is the offset of the text from its point, in points, and ha
                   its horizontal alignment. An empty text leaves a point unlabelled.
    param color  : color of the line and markers (the text is always in ink)
    param marker : matplotlib marker; the series differ in marker shape as well as in color
    param label  : legend entry
    param line   : False draws the markers only (a series with a single configuration)
    param first_marker : False draws no marker on the first point: the line then only starts
                   there, at a point that belongs to another series and has that one's marker
    """
    if not points:
        return
    ax.plot([p[0] for p in points], [p[1] for p in points], marker=marker, color=color, label=label,
            linestyle="-" if line else "none", markersize=6.5,
            markevery=None if first_marker else slice(1, None))
    for x, y, text, offset, ha in points:
        if text:
            ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va="center",
                        fontsize=6.8, color=INK, linespacing=1.15)


def fig_size_quality(rows, out_dir):
    """E1-E4 on one pair of axes: stored size against perplexity change, for the baseline model.

    The other figures each vary one thing. This one puts configurations of different
    experiments on the two axes a user of the model trades against each other, bytes on disk
    and loss of quality, so that they can be compared directly. Lower and further left is
    better. Not every row of E1-E4 is drawn: the models of E3 with a single component in INT4
    and the weight-norm and random selections of E4 are left out.

    Left panel: the formats that treat every weight matrix alike (FP32 and FP16 from E1, the
    five scale granularities of E2 at INT8 and at INT4). Size is on a log axis because the
    formats halve it step by step; the perplexity change uses the axis of fig_granularity,
    linear between -0.01% and +0.01% and logarithmic beyond. A dotted box marks the region the
    right panel enlarges.

    Right panel, linear axes: the three ways we tried of spending storage beyond INT4 with
    per-channel scales. All three start from that configuration (the first point of the
    "finer scales" line, which is also the 0% row of E4): more scales (E2: groups of 128, 64, 32 weights), input channels kept
    in FP16 (E4, channels chosen by calibration activation), and one component stored in INT8
    (the mixed-precision follow-up of E3). INT4 with one scale per tensor is not in this
    panel: its loss is several times larger and would flatten everything else; it is in the
    left panel.

    The colors follow PRECISION_COLOR: orange for models that hold INT4 codes only, aqua for
    the one that adds FP16 columns, blue for the one that adds an INT8 component.

    param rows    : all result rows from load_results()
    param out_dir : results directory; the file goes to <out_dir>/figures/

    Skipped when the CSV has no E2 rows. FP32 and FP16 (E1), the E3 point and the E4 line are
    each left out when their rows are missing. The positions of the labels are chosen for the
    results of the study; on other numbers (a --quick run on a briefly trained model, where
    the points lie in no particular order) labels can overlap.
    """
    e2 = [r for r in select(rows, experiment="E2", components="", protect_mode="") if r["granularity"]]
    if not e2:
        return
    by_key = {(r["precision"], granularity_label(r)): r for r in e2}
    # the granularities of each precision that have a row, from the coarsest to the finest
    sweep = {p: [by_key[(p, g)] for g in GRANULARITY_ORDER if (p, g) in by_key] for p in ("int8", "int4")}

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.35]})

    # ---- left: the uniform formats ----
    for precision in ("int8", "int4"):
        series = sweep[precision]
        left.plot([r["storage_mb"] for r in series], [pct(r["rel_ppl"]) for r in series], marker="o",
                  color=PRECISION_COLOR[precision], markersize=5)
    # FP32 is the reference (a change of exactly 0) and FP16 the first step down; one point each
    for precision, color in (("fp32", GRAY), ("fp16", PRECISION_COLOR["fp16"])):
        for r in select(rows, experiment="E1", precision=precision):
            left.plot([r["storage_mb"]], [pct(r["rel_ppl"])], marker="o", color=color, markersize=5)
            left.annotate(precision.upper(), (r["storage_mb"], pct(r["rel_ppl"])), xytext=(0, 7),
                          textcoords="offset points", ha="center", va="bottom", fontsize=6.8, color=INK)
    # one label per sweep, at its coarsest granularity: the first point of the line
    if sweep["int8"]:
        r = sweep["int8"][0]
        left.annotate("INT8, all\nscale granularities", (r["storage_mb"], pct(r["rel_ppl"])), xytext=(0, 8),
                      textcoords="offset points", ha="center", va="bottom", fontsize=6.8, color=INK,
                      linespacing=1.15)
    if sweep["int4"]:
        r = sweep["int4"][0]
        left.annotate(f"INT4 {granularity_label(r)}\n{pct(r['rel_ppl']):+.2f}%", (r["storage_mb"], pct(r["rel_ppl"])),
                      xytext=(7, 2), textcoords="offset points", ha="left", va="center", fontsize=6.8,
                      color=INK, linespacing=1.15)
    left.set_xscale("log")
    left.set_yscale("symlog", linthresh=0.01, linscale=0.4)
    # sizes halve from one format to the next: label the axis at powers of two, as plain numbers
    left.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
    left.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    # Headroom above the highest point for its label. The lower limit is that of
    # fig_model_size, over every value drawn in this panel: the lines and the single points.
    lowest = min([0.0] + [y for line in left.get_lines() for y in line.get_ydata()])
    left.set_ylim(min(-0.004, 2 * lowest), left.get_ylim()[1] * 3)
    left.set_xlim(1.75, 24)
    left.set_xlabel("stored size (MB, log scale)")
    left.set_ylabel("perplexity change vs FP32 (%)")
    left.set_title("Every weight matrix in the same format")

    # ---- right: three ways of spending storage beyond INT4 per-channel ----
    # The offset (dx, dy) and alignment of each label keep the labels of neighbouring points of
    # different series apart: the scale sweep is labelled below and to the left of its points,
    # the protected-channel sweep above, the mixed model to the right.
    scales = [(r["storage_mb"], pct(r["rel_ppl"]), f"{granularity_label(r)}\n{pct(r['rel_ppl']):+.2f}%",
               (-5, -11), "right")
              for r in sweep["int4"] if granularity_label(r) != "per-tensor"]
    if scales and scales[0][2].startswith("per-channel"):
        # the common starting point: one line of text above it, running to the right
        x, y, text, _, _ = scales[0]
        scales[0] = (x, y, "INT4 " + text.replace("\n", ", "), (-8, 12), "left")
    e4 = sorted(select(rows, experiment="E4", protect_mode="activation"), key=lambda r: r["protect_fraction"])
    # Only the largest share is labelled with its value; the smaller ones sit close together
    # near the starting point and get their share alone (their values are in summary.md).
    protected = [(r["storage_mb"], pct(r["rel_ppl"]), f"{pct(r['protect_fraction']):.0f}%", (0, 9), "center")
                 for r in e4]
    if protected:
        x, y, text, _, _ = protected[-1]
        protected[-1] = (x, y, f"{text} of input channels\n{y:+.2f}%", (0, 13), "center")
    # The protected-channel line starts at E4's own row with 0% of the channels protected. That
    # is the INT4 per-channel model, the first point of the scale line, which already has a
    # marker and a label there; the 0% point is drawn without either when the two coincide.
    unprotected = select(rows, experiment="E4", protect_mode="none")
    shared_start = False
    if protected and unprotected:
        start = (unprotected[0]["storage_mb"], pct(unprotected[0]["rel_ppl"]))
        shared_start = bool(scales) and np.allclose(start, scales[0][:2])
        protected.insert(0, start + ("" if shared_start else "0%", (0, 9), "center"))
    mixed = [(r["storage_mb"], pct(r["rel_ppl"]),
              f"{r['components'].split(':')[1]} in INT8\n{pct(r['rel_ppl']):+.2f}%", (8, 0), "left")
             for r in select(rows, experiment="E3", precision="mixed")]
    # the protected-channel line first, so that the marker of the shared starting point is on top
    _labelled_points(right, protected, PRECISION_COLOR["fp16"], "s", "input channels kept in FP16 (E4)",
                     first_marker=not shared_start)
    _labelled_points(right, scales, PRECISION_COLOR["int4"], "o", "finer scales (E2)")
    _labelled_points(right, mixed, PRECISION_COLOR["int8"], "D", "one component in INT8 (E3)", line=False)
    drawn = scales + protected + mixed
    if drawn:
        xs, ys = [p[0] for p in drawn], [p[1] for p in drawn]
        # margins for the labels: below the lowest point, above the highest, and to the right
        x_span, y_span = max(xs) - min(xs) or 1.0, max(ys) - min(ys) or 1.0
        right.set_xlim(min(xs) - 0.12 * x_span, max(xs) + 0.30 * x_span)
        right.set_ylim(min(ys) - 0.32 * y_span, max(ys) + 0.20 * y_span)
        # The same region as a dotted box in the left panel. The left panel is extended where
        # needed so that it contains the whole box (the lower margin of the right panel can
        # reach below 0 when the losses are small).
        (x0, x1), (y0, y1) = right.get_xlim(), right.get_ylim()
        low, high = left.get_ylim()
        left.set_ylim(min(low, 1.5 * y0 if y0 < 0 else y0), max(high, 1.5 * y1))
        left.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=MUTED, linewidth=0.8,
                                     linestyle=":", zorder=3))
        left.annotate("right panel", (x1, np.sqrt(y0 * y1) if y0 > 0 else y1), xytext=(5, 0),
                      textcoords="offset points", ha="left", va="center", fontsize=6.5, color=MUTED)
    right.set_xlabel("stored size (MB)")
    right.set_title("Spending storage beyond INT4 per-channel")
    right.legend(loc="lower left")
    fig.tight_layout(w_pad=1.5)
    save(fig, out_dir, "fig_size_quality.png")


# ---- supporting figures ------------------------------------------------------------------------

def fig_weight_histogram(out_dir, checkpoint, matrix="layers.0.mha.W_qkv"):
    """One weight matrix on the INT4 grid: (left) its weights against the 15 levels of a
    per-tensor INT4 grid; (right) how often each integer code is used when the scale is shared
    by the whole tensor, by a row, or by 32 weights.

    This figure has no experiment of its own; it illustrates the mechanism behind E2. A
    per-tensor scale is set by the single largest |w| of the matrix, so its 15 levels are
    spaced evenly over [-absmax, absmax] wherever the weights actually lie; the left panel
    counts how many weights are closer to level 0 than to any other level and are therefore
    stored as exactly 0. The right panel quantizes the same matrix three times with
    quant.quantizer.quantize() and compares how the weights are distributed over the codes.

    param out_dir    : results directory; the file goes to <out_dir>/figures/
    param checkpoint : path of an FP32 checkpoint written by gpt.save_checkpoint()
    param matrix     : the matrix to show, named as in quant.convert.linear_weight_names()

    Skipped when the checkpoint file does not exist. Needs no row of results.csv.
    """
    if not os.path.exists(checkpoint):
        return
    # imported here and not at the top: no other figure needs the model or the quantizer
    from gpt import load_checkpoint
    from quant import quantizer
    from quant.convert import get_linear_weight

    # FP32 tensor (out_features, in_features); for the default W_qkv that is (3 * d_model, d_model)
    weight = get_linear_weight(load_checkpoint(checkpoint), matrix).detach()
    absmax = weight.abs().max().item()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.3))

    # 201 bins: an odd number, so that one bin is centred on 0. The count axis is logarithmic
    # so that bins holding only a few weights stay visible, out to the +-absmax that sets
    # the scale.
    ax.hist(weight.flatten().numpy(), bins=201, range=(-absmax, absmax), color=BLUE, linewidth=0)
    ax.set_yscale("log")
    # the per-tensor INT4 scale: absmax / qmax with qmax = 7, so the levels are k * step for
    # k = -7 ... 7. They are drawn as short marks along the bottom (ymax = 6% of the height).
    step = absmax / 7
    for level in range(-7, 8):
        ax.axvline(level * step, color=INK, linewidth=0.5, alpha=0.55, ymax=0.06)
    # |w| < step / 2 is closer to level 0 than to +-step: round(w / step) = 0
    inside = (weight.abs() < step / 2).float().mean().item()
    ax.set_title(f"FP32 weights of {matrix} ({weight.shape[0]}x{weight.shape[1]})")
    ax.set_xlabel("weight value (ticks: the 15 per-tensor INT4 levels)")
    ax.set_ylabel("count (log scale)")
    # anchored at x = 0 in data units and at the top of the axes (y = 1 in axes fraction)
    ax.annotate(f"{100 * inside:.0f}% of weights\nround to 0", (0, 1), xycoords=("data", "axes fraction"),
                xytext=(38, -6), textcoords="offset points", va="top", fontsize=7, color=INK)

    codes_axis = np.arange(-7, 8)
    width = 0.27
    # Three bars side by side at every code: i - 1 = -1, 0, +1 shifts them around the tick.
    # Per-tensor and per-channel scales have the colors they have in fig_sensitivity.
    for i, (label, granularity, group, color) in enumerate([
            ("per-tensor", "per_tensor", None, ORANGE), ("per-channel", "per_channel", None, BLUE),
            ("group-32", "group", 32, AQUA)]):
        # codes: int8 tensor of the shape of `weight`, values in [-7, 7]; the scales are not
        # needed here
        codes, _ = quantizer.quantize(weight, 4, granularity, group)
        # percentage of the weights stored with each of the 15 codes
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
    """Validation loss of the FP32 models in training; the dot marks the checkpoint that was kept.

    Background for all experiments: these are the models that get quantized. The curves are
    read from <out_dir>/training/<size>_log.csv and the parameter counts in the legend from
    <size>_summary.json; train.train_model() writes both when a run finishes. The x axis is
    the number of training tokens processed, the budget that the three sizes share.
    train_model() saves a checkpoint whenever the validation loss reaches a new minimum, so
    the lowest point of a curve, marked with the dot and its value, is the checkpoint the
    experiments load.

    param out_dir : results directory; the file goes to <out_dir>/figures/

    A size without a log file is left out, and the figure is skipped when no size has one.
    Needs no row of results.csv.
    """
    log_dir = os.path.join(out_dir, "training")
    fig, ax = plt.subplots(figsize=(3.9, 2.5))
    drawn = 0
    for size, color in SIZE_COLOR.items():
        log_path = os.path.join(log_dir, f"{size}_log.csv")
        if not os.path.exists(log_path):
            continue
        with open(log_path, newline="") as f:
            # The log also has rows that record the training loss only; val_loss is filled in
            # on the steps where a validation pass ran. points: (million tokens, nats per token).
            points = [(float(r["tokens"]) / 1e6, float(r["val_loss"])) for r in csv.DictReader(f) if r["val_loss"]]
        with open(os.path.join(log_dir, f"{size}_summary.json")) as f:
            summary = json.load(f)
        tokens, loss = zip(*points)
        ax.plot(tokens, loss, color=color, label=f"{size} ({summary['parameters'] / 1e6:.1f}M parameters)")
        # first minimum of the curve = the last checkpoint train_model() saved
        best = int(np.argmin(loss))
        ax.plot(tokens[best], loss[best], marker="o", color=color)
        ax.annotate(f"{loss[best]:.3f}", (tokens[best], loss[best]), xytext=(0, -11), textcoords="offset points",
                    ha="center", fontsize=7, color=INK)
        drawn += 1
    if not drawn:
        # the figure was created before it was known whether any log exists
        plt.close(fig)
        return
    ax.set_xlabel("training tokens processed (millions)")
    ax.set_ylabel("validation loss (nats per token)")
    # Never show more than 5 nats: losses above that, if the first validation passes produce
    # any, would compress the range in which the three curves differ. The cap is applied only
    # if the curves get below it (the briefly trained models of --quick do not); otherwise it
    # would lie under the whole plot and leave the axes empty.
    low, high = ax.get_ylim()
    if low < 5.0:
        ax.set_ylim(top=min(high, 5.0))
    ax.legend(loc="upper right")
    save(fig, out_dir, "fig_training.png")


def fig_architecture(out_dir):
    """Block diagram: where the quantized weights sit in the GPT, and what happens to one weight
    matrix offline (quantize) and on every forward pass (dequantize).

    The only figure that reads no data: it is drawn by hand from boxes, arrows and text, and
    is therefore written on every call. The top row follows gpt.GPTModel.forward() from token
    ids to logits, with one transformer block standing for all of them. The two bottom rows
    follow one weight matrix through quant.quantizer.quantize() and through the dequantize()
    call that the quantized layers make inside forward().

    param out_dir : results directory; the file goes to <out_dir>/figures/
    """
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    # A blank canvas with its own coordinates: x from 0 to 100, y from 1.5 to 48, axes hidden.
    # Every position and size below is in these units.
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(1.5, 48)
    ax.axis("off")
    # box fills: a weight matrix that gets quantized / a part that stays in FP32 / the reduced
    # precision storage of a quantized matrix. White boxes hold explanatory text.
    quant_fill, fp32_fill, store_fill = "#cce3fd", "#efefef", "#fde3d3"

    def box(x, y, w, h, text, fill, size=6.8, weight="normal"):
        """Rounded box with lower left corner (x, y), width w and height h, filled with `fill`.
        `text` (it may contain line breaks) is centred in it; `size` is its font size in
        points and `weight` its font weight."""
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", linewidth=0.8,
                                    edgecolor=AXIS, facecolor=fill))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight)

    def arrow(x0, y0, x1, y1, style="-|>"):
        """Arrow from (x0, y0) to (x1, y1); `style` is a matplotlib arrowstyle. shrinkA and
        shrinkB are 0 so that the arrow starts and ends exactly on the given points, i.e. on
        the edges of the boxes it connects."""
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, linewidth=0.9,
                                     color=MUTED, shrinkA=0, shrinkB=0))

    def plus(x, y):
        """A circled "+" centred on (x, y): the sum of the two embeddings, or the point where
        a sublayer's output is added back to the residual stream."""
        ax.text(x, y, "+", ha="center", va="center", fontsize=8, color=INK,
                bbox=dict(boxstyle="circle,pad=0.12", facecolor="white", edgecolor=MUTED, linewidth=0.8))

    # ---- top row: the model, left to right
    # y, h: bottom edge and height of the boxes in this row; mid: the height of the main data
    # path, which is the residual stream
    y, h = 32, 6
    mid = y + h / 2
    ax.text(0, 46.5, "The assignment GPT (pre-norm). Blue = weight matrices that are quantized; "
            "gray = kept in FP32.", fontsize=7.5, weight="bold", va="center")
    ax.text(2, mid, "token\nids", ha="center", va="center", fontsize=6.8)
    # the two embedding tables are stacked; their outputs meet in the first "+"
    box(5.5, y + 3.7, 16, 4.4, "token embedding", quant_fill)
    box(5.5, y - 2.1, 16, 4.4, "position embedding", quant_fill)
    arrow(4, mid + 0.6, 5.5, y + 5.9)
    arrow(21.5, y + 5.9, 23.4, mid + 0.9)
    arrow(21.5, y + 0.1, 23.4, mid - 0.9)
    plus(24.5, mid)
    # transformer block: an outline around one pre-norm block, LayerNorm -> attention -> add,
    # LayerNorm -> MLP -> add (gpt.TransformerDecoderBlock). The LayerNorms are gray because
    # their parameters, like all biases, are never quantized.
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
    # after the last block: the final LayerNorm and the output head (hidden size -> vocabulary)
    arrow(75.2, mid, 80, mid)
    box(80, y, 6, h, "Layer\nNorm", fp32_fill)
    arrow(86, mid, 87.5, mid)
    box(87.5, y, 8, h, "output\nhead", quant_fill)
    arrow(95.5, mid, 97.3, mid)
    ax.text(98.8, mid, "logits", ha="center", va="center", fontsize=6.8, rotation=90)

    # ---- bottom rows: one weight matrix
    # Middle row, left to right: what quantize_model() does once per matrix. The scale is the
    # largest |w| among the weights that share it, divided by the largest integer code; each
    # weight is divided by its scale, rounded and clamped; codes and scales are what is stored.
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

    # Bottom row, right to left (it continues from the "stored" box above it): what a quantized
    # layer does in forward(). The codes are multiplied by their scales to give an FP32 matrix,
    # which is then used by the unchanged FP32 arithmetic, so the rounding error of the weights
    # is the only difference from the baseline model.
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
    """Format a Markdown table.

    param header : list of column titles
    param body   : list of rows, each a list of cells; cells are converted with str()

    returns the table as one string: header line, separator line, one line per row, and a
    final newline
    """
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines) + "\n"


def _quality_cells(r, books=True):
    """The quality cells shared by the tables of E1, E2, E3, E5 and E6, in the order of the
    `quality` header in write_summary(). (E4 averages its random draws and builds its own
    cells.)

    param r     : one result row
    param books : True adds the cell with the book-level interval (the tables of our own
                  models); False leaves it out (E6, which has no such interval)

    returns four or five strings: the held-out perplexity; its relative change against the
    FP32 model in percent, followed by the 95% bootstrap interval [low, high] of that change
    with test windows resampled; if `books`, the interval of the same change with whole test
    books resampled ("-" for a row of a CSV written before that column existed); the share of
    positions at which the model's most likely next token is also the FP32 model's; and the
    mean KL divergence KL(FP32 || model) between the two next-token distributions, in nats and
    in scientific notation.
    """
    cells = [f"{r['ppl']:.2f}", f"{pct(r['rel_ppl']):+.2f}% [{pct(r['rel_ppl_lo']):+.2f}, {pct(r['rel_ppl_hi']):+.2f}]"]
    if books:
        known = r.get("rel_ppl_book_lo") is not None
        cells.append(f"[{pct(r['rel_ppl_book_lo']):+.2f}, {pct(r['rel_ppl_book_hi']):+.2f}]" if known else "-")
    return cells + [f"{pct(r['top1_agreement']):.1f}%", f"{r['kl']:.1e}"]


def write_summary(rows, out_dir):
    """<out_dir>/summary.md: the tables of every experiment, the numbers quoted in the report.

    param rows    : all result rows from load_results(); make_all() only calls this when
                    there is at least one
    param out_dir : directory that receives summary.md (results/, or results_quick/)

    The figures show trends; this file holds the exact values behind them, including the
    bootstrap intervals, top-1 agreement and KL divergence, which the figures do not show.
    A section is written only for an experiment that has rows. The sections come in the order
    E1, E2, E6, E3, E4, E5, because E6 is written by the same loop as E2. Rows appear in CSV
    order, except in E4, where the rows are grouped by protected fraction and the random
    draws of one fraction are averaged into a single line. A speed that was not measured (no
    GPU) is printed as "-".
    """
    # titles of the columns produced by _quality_cells(): with the book-level interval for our
    # own models, without it for E6
    quality_e6 = ["perplexity", "change vs FP32 [95% CI, windows]", "top-1 agreement", "KL (nats)"]
    quality = quality_e6[:2] + ["95% CI, books"] + quality_e6[2:]
    out = ["# Results summary\n", "Generated by plots.py from results.csv. Perplexity change is "
           "PPL_quantized / PPL_FP32 - 1. Both intervals are paired bootstrap 95% intervals for "
           "fixed models: \"windows\" resamples the test windows, \"books\" resamples whole test "
           "books and is usually the wider one. Neither covers another training run.\n"]

    e1 = select(rows, experiment="E1")
    if e1:
        out.append("\n## E1 precision sweep (baseline model, per-channel scales)\n")
        out.append(_table(["format"] + quality + ["stored MB", "compression", "peak memory MB", "tok/s CPU", "tok/s GPU"],
                          [[r["config"]] + _quality_cells(r) + [f"{r['storage_mb']:.2f}", f"{r['compression']:.2f}x",
                            f"{r['peak_mem_mb']:.2f}", f"{r['tok_s_cpu']:.0f}",
                            f"{r['tok_s_gpu']:.0f}" if r["tok_s_gpu"] else "-"] for r in e1]))
    # E2 and E6 share one layout. The main table lists the rows in which every weight matrix
    # has the same format. Only E6 has the other two kinds of rows (its repeats of E3 and E4
    # on GPT-2), which go into two sub-tables; the one-component rows carry no storage
    # columns because the storage estimate of E6 assumes one format for all matrices.
    for exp, title in (("E2", "E2 scale granularity (baseline model)"), ("E6", "E6 pretrained GPT-2 small on WikiText-2 (storage estimated)")):
        sel = select(rows, experiment=exp)
        if sel:
            books = exp != "E6"            # WikiText-2 is not divided into books
            head = quality if books else quality_e6
            out.append(f"\n## {title}\n")
            out.append(_table(["format"] + head + ["bits/weight", "stored MB", "compression"],
                              [[r["config"]] + _quality_cells(r, books) + [f"{r['bits_per_weight']:.2f}", f"{r['storage_mb']:.2f}",
                                f"{r['compression']:.2f}x"] for r in sel if not r["components"] and not r["protect_mode"]]))
            single = [r for r in sel if r["components"]]
            if single:
                out.append("\nOne component at a time (the rest FP32):\n\n")
                out.append(_table(["format: component"] + head, [[r["config"]] + _quality_cells(r, books) for r in single]))
            protected = [r for r in sel if r["protect_mode"]]
            if protected:
                out.append("\nOutlier-aware variant (input channels of every linear layer kept in FP16):\n\n")
                out.append(_table(["format"] + head + ["bits/weight", "stored MB"],
                                  [[r["config"]] + _quality_cells(r, books) + [f"{r['bits_per_weight']:.2f}", f"{r['storage_mb']:.2f}"]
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
        # One line per (fraction, selection mode). "none" exists at fraction 0 only, the other
        # modes at the protected fractions only; combinations without rows are passed over.
        for fraction in sorted({r["protect_fraction"] for r in e4}):
            for mode in ("none", "activation", "weight", "random"):
                sel = select(e4, protect_mode=mode, protect_fraction=fraction)
                if not sel:
                    continue
                # sel has one row, or one row per seed for "random": those are averaged, and
                # the spread of the draws is added to the cell. Storage and bits per weight
                # are taken from the first draw, since every draw protects the same number
                # of columns and so stores the same number of bytes.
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
    """Redraw every figure and summary.md from the files in one results directory.

    param out_dir : the results directory (default: results/ in the repository). main.py
                    passes results/ or, for a --quick run, results_quick/.

    Reads <out_dir>/results.csv, writes the PNG files to <out_dir>/figures/ and the tables to
    <out_dir>/summary.md. Each fig_* function checks for itself whether its rows and files
    exist, so this can be called after any subset of the experiments, or with no CSV at all
    (the architecture diagram and, if their files exist, the training curves and the weight
    histogram are still drawn).
    """
    out_dir = out_dir or os.path.join(ROOT, "results")
    use_style()
    rows = load_results(out_dir)
    fig_precision(rows, out_dir)
    fig_granularity(rows, out_dir)
    fig_sensitivity(rows, out_dir)
    # the same figure twice: E4 on our model, and its repeat on GPT-2 inside E6
    fig_outliers(rows, out_dir, "E4", "e4_activation_scores.pt", OUR_FAMILIES, "fig_e4_outliers.png", "Our GPT")
    fig_outliers(rows, out_dir, "E6", "e6_activation_scores.pt", GPT2_FAMILIES, "fig_e6_outliers.png",
                 "GPT-2 small", log_y=True)
    fig_model_size(rows, out_dir)
    fig_size_quality(rows, out_dir)
    # The histogram shows the baseline model of E1-E4 (experiments.BASELINE = "medium"). A
    # --quick run keeps its throw-away checkpoints inside results_quick/ (main.py redirects
    # them with train.set_output_dirs()), so that directory is recognized by its name and the
    # histogram is drawn from the model its results were measured on. normpath() drops a
    # trailing slash, which would otherwise leave basename() empty.
    checkpoint_dir = os.path.join(out_dir, "checkpoints") \
        if os.path.basename(os.path.normpath(out_dir)) == "results_quick" \
        else os.path.join(ROOT, "checkpoints")
    fig_weight_histogram(out_dir, os.path.join(checkpoint_dir, "gpt_medium.pt"))
    fig_training(out_dir)
    fig_architecture(out_dir)
    if rows:      # without results there is nothing to tabulate
        write_summary(rows, out_dir)


if __name__ == "__main__":
    # optional argument: the results directory to redraw (see make_all)
    make_all(sys.argv[1] if len(sys.argv) > 1 else None)
