"""The experiments of the proposal. Each function returns a list of result rows (dicts).

    E1  precision sweep       FP32 / FP16 / INT8 / INT4 on the baseline model, with speed,
                              peak memory and qualitative samples
    E2  scale granularity     per-tensor / per-channel / group-wise scales at INT8 and INT4
    E3  layer sensitivity     INT4 applied to one group of weight matrices at a time
    E4  outlier-aware INT4    a few input channels kept in FP16, chosen by activation size,
                              by weight norm or at random
    E5  model size            the precision sweep on the small / medium / large models
    E6  pretrained GPT-2      E1 and E2 on GPT-2 small, evaluated on WikiText-2 (stretch goal)

Every quantized model is compared with the FP32 model it was derived from, on the same
held-out windows. main.py runs these functions and writes the rows to results/results.csv.
"""

import os

import numpy as np
import torch

import data
from evaluate import (evaluate, generation_speed, peak_inference_memory, relative_ppl_interval,
                      sample_text)
from gpt import load_checkpoint
from quant import COMPONENTS, QuantSpec, quantize_model, storage_report
from quant.calibrate import collect_input_absmax, select_channels
from quant.hf_gpt2 import (GPT2_COMPONENTS, collect_gpt2_input_absmax, fake_quantize_gpt2,
                           gpt2_storage_report, select_gpt2_channels)
from train import MODEL_SIZES, checkpoint_path

BASELINE = "medium"          # the model used for E1-E4

FP32 = QuantSpec("fp32")
PRECISION_SWEEP = [FP32, QuantSpec("fp16"), QuantSpec("int8", "per_channel"), QuantSpec("int4", "per_channel")]
GRANULARITIES = [("per_tensor", None), ("per_channel", None), ("group", 128), ("group", 64), ("group", 32)]

SAMPLE_PROMPTS = [
    "It was a dark and stormy night, and the",
    "\"My dear,\" said the old lady, \"I",
    "The king looked upon his enemies and",
]

# column order of results.csv
FIELDS = [
    "experiment", "model", "config", "precision", "granularity", "group_size", "components",
    "protect_mode", "protect_fraction", "seed",
    "ppl", "ppl_fp32", "rel_ppl", "rel_ppl_lo", "rel_ppl_hi", "top1_agreement", "kl",
    "storage_mb", "compression", "bits_per_weight", "scales_mb", "protected_mb", "quantized_weights",
    "peak_mem_mb", "transient_mem_mb", "tok_s_cpu", "tok_s_gpu", "eval_tokens",
]


class Context:
    """State shared by the experiments: device, held-out data, and the loaded FP32 models."""

    def __init__(self, device, out_dir, quick=False):
        self.device = device
        self.out_dir = out_dir
        self.quick = quick
        self.test_rows = data.load_split("test")
        self.calib_rows = data.load_split("calib")
        if quick:                                    # smoke test: a small slice of everything
            self.test_rows = self.test_rows[::20]
        self.seq_len = self.test_rows.shape[1] - 1
        self.tokenizer = data.load_tokenizer()
        self.gen_prompt = self.test_rows[0, :64].tolist()     # fixed prompt for speed / memory
        self.gen_new = 16 if quick else 192                   # 64 + 192 fills the 256 context
        self._models, self._fp32_eval = {}, {}

    def fp32_model(self, name):
        if name not in self._models:
            self._models[name] = load_checkpoint(checkpoint_path(name), self.device)
        return self._models[name]

    def fp32_eval(self, name):
        """FP32 per-window losses on the test rows (computed once per model)."""
        if name not in self._fp32_eval:
            self._fp32_eval[name] = evaluate(self.fp32_model(name), self.test_rows, self.device)
        return self._fp32_eval[name]


def _spec_fields(spec):
    return dict(precision=spec.precision,
                granularity=spec.granularity if spec.is_integer else "",
                group_size=spec.group_size or "")


def quality_row(ctx, experiment, model_name, qmodel, config, **fields):
    """Evaluate one quantized model against its FP32 original and build a result row."""
    fp32 = ctx.fp32_model(model_name)
    base = ctx.fp32_eval(model_name)
    qmodel = qmodel.to(ctx.device)
    res = evaluate(qmodel, ctx.test_rows, ctx.device, reference=fp32)
    rel, low, high = relative_ppl_interval(res["nll_per_window"], base["nll_per_window"], ctx.seq_len)
    store, store_fp32 = storage_report(qmodel), storage_report(fp32)
    row = dict(
        experiment=experiment, model=model_name, config=config,
        ppl=res["ppl"], ppl_fp32=base["ppl"], rel_ppl=rel, rel_ppl_lo=low, rel_ppl_hi=high,
        top1_agreement=res["top1_agreement"], kl=res["kl"],
        storage_mb=store["total_bytes"] / 1e6,
        compression=store_fp32["total_bytes"] / store["total_bytes"],
        bits_per_weight=store["bits_per_weight"],
        scales_mb=store["scales_bytes"] / 1e6, protected_mb=store["protected_bytes"] / 1e6,
        quantized_weights=store["quantized_weights"], eval_tokens=res["tokens"], **fields)
    print(f"  [{experiment}] {model_name:6s} {config:34s} ppl {row['ppl']:8.3f} ({100 * rel:+8.3f}%)  "
          f"agree {100 * row['top1_agreement']:6.2f}%  KL {row['kl']:.2e}  "
          f"{row['storage_mb']:6.2f} MB ({row['compression']:.2f}x)", flush=True)
    return row


def runtime_fields(ctx, qmodel):
    """Generation speed (CPU and, if present, GPU) and peak tensor memory of one model."""
    cpu = torch.device("cpu")
    fields = dict(tok_s_cpu=generation_speed(qmodel, ctx.gen_prompt, ctx.gen_new, cpu))
    memory = peak_inference_memory(qmodel, ctx.gen_prompt, ctx.gen_new)
    fields["peak_mem_mb"] = memory["peak_bytes"] / 1e6
    fields["transient_mem_mb"] = memory["transient_peak_bytes"] / 1e6
    if ctx.device.type != "cpu":
        fields["tok_s_gpu"] = generation_speed(qmodel, ctx.gen_prompt, ctx.gen_new, ctx.device)
    qmodel.to(ctx.device)
    print(f"      speed {fields['tok_s_cpu']:.0f} tok/s cpu, {fields.get('tok_s_gpu', float('nan')):.0f} tok/s "
          f"{ctx.device.type};  peak memory {fields['peak_mem_mb']:.2f} MB", flush=True)
    return fields


# ------------------------------------------------------------------------------------- E1

def e1_precision(ctx):
    """FP32 vs FP16 vs INT8 vs INT4 (per-channel scales) on the baseline model."""
    model = ctx.fp32_model(BASELINE)
    rows, samples = [], []
    specs = PRECISION_SWEEP + [QuantSpec("int4", "per_tensor")]     # the last one for the samples
    for spec in specs:
        qmodel = quantize_model(model, spec)
        if spec in PRECISION_SWEEP:
            row = quality_row(ctx, "E1", BASELINE, qmodel, spec.label, **_spec_fields(spec))
            row.update(runtime_fields(ctx, qmodel))
            rows.append(row)
        samples.append((spec.label, [sample_text(qmodel, ctx.tokenizer, p, n_new=10 if ctx.quick else 60)
                                     for p in SAMPLE_PROMPTS]))
    _write_samples(ctx, samples)
    return rows


def _write_samples(ctx, samples):
    """Side-by-side generations: same prompt, same seed, one block per precision."""
    path = os.path.join(ctx.out_dir, "samples.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Qualitative samples (E1)\n\n"
                f"Model: {BASELINE}. Assignment 7 sampler, temperature 0.8, top-k 40, seed 0, 60 new "
                "tokens. The prompt is in bold. Because the seed is fixed, two models print the same "
                "text until their next-token distributions differ enough to flip a sampled token.\n")
        for i, prompt in enumerate(SAMPLE_PROMPTS):
            f.write(f"\n## Prompt {i + 1}\n\n")
            for label, texts in samples:
                f.write(f"- **{label}**: **{prompt}**{texts[i][len(prompt):]}\n")
    print(f"  [E1] wrote {path}")


# ------------------------------------------------------------------------------------- E2

def e2_granularity(ctx):
    """How much of the quantization loss is due to a coarse scale? INT8 and INT4, five ways of
    sharing scales, from one per tensor to one per 32 weights."""
    model = ctx.fp32_model(BASELINE)
    rows = []
    for precision in ("int8", "int4"):
        for granularity, group_size in GRANULARITIES:
            spec = QuantSpec(precision, granularity, group_size)
            rows.append(quality_row(ctx, "E2", BASELINE, quantize_model(model, spec), spec.label,
                                    **_spec_fields(spec)))
    return rows


# ------------------------------------------------------------------------------------- E3

def e3_layer_sensitivity(ctx):
    """INT4 on one component at a time, everything else left in FP32. Run with per-channel
    scales (the proposal's setting) and with per-tensor scales, which stresses each component
    harder and makes the ranking easier to see."""
    model = ctx.fp32_model(BASELINE)
    rows = []
    for granularity in ("per_channel", "per_tensor"):
        spec = QuantSpec("int4", granularity)
        for component in COMPONENTS:
            qmodel = quantize_model(model, spec, components=(component,))
            rows.append(quality_row(ctx, "E3", BASELINE, qmodel, f"{spec.label}: {component}",
                                    components=component, **_spec_fields(spec)))

    # Follow-up: if the effects add up, giving 8 bits to the most sensitive component alone
    # should remove about that component's share of the all-INT4 loss.
    int4, int8 = QuantSpec("int4", "per_channel"), QuantSpec("int8", "per_channel")
    worst = max((r for r in rows if r["granularity"] == "per_channel"), key=lambda r: r["rel_ppl"])["components"]
    mixed = quantize_model(model, int4, overrides={worst: int8})
    rows.append(quality_row(ctx, "E3", BASELINE, mixed, f"mixed: {worst} INT8, rest INT4",
                            components=f"mixed:{worst}", precision="mixed", granularity="per_channel"))
    return rows


# ------------------------------------------------------------------------------------- E4

def e4_outlier_aware(ctx, fractions=(0.01, 0.02, 0.05), random_draws=5):
    """Per-channel INT4 with a small share of each linear layer's input channels kept in FP16.
    Channels are chosen by calibration activation size, by weight norm, or at random."""
    model = ctx.fp32_model(BASELINE)
    spec = QuantSpec("int4", "per_channel")

    calib = torch.from_numpy(ctx.calib_rows[:, :-1].astype(np.int64)).to(ctx.device)
    stats = collect_input_absmax(model, calib.split(16))
    torch.save(stats, os.path.join(ctx.out_dir, "e4_activation_scores.pt"))   # for the figure

    def run(mode, fraction, seed=""):
        generator = torch.Generator().manual_seed(seed) if mode == "random" else None
        protected = select_channels(model, fraction, mode, stats, generator) if fraction else None
        qmodel = quantize_model(model, spec, protected=protected)
        label = f"{spec.label} + {100 * fraction:g}% {mode}" + (f" #{seed}" if mode == "random" else "")
        return quality_row(ctx, "E4", BASELINE, qmodel, label, protect_mode=mode,
                           protect_fraction=fraction, seed=seed, **_spec_fields(spec))

    rows = [run("none", 0.0)]
    for fraction in fractions:
        rows.append(run("activation", fraction))
        rows.append(run("weight", fraction))
        rows += [run("random", fraction, seed) for seed in range(random_draws)]
    return rows


# ------------------------------------------------------------------------------------- E5

def e5_model_size(ctx):
    """The precision sweep on three model sizes, each compared with its own FP32 version."""
    rows = []
    specs = PRECISION_SWEEP + [QuantSpec("int4", "per_tensor")]
    for size in MODEL_SIZES:
        if not os.path.exists(checkpoint_path(size)):
            print(f"  [E5] no checkpoint for {size!r}, skipping")
            continue
        model = ctx.fp32_model(size)
        for spec in specs:
            qmodel = quantize_model(model, spec)
            row = quality_row(ctx, "E5", size, qmodel, spec.label, **_spec_fields(spec))
            cpu = torch.device("cpu")
            row["tok_s_cpu"] = generation_speed(qmodel, ctx.gen_prompt, ctx.gen_new, cpu, repeats=3)
            if ctx.device.type != "cpu":
                row["tok_s_gpu"] = generation_speed(qmodel, ctx.gen_prompt, ctx.gen_new, ctx.device, repeats=3)
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------- E6

def e6_gpt2(ctx):
    """Stretch goal: the same quantizer on pretrained GPT-2 small (124M parameters), evaluated
    on the WikiText-2 test set with GPT-2's tokenizer. Quality and estimated storage only."""
    from transformers import GPT2LMHeadModel

    rows_wt2 = data.prepare_wikitext2("test", max_rows=8 if ctx.quick else None)
    seq_len = rows_wt2.shape[1] - 1

    def forward(model, ids):
        return model(ids).logits

    reference = GPT2LMHeadModel.from_pretrained("gpt2").eval().to(ctx.device)
    base = evaluate(reference, rows_wt2, ctx.device, batch_size=4, forward=forward)
    fp32_bytes = gpt2_storage_report(reference, FP32)["total_bytes"]
    print(f"  [E6] GPT-2 small FP32: perplexity {base['ppl']:.2f} on {base['tokens']:,} WikiText-2 test tokens")

    def run(spec, components=GPT2_COMPONENTS, protected=None, label="", **fields):
        """Quantize a fresh copy of GPT-2 (all components, or a single one) and score it."""
        single = len(components) == 1
        qmodel = GPT2LMHeadModel.from_pretrained("gpt2").eval()
        fake_quantize_gpt2(qmodel, spec, components, protected).to(ctx.device)
        res = evaluate(qmodel, rows_wt2, ctx.device, reference=reference, batch_size=4, forward=forward)
        rel, low, high = relative_ppl_interval(res["nll_per_window"], base["nll_per_window"], seq_len)
        row = dict(
            experiment="E6", model="gpt2-small", **_spec_fields(spec),
            config=spec.label + (f": {components[0]}" if single else "") + label,
            components=components[0] if single else "",
            ppl=res["ppl"], ppl_fp32=base["ppl"], rel_ppl=rel, rel_ppl_lo=low, rel_ppl_hi=high,
            top1_agreement=res["top1_agreement"], kl=res["kl"], eval_tokens=res["tokens"], **fields)
        if not single:      # the storage estimate assumes every matrix uses this format
            store = gpt2_storage_report(qmodel, spec, protected)
            row.update(storage_mb=store["total_bytes"] / 1e6, compression=fp32_bytes / store["total_bytes"],
                       bits_per_weight=store["bits_per_weight"], quantized_weights=store["quantized_weights"])
        print(f"  [E6] gpt2   {row['config']:46s} ppl {res['ppl']:10.3f} ({100 * rel:+10.3f}%)  "
              f"agree {100 * res['top1_agreement']:6.2f}%  KL {res['kl']:.2e}", flush=True)
        return row

    # E1 and E2 on GPT-2: every format, all weight matrices
    specs = [FP32, QuantSpec("fp16")] + [QuantSpec(p, g, gs) for p in ("int8", "int4") for g, gs in GRANULARITIES]
    rows = [run(spec) for spec in specs]

    # E3 on GPT-2: which component is responsible for the INT4 result?
    int4 = QuantSpec("int4", "per_channel")
    rows += [run(int4, (component,)) for component in GPT2_COMPONENTS]

    # E4 on GPT-2: keep a few input channels of every linear layer in FP16. Calibration uses 16
    # windows of the WikiText-2 *training* split, never the test windows.
    calib = data.prepare_wikitext2("train", max_rows=2 if ctx.quick else 16)
    calib = torch.from_numpy(calib[:, :-1].astype(np.int64)).to(ctx.device)
    stats = collect_gpt2_input_absmax(reference, calib.split(4))
    torch.save(stats, os.path.join(ctx.out_dir, "e6_activation_scores.pt"))
    cpu_model = GPT2LMHeadModel.from_pretrained("gpt2")
    for fraction in (0.01, 0.05):
        for mode, seeds in (("activation", [""]), ("weight", [""]), ("random", range(3))):
            for seed in seeds:
                generator = torch.Generator().manual_seed(seed) if mode == "random" else None
                protected = select_gpt2_channels(cpu_model, fraction, mode, stats, generator)
                label = f" + {100 * fraction:g}% {mode}" + (f" #{seed}" if mode == "random" else "")
                rows.append(run(int4, protected=protected, label=label, protect_mode=mode,
                                protect_fraction=fraction, seed=seed))
    # the most accurate 4-bit format of this study: fine scales and protected channels together
    group32 = QuantSpec("int4", "group", 32)
    protected = select_gpt2_channels(cpu_model, 0.01, "activation", stats)
    rows.append(run(group32, protected=protected, label=" + 1% activation", protect_mode="activation",
                    protect_fraction=0.01))
    return rows


EXPERIMENTS = {
    "e1": e1_precision,
    "e2": e2_granularity,
    "e3": e3_layer_sensitivity,
    "e4": e4_outlier_aware,
    "e5": e5_model_size,
    "e6": e6_gpt2,
}
