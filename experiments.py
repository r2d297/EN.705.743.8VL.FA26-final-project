"""The experiments of the proposal. Each function returns a list of result rows (dicts).

    E1  precision sweep       FP32 / FP16 / INT8 / INT4 on the baseline model, with speed,
                              peak memory and qualitative samples
    E2  scale granularity     per-tensor / per-channel / group-wise scales at INT8 and INT4
    E3  layer sensitivity     INT4 applied to one group of weight matrices at a time
    E4  outlier-aware INT4    a few input channels kept in FP16, chosen by activation size,
                              by weight norm or at random
    E5  model size            the precision sweep on the small / medium / large models
    E6  pretrained GPT-2      E1 and E2, and shorter versions of E3 and E4, on GPT-2 small,
                              evaluated on WikiText-2 (stretch goal, optional)

The hypotheses of the proposal that these experiments test. They are expectations to be
checked against the result rows, not findings:

    H1  size             weight storage shrinks roughly in proportion to the bit width, minus
                         the overhead of the FP32 scales (small per channel, larger per
                         group); peak inference memory may shrink less than storage, because
                         weights are dequantized to FP32 in forward                  (E1, E2)
    H2  quality, 8 bit   FP16 and per-channel INT8 stay close to the FP32 perplexity      (E1)
    H3  quality, 4 bit   per-tensor INT4 degrades sharply, because a few large weights
                         stretch the one shared scale; per-channel and group-wise scales
                         recover most of the loss and protecting outlier channels recovers
                         more                                                        (E2, E4)
    H4  sensitivity      the output head and the token embedding are the most fragile
                         components, the MLP matrices the most tolerant                  (E3)
    H5  speed            little or no speed-up: dequantizing on every forward pass costs
                         work, and a model this small is probably not memory-bound       (E1)
    H6  model size       at the same bit width, larger models lose less perplexity relative
                         to their own FP32 version                                       (E5)

How the pieces fit together. A Context loads the held-out windows once and caches each of our
FP32 models together with its per-window losses. An experiment asks quant.quantize_model() for a
quantized copy of an FP32 model (the original is deep-copied, never modified and never
retrained: this is post-training quantization) and passes the copy to quality_row(), which
scores it with evaluate.py and counts its stored bytes. One row describes one quantized
configuration; its columns are listed in FIELDS.

Every quantized model is compared with the FP32 model it was derived from, on the same
held-out windows. E1-E4 all use the model named by BASELINE, so their rows share one FP32
reference and can be compared with each other directly. E5 and E6 compare each model with its
own FP32 version, so across models only the relative changes are comparable.

main.py runs these functions (it looks them up in EXPERIMENTS) and writes the rows to
results/results.csv, or to results_quick/results.csv with --quick. plots.py turns that file
into the figures and the summary tables.
"""

import os

import numpy as np
import torch

import data
from evaluate import (evaluate, generation_speed, peak_inference_memory,
                      relative_ppl_book_interval, relative_ppl_interval,
                      sample_text)
from gpt import load_checkpoint
from quant import COMPONENTS, QuantSpec, quantize_model, storage_report
from quant.calibrate import collect_input_absmax, select_channels
from quant.hf_gpt2 import (GPT2_COMPONENTS, collect_gpt2_input_absmax, fake_quantize_gpt2,
                           gpt2_storage_report, select_gpt2_channels)
from train import MODEL_SIZES, checkpoint_path

# The model of E1-E4, a key of train.MODEL_SIZES. All four pass this one name to
# Context.fp32_model() and to quality_row(), which gives them a single FP32 reference.
BASELINE = "medium"

# "fp32" means "leave the weights alone": quantize_model() then returns an unchanged copy, so
# an FP32 row goes through exactly the same measurement code as the quantized rows.
FP32 = QuantSpec("fp32")

# The four formats of E1 and E5. The integer formats use one scale per output channel (one per
# row of the weight matrix), the setting of the proposal; E2 is the experiment that varies it.
PRECISION_SWEEP = [FP32, QuantSpec("fp16"), QuantSpec("int8", "per_channel"), QuantSpec("int4", "per_channel")]

# (granularity, group_size) pairs of E2 and E6, from the coarsest scale to the finest: one scale
# per matrix, one per row, then one per 128 / 64 / 32 consecutive weights inside a row. A scale
# is absmax / qmax over the weights that share it, and rounding moves a weight by at most
# scale / 2. Letting fewer weights share a scale can therefore only shrink the error bound; the
# price is more FP32 scale values to store.
GRANULARITIES = [("per_tensor", None), ("per_channel", None), ("group", 128), ("group", 64), ("group", 32)]

# Prompts of the qualitative samples of E1. They contain only characters of the tokenizer's base
# vocabulary (data.BASE_VOCAB), so decode(encode(prompt)) == prompt. _write_samples() relies on
# that when it cuts the prompt off a generated text by its length in characters.
SAMPLE_PROMPTS = [
    "It was a dark and stormy night, and the",
    "\"My dear,\" said the old lady, \"I",
    "The king looked upon his enemies and",
]

# column order of results.csv
#
# A row sets only the columns that apply to it; main.write_results() writes the others as empty
# cells. The columns fall into four groups:
#
#   what was quantized
#     experiment        "E1" ... "E6"
#     model             "small" / "medium" / "large" (a key of train.MODEL_SIZES) or "gpt2-small"
#     config            readable name of the configuration, printed in the log and the tables
#     precision         "fp32", "fp16", "int8", "int4", or "mixed" for the E3 follow-up row
#     granularity       "per_tensor", "per_channel" or "group"; empty for fp32 and fp16
#     group_size        weights per scale when granularity is "group"
#     components        the one component that was quantized (E3, E6), "mixed:<component>" for
#                       the E3 follow-up row; empty when all components were quantized
#     protect_mode      how the FP16 input channels were chosen: "none", "activation", "weight"
#                       or "random" (E4, E6)
#     protect_fraction  share of each linear layer's input channels kept in FP16
#     seed              seed of the random channel draw
#
#   quality, on the held-out windows
#     ppl, ppl_fp32     perplexity of the quantized model and of its FP32 original
#     rel_ppl           ppl / ppl_fp32 - 1, the relative perplexity change
#     rel_ppl_lo, _hi   95% paired bootstrap interval of rel_ppl, test windows resampled
#     rel_ppl_book_lo, _hi  the same interval with whole test books resampled (E1-E5; empty
#                       in E6, whose test text is not divided into books)
#     top1_agreement    fraction of positions where the most likely next token is the same as
#                       the FP32 model's
#     kl                mean KL(FP32 || quantized) per position, in nats
#
#   storage (MB = 1e6 bytes; counted from the state_dict for our models, estimated in E6, and
#   left empty in the single-component rows of E6)
#     storage_mb        the whole model, including what stays in FP32 (biases, LayerNorm and
#                       any matrix that was not quantized)
#     compression       stored bytes of the FP32 model / stored bytes of this model
#     bits_per_weight   bits spent per quantized weight, scales and protected columns included
#     scales_mb         the FP32 scale factors alone (E1-E5)
#     protected_mb      the FP16 protected columns and their indices alone (E1-E5)
#     quantized_weights number of weights in the matrices held in reduced precision, their
#                       protected columns included; 0 in an FP32 row of E1 or E5. E6 counts
#                       every weight matrix of GPT-2 here, also in its FP32 row.
#
#   run time, and the size of the evaluation
#     peak_mem_mb       peak tensor memory while generating on the CPU (E1): the stored bytes
#                       plus transient_mem_mb
#     transient_mem_mb  the most memory allocated on top of the stored model at any moment of
#                       the generation: activations and dequantized FP32 copies of weights
#     tok_s_cpu         generated tokens per second on the CPU (E1, E5)
#     tok_s_gpu         the same on the evaluation device when that is not the CPU (CUDA or MPS)
#     eval_tokens       number of predicted tokens that ppl is computed over
FIELDS = [
    "experiment", "model", "config", "precision", "granularity", "group_size", "components",
    "protect_mode", "protect_fraction", "seed",
    "ppl", "ppl_fp32", "rel_ppl", "rel_ppl_lo", "rel_ppl_hi", "rel_ppl_book_lo", "rel_ppl_book_hi",
    "top1_agreement", "kl",
    "storage_mb", "compression", "bits_per_weight", "scales_mb", "protected_mb", "quantized_weights",
    "peak_mem_mb", "transient_mem_mb", "tok_s_cpu", "tok_s_gpu", "eval_tokens",
]


class Context:
    """State shared by the experiments: device, held-out data, and the loaded FP32 models.

    main.py builds one Context and passes it to every experiment. Because the test windows are
    loaded once here and the FP32 models and their losses are cached here, E1-E5 are scored on
    the same windows, and experiments that use the same model are compared with the same FP32
    numbers. (E6 takes only the device, the output directory and the quick flag from here: it
    loads GPT-2 and WikiText-2 itself.)

    Attributes:
        device      torch.device the models are evaluated on
        out_dir     directory for the side outputs (samples.md, the activation score files)
        quick       True for the smoke test of main.py --quick
        test_rows   uint16 array (n_windows, seq_len + 1) of held-out token ids; one row is one
                    non-overlapping window: its first seq_len tokens are the inputs and its
                    last seq_len tokens the targets
        test_books  int array (n_windows,): the position of the book each test window was cut
                    from, aligned with test_rows; the unit of the book-level bootstrap interval
        val_rows    uint16 array of the same row length, from the validation books; used when
                    an experiment has to choose something (E3 picks the component of its
                    mixed-precision follow-up), so that no choice is made on the test rows
        calib_rows  uint16 array of the same row length, drawn from the training books; used
                    only to collect the activation statistics of E4
        seq_len     number of predicted tokens per window
        tokenizer   the BPE tokenizer of our models (encodes the sample prompts in E1)
        gen_prompt  list of 64 token ids (the start of the first test window), the prompt of
                    every speed and memory measurement
        gen_new     number of tokens generated in those measurements
        sample_new  number of tokens generated for each qualitative text sample of E1
    """

    def __init__(self, device, out_dir, quick=False):
        """
        param device  : torch.device used for evaluation (cpu, mps or cuda)
        param out_dir : existing directory that receives the side outputs
        param quick   : True keeps every 20th test window and generates fewer tokens

        data.prepare_booksum() must have run before: the splits and the tokenizer are read
        from disk here.
        """
        self.device = device
        self.out_dir = out_dir
        self.quick = quick
        self.test_rows = data.load_split("test")
        self.test_books = data.book_of_row("test")
        self.calib_rows = data.load_split("calib")
        self.val_rows = data.load_split("val")
        if quick:                                    # smoke test: every 20th test window
            self.test_rows = self.test_rows[::20]
            self.test_books = self.test_books[::20]      # stays aligned with the rows
            self.val_rows = self.val_rows[::20]
        # a row holds seq_len inputs and one extra token, so that every input has a target
        self.seq_len = self.test_rows.shape[1] - 1
        self.tokenizer = data.load_tokenizer()
        # The same prompt and the same number of new tokens for every model, so that timings
        # and memory peaks differ only through the weight format.
        self.gen_prompt = self.test_rows[0, :64].tolist()
        self.gen_new = 16 if quick else 192                   # 64 + 192 = 256, the context length
        self.sample_new = 10 if quick else 60
        # caches keyed by model name: the FP32 models and their evaluate() results
        self._models, self._fp32_eval, self._fp32_val_ppl = {}, {}, {}

    def fp32_model(self, name):
        """The trained FP32 model `name`, loaded from its checkpoint on first use and cached.

        param name : a key of train.MODEL_SIZES ("small", "medium" or "large")
        returns the GPTModel in eval mode on self.device. Every caller gets the same object;
        that is safe because quantize_model() works on a deep copy and never changes it.
        """
        if name not in self._models:
            self._models[name] = load_checkpoint(checkpoint_path(name), self.device)
        return self._models[name]

    def fp32_eval(self, name):
        """FP32 per-window losses on the test rows (computed once per model).

        param name : a key of train.MODEL_SIZES
        returns the dict of evaluate() for the FP32 model: nll_per_window (float64 array
        (n_windows,), summed negative log-likelihood of each window in nats), tokens, loss and
        ppl. quality_row() pairs nll_per_window with the losses of each quantized model, so the
        FP32 side of every comparison is this one cached array.
        """
        if name not in self._fp32_eval:
            self._fp32_eval[name] = evaluate(self.fp32_model(name), self.test_rows, self.device)
        return self._fp32_eval[name]

    def val_change(self, name, qmodel):
        """Relative perplexity change of `qmodel` against FP32 model `name` on the validation rows.

        The validation counterpart of the rel_ppl column, for choices made inside an
        experiment. Nothing computed here is written to results.csv.

        param name   : a key of train.MODEL_SIZES, the FP32 model `qmodel` was derived from
        param qmodel : a quantized copy of that model, on self.device
        returns ppl_quantized / ppl_fp32 - 1 on self.val_rows (the FP32 value is cached)
        """
        if name not in self._fp32_val_ppl:
            self._fp32_val_ppl[name] = evaluate(self.fp32_model(name), self.val_rows, self.device)["ppl"]
        return evaluate(qmodel, self.val_rows, self.device)["ppl"] / self._fp32_val_ppl[name] - 1


def _spec_fields(spec):
    """The precision / granularity / group_size columns of a result row for one QuantSpec.

    param spec : a QuantSpec
    returns a dict with those three keys. Granularity is left empty for fp32 and fp16, which
    have no scales, and group_size is empty unless the spec sets one.
    """
    return dict(precision=spec.precision,
                granularity=spec.granularity if spec.is_integer else "",
                group_size=spec.group_size or "")


def quality_row(ctx, experiment, model_name, qmodel, config, **fields):
    """Evaluate one quantized model against its FP32 original and build a result row.

    Used by E1-E5, i.e. for every model built by quantize_model(). (E6 builds its rows itself,
    because GPT-2 is quantized in place and its storage is estimated.)

    param ctx        : the shared Context
    param experiment : "E1" ... "E5", written to the `experiment` column
    param model_name : key of train.MODEL_SIZES of the FP32 model that `qmodel` was derived
                       from; it selects the FP32 model and the cached FP32 losses to compare with
    param qmodel     : the model returned by quantize_model()
    param config     : readable name of the configuration (the `config` column)
    param fields     : further columns of the row, e.g. the output of _spec_fields()

    returns a dict with the quality and storage columns described at FIELDS. One line per row
    is also printed, so the log shows the progress of an experiment.
    """
    fp32 = ctx.fp32_model(model_name)
    base = ctx.fp32_eval(model_name)
    qmodel = qmodel.to(ctx.device)
    # reference=fp32 adds top-1 agreement and KL divergence to the result. These two can reveal
    # a change in the predictions that the perplexity, an average, hides.
    res = evaluate(qmodel, ctx.test_rows, ctx.device, reference=fp32)
    # Paired comparison: both arrays hold the summed NLL of the same windows, shape (n_windows,),
    # so the difficulty of each window cancels in the difference and the bootstrap interval
    # covers only the change that quantization causes.
    rel, low, high = relative_ppl_interval(res["nll_per_window"], base["nll_per_window"], ctx.seq_len)
    # The same comparison with whole books as the resampling unit. Windows of one book are not
    # independent, so this interval is usually wider; it is reported next to the first one as a
    # sensitivity check (see evaluate.relative_ppl_book_interval for what it covers).
    book_low, book_high = relative_ppl_book_interval(res["nll_per_window"], base["nll_per_window"],
                                                     ctx.seq_len, ctx.test_books)
    # Bytes of everything in the state_dict. Scales, biases and LayerNorm parameters are
    # counted, so `compression` is the ratio for the whole stored model and not the nominal
    # 32 / bits of the quantized weights alone.
    store, store_fp32 = storage_report(qmodel), storage_report(fp32)
    row = dict(
        experiment=experiment, model=model_name, config=config,
        ppl=res["ppl"], ppl_fp32=base["ppl"], rel_ppl=rel, rel_ppl_lo=low, rel_ppl_hi=high,
        rel_ppl_book_lo=book_low, rel_ppl_book_hi=book_high,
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
    """Generation speed (CPU and, if present, GPU) and peak tensor memory of one model.

    These are the measurements behind H5 (speed) and the memory part of H1. Generation is
    greedy and has no KV cache (evaluate.generate_greedy), so every new token is a full forward
    pass in which the stored weights are dequantized to FP32 again. That repeated conversion
    is the extra work H5 refers to. The temporary FP32 copies are also part of the transient
    memory peak, together with the activations and the attention intermediates; the
    measurement gives the peak of all of them and does not separate them.

    param ctx    : the shared Context (supplies the fixed prompt and the number of new tokens)
    param qmodel : the model to measure; it is moved between devices during the measurement
                   and is back on ctx.device when the function returns

    returns a dict of result columns: tok_s_cpu (median tokens per second on the CPU),
    peak_mem_mb and transient_mem_mb (in units of 1e6 bytes, measured on the CPU), and
    tok_s_gpu when ctx.device is not the CPU.
    """
    cpu = torch.device("cpu")
    fields = dict(tok_s_cpu=generation_speed(qmodel, ctx.gen_prompt, ctx.gen_new, cpu))
    # Memory is measured on the CPU for every model, whatever ctx.device is: the profiler used
    # by peak_inference_memory() follows the allocations of the CPU allocator.
    memory = peak_inference_memory(qmodel, ctx.gen_prompt, ctx.gen_new)
    fields["peak_mem_mb"] = memory["peak_bytes"] / 1e6
    fields["transient_mem_mb"] = memory["transient_peak_bytes"] / 1e6
    # The column is called tok_s_gpu, but it holds the speed on ctx.device, CUDA or Apple MPS.
    if ctx.device.type != "cpu":
        fields["tok_s_gpu"] = generation_speed(qmodel, ctx.gen_prompt, ctx.gen_new, ctx.device)
    # the measurements move the model between devices; leave it on ctx.device for the caller
    qmodel.to(ctx.device)
    gpu_speed = f", {fields['tok_s_gpu']:.0f} tok/s {ctx.device.type}" if "tok_s_gpu" in fields else ""
    print(f"      speed {fields['tok_s_cpu']:.0f} tok/s cpu{gpu_speed};  "
          f"peak memory {fields['peak_mem_mb']:.2f} MB", flush=True)
    return fields


# ------------------------------------------------------------------------------------- E1

def e1_precision(ctx):
    """FP32 vs FP16 vs INT8 vs INT4 (per-channel scales) on the baseline model.

    Question: what is the trade-off between stored size and quality as the weight precision
    drops? The experiment tests
        H1 (size)            columns storage_mb, compression and bits_per_weight, and
                             peak_mem_mb for the part of H1 about inference memory
        H2 (quality, 8 bit)  columns ppl, rel_ppl with its interval, top1_agreement and kl
                             of the FP16 and INT8 rows
        H5 (speed)           columns tok_s_cpu and tok_s_gpu

    Held fixed: the model (BASELINE), the held-out windows, the generation prompt, the scale
    granularity of the integer formats (per-channel), and the set of quantized matrices (all
    six components). Varied: the storage precision only.

    param ctx : the shared Context
    returns one row per format of PRECISION_SWEEP, in that order. The FP32 row is measured on
    an unquantized copy of the baseline and is the reference for the storage, memory and speed
    columns of the other rows.

    Side output: samples.md in ctx.out_dir (see _write_samples).
    """
    model = ctx.fp32_model(BASELINE)
    rows, samples = [], []
    # Per-tensor INT4 belongs to E2, not to this sweep. It is quantized here as well only to
    # add the coarsest 4-bit format to the qualitative samples; it produces no result row.
    specs = PRECISION_SWEEP + [QuantSpec("int4", "per_tensor")]
    for spec in specs:
        qmodel = quantize_model(model, spec)
        if spec in PRECISION_SWEEP:
            row = quality_row(ctx, "E1", BASELINE, qmodel, spec.label, **_spec_fields(spec))
            row.update(runtime_fields(ctx, qmodel))
            rows.append(row)
        # sample_text() reseeds NumPy, which the sampler draws from, on every call: each format
        # starts every prompt from the same random state, so the texts differ only through
        # the weights. It leaves qmodel on the CPU; the model is not used again after this.
        samples.append((spec.label, [sample_text(qmodel, ctx.tokenizer, p, n_new=ctx.sample_new)
                                     for p in SAMPLE_PROMPTS]))
    _write_samples(ctx, samples)
    return rows


def _write_samples(ctx, samples):
    """Side-by-side generations: same prompt, same seed, one line per format under each prompt.

    param ctx     : the shared Context; the file is written to ctx.out_dir/samples.md
    param samples : list of (format label, [generated text for each of SAMPLE_PROMPTS]). A
                    generated text starts with its prompt, because sample_text() decodes the
                    prompt ids together with the new ones.
    """
    path = os.path.join(ctx.out_dir, "samples.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Qualitative samples (E1)\n\n"
                f"Model: {BASELINE}. Assignment 7 sampler, temperature 0.8, top-k 40, seed 0, "
                f"{ctx.sample_new} new tokens. The prompt is in bold. Because the seed is fixed, two models print the same "
                "text until their next-token distributions differ enough to flip a sampled token.\n")
        for i, prompt in enumerate(SAMPLE_PROMPTS):
            f.write(f"\n## Prompt {i + 1}\n\n")
            for label, texts in samples:
                # texts[i] begins with the prompt itself (see SAMPLE_PROMPTS); print the prompt
                # in bold and after it only the generated continuation
                f.write(f"- **{label}**: **{prompt}**{texts[i][len(prompt):]}\n")
    print(f"  [E1] wrote {path}")


# ------------------------------------------------------------------------------------- E2

def e2_granularity(ctx):
    """How much of the quantization loss is due to a coarse scale? INT8 and INT4, five ways of
    sharing scales, from one per tensor to one per 32 weights.

    The experiment tests
        H3 (quality, 4 bit)  a scale is the largest |w| of the weights that share it, divided
                             by qmax. H3 expects that with one scale per tensor a few large
                             weights set the step for the whole matrix, so that most weights
                             use only a few of the 15 levels of INT4, and that scales shared
                             by a row or a group recover most of the loss.
        H1 (size)            the part about overhead: every scale is one FP32 number, so finer
                             sharing costs storage. Columns scales_mb and bits_per_weight.

    Held fixed: the model (BASELINE), the held-out windows, and the set of quantized matrices
    (all six components). Varied: the bit width (INT8, INT4) and the granularity of the scales
    (GRANULARITIES). INT8 is included to see whether granularity matters when 255 levels are
    available.

    param ctx : the shared Context
    returns one row per (precision, granularity) pair, the five INT8 rows first. In a row,
    `granularity` and `group_size` say how scales are shared, rel_ppl is the quality cost of
    that choice and bits_per_weight its storage cost. The two per-channel rows are the same
    configurations as the INT8 and INT4 rows of E1.
    """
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
    harder and makes the ranking easier to see.

    Question: which parts of the model are fragile? The experiment tests H4, which expects the
    output head and the token embedding to be the most sensitive (the rounding error of the
    head goes straight into the logits, that of the token embedding into the input of every
    position) and the MLP matrices, which hold most of the block parameters, to be the most
    tolerant.

    Held fixed: the model (BASELINE), the held-out windows and the bit width (INT4). Varied:
    which one of quant.COMPONENTS is quantized (token_embedding, position_embedding, W_qkv,
    W_o, mlp, output_head) and the scale granularity. W_qkv, W_o and mlp each stand for the
    matrices of that kind in all blocks together.

    param ctx : the shared Context
    returns
        one row per (granularity, component), the six per-channel rows first. Since every
        other matrix is still FP32, rel_ppl is the perplexity change caused by the rounding
        error of that component alone. `components` names it and quantized_weights is its
        number of weights, which differs widely between components.
        one final row, the mixed-precision follow-up described in the code below.
    """
    model = ctx.fp32_model(BASELINE)
    rows = []
    val_change = {}            # component -> perplexity change on the validation rows
    for granularity in ("per_channel", "per_tensor"):
        spec = QuantSpec("int4", granularity)
        for component in COMPONENTS:
            # components=(component,) quantizes that group only; every other matrix of the
            # copy stays in FP32
            qmodel = quantize_model(model, spec, components=(component,))
            rows.append(quality_row(ctx, "E3", BASELINE, qmodel, f"{spec.label}: {component}",
                                    components=component, **_spec_fields(spec)))
            if granularity == "per_channel":
                val_change[component] = ctx.val_change(BASELINE, qmodel)

    # Follow-up: if the effects add up, giving 8 bits to the most sensitive component alone
    # should remove about that component's share of the all-INT4 loss.
    # `worst` is the component with the largest perplexity increase among the six per-channel
    # single-component models. It is chosen on the VALIDATION rows: the mixed model is scored
    # on the test rows, and a choice made on the same rows it is scored on would be biased.
    # The mixed model stores `worst` as per-channel INT8 and the other five components as
    # per-channel INT4, so its row is to be compared with the all-INT4 per-channel row of E1
    # on one side and with the single-component row of `worst` on the other.
    int4, int8 = QuantSpec("int4", "per_channel"), QuantSpec("int8", "per_channel")
    worst = max(val_change, key=val_change.get)
    print("  [E3] validation perplexity change per component: "
          + ", ".join(f"{c} {v:+.2%}" for c, v in val_change.items()) + f" -> INT8 for {worst}")
    mixed = quantize_model(model, int4, overrides={worst: int8})
    rows.append(quality_row(ctx, "E3", BASELINE, mixed, f"mixed: {worst} INT8, rest INT4",
                            components=f"mixed:{worst}", precision="mixed", granularity="per_channel"))
    return rows


# ------------------------------------------------------------------------------------- E4

def e4_outlier_aware(ctx, fractions=(0.01, 0.02, 0.05), random_draws=5):
    """Per-channel INT4 with a small share of each linear layer's input channels kept in FP16.
    Channels are chosen by calibration activation size, by weight norm, or at random.

    Question: does picking the protected channels by activation beat a random pick of the same
    size, and at what storage cost? The experiment tests the last part of H3, that an
    outlier-aware variant recovers more of the INT4 loss than per-channel scales alone.

    Idea (AWQ, see quant/calibrate.py): in y = x W^T the rounding error of column j of W is
    multiplied by the activation x_j, so an input channel that is sometimes very large
    amplifies the error of its weights. Keeping the weight columns of such channels in FP16
    replaces their INT4 rounding error by the much smaller FP16 one, and since a protected
    column is also left out of the absmax, it cannot stretch the scales of the rows. "weight"
    and "random" are the two controls: if they do as well as "activation", the gain comes from
    the extra bits and not from the choice of channels.

    Held fixed: the model (BASELINE), the held-out windows, the base format (per-channel INT4
    on all six components) and the calibration windows. Varied: the share of protected input
    channels and the way they are chosen. Protection applies to the matrices that multiply an
    activation vector (W_qkv, W_o, fc1 and fc2 of every block, and the output head). The two
    embedding tables are only indexed, so they are plain per-channel INT4 in every row.

    param ctx          : the shared Context
    param fractions    : shares of each matrix's input channels to protect; a positive share
                         always protects at least one channel per matrix
    param random_draws : number of independent random selections per share (seeds 0, 1, ...)

    returns
        one "none" row: per-channel INT4 without protection, the reference of this experiment
        (the same configuration as the INT4 row of E1)
        per share: one "activation" row, one "weight" row and `random_draws` "random" rows
    In a row, protect_mode / protect_fraction / seed identify the selection, rel_ppl is what is
    left of the perplexity increase, and protected_mb, storage_mb and bits_per_weight show the
    storage paid for the FP16 columns and their indices.
    """
    model = ctx.fp32_model(BASELINE)
    spec = QuantSpec("int4", "per_channel")

    # Calibration inputs, long tensor (n_calib, seq_len): the last token of a row is only ever
    # a target, so it is dropped. The rows come from the training books (data.py), which keeps
    # the choice of channels independent of the test windows. Batches of 16 windows.
    calib = torch.from_numpy(ctx.calib_rows[:, :-1].astype(np.int64)).to(ctx.device)
    # stats = {weight name: (in_features,) tensor}: for every input channel of that matrix the
    # largest |activation| seen at any position of any calibration window
    stats = collect_input_absmax(model, calib.split(16))
    torch.save(stats, os.path.join(ctx.out_dir, "e4_activation_scores.pt"))   # for the figure

    def run(mode, fraction, seed=""):
        """Quantize the baseline with one channel selection and return its result row.

        param mode     : "none", "activation", "weight" or "random"
        param fraction : share of input channels to protect; 0.0 protects nothing
        param seed     : seed of the draw for mode "random"; left empty for the other modes
        """
        # A new generator per row makes every random draw reproducible on its own, independent
        # of the rows that ran before it.
        generator = torch.Generator().manual_seed(seed) if mode == "random" else None
        # protected = {weight name: sorted long tensor of input-channel (column) indices}
        protected = select_channels(model, fraction, mode, stats, generator) if fraction else None
        qmodel = quantize_model(model, spec, protected=protected)
        label = f"{spec.label} + {100 * fraction:g}% {mode}" + (f" #{seed}" if mode == "random" else "")
        return quality_row(ctx, "E4", BASELINE, qmodel, label, protect_mode=mode,
                           protect_fraction=fraction, seed=seed, **_spec_fields(spec))

    rows = [run("none", 0.0)]
    for fraction in fractions:
        rows.append(run("activation", fraction))
        rows.append(run("weight", fraction))
        # Several draws, because one random selection could be lucky or unlucky; plots.py
        # reports their mean and their range.
        rows += [run("random", fraction, seed) for seed in range(random_draws)]
    return rows


# ------------------------------------------------------------------------------------- E5

def e5_model_size(ctx):
    """The precision sweep on three model sizes, each compared with its own FP32 version.

    Question: do larger models tolerate quantization better? The experiment tests H6, which
    expects a larger model to lose less perplexity relative to its own FP32 version at the same
    bit width.

    Held fixed: the formats, the held-out windows and, through train.py, everything about
    training except depth and width (data, tokenizer, token budget, optimizer and schedule).
    Varied: the model size, the keys of train.MODEL_SIZES. Every size has its own FP32
    perplexity, so the quantity to compare across sizes is rel_ppl and not ppl; quality_row()
    computes it against the FP32 model of the same size.

    param ctx : the shared Context
    returns one row per (model size, format): the four formats of PRECISION_SWEEP and
    per-tensor INT4, the coarsest 4-bit setting. `model` names the size. Besides quality and
    storage a row carries the generation speed (tok_s_cpu, tok_s_gpu) but no memory
    measurement. The "medium" rows repeat configurations of E1 and E2, because medium is the
    baseline model.
    """
    rows = []
    specs = PRECISION_SWEEP + [QuantSpec("int4", "per_tensor")]
    for size in MODEL_SIZES:
        # main.py trains every size that has no checkpoint before it runs E5, so this guard
        # matters only when the function is called without that step
        if not os.path.exists(checkpoint_path(size)):
            print(f"  [E5] no checkpoint for {size!r}, skipping")
            continue
        model = ctx.fp32_model(size)
        for spec in specs:
            qmodel = quantize_model(model, spec)
            # passing `size` as the model name selects that model's own FP32 losses
            row = quality_row(ctx, "E5", size, qmodel, spec.label, **_spec_fields(spec))
            # speed only, with 3 timed generations per device instead of the 5 used in E1
            cpu = torch.device("cpu")
            row["tok_s_cpu"] = generation_speed(qmodel, ctx.gen_prompt, ctx.gen_new, cpu, repeats=3)
            if ctx.device.type != "cpu":
                row["tok_s_gpu"] = generation_speed(qmodel, ctx.gen_prompt, ctx.gen_new, ctx.device, repeats=3)
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------- E6

def e6_gpt2(ctx):
    """Stretch goal: the same quantizer on pretrained GPT-2 small (124M parameters), evaluated
    on the WikiText-2 test set with GPT-2's tokenizer. Quality and estimated storage only.

    Question: do the findings on our small models carry over to a well-trained model on a
    standard benchmark? The experiment revisits H2 and H3 and is exploratory for H6: the model,
    the data, the tokenizer and the context length all differ from E1-E5, so only changes
    relative to GPT-2's own FP32 perplexity can be set beside the earlier rows.

    The quantizer is the same, but it is applied differently (quant/hf_gpt2.py): every weight
    matrix is quantized, dequantized and written back in place, and GPT-2 keeps running its
    own FP32 code. The rounding error is the one our quantized layers would produce, but
    nothing is stored in packed form. Hence storage is estimated and there are no speed or
    memory columns. GPT-2 ties the token embedding to the output head, so the two are one
    component here.

    Held fixed: the pretrained model and the WikiText-2 test windows. Varied, in four parts:
        formats      FP32, FP16, and INT8 / INT4 with each of GRANULARITIES (E1 and E2)
        components   per-channel INT4 on one of GPT2_COMPONENTS at a time (E3)
        protection   per-channel INT4 with 1% or 5% of the input channels of every linear
                     layer in FP16, chosen by activation, by weight norm or at random (E4)
        combination  group-32 INT4 with 1% of the channels protected, chosen by activation

    main.py leaves this experiment out unless it is asked for with --with-e6 or --only e6.

    param ctx : the shared Context; only device, out_dir and quick are used
    returns the rows of the four parts in the order above, with experiment "E6" and model
    "gpt2-small". The quality columns have the same meaning as in quality_row().
    """
    # imported here so that E1-E5 run without the transformers package
    from transformers import GPT2LMHeadModel

    # int32 array (n_windows, 1024 + 1): the test split as non-overlapping windows of GPT-2's
    # context length, each with one extra token so that every input has a target
    rows_wt2 = data.prepare_wikitext2("test", max_rows=8 if ctx.quick else None)
    seq_len = rows_wt2.shape[1] - 1

    def forward(model, ids):
        """Adapter for evaluate(): a Hugging Face model returns an output object, and the
        logits tensor (batch, seq_len, vocab_size) is its .logits attribute."""
        return model(ids).logits

    # The FP32 reference stays untouched for the whole experiment. batch_size=4 instead of the
    # default 64 of evaluate(): a window has 1024 positions here, and in the comparisons below
    # evaluate() holds the (batch, seq_len, vocab_size) log-probabilities of two models at once.
    reference = GPT2LMHeadModel.from_pretrained("gpt2").eval().to(ctx.device)
    base = evaluate(reference, rows_wt2, ctx.device, batch_size=4, forward=forward)
    # the FP32 size comes from the same estimator as the quantized sizes, so that the
    # compression ratio compares like with like
    fp32_bytes = gpt2_storage_report(reference, FP32)["total_bytes"]
    print(f"  [E6] GPT-2 small FP32: perplexity {base['ppl']:.2f} on {base['tokens']:,} WikiText-2 test tokens")

    def run(spec, components=GPT2_COMPONENTS, protected=None, label="", **fields):
        """Quantize a fresh copy of GPT-2 (all components, or a single one) and score it.

        param spec       : the QuantSpec applied to every selected matrix
        param components : the groups of GPT2_COMPONENTS to quantize; the others stay FP32
        param protected  : optional {matrix name: 1-D long tensor of input-channel indices}
                           kept in FP16, as returned by select_gpt2_channels()
        param label      : text appended to the `config` name (describes the protection)
        param fields     : further columns of the row (protect_mode, protect_fraction, seed)

        returns one result row. It has no storage columns when a single component is
        quantized, and never has speed or memory columns.
        """
        single = len(components) == 1
        # fake_quantize_gpt2() overwrites weights in place, so every configuration starts from
        # freshly loaded pretrained weights and `reference` is never touched
        qmodel = GPT2LMHeadModel.from_pretrained("gpt2").eval()
        fake_quantize_gpt2(qmodel, spec, components, protected).to(ctx.device)
        # the same paired comparison as in quality_row(), against GPT-2's own FP32 losses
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
    # (the FP32 row is the unquantized model scored against itself, through the same code path)
    specs = [FP32, QuantSpec("fp16")] + [QuantSpec(p, g, gs) for p in ("int8", "int4") for g, gs in GRANULARITIES]
    rows = [run(spec) for spec in specs]

    # E3 on GPT-2: which component is responsible for the INT4 result?
    # Per-channel scales only, and without the mixed-precision follow-up of e3_layer_sensitivity.
    int4 = QuantSpec("int4", "per_channel")
    rows += [run(int4, (component,)) for component in GPT2_COMPONENTS]

    # E4 on GPT-2: keep a few input channels of every linear layer in FP16. Calibration uses the
    # first 16 windows (2 with --quick) of the WikiText-2 *training* split, never the test
    # windows.
    calib = data.prepare_wikitext2("train", max_rows=2 if ctx.quick else 16)
    # long tensor (n_calib, 1024): inputs only, as in E4; split into batches of 4 windows
    calib = torch.from_numpy(calib[:, :-1].astype(np.int64)).to(ctx.device)
    # stats = {matrix name: (in_features,) tensor of the largest |activation| per input channel}
    stats = collect_gpt2_input_absmax(reference, calib.split(4))
    torch.save(stats, os.path.join(ctx.out_dir, "e6_activation_scores.pt"))
    # an unquantized copy on the CPU: select_gpt2_channels() reads the weight shapes and, for
    # mode "weight", the column norms of the FP32 weights from it
    cpu_model = GPT2LMHeadModel.from_pretrained("gpt2")
    for fraction in (0.01, 0.05):
        # one row each for the two deterministic selections, three seeded rows for the random one
        for mode, seeds in (("activation", [""]), ("weight", [""]), ("random", range(3))):
            for seed in seeds:
                generator = torch.Generator().manual_seed(seed) if mode == "random" else None
                protected = select_gpt2_channels(cpu_model, fraction, mode, stats, generator)
                label = f" + {100 * fraction:g}% {mode}" + (f" #{seed}" if mode == "random" else "")
                rows.append(run(int4, protected=protected, label=label, protect_mode=mode,
                                protect_fraction=fraction, seed=seed))
    # The two remedies for the INT4 loss together: the finest scales of GRANULARITIES and 1% of
    # the input channels protected, chosen by activation.
    group32 = QuantSpec("int4", "group", 32)
    protected = select_gpt2_channels(cpu_model, 0.01, "activation", stats)
    rows.append(run(group32, protected=protected, label=" + 1% activation", protect_mode="activation",
                    protect_fraction=0.01))
    return rows


# Command-line name -> experiment function, in the order main.py runs them. main.py prints the
# first line of each function's docstring as the title of the experiment, and every function
# takes the shared Context as its only required argument.
EXPERIMENTS = {
    "e1": e1_precision,
    "e2": e2_granularity,
    "e3": e3_layer_sensitivity,
    "e4": e4_outlier_aware,
    "e5": e5_model_size,
    "e6": e6_gpt2,
}
