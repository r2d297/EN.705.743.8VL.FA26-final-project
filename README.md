# Post-Training Quantization of a From-Scratch GPT

Final project for **EN.705.743.8VL.FA26**, ChatGPT from Scratch: Building and Training Large
Language Models (Johns Hopkins University, Fall 2026).

Team: Lihua He, Alex Wang

We trained the GPT from our course assignments in FP32 and implemented weight quantization
in PyTorch. The quantized models store weights as FP16, INT8 or INT4 and receive no further
training. E1-E5 compare quality and storage, with speed and memory measurements where
specified below. The optional E6 applies the quantizer to pretrained GPT-2. We use our own
quantization code rather than `torch.ao.quantization` or `bitsandbytes`.

**Contents:** [Quick start](#quick-start) · [Results](#results) · [Baseline and evaluation settings](#baseline-and-evaluation-settings) · [Experiments](#experiments) · [What the code produces](#what-the-code-produces) · [How the quantizer works](#how-the-quantizer-works) · [Layout](#layout) · [Data and models](#data-and-models) · [Reproducibility notes](#reproducibility-notes)

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate     # Python 3.12 (the pinned packages need it)
pip install -r requirements.txt

python -m pytest tests -q                 # 89 unit tests (quantizer, metrics, data handling, run bookkeeping), a few seconds
python main.py --quick                    # end-to-end smoke test, about 3 minutes
python main.py                            # the study: every table and figure of E1-E5, about 5 minutes
```

Two of the tests need something optional and are skipped without it: one runs a quantized
model on Apple MPS, one builds a small GPT-2 with `transformers`.

`main.py` needs an internet connection the first time, to download the BookSum corpus from the
Hugging Face Hub (cached afterwards). No account or token is required. The download is pinned
to one snapshot of the dataset, and the rebuilt data are compared with the fingerprints in
`tokenizer/checksums.json`; a warning is printed if they differ from the data our results were
measured on.

The trained FP32 models are included in `checkpoints/`, so `python main.py` does not train
anything by default. Add `--retrain` to train the three models from scratch first (about 42
more minutes: 5, 12 and 25 minutes for the small, medium and large model). Retraining replaces
the checkpoints and gives slightly different models, so the numbers will then differ from the
tables below, which belong to the committed checkpoints (see
[Reproducibility notes](#reproducibility-notes)). All times were measured on an Apple M4 Max
with the MPS backend.

| Command | What it does |
|---|---|
| `python main.py` | data preparation, E1-E5, figures and tables |
| `python main.py --with-e6` | the same plus E6, the optional pretrained GPT-2 extension (downloads GPT-2 and WikiText-2) |
| `python main.py --only e1 e2` | rerun some experiments; their rows replace the old ones in the CSV. Needs the device that produced the kept rows: on another device the run stops and asks for a full run |
| `python main.py --skip e5` | leave experiments out |
| `python main.py --retrain` | retrain the FP32 models first (replacing `checkpoints/`), then run the experiments. Refused, before anything is trained, if the CSV would keep rows of a retrained model (for example together with `--only e1`) |
| `python main.py --quick` | smoke test: briefly trains throw-away copies of the three models (2M tokens each instead of 100M; later `--quick` runs reuse them), evaluates a slice of the test set, writes to `results_quick/` (never touches `checkpoints/` or `results/`) |
| `python main.py --figures-only` | redraw figures and tables from the existing `results/results.csv` |
| `python main.py --device cpu` | force a device (default: CUDA, then Apple MPS, then CPU) |
| `python train.py medium` | train a single model size; replaces its file in `checkpoints/` without the check of `main.py`, so run `python main.py` afterwards |
| `python data.py` | rebuild the tokenizer and the packed datasets |

## Results

The tables below come from the committed run (`python main.py` on an Apple M4 Max).
[results/results.csv](results/results.csv) contains the raw results, and
[results/summary.md](results/summary.md) presents them as tables. Additional calculations
and measurements from the checkpoint are identified in the text. "Change vs FP32" is `PPL_quantized / PPL_FP32 - 1`
on 358,400 held-out tokens. The baseline is the `medium` model (4.25M parameters, FP32
perplexity 40.41).

The window-level 95% CIs use a paired bootstrap over the 1,400 test windows, with both models
held fixed. They describe sampling uncertainty within these test books and exclude variation
between training runs. Since windows from one book are not independent, we also resample
the 17 books as whole units. These intervals are usually wider (for INT4 per-channel:
[+10.36%, +11.64%] instead of [+10.73%, +11.20%]), although the number of books is still small. Both intervals of every
E1-E5 configuration are in [results/results.csv](results/results.csv); the tables of E1, E2, E3
and E5 in [results/summary.md](results/summary.md) show them too.

### Findings against the hypotheses of the proposal

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Storage shrinks about 2x / 4x / 8x at FP16 / INT8 / INT4 before the overhead of the scales; one scale per 32 weights lowers INT4 to 6.4x; peak memory may shrink less | supported | 1.99x / 3.92x / 7.66x smaller with per-channel scales. One scale per 32 weights: 5.00 bits per weight, which is 6.4x for the quantized weights and 6.31x for the whole model. Peak memory in the E1 workload falls from 23.05 MB to 8.61 MB (2.7x) |
| H2 | FP16 and per-channel INT8 stay within about 1% of the FP32 perplexity | supported | +0.00% and +0.03% perplexity |
| H3 | Per-tensor INT4 degrades sharply; finer scales remove most of the increase; protecting outlier channels removes more | partly supported | +49.95% per tensor, +10.97% per channel, +6.23% per group of 32; protecting 5% of the channels only moves +10.97% to +9.46% |
| H4 | The output head and the token embedding are the most fragile, the MLP the most tolerant | not supported, measured as the perplexity change of a whole component | W_qkv changes perplexity most with either kind of scale, the position embedding least with per-channel scales. Per weight the order is different (see E3) |
| H5 | Little or no speed-up, possibly a slowdown | supported | generation is slower, not faster: 282 tokens/s in FP32, 110 tokens/s in INT4 on the CPU (2.55 times the time per token) |
| H6 | Larger models have a smaller perplexity increase at the same bit width | supported at INT4 within our three models | INT4 per-channel: +31.72% (0.9M), +10.97% (4.2M), +6.83% (12.3M). At INT8 the small model has the largest increase (+0.09%), but the increase does not keep falling with size: medium (+0.03%) and large (+0.04%) are not separated. At FP16 the change is within 0.001% at every size |

### E1: precision sweep

![E1: stored size, peak memory, perplexity change and CPU speed for FP32, FP16, INT8 and INT4](results/figures/fig_e1_precision.png)

| Format | Stored size | Compression | Peak memory | Perplexity | Change vs FP32 [95% CI, windows] | 95% CI, books | Top-1 agreement with FP32 | Tokens/s CPU | Tokens/s GPU |
|---|---|---|---|---|---|---|---|---|---|
| FP32 | 16.99 MB | 1.00x | 23.05 MB | 40.41 | | | | 282 | 316 |
| FP16 | 8.52 MB | 1.99x | 14.84 MB | 40.41 | +0.00% [-0.00, +0.00] | [-0.00, +0.00] | 99.9% | 233 | 305 |
| INT8 per-channel | 4.34 MB | 3.92x | 10.66 MB | 40.43 | +0.03% [+0.02, +0.04] | [+0.01, +0.05] | 98.2% | 201 | 280 |
| INT4 per-channel | 2.22 MB | 7.66x | 8.61 MB | 44.85 | +10.97% [+10.73, +11.20] | [+10.36, +11.64] | 72.1% | 110 | 232 |

INT8 uses about a quarter of the FP32 storage with a 0.03% perplexity increase. INT4 halves
that storage again, with a 10.97% increase. Generation is slower in this implementation,
which reconstructs FP32 weights on each forward pass instead of using integer matrix
multiplication. The GPU measurements use Apple MPS. Timings vary between runs; the other
columns were reproduced in the setup described in [Reproducibility notes](#reproducibility-notes).

Peak memory is the stored size plus the peak of all temporary tensors during generation
(activations, attention intermediates, dequantized weights and unpacked codes together). That
temporary part (column `transient_mem_mb`) is 6.06 MB for FP32 and 6.32 to 6.39 MB for the
three other formats. From FP32 to INT4, the peak falls by 14.44 MB and storage by 14.77 MB.
The absolute savings are similar, but the ratios differ (2.7x versus 7.66x) because temporary
memory does not shrink. We measure its total peak without attributing it to individual tensor
types. The workload is one sequence on the CPU, with a 64-token prompt and 192 generated tokens.

[results/samples.md](results/samples.md) shows text generated by each format from the same
prompts and seed.

### E2: scale granularity

<img src="results/figures/fig_e2_granularity.png" width="520" alt="E2: perplexity change for one scale per tensor, per channel and per group of 128, 64 or 32 weights, at INT8 and INT4">

| Scales | INT8 change | INT8 bits/weight | INT4 change | INT4 bits/weight | INT4 stored size |
|---|---|---|---|---|---|
| one per tensor | +0.10% | 8.00 | +49.95% | 4.00 | 2.16 MB |
| one per output channel | +0.03% | 8.10 | +10.97% | 4.10 | 2.22 MB |
| one per 128 weights | +0.02% | 8.25 | +8.71% | 4.25 | 2.30 MB |
| one per 64 weights | +0.03% | 8.50 | +7.60% | 4.50 | 2.43 MB |
| one per 32 weights | +0.03% | 9.00 | +6.23% | 5.00 | 2.69 MB |

All INT8 configurations stay within about 0.1% of FP32 perplexity. Scale granularity matters
much more at INT4: per-channel scales reduce the increase from 49.95% to 10.97% for 0.10
extra bits per weight. Smaller groups improve the result further but require more storage.

The figure below illustrates the mechanism on one matrix, the first attention matrix `W_qkv`.
A few of its weights lie far out in the tails (left panel, log scale). With one scale for the
whole matrix the 15 INT4 levels have to span those few weights: 30% of the weights are stored
as 0 and 97% use only the five codes from -2 to +2. Both shares are computed from the baseline
checkpoint; in the right panel they are the per-tensor bar at code 0 and the sum of the five
per-tensor bars from -2 to +2. With one scale per output channel or per group of 32 the
weights are spread over all 15 codes.

![Weights of the first attention matrix against the INT4 grid, and how the 15 INT4 codes are used with per-tensor, per-channel and group-32 scales](results/figures/fig_weight_histogram.png)

### E3: layer sensitivity

![E3: perplexity change when a single component is stored in INT4](results/figures/fig_e3_sensitivity.png)

One component in INT4, everything else in FP32:

| Component | Share of the weights | Change, per-channel scales | Change, per-tensor scales | Per 1% of the weights, per-channel | Per 1% of the weights, per-tensor |
|---|---|---|---|---|---|
| token embedding | 12.1% | +1.60% | +4.19% | 0.13 | 0.35 |
| position embedding | 1.5% | +0.65% | +3.25% | 0.42 | 2.10 |
| attention W_qkv | 18.6% | +2.40% | +14.99% | 0.13 | 0.81 |
| attention W_o | 6.2% | +1.51% | +2.88% | 0.24 | 0.46 |
| MLP (fc1, fc2) | 49.5% | +1.96% | +6.02% | 0.04 | 0.12 |
| output head | 12.1% | +1.62% | +5.65% | 0.13 | 0.47 |

Quantizing W_qkv gives the largest perplexity increase under both scale granularities.
This differs from H4, which predicted that the output head and token embedding would be most
sensitive and the MLP most tolerant. H4 is not supported by the planned whole-component measure.

The components differ 32-fold in size. The last two columns therefore divide the change by
each component's share of the 4.24M matrix weights, using unrounded values from `results.csv`.
Under this normalization, the MLP has the smallest change and the position embedding the
largest for both scale types. This is a supplementary description, not a second test of H4
or a measure of individual weights' contributions. Neither view places the output head or
token embedding first.

The per-tensor result also depends on W_qkv's layout. Q, K and V are stacked in one matrix
and share a scale, although their largest absolute weights in the first block are 0.30,
0.34 and 0.21. This affects the +14.99% result and the per-tensor configurations of E2 and
E5 that quantize W_qkv. We did not measure the size of this effect. Per-channel scales are
computed separately for each row, so stacking Q, K and V does not change those scales.

Follow-up: keeping W_qkv (chosen on validation data) in INT8 and the rest in INT4 gives +7.79%
at 2.61 MB (6.50x), against +10.97% at 2.22 MB for INT4 everywhere. The
[comparison after E4](#e1-e4-together-stored-size-against-perplexity) sets this model next to
the other ways of spending the same storage.

### E4: outlier-aware INT4

![E4: calibration scores of the input channels, and perplexity change when the top channels are kept in FP16](results/figures/fig_e4_outliers.png)

Per-channel INT4 with a share of each linear layer's input channels kept in FP16:

| Channels kept in FP16 | Chosen by activation | Chosen by weight norm | Chosen at random (mean of 5 draws, range) | Stored size | Bits/weight |
|---|---|---|---|---|---|
| 0% | +10.97% | +10.97% | +10.97% | 2.22 MB | 4.10 |
| 1% | +10.35% | +10.59% | +10.82% (+10.75 to +10.92) | 2.30 MB | 4.26 |
| 2% | +10.22% | +10.28% | +10.73% (+10.66 to +10.80) | 2.36 MB | 4.37 |
| 5% | +9.46% | +9.64% | +10.27% (+10.01 to +10.45) | 2.59 MB | 4.80 |

Protecting 5% of channels chosen at random reduces the perplexity increase from +10.97% to
+10.27%; activation-based selection reaches +9.46%. The random control shows that some
improvement comes from higher precision regardless of the selection rule. At every share,
activation-based selection is below all five random draws. Its advantage over weight norm
is only 0.05 to 0.23 percentage points, which is insufficient to rank those methods reliably.

With our maximum-absolute-activation score on 64 calibration sequences, the largest channel
value in each layer is 1.5 to 2.2 times the median. This does not establish why the benefit
is limited. Mean absolute activation, as used in AWQ, or a different calibration set could
select other channels; we did not test those alternatives. Our method retains selected
columns in FP16, whereas AWQ searches for channel rescaling factors. E4 is not an AWQ
implementation. At similar storage costs, the finer scales of E2 give better results.

### E1-E4 together: stored size against perplexity

![Stored size against perplexity change: every uniform format on the left; on the right, finer scales, FP16 input channels and one INT8 component compared as ways of spending storage beyond INT4 per-channel](results/figures/fig_size_quality.png)

The left panel compares stored size and perplexity change for the uniform formats. The
right panel enlarges the dotted box to compare finer scales, FP16 channel protection and
mixed precision against per-channel INT4 (2.22 MB, +10.97%).

| Extra storage spent on | Configuration | Stored size | Change vs FP32 |
|---|---|---|---|
| finer scales (E2) | one scale per 128 weights | 2.30 MB | +8.71% |
| | one scale per 64 weights | 2.43 MB | +7.60% |
| | one scale per 32 weights | 2.69 MB | +6.23% |
| input channels kept in FP16 (E4) | 5%, chosen by activation | 2.59 MB | +9.46% |
| one component in INT8 (E3) | W_qkv | 2.61 MB | +7.79% |

Finer scales give the best trade-off among the configurations tested. Group-64 INT4 has a
similar perplexity increase to the mixed model (+7.60% versus +7.79%; their window intervals
overlap) at a smaller size (2.43 versus 2.61 MB). Group-32 reaches +6.23% at 2.69 MB.
Protecting 5% of input channels uses about as much storage as the mixed model but gives a
larger perplexity increase.

Three limits of this comparison:

- **One mixed-precision configuration.** We assigned INT8 to the component with the largest
  total change in E3. Under the per-channel setting used here, the position embedding and W_o
  have larger changes per weight than W_qkv. Assigning INT8 to these smaller components might
  use storage more effectively, but we did not test this. The figure therefore does not rank
  mixed precision as a general method.
- **A gap in sizes.** No configuration lies between 2.69 MB and the smallest INT8 model
  (4.28 MB).
- **No combinations.** The three approaches were not combined.

### E5: model size

<img src="results/figures/fig_e5_model_size.png" width="640" alt="E5: perplexity change of each format on the small, medium and large model">

Three models trained with one recipe, each compared with its own FP32 version:

| Model | Parameters | FP32 perplexity | FP16 | INT8 per-channel | INT4 per-channel | INT4 per-tensor |
|---|---|---|---|---|---|---|
| small | 0.9M | 58.54 | -0.00% | +0.09% | +31.72% | +156.35% |
| medium | 4.2M | 40.41 | +0.00% | +0.03% | +10.97% | +49.95% |
| large | 12.3M | 34.20 | -0.00% | +0.04% | +6.83% | +33.85% |

At INT4 the perplexity increase is smaller for the larger models, with either kind of scale.
At FP16 and INT8 the change stays at or below +0.10% at every size. E5 repeats E1's quality,
storage and speed measurements, with fewer timing repetitions. Peak memory and text samples
were measured only in E1. The size comparison is descriptive:
each size was trained once, depth and width grow together (2 / 4 / 6 layers, d_model 128 / 256
/ 384), and the same token budget does not guarantee that every size is equally converged
(the training curves are under [Data and models](#data-and-models)).

## Baseline and evaluation settings

Every quantized model in E1-E4 is derived from **one** FP32 checkpoint, `checkpoints/gpt_medium.pt`,
and compared with it under one evaluation setup. The experiments vary the weight precision,
scale granularity and components that are quantized.

- **Baseline.** The model code is our own homework implementation, and the models were trained
  here. The `medium` model (4 layers, d_model 256, 4.25M
  parameters) is the FP32 baseline of E1-E4; the proposal named it as the alternative to
  course-provided weights. It is also the middle model of E5.
- **Held-out text.** 1,400 non-overlapping 256-token windows, evenly spaced within each of the 17 test
  books: 358,400 predicted tokens. The same windows are used for every configuration.
- **Decisions use validation data only.** 800 windows from the validation books pick each
  model's checkpoint (lowest validation loss) and the component of the E3 follow-up. No choice is
  made on the test windows.
- **Calibration (E4).** 64 sequences of 256 tokens drawn from the training books.
- **Intervals.** Two paired bootstrap 95% intervals of the relative perplexity change, both
  for fixed models: one resamples test windows (2,000 resamples), one resamples whole test
  books (100,000 resamples, because with 17 books the end points are not stable with fewer).
  Neither includes the variation between training runs.
- **Seeds.** Fixed for training, the calibration subset, the random channel draws, sampling and
  the bootstrap. This makes the evaluation of a given checkpoint repeatable. It does not make
  training repeatable bit for bit (see [Reproducibility notes](#reproducibility-notes)).
- **Device.** All quality numbers of one run come from one device; the committed ones were
  computed on Apple MPS. Speed is measured on the CPU and, if the run uses a GPU (MPS or CUDA),
  on that GPU as well; memory on the CPU.

## Experiments

| | Experiment | Configurations | Hypotheses |
|---|---|---|---|
| E1 | Precision sweep | FP32, FP16, INT8, INT4 with per-channel scales, on the baseline; adds memory, speed and text samples | H1, H2, H5 |
| E2 | Scale granularity | one scale per tensor, per output channel, or per group of 128 / 64 / 32 weights, at INT8 and INT4 | H1, H3 |
| E3 | Layer sensitivity | INT4 on one component at a time: token embedding, position embedding, W_qkv, W_o, MLP, output head, with per-channel scales and again with per-tensor scales; then a mixed-precision follow-up (the component that is most sensitive on the validation windows in INT8, the rest INT4) | H4 |
| E4 | Outlier-aware INT4 | per-channel INT4 with 1% / 2% / 5% of each linear layer's input channels kept in FP16, chosen by calibration activation size, by weight norm, or at random (5 draws) | H3 |
| E5 | Model size | the precision sweep, plus INT4 with per-tensor scales, on three models (0.9M, 4.2M, 12.3M parameters) trained with one recipe, each compared with its own FP32 version | H6 |
| E6 | Pretrained GPT-2 (optional) | E1 and E2 on GPT-2 small (124M) on WikiText-2, then INT4 on one component at a time and the outlier-aware variant; not part of the default run | exploratory |

## What the code produces

Everything lands in `results/`:

| File | Content |
|---|---|
| `results.csv` | one row per evaluated configuration; the source of the experimental result tables |
| `summary.md` | the same numbers as readable tables, one per experiment |
| `samples.md` | text generated by each precision from the same prompts and seed (qualitative comparison) |
| `figures/fig_e1_precision.png` | E1: storage, peak memory, perplexity change and speed per precision |
| `figures/fig_e2_granularity.png` | E2: perplexity change for each scale granularity (with a GPT-2 panel if E6 was run) |
| `figures/fig_e3_sensitivity.png` | E3: perplexity change when one component is INT4 |
| `figures/fig_e4_outliers.png` | E4: protected channels chosen by activation / weight norm / at random, and the distribution of calibration scores |
| `figures/fig_e5_model_size.png` | E5: perplexity change on the three model sizes |
| `figures/fig_size_quality.png` | E1-E4 in one plot: stored size against perplexity change for the uniform formats, the activation-chosen FP16 channels of E4 and the mixed-precision model of E3 |
| `figures/fig_e6_outliers.png` | E6 only: the E4 figure for pretrained GPT-2 |
| `figures/fig_weight_histogram.png` | weights of one matrix against the INT4 grid; use of the 15 codes |
| `figures/fig_training.png` | validation loss of the three FP32 models |
| `figures/fig_architecture.png` | block diagram of the model and of the quantize / dequantize path |
| `training/<size>_log.csv`, `<size>_summary.json` | training curve and recipe of each FP32 model |
| `e4_activation_scores.pt` | per-channel calibration statistics of the baseline (E4) |
| `e6_activation_scores.pt` | E6 only: the same statistics for GPT-2 |

Columns of `results.csv`:

| Column | Meaning |
|---|---|
| `experiment`, `model`, `config` | E1-E6; `small` / `medium` / `large` / `gpt2-small`; readable name of the format |
| `precision`, `granularity`, `group_size` | `fp32` / `fp16` / `int8` / `int4` (`mixed` for the E3 follow-up row); `per_tensor` / `per_channel` / `group`; weights per scale |
| `components` | E3 / E6: the single component that was quantized (`mixed:<component>` for the mixed-precision row) |
| `protect_mode`, `protect_fraction`, `seed` | E4 and E6: how the FP16 channels were chosen (`none` for the unprotected E4 row), what share, which random draw |
| `ppl`, `ppl_fp32` | held-out perplexity of this configuration and of its FP32 original |
| `rel_ppl`, `rel_ppl_lo`, `rel_ppl_hi` | `ppl / ppl_fp32 - 1` and its 95% paired-bootstrap interval, test windows resampled |
| `rel_ppl_book_lo`, `rel_ppl_book_hi` | the 95% interval of `rel_ppl` with whole test books resampled (E1-E5) |
| `top1_agreement`, `kl` | share of positions with the same argmax token as FP32; mean KL(FP32 ‖ quantized) in nats |
| `storage_mb`, `compression` | bytes of all tensors in the state dict (codes or FP16 weights, scales, the protected columns of E4, and everything left in FP32) in MB (10^6 bytes), without the overhead of a file format; FP32 size divided by it (E1-E5; in E6 an estimate, empty for single-component rows) |
| `quantized_weights` | number of weights stored in reduced precision (0 in an FP32 row of E1-E5) |
| `bits_per_weight`, `scales_mb`, `protected_mb` | storage cost per quantized weight including overhead; the overhead itself (E1-E5) |
| `peak_mem_mb`, `transient_mem_mb` | E1: peak allocated tensor memory while generating on CPU; the part that is not stored weights |
| `tok_s_cpu`, `tok_s_gpu` | generation speed in tokens per second (CPU; and the run's device when it is MPS or CUDA) |
| `eval_tokens` | number of predicted tokens the row was scored on |

## How the quantizer works

![Block diagram of the GPT with the quantized weight matrices marked, and the quantize / dequantize path of one weight matrix](results/figures/fig_architecture.png)

Symmetric absmax round-to-nearest uniform quantization. For a group of weights that share one
scale, with `qmax = 127` (INT8) or `7` (INT4):

```
scale = max|w| / qmax
code  = clamp(round(w / scale), -qmax, +qmax)      stored as an integer
w_hat = code * scale                               recomputed in FP32 inside forward
```

- **Granularity** is which weights share a scale: the whole matrix, one row (output channel),
  or `group_size` consecutive weights of a row. Finer scales fit the weights better but cost
  storage: one FP32 scale per 32 INT4 weights adds 1 bit per weight.
- **INT4 packing.** Two codes are packed into each byte (`pack_int4`), row by row,
  so an embedding lookup can still fetch whole rows.
- **Only the weights change.** Quantized layers convert their weights back to FP32 in `forward`
  and then run the same FP32 arithmetic as the baseline; activations, biases and LayerNorm
  parameters stay FP32. The difference from the baseline is exactly the rounding error.
- **Outlier-aware variant (E4).** A calibration pass records the largest absolute activation of
  every input channel of every linear layer. The weight columns of the top-scoring channels are
  stored in FP16 next to the INT4 codes and excluded from the scale.

## Layout

```
705.743_Final_Report_GPT_Quantization.pdf
                    the final report
main.py             entry point: runs data preparation, experiments, figures
experiments.py      E1-E6, one function each
evaluate.py         perplexity, agreement with FP32, bootstrap interval, speed, peak memory, sampling
train.py            training loop and the shared recipe for the three FP32 models
data.py             BookSum / WikiText-2 download, cleaning, tokenization, packing
plots.py            figures and summary tables
quant/              the quantizer (all written for this project)
  quantizer.py        scales, codes, dequantization, INT4 bit packing (pure functions)
  layers.py           QuantSpec, QuantizedWeight, QuantizedLinear / Embedding / MHA
  convert.py          quantize_model(): swap modules of a trained GPT (optionally mixed precision); storage accounting
  calibrate.py        activation statistics and channel selection for E4
  hf_gpt2.py          E6: applies the same quantizer, calibration and channel selection in place to Hugging Face GPT-2
gpt/                the FP32 model from the assignments
  linear.py, embedding.py, mha.py, gpt.py     Assignments 1-4 (CustomLinear, CustomEmbedding, CustomMHA, GPTModel)
  tokenizer.py, tokenizer_trainer.py          Assignment 2 BPE tokenizer
  sampler.py                                  Assignment 7 sampler
tests/test_quant.py 53 unit tests of quant/ (invariants, layers, calibration, storage accounting, GPT-2 path)
tests/test_data.py  8 unit tests of data.py (duplicate removal, non-overlapping windows, evaluation subset)
tests/test_evaluate.py  15 unit tests of evaluate.py: perplexity, top-1 agreement and KL of evaluate(), the two bootstrap intervals
tests/test_main.py  13 unit tests of main.py: a model is never trained while result rows of it are kept
tokenizer/          vocab.txt and merges.json (vocabulary 2,000, trained on the BookSum training books);
                    checksums.json (fingerprints of the packed data and of the tokenizer)
checkpoints/        gpt_small.pt, gpt_medium.pt, gpt_large.pt (FP32, lowest validation loss)
results/            outputs of the full run (see above)
```

The model code is the assignment code with two small additions: `GPTModel` remembers its
constructor arguments so a checkpoint can rebuild it, and `CustomMHA` passes the attention
output through a parameter-free `Identity` (`pre_o`) before `W_o`, which gives the calibration
code a place to hook. Neither changes the computation.

## Data and models

- **BookSum** (`ubaada/booksum-complete-cleaned`, config `books`): 151 training, 19 validation
  and 17 test books, split by book. Text is cleaned as in Assignment 2 (newlines to spaces,
  whitespace collapsed) and tokenized with our Assignment 2 BPE tokenizer, trained on the
  training books only. That gives 22.6M training tokens.
- **Duplicated books are removed.** A split by book does not rule out the same work under two
  ids. `data.py` compares the long sentences of every held-out book with the other splits and
  drops a book that shares more than 10% of them. Two validation books are dropped: *Timon of
  Athens* (97% of its sentences are in a training book) and *Antony and Cleopatra* (24% are in
  a test book, another edition of the play). That leaves 17 validation books. Test books had
  at most 0.8% sentence overlap with the training books, below the duplicate threshold, so
  we retained all 17 test books.
- **Models**: `GPTModel` with 8 heads, context 256, vocabulary 2,000. small = 2 layers,
  d_model 128 (0.94M parameters); medium = 4 layers, d_model 256 (4.25M); large = 6 layers,
  d_model 384 (12.27M).
- **One training recipe for all three**, fixed before any model was trained: AdamW (peak
  learning rate 6e-4, weight decay 0.01), 300 warmup steps then cosine decay to 10% of the peak,
  batches of 64 x 256 tokens, 100M tokens (4.4 epochs), dropout 0.1, gradient clipping at 1.0,
  seed 0. Validation every 250 steps; the checkpoint with the lowest validation loss is kept.
- **GPT-2 small** (E6 only) is loaded with `transformers` and evaluated on the WikiText-2 raw
  test set in non-overlapping 1,024-token windows. Its calibration data are 16 windows of the
  WikiText-2 training split.

<img src="results/figures/fig_training.png" width="480" alt="Validation loss of the small, medium and large FP32 models against the number of training tokens">

Validation loss of the three FP32 models during training. It ends at 4.127 (small), 3.760
(medium) and 3.590 (large) nats per token. For all three the lowest validation loss is the one
at the last step, but the curves are nearly flat by then: the last 10M tokens lower it by
0.007 (small), 0.003 (medium) and 0.0006 (large) nats.

## Reproducibility notes

- **Evaluating again reproduces the tables.** With the committed checkpoints, the same data,
  the pinned package versions and the same device (Apple M4 Max, MPS), `python main.py`
  reproduces every column of `results.csv` exactly, except the two speed columns. We checked
  this on full reruns, including one from a fresh clone that rebuilt the data. It is a
  statement about this setup, not about other machines.
- **Another device.** On our machine the CPU and MPS agree to about six significant digits:
  the FP32 perplexity of the medium model is 40.414184 on the CPU and 40.414198 on MPS, and the
  INT4 per-channel change is +10.9663% on both. That is one measurement, not a guarantee;
  other models, metrics or hardware may differ more, and CUDA was not tested. Because the
  digits do differ, a partial rerun (`--only`) on another device than the one that produced
  the kept rows is refused; run the full study there.
- **Training again does not reproduce the checkpoints.** Seeds are fixed, but on the devices we
  used (Apple MPS, on which the checkpoints were trained, and the CPU with PyTorch's default
  thread count) two trainings with the same code and seed end in slightly different weights.
  The committed tables
  belong to the committed checkpoints, and `python main.py --retrain` gives other numbers. The
  intervals in the tables do not cover this variation, as stated above, and this repository
  holds no measurement of its size: each model was trained once.
- **Checkpoints and results belong together.** `main.py` refuses to train a model while
  `results.csv` keeps rows of it. Three things can still leave `checkpoints/` newer than
  `results/`: a full `--retrain` run interrupted after the training, a run that trains a
  missing model and is then interrupted or stopped by the device check, and `python train.py <size>`, which
  replaces a checkpoint without the check of `main.py`. In each case run `python main.py` to
  the end, which keeps the new checkpoints and regenerates consistent results. Going back to the committed checkpoints and
  results instead means restoring both directories from git, which discards any local change
  in them.
- **Speed.** The two speed columns (`tok_s_cpu`, `tok_s_gpu`) change from run to run. A speed
  is the median of 5 timed generations in E1 and of 3 in E5, after one warm-up, each of 192
  new tokens from a 64-token prompt. The committed run times the medium model twice, in E1 and
  again in E5: the two CPU speeds of a format differ by at most 0.8%, the two GPU (MPS) speeds
  by up to 7.4%. Read the GPU speeds as approximate values. The CPU speeds were measured with
  PyTorch's default thread count on this machine (10 threads); we did not vary it, and under
  load or with another thread count the speeds and the gaps between the formats can be
  different.
- `peak_mem_mb` is allocated tensor memory (model storage plus the peak of transient
  allocations, tracked with the PyTorch profiler on CPU), not process memory.
- Tested with Python 3.12 on macOS (Apple M4 Max) with the package versions pinned in
  `requirements.txt`.
