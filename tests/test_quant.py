"""Unit tests for the quantizer and the quantized layers.

Run from the project root with:   python -m pytest tests -q

The experiments (experiments.py) report how much perplexity a storage format costs and how
many bytes it saves. Those numbers mean what the report says only if the quantizer has the
properties tested here:

    quantizer math     scale = absmax / qmax, rounding moves a weight by at most half a scale
                       step, INT4 bit packing is lossless              (quant/quantizer.py)
    quantized layers   a layer computes with exactly the quantize-then-dequantize matrix and
                       otherwise runs the unchanged FP32 arithmetic       (quant/layers.py)
    whole model        quantize_model() converts the selected matrices and nothing else;
                       storage_report() equals a byte count made by hand (quant/convert.py)
    calibration        activation statistics and channel selection of E4 (quant/calibrate.py)
    GPT-2 path         in-place quantization of a Hugging Face GPT-2 (E6) produces the same
                       matrices as our own layers                        (quant/hf_gpt2.py)

Every test works on small matrices, on a tiny untrained GPT (see tiny_model) or on a tiny
untrained GPT-2 built from a config, so the suite needs neither the dataset nor the trained
checkpoints.
"""

import copy
import math
import os
import sys

import pytest
import torch

# Put the project root (the parent of tests/) on the import path, so that `gpt` and `quant`
# resolve no matter which directory pytest is started from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt import CustomEmbedding, CustomLinear, CustomMHA, GPTModel
from quant import (COMPONENTS, QuantSpec, estimate_matrix_bytes, QuantizedEmbedding, QuantizedLinear, QuantizedMHA,
                   QuantizedWeight, linear_weight_names, quantize_model, storage_report)
from quant import quantizer
from quant.calibrate import collect_input_absmax, n_protected, select_channels
from quant.convert import get_linear_weight

# The integer formats that the parametrized tests run over: both bit widths with each of the
# three scale granularities. The granularity decides which weights share one scale, so each one
# is a separate code path in compute_scales() / expand_scales(). The test matrices have 80, 96
# and 33 columns: a row is not always a whole number of groups, and its last group is then
# shorter than group_size.
SPECS = [
    QuantSpec("int8", "per_tensor"), QuantSpec("int8", "per_channel"), QuantSpec("int8", "group", 32),
    QuantSpec("int4", "per_tensor"), QuantSpec("int4", "per_channel"), QuantSpec("int4", "group", 32),
    QuantSpec("int4", "group", 48),   # a second size: 80 = 48 + 32; 33 columns form one group
]


def tiny_model(seed=0):
    """A small randomly initialised GPTModel in eval mode, standing in for a trained checkpoint.

    param seed : seed of the global torch generator. It fixes the weights and, because the
                 generator is global, also the random inputs a test draws after this call.

    returns a GPTModel with d_model 64, 4 heads, 2 blocks, vocabulary 100 and context 32. It
    contains every kind of weight matrix of the real models (both embedding tables, W_qkv, W_o,
    fc1, fc2, output head). eval() switches dropout off, which the exact comparisons of logits
    in the tests below require.
    """
    torch.manual_seed(seed)
    model = GPTModel(d_model=64, n_heads=4, layers=2, vocab_size=100, max_seq_len=32).eval()
    # Give the biases and LayerNorms non-trivial values, as a trained model would have. Freshly
    # constructed, every bias is 0 and every LayerNorm weight is 1, so a conversion that reset
    # these 1-D parameters could not be detected by comparing outputs.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1:
                p.add_(0.1 * torch.randn_like(p))
    return model


# ---------------------------------------------------------------- quantizer math
# Pure functions of quant/quantizer.py on (rows, cols) matrices, rows being output channels,
# and the group-size validation of QuantSpec (quant/layers.py).

def test_hand_worked_example():
    """The definition of the scheme on five weights that can be checked by hand.

    bits=4 gives the integer codes -7..7 (qmax = 7). With one scale for the whole matrix:

        w           -1.4   -0.5   0.09   0.31   1.0
        w / scale   -7     -2.5   0.45   1.55   5        scale = absmax / qmax = 1.4 / 7 = 0.2
        code        -7     -2     0      2      5        round to the nearest integer
        w_hat       -1.4   -0.4   0.0    0.4    1.0      code * scale

    The weight with the largest magnitude lands on the last code, -qmax. -2.5 is a tie, which
    torch.round resolves to the even integer -2. Every |w_hat - w| is at most scale / 2 = 0.1.
    """
    w = torch.tensor([[-1.4, -0.5, 0.09, 0.31, 1.0]])
    codes, scales = quantizer.quantize(w, bits=4, granularity="per_tensor")
    assert scales.item() == pytest.approx(0.2)
    assert codes.tolist() == [[-7, -2, 0, 2, 5]]
    w_hat = quantizer.dequantize(codes, scales)
    assert torch.allclose(w_hat, torch.tensor([[-1.4, -0.4, 0.0, 0.4, 1.0]]), atol=1e-6)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.label)
def test_rounding_error_is_at_most_half_a_step(spec):
    """Round-to-nearest moves no weight by more than half a scale step: |w_hat - w| <= scale / 2.

    This bound is the whole error model of the project: a quantized layer differs from the FP32
    layer only by this per-weight rounding error. It holds because scale = absmax / qmax places
    every weight that shares the scale inside [-qmax * scale, qmax * scale], so the clamp in
    quantize() cuts nothing off and only the rounding to a multiple of the scale is left. It is
    checked for every format because each granularity attaches scales to different weights; a
    scale applied to the wrong row or group would break the bound.

    The second half of the test checks that no scale is larger than it has to be: among the
    weights that share a scale, the one with the largest magnitude must carry the outermost
    code +-qmax.
    """
    torch.manual_seed(0)
    # (24, 80); each row is multiplied by its own factor in [0, 3), so the rows have different
    # absmax and the per-channel and group-wise scales really differ from the per-tensor one
    w = torch.randn(24, 80) * torch.rand(24, 1) * 3
    codes, scales = quantizer.quantize(w, spec.bits, spec.granularity, spec.group_size)
    qmax = quantizer.QMAX[spec.bits]
    # before any INT4 packing, codes are int8 in the symmetric range [-qmax, qmax]
    assert codes.dtype == torch.int8 and codes.abs().max() <= qmax
    # the scale that applies to each individual weight, broadcast to the shape of w: (24, 80)
    step = quantizer.expand_scales(scales, w.shape[1], spec.group_size).expand_as(w)
    err = (quantizer.dequantize(codes, scales, spec.group_size) - w).abs()
    # 1e-6 absorbs the FP32 round-off of the division w / scale and the product code * scale
    assert torch.all(err <= step / 2 + 1e-6)
    # A weight sits at the absmax of the weights sharing its scale when |w| equals step * qmax
    # (up to round-off), and each such weight must carry the code +-qmax. A scale that was too
    # large would leave its weights without one, and the total would fall below the number of
    # scales (random weights have no ties in another group that could make up for it).
    at_absmax = w.abs() >= step * qmax * (1 - 1e-6)
    assert at_absmax.sum() >= scales.numel()
    assert torch.all(codes.abs()[at_absmax] == qmax)


def test_scale_shapes():
    """compute_scales() returns one scale per tensor, per row or per group, always in 2-D.

    The number of scales is the storage overhead of a granularity (each is an FP32 value that
    storage_report() counts), and the common 2-D layout is what lets dequantize() broadcast the
    three cases with the same code. A row of 100 weights in groups of 32 needs 4 scales; the
    last group holds only the remaining 4 weights.
    """
    w = torch.randn(6, 100)
    assert quantizer.compute_scales(w, 8, "per_tensor").shape == (1, 1)
    assert quantizer.compute_scales(w, 8, "per_channel").shape == (6, 1)
    assert quantizer.compute_scales(w, 8, "group", 32).shape == (6, 4)   # ceil(100 / 32)


def test_all_zero_row_does_not_divide_by_zero():
    """A row of zeros has absmax 0, which would give scale 0 and codes 0 / 0 = NaN.

    compute_scales() replaces a zero scale by 1. The codes of the row must then all be 0 and
    the row must dequantize to finite values. A NaN weight would propagate to every activation
    computed from it, so the guard is tested even though such a row is a corner case.
    """
    w = torch.randn(4, 16)
    w[2] = 0
    codes, scales = quantizer.quantize(w, 4, "per_channel")
    # The scale itself is checked: without the guard it would be 0, and the two assertions
    # after this one would still hold where the NaN codes happen to be cast to the integer 0.
    assert scales[2].item() == 1.0 and (scales > 0).all()
    assert torch.isfinite(scales).all() and codes[2].abs().sum() == 0
    assert torch.isfinite(quantizer.dequantize(codes, scales)).all()
    # the same guard for a matrix of zeros with one scale, and for a group of zeros in a row
    assert quantizer.compute_scales(torch.zeros(3, 8), 4, "per_tensor").item() == 1.0
    w = torch.randn(2, 8)
    w[0, 4:] = 0
    assert quantizer.compute_scales(w, 4, "group", 4)[0, 1].item() == 1.0


@pytest.mark.parametrize("cols", [1, 2, 7, 64])
def test_int4_pack_roundtrip(cols):
    """pack_int4() / unpack_int4() are exact inverses and the packed tensor has half the bytes.

    PyTorch has no 4-bit dtype, so two codes are packed into each uint8; this is what makes an
    INT4 model occupy 4 bits per weight in the storage figures. Packing must be lossless: a
    code that came back changed would add an error on top of the rounding error that the
    experiments attribute to INT4. Widths 1 and 7 are odd, so the last byte of a row carries
    one real code and one padding nibble, which unpack_int4() has to drop again.
    """
    torch.manual_seed(cols)
    codes = torch.randint(-7, 8, (5, cols), dtype=torch.int8)     # uniform over all 15 codes
    packed = quantizer.pack_int4(codes)
    # only the last dimension shrinks: the 5 rows stay separate, so a row of packed bytes can
    # still be gathered on its own (QuantizedEmbedding relies on this)
    assert packed.dtype == torch.uint8 and packed.shape == (5, math.ceil(cols / 2))
    assert torch.equal(quantizer.unpack_int4(packed, cols), codes)


def test_group_granularity_needs_a_positive_group_size():
    """QuantSpec refuses a group-wise format without a usable group size.

    The group size decides how many weights share a scale, so a missing, zero or negative
    value has no meaning; the error is raised when the spec is created and not later, in the
    middle of quantizing a model.
    """
    for bad in (None, 0, -4):
        with pytest.raises(ValueError):
            QuantSpec("int4", "group", bad)
    assert QuantSpec("int4", "group", 32).group_size == 32


def test_finer_granularity_never_increases_error():
    """Per-tensor, per-channel and group-wise scales in order of decreasing error (E2).

    When fewer weights share a scale, the absmax over them can only stay equal or shrink (a
    group is part of a row, a row is part of the matrix), and with it the scale and the
    half-step bound on the rounding error. That part holds for every matrix and is asserted
    weight by weight. A smaller bound does not force a smaller actual error on each weight, so
    the mean squared error is not ordered for every possible matrix; the test uses one where
    the effect is unambiguous and also asserts a strict decrease of the MSE.
    """
    torch.manual_seed(0)
    # (32, 128); row i is scaled by a factor between 0.01 and 1 (log-spaced), so the rows span
    # two orders of magnitude. One scale for the whole tensor is then set by the largest rows
    # and leaves the small rows only the codes nearest to 0.
    w = torch.randn(32, 128) * torch.logspace(-2, 0, 32).unsqueeze(1)
    formats = [("per_tensor", None), ("per_channel", None), ("group", 32)]
    # the scale that applies to each weight under each format, all broadcast to (32, 128)
    steps = [quantizer.expand_scales(quantizer.compute_scales(w, 4, g, gs), w.shape[1], gs).expand_as(w)
             for g, gs in formats]
    # guaranteed for any matrix: no weight gets a larger scale from a finer granularity
    assert torch.all(steps[0] >= steps[1]) and torch.all(steps[1] >= steps[2])
    mse = [((quantizer.fake_quantize(w, 4, g, gs) - w) ** 2).mean().item() for g, gs in formats]
    assert mse[0] > mse[1] > mse[2]


# ---------------------------------------------------------------- quantized layers
# quant/layers.py: the modules that hold low-precision storage and dequantize it in forward.
# The common reference is quantizer.fake_quantize(w), the FP32 matrix obtained by quantizing
# and immediately dequantizing w without storing anything.

@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.label)
def test_quantized_weight_matches_fake_quantize(spec):
    """QuantizedWeight, which really stores the codes, dequantizes to exactly fake_quantize(w).

    Between quantizing and dequantizing, QuantizedWeight keeps int8 codes (for INT4: packed
    uint8 bytes that are unpacked on every call) and the scales as buffers. Bit-for-bit
    equality with the pure function shows that the storage path adds no error of its own. It
    is also what allows experiment E6 to call fake_quantize() directly on GPT-2 weights and
    still describe the result as the matrices our quantized layers would compute with.
    """
    torch.manual_seed(1)
    w = torch.randn(20, 96)
    qw = QuantizedWeight(w, spec)
    expected = quantizer.fake_quantize(w, spec.bits, spec.granularity, spec.group_size)
    assert torch.equal(qw.dequantize(), expected)
    # An embedding-style row lookup gives the same rows as dequantizing everything. The indices
    # have shape (2, 3) with a repeated row, like token ids in a batch; the result is
    # (2, 3, 96). Per-channel and group-wise scales have to be gathered with the same indices,
    # while the single per-tensor scale is shared, so all three granularities matter here.
    rows = torch.tensor([[3, 3, 0], [19, 7, 1]])
    assert torch.equal(qw.dequantize(rows=rows), expected[rows])


def test_fp16_weight():
    """FP16 storage is a plain cast: a float16 buffer, converted back to FP32 for arithmetic.

    There are no codes and no scales, so the only error is the float16 rounding of each
    weight, which w.half().float() reproduces exactly.
    """
    w = torch.randn(8, 8)
    qw = QuantizedWeight(w, QuantSpec("fp16"))
    assert qw.data.dtype == torch.float16
    assert torch.equal(qw.dequantize(), w.half().float())


def test_quantized_linear_and_embedding_forward():
    """QuantizedLinear and QuantizedEmbedding apply the FP32 formulas to the dequantized weight.

    Linear:    y = x W_hat^T + b, with the bias b left in FP32
    Embedding: a row lookup E_hat[ids] in the dequantized table
    where W_hat and E_hat are the fake-quantized matrices. If this holds, a quantized layer
    differs from CustomLinear / CustomEmbedding only through W_hat - W, which is the premise
    of every experiment: all of the measured change is caused by weight rounding error.
    """
    torch.manual_seed(2)
    spec = QuantSpec("int4", "per_channel")
    lin = CustomLinear(16, 8)
    # CustomLinear starts with a zero bias; random values make a dropped or altered bias visible
    with torch.no_grad():
        lin.bias.normal_()
    x = torch.randn(3, 5, 16)                       # (batch, sequence, in) -> output (3, 5, 8)
    w_hat = quantizer.fake_quantize(lin.weight, 4, "per_channel")
    assert torch.allclose(QuantizedLinear(lin, spec)(x), x @ w_hat.T + lin.bias, atol=1e-6)

    emb = CustomEmbedding(50, 16)
    ids = torch.randint(50, (3, 5))                 # (batch, sequence) -> output (3, 5, 16)
    e_hat = quantizer.fake_quantize(emb.weight, 4, "per_channel")
    # a lookup involves no arithmetic after dequantization, so the match has to be exact
    assert torch.equal(QuantizedEmbedding(emb, spec)(ids), e_hat[ids])


def test_quantized_mha_reuses_the_fp32_attention_code():
    """QuantizedMHA changes the two weight matrices and nothing else in the attention.

    QuantizedMHA inherits CustomMHA.forward and only turns the attributes W_qkv and W_o into
    properties that dequantize on access. The causal mask, the softmax and the split into
    heads are therefore the baseline code, and the test confirms it from the outside in two
    steps: with FP32 weights the module is the original, and with quantized weights it equals
    the original code run on fake-quantized weights.
    """
    torch.manual_seed(3)
    mha = CustomMHA(32, 4)
    x = torch.randn(2, 6, 32)                       # (batch, sequence, d_model)
    assert torch.equal(QuantizedMHA(mha)(x), mha(x))            # both matrices left in FP32
    # `ref` is a second FP32 CustomMHA whose parameters are overwritten with the fake-quantized
    # weights of `mha`
    spec = QuantSpec("int8", "per_channel")
    ref = CustomMHA(32, 4)
    with torch.no_grad():
        ref.W_qkv.copy_(quantizer.fake_quantize(mha.W_qkv, 8, "per_channel"))
        ref.W_o.copy_(quantizer.fake_quantize(mha.W_o, 8, "per_channel"))
    assert torch.allclose(QuantizedMHA(mha, spec, spec)(x), ref(x), atol=1e-6)


def test_protected_columns_are_kept_in_fp16_and_excluded_from_the_scale():
    """Outlier-aware storage (E4): protected columns stay in FP16 and do not set the scale.

    A column of W holds the weights that multiply one input channel. E4 keeps the columns of
    a few channels in FP16 next to the INT4 codes. On a matrix with one deliberately huge
    column the test checks three things:
      1. the protected columns come back with FP16 rounding only;
      2. no scale grows and most shrink, because the protected weights no longer count toward
         the absmax of their row;
      3. as a result the other columns are reproduced more accurately than without protection.
    Points 2 and 3 are the mechanism by which protecting a channel can help the weights that
    are still quantized, not just the protected ones.
    """
    torch.manual_seed(4)
    w = torch.randn(10, 40)                         # (output channels, input channels)
    w[:, 5] *= 50                                   # an outlier input channel
    spec = QuantSpec("int4", "per_channel")
    plain = QuantizedWeight(w, spec)
    # column 5 is the outlier; column 17 is an ordinary column that is protected as well
    prot = QuantizedWeight(w, spec, protected_cols=torch.tensor([5, 17]))
    w_hat = prot.dequantize()
    assert torch.equal(w_hat[:, [5, 17]], w[:, [5, 17]].half().float())
    # The outlier no longer stretches the scale of the rows where it was the largest weight.
    # Per-channel scales have shape (10, 1). A scale drops strictly only in a row whose largest
    # weight sat in a protected column; the threshold of 8 rows out of 10 leaves room for rows
    # whose entry in column 5 happened to be small even after the factor of 50.
    assert torch.all(prot.scales <= plain.scales) and (prot.scales < plain.scales).sum() >= 8
    # worst-case error over the 38 columns that are still INT4, with and without protection
    others = [c for c in range(40) if c not in (5, 17)]
    assert (w_hat[:, others] - w[:, others]).abs().max() < (plain.dequantize()[:, others] - w[:, others]).abs().max()


# ---------------------------------------------------------------- whole model
# quant/convert.py (quantize_model, storage accounting), then the calibration code of E4, the
# Apple MPS backend and the GPT-2 path of E6. Except for the byte estimate, which prices
# single matrices, they start from tiny_model() or from a tiny GPT-2 and compare logits,
# module types, weights or byte counts.

def test_fp32_spec_and_empty_components_leave_the_model_unchanged():
    """Asking for FP32, or selecting no component, gives bit-identical logits.

    The FP32 rows of the precision sweeps (E1, E5) are produced by sending the model through
    quantize_model() with an FP32 spec, and E3 relies on every component that is not selected
    staying in FP32. Both are no-ops only if quantize_model() changes nothing but the matrices
    it was asked to convert, hence torch.equal instead of a tolerance.
    """
    model = tiny_model()
    x = torch.randint(100, (2, 16))                 # token ids, (batch, sequence)
    assert torch.equal(quantize_model(model, QuantSpec("fp32"))(x), model(x))
    assert torch.equal(quantize_model(model, QuantSpec("int4"), components=())(x), model(x))


def test_quantize_model_replaces_every_weight_matrix_and_keeps_the_original():
    """Full quantization converts every weight matrix and leaves the FP32 model untouched.

    The experiments load each FP32 checkpoint once and derive many quantized models from the
    same object, so quantize_model() has to work on a copy. On the copy, no weight matrix may
    be left in FP32 by accident: a forgotten matrix would make the storage look worse and the
    perplexity look better than the format really is.
    """
    model = tiny_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    qmodel = quantize_model(model, QuantSpec("int4", "per_channel"))
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    # no 2-D FP32 tensor (weight matrix) is left, only 1-D biases / LayerNorm parameters; the
    # scales are FP32 and 2-D by design, which is why they are exempt from the check
    for key, tensor in qmodel.state_dict().items():
        if tensor.dtype == torch.float32 and not key.endswith("scales"):
            assert tensor.dim() == 1, key
    # two embedding tables, then W_qkv, W_o, fc1 and fc2 in every block, then the output head.
    # `type(m) is QuantizedWeight` counts matrices that were really converted.
    n_matrices = 2 + 4 * len(model.layers) + 1
    assert sum(type(m) is QuantizedWeight for m in qmodel.modules()) == n_matrices
    # The quantized copy is returned in eval mode even when the FP32 model was left in train
    # mode: the models have dropout, and a quantized model evaluated with dropout would be
    # charged for more than its rounding error. The FP32 model itself is not switched.
    model.train()
    qmodel = quantize_model(model, QuantSpec("int4", "per_channel"))
    assert not qmodel.training and model.training


def test_error_grows_as_precision_drops():
    """Direction of the effect on the logits: FP16 changes them least, INT4 most.

    Measured as the mean |logit difference| to the FP32 model on random token ids. The model
    is untrained, so this is not a statement about perplexity; it is a sanity check that each
    precision name is wired to its own bit width from QuantSpec down to the stored buffers.
    """
    model = tiny_model()
    x = torch.randint(100, (4, 32))
    ref = model(x)
    err = [(quantize_model(model, QuantSpec(p, "per_channel"))(x) - ref).abs().mean().item()
           for p in ("fp16", "int8", "int4")]
    assert err[0] < err[1] < err[2]


@pytest.mark.parametrize("component", COMPONENTS)
def test_single_component_quantization(component):
    """components=(c,) quantizes the matrices of component c and only those (E3).

    The layer-sensitivity experiment attributes a perplexity change to one component at a
    time, which is valid only if exactly that component was converted. Run once for each of
    the six entries of COMPONENTS.
    """
    model = tiny_model()
    qmodel = quantize_model(model, QuantSpec("int4", "per_channel"), components=(component,))
    # matrices per component in the 2-block tiny model: one table or one head; one W_qkv and
    # one W_o per block; fc1 and fc2 per block for "mlp"
    expected = {"token_embedding": 1, "position_embedding": 1, "W_qkv": 2, "W_o": 2, "mlp": 4,
                "output_head": 1}[component]
    assert sum(type(m) is QuantizedWeight for m in qmodel.modules()) == expected
    # and the selection is not a no-op: quantizing this one component changes the logits
    x = torch.randint(100, (2, 16))
    assert not torch.equal(qmodel(x), model(x))


def test_mixed_precision_overrides():
    """`overrides` gives single components their own format (the mixed-precision row of E3).

    E3 ends with a model that keeps its most sensitive component in INT8 and everything else
    in INT4. Here the default is INT4, W_qkv is overridden to INT8 and the output head to
    FP32. The test checks that each matrix received the intended format and that the mixed
    model sits between all-INT8 and all-INT4 in error and above all-INT4 in size.
    """
    model = tiny_model()
    int4, int8 = QuantSpec("int4", "per_channel"), QuantSpec("int8", "per_channel")
    mixed = quantize_model(model, int4, overrides={"W_qkv": int8, "output_head": QuantSpec("fp32")})
    # W_qkv and W_o live in the same QuantizedMHA module but belong to different components:
    # the override must reach one and not the other
    assert mixed.layers[0].mha._qkv.spec == int8 and mixed.layers[0].mha._o.spec == int4
    assert type(mixed.output).__name__ == "CustomLinear"            # left in FP32
    x = torch.randint(100, (4, 32))
    ref = model(x)
    err = lambda m: (m(x) - ref).abs().mean().item()                # mean |logit difference|
    assert err(quantize_model(model, int8)) < err(mixed) < err(quantize_model(model, int4))
    # the additional bits are visible in the storage accounting: mixed is larger than all-INT4
    sizes = [storage_report(m)["total_bytes"] for m in (quantize_model(model, int4), mixed)]
    assert sizes[0] < sizes[1]


def test_storage_report_matches_hand_count():
    """storage_report() equals a byte count derived by hand from the architecture.

    The storage columns of E1-E5 (storage_mb, compression, bits_per_weight, scales_mb,
    protected_mb, quantized_weights) are computed from storage_report(), which reads the
    state_dict. This test derives the same numbers independently for the tiny model, with
    d = d_model, v = vocabulary size and s = context length:

        matrices   token table (v, d), position table (s, d); in every block W_qkv (3d, d),
                   W_o (d, d), fc1 (4d, d), fc2 (d, 4d); output head (v, d)
        vectors    in every block two LayerNorms (weight and bias, d each), the fc1 bias (4d)
                   and the fc2 bias (d); the final LayerNorm (2d) and the output bias (v)

    Quantization stores the matrices in fewer bits plus their scales; the vectors stay FP32.
    """
    model = tiny_model()
    d, v, s, layers = 64, 100, 32, 2
    # number of weights in all matrices, in the order listed in the docstring
    matrix_weights = v * d + s * d + layers * (3 * d * d + d * d + 4 * d * d + 4 * d * d) + v * d
    # number of rows (output channels) over all matrices = number of per-channel scales
    rows = v + s + layers * (3 * d + d + 4 * d + d) + v
    vectors = layers * (2 * d + 2 * d + 4 * d + d) + 2 * d + v     # LayerNorms and biases

    # FP32: 4 bytes for every number; with nothing quantized bits_per_weight is defined as 32
    fp32 = storage_report(model)
    assert fp32["total_bytes"] == 4 * (matrix_weights + vectors) and fp32["bits_per_weight"] == 32

    # INT8: one byte per code and one 4-byte FP32 scale per row; the vectors are still FP32
    int8 = storage_report(quantize_model(model, QuantSpec("int8", "per_channel")))
    assert int8["codes_bytes"] == matrix_weights and int8["scales_bytes"] == 4 * rows
    assert int8["fp32_bytes"] == 4 * vectors and int8["quantized_weights"] == matrix_weights

    # INT4: exactly half a byte per weight here, because every matrix has an even number of
    # columns (64 or 256); a row of odd length would be padded up to a whole byte
    int4 = storage_report(quantize_model(model, QuantSpec("int4", "per_channel")))
    assert int4["codes_bytes"] == matrix_weights // 2

    # group-32: one 4-byte scale for every 32 weights (32 divides both column counts), which
    # raises the cost of an INT4 weight from 4 to 5 bits
    grp = storage_report(quantize_model(model, QuantSpec("int4", "group", 32)))
    assert grp["scales_bytes"] == 4 * matrix_weights // 32
    assert grp["bits_per_weight"] == pytest.approx(5.0)          # 4 bits + 32-bit scale / 32

    # FP16: two bytes per weight and no scales at all
    fp16 = storage_report(quantize_model(model, QuantSpec("fp16")))
    assert fp16["codes_bytes"] == 2 * matrix_weights and fp16["scales_bytes"] == 0


@pytest.mark.parametrize("spec", SPECS + [QuantSpec("fp16")], ids=lambda s: s.label)
def test_estimated_bytes_match_real_storage(spec):
    """estimate_matrix_bytes() predicts exactly the bytes a QuantizedWeight stores.

    E6 quantizes GPT-2 in place, so no packed buffers exist that could be measured, and its
    storage figures come from this formula (through gpt2_storage_report). Comparing the
    formula with real buffers ties the estimated sizes of E6 to the measured sizes of E1-E5.
    The (7, 33) matrix has an odd number of columns that neither group size divides, which
    exercises the rounding up of both the packed bytes and the number of scales per row.
    """
    for rows, cols in [(20, 96), (7, 33)]:
        qw = QuantizedWeight(torch.randn(rows, cols), spec)
        # the buffers of the module: codes and scales, or `data` alone for FP16
        real = sum(t.numel() * t.element_size() for t in qw.state_dict().values())
        assert estimate_matrix_bytes(rows, cols, spec) == real


def test_calibration_statistics_and_channel_selection():
    """The calibration path of the outlier-aware variant (E4), step by step.

    e4_outlier_aware() in experiments.py makes the same three calls: collect_input_absmax()
    records the largest |activation| of every input channel of every linear matrix,
    select_channels() turns those statistics (or a control criterion) into column indices,
    and quantize_model(protected=...) stores the chosen columns in FP16. The statistics of
    one matrix are also recomputed independently, from activations captured with a hook of
    the test's own.
    """
    model = tiny_model()
    batches = [torch.randint(100, (4, 32)) for _ in range(2)]    # token ids, (batch, sequence)
    # Handed over in train mode on purpose: the statistics must be those of the deterministic
    # model, so collect_input_absmax() has to switch dropout off itself.
    model.train()
    stats = collect_input_absmax(model, batches)
    assert not model.training
    # one entry per linear matrix, in forward order; the same names key `protected`
    assert list(stats) == linear_weight_names(model)
    # one value per INPUT channel of the matrix: fc1 reads the normalized residual stream
    # (d = 64), fc2 the hidden layer of the MLP (4d = 256), W_o the concatenated head outputs
    # (64) and the output head the final LayerNorm output (64)
    assert stats["layers.0.fc1"].shape == (64,) and stats["layers.0.fc2"].shape == (256,)
    assert stats["layers.1.mha.W_o"].shape == (64,) and stats["output"].shape == (64,)
    # hooks are removed afterwards: the experiments go on using the same model object, and a
    # hook left behind would keep running on every later forward pass
    assert all(len(m._forward_pre_hooks) == 0 for m in model.modules())
    # The values themselves, recomputed independently for two matrices: capture what fc1 of the
    # first and of the second block receive on the same batches and reduce it by hand.
    # collect_input_absmax() left the model in eval mode, so this second pass sees the
    # activations of the deterministic model. The second block matters: the only dropout of
    # the model follows the MLP of a block, so the input of the first block is the same with
    # dropout on or off, and statistics recorded in train mode would differ only further up.
    for block in (0, 1):
        seen = []
        handle = model.layers[block].fc1.register_forward_pre_hook(
            lambda module, args: seen.append(args[0].detach()))
        with torch.no_grad():
            for batch in batches:
                model(batch)
        handle.remove()
        # each captured tensor is (batch, sequence, 64): max of |x| over batch and sequence,
        # then over the two batches, leaves one value per input channel
        expected = torch.stack([x.abs().flatten(0, -2).amax(0) for x in seen]).amax(0)
        assert torch.allclose(stats[f"layers.{block}.fc1"].cpu(), expected), block

    # fraction 0 protects nothing; 1% of 256 channels is 2.56, rounded to 3; any non-zero
    # fraction protects at least one channel (0.1% of 64 would round to 0)
    assert n_protected(256, 0.0) == 0 and n_protected(256, 0.01) == 3 and n_protected(64, 0.001) == 1
    # a fraction is a share of the channels: 1.5 (150%, or a percentage typed as a fraction) is
    # an error and not silently "all channels"; exactly 1 is allowed and means every channel
    with pytest.raises(ValueError):
        n_protected(64, 1.5)
    assert n_protected(64, 1.0) == 64
    # "activation" picks the k channels with the largest statistic, returned sorted by index
    by_act = select_channels(model, 0.05, "activation", activation_stats=stats)
    top = torch.topk(stats["layers.0.fc2"], n_protected(256, 0.05)).indices.sort().values
    assert torch.equal(by_act["layers.0.fc2"], top)
    # the random control protects the same number of channels in every matrix, so it spends
    # the same extra storage and differs from "activation" only in which channels receive it
    g = torch.Generator().manual_seed(0)
    by_rand = select_channels(model, 0.05, "random", generator=g)
    assert {k: len(v) for k, v in by_rand.items()} == {k: len(v) for k, v in by_act.items()}
    # Every mode returns k DISTINCT columns. A draw with replacement would protect fewer
    # channels than the other modes while being charged the same storage, and the random
    # control would no longer be size-matched. Half of the channels makes repeats in such a
    # draw practically certain.
    for mode in ("activation", "weight", "random"):
        chosen = select_channels(model, 0.5, mode, activation_stats=stats, generator=torch.Generator().manual_seed(1))
        assert all(len(set(index.tolist())) == len(index) for index in chosen.values()), mode

    # the selection plugs into quantize_model(): the FP16 columns and their indices appear in
    # the storage accounting and the protected model still produces finite logits
    x = batches[0]
    protected_model = quantize_model(model, QuantSpec("int4", "per_channel"), protected=by_act)
    report = storage_report(protected_model)
    assert report["protected_bytes"] > 0
    assert torch.isfinite(protected_model(x)).all()


def _stored_weight(qmodel, name):
    """The QuantizedWeight that holds linear matrix `name` inside a quantized model.

    param qmodel : a model returned by quantize_model()
    param name   : a name from linear_weight_names(), e.g. "layers.0.mha.W_o" or "output"
    """
    if name == "output":
        return qmodel.output.qweight
    block = qmodel.layers[int(name.split(".")[1])]
    leaf = name.rsplit(".", 1)[-1]
    if "mha" in name:
        return {"W_qkv": block.mha._qkv, "W_o": block.mha._o}[leaf]
    return getattr(block, leaf).qweight


def test_every_statistic_is_the_input_of_its_matrix():
    """Each calibration statistic is measured at the input of the matrix it is stored under.

    E4 protects the input channels with the largest activations, so the statistic of a matrix
    must come from the tensor that matrix actually multiplies. Two hook points of the same
    width (for example the inputs of W_qkv and of W_o) would not raise any error if they were
    swapped; the experiment would simply protect the wrong columns. Here every statistic is
    recomputed from the output of the module that produces the input: norm1 for W_qkv, pre_o
    for W_o, norm2 for fc1, the activation for fc2 and the final LayerNorm for the head.
    """
    model = tiny_model()
    batches = [torch.randint(100, (4, 32)) for _ in range(2)]    # token ids, (batch, sequence)
    stats = collect_input_absmax(model, batches)
    seen = {}                                                    # name -> outputs, one per batch

    def record(name):
        return lambda module, args, output: seen.setdefault(name, []).append(output.detach())

    handles = []
    for i, block in enumerate(model.layers):
        handles += [block.norm1.register_forward_hook(record(f"layers.{i}.mha.W_qkv")),
                    block.mha.pre_o.register_forward_hook(record(f"layers.{i}.mha.W_o")),
                    block.norm2.register_forward_hook(record(f"layers.{i}.fc1")),
                    block.act.register_forward_hook(record(f"layers.{i}.fc2")),
                    block.mha.register_forward_hook(record(f"attention_output.{i}"))]
    handles.append(model.norm.register_forward_hook(record("output")))
    with torch.no_grad():
        for batch in batches:
            model(batch)
    for handle in handles:
        handle.remove()
    for name in linear_weight_names(model):
        # max of |x| over batch and sequence, then over the batches: one value per channel
        expected = torch.stack([x.abs().flatten(0, -2).amax(0) for x in seen[name]]).amax(0)
        assert torch.equal(stats[name], expected), name
    # pre_o really carries the input of W_o: projecting it with W_o gives the attention output
    for i, block in enumerate(model.layers):
        for before, after in zip(seen[f"layers.{i}.mha.W_o"], seen[f"attention_output.{i}"]):
            assert torch.allclose(before @ block.mha.W_o.T, after, atol=1e-6)
    # two matrices of the same width must not share one statistic
    assert not torch.equal(stats["layers.0.mha.W_qkv"], stats["layers.0.mha.W_o"])


@pytest.mark.parametrize("mode", ["activation", "weight", "random"])
def test_protected_selection_reaches_the_right_matrix_and_is_counted(mode):
    """The channels selected for a matrix are the ones stored in FP16 for that matrix (E4).

    select_channels() returns one index tensor per linear matrix and quantize_model() has to
    hand each tensor to the right QuantizedWeight; a mix-up between two matrices of the same
    width would go unnoticed otherwise. For all three selection modes the test checks, matrix
    by matrix, that the stored indices are the selected ones, that those columns come back
    with FP16 precision, and that the storage report grows by exactly the bytes of the
    protected columns. It also pins down what "weight" and "random" select.
    """
    model = tiny_model()
    stats = collect_input_absmax(model, [torch.randint(100, (4, 32))])
    selection = select_channels(model, 0.05, mode, stats, torch.Generator().manual_seed(0))
    assert list(selection) == linear_weight_names(model)
    if mode == "weight":
        # the control criterion: the columns with the largest sum of squared weights
        for name, index in selection.items():
            weight = get_linear_weight(model, name).detach()
            top = torch.topk((weight ** 2).sum(0), len(index)).indices.sort().values
            assert torch.equal(index, top), name
    if mode == "random":
        # a draw is a function of the generator seed: repeatable, and different for another seed
        again = select_channels(model, 0.05, mode, stats, torch.Generator().manual_seed(0))
        other = select_channels(model, 0.05, mode, stats, torch.Generator().manual_seed(1))
        assert all(torch.equal(selection[name], again[name]) for name in selection)
        assert any(not torch.equal(selection[name], other[name]) for name in selection)

    spec = QuantSpec("int4", "per_channel")
    qmodel, plain = quantize_model(model, spec, protected=selection), quantize_model(model, spec)
    expected_bytes = 0
    for name, index in selection.items():
        weight = get_linear_weight(model, name).detach()         # (out_features, in_features)
        stored = _stored_weight(qmodel, name)
        assert len(index) == n_protected(weight.shape[1], 0.05)
        assert torch.equal(stored.protected_idx.long(), index), name
        # a protected column is the original column rounded to FP16, nothing else
        assert torch.equal(stored.dequantize()[:, index], weight[:, index].half().float()), name
        expected_bytes += len(index) * (2 * weight.shape[0] + 4)  # FP16 column + int32 index
    report, plain_report = storage_report(qmodel), storage_report(plain)
    assert report["protected_bytes"] == expected_bytes
    assert report["total_bytes"] == plain_report["total_bytes"] + expected_bytes
    assert report["bits_per_weight"] == pytest.approx(
        plain_report["bits_per_weight"] + 8 * expected_bytes / report["quantized_weights"])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_quantized_model_runs_on_mps_and_matches_cpu():
    """On Apple MPS a quantized model gives the same logits as on the CPU, up to round-off.

    train.pick_device() prefers CUDA, then MPS, then the CPU, so on a Mac with MPS the
    experiments run there by default. The quantized layers use operations the FP32 model never
    needs: indexing int8 / uint8 buffers, floor division to unpack nibbles, casts from float16.
    The test checks that these run on the MPS backend and agree with the CPU. The three specs
    cover the three storage paths: packed INT4 with group-wise scales, INT8 codes, FP16 data.
    Each is tried both ways: quantized on the CPU and then moved, and quantized from a model
    that already lives on the device, which is what the experiments do (the scales, the
    rounding and the bit packing then run on MPS too). The last case adds protected columns.
    Codes are not required to be bit-identical across devices, because a weight exactly
    halfway between two codes may round differently; the logits must agree within round-off.
    Skipped on machines without MPS.
    """
    model = tiny_model()
    on_device = copy.deepcopy(model).to("mps")
    x = torch.randint(100, (2, 16))
    for spec in (QuantSpec("int4", "group", 32), QuantSpec("int8", "per_tensor"), QuantSpec("fp16")):
        cpu = quantize_model(model, spec)(x)
        moved = quantize_model(model, spec).to("mps")(x.to("mps")).cpu()
        native = quantize_model(on_device, spec)(x.to("mps")).cpu()
        assert torch.allclose(cpu, moved, atol=1e-4), spec.label
        assert torch.allclose(cpu, native, atol=1e-4), spec.label
    # protected columns, selected and stored on the device as in E4
    stats = collect_input_absmax(on_device, [x.to("mps")])
    selection = select_channels(on_device, 0.05, "activation", stats)
    spec = QuantSpec("int4", "per_channel")
    cpu = quantize_model(model, spec, protected={k: v.cpu() for k, v in selection.items()})(x)
    native = quantize_model(on_device, spec, protected=selection)(x.to("mps")).cpu()
    assert torch.allclose(cpu, native, atol=1e-4)


def test_gpt2_in_place_quantization_matches_our_layers():
    """E6 path: fake-quantizing a (randomly initialised, tiny) Hugging Face GPT-2 in place gives
    the same matrices a QuantizedWeight would compute with, and keeps the embeddings tied.

    quant/hf_gpt2.py does not swap modules. It overwrites every GPT-2 weight matrix with its
    quantize-then-dequantize version, so that GPT-2's own forward code runs on rounded weights.
    The E6 results are comparable with E1-E4 only if those weights are the ones our quantized
    layers would use, which is the first thing checked. The rest of the test covers component
    selection, the outlier-aware variant and the storage estimate of the GPT-2 path.

    The model is built from a config (1 block, width 32, 2 heads, vocabulary 60, 16 positions),
    so nothing is downloaded. Skipped when `transformers` is not installed.
    """
    transformers = pytest.importorskip("transformers")
    from quant.hf_gpt2 import fake_quantize_gpt2, gpt2_storage_report

    torch.manual_seed(0)
    config = transformers.GPT2Config(vocab_size=60, n_positions=16, n_embd=32, n_layer=1, n_head=2)
    original = transformers.GPT2LMHeadModel(config).eval()
    spec = QuantSpec("int4", "per_channel")
    # An FP32 spec returns the model it was given without touching it. Each GPT2LMHeadModel
    # draws its own random weights, so the weights of `original` are loaded before quantizing:
    # `model` is then the quantized version of exactly `original`.
    model = fake_quantize_gpt2(transformers.GPT2LMHeadModel(config).eval(), QuantSpec("fp32"))
    model.load_state_dict(original.state_dict())
    fake_quantize_gpt2(model, spec)

    # the weights are overwritten in place, so the token table and the output head are still
    # one shared Parameter (GPT-2's weight tying) and cannot drift apart
    assert model.lm_head.weight is model.transformer.wte.weight
    # Conv1D stores (in, out); per-channel must mean per OUTPUT channel, i.e. per column here.
    # c_attn is stored as (32, 96); transposed it has our layout (96, 32), one row per output
    # channel. It is quantized in that layout and transposed back for the comparison.
    c_attn = original.transformer.h[0].attn.c_attn.weight
    expected = QuantizedWeight(c_attn.T, spec).dequantize().T
    assert torch.equal(model.transformer.h[0].attn.c_attn.weight, expected)
    # the embedding table (60, 32) already has one row per token, so it needs no transpose
    wte = original.transformer.wte.weight
    assert torch.equal(model.transformer.wte.weight, QuantizedWeight(wte, spec).dequantize())
    # biases and LayerNorm parameters are untouched
    assert torch.equal(model.transformer.h[0].attn.c_attn.bias, original.transformer.h[0].attn.c_attn.bias)
    assert torch.equal(model.transformer.ln_f.weight, original.transformer.ln_f.weight)

    # only the selected component changes when one is named (E6 repeats the layer-sensitivity
    # experiment on GPT-2 one component at a time)
    partial = transformers.GPT2LMHeadModel(config).eval()
    partial.load_state_dict(original.state_dict())
    fake_quantize_gpt2(partial, spec, components=("mlp",))
    assert torch.equal(partial.transformer.wte.weight, wte)
    assert not torch.equal(partial.transformer.h[0].mlp.c_fc.weight, original.transformer.h[0].mlp.c_fc.weight)

    # outlier-aware variant: protected input channels carry FP16 values in both layouts
    from quant.hf_gpt2 import collect_gpt2_input_absmax, select_gpt2_channels
    stats = collect_gpt2_input_absmax(original, [torch.randint(60, (2, 16))])
    # one statistic per input channel. The tied matrix "wte" is scored by the input of the
    # output head (width 32) and the MLP projection by the 4x wider hidden layer (128). The
    # position table "wpe" is only indexed, never multiplied by an activation, so it has none.
    assert stats["wte"].shape == (32,) and stats["h.0.mlp_proj"].shape == (128,) and "wpe" not in stats
    chosen = select_gpt2_channels(original, 0.1, "activation", stats)
    # 10% of 32 channels is 3.2, rounded to 3; 10% of 128 is 12.8, rounded to 13
    assert len(chosen["wte"]) == 3 and len(chosen["h.0.mlp_proj"]) == 13
    prot = transformers.GPT2LMHeadModel(config).eval()
    prot.load_state_dict(original.state_dict())
    fake_quantize_gpt2(prot, spec, protected=chosen)
    # in the embedding layout (tokens, width) the input channels of the head are COLUMNS
    cols = chosen["wte"]
    assert torch.equal(prot.transformer.wte.weight[:, cols], wte[:, cols].half().float())
    # in the stored Conv1D layout (in, out) the input channels are ROWS
    rows_in = chosen["h.0.c_attn"]
    assert torch.equal(prot.transformer.h[0].attn.c_attn.weight[rows_in], c_attn[rows_in].half().float())
    # the FP16 columns and their indices are charged to the storage estimate
    assert gpt2_storage_report(original, spec, chosen)["total_bytes"] > gpt2_storage_report(original, spec)["total_bytes"]

    report = gpt2_storage_report(original, spec)
    # wte (shared with the head and counted once), wpe, c_attn, attention projection, c_fc,
    # MLP projection
    n_matrix = 60 * 32 + 16 * 32 + 32 * 96 + 32 * 32 + 32 * 128 + 128 * 32
    assert report["quantized_weights"] == n_matrix
    # a loose plausibility bound: the INT4 codes take an eighth of the FP32 bytes, and even
    # with the scales and the FP32 biases and LayerNorms the total stays below a quarter
    assert report["total_bytes"] < gpt2_storage_report(original, QuantSpec("fp32"))["total_bytes"] / 4
