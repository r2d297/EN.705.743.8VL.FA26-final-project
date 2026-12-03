"""Unit tests for the quantizer and the quantized layers.

Run from the project root with:   python -m pytest tests -q
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt import CustomEmbedding, CustomLinear, CustomMHA, GPTModel
from quant import (COMPONENTS, QuantSpec, estimate_matrix_bytes, QuantizedEmbedding, QuantizedLinear, QuantizedMHA,
                   QuantizedWeight, linear_weight_names, quantize_model, storage_report)
from quant import quantizer
from quant.calibrate import collect_input_absmax, n_protected, select_channels

SPECS = [
    QuantSpec("int8", "per_tensor"), QuantSpec("int8", "per_channel"), QuantSpec("int8", "group", 32),
    QuantSpec("int4", "per_tensor"), QuantSpec("int4", "per_channel"), QuantSpec("int4", "group", 32),
    QuantSpec("int4", "group", 48),   # group size that does not divide the row length
]


def tiny_model(seed=0):
    torch.manual_seed(seed)
    model = GPTModel(d_model=64, n_heads=4, layers=2, vocab_size=100, max_seq_len=32).eval()
    # give the biases and LayerNorms non-trivial values, as a trained model would have
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1:
                p.add_(0.1 * torch.randn_like(p))
    return model


# ---------------------------------------------------------------- quantizer math

def test_hand_worked_example():
    # absmax = 1.4, qmax = 7 -> scale = 0.2; codes = round(w / 0.2)
    w = torch.tensor([[-1.4, -0.5, 0.09, 0.31, 1.0]])
    codes, scales = quantizer.quantize(w, bits=4, granularity="per_tensor")
    assert scales.item() == pytest.approx(0.2)
    assert codes.tolist() == [[-7, -2, 0, 2, 5]]
    w_hat = quantizer.dequantize(codes, scales)
    assert torch.allclose(w_hat, torch.tensor([[-1.4, -0.4, 0.0, 0.4, 1.0]]), atol=1e-6)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.label)
def test_rounding_error_is_at_most_half_a_step(spec):
    torch.manual_seed(0)
    w = torch.randn(24, 80) * torch.rand(24, 1) * 3          # rows with different ranges
    codes, scales = quantizer.quantize(w, spec.bits, spec.granularity, spec.group_size)
    qmax = quantizer.QMAX[spec.bits]
    assert codes.dtype == torch.int8 and codes.abs().max() <= qmax
    step = quantizer.expand_scales(scales, w.shape[1], spec.group_size).expand_as(w)
    err = (quantizer.dequantize(codes, scales, spec.group_size) - w).abs()
    assert torch.all(err <= step / 2 + 1e-6)
    # the largest weight of every scale group is reproduced exactly (it maps to +-qmax)
    assert codes.abs().max() == qmax


def test_scale_shapes():
    w = torch.randn(6, 100)
    assert quantizer.compute_scales(w, 8, "per_tensor").shape == (1, 1)
    assert quantizer.compute_scales(w, 8, "per_channel").shape == (6, 1)
    assert quantizer.compute_scales(w, 8, "group", 32).shape == (6, 4)   # ceil(100 / 32)


def test_all_zero_row_does_not_divide_by_zero():
    w = torch.randn(4, 16)
    w[2] = 0
    codes, scales = quantizer.quantize(w, 4, "per_channel")
    assert torch.isfinite(scales).all() and codes[2].abs().sum() == 0
    assert torch.isfinite(quantizer.dequantize(codes, scales)).all()


@pytest.mark.parametrize("cols", [1, 2, 7, 64])
def test_int4_pack_roundtrip(cols):
    torch.manual_seed(cols)
    codes = torch.randint(-7, 8, (5, cols), dtype=torch.int8)
    packed = quantizer.pack_int4(codes)
    assert packed.dtype == torch.uint8 and packed.shape == (5, math.ceil(cols / 2))
    assert torch.equal(quantizer.unpack_int4(packed, cols), codes)


def test_finer_granularity_never_increases_error():
    torch.manual_seed(0)
    w = torch.randn(32, 128) * torch.logspace(-2, 0, 32).unsqueeze(1)
    mse = [((quantizer.fake_quantize(w, 4, g, gs) - w) ** 2).mean().item()
           for g, gs in [("per_tensor", None), ("per_channel", None), ("group", 32)]]
    assert mse[0] > mse[1] > mse[2]


# ---------------------------------------------------------------- quantized layers

@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.label)
def test_quantized_weight_matches_fake_quantize(spec):
    torch.manual_seed(1)
    w = torch.randn(20, 96)
    qw = QuantizedWeight(w, spec)
    expected = quantizer.fake_quantize(w, spec.bits, spec.granularity, spec.group_size)
    assert torch.equal(qw.dequantize(), expected)
    # an embedding-style row lookup gives the same rows as dequantizing everything
    rows = torch.tensor([[3, 3, 0], [19, 7, 1]])
    assert torch.equal(qw.dequantize(rows=rows), expected[rows])


def test_fp16_weight():
    w = torch.randn(8, 8)
    qw = QuantizedWeight(w, QuantSpec("fp16"))
    assert qw.data.dtype == torch.float16
    assert torch.equal(qw.dequantize(), w.half().float())


def test_quantized_linear_and_embedding_forward():
    torch.manual_seed(2)
    spec = QuantSpec("int4", "per_channel")
    lin = CustomLinear(16, 8)
    with torch.no_grad():
        lin.bias.normal_()
    x = torch.randn(3, 5, 16)
    w_hat = quantizer.fake_quantize(lin.weight, 4, "per_channel")
    assert torch.allclose(QuantizedLinear(lin, spec)(x), x @ w_hat.T + lin.bias, atol=1e-6)

    emb = CustomEmbedding(50, 16)
    ids = torch.randint(50, (3, 5))
    e_hat = quantizer.fake_quantize(emb.weight, 4, "per_channel")
    assert torch.equal(QuantizedEmbedding(emb, spec)(ids), e_hat[ids])


def test_quantized_mha_reuses_the_fp32_attention_code():
    torch.manual_seed(3)
    mha = CustomMHA(32, 4)
    x = torch.randn(2, 6, 32)
    # leaving both matrices in FP32 must reproduce the original module exactly
    assert torch.equal(QuantizedMHA(mha)(x), mha(x))
    # quantizing must equal running the original code with fake-quantized weights
    spec = QuantSpec("int8", "per_channel")
    ref = CustomMHA(32, 4)
    with torch.no_grad():
        ref.W_qkv.copy_(quantizer.fake_quantize(mha.W_qkv, 8, "per_channel"))
        ref.W_o.copy_(quantizer.fake_quantize(mha.W_o, 8, "per_channel"))
    assert torch.allclose(QuantizedMHA(mha, spec, spec)(x), ref(x), atol=1e-6)


def test_protected_columns_are_kept_in_fp16_and_excluded_from_the_scale():
    torch.manual_seed(4)
    w = torch.randn(10, 40)
    w[:, 5] *= 50                                   # an outlier input channel
    spec = QuantSpec("int4", "per_channel")
    plain = QuantizedWeight(w, spec)
    prot = QuantizedWeight(w, spec, protected_cols=torch.tensor([5, 17]))
    w_hat = prot.dequantize()
    assert torch.equal(w_hat[:, [5, 17]], w[:, [5, 17]].half().float())
    # the outlier no longer stretches the scale of the rows where it was the largest weight
    assert torch.all(prot.scales <= plain.scales) and (prot.scales < plain.scales).sum() >= 8
    others = [c for c in range(40) if c not in (5, 17)]
    assert (w_hat[:, others] - w[:, others]).abs().max() < (plain.dequantize()[:, others] - w[:, others]).abs().max()


# ---------------------------------------------------------------- whole model

def test_fp32_spec_and_empty_components_leave_the_model_unchanged():
    model = tiny_model()
    x = torch.randint(100, (2, 16))
    assert torch.equal(quantize_model(model, QuantSpec("fp32"))(x), model(x))
    assert torch.equal(quantize_model(model, QuantSpec("int4"), components=())(x), model(x))


def test_quantize_model_replaces_every_weight_matrix_and_keeps_the_original():
    model = tiny_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    qmodel = quantize_model(model, QuantSpec("int4", "per_channel"))
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    # no 2-D FP32 tensor (weight matrix) is left; only 1-D biases / LayerNorm parameters
    for key, tensor in qmodel.state_dict().items():
        if tensor.dtype == torch.float32 and not key.endswith("scales"):
            assert tensor.dim() == 1, key
    n_matrices = 2 + 4 * len(model.layers) + 1
    assert sum(type(m) is QuantizedWeight for m in qmodel.modules()) == n_matrices


def test_error_grows_as_precision_drops():
    model = tiny_model()
    x = torch.randint(100, (4, 32))
    ref = model(x)
    err = [(quantize_model(model, QuantSpec(p, "per_channel"))(x) - ref).abs().mean().item()
           for p in ("fp16", "int8", "int4")]
    assert err[0] < err[1] < err[2]


@pytest.mark.parametrize("component", COMPONENTS)
def test_single_component_quantization(component):
    model = tiny_model()
    qmodel = quantize_model(model, QuantSpec("int4", "per_channel"), components=(component,))
    expected = {"token_embedding": 1, "position_embedding": 1, "W_qkv": 2, "W_o": 2, "mlp": 4,
                "output_head": 1}[component]
    assert sum(type(m) is QuantizedWeight for m in qmodel.modules()) == expected
    x = torch.randint(100, (2, 16))
    assert not torch.equal(qmodel(x), model(x))


def test_mixed_precision_overrides():
    model = tiny_model()
    int4, int8 = QuantSpec("int4", "per_channel"), QuantSpec("int8", "per_channel")
    mixed = quantize_model(model, int4, overrides={"W_qkv": int8, "output_head": QuantSpec("fp32")})
    assert mixed.layers[0].mha._qkv.spec == int8 and mixed.layers[0].mha._o.spec == int4
    assert type(mixed.output).__name__ == "CustomLinear"            # left in FP32
    x = torch.randint(100, (4, 32))
    ref = model(x)
    err = lambda m: (m(x) - ref).abs().mean().item()
    assert err(quantize_model(model, int8)) < err(mixed) < err(quantize_model(model, int4))
    sizes = [storage_report(m)["total_bytes"] for m in (quantize_model(model, int4), mixed)]
    assert sizes[0] < sizes[1]


def test_storage_report_matches_hand_count():
    model = tiny_model()
    d, v, s, layers = 64, 100, 32, 2
    matrix_weights = v * d + s * d + layers * (3 * d * d + d * d + 4 * d * d + 4 * d * d) + v * d
    rows = v + s + layers * (3 * d + d + 4 * d + d) + v          # one scale per output channel
    vectors = layers * (2 * d + 2 * d + 4 * d + d) + 2 * d + v     # LayerNorms and biases

    fp32 = storage_report(model)
    assert fp32["total_bytes"] == 4 * (matrix_weights + vectors) and fp32["bits_per_weight"] == 32

    int8 = storage_report(quantize_model(model, QuantSpec("int8", "per_channel")))
    assert int8["codes_bytes"] == matrix_weights and int8["scales_bytes"] == 4 * rows
    assert int8["fp32_bytes"] == 4 * vectors and int8["quantized_weights"] == matrix_weights

    int4 = storage_report(quantize_model(model, QuantSpec("int4", "per_channel")))
    assert int4["codes_bytes"] == matrix_weights // 2            # two codes per byte

    grp = storage_report(quantize_model(model, QuantSpec("int4", "group", 32)))
    assert grp["scales_bytes"] == 4 * matrix_weights // 32
    assert grp["bits_per_weight"] == pytest.approx(5.0)          # 4 bits + 32-bit scale / 32

    fp16 = storage_report(quantize_model(model, QuantSpec("fp16")))
    assert fp16["codes_bytes"] == 2 * matrix_weights and fp16["scales_bytes"] == 0


@pytest.mark.parametrize("spec", SPECS + [QuantSpec("fp16")], ids=lambda s: s.label)
def test_estimated_bytes_match_real_storage(spec):
    for rows, cols in [(20, 96), (7, 33)]:
        qw = QuantizedWeight(torch.randn(rows, cols), spec)
        real = sum(t.numel() * t.element_size() for t in qw.state_dict().values())
        assert estimate_matrix_bytes(rows, cols, spec) == real


def test_calibration_statistics_and_channel_selection():
    model = tiny_model()
    batches = [torch.randint(100, (4, 32)) for _ in range(2)]
    stats = collect_input_absmax(model, batches)
    assert list(stats) == linear_weight_names(model)
    assert stats["layers.0.fc1"].shape == (64,) and stats["layers.0.fc2"].shape == (256,)
    assert stats["layers.1.mha.W_o"].shape == (64,) and stats["output"].shape == (64,)
    assert torch.all(stats["layers.0.fc2"] >= 0)                 # fc2 sees ReLU outputs
    # hooks are removed afterwards
    assert all(len(m._forward_pre_hooks) == 0 for m in model.modules())

    assert n_protected(256, 0.0) == 0 and n_protected(256, 0.01) == 3 and n_protected(64, 0.001) == 1
    by_act = select_channels(model, 0.05, "activation", activation_stats=stats)
    top = torch.topk(stats["layers.0.fc2"], n_protected(256, 0.05)).indices.sort().values
    assert torch.equal(by_act["layers.0.fc2"], top)
    g = torch.Generator().manual_seed(0)
    by_rand = select_channels(model, 0.05, "random", generator=g)
    assert {k: len(v) for k, v in by_rand.items()} == {k: len(v) for k, v in by_act.items()}

    x = batches[0]
    protected_model = quantize_model(model, QuantSpec("int4", "per_channel"), protected=by_act)
    report = storage_report(protected_model)
    assert report["protected_bytes"] > 0
    assert torch.isfinite(protected_model(x)).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_quantized_model_runs_on_mps_and_matches_cpu():
    model = tiny_model()
    x = torch.randint(100, (2, 16))
    for spec in (QuantSpec("int4", "group", 32), QuantSpec("int8", "per_tensor"), QuantSpec("fp16")):
        cpu = quantize_model(model, spec)(x)
        mps = quantize_model(model, spec).to("mps")(x.to("mps")).cpu()
        assert torch.allclose(cpu, mps, atol=1e-4), spec.label


def test_gpt2_in_place_quantization_matches_our_layers():
    """E6 path: fake-quantizing a (randomly initialised, tiny) Hugging Face GPT-2 in place gives
    the same matrices a QuantizedWeight would compute with, and keeps the embeddings tied."""
    transformers = pytest.importorskip("transformers")
    from quant.hf_gpt2 import fake_quantize_gpt2, gpt2_storage_report

    torch.manual_seed(0)
    config = transformers.GPT2Config(vocab_size=60, n_positions=16, n_embd=32, n_layer=1, n_head=2)
    original = transformers.GPT2LMHeadModel(config).eval()
    spec = QuantSpec("int4", "per_channel")
    model = fake_quantize_gpt2(transformers.GPT2LMHeadModel(config).eval(), QuantSpec("fp32"))
    model.load_state_dict(original.state_dict())
    fake_quantize_gpt2(model, spec)

    assert model.lm_head.weight is model.transformer.wte.weight
    # Conv1D stores (in, out); per-channel must mean per OUTPUT channel, i.e. per column here
    c_attn = original.transformer.h[0].attn.c_attn.weight
    expected = QuantizedWeight(c_attn.T, spec).dequantize().T
    assert torch.equal(model.transformer.h[0].attn.c_attn.weight, expected)
    wte = original.transformer.wte.weight
    assert torch.equal(model.transformer.wte.weight, QuantizedWeight(wte, spec).dequantize())
    # biases and LayerNorm parameters are untouched
    assert torch.equal(model.transformer.h[0].attn.c_attn.bias, original.transformer.h[0].attn.c_attn.bias)
    assert torch.equal(model.transformer.ln_f.weight, original.transformer.ln_f.weight)

    # only the selected component changes when one is named
    partial = transformers.GPT2LMHeadModel(config).eval()
    partial.load_state_dict(original.state_dict())
    fake_quantize_gpt2(partial, spec, components=("mlp",))
    assert torch.equal(partial.transformer.wte.weight, wte)
    assert not torch.equal(partial.transformer.h[0].mlp.c_fc.weight, original.transformer.h[0].mlp.c_fc.weight)

    # outlier-aware variant: protected input channels carry FP16 values in both layouts
    from quant.hf_gpt2 import collect_gpt2_input_absmax, select_gpt2_channels
    stats = collect_gpt2_input_absmax(original, [torch.randint(60, (2, 16))])
    assert stats["wte"].shape == (32,) and stats["h.0.mlp_proj"].shape == (128,) and "wpe" not in stats
    chosen = select_gpt2_channels(original, 0.1, "activation", stats)
    assert len(chosen["wte"]) == 3 and len(chosen["h.0.mlp_proj"]) == 13
    prot = transformers.GPT2LMHeadModel(config).eval()
    prot.load_state_dict(original.state_dict())
    fake_quantize_gpt2(prot, spec, protected=chosen)
    cols = chosen["wte"]
    assert torch.equal(prot.transformer.wte.weight[:, cols], wte[:, cols].half().float())
    rows_in = chosen["h.0.c_attn"]                  # Conv1D: input channels are ROWS of the stored weight
    assert torch.equal(prot.transformer.h[0].attn.c_attn.weight[rows_in], c_attn[rows_in].half().float())
    assert gpt2_storage_report(original, spec, chosen)["total_bytes"] > gpt2_storage_report(original, spec)["total_bytes"]

    report = gpt2_storage_report(original, spec)
    n_matrix = 60 * 32 + 16 * 32 + 32 * 96 + 32 * 32 + 32 * 128 + 128 * 32      # tied matrix counted once
    assert report["quantized_weights"] == n_matrix
    assert report["total_bytes"] < gpt2_storage_report(original, QuantSpec("fp32"))["total_bytes"] / 4
