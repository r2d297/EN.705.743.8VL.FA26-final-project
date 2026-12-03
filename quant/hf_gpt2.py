"""Apply our quantizer to a pretrained Hugging Face GPT-2 (experiment E6, the stretch goal).

Here we do not swap in our own layer classes. Each weight matrix is quantized and immediately
dequantized with our own code and written back in place, so the model keeps running its own
FP32 code on weights that carry exactly the rounding error our quantized layers would produce
(tests/test_quant.py checks that the two paths give identical matrices). Storage is therefore
*estimated* with estimate_matrix_bytes(), and no speed or runtime-memory claims are made.

Two details of the Hugging Face implementation matter:
  * Its Conv1D layers store weights as (in_features, out_features), the transpose of our
    layout. We transpose before quantizing so that "per channel" means per OUTPUT channel, as
    in our own model.
  * The token embedding and the output head share one matrix (weight tying). It is quantized
    once and counted once. Its rows are tokens (the output channels of the head) and its
    columns are the 768 dimensions of the residual stream (the input channels of the head).
"""

import torch

from . import quantizer
from .calibrate import n_protected
from .convert import estimate_matrix_bytes
from .layers import QuantizedWeight

# the groups of weight matrices in GPT-2, named after their counterparts in our own model
GPT2_COMPONENTS = ("token_embedding+output_head", "position_embedding", "W_qkv", "W_o", "mlp")


def _matrices(model):
    """Yield (name, component, parameter, is_conv1d, module) for every weight matrix of a
    GPT2LMHeadModel. `module` is the layer whose input multiplies the matrix (None for the
    position table, which is only ever indexed)."""
    tr = model.transformer
    assert model.lm_head.weight is tr.wte.weight, "expected tied input/output embeddings"
    yield "wte", "token_embedding+output_head", tr.wte.weight, False, model.lm_head
    yield "wpe", "position_embedding", tr.wpe.weight, False, None
    for i, block in enumerate(tr.h):
        yield f"h.{i}.c_attn", "W_qkv", block.attn.c_attn.weight, True, block.attn.c_attn
        yield f"h.{i}.attn_proj", "W_o", block.attn.c_proj.weight, True, block.attn.c_proj
        yield f"h.{i}.c_fc", "mlp", block.mlp.c_fc.weight, True, block.mlp.c_fc
        yield f"h.{i}.mlp_proj", "mlp", block.mlp.c_proj.weight, True, block.mlp.c_proj


def _as_rows_out(weight, is_conv1d):
    """View a GPT-2 weight in our layout: (output channels, input channels)."""
    return weight.T if is_conv1d else weight


@torch.no_grad()
def fake_quantize_gpt2(model, spec, components=GPT2_COMPONENTS, protected=None):
    """Overwrite the weight matrices of the selected components of `model` with their
    quantize-then-dequantize version (all components by default).

    param protected : optional {matrix name: 1-D long tensor of input-channel indices} kept in
                      FP16 (the outlier-aware variant), as returned by select_gpt2_channels().
    """
    if spec.precision == "fp32":
        return model
    protected = protected or {}
    for name, component, weight, is_conv1d, _ in _matrices(model):
        if component not in components:
            continue
        w = _as_rows_out(weight, is_conv1d)
        if spec.precision == "fp16":
            w_hat = w.to(torch.float16).to(torch.float32)
        elif name in protected:
            w_hat = QuantizedWeight(w, spec, protected[name]).dequantize()
        else:
            w_hat = quantizer.fake_quantize(w, spec.bits, spec.granularity, spec.group_size)
        weight.copy_(w_hat.T if is_conv1d else w_hat)
    return model


@torch.no_grad()
def collect_gpt2_input_absmax(model, batches):
    """Calibration for GPT-2: for every matrix that multiplies an activation vector, the
    largest |activation| seen in each of its input channels. Mirrors
    calibrate.collect_input_absmax() for our own model.

    returns {matrix name: (in_features,) tensor}
    """
    stats, handles = {}, []

    def recorder(name):
        def hook(_module, inputs):
            x = inputs[0].detach().abs().reshape(-1, inputs[0].shape[-1]).amax(dim=0)
            stats[name] = torch.maximum(stats[name], x) if name in stats else x
        return hook

    for name, _, _, _, module in _matrices(model):
        if module is not None:
            handles.append(module.register_forward_pre_hook(recorder(name)))
    try:
        model.eval()
        for batch in batches:
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
    return {name: value.cpu() for name, value in stats.items()}


def select_gpt2_channels(model, fraction, mode, activation_stats=None, generator=None):
    """Choose the input channels to protect in every GPT-2 matrix that has an activation input
    (same three modes as calibrate.select_channels: "activation", "weight", "random")."""
    selection = {}
    for name, _, weight, is_conv1d, module in _matrices(model):
        if module is None:
            continue
        w = _as_rows_out(weight.detach().cpu(), is_conv1d)
        k = n_protected(w.shape[1], fraction)
        if k == 0:
            continue
        if mode == "activation":
            idx = torch.topk(activation_stats[name], k).indices
        elif mode == "weight":
            idx = torch.topk(w.norm(dim=0), k).indices
        elif mode == "random":
            idx = torch.randperm(w.shape[1], generator=generator)[:k]
        else:
            raise ValueError(f"unknown selection mode {mode!r}")
        selection[name] = idx.sort().values
    return selection


def gpt2_storage_report(model, spec, protected=None):
    """Estimated bytes if every weight matrix were stored with `spec` (biases and LayerNorm
    parameters stay FP32), plus FP16 values and int32 indices for protected columns.
    Returns the same keys the experiments use from storage_report()."""
    protected = protected or {}
    matrix_bytes, n_weights, seen = 0, 0, set()
    for name, _, weight, is_conv1d, _ in _matrices(model):
        seen.add(id(weight))
        rows, cols = _as_rows_out(weight, is_conv1d).shape
        matrix_bytes += estimate_matrix_bytes(rows, cols, spec)
        if name in protected:
            matrix_bytes += len(protected[name]) * (2 * rows + 4)
        n_weights += rows * cols
    other = sum(4 * p.numel() for p in model.parameters() if id(p) not in seen)
    return dict(total_bytes=matrix_bytes + other, fp32_bytes=other, quantized_weights=n_weights,
                bits_per_weight=8 * matrix_bytes / n_weights)
