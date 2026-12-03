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
    columns are the n_embd dimensions of the residual stream (the input channels of the head;
    768 in GPT-2 small).

Everything below therefore works on matrices viewed as (output channels, input channels):
scales are shared along a row (or a group inside a row) and the protected channels of the
outlier-aware variant are columns. For a Conv1D weight that means a scale per stored COLUMN
and protected stored ROWS; _as_rows_out() and the transpose back in fake_quantize_gpt2() are
the only two places that convert between the two layouts.

Public functions, all called by experiments.e6_gpt2:
    fake_quantize_gpt2()          overwrite weights with their quantize-then-dequantize values
    gpt2_storage_report()         bytes the model would occupy if it were stored in a format
    collect_gpt2_input_absmax()   calibration: largest |activation| per input channel
    select_gpt2_channels()        which input channels to keep in FP16
The last two mirror calibrate.collect_input_absmax() and calibrate.select_channels().
"""

import torch

from . import quantizer
from .calibrate import n_protected
from .convert import estimate_matrix_bytes
from .layers import QuantizedWeight

# the groups of weight matrices in GPT-2, named after their counterparts in our own model.
# There are five instead of the six of convert.COMPONENTS because the tied token embedding /
# output head is a single matrix and cannot be quantized as two separate components.
GPT2_COMPONENTS = ("token_embedding+output_head", "position_embedding", "W_qkv", "W_o", "mlp")


def _matrices(model):
    """Yield (name, component, parameter, is_conv1d, module) for every weight matrix of a
    GPT2LMHeadModel. `module` is the layer whose input multiplies the matrix (None for the
    position table, which is only ever indexed).

    name       key of the matrix in the `protected` dicts and in the calibration statistics.
               These are this file's own names, not state_dict keys: GPT-2 calls both the
               attention and the MLP projection `c_proj`, so they become "attn_proj" and
               "mlp_proj".
    component  the entry of GPT2_COMPONENTS the matrix belongs to
    parameter  the torch.nn.Parameter itself (not a copy), in the layout Hugging Face stores
    is_conv1d  True when that layout is (in_features, out_features) and has to be transposed

    Stored shapes, with D = n_embd, V = vocabulary size, P = n_positions:
        wte               (V, D)     token table and, as lm_head weight, (out, in)
        wpe               (P, D)     position table
        h.{i}.c_attn      (D, 3D)    Conv1D producing queries, keys and values
        h.{i}.attn_proj   (D, D)     Conv1D, attention output projection
        h.{i}.c_fc        (D, 4D)    Conv1D, first MLP layer
        h.{i}.mlp_proj    (4D, D)    Conv1D, second MLP layer
    """
    tr = model.transformer
    # Weight tying means lm_head.weight and wte.weight are the same Parameter object. The
    # code below quantizes "wte" only; with two separate copies the head would stay in FP32.
    assert model.lm_head.weight is tr.wte.weight, "expected tied input/output embeddings"
    # The tied matrix is used in two ways: indexed by token id (embedding) and multiplied by
    # the final hidden state (head). Only the second has input activations, so lm_head is the
    # module to hook, and nn.Linear already stores (out, in): no transpose.
    yield "wte", "token_embedding+output_head", tr.wte.weight, False, model.lm_head
    yield "wpe", "position_embedding", tr.wpe.weight, False, None
    for i, block in enumerate(tr.h):
        yield f"h.{i}.c_attn", "W_qkv", block.attn.c_attn.weight, True, block.attn.c_attn
        yield f"h.{i}.attn_proj", "W_o", block.attn.c_proj.weight, True, block.attn.c_proj
        yield f"h.{i}.c_fc", "mlp", block.mlp.c_fc.weight, True, block.mlp.c_fc
        yield f"h.{i}.mlp_proj", "mlp", block.mlp.c_proj.weight, True, block.mlp.c_proj


def _as_rows_out(weight, is_conv1d):
    """View a GPT-2 weight in our layout: (output channels, input channels).

    param weight    : a 2-D weight as Hugging Face stores it
    param is_conv1d : True for a Conv1D weight, stored (in_features, out_features)

    returns the same data as (out_features, in_features). `.T` is a view, not a copy, so
    nothing is duplicated; this is the layout every function of quantizer.py expects.
    """
    return weight.T if is_conv1d else weight


@torch.no_grad()
def fake_quantize_gpt2(model, spec, components=GPT2_COMPONENTS, protected=None):
    """Overwrite the weight matrices of the selected components of `model` with their
    quantize-then-dequantize version (all components by default).

    The parameters stay FP32 tensors of the same shape, so the model's own forward code runs
    unchanged; only the values move onto the grid of the chosen format. Biases and LayerNorm
    parameters are not touched.

    param model      : a GPT2LMHeadModel with tied embeddings; modified IN PLACE
    param spec       : the QuantSpec applied to every selected matrix. With "fp32" nothing is
                       changed.
    param components : which of GPT2_COMPONENTS to quantize; the other matrices keep their
                       FP32 values
    param protected  : optional {matrix name: 1-D long tensor of input-channel indices} kept in
                       FP16 (the outlier-aware variant), as returned by select_gpt2_channels().
                       Used with integer formats only; it is not read when spec is FP16.

    returns `model` itself, so that a call can be chained (E6 appends .to(device)).
    """
    if spec.precision == "fp32":
        return model
    protected = protected or {}
    for name, component, weight, is_conv1d, _ in _matrices(model):
        if component not in components:
            continue
        w = _as_rows_out(weight, is_conv1d)              # (out_features, in_features) view
        if spec.precision == "fp16":
            # FP16 has no scale and no integer codes: the cast itself is the rounding
            w_hat = w.to(torch.float16).to(torch.float32)
        elif name in protected:
            # Go through the real storage class: it leaves the protected columns out of the
            # absmax that sets the scales, keeps them as FP16 values and writes them back
            # over the dequantized matrix.
            w_hat = QuantizedWeight(w, spec, protected[name]).dequantize()
        else:
            # same result as QuantizedWeight(w, spec).dequantize(), without building the
            # packed buffers
            w_hat = quantizer.fake_quantize(w, spec.bits, spec.granularity, spec.group_size)
        # Back to the stored layout. copy_ writes into the existing Parameter instead of
        # replacing it, which keeps wte and lm_head tied to one tensor.
        weight.copy_(w_hat.T if is_conv1d else w_hat)
    return model


@torch.no_grad()
def collect_gpt2_input_absmax(model, batches):
    """Calibration for GPT-2: for every matrix that multiplies an activation vector, the
    largest |activation| seen in each of its input channels. Mirrors
    calibrate.collect_input_absmax() for our own model.

    The hooked inputs are the ln_1 output (c_attn), the merged head outputs (attn_proj), the
    ln_2 output (c_fc), the MLP activation output (mlp_proj) and the ln_f output ("wte", read
    at lm_head). Activations are (batch, seq_len, in_features) whatever the storage layout of
    the weight, so no transpose is involved here.

    param model   : a GPT2LMHeadModel on its device. The function calls model.eval() and
                    leaves the model in eval mode.
    param batches : iterable of long tensors (batch, seq_len) of GPT-2 token ids, on the
                    device of the model

    returns {matrix name: (in_features,) tensor}, float32 on the CPU, with the names of
    _matrices(). "wpe" has no entry because the position table has no input activation.
    The keys appear in the order in which the layers first run (the blocks, then "wte"), and
    the dict is empty when `batches` is empty.
    """
    stats, handles = {}, []

    def recorder(name):
        """Build the forward pre-hook that maintains stats[name] for one weight matrix."""
        def hook(_module, inputs):
            """Fold one batch into the running per-channel maximum; inputs[0] is the
            activation tensor (batch, seq_len, in_features) the hooked layer receives."""
            # (batch, seq_len, in_features) -> (batch * seq_len, in_features) -> (in_features,)
            x = inputs[0].detach().abs().reshape(-1, inputs[0].shape[-1]).amax(dim=0)
            stats[name] = torch.maximum(stats[name], x) if name in stats else x
        return hook

    for name, _, _, _, module in _matrices(model):
        if module is not None:
            # a pre-hook sees the input of the layer, i.e. the vector its weight multiplies
            handles.append(module.register_forward_pre_hook(recorder(name)))
    try:
        model.eval()
        for batch in batches:
            model(batch)
    finally:
        # never leave hooks on a model that is evaluated afterwards (E6 passes its FP32
        # reference model)
        for handle in handles:
            handle.remove()
    return {name: value.cpu() for name, value in stats.items()}


def select_gpt2_channels(model, fraction, mode, activation_stats=None, generator=None):
    """Choose the input channels to protect in every GPT-2 matrix that has an activation input
    (same three modes as calibrate.select_channels: "activation", "weight", "random").

    param model            : a GPT2LMHeadModel holding the original FP32 weights
    param fraction         : share of each matrix's input channels to keep in FP16; the number
                             per matrix is calibrate.n_protected(in_features, fraction)
    param mode             : "activation"  largest max|activation| (needs activation_stats)
                             "weight"      largest L2 norm of the channel's weights
                             "random"      uniformly at random (uses `generator`)
    param activation_stats : the dict returned by collect_gpt2_input_absmax(); read only in
                             "activation" mode
    param generator        : a seeded CPU torch.Generator for "random" mode; it is advanced
                             by every matrix in turn. None draws from the global torch RNG.

    returns {matrix name: sorted 1-D long tensor of input-channel indices}, the `protected`
    argument of fake_quantize_gpt2() and gpt2_storage_report(). The indices are columns of
    the (out, in) view, i.e. ROWS of a stored Conv1D weight. "wpe" never has an entry, and
    the dict is empty when fraction <= 0. For "wte" the channels are residual-stream
    dimensions; since the matrix is tied, the token embeddings carry the same FP16 columns.
    raises ValueError for an unknown mode (checked only when fraction > 0).
    """
    selection = {}
    for name, _, weight, is_conv1d, module in _matrices(model):
        if module is None:
            # the position table multiplies no activation: it has no input channels to rank
            continue
        w = _as_rows_out(weight.detach().cpu(), is_conv1d)      # (out_features, in_features)
        k = n_protected(w.shape[1], fraction)                   # shape[1] = input channels
        if k == 0:
            continue
        if mode == "activation":
            idx = torch.topk(activation_stats[name], k).indices
        elif mode == "weight":
            # L2 norm over the output channels (dim 0) -> one value per input channel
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

    Nothing is measured on the tensors of `model`, which are FP32 whether or not they were
    fake-quantized: each matrix is priced from its shape alone with estimate_matrix_bytes(),
    the formula for what a QuantizedWeight would allocate. All matrices are priced in `spec`;
    there is no `components` argument, which is why E6 reports storage only for the runs
    that quantize every component.

    param model     : a GPT2LMHeadModel (only the shapes of its parameters are read)
    param spec      : the QuantSpec to price; QuantSpec("fp32") gives the FP32 size
    param protected : optional {matrix name: indices} as returned by select_gpt2_channels().
                      Its bytes are added whatever `spec` is, so it should only be passed
                      together with an integer format (fake_quantize_gpt2() ignores it for
                      FP16 and FP32).

    returns a dict with four of the keys of convert.storage_report():
        total_bytes        matrices in `spec` + protected columns + FP32 remainder
        fp32_bytes         the FP32 remainder (biases and LayerNorm parameters)
        quantized_weights  number of weights in the matrices, the tied matrix counted once
        bits_per_weight    (codes + scales + protected) bits per matrix weight
    Unlike in storage_report(), the matrices count as quantized weights, and not as
    fp32_bytes, for every spec including "fp32". The codes / scales / protected breakdown of
    storage_report() is not returned.
    """
    protected = protected or {}
    matrix_bytes, n_weights, seen = 0, 0, set()
    for name, _, weight, is_conv1d, _ in _matrices(model):
        seen.add(id(weight))             # identifies the matrices in the parameter scan below
        rows, cols = _as_rows_out(weight, is_conv1d).shape       # (out, in): scales per row
        matrix_bytes += estimate_matrix_bytes(rows, cols, spec)
        if name in protected:
            # Each protected input channel stores one FP16 value per output channel (2 bytes
            # * rows) and its int32 column index (4 bytes), as QuantizedWeight does. Its codes
            # are still part of the estimate above, as they are in a real QuantizedWeight.
            matrix_bytes += len(protected[name]) * (2 * rows + 4)
        n_weights += rows * cols
    # Every parameter that is not one of the matrices, at 4 bytes per FP32 value.
    # model.parameters() yields the tied wte / lm_head matrix once, and it is in `seen`.
    other = sum(4 * p.numel() for p in model.parameters() if id(p) not in seen)
    return dict(total_bytes=matrix_bytes + other, fp32_bytes=other, quantized_weights=n_weights,
                bits_per_weight=8 * matrix_bytes / n_weights)
