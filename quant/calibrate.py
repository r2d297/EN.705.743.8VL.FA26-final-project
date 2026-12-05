"""Calibration for the outlier-aware variant (experiment E4).

AWQ (Lin et al., 2024) observes that a weight column matters in proportion to the size of the
activation it multiplies: an input channel that is occasionally very large amplifies whatever
rounding error its weights carry. We therefore run a small calibration set through the FP32
model, record for every weight matrix the largest |activation| seen in each input channel, and
keep the weight columns of the top-scoring channels in FP16.

This takes the idea from AWQ, not the method. AWQ scores a channel by its mean absolute
activation and rescales the channels by a searched factor before quantizing all of them. Here
the score is the maximum, as written in our proposal, and the chosen columns are simply kept
at higher precision.

Two control selections of the same size are provided: a uniformly random one, and one that
ranks channels by the L2 norm of their weights (no data needed). If activation-based selection
does not beat them, the benefit comes from spending extra bits, not from *which* channels get
them.

What an "input channel" is. Weights are stored (out_features, in_features) and applied as
y = x W^T, so column j of W holds the weights that multiply input feature x_j, one for each
output. With quantized weights W + E the output error is x E^T: the rounding errors in column j
all reach the outputs multiplied by x_j. That is why whole COLUMNS are protected rather than
single weights, and why a channel is scored by how large x_j can get.

How the pieces are used (experiments.e4_outlier_aware):

    stats     = collect_input_absmax(fp32_model, calibration_batches)
    protected = select_channels(fp32_model, fraction, mode, stats, generator)
    qmodel    = quantize_model(fp32_model, spec, protected=protected)       # convert.py

Only the matrices listed by convert.linear_weight_names() take part. The token and position
tables are indexed, not multiplied by an activation, so they have no input channels.
hf_gpt2.py contains the counterparts of the two main functions for Hugging Face GPT-2 (E6)
and reuses n_protected().
"""

import torch

from .convert import get_linear_weight, linear_weight_names


@torch.no_grad()
def collect_input_absmax(model, batches):
    """Run calibration batches through an FP32 GPTModel and record activation ranges.

    The statistics are gathered with forward pre-hooks, which see the input of a module just
    before its forward runs. The hooks are removed again before the function returns, also
    when a forward pass fails.

    param model   : an FP32 GPTModel, already on its device. It is switched to eval mode and
                    left in eval mode.
    param batches : iterable of long tensors (batch, seq_len) of token ids, on the device of
                    the model, with seq_len <= model.max_seq_len. At least one batch is
                    needed: without any, no statistic exists and the function raises KeyError.

    returns {weight name: (in_features,) tensor} holding, for each input channel j of that
    matrix, max |x_j| over every token position of every calibration sequence. The tensors
    are float32 on the CPU and the keys follow the order of linear_weight_names().
    """
    stats = {}

    def recorder(name):
        """Build the forward pre-hook that maintains stats[name] for one weight matrix."""
        def hook(_module, inputs):
            """Fold one batch into the running per-channel maximum.

            param inputs : the positional arguments of the hooked module; inputs[0] is the
                           activation tensor (batch, seq_len, in_features)
            """
            # Batch and position are interchangeable for this statistic, so they are merged:
            # (batch, seq_len, in_features) -> (batch * seq_len, in_features), and the maximum
            # over dim 0 leaves one value per input channel -> (in_features,)
            x = inputs[0].detach().abs().reshape(-1, inputs[0].shape[-1]).amax(dim=0)
            stats[name] = torch.maximum(stats[name], x) if name in stats else x
        return hook

    handles = []
    for i, block in enumerate(model.layers):
        # the input of W_qkv is the input of the attention module (= norm1 output); the input
        # of W_o is what passes through the Identity hook point CustomMHA.pre_o
        handles.append(block.mha.register_forward_pre_hook(recorder(f"layers.{i}.mha.W_qkv")))
        handles.append(block.mha.pre_o.register_forward_pre_hook(recorder(f"layers.{i}.mha.W_o")))
        # fc1 reads the norm2 output (d_model channels); fc2 reads the ReLU output of fc1
        # (4 * d_model channels, all of them >= 0)
        handles.append(block.fc1.register_forward_pre_hook(recorder(f"layers.{i}.fc1")))
        handles.append(block.fc2.register_forward_pre_hook(recorder(f"layers.{i}.fc2")))
    # the output head reads the final LayerNorm output (d_model channels)
    handles.append(model.output.register_forward_pre_hook(recorder("output")))

    try:
        model.eval()                 # dropout off: record the ranges of deterministic inference
        for batch in batches:
            model(batch)             # the logits are not needed, only what the hooks record
    finally:
        # A hook left behind would run on every later forward pass of this model, which the
        # experiments keep using as the FP32 reference.
        for handle in handles:
            handle.remove()
    # Moved to the CPU because select_channels() ranks them next to CPU weights and E4 saves
    # them to disk for the figure; re-keyed so that the order is linear_weight_names().
    return {name: stats[name].cpu() for name in linear_weight_names(model)}


def n_protected(in_features, fraction):
    """Number of input channels kept in FP16: `fraction` of them, rounded, at least 1.

    The one exception to "at least 1" is fraction <= 0, which switches protection off and
    gives 0.

    param in_features : number of input channels (columns) of the weight matrix
    param fraction    : share of them to protect, e.g. 0.01 for 1 %; a value above 1 raises
                        ValueError

    returns an int. The floor of 1 guarantees that a narrow matrix still gets a protected
    channel at a small fraction. Rounding is Python's round(), which sends exact ties to the
    even integer. The count depends on the width of the matrix, so at one fraction fc2
    (4 * d_model input channels) protects more columns than the other matrices.
    """
    if fraction > 1:
        raise ValueError(f"fraction is a share of the input channels and cannot exceed 1, got {fraction}")
    return 0 if fraction <= 0 else max(1, round(fraction * in_features))


def select_channels(model, fraction, mode, activation_stats=None, generator=None):
    """Choose the input channels to protect in every linear weight matrix.

    All three modes protect the same number of channels per matrix, n_protected(in_features,
    fraction), so they cost the same storage and differ only in which columns they pick.

    param model            : the FP32 GPTModel
    param fraction         : share of each matrix's input channels to keep in FP16 (e.g. 0.01)
    param mode             : "activation"  largest max|activation| (needs activation_stats)
                             "weight"      largest column L2 norm of the weight matrix
                             "random"      uniformly at random (reproducible with `generator`)
    param activation_stats : the dict returned by collect_input_absmax(); read only in
                             "activation" mode
    param generator        : a seeded CPU torch.Generator; read only in "random" mode. It is
                             advanced by every matrix in turn, so one seed determines the whole
                             selection. With None the draw comes from the global torch RNG.

    returns {weight name: sorted 1-D long tensor of column indices}, the `protected` argument
    of quantize_model(). The dict is empty when fraction <= 0.
    raises ValueError for an unknown mode (checked only when fraction > 0).
    """
    selection = {}
    for name in linear_weight_names(model):
        # (out_features, in_features), on the CPU like the statistics and the generator
        weight = get_linear_weight(model, name).detach().cpu()
        k = n_protected(weight.shape[1], fraction)       # shape[1] = number of input channels
        if k == 0:
            # no entry at all: quantize_model() treats a missing name as "nothing protected"
            continue
        if mode == "activation":
            # the criterion of our proposal: the k channels whose activation reached the largest
            # magnitude (AWQ itself ranks by the mean magnitude, see the module docstring)
            idx = torch.topk(activation_stats[name], k).indices
        elif mode == "weight":
            # data-free control. The norm over dim 0 runs across the output channels and
            # leaves one L2 norm per column -> (in_features,)
            idx = torch.topk(weight.norm(dim=0), k).indices
        elif mode == "random":
            # size-matched control: the first k entries of a random permutation are k distinct
            # columns drawn uniformly
            idx = torch.randperm(weight.shape[1], generator=generator)[:k]
        else:
            raise ValueError(f"unknown selection mode {mode!r}")
        # topk orders by score and randperm at random, but the selection is a set: sorting
        # gives it one canonical form
        selection[name] = idx.sort().values
    return selection
