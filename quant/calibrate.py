"""Calibration for the outlier-aware variant (experiment E4).

AWQ (Lin et al., 2024) observes that a weight column matters in proportion to the size of the
activation it multiplies: an input channel that is occasionally very large amplifies whatever
rounding error its weights carry. We therefore run a small calibration set through the FP32
model, record for every weight matrix the largest |activation| seen in each input channel, and
keep the weight columns of the top-scoring channels in FP16.

Two control selections of the same size are provided: a uniformly random one, and one that
ranks channels by the L2 norm of their weights (no data needed). If activation-based selection
does not beat them, the benefit comes from spending extra bits, not from *which* channels get
them.
"""

import torch

from .convert import get_linear_weight, linear_weight_names


@torch.no_grad()
def collect_input_absmax(model, batches):
    """Run calibration batches through an FP32 GPTModel and record activation ranges.

    param model   : an FP32 GPTModel (already on its device, in eval mode)
    param batches : iterable of long tensors (batch, seq_len) of token ids

    returns {weight name: (in_features,) tensor} holding, for each input channel j of that
    matrix, max |x_j| over every token position of every calibration sequence.
    """
    stats = {}

    def recorder(name):
        def hook(_module, inputs):
            x = inputs[0].detach().abs().reshape(-1, inputs[0].shape[-1]).amax(dim=0)
            stats[name] = torch.maximum(stats[name], x) if name in stats else x
        return hook

    handles = []
    for i, block in enumerate(model.layers):
        # the input of W_qkv is the input of the attention module (= norm1 output); the input
        # of W_o is what passes through the Identity hook point CustomMHA.pre_o
        handles.append(block.mha.register_forward_pre_hook(recorder(f"layers.{i}.mha.W_qkv")))
        handles.append(block.mha.pre_o.register_forward_pre_hook(recorder(f"layers.{i}.mha.W_o")))
        handles.append(block.fc1.register_forward_pre_hook(recorder(f"layers.{i}.fc1")))
        handles.append(block.fc2.register_forward_pre_hook(recorder(f"layers.{i}.fc2")))
    handles.append(model.output.register_forward_pre_hook(recorder("output")))

    try:
        model.eval()
        for batch in batches:
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
    return {name: stats[name].cpu() for name in linear_weight_names(model)}


def n_protected(in_features, fraction):
    """Number of input channels kept in FP16: `fraction` of them, rounded, at least 1."""
    return 0 if fraction <= 0 else max(1, round(fraction * in_features))


def select_channels(model, fraction, mode, activation_stats=None, generator=None):
    """Choose the input channels to protect in every linear weight matrix.

    param model            : the FP32 GPTModel
    param fraction         : share of each matrix's input channels to keep in FP16 (e.g. 0.01)
    param mode             : "activation"  largest max|activation| (needs activation_stats)
                             "weight"      largest column L2 norm of the weight matrix
                             "random"      uniformly at random (needs a torch.Generator)
    returns {weight name: sorted 1-D long tensor of column indices}, the `protected` argument
    of quantize_model().
    """
    selection = {}
    for name in linear_weight_names(model):
        weight = get_linear_weight(model, name).detach().cpu()
        k = n_protected(weight.shape[1], fraction)
        if k == 0:
            continue
        if mode == "activation":
            idx = torch.topk(activation_stats[name], k).indices
        elif mode == "weight":
            idx = torch.topk(weight.norm(dim=0), k).indices
        elif mode == "random":
            idx = torch.randperm(weight.shape[1], generator=generator)[:k]
        else:
            raise ValueError(f"unknown selection mode {mode!r}")
        selection[name] = idx.sort().values
    return selection
