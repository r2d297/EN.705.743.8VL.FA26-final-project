"""Symmetric absmax round-to-nearest uniform quantization, written from scratch.

Everything in this file is a pure function on 2-D weight matrices of shape (rows, cols),
laid out the way our layers store them: one row per OUTPUT channel (a CustomLinear weight is
(output_size, input_size); an embedding table is (num_embeddings, embedding_dim)).

The scheme (Jacob et al., 2018, restricted to the symmetric case):

    scale = absmax / qmax                 qmax = 2^(bits-1) - 1   (127 for INT8, 7 for INT4)
    code  = clamp(round(w / scale), -qmax, +qmax)                 stored as an integer
    w_hat = code * scale                                          the dequantized FP32 value

"absmax" is the largest |w| among the weights that share one scale. How many weights share a
scale is the *granularity*:

    per_tensor    one scale for the whole matrix
    per_channel   one scale per row (per output channel)
    group         one scale per `group_size` consecutive weights inside a row

The integer range is symmetric (-7..7, not -8..7) so that zero is represented exactly and
positive and negative weights are treated identically. Rounding never moves a weight by more
than scale / 2, which is the property the unit tests check.
"""

import torch

# largest integer code for each supported bit width
QMAX = {8: 127, 4: 7}

GRANULARITIES = ("per_tensor", "per_channel", "group")


def _check(weight, bits, granularity, group_size):
    if weight.dim() != 2:
        raise ValueError(f"expected a 2-D weight matrix, got shape {tuple(weight.shape)}")
    if bits not in QMAX:
        raise ValueError(f"bits must be one of {sorted(QMAX)}, got {bits}")
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
    if granularity == "group" and (group_size is None or group_size < 1):
        raise ValueError("granularity='group' needs a positive group_size")


def compute_scales(weight, bits, granularity="per_channel", group_size=None):
    """Return the FP32 scale factors for `weight`.

    The result always has two dimensions so that dequantize() can treat all cases alike:
        per_tensor   -> (1, 1)
        per_channel  -> (rows, 1)
        group        -> (rows, ceil(cols / group_size))
    A group (or row, or tensor) that is entirely zero gets scale 1 to avoid dividing by zero;
    all of its codes are 0 anyway.
    """
    _check(weight, bits, granularity, group_size)
    w = weight.detach().to(torch.float32).abs()
    rows, cols = w.shape

    if granularity == "per_tensor":
        absmax = w.max().reshape(1, 1)
    elif granularity == "per_channel":
        absmax = w.amax(dim=1, keepdim=True)
    else:
        n_groups = -(-cols // group_size)             # ceil division
        pad = n_groups * group_size - cols             # zeros never raise an absmax
        if pad:
            w = torch.nn.functional.pad(w, (0, pad))
        absmax = w.reshape(rows, n_groups, group_size).amax(dim=2)

    scales = absmax / QMAX[bits]
    return torch.where(scales > 0, scales, torch.ones_like(scales))


def expand_scales(scales, cols, group_size=None):
    """Broadcast scales so that they line up with a (..., cols) block of codes.

    per_tensor and per_channel scales have a trailing dimension of 1 and broadcast as they
    are. Group-wise scales are repeated `group_size` times along the last dimension.
    """
    if scales.shape[-1] == 1:
        return scales
    return scales.repeat_interleave(group_size, dim=-1)[..., :cols]


def quantize(weight, bits, granularity="per_channel", group_size=None, exclude_cols=None):
    """Quantize a 2-D FP32 weight matrix.

    param weight       : (rows, cols) float tensor
    param bits         : 8 or 4
    param granularity  : "per_tensor", "per_channel" or "group"
    param group_size   : weights per scale when granularity == "group"
    param exclude_cols : optional 1-D long tensor of column (input-channel) indices that will
                         be stored separately in FP16 (outlier-aware quantization, experiment
                         E4). They are left out of the absmax, so a large protected column
                         cannot stretch the scale of its row, and their codes are set to 0.

    returns (codes, scales): codes is an int8 tensor (rows, cols) with values in
    [-qmax, qmax]; scales is the FP32 tensor described in compute_scales().
    """
    _check(weight, bits, granularity, group_size)
    w = weight.detach().to(torch.float32)
    if exclude_cols is not None and len(exclude_cols) > 0:
        w = w.clone()
        w[:, exclude_cols] = 0.0

    qmax = QMAX[bits]
    scales = compute_scales(w, bits, granularity, group_size)
    codes = torch.round(w / expand_scales(scales, w.shape[1], group_size))
    codes = torch.clamp(codes, -qmax, qmax).to(torch.int8)
    return codes, scales


def dequantize(codes, scales, group_size=None):
    """Map integer codes back to FP32: w_hat = code * scale.

    `codes` may carry extra leading dimensions (e.g. rows gathered by an embedding lookup);
    `scales` must then have been gathered the same way.
    """
    return codes.to(torch.float32) * expand_scales(scales, codes.shape[-1], group_size)


def fake_quantize(weight, bits, granularity="per_channel", group_size=None):
    """Quantize then immediately dequantize, returning an FP32 matrix of the same shape.

    This is numerically identical to what a quantized layer computes with in forward. It is
    used for experiment E6 (pretrained GPT-2), where we overwrite the weights in place instead
    of swapping in our own layer classes, and for the weight-histogram figure.
    """
    codes, scales = quantize(weight, bits, granularity, group_size)
    return dequantize(codes, scales, group_size)


# --------------------------------------------------------------------------------------
# INT4 storage: two 4-bit codes per byte
# --------------------------------------------------------------------------------------
# PyTorch has no 4-bit dtype, so an INT4 code stored in an int8 tensor would still occupy a
# full byte. To really use 4 bits per weight we shift each code from [-7, 7] to the unsigned
# range [1, 15] (add 8) and put two of them in one uint8: the first in the high nibble, the
# second in the low nibble. Packing runs along the last dimension, so every row is packed on
# its own and an embedding lookup can still gather whole rows of packed bytes.

def pack_int4(codes):
    """Pack int8 codes in [-7, 7] of shape (..., cols) into uint8 of shape (..., ceil(cols/2))."""
    if codes.min() < -7 or codes.max() > 7:
        raise ValueError("INT4 codes must lie in [-7, 7]")
    nibbles = (codes.to(torch.int16) + 8).to(torch.uint8)
    if nibbles.shape[-1] % 2:                         # odd width: pad with the code for 0
        nibbles = torch.nn.functional.pad(nibbles, (0, 1), value=8)
    return nibbles[..., 0::2] * 16 + nibbles[..., 1::2]


def unpack_int4(packed, cols):
    """Inverse of pack_int4: uint8 (..., ceil(cols/2)) -> int8 codes (..., cols)."""
    high = torch.div(packed, 16, rounding_mode="floor")
    low = packed - high * 16
    nibbles = torch.stack((high, low), dim=-1).flatten(-2)[..., :cols]
    return nibbles.to(torch.int8) - 8
