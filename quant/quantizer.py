"""Symmetric absmax round-to-nearest uniform quantization, written from scratch.

Everything in this file is a pure function on 2-D weight matrices of shape (rows, cols),
laid out the way our layers store them: one row per OUTPUT channel (a CustomLinear weight is
(output_size, input_size); an embedding table is (num_embeddings, embedding_dim)). For an
embedding table a row is the vector of one token or one position, so "per channel" there
means "per token" or "per position".

The scheme (Jacob et al., 2018, restricted to the symmetric case):

    scale = absmax / qmax                 qmax = 2^(bits-1) - 1   (127 for INT8, 7 for INT4)
    code  = clamp(round(w / scale), -qmax, +qmax)                 stored as an integer
    w_hat = code * scale                                          the dequantized FP32 value

Step by step:

  1. absmax. "absmax" is the largest |w| among the weights that share one scale. No
     calibration data is involved: the range is read off the weights themselves.
  2. scale. Dividing absmax by qmax makes `scale` the distance between two neighboring
     representable values; the largest weight lands exactly on the outermost code +-qmax.
  3. round. w / scale is the weight measured in steps of that grid; rounding picks the
     nearest grid point. This is where information is lost.
  4. clamp. Keeps the code inside the integer range, so that it fits the storage type.
  5. dequantize. Multiplying the code by the same scale gives the FP32 value the model
     actually computes with. The difference w_hat - w is the quantization error.

Why qmax is 127 and 7. A signed integer of b bits holds -2^(b-1) .. 2^(b-1) - 1, that is
-128..127 for 8 bits and -8..7 for 4 bits. We leave the most negative code unused:
the integer range is symmetric (-7..7, not -8..7) so that zero is represented exactly and
positive and negative weights are treated identically. That leaves 2 * qmax + 1 levels: 255
for INT8 and 15 for INT4. A symmetric grid also needs no zero-point offset, so dequantization
is a single multiplication.

Rounding never moves a weight by more than scale / 2, which is the property the unit tests
check. The error bound is therefore proportional to absmax: one unusually large weight
forces a coarse grid on every weight that shares its scale.

How many weights share a scale is the *granularity*:

    per_tensor    one scale for the whole matrix
    per_channel   one scale per row (per output channel)
    group         one scale per `group_size` consecutive weights inside a row

A finer granularity confines an outlier to its own row or group, so the other scales (and
with them the rounding errors) shrink. The price is storage: every scale is one FP32 number,
which adds 32 / cols bits per weight for per_channel and 32 / group_size bits per weight for
group (when group_size divides cols). Experiment E2 measures this trade-off.

Worked example (INT4, per_tensor; the same numbers as test_hand_worked_example):

    w      = [-1.4, -0.5, 0.09, 0.31, 1.0]      absmax = 1.4, scale = 1.4 / 7 = 0.2
    code   = [  -7,   -2,    0,    2,   5]
    w_hat  = [-1.4, -0.4,  0.0,  0.4, 1.0]      every error is at most scale / 2 = 0.1

Where these functions are used:
    quant/layers.py    QuantizedWeight calls quantize() once when a model is converted and
                       dequantize() / unpack_int4() on every forward pass
    quant/hf_gpt2.py   fake_quantize() overwrites the weights of GPT-2 in place (E6)
    plots.py           quantize() provides the code counts of the weight-histogram figure
"""

import torch

# largest integer code for each supported bit width: qmax = 2^(bits-1) - 1. The codes in use
# are -qmax..+qmax (see the module docstring for why the most negative code is left out).
QMAX = {8: 127, 4: 7}

# who shares one scale, ordered from the coarsest choice to the finest
GRANULARITIES = ("per_tensor", "per_channel", "group")


def _check(weight, bits, granularity, group_size):
    """Validate the arguments shared by compute_scales() and quantize().

    Raises ValueError for a weight that is not 2-D, an unsupported bit width, an unknown
    granularity, or granularity "group" without a positive group_size. Failing here gives a
    readable message instead of a shape error deep inside the tensor code.
    """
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

    param weight      : (rows, cols) weight matrix; it is converted to float32, not modified
    param bits        : 8 or 4; selects qmax (127 or 7)
    param granularity : "per_tensor", "per_channel" or "group"
    param group_size  : weights per scale when granularity == "group" (not used otherwise)

    returns the float32 tensor scale = absmax / qmax, on the device of `weight`.

    The result always has two dimensions so that dequantize() can treat all cases alike:
        per_tensor   -> (1, 1)
        per_channel  -> (rows, 1)
        group        -> (rows, ceil(cols / group_size))
    A group (or row, or tensor) that is entirely zero gets scale 1 to avoid dividing by zero;
    all of its codes are 0 anyway.
    """
    _check(weight, bits, granularity, group_size)
    # A symmetric range depends on magnitudes only, hence abs(). detach(): the model is
    # already trained, so nothing here needs to be part of a gradient graph.
    w = weight.detach().to(torch.float32).abs()
    rows, cols = w.shape

    if granularity == "per_tensor":
        # the largest magnitude of the whole matrix: 0-d tensor -> (1, 1)
        absmax = w.max().reshape(1, 1)
    elif granularity == "per_channel":
        # the largest magnitude of each row; keepdim leaves (rows, 1), which broadcasts
        # against the (rows, cols) weights
        absmax = w.amax(dim=1, keepdim=True)
    else:
        # Cut every row into blocks of `group_size` consecutive columns and take the largest
        # magnitude of each block. reshape() needs cols to be a multiple of group_size, so
        # when the last block of a row is incomplete the row is padded on the right with zeros.
        n_groups = -(-cols // group_size)             # ceil division
        pad = n_groups * group_size - cols             # zeros never raise an absmax
        if pad:
            w = torch.nn.functional.pad(w, (0, pad))
        # (rows, n_groups * group_size) -> (rows, n_groups, group_size) -> (rows, n_groups)
        absmax = w.reshape(rows, n_groups, group_size).amax(dim=2)

    # the step of the integer grid in weight units: the largest weight maps to code +-qmax
    scales = absmax / QMAX[bits]
    # absmax == 0 means that every weight sharing this scale is 0. A scale of 0 would make
    # quantize() compute 0 / 0 = NaN, so 1 is used instead: the codes are round(0 / 1) = 0 and
    # dequantize to exactly 0 * 1 = 0, so the substitute value never shows in the result.
    return torch.where(scales > 0, scales, torch.ones_like(scales))


def expand_scales(scales, cols, group_size=None):
    """Broadcast scales so that they line up with a (..., cols) block of codes.

    per_tensor and per_channel scales have a trailing dimension of 1 and broadcast as they
    are. Group-wise scales are repeated `group_size` times along the last dimension.

    param scales     : float32 scales of shape (..., 1) or (..., n_groups). Only the last
                       dimension is touched, so rows gathered by an embedding lookup (extra
                       leading dimensions) are handled the same way as a whole matrix.
    param cols       : number of columns of the codes or weights the scales must match
    param group_size : weights per scale; only read when the last dimension is not 1

    returns `scales` itself when its last dimension is 1, otherwise a (..., cols) tensor
    whose entry j is the scale of group j // group_size.
    """
    # A last dimension of 1 covers per_tensor (1, 1) and per_channel (rows, 1), and also a
    # group layout in which a single group spans the whole row.
    if scales.shape[-1] == 1:
        return scales
    # (..., n_groups) -> (..., n_groups * group_size): every scale is repeated once for each
    # weight of its group. The crop to `cols` removes the repeats that belong to the zero
    # padding compute_scales() appended to an incomplete last group.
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

    INT4 codes are also returned one per int8 element; pack_int4() below turns them into real
    4-bit storage. `weight` itself is never modified.
    """
    _check(weight, bits, granularity, group_size)
    w = weight.detach().to(torch.float32)
    if exclude_cols is not None and len(exclude_cols) > 0:
        # detach() and a same-dtype to() return a tensor that shares memory with the caller's
        # weight, so copy before zeroing: the caller still needs the true values of these
        # columns (QuantizedWeight stores them in FP16). A zeroed column contributes nothing
        # to any absmax and gets the code round(0 / scale) = 0.
        w = w.clone()
        w[:, exclude_cols] = 0.0

    qmax = QMAX[bits]
    scales = compute_scales(w, bits, granularity, group_size)
    # w is (rows, cols); the expanded scales are (1, 1), (rows, 1) or (rows, cols), so the
    # division broadcasts to (rows, cols). w / scale is the weight measured in grid steps and
    # torch.round moves it to the nearest integer (an exact half goes to the even neighbor):
    # an error of at most half a step, i.e. scale / 2 in weight units.
    codes = torch.round(w / expand_scales(scales, w.shape[1], group_size))
    # Because |w| <= absmax = qmax * scale, the rounded values already lie in [-qmax, qmax]
    # up to floating-point round-off. The clamp turns that into a guarantee, so the cast to
    # int8 (and later the 4-bit packing) cannot overflow. int8 holds either code range.
    codes = torch.clamp(codes, -qmax, qmax).to(torch.int8)
    return codes, scales


def dequantize(codes, scales, group_size=None):
    """Map integer codes back to FP32: w_hat = code * scale.

    param codes      : integer codes of shape (..., cols), one code per element (INT4 codes
                       must have been unpacked with unpack_int4() first)
    param scales     : the scales belonging to those codes, shape (..., 1) or (..., n_groups)
    param group_size : weights per scale for group-wise scales (not used otherwise)

    returns a float32 tensor with the shape of `codes`.

    `codes` may carry extra leading dimensions (e.g. rows gathered by an embedding lookup);
    `scales` must then have been gathered the same way. Per-tensor scales of shape (1, 1) are
    the exception: they broadcast against any number of leading dimensions as they are.
    """
    return codes.to(torch.float32) * expand_scales(scales, codes.shape[-1], group_size)


def fake_quantize(weight, bits, granularity="per_channel", group_size=None):
    """Quantize then immediately dequantize, returning an FP32 matrix of the same shape.

    This is numerically identical to what a quantized layer computes with in forward (the
    unit tests compare it with QuantizedWeight.dequantize()). It is used for experiment E6
    (pretrained GPT-2), where we overwrite the weights in place instead of swapping in our
    own layer classes, and as the reference value in the unit tests.

    param weight      : (rows, cols) float tensor
    param bits        : 8 or 4
    param granularity : "per_tensor", "per_channel" or "group"
    param group_size  : weights per scale when granularity == "group"

    returns the float32 matrix w_hat = code * scale. Each entry differs from `weight` by at
    most half the scale it was quantized with. Protected (FP16) columns are not supported
    here; that case goes through QuantizedWeight.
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
#
# Example: the codes (-7, 3) become the nibbles (1, 11) and the byte 1 * 16 + 11 = 27.
# Unpacking recovers 27 // 16 = 1 and 27 - 16 = 11, and subtracting 8 gives (-7, 3) again.
# The nibble 0 would decode to -8, the code the symmetric range leaves out, so it never
# occurs in packed data.

def pack_int4(codes):
    """Pack int8 codes in [-7, 7] of shape (..., cols) into uint8 of shape (..., ceil(cols/2)).

    param codes : int8 tensor of INT4 codes, as returned by quantize(..., bits=4)

    returns a uint8 tensor with half as many columns (rounded up): byte k of a row holds
    code 2k in its high nibble and code 2k + 1 in its low nibble.

    Raises ValueError if a code lies outside [-7, 7] (for example INT8 codes passed by
    mistake): such a value does not fit in 4 bits and would corrupt the packed byte.
    """
    if codes.min() < -7 or codes.max() > 7:
        raise ValueError("INT4 codes must lie in [-7, 7]")
    # shift [-7, 7] -> [1, 15], computed in a wider signed type and then stored unsigned
    nibbles = (codes.to(torch.int16) + 8).to(torch.uint8)
    if nibbles.shape[-1] % 2:                         # odd width: pad with the code for 0
        nibbles = torch.nn.functional.pad(nibbles, (0, 1), value=8)
    # even columns become the high nibbles (* 16 is a shift by 4 bits), odd columns the low
    # ones: (..., 2 * n_bytes) -> (..., n_bytes). The largest byte is 15 * 16 + 15 = 255, so
    # the result stays within uint8.
    return nibbles[..., 0::2] * 16 + nibbles[..., 1::2]


def unpack_int4(packed, cols):
    """Inverse of pack_int4: uint8 (..., ceil(cols/2)) -> int8 codes (..., cols).

    param packed : uint8 tensor produced by pack_int4(), possibly with rows gathered from it
    param cols   : the original number of codes per row. It has to be supplied because a row
                   of 2k - 1 codes and a row of 2k codes both pack into k bytes.

    returns the int8 codes in [-7, 7], ready for dequantize().
    """
    # split every byte into its two 4-bit halves: high = byte // 16, low = byte mod 16
    high = torch.div(packed, 16, rounding_mode="floor")
    low = packed - high * 16
    # (..., n_bytes) twice -> (..., n_bytes, 2) -> (..., 2 * n_bytes), which interleaves the
    # halves back into the original order high0, low0, high1, low1, ... The crop to `cols`
    # drops the padding nibble of an odd-width row.
    nibbles = torch.stack((high, low), dim=-1).flatten(-2)[..., :cols]
    # undo the +8 shift: [1, 15] -> [-7, 7]
    return nibbles.to(torch.int8) - 8
